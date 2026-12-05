# SPDX-License-Identifier: Apache-2.0
"""Cross-validation, splitters and hyperparameter search for mojolearn estimators.

This module follows scikit-learn's ``sklearn.model_selection``: the splitters
(``KFold``, ``StratifiedKFold``, ``GroupKFold``, ``ShuffleSplit``, ...),
``train_test_split``, ``cross_val_score``, ``cross_validate``,
``cross_val_predict``, ``GridSearchCV``, ``RandomizedSearchCV``,
``validation_curve``, ``learning_curve``, ``permutation_test_score`` and the
scorer helpers. Use supported mojolearn estimators, mojolearn splitters or
precomputed fold-index pairs, and scorers from ``get_scorer`` or
``make_scorer``. Third-party estimators and Python callbacks are not accepted.
scikit-learn is not required.

In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA and AMD GPUs.

Behavior to know:

* Independent fits (each fold, each candidate and fold) run at once on
  several threads, at most ``n_jobs``; the results are the same for any
  ``n_jobs``.
* Splitters yield ``(train, test)`` pairs of int64 row-index arrays.
* Shuffled splits draw from mojolearn's own counter-based random generator,
  so a given ``random_state`` gives a reproducible split, but not the same
  rows scikit-learn would pick for that seed.
"""
from . import _arena_io
from ._digest_fields import read as _digest_read, TRAINING_ARGUMENTS as _DIGEST_TRAINING_ARGUMENTS
from ._array import Array as _Array
from ._mode import _PARAMS_METADATA, _PARAMS_METADATA_CONTEXT
# The splitters' random draws (lane/metrics): a module-level import, so the
# lane selector sees model_selection reach the x_metrics binding (the native
# owner resolves it through this binding getter).

#: The binding the splitters' permutations and the scorers' added metrics run
#: on (python/mojolearn/_expansion_metrics.py `_BINDING`). Named here because
#: tools/lane_select.py resolves a lane's bindings from the doors it runs
#: WHOLE, and a splitter lane's door is this file.
_SPLIT_BINDING = "_mojolearn_x_metrics"

__all__ = ['cross_val_score', 'split_descriptor', 'default_folds']

#: THE DORMANT NEGATIVE CONTROL for the fold assignment (lane/data-ordering-
#: determinism, 2026-09-16). Fold assignment is the one data-ordering decision
#: mojolearn owns end to end -- which row is trained on and which is held out,
#: in which fold, in what order -- and `identity_break`'s `cross-val-folds`
#: lane hashes it. A cell that cannot be seen to move is not evidence, so this
#: is the switch that moves it.
#:
#: BOTH variables are required, for the reason `_backend.py` refuses a sabotage
#: binding outside the gate: a switch that quietly returns wrong answers on one
#: env var is a footgun. No build script, no workflow and no gate sets either
#: one; only the lane's own sabotage arm does.
#:
#: WHAT IT DOES, and why this shape. It rotates the row-to-fold assignment by
#: ONE position. Every fold keeps its size, train and test stay disjoint, train
#: stays exactly the complement, and every row is still held out exactly once --
#: so every invariant a partition check could test still passes and the answer
#: is simply a DIFFERENT partition. That is the failure class
#: `core/shuffle_iterator.mojo` names in its header: a wrong permutation is
#: still a perfectly uniform-looking permutation, and nothing downstream can
#: attribute the difference. A sabotage that broke an invariant would be caught
#: by the invariant and would prove nothing about the hash.
_FOLD_ORDER_SABOTAGE = 'MOJOLEARN_FOLD_ORDER_SABOTAGE'


# The fold helpers (`_folds`, `_indices`, `_clone`, `_classifier`, the
# default folds, `_FoldRows`, `_take_rows`) are native only: bindings/msel_cv_door.mojo
# and bindings/msel_split_door.mojo (their Python copies deleted, lane py-msel-prep-cnn,
# 2026-11-14; the definition the fold tests hold them to is tests/_fold_reference.py).


#: The dtype codes of core/msel_convert.mojo (bindings/hotpath_helpers_door.mojo's HP_*).
_MSEL_CODE = {'<f4': 0, '<f8': 1, '<i4': 2, '<i8': 3, '<u4': 4, '<u1': 5}


class _Resident:
    """Device-resident copies of the buffers a cross-validation reuses (lane
    cpu2-l4-modelsel, re-audit L4): X, y and every fold's index Array are put
    ONCE into the base binding's model-selection store (core/msel_device.mojo,
    through the native model-selection helper table,
    core/msel_entry_table.mojo), and each fold's rows for each candidate are
    one device gather out of them, downloaded straight into the Array the
    estimator is handed. There is no host gather: the host
    column is the core host binding's `msel_*` on a CPU-only install.

    Keyed by object identity (the entry holds the object, so its id cannot
    be reused while the entry lives). Freed deterministically by `close`
    (or the end of a `with` block), never left to the garbage collector;
    `release` frees one entry. The caller must not write into a buffer it
    has handed here while the entry lives."""

    # The one native owner object of the resident state; freeing it releases
    # whatever `close` did not.
    __slots__ = ('_owner',)

    def __init__(self):
        return _RESIDENT_CALL(self, 'msel_resident_init', (), _RESIDENT_CONTEXT)

    def take(self, values, indices):
        """Rows `indices` (an int64 index Array) of `values`, gathered on
        the device."""
        return _RESIDENT_CALL(self, 'msel_resident_take', (values, indices), _RESIDENT_CONTEXT)

    def release(self, values):
        return _RESIDENT_CALL(self, 'msel_resident_release', (values,), _RESIDENT_CONTEXT)

    def close(self):
        return _RESIDENT_CALL(self, 'msel_resident_close', (), _RESIDENT_CONTEXT)

    def __enter__(self):
        return _RESIDENT_CALL(self, 'msel_resident_enter', (), _RESIDENT_CONTEXT)

    def __exit__(self, *exc):
        return _RESIDENT_CALL(self, 'msel_resident_exit', exc, _RESIDENT_CONTEXT)


#: The descriptor `split_descriptor` returns. Versioned because a reader who
#: is handed one has to know what was and was not covered by its digest.
_SPLIT_DESCRIPTOR_SCHEMA = 'mojolearn.split_descriptor.v1'


# Maintainer notes (moved from the docstring):
# LINK 3 OF THE REPRODUCIBLE PIPELINE. Everything else mojolearn promises is
# pinned by something mojolearn holds: the kernels by the numeric mode, the
# artifact by its file hash, the byte-LM corpus by the caller's
# `data_schedule`. The order the rows arrive in is not, and cannot be:
# mojolearn does not fetch, sort or reorder a caller's data. What is inside
# the boundary is recording it; before this function a cross-validation run
# recorded nothing, so the same code, config and rows in a different order
# produced different scores with no artifact that showed why.
# The trap: hashing the FOLD ASSIGNMENT looks like it pins the split and does
# not. `_default_folds` never reads X, so a permutation that keeps the label
# sequence keeps every fold index byte identical (measured: 2048 rows rotated
# within their class, zero of four fold-index hashes moved, four of four
# fold-content hashes moved), and the KFold branch keeps its indices under ANY
# permutation because its folds are blocks of positions.
# `fold_assignment_sha256` is a readable summary; `X_sha256` and `y_sha256`
# carry the claim.
# `estimator` is required (not defaulted) when cv is None or an integer:
# `_classifier(None)` is False, which would silently describe a classifier's
# stratified folds as plain KFold ones.


def split_descriptor(X, y, *, estimator=None, cv=None, groups=None, device=None):
    """Describe a cross-validation split so a run can be reproduced.

    The scores from ``cross_val_score`` depend on the order of the rows in
    ``X`` and ``y``: the default folds are unshuffled, so the fold a row lands
    in is decided by its position. mojolearn never reorders your data, so it
    cannot tell two orderings of the same rows apart. Record this descriptor
    beside the scores; it hashes the data in arrival order and the fold
    assignment, so a reader can check that a rerun used the same split.

    The descriptor covers the split only. It does not hash the scores, the
    estimator or the numeric mode.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Dense, nonempty 2-D training data, in the order passed to
        ``cross_val_score``.
    y : array-like of shape (n_samples,)
        Targets, in the same order. A buffer array or a list of labels.
    estimator : mojolearn estimator, default None
        The supported estimator given to ``cross_val_score``. Required when ``cv`` is
        None or an integer, because the default folds are stratified for a
        classifier and plain ``KFold`` otherwise; omitting it then raises
        ``ValueError``.
    cv : int, mojolearn splitter, list, tuple or None, default None
        The ``cv`` given to ``cross_val_score`` (None means five folds).
        Precomputed folds must be a list or tuple of ``(train, test)``
        integer-index pairs.
    groups : array-like of shape (n_samples,), default None
        Group labels, when the splitter reads them.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.

    Returns
    -------
    descriptor : dict
        A JSON-serializable dict with keys ``schema``, ``n_rows``,
        ``n_features``, ``X_sha256``, ``y_sha256``, ``groups_sha256``,
        ``fold_assignment_sha256``, ``n_folds``, ``fold_sizes`` (one
        ``[n_train, n_test]`` pair per fold) and ``sha256``, a hash over the
        canonical encoding of every other field. ``X_sha256`` and
        ``y_sha256`` change when the rows are reordered, even when the fold
        indices do not.

    Raises
    ------
    ValueError
        If ``estimator`` is missing for an integer or default ``cv``, if X is
        not a nonempty 2-D array, if y does not match X's rows, or if ``cv``
        produces no folds.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.model_selection import cross_val_score, split_descriptor
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.random(1000, dtype=np.float32)
    >>> model = mojolearn.Ridge(alpha=1.0)
    >>> scores = cross_val_score(model, X, y)
    >>> record = split_descriptor(X, y, estimator=model)
    """
    return _NATIVE(None, "family_msel_split_descriptor", (X, y, estimator, cv, groups, device), _NATIVE_CONTEXT)


def default_folds(y, n_splits=5, *, classifier=False, device=None):
    """The folds ``cross_val_score`` and ``cross_validate`` use for an
    integer ``cv``.

    The default folds are unshuffled and depend only on ``y`` and the fold
    count: stratified by class for a classifier, contiguous blocks of rows
    otherwise. Use this to see which rows each fold scored, or to pass the
    same folds to another library as a list of ``(train, test)`` pairs.

    Parameters
    ----------
    y : array-like of shape (n_samples,)
        Targets, in the order passed to ``cross_val_score``.
    n_splits : int, default 5
        Number of folds; at least 2 and at most the number of samples (for
        a classifier, at most the size of the largest class).
    classifier : bool, default False
        True for the stratified folds a classifier gets.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.

    Returns
    -------
    folds : list of (train, test)
        One pair of integer row-index arrays per fold, in fold order.

    Example
    -------
    >>> import numpy as np
    >>> from mojolearn.model_selection import default_folds
    >>> y = np.array([0, 1] * 50, dtype=np.int64)
    >>> folds = default_folds(y, 5, classifier=True)
    >>> len(folds)
    5
    """
    return _NATIVE(None, "family_msel_default_folds", (y, n_splits, classifier, device), _NATIVE_CONTEXT)


def cross_val_score(estimator, X, y, *, cv=None, scoring=None, groups=None,
                    n_jobs=None, error_score='raise', device=None):
    """Evaluate an estimator by cross-validation and return one score per fold.

    For each fold, a fresh clone of ``estimator`` is fit on the training rows
    and scored on the held-out rows. Folds run at once, at most ``n_jobs``
    of them. Every fold
    is checked before the first fit: each side must be nonempty, have no
    repeated rows, and not overlap the other side. A row may be held out in
    more than one fold.

    The default folds are unshuffled, so the scores depend on the order of
    the rows in X and y. Record ``split_descriptor(X, y, estimator=estimator,
    cv=cv)`` beside the scores if the run must be reproducible.

    Parameters
    ----------
    estimator : mojolearn estimator
        An unfitted estimator supported by model selection, such as
        ``Ridge``. With ``scoring=None``, it must support ``score``.
    X : array-like of shape (n_samples, n_features)
        Dense 2-D training data. Its dtype is kept; the estimator checks the
        dtypes it supports. Sparse input is not supported.
    y : array-like of shape (n_samples,)
        1-D targets matching X's rows.
    cv : int, mojolearn splitter, list, tuple or None, default None
        None means five folds. An integer gives that many unshuffled folds,
        stratified by class for a classifier with discrete labels, plain
        contiguous folds otherwise. A mojolearn splitter or a precomputed
        list or tuple of ``(train, test)`` integer-index pairs is used as
        given. Custom splitter and iterator objects are not accepted.
    scoring : str, scorer or None, default None
        None calls the fitted estimator's ``score``. A string is one of
        ``get_scorer_names()``. A scorer must come from ``get_scorer`` or
        ``make_scorer`` and return a real scalar. Loss scorers are negated
        (``'neg_mean_squared_error'``), so
        higher is always better.
    groups : array-like of shape (n_samples,), default None
        Group labels for a splitter that reads them. Passing ``groups`` with
        an integer or default ``cv`` raises ``ValueError``, because the
        default folds would ignore them.
    n_jobs : int or None, default None
        The most fits that run at once. ``None`` uses every core; ``-1``
        every core, ``-k`` every core but ``k - 1``. The results do not
        depend on it.
    error_score : 'raise', default 'raise'
        Only ``'raise'`` is supported: an error in a fit or score propagates.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs, the estimator's fits included. None uses
        this installation's device (and the estimator's own ``device``),
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. An
        estimator constructed with a different ``device`` raises ValueError,
        as do other values.

    Returns
    -------
    scores : Array of shape (n_splits,), float64
        The score of each fold, in fold order, with no aggregation.

    Notes
    -----
    Fit parameters, sample weights, ``eval_set``, precomputed kernels and
    refitting are not supported. For estimators and metrics with a
    ``numeric_mode`` parameter, select ``'identical'`` for cross-device
    identity.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.model_selection import cross_val_score
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.random(1000, dtype=np.float32)
    >>> scores = cross_val_score(mojolearn.Ridge(alpha=1.0), X, y, cv=5)
    """
    return _NATIVE(None, "family_msel_cross_val_score", (estimator, X, y, cv, scoring, groups, n_jobs, error_score, device),
                   _NATIVE_CONTEXT)


# TOMBSTONE: _prepare_folds (dead Python fold validation: cross_val_score runs family_msel_cross_val_score, bindings/msel_cv_door.mojo) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch


# TOMBSTONE: _cv_fast_defines, family_msel_fast_defines, family_msel_native, family_msel_xm (dead code: no native owner read the three context entries, and _cv_fast_defines fed only family_msel_fast_defines) deleted 2026-11-09 by cb99d1b18c; code recoverable at cb99d1b18c^.
# Restore: git apply experiments/removed/dead_code_p5_20261109.patch


# TOMBSTONE: _cv_fast_on, _native_default_cv, _CV_TRUST_FOLDS_BIT (helpers of the deleted _prepare_folds; bindings/msel_cv_door.mojo msel_fast_on / msel_native_default_cv run them) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch


# TOMBSTONE: _fit_score_fold (dead code: no caller; bindings/msel_cv_door.mojo fits and scores each fold natively) deleted 2026-11-09 by cb99d1b18c; code recoverable at cb99d1b18c^.
# Restore: git apply experiments/removed/dead_code_p5_20261109.patch


# ===========================================================================
# THE METRICS LANE'S SPLITTERS, SEARCH AND VALIDATION HELPERS
# (lane/metrics, 2026-09-27; scikit-learn 1.9 model_selection/_split.py,
# _validation.py, _search.py). Index bookkeeping is exact Python integer
# work; every random draw is a device permutation keyed by the counter RNG
# (x_metrics/split.mojo, DEVIATION 6108), so a seeded split is the same on
# every column. The splits are NOT numpy's (their shuffles are Mersenne
# Twister draws); an int random_state always gives the same splits here.
# ===========================================================================

__all__ += [
    'KFold', 'StratifiedKFold', 'GroupKFold', 'StratifiedGroupKFold', 'TimeSeriesSplit',
    'ShuffleSplit', 'StratifiedShuffleSplit', 'GroupShuffleSplit', 'LeaveOneOut', 'LeavePOut',
    'LeaveOneGroupOut', 'LeavePGroupsOut', 'RepeatedKFold', 'RepeatedStratifiedKFold',
    'PredefinedSplit', 'train_test_split', 'check_cv', 'cross_validate', 'cross_val_predict',
    'ParameterGrid', 'ParameterSampler', 'GridSearchCV', 'RandomizedSearchCV',
    'validation_curve', 'learning_curve', 'permutation_test_score', 'get_scorer', 'make_scorer',
    'get_scorer_names',
]


# ---------------------------------------------------------------- native rows
# lane/py-misc-msel (2026-09-28): the group splitters, PredefinedSplit,
# unshuffled KFold and StratifiedShuffleSplit build their rows with the core
# helpers (`encode_labels`, `fold_ids` for the per-group counts, `gather_i32`
# for a per-group table, `select_fold_i64` for each split's ascending test
# and train rows, `gather_i64` for permuted row lists) instead of one Python
# iteration per row per split. Integer bookkeeping only: the same rows in the
# same order, the same draws in the same order. Every `_test_folds` / Python
# comprehension below stays as the DEFINITION and the route taken under
# MOJOLEARN_HOTPATH=python, below _NATIVE_MIN_ROWS rows, under the fold-order
# sabotage control, or when the binary lacks a helper.

#: bytes.translate table flipping a 0/1 mask
_FLIP = bytes([1, 0]) + bytes(254)


class _Splitter:
    """sklearn's BaseCrossValidator protocol: split(X, y, groups) yields
    (train, test) Int64 index Arrays; get_n_splits."""

    # The splitters run on both devices: their constructors store `device`
    # and `split` follows it (44b842efd3, lane vdf-msel: 'cpu' beside a GPU
    # set runs msel_cpu_scope). The marker gives each splitter its row in the
    # generated device table (python/mojolearn/_device_table.py): it read "its
    # family has no CPU implementation" (no `_BINDING`), so
    # test_device_parameter expected cls(device="cpu") to raise on a GPU
    # install, and 12 splitters did not (gd-verify-view, 2026-11-25).
    _mojolearn_device = True

    def __repr__(self):
        return _NATIVE(self, "family_msel_splitter_repr", (), _NATIVE_CONTEXT)

    def get_params(self, deep=True):
        """Return the splitter's constructor parameters as a dict."""
        # The connected splitter schema preserves public-field insertion order
        # and borrowed values; the established interface ignores `deep`.
        return _PARAMS_METADATA(self, False, _PARAMS_METADATA_CONTEXT)

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays, one pair per split."""
        # every splitter builds its rows natively in its own `split` (lane
        # py-runtime-b deleted the Python `_test_folds` definitions)
        raise NotImplementedError


class _KFoldBase(_Splitter):
    def __init__(self, n_splits=5, *, shuffle=False, random_state=None, device=None):
        return _NATIVE(self, "family_msel_splitter_init", ("kfold", n_splits, shuffle, random_state, device),
                       _NATIVE_CONTEXT)

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return the number of splits, ``n_splits``."""
        return _NATIVE(self, "family_msel_n_splits", (X, y, groups), _NATIVE_CONTEXT)


class KFold(_KFoldBase):
    """K-fold cross-validator.

    Splits the rows into ``n_splits`` contiguous folds of the (optionally
    shuffled) row order; each fold is the test set once. The first
    ``n_samples % n_splits`` folds are one row larger. Follows scikit-learn's
    ``KFold``; shuffling uses mojolearn's counter-based random generator, so
    the shuffled folds differ from scikit-learn's for the same seed.

    Parameters
    ----------
    n_splits : int, default 5
        Number of folds, at least 2.
    shuffle : bool, default False
        Shuffle the rows before splitting into folds.
    random_state : int or None, default None
        Seed for the shuffle. Setting it with ``shuffle=False`` raises
        ``ValueError``, as in scikit-learn.
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import KFold
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> for train, test in KFold(n_splits=5, shuffle=True, random_state=0).split(X):
    ...     pass
    """

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays for each fold.

        Raises ``ValueError`` when ``n_splits`` exceeds the number of rows.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class StratifiedKFold(_KFoldBase):
    """Stratified k-fold cross-validator.

    Each fold keeps roughly the class proportions of ``y``. Follows
    scikit-learn's ``StratifiedKFold``: classes are taken in order of first
    appearance and allocated round-robin over the class-sorted labels. With
    ``shuffle=True`` each class's fold assignment is permuted by mojolearn's
    counter-based random generator, so shuffled folds differ from
    scikit-learn's for the same seed.

    Parameters
    ----------
    n_splits : int, default 5
        Number of folds, at least 2.
    shuffle : bool, default False
        Shuffle each class's rows before assigning folds.
    random_state : int or None, default None
        Seed for the shuffle. Setting it with ``shuffle=False`` raises
        ``ValueError``.
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import StratifiedKFold
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.integers(0, 3, 1000).astype(np.int32)
    >>> folds = list(StratifiedKFold(n_splits=5).split(X, y))
    """

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays for each fold.

        ``y`` holds the class labels. Raises ``ValueError`` when every class
        has fewer than ``n_splits`` members, and warns when the smallest
        class does.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class GroupKFold(_KFoldBase):
    """K-fold cross-validator that keeps each group in a single fold.

    Follows scikit-learn's ``GroupKFold``. Unshuffled, groups are assigned
    largest first, each to the fold with the fewest rows so far (the lowest
    fold index on a tie). Shuffled, the groups are permuted and split into
    ``n_splits`` runs of nearly equal group count.

    Parameters
    ----------
    n_splits : int, default 5
        Number of folds, at least 2 and at most the number of groups.
    shuffle : bool, default False
        Shuffle the groups before splitting.
    random_state : int or None, default None
        Seed for the shuffle (mojolearn's counter-based generator). Setting
        it with ``shuffle=False`` raises ``ValueError``.
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import GroupKFold
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> groups = rng.integers(0, 20, 1000)
    >>> folds = list(GroupKFold(n_splits=5).split(X, groups=groups))
    """

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays for each fold.

        ``groups`` is required. Raises ``ValueError`` when ``n_splits``
        exceeds the number of distinct groups.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class StratifiedGroupKFold(_KFoldBase):
    """Stratified k-fold cross-validator that keeps each group in a single fold.

    Follows scikit-learn's ``StratifiedGroupKFold``: groups are taken in
    descending order of the standard deviation of their class distribution
    (or in a shuffled order), and each goes to the fold whose class
    distribution it changes least.

    Parameters
    ----------
    n_splits : int, default 5
        Number of folds, at least 2.
    shuffle : bool, default False
        Shuffle the group order instead of sorting it.
    random_state : int or None, default None
        Seed for the shuffle (mojolearn's counter-based generator). Setting
        it with ``shuffle=False`` raises ``ValueError``.
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import StratifiedGroupKFold
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.integers(0, 2, 1000)
    >>> groups = rng.integers(0, 50, 1000)
    >>> folds = list(StratifiedGroupKFold(n_splits=5).split(X, y, groups))
    """

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays for each fold.

        ``y`` and ``groups`` are required. Raises ``ValueError`` when
        ``n_splits`` is greater than the number of members of a class.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class TimeSeriesSplit(_Splitter):
    """Time-series cross-validator with expanding training windows.

    Follows scikit-learn's ``TimeSeriesSplit``. Split ``i`` tests on a block
    of consecutive rows and trains on the rows before it, so a model never
    trains on rows that come after its test block. There is no randomness.

    Parameters
    ----------
    n_splits : int, default 5
        Number of splits, at least 2.
    max_train_size : int or None, default None
        Largest training window; older rows are dropped beyond it.
    test_size : int or None, default None
        Rows per test block. None means ``n_samples // (n_splits + 1)``.
    gap : int, default 0
        Rows left out between the end of each training window and its test
        block.
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import TimeSeriesSplit
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> folds = list(TimeSeriesSplit(n_splits=5, gap=10).split(X))
    """

    def __init__(self, n_splits=5, *, max_train_size=None, test_size=None, gap=0, device=None):
        return _NATIVE(self, "family_msel_splitter_init", ("time", n_splits, max_train_size, test_size, gap, device),
                       _NATIVE_CONTEXT)

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return the number of splits, ``n_splits``."""
        return _NATIVE(self, "family_msel_n_splits", (X, y, groups), _NATIVE_CONTEXT)

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays for each split.

        Raises ``ValueError`` when there are too few rows for ``n_splits``,
        ``test_size`` and ``gap``.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class LeaveOneOut(_Splitter):
    """Leave-one-out cross-validator.

    Each row is the test set once, with every other row as the training set.
    Follows scikit-learn's ``LeaveOneOut``.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import LeaveOneOut
    >>> X = np.random.default_rng(0).random((20, 4), dtype=np.float32)
    >>> folds = list(LeaveOneOut().split(X))
    """

    def __init__(self, *, device=None):
        return _NATIVE(self, "family_msel_splitter_init", ("device", device), _NATIVE_CONTEXT)

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return the number of rows of ``X`` (``X`` is required)."""
        return _NATIVE(self, "family_msel_n_splits", (X, y, groups), _NATIVE_CONTEXT)

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays, one per row.

        Raises ``ValueError`` when ``X`` has fewer than two rows.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class LeavePOut(_Splitter):
    """Leave-P-out cross-validator.

    Every combination of ``p`` rows is the test set once, in lexicographic
    order, with the remaining rows as the training set. Follows
    scikit-learn's ``LeavePOut``. The number of splits grows as
    ``n_samples choose p``.

    Parameters
    ----------
    p : int
        Size of each test set; must be less than the number of rows.
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import LeavePOut
    >>> X = np.random.default_rng(0).random((10, 4), dtype=np.float32)
    >>> folds = list(LeavePOut(2).split(X))
    """

    def __init__(self, p, *, device=None):
        return _NATIVE(self, "family_msel_splitter_init", ("leave_p", p, device), _NATIVE_CONTEXT)

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return ``n_samples choose p``."""
        return _NATIVE(self, "family_msel_n_splits", (X, y, groups), _NATIVE_CONTEXT)

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays for each combination.

        Raises ``ValueError`` when ``p`` is not less than the number of rows.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class LeaveOneGroupOut(_Splitter):
    """Leave-one-group-out cross-validator.

    Each distinct group is the test set once, in sorted group order, with
    the rows of every other group as the training set. Follows
    scikit-learn's ``LeaveOneGroupOut``.

    Parameters
    ----------
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import LeaveOneGroupOut
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> groups = rng.integers(0, 5, 1000)
    >>> folds = list(LeaveOneGroupOut().split(X, groups=groups))
    """

    def __init__(self, *, device=None):
        return _NATIVE(self, "family_msel_splitter_init", ("device", device), _NATIVE_CONTEXT)

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return the number of distinct values in ``groups``."""
        return _NATIVE(self, "family_msel_n_splits", (X, y, groups), _NATIVE_CONTEXT)

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays, one per group.

        Raises ``ValueError`` when ``groups`` has fewer than two distinct
        values.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class LeavePGroupsOut(_Splitter):
    """Leave-P-groups-out cross-validator.

    Every combination of ``n_groups`` distinct groups is the test set once,
    with the rows of the other groups as the training set. Follows
    scikit-learn's ``LeavePGroupsOut``.

    Parameters
    ----------
    n_groups : int
        Number of groups in each test set; must be less than the number of
        distinct groups.
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import LeavePGroupsOut
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> groups = rng.integers(0, 5, 1000)
    >>> folds = list(LeavePGroupsOut(n_groups=2).split(X, groups=groups))
    """

    def __init__(self, n_groups, *, device=None):
        return _NATIVE(self, "family_msel_splitter_init", ("leave_p_groups", n_groups, device), _NATIVE_CONTEXT)

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return ``n_distinct_groups choose n_groups``."""
        return _NATIVE(self, "family_msel_n_splits", (X, y, groups), _NATIVE_CONTEXT)

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays for each combination.

        Raises ``ValueError`` when ``n_groups`` is not less than the number
        of distinct groups.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class _Repeated:
    # Both devices, as `_Splitter` (44b842efd3): its row in the device table.
    _mojolearn_device = True

    def get_params(self, deep=True):
        """Return ``n_repeats``, ``random_state`` and ``n_splits`` as a dict."""
        return _PARAMS_METADATA(self, False, _PARAMS_METADATA_CONTEXT)

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return ``n_splits * n_repeats``."""
        return _NATIVE(self, "family_msel_n_splits", (X, y, groups), _NATIVE_CONTEXT)

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays, repeat by repeat.

        Each repeat is a shuffled run of the underlying splitter with its own
        seed derived from ``random_state``, so the whole sequence is fixed by
        ``random_state``.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class RepeatedKFold(_Repeated):
    """Repeated k-fold cross-validator.

    Runs a shuffled ``KFold`` ``n_repeats`` times, each repeat with a
    different shuffle. Follows scikit-learn's ``RepeatedKFold``; the
    shuffles come from mojolearn's counter-based random generator.

    Parameters
    ----------
    n_splits : int, default 5
        Number of folds per repeat, at least 2.
    n_repeats : int, default 10
        Number of repeats, at least 1.
    random_state : int or None, default None
        Seed that fixes every repeat's shuffle.
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import RepeatedKFold
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> folds = list(RepeatedKFold(n_splits=5, n_repeats=3, random_state=0).split(X))
    """

    def __init__(self, *, n_splits=5, n_repeats=10, random_state=None, device=None):
        return _NATIVE(self, "family_msel_splitter_init", ("repeated", n_splits, n_repeats, random_state, device),
                       _NATIVE_CONTEXT)


class RepeatedStratifiedKFold(_Repeated):
    """Repeated stratified k-fold cross-validator.

    Runs a shuffled ``StratifiedKFold`` ``n_repeats`` times, each repeat with
    a different shuffle. Follows scikit-learn's ``RepeatedStratifiedKFold``;
    the shuffles come from mojolearn's counter-based random generator.

    Parameters
    ----------
    n_splits : int, default 5
        Number of folds per repeat, at least 2.
    n_repeats : int, default 10
        Number of repeats, at least 1.
    random_state : int or None, default None
        Seed that fixes every repeat's shuffle.
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import RepeatedStratifiedKFold
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.integers(0, 2, 1000)
    >>> cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
    >>> folds = list(cv.split(X, y))
    """

    def __init__(self, *, n_splits=5, n_repeats=10, random_state=None, device=None):
        return _NATIVE(self, "family_msel_splitter_init", ("repeated", n_splits, n_repeats, random_state, device),
                       _NATIVE_CONTEXT)


class ShuffleSplit(_Splitter):
    """Random permutation cross-validator.

    Each split draws a fresh random permutation of the rows; its first
    ``n_test`` rows are the test set and the next ``n_train`` rows the
    training set. Splits may overlap. Follows scikit-learn's
    ``ShuffleSplit``; the permutations come from mojolearn's counter-based
    random generator, so the rows differ from scikit-learn's for the same
    seed.

    Parameters
    ----------
    n_splits : int, default 10
        Number of splits.
    test_size : float, int or None, default None
        A float in (0, 1) is a fraction of the rows (rounded up), an int an
        absolute count. None means the complement of ``train_size``, or 0.1
        when both are None.
    train_size : float, int or None, default None
        A float in (0, 1) is a fraction of the rows (rounded down), an int an
        absolute count. None means the complement of ``test_size``.
    random_state : int or None, default None
        Seed for the permutations.
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import ShuffleSplit
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> folds = list(ShuffleSplit(n_splits=5, test_size=0.2, random_state=0).split(X))
    """
    _default_test_size = 0.1

    def __init__(self, n_splits=10, *, test_size=None, train_size=None, random_state=None, device=None):
        return _NATIVE(self, "family_msel_splitter_init", ("shuffle", n_splits, test_size, train_size, random_state, device),
                       _NATIVE_CONTEXT)

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return the number of splits, ``n_splits``."""
        return _NATIVE(self, "family_msel_n_splits", (X, y, groups), _NATIVE_CONTEXT)

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays for each split.

        Raises ``ValueError`` for sizes out of range or summing to more than
        the number of rows.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class GroupShuffleSplit(ShuffleSplit):
    """Shuffle-split cross-validator over groups.

    Works like ``ShuffleSplit`` on the sorted distinct groups, and every row
    follows its group, so a group is never split between train and test.
    ``test_size`` and ``train_size`` count groups, not rows. Follows
    scikit-learn's ``GroupShuffleSplit``.

    Parameters
    ----------
    n_splits : int, default 10
        Number of splits.
    test_size : float, int or None, default None
        Fraction or number of groups in the test set. None means the
        complement of ``train_size``, or 0.2 when both are None.
    train_size : float, int or None, default None
        Fraction or number of groups in the training set. None means the
        complement of ``test_size``.
    random_state : int or None, default None
        Seed for the permutations (mojolearn's counter-based generator).
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import GroupShuffleSplit
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> groups = rng.integers(0, 50, 1000)
    >>> cv = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=0)
    >>> folds = list(cv.split(X, groups=groups))
    """
    _default_test_size = 0.2

    def split(self, X, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays for each split.

        ``groups`` is required.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class StratifiedShuffleSplit(ShuffleSplit):
    """Stratified random-permutation cross-validator.

    Each split keeps roughly the class proportions of ``y`` in both the
    training and the test set. Follows scikit-learn's
    ``StratifiedShuffleSplit``: each class's rows are permuted and the
    per-class train and test counts are scikit-learn's approximate mode of
    the class proportions; the training and test rows are then shuffled. The
    permutations come from mojolearn's counter-based random generator.

    Parameters
    ----------
    n_splits : int, default 10
        Number of splits.
    test_size : float, int or None, default None
        Fraction or number of rows in the test set. None means the
        complement of ``train_size``, or 0.1 when both are None.
    train_size : float, int or None, default None
        Fraction or number of rows in the training set. None means the
        complement of ``test_size``.
    random_state : int or None, default None
        Seed for the permutations.
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import StratifiedShuffleSplit
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.integers(0, 3, 1000)
    >>> cv = StratifiedShuffleSplit(n_splits=5, test_size=0.2, random_state=0)
    >>> folds = list(cv.split(X, y))
    """

    # Maintainer note (moved from the class docstring): n_i and t_i come
    # from the exact-integer approximate mode (`CounterRng.approximate_modes`,
    # x_metrics/split.mojo).
    def split(self, X, y, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays for each split.

        ``y`` is required. Raises ``ValueError`` when a class has a single
        member, or when the training or test set is smaller than the number
        of classes.
        """
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class PredefinedSplit(_Splitter):
    """Cross-validator with user-defined folds.

    ``test_fold[i]`` is the fold in which row ``i`` is tested; a value of -1
    keeps that row in every training set and never tests it. Folds are
    yielded in sorted order of their values. Follows scikit-learn's
    ``PredefinedSplit``.

    Parameters
    ----------
    test_fold : array-like of int, shape (n_samples,)
        The fold of each row, or -1.
    device : {None, 'gpu', 'cpu'}, default None
        Where ``split`` and ``get_n_splits`` run. None uses this
        installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU
        installation. Other values raise ValueError.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import PredefinedSplit
    >>> cv = PredefinedSplit(np.array([0, 1, -1, 1, 0]))
    >>> folds = list(cv.split())
    """

    def __init__(self, test_fold, *, device=None):
        return _NATIVE(self, "family_msel_splitter_init", ("predefined", test_fold, device), _NATIVE_CONTEXT)

    def get_n_splits(self, X=None, y=None, groups=None):
        """Return the number of distinct fold values other than -1."""
        return _NATIVE(self, "family_msel_n_splits", (X, y, groups), _NATIVE_CONTEXT)

    def split(self, X=None, y=None, groups=None):
        """Yield ``(train, test)`` int64 row-index arrays for each fold."""
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


class _IterableCV(_Splitter):
    def __init__(self, cv):
        return _NATIVE(self, "family_msel_splitter_init", ("iterable", cv), _NATIVE_CONTEXT)

    def get_n_splits(self, X=None, y=None, groups=None):
        return _NATIVE(self, "family_msel_n_splits", (X, y, groups), _NATIVE_CONTEXT)

    def split(self, X=None, y=None, groups=None):
        return _NATIVE(self, "family_msel_split", (X, y, groups), _NATIVE_CONTEXT)


def check_cv(cv=5, y=None, *, classifier=False, shuffle=False, random_state=None, device=None):
    """Turn a ``cv`` argument into a splitter.

    Follows scikit-learn's ``check_cv``. An integer (or None, meaning 5)
    becomes ``StratifiedKFold`` when ``classifier`` is true and ``y`` holds
    discrete labels (strings, or integer-valued finite numbers), and
    ``KFold`` otherwise. A mojolearn splitter is returned as is, and a list
    or tuple of ``(train, test)`` index pairs is wrapped in a splitter that
    yields those pairs.

    Parameters
    ----------
    cv : int, mojolearn splitter, list, tuple or None, default 5
        The cross-validation strategy. Precomputed folds must be a list or
        tuple of integer-index pairs; custom splitter and iterator objects
        are not accepted.
    y : array-like of shape (n_samples,), default None
        Targets, read only to decide whether to stratify.
    classifier : bool, default False
        Whether the estimator is a classifier.
    shuffle : bool, default False
        Passed to the ``KFold`` or ``StratifiedKFold`` built from an integer.
    random_state : int or None, default None
        Seed for that splitter, used only when ``shuffle`` is true.
    device : {None, 'gpu', 'cpu'}, default None
        Where the label check runs; a splitter built here keeps it for its
        ``split``. None uses this installation's device, 'cpu' runs on the
        CPU and 'gpu' requires a GPU installation. Other values raise
        ValueError.

    Returns
    -------
    splitter
        An object with ``split(X, y, groups)`` and ``get_n_splits``.

    Raises
    ------
    ValueError
        If the requested number of folds is invalid.
    TypeError
        If ``cv`` is not an integer, mojolearn splitter, list, tuple or None.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import check_cv
    >>> y = np.random.default_rng(0).integers(0, 2, 1000)
    >>> cv = check_cv(5, y, classifier=True)
    """
    return _NATIVE(None, "family_msel_check_cv", (cv, y, classifier, shuffle, random_state, device), _NATIVE_CONTEXT)


def train_test_split(*arrays, test_size=None, train_size=None, random_state=None, shuffle=True,
                     stratify=None, device=None):
    """Split arrays into random train and test subsets.

    Follows scikit-learn's ``train_test_split``. With ``shuffle=True`` the
    rows are chosen by one ``ShuffleSplit`` draw (or ``StratifiedShuffleSplit``
    when ``stratify`` is given) from mojolearn's counter-based random
    generator, so the rows differ from scikit-learn's for the same seed.
    With ``shuffle=False`` the leading rows are the training set and the
    rows after them the test set.

    Parameters
    ----------
    *arrays : sequence of array-likes
        Arrays or lists with the same number of rows. Buffer arrays are
        returned as mojolearn ``Array`` objects, lists as lists.
    test_size : float, int or None, default None
        Fraction (rounded up) or number of rows in the test set. None means
        the complement of ``train_size``, or 0.25 when both are None.
    train_size : float, int or None, default None
        Fraction (rounded down) or number of rows in the training set. None
        means the complement of ``test_size``.
    random_state : int or None, default None
        Seed for the shuffle.
    shuffle : bool, default True
        Whether to shuffle before splitting.
    stratify : array-like or None, default None
        Class labels to stratify by. Requires ``shuffle=True``; with
        ``shuffle=False`` it raises ``ValueError``.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device,
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. Other
        values raise ValueError.

    Returns
    -------
    splitting : list
        Two pieces per input, in scikit-learn's order:
        ``X_train, X_test, y_train, y_test, ...``.

    Raises
    ------
    ValueError
        If no array is given, the arrays have different numbers of rows, or
        the sizes are out of range.

    Examples
    --------
    >>> import numpy as np
    >>> from mojolearn.model_selection import train_test_split
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.random(1000, dtype=np.float32)
    >>> X_train, X_test, y_train, y_test = train_test_split(
    ...     X, y, test_size=0.2, random_state=0)
    """
    return _NATIVE(None, "family_msel_train_test_split",
                   (arrays, test_size, train_size, random_state, shuffle, stratify, device), _NATIVE_CONTEXT)


# ---------------------------------------------------------------- fold rows
# cpu-gpu-cleanup c-metrics-prep: lane metrics-apple3's opt-in
# switch routes (fold-row cache, shared scorer predictions,
# native cross_val_predict / learning_curve / first-seen codes) were never
# run; the switch and the routes are deleted and every call takes its
# definition.


# ---------------------------------------------------------------- scorers


class _Scorer:
    def __init__(self, score_func, sign, kwargs, response_method, name):
        self._score_func = score_func
        self._sign = sign
        self._kwargs = kwargs
        self._response_method = response_method
        self._name = name

    def __repr__(self):
        return _NATIVE(self, "family_msel_scorer_repr", (), _NATIVE_CONTEXT)

    def __call__(self, estimator, X, y, sample_weight=None, *, _memo=None):
        return _NATIVE(self, "family_msel_scorer_call", (estimator, X, y, sample_weight, _memo), _NATIVE_CONTEXT)


# scikit-learn's `_get_response_values` hands a binary classifier's positive column to every predict_proba
# scorer; the D^2 probability scorers too (lane mf-score8)
_BINARY_PROBA = {'roc_auc', 'average_precision', 'neg_brier_score', 'neg_log_loss', 'top_k_accuracy',
                 'd2_log_loss_score', 'd2_brier_score', 'roc_auc_ovr', 'roc_auc_ovo', 'roc_auc_ovr_weighted',
                 'roc_auc_ovo_weighted'}


# TOMBSTONE: _proba_column1 (dead code: no caller; the native scorer reads column 1 itself) deleted 2026-11-09 by cb99d1b18c; code recoverable at cb99d1b18c^.
# Restore: git apply experiments/removed/dead_code_p5_20261109.patch


def make_scorer(score_func, *, response_method='predict', greater_is_better=True, **kwargs):
    """Make a scorer from a supported mojolearn metric function.

    Follows scikit-learn's ``make_scorer``. The scorer is called as
    ``scorer(estimator, X, y)``: it gets predictions from the estimator's
    response method and returns ``score_func(y, predictions, **kwargs)`` as a
    float, negated when ``greater_is_better=False``.

    Parameters
    ----------
    score_func : mojolearn metric function
        A supported function from ``mojolearn.metrics`` with signature
        ``score_func(y_true, y_pred, **kwargs)``. Custom metric functions
        and callable objects are not accepted.
    response_method : str or tuple of str, default 'predict'
        Estimator method that produces the predictions. A tuple is tried in
        order and the first method the estimator has is used.
    greater_is_better : bool, default True
        False for a loss; the scorer then returns the negated value.
    **kwargs
        Extra keyword arguments passed to ``score_func``.

    Returns
    -------
    scorer : callable
        A scorer accepted by mojolearn's model-selection functions.

    Examples
    --------
    >>> from mojolearn import metrics
    >>> from mojolearn.model_selection import make_scorer
    >>> scorer = make_scorer(metrics.mean_absolute_error, greater_is_better=False)
    """
    return _NATIVE(None, "family_msel_make_scorer", (score_func, response_method, greater_is_better, kwargs),
                   _NATIVE_CONTEXT)


def _scorer_table():
    # glue: the fixed scorer table, built once at import (below) and read
    # natively by `get_scorer` and `get_scorer_names`.
    from . import _metrics_impl as m
    # the two scorer metrics `mojolearn.metrics` does not re-export, named
    # (python/mojolearn/_metrics_classification.py), not read off the door
    from ._metrics_classification import positive_likelihood_ratio, negative_likelihood_ratio
    def s(fn, sign=1, rm='predict', name=None, **kw):
        return _Scorer(fn, sign, kw, rm, name)
    t = {
        'accuracy': s(m.accuracy_score), 'balanced_accuracy': s(m.balanced_accuracy_score),
        'top_k_accuracy': s(m.top_k_accuracy_score, rm=('decision_function', 'predict_proba')),
        'average_precision': s(m.average_precision_score, rm=('decision_function', 'predict_proba'),
                               name='average_precision'),
        'neg_brier_score': s(m.brier_score_loss, -1, 'predict_proba', 'neg_brier_score'),
        'f1': s(m.f1_score), 'neg_log_loss': s(m.log_loss, -1, 'predict_proba', 'neg_log_loss'),
        'precision': s(m.precision_score), 'recall': s(m.recall_score), 'jaccard': s(m.jaccard_score),
        'roc_auc': s(m.roc_auc_score, rm=('decision_function', 'predict_proba'), name='roc_auc'),
        'roc_auc_ovr': s(m.roc_auc_score, rm='predict_proba', multi_class='ovr'),
        'roc_auc_ovo': s(m.roc_auc_score, rm='predict_proba', multi_class='ovo'),
        'roc_auc_ovr_weighted': s(m.roc_auc_score, rm='predict_proba', multi_class='ovr', average='weighted'),
        'roc_auc_ovo_weighted': s(m.roc_auc_score, rm='predict_proba', multi_class='ovo', average='weighted'),
        'matthews_corrcoef': s(m.matthews_corrcoef),
        'explained_variance': s(m.explained_variance_score), 'r2': s(m.r2_score),
        # scikit-learn 1.9's names (lane mf-score8): 'neg_max_error' (1.9 has no 'max_error'), the D^2
        # probability scorers and the likelihood-ratio scorers
        'neg_max_error': s(m.max_error, -1), 'neg_median_absolute_error': s(m.median_absolute_error, -1),
        'd2_log_loss_score': s(m.d2_log_loss_score, rm='predict_proba'),
        'd2_brier_score': s(m.d2_brier_score, rm='predict_proba'),
        'positive_likelihood_ratio': s(positive_likelihood_ratio),
        'neg_negative_likelihood_ratio': s(negative_likelihood_ratio, -1),
        'neg_mean_absolute_error': s(m.mean_absolute_error, -1),
        'neg_mean_absolute_percentage_error': s(m.mean_absolute_percentage_error, -1),
        'neg_mean_squared_error': s(m.mean_squared_error, -1),
        'neg_mean_squared_log_error': s(m.mean_squared_log_error, -1),
        'neg_root_mean_squared_error': s(m.root_mean_squared_error, -1),
        'neg_root_mean_squared_log_error': s(m.root_mean_squared_log_error, -1),
        'neg_mean_poisson_deviance': s(m.mean_poisson_deviance, -1),
        'neg_mean_gamma_deviance': s(m.mean_gamma_deviance, -1),
        'd2_absolute_error_score': s(m.d2_absolute_error_score),
        'adjusted_rand_score': s(m.adjusted_rand_score), 'rand_score': s(m.rand_score),
        'homogeneity_score': s(m.homogeneity_score), 'completeness_score': s(m.completeness_score),
        'v_measure_score': s(m.v_measure_score), 'mutual_info_score': s(m.mutual_info_score),
        'adjusted_mutual_info_score': s(m.adjusted_mutual_info_score),
        'normalized_mutual_info_score': s(m.normalized_mutual_info_score),
        'fowlkes_mallows_score': s(m.fowlkes_mallows_score),
    }
    for base, fn in (('precision', m.precision_score), ('recall', m.recall_score), ('f1', m.f1_score),  # glue: scorer table over the scorer names
                     ('jaccard', m.jaccard_score)):
        for avg in ('macro', 'micro', 'weighted'):  # glue: scorer table over the scorer names
            t[f'{base}_{avg}'] = s(fn, average=avg)
    for name, sc in t.items():  # glue: scorer table over the scorer names
        sc._name = sc._name or name
    return t


def get_scorer_names():
    """Return the sorted list of scorer names that ``get_scorer`` accepts.

    The names are scikit-learn's, computed with ``mojolearn.metrics``. The
    multilabel ``'samples'`` averages (for example ``'f1_samples'``) are not
    available.

    Examples
    --------
    >>> from mojolearn.model_selection import get_scorer_names
    >>> 'neg_mean_squared_error' in get_scorer_names()
    True
    """
    return _NATIVE(None, "family_msel_scorer_names", (), _NATIVE_CONTEXT)


def get_scorer(scoring):
    """Return the scorer for a scoring argument.

    Follows scikit-learn's ``get_scorer``.

    Parameters
    ----------
    scoring : str, scorer or None
        A name from ``get_scorer_names()``, a scorer returned by
        ``get_scorer`` or ``make_scorer`` (returned as is), or None
        (returned as is, meaning the estimator's own ``score``).

    Returns
    -------
    scorer : callable or None

    Raises
    ------
    ValueError
        If ``scoring`` is an unknown name.
    TypeError
        If ``scoring`` is a custom callable or another unsupported object.

    Examples
    --------
    >>> from mojolearn.model_selection import get_scorer
    >>> scorer = get_scorer('r2')
    """
    return _NATIVE(None, "family_msel_get_scorer", (scoring,), _NATIVE_CONTEXT)


# ---------------------------------------------------------------- validation


def cross_validate(estimator, X, y=None, *, groups=None, scoring=None, cv=None, n_jobs=None,
                   return_train_score=False, return_estimator=False, return_indices=False,
                   error_score=float('nan'), device=None):
    """Evaluate one or more scores by cross-validation, with fit and score times.

    Follows scikit-learn's ``cross_validate``. For each fold, a fresh clone
    of ``estimator`` is fit on the training rows and scored on the held-out
    rows. Folds run at once, at most ``n_jobs`` of them.

    Parameters
    ----------
    estimator : mojolearn estimator
        An unfitted estimator supported by model selection, such as ``Ridge``.
    X : array-like of shape (n_samples, n_features)
        Training data.
    y : array-like of shape (n_samples,), default None
        Targets; None for unsupervised estimators.
    groups : array-like of shape (n_samples,), default None
        Group labels for a splitter that reads them.
    scoring : str, scorer, list, tuple, set, dict or None, default None
        None uses the estimator's ``score``. A name from ``get_scorer_names()``
        or a scorer from ``get_scorer`` or ``make_scorer`` gives one score,
        stored as ``test_score``. A list, tuple or set of names, or a dict
        mapping names to scorer names or scorer objects, gives several, stored as
        ``test_<name>``.
    cv : int, mojolearn splitter, list, tuple or None, default None
        As in ``check_cv``: None means five folds, stratified for a
        classifier.
    n_jobs : int or None, default None
        The most fits that run at once. ``None`` uses every core; ``-1``
        every core, ``-k`` every core but ``k - 1``. The results do not
        depend on it.
    return_train_score : bool, default False
        Also score each fold's training rows (``train_<name>``).
    return_estimator : bool, default False
        Also return the fitted estimator of each fold.
    return_indices : bool, default False
        Also return each fold's train and test indices.
    error_score : 'raise' or float, default nan
        ``'raise'`` propagates a fit or scoring error; a number is recorded
        as the fold's score instead (every score of a failed fit, the one
        score that failed otherwise).
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs, the estimator's fits included. None uses
        this installation's device (and the estimator's own ``device``),
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. An
        estimator constructed with a different ``device`` raises ValueError,
        as do other values.

    Returns
    -------
    results : dict
        ``fit_time``, ``score_time`` (wall-clock seconds) and the score
        arrays, each a float64 ``Array`` of shape (n_splits,); plus
        ``estimator`` (a list) and ``indices`` (``{'train': [...], 'test':
        [...]}``) when requested.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.model_selection import cross_validate
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.random(1000, dtype=np.float32)
    >>> res = cross_validate(mojolearn.Ridge(alpha=1.0), X, y, cv=5,
    ...                      scoring=['r2', 'neg_mean_squared_error'])
    """
    return _NATIVE(None, "family_msel_cross_validate",
                   (estimator, X, y, groups, scoring, cv, n_jobs, return_train_score, return_estimator,
                    return_indices, error_score, device), _NATIVE_CONTEXT)


def cross_val_predict(estimator, X, y=None, *, groups=None, cv=None, n_jobs=None, method='predict',
                      device=None):
    """Return each row's prediction from the fold that held it out.

    Follows scikit-learn's ``cross_val_predict``. For each fold, a fresh
    clone of ``estimator`` is fit on the training rows and its ``method`` is
    called on the held-out rows; the predictions are put back in row order.
    The folds must hold out every row exactly once, otherwise ``ValueError``
    is raised.

    Parameters
    ----------
    estimator : mojolearn estimator
        An unfitted estimator supported by model selection that provides
        the requested prediction method.
    X : array-like of shape (n_samples, n_features)
        Training data.
    y : array-like of shape (n_samples,), default None
        Targets.
    groups : array-like of shape (n_samples,), default None
        Group labels for a splitter that reads them.
    cv : int, mojolearn splitter, list, tuple or None, default None
        As in ``check_cv``: None means five folds, stratified for a
        classifier.
    n_jobs : int or None, default None
        The most fits that run at once. ``None`` uses every core; ``-1``
        every core, ``-k`` every core but ``k - 1``. The results do not
        depend on it.
    method : str, default 'predict'
        Estimator method to call, for example ``'predict_proba'``.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs, the estimator's fits included. None uses
        this installation's device (and the estimator's own ``device``),
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. An
        estimator constructed with a different ``device`` raises ValueError,
        as do other values.

    Returns
    -------
    predictions : Array or list
        Shape (n_samples,) or (n_samples, ...) for numeric predictions:
        int64 when every fold returns 1-D integer predictions, float64
        otherwise. Predictions that are not numbers (string labels) come
        back as a list.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.model_selection import cross_val_predict
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.random(1000, dtype=np.float32)
    >>> pred = cross_val_predict(mojolearn.Ridge(alpha=1.0), X, y, cv=5)
    """
    return _NATIVE(None, "family_msel_cross_val_predict", (estimator, X, y, groups, cv, n_jobs, method, device),
                   _NATIVE_CONTEXT)


class ParameterGrid:
    """Grid of parameter combinations, iterated as dicts.

    Follows scikit-learn's ``ParameterGrid``: every combination of each
    dict's values, with keys in sorted order, and the dicts in list order.
    Supports ``len()`` and indexing.

    Parameters
    ----------
    param_grid : dict or list of dicts
        Maps each parameter name to a nonempty collection of candidate
        values, such as a list, tuple or supported buffer array. Custom
        iterator objects are not accepted. An empty collection raises
        ``ValueError``.

    Examples
    --------
    >>> from mojolearn.model_selection import ParameterGrid
    >>> list(ParameterGrid({'alpha': [0.1, 1.0], 'fit_intercept': [True, False]}))[0]
    {'alpha': 0.1, 'fit_intercept': True}
    """

    def __init__(self, param_grid):
        return _NATIVE(self, "family_msel_grid_init", (param_grid,), _NATIVE_CONTEXT)

    def __iter__(self):
        return _NATIVE(self, "family_msel_grid_iter", (), _NATIVE_CONTEXT)

    def __len__(self):
        return _NATIVE(self, "family_msel_grid_len", (), _NATIVE_CONTEXT)

    def __getitem__(self, ind):
        return _NATIVE(self, "family_msel_grid_item", (ind,), _NATIVE_CONTEXT)


class ParameterSampler:
    """Random sample of parameter combinations, iterated as dicts.

    Follows scikit-learn's ``ParameterSampler`` for lists of values: the
    combinations are sampled without replacement, as a random permutation of
    the full grid drawn by mojolearn's counter-based random generator. When
    the grid has fewer than ``n_iter`` combinations, a warning is issued and
    every combination is returned.

    Parameters
    ----------
    param_distributions : dict or list of dicts
        Maps each parameter name to a list of candidate values. Sampling
        selects from those values; scipy.stats distributions and custom
        distribution callbacks are not accepted.
    n_iter : int
        Number of combinations to sample.
    random_state : int or None, default None
        Seed for the sampling.

    Examples
    --------
    >>> from mojolearn.model_selection import ParameterSampler
    >>> params = list(ParameterSampler({'alpha': [0.01, 0.1, 1.0, 10.0]},
    ...                                n_iter=2, random_state=0))
    """

    # Maintainer note: scipy.stats distributions are refused because their
    # draws are numpy's (x_metrics/split.mojo DEVIATION 6108).

    def __init__(self, param_distributions, n_iter, *, random_state=None):
        return _NATIVE(self, "family_msel_sampler_init", (param_distributions, n_iter, random_state), _NATIVE_CONTEXT)

    def __iter__(self):
        return _NATIVE(self, "family_msel_sampler_iter", (), _NATIVE_CONTEXT)

    def __len__(self):
        return _NATIVE(self, "family_msel_sampler_len", (), _NATIVE_CONTEXT)


class _BaseSearch:
    _estimator_type = None
    # The search runs on both devices: its scorers and its member calls take
    # their compiled modules by the member's device, and its fold rows follow
    # its own `device`. `mojolearn.check(search, X)` builds the search on the
    # other device with its members moved there too (the default twin of the
    # check moves `estimator` and hands `best_estimator_` over).
    _mojolearn_device = True

    def __init__(self, estimator, *, scoring=None, n_jobs=None, refit=True, cv=None, verbose=0,
                 pre_dispatch='2*n_jobs', error_score=float('nan'), return_train_score=False, device=None):
        # `device` is the search's own (its fold rows); it is the last
        # constructor argument and is checked natively before anything is
        # stored. A member estimator keeps its own `device`.
        return _NATIVE(self, "family_msel_search_init", (estimator, scoring, n_jobs, refit, cv, verbose,
                       pre_dispatch, error_score, return_train_score, device), _NATIVE_CONTEXT)

    @property
    def _estimator_type(self):
        return _NATIVE(self, "family_msel_search_estimator_type", (), _NATIVE_CONTEXT)

    @property
    def digest_(self):
        """The hash of this fitted search, as one lower-case hex string.

        It covers what the search chose (``best_params_``, ``best_index_``,
        ``n_splits_``) and, when the search refitted, the digest of
        ``best_estimator_``, which gives the answers. The record of the
        candidates (``cv_results_``, ``best_score_``) is in
        `training_digest_`. In `identical` mode the same search on the same
        data has the same `digest_` on every supported device. It is
        computed each time it is read.

        Raises
        ------
        AttributeError
            If the search is not fitted, or runs in `fast` mode.
        """
        return _digest_read(self)

    @property
    def training_digest_(self):
        """The hash of how this search was fitted (its record: ``cv_results_`` and ``best_score_``), as one
        lower-case hex string, separate from `digest_`. It is computed each
        time it is read.

        Raises
        ------
        AttributeError
            If it is not fitted, or runs in `fast` mode.
        """
        return _digest_read(self, _DIGEST_TRAINING_ARGUMENTS)

    def get_params(self, deep=False):
        """Return the search's constructor parameters as a dict."""
        return _NATIVE(self, "family_msel_search_get_params", (deep,), _NATIVE_CONTEXT)

    def set_params(self, **params):
        """Set constructor parameters by name and return ``self``."""
        return _NATIVE(self, "family_msel_search_set_params", (params,), _NATIVE_CONTEXT)

    def fit(self, X, y=None, *, groups=None):
        """Cross-validate every candidate and, with ``refit``, fit the best one.

        The folds are drawn once and every candidate is scored on the same
        folds. Each candidate and fold is fit at once, at most ``n_jobs``
        fits together.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,), default None
            Targets.
        groups : array-like of shape (n_samples,), default None
            Group labels for a splitter that reads them.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If there are no candidates, or if ``scoring`` names several
            metrics and ``refit`` is neither False, one of their names, nor a
            callable.
        """
        return _NATIVE(self, "family_msel_search_fit", (X, y, groups), _NATIVE_CONTEXT)

    def check(self, X, *, method=None, fit=None):
        """Run the search's best estimator on the GPU and on the CPU, print
        both sides' reports and whether their answers are the same bits.

        A fitted search answers ``predict`` and ``transform`` with
        ``best_estimator_``, so this is that estimator's own check: the same
        fitted model answers ``X`` on each device, in ``identical`` mode only.

        Parameters
        ----------
        X : array-like
            The rows to answer for.
        method : str, optional
            The method to check, for example ``'predict'`` or ``'transform'``.
            Default: ``predict`` when the best estimator has it, else
            ``transform``.
        fit : tuple, optional
            Arguments for ``fit``. When given, the search is fitted first.

        Returns
        -------
        dict
            The result of ``mojolearn.check(search.best_estimator_, X)``.
            ``ran`` is False, with a ``reason``, when nothing was compared.
        """
        # The check modules load here, on the first call only. A search holds
        # a member estimator: the member keeps its own `device`, and its check
        # builds its other side on the other device in this process
        # (`_check_both.on_device`). No saved model, no child process.
        from ._verify_check import check, format_check
        if fit is not None:
            self.fit(*fit)
        best = object.__getattribute__(self, "__dict__").get("best_estimator_")
        if best is None:
            result = dict(ran=False, estimator=type(self).__name__, method=method,
                          reason="the search was initialized with refit=False or is not fitted, "
                                 "so there is no fitted estimator to check")
        else:
            result = check(best, X, method=method)
        print(format_check(result))
        return result

    # The delegations and `score` are one native call each
    # (bindings/model_selection_native_door.mojo): the refit check, then the
    # best estimator's own method (or the search's scorer) on X.
    def predict(self, X):
        """Call ``predict`` on ``best_estimator_``."""
        return _NATIVE(self, "family_msel_delegate", ("predict", X), _NATIVE_CONTEXT)

    def predict_proba(self, X):
        """Call ``predict_proba`` on ``best_estimator_``."""
        return _NATIVE(self, "family_msel_delegate", ("predict_proba", X), _NATIVE_CONTEXT)

    def decision_function(self, X):
        """Call ``decision_function`` on ``best_estimator_``."""
        return _NATIVE(self, "family_msel_delegate", ("decision_function", X), _NATIVE_CONTEXT)

    def transform(self, X):
        """Call ``transform`` on ``best_estimator_``."""
        return _NATIVE(self, "family_msel_delegate", ("transform", X), _NATIVE_CONTEXT)

    def score(self, X, y=None):
        """Score ``best_estimator_`` on X and y with the search's scorer.

        With several metrics, the metric named by ``refit`` is used.
        """
        return _NATIVE(self, "family_msel_search_score", (X, y), _NATIVE_CONTEXT)

    def vendor_used(self):
        """Return the vendor of the compiled binary ``best_estimator_`` answers with.

        Returns
        -------
        str
            ``'cpu'`` when the best estimator runs on the CPU, else the vendor
            of this installation's GPU binaries.
        """
        return _NATIVE(self, "family_msel_search_vendor_used", (), _NATIVE_CONTEXT)

    def numeric_mode_used(self):
        """Return the numeric mode of the compiled binary ``best_estimator_`` answers with.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            best estimator uses, not from the argument it was given.
        """
        return _NATIVE(self, "family_msel_search_numeric_mode_used", (), _NATIVE_CONTEXT)

    @property
    def classes_(self):
        """The class labels of ``best_estimator_``."""
        return _NATIVE(self, "family_msel_search_classes", (), _NATIVE_CONTEXT)


class GridSearchCV(_BaseSearch):
    """Exhaustive search over a parameter grid by cross-validation.

    Follows scikit-learn's ``GridSearchCV``. Every combination in
    ``ParameterGrid(param_grid)`` is cross-validated on the same folds, one
    fit at a time. With ``refit``, the best combination is then fit on all
    of X and y, and ``predict``, ``predict_proba``, ``decision_function``,
    ``transform`` and ``score`` call that fitted estimator when it supports
    the requested operation.

    Parameters
    ----------
    estimator : mojolearn estimator
        An unfitted estimator supported by model selection, such as ``Ridge``.
    param_grid : dict or list of dicts
        Parameter names mapped to lists of values.
    scoring : str, scorer, list, tuple, set, dict or None, default None
        As in ``cross_validate``. None uses the estimator's ``score``.
    n_jobs : int or None, default None
        The most fits that run at once. ``None`` uses every core; ``-1``
        every core, ``-k`` every core but ``k - 1``. The results do not
        depend on it.
    refit : bool or str, default True
        True refits the best candidate on all the data after single-metric
        scoring; False skips refitting. With several metrics, supply the
        name of the metric that selects the best candidate, or False.
        Custom refit callbacks are not accepted.
    cv : int, mojolearn splitter, list, tuple or None, default None
        As in ``check_cv``: None means five folds, stratified for a
        classifier.
    verbose : int, default 0
        Accepted for compatibility; nothing is printed.
    pre_dispatch : str, default '2*n_jobs'
        Accepted for compatibility; not used.
    error_score : 'raise' or float, default nan
        ``'raise'`` propagates a fit or scoring error; a number is recorded
        as the fold's score instead (every score of a failed fit, the one
        score that failed otherwise).
    return_train_score : bool, default False
        Also record training scores (``mean_train_score``).

    Attributes
    ----------
    cv_results_ : dict
        ``params``, ``param_<name>``, ``split<i>_test_score``,
        ``mean_test_score``, ``std_test_score`` and ``rank_test_score`` (1 is
        best); with several metrics each score key ends in ``_<metric>``.
    best_index_ : int
        Index of the best candidate in ``cv_results_``. With several metrics,
        set only when ``refit`` names the selection metric.
    best_score_ : float
        Mean cross-validated score of the best candidate. With several
        metrics, set only when ``refit`` names the selection metric.
    best_params_ : dict
        Parameters of the best candidate. With several metrics, set only
        when ``refit`` names the selection metric.
    best_estimator_ : mojolearn estimator
        The best candidate refit on the whole data (only with ``refit``).
    scorer_ : scorer or dict
        The scorer(s) used (only with ``refit``).
    n_splits_ : int
        Number of cross-validation splits.
    multimetric_ : bool
        Whether several metrics were scored.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.model_selection import GridSearchCV
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.random(1000, dtype=np.float32)
    >>> search = GridSearchCV(mojolearn.Ridge(), {'alpha': [0.1, 1.0, 10.0]}, cv=5)
    >>> search = search.fit(X, y)
    >>> best = search.best_params_
    """
    # The search META member kind (core/ensemble_member.mojo META_SEARCH_*): its base decides classifier or regressor.
    _mojolearn_member = (39, 10)

    def __init__(self, estimator, param_grid, *, scoring=None, n_jobs=None, refit=True, cv=None, verbose=0,
                 pre_dispatch='2*n_jobs', error_score=float('nan'), return_train_score=False, device=None):
        return _NATIVE(self, "family_msel_search_init", (estimator, param_grid, scoring, n_jobs, refit, cv,
                       verbose, pre_dispatch, error_score, return_train_score, device), _NATIVE_CONTEXT)

    def _candidates(self):
        return ParameterGrid(self.param_grid)


class RandomizedSearchCV(_BaseSearch):
    """Randomized search over parameter lists by cross-validation.

    Follows scikit-learn's ``RandomizedSearchCV`` for lists of values:
    ``n_iter`` combinations are sampled without replacement by
    ``ParameterSampler`` and each is cross-validated on the same folds, one
    fit at a time. Sampling uses the supplied candidate values; scipy.stats
    distributions and custom distribution callbacks are not accepted. Fitting,
    refitting, the result attributes and the prediction methods are as in
    ``GridSearchCV``.

    Parameters
    ----------
    estimator : mojolearn estimator
        An unfitted estimator supported by model selection, such as ``Ridge``.
    param_distributions : dict or list of dicts
        Parameter names mapped to lists of values.
    n_iter : int, default 10
        Number of combinations to try.
    scoring : str, scorer, list, tuple, set, dict or None, default None
        As in ``cross_validate``.
    n_jobs : int or None, default None
        The most fits that run at once. ``None`` uses every core; ``-1``
        every core, ``-k`` every core but ``k - 1``. The results do not
        depend on it.
    refit : bool or str, default True
        As in ``GridSearchCV``.
    cv : int, mojolearn splitter, list, tuple or None, default None
        As in ``check_cv``.
    verbose : int, default 0
        Accepted for compatibility; nothing is printed.
    pre_dispatch : str, default '2*n_jobs'
        Accepted for compatibility; not used.
    random_state : int or None, default None
        Seed for the sampling (mojolearn's counter-based generator).
    error_score : 'raise' or float, default nan
        As in ``GridSearchCV``.
    return_train_score : bool, default False
        Also record training scores.

    Attributes
    ----------
    cv_results_, best_index_, best_score_, best_params_, best_estimator_, scorer_, n_splits_, multimetric_
        As in ``GridSearchCV``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.model_selection import RandomizedSearchCV
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.random(1000, dtype=np.float32)
    >>> search = RandomizedSearchCV(mojolearn.Ridge(), {'alpha': [0.01, 0.1, 1.0, 10.0]},
    ...                             n_iter=2, random_state=0).fit(X, y)
    """
    # The search META member kind (core/ensemble_member.mojo META_SEARCH_*): its base decides classifier or regressor.
    _mojolearn_member = (39, 10)

    def __init__(self, estimator, param_distributions, *, n_iter=10, scoring=None, n_jobs=None, refit=True,
                 cv=None, verbose=0, pre_dispatch='2*n_jobs', random_state=None, error_score=float('nan'),
                 return_train_score=False, device=None):
        return _NATIVE(self, "family_msel_search_init", (estimator, param_distributions, n_iter, scoring,
                       n_jobs, refit, cv, verbose, pre_dispatch, random_state, error_score,
                       return_train_score, device), _NATIVE_CONTEXT)

    def _candidates(self):
        return ParameterSampler(self.param_distributions, self.n_iter, random_state=self.random_state)


def validation_curve(estimator, X, y, *, param_name, param_range, groups=None, cv=None, scoring=None,
                     n_jobs=None, error_score=float('nan'), device=None):
    """Training and test scores for each value of one parameter.

    Follows scikit-learn's ``validation_curve``. For each value in
    ``param_range``, the estimator with that parameter set is
    cross-validated on the same folds, one fit at a time.

    Parameters
    ----------
    estimator : mojolearn estimator
        An unfitted estimator supported by model selection, such as ``Ridge``.
    X : array-like of shape (n_samples, n_features)
        Training data.
    y : array-like of shape (n_samples,)
        Targets.
    param_name : str
        Name of the parameter to vary.
    param_range : sequence
        Values of the parameter.
    groups : array-like of shape (n_samples,), default None
        Group labels for a splitter that reads them.
    cv : int, mojolearn splitter, list, tuple or None, default None
        As in ``check_cv``.
    scoring : str, scorer or None, default None
        As in ``cross_val_score``.
    n_jobs : int or None, default None
        The most fits that run at once. ``None`` uses every core; ``-1``
        every core, ``-k`` every core but ``k - 1``. The results do not
        depend on it.
    error_score : 'raise' or float, default nan
        ``'raise'`` propagates a fit or scoring error; a number is recorded
        instead.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs, the estimator's fits included. None uses
        this installation's device (and the estimator's own ``device``),
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. An
        estimator constructed with a different ``device`` raises ValueError,
        as do other values.

    Returns
    -------
    train_scores : Array of shape (len(param_range), n_splits), float64
    test_scores : Array of shape (len(param_range), n_splits), float64

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.model_selection import validation_curve
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.random(1000, dtype=np.float32)
    >>> train, test = validation_curve(mojolearn.Ridge(), X, y, param_name='alpha',
    ...                                param_range=[0.1, 1.0, 10.0], cv=5)
    """
    return _NATIVE(None, "family_msel_validation_curve",
                   (estimator, X, y, param_name, param_range, groups, cv, scoring, n_jobs, error_score, device),
                   _NATIVE_CONTEXT)


def learning_curve(estimator, X, y, *, groups=None, train_sizes=(0.1, 0.325, 0.55, 0.775, 1.0), cv=None,
                   scoring=None, n_jobs=None, shuffle=False, random_state=None, error_score=float('nan'),
                   return_times=False, device=None):
    """Training and test scores for growing training-set sizes.

    Follows scikit-learn's ``learning_curve``, without
    ``exploit_incremental_learning``. For each size and fold, a fresh clone
    is fit on the first ``size`` training rows of that fold and scored on
    those rows and on the fold's test rows. Fits run one at a time.

    Parameters
    ----------
    estimator : mojolearn estimator
        An unfitted estimator supported by model selection, such as ``Ridge``.
    X : array-like of shape (n_samples, n_features)
        Training data.
    y : array-like of shape (n_samples,)
        Targets.
    groups : array-like of shape (n_samples,), default None
        Group labels for a splitter that reads them.
    train_sizes : sequence of float or int, default (0.1, 0.325, 0.55, 0.775, 1.0)
        Floats are fractions of the smallest training fold (rounded down),
        ints are row counts. Each must resolve to between 1 and the smallest
        training fold's size, or ``ValueError`` is raised. Duplicates are
        dropped and the sizes sorted.
    cv : int, mojolearn splitter, list, tuple or None, default None
        As in ``check_cv``.
    scoring : str, scorer or None, default None
        As in ``cross_val_score``.
    n_jobs : int or None, default None
        The most fits that run at once. ``None`` uses every core; ``-1``
        every core, ``-k`` every core but ``k - 1``. The results do not
        depend on it.
    shuffle : bool, default False
        Shuffle each fold's training rows once before taking the prefixes.
    random_state : int or None, default None
        Seed for the shuffle (mojolearn's counter-based generator).
    error_score : 'raise' or float, default nan
        ``'raise'`` propagates a fit or scoring error; a number is recorded
        as the training and test scores of a failed fit, or as the one score
        that failed, instead.
    return_times : bool, default False
        Also return fit and score times.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs, the estimator's fits included. None uses
        this installation's device (and the estimator's own ``device``),
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. An
        estimator constructed with a different ``device`` raises ValueError,
        as do other values.

    Returns
    -------
    train_sizes_abs : Array of shape (n_sizes,), int64
        The training-set sizes used.
    train_scores : Array of shape (n_sizes, n_splits), float64
    test_scores : Array of shape (n_sizes, n_splits), float64
    fit_times : Array of shape (n_sizes, n_splits), float64
        Wall-clock seconds; only with ``return_times=True``.
    score_times : Array of shape (n_sizes, n_splits), float64
        Wall-clock seconds; only with ``return_times=True``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.model_selection import learning_curve
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.random(1000, dtype=np.float32)
    >>> sizes, train, test = learning_curve(mojolearn.Ridge(), X, y, cv=5)
    """
    return _NATIVE(None, "family_msel_learning_curve",
                   (estimator, X, y, groups, train_sizes, cv, scoring, n_jobs, shuffle, random_state, error_score,
                    return_times, device), _NATIVE_CONTEXT)


def permutation_test_score(estimator, X, y, *, groups=None, cv=None, n_permutations=100, n_jobs=None,
                           random_state=0, verbose=0, scoring=None, fit_params=None, params=None, device=None):
    """Test the significance of a cross-validated score by permuting y.

    Follows scikit-learn's ``permutation_test_score``. The mean
    cross-validated score on the real targets is compared with the mean
    scores after ``n_permutations`` random permutations of ``y`` (within
    each group when ``groups`` is given). The permutations come from
    mojolearn's counter-based random generator.

    Parameters
    ----------
    estimator : mojolearn estimator
        An unfitted estimator supported by model selection, such as ``Ridge``.
    X : array-like of shape (n_samples, n_features)
        Training data.
    y : array-like of shape (n_samples,)
        Targets.
    groups : array-like of shape (n_samples,), default None
        Permute ``y`` only within each group; also passed to the splitter.
    cv : int, mojolearn splitter, list, tuple or None, default None
        As in ``check_cv``.
    n_permutations : int, default 100
        Number of permutations.
    n_jobs : int or None, default None
        The most fits that run at once. ``None`` uses every core; ``-1``
        every core, ``-k`` every core but ``k - 1``. The results do not
        depend on it.
    random_state : int or None, default 0
        Seed for the permutations.
    verbose : int, default 0
        Accepted for compatibility; nothing is printed.
    scoring : str, scorer or None, default None
        As in ``cross_val_score``.
    fit_params, params : dict or None, default None
        Accepted for compatibility; not passed to ``fit``.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs, the estimator's fits included. None uses
        this installation's device (and the estimator's own ``device``),
        'cpu' runs on the CPU and 'gpu' requires a GPU installation. An
        estimator constructed with a different ``device`` raises ValueError,
        as do other values.

    Returns
    -------
    score : float
        Mean cross-validated score on the real targets.
    permutation_scores : Array of shape (n_permutations,), float64
        Mean score for each permutation.
    pvalue : float
        ``(C + 1) / (n_permutations + 1)``, where ``C`` is the number of
        permutation scores greater than or equal to ``score``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> from mojolearn.model_selection import permutation_test_score
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.random(1000, dtype=np.float32)
    >>> score, perm_scores, pvalue = permutation_test_score(
    ...     mojolearn.Ridge(), X, y, cv=5, n_permutations=20)
    """
    return _NATIVE(None, "family_msel_permutation_test_score",
                   (estimator, X, y, groups, cv, n_permutations, n_jobs, random_state, verbose, scoring, fit_params,
                    params, device), _NATIVE_CONTEXT)


# Import-time connection; constructing and sizing DeviceRows each hand off once.
# The rows door may already be connected by the estimator hub (lane
# py-tables-1); this adds the resident row store's keys either way.
from ._native_arena_rows import connect_resident as _connect_arena_rows
_connect_arena_rows()

# The compiled family owner (bindings/model_selection_native_door.mojo), connected
# once at import, with the fixed tables it reads: the scorer table, the
# scorer class `make_scorer` fills (family_msel_real/_integral removed 2026-11-15: no reader).
from . import _native_family_bridge  # noqa: E402
from . import _native_model_selection_bridge  # noqa: E402
_NATIVE, _NATIVE_CONTEXT = _native_model_selection_bridge.connect()
_native_family_bridge.tables(family_msel_scorers=_scorer_table(), family_msel_scorer_class=_Scorer)
# glue: the x_trees image every search, cross-validation tool and RFE runs its META entry on
# (providers/python/member_ensemble_boundary_door.mojo `_msel_x_trees` -> `_trees_key`), connected once
# here: its entry tables of both modes and the process default mode. Before (lane w3f3-a), the door
# imported `_expansion_trees` on the first search through an importlib connection that never existed, so
# `cross_val_score(Ridge(), ...)` in a fresh process raised ImportError. The tree family is not loaded.
from . import _backend as _msel_backend, _native_trees_bridge  # noqa: E402
_native_family_bridge.tables(family_msel_x_trees=dict(
    trees_bindings={mode: {"_mojolearn_x_trees": table}  # glue: the two numeric modes, once at import
                    for mode, table in _native_trees_bridge.x_trees_tables().items()},
    backend_fields=vars(_msel_backend)))
# glue: the fixed tables of the native splitters, cross-validation and
# search (bindings/msel_*.mojo), connected once: the model_selection
# classes the owner builds and dispatches on, the base binding helper
# resolver (`_native`: binding acquisition), the x_metrics binding resolver,
# dtype code tables, the resident row
# store's compiled door and the family door itself (for the lazy per-split
# iterators).
from ._array import _NATIVE_CODE as _ARRAY_CODE, _REDUCE_INTEGRAL  # noqa: E402
from ._labels import _NATIVE_ENCODE  # noqa: E402
_native_family_bridge.tables(
    family_msel_classes=dict(
        KFold=KFold, StratifiedKFold=StratifiedKFold, GroupKFold=GroupKFold,
        StratifiedGroupKFold=StratifiedGroupKFold, TimeSeriesSplit=TimeSeriesSplit, LeaveOneOut=LeaveOneOut,
        LeavePOut=LeavePOut, LeaveOneGroupOut=LeaveOneGroupOut, LeavePGroupsOut=LeavePGroupsOut,
        _Repeated=_Repeated, RepeatedKFold=RepeatedKFold, RepeatedStratifiedKFold=RepeatedStratifiedKFold,
        ShuffleSplit=ShuffleSplit, GroupShuffleSplit=GroupShuffleSplit,
        StratifiedShuffleSplit=StratifiedShuffleSplit, PredefinedSplit=PredefinedSplit, _IterableCV=_IterableCV,
        ParameterGrid=ParameterGrid, ParameterSampler=ParameterSampler, GridSearchCV=GridSearchCV,
        RandomizedSearchCV=RandomizedSearchCV, Array=_Array),
    family_msel_miss=object(),
    family_msel_codes=dict(_MSEL_CODE),
    family_msel_native_code=dict(_ARRAY_CODE), family_msel_reduce_integral=_REDUCE_INTEGRAL,
    family_msel_native_encode=frozenset(_NATIVE_ENCODE),
    # family_msel_resident_class / family_msel_resident_call: removed (audit AMS, wave 6): the doors' resident rows
    # call the resident door's typed lifecycle (bindings/msel_common_door.mojo `MselResident`), no `_Resident`.
    family_msel_resident_context=_RESIDENT_CONTEXT, family_msel_door=_NATIVE,
    family_msel_splitters=(KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold, TimeSeriesSplit, LeaveOneOut,
                           LeavePOut, LeaveOneGroupOut, LeavePGroupsOut, RepeatedKFold, RepeatedStratifiedKFold,
                           ShuffleSplit, GroupShuffleSplit, StratifiedShuffleSplit, PredefinedSplit, _IterableCV),
    family_msel_schema=_SPLIT_DESCRIPTOR_SCHEMA, family_msel_arena_io=_arena_io)

from ._native_msel_inputs import connect as _connect_msel_inputs  # noqa: E402
_connect_msel_inputs(_NATIVE_CONTEXT, _RESIDENT_CONTEXT)
# The scorers' metric plans, connected by the estimator hub's pass when this
# module is loaded (`_native_msel_dispatch.connect`, through this name): this
# module names the connector, so the metric functions it reaches are charged to
# the lanes that import model selection, not to every estimator (lane hub-reach-2).
from ._native_msel_scorers import connect as _connect_msel_scorers  # noqa: E402
