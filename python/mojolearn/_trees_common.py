# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The tree expansion's shared part: the forest classes the trees build on,
the saved-model and tree-ensemble native owners (`_ARCHIVE`, `_TREES` and
their contexts), the operation codes, and the bases and score holders the
ensemble, meta-estimator and explainer modules share.

`_expansion_trees.py` is the door that holds the public names and registers
the ensembles and meta-estimators with the native owner; each algorithm's
classes live in their own module (`_trees_<algorithm>.py`).
"""
# glue: once at import. The classes defined below keep
# `mojolearn._expansion_trees` as their module, as when they were defined in
# that file: pickles, the device table rows, `_native_*` recipe keys and the
# generated API pages all name them there.
globals()["__name__"] = __package__ + "._expansion_trees"
import weakref

from . import _mojolearn_rf, _mojolearn_x_trees  # noqa: F401  the bindings this door resolves; name NO other (lane_select counts > 3 as a registry)
from ._array import Array
from ._mode import NumericModeMixin, available_if
from ._class_weights import _trees_x_bind  # noqa: F401  re-exported: callers import it from this door
from ._mode import _connect_native_init
from ._forest_protocol import forest_estimator
from .extratrees import ExtraTreesRegressor, ExtraTreesClassifier as _ET_CLS
from .randomforest import (
    RandomForestClassifier, RandomForestRegressor,
    _MODEL_FORMATS as _RF_MODEL_FORMATS, _SAVE_SCHEMA as _RF_SAVE_SCHEMA,
)
from . import _digest_fields, _native_archive_bridge, _native_trees_bridge

# The compiled saved-model owner, connected once at import: a tree's `save`
# is one native call.
_ARCHIVE, _ARCHIVE_CONTEXT = _native_archive_bridge.connect()
# The compiled tree-ensemble owner: a DecisionTree*'s `fit`, `predict` and
# `predict_proba` are one native call each (bindings/trees_public_forest_door.mojo;
# splitter='random' grows one extra-trees tree there).
_TREES, _TREES_CONTEXT = _native_trees_bridge.connect()
# Lane ne1-h-labels: operations pass as integer codes from the one native
# table (bindings/native_operation_codes.mojo), read once at import.
from ._native_ops import codes as _operation_codes  # noqa: E402
_OP = _operation_codes()
# Bagging member publication (`estimators_`) takes the bag's run context from the
# trees door (bindings/trees_bagging_members_native_pack.mojo); this module is no
# longer registered for a by-name read of `_TREES_CONTEXT`.


# lane/apple-fast-trees-ensembles (2026-10-02): the Apple FAST switches of
# this module are BUILD-TIME defines of the x_trees binding (`-D
# MOJOLEARN_TE_<NAME>_OFF` turns one off; providers/python/xtrees_api_pyapi_door.mojo `x_trees_fast_switches` is the bit
# set the FAST + Apple build fills, 0 in every other build), read through
# the binding once per fit: no env read. IDENTICAL (the default) runs the
# code above and below them unchanged. Each is ON by default in the FAST +
# Apple build since the M3 A/B (providers/python/xtrees_api_pyapi_door.mojo XTREES_FAST_SWITCHES):
#   MOJOLEARN_TE_NATIVE_SPLITS  the cv fold bookkeeping of Stacking /
#     CalibratedClassifierCV, OneVsRest's targets and MultiOutputClassifier's
#     label columns leave their Python row loops (`_trees_native_folds`;
#     the native meta-estimator owner, bindings/trees_public_meta_door.mojo);
#   MOJOLEARN_TE_ADA_SESSION_SHARE  the AdaBoost members' data session (every
#     build opens it) lets later members reuse the first member's quantile
#     tables (may move bits: a quality gate, not a digest).
# TOMBSTONE: MOJOLEARN_TE_ADA_SESSION_OFF / MOJOLEARN_IDN_ADA_SESSION_OFF (bits 2 and 128, escapes from the AdaBoost
# data session) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ADA_SESSION_OFF.patch
_TE_NATIVE_SPLITS = 1
_TE_ADA_SESSION_SHARE = 4
#   MOJOLEARN_KSHAP_FAST_BATCH (lane apple-fast-gap-kapprox2; M3 kernel-shap
#     istella 27,011 -> 15,325 ms, same rel_error): Kernel/Permutation SHAP reuse one host buffer for
#     the synthetic rows across chunks and KernelExplainer solves many rows
#     per launch sweep (`x_trees_kshap_means` + `x_trees_kshap_solve_ey`).
_KSHAP_FAST_BATCH = 8
#   MOJOLEARN_AGN_IDN_SYN_POOL (lane idn-shap-pca; an IDENTICAL build's
#     default): Kernel/Permutation
#     SHAP hand every chunk the same host buffer for the synthetic rows (the
#     device side builds them in one pooled buffer). Moves no bit.
_AGN_IDN_SYN_POOL = 16
# TOMBSTONE: MOJOLEARN_KSHAP_FAST_OVERLAP (DROPPED-noise: kernel-shap istella neutral, verdicts batch 6) deleted 2026-10-09
# on lane/owed-deletions-D1 (next chunk's synthetic rows + download overlapped with the model); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_KSHAP_FAST_OVERLAP.patch; record in docs/TOMBSTONES.md.
#   MOJOLEARN_PSHAP_DELTA (FAST Apple default; _OFF rollback): the
#     PermutationExplainer model runs only on the synthetic rows that differ
#     from the previous coalition's (`x_trees_pshap_dsynth` +
#     `x_trees_pshap_dvalues`); see xtrees/agnostic_device.mojo.
_PSHAP_DELTA = 32
# TOMBSTONE: MOJOLEARN_PSHAP_FAST_OVERLAP (DROPPED-slower: permutation-shap taxi +26.6%, verdicts batch 6) deleted 2026-10-09
# on lane/owed-deletions-D1 (next chunk's delta rows + download overlapped with the model); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_PSHAP_FAST_OVERLAP.patch; record in docs/TOMBSTONES.md.


class _TreesEnsembleBase(NumericModeMixin):
    """The lane's binding (`_bind()`) and its row/column helpers."""
    _BINDING = "_mojolearn_x_trees"

    # TOMBSTONE: _indices / _gather / _gather_codes / _gather_vec / _acc_cols / _acc / _scale (no
    # caller: bindings/trees_public_boost_door.mojo owns the bagging and boosting gathers) deleted
    # 2026-11-15 by lane py-buffer; code recoverable at 8579360a2e.


class _BoostClassifierScore:
    """The bagged and boosted classifiers' `score`: one native call (the native
    predict and the native accuracy).
    Each owner binds these functions into its own namespace (`name = Holder.name`)
    instead of inheriting them: the native integrity checks walk every class's
    ancestry on each call, so an extra base would add work to every call."""

    def score(self, X, y, sample_weight=None):
        """Mean accuracy of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True labels.
        sample_weight : array-like of shape (n_samples,), default None
            Sample weights.

        Returns
        -------
        float
            Fraction of samples predicted correctly (weighted when
            ``sample_weight`` is given).
        """
        return _TREES(self, _OP.trees_public_boost_score, (X, y, sample_weight), _TREES_CONTEXT)


class _BoostRegressorScore:
    """The bagged and boosted regressors' `score`: one native call (the native
    predict and the native R^2).
    Each owner binds these functions into its own namespace (`name = Holder.name`)
    instead of inheriting them: the native integrity checks walk every class's
    ancestry on each call, so an extra base would add work to every call."""

    def score(self, X, y, sample_weight=None):
        """Coefficient of determination R^2 of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True targets.
        sample_weight : array-like of shape (n_samples,), default None
            Sample weights.

        Returns
        -------
        float
            R^2; 1.0 is a perfect fit.
        """
        return _TREES(self, _OP.trees_public_boost_score, (X, y, sample_weight), _TREES_CONTEXT)




# ------------------------------------------------------ wrappers: helpers


class _FitTransformMixin:
    """scikit-learn's `TransformerMixin.fit_transform` for the ensembles
    with a `transform` (voting and stacking)."""

    def fit_transform(self, X, y=None, **fit_params):
        """Fit, then return ``transform(X)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Targets.
        **fit_params
            Passed to ``fit`` (``sample_weight``).

        Returns
        -------
        array of shape (n_samples, n_output_features), float64
            The transformed training data.
        """
        return _TREES(self, _OP.trees_public_meta_fit_transform, (X, y, fit_params), _TREES_CONTEXT)


class _MetaClassifierScore:
    """The meta-classifiers' `score`: one native call (the native predict
    and the native accuracy)."""

    def score(self, X, y, sample_weight=None):
        """Mean accuracy of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True labels.
        sample_weight : array-like of shape (n_samples,), default None
            Sample weights.

        Returns
        -------
        float
            Fraction of samples predicted correctly (weighted when
            ``sample_weight`` is given).
        """
        return _TREES(self, _OP.trees_public_meta_score, (X, y, sample_weight), _TREES_CONTEXT)


class _MetaRegressorScore:
    """The meta-regressors' `score`: one native call (the native predict
    and the native R^2)."""

    def score(self, X, y, sample_weight=None):
        """Coefficient of determination R^2 of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,) or (n_samples, n_outputs)
            True targets.
        sample_weight : array-like of shape (n_samples,), default None
            Sample weights.

        Returns
        -------
        float
            R^2, averaged uniformly over outputs; 1.0 is a perfect fit.
        """
        return _TREES(self, _OP.trees_public_meta_score, (X, y, sample_weight), _TREES_CONTEXT)


class _TreesWrapperBase(_TreesEnsembleBase):
    """The meta-estimators' base: each public method is one call into
    bindings/trees_public_meta_door.mojo (operations `trees_meta_*`), which
    fits and queries the members through their own public methods."""
    #: Takes `device=` (lane vdf-meta): every operation runs in the estimator's
    #: run context (its device route, bindings/trees_route_boundary_door.mojo)
    #: and the members follow the ensemble's device
    #: (bindings/trees_meta_device_door.mojo); the check builds the other side
    #: as the same estimator on the other device, in this process.
    _mojolearn_device = True
    vendor_used = _native_trees_bridge.device_vendor_used


