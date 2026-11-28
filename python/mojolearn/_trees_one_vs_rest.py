# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""OneVsRestClassifier (bindings/trees_public_meta_door.mojo).

Its public name is held by `_expansion_trees.py` (and `multiclass.py`),
which imports this module and registers it with the native owner;
`_trees_common.py` holds the meta-estimator bases and the owner.
"""
from ._trees_common import _TREES, _TREES_CONTEXT, _OP, _MetaClassifierScore, _TreesWrapperBase

# --------------------------------------------------------------- OneVsRest
# Reference: scikit-learn `sklearn/multiclass.py` OneVsRestClassifier (fit
# :330, one binary clone per class -- a single one for two classes --;
# predict :420 argmax of decision_function, else of predict_proba[:, 1];
# predict_proba :470 each class's positive probability, rows normalised in
# the multiclass case). DEVIATION: a row whose scores sum to 0 is uniform,
# where sklearn divides 0 / 0.
class OneVsRestClassifier(_MetaClassifierScore, _TreesWrapperBase):
    """Multiclass classification with one binary classifier per class.

    Follows scikit-learn's ``OneVsRestClassifier``: ``fit`` trains one clone of
    ``estimator`` per class (that class against the rest), or a single clone
    when there are two classes. ``predict`` takes the class whose clone scores
    highest, using ``decision_function`` when the estimator has one, else the
    positive-class column of ``predict_proba``. The classes fit one after
    another.

    Differs from scikit-learn: in ``predict_proba``, a row whose per-class
    probabilities are all 0 gets uniform probabilities (scikit-learn divides
    0 by 0).

    Parameters
    ----------
    estimator : estimator
        A mojolearn binary classifier; it is cloned, never fitted in place.
        Must be a mojolearn estimator; any other estimator raises ``NotImplementedError``.
    n_jobs : int or None, default None
        The most members fitted at the same time. None and -1 use every
        core; the results do not depend on it.
    verbose : int, default 0
        Only 0 is accepted; any other value raises ``NotImplementedError``.

    device : {None, "gpu", "cpu"}, default=None
        Where the ensemble and its estimators are fitted and predict. None
        uses this installation's device, ``"cpu"`` runs on the CPU and ``"gpu"``
        requires a GPU installation. Other values raise ``ValueError``. Each
        estimator's own ``device`` must be None or the same value.

    Attributes
    ----------
    estimators_ : list
        The fitted clones, one per class (one in total for two classes).
    classes_ : array
        The class labels seen in ``fit``, sorted.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (3 * X[:, 0]).astype(np.int32)
    >>> model = mojolearn.OneVsRestClassifier(mojolearn.LogisticRegression()).fit(X, y)
    >>> model.predict_proba(X[:5]).shape
    (5, 3)
    """
    #: Lane vdf-meta3: fit takes a model-selection fold (`_arena_io.DeviceRows`)
    #: and reads it out of its base, the members taking the fold's rows on the
    #: device (bindings/trees_public_meta_door.mojo `_meta_x_fit`); the other
    #: methods admit its rows as any X.
    _mojolearn_device_rows = True
    _estimator_type = "classifier"
    # The META member kind (core/ensemble_member.mojo, THE UNIT KINDS; lane mf-meta3b): this class as a member
    # of another meta-estimator, a search, a calibration or an imputer (family 39 = Ensemble).
    _mojolearn_member = (39, 4)

    def __init__(self, estimator, *, n_jobs=None, verbose=0):
        # Stored as given; `_validate_params` checks them at fit (scikit-learn's convention).
        self.estimator = estimator
        self.n_jobs = n_jobs
        self.verbose = verbose

    def fit(self, X, y):
        """Fit one binary clone per class.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Training data, converted to float32.
        y : array of shape (n_samples,)
            Class labels; fewer than two classes raise ``ValueError``.

        Returns
        -------
        self
        """
        return _TREES(self, _OP.trees_public_meta_fit, (X, y, None), _TREES_CONTEXT)

    def predict(self, X):
        """Predict the class whose binary classifier scores highest.

        Returns
        -------
        array of shape (n_samples,)
            Labels from ``classes_``.
        """
        return _TREES(self, _OP.trees_public_meta_predict, (X,), _TREES_CONTEXT)

    def predict_proba(self, X):
        """Class probabilities.

        Each class's positive-class probability from its clone, with every row
        normalized to sum to 1 when there are more than two classes. For two
        classes the rows are ``(1 - p, p)``.

        Returns
        -------
        array of shape (n_samples, n_classes), float64
        """
        return _TREES(self, _OP.trees_public_meta_predict_proba, (X,), _TREES_CONTEXT)


# glue: once at import. The trees door holds this class's public name,
# registers it with the native owner and runs the family's class
# connections; imported first, this module imports it, and it imports every
# tree algorithm module (this one included).
# The meta-estimators' native owner (bindings/trees_public_meta_door.mojo):
# the class's schema, once at import.
from . import _native_trees_bridge  # noqa: E402
_native_trees_bridge.register_meta(OneVsRestClassifier, "ovr")
from . import _expansion_trees  # noqa: E402,F401
