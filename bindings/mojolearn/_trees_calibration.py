# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CalibratedClassifierCV (bindings/trees_public_meta_door.mojo).

Its public name is held by `_expansion_trees.py` (and `calibration.py`),
which imports this module and registers it with the native owner;
`_trees_common.py` holds the meta-estimator bases and the owner.
"""
from ._trees_common import _TREES, _TREES_CONTEXT, _OP, _MetaClassifierScore, _TreesWrapperBase

# ------------------------------------------------------------- Calibration
# Reference: scikit-learn `sklearn/calibration.py` (CalibratedClassifierCV.fit
# :300 -- ensemble=True: one (member, calibrators) pair per fold; False:
# cross_val_predict scores, one calibrator set, the member refitted on all
# rows --, _fit_calibrator :650 one calibrator per class, OvR; _CalibratedClassifier
# .predict_proba :720 -- binary: [1 - p, p]; multiclass: normalised, a zero
# row uniform --, _sigmoid_calibration :800, IsotonicRegression(out_of_bounds
# ='clip')). Scores are decision_function, else predict_proba (its class-1
# column when binary). DEVIATIONS: Platt's minimiser is Newton with
# backtracking (xtrees/ops.mojo platt_fit) on sklearn's objective, not
# L-BFGS; the default estimator is this library's LinearSVC as sklearn's.
#: CalibratedClassifierCV's per-class epilogue runs in xtrees (strided
#: calibrators, native columns and 0/1 targets); the Python reference route
#: (an [fb] arm no install reached: every x_trees binding carries the strided
#: entries) is deleted (lane apple-fast-py2mojo-trees).
#: The x_prep one-program CalibratedClassifierCV(GaussianNB) fit
#: (MOJOLEARN_CALIB_GNB_FOLDS, FAST + Apple) was assembled by the prep
#: family's Python program builder; the native owner takes the reference
#: route (bindings/trees_public_meta_door.mojo, header note).

class CalibratedClassifierCV(_MetaClassifierScore, _TreesWrapperBase):
    """Calibrate a classifier's probabilities with cross-validation.

    Follows scikit-learn's ``CalibratedClassifierCV``. The calibrator reads the
    estimator's ``decision_function``, else its ``predict_proba`` (the positive
    column for a binary problem), and fits one calibrator per class
    (one-vs-rest): Platt's sigmoid or isotonic regression (clipped outside the
    fitted range). Multiclass probabilities are normalized per row; a row of
    zeros becomes uniform.

    Differs from scikit-learn: Platt's sigmoid minimizes scikit-learn's
    objective with Newton steps and a backtracking line search instead of
    L-BFGS, so its parameters can differ in the last digits.

    Parameters
    ----------
    estimator : estimator, default None
        The mojolearn classifier to calibrate; it is cloned, never fitted in
        place. None uses ``LinearSVC()``, as scikit-learn does.
        Must be a mojolearn estimator; any other estimator raises ``NotImplementedError``.
    method : {"sigmoid", "isotonic"}, default "sigmoid"
        Platt's sigmoid or isotonic regression. Any other value raises
        ``ValueError``.
    cv : int, splitter or iterable of (train, test), default None
        An int is the number of unshuffled stratified folds (``>= 2``); None
        means 5. A splitter from ``mojolearn.model_selection`` or a list of
        (train, test) index pairs is used as given; with ``ensemble=False`` their test sets must
        cover every row exactly once, else ``ValueError``.
    n_jobs : int or None, default None
        The most folds fitted at once. ``None`` uses every core; ``-1`` every
        core, ``-k`` every core but ``k - 1``. The result does not depend on it.
    ensemble : bool, default True
        True: one (classifier, calibrators) pair per fold, the classifier fitted
        on the fold's training rows and calibrated on its test rows;
        ``predict_proba`` averages the pairs. False: one set of calibrators fitted
        on the out-of-fold scores, and the classifier refitted on all rows.
        Values other than True or False raise ``NotImplementedError``.

    device : {None, "gpu", "cpu"}, default=None
        Where the ensemble and its estimators are fitted and predict. None
        uses this installation's device, ``"cpu"`` runs on the CPU and ``"gpu"``
        requires a GPU installation. Other values raise ``ValueError``. Each
        estimator's own ``device`` must be None or the same value.

    Attributes
    ----------
    calibrated_classifiers_ : list
        One (fitted classifier, calibrators) pair per fold, or a single pair
        when ``ensemble=False``. The classifiers are fitted on integer class
        codes.
    classes_ : array
        The class labels seen in ``fit``, sorted.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] + 0.2 * rng.random(1000) > 0.6).astype(np.int32)
    >>> model = mojolearn.CalibratedClassifierCV(mojolearn.GaussianNB(), cv=3).fit(X, y)
    >>> model.predict_proba(X[:5]).shape
    (5, 2)
    """
    #: Lane vdf-meta4: fit takes a model-selection fold (`_arena_io.DeviceRows`)
    #: and reads it out of its base, the cv folds composed inside it and the
    #: fold members taking their rows on the device
    #: (bindings/trees_public_meta_door.mojo `_calibrated_fit`, `_cal_native`).
    _mojolearn_device_rows = True
    _estimator_type = "classifier"
    # The META member kind (core/ensemble_member.mojo, THE UNIT KINDS; lane mf-meta3b): this class as a member
    # of another meta-estimator, a search, a calibration or an imputer (family 39 = Ensemble).
    _mojolearn_member = (39, 5)

    def __init__(self, estimator=None, *, method="sigmoid", cv=None, n_jobs=None, ensemble=True):
        # Stored as given; `_validate_params` checks them at fit (scikit-learn's convention).
        self.estimator = estimator
        self.method = method
        self.cv = cv
        self.n_jobs = n_jobs
        self.ensemble = ensemble

    def fit(self, X, y):
        """Fit the classifier and its calibrators over the cross-validation folds.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Training data, converted to float32.
        y : array of shape (n_samples,)
            Class labels; fewer than two classes raise ``ValueError``.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            When ``cv`` asks for more folds than some class has members.
        """
        return _TREES(self, _OP.trees_public_meta_fit, (X, y, None), _TREES_CONTEXT)

    def predict_proba(self, X):
        """Calibrated class probabilities.

        With ``ensemble=True`` the average of every fold's calibrated
        probabilities.

        Returns
        -------
        array of shape (n_samples, n_classes)
        """
        return _TREES(self, _OP.trees_public_meta_predict_proba, (X,), _TREES_CONTEXT)

    def predict(self, X):
        """Predict the class with the highest calibrated probability.

        Returns
        -------
        array of shape (n_samples,)
            Labels from ``classes_``.
        """
        return _TREES(self, _OP.trees_public_meta_predict, (X,), _TREES_CONTEXT)


# glue: once at import. The trees door holds this class's public name,
# registers it with the native owner and runs the family's class
# connections; imported first, this module imports it, and it imports every
# tree algorithm module (this one included).
# The meta-estimators' native owner (bindings/trees_public_meta_door.mojo):
# the class's schema, once at import.
from . import _native_trees_bridge  # noqa: E402
_native_trees_bridge.register_meta(CalibratedClassifierCV, "calibrated")
# The default members this part's native owner reads
# (`native_estimator_defaults`: Ridge, LogisticRegression, LinearSVC), built by
# the estimator hub's pass after every constructor is connected
# (`_native_msel_prep.connect_estimator_defaults`, entered once per process).
# Entered here, by the part that reads them, not by the tree door (lane
# untangle-loads, 2026-12-02): through the door every tree lane reached the
# linear model and SVM modules.
from ._families import after_constructors as _after_constructors  # noqa: E402
from ._native_msel_prep import connect_estimator_defaults as _connect_estimator_defaults  # noqa: E402
_after_constructors(_connect_estimator_defaults)
del _after_constructors, _connect_estimator_defaults
from . import _expansion_trees  # noqa: E402,F401
