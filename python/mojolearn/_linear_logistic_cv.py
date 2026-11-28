# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LogisticRegressionCV (x_linear/logcv.mojo). LogisticRegression itself is
the classical estimator of `linear_model.py`.

Its public name is held by `_expansion_linear.py`, which imports this module;
`_linear_common.py` holds the mixins and the native owner.
"""
# glue: once at import: the class keeps `mojolearn._expansion_linear` as its
# module (`_linear_common`).
globals()["__name__"] = __package__ + "._expansion_linear"
from ._mode import NumericModeMixin
from ._linear_common import _BINDING, _LinearClassifierMixin, _XL_CALL, _XL_CONTEXT

# ---------------------------------------------------- LogisticRegressionCV
# Reference: scikit-learn sklearn/linear_model/_logistic.py; kernel
# x_linear/logcv.mojo (L-BFGS on their LinearModelLoss objective).


class LogisticRegressionCV(_LinearClassifierMixin, NumericModeMixin):
    """Logistic regression with ``C`` chosen by stratified K-fold cross-validation.

    Follows scikit-learn's LogisticRegressionCV with an L2 penalty, binary
    or multinomial, solved by L-BFGS. Each candidate ``C`` is scored by
    accuracy (weighted by ``sample_weight``) on the held-out folds
    (stratified folds by default), and the model is refit on all rows with
    the best one. Only ``penalty='l2'`` (primal), ``scoring=None`` and
    ``refit=True`` are supported; other values raise ValueError.

    Parameters
    ----------
    Cs : int or sequence of float, default 10
        Candidate inverse regularization strengths; an int ``m`` tries ``m``
        values log-spaced between 1e-4 and 1e4.
    fit_intercept : bool, default True
        Whether to fit an intercept.
    cv : int, splitter, list, tuple or None, default None
        None means 5 stratified folds; an int is the number of stratified
        folds, from 2 to the size of the largest class; a splitter from
        ``mojolearn.model_selection`` (for example ``ShuffleSplit`` or
        ``RepeatedStratifiedKFold``) or a list or tuple of ``(train, test)``
        index arrays gives the splits. Any other object, such as a custom
        splitter or a generator, raises ``TypeError`` before any of its
        methods is called.
    dual : bool, default False
        Only False is supported.
    penalty : {'l2'}, default 'l2'
        Only 'l2' is supported.
    scoring : None, default None
        Only None (accuracy) is supported.
    solver : {'lbfgs', 'newton-cg', 'newton-cholesky'}, default 'lbfgs'
        All three run L-BFGS.
    tol : float, default 1e-4
        L-BFGS stopping tolerance.
    max_iter : int, default 100
        Maximum number of L-BFGS iterations per fit.
    class_weight : dict, 'balanced' or None, default None
        Per-class weights; 'balanced' weighs classes inversely to their frequency.
    n_jobs : int or None, default None
        Accepted for compatibility; ignored.
    verbose : int, default 0
        Accepted for compatibility; ignored.
    refit : bool, default True
        Only True is supported.
    intercept_scaling : float, default 1.0
        Accepted for compatibility; ignored.
    random_state : int or None, default None
        Accepted for compatibility; ignored.
    l1_ratios : None, default None
        Only None is supported.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Class labels.
    coef_ : float32 array of shape (1, n_features) or (n_classes, n_features)
        Weights; one row for a binary problem.
    intercept_ : float32 array of shape (1,) or (n_classes,)
        Intercepts.
    Cs_ : list of float
        Candidate C values.
    C_ : list of float
        Selected C, repeated once per row of ``coef_``.
    scores_ : dict
        For each class label (the positive class only, for a binary
        problem), a float32 array of shape (n_folds, n_Cs) of fold scores.
    n_iter_ : int
        L-BFGS iterations of the refit.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] > X[:, 1]).astype(np.int32)
    >>> model = mojolearn.LogisticRegressionCV(Cs=5).fit(X, y)
    >>> proba = model.predict_proba(X)
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_XLINEAR = 2) and core/xlinear_member.mojo.
    _mojolearn_member = (2, 13)

    def __init__(self, *, Cs=10, fit_intercept=True, cv=None, dual=False, penalty="l2", scoring=None,
                 solver="lbfgs", tol=1e-4, max_iter=100, class_weight=None, n_jobs=None, verbose=0,
                 refit=True, intercept_scaling=1.0, random_state=None, l1_ratios=None, numeric_mode=None, device=None):
        self.Cs, self.fit_intercept, self.cv, self.dual, self.penalty = Cs, fit_intercept, cv, dual, penalty
        self.scoring, self.solver, self.tol, self.max_iter = scoring, solver, tol, max_iter
        self.class_weight, self.n_jobs, self.verbose, self.refit = class_weight, n_jobs, verbose, refit
        self.intercept_scaling, self.random_state, self.l1_ratios = intercept_scaling, random_state, l1_ratios
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y, sample_weight=None):
        """Fit the model and select ``C``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Class labels; at least two classes.
        sample_weight : array-like of shape (n_samples,) or float, optional
            Non-negative weights with a positive sum.

        Returns
        -------
        self : LogisticRegressionCV
            The fitted model.

        Raises
        ------
        ValueError
            On an unsupported option, a single class, invalid weights, or an
            int ``cv`` outside [2, the size of the largest class].
        """
        return _XL_CALL(self, "fit_logistic_cv", (X, y, sample_weight), _XL_CONTEXT)

    def predict_proba(self, X):
        """Class probabilities.

        The sigmoid of the score for a binary problem, the softmax of the
        class scores otherwise.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples, converted to float32.

        Returns
        -------
        proba : float32 array of shape (n_samples, n_classes)
            Probability of each class, in the order of ``classes_``.
        """
        return _XL_CALL(self, "lrcv_predict_proba", (X,), _XL_CONTEXT)


# glue: once at import. The linear door holds this class's public name and
# runs the family's class connections; imported first, this module imports it,
# and it imports every linear algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_linear")
