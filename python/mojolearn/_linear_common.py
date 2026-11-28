# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The linear expansion's shared part: the `x_linear` algorithm codes, the
classifier and regressor mixins every linear algorithm module builds on, the
SGD name tables and the one native owner connection (`_XL_CALL`,
`_XL_CONTEXT`) every public method calls.

`_expansion_linear.py` is the door that holds the public names; each
algorithm's classes live in their own module (`_linear_<algorithm>.py`) so an
edit to one algorithm is an edit to that algorithm's file only.
"""
# glue: once at import. The classes and functions defined below keep
# `mojolearn._expansion_linear` as their module, as when they were defined in
# that file: pickles, the device table rows, `_native_*` recipe keys and the
# generated API pages all name them there.
globals()["__name__"] = __package__ + "._expansion_linear"
from . import _backend
from ._mode import NumericModeMixin, available_if
from ._native_params_setter import NativeParamsSetter

_BINDING = "_mojolearn_x_linear"
ALGO_SGD, ALGO_GLM, ALGO_HUBER, ALGO_BAYES, ALGO_ARD = 1, 2, 3, 4, 5
ALGO_LARS, ALGO_QUANTILE, ALGO_RIDGE, ALGO_ENETCV, ALGO_LOGCV, ALGO_ISOTONIC = 6, 7, 8, 9, 10, 11
ALGO_ISOTONIC_PREDICT = 12
ALGO_RIDGE_KFOLD = 13
LINK_IDENTITY, LINK_EXP, LINK_SIGMOID = 0, 1, 2


# ------------------------------------------------------------------ plumbing


#: lane/apple-fast-py2mojo-linear: `py2mojo_rows` modes (core/py2mojo_rows.mojo)
_ROWS_SGD_PROBA, _ROWS_LRCV_PROBA, _ROWS_HUBER_OUT = 2, 3, 4


class _LinearClassifierMixin(NativeParamsSetter):
    # One-call native public methods: x_linear_native owns the lifecycle.
    _mojolearn_native_public = True
    # Runs on both devices: every public operation calls through the
    # estimator's own route (bindings/x_linear_route_unpack.mojo).
    _mojolearn_device = True
    _estimator_type = "classifier"

    def decision_function(self, X):
        """Signed distance of each sample to the separating hyperplane(s).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples, converted to float32. The feature count must match the
            one seen in ``fit``.

        Returns
        -------
        scores : float32 array of shape (n_samples,) or (n_samples, n_classes)
            ``X @ coef_.T + intercept_``. One column (returned as a 1-D array)
            for a binary problem, one column per class otherwise.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            If ``X`` has a different number of features than in ``fit``.
        """
        return _XL_CALL(self, "decision_function", (X,), _XL_CONTEXT)

    def predict(self, X):
        """Predict class labels.

        A binary model predicts ``classes_[1]`` where the decision score is
        positive and ``classes_[0]`` otherwise; a multiclass model predicts
        the class with the largest score (the first one on a tie).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples, converted to float32.

        Returns
        -------
        labels : array of shape (n_samples,)
            Predicted labels, drawn from ``classes_``.
        """
        return _XL_CALL(self, "classifier_predict", (X,), _XL_CONTEXT)

    def score(self, X, y):
        """Mean accuracy of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True labels.

        Returns
        -------
        score : float
            Fraction of samples predicted correctly.
        """
        return _XL_CALL(self, "classifier_score", (X, y), _XL_CONTEXT)


class _LinearRegressorMixin(NativeParamsSetter):
    # One-call native public methods: x_linear_native owns the lifecycle.
    _mojolearn_native_public = True
    _mojolearn_device = True
    _estimator_type = "regressor"
    _link = LINK_IDENTITY

    def predict(self, X):
        """Predict targets for ``X``.

        Returns ``X @ coef_ + intercept_``; models with a log link (Poisson,
        Gamma and Tweedie with ``power > 0``) return its exponential.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples, converted to float32. The feature count must match the
            one seen in ``fit``.

        Returns
        -------
        y_pred : float32 array of shape (n_samples,)
            Predicted values.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        ValueError
            If ``X`` has a different number of features than in ``fit``.
        """
        return _XL_CALL(self, "regressor_predict", (X,), _XL_CONTEXT)

    def score(self, X, y):
        """Coefficient of determination R^2 of ``predict(X)`` against ``y``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.
        y : array-like of shape (n_samples,)
            True targets.

        Returns
        -------
        score : float
            R^2; 1.0 is a perfect fit.
        """
        # Predict and R^2 in one native call: the x_linear decision kernel, then
        # r2_score, both on this estimator's device.
        return _XL_CALL(self, "regressor_score", (X, y), _XL_CONTEXT)



_SGD_CLF_LOSS = {"hinge": 0, "log_loss": 1, "modified_huber": 2, "squared_hinge": 3, "perceptron": 4}
_SGD_REG_LOSS = {"squared_error": 10, "huber": 11, "epsilon_insensitive": 12,
                 "squared_epsilon_insensitive": 13}
_SGD_PENALTY = {None: 0, "l2": 1, "l1": 2, "elasticnet": 3}
_SGD_LR = {"constant": 0, "optimal": 1, "invscaling": 2, "adaptive": 3, "pa1": 5, "pa2": 6}


#: lane sgd-quality (2026-10-17): the losses whose per-row gradient is bounded
#: (|dloss| <= 1, modified_huber <= 4), so a batch's summed per-sample steps
#: are the per-sample fit's steps taken at the batch's start and cannot
#: overshoot past what those steps would; squared_hinge's gradient grows with
#: the margin and keeps the mean step
_SGD_SUM_LOSSES = frozenset(("hinge", "log_loss", "modified_huber", "perceptron"))


# The native owner of every public fit / predict / transform / score above
# (bindings/x_linear_native_door.mojo), connected once at import. A cv that is
# not None, an int, one of the package's own splitters or a list or tuple of
# (train, test) index pairs is refused before any method of it is called
# (bindings/x_linear_cv_unpack.mojo `_xl_cv_splits`, `xl_cv_is_callback`).
from . import _native_x_linear_bridge  # noqa: E402
_XL_CALL, _XL_CONTEXT = _native_x_linear_bridge.connect({
    "sgd_clf_loss": _SGD_CLF_LOSS, "sgd_reg_loss": _SGD_REG_LOSS, "sgd_penalty": _SGD_PENALTY,
    "sgd_lr": _SGD_LR, "sgd_sum_losses": _SGD_SUM_LOSSES})
# A `device` given to one of the 19 field-only constructors is checked by
# their compiled constructor (bindings/linear_constructor_native_pack.mojo,
# installed over these classes by _native_linear_constructors.install).
