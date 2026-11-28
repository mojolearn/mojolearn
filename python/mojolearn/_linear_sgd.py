# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The stochastic-gradient linear models: SGDClassifier, SGDRegressor,
Perceptron, PassiveAggressiveClassifier, PassiveAggressiveRegressor and
SGDOneClassSVM, all fitted by the one SGD kernel (x_linear/sgd.mojo).

Their public names are held by `_expansion_linear.py`, which imports this
module; `_linear_common.py` holds the mixins and the native owner.
"""
# glue: once at import: the classes keep `mojolearn._expansion_linear` as their
# module (`_linear_common`).
globals()["__name__"] = __package__ + "._expansion_linear"
from ._mode import NumericModeMixin, available_if
from ._linear_common import _BINDING, _LinearClassifierMixin, _LinearRegressorMixin, _XL_CALL, _XL_CONTEXT

# ---------------------------------------------------------------------- SGD
# Reference: scikit-learn sklearn/linear_model/_stochastic_gradient.py and
# _sgd_fast.pyx.tp (`_plain_sgd`); the Mojo side is x_linear/sgd.mojo.


# Reference: sklearn/linear_model/_stochastic_gradient.py; kernel x_linear/sgd.mojo.
class SGDClassifier(_LinearClassifierMixin, NumericModeMixin):
    """Linear classifier trained by stochastic gradient descent.

    Follows scikit-learn's SGDClassifier: a binary linear model, one-vs-rest
    for more than two classes. Two defaults differ from scikit-learn and
    change results: the fit runs minibatch SGD with ``batch_size='auto'``,
    which picks the batch from the row count (``n_samples // 256`` rows per
    step, at least 1, at most 4096; with the 'hinge', 'log_loss',
    'modified_huber' and 'perceptron' losses each step applies the sum of its
    rows' per-sample updates on scikit-learn's learning-rate schedule;
    ``batch_size=0`` gives scikit-learn's per-sample updates), and
    ``random_state=None`` means seed 0, so a fit is reproducible by default.

    Parameters
    ----------
    loss : {'hinge', 'log_loss', 'modified_huber', 'squared_hinge', 'perceptron'}, default 'hinge'
        Loss function.
    penalty : {'l2', 'l1', 'elasticnet'} or None, default 'l2'
        Regularization term.
    alpha : float, default 0.0001
        Regularization strength; must be > 0 with ``learning_rate='optimal'``.
    l1_ratio : float, default 0.15
        Elastic-net mixing (0 is L2, 1 is L1); used with ``penalty='elasticnet'``.
    fit_intercept : bool, default True
        Whether to fit an intercept.
    max_iter : int, default 1000
        Maximum number of passes over the data.
    tol : float or None, default 1e-3
        Stopping tolerance, as in scikit-learn; None disables it.
    shuffle : bool, default True
        Whether to shuffle the rows each pass.
    epsilon : float, default 0.1
        Epsilon of the ``'modified_huber'`` loss.
    random_state : int or None, default None
        Non-negative seed for shuffling. None means seed 0.
    learning_rate : {'constant', 'optimal', 'invscaling', 'adaptive'}, default 'optimal'
        Step-size schedule.
    eta0 : float, default 0.01
        Initial step size; must be > 0 for 'constant', 'invscaling' and 'adaptive'.
    power_t : float, default 0.5
        Exponent of the 'invscaling' schedule.
    early_stopping : bool, default False
        Not supported: True raises ValueError.
    n_iter_no_change : int, default 5
        Passes without improvement before stopping.
    class_weight : dict, 'balanced' or None, default None
        Per-class weights; 'balanced' weighs classes inversely to their frequency.
    average : bool, default False
        Not supported: True raises ValueError.
    warm_start : bool, default False
        Not supported: True raises ValueError.
    batch_size : 'auto' or int, default 'auto'
        Rows per minibatch step; 'auto' picks the batch from the row count
        (``n_samples // 256``, at least 1, at most 4096), 0 runs per-sample
        SGD. A positive batch size takes the mean of its rows' gradients each
        step.
    verbose : int, default 0
        Accepted for scikit-learn compatibility; ignored. Nothing is printed.
    n_jobs : int or None, default None
        Accepted for scikit-learn compatibility; ignored. The work runs on the
        device, not in host worker processes.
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
    n_iter_ : int
        Number of passes run.
    t_ : float
        Number of weight updates, ``n_iter_ * n_samples + 1``.
    fit_loop_ : tuple of (int, float)
        The number of epochs the last fit ran (equal to ``n_iter_``) and the
        time in milliseconds its epoch loop took, from the start of the first
        epoch to the end of the last. Not kept by a saved and loaded model.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] > 0.5).astype(np.int32)
    >>> model = mojolearn.SGDClassifier(loss="log_loss").fit(X, y)
    >>> proba = model.predict_proba(X)
    """

    _BINDING = _BINDING

    # scikit-learn's no-op keywords, at the class too: a model the archive door loads
    # (`cls.__new__`, bindings/host_archive_native_door.mojo) never ran __init__, and its
    # get_params reads these defaults (as `device` does).
    verbose = 0
    n_jobs = None

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_SGD = 3) and core/sgd_member.mojo.
    _mojolearn_member = (3, 2)

    def __init__(self, loss="hinge", *, penalty="l2", alpha=0.0001, l1_ratio=0.15,
                 fit_intercept=True, max_iter=1000, tol=1e-3, shuffle=True,
                 epsilon=0.1, random_state=None, learning_rate="optimal", eta0=0.01,
                 power_t=0.5, early_stopping=False, n_iter_no_change=5,
                 class_weight=None, average=False, warm_start=False, batch_size="auto", verbose=0,
                 n_jobs=None, numeric_mode=None, device=None):
        self.loss, self.penalty, self.alpha, self.l1_ratio = loss, penalty, alpha, l1_ratio
        self.fit_intercept, self.max_iter, self.tol, self.shuffle = fit_intercept, max_iter, tol, shuffle
        self.epsilon, self.random_state, self.learning_rate = epsilon, random_state, learning_rate
        self.eta0, self.power_t, self.early_stopping = eta0, power_t, early_stopping
        self.n_iter_no_change, self.class_weight, self.average = n_iter_no_change, class_weight, average
        self.warm_start = warm_start
        self.batch_size = batch_size
        self.verbose, self.n_jobs = verbose, n_jobs
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y, sample_weight=None):
        """Fit the model.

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
        self : SGDClassifier
            The fitted model.

        Raises
        ------
        ValueError
            On an unsupported option, a single class, invalid weights, or a
            floating-point overflow during training (scale the inputs).
        """
        return _XL_CALL(self, "fit_sgd_classifier", (X, y, sample_weight), _XL_CONTEXT)

    @available_if(lambda self: self.loss == "log_loss")
    def predict_proba(self, X):
        """Class probabilities, available with ``loss='log_loss'`` only.

        The sigmoid of each one-vs-rest score, normalized over the classes
        when there are more than two (as scikit-learn does).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples, converted to float32.

        Returns
        -------
        proba : float32 array of shape (n_samples, n_classes)
            Probability of each class, in the order of ``classes_``.

        Raises
        ------
        AttributeError
            If ``loss`` is not ``'log_loss'``.
        """
        return _XL_CALL(self, "sgd_predict_proba", (X,), _XL_CONTEXT)


# Reference: sklearn/linear_model/_stochastic_gradient.py; kernel x_linear/sgd.mojo.
class SGDRegressor(_LinearRegressorMixin, NumericModeMixin):
    """Linear regression trained by stochastic gradient descent.

    Follows scikit-learn's SGDRegressor. Two defaults differ from
    scikit-learn and change results: the fit runs minibatch SGD with
    ``n_samples // 256`` rows per step by default, at most 4096
    (``batch_size=0`` gives scikit-learn's per-sample updates), and
    ``random_state=None`` means seed 0, so a fit is
    reproducible by default.

    Parameters
    ----------
    loss : {'squared_error', 'huber', 'epsilon_insensitive', 'squared_epsilon_insensitive'}, default 'squared_error'
        Loss function.
    penalty : {'l2', 'l1', 'elasticnet'} or None, default 'l2'
        Regularization term.
    alpha : float, default 0.0001
        Regularization strength; must be > 0 with ``learning_rate='optimal'``.
    l1_ratio : float, default 0.15
        Elastic-net mixing (0 is L2, 1 is L1); used with ``penalty='elasticnet'``.
    fit_intercept : bool, default True
        Whether to fit an intercept.
    max_iter : int, default 1000
        Maximum number of passes over the data.
    tol : float or None, default 1e-3
        Stopping tolerance, as in scikit-learn; None disables it.
    shuffle : bool, default True
        Whether to shuffle the rows each pass.
    epsilon : float, default 0.1
        Epsilon of the huber and epsilon-insensitive losses.
    random_state : int or None, default None
        Non-negative seed for shuffling. None means seed 0.
    learning_rate : {'constant', 'optimal', 'invscaling', 'adaptive'}, default 'invscaling'
        Step-size schedule.
    eta0 : float, default 0.01
        Initial step size; must be > 0 for 'constant', 'invscaling' and 'adaptive'.
    power_t : float, default 0.25
        Exponent of the 'invscaling' schedule.
    early_stopping : bool, default False
        Not supported: True raises ValueError.
    n_iter_no_change : int, default 5
        Passes without improvement before stopping.
    average : bool, default False
        Not supported: True raises ValueError.
    warm_start : bool, default False
        Not supported: True raises ValueError.
    batch_size : 'auto' or int, default 'auto'
        Rows per minibatch step; 'auto' is ``n_samples // 256`` (at least 1,
        at most 4096), 0 runs per-sample SGD.
    verbose : int, default 0
        Accepted for scikit-learn compatibility; ignored. Nothing is printed.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    coef_ : float32 array of shape (n_features,)
        Weights.
    intercept_ : float32 array of shape (1,)
        Intercept.
    n_iter_ : int
        Number of passes run.
    t_ : float
        Number of weight updates, ``n_iter_ * n_samples + 1``.
    fit_loop_ : tuple of (int, float)
        The number of epochs the last fit ran (equal to ``n_iter_``) and the
        time in milliseconds its epoch loop took, from the start of the first
        epoch to the end of the last. Not kept by a saved and loaded model.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ np.arange(8, dtype=np.float32)
    >>> model = mojolearn.SGDRegressor().fit(X, y)
    >>> y_pred = model.predict(X)
    """

    _BINDING = _BINDING

    # scikit-learn's no-op keywords, at the class too: a model the archive door loads
    # (`cls.__new__`, bindings/host_archive_native_door.mojo) never ran __init__, and its
    # get_params reads these defaults (as `device` does).
    verbose = 0

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_SGD = 3) and core/sgd_member.mojo.
    _mojolearn_member = (3, 0)

    def __init__(self, loss="squared_error", *, penalty="l2", alpha=0.0001, l1_ratio=0.15,
                 fit_intercept=True, max_iter=1000, tol=1e-3, shuffle=True, epsilon=0.1,
                 random_state=None, learning_rate="invscaling", eta0=0.01, power_t=0.25,
                 early_stopping=False, n_iter_no_change=5, average=False, warm_start=False, batch_size="auto", verbose=0,
                 numeric_mode=None, device=None):
        self.loss, self.penalty, self.alpha, self.l1_ratio = loss, penalty, alpha, l1_ratio
        self.fit_intercept, self.max_iter, self.tol, self.shuffle = fit_intercept, max_iter, tol, shuffle
        self.epsilon, self.random_state, self.learning_rate = epsilon, random_state, learning_rate
        self.eta0, self.power_t, self.early_stopping = eta0, power_t, early_stopping
        self.n_iter_no_change, self.average, self.warm_start = n_iter_no_change, average, warm_start
        self.batch_size = batch_size
        self.verbose = verbose
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y, sample_weight=None):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Targets.
        sample_weight : array-like of shape (n_samples,) or float, optional
            Non-negative weights with a positive sum.

        Returns
        -------
        self : SGDRegressor
            The fitted model.

        Raises
        ------
        ValueError
            On an unsupported option, invalid weights, or a floating-point
            overflow during training (scale the inputs).
        """
        return _XL_CALL(self, "fit_sgd_regressor", (X, y, sample_weight), _XL_CONTEXT)


# --------------------------------------------------------------- Perceptron
# Reference: scikit-learn sklearn/linear_model/_perceptron.py: SGD with the
# perceptron loss, a constant rate eta0 and no penalty (x_linear/sgd.mojo).

class Perceptron(_LinearClassifierMixin, NumericModeMixin):
    """Perceptron classifier.

    Follows scikit-learn's Perceptron: SGD with the perceptron loss and a
    constant step ``eta0``, one-vs-rest for more than two classes. Unlike
    scikit-learn, the default fit runs minibatches with ``batch_size='auto'``,
    which picks the batch from the row count (``n_samples // 256`` rows, at
    most 256), each step the sum of its rows' updates; ``batch_size=0`` gives
    scikit-learn's per-sample updates.

    Parameters
    ----------
    penalty : {'l2', 'l1', 'elasticnet'} or None, default None
        Regularization term.
    alpha : float, default 0.0001
        Regularization strength, used with a penalty.
    l1_ratio : float, default 0.15
        Elastic-net mixing; used with ``penalty='elasticnet'``.
    fit_intercept : bool, default True
        Whether to fit an intercept.
    max_iter : int, default 1000
        Maximum number of passes over the data.
    tol : float or None, default 1e-3
        Stopping tolerance, as in scikit-learn; None disables it.
    shuffle : bool, default True
        Whether to shuffle the rows each pass.
    verbose : int, default 0
        Accepted for compatibility; ignored.
    eta0 : float, default 1.0
        Constant step size (> 0).
    n_jobs : int or None, default None
        Accepted for compatibility; ignored.
    random_state : int or None, default 0
        Non-negative seed for shuffling. None means seed 0.
    early_stopping : bool, default False
        Not supported: True raises ValueError.
    validation_fraction : float, default 0.1
        Accepted for compatibility; ignored (early stopping is not supported).
    n_iter_no_change : int, default 5
        Passes without improvement before stopping.
    class_weight : dict, 'balanced' or None, default None
        Per-class weights; 'balanced' weighs classes inversely to their frequency.
    warm_start : bool, default False
        Not supported: True raises ValueError.
    batch_size : 'auto' or int, default 'auto'
        Rows per minibatch step; 'auto' picks the batch from the row count
        (``n_samples // 256``, at least 1, at most 256), 0 runs per-sample updates.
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
    n_iter_ : int
        Number of passes run.
    t_ : float
        Number of weight updates, ``n_iter_ * n_samples + 1``.
    fit_loop_ : tuple of (int, float)
        The number of epochs the last fit ran (equal to ``n_iter_``) and the
        time in milliseconds its epoch loop took, from the start of the first
        epoch to the end of the last. Not kept by a saved and loaded model.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] > X[:, 1]).astype(np.int32)
    >>> model = mojolearn.Perceptron().fit(X, y)
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_SGD = 3) and core/sgd_member.mojo.
    _mojolearn_member = (3, 3)

    def __init__(self, *, penalty=None, alpha=0.0001, l1_ratio=0.15, fit_intercept=True, max_iter=1000,
                 tol=1e-3, shuffle=True, verbose=0, eta0=1.0, n_jobs=None, random_state=0,
                 early_stopping=False, validation_fraction=0.1, n_iter_no_change=5, class_weight=None,
                 warm_start=False, batch_size="auto", numeric_mode=None, device=None):
        self.batch_size = batch_size
        self.penalty, self.alpha, self.l1_ratio, self.fit_intercept = penalty, alpha, l1_ratio, fit_intercept
        self.max_iter, self.tol, self.shuffle, self.verbose, self.eta0 = max_iter, tol, shuffle, verbose, eta0
        self.n_jobs, self.random_state, self.early_stopping = n_jobs, random_state, early_stopping
        self.validation_fraction, self.n_iter_no_change = validation_fraction, n_iter_no_change
        self.class_weight, self.warm_start = class_weight, warm_start
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y, sample_weight=None):
        """Fit the model.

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
        self : Perceptron
            The fitted model.

        Raises
        ------
        ValueError
            On an unsupported option, a single class, invalid weights, or a
            floating-point overflow during training (scale the inputs).
        """
        return _XL_CALL(self, "fit_perceptron", (X, y, sample_weight), _XL_CONTEXT)


# -------------------------------------------------------- Passive-aggressive
# Reference: scikit-learn sklearn/linear_model/_passive_aggressive.py: the
# SGD kernel with learning_rate pa1 (hinge / epsilon_insensitive) or pa2
# (squared_*), eta0 = C, no penalty (x_linear/sgd.mojo, `_plain_sgd`'s PA step).

class PassiveAggressiveClassifier(_LinearClassifierMixin, NumericModeMixin):
    """Passive-aggressive classifier (PA-I or PA-II).

    Follows scikit-learn's PassiveAggressiveClassifier, one-vs-rest for more
    than two classes: ``loss='hinge'`` is PA-I and ``'squared_hinge'`` is
    PA-II. Unlike scikit-learn, the default fit runs minibatches of
    ``n_samples // 256`` rows (at most 256); ``batch_size=0`` gives scikit-learn's
    per-sample updates.

    Parameters
    ----------
    C : float, default 1.0
        Maximum step size (> 0).
    fit_intercept : bool, default True
        Whether to fit an intercept.
    max_iter : int, default 1000
        Maximum number of passes over the data.
    tol : float or None, default 1e-3
        Stopping tolerance, as in scikit-learn; None disables it.
    early_stopping : bool, default False
        Not supported: True raises ValueError.
    validation_fraction : float, default 0.1
        Accepted for compatibility; ignored (early stopping is not supported).
    n_iter_no_change : int, default 5
        Passes without improvement before stopping.
    shuffle : bool, default True
        Whether to shuffle the rows each pass.
    verbose : int, default 0
        Accepted for compatibility; ignored.
    loss : {'hinge', 'squared_hinge'}, default 'hinge'
        PA-I ('hinge') or PA-II ('squared_hinge').
    n_jobs : int or None, default None
        Accepted for compatibility; ignored.
    random_state : int or None, default None
        Non-negative seed for shuffling. None means seed 0.
    warm_start : bool, default False
        Not supported: True raises ValueError.
    class_weight : dict, 'balanced' or None, default None
        Per-class weights; 'balanced' weighs classes inversely to their frequency.
    average : bool, default False
        Not supported: True raises ValueError.
    batch_size : 'auto' or int, default 'auto'
        Rows per minibatch step; 'auto' is ``n_samples // 256`` (at least 1,
        at most 256), 0 runs per-sample updates.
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
    n_iter_ : int
        Number of passes run.
    t_ : float
        Number of weight updates, ``n_iter_ * n_samples + 1``.
    fit_loop_ : tuple of (int, float)
        The number of epochs the last fit ran (equal to ``n_iter_``) and the
        time in milliseconds its epoch loop took, from the start of the first
        epoch to the end of the last. Not kept by a saved and loaded model.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] > X[:, 1]).astype(np.int32)
    >>> model = mojolearn.PassiveAggressiveClassifier().fit(X, y)
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_SGD = 3) and core/sgd_member.mojo.
    _mojolearn_member = (3, 4)

    def __init__(self, *, C=1.0, fit_intercept=True, max_iter=1000, tol=1e-3, early_stopping=False,
                 validation_fraction=0.1, n_iter_no_change=5, shuffle=True, verbose=0, loss="hinge",
                 n_jobs=None, random_state=None, warm_start=False, class_weight=None, average=False,
                 batch_size="auto", numeric_mode=None, device=None):
        self.batch_size = batch_size
        self.C, self.fit_intercept, self.max_iter, self.tol = C, fit_intercept, max_iter, tol
        self.early_stopping, self.validation_fraction = early_stopping, validation_fraction
        self.n_iter_no_change, self.shuffle, self.verbose, self.loss = n_iter_no_change, shuffle, verbose, loss
        self.n_jobs, self.random_state, self.warm_start = n_jobs, random_state, warm_start
        self.class_weight, self.average = class_weight, average
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Class labels; at least two classes.

        Returns
        -------
        self : PassiveAggressiveClassifier
            The fitted model.

        Raises
        ------
        ValueError
            On an unsupported option or loss, ``C <= 0``, a single class,
            invalid class weights, or a floating-point overflow during
            training.
        """
        return _XL_CALL(self, "fit_pa_classifier", (X, y), _XL_CONTEXT)


class PassiveAggressiveRegressor(_LinearRegressorMixin, NumericModeMixin):
    """Passive-aggressive regressor (PA-I or PA-II).

    Follows scikit-learn's PassiveAggressiveRegressor:
    ``loss='epsilon_insensitive'`` is PA-I and
    ``'squared_epsilon_insensitive'`` is PA-II. Unlike scikit-learn, the
    default fit runs minibatches of ``n_samples // 256`` rows (at most 256);
    ``batch_size=0`` gives scikit-learn's per-sample updates.

    Parameters
    ----------
    C : float, default 1.0
        Maximum step size (> 0).
    fit_intercept : bool, default True
        Whether to fit an intercept.
    max_iter : int, default 1000
        Maximum number of passes over the data.
    tol : float or None, default 1e-3
        Stopping tolerance, as in scikit-learn; None disables it.
    early_stopping : bool, default False
        Not supported: True raises ValueError.
    validation_fraction : float, default 0.1
        Accepted for compatibility; ignored (early stopping is not supported).
    n_iter_no_change : int, default 5
        Passes without improvement before stopping.
    shuffle : bool, default True
        Whether to shuffle the rows each pass.
    verbose : int, default 0
        Accepted for compatibility; ignored.
    loss : {'epsilon_insensitive', 'squared_epsilon_insensitive'}, default 'epsilon_insensitive'
        PA-I or PA-II.
    epsilon : float, default 0.1
        Residuals smaller than this cause no update.
    random_state : int or None, default None
        Non-negative seed for shuffling. None means seed 0.
    warm_start : bool, default False
        Not supported: True raises ValueError.
    average : bool, default False
        Not supported: True raises ValueError.
    batch_size : 'auto' or int, default 'auto'
        Rows per minibatch step; 'auto' is ``n_samples // 256`` (at least 1,
        at most 256), 0 runs per-sample updates.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    coef_ : float32 array of shape (n_features,)
        Weights.
    intercept_ : float32 array of shape (1,)
        Intercept.
    n_iter_ : int
        Number of passes run.
    t_ : float
        Number of weight updates, ``n_iter_ * n_samples + 1``.
    fit_loop_ : tuple of (int, float)
        The number of epochs the last fit ran (equal to ``n_iter_``) and the
        time in milliseconds its epoch loop took, from the start of the first
        epoch to the end of the last. Not kept by a saved and loaded model.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = X @ np.arange(8, dtype=np.float32)
    >>> model = mojolearn.PassiveAggressiveRegressor().fit(X, y)
    """

    _BINDING = _BINDING

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_SGD = 3) and core/sgd_member.mojo.
    _mojolearn_member = (3, 1)

    def __init__(self, *, C=1.0, fit_intercept=True, max_iter=1000, tol=1e-3, early_stopping=False,
                 validation_fraction=0.1, n_iter_no_change=5, shuffle=True, verbose=0,
                 loss="epsilon_insensitive", epsilon=0.1, random_state=None, warm_start=False,
                 average=False, batch_size="auto", numeric_mode=None, device=None):
        self.batch_size = batch_size
        self.C, self.fit_intercept, self.max_iter, self.tol = C, fit_intercept, max_iter, tol
        self.early_stopping, self.validation_fraction = early_stopping, validation_fraction
        self.n_iter_no_change, self.shuffle, self.verbose, self.loss = n_iter_no_change, shuffle, verbose, loss
        self.epsilon, self.random_state, self.warm_start, self.average = epsilon, random_state, warm_start, average
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : array-like of shape (n_samples,)
            Targets.

        Returns
        -------
        self : PassiveAggressiveRegressor
            The fitted model.

        Raises
        ------
        ValueError
            On an unsupported option or loss, ``C <= 0``, or a
            floating-point overflow during training.
        """
        return _XL_CALL(self, "fit_pa_regressor", (X, y), _XL_CONTEXT)


# ---------------------------------------------------------- SGDOneClassSVM
# Reference: scikit-learn sklearn/linear_model/_stochastic_gradient.py
# (SGDOneClassSVM, `_fit_one_class`: y = 1, hinge loss, l2, alpha = nu,
# intercept = 1 - offset, the offset step `- eta * alpha`); x_linear/sgd.mojo.

class SGDOneClassSVM(NumericModeMixin):
    """Linear one-class SVM trained by stochastic gradient descent.

    Follows scikit-learn's SGDOneClassSVM for outlier detection.
    ``predict`` returns +1 for inliers and -1 for outliers.
    ``random_state=None`` means seed 0, so a fit is reproducible by default.

    Parameters
    ----------
    nu : float, default 0.5
        Upper bound on the fraction of training errors, in (0, 1].
    fit_intercept : bool, default True
        Whether to fit the offset.
    max_iter : int, default 1000
        Maximum number of passes over the data.
    tol : float or None, default 1e-3
        Stopping tolerance, as in scikit-learn; None disables it.
    shuffle : bool, default True
        Whether to shuffle the rows each pass.
    verbose : int, default 0
        Accepted for compatibility; ignored.
    random_state : int or None, default None
        Non-negative seed for shuffling. None means seed 0.
    learning_rate : {'constant', 'optimal', 'invscaling', 'adaptive'}, default 'optimal'
        Step-size schedule.
    eta0 : float, default 0.01
        Initial step size; must be > 0 for 'constant', 'invscaling' and 'adaptive'.
    power_t : float, default 0.5
        Exponent of the 'invscaling' schedule.
    warm_start : bool, default False
        Not supported: True raises ValueError.
    average : bool, default False
        Not supported: True raises ValueError.
    batch_size : int or None, default None
        Rows per minibatch step. None chooses per numeric mode: minibatches
        of 4096 rows in ``'identical'`` mode, per-sample updates otherwise.
        0 asks for per-sample updates.
    numeric_mode : str or None, default None
        Numeric mode for this model (``'identical'``
        or ``'fast'``); None uses the process
        default (see :func:`mojolearn.set_numeric_mode`).

    Attributes
    ----------
    coef_ : float32 array of shape (n_features,)
        Weights.
    offset_ : float32 array of shape (1,)
        Offset; ``decision_function = score_samples - offset_``.
    n_iter_ : int
        Number of passes run.
    t_ : float
        Number of weight updates, ``n_iter_ * n_samples + 1``.
    fit_loop_ : tuple of (int, float)
        The number of epochs the last fit ran (equal to ``n_iter_``) and the
        time in milliseconds its epoch loop took, from the start of the first
        epoch to the end of the last. Not kept by a saved and loaded model.
    n_features_in_ : int
        Number of features seen in ``fit``.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> model = mojolearn.SGDOneClassSVM(nu=0.1).fit(X)
    >>> labels = model.predict(X)
    """
    _mojolearn_native_public = True
    # Runs on both devices (its operations call through the estimator's
    # route). Its constructor and setter are the shared full-reset door's,
    # which gives the class `device=` and checks it (lane dw-core).
    _mojolearn_device = True

    _BINDING = _BINDING
    _estimator_type = "outlier_detector"

    # Runs as a native member of a meta-estimator: (member family, kind) of
    # core/member_families.mojo (MEMBER_FAMILY_SGD = 3) and core/sgd_member.mojo.
    _mojolearn_member = (3, 5)

    def __init__(self, nu=0.5, fit_intercept=True, max_iter=1000, tol=1e-3, shuffle=True, verbose=0,
                 random_state=None, learning_rate="optimal", eta0=0.01, power_t=0.5, warm_start=False,
                 average=False, batch_size=None, *, numeric_mode=None):
        # batch_size=None (fix-l1-linear, from lane/neural-pass139): "auto".
        # IDENTICAL builds fit the fixed-order minibatch at 4096 (the mean
        # step, a float-float intercept and an IMPLICIT intercept step,
        # x_linear/sgd.mojo `oc_solve`: the explicit step oscillated the
        # offset, board istella nu 0.1 flagged 0.374 of the training rows at
        # batch 256, sklearn 0.055); FAST builds, the per-sample fit
        # (lane/neural-pass132's default). 0 asks for the per-sample fit, a
        # positive batch_size for that minibatch.
        self.batch_size = batch_size
        self.nu, self.fit_intercept, self.max_iter, self.tol = nu, fit_intercept, max_iter, tol
        self.shuffle, self.verbose, self.random_state = shuffle, verbose, random_state
        self.learning_rate, self.eta0, self.power_t = learning_rate, eta0, power_t
        self.warm_start, self.average = warm_start, average
        self.numeric_mode = numeric_mode

    def fit(self, X, y=None, sample_weight=None):
        """Fit the model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, converted to float32; values must be finite.
        y : ignored
            Present for API compatibility.
        sample_weight : array-like of shape (n_samples,) or float, optional
            Non-negative weights with a positive sum.

        Returns
        -------
        self : SGDOneClassSVM
            The fitted model.

        Raises
        ------
        ValueError
            If ``nu`` is not in (0, 1], ``learning_rate`` is not supported,
            ``average`` or ``warm_start`` is True, or the weights are invalid.
        """
        return _XL_CALL(self, "fit_one_class", (X, y, sample_weight), _XL_CONTEXT)

    def decision_function(self, X):
        """Signed score of each sample: positive for inliers.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples, converted to float32.

        Returns
        -------
        scores : float64 array of shape (n_samples,)
            ``X @ coef_ - offset_``.
        """
        return _XL_CALL(self, "one_class_decision_function", (X,), _XL_CONTEXT)

    def score_samples(self, X):
        """Raw score of each sample, ``X @ coef_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples, converted to float32.

        Returns
        -------
        scores : float64 array of shape (n_samples,)
            Raw scores; higher is more normal.
        """
        return _XL_CALL(self, "one_class_score_samples", (X,), _XL_CONTEXT)

    def predict(self, X):
        """Label each sample as an inlier (+1) or an outlier (-1).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Samples, converted to float32.

        Returns
        -------
        labels : int64 array of shape (n_samples,)
            +1 where ``decision_function`` is >= 0, -1 elsewhere.
        """
        return _XL_CALL(self, "one_class_predict", (X,), _XL_CONTEXT)


# glue: once at import. The linear door holds these classes' public names and
# runs the family's class connections; imported first, this module imports it,
# and it imports every linear algorithm module (this one included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_linear")
