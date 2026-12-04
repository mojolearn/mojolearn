# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The naive Bayes and discriminant-analysis classifiers of the x_prep classifier owner
(bindings/prep_classify_native_door.mojo), with the import-time connections of the arena program
runner (its only consumer is this owner) and of the owner.

Moved whole out of `_expansion_prep.py` (lane py-algo-b, 2026-11-28); `_expansion_prep`,
`naive_bayes`, `discriminant_analysis` and the public names still name these classes.
"""
from ._prep_common import _OPS, _PrepBase, _Prog, _Scratch, _sklearn_tags, available_if
from ._feature_names import names_rule, PREFIXED

__all__ = ["GaussianNB", "MultinomialNB", "BernoulliNB", "LinearDiscriminantAnalysis",
           "QuadraticDiscriminantAnalysis", "ComplementNB", "CategoricalNB"]


# ---------------------------------------------------------------- naive Bayes
#: mode -> whether its binding exports `x_prep_proba64` (lane apple-fast-q-clf)


class _Classifier(_PrepBase):
    """predict / predict_proba / predict_log_proba from a subclass's joint
    log likelihood stages (`_jll_stages`), normalised on the device."""
    # Every subclass is a one-call native public class: the owner runs the
    # whole lifecycle (bindings/public_lifecycle_owner_door.mojo), so no `_mode` wrappers.
    _mojolearn_native_public = True
    _estimator_type = "classifier"
    #: lane cpu4-misc: fit and every scoring method take a
    #: `_arena_io.DeviceRows` (a cross-validation fold's X on the device):
    #: X reaches the arena only through `_x2d` -> `_Prog.put`, so the fold
    #: rows are gathered on the device and never come to the host. Every
    #: subclass (GaussianNB, MultinomialNB, BernoulliNB, ComplementNB,
    #: CategoricalNB, LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis)
    #: keeps to that; a user covariance_estimator takes host rows.
    _mojolearn_device_rows = True

    def vendor_used(self):
        """The backend this estimator runs on.

        Returns
        -------
        str
            ``'metal'``, ``'cuda'``, ``'hip'`` or ``'cpu'``, read from the compiled
            binary the estimator uses.
        """
        return _CLS_CALL(self, "vendor_used", (), _CLS_CONTEXT)

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in.

        Returns
        -------
        str
            ``'identical'`` or ``'fast'``, read from the compiled binary the
            estimator uses, not from the argument it was given.
        """
        return _CLS_CALL(self, "numeric_mode_used", (), _CLS_CONTEXT)

    def predict(self, X):
        """Predict the class of each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to classify.

        Returns
        -------
        array of shape (n_samples,)
            Predicted class labels.
        """
        return _CLS_CALL(self, "predict", (X,), _CLS_CONTEXT)

    def predict_proba(self, X):
        """Return class probabilities for each row.

        Probabilities are float32 in ``identical`` mode. In ``fast`` mode (Apple), they are float64, so that
        a very confident prediction does not round to exactly 1.0.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to score.

        Returns
        -------
        array of shape (n_samples, n_classes)
            Probability of each class, in the order of ``classes_``.
        """
        return _CLS_CALL(self, "predict_proba", (X,), _CLS_CONTEXT)

    def predict_log_proba(self, X):
        """Return the log of the class probabilities for each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to score.

        Returns
        -------
        array of shape (n_samples, n_classes)
            Log probability of each class, in the order of ``classes_``.
        """
        return _CLS_CALL(self, "predict_log_proba", (X,), _CLS_CONTEXT)

    def predict_joint_log_proba(self, X):
        """Return the unnormalized log score of each row and class.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to score.

        Returns
        -------
        array of shape (n_samples, n_classes)
            Log scores that ``predict_log_proba`` normalizes, in the order of ``classes_``.
        """
        return _CLS_CALL(self, "predict_joint_log_proba", (X,), _CLS_CONTEXT)

    def score(self, X, y):
        """Return the mean accuracy on the given rows and labels.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Rows to classify.
        y : array-like of shape (n_samples,)
            True labels.

        Returns
        -------
        float
            Fraction of rows classified correctly.
        """
        return _CLS_CALL(self, "score", (X, y), _CLS_CONTEXT)

    # Only a subclass with `transform` has fit_transform (scikit-learn's
    # TransformerMixin); LinearDiscriminantAnalysis defines its own one-call
    # method, so on every other classifier here this one is unavailable.
    @available_if(lambda self: hasattr(self, "transform"))
    def fit_transform(self, X, y=None, **fit_params):
        raise AttributeError(f"'{type(self).__name__}' object has no attribute 'fit_transform'")


# `_idn_int`, `_idn_fam`, `_target_scratch`, `_ptimpute_flags` and the
# `_PrepBase` fitted/width checks: their Python copies are deleted (lane
# py-msel-prep-cnn, 2026-11-14); the doors read the binding words
# (bindings/prep_classify_common_door.mojo `idn_int` / `idn_fam`,
# bindings/prep_encode_native_door.mojo `_target_scratch` / `_check_width`).


#: TOMBSTONE: lane fg-knn-nb G5 (MOJOLEARN_XPREP_DEVICE_CODES, `_fit_device_codes`:
#: GaussianNB.fit classes and codes from the device unique_inverse) deleted
#: 2026-10-09 (lane postmerge-act-2): SLOWER, gaussian-nb istella NV 1.29x / AMD
#: 1.12x, taxi NV 1.70x / AMD 1.35x (nv n0668->n0631, amd a1066->a1091), accuracy
#: SAME, same digests; code recoverable at main 5c137b55e.


# partial_fit merges with sklearn's `_update_mean_variance` (Chan's pairwise
# rule) and adds the batch's epsilon to the merged variance; the running
# variance is kept without epsilon (sklearn subtracts the NEW batch's epsilon
# from a variance that holds the old one, see naive_bayes/NOT_IMPLEMENTED.tsv).
# sample_weight follows numpy `average`. float64 predict_proba is the FAST
# binding's `x_prep_proba64` export (`_proba64_on`).
class GaussianNB(_Classifier):
    """Gaussian naive Bayes classifier.

    Follows scikit-learn's ``GaussianNB``. Fit learns each class's per-feature mean and population
    variance, adds ``var_smoothing`` times the largest feature variance to every variance, and predicts
    with the Gaussian likelihood. Computation is float32.

    ``fit`` accepts ``sample_weight``, which weights the class means, variances and counts as in
    scikit-learn. ``partial_fit(X, y, classes=None, sample_weight=None)`` merges each batch into the
    running counts, means and variances; ``classes`` is required on the first call (``ValueError``
    otherwise) and may only be repeated unchanged afterwards.

    Parameters
    ----------
    priors : array-like of shape (n_classes,), default None
        Class prior probabilities; nonnegative and summing to one (``ValueError`` otherwise). None uses
        the class frequencies in the training data.
    var_smoothing : float, default 1e-9
        Fraction of the largest feature variance added to every variance.
    numeric_mode : {"fast", "identical"} or None, default None
        Numeric mode; None uses the library default.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Class labels.
    class_count_ : array of shape (n_classes,)
        Number (or weighted number) of training rows per class.
    class_prior_ : array of shape (n_classes,)
        Probability of each class.
    theta_ : array of shape (n_classes, n_features)
        Mean of each feature per class.
    var_ : array of shape (n_classes, n_features)
        Smoothed variance of each feature per class.
    epsilon_ : float
        Value added to the variances.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; prediction runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = (X[:, 0] > 0.5).astype(np.int64)
    >>> model = mojolearn.GaussianNB().fit(X, y)
    >>> model.predict(X[:5])
    """
    _parameters = ("priors", "var_smoothing", "numeric_mode", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: the meta-estimators run this class through its native member entry
    #: (core/naive_bayes_member.mojo).
    _mojolearn_member = (9, 0)

    def __init__(self, *, priors=None, var_smoothing=1e-9, numeric_mode=None, device=None):
        self.priors = priors
        self.var_smoothing = var_smoothing
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, y, sample_weight=None):
        return _CLS_CALL(self, "fit", (X, y, sample_weight), _CLS_CONTEXT)

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        return _CLS_CALL(self, "partial_fit", (X, y, classes, sample_weight), _CLS_CONTEXT)


class _DiscreteNB(_Classifier):
    #: MultinomialNB and ComplementNB take a CSR input on the FAST CSR path
    _csr_ok = False

    def __sklearn_tags__(self):
        # scikit-learn's _BaseDiscreteNB tags: count models, not held to the
        # estimator checks' training-accuracy bar on dense Gaussian data
        tags = super().__sklearn_tags__()
        tags.classifier_tags.poor_score = True
        return tags
    #: whether `_params` reads the column minimum row (the negative-input
    #: refusal of MultinomialNB / ComplementNB)
    _needs_min = False

    @classmethod
    def _nb_csr_ready(cls):
        """Whether this class fits a scipy.sparse CSR matrix without
        densifying it: FAST mode and the x_prep binding built on Apple with
        NB_TEXT_CSR (lane apple-fast-nb, default since the M3 A/B; it exports
        `x_prep_nb_csr_fit`). The bench hands such a build the text block as
        CSR. Also IDENTICAL on every vendor's device binding (lane
        idn-int-prep, IDN_NB_CSR). False everywhere else: FAST off Apple
        and the host column."""
        return _CLS_CALL(cls, "nb_csr_ready", (cls._csr_ok,), _CLS_CONTEXT)

    def fit(self, X, y, sample_weight=None):
        return _CLS_CALL(self, "fit", (X, y, sample_weight), _CLS_CONTEXT)

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        """Update the model with one batch of rows.

        The batch's class and feature counts are added to the running ones, then the log probabilities and
        the class log prior are recomputed from the sums, as in scikit-learn.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training rows.
        y : array-like of shape (n_samples,)
            Class labels.
        classes : array-like, default None
            Every class label. Required on the first call; later calls may pass it only unchanged.
        sample_weight : array-like of shape (n_samples,), default None
            Weights of the rows.

        Returns
        -------
        self
        """
        return _CLS_CALL(self, "partial_fit", (X, y, classes, sample_weight), _CLS_CONTEXT)


class MultinomialNB(_DiscreteNB):
    """Naive Bayes classifier for multinomial (count) features.

    Follows scikit-learn's ``MultinomialNB``. Fit sums the feature values of each class, smooths them by
    ``alpha`` and stores their log share; prediction scores each class by a dot product with those log
    probabilities plus the class log prior. ``X`` must be nonnegative (``ValueError`` otherwise).
    Computation is float32.

    ``fit`` accepts ``sample_weight``, which weights the counts. ``partial_fit(X, y, classes=None,
    sample_weight=None)`` adds each batch's counts to the running ones; ``classes`` is required on the
    first call.

    Parameters
    ----------
    alpha : float, default 1.0
        Additive smoothing. Must be at least 0; a negative alpha, or ``alpha = 0`` with ``force_alpha=True``,
        raises ``NotImplementedError``.
    force_alpha : bool, default True
        When False, an alpha below ``1e-10`` is replaced by ``1e-10``; when True, alpha is used as given.
    fit_prior : bool, default True
        Learn class priors from the data; when False, use a uniform prior.
    class_prior : array-like of shape (n_classes,), default None
        Given class priors (nonnegative); overrides ``fit_prior``.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Class labels.
    class_count_ : array of shape (n_classes,)
        Number (or weighted number) of training rows per class.
    class_log_prior_ : array of shape (n_classes,)
        Log prior of each class.
    feature_count_ : array of shape (n_classes, n_features)
        Sum of each feature per class.
    feature_log_prob_ : array of shape (n_classes, n_features)
        Smoothed log probability of each feature given the class.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; prediction runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.integers(0, 5, (1000, 20)).astype(np.float32)
    >>> y = rng.integers(0, 3, 1000)
    >>> model = mojolearn.MultinomialNB().fit(X, y)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"positive_only": True}
    _parameters = ("alpha", "force_alpha", "fit_prior", "class_prior", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    #: the meta-estimators run this class through its native member entry
    #: (core/naive_bayes_member.mojo; dense X).
    _mojolearn_member = (9, 1)
    _csr_ok = True
    _needs_min = True

    def __init__(self, *, alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None, device=None):
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior
        self.device = device


class BernoulliNB(_DiscreteNB):
    """Naive Bayes classifier for binary features.

    Follows scikit-learn's ``BernoulliNB``. ``X`` is binarized at ``binarize`` (values above the threshold
    become 1), then fit counts how often each feature is 1 in each class, smooths the counts by ``alpha``
    and scores each class with the Bernoulli likelihood, including the features that are 0. Computation
    is float32.

    ``fit`` accepts ``sample_weight``, which weights the counts. ``partial_fit(X, y, classes=None,
    sample_weight=None)`` adds each batch's counts to the running ones; ``classes`` is required on the
    first call.

    Parameters
    ----------
    alpha : float, default 1.0
        Additive smoothing. Must be at least 0; a negative alpha, or ``alpha = 0`` with ``force_alpha=True``,
        raises ``NotImplementedError``.
    force_alpha : bool, default True
        When False, an alpha below ``1e-10`` is replaced by ``1e-10``; when True, alpha is used as given.
    binarize : float or None, default 0.0
        Threshold for binarizing ``X``; None means ``X`` is already binary.
    fit_prior : bool, default True
        Learn class priors from the data; when False, use a uniform prior.
    class_prior : array-like of shape (n_classes,), default None
        Given class priors (nonnegative); overrides ``fit_prior``.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Class labels.
    class_count_ : array of shape (n_classes,)
        Number (or weighted number) of training rows per class.
    class_log_prior_ : array of shape (n_classes,)
        Log prior of each class.
    feature_count_ : array of shape (n_classes, n_features)
        Number of rows per class in which each feature is 1.
    feature_log_prob_ : array of shape (n_classes, n_features)
        Smoothed log probability that each feature is 1 given the class.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; prediction runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.integers(0, 2, (1000, 20)).astype(np.float32)
    >>> y = rng.integers(0, 2, 1000)
    >>> model = mojolearn.BernoulliNB().fit(X, y)
    """
    _parameters = ("alpha", "force_alpha", "binarize", "fit_prior", "class_prior", "device")
    #: the meta-estimators run this class through its native member entry
    #: (core/naive_bayes_member.mojo; dense X).
    _mojolearn_member = (9, 2)
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    def __init__(self, *, alpha=1.0, force_alpha=True, binarize=0.0, fit_prior=True, class_prior=None, device=None):
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.binarize = binarize
        self.fit_prior = fit_prior
        self.class_prior = class_prior
        self.device = device


# ---------------------------------------------------------------- discriminant analysis


# solver 'svd': sklearn's two SVDs are symmetric eigendecompositions of the
# Gram matrices (cyclic Jacobi, x_prep/eigh.mojo), so scalings_ and transform
# match sklearn up to each component's sign. 'lsqr' is the pooled class
# covariance then lstsq's minimum-norm solve through its eigendecomposition
# (sklearn's `_solve_lstsq`); 'eigen' solves Sb v = e Sw v as
# Sw^-1/2 Sb Sw^-1/2 (`_solve_eigen`). A covariance_estimator object is
# refused at fit (its Python `fit` would run inside the runtime).
class LinearDiscriminantAnalysis(_Classifier):
    """Linear discriminant analysis classifier and supervised dimensionality reduction.

    Follows scikit-learn's ``LinearDiscriminantAnalysis``. It fits one Gaussian per class with a shared
    covariance, classifies by the resulting linear decision function, and ``transform`` projects onto the
    most discriminative directions. Computation is float32.

    With ``solver='svd'`` the projection directions (``scalings_`` and ``transform``) match
    scikit-learn's up to the sign of each component, and the decision function matches outright.

    Parameters
    ----------
    solver : {'svd', 'lsqr', 'eigen'}, default 'svd'
        ``'svd'`` needs no covariance matrix. ``'lsqr'`` solves with the pooled class covariance
        (minimum-norm least squares) and has no ``transform``. ``'eigen'`` solves the generalized
        eigenproblem between the between-class and within-class scatter; it raises ``ValueError`` when
        the within-class covariance is not positive definite.
    shrinkage : {None, 'auto'} or float, default None
        Covariance shrinkage for ``'lsqr'`` and ``'eigen'``: ``'auto'`` uses the Ledoit-Wolf estimate
        on standardized classes, a float in ``[0, 1]`` sets it directly. With ``solver='svd'`` it raises
        ``NotImplementedError``.
    priors : array-like of shape (n_classes,), default None
        Class priors (nonnegative); renormalized when they do not sum to one. None uses the class
        frequencies.
    n_components : int, default None
        Number of components kept by ``transform``, at most ``min(n_classes - 1, n_features)``
        (``ValueError`` otherwise). None keeps that maximum.
    store_covariance : bool, default False
        Store the pooled within-class covariance in ``covariance_`` (always stored by ``'lsqr'`` and
        ``'eigen'``).
    tol : float, default 1e-4
        Threshold below which singular values are treated as zero by ``'svd'``.
    covariance_estimator : None, default None
        Choose native covariance estimation with ``solver`` and ``shrinkage``.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Class labels.
    coef_ : array of shape (n_classes, n_features), or (1, n_features) for two classes
        Weights of the decision function.
    intercept_ : array of shape (n_classes,), or (1,) for two classes
        Intercepts of the decision function.
    means_ : array of shape (n_classes, n_features)
        Class means.
    priors_ : array of shape (n_classes,)
        Class priors used.
    xbar_ : array of shape (n_features,)
        Overall mean.
    scalings_ : array of shape (n_features, rank)
        Projection directions.
    explained_variance_ratio_ : array of shape (n_components,)
        Share of between-class variance explained by each component.
    covariance_ : array of shape (n_features, n_features)
        Pooled within-class covariance, when stored.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; prediction runs in the same mode.

    Notes
    -----
    Fit raises ``ValueError`` with fewer than two classes or with no more rows than classes.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 8), dtype=np.float32)
    >>> y = rng.integers(0, 3, 1000)
    >>> lda = mojolearn.LinearDiscriminantAnalysis(n_components=2).fit(X, y)
    >>> Z = lda.transform(X)
    """

    #: the meta-estimators run this class through its native member entry
    #: (core/discriminant_member.mojo; dense X).
    _mojolearn_member = (10, 0)
    _mojolearn_native_public = True
    _parameters = ("solver", "shrinkage", "priors", "n_components", "store_covariance", "tol",
                   "covariance_estimator", "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    #: Output names `lineardiscriminantanalysis0`, ..., scikit-learn's (bindings/feature_names_pack.mojo; the
    #: count is the fitted `_max_components`, scikit-learn's `_n_features_out`); with it the class has
    #: `set_output`.
    get_feature_names_out = names_rule(PREFIXED, "_max_components", 0)

    def __init__(self, solver="svd", shrinkage=None, priors=None, n_components=None, store_covariance=False,
                 tol=1e-4, covariance_estimator=None, device=None):
        return _CLS_CALL(self, "initialize", (solver, shrinkage, priors, n_components, store_covariance,
                                             tol, covariance_estimator, device), _CLS_CONTEXT)

    def get_params(self, deep=True):
        """Return the constructor parameters as a dict.

        Parameters
        ----------
        deep : bool, default True
            Accepted for scikit-learn compatibility.

        Returns
        -------
        dict
            Parameter names mapped to their values.
        """
        return _CLS_CALL(self, "get_params", (deep,), _CLS_CONTEXT)

    def set_params(self, **params):
        """Set constructor parameters and return this estimator.

        Parameters
        ----------
        **params
            Constructor parameter names and their new values.

        Returns
        -------
        self
            This estimator with its updated parameters.
        """
        return _CLS_CALL(self, "set_params", (params,), _CLS_CONTEXT)

    def fit(self, X, y):
        return _CLS_CALL(self, "fit", (X, y), _CLS_CONTEXT)

    def predict(self, X):
        """Predict the class of each input row."""
        return _CLS_CALL(self, "predict", (X,), _CLS_CONTEXT)

    def predict_proba(self, X):
        """Return class probabilities in the order of ``classes_``."""
        return _CLS_CALL(self, "predict_proba", (X,), _CLS_CONTEXT)

    def predict_log_proba(self, X):
        """Return log class probabilities in the order of ``classes_``."""
        return _CLS_CALL(self, "predict_log_proba", (X,), _CLS_CONTEXT)

    def predict_joint_log_proba(self, X):
        """Return the unnormalized log score of each row and class."""
        return _CLS_CALL(self, "predict_joint_log_proba", (X,), _CLS_CONTEXT)

    def score(self, X, y):
        """Return the fraction of correctly classified input rows."""
        return _CLS_CALL(self, "score", (X, y), _CLS_CONTEXT)

    def __sklearn_is_fitted__(self):
        return _CLS_CALL(self, "is_fitted", (), _CLS_CONTEXT)

    def decision_function(self, X):
        return _CLS_CALL(self, "decision_function", (X,), _CLS_CONTEXT)

    def transform(self, X):
        return _CLS_CALL(self, "transform", (X,), _CLS_CONTEXT)

    def fit_transform(self, X, y):
        return _CLS_CALL(self, "fit_transform", (X, y), _CLS_CONTEXT)


# Follows sklearn 1.9's QDA (solver, shrinkage, covariance_estimator). Per
# class, the eigendecomposition of the class covariance (divisor n_k) stands
# in for sklearn's SVD of the centered class rows (same S^2 / n_k, vectors up
# to sign). solver 'eigen' takes sklearn's `_cov(X_k, shrinkage)`.
# store_covariance under 'svd' is V diag(scalings) V^T, as sklearn forms it.
class QuadraticDiscriminantAnalysis(_Classifier):
    """Quadratic discriminant analysis classifier.

    Follows scikit-learn's ``QuadraticDiscriminantAnalysis``. It fits one Gaussian per class, each with
    its own covariance, and classifies by the resulting quadratic decision function. Computation is
    float32.

    Parameters
    ----------
    solver : {'svd', 'eigen'}, default 'svd'
        ``'svd'`` regularizes with ``reg_param``. ``'eigen'`` uses the empirical (optionally shrunk)
        class covariances and ignores ``reg_param``, as in scikit-learn.
    shrinkage : {None, 'auto'} or float, default None
        Covariance shrinkage for ``'eigen'``: ``'auto'`` uses the Ledoit-Wolf estimate, a float in
        ``[0, 1]`` sets it directly. With ``solver='svd'`` it raises ``NotImplementedError``.
    priors : array-like of shape (n_classes,), default None
        Class priors (nonnegative). None uses the class frequencies.
    reg_param : float, default 0.0
        Regularization of the class covariances under ``'svd'``.
    store_covariance : bool, default False
        Store each class covariance in ``covariance_``.
    tol : float, default 1e-4
        A class whose scalings are not all above ``tol`` is rejected with ``ValueError`` (its
        covariance is not full rank).
    covariance_estimator : None, default None
        Choose native covariance estimation with ``solver`` and ``shrinkage``.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Class labels.
    means_ : array of shape (n_classes, n_features)
        Class means.
    priors_ : array of shape (n_classes,)
        Class priors used.
    rotations_ : list of arrays
        Per class, the (n_features, n_features) eigenvectors of its covariance.
    scalings_ : list of arrays
        Per class, the (n_features,) variances along those eigenvectors.
    covariance_ : list of arrays
        Per class covariance, when ``store_covariance=True``.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; prediction runs in the same mode.

    Notes
    -----
    Fit raises ``ValueError`` with fewer than two classes or when a class has a single row.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.random((1000, 4), dtype=np.float32)
    >>> y = rng.integers(0, 2, 1000)
    >>> model = mojolearn.QuadraticDiscriminantAnalysis().fit(X, y)
    """

    #: the meta-estimators run this class through its native member entry
    #: (core/discriminant_member.mojo; dense X).
    _mojolearn_member = (10, 1)
    _parameters = ("solver", "shrinkage", "priors", "reg_param", "store_covariance", "tol", "covariance_estimator",
                   "device")
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    def __init__(self, *, solver="svd", shrinkage=None, priors=None, reg_param=0.0, store_covariance=False,
                 tol=1e-4, covariance_estimator=None, device=None):
        self.solver = solver
        self.shrinkage = shrinkage
        self.priors = priors
        self.reg_param = reg_param
        self.store_covariance = store_covariance
        self.tol = tol
        self.covariance_estimator = covariance_estimator
        self.device = device

    def fit(self, X, y):
        return _CLS_CALL(self, "fit", (X, y), _CLS_CONTEXT)

    def decision_function(self, X):
        return _CLS_CALL(self, "decision_function", (X,), _CLS_CONTEXT)


class ComplementNB(_DiscreteNB):
    """Complement naive Bayes classifier, suited to imbalanced text data.

    Follows scikit-learn's ``ComplementNB``. Fit learns, for each class, the smoothed feature counts of
    all the other classes and stores their negated log share (normalized when ``norm=True``). As in
    scikit-learn, the class prior is used only when there is a single class. ``X`` must be nonnegative
    (``ValueError`` otherwise). Computation is float32.

    ``fit`` accepts ``sample_weight``, which weights the counts. ``partial_fit(X, y, classes=None,
    sample_weight=None)`` adds each batch's counts to the running ones; ``classes`` is required on the
    first call.

    Parameters
    ----------
    alpha : float, default 1.0
        Additive smoothing. Must be at least 0; a negative alpha, or ``alpha = 0`` with ``force_alpha=True``,
        raises ``NotImplementedError``.
    force_alpha : bool, default True
        When False, an alpha below ``1e-10`` is replaced by ``1e-10``; when True, alpha is used as given.
    fit_prior : bool, default True
        Learn class priors from the data; when False, use a uniform prior.
    class_prior : array-like of shape (n_classes,), default None
        Given class priors (nonnegative); overrides ``fit_prior``.
    norm : bool, default False
        Normalize the weights of each class.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Class labels.
    class_count_ : array of shape (n_classes,)
        Number (or weighted number) of training rows per class.
    class_log_prior_ : array of shape (n_classes,)
        Log prior of each class.
    feature_count_ : array of shape (n_classes, n_features)
        Sum of each feature per class.
    feature_log_prob_ : array of shape (n_classes, n_features)
        Class weights computed from the complement counts.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; prediction runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.integers(0, 5, (1000, 20)).astype(np.float32)
    >>> y = rng.integers(0, 3, 1000)
    >>> model = mojolearn.ComplementNB().fit(X, y)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"positive_only": True}
    _parameters = ("alpha", "force_alpha", "fit_prior", "class_prior", "norm", "device")
    #: the meta-estimators run this class through its native member entry
    #: (core/naive_bayes_member.mojo; dense X).
    _mojolearn_member = (9, 3)
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True
    _csr_ok = True
    _needs_min = True

    def __init__(self, *, alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None, norm=False, device=None):
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior
        self.norm = norm
        self.device = device


# partial_fit keeps n_categories_ as the accumulated counts' width; sklearn
# narrows it to the last batch's (naive_bayes/NOT_IMPLEMENTED.tsv).
class CategoricalNB(_DiscreteNB):
    """Naive Bayes classifier for categorical features.

    Follows scikit-learn's ``CategoricalNB``. Each column of ``X`` holds category indices ``0, 1, ...``.
    Fit counts each category per class and feature, smooths the counts by ``alpha`` and stores their log
    share of the class's rows. Negative values raise ``ValueError`` in fit; at prediction, a category
    index outside the fitted range raises ``IndexError``, as in scikit-learn. Computation is float32.

    ``fit`` accepts ``sample_weight``, which weights the counts. ``partial_fit(X, y, classes=None,
    sample_weight=None)`` adds each batch's category counts to the running ones, widening them as new
    categories appear; ``classes`` is required on the first call. After ``partial_fit``,
    ``n_categories_`` is the width of the accumulated counts (scikit-learn narrows it to the last
    batch's).

    Parameters
    ----------
    alpha : float, default 1.0
        Additive smoothing. Must be at least 0; a negative alpha, or ``alpha = 0`` with ``force_alpha=True``,
        raises ``NotImplementedError``.
    force_alpha : bool, default True
        When False, an alpha below ``1e-10`` is replaced by ``1e-10``; when True, alpha is used as given.
    fit_prior : bool, default True
        Learn class priors from the data; when False, use a uniform prior.
    class_prior : array-like of shape (n_classes,), default None
        Given class priors (nonnegative); overrides ``fit_prior``.
    min_categories : int or array-like of shape (n_features,), default None
        Minimum number of categories per feature; the count of categories is the larger of this and the
        largest index seen plus one.

    Attributes
    ----------
    classes_ : array of shape (n_classes,)
        Class labels.
    class_count_ : array of shape (n_classes,)
        Number (or weighted number) of training rows per class.
    class_log_prior_ : array of shape (n_classes,)
        Log prior of each class.
    category_count_ : list of arrays
        Per feature, an array of shape (n_classes, n_categories) of category counts.
    feature_log_prob_ : list of arrays
        Per feature, an array of shape (n_classes, n_categories) of smoothed log probabilities.
    n_categories_ : array of int64
        Number of categories of each feature.
    ``n_features_in_`` : int
        Number of columns seen in fit.
    numeric_mode_ : str
        Numeric mode the estimator was fitted in; prediction runs in the same mode.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.integers(0, 4, (1000, 6)).astype(np.float32)
    >>> y = rng.integers(0, 2, 1000)
    >>> model = mojolearn.CategoricalNB().fit(X, y)
    """
    # scikit-learn tags, read by `_mode.sklearn_tags`
    _sklearn_input_tags = {"positive_only": True, "categorical": True}
    _parameters = ("alpha", "force_alpha", "fit_prior", "class_prior", "min_categories", "device")
    #: the meta-estimators and the explainers run this class through its native member entry
    #: (core/naive_bayes_member.mojo kind 4; dense X).
    _mojolearn_member = (9, 4)
    #: This class takes `device=`: the check builds its other side as the same
    #: estimator on the other device, in this process (`_check_both.on_device`).
    _mojolearn_device = True

    def __init__(self, *, alpha=1.0, force_alpha=True, fit_prior=True, class_prior=None, min_categories=None,
                 device=None):
        self.alpha = alpha
        self.force_alpha = force_alpha
        self.fit_prior = fit_prior
        self.class_prior = class_prior
        self.min_categories = min_categories
        self.device = device

    def fit(self, X, y, sample_weight=None):
        return _CLS_CALL(self, "fit", (X, y, sample_weight), _CLS_CONTEXT)

    def partial_fit(self, X, y, classes=None, sample_weight=None):
        return _CLS_CALL(self, "partial_fit", (X, y, classes, sample_weight), _CLS_CONTEXT)


# Import-time connection; `_Prog.run` hands each program off once to Mojo.
from ._native_arena_prog import connect as _connect_arena_prog
_PROG_CALL, _PROG_CONTEXT = _connect_arena_prog(
    "x_prep", _Prog, _Scratch, {v: k for k, v in _OPS.items()})  # glue: the stage names of the profiling line, once at import


# Import-time connection; the naive Bayes and discriminant-analysis classifiers
# hand each public operation off once to Mojo (bindings/prep_classify_native_door.mojo).
from ._native_prep_classify_bridge import connect as _connect_classify
_CLS_CALL, _CLS_CONTEXT = _connect_classify(
    {GaussianNB: "gnb", MultinomialNB: "mnb", BernoulliNB: "bnb", ComplementNB: "cnb", CategoricalNB: "cat",
     LinearDiscriminantAnalysis: "lda", QuadraticDiscriminantAnalysis: "qda"}, _PROG_CONTEXT)
