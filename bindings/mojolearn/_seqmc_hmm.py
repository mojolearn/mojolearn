# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Hidden Markov models with categorical and Gaussian emissions (lane nf-particle-hmm, 2026-12-01).

Every public method is one native call of the family's entry (`_seqmc_door.py`, bindings/seqmc_family_door.mojo,
bindings/seqmc_hmm_door.mojo), which reads the inputs, runs seqmc/hmm.mojo on the GPU or the host cores and
publishes the results.
"""
from ._seqmc_door import CALL as _CALL, CONTEXT as _CONTEXT, HMM_FIT, HMM_INFER, GET_PARAMS, SET_PARAMS, VENDOR_USED
from ._mode import CheckMixin as _CheckMixin, SklearnTagsMixin as _SklearnTagsMixin
from . import _digest_fields
from . import _digest_rows_seqmc  # noqa: F401 - the family's digest rows, before any class (lane cov-nf-a)

__all__ = ["CategoricalHMM", "GaussianHMM", "ConvergenceMonitor"]

# the emission kinds of seqmc/hmm.mojo
_CATEGORICAL = 0
_GAUSSIAN = 1
# the `what` words of bindings/seqmc_hmm_door.mojo `seqmc_hmm_infer`
_SCORE = 0
_SCORE_SAMPLES = 1
_PREDICT_PROBA = 2
_PREDICT = 3
_DECODE = 4


class ConvergenceMonitor:
    """The record of a Baum-Welch fit, as hmmlearn's ``ConvergenceMonitor``.

    Parameters
    ----------
    tol : float
        The fit stops when the log-likelihood gains less than this from one iteration to the next.
    n_iter : int
        The largest number of iterations.
    verbose : bool
        Kept for hmmlearn compatibility; nothing is printed.

    Attributes
    ----------
    history : Array of shape (2,) or fewer, float64
        The log-likelihoods of the last two iterations (each computed before that iteration's update).
    iter : int
        Iterations made.
    converged : bool
        True when the gain fell below `tol` or the iteration limit was reached (hmmlearn's rule).
    """

    def __init__(self, tol, n_iter, verbose):
        self.tol = tol
        self.n_iter = n_iter
        self.verbose = verbose
        self.history = ()
        self.iter = 0
        self.converged = False


class _BaseHMM:
    _KIND = _CATEGORICAL
    _PARAM_NAMES = ()

    # Device-selectable (lane tfix-a, 2026-12-05): fit and every answer call (score, score_samples, predict_proba,
    # predict, decode) read `device` and run on the image it names, the host column for device="cpu" beside a GPU set
    # (bindings/seqmc_hmm_door.mojo `seqmc_hmm_fit` and `seqmc_hmm_infer`: `seq_device`, then
    # bindings/seqmc_unpack.mojo `seq_image`). The fitted state is the instance dictionary.
    _mojolearn_device = True

    # `digest_` and `training_digest_` (lane cov-nf-a, 2026-12-01): the shared properties of _mode.CheckMixin (one
    # native call each). A fitted model's digest: startprob_, transmat_, emissionprob_ or means_ and covars_, and the
    # parameters the answer calls read (bindings/mojolearn/_digest_rows_seqmc.py); `monitor_` (the fit's record) is not
    # hashed. CheckMixin's `check` method is not taken (this lane adds none); `mojolearn.check`'s twin of a
    # device-selectable class is the default one. Nothing per call.
    digest_ = vars(_CheckMixin)["digest_"]
    training_digest_ = vars(_CheckMixin)["training_digest_"]
    # scikit-learn's tag protocol and fitted test (lane tfix-c, 2026-12-05): the two methods of _mode.SklearnTagsMixin,
    # taken as the digest properties are, so `clone`, `Pipeline`, `GridSearchCV` and `check_is_fitted` accept the
    # model as they accept hmmlearn's (an sklearn BaseEstimator). Read only when scikit-learn asks; nothing per call.
    __sklearn_tags__ = vars(_SklearnTagsMixin)["__sklearn_tags__"]
    __sklearn_is_fitted__ = vars(_SklearnTagsMixin)["__sklearn_is_fitted__"]

    def fit(self, X, lengths=None):
        """Estimate the parameters by Baum-Welch (expectation-maximization).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Observations of every sequence, one after another.
        lengths : array-like of int of shape (n_sequences,) or None, default None
            Length of each sequence in X; they must sum to ``n_samples``. None means X is one sequence.

        Returns
        -------
        self
            The fitted model, with ``monitor_`` holding the iteration record.
        """
        return _CALL(HMM_FIT, (self, X, lengths, ConvergenceMonitor(self.tol, self.n_iter, self.verbose),
                               self._KIND), _CONTEXT)

    def score(self, X, lengths=None):
        """Log-likelihood of X under the model (the sum over the sequences).

        Returns
        -------
        float
        """
        return _CALL(HMM_INFER, (self, X, lengths, _SCORE, None, self._KIND), _CONTEXT)

    def score_samples(self, X, lengths=None):
        """Log-likelihood of X and the posterior probability of each state at each observation.

        Returns
        -------
        log_prob : float
        posteriors : Array of shape (n_samples, n_components), float64
            Each row sums to one; the rows of a sequence that has zero probability under the model are NaN.
        """
        return _CALL(HMM_INFER, (self, X, lengths, _SCORE_SAMPLES, None, self._KIND), _CONTEXT)

    def predict_proba(self, X, lengths=None):
        """Posterior probability of each state at each observation (forward-backward).

        Returns
        -------
        Array of shape (n_samples, n_components), float64
        """
        return _CALL(HMM_INFER, (self, X, lengths, _PREDICT_PROBA, None, self._KIND), _CONTEXT)

    def predict(self, X, lengths=None):
        """Most likely state of each observation, by the model's ``algorithm``.

        Returns
        -------
        Array of shape (n_samples,), int64
        """
        return _CALL(HMM_INFER, (self, X, lengths, _PREDICT, None, self._KIND), _CONTEXT)

    def decode(self, X, lengths=None, algorithm=None):
        """Most likely state sequence and its score.

        Parameters
        ----------
        algorithm : {'viterbi', 'map'} or None, default None
            'viterbi' returns the most probable path and its log-probability; 'map' takes each observation's most
            probable state and returns the sum of those posterior probabilities as the score (hmmlearn's value).
            None uses the model's ``algorithm``. On equal scores the lowest state index is chosen, on every device.

        Returns
        -------
        log_prob : float
        state_sequence : Array of shape (n_samples,), int64
        """
        return _CALL(HMM_INFER, (self, X, lengths, _DECODE, algorithm, self._KIND), _CONTEXT)

    def vendor_used(self):
        """The backend this model runs on.

        Returns
        -------
        str
            ``'cpu'`` for a ``device="cpu"`` model or a CPU-only installation, otherwise this installation's
            vendor (``'metal'``, ``'cuda'`` or ``'hip'``), read from the compiled binary the model's calls use.
        """
        return _CALL(VENDOR_USED, (self,), _CONTEXT)

    def get_params(self, deep=True):
        """Return the constructor parameters as a dictionary."""
        return _CALL(GET_PARAMS, (self, self._PARAM_NAMES), _CONTEXT)

    def set_params(self, **params):
        """Set constructor parameters and return the model."""
        return _CALL(SET_PARAMS, (self, self._PARAM_NAMES, params), _CONTEXT)


class CategoricalHMM(_BaseHMM):
    """Hidden Markov model with categorical (discrete) emissions.

    Follows hmmlearn's ``CategoricalHMM``: each hidden state emits one of ``n_features`` symbols with its own
    probabilities. Fitting is Baum-Welch with Dirichlet priors on the start, transition and emission
    probabilities; decoding is Viterbi or posterior (MAP). Many sequences are processed at once, one per GPU
    thread. Computation is float32 with a fixed summation order, so every device returns the same bits.

    Parameters
    ----------
    n_components : int, default 1
        Number of hidden states.
    startprob_prior, transmat_prior, emissionprob_prior : float, default 1.0
        Dirichlet concentrations of the start, transition and emission probabilities (1.0: maximum likelihood).
        Arrays are not accepted.
    n_features : int or None, default None
        Number of symbols; None takes the largest symbol of the first fit plus one.
    algorithm : {'viterbi', 'map'}, default 'viterbi'
        Decoder used by `predict` and `decode`.
    random_state : int or None, default None
        Seed of the initial emission probabilities (None is 0). The draw is a counter-based stream keyed by this
        integer, the same on every device; it is not NumPy's draw, so the start differs from hmmlearn's for the
        same seed. A NumPy generator raises ValueError.
    n_iter : int, default 10
        Largest number of Baum-Welch iterations.
    tol : float, default 1e-2
        The fit stops when the log-likelihood gains less than this.
    verbose : bool, default False
        Must be False; read ``monitor_`` after the fit.
    params, init_params : str, default 'ste'
        Letters of the parameters updated by the fit ('s' start, 't' transitions, 'e' emissions) and initialized
        before it (uniform start and transitions, random emissions).
    implementation : {'log', 'scaling'}, default 'log'
        Accepted for hmmlearn compatibility: both give the same result here (scaled recursions with log-shifted
        emissions).
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs: None on this installation's device, 'gpu' on the GPU, 'cpu' on the CPU. Every
        device returns the same result.

    Attributes
    ----------
    startprob_ : Array of shape (n_components,), float64
    transmat_ : Array of shape (n_components, n_components), float64
        Row i is the distribution of the next state after state i.
    emissionprob_ : Array of shape (n_components, n_features), float64
    monitor_ : ConvergenceMonitor

    Examples
    --------
    >>> import mojolearn
    >>> X = [[0], [1], [1], [0], [2], [2], [1], [0]]
    >>> model = mojolearn.CategoricalHMM(n_components=2, n_iter=5, random_state=0).fit(X)
    >>> model.predict(X).shape
    (8,)
    """

    _KIND = _CATEGORICAL
    _PARAM_NAMES = ("n_components", "startprob_prior", "transmat_prior", "emissionprob_prior", "n_features",
                    "algorithm", "random_state", "n_iter", "tol", "verbose", "params", "init_params",
                    "implementation", "device")

    def __init__(self, n_components=1, startprob_prior=1.0, transmat_prior=1.0, *, emissionprob_prior=1.0,
                 n_features=None, algorithm="viterbi", random_state=None, n_iter=10, tol=1e-2, verbose=False,
                 params="ste", init_params="ste", implementation="log", device=None):
        self.n_components = n_components
        self.startprob_prior = startprob_prior
        self.transmat_prior = transmat_prior
        self.emissionprob_prior = emissionprob_prior
        self.n_features = n_features
        self.algorithm = algorithm
        self.random_state = random_state
        self.n_iter = n_iter
        self.tol = tol
        self.verbose = verbose
        self.params = params
        self.init_params = init_params
        self.implementation = implementation
        self.device = device


class GaussianHMM(_BaseHMM):
    """Hidden Markov model with Gaussian emissions.

    Follows hmmlearn's ``GaussianHMM`` with diagonal or spherical covariances: each hidden state emits a vector
    from its own normal distribution. Fitting is Baum-Welch with hmmlearn's priors; decoding is Viterbi or
    posterior (MAP). Many sequences are processed at once, one per GPU thread. Computation is float32 with a fixed
    summation order, so every device returns the same bits.

    Parameters
    ----------
    n_components : int, default 1
        Number of hidden states.
    covariance_type : {'diag', 'spherical'}, default 'diag'
        'diag': one variance per state and feature; 'spherical': one variance per state. 'full' and 'tied' raise
        ValueError.
    min_covar : float, default 1e-3
        Added to the data's variances when the covariances are initialized.
    startprob_prior, transmat_prior : float, default 1.0
        Dirichlet concentrations of the start and transition probabilities.
    means_prior, means_weight : float, default 0
        Normal prior on the means (hmmlearn's MAP update).
    covars_prior : float, default 1e-2
    covars_weight : float, default 1
        Inverse-gamma prior on the variances (hmmlearn's MAP update).
    algorithm : {'viterbi', 'map'}, default 'viterbi'
    random_state : int or None, default None
        Accepted for hmmlearn compatibility; the Gaussian initialization draws nothing.
    n_iter : int, default 10
    tol : float, default 1e-2
    verbose : bool, default False
        Must be False; read ``monitor_`` after the fit.
    params, init_params : str, default 'stmc'
        Letters of the parameters updated ('s' start, 't' transitions, 'm' means, 'c' covariances) and initialized.
        The means are initialized to the n_components observations at evenly spaced rows of X (hmmlearn runs
        k-means there); the variances to each feature's variance over X plus ``min_covar``. To start elsewhere,
        set ``means_`` and remove 'm' from ``init_params``.
    implementation : {'log', 'scaling'}, default 'log'
        Accepted for hmmlearn compatibility: both give the same result here.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. Every device returns the same result.

    Attributes
    ----------
    startprob_ : Array of shape (n_components,), float64
    transmat_ : Array of shape (n_components, n_components), float64
    means_ : Array of shape (n_components, n_features), float64
    covars_ : Array of shape (n_components, n_features, n_features), float64
        The covariance matrices (diagonal). To set them, assign the (n_components, n_features) variances (diag)
        or the (n_components,) variances (spherical), as hmmlearn's setter accepts.
    n_features : int
    monitor_ : ConvergenceMonitor

    Examples
    --------
    >>> import mojolearn
    >>> X = [[0.1], [0.3], [5.2], [4.9], [0.2], [5.1]]
    >>> model = mojolearn.GaussianHMM(n_components=2, n_iter=5).fit(X)
    >>> model.means_.shape
    (2, 1)
    """

    _KIND = _GAUSSIAN
    _PARAM_NAMES = ("n_components", "covariance_type", "min_covar", "startprob_prior", "transmat_prior",
                    "means_prior", "means_weight", "covars_prior", "covars_weight", "algorithm", "random_state",
                    "n_iter", "tol", "verbose", "params", "init_params", "implementation", "device")

    def __init__(self, n_components=1, covariance_type="diag", min_covar=1e-3, startprob_prior=1.0,
                 transmat_prior=1.0, means_prior=0, means_weight=0, covars_prior=1e-2, covars_weight=1,
                 algorithm="viterbi", random_state=None, n_iter=10, tol=1e-2, verbose=False, params="stmc",
                 init_params="stmc", implementation="log", device=None):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.min_covar = min_covar
        self.startprob_prior = startprob_prior
        self.transmat_prior = transmat_prior
        self.means_prior = means_prior
        self.means_weight = means_weight
        self.covars_prior = covars_prior
        self.covars_weight = covars_weight
        self.algorithm = algorithm
        self.random_state = random_state
        self.n_iter = n_iter
        self.tol = tol
        self.verbose = verbose
        self.params = params
        self.init_params = init_params
        self.implementation = implementation
        self.device = device


# glue: once per class, its rows of the digest tables (CheckMixin declares its own subclasses)
for _cls in (_BaseHMM, CategoricalHMM, GaussianHMM):  # glue: the module's three classes, once at import
    _digest_fields.declare(_cls)
del _cls
