# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TSNE: the manifold family's t-SNE (bindings/mani_tsne_native_unpack.mojo
through the manifold owner) and that owner's connection.

Its public name is held by `_expansion_ann.py` (and `manifold`), which
imports this module.
"""
# glue: once at import: the class keeps `mojolearn._expansion_ann` as its
# module (`_native_runtime_manifold_bridge` keys TSNE's methods by it).
globals()["__name__"] = __package__ + "._expansion_ann"
from ._mode import NumericModeMixin

# The compiled family owner, connected once at import: TSNE's `fit` and
# `fit_transform` are one native call each (bindings/mani_tsne_native_unpack.mojo).
from . import _native_runtime_manifold_bridge
_NATIVE, _NATIVE_CONTEXT = _native_runtime_manifold_bridge.connect("_mojolearn_x_ann", "_mojolearn_estimators")


# IDENTICAL by construction (x_ann/tsne_core.mojo): exact k-NN affinities
# with the reference's perplexity bisection, attractive term over the sparse
# P, exact repulsion (no Barnes-Hut atomics), sklearn's gains/momentum
# optimizer. The 'pca' and 'random' starts are built in the binding
# (x_ann/tsne_init.mojo): 'pca' scales mojolearn's PCA embedding by the first
# column's standard deviation (one correctly rounded sum, so no platform's
# summation order enters) with one float32 divide and one float32 multiply per
# element; 'random' draws from the seeded Mojo stream (uniform_init_f32),
# whose integer-to-double draw is exact on every platform.
class TSNE(NumericModeMixin):
    """t-distributed Stochastic Neighbor Embedding (t-SNE) into two dimensions.

    Follows scikit-learn's ``TSNE`` (and cuML's): affinities from exact
    k-nearest neighbors with the perplexity search, then gradient descent with
    scikit-learn's gains and momentum, using early exaggeration for the first
    250 iterations. Unlike scikit-learn's default Barnes-Hut method, the
    repulsive forces are computed exactly, and the optimizer always runs
    exactly `max_iter` iterations (there is no early stop when progress
    stalls). The computation runs in a fixed order, so results are
    reproducible.

    Parameters
    ----------
    n_components : int, default 2
        Dimension of the embedding, 1 or 2.
    perplexity : float, default 30.0
        Effective number of neighbors. Must be in ``(0, n_samples)``.
    early_exaggeration : float, default 12.0
        Factor applied to the attractive forces during the early phase.
    learning_rate : float or 'auto', default 'auto'
        Optimizer step size. 'auto' is scikit-learn's
        ``max(n_samples / early_exaggeration / 4, 50)``.
    post_exaggeration_learning_rate_factor : float, default 1.0
        Multiplies the step size for the iterations after the early
        exaggeration phase, which then use
        ``learning_rate * post_exaggeration_learning_rate_factor``. The default
        1.0 keeps one step size throughout, as scikit-learn does; 2.0 doubles
        it after the early phase, as cuML's ``TSNE`` does. Must be positive.
    max_iter : int, default 1000
        Number of optimization iterations, all of which run.
    init : {'pca', 'random'} or array-like of shape (n_samples, n_components), default 'pca'
        Initial embedding. 'pca' is mojolearn's PCA embedding scaled as
        scikit-learn scales it: divided by the first column's standard
        deviation and multiplied by 1e-4. mojolearn uses an exact
        eigensolver where scikit-learn uses a randomized one. 'random' draws
        uniformly from ``(-5e-5, 5e-5)`` seeded by `random_state`. An array is
        used as given.
    random_state : int, default 0
        Seed for the 'random' initialization.
    verbose : int, default 0
        Accepted for scikit-learn compatibility; ignored. Nothing is printed.
    n_jobs : int or None, default None
        Accepted for scikit-learn compatibility; ignored. The work runs on the
        device, not in host worker processes.
    numeric_mode : str or None, default None
        Numeric mode for this estimator; None uses the package default set
        with `mojolearn.set_numeric_mode`.

    Attributes
    ----------
    embedding_ : ndarray of shape (n_samples, 2), float32
        The embedding.
    kl_divergence_ : float
        Kullback-Leibler divergence after optimization.
    n_iter_ : int
        Number of iterations run (always `max_iter`).
    fit_loop_ : tuple of (int, float)
        The number of iterations the last fit ran (gradient steps,
        ``n_iter_``) and the time in milliseconds its iteration loop took,
        from the start of the first iteration to the end of the last.
    learning_rate_ : float
        The learning rate used, after resolving 'auto'.
    n_features_in_ : int
        Number of features seen during `fit`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> X = np.random.default_rng(0).random((1000, 8), dtype=np.float32)
    >>> embedding = mojolearn.TSNE(perplexity=30.0).fit_transform(X)
    >>> embedding.shape
    (1000, 2)

    Doubling the step size after the early exaggeration phase:

    >>> tsne = mojolearn.TSNE(post_exaggeration_learning_rate_factor=2.0)
    >>> tsne.fit_transform(X).shape
    (1000, 2)
    """

    _BINDING = "_mojolearn_x_ann"
    _EXPLORATION_MAX_ITER = 250

    # Takes `device=`: both images of a fit come from the estimator's binding
    # route (bindings/mani_tsne_native_unpack.mojo `_tsne_fit`).
    _mojolearn_device = True

    # scikit-learn's no-op keywords, at the class too: a model the archive door loads
    # (`cls.__new__`, bindings/host_archive_native_door.mojo) never ran __init__, and its
    # get_params reads these defaults (as `device` does).
    verbose = 0
    n_jobs = None

    def __init__(self, n_components=2, perplexity=30.0, early_exaggeration=12.0, learning_rate="auto",
                 max_iter=1000, init="pca", random_state=0, post_exaggeration_learning_rate_factor=1.0, *,
                 verbose=0, n_jobs=None, device=None):
        self.n_components = n_components
        self.perplexity = perplexity
        self.early_exaggeration = early_exaggeration
        self.learning_rate = learning_rate
        # release-0845: cuML's exact/barnes-hut schedule multiplies the rate by 2.0 after early
        # exaggeration (t_sne.pyx post_learning_rate); the kernels apply this factor there
        # (x_ann/tsne_device.mojo, x_ann/host/tsne_host.mojo tsne_fit_*). Last in the signature
        # so positional callers are unchanged.
        self.post_exaggeration_learning_rate_factor = post_exaggeration_learning_rate_factor
        self.max_iter = max_iter
        self.init = init
        self.random_state = random_state
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.device = device

    @_native_runtime_manifold_bridge.native_lifecycle
    def fit(self, X, y=None):
        """Compute the embedding of `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input rows, converted to float32.
        y : None
            Ignored.

        Returns
        -------
        self : TSNE
            The fitted estimator, with the result in `embedding_`.

        Raises
        ------
        ValueError
            If `n_components` is not 1 or 2, `perplexity` is out of range,
            `post_exaggeration_learning_rate_factor` is not positive, `init`
            is an unknown string, or an `init` array has the wrong shape.
        TypeError
            If `max_iter` or `random_state` is not an int.
        """
        return _NATIVE(self, "family_mani_tsne_fit", (None, None, X, y),
                       _NATIVE_CONTEXT)

    @_native_runtime_manifold_bridge.native_lifecycle
    def fit_transform(self, X, y=None):
        """Compute the embedding of `X` and return it.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input rows, converted to float32.
        y : None
            Ignored.

        Returns
        -------
        embedding : ndarray of shape (n_samples, n_components), float32
            The embedding, also stored in `embedding_`.
        """
        return _NATIVE(self, "family_mani_tsne_fit_transform",
                       (None, None, X, y), _NATIVE_CONTEXT)


# glue: once at import. The ANN door holds this class's public name; imported
# first, this module imports it, and it imports every ANN module (this one
# included).
import importlib as _importlib  # noqa: E402
_importlib.import_module(__package__ + "._expansion_ann")

