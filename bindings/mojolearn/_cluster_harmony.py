# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Harmony batch integration (bindings/cluster_fit_public_native_pack.mojo).

Its public name is held by `_expansion_cluster.py`, which imports this
module; `_cluster_common.py` holds the base and the family owner.
"""
from ._cluster_common import _NATIVE, _NATIVE_CONTEXT, _XCluster, _enter_cluster_class


class Harmony(_XCluster):
    """Harmony batch integration of a cell embedding.

    Follows Korsunsky et al. (2019), R harmony and harmonypy's ``run_harmony``: cells are softly
    clustered on the unit-normalized embedding (typically PCA) with a diversity penalty that
    favors clusters mixing every batch, then each cluster removes its batch effects from the
    embedding by a ridge regression, whose intercepts are the next clusters' centroids. The two
    steps repeat until the objective stops decreasing. The corrected embedding is in
    `embedding_`; build the neighbor graph, clusters and UMAP from it. Every batch takes part in
    every cluster's regression (harmonypy's ``batch_prop_cutoff`` of 0).

    Several batch keys (harmonypy's ``vars_use``, such as the sample and the technology) are
    passed as a list of label arrays, one per key, in ``fit(X, [sample, tech])``; `theta` and
    `lamb` then take one value per key, in the same order.

    The clustering starts from k-means centroids (k-means++, ten initializations, seeded by
    `random_state`). The update blocks of each clustering pass visit the cells in an order
    drawn from `random_state`. Computation is float32.

    Parameters
    ----------
    n_clusters : int or None, default None
        Number of soft clusters. None uses ``min(round(n_samples / 30), 100)`` (Python's ``round``, a
        half to the even integer), at least 1, as harmonypy.
    theta : float, list of float or None, default 2.0
        Diversity penalty, one value for every batch covariate or one per covariate. 0 turns
        the penalty off. None is 2.0.
    sigma : float, default 0.1
        Width of the soft clustering; larger values give softer assignments.
    lamb : float, list of float or None, default None
        Ridge penalty of the correction, one value or one per covariate (positive). None (or
        -1) estimates it in each cluster as ``alpha`` times the expected number of cells of each
        batch in that cluster, as harmonypy and R harmony.
    alpha : float, default 0.2
        Scale of the estimated ridge penalty when ``lamb`` is None. Must be positive.
    tau : float, default 0.0
        Protection of small batches: with ``tau > 0`` the penalty of a batch level with N
        cells is scaled by ``1 - exp(-(N / (n_clusters * tau))**2)``.
    block_size : float, default 0.05
        Fraction of the cells updated together; each pass uses ``ceil(1 / block_size)``
        blocks.
    max_iter_harmony : int, default 10
        Maximum number of cluster-and-correct rounds.
    max_iter_kmeans : int, default 4
        Maximum number of clustering iterations in a round.
    epsilon_cluster : float, default 1e-3
        Relative change of the objective (over a window of three iterations) that ends a
        round's clustering.
    epsilon_harmony : float, default 1e-2
        Relative decrease of the objective between rounds that ends the fit.
    reference_values : label, list of labels or None, default None
        Batch labels (of any covariate) whose cells are not moved, as R harmony's ``reference_values``:
        the correction leaves those levels out of its design, and a cell holding one of them keeps its
        intercept at zero, so the other batches are corrected toward the reference. None corrects every
        batch. A value that matches no batch label raises ValueError.
    random_state : int or None, default 0
        Seed of the k-means initialization and of the update order. None is 0.
    numeric_mode : {'identical', 'fast'} or None, default None
        Numeric mode for this estimator. None uses the process default.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the
        CPU and 'gpu' requires a GPU installation.

    Attributes
    ----------
    embedding_ : Array of shape (n_samples, n_features), float32
        The batch-corrected embedding.
    R_ : Array of shape (n_samples, n_clusters_), float32
        Soft cluster assignment of each cell (rows sum to one).
    cluster_centers_ : Array of shape (n_clusters_, n_features), float32
        Unit-norm cluster centroids of the last round.
    objective_ : list of float
        Objective after the initialization and after each round, scaled by
        ``2000 / n_samples`` as harmonypy's ``objective_harmony``.
    n_iter_ : int
        Number of rounds run.
    converged_ : bool
        Whether the objective converged before `max_iter_harmony` rounds.
    n_clusters_ : int
        Number of clusters used.
    n_features_in_ : int
        Number of embedding dimensions seen in `fit`.

    Examples
    --------
    >>> import numpy as np, mojolearn
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(600, 20)).astype(np.float32)
    >>> batch = rng.integers(0, 2, 600)
    >>> X[batch == 1] += 0.5
    >>> Z = mojolearn.Harmony(random_state=0).fit_transform(X, batch)
    """
    _mojolearn_device = True

    def __init__(self, n_clusters=None, *, theta=2.0, sigma=0.1, lamb=None, alpha=0.2, tau=0.0, block_size=0.05,
                 max_iter_harmony=10, max_iter_kmeans=4, epsilon_cluster=1e-3, epsilon_harmony=1e-2,
                 reference_values=None, random_state=0, numeric_mode=None, device=None):
        self.n_clusters = n_clusters
        self.theta = theta
        self.sigma = sigma
        self.lamb = lamb
        self.alpha = alpha
        self.tau = tau
        self.block_size = block_size
        self.max_iter_harmony = max_iter_harmony
        self.max_iter_kmeans = max_iter_kmeans
        self.epsilon_cluster = epsilon_cluster
        self.epsilon_harmony = epsilon_harmony
        self.reference_values = reference_values
        self.random_state = random_state
        self.numeric_mode = numeric_mode
        self.device = device

    def fit(self, X, batch):
        """Integrate the batches of the embedding `X`.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Cell embedding, such as the leading principal components, converted to float32.
            NaN or infinity raises ValueError.
        batch : array-like of shape (n_samples,), or list or tuple of them
            Batch label of each cell, or one label array per batch covariate (such as
            sample and technology) to correct several at once.

        Returns
        -------
        self : Harmony
            The fitted estimator.

        Raises
        ------
        ValueError
            If `batch` has a different length than `X`, or a parameter is out of range.
        """
        # The trailing None is the lifecycle's y slot (a cluster fit's last
        # argument is validated as y and not passed on); `batch` is the
        # algorithm's args[2].
        return _NATIVE(self, "family_cfa_harmony_fit", (None, X, batch, None), _NATIVE_CONTEXT)

    def fit_transform(self, X, batch):
        """Integrate the batches of `X` and return the corrected embedding.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Cell embedding, converted to float32.
        batch : array-like of shape (n_samples,), or list or tuple of them
            Batch label of each cell, or one label array per batch covariate.

        Returns
        -------
        embedding : Array of shape (n_samples, n_features), float32
            The batch-corrected embedding (`embedding_`).
        """
        return _NATIVE(self, "family_cfa_harmony_fit_transform", (None, X, batch, None), _NATIVE_CONTEXT)


# glue: once at import. The cluster door holds this class's public name and
# the family's fixed tables; imported first, this module imports it, and it
# imports every cluster algorithm module (this one included).
# Fixed fields replaced by the existing native fit owners, for callback-free release.
_enter_cluster_class(Harmony, ('R_', 'cluster_centers_', 'converged_', 'embedding_', 'n_clusters_', 'n_features_in_', 'n_iter_', 'objective_'))
from . import _expansion_cluster  # noqa: E402,F401
