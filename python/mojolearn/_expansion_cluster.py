# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CLUSTER LANE'S PUBLIC DOOR.

Owned by the `cluster` expansion lane. `mojolearn/__init__.py` imports this
module and makes every name in `__all__` public as `mojolearn.<name>`; a name
that is already public is refused at import. Put the classes here, or import
them here from the lane's own modules. Two optional hooks route a SAVED model
to the CPU (`mojolearn.host_model`); `_classical_host.py` merges them when it is
first imported, after the package, so both may rely on every module existing:

  CLASSICAL_HOST_BASENAMES     {"_mojolearn_x_cluster": "_mojolearn_x_cluster_host"}
  def classical_host_formats() -> {"mojolearn-<format>-1": {"Estimator": HostEstimator}}
                               import `_classical_host` INSIDE it and subclass
                               its `_HostBound`; never import it at module level

The classes are defined one module per algorithm
(`_cluster_minibatch_kmeans.py`, `_cluster_bisecting_kmeans.py`,
`_cluster_mean_shift.py`, `_cluster_optics.py`, `_cluster_affinity.py`,
`_cluster_bayesian_mixture.py`, `_cluster_harmony.py`) over the shared part
`_cluster_common.py`; this door imports every one of them once, at its
import, holds every name it held when the classes were defined here (same
identity, `__module__` `mojolearn._expansion_cluster`), and then enters the
family's fixed tables, as it did after them.
"""
from ._cluster_common import (  # noqa: F401 - the shared names this door always held
    _backend, _buffer, Array, NumericModeMixin, _native_family_bridge, _NATIVE, _NATIVE_CONTEXT,
    _E_NEAREST, _E_DISTANCES, _E_MINIBATCH, _E_BISECT, _E_BISECT_PREDICT, _E_MEANSHIFT, _E_OPTICS,
    _E_AFFINITY, _E_BGMM, _E_BGMM_SCORE, _E_MINIBATCH_PARTIAL, _XCluster, _CentersMixin,
)

__all__ = ["MiniBatchKMeans", "BisectingKMeans", "MeanShift", "OPTICS", "AffinityPropagation", "BayesianGaussianMixture", "Harmony"]

#: name -> the algorithm module that defines it, in the order the names were
#: defined in this file before the classes moved to one module per algorithm.
_PARTS = {
    "MiniBatchKMeans": "_cluster_minibatch_kmeans", "BisectingKMeans": "_cluster_bisecting_kmeans",
    "MeanShift": "_cluster_mean_shift", "OPTICS": "_cluster_optics", "AffinityPropagation": "_cluster_affinity",
    "BayesianGaussianMixture": "_cluster_bayesian_mixture", "Harmony": "_cluster_harmony",
}


def _load_parts(namespace):
    # glue: once at import, the door's fixed algorithm modules, then their
    # names in their old order. By a name built at run time, not a static
    # import: tools/lane_select.py follows static imports, and a static edge
    # from this door (which every cluster lane reaches through `__init__.py`)
    # would hand every lane that runs one cluster algorithm every other one's
    # module. Each algorithm module imports this door back
    # (`__package__ + "._expansion_cluster"`, an edge the selector follows).
    import importlib
    modules = {}
    for part in dict.fromkeys(_PARTS.values()):  # glue: the door's algorithm modules, once at import
        modules[part] = vars(importlib.import_module(f"{__package__}.{part}"))
    for name, part in _PARTS.items():  # glue: the names this door holds, once at import
        namespace[name] = modules[part][name]


_load_parts(globals())
del _load_parts, _PARTS


# The tables below name classes of several algorithm modules; they are
# entered here, once at import, after every class exists (the names are this
# door's, bound by `_load_parts`).
# The fixed tables the native fits read (bindings/cluster_fit_public_native_pack.mojo):
# the class whose centers fit_predict/fit_transform fit, and OPTICS' metric
# codes (x_cluster/optics.mojo; minkowski is resolved by its `p`).
_native_family_bridge.tables(
    family_cfa_minibatch=MiniBatchKMeans,
    family_cfa_optics_metrics={"euclidean": 0, "l2": 0, "manhattan": 1, "cityblock": 1, "l1": 1, "chebyshev": 2,
                               "infinity": 2, "cosine": 4, "precomputed": 5},
)

# Fixed binding connections belong to package setup, never a model operation.
_native_family_bridge.connect_bindings("_mojolearn_x_cluster")
from ._native_owner_lifetime import connect_owner_context as _connect_cluster_owner_context
_connect_cluster_owner_context(_NATIVE_CONTEXT)


# Import-time schema only; runtime reads each admitted parameter natively.
from inspect import signature as _cluster_signature
_native_family_bridge.tables(
    cluster_public_parameters={cls: tuple(name for name in _cluster_signature(cls.__init__).parameters if name != "self")
                               for cls in (MiniBatchKMeans, BisectingKMeans, MeanShift, OPTICS,
                                           AffinityPropagation, BayesianGaussianMixture, Harmony)},
    cluster_public_array_parameters=("init", "seeds", "preference", "mean_prior", "covariance_prior", "metric_params"),
)
del _cluster_signature

# Fixed fields replaced by the existing native fit owners, for callback-free release.
_native_family_bridge.tables(cluster_public_replaced_fields={
    MiniBatchKMeans: ('_partial_batch', '_partial_init', '_partial_state', 'cluster_centers_', 'counts_', 'inertia_', 'labels_', 'n_features_in_', 'n_iter_', 'n_steps_'),
    BisectingKMeans: ('_tree_centers', 'cluster_centers_', 'inertia_', 'labels_', 'n_features_in_', 'tree_nodes_'),
    MeanShift: ('bandwidth_', 'cluster_centers_', 'labels_', 'n_features_in_', 'n_iter_'),
    OPTICS: ('cluster_hierarchy_', 'core_distances_', 'labels_', 'n_features_in_', 'ordering_', 'predecessor_', 'reachability_'),
    AffinityPropagation: ('affinity_matrix_', 'cluster_centers_', 'cluster_centers_indices_', 'labels_', 'message_diag_', 'n_features_in_', 'n_iter_'),
    Harmony: ('R_', 'cluster_centers_', 'converged_', 'embedding_', 'n_clusters_', 'n_features_in_', 'n_iter_', 'objective_'),
    BayesianGaussianMixture: ('_full_pchol', '_log_consts', '_score_words', '_warm', 'converged_', 'covariance_prior_', 'covariances_', 'degrees_of_freedom_', 'degrees_of_freedom_prior_', 'lower_bound_', 'mean_precision_', 'mean_precision_prior_', 'mean_prior_', 'means_', 'n_features_in_', 'n_iter_', 'precisions_cholesky_', 'weight_concentration_', 'weight_concentration_prior_', 'weights_'),
})
