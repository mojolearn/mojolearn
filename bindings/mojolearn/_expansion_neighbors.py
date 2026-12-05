# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NEIGHBORS LANE'S PUBLIC DOOR.

Owned by the `neighbors` expansion lane. `mojolearn/__init__.py` imports this
module and makes every name in `__all__` public as `mojolearn.<name>`; a name
that is already public is refused at import. Put the classes here, or import
them here from the lane's own modules. Two optional hooks route a SAVED model
to the CPU (`mojolearn.host_model`); `_classical_host.py` merges them when it is
first imported, after the package, so both may rely on every module existing:

  CLASSICAL_HOST_BASENAMES     {"_mojolearn_x_neighbors": "_mojolearn_x_neighbors_host"}
  def classical_host_formats() -> {"mojolearn-<format>-1": {"Estimator": HostEstimator}}
                               import `_classical_host` INSIDE it and subclass
                               its `_HostBound`; never import it at module level

HOW THESE ESTIMATORS ARE BUILT. Every floating-point operation runs in Mojo,
in the primitives of `x_neighbors/items.mojo` (one source for the GPU binding
`_mojolearn_x_neighbors` and the CPU host binding `_mojolearn_x_neighbors_host`,
the same items in `x_neighbors/device_ops.mojo` and `host_ops.mojo`). Python here only moves
buffers between those calls, keeps integer bookkeeping (class encodings,
index lists, column orders) and compares values it was handed, all of which
is exact. Where a scalar is derived in Python (a percentile, gamma from a
variance) it is IEEE double arithmetic on float32 inputs, rounded once to
float32, which is the same on every box.

The classes and functions are defined one module per algorithm
(`_neighbors_local_outlier.py`, `_neighbors_nearest_centroid.py`,
`_neighbors_count_sketch.py`, `_neighbors_chi2_samplers.py`,
`_neighbors_label_propagation.py`, `_neighbors_knn_imputer.py`,
`_neighbors_pagerank.py`, `_neighbors_components.py`,
`_neighbors_community.py`, `_neighbors_snn.py`, `_neighbors_paga.py`,
`_neighbors_svgp.py`, `_neighbors_spatial.py`, `_neighbors_phenograph.py`, `_neighbors_spatial_stats.py`; the
kernel family's OneClassSVM in `_svm_one_class.py`
and the decomposition family's KernelPCA in `_decomp_kernel_pca.py`) over the
shared part `_neighbors_common.py`; this door loads every one of them once,
at its import (`_hub_parts.load`, the declared hub part load), and holds every
name it held when they were defined here, with the same identity. Each
class's and function's `__module__` is the module that defines it.
"""
from ._neighbors_common import (  # noqa: F401 - the shared names this door always held
    os, struct, Array, addr, addr_ro, empty, zeros, _empty_out, NumericModeMixin, available_if,
    _native_family_bridge, _native_local_method, _NATIVE, _NATIVE_CONTEXT, _operation_codes, _OP,
    _KERNELS, _U_EXP, _U_LOG, _U_SQRT, _U_TANH, _U_COS, _U_SIN, _U_IDENTITY, _U_RECIP,
    _f32_scalar, _UNFUSED_KNN, _UNCOMPACT_IMPUTE, _label_context,
    _kfeat_flags, _p2m_relabel, _XNeighbors,
)

__all__ = ["LocalOutlierFactor", "NearestCentroid", "OneClassSVM", "KernelPCA", "PolynomialCountSketch",
           "AdditiveChi2Sampler", "SkewedChi2Sampler", "LabelPropagation", "LabelSpreading", "KNNImputer",
           "PageRank", "connected_components", "Louvain", "Leiden", "SVGP", "shared_neighbors_graph", "PAGA",
           # lane chem-graph-1 (2026-11-29): fingerprint similarity
           "tanimoto_similarity", "minmax_similarity", "fingerprint_distances", "fingerprint_kneighbors",
           "fingerprint_radius_neighbors_graph",
           # lane spatial-1 (2026-11-29): spatial graphs
           "spatial_neighbors",
           # lane sc-cyto-2 (2026-11-29)
           "PhenoGraph",
           # lane spatial-2 (2026-11-29): spatial statistics
           "spatial_autocorr", "ripley", "nhood_enrichment", "co_occurrence"]

# THE DECLARED HUB PART LOAD (bindings/mojolearn/_hub_parts.py): name -> the
# module that defines it, a literal, in the order the names were defined in
# this file before they moved to one module per algorithm.
# tools/lane_select.py charges a name a lane uses to its module, and nothing
# else of this table; tools/release_families.py check keeps every listed
# module's top level to definitions and its own registrations.
from . import _hub_parts  # noqa: E402
_hub_parts.load(__name__, {
    "LocalOutlierFactor": "_neighbors_local_outlier", "NearestCentroid": "_neighbors_nearest_centroid",
    "OneClassSVM": "_svm_one_class", "KernelPCA": "_decomp_kernel_pca",
    "PolynomialCountSketch": "_neighbors_count_sketch",
    "AdditiveChi2Sampler": "_neighbors_chi2_samplers", "SkewedChi2Sampler": "_neighbors_chi2_samplers",
    "_LabelPropagationBase": "_neighbors_label_propagation", "LabelPropagation": "_neighbors_label_propagation",
    "LabelSpreading": "_neighbors_label_propagation",
    "KNNImputer": "_neighbors_knn_imputer", "PageRank": "_neighbors_pagerank",
    "connected_components": "_neighbors_components",
    "Louvain": "_neighbors_community", "Leiden": "_neighbors_community",
    "shared_neighbors_graph": "_neighbors_snn", "PAGA": "_neighbors_paga", "SVGP": "_neighbors_svgp",
    "_native_decomp_bridge": "_decomp_kernel_pca", "_KPCA_CALL": "_decomp_kernel_pca",
    "_KPCA_CONTEXT": "_decomp_kernel_pca",
    # lane chem-graph-1 (2026-11-29)
    "tanimoto_similarity": "_neighbors_fingerprint", "minmax_similarity": "_neighbors_fingerprint",
    "fingerprint_distances": "_neighbors_fingerprint", "fingerprint_kneighbors": "_neighbors_fingerprint",
    "fingerprint_radius_neighbors_graph": "_neighbors_fingerprint",
    # lane spatial-1 (2026-11-29)
    "spatial_neighbors": "_neighbors_spatial",
    # lane sc-cyto-2 (2026-11-29)
    "PhenoGraph": "_neighbors_phenograph",
    # lane spatial-2 (2026-11-29)
    "spatial_autocorr": "_neighbors_spatial_stats", "ripley": "_neighbors_spatial_stats",
    "nhood_enrichment": "_neighbors_spatial_stats", "co_occurrence": "_neighbors_spatial_stats",
})
del _hub_parts

# Import connection; selected public operations admit the live native binding.
# (lane untangle-bridges, 2026-12-02: SVGP's and the radius regressors' `score` read the score binding, not
# `_mojolearn_metrics`, so this door no longer loads the metrics family)
_native_family_bridge.connect_bindings("_mojolearn_x_neighbors", "_mojolearn_score")
