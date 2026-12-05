# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DECOMP LANE'S PUBLIC DOOR.

Owned by the `decomp` expansion lane. `mojolearn/__init__.py` imports this
module and makes every name in `__all__` public as `mojolearn.<name>`; a name
that is already public is refused at import.

Every public operation here is one call into its compiled native owner
(bindings/*_native.mojo), which admits the inputs, runs the x_decomp cells
through the image's native table and packs the result. This file holds the
estimator classes, their parameters and docstrings, and the import-time
connection of those owners.
"""


__all__ = ["IncrementalPCA", "GaussianRandomProjection", "SparseRandomProjection", "johnson_lindenstrauss_min_dim",
           "NMF", "FastICA", "FactorAnalysis",
           "lu_factor", "lu_solve", "solve", "lstsq", "randomized_svd",
           "PLSRegression", "PLSCanonical", "CCA",
           "DictionaryLearning", "MiniBatchDictionaryLearning", "SparsePCA", "MiniBatchSparsePCA", "sparse_encode", "SparseCoder",
           "LatentDirichletAllocation", "Isomap", "MDS", "ClassicalMDS", "LocallyLinearEmbedding",
           "MinCovDet", "EllipticEnvelope", "AlternatingLeastSquares"]


# TOMBSTONE: the Python decomp kit (`_M`, `_Kit`, the host buffer pool, `_vstack`/`_hstack`,
# `_dev_gather`, `_host_kit`, `_OP`, `_f32`, `_is_sparse`, `_mode`, `_norm`, `_tsqr_lstsq_core`)
# deleted 2026-11-11 by lane pyout-decomp-linalg: no product caller remained (every public
# operation is one call into its native owner; the native twins are bindings/decomp_kit_native_door.mojo,
# mani_kit.mojo and linalg_ops_kit.mojo). Code recoverable at 6f82d0255d.

# TOMBSTONE: _randomized_decompose (dead Python randomized PCA / TruncatedSVD arm: the owners in x_decomp/pca_randomized.mojo and x_decomp/tsvd_owner.mojo run it) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch

# ONE MODULE PER NATIVE OWNER (lane py-algo-b3, 2026-11-28). This door held every
# decomposition estimator, so an edit to one estimator's glue was an edit to the
# file every decomposition lane (and every lane of a family whose members are
# decomposition estimators) runs, and importing one class connected all nine
# owners. The classes and functions now live, moved whole, in the module of the
# native owner they call (`_decomp_common.py` holds what they share); this door
# imports NONE of them at its top. A name is resolved here by importing its one
# module at its first read (`__getattr__`) and is then kept in this namespace,
# so `from mojolearn._expansion_decomp import X`, the package's lazy table
# (`_LAZY_NAMES` routes these names here) and `__all__` are what they were.
# Module NAMES only, never a static import: tools/lane_select.py seeds a lane
# that names a class with the module that defines it, and a static edge here
# would hand every lane that reaches this door the whole family.
#: name -> the module that defines it (every top-level name this module had).
_EXPORTS = {
    **dict.fromkeys((
        "SklearnTagsMixin", "available_if", "_PARAMS_METADATA", "_PARAMS_METADATA_CONTEXT",
        "_DECLARED_PARAMS_SET", "_DECLARED_PARAMS_CONTEXT", "_BINDING", "_Base", "_DeviceDoor",
        "_DEVICE_DOORS"), "_decomp_common"),
    **dict.fromkeys((
        "IncrementalPCA", "_native_ipca_bridge", "_IPCA_CALL", "_IPCA_CONTEXT"), "_decomp_ipca"),
    **dict.fromkeys((
        "johnson_lindenstrauss_min_dim", "_native_jl_bridge", "_JL_CALL", "_JL_CONTEXT"), "_decomp_jl"),
    **dict.fromkeys((
        "_RandomProjection", "GaussianRandomProjection", "SparseRandomProjection", "NMF", "FastICA",
        "FactorAnalysis", "LatentDirichletAllocation", "_native_decomp_bridge", "_DECOMP_CALL",
        "_DECOMP_CONTEXT"), "_decomp_owner"),
    **dict.fromkeys((
        "_DevBuf", "_LOG2", "_LOGPI", "_LOG2PI_D", "lu_factor", "_LUPair", "lu_solve", "solve",
        "randomized_svd", "lstsq", "_LINALG_CALL", "_LINALG_CONTEXT"), "_decomp_linalg"),
    **dict.fromkeys((
        "_PLS", "PLSRegression", "PLSCanonical", "CCA", "_pls_metrics", "_PLS_CALL", "_PLS_CONTEXT"),
        "_decomp_pls"),
    **dict.fromkeys((
        "_native_family_bridge", "sparse_encode", "_SparseCoding", "DictionaryLearning",
        "MiniBatchDictionaryLearning", "_BaseSparsePCA", "SparsePCA", "MiniBatchSparsePCA", "SparseCoder",
        "_DL_CALL", "_DL_CONTEXT", "_share_decomp_cpu_image"), "_decomp_dl"),
    **dict.fromkeys((
        "_native_runtime_manifold_bridge", "_PD_KIND", "Isomap", "ClassicalMDS", "MDS",
        "LocallyLinearEmbedding", "_NATIVE", "_NATIVE_CONTEXT"), "_decomp_manifold"),
    **dict.fromkeys((
        "MinCovDet", "EllipticEnvelope", "_MCD_CALL", "_MCD_CONTEXT"), "_decomp_mcd"),
    **dict.fromkeys((
        "AlternatingLeastSquares", "_connect_decomp_kit", "_ALS_CALL", "_ALS_CONTEXT"), "_decomp_als"),
}
#: what `dir()` of this module listed before the split
_DIR = frozenset(_EXPORTS) | {"__all__", "__builtins__", "__cached__", "__doc__", "__file__", "__loader__",
                              "__name__", "__package__", "__spec__"}


def __getattr__(name):
    # glue: once per name, at its first read: import the one module that defines it
    where = _EXPORTS.get(name)
    if where is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(f"{__package__}.{where}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(_DIR)  # glue: module attribute names for dir


# `_families.load_all()` (verify, the worker processes) loads every decomposition
# estimator through `_families.EAGER_BEFORE`, which names the ten `_decomp_*`
# modules (lane py-algo-b3, join edit in lane py-tables-1's file); this door
# loads none of them itself.
