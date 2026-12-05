# SPDX-License-Identifier: Apache-2.0
"""The name the CPU saved-model classes are known by.

Until lane host-glue-split-1 (2026-11-28) this module declared the host class
of EVERY family (linear, decomposition, kernel, trees, clustering, neighbors,
series, manifold, preprocessing, linear algebra and the embedding layer), so
it imported every family's public module at its top and every importer loaded
every family's glue and the binaries that glue connects. The classes now live
one module per family (`_host_linear.py`, `_host_solver.py`, `_host_decomp.py`,
`_host_cluster.py`, `_host_kernel.py`, `_host_trees.py`, `_host_neighbors.py`,
`_host_series.py`, `_host_manifold.py`, `_host_prep.py`, `_host_linalg.py`,
`_host_neural.py`) over the family-neutral base `_host_common.py`, and code
that needs one family imports that family's module.

This module stays because the classes are still known by its path: each keeps
`__module__ == "mojolearn._classical_host"` (pickles, reprs), the class
connections scan this module's namespace for them
(`_native_full_reset_params`, `_native_mode_reconstruction`,
`_native_public_attributes`, `_native_mode_metadata`). It imports NO family
at its top:

- a family's module enters its classes here at its own import
  (`_host_common.publish`), so the namespace holds exactly the loaded families;
- a name of a family that is not loaded yet is resolved by importing that one
  family's module (the module `__getattr__` below), once;
- `load_all()` imports every family, as the old top of this module did.

`_forest_host` (the tree twins `HostForest` and `HostGBDT`) is NOT imported
here any more (lane host-glue-finish-1, 2026-11-28): the compiled
gradient-boosting door imports `mojolearn._forest_host` itself for the CPU
tree owner's context, and the series door reads `HostExponentialSmoothing`
from `mojolearn._host_series`, so neither compiled door reads this module.
`load_all()` still imports the tree twins, as this module's import did.

This module holds no arithmetic.
"""
import importlib

from . import _backend, _digest_fields, _native_classical_bridge  # noqa: F401 - names this module always held
from . import _host_common
from ._host_common import (  # noqa: F401 - the family-neutral names this module always held
    CLASSICAL_FORMATS, _CLASSICAL, _FORMATS, _HOST_BASENAMES, _HostBound, _NATIVE_HOST_FITS,
    _NATIVE_HOST_INITIALIZERS, _NativeArchiveLoad, _native_classical, _native_host_fit_method,
    _native_host_inference_method, _native_host_initializer, _register_host_inference_class,
)

#: name -> the family module that defines it. Module NAMES only: a family is
#: imported when one of its names is first asked for here.
_FAMILY_NAMES = {
    "HostLinearRegression": "_host_linear", "HostRidge": "_host_linear",
    "HostLogisticRegression": "_host_linear", "_host_fit_helpers": "_host_linear",
    "binary_path": "_host_linear", "_HOST_BASENAME": "_host_linear",
    "_HostCD": "_host_solver", "HostElasticNet": "_host_solver", "HostLasso": "_host_solver",
    "_HostProjection": "_host_decomp", "HostTruncatedSVD": "_host_decomp", "HostPCA": "_host_decomp",
    "HostKernelDensity": "_host_cluster", "HostDBSCAN": "_host_cluster",
    "HostAgglomerativeClustering": "_host_cluster", "HostKMeans": "_host_cluster",
    "HostGaussianMixture": "_host_cluster", "HostHDBSCAN": "_host_cluster",
    "HostSpectralClustering": "_host_cluster",
    "HostSVC": "_host_kernel", "HostSVR": "_host_kernel", "_HostKernelMethod": "_host_kernel",
    "HostKernelRidge": "_host_kernel", "HostNystroem": "_host_kernel", "HostRBFSampler": "_host_kernel",
    "HostGaussianProcessRegressor": "_host_kernel", "HostGaussianProcessClassifier": "_host_kernel",
    "_GPC_HOST_BASENAME": "_host_kernel", "_GPC_HOST_INFERENCE_BASENAME": "_host_kernel",
    "HostIsolationForest": "_host_trees",
    "_HostKNN": "_host_neighbors", "HostNearestNeighbors": "_host_neighbors",
    "HostKNeighborsClassifier": "_host_neighbors", "HostKNeighborsRegressor": "_host_neighbors",
    "HostRadiusNeighbors": "_host_neighbors", "HostIVFIndex": "_host_neighbors",
    "HostARIMA": "_host_series", "HostExponentialSmoothing": "_host_series",
    "HostUMAP": "_host_manifold",
    "_HostScaler": "_host_prep", "HostStandardScaler": "_host_prep", "HostMinMaxScaler": "_host_prep",
    "HostCholesky": "_host_linalg", "_LINALG_HOST_BASENAME": "_host_linalg",
    "HostEmbedding": "_host_neural",
}


def __getattr__(name):
    if name == "host_model":
        # The classical loader (`_host_common.host_classical_model`) takes a
        # file of any family: resolving it loads every family first, once
        # (`_host_common.__getattr__`, lane vsmoke-fix-b), as this module's
        # import did before the families were split.
        value = _host_common.host_classical_model
        globals()[name] = value
        return value
    family = _FAMILY_NAMES.get(name)
    if family is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__package__}.{family}"), name)
    globals()[name] = value
    return value


def _merge_expansion_doors():
    """THE EXPANSION LANES' SAVED-MODEL ROUTES (lane/algos-prep, 2026-09-27).
    Each lane's door,
    `_expansion_<lane>.py`, may carry `CLASSICAL_HOST_BASENAMES` (its GPU
    binding -> its host binding) and `classical_host_formats()` (format ->
    {estimator: host class}), called once this module is complete so
    its host classes can subclass `_HostBound`. A format or family already
    routed is refused by name. Called through `_host_common.merge_expansion_doors`
    (once: by `load_all`, or when a file carries a format no family owns), never
    at this module's import: no door declares a route today, and merging at
    import loaded every expansion lane's door for every host importer."""
    # By name, not by a static import: tools/lane_select.py follows static
    # imports, and a static edge here would hand every lane that reaches a
    # saved-model route every expansion lane's door and bindings.
    import importlib
    from . import host_surface
    for lane in host_surface.EXPANSION_LANES:
        door = importlib.import_module(f"{__package__}._expansion_{lane}")
        for family, basename in getattr(door, "CLASSICAL_HOST_BASENAMES", {}).items():
            if family in _HOST_BASENAMES:
                raise RuntimeError(f"mojolearn: {door.__name__} reroutes {family}")
            _HOST_BASENAMES[family] = basename
        formats = getattr(door, "classical_host_formats", None)
        for fmt, estimators in (formats() if formats else {}).items():
            if fmt in _FORMATS:
                raise RuntimeError(f"mojolearn: {door.__name__} redeclares the saved format {fmt!r}")
            _FORMATS[fmt] = dict(estimators)


def load_all():
    """Import every family's host module and merge the expansion doors'
    saved-model routes: the loaded set this module's own import produced
    before the families were split. Returns this module's namespace view of
    the complete registry (`_FORMATS`)."""
    for family in _host_common.FAMILY_MODULES:  # glue: the fixed family module names
        importlib.import_module(f"{__package__}.{family}")
    # the tree twins, which this module's own import loaded until lane host-glue-finish-1
    importlib.import_module(f"{__package__}._forest_host")
    _host_common.merge_expansion_doors()
    return _FORMATS


def binary_paths():
    """Every binary `host_model` may load, by GPU family."""
    load_all()
    return {family: _backend.host_module_path(b) for family, b in _HOST_BASENAMES.items()}
