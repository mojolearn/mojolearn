# SPDX-License-Identifier: Apache-2.0
"""CPU inference for saved NearestNeighbors, KNeighborsClassifier,
KNeighborsRegressor, RadiusNeighbors and IVFIndex models: the neighbors
family's host classes (moved whole from `_classical_host.py` by lane
host-glue-split-1, 2026-11-28; the shared base is `_host_common.py`). The k-NN
and radius classes bind the core host binding, the IVF index its search
inference binding. This module holds no arithmetic.
"""
from . import _backend
from . import _host_common as _c
from ._host_common import _CLASSICAL, _native_classical
from ._native_host_archive_predict import X as _X, call as _call, constant as _constant
from ._ivf_impl import IVFIndex, _IVF_FORMAT
from .neighbors import (
    KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors, RadiusNeighbors,
    _KNN_FORMAT, _RADIUS_FORMAT,
)

#: GPU family -> the host binding a host subclass of that family binds
#: (this family's rows of `_host_common._HOST_BASENAMES`).
_HOST_BASENAMES = {
    "_mojolearn": "_mojolearn_core_host",
    "_mojolearn_x_neighbors": "_mojolearn_x_neighbors_host",
    "_mojolearn_ivf": "_mojolearn_ivf_search_host",
}
_c.register_basenames(_HOST_BASENAMES)


class _HostKNN(_c._HostBound):
    """The three k-NN host classes. The random ball cover arm is served
    since the neighbors and density inference lane (2026-09-15): the core
    host binding exports `rbc_knn_search` (the knn-rbc training lane's
    exhaustive restatement, which the cover prunes exactly), so a saved
    `NearestNeighbors(algorithm='rbc')` answers `kneighbors` on a CPU. The
    classifier and the regressor refuse 'rbc' in their own `load`."""
    __module__ = _c._FACADE


class HostNearestNeighbors(_c._NativeArchiveLoad, _HostKNN, NearestNeighbors):
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("_index",)
    # Its own member mark and the HOST-ONLY word (lane mf-member8; as HostKNeighborsClassifier).
    _mojolearn_member = (11, 2)
    _mojolearn_member_host = True


class HostKNeighborsClassifier(_c._NativeArchiveLoad, _HostKNN, KNeighborsClassifier):
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("_index", "_y_cols")
    # Its own member mark and the HOST-ONLY word (lane mf-cal3b, 2026-11-23): a meta-estimator fits and
    # predicts it as a native member (core/member_abi.mojo) on the host image its own fit binds
    # (`_bind`), never the device one; bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (11, 0)
    _mojolearn_member_host = True


class HostKNeighborsRegressor(_c._NativeArchiveLoad, _HostKNN, KNeighborsRegressor):
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("_index", "_y_cols")
    # Its own member mark and the HOST-ONLY word (lane mf-cal3b, 2026-11-23): a meta-estimator fits and
    # predicts it as a native member (core/member_abi.mojo) on the host image its own fit binds
    # (`_bind`), never the device one; bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (11, 1)
    _mojolearn_member_host = True


class HostRadiusNeighbors(_c._NativeArchiveLoad, _c._HostBound, RadiusNeighbors):
    """`radius_neighbors` of a saved RadiusNeighbors through the core host
    binding's radius_neighbors_count and radius_neighbors_fill (the radius
    training lanes' ball cover restated as an exhaustive scan)."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("_index",)
    # Sorted ragged results use the expansion binding's compiled segmented
    # sort. Route that helper to its host binary as well as the core radius
    # search; accepting an arbitrary family here could reach the GPU.
    _HOST_AUX_BINDINGS = ("_mojolearn_x_neighbors",)
    # Its own member mark and the HOST-ONLY word (lane mf-member8; as HostKNeighborsClassifier).
    _mojolearn_member = (11, 3)
    _mojolearn_member_host = True


class HostIVFIndex(_c._NativeArchiveLoad, _c._HostBound, IVFIndex):
    """A saved IVF-Flat index on the search inference binding, which exports
    `ivf_flat_search` and no build (lane/inference-embedding-ivf-cholesky,
    2026-09-15)."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("centers_", "center_norms_", "list_offsets_", "list_indices_", "list_data_")


_c.publish(_HostKNN=_HostKNN, HostNearestNeighbors=HostNearestNeighbors,
           HostKNeighborsClassifier=HostKNeighborsClassifier, HostKNeighborsRegressor=HostKNeighborsRegressor,
           HostRadiusNeighbors=HostRadiusNeighbors, HostIVFIndex=HostIVFIndex)

# glue: only IVF's CPU inference binding owns a resident registry entry.
# The other CPU host bindings keep ordinary array references. Device
# finalizers stay on their original GPU classes.
_cleanup = {}
try:
    _cleanup["IVFIndex"] = getattr(_backend.load_host_module("_mojolearn_ivf_search_host"),
                                   "ivf_flat_index_release", None)
except ImportError:
    pass
_c.register_formats({
    _KNN_FORMAT: {
        "NearestNeighbors": HostNearestNeighbors,
        "KNeighborsClassifier": HostKNeighborsClassifier,
        "KNeighborsRegressor": HostKNeighborsRegressor,
    },
    _RADIUS_FORMAT: {"RadiusNeighbors": HostRadiusNeighbors},
    _IVF_FORMAT: {"IVFIndex": HostIVFIndex},
}, _cleanup)
del _cleanup

# Complete fixed recipes: the fixed whole-prediction KNN operations, run on the
# core host binding `_host_common` connected.
_c.register_predictions(
    {"HostNearestNeighbors": HostNearestNeighbors, "HostKNeighborsClassifier": HostKNeighborsClassifier,
     "HostKNeighborsRegressor": HostKNeighborsRegressor, "HostRadiusNeighbors": HostRadiusNeighbors,
     "HostIVFIndex": HostIVFIndex},
    {"HostKNeighborsClassifier": (
         _call(_native_classical, "archive_knn_classifier", _CLASSICAL, _X, _constant(False)),
         _call(_native_classical, "archive_knn_classifier", _CLASSICAL, _X, _constant(True))),
     "HostKNeighborsRegressor": (
         _call(_native_classical, "archive_knn_regressor", _CLASSICAL, _X, _constant(False)), None),
     "HostNearestNeighbors": (None, None),
     "HostRadiusNeighbors": (None, None),
     "HostIVFIndex": (None, None)})

# Complete saved-model query ownership uses fixed CPU entries connected here.
from ._native_neighbor_queries import connect_host as _connect_neighbor_host  # noqa: E402
_connect_neighbor_host({HostNearestNeighbors: NearestNeighbors,
                        HostKNeighborsClassifier: KNeighborsClassifier,
                        HostKNeighborsRegressor: KNeighborsRegressor,
                        HostRadiusNeighbors: RadiusNeighbors, HostIVFIndex: IVFIndex}, _HOST_BASENAMES,
                       _CLASSICAL["host_archive_context"])
