# SPDX-License-Identifier: Apache-2.0
"""CPU inference and training for saved StandardScaler and MinMaxScaler
models: the preprocessing family's host classes (moved whole from
`_classical_host.py` by lane host-glue-split-1, 2026-11-28; the shared base is
`_host_common.py`). Their saved-model entries (`standard_transform`,
`minmax_transform`) are served by the preprocessing host binding, which ships
(lane binding-split-2, 2026-11-28; the estimators host binding served copies
of them from lane/inference-linear-svm, 2026-09-15, while the training binding
did not ship). This module holds no arithmetic.
"""
from . import _backend
from . import _host_common as _c
from .preprocessing import MinMaxScaler, StandardScaler, _SCALER_FORMAT

#: GPU family -> the host binding a host subclass of that family binds
#: (this family's rows of `_host_common._HOST_BASENAMES`).
_HOST_BASENAMES = {
    "_mojolearn_preprocessing": "_mojolearn_preprocessing_host",
}
_c.register_basenames(_HOST_BASENAMES)


class _HostScaler(_c._HostBound):
    """The host scalers' family binding. Their fixed CPU entries and the
    IDENTICAL-only refusal are connected natively below
    (`_native_scaler_bridge.connect_host`, `_native_minmax_bridge.connect_host`)."""
    __module__ = _c._FACADE

    _BINDING = "_mojolearn_preprocessing"

    # TOMBSTONE: `_HostScaler._binding(mode)` (the Python IDENTICAL-only refusal and binding
    # selection; no caller: the host scalers run through their native owners) deleted 2026-11-14
    # by lane py-classical-linalg; code recoverable at 9140ed9c6c.


class HostStandardScaler(_HostScaler, StandardScaler):
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("mean_", "var_", "scale_")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (34, 0)
    _mojolearn_member_host = True


class HostMinMaxScaler(_c._NativeArchiveLoad, _HostScaler, MinMaxScaler):
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("data_min_", "data_max_", "data_range_", "scale_", "min_")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (34, 1)
    _mojolearn_member_host = True


_c.publish(_HostScaler=_HostScaler, HostStandardScaler=HostStandardScaler, HostMinMaxScaler=HostMinMaxScaler)
_c.register_formats({
    _SCALER_FORMAT: {"StandardScaler": HostStandardScaler, "MinMaxScaler": HostMinMaxScaler},
})

# HostStandardScaler owns fixed CPU entries even on a GPU installation. Connect
# them only in this explicit host surface; ordinary scalers retain GPU entries.
from .preprocessing import _STANDARD_CONTEXT as _SCALER_CONTEXT  # noqa: E402
from ._native_scaler_bridge import connect_host as _connect_scaler_host, connect_host_unavailable as _scaler_host_unavailable  # noqa: E402
try:
    _scaler_training = _backend.load_host_module("_mojolearn_preprocessing_host")
except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as _scaler_training_error:
    _scaler_training = type(_scaler_training_error).__name__ + ": " + str(_scaler_training_error)
try:
    _connect_scaler_host(HostStandardScaler, _SCALER_CONTEXT,
                         _backend.load_host_module("_mojolearn_preprocessing_host"),
                         _backend.load_host_module("_mojolearn_x_prep_host"), _scaler_training)
except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as _scaler_error:
    _scaler_host_unavailable(HostStandardScaler, _SCALER_CONTEXT, _scaler_error)

# The MinMaxScaler host API likewise retains fixed CPU entries at setup.
from .preprocessing import _MINMAX_CONTEXT  # noqa: E402
from ._native_minmax_bridge import connect_host as _connect_minmax_host  # noqa: E402
try:
    _connect_minmax_host(HostMinMaxScaler, _MINMAX_CONTEXT,
                         _backend.load_host_module("_mojolearn_preprocessing_host"),
                         _backend.load_host_module("_mojolearn_x_prep_host"), _scaler_training)
except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as _minmax_error:
    _scaler_host_unavailable(HostMinMaxScaler, _MINMAX_CONTEXT, _minmax_error)

# The saved scalers have neither predict nor predict_proba.
_c.register_predictions({"HostStandardScaler": HostStandardScaler, "HostMinMaxScaler": HostMinMaxScaler},
                        _c.no_prediction(("HostStandardScaler", "HostMinMaxScaler")))
