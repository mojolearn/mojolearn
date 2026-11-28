# SPDX-License-Identifier: Apache-2.0
"""CPU inference for saved ARIMA and Holt-Winters models: the time series
family's host classes (moved whole from `_classical_host.py` by lane
host-glue-split-1, 2026-11-28; the shared base is `_host_common.py`). Both
bind `mojolearn/host/_mojolearn_forecast_host.so`, the inference binding that
carries no fit (lane/inference-forecast-umap-pca and
lane/inference-holtwinters, 2026-09-15). This module holds no arithmetic.
"""
from . import _arima_impl, _tsa_impl
from . import _host_common as _c
from ._native_host_archive_predict import X as _X, call as _call, constant as _constant
from ._arima_impl import ARIMA, _ARIMA_FORMAT, _ARIMA_FORMAT_EXOG
from ._tsa_impl import ExponentialSmoothing, _HW_FORMAT

#: GPU family -> the host binding a host subclass of that family binds
#: (this family's rows of `_host_common._HOST_BASENAMES`).
_HOST_BASENAMES = {
    "_mojolearn_arima": "_mojolearn_forecast_host",
    "_mojolearn_tsa": "_mojolearn_forecast_host",
}
_c.register_basenames(_HOST_BASENAMES)


class HostARIMA(_c._NativeArchiveLoad, _c._HostBound, ARIMA):
    """A saved ARIMA model on the forecast inference binding, which exports
    `arima_predict` and `arima_forecast` and no `arima_fit`.

    `_exog` is the fit's exogenous regressors, which a `mojolearn-arima-2`
    file carries and prediction reads (lane/arima-exog, 2026-09-15). It is
    `None` for a model fit without them, and `model_sha256` skips a `None`,
    so every `mojolearn-arima-1` model hashes exactly as it did."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("_y", "params_", "_exog")
    # Its own member mark and the HOST-ONLY word (lane mf-iterimp3b, 2026-11-23, the pattern of lane
    # mf-cal3b): a meta-estimator (IterativeImputer, CalibratedClassifierCV, SHAP) fits and predicts it as a
    # native member (core/member_abi.mojo) on the host image its own methods bind, never the device one;
    # bindings/member_owner_unpack.mojo `member_host_only`.
    _mojolearn_member = (37, 0)
    _mojolearn_member_host = True


class HostExponentialSmoothing(_c._NativeArchiveLoad, _c._HostBound, ExponentialSmoothing):
    """A saved Holt-Winters model on the forecast inference binding, which
    exports `holtwinters_forecast` and `holtwinters_predict` and no
    `holtwinters_fit` (lane/inference-holtwinters, 2026-09-15)."""
    __module__ = _c._FACADE
    _HOST_ARRAYS = ("_comps",)


# The compiled Holt-Winters admission reads `HostExponentialSmoothing` from the
# fields of `mojolearn._classical_host` (bindings/tsa_admission_door.mojo
# `tsa_hw_class`); `publish` imports that module and enters the class there.
_c.publish(HostARIMA=HostARIMA, HostExponentialSmoothing=HostExponentialSmoothing)
_c.register_formats({
    _ARIMA_FORMAT: {"ARIMA": HostARIMA},
    # lane/arima-exog (2026-09-15): the same host class serves a model fitted
    # WITH regressors; `ARIMA.load` reads either tag and the file says which.
    _ARIMA_FORMAT_EXOG: {"ARIMA": HostARIMA},
    _HW_FORMAT: {"ExponentialSmoothing": HostExponentialSmoothing},
})

# Complete fixed recipes. Here X is the positional start argument, not a data
# matrix. The public forecast methods' defaults remain (end=None, exog/index=None).
_c.register_predictions(
    {"HostARIMA": HostARIMA, "HostExponentialSmoothing": HostExponentialSmoothing},
    {"HostARIMA": (_call(_arima_impl._TSA, "arima_predict", _arima_impl._TSA_CONTEXT,
                         _X, _constant(None), _constant(None)), None),
     "HostExponentialSmoothing": (
         _call(_tsa_impl._TSA, "hw_predict", _tsa_impl._TSA_CONTEXT, _X, _constant(None), _constant(None)), None)},
    (_c.load_binding(_HOST_BASENAMES["_mojolearn_arima"]),))
