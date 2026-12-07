# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPU binding for the `_mojolearn_arima` family, batched ARIMA (workstream E,
the arima, arima-011 and arima-seasonal-c lanes, 2026-09-14).

HOST ONLY. No DeviceContext, no kernel launch, no GPU. The arithmetic is
`arima/host/arima_oracle.mojo`: `arima_host_fit` (estimate_x0, the inverse
Jones transform, the batched L-BFGS over the finite-difference Kalman
likelihood, the forward transform and the log-likelihood at the fitted
point) and `arima_host_forecast` (the filter's forecast, undifferenced),
the device lane restated on the host so the fitted parameters and the
forecasts are meant to be the GPU columns' bytes.

THE EXPORTED NAMES ARE THE GPU BINDING'S NAMES, so
`python/mojolearn/_arima_impl.py::ARIMA` runs unchanged on a CPU-only
install through `_backend._HOST_MODULES` (`"_mojolearn_arima":
"_mojolearn_arima_host"`): `arima_fit`, `arima_predict` and
`arima_forecast` with the SAME address contract and the SAME 13-slot
params lists (the docstrings of `bindings/_mojolearn_arima.mojo` are the
contract and are not repeated here), `arima_vendor` answering "cpu" and
`arima_numeric_mode`.

THE VALIDATION IS THE GPU ENTRY'S, IN ITS ORDER (`arima/estimator.mojo`):
`_refuse_method` (restated below in its words, `:114-142`), the order
through the device's own host function `validate_order`
(`arima/impl/tsa/arima_common.mojo:108-132`, imported, so an order the GPU
refuses is refused here in the same sentence), `_refuse_shape`
(`:165-175`), the `max_iterations` bound, `_predict_into`'s start and end
checks (`:422-433`) and the forecast's `n_steps` bound (`:536-540`). After
it, `arima_host_refuse_unrestated` refuses by name the parameter values
whose arms the host file does not restate (d + D of 2, p + q + k of 0;
p, q, P and Q above 1 are served since lane sfix-ts, 2026-12-06). Since 2026-09-15 `arima_predict` answers an in-sample
prediction (`start < n_obs`) through `arima_host_predict`, from
`bindings/arima_host_predict.mojo`, which the forecast inference binding
registers too.

The sabotage arm (`arima_host_sabotage`) is
`arima/host/arima_oracle.mojo::ARIMA_ORACLE_HOST_SABOTAGE`: the
finite-difference step doubles, so every fitted model this binary returns
differs.
"""
from core.experiment_guards_series import SERIES_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_host_numeric_mode, entry_host_vendor, entry_host_column, entry_numeric_mode, entry_flag

from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from arima.host.arima_oracle import ARIMA_ORACLE_HOST_SABOTAGE
# The fit, the prediction and the forecast are operations of this image's
# published table (arima/arima_ops_host.mojo); this root registers only the
# read-backs the host loader asks for.
from arima.arima_ops_host import publish_arima_ops_host, ARIMA_OPS_HOST_API
from tsa.forecast_member import forecast_member_publish


# There is no `arima_host_detected_column` read-back, for the reason 8d16ce2f
# removed it from the forest and byte LM host bindings: the detected column
# folds to the GPU of the machine that ran the build. The comptime assert
# above is the check.


# The GPU binding's names, same contract.


#: lane/fam2-timeseries: the host column of ARIMA_ORDER_IC_DEVICE
#: (`arima/impl/fast_order_search.mojo`), spelled from the same defines
#: because this binding does not import the device modules: AutoARIMA's
#: criterion is the float32 one (`ic_running_min_f32`) exactly when the
#: device binding built from the same defines chooses orders on the device.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF, MOJOLEARN_IDN_ARIMA_EVAL_WS_OFF, MOJOLEARN_IDN_ARIMA_LLONLY_OFF, MOJOLEARN_IDN_ARIMA_ORDER_BATCH_OFF, MOJOLEARN_ARIMA_ORDER_BATCH_OFF (owned here) and MOJOLEARN_IDN_ARIMA_ORDER_DEVICE_OFF, MOJOLEARN_IDN_ARIMA_IC_DEVICE_OFF (non-owner sites) old-path terms deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at 6d8c0423cf.
# Restore: git apply experiments/removed/<DEFINE>.patch (owned) or experiments/removed/<DEFINE>.expdel2-37-series.patch (non-owner); record in docs/TOMBSTONES.md.

def build__mojolearn_arima_host() -> PythonObject:
    comptime assert SERIES_GUARDS_OK, "invalid integrated experiment configuration (series guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_arima_host")
        module.def_function[entry_host_numeric_mode]("arima_host_numeric_mode")
        module.def_function[entry_host_vendor]("arima_host_vendor")
        module.def_function[entry_host_column]("arima_host_column")
        module.def_function[entry_flag[ARIMA_ORACLE_HOST_SABOTAGE]]("arima_host_sabotage")
        module.def_function[entry_host_vendor]("arima_vendor")
        module.def_function[entry_numeric_mode]("arima_numeric_mode")
        # TOMBSTONE: dead Python exports arima_order_caps, arima_fit, arima_predict, arima_forecast (no product caller: the ARIMA and AutoARIMA owners reach these kernels through the published ARIMA operations table, core/arima_entry_table.mojo; lane dw-forecast-tail) deleted 2026-11-21; code recoverable at d8f4bf534c.
        # Restore: git apply experiments/removed/dead_entries_arima_calls.patch
        # The ARIMA operations table of this image (core/arima_entry_table.mojo).
        var published_module = module.finalize()
        publish_arima_ops_host()
        # The member entry (core/member_abi.mojo): ARIMA runs as a member of a meta-estimator.
        forecast_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(ARIMA_OPS_HOST_API.get_or_create_ptr()))
        return published_module
    except error:
        abort(String("failed to create _mojolearn_arima_host: ", error))
