# SPDX-License-Identifier: Apache-2.0
"""`tsa_native_call(model, operation, args, context)`: the one native call of
`kpss_test` and `select_d` (python/mojolearn/_tsa_impl.py), and of
ExponentialSmoothing's fit, predict and score (bindings/tsa_hw_native.mojo).

The series are admitted and laid out series-major (the column-major
float32 form of `(n_obs, n_series)`; a 1-D series as it is), the
refusals are the Python body's, and the `_mojolearn_tsa` entry of the
process default tier runs with the same argument words, so the answers
keep their bits. The results are mojolearn Arrays, as before.
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem
from bindings.classical_exceptions_door import classical_require_fitted
from bindings.causal_exception_unpack import causal_borrowed_item, causal_set_exception
from bindings.py_typed_call import py_call_typed
from bindings.classical_arrays_door import classical_input, classical_address, classical_cast_kind, classical_wrap_array
from bindings.classical_attributes_door import classical_connect_numpy
from core.admitted_input_nd import admitted_cast_nd_f32
from bindings.native_array_storage_door import native_scratch_bytes, native_scratch_address
from bindings.tsa_hw_native_door import tsa_array, hw_fit, hw_predict, hw_score, hw_vendor_used, hw_numeric_mode_used, hw_initialize, hw_forecast, hw_component, hw_save
from bindings.tsa_admission_door import tsa_scalar, tsa_truth
from bindings.admitted_input_unpack import admit_view, AdmittedTypedPin
from bindings.admitted_input_run import admitted_view_kind
from core.cast_in import CAST_KIND_FLOAT
from bindings.native_loaded_module_door import native_loaded_module
from bindings.tsa_arima_native_door import arima_fit, arima_predict, arima_forecast
from providers.python.arima_lifecycle_pyapi_door import arima_initialize, arima_parameter, arima_repr
from bindings.tsa_autoarima_native_door import autoarima_fit
from providers.python.autoarima_lifecycle_pyapi_door import autoarima_initialize, autoarima_forecast, autoarima_predict_native
from providers.python.autoarima_search_pyapi_door import autoarima_search
from bindings.tsa_keys_unpack import (tsa_keys, TSA_OPN_ARIMA_FIT, TSA_OPN_ARIMA_FORECAST, TSA_OPN_ARIMA_INITIALIZE, TSA_OPN_ARIMA_PARAMETER, TSA_OPN_ARIMA_PREDICT, TSA_OPN_ARIMA_REPR, TSA_OPN_AUTOARIMA_FIT, TSA_OPN_AUTOARIMA_FORECAST,
    TSA_OPN_AUTOARIMA_INITIALIZE, TSA_OPN_AUTOARIMA_PREDICT, TSA_OPN_AUTOARIMA_SEARCH, TSA_OPN_HW_ATTRIBUTE, TSA_OPN_HW_COMPONENT, TSA_OPN_HW_FIT, TSA_OPN_HW_FORECAST,
    TSA_OPN_HW_INITIALIZE, TSA_OPN_HW_PREDICT, TSA_OPN_HW_SAVE, TSA_OPN_HW_SCORE, TSA_OPN_HW_VENDOR_USED, TSA_OPN_KPSS_TEST, TSA_OPN_SELECT_D,
    TSA_OPN_HW_NUMERIC_MODE_USED)
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item

from std.python._cpython import GILReleased
from bindings.tsa_hw_route_unpack import tsa_function_route
from core.tsa_hw_run import tsa_kpss_run, tsa_select_d_run
from core.device_route import device_cpu_fast
from providers.python.function_device_boundary_door import function_device_admit
from bindings.function_scope_door import FunctionScope, ScopeBlock
from bindings.metric_resident_source_door import metric_exact_buffer

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _b() raises -> PythonObject:
    return native_loaded_module("builtins")


def _array(code: String, typestr: String, count: Int, width: Int, context: PythonObject) raises -> PythonObject:
    """A zero-filled `(count,)` mojolearn Array of `typestr`."""
    return tsa_array(code, typestr, Python.tuple(count), count, width, context)


struct _TsaSeries(Movable):
    """The series of one stationarity call, series-major float32 (lane
    vdf-misc2, 2026-11-24): `address` is the caller's own words when they
    already are that layout (a float32 1-D series, an F-order or one-column
    / one-row float32 2-D array; `pin` holds them through the call and
    `scratch` is None), else the one parallel cast into a scratch store
    (`scratch`, read-only input of this call only, never returned or kept,
    written in full by the cast, so uninitialised: REGRESSIONS F3/C3). The
    entry uploads from `address` (the kernel's one upload of a host input);
    nothing reads the words on the host between."""
    var pin: AdmittedTypedPin
    var scratch: PythonObject
    var address: Int
    var rows: Int
    var cols: Int
    #: 1: `address` is the caller's float32 C-order (rows, cols) words, the
    #: host cast deferred (lane gd-resident-2, `settle`); 0: series-major.
    var layout: Int
    var row_step: Int
    var item: Int
    var kind: Int

    def __init__(out self, var pin: AdmittedTypedPin, scratch: PythonObject, address: Int, rows: Int, cols: Int):
        self.pin = pin^
        self.scratch = scratch
        self.address = address
        self.rows = rows
        self.cols = cols
        self.layout = 0
        self.row_step = 0
        self.item = 0
        self.kind = 0

    def caller(self) -> Bool:
        """The words are the caller's own buffer (no scratch)."""
        return self.scratch is None

    def settle(mut self, keep_rows: Bool) raises:
        """Inside a `resident()` scope a C-order float32 y keeps its layout
        when the GPU image keeps it resident (`keep_rows`: it lays the series
        out on the device, tsa/tsa_store.mojo); otherwise the deferred cast
        runs now, exactly as `_series_major` ran it before."""
        if self.layout == 0 or keep_rows:
            return
        var out = native_scratch_bytes(self.rows * self.cols * 4)
        var dims: List[Int] = [self.cols, self.rows]
        var steps: List[Int] = [4, self.row_step]
        _ = admitted_cast_nd_f32(self.address, dims, steps, self.item, self.kind,
                                 _F32P(unsafe_from_address=native_scratch_address(out)))
        self.address = native_scratch_address(out)
        self.scratch = out
        self.layout = 0


def _series_major(source: PythonObject, name: String, context: PythonObject, rows_ok: Bool) raises -> _TsaSeries:
    """`_series_major(y, name)`: the series-major float32 words of y (1-D,
    or 2-D (n_obs, n_series)), n_obs and batch. A float32 y whose memory
    already is series-major is read in place (was: copied by the cast into
    a scratch store per call); every other y is cast once into the scratch
    store (the one buffer the entry uploads). `rows_ok` (inside a
    `resident()` scope, lane gd-resident-2): a C-order float32 y is returned
    as it is with `layout` 1 and its cast deferred to `settle`."""
    var value_pin = AdmittedTypedPin()
    var value = admit_view(source, name + " y", context, value_pin)
    var kind = admitted_view_kind(value, name + " y")
    var rank = len(value.shape)
    if rank != 1 and rank != 2:
        raise Error("mojolearn " + name + ": y must be 1-D or 2-D (n_obs, n_series)")
    var rows = value.shape[0]
    var cols = 1 if rank == 1 else value.shape[1]
    if rows * cols == 0:
        raise Error("mojolearn " + name + ": y is empty")
    # the element steps in bytes (C order when the view carries none)
    var row_step = value.strides[0] if value.has_strides else value.itemsize * cols
    var col_step = (value.strides[1] if value.has_strides else value.itemsize) if rank == 2 else 0
    var f32 = (value.dtype == "<f4") if value.is_array else (value.itemsize == 4 and kind[0] == CAST_KIND_FLOAT)
    if f32 and (rows == 1 or row_step == 4) and (cols == 1 or col_step == 4 * rows):
        var address = value.addr
        return _TsaSeries(value_pin^, PythonObject(None), address, rows, cols)
    if rows_ok and f32 and rank == 2 and col_step == 4 and row_step == 4 * cols:
        var deferred = _TsaSeries(value_pin^, PythonObject(None), value.addr, rows, cols)
        deferred.layout = 1
        deferred.row_step = row_step
        deferred.item = kind[1]
        deferred.kind = kind[0]
        return deferred^
    var out = native_scratch_bytes(rows * cols * 4)
    var dims = List[Int]()
    var steps = List[Int]()
    if rank == 2:
        dims.append(cols)
        steps.append(col_step)
    dims.append(rows)
    steps.append(row_step)
    _ = admitted_cast_nd_f32(value.addr, dims, steps, kind[1], kind[0],
                 _F32P(unsafe_from_address=native_scratch_address(out)))
    var address = native_scratch_address(out)
    return _TsaSeries(value_pin^, out, address, rows, cols)


# The stationarity functions have a device image (`_mojolearn_tsa` of the GPU
# set) and a CPU identical image (`_mojolearn_tsa_host`, loaded beside it at
# import as `hw_cpu_bindings`, the one AutoARIMA(device="cpu") runs).
comptime _STATIONARITY_HAS_GPU = True
comptime _STATIONARITY_HAS_CPU = True


def _stationarity_cpu(word: PythonObject, name: String, context: PythonObject, b: PythonObject) raises -> Bool:
    """UNPACK of `kpss_test` / `select_d`'s `device=` (lane vdf-misc), once per
    call before any work, in the shared words: True for an explicit "cpu"
    beside a GPU set (the function route's CPU table,
    bindings/tsa_hw_route_unpack.mojo `tsa_function_route`). The CPU table
    is identical only, as for every device="cpu" estimator. None is one
    identity compare."""
    if word is None:
        return False
    var device = function_device_admit(word, name, _STATIONARITY_HAS_GPU, _STATIONARITY_HAS_CPU, context, b)
    if not device.host_beside:
        return False
    var nk = tsa_keys()
    if String(py=py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)) != "identical":
        device_cpu_fast()
    if py_get(context, nk[].k_hw_cpu_bindings) is None:
        # never the device table in its place
        raise Error("ImportError: device='cpu' is not connected in this installation")
    return True


def _series_keep(mut block: ScopeBlock, scope: FunctionScope, mut series: _TsaSeries, gpu: Bool,
                 source: PythonObject) raises:
    """Lane gd-resident-2: inside `resident()`, on a GPU route, the caller's
    own float32 words (series-major, or C order with `layout` 1) are kept in
    the image's store and read there in place: found, or put once per scope
    (the device lays a C-order series out series-major). A cast copy, a CPU
    route or a buffer that is not exactly the argument's own keeps nothing;
    then the deferred cast runs (`settle`) and the request is the plain one.
    Outside a scope: nothing (the series was never deferred)."""
    if gpu and scope.active() and series.caller() and metric_exact_buffer(source):
        if Int(py=classical_address(source)) == series.address:
            block.keep(0, scope, source, source, series.rows * series.cols)
    series.settle(block.address() != 0)


def tsa_kpss(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """kpss_test(y, d, D, s, pval_threshold, return_statistic, device)."""
    var nk = tsa_keys()
    var b = _b()
    var want_cpu = _stationarity_cpu(args[6], "kpss_test", context, b)
    var scope = FunctionScope(context)
    var series = _series_major(args[0], "kpss_test", context, scope.active())
    var n_obs = series.rows
    var batch = series.cols
    # the entry writes the stationarity flags as uint8 (1 stationary, 0 not)
    # straight into the result (lane vdf-misc2: was int32 words narrowed to
    # uint8 on the host after the call)
    var stationary = _array("B", "<u1", batch, 1, context)
    var stat = _array("f", "<f4", batch, 4, context)
    var d = Int(py=py_call_typed(b.int, tsa_scalar(args[1], context, True)))
    var seasonal_d = Int(py=py_call_typed(b.int, tsa_scalar(args[2], context, True)))
    var period = Int(py=py_call_typed(b.int, tsa_scalar(args[3], context, True)))
    var pval = Float64(py=py_call_typed(b.float, tsa_scalar(args[4], context)))
    var call = tsa_function_route(context, want_cpu, b)
    var route = call.route
    var block = ScopeBlock()
    _series_keep(block, scope, series, route.vendor > 0, args[0])
    var flat_address = series.address
    var flags_address = Int(py=classical_address(stationary))
    var stat_address = Int(py=classical_address(stat))
    var py = Python()
    try:
        with GILReleased(py):
            _ = tsa_kpss_run(route, flat_address, flags_address, stat_address, batch, n_obs, d, seasonal_d, period, pval,
                             block.address(), series.layout)
    finally:
        block.settle()  # drop a pin the image's scope cache did not keep
        _ = stat  # keep the Python object alive through the native call above
        _ = stationary  # keep the Python object alive through the native call above
        _ = series.scratch  # keep the Python object alive through the native call above
        _ = call.owner  # the route owner pins the image through the call
    _ = series^
    if tsa_truth(args[5], context):
        return Python.tuple(stationary, stat)
    return stationary


def tsa_select_d(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """select_d(y, D, s, d_max, pval_threshold, device)."""
    var nk = tsa_keys()
    var b = _b()
    var want_cpu = _stationarity_cpu(args[5], "select_d", context, b)
    var seasonal = Int(py=py_call_typed(b.int, tsa_scalar(args[1], context, True)))
    var limit_value = PythonObject(2 - seasonal) if args[3] is None else py_call_typed(b.int, tsa_scalar(args[3], context, True))
    var scope = FunctionScope(context)
    var series = _series_major(args[0], "select_d", context, scope.active())
    var n_obs = series.rows
    var batch = series.cols
    # the documented bound, refused by name on every vendor (the host
    # binding's own refusal; the device selector is never handed one outside it)
    if True:
        var limit = Int(py=py_call_typed(b.int, limit_value))
        if limit < 0 or limit + seasonal > 2:
            raise Error("select_d: d_max must satisfy 0 <= d_max <= 2 - D (d_max=" + String(limit) + ", D="
                        + String(seasonal) + "), refused by name")
    var out = _array("i", "<i4", batch, 4, context)
    var period = Int(py=py_call_typed(b.int, tsa_scalar(args[2], context, True)))
    var d_max = Int(py=py_call_typed(b.int, limit_value))
    var pval = Float64(py=py_call_typed(b.float, tsa_scalar(args[4], context)))
    var call = tsa_function_route(context, want_cpu, b)
    var route = call.route
    var block = ScopeBlock()
    _series_keep(block, scope, series, route.vendor > 0, args[0])
    var flat_address = series.address
    var out_address = Int(py=classical_address(out))
    var py = Python()
    try:
        with GILReleased(py):
            _ = tsa_select_d_run(route, flat_address, out_address, batch, n_obs, seasonal, period, d_max, pval,
                                 block.address(), series.layout)
    finally:
        block.settle()  # drop a pin the image's scope cache did not keep
        _ = out  # keep the Python object alive through the native call above
        _ = series.scratch  # keep the Python object alive through the native call above
        _ = call.owner  # the route owner pins the image through the call
    _ = series^
    return out


def tsa_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var nk = tsa_keys()
        # One lookup with the caller's own str (bindings/py_keys.mojo); the
        # former chain copied the name and compared it against up to 22 names.
        var operation = py_op_code(nk[].ops, call[1])
        var context = call[3]
        if operation == TSA_OPN_HW_ATTRIBUTE:
            # p3-cnn-sequence-tsa: `__getattr__` sends every missing name here
            # (hasattr / copy / pickle probes); a name that is not one of the
            # three lazy components is refused before any other work.
            var probe = call[2][0]
            if py_type(probe) is py_type(PythonObject("")):
                var text = String(py=probe)
                if text != "level_" and text != "trend_" and text != "season_":
                    raise Error("AttributeError: ExponentialSmoothing has no such attribute")
        classical_connect_numpy(context)
        if operation == TSA_OPN_KPSS_TEST:
            return tsa_kpss(call[2], context).steal_data()
        if operation == TSA_OPN_SELECT_D:
            return tsa_select_d(call[2], context).steal_data()
        # ExponentialSmoothing (bindings/tsa_hw_native.mojo)
        if operation == TSA_OPN_HW_INITIALIZE:
            return hw_initialize(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_HW_FORECAST:
            return hw_forecast(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_HW_ATTRIBUTE:
            return hw_component(call[0], call[2], context, True).steal_data()
        if operation == TSA_OPN_HW_COMPONENT:
            return hw_component(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_HW_SAVE:
            return hw_save(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_HW_FIT:
            return hw_fit(call[0], context).steal_data()
        if operation == TSA_OPN_HW_PREDICT:
            return hw_predict(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_HW_SCORE:
            return hw_score(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_HW_VENDOR_USED:
            return hw_vendor_used(call[0], context).steal_data()
        # ARIMA (bindings/tsa_arima_native.mojo)
        if operation == TSA_OPN_ARIMA_INITIALIZE:
            return arima_initialize(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_ARIMA_PARAMETER:
            return arima_parameter(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_ARIMA_REPR:
            return arima_repr(call[0], context).steal_data()
        if operation == TSA_OPN_ARIMA_FIT:
            var fitted = arima_fit(call[0], call[2], context)
            # fit bookkeeping of the former `_mode` fit wrapper
            py_setitem(py_fields(call[0]), nk[].k__mojolearn_fitted, PythonObject(True))
            return fitted.steal_data()
        if operation == TSA_OPN_ARIMA_FORECAST:
            return arima_forecast(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_ARIMA_PREDICT:
            # NotFittedError, as the former `_mode` predict guard raised it
            classical_require_fitted(call[0], False, "predict", context)
            return arima_predict(call[0], call[2], context).steal_data()
        # AutoARIMA (bindings/tsa_autoarima_native.mojo)
        if operation == TSA_OPN_AUTOARIMA_SEARCH:
            return autoarima_search(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_AUTOARIMA_INITIALIZE:
            return autoarima_initialize(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_AUTOARIMA_FORECAST:
            return autoarima_forecast(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_AUTOARIMA_FIT:
            var fitted = autoarima_fit(call[0], call[2], context)
            # fit bookkeeping of the former `_mode` fit wrapper
            py_setitem(py_fields(call[0]), nk[].k__mojolearn_fitted, PythonObject(True))
            return fitted.steal_data()
        if operation == TSA_OPN_AUTOARIMA_PREDICT:
            # NotFittedError, as the former `_mode` predict guard raised it
            classical_require_fitted(call[0], False, "predict", context)
            return autoarima_predict_native(call[0], call[2], context).steal_data()
        if operation == TSA_OPN_HW_NUMERIC_MODE_USED:
            # lane mode-readback-2: after every older code, so no older call pays this test
            return hw_numeric_mode_used(call[0], context).steal_data()
        raise Error("RuntimeError: unknown tsa operation " + String(py=call[1]))
    except error:
        var text = String(error)
        if text.startswith("NotFittedError:"):
            try:
                ref cpy = Python().cpython()
                # classical_require_fitted chose the active class (mojolearn's
                # NotFittedError, or its bridge under scikit-learn's); the ABI
                # args tuple owns the context throughout PyErr_SetString.
                var cls = causal_borrowed_item(cpy.PyTuple_GetItem(args_ptr, 3), "active_not_fitted_class")
                return causal_set_exception(error_without_class(error, "NotFittedError"), cls)
            except nested:
                return raise_python_exception(nested)
        if text.startswith("TypeError:"):
            return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
        if text.startswith("RuntimeError:"):
            return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
        if text.startswith("ImportError:"):
            return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
        if text.startswith("NotImplementedError:"):
            return raise_python_exception(error_without_class(error, "NotImplementedError"), ExceptionType("PyExc_NotImplementedError"))
        if text.startswith("IndexError:"):
            return raise_python_exception(error_without_class(error, "IndexError"), ExceptionType("PyExc_IndexError"))
        if text.startswith("ZeroDivisionError:"):
            return raise_python_exception(error_without_class(error, "ZeroDivisionError"), ExceptionType("PyExc_ZeroDivisionError"))
        if text.startswith("AttributeError:"):
            return raise_python_exception(error_without_class(error, "AttributeError"), ExceptionType("PyExc_AttributeError"))
        return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)
