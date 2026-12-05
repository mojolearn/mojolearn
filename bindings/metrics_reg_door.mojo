# SPDX-License-Identifier: Apache-2.0
# The regression metrics of python/mojolearn/_expansion_metrics.py, one
# native call each: mean_squared_log_error, root_mean_squared_log_error,
# mean_absolute_percentage_error, mean_pinball_loss, median_absolute_error,
# max_error, explained_variance_score, mean_tweedie_deviance,
# mean_poisson_deviance, mean_gamma_deviance, d2_tweedie_score,
# d2_pinball_score, d2_absolute_error_score, the options forms of
# mean_squared_error, mean_absolute_error, root_mean_squared_error and
# r2_score, and regression_report.
#
# THE ADAPTER (lane typed-core-L8, wave 3: the template of the function form,
# docs/plans/PYTHON_OUT_OF_CORE.md). This door is UNPACK -> `entry_ref_call`
# -> PACK over the family's Python-free entry core/metrics_reg_entry.mojo
# `metrics_reg_entry_v1`:
#   UNPACK: the Python admissions in the public order (each target's dtype and
#   shape, the weights', the multioutput string or custom weights', the alpha
#   and power types), each value refusal through the RUN's one body
#   (bindings/metrics_reg_run.mojo `reg_check_*`, `reg_metric_shape_check`)
#   at the same point, the image's route and the inputs' addresses or
#   resident slots read once (bindings/metrics_program_door.mojo
#   `metric_entry_open`);
#   the entry: the program (the same `_Reg` builders, stages and arena
#   layout) and its run on the image's program entry, the domain refusals,
#   the not-defined answer;
#   PACK: the float, the per-output Array, the report dict, the warning.
# Same programs, same kernels, same words: the bits do not move.
from bindings.metrics_keys_unpack import metrics_keys
from bindings.admitted_family_door import admit_family, admit_family_f64
from std.python import Python, PythonObject
from providers.python.metrics_vector_input_pyapi_unpack import metric_vector_exact
from providers.python.metrics_matrix_input_pyapi_unpack import metric_sample_weights
from providers.python.metrics_matrix_input_pyapi_pack import metric_reg_target
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem
from bindings.native_buffer_owner_pack import native_buffer_view
from bindings.classical_arrays_door import classical_address, classical_is_array, classical_dtype_str
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_pandas_door import classical_admit_value
from bindings.metrics_native_support_door import (
    metric_is_real, metric_is_bool, metric_float, metric_arguments_to, metric_undefined,
)
from bindings.metrics_device_door import metric_device_admit, metric_device_identical
from providers.python.function_device_boundary_door import function_device_scope
from bindings.classical_validate_unpack import classical_view
from bindings.arena_prog_run import metric_source_word
from bindings.arena_prog_native_door import metric_entry_run
from bindings.metrics_program_door import metric_entry_open
from bindings.metrics_program_pack import metric_f64_array
from bindings.metrics_reg_run import (
    reg_check_alpha, reg_check_target, reg_check_weights, reg_check_custom, reg_metric_shape_check, reg_metric_d2,
    reg_tweedie_power_refuse,
    REG_R2, REG_MSE, REG_MAE, REG_RMSE, REG_MSLE, REG_RMSLE, REG_MAPE, REG_MEDAE, REG_EXPLAINED_VARIANCE,
    REG_MAX_ERROR, REG_POISSON, REG_GAMMA, REG_D2_ABSOLUTE, REG_PINBALL, REG_TWEEDIE, REG_D2_TWEEDIE,
    REG_D2_PINBALL, REG_REPORT, REG_MO_UNIFORM, REG_MO_RAW, REG_MO_VARIANCE, REG_MO_CUSTOM,
)
from core.metrics_reg_entry import (
    metrics_reg_entry_v1, METRICS_REG_OP_ADMITTED, METRICS_REG_ADDRESSES, METRICS_REG_INTS, METRICS_REG_FLOATS,
    METRICS_REG_FLAG_FORCE_FINITE, METRICS_REG_FLAG_PARAM, METRICS_REG_FLAG_RANGES, METRICS_REG_FLAG_OUTPUT_RANGES,
    METRICS_REG_FLAG_STORE,
)
from core.entry_table import EntryRef
from bindings.family_common_unpack import (
    FAMILY_F32P,
    FAMILY_F64P,
    family_repr,
    family_str,
    family_isinstance,
    family_shape_repr,
)
from bindings.family_common_pack import (
    family_call,
    family_call_kw,
    family_array,
)
from bindings.operation_names_metric import (
    METRIC_OPN_FAMILY_METRIC_D2_ABSOLUTE,
    METRIC_OPN_FAMILY_METRIC_D2_PINBALL,
    METRIC_OPN_FAMILY_METRIC_D2_TWEEDIE,
    METRIC_OPN_FAMILY_METRIC_EXPLAINED_VARIANCE,
    METRIC_OPN_FAMILY_METRIC_GAMMA,
    METRIC_OPN_FAMILY_METRIC_MAPE,
    METRIC_OPN_FAMILY_METRIC_MAX_ERROR,
    METRIC_OPN_FAMILY_METRIC_MEDAE,
    METRIC_OPN_FAMILY_METRIC_MSLE,
    METRIC_OPN_FAMILY_METRIC_PINBALL,
    METRIC_OPN_FAMILY_METRIC_POISSON,
    METRIC_OPN_FAMILY_METRIC_R2_OPTIONS,
    METRIC_OPN_FAMILY_METRIC_REGRESSION_ERROR,
    METRIC_OPN_FAMILY_METRIC_REGRESSION_REPORT,
    METRIC_OPN_FAMILY_METRIC_RMSLE,
    METRIC_OPN_FAMILY_METRIC_TWEEDIE,
)
from bindings.py_scalars import builtin_types


@always_inline
def _reg_src() -> UInt64:
    """The sources word of `_reg_new`'s pins (y_true, y_pred, weights) over
    the door call's arguments 0, 1 and 2 (lane vdf-xm-wire2): inside
    `resident()` a converted copy (a float64 y_true narrowed to float32) is
    a per-call temporary, never kept resident; the caller's float32 buffer is
    kept as before."""
    return metric_source_word(0, 0) | metric_source_word(1, 1) | metric_source_word(2, 2)


# TOMBSTONE: `_Prog` (the third copy of the metric program builder, with a per-program Python opcode
# snapshot), the Python-holding `_Reg`, `_reg_run` and the `_arena_*` readers deleted 2026-11-12 by lane
# metric-programs-2: one door program (bindings/metrics_program_door.mojo `MetricDoorProg`), a typed `_Reg`
# (bindings/metrics_reg_run.mojo) and the typed reads on `MetricArenaOwner`; code recoverable at 4f5a5ae6d8.
# TOMBSTONE: the door's own program assembly and run (`_mean_error`, `_median_absolute_error`, `_max_error`,
# `_explained_variance`, `_tweedie`, `_d2_pinball`, `_r2_options`, `_regression_report`'s stages, `_reg_result`)
# deleted 2026-12-04 by lane typed-core-L8: the entry core/metrics_reg_entry.mojo runs the same builders
# (`reg_metric_request_run`, `reg_report_run`); code recoverable at the lane's merge base.


struct _RegIn(Movable):
    """UNPACK of `_Reg(y_true, y_pred, sample_weight, multioutput, caller)`:
    the admitted y, p (and w) in the program's input order, the shape, the
    multioutput word and the admitted custom weights (their binary64 words,
    read once by the entry)."""
    var pins: List[PythonObject]
    var n: Int
    var d: Int
    var mo: Int
    var custom: PythonObject

    def __init__(out self, var pins: List[PythonObject], n: Int, d: Int, mo: Int, custom: PythonObject):
        self.pins = pins^
        self.n = n
        self.d = d
        self.mo = mo
        self.custom = custom


# ---------------------------------------------------------------- validation


def _reg_target(source: PythonObject, name: String, caller: String, context: PythonObject) raises -> PythonObject:
    """One `_Reg` target: `materialize_f32_lists`, the float32 dtype rule,
    (n,) as (n, 1), the nonempty rank rule, C order, finite. Returns
    (array, n, n_outputs)."""
    if metric_vector_exact(source, context):
        return metric_reg_target(source, name, caller, context)
    var b = builtin_types()
    var view = classical_view(source, context, name)
    var typestr = classical_dtype_str(view, context)
    var cast = False
    if (typestr == "<f8" or typestr == "<i8") and not classical_is_array(source, context):
        var listed = py_type(source) is b[].t_list or py_type(source) is b[].t_tuple
        var buffered = True
        if not listed:
            try:
                _ = native_buffer_view(source)
            except:
                buffered = False
        if listed or not buffered:
            view = admit_family(view, -1, name, context, admitted=True, empty=True).array
            typestr = "<f4"
            cast = True
    # float64 is converted once by the shared admission cast below (Andrew, 2026-11-27).
    if typestr != "<f4" and typestr != "<f8":
        raise Error("TypeError: mojolearn " + caller + ": " + name + " must have dtype float32 or float64")
    var nd = Int(py=view.ndim)
    var rows = Int(py=view.shape[0]) if nd >= 1 else 0
    var cols = 1
    if nd == 2:
        cols = Int(py=view.shape[1])
    if (nd != 1 and nd != 2) or rows == 0 or cols == 0:
        raise Error("mojolearn " + caller + ": " + name + " must be a nonempty (n,) or (n, n_outputs) array")
    # (n,) reads as (n, 1): the same C-ordered words.
    # p3-labels-metrics: a list already cast above is the fresh C-order
    # float32 array this cast would return; it is not cast twice.
    var flat = view if cast else admit_family(view, -1, name, context, admitted=True, empty=True).array
    reg_check_target(Int(py=classical_address(flat)), rows * cols, caller, name)
    _ = flat  # keep the Python object alive through the native calls above
    _ = view^
    return Python.tuple(flat, PythonObject(rows), PythonObject(cols))


def _reg_weights(source: PythonObject, n: Int, caller: String, context: PythonObject) raises -> PythonObject:
    """`_metrics_impl._sample_weight_f32`: 1-D, n entries, finite and
    nonnegative, a positive total; None stays None."""
    if source is None:
        return PythonObject(None)
    if metric_vector_exact(source, context):
        return metric_sample_weights(source, n, caller, context)
    var view: PythonObject
    try:
        view = classical_view(source, context, "sample_weight")
    except error:
        # an empty or ragged list is refused by the sequence reader; the
        # refusal names the argument, as `_sample_weight_f32` did
        var text = String(error)
        if text.startswith("TypeError: "):
            raise error^
        raise Error("mojolearn " + caller + ": sample_weight: " + text)
    var nd = Int(py=view.ndim)
    if nd != 1:
        raise Error("mojolearn " + caller + ": sample_weight must be 1-D, got shape " + family_shape_repr(view))
    var count = Int(py=view.shape[0])
    if count != n:
        raise Error("mojolearn " + caller + ": sample_weight has " + String(count) + " entries for " + String(n) + " samples")
    var w = admit_family(view, -1, "sample_weight", context, admitted=True, empty=True).array
    reg_check_weights(Int(py=classical_address(w)), n, caller)
    _ = w  # keep the Python object alive through the native calls above
    _ = view^
    return w


def _reg_new(args: PythonObject, multioutput: PythonObject, caller: String, variance_ok: Bool,
             context: PythonObject) raises -> _RegIn:
    """UNPACK `_Reg(y_true, y_pred, sample_weight, multioutput, caller)` from
    args = (y_true, y_pred, sample_weight, ...): the admitted y, p (and w)
    in the program's input order, the shape and the multioutput word."""
    var b = builtin_types()
    var y = _reg_target(args[0], "y_true", caller, context)
    var p = _reg_target(args[1], "y_pred", caller, context)
    var n = Int(py=y[1])
    var d = Int(py=y[2])
    if n != Int(py=p[1]) or d != Int(py=p[2]):
        raise Error("mojolearn " + caller + ": y_true and y_pred have different shapes ("
                    + String(n) + ", " + String(d) + ") and (" + String(Int(py=p[1])) + ", "
                    + String(Int(py=p[2])) + ")")
    var w = _reg_weights(args[2], n, caller, context)
    var mo = REG_MO_UNIFORM
    var custom = PythonObject(None)
    if family_isinstance(multioutput, b[].t_str):
        var allowed = Python.tuple(PythonObject("raw_values"), PythonObject("uniform_average"))
        if variance_ok:
            allowed = Python.tuple(PythonObject("raw_values"), PythonObject("uniform_average"), PythonObject("variance_weighted"))
        if not py_contains(allowed, multioutput):
            raise Error("Allowed 'multioutput' string values are " + family_repr(allowed)
                        + ". You provided multioutput=" + family_repr(multioutput))
        var spelled = String(multioutput)
        if spelled == "raw_values":
            mo = REG_MO_RAW
        elif spelled == "variance_weighted":
            mo = REG_MO_VARIANCE
    elif multioutput is not None:
        # `[float(v) for v in flatten_mo(multioutput)]`, as binary64: the
        # entry reads the d words once (the program's own words).
        var view = classical_view(multioutput, context, "multioutput")
        custom = admit_family_f64(view, "multioutput", context)
        reg_check_custom(Int(py=custom.size), d)
        mo = REG_MO_CUSTOM
    var pins = List[PythonObject](capacity=3)
    pins.append(y[0])
    pins.append(p[0])
    if w is not None:
        pins.append(w)
    return _RegIn(pins^, n, d, mo, custom)


def _metric_real(value: PythonObject, context: PythonObject) raises -> Bool:
    return metric_is_real(value, context) and not metric_is_bool(value, context)


def _check_alpha(alpha: PythonObject, context: PythonObject) raises -> Float64:
    """`_expansion_metrics._check_alpha`: a real number in [0, 1]."""
    if not _metric_real(alpha, context):
        raise Error("alpha must be a real number in [0, 1]")
    var value = metric_float(alpha, context)
    reg_check_alpha(value)
    return value


def _undefined(message: String, context: PythonObject) raises:
    metric_undefined(message, context)


def _tweedie_power(power: PythonObject, context: PythonObject) raises -> Float64:
    if not _metric_real(power, context):
        raise Error("power must be a real number")
    return Float64(py=family_call(builtin_types()[].t_float, power))


def _nan() raises -> PythonObject:
    return py_call(builtin_types()[].t_float, PythonObject("nan"))


# ---------------------------------------------------------------- the entry call


def _reg_call(metric: Int, req: _RegIn, flags: Int, param: Float64, shown: String, args: PythonObject,
              mode: PythonObject, context: PythonObject, values: Int, capacity: Int) raises -> Int:
    """UNPACK of the route and the inputs (`metric_entry_open`), one entry
    call with the GIL released (`metric_entry_run`), the slots released;
    the warning word. `values`: the caller's binary64 words, `capacity` of
    them."""
    # The custom weights' address (a Python read) BEFORE the inputs are opened: `metric_entry_open` may put
    # resident slots that only `metric_entry_run` releases, so nothing that can raise sits between the two
    # (audit lane A1, wave 5; the old door read these words at UNPACK, before its run).
    var custom = 0
    if req.mo == REG_MO_CUSTOM:
        custom = Int(py=classical_address(req.custom))
    var pin = metric_entry_open(req.pins, UInt64(0), _reg_src(), args, mode, context)
    var program = pin.route.route.program
    var words = flags
    if pin.route.route.ranges:
        words |= METRICS_REG_FLAG_RANGES
    if pin.route.route.output_ranges:
        words |= METRICS_REG_FLAG_OUTPUT_RANGES
    if pin.route.route.store:
        words |= METRICS_REG_FLAG_STORE
    var has_w = len(req.pins) == 3
    var any_slot = len(pin.inputs.slots) > 0
    var shown_bytes = shown.as_bytes()
    var shown_at = Int(shown_bytes.unsafe_ptr()) if len(shown_bytes) > 0 else 0
    var a: Array[Int, METRICS_REG_ADDRESSES] = [
        pin.inputs.addresses[0], pin.inputs.addresses[1], pin.inputs.addresses[2] if has_w else 0, custom, values,
        Int(MutPointer(to=program)), shown_at,
    ]
    var q: Array[Int, METRICS_REG_INTS] = [
        req.n, req.d, req.mo, words, len(shown_bytes), capacity,
        pin.inputs.slots[0] if any_slot else -1, pin.inputs.slots[1] if any_slot else -1,
        pin.inputs.slots[2] if any_slot and has_w else -1,
    ]
    var f: Array[Float64, METRICS_REG_FLOATS] = [param]
    var warn = metric_entry_run(pin.inputs, EntryRef(metrics_reg_entry_v1, 0), metric + METRICS_REG_OP_ADMITTED,
                                Int(a.unsafe_ptr()), METRICS_REG_ADDRESSES, Int(q.unsafe_ptr()), METRICS_REG_INTS,
                                Int(f.unsafe_ptr()), METRICS_REG_FLOATS)
    # The request words are addresses, not owners: keep them past the call.
    _ = a
    _ = q
    _ = f
    _ = program
    _ = shown_bytes
    _ = shown
    _ = pin^
    return warn


def _reg_value(metric: Int, var req: _RegIn, flags: Int, param: Float64, shown: String, args: PythonObject,
               mode: PythonObject, context: PythonObject) raises -> PythonObject:
    """One metric: the entry's value, PACKed as the door answered it: a float,
    or the per-output float64 Array for raw_values."""
    if req.mo == REG_MO_RAW:
        var values = List[Float64](length=req.d, fill=0.0)
        _ = _reg_call(metric, req, flags, param, shown, args, mode, context, Int(values.unsafe_ptr()), req.d)
        return metric_f64_array(values, context)
    var one: Array[Float64, 1] = [0.0]
    _ = _reg_call(metric, req, flags, param, shown, args, mode, context, Int(one.unsafe_ptr()), 1)
    var value = one[0]
    _ = one
    return PythonObject(value)


def _reg_metric(metric: Int, args: PythonObject, multioutput: PythonObject, caller: String, variance_ok: Bool,
                flags: Int, param: Float64, mode: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_reg_metric` whose targets are the door call's own arguments."""
    return _reg_metric(metric, args, multioutput, caller, variance_ok, flags, param, PythonObject(None), mode,
                       context, args)


def _reg_metric(metric: Int, args: PythonObject, multioutput: PythonObject, caller: String, variance_ok: Bool,
                flags: Int, param: Float64, shown_source: PythonObject, mode: PythonObject, context: PythonObject,
                source: PythonObject) raises -> PythonObject:
    """`_Reg` UNPACK of `args`, the RUN's output-count refusals and
    not-defined answer (`reg_metric_shape_check`, before any route or input
    is read, as the door answered NaN before building a program), then the
    entry. `source`: the door call's arguments the targets were admitted from
    (the resident scope's source word); `shown_source`: the power the Tweedie
    domain words print (`str(power)`), or None."""
    var req = _reg_new(args, multioutput, caller, variance_ok, context)
    if reg_metric_shape_check(metric, req.n, req.d, 0):
        var what = String("D^2") if reg_metric_d2(metric) else String("R^2")
        _undefined(what + " score is not well-defined with less than two samples.", context)
        return _nan()
    if metric == REG_TWEEDIE or metric == REG_D2_TWEEDIE:
        # The door's power refusal, before any input is opened or uploaded into
        # a `resident()` scope (wave 3 raised it inside the entry, after
        # `metric_entry_open`; lane typed-core-L8 wave 4 restored the order).
        reg_tweedie_power_refuse(param, caller)
    var shown = family_str(shown_source) if shown_source is not None else String("")
    return _reg_value(metric, req^, flags, param, shown, source, mode, context)


def _reg_metric_finite(metric: Int, args: PythonObject, multioutput: PythonObject, caller: String,
                       variance_ok: Bool, force_finite: PythonObject, mode: PythonObject,
                       context: PythonObject) raises -> PythonObject:
    """r2_score / explained_variance_score with `force_finite`: `_reg_metric` whose flag word is read from the
    `force_finite` object (`bool(force_finite)`) AFTER the targets' admission and the not-defined answer, where the
    old `_r2_options` / `_explained_variance` read it (audit lane A1, wave 5: the converted rows read it first, so
    a force_finite whose truth test raises was refused where the old door answered NaN, and a double fault raised
    the other refusal first). The targets are the door call's own arguments."""
    var req = _reg_new(args, multioutput, caller, variance_ok, context)
    if reg_metric_shape_check(metric, req.n, req.d, 0):
        var what = String("D^2") if reg_metric_d2(metric) else String("R^2")
        _undefined(what + " score is not well-defined with less than two samples.", context)
        return _nan()
    var flags = METRICS_REG_FLAG_FORCE_FINITE if Bool(py=py_call(builtin_types()[].t_bool, force_finite)) else 0
    return _reg_value(metric, req^, flags, 0.0, String(""), args, mode, context)


def _regression_report(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_pred, sample_weight, multioutput, force_finite, mode):
    the mean squared error, the mean absolute error and the R^2 score of one
    program (the entry's REG_REPORT)."""
    var b = builtin_types()
    if py_type(args[5]) is not b[].t_str or String(args[5]) != "identical":
        raise Error("regression_report requires numeric_mode='identical'")
    from bindings.host_inference_scalars_door import host_inference_scalar
    host_inference_scalar(args[4], context, True)
    var req = _reg_new(args, args[3], "regression_report", False, context)
    var flags = METRICS_REG_FLAG_FORCE_FINITE if Bool(py=args[4]) else 0
    var k = req.d if req.mo == REG_MO_RAW else 1
    var values = List[Float64](length=3 * k, fill=0.0)
    var raw = req.mo == REG_MO_RAW
    var warn = _reg_call(REG_REPORT, req, flags, 0.0, String(""), args, args[5], context, Int(values.unsafe_ptr()), 3 * k)
    var result = Python.dict()
    var nk = metrics_keys()
    py_setitem(result, nk[].k_mean_squared_error, _report_item(values, 0, k, raw, context))
    py_setitem(result, nk[].k_mean_absolute_error, _report_item(values, k, k, raw, context))
    if warn != 0:
        _undefined("R^2 score is not well-defined with less than two samples.", context)
        py_setitem(result, nk[].k_r2_score, _nan())
    else:
        py_setitem(result, nk[].k_r2_score, _report_item(values, 2 * k, k, raw, context))
    return result


def _report_item(values: List[Float64], start: Int, k: Int, raw: Bool, context: PythonObject) raises -> PythonObject:
    """PACK one report result: a float, or its per-output float64 Array."""
    if not raw:
        return PythonObject(values[start])
    var part = List[Float64](capacity=k)
    for i in range(k):  # driver-loop: over the metric's outputs
        part.append(values[start + i])
    return metric_f64_array(part, context)


def metrics_reg_unknown_operation(operation: String) raises:
    """A `family_metric_*` name the operation table does not hold (the shells
    pass table names only): the text the chain raised for it."""
    raise Error("RuntimeError: unknown regression metric " + operation)


def metrics_reg_operation(operation: Int, var args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The regression metrics; each shell passes its arguments in its
    signature's order (see python/mojolearn/_expansion_metrics.py).
    `operation` is the leaf code of bindings/operation_names_metric.mojo.
    The native callers' form (bindings/xseq_score_native_door.mojo): no
    `device` item, the route of the caller's context."""
    var end = len(args)
    return _metrics_reg_run(operation, args^, end, context)


def metrics_reg_public(operation: Int, var args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The family door's form (bindings/family_native_door.mojo): the public
    shell's tuple ends with its `device` (lane vdf-metrics), read FIRST, before
    any admission or work (bindings/metrics_device_door.mojo). The programs
    run in `function_device_scope`'s context."""
    var end = len(args) - 1
    if end < 0:
        raise Error("TypeError: a public metric call carries its device as the last argument")
    var device = metric_device_admit(args[end], "this mojolearn.metrics function", context)
    if device.host_beside:
        metric_device_identical(_reg_mode(operation, args, end), context)
    return _metrics_reg_run(operation, args^, end, function_device_scope(device, context))


def _reg_mode(operation: Int, args: PythonObject, end: Int) raises -> PythonObject:
    """The `numeric_mode` item (explicit device="cpu" beside a GPU set only):
    the last item, except the metrics with an alpha or a power after it."""
    if operation == METRIC_OPN_FAMILY_METRIC_PINBALL or operation == METRIC_OPN_FAMILY_METRIC_D2_PINBALL:
        var first_mode = args[4]  # a local, never a returned subscript (AGENTS.md part 6)
        return first_mode
    if operation == METRIC_OPN_FAMILY_METRIC_TWEEDIE or operation == METRIC_OPN_FAMILY_METRIC_D2_TWEEDIE:
        var second_mode = args[3]  # a local, never a returned subscript (AGENTS.md part 6)
        return second_mode
    var last_mode = args[end - 1]  # a local, never a returned subscript (AGENTS.md part 6)
    return last_mode


def _metrics_reg_run(operation: Int, var args: PythonObject, end: Int, context: PythonObject) raises -> PythonObject:
    """`args[:end]` are the metric's own arguments; `context` is already the
    device's. Each row: the arguments' admission in the public order, then
    the entry's metric code."""
    classical_connect_numpy(context)
    classical_admit_value(args, context)
    args = metric_arguments_to(args, 0, end, context)
    if operation == METRIC_OPN_FAMILY_METRIC_REGRESSION_REPORT:
        return _regression_report(args, context)
    if operation == METRIC_OPN_FAMILY_METRIC_REGRESSION_ERROR:
        # args = (name, y_true, y_pred, sample_weight, multioutput, mode):
        # mean_squared_error / mean_absolute_error / root_mean_squared_error
        # with weights, multioutput or 2-D targets.
        var name = String(args[0])
        var rest = Python.tuple(args[1], args[2], args[3], args[4], args[5])
        var metric = -1
        if name == "mean_squared_error":
            metric = REG_MSE
        elif name == "mean_absolute_error":
            metric = REG_MAE
        elif name == "root_mean_squared_error":
            metric = REG_RMSE
        else:
            raise Error("RuntimeError: unknown regression error metric " + family_repr(args[0]))
        return _reg_metric(metric, rest, rest[3], name, False, 0, 0.0, rest[4], context)
    if operation == METRIC_OPN_FAMILY_METRIC_R2_OPTIONS:
        # args = (y_true, y_pred, sample_weight, multioutput, force_finite, mode)
        return _reg_metric_finite(REG_R2, args, args[3], "r2_score", True, args[4], args[5], context)
    if operation == METRIC_OPN_FAMILY_METRIC_MSLE:
        return _reg_metric(REG_MSLE, args, args[3], "mean_squared_log_error", False, 0, 0.0, args[4],
                           context)
    if operation == METRIC_OPN_FAMILY_METRIC_RMSLE:
        return _reg_metric(REG_RMSLE, args, args[3], "root_mean_squared_log_error", False, 0, 0.0,
                           args[4], context)
    if operation == METRIC_OPN_FAMILY_METRIC_MAPE:
        return _reg_metric(REG_MAPE, args, args[3], "mean_absolute_percentage_error", False, 0, 0.0,
                           args[4], context)
    if operation == METRIC_OPN_FAMILY_METRIC_PINBALL:
        # args = (y_true, y_pred, sample_weight, multioutput, mode, alpha)
        var alpha = _check_alpha(args[5], context)
        return _reg_metric(REG_PINBALL, args, args[3], "mean_pinball_loss", False, METRICS_REG_FLAG_PARAM, alpha,
                           args[4], context)
    if operation == METRIC_OPN_FAMILY_METRIC_MEDAE:
        return _reg_metric(REG_MEDAE, args, args[3], "median_absolute_error", False, 0, 0.0, args[4],
                           context)
    if operation == METRIC_OPN_FAMILY_METRIC_MAX_ERROR:
        # args = (y_true, y_pred, mode): no weights, one output
        return _reg_metric(REG_MAX_ERROR, Python.tuple(args[0], args[1], PythonObject(None)),
                           PythonObject("uniform_average"), "max_error", False, 0, 0.0, PythonObject(None), args[2],
                           context, args)
    if operation == METRIC_OPN_FAMILY_METRIC_EXPLAINED_VARIANCE:
        # args = (y_true, y_pred, sample_weight, multioutput, force_finite, mode)
        return _reg_metric_finite(REG_EXPLAINED_VARIANCE, args, args[3], "explained_variance_score", True, args[4],
                                  args[5], context)
    if operation == METRIC_OPN_FAMILY_METRIC_TWEEDIE or operation == METRIC_OPN_FAMILY_METRIC_D2_TWEEDIE:
        # args = (y_true, y_pred, sample_weight, mode, power)
        var d2 = operation == METRIC_OPN_FAMILY_METRIC_D2_TWEEDIE
        var power = _tweedie_power(args[4], context)
        # the power as the domain words print it (`str(power)`), read only
        # when a domain refusal can name it (power 0 scans no sign)
        var shown_source = args[4] if power != 0 else PythonObject(None)
        var caller = String("d2_tweedie_score") if d2 else String("mean_tweedie_deviance")
        return _reg_metric(REG_D2_TWEEDIE if d2 else REG_TWEEDIE, Python.tuple(args[0], args[1], args[2]),
                           PythonObject("uniform_average"), caller, False, METRICS_REG_FLAG_PARAM, power,
                           shown_source, args[3], context, args)
    if operation == METRIC_OPN_FAMILY_METRIC_POISSON or operation == METRIC_OPN_FAMILY_METRIC_GAMMA:
        # args = (y_true, y_pred, sample_weight, mode)
        var gamma = operation == METRIC_OPN_FAMILY_METRIC_GAMMA
        return _reg_metric(REG_GAMMA if gamma else REG_POISSON, Python.tuple(args[0], args[1], args[2]),
                           PythonObject("uniform_average"), "mean_tweedie_deviance", False, 0, 0.0,
                           PythonObject(None), args[3], context, args)
    if operation == METRIC_OPN_FAMILY_METRIC_D2_PINBALL:
        # args = (y_true, y_pred, sample_weight, multioutput, mode, alpha)
        var alpha = _check_alpha(args[5], context)
        return _reg_metric(REG_D2_PINBALL, args, args[3], "d2_pinball_score", False, METRICS_REG_FLAG_PARAM, alpha,
                           args[4], context)
    if operation == METRIC_OPN_FAMILY_METRIC_D2_ABSOLUTE:
        return _reg_metric(REG_D2_ABSOLUTE, args, args[3], "d2_pinball_score", False, 0, 0.0, args[4],
                           context)
    raise Error("RuntimeError: unknown regression metric " + String(operation))
