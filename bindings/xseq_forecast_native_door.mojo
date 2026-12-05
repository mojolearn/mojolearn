# SPDX-License-Identifier: Apache-2.0
"""Native public operations of the sequence-expansion forecasters: the theta
family (`_x_sequence_theta.py`), Croston (`_x_sequence_croston.py`), ETS
(`_x_sequence_ets.py`), GARCH (`_x_sequence_garch.py`), VAR
(`_x_sequence_var.py`) and STL (`_x_sequence_stl.py`).

Each public `fit` and `predict` is one call: the input admission and float32
copy, the model checks in the Python bodies' words, the compiled
`_mojolearn_x_sequence` entry with the same argument words, and the fitted
attributes or the forecast dict. The stored-forecast reuse of theta and ETS
(a repeated `predict` on the same fitted series returns the stored arrays)
is kept as it was.

UNPACK/PACK only (lane doorsplit-cnn-xseq, 2026-11-11): the checks, setting
words, code words, word copies and glue calls run in
`sequence/xseq_forecast_run.mojo`; this file reads the fields, admits and
owns the buffers, releases the GIL around each glue call and publishes the
fitted state.
"""
from std.ffi import c_int
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.base_helpers_key_unpack import base_helpers_key
from std.python._cpython import PyObjectPtr
from std.python._cpython import PyObjectPtr, GILReleased
from bindings.classical_pandas_door import classical_admit_value, native_pandas_exact, native_pandas_f32
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_exceptions_door import classical_require_fitted
from bindings.sequential_admission_door import _one_of
from providers.python.autoarima_lifecycle_pyapi_door import _fields
from providers.python.array_metadata_pyapi_door import ArrayPin, array_shape_once, array_metadata_once
from providers.python.arima_buffer_pyapi_door import ArimaBuffer, arima_buffer
from providers.python.forecast_initialize_pyapi_pack import forecast_initialize
from providers.python.forecast_matrix_pyapi_door import forecast_matrix
from providers.python.forecast_owner_pyapi_unpack import forecast_commit
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_fields, py_contains
from bindings.forecast_device_door import forecast_finite, forecast_positive_host
from bindings.xseq_native_common_door import (
    XF32P, XI64P, xseq_route, xseq_input, xseq_refuse_f64, xseq_zeros, xseq_addr, xseq_f32p,
    xseq_reshape, xseq_item, xseq_first, xseq_column_f32, xseq_column_i64, xseq_mean_dict, xseq_int,
    xseq_float, xseq_truth,
)
from sequence.xseq_forecast_run import (
    forecast_run_letter, forecast_run_copy_f32_words, forecast_run_theta_check_n, forecast_run_theta_mask,
    forecast_run_theta_codes, forecast_run_croston_check_n,
    forecast_run_croston_check_h, forecast_run_croston, forecast_run_croston_forecast, forecast_run_ets_check_n,
    forecast_run_ets_season, forecast_run_ets_needs_positive, forecast_run_min_above_zero,
    forecast_run_ets_check_positive, forecast_run_ets_check_tiny, forecast_run_ets_check_counts,
    forecast_run_ets_mask,
    forecast_run_garch_check_n, forecast_run_garch_check_finite, forecast_run_garch_horizon,
    forecast_run_garch_words, forecast_run_garch_stall, forecast_run_garch,
)
from core.admitted_input_nd import admitted_cast_nd_f32
from bindings.admitted_sequence_door import admitted_ndarray_f32
from bindings.member_held_view_door import (
    member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from providers.python.device_route_boundary_door import DeviceRouteOwner
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_EXPORT, MEMBER_SERIES_MAJOR, MEMBER_FIT_CHECKED,
    MEMBER_BLOCK_FAMILY,
)
from core.member_families import MEMBER_FAMILY_FORECAST_SEQ
from bindings.xseq_keys_unpack import (
    xseq_keys, XSEQ_OPN_VAR_INITIALIZE, XSEQ_OPN_THETA_INITIALIZE, XSEQ_OPN_THETA_FIT, XSEQ_OPN_THETA_PREDICT,
    XSEQ_OPN_CROSTON_FIT, XSEQ_OPN_CROSTON_PREDICT, XSEQ_OPN_ETS_FIT, XSEQ_OPN_ETS_PREDICT, XSEQ_OPN_GARCH_FIT,
)
from bindings.py_balanced import py_item

# Theta's fitted state per model is the theta MEMBER's state in the view
# hold (lane typed-core-L7, wave 4; `_theta_predict`). It replaced the
# prepared-owner record `xseq_theta_fit_v1` (`(_y, settings key, info copy,
# model names)`, lane ne1-a-decomp-tsa N031) and the `_fitted_h` stored
# forecast: the member keeps the info rows and the stored forecast, keyed
# by `_y` and the settings words.
comptime _MEMBER_THETA = 0
comptime _THETA_INFO_BLOCK = MEMBER_BLOCK_FAMILY + 1  # sequence/forecast_seq_member.mojo `_BLOCK_INFO`
# ETS (lane typed-core-L7, wave 4b): the same view hold; `_last` (the
# stored-forecast tuple) is replaced by the member's stored forecast, info
# rows and seasonal states.
comptime _MEMBER_ETS = 1
comptime _ETS_INFO_BLOCK = MEMBER_BLOCK_FAMILY + 1  # sequence/forecast_seq_member.mojo `_BLOCK_INFO`
comptime _ETS_STATES_BLOCK = MEMBER_BLOCK_FAMILY + 2  # sequence/forecast_seq_member.mojo `_BLOCK_STATES`


def _series(source: PythonObject, label: String, copy: Bool, context: PythonObject) raises -> PythonObject:
    """`(one, Y)`: `y = np.asarray(source)` and `Y` the C-ordered float32
    (batch, n_obs) view of it (one series reshaped to one row); `copy` keeps
    a private copy. A float64 series is converted once by the shared cast
    (core/admitted_input_nd.mojo: round-to-nearest-even, a finite value
    outside float32's range refused by its column)."""
    var nk = xseq_keys()
    var lifecycle = py_item(context, nk[].k_xseq_lifecycle_context)
    classical_admit_value(source, lifecycle)
    var prepared = source
    if native_pandas_exact(source):
        # Native pandas block storage as one float32 copy (float64 storage
        # through the same narrowing, core/classical_pandas_impl.mojo).
        prepared = native_pandas_f32(source, lifecycle, False, True)
    var y = xseq_input(prepared, context)
    var shape = array_shape_once(y, lifecycle)
    if len(shape) != 1 and len(shape) != 2:
        raise Error(label + ": input must be one series or a matrix of series")
    var pin = ArrayPin()
    var metadata = array_metadata_once(y, shape^, label, lifecycle, pin)
    var one = len(metadata.shape) == 1
    var rows = 1 if one else metadata.shape[0]
    var cols = metadata.shape[0] if one else metadata.shape[1]
    var arr = y
    var address = metadata.source.addr
    if not copy and metadata.f32_c() and py_type(y) is py_item(context, nk[].k_ndarray):
        if one:
            arr = xseq_reshape(y, Python.tuple(1, cols))
    else:
        # One parallel cast into uninitialised storage (REGRESSIONS F3/C3).
        arr = admitted_ndarray_f32(Python.tuple(rows, cols), rows * cols, context)
        var strides = List[Int]()
        strides.append(metadata.source.s0)
        if not one:
            strides.append(metadata.source.s1)
        _ = admitted_cast_nd_f32(metadata.source.addr, metadata.shape, strides, metadata.source.itemsize,
                     metadata.source.kind, xseq_f32p(arr))
        address = Int(py=xseq_addr(arr))
    _ = metadata
    _ = pin^  # the door's pin held the input storage through the cast
    return Python.tuple(one, arr, rows, cols, address)


def _no_exog(value: PythonObject, message: String) raises:
    if value is not None:
        raise Error("NotImplementedError: " + message)


def _store(fields: PythonObject, key: PythonObject, value: PythonObject) raises:
    # bw2-sequence (2026-11-20): takes the held key `nk[].k_<name>` (it built
    # the Python str from a String name on every store).
    py_setitem(fields, key, value)


def _set(value: PythonObject) -> Bool:
    return value is not None


def _float_or_zero(value: PythonObject) raises -> Float64:
    return 0.0 if value is None else xseq_float(value)


def _stored_buffer(value: PythonObject, name: String, rank: Int, context: PythonObject) raises -> ArimaBuffer:
    var nk = xseq_keys()
    if py_type(value) is not py_item(context, nk[].k_ndarray):
        raise Error("TypeError: stored forecast buffers require exact native ndarrays")
    var captured = arima_buffer(value, name, py_item(context, nk[].k_xseq_lifecycle_context), True)
    if len(captured.shape) != rank:
        raise Error("ValueError: stored forecast buffer has the wrong rank")
    return captured^


# ---------------------------------------------------------------- theta

def _theta_fit(model: PythonObject, fields: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    _no_exog(args[1], "Theta: exogenous regressors are not implemented")
    var series = _series(args[0], "Theta", True, context)
    var nk = xseq_keys()
    _store(fields, nk[].k__one, series[0])
    _store(fields, nk[].k__y, series[1])
    var y = series[1]
    forecast_run_theta_check_n(Int(py=series[3]))
    _store(fields, nk[].k__fitted_h, PythonObject(None))
    return model


def theta_member_words(fields: PythonObject, context: PythonObject) raises -> List[Float64]:
    """The NEW words of a theta member (sequence/forecast_seq_member.mojo,
    kind 0) from the estimator's admitted settings: the words the old
    door's predict handed `forecast_run_theta` (the model name mapped by the
    connected code table). Shared by the public predict below and the
    meta-estimators' admission (providers/python/member_forecast_seq_boundary_door.mojo)."""
    var nk = xseq_keys()
    var chosen = py_get(fields, nk[].k_model)
    # the old door's order (f2ed0dbf1e `_theta_predict` full branch): the three optional settings read and
    # converted, then the model code, then the decomposition, then the season length; two bad settings at once
    # raise the one the old door raised first (round 2 R2-NN)
    var initial = py_item(fields, nk[].k_initial_smoothed)
    var alpha = py_item(fields, nk[].k_alpha)
    var theta = py_item(fields, nk[].k_theta)
    var mask = forecast_run_theta_mask(_set(initial), _set(alpha), _set(theta))
    var initial_word = _float_or_zero(initial)
    var alpha_word = _float_or_zero(alpha)
    var theta_word = _float_or_zero(theta)
    var code = -1 if chosen is None else Int(py=py_item(context, nk[].k_xseq_theta_codes)[chosen])
    var additive = not Bool(py=py_item(fields, nk[].k_decomposition_type) == PythonObject("multiplicative"))
    var words: List[Float64] = [
        Float64(_MEMBER_THETA), Float64(Int(py=py_item(fields, nk[].k_season_length))), Float64(code),
        1.0 if additive else 0.0, Float64(mask), initial_word, alpha_word, theta_word,
    ]
    return words^


def _forecast_plan(model: PythonObject, route_owner: PythonObject, context: PythonObject, kind: Int,
    var words: List[Float64]) raises -> MemberPlan:
    """The member plan of this estimator's route: the one its held state was
    made with (a new state on a changed `_y` or setting resolves nothing),
    else resolved ONCE here (the estimator's first predict)."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, route_owner, context)
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
    else:
        plan.family = MEMBER_FAMILY_FORECAST_SEQ
        plan.kind = kind
        plan.route = route_owner.downcast_value_ptr[DeviceRouteOwner]()[].route
        plan.member = member_resolve_family(MEMBER_FAMILY_FORECAST_SEQ, plan.route)
    plan.params = words^
    return plan^


def _theta_predict(model: PythonObject, fields: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """ADAPTER (lane typed-core-L7, wave 4): UNPACK -> the theta member
    (sequence/forecast_seq_member.mojo, family 43 kind 0) -> PACK.

    THE HOLD (bindings/member_held_view_door.mojo): the state is keyed on the
    data address and identity of `_y` (THE OBJECT FORM since audit A7b; the
    state BORROWS `_y`, the fit's own
    private copy, pinned by the owner) and on the eight NEW words read from
    the settings (the old door's `fit_key`); the plan key is the route owner
    (the old key's `route.word`). A HIT predicts on the held state: at the
    stored horizon the member publishes its stored forecast, at another
    horizon it runs the fit's forecast-only tail from its info rows (the old
    door's `_fitted_h` cache and its `_THETA_FIT_SLOT` record, now one
    record). A MISS (first predict after fit, load or clone; a changed
    setting, route or `_y`) is NEW + FIT on `_y` in place (no copy) + keep,
    and the member's first PREDICT runs the whole fit, as the old door's
    full branch did. `info_` is a copy of the fit's info rows per predict
    (the old door copied them per predict), `model_` the names of its column
    4. `_fitted_h` is no longer written by predict (the member keeps the
    stored forecast); fit still sets it None."""
    if args[2] is not None:
        raise Error("NotImplementedError: Theta: prediction intervals (level) are not implemented")
    var h = xseq_int(args[0])
    var nk = xseq_keys()
    var models = py_item(context, nk[].k_xseq_theta_models)
    var route = xseq_route(model, fields, context)
    if not py_contains(fields, nk[].k__y):
        raise Error("AttributeError: Theta: call fit before predict")
    var y_obj = py_item(fields, nk[].k__y)
    var captured = _stored_buffer(y_obj, "Theta observations", 2, context)
    var batch = captured.shape[0]
    var n = captured.shape[1]
    var words = theta_member_words(fields, context)
    # THE OBJECT KEY (audit A7b, wave 5; case (b): the field kept as it is, its object pinned by the owner):
    # `_y`'s data address AND identity. Before, the address alone: an array starting at `_y`'s first byte
    # assigned to `_y` (a slice, a reshape) hit the held state.
    var keys = List[Int](capacity=2)
    member_held_key(keys, y_obj, captured.address)
    var held = member_held_object_view(model, route.owner, context, keys, words)
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject
    if held.published:
        # The hold's own copy of the plan, moved out (audit round 1 R1-NN, as lane L10 did for the RNN door): the
        # second copy per predict (`held.plan.copy()`: about 34 words and a heap list) is gone.
        plan = MemberPlan()
        swap(plan, held.plan)
        state = held.state
        keeper = held.keeper
    else:
        plan = _forecast_plan(model, route.owner, context, _MEMBER_THETA, words.copy())
        var fit = member_new(plan)
        fit.y = MemberMatrix(captured.address, batch, n)
        fit.flags = MEMBER_SERIES_MAJOR
        try:
            _ = member_call(plan.member, MEMBER_OP_FIT, fit)
        except error:
            member_free(plan, fit)
            raise error^
        # R3-NN (safety): the hold's one raise before its owner takes the state is its type refusal; the state is
        # still this call's then and is freed here, as the MLP / RNN / CNN doors' keeps free it (it leaked).
        if not member_held_type_ready():
            member_free(plan, fit)
            raise Error("ImportError: mojolearn: the held member state type is not loaded "
                + "(the runtime classical host image registers it)")
        # The owner frees the state from here; it pins the route's images
        # and `_y` (the object, which makes its identity a safe key), which
        # the state reads in place.
        keeper = member_held_object_keep(model, route.owner, context,
                                         Python.tuple(route.owner, captured.keep, y_obj), plan, fit.state, words^)
        member_held_view_identify(keeper, keys, List[Int]())
        state = fit.state
    var forecast = xseq_zeros(Python.tuple(batch, h), context)
    # The fit's info rows (a copy, as the old door's per-predict copy): written by the member's PREDICT itself
    # into this array (`call.y`), from the same claimed rows the forecast came from (round 3 R3-NN: an EXPORT after
    # the run read them unclaimed while another thread's predict could rewrite them).
    var info = xseq_zeros(Python.tuple(batch, 8), context)
    var call = MemberCall(plan.route, state)
    call.dst = MemberMatrix(Int(py=xseq_addr(forecast)), batch, h)
    call.y = MemberMatrix(Int(py=xseq_addr(info)), batch, 8)
    call.flags = MEMBER_SERIES_MAJOR
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = forecast
        _ = models
        _ = info
        _ = captured
        _ = keeper
        raise released_error^
    _ = forecast  # keep the Python object alive through the native call above
    _ = info
    _ = captured  # `_y` stays readable through the member's run above
    _ = keeper  # the owner keeps the state alive through the call above
    # PACK: the info rows and the selected model of each series.
    _store(fields, nk[].k_info_, info)
    _store(fields, nk[].k_model_, _theta_model_names(models, info, batch))
    return xseq_mean_dict(xseq_first(forecast, xseq_truth(py_item(fields, nk[].k__one))))


def _theta_model_names(models: PythonObject, info: PythonObject, batch: Int) raises -> PythonObject:
    """`list(map(models.__getitem__, info[:, 4].astype(np.int64).tolist()))`
    read natively: each row's float32 code word truncated toward zero (as
    astype), the connected name at that index (Python indexing, its own
    IndexError) stored straight into one new list. No int64 column copy,
    no `tolist` and no `map` over the series."""
    ref cpy = Python().cpython()
    var raw = cpy.lib.get_function[PyObjectPtr]("PyList_New")(batch)
    if not raw:
        raise cpy.unsafe_get_error()
    # Own the NULL-filled list at once: a failure releases every stored slot.
    var names = PythonObject(from_owned=raw)
    var set_item = cpy.lib.get_function[c_int]("PyList_SetItem")
    var codes = forecast_run_theta_codes(Int(py=xseq_addr(info)), batch)
    _ = info  # keep the code words alive through the native read above
    # perf-audit-3 (pattern 8): each connected name is read once, then each
    # series takes a new reference to its cached name. Before, every series
    # made a generic `models[code]` CPython item call. A code outside
    # [0, len(models)) still goes through Python indexing (its own result or
    # IndexError, as before).
    var model_count = len(models)
    var cached = List[PythonObject](capacity=model_count)
    for k in range(model_count):  # driver-loop: over the connected model names (a handful), read once
        cached.append(models[k])
    # PACK: one PyList_SetItem per fitted series (the public result is a list of str).
    for row in range(batch):
        var code = codes[row]
        var name = cached[code].copy() if code >= 0 and code < model_count else models[code]
        # SetItem steals the reference on both success and failure.
        if set_item(names._obj_ptr, row, name.steal_data()) != 0:
            raise cpy.unsafe_get_error()
    return names


# ---------------------------------------------------------------- Croston

def _croston_fit(model: PythonObject, fields: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    _no_exog(args[1], "Croston: exogenous regressors are not supported (nor in the reference)")
    var series = _series(args[0], "Croston", False, context)
    var nk = xseq_keys()
    _store(fields, nk[].k__one, series[0])
    _store(fields, nk[].k__y, series[1])
    var y = series[1]
    forecast_run_croston_check_n(Int(py=series[3]))
    var batch = Int(py=series[2])
    var n = Int(py=series[3])
    var mean = xseq_zeros(Python.tuple(batch), context)
    _store(fields, nk[].k_mean_, mean)
    var key = xseq_route(model, fields, context).glue
    var y_addr = Int(py=series[4])
    var mean_addr = Int(py=xseq_addr(mean))
    var variant = Int(py=_croston_variant(model, context))
    var py = Python()
    try:
        with GILReleased(py):
            forecast_run_croston(key, y_addr, mean_addr, batch, n, variant)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = mean
        _ = key
        raise released_error^
    _ = key
    _ = mean  # keep the Python object alive through the native call above
    _ = y  # keep the Python object alive through the native call above
    return model


def _croston_predict(model: PythonObject, fields: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    if args[2] is not None:
        raise Error("NotImplementedError: Croston: prediction intervals are not implemented")
    var h = xseq_int(args[0])
    forecast_run_croston_check_h(h)
    var nk = xseq_keys()
    if not py_contains(fields, nk[].k_mean_):
        raise Error("AttributeError: Croston: call fit before predict")
    var captured = _stored_buffer(py_item(fields, nk[].k_mean_), "Croston means", 1, context)
    var mean = captured.keep
    var batch = captured.shape[0]
    var forecast = xseq_zeros(Python.tuple(batch, h), context)
    # every row its series' mean (`croston_forecast`)
    if h:
        var key = xseq_route(model, fields, context).glue
        var mean_addr = captured.address
        var forecast_addr = Int(py=xseq_addr(forecast))
        var py = Python()
        try:
            with GILReleased(py):
                forecast_run_croston_forecast(key, mean_addr, forecast_addr, batch, h)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = forecast
            _ = mean
            _ = key
            raise released_error^
        _ = key
        _ = forecast  # keep the Python object alive through the native call above
        _ = mean  # keep the Python object alive through the native call above
    return xseq_mean_dict(xseq_first(forecast, xseq_truth(py_item(fields, nk[].k__one))))


# ---------------------------------------------------------------- ETS

def _ets_fit(model: PythonObject, fields: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    _no_exog(args[1], "ETS: exogenous regressors are not implemented")
    var series = _series(args[0], "ETS", True, context)
    var nk = xseq_keys()
    _store(fields, nk[].k__one, series[0])
    _store(fields, nk[].k__y, series[1])
    var y = series[1]
    forecast_run_ets_check_n(Int(py=series[3]))
    var spec = String(py=py_item(fields, nk[].k_model))
    var n = Int(py=series[3])
    var m = xseq_int(py_item(fields, nk[].k_season_length))
    var s = forecast_run_ets_season(spec, n, m)
    if forecast_run_ets_needs_positive(spec, s):
        # every value > 0: finite (`all_finite_f32`) and a first-wins minimum above zero (`reduce_stat` 0)
        var size = Int(py=series[2]) * Int(py=series[3])
        # The estimator's route says whether this is a CPU route beside a GPU
        # set (one record read on a hit; only a model that needs positive
        # data reads it here): its two scans then run on the host.
        var cpu_table = xseq_route(model, fields, context).cpu_table
        var positive = forecast_finite(cpu_table, series[4], size, context)
        _ = y  # keep the Python object alive through the native call above
        if positive:
            # The data-sized reduce_stat runs with the GIL released, as the
            # released base helper (bindings/base_helpers_released.mojo) did
            # before the door split moved the call into RUN.
            var y_addr = Int(py=series[4])
            var ets_py = Python()
            if cpu_table:
                with GILReleased(ets_py):
                    positive = forecast_positive_host(y_addr, size)
            else:
                var base_ref = base_helpers_key(py_item(context, nk[].k_xseq_base))
                with GILReleased(ets_py):
                    positive = forecast_run_min_above_zero(base_ref, y_addr, size)
            _ = y  # keep the Python object alive through the native call above
        forecast_run_ets_check_positive(positive)
    var damped = xseq_truth(py_item(fields, nk[].k_damped))
    forecast_run_ets_check_tiny(spec, s, n, damped)
    # The free settings, read in the reference's order (a setting the model
    # does not use is not read).
    var alpha_free = py_item(fields, nk[].k_alpha) is None
    var beta_free = forecast_run_letter(spec, 1) != "N" and py_item(fields, nk[].k_beta) is None
    var gamma_free = s != "N" and py_item(fields, nk[].k_gamma) is None
    var phi_free = damped and py_item(fields, nk[].k_phi) is None
    forecast_run_ets_check_counts(spec, s, n, m, damped, alpha_free, beta_free, gamma_free, phi_free)
    _store(fields, nk[].k__season, PythonObject(s))
    return model


def ets_member_words(fields: PythonObject, spec: String, m: Int, context: PythonObject) raises -> List[Float64]:
    """The fourteen NEW words of an ETS member (sequence/forecast_seq_member.mojo,
    kind 1) from the estimator's settings: the words the old door's predict
    handed `forecast_run_ets` (spec letters, damped, fixed-setting mask and
    values, the FAST stop's pair). `m` is the period the caller read (the
    public predict: 1 for a fit that kept season N, as the old door did).
    Shared by the public predict below and the meta-estimators' admission
    (providers/python/member_forecast_seq_boundary_door.mojo)."""
    var nk = xseq_keys()
    var alpha = py_item(fields, nk[].k_alpha)
    var beta = py_item(fields, nk[].k_beta)
    var phi = py_item(fields, nk[].k_phi)
    var gamma = py_item(fields, nk[].k_gamma)
    var mask = forecast_run_ets_mask(_set(alpha), _set(beta), _set(phi), _set(gamma))
    # the old door's order (f2ed0dbf1e `_ets_predict`): the four settings converted, then `damped` read, then the
    # FAST stop's pair; two bad settings at once raise the one the old door raised first (round 2 R2-NN)
    var alpha_word = _float_or_zero(alpha)
    var beta_word = _float_or_zero(beta)
    var phi_word = _float_or_zero(phi)
    var gamma_word = _float_or_zero(gamma)
    var words: List[Float64] = [
        Float64(_MEMBER_ETS), Float64(m), Float64(String("AM").find(forecast_run_letter(spec, 0))),
        Float64(String("NA").find(forecast_run_letter(spec, 1))),
        Float64(String("NAM").find(forecast_run_letter(spec, 2))),
        1.0 if xseq_truth(py_item(fields, nk[].k_damped)) else 0.0, Float64(mask),
        alpha_word, beta_word, phi_word, gamma_word,
        0.0, 0.0, 0.0,
    ]
    var stall = py_get(fields, nk[].k__fast_stall)  # (iterations, relative drop): the FAST stop's quality sweep
    if stall is not None:
        words[11] = 1.0
        words[12] = Float64(xseq_int(stall[0]))
        words[13] = xseq_float(stall[1])
    return words^


def _ets_predict(model: PythonObject, fields: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """ADAPTER (lane typed-core-L7, wave 4b): UNPACK -> the ETS member
    (sequence/forecast_seq_member.mojo, family 43 kind 1) -> PACK, on the
    view hold, as `_theta_predict`.

    THE HOLD: the state is keyed on the data address and identity of `_y` (the fit's
    private copy, BORROWED by the state and pinned by the owner) and on the
    fourteen NEW words read from the settings plus the season letter the
    fit kept (`_season`): the old door's cache key `(ip, fp, route.word)`,
    with the route owner as the plan key. A HIT at the stored horizon
    publishes the stored forecast, info rows and seasonal states (the old
    `_last` cache); at another horizon the member runs the whole ETS fit
    and forecast again, as the old door's miss did. A MISS (first predict
    after fit, load or clone; a changed setting, route, `_y` or `_season`)
    is NEW + FIT with `MEMBER_FIT_CHECKED` (the public fit ran the length,
    positivity, tiny-data and count checks once and kept the letter: no
    second scan) + keep. `info_` and `seasonal_states_` are fresh copies
    per predict, as the old door's. `_last` is no longer written by predict."""
    if args[2] is not None:
        raise Error("NotImplementedError: ETS: prediction intervals are not implemented")
    var nk = xseq_keys()
    if not py_contains(fields, nk[].k__y):
        raise Error("AttributeError: ETS: call fit before predict")
    var y_obj = py_item(fields, nk[].k__y)
    var captured = _stored_buffer(y_obj, "ETS observations", 2, context)
    var batch = captured.shape[0]
    var n = captured.shape[1]
    var s = String(py=py_item(fields, nk[].k__season))
    var letter = String("NAM").find(s)
    var m = xseq_int(py_item(fields, nk[].k_season_length)) if s != "N" else 1
    var h = xseq_int(args[0])
    var spec = String(py=py_item(fields, nk[].k_model))
    var words = ets_member_words(fields, spec, m, context)
    var route = xseq_route(model, fields, context)
    var key = words.copy()
    key.append(Float64(letter))
    # THE OBJECT KEY (audit A7b, wave 5; case (b), as `_theta_predict`): `_y`'s data address AND identity.
    var keys = List[Int](capacity=2)
    member_held_key(keys, y_obj, captured.address)
    var held = member_held_object_view(model, route.owner, context, keys, key)
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject
    if held.published:
        # The hold's own copy of the plan, moved out (audit round 1 R1-NN): no second copy per predict.
        plan = MemberPlan()
        swap(plan, held.plan)
        state = held.state
        keeper = held.keeper
    else:
        plan = _forecast_plan(model, route.owner, context, _MEMBER_ETS, words^)
        var fit = member_new(plan)
        fit.y = MemberMatrix(captured.address, batch, n)
        fit.flags = MEMBER_SERIES_MAJOR | MEMBER_FIT_CHECKED
        fit.classes = letter
        try:
            _ = member_call(plan.member, MEMBER_OP_FIT, fit)
        except error:
            member_free(plan, fit)
            raise error^
        # R3-NN (safety): the hold's one raise before its owner takes the state is its type refusal; the state is
        # still this call's then and is freed here, as the MLP / RNN / CNN doors' keeps free it (it leaked).
        if not member_held_type_ready():
            member_free(plan, fit)
            raise Error("ImportError: mojolearn: the held member state type is not loaded "
                + "(the runtime classical host image registers it)")
        # The owner frees the state from here; it pins the route's images
        # and `_y` (the object, which makes its identity a safe key), which
        # the state reads in place.
        keeper = member_held_object_keep(model, route.owner, context,
                                         Python.tuple(route.owner, captured.keep, y_obj), plan, fit.state, key^)
        member_held_view_identify(keeper, keys, List[Int]())
        state = fit.state
    var forecast = xseq_zeros(Python.tuple(batch, h), context)
    # The fit's info rows and seasonal states (copies, as the old door's per-predict arrays): written by the
    # member's PREDICT itself (`call.y`, `call.weights`) from the same claimed rows the forecast came from (round
    # 3 R3-NN: EXPORTs after the run read them unclaimed while another thread's predict could rewrite them).
    var info = xseq_zeros(Python.tuple(batch, 10), context)
    var states = PythonObject(None)
    var call = MemberCall(plan.route, state)
    call.dst = MemberMatrix(Int(py=xseq_addr(forecast)), batch, h)
    call.y = MemberMatrix(Int(py=xseq_addr(info)), batch, 10)
    if s != "N":
        states = xseq_zeros(Python.tuple(batch, m), context)
        call.weights = MemberMatrix(Int(py=xseq_addr(states)), batch, m)
    call.flags = MEMBER_SERIES_MAJOR
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = states
        _ = forecast
        _ = info
        _ = captured
        _ = keeper
        raise released_error^
    _ = forecast  # keep the Python object alive through the native call above
    _ = info
    _ = states
    _ = captured  # `_y` stays readable through the member's run above
    _ = keeper  # the owner keeps the state alive through the call above
    # PACK: the info rows and seasonal states.
    _store(fields, nk[].k_info_, info)
    var one = xseq_truth(py_item(fields, nk[].k__one))
    if s != "N":
        _store(fields, nk[].k_seasonal_states_, xseq_first(states, one))
    return xseq_mean_dict(xseq_first(forecast, one))


# ---------------------------------------------------------------- GARCH

def _garch_fit(model: PythonObject, fields: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var series = _series(args[0], "GARCH", False, context)
    var one = Bool(py=series[0])
    var nk = xseq_keys()
    _store(fields, nk[].k__one, series[0])
    var y = series[1]
    forecast_run_garch_check_n(Int(py=series[3]))
    # The estimator's route, resolved before the finiteness scan (it was
    # resolved before the fit call below): a CPU route beside a GPU set scans
    # on the host, every other route through the base binding's `all_finite_f32`.
    var route = xseq_route(model, fields, context)
    forecast_run_garch_check_finite(forecast_finite(route.cpu_table, series[4],
                                                    Int(py=series[2]) * Int(py=series[3]), context))
    _ = y  # keep the Python object alive through the native calls above
    var batch = Int(py=series[2])
    var n = Int(py=series[3])
    var h = forecast_run_garch_horizon(xseq_int(args[1]))
    var p = Int(py=py_item(fields, nk[].k_p))
    var o = Int(py=py_item(fields, nk[].k_o))
    var q = Int(py=py_item(fields, nk[].k_q))
    var k = 1 + p + o + q
    var params = xseq_zeros(Python.tuple(batch, 1 + k), context)
    var info = xseq_zeros(Python.tuple(batch, 4), context)
    var sigma = xseq_zeros(Python.tuple(batch, n), context)
    var forecast = xseq_zeros(Python.tuple(batch, h), context)
    var words = forecast_run_garch_words(batch, n, h, p, o, q, Bool(py=py_item(fields, nk[].k_mean) == PythonObject("Constant")))
    var stall = py_get(fields, nk[].k__fast_stall)  # (iterations, relative drop): the FAST stop's quality sweep
    if stall is not None:
        # Python's round() of the drop in parts per 1e9: its exact integer
        # (ties to even), as `forecast_run_round_half_even` (the former b.round call).
        forecast_run_garch_stall(words, xseq_int(stall[0]), xseq_float(stall[1]))
    var y_addr = Int(py=series[4])
    var params_addr = Int(py=xseq_addr(params))
    var info_addr = Int(py=xseq_addr(info))
    var sigma_addr = Int(py=xseq_addr(sigma))
    var forecast_addr = Int(py=xseq_addr(forecast))
    var entry_key = route.glue
    var py = Python()
    try:
        with GILReleased(py):
            forecast_run_garch(entry_key, y_addr, params_addr, info_addr, sigma_addr, forecast_addr, words)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = forecast
        _ = sigma
        _ = params
        _ = info
        raise released_error^
    _ = sigma  # keep the Python object alive through the native call above
    _ = info  # keep the Python object alive through the native call above
    _ = params  # keep the Python object alive through the native call above
    _ = y  # keep the Python object alive through the native call above
    _ = forecast  # keep the Python object alive through the native call above
    _store(fields, nk[].k__y, y)
    _store(fields, nk[].k_params_, xseq_first(params, one))
    _store(fields, nk[].k_loglikelihood_, xseq_first(xseq_column_f32(info, batch, 4, 0, context), one))
    _store(fields, nk[].k_n_iter_, xseq_first(xseq_column_i64(info, batch, 4, 1, context), one))  # Nelder-Mead iterations, both runs
    _store(fields, nk[].k_conditional_volatility_, xseq_first(sigma, one))
    _store(fields, nk[].k__fc, forecast)
    return model


def _croston_variant(model: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = xseq_keys()
    var records = py_item(context, nk[].k_xseq_croston_classes)
    for i in range(len(records)):  # driver-loop: over connected Croston class metadata
        if py_type(model) is records[i][0]:
            return records[i][1]
    raise Error("TypeError: Croston requires an exact connected forecaster class")


def _setting(value: PythonObject, context: PythonObject) raises:
    var cls = py_type(value)
    if value is None or cls is py_type(PythonObject("")) or cls is py_type(PythonObject(True)) or cls is py_type(PythonObject(0)) or cls is py_type(PythonObject(0.0)):
        return
    # The table only where the old test built its key: past the built-in types.
    var nk = xseq_keys()
    if _one_of(cls, py_item(context, nk[].k_scalar_types)):
        return
    raise Error("TypeError: forecast settings require native scalar metadata")


# bw2-sequence (2026-11-20): the forecaster kind is a code (its block of the
# xseq operation codes, bindings/xseq_keys_unpack.mojo); it was a String
# compared per call, and the class-record key was built from it per call.
comptime _KIND_THETA = 0
comptime _KIND_CROSTON = 1
comptime _KIND_ETS = 2
comptime _KIND_GARCH = 3


def _kind_name(kind: Int) -> String:
    """The forecaster's name, for a message or the initialize owner (which
    takes it by name)."""
    if kind == _KIND_THETA:
        return "theta"
    if kind == _KIND_CROSTON:
        return "croston"
    if kind == _KIND_ETS:
        return "ets"
    return "garch"


def _forecast_fields(model: PythonObject, kind: Int, context: PythonObject) raises -> PythonObject:
    var nk = xseq_keys()
    var records: PythonObject
    if kind == _KIND_THETA:
        records = py_item(context, nk[].k_xseq_theta_classes)
    elif kind == _KIND_CROSTON:
        records = py_item(context, nk[].k_xseq_croston_classes)
    elif kind == _KIND_ETS:
        records = py_item(context, nk[].k_xseq_ets_classes)
    else:
        records = py_item(context, nk[].k_xseq_garch_classes)
    var cls = py_type(model)
    var found = False
    for i in range(len(records)):  # driver-loop: over connected forecast classes
        found = found or cls is records[i][0]
    if not found:
        raise Error("TypeError: forecast requires an exact connected model class")
    var fields = _fields(model, cls)
    var names = Python.tuple(nk[].k_numeric_mode, nk[].k__one)
    if kind == _KIND_THETA:
        names = Python.tuple(nk[].k_numeric_mode, nk[].k__one, nk[].k_season_length, nk[].k_decomposition_type,
                             nk[].k_model, nk[].k_initial_smoothed, nk[].k_alpha, nk[].k_theta)
    elif kind == _KIND_ETS:
        names = Python.tuple(nk[].k_numeric_mode, nk[].k__one, nk[].k__season, nk[].k_season_length, nk[].k_model,
                             nk[].k_damped, nk[].k_alpha, nk[].k_beta, nk[].k_phi, nk[].k_gamma)
    elif kind == _KIND_GARCH:
        names = Python.tuple(nk[].k_numeric_mode, nk[].k_p, nk[].k_o, nk[].k_q, nk[].k_mean, nk[].k_dist,
                             nk[].k_power, nk[].k__one)
    var lifecycle = py_item(context, nk[].k_xseq_lifecycle_context)
    for i in range(len(names)):  # driver-loop: over consumed forecast scalar settings
        _setting(py_get(fields, names[i]), lifecycle)
    var stall = py_get(fields, nk[].k__fast_stall)
    if stall is not None:
        if py_type(stall) is not py_type(Python.tuple()) or len(stall) != 2:
            raise Error("TypeError: forecast stopping metadata requires a native pair")
        _setting(stall[0], lifecycle)
        _setting(stall[1], lifecycle)
    return fields


def _forecast_operation(model: PythonObject, kind: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var target = _forecast_fields(model, kind, context)
    # Fit/predict owners stage state in an exact dictionary. Commit only after
    # every replaced original owner has passed release admission.
    var fields = py_call(builtin_types()[].t_dict, target)
    var nk = xseq_keys()
    var lifecycle = py_item(context, nk[].k_xseq_lifecycle_context)
    if kind == _KIND_GARCH:
        _setting(args[0], lifecycle)
        var h = xseq_int(args[0])
        var forecast = py_get(fields, nk[].k__fc)
        if forecast is None:
            raise Error("AttributeError: GARCH: call fit() before forecast()")
        classical_admit_value(forecast, lifecycle)
        if py_type(forecast) is not py_item(context, nk[].k_ndarray):
            raise Error("TypeError: GARCH forecast storage requires its native ndarray")
        var pin = ArrayPin()
        var metadata = array_metadata_once(forecast, array_shape_once(forecast, lifecycle), "forecast", lifecycle, pin)
        if len(metadata.shape) != 2 or not metadata.f32_c():
            raise Error("TypeError: GARCH forecast storage requires a contiguous float32 matrix")
        if h > metadata.shape[1]:
            var y = py_item(fields, nk[].k__y)
            classical_admit_value(y, lifecycle)
            if py_type(y) is not py_item(context, nk[].k_ndarray):
                raise Error("TypeError: GARCH stored observations require a native ndarray")
            _ = _garch_fit(model, fields, Python.tuple(xseq_first(y, xseq_truth(py_item(fields, nk[].k__one))), h), context)
            forecast = py_item(fields, nk[].k__fc)
        var b = builtin_types()
        # Exact ndarray native slicing preserves the original view semantics,
        # including zero/negative horizons and the one-series output rank.
        var result = forecast[Python.tuple(py_call(b[].t_slice, PythonObject(None)), py_call(b[].t_slice, PythonObject(None), h))]
        _ = metadata
        _ = pin^
        var finished = xseq_first(result, xseq_truth(py_item(fields, nk[].k__one)))
        forecast_commit(target, fields, py_item(context, nk[].k_xseq_forecast_ownership))
        return finished
    _setting(args[1], lifecycle)
    _setting(args[5], lifecycle)
    if xseq_truth(args[5]):
        raise Error("NotImplementedError: " + _kind_name(kind) + ": fitted values are not implemented")
    # Preserve the public conveniences' accepted exogenous arguments: Theta
    # forwards X to fit; Croston/ETS historically ignore X and X_future.
    var fit_args = Python.tuple(args[0], args[2] if kind == _KIND_THETA else PythonObject(None))
    var predict_args = Python.tuple(args[1], PythonObject(None), args[4])
    var result = PythonObject(None)
    if kind == _KIND_CROSTON:
        _ = _croston_fit(model, fields, fit_args, context)
        result = _croston_predict(model, fields, predict_args, context)
    elif kind == _KIND_ETS:
        _ = _ets_fit(model, fields, fit_args, context)
        result = _ets_predict(model, fields, predict_args, context)
    else:
        _ = _theta_fit(model, fields, fit_args, context)
        result = _theta_predict(model, fields, predict_args, context)
    forecast_commit(target, fields, py_item(context, nk[].k_xseq_forecast_ownership))
    return result



def _forecast_unknown(model: PythonObject, operation: String, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A name that is not an xseq operation (the shells pass literals only):
    the checks the former name chain made, in its order, before its
    unknown-operation error. The matrix owner raises its own."""
    if operation.startswith("var_") or operation.startswith("stl_"):
        return forecast_matrix(model, operation, args, context)
    var kind = (_KIND_THETA if operation.startswith("theta_") else _KIND_CROSTON if operation.startswith("croston_")
                else _KIND_ETS if operation.startswith("ets_") else _KIND_GARCH)
    _ = _forecast_fields(model, kind, context)
    var nk = xseq_keys()
    if operation.endswith("_predict"):
        classical_require_fitted(model, False, "predict", py_item(context, nk[].k_xseq_lifecycle_context))
    if operation.endswith("predict"):
        _setting(args[0], py_item(context, nk[].k_xseq_lifecycle_context))
    raise Error("RuntimeError: unknown sequence forecaster operation " + operation)


def xseq_forecast(model: PythonObject, operation: Int, name: PythonObject, args: PythonObject,
                  context: PythonObject) raises -> PythonObject:
    """`operation` is the xseq code (bindings/xseq_keys_unpack.mojo); `name`
    is the caller's str, read only by the owners that take a name (the VAR/STL
    matrix owner) and by a name that is not an operation (-1)."""
    var nk = xseq_keys()
    # Admission and release ownership use distinct contexts. Connect this one
    # on entry; another public operation need not have initialized it.
    classical_connect_numpy(py_item(context, nk[].k_xseq_lifecycle_context))
    if operation < XSEQ_OPN_THETA_INITIALIZE:
        if operation >= XSEQ_OPN_VAR_INITIALIZE:
            # providers/python/forecast_matrix_pyapi_door.mojo (another family) takes the name.
            return forecast_matrix(model, String(py=name), args, context)
        return _forecast_unknown(model, String(py=name), args, context)
    # One block of four codes per kind: initialize, forecast, fit, predict.
    var kind = (operation - XSEQ_OPN_THETA_INITIALIZE) // 4
    var step = (operation - XSEQ_OPN_THETA_INITIALIZE) % 4
    if step == 0:
        return forecast_initialize(model, _kind_name(kind), args, context)
    if step == 1:
        return _forecast_operation(model, kind, args, context)
    var target = _forecast_fields(model, kind, context)
    var fields = py_call(builtin_types()[].t_dict, target)
    if step == 3:
        # The fitted check the former `_mode` class-creation guard made:
        # NotFittedError (the xseq error boundary raises the active class)
        # unless a fit completed (`_mojolearn_fitted`) or a public fitted
        # attribute is set (scikit-learn's check_is_fitted rule). It comes
        # before the horizon is read, as that guard ran before the method
        # body: an unfitted predict raises NotFittedError whatever h is. It
        # reads only the model's own fields, never the arguments.
        classical_require_fitted(model, False, "predict", py_item(context, nk[].k_xseq_lifecycle_context))
        _setting(args[0], py_item(context, nk[].k_xseq_lifecycle_context))
    elif operation == XSEQ_OPN_GARCH_FIT:
        _setting(args[1], py_item(context, nk[].k_xseq_lifecycle_context))
    var result = PythonObject(None)
    if operation == XSEQ_OPN_THETA_FIT:
        result = _theta_fit(model, fields, args, context)
    elif operation == XSEQ_OPN_THETA_PREDICT:
        result = _theta_predict(model, fields, args, context)
    elif operation == XSEQ_OPN_CROSTON_FIT:
        result = _croston_fit(model, fields, args, context)
    elif operation == XSEQ_OPN_CROSTON_PREDICT:
        result = _croston_predict(model, fields, args, context)
    elif operation == XSEQ_OPN_ETS_FIT:
        result = _ets_fit(model, fields, args, context)
    elif operation == XSEQ_OPN_ETS_PREDICT:
        result = _ets_predict(model, fields, args, context)
    elif operation == XSEQ_OPN_GARCH_FIT:
        result = _garch_fit(model, fields, args, context)
    else:
        raise Error("RuntimeError: unknown sequence forecaster operation " + String(py=name))
    if step == 2:
        # Fit bookkeeping of the former `_mode` fit wrapper: a completed fit
        # marks the instance fitted (staged, committed with the fitted state).
        _store(fields, nk[].k__mojolearn_fitted, PythonObject(True))
    forecast_commit(target, fields, py_item(context, nk[].k_xseq_forecast_ownership))
    return result
