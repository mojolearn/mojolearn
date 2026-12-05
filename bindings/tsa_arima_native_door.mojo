# SPDX-License-Identifier: Apache-2.0
"""`ARIMA.fit` and `ARIMA.predict` (python/mojolearn/_arima_impl.py) as one
native call each, through `tsa_native_call` (bindings/tsa_public_native.mojo):

    fit      `_series_major` (y admitted 1-D or 2-D, C-ordered float32
             (batch_size, n_obs)), `_exog_array`'s shapes and refusals, the
             information-criterion penalties (the pinned `log` entry), one
             `arima_fit` on the model's tier, then `_adopt_fit`'s state
    predict  `_check_fitted`, the width refusal, `_future_exog`'s three
             checks in cuML's order and words, then the ARIMA MEMBER
             (tsa/forecast_member.mojo) on the view hold: one PREDICT
             (span or forecast) on the held state (lane typed-core-L7,
             wave 4b; it replaced the `tsa_arima_resident_v1` record and
             the per-call admission of the fitted arrays)

UNPACK and PACK only: every kernel call goes through RUN
(core/arima_run.mojo) on the estimator's route
(bindings/tsa_arima_route_unpack.mojo: the device is read once into the
route owner; no call here reads or compares it), with the GIL released. The
argument layout is preserved. Compilation does not establish runtime
behavior or within-release bitwise identity. AutoARIMA's doors pass their
own route (`arima_fit_routed`), so a per-group model resolves none.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from arima.tsa_arima_run import _penalties
from bindings.native_loaded_module_door import native_loaded_module
from bindings.mode_metadata_native_door import _fields
from providers.python.arima_lifecycle_pyapi_door import arima_order
from providers.python.autoarima_lifecycle_pyapi_door import _buffer, _packed, _integer, _integer_object
from providers.python.arima_buffer_pyapi_door import ArimaBuffer, arima_buffer
from providers.python.forecast_owner_pyapi_unpack import forecast_commit
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_fields, py_contains
from bindings.classical_arrays_door import classical_input, classical_address, classical_cast_kind
from bindings.tsa_hw_native_door import tsa_array
from core.xseq_marshal import xseq_widen_f32_f64
from core.admitted_input_nd import admitted_cast_nd_f32
from bindings.admitted_sequence_door import admitted_array_f32
from bindings.tsa_arima_route_unpack import arima_route
from bindings.tsa_hw_route_unpack import TsaHwCall
from core.arima_run import (
    arima_ic_run, arima_route_fits, arima_route_has_ic, arima_route_resident,
)
from core.device_route import DeviceRoute, DEVICE_INSTALL
from bindings.member_held_view_door import (
    member_held_view, member_held_view_keep, member_held_route_plan, MEMBER_HELD_UNKEYED,
)
from bindings.member_held_owner_unpack import MemberHeldOwner, member_held_type_ready
from bindings.member_view_array_pack import member_view_native_array
from bindings.p3nc_fitted_freeze_unpack import fitted_is_freezable_any, fitted_freeze_any
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_IMPORT, MEMBER_OP_PREDICT, MEMBER_SERIES_MAJOR, MEMBER_PREDICT_SPAN, MEMBER_IMPORT_DONE,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_F64, MEMBER_OP_FIT, MEMBER_OP_EXPORT,
)
from core.member_families import MEMBER_FAMILY_FORECAST
from bindings.tsa_keys_unpack import tsa_keys
from bindings.py_balanced import py_item

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _A = "mojolearn ARIMA: "


def _b() raises -> PythonObject:
    # The import-time builtins connection: no __import__ hook can run.
    return native_loaded_module("builtins")


def _repr(value: PythonObject) raises -> String:
    return String(py=py_call(_b().repr, value))


def _shape_tuple(value: PythonObject) raises -> PythonObject:
    return py_call(_b().tuple, value.shape)


def _copy_series(source: ArimaBuffer, shape: PythonObject, context: PythonObject) raises -> PythonObject:
    var result = admitted_array_f32(shape, source.count, context)
    _ = admitted_cast_nd_f32(source.address, source.shape, source.strides, source.itemsize, source.kind,
                 _F32P(unsafe_from_address=Int(py=classical_address(result))))
    _ = source
    return result


def _series_major(source: PythonObject, context: PythonObject) raises -> PythonObject:
    var captured = arima_buffer(source, "y", context)
    var rank = len(captured.shape)
    if (rank != 1 and rank != 2) or captured.count == 0:
        raise Error("ValueError: " + _A + "y must be nonempty 1-D or 2-D (batch_size, n_obs)")
    var rows = 1 if rank == 1 else captured.shape[0]
    var cols = captured.shape[0] if rank == 1 else captured.shape[1]
    var result = _copy_series(captured, Python.tuple(rows, cols), context)
    # pandas storage is converted natively, so the caller's input was copied.
    return Python.tuple(result, rows, cols, captured.converted or not captured.f32_c(), rank)


def _no_exog(context: PythonObject) raises -> PythonObject:
    return tsa_array("f", "<f4", Python.tuple(1), 1, 4, context)


def _exog_array(source: PythonObject, batch: Int, n_rows: Int, y_ndim: Int, name: String,
                context: PythonObject) raises -> PythonObject:
    """`_exog_array`: (C-ordered float32 (batch_size, n_rows, n_exog), n_exog)."""
    var captured = arima_buffer(source, name, context)
    var rank = len(captured.shape)
    var shown = String("(")
    for axis in range(rank):  # driver-loop: captured shape words for a refusal message
        shown += String(captured.shape[axis]) + ","
    shown += ")"
    var d0 = captured.shape[0] if rank >= 1 else 0
    var d1 = captured.shape[1] if rank >= 2 else 0
    var d2 = captured.shape[2] if rank >= 3 else 0
    var want = PythonObject(None)
    var got = PythonObject(None)
    var s0: Int
    var s1: Int
    var s2: Int
    if rank == 3:
        want = Python.tuple(batch, n_rows)
        got = Python.tuple(d0, d1)
        s0 = d0
        s1 = d1
        s2 = d2
    elif rank == 2 and y_ndim == 1:
        want = Python.tuple(n_rows)
        got = Python.tuple(d0)
        s0 = 1
        s1 = d0
        s2 = d1
    elif rank == 2:
        want = Python.tuple(batch, n_rows)
        got = Python.tuple(d0, d1)
        s0 = d0
        s1 = d1
        s2 = 1
    elif rank == 1 and y_ndim == 1:
        want = Python.tuple(n_rows)
        got = Python.tuple(d0)
        s0 = 1
        s1 = d0
        s2 = 1
    else:
        raise Error("ValueError: " + _A + name + " must be (batch_size, n_rows, n_exog); a 1-D y also takes (n_rows,) "
                    + "or (n_rows, n_exog) and a 2-D y takes (batch_size, n_rows) for one regressor. Got "
                    + String(rank) + "-D shape " + shown + " beside a " + String(y_ndim) + "-D y")
    if not Bool(py=got == want):
        raise Error("ValueError: " + _A + "dimensions mismatch, " + name + " has shape " + shown + " and must lead with "
                    + _repr(want) + " (batch_size=" + String(batch) + ", rows=" + String(n_rows) + ")")
    if s2 < 1:
        raise Error("ValueError: " + _A + name + " has no regressor columns, shape " + shown)
    return Python.tuple(_copy_series(captured, Python.tuple(s0, s1, s2), context), s2)


def _order(fields: PythonObject, context: PythonObject) raises -> List[Int]:
    """[p, d, q, P, D, Q, s]."""
    var nk = tsa_keys()
    var o = arima_order(py_item(fields, nk[].k_order), 3, "order", context)
    var so = arima_order(py_item(fields, nk[].k_seasonal_order), 4, "seasonal_order", context)
    return [Int(py=o[0]), Int(py=o[1]), Int(py=o[2]), Int(py=so[0]), Int(py=so[1]), Int(py=so[2]), Int(py=so[3])]


def _copy_block(source: PythonObject, offset: Int, count: Int, code: String, typestr: String, width: Int,
                shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """A copy of `count` items (of `width` bytes) of `source` from item
    `offset`, as an Array of `shape` (the Python body's slice or reshape)."""
    var out = _copy_words(Int(py=classical_address(source)), offset, count, code, typestr, width, shape, context)
    _ = source  # read through its address above
    return out


def arima_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`ARIMA.fit` on the model's own route."""
    return _arima_fit(model, args, context, False, DeviceRoute(DEVICE_INSTALL), PythonObject(None))


def arima_fit_routed(model: PythonObject, args: PythonObject, context: PythonObject, call: TsaHwCall) raises -> PythonObject:
    """`ARIMA.fit` of an AutoARIMA per-group model on its AutoARIMA's route
    (the caller keeps `call` named through this)."""
    return _arima_fit(model, args, context, True, call.route, call.owner)


def _arima_fit(model: PythonObject, args: PythonObject, context: PythonObject, routed: Bool,
               given_route: DeviceRoute, given_owner: PythonObject) raises -> PythonObject:
    """`ARIMA.fit` on THE MEMBER (lane typed-core-L7, wave 5): UNPACK (the door's, in its order: the series,
    the order, the regressors, k, method, maxiter, the route and its fit refusal, the method code) -> NEW + FIT
    of the ARIMA member with MEMBER_SERIES_MAJOR (tsa/forecast_member.mojo `_fit_major`: the door's
    `arima_fit_run`, moved; `_y` and `_exog` borrowed, no copy), the GIL released as the door released it ->
    PACK (`_adopt_state`: params_, x_, x0_ are views of the state's blocks, pinned by its owner; the rest the
    door's copies). Deleted: the door's fit RUN and its six output arrays (the state's
    blocks replace them; recoverable at bc608bea74). `_adopt` stays for AutoARIMA's search-block reuse
    (bindings/tsa_autoarima_native_door.mojo `_adopt_reuse`: arrays gathered from a search block).

    Per site: loop = one public fit (AutoARIMA: one per candidate model of its search); old = 6 array
    allocations, the fit, 7 copies, the commit; new = the same UNPACK, `member_new` (one store lock), the fit
    into 6 state lists (the same allocations), 6 EXPORT calls, one owner object (no record), 3 view Arrays (no
    copy), the same 5 copies and the commit."""
    var nk = tsa_keys()
    var fields = _fields(model)
    var series = _series_major(args[0], context)
    var arr = series[0]
    var batch = Int(py=series[1])
    var n_obs = Int(py=series[2])
    var y_ndim = Int(py=series[4])
    var order = _order(fields, context)
    var ex = PythonObject(None)
    var n_exog = 0
    if args[1] is not None:
        var e = _exog_array(args[1], batch, n_obs, y_ndim, "exog", context)
        ex = e[0]
        n_exog = Int(py=e[1])
    var k = _integer(py_item(fields, nk[].k_k_), context)
    if k < 0 or k > 1:
        raise Error("ValueError: ARIMA k must be 0 or 1")
    var method = py_item(fields, nk[].k_method)
    if py_type(method) is not _b().str:
        raise Error("TypeError: ARIMA method requires an exact string")
    var maxiter = _integer(py_item(fields, nk[].k_maxiter), context)
    var big_n = order[0] + order[2] + order[3] + order[5] + k + n_exog + 1
    var call = TsaHwCall(given_route, given_owner)
    if not routed:
        call = arima_route(model, fields, context, _b())
    if not arima_route_fits(call.route):
        raise Error("AttributeError: the ARIMA binding has no arima_fit")
    var method_code = Int(py=py_item(context, nk[].k_arima_methods)[method])
    var plan = _arima_plan(model, call, context, order, k)
    plan.params[9] = Float64(method_code)
    plan.params[10] = Float64(maxiter)
    var fit = member_new(plan)
    try:
        fit.flags = MEMBER_SERIES_MAJOR
        fit.y = MemberMatrix(Int(py=classical_address(arr)), batch, n_obs)
        if n_exog > 0:
            fit.x = MemberMatrix(Int(py=classical_address(ex)), batch * n_obs, n_exog)
        var py = Python()
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, fit)
    except error:
        member_free(plan, fit)
        raise error^
    _ = call.owner  # the route owner pins the image through the call
    _adopt_state(model, fields, arr, Bool(py=series[3]), y_ndim, batch, n_obs, ex, n_exog, big_n, plan, fit.state,
                 call, context)
    return model


def _copy_words(address: Int, offset: Int, count: Int, code: String, typestr: String, width: Int,
                shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """A copy of `count` items (of `width` bytes) at `address` from item `offset`, as an Array of `shape`: the
    one body of `_copy_block` (an Array's words) and of the fit PACK's copies from the state's blocks."""
    var out = tsa_array(code, typestr, shape, count, width, context)
    if count > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(out))),
               src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address + width * offset),
               count=count * width)
        _ = out  # keep the Python object alive through the native call above
    return out


def _adopt_state(model: PythonObject, fields: PythonObject, arr: PythonObject, copied: Bool, y_ndim: Int,
                 batch: Int, n_obs: Int, ex: PythonObject, n_exog: Int, big_n: Int, plan: MemberPlan, state: Int,
                 call: TsaHwCall, context: PythonObject) raises:
    """`ARIMA._adopt_fit` (PACK) from the fitted member `state`: its owner first (UNKEYED, in no record: the
    first predict misses and imports its own state, freezing what the door's first predict froze, as the old
    resident record's mint did; the owner pins the route image, `_y` and `_exog`, which the state borrows,
    and frees the state when the last view dies), then params_, x_,
    x0_ as writable views of its blocks (pinned by it: the door's fresh writable arrays, no copy), then the
    door's copies (n_iter_, retcode_, llf_ widened, fx_, aic_, bic_) from the state's blocks, committed as
    the door committed them."""
    var nk = tsa_keys()
    var pins = Python.tuple(call.owner, arr, ex) if n_exog > 0 else Python.tuple(call.owner, arr)
    # The owner of the fitted state, UNKEYED (its key list is the hold's MEMBER_HELD_UNKEYED: no predict hits
    # it) and kept in no record: it lives as long as a published view pins it. An AutoARIMA search fits one
    # model per candidate and reads its llf_ (providers/python/autoarima_search_pyapi_door.mojo): a record
    # write per candidate would add a weak side record the door never made.
    if not member_held_type_ready():
        var free = MemberCall(plan.route, state)
        member_free(plan, free)
        raise Error("ImportError: mojolearn: the held member state type is not loaded "
            + "(the runtime classical host image registers it)")
    var unkeyed: List[Int] = [MEMBER_HELD_UNKEYED]
    var owner = PythonObject(alloc=MemberHeldOwner(plan.copy(), state, call.owner, context, pins, unkeyed^,
                                                   List[Float64]()))
    var out = MemberCall(plan.route, state)
    out.block = MEMBER_BLOCK_FAMILY + 2
    _ = member_call(plan.member, MEMBER_OP_EXPORT, out)
    var params = member_view_native_array(owner, out.dst.data, batch, big_n, "<f4", context)
    out.block = MEMBER_BLOCK_FAMILY + 3
    _ = member_call(plan.member, MEMBER_OP_EXPORT, out)
    var x = member_view_native_array(owner, out.dst.data, batch, big_n, "<f4", context)
    out.block = MEMBER_BLOCK_FAMILY + 4
    _ = member_call(plan.member, MEMBER_OP_EXPORT, out)
    var x0 = member_view_native_array(owner, out.dst.data, batch, big_n, "<f4", context)
    out.block = MEMBER_BLOCK_FAMILY + 5
    _ = member_call(plan.member, MEMBER_OP_EXPORT, out)
    var stats_at = out.dst.data
    out.block = MEMBER_BLOCK_FAMILY + 6
    _ = member_call(plan.member, MEMBER_OP_EXPORT, out)
    var flags_at = out.dst.data
    out.block = MEMBER_BLOCK_FAMILY + 7
    _ = member_call(plan.member, MEMBER_OP_EXPORT, out)
    var ics_at = out.dst.data
    var updates = Python.dict()
    py_setitem(updates, nk[].k_input_copied_, copied)
    py_setitem(updates, nk[].k_batch_size_, batch)
    py_setitem(updates, nk[].k_n_obs_, n_obs)
    py_setitem(updates, nk[].k__y, arr)
    py_setitem(updates, nk[].k__y_ndim, y_ndim)
    py_setitem(updates, nk[].k_n_exog_, n_exog)
    py_setitem(updates, nk[].k_complexity_, big_n)
    py_setitem(updates, nk[].k__exog, ex if n_exog else PythonObject(None))
    py_setitem(updates, nk[].k_params_, params)
    py_setitem(updates, nk[].k_x_, x)
    py_setitem(updates, nk[].k_x0_, x0)
    py_setitem(updates, nk[].k_n_iter_, _copy_words(flags_at, 0, batch, "i", "<i4", 4, Python.tuple(batch), context))
    py_setitem(updates, nk[].k_retcode_, _copy_words(flags_at, batch, batch, "i", "<i4", 4, Python.tuple(batch), context))
    # llf_ = stats[:batch].astype("<f8"): each float32 widened exactly
    var llf = tsa_array("d", "<f8", Python.tuple(batch), batch, 8, context)
    xseq_widen_f32_f64(_F32P(unsafe_from_address=stats_at),
                       MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(llf))), batch)
    _ = llf  # keep the Python object alive through the native call above
    py_setitem(updates, nk[].k_llf_, llf)
    py_setitem(updates, nk[].k_fx_, _copy_words(stats_at, batch, batch, "f", "<f4", 4, Python.tuple(batch), context))
    py_setitem(updates, nk[].k_aic_, _copy_words(ics_at, 0, batch, "d", "<f8", 8, Python.tuple(batch), context))
    py_setitem(updates, nk[].k_bic_, _copy_words(ics_at, batch, batch, "d", "<f8", 8, Python.tuple(batch), context))
    forecast_commit(fields, updates, py_item(context, nk[].k_tsa_owner_context))
    _ = owner  # the owner (the state, every block read above) outlives the copies


def _adopt(model: PythonObject, fields: PythonObject, arr: PythonObject, copied: Bool, y_ndim: Int, batch: Int,
           n_obs: Int, ex: PythonObject, n_exog: Int, big_n: Int, params: PythonObject, x: PythonObject,
           x0: PythonObject, stats: PythonObject, flags: PythonObject, ics_in: PythonObject,
           context: PythonObject, route: DeviceRoute, route_owner: PythonObject) raises:
    """`ARIMA._adopt_fit`: the fitted state from the fit's output buffers;
    without the fit's criteria (`ics_in` None: an AutoARIMA search block)
    the plain fit's device kernel over the adopted log-likelihood row, on
    `route` (`route_owner` pins its image through that call)."""
    var nk = tsa_keys()
    var ics = ics_in
    if ics is None:
        ics = tsa_array("d", "<f8", Python.tuple(2 * batch), 2 * batch, 8, context)
        var pens = _penalties(_order(fields, context), big_n, n_obs)
        if not arima_route_has_ic(route):
            raise Error("AttributeError: the ARIMA binding has no arima_ic_from_loglike")
        var stats_address = Int(py=classical_address(stats))
        var ics_address = Int(py=classical_address(ics))
        var written = 0
        var py = Python()
        try:
            with GILReleased(py):
                written = arima_ic_run(route, stats_address, ics_address, batch, pens[0], pens[1])
        finally:
            _ = ics  # keep the Python object alive through the native call above
            _ = stats  # keep the Python object alive through the native call above
            _ = route_owner  # the route owner pins the image through the call
        if written != batch:
            raise Error("RuntimeError: " + _A + "the criterion kernel wrote " + String(written)
                        + " series, batch_size is " + String(batch))
    var updates = Python.dict()
    py_setitem(updates, nk[].k_input_copied_, copied)
    py_setitem(updates, nk[].k_batch_size_, batch)
    py_setitem(updates, nk[].k_n_obs_, n_obs)
    py_setitem(updates, nk[].k__y, arr)
    py_setitem(updates, nk[].k__y_ndim, y_ndim)
    py_setitem(updates, nk[].k_n_exog_, n_exog)
    py_setitem(updates, nk[].k_complexity_, big_n)
    py_setitem(updates, nk[].k__exog, ex if n_exog else PythonObject(None))
    py_setitem(updates, nk[].k_params_, params)
    py_setitem(updates, nk[].k_x_, x)
    py_setitem(updates, nk[].k_x0_, x0)
    py_setitem(updates, nk[].k_n_iter_, _copy_block(flags, 0, batch, "i", "<i4", 4, Python.tuple(batch), context))
    py_setitem(updates, nk[].k_retcode_, _copy_block(flags, batch, batch, "i", "<i4", 4, Python.tuple(batch), context))
    # llf_ = stats[:batch].astype("<f8"): each float32 widened exactly
    var llf = tsa_array("d", "<f8", Python.tuple(batch), batch, 8, context)
    xseq_widen_f32_f64(_F32P(unsafe_from_address=Int(py=classical_address(stats))),
                       MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(llf))), batch)
    _ = llf  # keep the Python object alive through the native call above
    py_setitem(updates, nk[].k_llf_, llf)
    py_setitem(updates, nk[].k_fx_, _copy_block(stats, batch, batch, "f", "<f4", 4, Python.tuple(batch), context))
    py_setitem(updates, nk[].k_aic_, _copy_block(ics, 0, batch, "d", "<f8", 8, Python.tuple(batch), context))
    py_setitem(updates, nk[].k_bic_, _copy_block(ics, batch, batch, "d", "<f8", 8, Python.tuple(batch), context))
    forecast_commit(fields, updates, py_item(context, nk[].k_tsa_owner_context))


def arima_predict(model: PythonObject, args: PythonObject, context: PythonObject, forecast: Bool = False) raises -> PythonObject:
    # UNPACK of the public arguments; the query is `arima_predict_fields`.
    var nk = tsa_keys()
    var fields = _fields(model)
    if not py_contains(fields, nk[].k_params_):
        raise Error("ValueError: " + _A + "call fit() before " + ("forecast" if forecast else "predict"))
    var n_obs = _integer(py_item(fields, nk[].k_n_obs_), context)
    var start = n_obs if forecast else _integer(args[0], context)
    var end = Int(py=PythonObject(n_obs) + _integer_object(args[0], context)) if forecast else n_obs if args[1] is None else _integer(args[1], context)
    var exog = args[1] if forecast else args[2]
    return arima_predict_fields(model, fields, n_obs, start, end, exog, context, forecast)


def arima_predict_span(model: PythonObject, start: Int, end: Int, context: PythonObject) raises -> PythonObject:
    """`predict(start, end)` without future regressors on typed span words:
    the parallel forecast worker's request (lane pools-frame, 2026-11-21: it
    built an argument tuple of Python integers per request for
    `arima_predict` to read back). The same field admission, fitted refusal
    and query as `arima_predict`."""
    var nk = tsa_keys()
    var fields = _fields(model)
    if not py_contains(fields, nk[].k_params_):
        raise Error("ValueError: " + _A + "call fit() before predict")
    var n_obs = _integer(py_item(fields, nk[].k_n_obs_), context)
    return arima_predict_fields(model, fields, n_obs, start, end, PythonObject(None), context, False)


def arima_predict_fields(model: PythonObject, fields: PythonObject, n_obs: Int, start: Int, end: Int,
                         exog: PythonObject, context: PythonObject, forecast: Bool) raises -> PythonObject:
    """The predict / forecast query on admitted fields and typed span words
    (`fields` is the model's admitted instance storage, `n_obs` its fitted
    length word; both read once by the caller)."""
    var nk = tsa_keys()
    # The route is resolved where the former entry selection ran: after the
    # argument and fitted-state refusals, once per call.
    var order = _order(fields, context)
    var width = Int(py=PythonObject(end) - start)
    if width <= 0:
        raise Error("ValueError: " + _A + ("steps must be >= 1" if forecast else "need start < end; end is excluded"))
    var n_exog = _integer(py_get(fields, nk[].k_n_exog_, PythonObject(0)), context)
    if n_exog > 0 and end > n_obs and exog is None:
        raise Error("ValueError: " + _A + "the model was fit with a regression component, so future values must be provided via `exog`")
    if n_exog == 0 and exog is not None:
        raise Error("ValueError: " + _A + "a value was given for `exog` but the model was fit without any regression component")
    if end <= n_obs and exog is not None:
        raise Error("ValueError: " + _A + "a value was given for `exog` but only in-sample predictions were requested")
    var batch = _integer(py_item(fields, nk[].k_batch_size_), context)
    var k = _integer(py_item(fields, nk[].k_k_), context)
    if batch <= 0 or n_obs <= 0 or n_exog < 0 or k < 0 or k > 1:
        raise Error("ValueError: ARIMA fitted dimension metadata is invalid")
    var complexity = Int(py=PythonObject(order[0]) + order[2] + order[3] + order[5] + k + n_exog + 1)
    # THE HOLD (lane typed-core-L7, wave 4b; bindings/member_held_view_door.mojo):
    # the ARIMA member's state (tsa/forecast_member.mojo, family 37 kind 0)
    # BORROWS `_y`, `params_` and `_exog` and is keyed on their IDENTITIES
    # (the old resident record's `is` checks: the owner pins the three
    # objects, so their addresses cannot be recycled) and on the plan words
    # the old record compared (batch, observations, n_exog, k, the seven
    # order words); the plan key is the route owner. A HIT predicts on the
    # held state. A MISS (first predict after a fit, load or clone; a
    # replaced array or changed word) admits the three arrays as the old
    # per-call path did, freezes them where the old record froze them (a
    # resident route, freezable arrays), and imports them BORROWED (no copy).
    var call = arima_route(model, fields, context, _b())
    var y_obj = py_get(fields, nk[].k__y)
    var params_obj = py_get(fields, nk[].k_params_)
    var ex_obj = py_get(fields, nk[].k__exog, PythonObject(None))
    var views: List[Int] = [Int(y_obj._obj_ptr), Int(params_obj._obj_ptr), Int(ex_obj._obj_ptr)]
    var key: List[Float64] = [
        Float64(batch), Float64(n_obs), Float64(n_exog), Float64(k), Float64(order[0]), Float64(order[1]),
        Float64(order[2]), Float64(order[3]), Float64(order[4]), Float64(order[5]), Float64(order[6]),
    ]
    var held = member_held_view(model, call.owner, context, views, key)
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject
    if held.published:
        plan = held.plan.copy()
        state = held.state
        keeper = held.keeper
    else:
        var y = arima_buffer(py_item(fields, nk[].k__y), "y", context, True)
        var params = arima_buffer(py_item(fields, nk[].k_params_), "params", context, True)
        if y.count != Int(py=PythonObject(batch) * n_obs) or params.count != Int(py=PythonObject(batch) * complexity):
            raise Error("ValueError: ARIMA fitted buffer dimensions disagree with model metadata")
        var ex_owner = y.copy()
        if n_exog > 0:
            ex_owner = arima_buffer(py_item(fields, nk[].k__exog), "exog", context, True)
            if ex_owner.count != Int(py=PythonObject(batch) * n_obs * n_exog):
                raise Error("ValueError: ARIMA fitted exog dimensions disagree")
        # The old resident record's rule (bindings/tsa_arima_resident_pack.mojo
        # `arima_resident_mint`): on a resident route, freezable arrays are
        # frozen read-only and uploaded once; otherwise every predict reads
        # them in place.
        var frozen = False
        if arima_route_resident(call.route):
            if fitted_is_freezable_any(y_obj) and fitted_is_freezable_any(params_obj) and (
                    n_exog == 0 or fitted_is_freezable_any(ex_obj)):
                _ = fitted_freeze_any(y_obj)
                _ = fitted_freeze_any(params_obj)
                if n_exog > 0:
                    _ = fitted_freeze_any(ex_obj)
                frozen = True
        plan = _arima_plan(model, call, context, order, k)
        var st = member_new(plan)
        var scalars: List[Float64] = [0.0, Float64(batch), Float64(n_obs), Float64(n_exog), Float64(complexity)]
        try:
            st.flags = MEMBER_SERIES_MAJOR
            st.block = MEMBER_BLOCK_FAMILY
            st.x = MemberMatrix(y.address, batch, n_obs)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, st)
            if n_exog > 0:
                st.block = MEMBER_BLOCK_FAMILY + 1
                st.x = MemberMatrix(ex_owner.address, batch * n_obs, n_exog)
                _ = member_call(plan.member, MEMBER_OP_IMPORT, st)
            st.block = MEMBER_BLOCK_FAMILY + 2
            st.x = MemberMatrix(params.address, batch, complexity)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, st)
            st.block = MEMBER_BLOCK_SCALARS
            st.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
            st.flags = MEMBER_SERIES_MAJOR | MEMBER_IMPORT_DONE
            st.classes = 1 if frozen else 0
            _ = member_call(plan.member, MEMBER_OP_IMPORT, st)
        except error:
            member_free(plan, st)
            raise error^
        _ = len(scalars)
        # The owner frees the state from here; it pins the route's image and
        # the three borrowed arrays (and their admitted owners).
        keeper = member_held_view_keep(model, call.owner, context,
            Python.tuple(call.owner, y_obj, params_obj, ex_obj, y.keep, y.owner, params.keep, params.owner,
                         ex_owner.keep, ex_owner.owner), plan, st.state, views^, key^)
        state = st.state
    var future = PythonObject(None)
    var fb_keep = PythonObject(None)
    var x = MemberMatrix()
    if n_exog > 0 and end > n_obs:
        var e = _exog_array(exog, batch, end - n_obs, _integer(py_get(fields, nk[].k__y_ndim, PythonObject(2)), context), "exog", context)
        if Int(py=e[1]) != n_exog:
            raise Error("ValueError: " + _A + "dimensions mismatch, `exog` has " + String(Int(py=e[1]))
                        + " regressor column(s) and the model was fit with " + String(n_exog))
        future = e[0]
        var fb = arima_buffer(future, "prepared future exog", context, True)
        x = MemberMatrix(fb.address, batch * (end - n_obs), n_exog)
        fb_keep = Python.tuple(fb.keep, fb.owner)
    var result = tsa_array("f", "<f4", Python.tuple(batch, width), Int(py=PythonObject(batch) * width), 4, context)
    var mc = MemberCall(plan.route, state)
    mc.dst = MemberMatrix(Int(py=classical_address(result)), batch, width)
    mc.x = x^
    mc.flags = MEMBER_SERIES_MAJOR if forecast else MEMBER_SERIES_MAJOR | MEMBER_PREDICT_SPAN
    mc.classes = start
    var py = Python()
    with GILReleased(py):
        _ = member_call(plan.member, MEMBER_OP_PREDICT, mc)
    _ = result  # keep the Python object alive through the native call above
    _ = future
    _ = fb_keep
    _ = keeper  # the owner (the state, its borrowed arrays and the route image) outlives the query
    return result


def _arima_plan(model: PythonObject, call: TsaHwCall, context: PythonObject, order: List[Int], k: Int) raises -> MemberPlan:
    """The member plan of this estimator's route: the held one (a new state
    on a replaced array resolves nothing), else resolved ONCE here. The NEW
    words carry the order and k the predict reads; method and maxiter are
    fit-only words, 0 for an imported state."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, call.owner, context)
    if prior.published:
        plan = prior.plan.copy()
    else:
        plan.family = MEMBER_FAMILY_FORECAST
        plan.kind = 0
        plan.route = call.route
        plan.member = member_resolve_family(MEMBER_FAMILY_FORECAST, plan.route)
    plan.params = [
        0.0, Float64(order[0]), Float64(order[1]), Float64(order[2]), Float64(order[3]), Float64(order[4]),
        Float64(order[5]), Float64(order[6]), Float64(k), 0.0, 0.0,
    ]
    return plan^


def arima_forecast(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    return arima_predict(model, args, context, True)
