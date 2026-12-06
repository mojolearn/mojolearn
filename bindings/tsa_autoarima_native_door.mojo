# SPDX-License-Identifier: Apache-2.0
# AutoARIMA fit owns exact state admission, native per-group fit/reuse and
# staged fitted-model replacement. Search and output have separate providers.
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.autoarima_owner_pyapi_unpack import autoarima_model_class, autoarima_commit
from bindings.autoarima_lifecycle_pyapi_door import _fields, _integer, _number, _packed, _buffer
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_fields, py_contains
from bindings.py_typed_call import py_call_typed
from bindings.classical_arrays_door import classical_address, classical_typed
from bindings.tsa_arima_native_door import arima_fit_routed, _adopt, _no_exog
from bindings.tsa_arima_held_door import arima_route_plan
from core.member_abi import MemberPlan
from core.device_route import device_vendor_word
from bindings.tsa_arima_route_unpack import autoarima_route
from bindings.tsa_hw_route_unpack import TsaHwCall
from bindings.tsa_hw_native_door import tsa_array
from bindings.array_metadata_pyapi_door import ArrayMetadata, ArrayPin
from bindings.tsa_keys_unpack import tsa_keys
from bindings.py_balanced import py_item



def _b() raises -> PythonObject:
    return native_loaded_module("builtins")


def _new_arima(order: PythonObject, sorder: PythonObject, k: Int, maxiter: Int, device: PythonObject,
               context: PythonObject) raises -> PythonObject:
    """`ARIMA(order=..., seasonal_order=..., trend="c" if k else "n",
    maxiter=..., device=...)` for a search order: the constructor's fields,
    written natively (a search order is already the normalized integer
    tuple; `device` is its AutoARIMA's admitted value, so the model routes
    as its AutoARIMA does when it is used on its own)."""
    var nk = tsa_keys()
    var b = _b()
    var model = py_call(b.object.__new__, autoarima_model_class(context))
    var fields = _fields(model, py_item(context, nk[].k_arima_class))
    var o = py_call(b.tuple, order)
    var so = py_call(b.tuple, sorder)
    py_setitem(fields, nk[].k_order, o)
    py_setitem(fields, nk[].k_seasonal_order, so)
    py_setitem(fields, nk[].k_trend, "c" if k else "n")
    py_setitem(fields, nk[].k_k_, k)
    py_setitem(fields, nk[].k_method, "ml")
    py_setitem(fields, nk[].k_maxiter, maxiter)
    py_setitem(fields, nk[].k_verbose, False)
    py_setitem(fields, nk[].k_output_type, PythonObject(None))
    py_setitem(fields, nk[].k_n_exog_, 0)
    var complexity = Int(py=o[0]) + Int(py=o[2]) + Int(py=so[0]) + Int(py=so[2]) + k + 1
    py_setitem(fields, nk[].k_complexity_, complexity)
    py_setitem(fields, nk[].k_numeric_mode, PythonObject(None))
    py_setitem(fields, nk[].k_device, device)
    return model


def autoarima_vendor_used(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`vendor_used()` (lane audit-num, 2026-12-05): the vendor word ("cpu", "metal", "cuda", "hip") of the one
    route the AutoARIMA's search, fits and forecasts run on (`autoarima_route`, resolved here when this is its first
    operation), as `ExponentialSmoothing.vendor_used` reads its own (bindings/tsa_hw_native_door.mojo)."""
    var nk = tsa_keys()
    var fields = _fields(model, py_item(context, nk[].k_autoarima_class))
    var call = autoarima_route(model, fields, context, _b())
    var word = device_vendor_word(call.route.vendor)
    _ = call.owner  # the route owner pins the image through the read
    return PythonObject(word)


def autoarima_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = tsa_keys()
    var fields = _fields(model, py_item(context, nk[].k_autoarima_class))
    var models = py_get(fields, nk[].k_models)
    if models is None:
        raise Error("RuntimeError: AutoARIMA: call search() before fit()")
    if py_type(models) is not py_type(Python.list()):
        raise Error("TypeError: AutoARIMA selected models require a native list")
    if len(models) == 0:
        raise Error("RuntimeError: AutoARIMA: call search() before fit()")
    var h = _number(args[0], context)
    if py_type(args[2]) is not py_type(PythonObject("")):
        raise Error("TypeError: AutoARIMA method requires a native string")
    var maxiter = _integer(args[1], context)
    if h != 1e-8 or _integer(args[3], context) != 0 or String(args[2]) != "ml":
        raise Error("NotImplementedError: AutoARIMA.fit: method ml with the default h only")
    var reuse = py_get(fields, nk[].k__reuse)
    var ids_all = py_item(fields, nk[].k__ids)
    if py_type(ids_all) is not py_type(Python.list()) or len(ids_all) != len(models):
        raise Error("TypeError: AutoARIMA model groups require matching native index lists")
    if reuse is not None and (py_type(reuse) is not py_type(Python.list()) or len(reuse) != len(models)):
        raise Error("TypeError: AutoARIMA reuse metadata requires a matching native list")
    var endog_pin = ArrayPin()
    var endog = _packed(py_item(fields, nk[].k__endog), "endog", context, endog_pin)
    if len(endog.shape) != 2:
        raise Error("ValueError: AutoARIMA endog must be a matrix")
    var rows = endog.shape[0]
    var width = endog.shape[1]
    var fitted = Python.list()
    var search_maxiter = py_get(fields, nk[].k__search_maxiter)
    var iterations = -1 if search_maxiter is None else _integer(search_maxiter, context)
    var block_cache = Optional[_SearchBlock]()
    # The AutoARIMA's one route serves every per-group fit and adoption.
    var call = autoarima_route(model, fields, context, _b())
    var device = py_get(fields, nk[].k_device)
    var route_plan = MemberPlan()
    var route_planned = False
    for i in range(len(models)):  # driver-loop: over chosen order groups
        var spec = models[i]
        if py_type(spec) is not py_type(Python.tuple()) or len(spec) != 3:
            raise Error("TypeError: AutoARIMA model specification requires a native tuple")
        var order = spec[0]
        var seasonal = spec[1]
        if py_type(order) is not py_type(Python.tuple()) or len(order) != 3 or py_type(seasonal) is not py_type(Python.tuple()) or len(seasonal) != 4:
            raise Error("TypeError: AutoARIMA selected orders require native tuples")
        var ordinary = Python.list()
        var seasonal_words = Python.list()
        for k in range(3):  # small-loop(selected ordinary order words)
            _ = py_call(ordinary.append, _integer(order[k], context))
        for k in range(4):  # small-loop(selected seasonal order words)
            _ = py_call(seasonal_words.append, _integer(seasonal[k], context))
        var m = _new_arima(ordinary, seasonal_words, _integer(spec[2], context), maxiter, device, context)
        var ids_pin = ArrayPin()
        var ids = _packed(ids_all[i], "group indices", context, ids_pin, True)
        if len(ids.shape) != 1:
            raise Error("ValueError: AutoARIMA group indices must be a vector")
        var y = classical_typed(Python.tuple(ids.count, width), "<f4", context)
        _ = py_call_typed(py_item(context, nk[].k_base_gather_rows_bytes), endog.source.addr, classical_address(y), ids.source.addr,
                          rows, ids.count, width * 4)
        var saved = PythonObject(None) if reuse is None else reuse[i]
        if saved is not None and maxiter == iterations:
            _adopt_reuse(m, y, saved, block_cache, ids.count, width,
                         Int(py=py_item(_fields(m, py_item(context, nk[].k_arima_class)), nk[].k_complexity_)), context,
                         call)
        else:
            if not route_planned:
                # The ARIMA member plan of the one route, resolved once for every group fit (audit A7b).
                route_plan = arima_route_plan(call)
                route_planned = True
            _ = arima_fit_routed(m, Python.tuple(y, PythonObject(None)), context, call, route_plan)
        _ = py_call(fitted.append, m)
        _ = ids
        _ = ids_pin^
        _ = y
    var updates = Python.dict()
    py_setitem(updates, nk[].k__fitted, fitted)
    autoarima_commit(fields, updates, context)
    _ = endog
    _ = endog_pin^  # the door's pin held endog through every gather
    return model


struct _SearchBlock(Movable):
    """One AutoARIMA search fit block, admitted once: the float block, the
    flags, the likelihoods and the retained offsets. Order groups chosen
    from the same search group share one block object, so the fit admits
    it once per block instead of once per selected order group."""
    var owner: PythonObject
    var f: ArrayMetadata
    var flags: ArrayMetadata
    var ll: ArrayMetadata
    # The door-side pins of the three typed views; the block holds them as
    # long as it is cached.
    var f_pin: ArrayPin
    var flags_pin: ArrayPin
    var ll_pin: ArrayPin
    var offsets: List[Int]
    var rows: Int

    def __init__(out self, block: PythonObject, context: PythonObject) raises:
        var tuple_type = py_type(Python.tuple())
        if py_type(block) is not tuple_type or len(block) != 5:
            raise Error("TypeError: AutoARIMA search fit block requires a native tuple")
        # Admission precedes all shape/index reads in the adoption owner. The
        # original arrays remain pinned by the block throughout the adoption.
        var f_pin = ArrayPin()
        var flags_pin = ArrayPin()
        var ll_pin = ArrayPin()
        var f = _packed(block[0], "search float block", context, f_pin)
        var flags = _buffer(block[1], "search flags", context, flags_pin)
        var ll = _packed(block[4], "search likelihoods", context, ll_pin)
        if not flags.c_order or flags.source.itemsize != 4 or flags.source.kind != 1:
            raise Error("TypeError: AutoARIMA search flags require contiguous int32 storage")
        var listed = block[2]
        if py_type(listed) is not py_type(Python.list()) and py_type(listed) is not tuple_type:
            raise Error("TypeError: AutoARIMA search offsets require a native sequence")
        var rows = _integer(block[3], context)
        var offsets = List[Int]()
        for i in range(len(listed)):  # driver-loop: over retained candidate block offsets
            offsets.append(_integer(listed[i], context))
        self.owner = block
        self.f = f^
        self.flags = flags^
        self.ll = ll^
        self.f_pin = f_pin^
        self.flags_pin = flags_pin^
        self.ll_pin = ll_pin^
        self.offsets = offsets^
        self.rows = rows


def _adopt_reuse(model: PythonObject, y: PythonObject, saved: PythonObject, mut cache: Optional[_SearchBlock],
                 count: Int, n_obs: Int, complexity: Int, context: PythonObject, call: TsaHwCall) raises:
    var nk = tsa_keys()
    var tuple_type = py_type(Python.tuple())
    if py_type(saved) is not tuple_type or len(saved) != 3:
        raise Error("TypeError: AutoARIMA search reuse requires a native triple")
    var block = saved[0]
    if not cache or cache.value().owner is not block:
        cache = _SearchBlock(block, context)
    ref sb = cache.value()
    ref f = sb.f
    ref flags = sb.flags
    ref ll = sb.ll
    var n_offsets = len(sb.offsets)
    var trial = _integer(saved[1], context)
    var rows = sb.rows
    if trial < 0 or trial >= n_offsets or rows <= 0 or flags.count < 2 * rows * n_offsets or ll.count < rows * n_offsets:
        raise Error("ValueError: AutoARIMA search reuse dimensions disagree")
    for i in range(n_offsets):  # driver-loop: over retained candidate block offsets
        var offset = sb.offsets[i]
        if offset < 0 or offset >= f.count:
            raise Error("ValueError: AutoARIMA search block offset is out of range")
    if sb.offsets[trial] + rows * (3 * complexity + 1) > f.count:
        raise Error("ValueError: AutoARIMA selected search block is incomplete")
    var local_pin = ArrayPin()
    var local = _packed(saved[2], "search local indices", context, local_pin, True)
    if len(local.shape) != 1 or local.count != count:
        raise Error("ValueError: AutoARIMA search reuse local indices disagree")
    # Capture each caller-owned source once, then gather using only these
    # native addresses/dimensions while the snapshots pin original owners.
    var offset = sb.offsets[trial]
    var params = tsa_array("f", "<f4", Python.tuple(count, complexity), count * complexity, 4, context)
    var x = tsa_array("f", "<f4", Python.tuple(count, complexity), count * complexity, 4, context)
    var x0 = tsa_array("f", "<f4", Python.tuple(count, complexity), count * complexity, 4, context)
    var stats = tsa_array("f", "<f4", Python.tuple(2 * count), 2 * count, 4, context)
    var result_flags = tsa_array("i", "<i4", Python.tuple(2 * count), 2 * count, 4, context)
    var gather = py_item(context, nk[].k_base_gather_rows_bytes)
    _ = py_call_typed(gather, f.source.addr + 4 * offset, classical_address(params), local.source.addr,
                      rows, count, 4 * complexity)
    _ = py_call_typed(gather, f.source.addr + 4 * (offset + rows * complexity), classical_address(x), local.source.addr,
                      rows, count, 4 * complexity)
    _ = py_call_typed(gather, f.source.addr + 4 * (offset + 2 * rows * complexity), classical_address(x0), local.source.addr,
                      rows, count, 4 * complexity)
    var sa = Int(py=classical_address(stats))
    var fa = Int(py=classical_address(result_flags))
    _ = py_call_typed(gather, ll.source.addr + 4 * trial * rows, sa, local.source.addr, rows, count, 4)
    _ = py_call_typed(gather, f.source.addr + 4 * (offset + 3 * rows * complexity), sa + 4 * count,
                      local.source.addr, rows, count, 4)
    _ = py_call_typed(gather, flags.source.addr + 8 * rows * trial, fa, local.source.addr, rows, count, 4)
    _ = py_call_typed(gather, flags.source.addr + 4 * (2 * rows * trial + rows), fa + 4 * count,
                      local.source.addr, rows, count, 4)
    _adopt(model, _fields(model, py_item(context, nk[].k_arima_class)), y, False, 2, count, n_obs, _no_exog(context), 0,
           complexity, params, x, x0, stats, result_flags, PythonObject(None), context, call.route, call.owner)
    _ = local
    _ = local_pin^
    _ = block
