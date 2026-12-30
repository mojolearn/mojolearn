# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device-resident fitted components of a Holt-Winters model (lane
ne1-a-decomp-tsa, plan NATIVE_ENTRY_POINTS_AFTER_0866 section A, row N030).

`ExponentialSmoothing.predict` and `forecast` used to upload the packed
fitted components (level, trend, season; `3 * components_len` float32) on
every call, and a predict that spans the sample end and the forecast made two
binding calls with two uploads. The first query after a fit now uploads them
ONCE (`holtwinters_resident_prepare`); a query runs the in-sample kernel and
the forecast in one call over the device copy (`holtwinters_query_resident`).

The registry follows `cluster/resident_centers.mojo` (a process-wide
`_Global` keyed by a monotonically increasing handle, one lock word, the
query copies the entry's context and buffer HANDLES under it; buffers die
before their context, DEVIATION 1946; an entry minted on another device is
moved, the same bytes, to the calling thread's device first).

WHAT DOES NOT CHANGE. The in-sample cells are `hw_predict_in_sample_kernel`
over the same packed words (holtwinters/estimator.mojo
`holtwinters_predict_ptr`), the forecast is `forecast` over the same level,
trend and season words (`holtwinters_forecast_ptr`), and with the identity
trace on the forecast runs `holtwinters_forecast_ptr` itself over a host copy
of the same words: the bits are the per-call path's.
"""
from std.memory import ArcPointer
from max.gpu.host import DeviceBuffer, DeviceContext
from core.driver_device_ctx import driver_process_ctx
from core.fold_x_device import fold_x_emit
from core.identity_trace import IdentityTrace
from core.multi_gpu import copy_columns_kernel, transfer_bytes
from core.neural_context import process_ctx, neural_device_plan
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from holtwinters.impl.holtwinters import forecast
from holtwinters.impl.tsa.holtwinters_params import SEASONAL_ADDITIVE, seasonal_from_name, hw_packed_len
from holtwinters.estimator import hw_predict_in_sample_kernel, HW_PREDICT_TPB, holtwinters_forecast_ptr
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

# The context slot of holtwinters/estimator.mojo `_DEVCTX_SLOT`: resident
# entries and the per-call path share one process context.
comptime _HW_CTX_SLOT = "MojolearnTsaContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnTsaContextFastV3"
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
#: an entry's words in host memory, shared with the queries that read them
comptime HWHomeWords = ArcPointer[List[Float32]]


def _device_of(root: Int) -> Int:
    return root if root > 0 else 0


struct ResidentHWComponents(Movable):
    """One fitted model's packed state (`hw_packed_len` float32: level then
    trend then season, each time-major, then the in-sample head) on the
    device."""

    var ctx: DeviceContext
    var comps: DeviceBuffer[DType.float32]
    var n: Int
    var batch_size: Int
    var frequency: Int
    var device: Int
    #: the words in host memory, where `device` has no memory to keep them (lane w1142: a series range of a model over several
    #: devices, core/column_parts_device.mojo `part_stays`); a query sends them up for itself. None: `comps` holds them
    var home: Optional[HWHomeWords]

    def __init__(out self, comps_ptr: _F32P, n: Int, batch_size: Int, frequency: Int) raises:
        if n <= frequency:
            raise Error(
                "holtwinters predict: n (" + String(n) + ") must exceed frequency ("
                + String(frequency) + "); there would be no fitted components"
            )
        if batch_size < 1:
            raise Error(
                "holtwinters predict: batch_size must be >= 1 (batch_size="
                + String(batch_size) + ")"
            )
        var dplan = neural_device_plan()
        var ctx = process_ctx[_HW_CTX_SLOT](dplan)
        var count = hw_packed_len(n, batch_size, frequency)  # the three blocks and the in-sample head
        var comps = ctx.enqueue_create_buffer[DType.float32](count)
        ctx.enqueue_copy(dst_buf=comps, src_ptr=comps_ptr)
        ctx.synchronize()
        self.n = n
        self.batch_size = batch_size
        self.frequency = frequency
        self.device = _device_of(dplan.root)
        self.comps = comps^
        self.ctx = ctx^
        self.home = Optional[HWHomeWords](None)

    def __init__(out self, var ctx: DeviceContext, var comps: DeviceBuffer[DType.float32], n: Int, batch_size: Int,
                 frequency: Int, device: Int):
        """Words that already lie on `device`, complete (lane w1142): a series range's components, or its answer of `n`
        steps (`frequency` 0: no components; holtwinters/series_parts_device.mojo)."""
        self.n = n
        self.batch_size = batch_size
        self.frequency = frequency
        self.device = device
        self.comps = comps^
        self.ctx = ctx^
        self.home = Optional[HWHomeWords](None)

    def __init__(out self, var ctx: DeviceContext, home: HWHomeWords, n: Int, batch_size: Int, frequency: Int,
                 device: Int) raises:
        """The same words, complete, in host memory (`home`)."""
        self.n = n
        self.batch_size = batch_size
        self.frequency = frequency
        self.device = device
        self.comps = ctx.enqueue_create_buffer[DType.float32](1)
        self.ctx = ctx^
        self.home = Optional[HWHomeWords](home.copy())

    def __deinit__(deinit self):
        # The buffer before the context it was created on (DEVIATION 1946).
        _ = self.comps^
        _ = self.ctx^


struct HWResidentRegistry(Defaultable, Movable):
    var entries: Dict[Int, ResidentHWComponents]
    var next_id: Int
    var lock: List[Int64]

    def __init__(out self):
        self.entries = Dict[Int, ResidentHWComponents]()
        self.next_id = 1
        self.lock = List[Int64](length=1, fill=Int64(0))


# V2 (lane w1142): an entry has its words in host memory where its device has no memory for them (`home`)
comptime HW_RESIDENT_REGISTRY = SharedSlot[HWResidentRegistry, ( "MojolearnHWResidentComponentsIdenticalV2" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnHWResidentComponentsFastV2" ), 2]


def _registry() raises -> Pointer[HWResidentRegistry, MutAnyOrigin]:
    return HW_RESIDENT_REGISTRY.get_or_create_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _lock(state: Pointer[HWResidentRegistry, MutAnyOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](state[].lock.unsafe_ptr())
    shared_slot_lock(word)  # (held for one dictionary step only)


def _unlock(state: Pointer[HWResidentRegistry, MutAnyOrigin]):
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](state[].lock.unsafe_ptr())
    shared_slot_unlock(word)


struct _HWView(Movable):
    var ctx: DeviceContext
    var comps: DeviceBuffer[DType.float32]
    var n: Int
    var batch_size: Int
    var frequency: Int
    var device: Int
    var home: Optional[HWHomeWords]
    # the whole forecast of a query that starts past the sample: read by the queued copy of its tail until the caller's wait
    var tail: Optional[DeviceBuffer[DType.float32]]

    def __init__(out self, ref entry: ResidentHWComponents):
        self.tail = Optional[DeviceBuffer[DType.float32]](None)
        self.home = entry.home.copy()
        self.ctx = entry.ctx.copy()
        self.comps = entry.comps.copy()
        self.n = entry.n
        self.batch_size = entry.batch_size
        self.frequency = entry.frequency
        self.device = entry.device

    def __deinit__(deinit self):
        _ = self.comps^
        _ = self.ctx^


def _locked_insert(state: Pointer[HWResidentRegistry, MutAnyOrigin],
                   var entry: ResidentHWComponents) raises -> Int:
    _lock(state)
    if state[].next_id == 9223372036854775807:
        _unlock(state)
        raise Error("resident Holt-Winters handle space exhausted")
    var handle = state[].next_id
    state[].next_id += 1
    state[].entries[handle] = entry^
    _unlock(state)
    return handle


def _locked_pop(state: Pointer[HWResidentRegistry, MutAnyOrigin],
                handle: Int) raises -> Optional[ResidentHWComponents]:
    _lock(state)
    var popped = Optional[ResidentHWComponents](None)
    if handle in state[].entries:
        try:
            popped = Optional[ResidentHWComponents](state[].entries.pop(handle))
        except error:
            _unlock(state)
            raise error^
    _unlock(state)
    return popped^


def _locked_view(state: Pointer[HWResidentRegistry, MutAnyOrigin], handle: Int) raises -> _HWView:
    _lock(state)
    if handle not in state[].entries:
        _unlock(state)
        raise Error("unknown or released resident Holt-Winters handle")
    try:
        var view = _HWView(state[].entries[handle])
        _unlock(state)
        return view^
    except error:
        _unlock(state)
        raise error^


def _locked_replace(state: Pointer[HWResidentRegistry, MutAnyOrigin], handle: Int,
                    var moved: ResidentHWComponents) raises -> ResidentHWComponents:
    _lock(state)
    if handle not in state[].entries:
        _unlock(state)
        raise Error("unknown or released resident Holt-Winters handle")
    try:
        var replaced = state[].entries.pop(handle)
        state[].entries[handle] = moved^
        _unlock(state)
        return replaced^
    except error:
        _unlock(state)
        raise error^


def holtwinters_resident_prepare(comps_ptr: _F32P, n: Int, batch_size: Int, frequency: Int) raises -> Int:
    """Upload the packed fitted components once; the handle every later
    query names."""
    var entry = ResidentHWComponents(comps_ptr, n, batch_size, frequency)
    return _locked_insert(_registry(), entry^)


def holtwinters_resident_release(handle: Int) raises:
    """Drop the device copy; quiet for a handle already released."""
    var released = _locked_pop(_registry(), handle)
    _ = released^


def holtwinters_resident_count() raises -> Int:
    """Live resident component sets (the tools/ lifetime check reads it)."""
    var state = _registry()
    _lock(state)
    var n = len(state[].entries)
    _unlock(state)
    return n


def _hw_view_on_device(handle: Int) raises -> _HWView:
    """The handle's words on the calling thread's device, with that thread's own context there: the words are complete, and
    the context they were made on may be another thread's (core/driver_device_ctx.mojo KEPT CONTEXTS). An entry of another
    device is moved to this one first, device to device (lane w1142: through host memory). An entry whose words lie in host
    memory stays there: they go up for this view alone."""
    var dplan = neural_device_plan()
    var device = _device_of(dplan.root)
    var ctx = process_ctx[_HW_CTX_SLOT](dplan)
    var state = _registry()
    var view = _locked_view(state, handle)
    if view.home:
        var words = len(view.home.value()[])
        var sent = ctx.enqueue_create_buffer[DType.float32](words)
        ctx.enqueue_copy(dst_buf=sent, src_ptr=_F32P(unsafe_from_address=Int(view.home.value()[].unsafe_ptr())))
        ctx.synchronize()
        view.comps = sent^
        view.device = device
        view.ctx = ctx^
        return view^
    if view.device == device:
        view.ctx = ctx^
        return view^
    var count = len(view.comps)
    var there = ctx.enqueue_create_buffer[DType.float32](count)
    ctx.synchronize()
    var source_ctx = driver_process_ctx[_HW_CTX_SLOT](view.device)
    transfer_bytes(source_ctx, ctx, view.comps, there, count, True)
    ctx.synchronize()
    var moved = ResidentHWComponents(ctx^, there^, view.n, view.batch_size, view.frequency, device)
    var fresh = _HWView(moved)
    var replaced = _locked_replace(state, handle, moved^)
    _ = replaced^
    _ = view^
    return fresh^


def holtwinters_query_resident(handle: Int, out_ptr: _F32P, seasonal: String, start: Int, end: Int,
                               index: Int = -1) raises -> Int:
    """`ExponentialSmoothing.predict(start, end)` (and `forecast(h)` as
    `start = n, end = n + h`) in ONE call over the handle's components:
    `out_ptr` receives `(end - start) * batch_size` float32, time-major, the
    in-sample cells `[start, min(end, n))` first, then the forecast steps
    `[max(start, n), end)`; with `index` (lane w1142) the steps of that one series alone, taken out on the device. A
    negative address is a hand-off slot's word (core/fold_x_device.mojo `fold_x_emit`): the answer stays on the device.
    One download, or copy, and one wait."""
    var view = _hw_view_on_device(handle)
    var whole = hw_answer_there(view, seasonal, start, end)
    var steps = end - start
    if index < 0:
        var count = steps * view.batch_size
        fold_x_emit(view.ctx, whole, Int(out_ptr), count)
        _ = whole^
        _ = view^
        return count
    if index >= view.batch_size:
        raise Error("holtwinters predict: the series " + String(index) + " of " + String(view.batch_size))
    var one = view.ctx.enqueue_create_buffer[DType.float32](steps)
    view.ctx.enqueue_function[copy_columns_kernel[False]](
        whole.unsafe_ptr(), one.unsafe_ptr(), Int32(view.batch_size), Int32(index), Int32(1), Int32(steps),
        grid_dim=(steps + HW_PREDICT_TPB - 1) // HW_PREDICT_TPB, block_dim=HW_PREDICT_TPB,
    )
    fold_x_emit(view.ctx, one, Int(out_ptr), steps)
    _ = one^
    _ = whole^
    _ = view^
    return steps


def hw_answer_there(mut view: _HWView, seasonal: String, start: Int, end: Int) raises -> DeviceBuffer[DType.float32]:
    """Steps [start, end) of every series of `view` in a buffer of its context, time-major (`holtwinters_query_resident`;
    holtwinters_predict_ptr's guards, in its words). Queued: the caller names the buffer and `view` after its next wait."""
    var n = view.n
    var bs = view.batch_size
    var f = view.frequency
    var st = seasonal_from_name(seasonal)
    if start < 0 or end <= start:
        raise Error(
            "holtwinters predict: need 0 <= start < end (start="
            + String(start) + ", end=" + String(end) + ")"
        )
    var cl = (n - f) * bs
    var steps = end - start
    var k_in = (min(end, n) - start) if start < n else 0
    var whole = view.ctx.enqueue_create_buffer[DType.float32](steps * bs)
    if k_in > 0:
        var total = k_in * bs
        view.ctx.enqueue_function[hw_predict_in_sample_kernel](
            whole.unsafe_ptr(), view.comps.unsafe_ptr(),
            Int64(cl), Int64(bs), Int64(f),
            Int64(start), Int64(k_in), Int32(1 if st == SEASONAL_ADDITIVE else 0),
            grid_dim=(total + HW_PREDICT_TPB - 1) // HW_PREDICT_TPB,
            block_dim=HW_PREDICT_TPB,
        )
    if end > n:
        # The forecast covers `[n, end)`; a query starting past `n` keeps
        # its tail, as the owner's `_shaped(fc, (start - n) * b, ...)` did.
        var h = end - n
        var skip = (start - n) * bs if start > n else 0
        var place = whole.create_sub_buffer[DType.float32](k_in * bs, h * bs - skip)
        var trace = IdentityTrace()
        if trace.enabled:
            # The traced sequence runs on the host (`holtwinters_forecast_ptr`
            # itself), over a host copy of the same words.
            var host = List[Float32](length=hw_packed_len(n, bs, f), fill=Float32(0))
            var host_ptr = rebind[_F32P](host.unsafe_ptr())
            view.ctx.enqueue_copy(dst_ptr=host_ptr, src_buf=view.comps)
            view.ctx.synchronize()
            var fc = List[Float32](length=h * bs, fill=Float32(0))
            var fc_ptr = rebind[_F32P](fc.unsafe_ptr())
            _ = holtwinters_forecast_ptr(host_ptr, fc_ptr, n, bs, f, seasonal, h)
            view.ctx.enqueue_copy(dst_buf=place, src_ptr=fc_ptr.unsafe_offset(skip))
            view.ctx.synchronize()
            _ = host^
            _ = fc^
        else:
            var level_d = view.comps.create_sub_buffer[DType.float32](0, cl)
            var trend_d = view.comps.create_sub_buffer[DType.float32](cl, cl)
            var season_d = view.comps.create_sub_buffer[DType.float32](2 * cl, cl)
            if skip == 0:
                forecast(view.ctx, n, bs, f, h, st, level_d, trend_d, season_d, place, trace, -1)
            else:
                var fc_d = view.ctx.enqueue_create_buffer[DType.float32](h * bs)
                forecast(view.ctx, n, bs, f, h, st, level_d, trend_d, season_d, fc_d, trace, -1)
                view.ctx.enqueue_copy(dst_buf=place, src_buf=fc_d.create_sub_buffer[DType.float32](skip, h * bs - skip))
                view.tail = Optional[DeviceBuffer[DType.float32]](fc_d^)  # kept until the caller's wait
            _ = season_d^  # (views of the handle's own words: the caller keeps those)
            _ = trend_d^
            _ = level_d^
        _ = place^
    return whole^
