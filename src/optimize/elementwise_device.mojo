# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.optimize.elementwise's functions on the device (lane w1235): one thread an element, the bodies the host column runs
(optimize/elementwise_body.mojo). A launch answers up to EW_TURNS evaluations of every element that goes on; an element that
ended returns at once. Between two launches ONE word is read: a thread whose element goes on writes the launch's number into
it (all of them the same number), so the word says whether there is a next launch, and no list of elements comes home.

A call of very many elements, or of a large program, runs in ranges whose workspace fits (`opt_range`). An array a session
lends is read where it lies, and the answers of such a call stay on the device (core/device_lent.mojo); the words are
published by the launch that writes them (one NaN on every device), so nothing passes over them again.

LIFETIMES: every buffer a queued launch reads is named after the call's last wait."""
from std.math import ceildiv
from core.device_lent import answer_land, answer_words, lent_words
from core.launch_words import launch_tid
from core.session_context import sequence_ctx
from core.transfer import TRANSFER_TIER_IDENTICAL, transfer_download_i32_into, transfer_upload_list
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.elementwise_body import (
    EIPtr, EW_CURVE_ASKS, ew_curve, ew_publish, ew_pull, ew_pull_words, ew_run, ew_slope, ew_spread,
)
from optimize.elementwise_call import ElementCall
from optimize.elementwise_words import (
    EW_BRACKET_MINIMUM, EW_BRACKET_ROOT, EW_GOES, EW_MINIMUM, EW_NO_FACTOR, EW_ROOT, EW_TURNS, EW_WORDS, IE_LEN, ew_finds,
    ew_points,
)
from optimize.points_asked_cells import EV_ASK, EV_PLAN, EV_TAKE
from optimize.points_asked_run import PointsDevice, points_span
from optimize.words import opt_range

comptime _INT_POOL = ("MojolearnElementwiseIntStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL
                      else "MojolearnElementwiseIntStagesFastV1")
comptime _TPB = 64


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), _TPB)


def ew_spread_kernel[W: DType, D: DType](src: MutPointer[Scalar[D], MutAnyOrigin], dst: MutPointer[Scalar[W], MutAnyOrigin],
                                         geometry: MutPointer[Int64, MutAnyOrigin], source: Int32, word: Int32, stride: Int32,
                                         first: Int64, count: Int32):
    var t = launch_tid()
    if t >= Int(count):
        return
    ew_spread[W, D](src, dst, geometry, Int(source), Int(word), Int(stride), Int(first) + t, t)


def ew_run_kernel[KIND: Int, W: DType, EV: Int](
    plan: MutPointer[Scalar[W], MutAnyOrigin], settings: MutPointer[Scalar[W], MutAnyOrigin], inp: MutPointer[Scalar[W], MutAnyOrigin],
    st: MutPointer[Scalar[W], MutAnyOrigin], iw: EIPtr, scr: MutPointer[Scalar[W], MutAnyOrigin], flags: EIPtr, stride: Int32,
    slots: Int64, args: Int32, given: Int32, limit: Int32, count: Int32, launch: Int32):
    """Element t of the range on thread t. `flags`: word 0 the number of the last launch after which an element goes on
    (every thread that writes it writes the same number), word 1 whether a factor is not above 1. EV: the evaluator
    (optimize/points_asked_cells.mojo); an asking pass moves no element, so it does not say that one goes on."""
    var t = launch_tid()
    if t >= Int(count):
        return
    comptime turns = EW_TURNS if EV == EV_PLAN else 1
    var start = launch == Int32(1)
    comptime if EV == EV_TAKE:
        start = False  # (the asking pass opened the element)
    var state = ew_run[KIND, W, EV](plan, settings, inp.unsafe_offset(t * Int(stride)), st.unsafe_offset(t * EW_WORDS),
                                    iw.unsafe_offset(t * IE_LEN), scr.unsafe_offset(t * Int(slots)), Int(args), Int(given),
                                    Int(limit), turns, start)
    if state == EW_GOES:
        comptime if EV != EV_ASK:
            flags[unsafe_offset=0] = launch
    elif state == EW_NO_FACTOR:
        flags[unsafe_offset=1] = Int32(1)


def ew_publish_kernel[KIND: Int, W: DType](st: MutPointer[Scalar[W], MutAnyOrigin], iw: EIPtr,
                                           found: MutPointer[Scalar[W], MutAnyOrigin],
                                           value: MutPointer[Scalar[W], MutAnyOrigin],
                                           bracket: MutPointer[Scalar[W], MutAnyOrigin],
                                           values: MutPointer[Scalar[W], MutAnyOrigin], status: EIPtr, nit: EIPtr, nfev: EIPtr,
                                           success: MutPointer[UInt8, MutAnyOrigin], first: Int64, count: Int32,
                                           elements: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    ew_publish[KIND, W](st.unsafe_offset(t * EW_WORDS), iw.unsafe_offset(t * IE_LEN), found, value, bracket, values, status, nit,
                        nfev, success, Int(first) + t, Int(elements))


def ew_slope_kernel[W: DType, EV: Int](plan: MutPointer[Scalar[W], MutAnyOrigin], inp: MutPointer[Scalar[W], MutAnyOrigin],
                                       ws: MutPointer[Scalar[W], MutAnyOrigin], stride: Int32, words: Int64, args: Int32,
                                       count: Int32):
    var t = launch_tid()
    if t >= Int(count):
        return
    ew_slope[W, EV](plan, inp.unsafe_offset(t * Int(stride)), ws.unsafe_offset(t * Int(words)), Int(args))


def ew_curve_kernel[W: DType, EV: Int](plan: MutPointer[Scalar[W], MutAnyOrigin], inp: MutPointer[Scalar[W], MutAnyOrigin],
                                       ws: MutPointer[Scalar[W], MutAnyOrigin], stride: Int32, words: Int64, args: Int32,
                                       count: Int32):
    var t = launch_tid()
    if t >= Int(count):
        return
    ew_curve[W, EV](plan, inp.unsafe_offset(t * Int(stride)), ws.unsafe_offset(t * Int(words)), Int(args))


def ew_pull_kernel[MINIMUM: Bool, W: DType, ASKS: Bool = False](plan: MutPointer[Scalar[W], MutAnyOrigin], inp: MutPointer[Scalar[W], MutAnyOrigin],
                                            ws: MutPointer[Scalar[W], MutAnyOrigin], dst: MutPointer[Scalar[W], MutAnyOrigin],
                                            stride: Int32, words: Int64, args: Int32, valued: Int32, first: Int64, count: Int32,
                                            elements: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    ew_pull[MINIMUM, W, ASKS](plan, inp.unsafe_offset(t * Int(stride)), ws.unsafe_offset(t * Int(words)), Int(args),
                        valued != Int32(0), dst, Int(first) + t, Int(elements))


struct _Inputs[W: DType](Movable):
    """The call's arrays on the device, a view of each lent one, and a range's elements' words of them."""

    var singles: List[DeviceBuffer[DType.float32]]
    var doubles: List[DeviceBuffer[DType.uint64]]
    var places: List[Int]  # by source: its place in its own list
    var geometry: DeviceBuffer[DType.int64]
    var words: DeviceBuffer[Self.W]

    def __init__(out self, ctx: DeviceContext, call: ElementCall[Self.W], most: Int) raises:
        self.singles = List[DeviceBuffer[DType.float32]]()
        self.doubles = List[DeviceBuffer[DType.uint64]]()
        self.places = List[Int]()
        for s in range(len(call.sources)):  # small-loop(the call's arrays)
            ref own = call.sources[s]
            if own.wide:
                self.places.append(len(self.doubles))
                self.doubles.append(lent_words[DType.uint64](ctx, own.address, own.count, own.there))
            else:
                self.places.append(len(self.singles))
                self.singles.append(lent_words[DType.float32](ctx, own.address, own.count, own.there))
        self.geometry = transfer_upload_list[DType.int64](ctx, call.geometry, len(call.geometry), len(call.geometry))
        self.words = ctx.enqueue_create_buffer[Self.W](most * call.stride)

    def _launch[D: DType](mut self, ctx: DeviceContext, mut src: DeviceBuffer[D], s: Int, word: Int, stride: Int, first: Int,
                          count: Int) raises:
        ctx.enqueue_function[ew_spread_kernel[Self.W, D]](
            src.unsafe_ptr(), self.words.unsafe_ptr(), self.geometry.unsafe_ptr(), Int32(s), Int32(word), Int32(stride),
            Int64(first), Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))

    def spread(mut self, ctx: DeviceContext, call: ElementCall[Self.W], first: Int, count: Int) raises:
        """The words of elements first .. first + count - 1: a launch an array."""
        for s in range(len(call.sources)):  # driver-loop: over the call's arrays
            var word = call.sources[s].word
            comptime if Self.W == DType.uint64:
                if call.sources[s].wide:
                    var src = self.doubles[self.places[s]].copy()  # (a handle of the same words)
                    self._launch[DType.uint64](ctx, src, s, word, call.stride, first, count)
                    continue
            var src = self.singles[self.places[s]].copy()
            self._launch[DType.float32](ctx, src, s, word, call.stride, first, count)


def _search[KIND: Int, W: DType, ASKS: Bool = False](call: ElementCall[W], mut replay: List[PointsDevice]) raises -> Bool:
    """Every element of a search; whether one had a factor that is not above 1. ASKS: its program calls functions of the
    library, and `replay` holds its replays: a round is one evaluation an element, asked, replayed and taken."""
    comptime share = 2 if W == DType.uint64 else 1  # (float32 words a word)
    comptime points = ew_points(KIND)
    var ctx = sequence_ctx()
    var elements = call.elements
    var most = opt_range(share * (call.stride + EW_WORDS + call.slots) + IE_LEN, elements)
    comptime if ASKS:
        most = points_span(elements, 1, most)
    var plan = transfer_upload_list[W](ctx, call.plan, len(call.plan), len(call.plan))
    var settings = transfer_upload_list[W](ctx, call.settings, len(call.settings), len(call.settings))
    var inputs = _Inputs[W](ctx, call, most)
    var st = ctx.enqueue_create_buffer[W](most * EW_WORDS)
    var iw = ctx.enqueue_create_buffer[DType.int32](most * IE_LEN)
    var scr = ctx.enqueue_create_buffer[W](most * call.slots)
    var home = List[Int32](length=2, fill=Int32(0))
    var finds = elements if ew_finds(KIND) else 0
    var found = answer_words[W](ctx, call.found, finds, call.there)
    var value = answer_words[W](ctx, call.value, finds, call.there)
    var bracket = answer_words[W](ctx, call.bracket, points * elements, call.there)
    var values = answer_words[W](ctx, call.values, points * elements, call.there)
    var status = answer_words[DType.int32](ctx, call.status, elements, call.there)
    var nit = answer_words[DType.int32](ctx, call.nit, elements, call.there)
    var nfev = answer_words[DType.int32](ctx, call.nfev, elements, call.there)
    var success = answer_words[DType.uint8](ctx, call.success, elements, call.there)
    var first = 0
    while first < elements:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(most, elements - first)
        var flags = transfer_upload_list[DType.int32](ctx, home, 2, 2)  # (both words are 0 here)
        inputs.spread(ctx, call, first, count)
        var launch = 1
        while True:  # driver-loop: over the launches of EW_TURNS evaluations an element (ASKS: of one)
            comptime if ASKS:
                ctx.enqueue_function[ew_run_kernel[KIND, W, EV_ASK]](
                    plan.unsafe_ptr(), settings.unsafe_ptr(), inputs.words.unsafe_ptr(), st.unsafe_ptr(), iw.unsafe_ptr(),
                    scr.unsafe_ptr(), flags.unsafe_ptr(), Int32(call.stride), Int64(call.slots), Int32(call.args),
                    Int32(call.given), Int32(call.limit), Int32(count), Int32(launch), grid_dim=(_grid(count), 1, 1),
                    block_dim=(_TPB, 1, 1))
                replay[0].answer[W](scr, count, call.slots)
            ctx.enqueue_function[ew_run_kernel[KIND, W, EV_TAKE if ASKS else EV_PLAN]](
                plan.unsafe_ptr(), settings.unsafe_ptr(), inputs.words.unsafe_ptr(), st.unsafe_ptr(), iw.unsafe_ptr(),
                scr.unsafe_ptr(), flags.unsafe_ptr(), Int32(call.stride), Int64(call.slots), Int32(call.args), Int32(call.given),
                Int32(call.limit), Int32(count), Int32(launch), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
            transfer_download_i32_into[_INT_POOL](ctx, flags, 2,
                                                  MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(home.unsafe_ptr())))
            if Int(home[0]) != launch or home[1] != Int32(0):
                break
            launch += 1
        _ = flags^
        if home[1] != Int32(0):
            return True  # (the queue has drained: the buffers go)
        home[0] = Int32(0)
        ctx.enqueue_function[ew_publish_kernel[KIND, W]](
            st.unsafe_ptr(), iw.unsafe_ptr(), found.unsafe_ptr(), value.unsafe_ptr(), bracket.unsafe_ptr(), values.unsafe_ptr(),
            status.unsafe_ptr(), nit.unsafe_ptr(), nfev.unsafe_ptr(), success.unsafe_ptr(), Int64(first), Int32(count),
            Int64(elements), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        first += count
    if not call.there:  # (what stays was written, one NaN and all, where it lies)
        answer_land[W](ctx, found, call.found, finds, False, 0)
        answer_land[W](ctx, value, call.value, finds, False, 0)
        answer_land[W](ctx, bracket, call.bracket, points * elements, False, 0)
        answer_land[W](ctx, values, call.values, points * elements, False, 0)
        answer_land[DType.int32](ctx, status, call.status, elements, False, 0)
        answer_land[DType.int32](ctx, nit, call.nit, elements, False, 0)
        answer_land[DType.int32](ctx, nfev, call.nfev, elements, False, 0)
        answer_land[DType.uint8](ctx, success, call.success, elements, False, 0)
    ctx.synchronize()
    _ = plan^
    _ = settings^
    _ = inputs^
    _ = st^
    _ = iw^
    _ = scr^
    _ = found^
    _ = value^
    _ = bracket^
    _ = values^
    _ = status^
    _ = nit^
    _ = nfev^
    _ = success^
    return False


def ew_search_device[W: DType](call: ElementCall[W]) raises -> Bool:
    """The search the call names; whether an element had a factor that is not above 1."""
    var replay = List[PointsDevice]()
    if len(call.asked) > 0:
        replay.append(PointsDevice(call.asked[0].copy(), call.where, sequence_ctx()))
        return _searched[W, True](call, replay)
    return _searched[W, False](call, replay)


def _searched[W: DType, ASKS: Bool](call: ElementCall[W], mut replay: List[PointsDevice]) raises -> Bool:
    if call.kind == EW_ROOT:
        return _search[EW_ROOT, W, ASKS](call, replay)
    if call.kind == EW_MINIMUM:
        return _search[EW_MINIMUM, W, ASKS](call, replay)
    if call.kind == EW_BRACKET_ROOT:
        return _search[EW_BRACKET_ROOT, W, ASKS](call, replay)
    return _search[EW_BRACKET_MINIMUM, W, ASKS](call, replay)


def _pull[MINIMUM: Bool, W: DType, ASKS: Bool = False](call: ElementCall[W], mut replay: List[PointsDevice]) raises:
    comptime share = 2 if W == DType.uint64 else 1  # (float32 words a word)
    var ctx = sequence_ctx()
    var elements = call.elements
    var words = ew_pull_words(call.slots, 1 + call.args)
    var most = opt_range(share * (call.stride + words), elements)
    comptime if ASKS:
        most = points_span(elements, EW_CURVE_ASKS if MINIMUM else 1, most)
    var plan = transfer_upload_list[W](ctx, call.plan, len(call.plan), len(call.plan))
    var inputs = _Inputs[W](ctx, call, most)
    var ws = ctx.enqueue_create_buffer[W](most * words)
    var pulled = answer_words[W](ctx, call.pulled, call.args * elements, call.there)
    var first = 0
    while first < elements:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(most, elements - first)
        inputs.spread(ctx, call, first, count)
        comptime if ASKS and MINIMUM:  # (lane w1265: three gradients an element for the second derivative)
            ctx.enqueue_function[ew_curve_kernel[W, EV_ASK]](
                plan.unsafe_ptr(), inputs.words.unsafe_ptr(), ws.unsafe_ptr(), Int32(call.stride), Int64(words), Int32(call.args),
                Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
            replay[0].answer[W](ws, count, words, True)
            ctx.enqueue_function[ew_curve_kernel[W, EV_TAKE]](
                plan.unsafe_ptr(), inputs.words.unsafe_ptr(), ws.unsafe_ptr(), Int32(call.stride), Int64(words), Int32(call.args),
                Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        else:
            comptime if ASKS:
                ctx.enqueue_function[ew_slope_kernel[W, EV_ASK]](
                    plan.unsafe_ptr(), inputs.words.unsafe_ptr(), ws.unsafe_ptr(), Int32(call.stride), Int64(words), Int32(call.args),
                    Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
                replay[0].answer[W](ws, count, words, True)
            ctx.enqueue_function[ew_slope_kernel[W, EV_TAKE if ASKS else EV_PLAN]](
                plan.unsafe_ptr(), inputs.words.unsafe_ptr(), ws.unsafe_ptr(), Int32(call.stride), Int64(words), Int32(call.args),
                Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_function[ew_pull_kernel[MINIMUM, W, ASKS]](
            plan.unsafe_ptr(), inputs.words.unsafe_ptr(), ws.unsafe_ptr(), pulled.unsafe_ptr(), Int32(call.stride), Int64(words),
            Int32(call.args), Int32(1 if call.valued else 0), Int64(first), Int32(count), Int64(elements),
            grid_dim=(_grid(count), 1, 1), block_dim=(_TPB, 1, 1))
        first += count
    if not call.there:
        answer_land[W](ctx, pulled, call.pulled, call.args * elements, False, 0)
    ctx.synchronize()
    _ = plan^
    _ = inputs^
    _ = ws^
    _ = pulled^


def ew_pull_device[W: DType](call: ElementCall[W]) raises:
    """The gradient in args of the call's roots or minima."""
    var replay = List[PointsDevice]()
    if len(call.asked) > 0:
        replay.append(PointsDevice(call.asked[0].copy(), call.where, sequence_ctx()))
        if call.minimum:
            _pull[True, W, True](call, replay)
        else:
            _pull[False, W, True](call, replay)
    elif call.minimum:
        _pull[True, W](call, replay)
    else:
        _pull[False, W](call, replay)
