# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL OF scipy.spatial.transform (lane w1000, 2026-12-28): `RotationCall` gathers the operands' float64 words and the
shape they broadcast to, sends them once and runs the steps of astro/rotation_body.mojo; the plans of several steps (a mean,
an alignment, the spline's fit) are here, those of one in astro/rotation_entry.mojo.

The host decides how many items a step has and reads back a refusal's place, whether the spline moved, and the answer. The
CPU column runs the same steps over its cores. CARE: once per call, one upload; the arena is sized before it. No state.

AN OPERAND LENT WHERE IT LIES ON THE DEVICE (the schema's "device_read"; core/device_lent.mojo) goes into the arena device to
device, a float32 one widened exactly by the launch that core/lent_operand.mojo has for it, and the answers of its call stay
on the device (`answer`, `flags`, `choices`): no number of it crosses. A call of host arrays alone takes the way it always
took: one test an operand, one at `send` and one an answer."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from astro.rotation_body import (
    RT_ALIGN_ANSWER, RT_ALIGN_END, RT_ALIGN_FIRST, RT_ALIGN_PART, RT_ALIGN_TURN, RT_ALIGN_TURN_PART, RT_ALIGN_WORDS, RT_AXES,
    RT_CLEAR, RT_ERROR, RT_FOLD, RT_GRID, RT_LOCKED, RT_MEAN_END, RT_MEAN_PART, RT_MEAN_WORDS, RT_NO_ERROR, RT_OWN, RT_REST_PART, RT_ROOT,
    RT_ROW, RT_SPLINE_BACK, RT_SPLINE_COEFFICIENTS, RT_SPLINE_FORWARD, RT_SPLINE_MOVED, RT_SPLINE_START, RT_SPLINE_SYSTEM, RT_SUM_PART,
    RT_TIMES, RT_WEIGHTS, RotationBody,
)
from core.d64_words import dcanon, dsqrt
from core.device_lent import device_answer_end, device_view
from core.device_result import DeviceAnswer
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import FN_F32, FN_F64, FnArray, fn_lent, fn_shape_text
from core.host_column import host_items
from core.lent_operand import _launch_recast
from core.member_dtypes import MEMBER_I64, MEMBER_U8
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray, result_shaped
from core.result_words import result_bytes
from core.session_context import sequence_ctx
from core.step_run import StepInts, StepRun

comptime _DEVICE = not MEMBER_ROUTE_COLUMN_HOST
comptime _SPLINE_TURNS = 10  # the reference's MAX_ITER
comptime _TPB = 256
comptime _LENT_IN_CPU = "RuntimeError: mojolearn core: a CPU library was lent an array on a device"


def lead_of(x: FnArray, tail: Int) -> List[Int]:
    """The shape of an operand without its last `tail` axes."""
    var got = List[Int]()
    for k in range(x.rank() - tail):  # small-loop(the axes)
        got.append(x.dims[k])
    return got^


def product_of(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(the axes)
        n *= dims[k]
    return n


def broadcast_of(a: List[Int], b: List[Int], refusal: String) raises -> List[Int]:
    """The shape two shapes broadcast to, by NumPy's rule; `refusal` where they do not."""
    var rank = max(len(a), len(b))
    var got = List[Int](length=rank, fill=1)
    for k in range(rank):  # small-loop(the axes, from the last)
        var x = a[len(a) - 1 - k] if k < len(a) else 1
        var y = b[len(b) - 1 - k] if k < len(b) else 1
        if x != y and x != 1 and y != 1:
            raise Error(refusal)
        got[rank - 1 - k] = y if x == 1 else x
    return got^


def with_tail(lead: List[Int], tail: List[Int]) -> List[Int]:
    var got = lead.copy()
    got.extend(Span(tail))
    return got^


def words_field(var name: String, shape: List[Int], words: List[UInt64]) raises -> ResultArray:
    """float64 words as a field, a NaN as the one quiet NaN."""
    var got = List[UInt64](length=len(words), fill=UInt64(0))

    def one(k: Int) {mut got, imm words}:
        got[k] = dcanon(words[k])

    host_items(one, len(words), len(words))
    return result_shaped(name^, FN_F64, shape, result_bytes(got.unsafe_ptr(), len(got)))


def flags_kernel(src: MutPointer[UInt64, MutAnyOrigin], dst: MutPointer[UInt8, MutAnyOrigin], count: Int64):
    """One word a thread as 1, or 0 where it is 0."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        dst[unsafe_offset=t] = UInt8(1) if src[unsafe_offset=t] != 0 else UInt8(0)


def choices_kernel(src: MutPointer[Int32, MutAnyOrigin], dst: MutPointer[Int64, MutAnyOrigin], count: Int64):
    """Every second int32 word from `src` as an int64, one a thread."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        dst[unsafe_offset=t] = src[unsafe_offset=2 * t].cast[DType.int64]()


struct _Lent(ImplicitlyCopyable, Movable):
    """An operand on the device: its place in the arena, its address, its count, and whether it is float32."""
    var at: Int
    var address: Int
    var count: Int
    var narrow: Bool

    def __init__(out self, at: Int, address: Int, count: Int, narrow: Bool):
        self.at = at
        self.address = address
        self.count = count
        self.narrow = narrow


struct RotationCall(Movable):
    """The operands of one call, and after `send` its arena."""
    var ints: List[Int32]
    var words: List[UInt64]
    var room: Int
    var held: List[StepRun[RotationBody, _DEVICE]]  # one, after `send`
    #: the operands lent on the device; empty for a call of host arrays
    var lent: List[_Lent]
    #: the places at which the host's words are cut by lent operands: a lent operand's place less the lent words before it, once
    #: a lent operand
    var cuts: List[Int]

    def __init__(out self):
        self.ints = List[Int32](length=RT_OWN + 1, fill=Int32(0))
        self.ints[RT_ERROR] = RT_NO_ERROR
        self.ints[RT_OWN] = RT_NO_ERROR
        self.words = List[UInt64]()
        self.room = 0
        self.held = List[StepRun[RotationBody, _DEVICE]]()
        self.lent = List[_Lent]()
        self.cuts = List[Int]()

    def operand(mut self, x: FnArray) raises -> Int:
        """The array's words into the arena; their place."""
        var at = self.room
        var count = x.count()
        if on_device(x.dtype) and count > 0:
            var dtype = x.dtype & ~DEVICE_ARRAY_BIT
            if dtype != FN_F32 and dtype != FN_F64:
                raise Error("RuntimeError: mojolearn rotation entry: an array of dtype code " + String(dtype) + " was lent")
            self.lent.append(_Lent(at, x.address, count, dtype == FN_F32))
            self.cuts.append(len(self.words))
            self.room += count
            return at
        self.words.extend(fn_lent[DType.uint64](x.address, count))
        self.room += count
        return at

    def there(self) -> Bool:
        """Whether an operand was lent, so that the answers stay on the device."""
        return len(self.lent) > 0

    def number(mut self, w: UInt64) -> Int:
        var at = self.room
        self.words.append(w)
        self.room += 1
        return at

    def more(mut self, count: Int) -> Int:
        """Room for `count` words that a step makes; their place. After the operands."""
        var at = self.room
        self.room += count
        return at

    def grid(mut self, dims: List[Int]) raises:
        """The shape the items run over."""
        if len(dims) > RT_AXES:
            raise Error("ValueError: mojolearn.spatial.transform: at most " + String(RT_AXES) + " leading axes, got " + String(len(dims)))
        self.ints[RT_GRID] = Int32(len(dims))
        for k in range(len(dims)):  # small-loop(the axes)
            self.ints[RT_GRID + 1 + k] = Int32(dims[k])

    def strides(mut self, which: Int, dims: List[Int]):
        """Operand `which` has the shape `dims`, broadcast to the grid's."""
        var step = 1
        var rank = Int(self.ints[RT_GRID])
        for k in range(len(dims)):  # small-loop(the axes, from the last)
            var axis = rank - 1 - k
            var extent = dims[len(dims) - 1 - k]
            self.ints[RT_GRID + 1 + RT_AXES * (which + 1) + axis] = Int32(0 if extent == 1 else step)
            step *= extent

    def over(mut self, a: List[Int], b: List[Int], refusal: String) raises -> List[Int]:
        """The grid of two operands, 0 and 1; the shape they broadcast to."""
        var dims = broadcast_of(a, b, refusal)
        self.grid(dims)
        self.strides(0, a)
        self.strides(1, b)
        return dims^

    def send(mut self, more_ints: Int = 0) raises:
        var ctx = List[DeviceContext]()
        comptime if _DEVICE:
            ctx.append(sequence_ctx())
        var ints = List[Int32]()
        swap(ints, self.ints)
        var words = List[UInt64]()
        swap(words, self.words)
        var room = len(ints) + more_ints
        if not self.there():
            self.held.append(StepRun[RotationBody, _DEVICE](ctx^, ints^, room, words^, self.room))
            return
        self.held.append(StepRun[RotationBody, _DEVICE](ctx^, ints^, room, List[UInt64](), self.room))
        self.words = words^  # (read by the copies below until the call's first wait)
        self._gather()

    def _gather(mut self) raises:
        """The lent operands and, between them, the host's words, each to its place in the device's arena; enqueued."""
        comptime if _DEVICE:
            var ctx = self.held[0].ctx[0].copy()
            var done = 0  # the host's words placed so far
            var before = 0  # the lent words before them
            for k in range(len(self.lent) + 1):  # small-loop(the call's lent operands, and the host's words after the last)
                var cut = self.cuts[k] if k < len(self.lent) else len(self.words)
                if cut > done:
                    var place = self.held[0].on_u[0].create_sub_buffer[DType.uint64](done + before, cut - done)
                    ctx.enqueue_copy(dst_buf=place, src_ptr=self.words.unsafe_ptr().unsafe_offset(done))
                    _ = place^  # a view: the arena is the run's
                    done = cut
                if k < len(self.lent):
                    var x = self.lent[k]
                    var place = self.held[0].on_u[0].create_sub_buffer[DType.uint64](x.at, x.count)
                    if x.narrow:
                        _launch_recast[True](ctx, x.address,
                                             place.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](), x.count)
                    else:
                        var theirs = device_view[DType.uint64](ctx, x.address, x.count)
                        ctx.enqueue_copy(dst_buf=place, src_buf=theirs)
                        _ = theirs^  # a view: the caller holds the words until the call returns
                    _ = place^
                    before += x.count
        else:
            raise Error(_LENT_IN_CPU)

    def step[STEP: Int](mut self, count: Int, work: Int, q: StepInts) raises:
        """`count` items of about `work` operations each."""
        self.held[0].run[STEP](count, count * work, q)

    def word(mut self, which: Int) raises -> Int:
        return Int(self.held[0].ints(which, 1)[0])

    def refused(mut self) raises -> Int:
        """The lowest item that found something to refuse, or -1."""
        var at = self.word(RT_ERROR)
        return -1 if at == Int(RT_NO_ERROR) else at

    def answer(mut self, var name: String, at: Int, shape: List[Int]) raises -> ResultArray:
        var count = product_of(shape)
        if not self.there() or count == 0:
            return words_field(name^, shape, self.held[0].words(at, count))
        comptime if _DEVICE:
            var ctx = self.held[0].ctx[0].copy()
            var made = DeviceAnswer(ctx, 8 * count)
            var to = device_view[DType.uint64](ctx, made.address, count)
            var part = self.held[0].on_u[0].create_sub_buffer[DType.uint64](at, count)
            ctx.enqueue_copy(dst_buf=to, src_buf=part)
            device_answer_end(ctx, made.address, count, FN_F64)
            _ = to^  # views, read and written by the copy above
            _ = part^
            return made.field(name^, FN_F64, shape)
        else:
            raise Error(_LENT_IN_CPU)

    def flags(mut self, var name: String, at: Int, shape: List[Int]) raises -> ResultArray:
        """The words from `at` as flags: 1 where a word is not 0."""
        var count = product_of(shape)
        if not self.there() or count == 0:
            var words = self.held[0].words(at, count)
            var got = List[UInt8](length=max(count, 1), fill=UInt8(0))
            for k in range(count):  # native data loop (the answer's flags)
                got[k] = UInt8(1) if words[k] != 0 else UInt8(0)
            return result_shaped(name^, MEMBER_U8, shape, got^)
        comptime if _DEVICE:
            var ctx = self.held[0].ctx[0].copy()
            var made = DeviceAnswer(ctx, (count + 7) // 8 * 8)
            var to = device_view[DType.uint8](ctx, made.address, count)
            var part = self.held[0].on_u[0].create_sub_buffer[DType.uint64](at, count)
            ctx.enqueue_function[flags_kernel](part.unsafe_ptr(), to.unsafe_ptr(), Int64(count),
                                               grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
            ctx.synchronize()
            _ = to^  # views, read and written by the launch above
            _ = part^
            return made.field(name^, MEMBER_U8, shape)
        else:
            raise Error(_LENT_IN_CPU)

    def choices_kept(mut self, var name: String, at: Int, count: Int) raises -> ResultArray:
        """`count` >= 1 of the int32 words, every second one from `at`, as int64 numbers that stay on the device."""
        comptime if _DEVICE:
            var ctx = self.held[0].ctx[0].copy()
            var made = DeviceAnswer(ctx, 8 * count)
            var to = device_view[DType.int64](ctx, made.address, count)
            var part = self.held[0].on_i[0].create_sub_buffer[DType.int32](at, 2 * count - 1)
            ctx.enqueue_function[choices_kernel](part.unsafe_ptr(), to.unsafe_ptr(), Int64(count),
                                                 grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
            ctx.synchronize()
            _ = to^  # views, read and written by the launch above
            _ = part^
            return made.field(name^, MEMBER_I64, [count])
        else:
            raise Error(_LENT_IN_CPU)

    # ---- the plans of several steps

    def summed(mut self, first: Int, count: Int, groups: Int, width: Int) raises -> Int:
        """`groups` groups of `count` sums of `width` words at `first`, folded until each group has one; their place. The room
        for it was taken with `fold_room`."""
        var at = first
        var left = count
        while left > 1:  # driver-loop: over the rounds of the fold (log64 of the count)
            var parts = (left + RT_FOLD - 1) // RT_FOLD
            var into = at + groups * left * width
            self.step[RT_SUM_PART](groups * parts, 4 * RT_FOLD * width, StepInts(at, 0, 0, into, left, width))
            at = into
            left = parts
        return at


def fold_room(count: Int, groups: Int, width: Int) -> Int:
    """The words of the sums of `count` items in parts, and of the rounds after them."""
    var total = 0
    var left = (count + RT_FOLD - 1) // RT_FOLD
    while True:  # small-loop(the rounds of the fold)
        total += groups * left * width
        if left <= 1:
            return total
        left = (left + RT_FOLD - 1) // RT_FOLD


def mean_of(x: FnArray, weights: FnArray, axis: List[Int], all_axes: Bool, rigid: Bool, var name: String) raises -> ResultArray:
    """The mean over the axes `axis` (all of them: `all_axes`) of rotations (.., 4) or transforms (.., 4, 4)."""
    var what = String("transform" if rigid else "rotation")
    var lead = lead_of(x, 2 if rigid else 1)
    var rank = len(lead)
    if product_of(lead) == 0:
        raise Error("ValueError: Mean of an empty rotation set is undefined.")
    var over = List[Bool](length=rank, fill=all_axes)
    for k in range(len(axis)):  # small-loop(the axes asked for)
        if axis[k] < -rank or axis[k] >= rank:
            raise Error("ValueError: axis " + String(axis[k]) + " is out of bounds for " + what + " with shape " + fn_shape_text(lead) + ".")
        over[axis[k] + rank if axis[k] < 0 else axis[k]] = True
    var c = RotationCall()
    var at = c.operand(x)
    var w_at = -1
    var w_lead = List[Int]()
    if weights.given():
        w_lead = weights.dims.copy()
        _ = broadcast_of(lead, w_lead, "ValueError: Expected `weights` to be broadcastable to rotation shape, got shape "
                         + fn_shape_text(w_lead) + " for " + fn_shape_text(lead) + " " + what + "s.")
        if len(w_lead) > rank:
            raise Error("ValueError: Expected `weights` to be broadcastable to rotation shape, got shape " + fn_shape_text(w_lead)
                        + " for " + fn_shape_text(lead) + " " + what + "s.")
        w_at = c.operand(weights)
    # the grid: the axes kept, then those averaged over; each operand's strides go with its axes
    var dims = List[Int]()
    var kept = List[Int]()
    var order = List[Int]()
    for turn in range(2):  # small-loop(the axes kept, then the others)
        for k in range(rank):  # small-loop(the axes)
            if over[k] == (turn == 1):
                order.append(k)
                dims.append(lead[k])
                if turn == 0:
                    kept.append(lead[k])
    c.grid(lead)
    c.strides(0, lead)
    if w_at >= 0:
        c.strides(1, w_lead)
    var plain = c.ints.copy()
    for k in range(rank):  # small-loop(the axes)
        c.ints[RT_GRID + 1 + k] = Int32(dims[k])
        for which in range(1, 3):  # small-loop(the operands)
            c.ints[RT_GRID + 1 + RT_AXES * which + k] = plain[RT_GRID + 1 + RT_AXES * which + order[k]]
    var groups = product_of(kept)
    var count = product_of(lead) // groups
    var sums = c.more(fold_room(count, groups, RT_MEAN_WORDS))
    var size = 16 if rigid else 4
    var into = c.more(groups * size)
    c.send()
    if w_at >= 0:
        c.step[RT_WEIGHTS](product_of(w_lead), 4, StepInts(w_at))
        if c.refused() >= 0:
            raise Error("ValueError: `weights` must be non-negative.")
    var flag = 1 if rigid else 0
    var parts = (count + RT_FOLD - 1) // RT_FOLD
    c.step[RT_MEAN_PART](groups * parts, 64 * RT_FOLD, StepInts(at, w_at, 0, sums, count, flag))
    var one = c.summed(sums, parts, groups, RT_MEAN_WORDS)
    c.step[RT_MEAN_END](groups, 4000, StepInts(one, 0, 0, into, 0, flag))
    var tail: List[Int] = [4]
    if rigid:
        tail.append(4)
    return c.answer(name^, into, with_tail(kept, tail))


def align_of(a: FnArray, b: FnArray, weights: FnArray, sensitivity: Bool) raises -> List[ResultArray]:
    """The rotation R and the distance sqrt(sum w |a - R b|^2) it leaves least; the sensitivity matrix where asked for. One
    pair, or one of infinite weight, is aligned exactly and the others by the turn about it."""
    var n = a.dims[0] if a.rank() == 2 else 1
    var c = RotationCall()
    var a_at = c.operand(a)
    var b_at = c.operand(b)
    var w_at = -1
    if weights.given():
        if weights.rank() != 1:
            raise Error("ValueError: Expected `weights` to be 1 dimensional, got shape " + fn_shape_text(weights.dims) + ".")
        if weights.dims[0] != n:
            raise Error("ValueError: Expected `weights` to have number of values equal to number of input vectors, got "
                        + String(weights.dims[0]) + " values and " + String(n) + " vectors.")
        w_at = c.operand(weights)
    var sums = c.more(fold_room(n, 1, RT_ALIGN_WORDS))
    var into = c.more(RT_ALIGN_ANSWER)
    var first = c.more(4)
    c.send()
    var exact = 0 if n == 1 else -1
    var infinite = False
    if w_at >= 0:
        c.step[RT_WEIGHTS](n, 4, StepInts(w_at))
        if c.refused() >= 0:
            raise Error("ValueError: `weights` may not contain negative values")
        var lowest = c.word(RT_OWN)
        infinite = lowest != Int(RT_NO_ERROR)
        if infinite:
            if c.word(RT_LOCKED) != lowest + 1:
                raise Error("ValueError: Only one infinite weight is allowed")
            exact = lowest
    var parts = (n + RT_FOLD - 1) // RT_FOLD
    var fields = List[ResultArray]()
    if exact < 0:
        c.step[RT_ALIGN_PART](parts, 64 * RT_FOLD, StepInts(a_at, b_at, w_at, sums, n))
        var one = c.summed(sums, parts, 1, RT_ALIGN_WORDS)
        c.step[RT_ALIGN_END](1, 4000, StepInts(one, 0, 0, into, n))
        fields.append(c.answer("quat", into, [4]))
        fields.append(c.answer("rssd", into + 4, List[Int]()))
        if sensitivity:
            fields.append(c.answer("sensitivity", into + 5, [3, 3]))
        return fields^
    if sensitivity:
        raise Error("ValueError: Cannot return sensitivity matrix with an infinite weight or one vector pair")
    c.step[RT_ALIGN_FIRST](1, 1000, StepInts(a_at, b_at, 0, first, exact))
    if c.refused() >= 0:
        raise Error("ValueError: Cannot align zero length primary vectors")
    var best = first
    if n > 1:
        c.step[RT_ALIGN_TURN_PART](parts, 64 * RT_FOLD, StepInts(a_at, b_at, w_at, sums, n, first, exact))
        var one = c.summed(sums, parts, 1, 2)
        c.step[RT_ALIGN_TURN](1, 1000, StepInts(one, a_at, 0, into, 0, first, exact))
        best = into
    # (a single pair whose weight is finite counts in the distance; a pair of infinite weight does not)
    c.step[RT_REST_PART](parts, 64 * RT_FOLD, StepInts(a_at, b_at, w_at, sums, n, best, exact if infinite else -1))
    var one = c.summed(sums, parts, 1, 1)
    if c.there():  # (the root on the device too: its answer stays there)
        c.step[RT_ROOT](1, 16, StepInts(one, 0, 0, one))
        fields.append(c.answer("quat", best, [4]))
        fields.append(c.answer("rssd", one, List[Int]()))
        return fields^
    var square = c.held[0].words(one, 1)
    fields.append(c.answer("quat", best, [4]))
    var root: List[UInt64] = [dsqrt(square[0])]
    fields.append(words_field("rssd", List[Int](), root))
    return fields^


def spline_of(times: FnArray, rotations: FnArray) raises -> ResultArray:
    """`RotationSpline`'s fit: the coefficients (3, n - 1, 3) of the rotation vector from each rotation to the next, the cubic
    ones first (the fourth row of the reference's is 0). The rates at the inner times solve a block tridiagonal system
    whose right side has their squares: the reference's iteration, at most 10 turns, to 1e-9."""
    var n = times.dims[0]
    var rows = n - 2
    var c = RotationCall()
    var t_at = c.operand(times)
    var q_at = c.operand(rotations)
    var vectors = c.more(3 * (n - 1))
    var rates = c.more(3 * (n - 1))
    var first = c.more(3)
    var made = c.more(3 * max(rows, 1))
    var system = c.more(RT_ROW * max(rows, 1))
    var into = c.more(9 * (n - 1))
    c.send()
    c.step[RT_TIMES](n - 1, 4, StepInts(t_at))
    if c.refused() >= 0:
        raise Error("ValueError: Values in `times` must be in a strictly increasing order.")
    c.step[RT_SPLINE_START](n - 1, 400, StepInts(t_at, q_at, vectors, rates))
    c.step[RT_SPLINE_START](1, 400, StepInts(t_at, q_at, made, first))  # (the first rate, which the turns do not change)
    if rows > 0:
        var top = 1
        while 2 * top <= rows:  # small-loop(the greatest power of two in the rows)
            top *= 2
        for _ in range(_SPLINE_TURNS):  # driver-loop: over the turns of the spline's iteration
            c.step[RT_SPLINE_SYSTEM](rows, 1500, StepInts(t_at, vectors, rates, system, n, first))
            var far = 1
            while far < top:  # driver-loop: over the rounds of the cyclic reduction
                c.step[RT_SPLINE_FORWARD](rows // (2 * far), 800,StepInts(0, 0, 0, system, rows, far))
                far *= 2
            while far >= 1:  # driver-loop: over its rounds back
                c.step[RT_SPLINE_BACK]((rows - far) // (2 * far) + 1, 200, StepInts(0, 0, made, system, rows, far))
                far = far // 2
            c.step[RT_CLEAR](1, 1, StepInts())
            c.step[RT_SPLINE_MOVED](3 * rows, 8, StepInts(0, 0, made, rates))
            if c.word(RT_LOCKED) == 0:
                break
    c.step[RT_SPLINE_COEFFICIENTS](n - 1, 400, StepInts(t_at, vectors, rates, into, n, first))
    return c.answer("coeff", into, [3, n - 1, 3])
