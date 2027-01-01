# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The run of signal/samples_cells.mojo and signal/more_cells.mojo on a column (lanes w752, w752b, 2026-12-23):
`samples_run[OP, T, WORDS, DEVICE]` writes the elements of one answer, each the cell's first WORDS words, as T (uint32:
rounded once to float32; uint64: float64; int64: the word as it is, a whole number). SPLIT puts the second words in an
array of their own (`second`) instead of beside the first. On the GPU one upload of the operands, one launch of one thread
an element, one download; on the host the elements split over the cores by their cost.

CARE: once per answer; the operation is a compile-time parameter chosen before the launch. No state (the context is
signal/device/sig_device.mojo's slot).

ON THE DEVICE (lane w890; a GPU column only): an operand lent where it lies is read there (`SampleTables.lend_a`, `lend_b`:
float32 words widened by one launch, float64 words as they are), and `there` says that the answers' addresses are device
memory, which the launch writes. A call of host arrays pays one Bool test an answer."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import D64, dcanon, dfrom_f32, dto_f32, dw
from core.device_lent import device_answer_end, device_view, device_words_copy, lent_home_counted
from core.device_room import device_room
from core.fn_entry_kit import FN_F32, FN_F64, FN_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from core.transfer import transfer_download_list, transfer_upload_list
from signal.design import words_dw
from signal.design_words import CW, DW
from signal.device.sig_device import SIG_TPB, _SIG_DEVCTX_SLOT
from signal.more_cells import (
    BLOCK_FORCED, BLOCK_RESPONSE, BLOCK_STEPS, MC_FIRST, MC_STATE_RESPONSE, carried_state, forced_block, more_cell,
    simulate_block, state_response,
)
from signal.samples_cells import SIntPtr, sample_cell

#: The operations of a task below which the host does not look for a second core
comptime SA_HOST_CHUNK_WORK = 32768


struct SampleTables(Movable):
    """The operands of a call (signal/samples_cells.mojo); none is empty, so that each has an address. A call of several
    runs over the same samples sets `holds_a` / `holds_b` and does not change that list afterwards: a device run then
    uploads it once and the later runs read the same buffer."""
    var a: List[UInt64]
    var b: List[UInt64]
    var c: List[UInt64]
    var q: List[Int64]
    var holds_a: Bool
    var holds_b: Bool
    #: a and b on the device: at most one buffer each
    var on_a: List[DeviceBuffer[DType.uint64]]
    var on_b: List[DeviceBuffer[DType.uint64]]
    #: lane w910a: c, made on the device (`carry_run`) or lent there whole (`lend_c_words`); empty: the list `c`
    var on_c: List[DeviceBuffer[DType.uint64]]
    #: lane w890: the addresses the runs write are device memory
    var there: Bool
    #: lane w910: a was lent (`lend_a`): the list `a` does not hold the samples
    var lent_a: Bool
    #: lane w1277: words of c that are LENT ON THE DEVICE (`lend_c`), three Ints each: the word's place in c, the device address of
    #: the number that is its value, and that number's member dtype (float32 or float64). Empty for every other call
    var c_lent: List[Int]

    def __init__(out self, var a: List[UInt64], var b: List[UInt64], var c: List[UInt64], var q: List[Int64],
                 holds_a: Bool = False, holds_b: Bool = False):
        self.a = a^
        self.b = b^
        self.c = c^
        self.q = q^
        self.holds_a = holds_a
        self.holds_b = holds_b
        self.on_a = List[DeviceBuffer[DType.uint64]]()
        self.on_b = List[DeviceBuffer[DType.uint64]]()
        self.on_c = List[DeviceBuffer[DType.uint64]]()
        self.there = False
        self.lent_a = False
        self.c_lent = List[Int]()
        if len(self.a) == 0:
            self.a.append(0)
        if len(self.b) == 0:
            self.b.append(0)
        if len(self.c) == 0:
            self.c.append(0)
        if len(self.q) == 0:
            self.q.append(0)

    def lend_a(mut self, address: Int, count: Int, dtype: Int) raises:
        """a, `count` numbers of member dtype `dtype` (float32 or float64) lent at device `address`, kept for every run of
        these tables."""
        self.on_a.append(wide_words(address, count, dtype))
        self.holds_a = True
        self.lent_a = True

    def lend_b(mut self, address: Int, count: Int, dtype: Int) raises:
        """`lend_a` for b."""
        self.on_b.append(wide_words(address, count, dtype))
        self.holds_b = True

    def lend_c(mut self, place: Int, address: Int, dtype: Int):
        """Lane w1277: word `place` of c is the number of member dtype `dtype` at device `address` (a value of the call lent on the
        device, core/function_call.mojo A VALUE LENT ON THE DEVICE, or a system's gain made there): each device run lays it into its
        table there (`samples_run`); the list `c` keeps a stand-in at that place, which no run reads."""
        self.c_lent.append(place)
        self.c_lent.append(address)
        self.c_lent.append(dtype)

    def lend_c_words(mut self, address: Int, count: Int) raises:
        """Lane w1281: c is the `count` float64 words at device `address`, and the list `c` is not read."""
        self.on_c.append(wide_words(address, count, FN_F64))


def wide_kernel(src: MutPointer[Float32, MutAnyOrigin], dst: DW, count: Int64):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(count):
        dst.unsafe_store(i, dfrom_f32(src.unsafe_load(i)))


def wide_words(address: Int, count: Int, dtype: Int) raises -> DeviceBuffer[DType.uint64]:
    """`samples_words` of an array on the device: float32 words widened exactly by one launch, float64 words as they lie."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:  # (no launch is compiled in a CPU library, whichever entry lends)
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
        if dtype == FN_F64:
            return device_view[DType.uint64](ctx, address, count)
        var made = ctx.enqueue_create_buffer[DType.uint64](max(count, 1))
        var src = device_view[DType.float32](ctx, address, count)
        ctx.enqueue_function[wide_kernel](
            src.unsafe_ptr(), made.unsafe_ptr(), Int64(count),
            grid_dim=((count + SIG_TPB - 1) // SIG_TPB, 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
        _ = src^  # a view: the lender owns the words the launch reads
        return made^


def few_words(address: Int, count: Int, dtype: Int) raises -> List[UInt64]:
    """`count` numbers of an array lent on the device, on the host as float64 words: the one input row, or the number, a host
    step reads. Waits. Counted: a session's record says that the array came home (core/device_lent.mojo `lent_home_counted`)."""
    lent_home_counted()
    var words = wide_words(address, count, dtype)
    var here = transfer_download_list(process_ctx[_SIG_DEVCTX_SLOT](), words, count)
    _ = words^  # read by the copy above, which is done
    return here^


def samples_words[T: DType](address: Int, n: Int) -> List[UInt64]:
    """n values of type T, borrowed, as float64 words, over the host's cores."""
    var words = List[UInt64](length=n, fill=0)
    var src = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=address)
    var tasks = max(1, min(n // 65536, 64))
    var chunk = (n + tasks - 1) // tasks

    def part(t: Int) {mut words, imm src, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's words
            words[i] = dw(src[unsafe_offset=i].cast[DType.float64]())

    host_parallelize(part, tasks, 2 * n)
    return words^


def window_table(h: List[Float64]) -> List[UInt64]:
    """SA_SAVGOL's table b of one filter h, read backwards (a convolution): a row for each place of the window, which only
    EDGE_FIT reads, then the row the cell reads at every other point."""
    var w = len(h)
    var rows = List[UInt64](length=(w + 1) * w, fill=0)
    for j in range(w):  # small-loop(the filter)
        rows[w * w + j] = dw(h[w - 1 - j])
    return rows^


@always_inline
def _word[T: DType](w: D64) -> Scalar[T]:
    comptime if T == DType.uint32:
        return bitcast[DType.uint32](dto_f32(dcanon(w))).cast[T]()
    elif T == DType.int64 or T == DType.int32 or T == DType.int8:
        return w.cast[T]()
    else:
        return dcanon(w).cast[T]()


@always_inline
def _cell[OP: Int](e: Int, a: DW, b: DW, c: DW, q: SIntPtr) -> CW:
    comptime if OP >= MC_FIRST:
        return more_cell[OP](e, a, b, c, q)
    else:
        return sample_cell[OP](e, a, b, c, q)


@always_inline
def _store[OP: Int, T: DType, WORDS: Int, SPLIT: Bool](e: Int, a: DW, b: DW, c: DW, q: SIntPtr,
                                                       dst: MutPointer[Scalar[T], MutAnyOrigin],
                                                       second: MutPointer[Scalar[T], MutAnyOrigin]):
    var v = _cell[OP](e, a, b, c, q)
    comptime if SPLIT:
        dst.unsafe_store(e, _word[T](v.re))
        second.unsafe_store(e, _word[T](v.im))
    else:
        dst.unsafe_store(WORDS * e, _word[T](v.re))
        comptime if WORDS == 2:
            dst.unsafe_store(2 * e + 1, _word[T](v.im))


def samples_kernel[OP: Int, T: DType, WORDS: Int, SPLIT: Bool](a: DW, b: DW, c: DW, q: SIntPtr,
                                                               dst: MutPointer[Scalar[T], MutAnyOrigin], total: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e < Int(total):
        _store[OP, T, WORDS, SPLIT](e, a, b, c, q, dst, dst.unsafe_offset(Int(total)))


def samples_run[OP: Int, T: DType, WORDS: Int, DEVICE: Bool, SPLIT: Bool = False](
    mut t: SampleTables, total: Int, work: Int, dst: Int, second: Int = 0
) raises:
    """`total` elements at `dst` (WORDS words each; SPLIT: one at `dst`, one at `second`); `work`: the scalar operations
    of one element, for the host's split."""
    comptime assert not SPLIT or WORDS == 2, "signal/samples_run.mojo: SPLIT is for two words"
    if total == 0:
        return
    comptime if OP == MC_STATE_RESPONSE:  # an element that holds words of its own, 4 for each of the system's q[0] states
        comptime assert T == DType.uint64 and WORDS == 2 and not SPLIT, "signal/samples_run.mojo: a response is two words"
        # (a response's operands are a system's few numbers: never lent on the device)
        blocks_run[BLOCK_RESPONSE, True, DEVICE](t, total, work, dst, 2 * total, room=4 * Int(t.q[0]))
    elif DEVICE:
        var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
        if len(t.on_a) == 0:
            t.on_a.append(transfer_upload_list[DType.uint64](ctx, t.a, len(t.a), len(t.a)))
        if len(t.on_b) == 0:
            t.on_b.append(transfer_upload_list[DType.uint64](ctx, t.b, len(t.b), len(t.b)))
        var held_c = len(t.on_c) > 0
        if not held_c:
            t.on_c.append(transfer_upload_list[DType.uint64](ctx, t.c, len(t.c), len(t.c)))
        for k in range(0, len(t.c_lent), 3):  # small-loop(the words lent on the device: none for every other call)
            # lane w1277: the lent number in its word of the table, on the device, before the run's launch (one queue: no
            # wait); a float32 widened by `wide_kernel`, as every lent array of this family is
            var word = t.on_c[0].create_sub_buffer[DType.uint64](t.c_lent[k], 1)
            if t.c_lent[k + 2] == FN_F64:
                var lent_wide = device_view[DType.uint64](ctx, t.c_lent[k + 1], 1)
                ctx.enqueue_copy(dst_buf=word, src_buf=lent_wide)
                _ = lent_wide^  # a view: the call owns the word the copy reads
            else:
                var lent_word = device_view[DType.float32](ctx, t.c_lent[k + 1], 1)
                ctx.enqueue_function[wide_kernel](
                    lent_word.unsafe_ptr(), word.unsafe_ptr(), Int64(1), grid_dim=(1, 1, 1), block_dim=(SIG_TPB, 1, 1),
                )
                _ = lent_word^  # a view: the session owns the word the launch reads
            _ = word^  # a part of c, which the run's launch reads below
        var qb = transfer_upload_list[DType.int64](ctx, t.q, len(t.q), len(t.q))
        var made: DeviceBuffer[T]
        if t.there and not SPLIT:
            made = device_view[T](ctx, dst, WORDS * total)  # the answer's own words
        else:
            made = ctx.enqueue_create_buffer[T](WORDS * total)
        var ap: DW = t.on_a[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var bp: DW = t.on_b[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var cp: DW = t.on_c[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[samples_kernel[OP, T, WORDS, SPLIT]](
            ap, bp, cp, qb.unsafe_ptr(), made.unsafe_ptr(), Int64(total),
            grid_dim=((total + SIG_TPB - 1) // SIG_TPB, 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
        comptime kind = FN_F32 if T == DType.uint32 else (FN_F64 if T == DType.uint64 else FN_I64)
        comptime if SPLIT:
            var one = made.create_sub_buffer[T](0, total)
            var two = made.create_sub_buffer[T](total, total)
            if t.there:
                var first_view = device_view[T](ctx, dst, total)
                var second_view = device_view[T](ctx, second, total)
                ctx.enqueue_copy(dst_buf=first_view, src_buf=one)
                ctx.enqueue_copy(dst_buf=second_view, src_buf=two)
                device_answer_end(ctx, dst, total, kind, False)
                device_answer_end(ctx, second, total, kind)
                _ = first_view^  # written by the copies above
                _ = second_view^
            else:
                ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=dst), src_buf=one)
                ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=second),
                                 src_buf=two)
                ctx.synchronize()
            _ = one^  # read by the copies above
            _ = two^
        else:
            if t.there:
                device_answer_end(ctx, dst, WORDS * total, kind)
            else:
                ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=dst), src_buf=made)
                ctx.synchronize()
        if not t.holds_a:  # read by the launch above, which is done
            t.on_a.clear()
        if not t.holds_b:
            t.on_b.clear()
        if not held_c:
            t.on_c.clear()
        _ = qb^  # read by the launch above
        _ = made^
    else:
        var a = words_dw(t.a)
        var b = words_dw(t.b)
        var c = words_dw(t.c)
        var q = t.q.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var d = MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=dst)
        var d2 = MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=second if SPLIT else dst)
        var chunk = max(1, SA_HOST_CHUNK_WORK // max(work, 1))

        def task(k: Int) {imm a, imm b, imm c, imm q, imm d, imm d2, imm chunk, imm total}:
            for e in range(k * chunk, min((k + 1) * chunk, total)):  # parallel: this task's elements
                _store[OP, T, WORDS, SPLIT](e, a, b, c, q, d, d2)

        host_parallelize(task, (total + chunk - 1) // chunk, total * max(work, 1))


#: the words of their own the items of one launch hold at most, together (256 MB): a call of more goes in ranges
comptime BLOCK_ROOM_WORDS = 33554432


@always_inline
def _block[WHAT: Int, WIDE: Bool](e: Int, a: DW, b: DW, c: DW, q: SIntPtr, dst: DW, states: DW, own: DW):
    comptime if WHAT == BLOCK_FORCED:
        forced_block[WIDE](e, a, b, q, dst, own)
    elif WHAT == BLOCK_STEPS:
        simulate_block[WIDE](e, a, b, c, q, dst, states, own)
    else:
        comptime assert WHAT == BLOCK_RESPONSE, "signal/samples_run.mojo: unknown item"
        var h = state_response(e, a, c, q, own)
        dst.unsafe_store(2 * e, dcanon(h.re))
        dst.unsafe_store(2 * e + 1, dcanon(h.im))


def blocks_kernel[WHAT: Int, WIDE: Bool](a: DW, b: DW, c: DW, q: SIntPtr, dst: DW, first: Int64, held: Int64, room: Int64,
                                         start: Int64, count: Int64):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        _block[WHAT, WIDE](Int(start) + t, a, b, c, q, dst, dst.unsafe_offset(Int(first)), dst.unsafe_offset(Int(held) + t * Int(room)))


def blocks_run[WHAT: Int, WIDE: Bool, DEVICE: Bool](
    mut t: SampleTables, blocks: Int, work: Int, dst: Int, first: Int, states: Int = 0, rest: Int = 0, room: Int = 0
) raises:
    """The blocks of a simulation (signal/more_cells.mojo), one thread or host item a block: BLOCK_FORCED their last states
    from rest, `first` words at `dst`; BLOCK_STEPS every step's outputs, `first` words at `dst`, and its states, `rest`
    words at `states` (0: not asked); or BLOCK_RESPONSE a system's frequency response, an item a point, two words each at
    `dst`. `work`: the scalar operations of an item; `room`: the words of its own an item holds (WIDE and BLOCK_RESPONSE,
    else 0). One launch (more only past BLOCK_ROOM_WORDS), one wait."""
    if blocks == 0:
        return
    var span = blocks if room == 0 else min(blocks, max(BLOCK_ROOM_WORDS // room, SIG_TPB))
    comptime if DEVICE:
        var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
        if len(t.on_a) == 0:
            t.on_a.append(transfer_upload_list[DType.uint64](ctx, t.a, len(t.a), len(t.a)))
        if len(t.on_b) == 0:
            t.on_b.append(transfer_upload_list[DType.uint64](ctx, t.b, len(t.b), len(t.b)))
        var held_c = len(t.on_c) > 0
        if not held_c:
            t.on_c.append(transfer_upload_list[DType.uint64](ctx, t.c, len(t.c), len(t.c)))
        var cp: DW = t.on_c[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var qb = transfer_upload_list[DType.int64](ctx, t.q, len(t.q), len(t.q))
        if room > 0:  # (lane w1377: fewer items a range where the device has less free; an item writes its own words alone)
            span = min(span, max(device_room(ctx, span * room, 8) // room, SIG_TPB))
        var made = ctx.enqueue_create_buffer[DType.uint64](first + rest + span * room)  # the answers, then the items' own words
        var ap: DW = t.on_a[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var bp: DW = t.on_b[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var start = 0
        while start < blocks:  # driver-loop: over the ranges of the items (one unless their own words are huge)
            var count = min(span, blocks - start)
            ctx.enqueue_function[blocks_kernel[WHAT, WIDE]](
                ap, bp, cp, qb.unsafe_ptr(), made.unsafe_ptr(), Int64(first), Int64(first + rest), Int64(room),
                Int64(start), Int64(count),
                grid_dim=((count + SIG_TPB - 1) // SIG_TPB, 1, 1), block_dim=(SIG_TPB, 1, 1),
            )
            start += count
        var one = made.create_sub_buffer[DType.uint64](0, max(first, 1))
        var two = made.create_sub_buffer[DType.uint64](first if rest > 0 else 0, max(rest, 1))
        if t.there:  # lane w910: into the answers' own words on the device
            device_words_copy(ctx, dst, Int(one.unsafe_ptr()), first, FN_F64)
            device_words_copy(ctx, states, Int(two.unsafe_ptr()), rest, FN_F64)
            if first + rest == 0:  # (a copy waits; a run of no answer has none)
                ctx.synchronize()
        else:
            if first > 0:
                ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst), src_buf=one)
            if rest > 0:
                ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=states), src_buf=two)
            ctx.synchronize()
        _ = one^  # read by the copies above
        _ = two^
        if not t.holds_a:  # read by the launch above, which is done
            t.on_a.clear()
        if not t.holds_b:
            t.on_b.clear()
        if not held_c:
            t.on_c.clear()
        _ = qb^  # read by the launch above
        _ = made^
    else:
        var a = words_dw(t.a)
        var b = words_dw(t.b)
        var c = words_dw(t.c)
        var q = t.q.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var d = DW(unsafe_from_address=dst if first > 0 else states)
        var s = DW(unsafe_from_address=states if rest > 0 else dst)
        var held = List[UInt64](length=span * room, fill=0)  # the items' own words (none: an empty list)
        var own = words_dw(held)
        var start = 0
        while start < blocks:  # driver-loop: over the ranges of the items (one unless their own words are huge)
            var count = min(span, blocks - start)

            def task(k: Int) {imm a, imm b, imm c, imm q, imm d, imm s, imm own, imm room, imm start}:
                _block[WHAT, WIDE](start + k, a, b, c, q, d, s, own.unsafe_offset(k * room))

            host_parallelize(task, count, count * max(work, 1))
            start += count
        _ = len(held)  # written and read through its address above


def carry_kernel(p: DW, f: DW, dst: DW, s: Int64, reach: Int64, total: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e < Int(total):
        dst.unsafe_store(e, carried_state(e, p, f, Int(s), Int(reach)))


def carry_run[DEVICE: Bool](mut t: SampleTables, var powers: List[UInt64], s: Int, blocks: Int, first: List[UInt64],
                            wide: Bool, work: Int, there: Int = 0, steps_there: Int = 0) raises:
    """Gives a simulation's tables (all but c set) the first states of its blocks 0 .. `blocks`, s states a row, as c, on the
    column (lane w910a: they passed through the host). `first`: block 0's; every other block's own part is the states of
    the block before it from rest (BLOCK_FORCED, `work` operations a block, `wide` as `blocks_run`'s WIDE). Then the scan:
    `powers` holds the system's s x s power over 1, 2, 4 .. blocks, as many as reach `blocks`, and each is one step over
    all the rows (`carried_state`), an element a thread. One upload of the powers, no download, the scan's launches queued
    together. `there` (lane w1281): block 0's states and, behind them, the `steps_there` powers lie at this device address, and
    the two lists are empty."""
    var rows = blocks + 1
    var total = rows * s
    var steps = len(powers) // (s * s) if there == 0 else steps_there
    comptime if DEVICE:
        var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
        var now = ctx.enqueue_create_buffer[DType.uint64](total)
        var then = ctx.enqueue_create_buffer[DType.uint64](total)
        t.there = True
        _forced_into[DEVICE](t, s, blocks, wide, work, Int(now.unsafe_ptr()) + 8 * s)
        t.there = False
        var head = now.create_sub_buffer[DType.uint64](0, s)
        var pb: DeviceBuffer[DType.uint64]
        if there != 0:
            var given = device_view[DType.uint64](ctx, there, s)
            ctx.enqueue_copy(dst_buf=head, src_buf=given)
            _ = given^  # a view: the caller owns the words the copy reads
            pb = device_view[DType.uint64](ctx, there + 8 * s, steps * s * s)
        else:
            ctx.enqueue_copy(dst_buf=head, src_ptr=first.unsafe_ptr())
            pb = transfer_upload_list[DType.uint64](ctx, powers, len(powers), len(powers))
        var pd: DW = pb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()  # (the host branch's `pp` is the list's own)
        for k in range(steps):  # driver-loop: over the doublings of the reach (each reads the rows of the last)
            ctx.enqueue_function[carry_kernel](
                pd.unsafe_offset(k * s * s), now.unsafe_ptr(), then.unsafe_ptr(), Int64(s), Int64(1 << k), Int64(total),
                grid_dim=((total + SIG_TPB - 1) // SIG_TPB, 1, 1), block_dim=(SIG_TPB, 1, 1),
            )
            swap(now, then)
        ctx.synchronize()
        _ = len(first)  # read by the copy above, which is done
        _ = head^
        _ = pb^
        _ = then^
        t.on_c.append(now^)
    else:
        var now = List[UInt64](unsafe_uninit_length=total)
        var then = List[UInt64](unsafe_uninit_length=total)
        for i in range(s):  # small-loop(a system's states)
            now[i] = first[i]
        _forced_into[DEVICE](t, s, blocks, wide, work, Int(now.unsafe_ptr()) + 8 * s)
        var pp = words_dw(powers)
        for k in range(steps):  # driver-loop: over the doublings of the reach (each reads the rows of the last)
            var f = words_dw(now)
            var dst = words_dw(then)
            var p = pp.unsafe_offset(k * s * s)
            var reach = 1 << k

            def row(b: Int) {imm p, imm f, imm dst, imm s, imm reach}:
                for e in range(b * s, (b + 1) * s):  # parallel: this row's states
                    dst.unsafe_store(e, carried_state(e, p, f, s, reach))

            host_parallelize(row, rows, 2 * total * s)
            swap(now, then)
        _ = len(powers)  # read through its address above
        swap(t.c, now)


def _forced_into[DEVICE: Bool](mut t: SampleTables, s: Int, blocks: Int, wide: Bool, work: Int, dst: Int) raises:
    """Every block's last states from rest at `dst`."""
    if wide:
        blocks_run[BLOCK_FORCED, True, DEVICE](t, blocks, work, dst, blocks * s, room=2 * s)
    else:
        blocks_run[BLOCK_FORCED, False, DEVICE](t, blocks, work, dst, blocks * s)


def samples_on(address: Int, count: Int, dtype: Int, there: Bool, words: List[UInt64]) raises -> DeviceBuffer[DType.uint64]:
    """The `count` samples of a GPU's call as float64 words on the device: the lent ones, or the one upload of `words`."""
    if there:
        return wide_words(address, count, dtype)
    return transfer_upload_list[DType.uint64](process_ctx[_SIG_DEVCTX_SLOT](), words, count, count)


def samples_room(count: Int) raises -> DeviceBuffer[DType.uint64]:
    """`count` words on the device that one run writes and the next reads."""
    return process_ctx[_SIG_DEVCTX_SLOT]().enqueue_create_buffer[DType.uint64](max(count, 1))


def samples_down(words: DeviceBuffer[DType.uint64], address: Int) raises:
    """The whole of `words` to host `address`, enqueued: there after the call's next wait, until which both live."""
    process_ctx[_SIG_DEVCTX_SLOT]().enqueue_copy(
        dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address), src_buf=words)


def samples_kept[OP: Int](mut t: SampleTables, total: Int, work: Int) raises -> DeviceBuffer[DType.uint64]:
    """A GPU run's elements, one word each, left on the device for the run that reads them next (lane w910a)."""
    var made = samples_room(total)
    t.there = True
    samples_run[OP, DType.uint64, 1, True](t, total, work, Int(made.unsafe_ptr()))
    return made^


def samples_list[OP: Int, WORDS: Int, DEVICE: Bool](mut t: SampleTables, total: Int, work: Int) raises -> List[UInt64]:
    """The elements as float64 words in a list, for an answer another step reads."""
    var made = List[UInt64](length=max(WORDS * total, 1), fill=0)
    samples_run[OP, DType.uint64, WORDS, DEVICE](t, total, work, Int(made.unsafe_ptr()))
    _ = len(made)  # written through its address above
    return made^
