# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL OF group_columns OR sparse_jacobian ON ITS COLUMN: differentiate/sparse_body.mojo's cells, split over the host's cores or launched. On a GPU
an array a session lends is read where it lies, and the answers of such a call stay there.

THE GROUPS (sparse_body.mojo's definition) on the host: differentiate/sparse_host.mojo. ON THE DEVICE a launch over the rows leaves the widest one's reach
and the fullest one's count, two words that come home, and a band is one launch more. For any other pattern every column is a thread and the launch is
repeated, GC_PASSES at a time, until the word it leaves says that none waits: as many passes as the longest chain of columns each of which meets
the next and stands before it in the mixed order. No state."""
from std.atomic import Atomic
from std.math import ceildiv
from core.device_lent import answer_land, answer_words, lent_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.launch_words import launch_tid
from core.lent_operand import words_up
from core.member_dtypes import MEMBER_F64, MEMBER_I32
from core.session_context import sequence_ctx
from core.transfer import transfer_upload_list
from differentiate.call import DqArray
from differentiate.sparse_body import SJ_D, SJ_LEN, SJ_M, SJ_MARKS, SJ_N, SJ_SLOTS, SJ_WORDS, gc_cell, gc_given, gc_packed, gc_row, sj_line, sj_lost, sj_sweep
from differentiate.sparse_host import gc_groups_host, gc_packed_host
from differentiate.words import PF, PI, PW
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.words import opt_range

comptime _TPB = 64
#: the passes of the colouring between two reads of its word
comptime GC_PASSES = 8


struct SjCall(Movable):
    """One call: its sizes, the caller's arrays (`pattern` and `given` are 32-bit ones) and the answers' addresses."""
    var p: List[Int32]
    var pattern: DqArray
    var given: DqArray    # the groups, where the caller gave them
    var x: DqArray
    var args: DqArray
    var numbers: List[UInt64]  # the program; empty: group_columns
    var work: Int
    var groups: Int
    var fun: Int
    var jac: Int
    var there: Bool

    def __init__(out self, m: Int, n: Int, pattern: DqArray, given: DqArray):
        self.p = List[Int32](length=SJ_LEN, fill=Int32(0))
        self.p[SJ_M] = Int32(m)
        self.p[SJ_N] = Int32(n)
        self.p[SJ_WORDS] = Int32(sj_line(m))
        self.p[SJ_MARKS] = Int32(sj_line(n + 1))
        self.pattern = pattern.copy()
        self.given = given.copy()
        self.x = DqArray(0, 0, 0)
        self.args = DqArray(0, 0, 0)
        self.numbers = List[UInt64]()
        self.work = 0
        self.groups = 0
        self.fun = 0
        self.jac = 0
        self.there = pattern.lent != 0 or given.lent != 0

    def programmed(mut self, d: Int, slots: Int, x: DqArray, args: DqArray, var numbers: List[UInt64], work: Int):
        """sparse_jacobian's part."""
        self.p[SJ_D] = Int32(d)
        self.p[SJ_SLOTS] = Int32(slots)
        self.x = x.copy()
        self.args = args.copy()
        self.numbers = numbers^
        self.work = work
        self.there = self.there or x.lent != 0 or args.lent != 0

    def says(self, w: Int) -> Int:
        return Int(self.p[w])


# ================================================================================================ the host


def sj_run_host(call: SjCall):
    """The call on the CPU library; the answers are written in place."""
    var m = call.says(SJ_M)
    var n = call.says(SJ_N)
    var words = call.says(SJ_WORDS)
    var held = List[Int32](length=n * words, fill=Int32(0))
    var spec = PI(unsafe_from_address=Int(call.p.unsafe_ptr()))
    var bits = PI(unsafe_from_address=Int(held.unsafe_ptr()))
    var pattern = PF(unsafe_from_address=call.pattern.at)
    var groups = PI(unsafe_from_address=call.groups)
    gc_packed_host(spec, pattern, bits)
    if call.given.words > 0:
        var given = PI(unsafe_from_address=call.given.at)
        var tasks = max(host_predict_task_count_work(n, n * n * words), 1)
        var chunk = host_predict_chunk(n, tasks)

        def checked(t: Int) {imm spec, imm bits, imm given, imm groups, imm n, imm chunk}:
            for j in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's columns)
                gc_given(j, spec, bits, given, groups)

        host_parallelize(checked, tasks, n * n * words)
    else:
        _ = gc_groups_host(spec, pattern, bits, groups)
    if len(call.numbers) > 0:
        var slots = call.says(SJ_SLOTS)
        var spare = List[UInt64](length=1, fill=UInt64(0))  # what stands for args where there are none
        var plan = PW(unsafe_from_address=Int(call.numbers.unsafe_ptr()))
        var x = PW(unsafe_from_address=call.x.at)
        var args = PW(unsafe_from_address=call.args.at if call.args.words > 0 else Int(spare.unsafe_ptr()))
        var fun = PW(unsafe_from_address=call.fun)
        var jac = PW(unsafe_from_address=call.jac)
        var tasks = max(host_predict_task_count_work(n, n * 3 * call.work), 1)
        var chunk = host_predict_chunk(n, tasks)

        def swept(t: Int) {imm spec, imm plan, imm x, imm args, imm pattern, imm groups, imm fun, imm jac, imm slots, imm n, imm chunk}:
            var own = List[UInt64](unsafe_uninit_length=2 * slots)
            var ws = PW(unsafe_from_address=Int(own.unsafe_ptr()))
            for g in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's groups)
                sj_sweep(g, spec, plan, x, args, pattern, groups, fun, jac, ws)
            _ = len(own)

        host_parallelize(swept, tasks, n * 3 * call.work)
        if call.given.words > 0:
            var marked = max(host_predict_task_count_work(m, m * n), 1)
            var lines = host_predict_chunk(m, marked)

            def lost(t: Int) {imm groups, imm jac, imm m, imm n, imm lines}:
                for e in range(t * lines * n, min((t + 1) * lines, m) * n):  # native data loop (this task's rows)
                    sj_lost(e, n, groups, jac)

            host_parallelize(lost, marked, m * n)
        _ = len(spare)
    _ = len(held)  # each read through its address above
    _ = len(call.p)
    _ = len(call.numbers)


# ================================================================================================ the device


def gc_packed_kernel(spec: PI, pattern: PF, bits: PI, count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    gc_packed(t, spec, pattern, bits)


def gc_begin_kernel(groups: PI, n: Int32):
    var j = launch_tid()
    if j >= Int(n):
        return
    groups[unsafe_offset=j] = Int32(-1)


def gc_row_kernel(pattern: PF, n: Int32, flag: PI, m: Int32):
    """`flag`: the widest row's reach and the fullest row's count."""
    var i = launch_tid()
    if i >= Int(m):
        return
    var wide = 0
    var full = 0
    gc_row(i, Int(n), pattern, wide, full)
    _ = Atomic.max(flag, Int32(wide))
    _ = Atomic.max(flag.unsafe_offset(1), Int32(full))


def gc_band_kernel(groups: PI, n: Int32, band: Int32):
    var j = launch_tid()
    if j >= Int(n):
        return
    groups[unsafe_offset=j] = Int32(j) % band


def gc_kernel(spec: PI, bits: PI, groups: PI, marks: PI, flag: PI, pass_: Int32):
    """`flag`: the number of the last pass that left a column waiting (every thread that writes it writes the same one), and the groups so far."""
    var j = launch_tid()
    if j >= Int(spec[unsafe_offset=SJ_N]):
        return
    if groups[unsafe_offset=j] >= Int32(0):
        return  # (settled in a pass before, and counted there)
    if gc_cell(j, spec, bits, groups, marks.unsafe_offset(j * Int(spec[unsafe_offset=SJ_MARKS]))):
        _ = Atomic.max(flag.unsafe_offset(1), groups[unsafe_offset=j] + Int32(1))
    else:
        flag[unsafe_offset=0] = pass_


def gc_given_kernel(spec: PI, bits: PI, given: PI, groups: PI):
    var j = launch_tid()
    if j >= Int(spec[unsafe_offset=SJ_N]):
        return
    gc_given(j, spec, bits, given, groups)


def sj_sweep_kernel(spec: PI, plan: PW, x: PW, args: PW, pattern: PF, groups: PI, fun: PW, jac: PW, ws: PW, first: Int64, count: Int64):
    """Group first + t on thread t, its workspace slice t."""
    var t = launch_tid()
    if t >= Int(count):
        return
    sj_sweep(Int(first) + t, spec, plan, x, args, pattern, groups, fun, jac, ws.unsafe_offset(2 * t * Int(spec[unsafe_offset=SJ_SLOTS])))


def sj_lost_kernel(groups: PI, jac: PW, n: Int32, count: Int64):
    var t = launch_tid()
    if t >= Int(count):
        return
    sj_lost(t, Int(n), groups, jac)


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), _TPB)


def _grouped(ctx: DeviceContext, m: Int, n: Int, each: Int, mut spec: DeviceBuffer[DType.int32], mut pattern: DeviceBuffer[DType.float32],
             mut bits: DeviceBuffer[DType.int32], mut groups: DeviceBuffer[DType.int32]) raises:
    """Each column's group (module note)."""
    var home = List[Int32](length=2, fill=Int32(0))
    var reach = transfer_upload_list[DType.int32](ctx, home, 2, 2)
    ctx.enqueue_function[gc_row_kernel](
        pattern.unsafe_ptr(), Int32(n), reach.unsafe_ptr(), Int32(m), grid_dim=(_grid(m), 1, 1), block_dim=(_TPB, 1, 1))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=reach)
    ctx.synchronize()
    var band = max(Int(home[0]), 1)
    var fullest = Int(home[1])
    _ = reach^
    _ = len(home)
    if band > max(fullest, 1) and _colours(ctx, n, each, spec, bits, groups) <= band:
        return
    ctx.enqueue_function[gc_band_kernel](
        groups.unsafe_ptr(), Int32(n), Int32(band), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))


def _colours(ctx: DeviceContext, n: Int, each: Int, mut spec: DeviceBuffer[DType.int32], mut bits: DeviceBuffer[DType.int32],
             mut groups: DeviceBuffer[DType.int32]) raises -> Int:
    """The greedy colouring (module note); how many groups it took."""
    var marks = ctx.enqueue_create_buffer[DType.int32](n * each)
    var home = List[Int32](length=2, fill=Int32(0))
    var flag = transfer_upload_list[DType.int32](ctx, home, 2, 2)
    ctx.enqueue_function[gc_begin_kernel](groups.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
    var made = 0
    while True:  # driver-loop: over the chain of columns that wait for each other
        for _ in range(GC_PASSES):  # driver-loop: over the passes between two reads
            made += 1
            ctx.enqueue_function[gc_kernel](
                spec.unsafe_ptr(), bits.unsafe_ptr(), groups.unsafe_ptr(), marks.unsafe_ptr(), flag.unsafe_ptr(), Int32(made),
                grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flag)
        ctx.synchronize()
        if Int(home[0]) != made:
            break
    _ = marks^
    _ = flag^
    return Int(home[1])


def sj_run_device(call: SjCall) raises:
    """The call on a GPU library."""
    var ctx = sequence_ctx()
    var m = call.says(SJ_M)
    var n = call.says(SJ_N)
    var words = call.says(SJ_WORDS)
    var spec = transfer_upload_list[DType.int32](ctx, call.p, len(call.p), len(call.p))
    var pattern = lent_words[DType.float32](ctx, call.pattern.at, call.pattern.words, call.pattern.lent != 0)
    var bits = ctx.enqueue_create_buffer[DType.int32](n * words)
    var groups = answer_words[DType.int32](ctx, call.groups, n, call.there)
    ctx.enqueue_function[gc_packed_kernel](
        spec.unsafe_ptr(), pattern.unsafe_ptr(), bits.unsafe_ptr(), Int64(n * words), grid_dim=(_grid(n * words), 1, 1), block_dim=(_TPB, 1, 1))
    var given = lent_words[DType.int32](ctx, call.given.at, call.given.words, call.given.lent != 0)
    if call.given.words > 0:
        ctx.enqueue_function[gc_given_kernel](
            spec.unsafe_ptr(), bits.unsafe_ptr(), given.unsafe_ptr(), groups.unsafe_ptr(), grid_dim=(_grid(n), 1, 1), block_dim=(_TPB, 1, 1))
    else:
        _grouped(ctx, m, n, call.says(SJ_MARKS), spec, pattern, bits, groups)
    if len(call.numbers) > 0:
        _sweeps(ctx, call, m, n, spec, pattern, groups)
    answer_land[DType.int32](ctx, groups, call.groups, n, call.there, MEMBER_I32)
    ctx.synchronize()
    _ = spec^
    _ = pattern^
    _ = bits^
    _ = groups^
    _ = given^
    _ = len(call.p)


def _sweeps(ctx: DeviceContext, call: SjCall, m: Int, n: Int, mut spec: DeviceBuffer[DType.int32], mut pattern: DeviceBuffer[DType.float32],
            mut groups: DeviceBuffer[DType.int32]) raises:
    """A launch of n units, a group each, of which the ones past the last group end at once: the count of groups is not asked home."""
    var slots = call.says(SJ_SLOTS)
    var plan = transfer_upload_list[DType.uint64](ctx, call.numbers, len(call.numbers), len(call.numbers))
    var x = words_up[DType.uint64](ctx, call.x.at, call.x.words, call.x.lent, 0)
    var args = words_up[DType.uint64](ctx, call.args.at, call.args.words, call.args.lent, 0)
    var fun = answer_words[DType.uint64](ctx, call.fun, m, call.there)
    var jac = answer_words[DType.uint64](ctx, call.jac, m * n, call.there)
    var most = opt_range(4 * slots, n)
    var ws = ctx.enqueue_create_buffer[DType.uint64](most * 2 * slots)
    var first = 0
    while first < n:  # driver-loop: over the ranges of a call (one unless it is huge)
        var part = min(most, n - first)
        ctx.enqueue_function[sj_sweep_kernel](
            spec.unsafe_ptr(), plan.unsafe_ptr(), x.unsafe_ptr(), args.unsafe_ptr(), pattern.unsafe_ptr(), groups.unsafe_ptr(), fun.unsafe_ptr(),
            jac.unsafe_ptr(), ws.unsafe_ptr(), Int64(first), Int64(part), grid_dim=(_grid(part), 1, 1), block_dim=(_TPB, 1, 1))
        first += part
    if call.given.words > 0:
        ctx.enqueue_function[sj_lost_kernel](
            groups.unsafe_ptr(), jac.unsafe_ptr(), Int32(n), Int64(m * n), grid_dim=(_grid(m * n), 1, 1), block_dim=(_TPB, 1, 1))
    answer_land[DType.uint64](ctx, fun, call.fun, m, call.there, MEMBER_F64)
    answer_land[DType.uint64](ctx, jac, call.jac, m * n, call.there, MEMBER_F64)
    ctx.synchronize()
    _ = plan^
    _ = x^
    _ = args^
    _ = fun^
    _ = jac^
    _ = ws^
