# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A SOLVER LEARNS OF AN OPERATOR BEFORE IT ITERATES (lane w1188, 2026-12-30), each by one product of many vectors.

  the size    a matrix' size is its largest row's sum of magnitudes, which an operator has no entries to show. That sum is
              the largest element of A s over the vectors s of 1 and -1, so the product with OP_PROBES fixed ones of them
              (all 1; 1 and -1 in turn; the signs of a hash) has an element that is at most it, and is it when some row's
              signs, or their opposites, are among them: every matrix without negative entries, and a difference operator
              whose rows change sign from one element to the next. A solver takes from it the power of two it scales by,
              and whether the operator answers finite numbers.
  the matrix  A times the unit vectors, for a solver that takes a small problem whole.
  the block   (no product) the vectors a block iteration of an operator starts from.

The signs are a function of the place alone: no draw. Host and device run the one cell. State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.launch_words import launch_tid as _gid
from operators.cells import operator_move
from operators.device import OperatorDevice, operator_move_kernel
from operators.host_run import OperatorHost
from operators.steps import OperatorPlan, ST_TURN
from operators.words import OperatorView
from usermodel.arith import UF32P, ufp
from x_decomp.lanczos_step import lz_break_word

comptime OP_PROBES = 8
#: the most unit vectors of one product of `operator_dense_*`: a program's words are held once a vector
comptime _BLOCK = 256
comptime _MOST = 2147483647
comptime _TPB = 256


@always_inline
def operator_probe_word(p: Int, i: Int) -> Float32:
    """Element i of probe p."""
    if p == 0:
        return Float32(1.0)
    if p == 1:
        return Float32(1.0) if i % 2 == 0 else Float32(-1.0)
    return Float32(-1.0) if lz_break_word(UInt64(p), i) < Float32(0.0) else Float32(1.0)


@always_inline
def _start_word(probes: Bool, first: Int, v: Int, i: Int) -> Float32:
    if probes:
        return operator_probe_word(v, i)
    return Float32(1.0) if i == first + v else Float32(0.0)


def operator_start_kernel(d: UF32P, probes: Int32, first: Int64, n: Int64, total: Int64):
    """Element t mod n of vector t / n: a probe's, or a unit vector's."""
    var t = _gid()
    if t < Int(total):
        var v = t // Int(n)
        d.unsafe_store(t, _start_word(probes != 0, Int(first), v, t - v * Int(n)))


def _start_device(ctx: DeviceContext, d: DeviceBuffer[DType.float32], probes: Bool, first: Int, n: Int, k: Int) raises:
    var total = n * k
    ctx.enqueue_function[operator_start_kernel](
        ufp(Int(d.unsafe_ptr())), Int32(1 if probes else 0), Int64(first), Int64(n), Int64(total),
        grid_dim=((total + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
    )


def _start_host(d: UF32P, probes: Bool, first: Int, n: Int, k: Int):
    var total = n * k
    var tasks = max(host_predict_task_count_work(total, 4 * total), 1)
    var chunk = host_predict_chunk(total, tasks)

    def part(t: Int) {imm d, imm probes, imm first, imm n, imm total, imm chunk}:
        for u in range(t * chunk, min(t * chunk + chunk, total)):  # native data loop (this task's elements)
            var v = u // n
            d.unsafe_store(u, _start_word(probes, first, v, u - v * n))

    host_parallelize(part, tasks)


# ---------------------------------------------------------------- a block to start from


@always_inline
def _block_word(u: Int, k: Int, seed: UInt64, given: Bool, v0: UF32P) -> Float32:
    """Word u of the n x k block of `operator_block_*`: row u / k of column u mod k."""
    var i = u // k
    var c = u - i * k
    if given and c == 0:
        return v0.unsafe_load(i)
    return lz_break_word(seed + UInt64(c) + UInt64(1), i)


def operator_block_kernel(d: UF32P, v0: UF32P, given: Int32, seed: UInt64, k: Int64, total: Int64):
    var t = _gid()
    if t < Int(total):
        d.unsafe_store(t, _block_word(t, Int(k), seed, given != 0, v0))


def operator_block_device(ctx: DeviceContext, n: Int, k: Int, seed: UInt64, v0: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    """The first block of a block iteration, n x k words on the device: fixed vectors of a hash of `seed`, the n words `v0` the
    first of them when it holds any. Waits when it does."""
    var given = len(v0) == n
    var made = ctx.enqueue_create_buffer[DType.float32](n * k)
    var known = ctx.enqueue_create_buffer[DType.float32](n if given else 1)
    if given:
        ctx.enqueue_copy(dst_buf=known, src_ptr=v0.unsafe_ptr())
    var total = n * k
    ctx.enqueue_function[operator_block_kernel](
        ufp(Int(made.unsafe_ptr())), ufp(Int(known.unsafe_ptr())), Int32(1 if given else 0), seed, Int64(k), Int64(total),
        grid_dim=((total + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = known^  # read by the launch the wait ended
    return made^


def operator_block_host(n: Int, k: Int, seed: UInt64, v0: List[Float32]) -> List[Float32]:
    """`operator_block_device` on the host's cores."""
    var given = len(v0) == n
    var made = List[Float32](unsafe_uninit_length=n * k)
    var d = ufp(Int(made.unsafe_ptr()))
    var first = ufp(Int(v0.unsafe_ptr()) if given else Int(made.unsafe_ptr()))  # (unread when none is given)
    var total = n * k
    var tasks = max(host_predict_task_count_work(total, 8 * total), 1)
    var chunk = host_predict_chunk(total, tasks)

    def part(t: Int) {imm d, imm first, imm given, imm seed, imm k, imm total, imm chunk}:
        for u in range(t * chunk, min(t * chunk + chunk, total)):  # native data loop (this task's elements)
            d.unsafe_store(u, _block_word(u, k, seed, given, first))

    host_parallelize(part, tasks)
    _ = len(v0)  # read through its address above
    return made^


# ---------------------------------------------------------------- the size


def operator_probed_device(ctx: DeviceContext, a: OperatorView, who: String) raises -> DeviceBuffer[DType.float32]:
    """The OP_PROBES products, OP_PROBES x rows words on the device. Waits."""
    var run = OperatorDevice(ctx, OperatorPlan(a, False, OP_PROBES, who))
    var starts = ctx.enqueue_create_buffer[DType.float32](OP_PROBES * a.cols)
    var made = ctx.enqueue_create_buffer[DType.float32](OP_PROBES * a.rows)
    _start_device(ctx, starts, True, 0, a.cols, OP_PROBES)
    run.apply(OP_PROBES, ufp(Int(starts.unsafe_ptr())), ufp(Int(made.unsafe_ptr())))
    ctx.synchronize()
    _ = starts^  # read by the launches the wait ended
    _ = run^
    return made^


def operator_probed_host(a: OperatorView, who: String) raises -> List[Float32]:
    var run = OperatorHost(OperatorPlan(a, False, OP_PROBES, who))
    var starts = List[Float32](unsafe_uninit_length=OP_PROBES * a.cols)
    var made = List[Float32](unsafe_uninit_length=OP_PROBES * a.rows)
    _start_host(ufp(Int(starts.unsafe_ptr())), True, 0, a.cols, OP_PROBES)
    run.apply(OP_PROBES, ufp(Int(starts.unsafe_ptr())), ufp(Int(made.unsafe_ptr())))
    _ = len(starts)  # read through its address above
    return made^


def _room(a: OperatorView, who: String) raises:
    """Whether A laid out is an array the dense solvers index."""
    if a.rows > _MOST // a.cols:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": the operator of shape (" + String(a.rows) + ", "
            + String(a.cols) + ") would be laid out as a dense matrix for this solve, which passes 2^31 - 1 elements; ask for "
            + "fewer pairs, or a smaller ncv, and with sigma or M give OPinv or Minv")


def operator_dense_device(ctx: DeviceContext, a: OperatorView, who: String) raises -> DeviceBuffer[DType.float32]:
    """A as its rows x cols words on the device. Waits."""
    _room(a, who)
    var block = min(_BLOCK, a.cols)
    var run = OperatorDevice(ctx, OperatorPlan(a, False, block, who))
    var starts = ctx.enqueue_create_buffer[DType.float32](block * a.cols)
    var made = ctx.enqueue_create_buffer[DType.float32](a.cols * a.rows)
    var first = 0
    while first < a.cols:  # driver-loop: over the blocks of unit vectors
        var k = min(block, a.cols - first)
        _start_device(ctx, starts, False, first, a.cols, k)
        run.apply(k, ufp(Int(starts.unsafe_ptr())), ufp(Int(made.unsafe_ptr())).unsafe_offset(first * a.rows))
        first += k
    # `made` holds a column of A a row
    var total = a.cols * a.rows
    var turned = ctx.enqueue_create_buffer[DType.float32](total)
    var from_ = ufp(Int(made.unsafe_ptr()))
    ctx.enqueue_function[operator_move_kernel[ST_TURN]](
        ufp(Int(turned.unsafe_ptr())), from_, from_, Float32(1.0), Int64(a.cols), Int64(a.rows), Int64(total), Int64(0),
        Int64(0), Int64(total), grid_dim=((total + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = starts^  # read by the launches the wait ended
    _ = made^
    _ = run^
    return turned^


def operator_dense_host(a: OperatorView, who: String) raises -> List[Float32]:
    """`operator_dense_device` on the host."""
    _room(a, who)
    var block = min(_BLOCK, a.cols)
    var run = OperatorHost(OperatorPlan(a, False, block, who))
    var starts = List[Float32](unsafe_uninit_length=block * a.cols)
    var made = List[Float32](unsafe_uninit_length=a.cols * a.rows)
    var first = 0
    while first < a.cols:  # driver-loop: over the blocks of unit vectors
        var k = min(block, a.cols - first)
        _start_host(ufp(Int(starts.unsafe_ptr())), False, first, a.cols, k)
        run.apply(k, ufp(Int(starts.unsafe_ptr())), ufp(Int(made.unsafe_ptr())).unsafe_offset(first * a.rows))
        first += k
    _ = len(starts)  # read through its address above
    var total = a.cols * a.rows
    var turned = List[Float32](unsafe_uninit_length=total)
    var from_ = ufp(Int(made.unsafe_ptr()))
    var to = ufp(Int(turned.unsafe_ptr()))
    var lines = a.cols
    var wide = a.rows
    var tasks = max(host_predict_task_count_work(total, total), 1)
    var chunk = host_predict_chunk(total, tasks)

    def part(t: Int) {imm from_, imm to, imm lines, imm wide, imm total, imm chunk}:
        for i in range(t * chunk, min(t * chunk + chunk, total)):  # native data loop (this task's elements)
            operator_move[ST_TURN](to, from_, from_, Float32(1.0), lines, wide, i)

    host_parallelize(part, tasks)
    _ = len(made)  # read through its address above
    return turned^
