# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE PRODUCT WITH A BLOCK OF VECTORS IN COLUMNS (out of operators/operator_fn_entry.mojo by lane w1238, 2026-12-31): a plan of
operators/steps.mojo run once over the k columns of x, whose runner wants a row a vector. sparse.linalg's operator_apply and the
products of the sparse matrix types (sparse/array_product.mojo) are this one body.

Once per call. On the device x and y are device words where the call has them there, host words else; it waits once at the
runner's making and once at the end. State: none."""
from max.gpu.host import DeviceBuffer
from core.device_lent import answer_land, answer_words, lent_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.session_queue import on_session_queue
from core.structured_context import STRUCTURED_CTX_SLOT
from operators.cells import operator_move
from operators.device import OperatorDevice, operator_move_kernel
from operators.host_run import OperatorHost
from operators.steps import OperatorPlan, ST_TURN
from usermodel.arith import UF32P, ufp

#: the most vectors of one product: a program's words are held once a vector
comptime PRODUCT_BLOCK = 256
comptime _TPB = 256


def product_turn_host(d: UF32P, s: UF32P, lines: Int, wide: Int):
    """d = the transpose of the lines x wide words s."""
    var total = lines * wide
    var tasks = max(host_predict_task_count_work(total, total), 1)
    var chunk = host_predict_chunk(total, tasks)

    def part(t: Int) {imm d, imm s, imm lines, imm wide, imm total, imm chunk}:
        for i in range(t * chunk, min(t * chunk + chunk, total)):  # native data loop (this task's elements)
            operator_move[ST_TURN](d, s, s, Float32(1.0), lines, wide, i)

    host_parallelize(part, tasks)


def product_host(var plan: OperatorPlan, x: UF32P, k: Int, y: UF32P) raises:
    """y (m x k) = the operator times x (n x k)."""
    var n = plan.cols
    var m = plan.rows
    var run = OperatorHost(plan^)
    if k == 1:
        run.apply(1, x, y)
        return
    var rows = List[Float32](unsafe_uninit_length=n * k)  # a row a vector
    var made = List[Float32](unsafe_uninit_length=m * k)
    var rp = ufp(Int(rows.unsafe_ptr()))
    var mp = ufp(Int(made.unsafe_ptr()))
    product_turn_host(rp, x, n, k)
    var first = 0
    while first < k:  # driver-loop: over the blocks of vectors
        var count = min(PRODUCT_BLOCK, k - first)
        run.apply(count, rp.unsafe_offset(first * n), mp.unsafe_offset(first * m))
        first += count
    product_turn_host(y, mp, k, m)
    _ = len(rows)  # read through their addresses above
    _ = len(made)


def product_device(var plan: OperatorPlan, x: Int, x_there: Bool, k: Int, y: Int, y_there: Bool) raises:
    """`product_host` on the device: x and y addresses (module note)."""
    comptime assert on_session_queue(STRUCTURED_CTX_SLOT), "a lent vector is read on the session's queue"
    var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
    var n = plan.cols
    var m = plan.rows
    var given = lent_words[DType.float32](ctx, x, n * k, x_there)
    var answer = answer_words[DType.float32](ctx, y, m * k, y_there)
    var run = OperatorDevice(ctx, plan^)
    var xp = ufp(Int(given.unsafe_ptr()))
    var yp = ufp(Int(answer.unsafe_ptr()))
    var rooms = List[DeviceBuffer[DType.float32]]()
    if k == 1:
        run.apply(1, xp, yp)
    else:
        rooms.append(ctx.enqueue_create_buffer[DType.float32](n * k))  # a row a vector
        rooms.append(ctx.enqueue_create_buffer[DType.float32](m * k))
        var rp = ufp(Int(rooms[0].unsafe_ptr()))
        var mp = ufp(Int(rooms[1].unsafe_ptr()))
        var into = n * k
        ctx.enqueue_function[operator_move_kernel[ST_TURN]](
            rp, xp, xp, Float32(1.0), Int64(n), Int64(k), Int64(into), Int64(0), Int64(0), Int64(into),
            grid_dim=((into + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
        )
        var first = 0
        while first < k:  # driver-loop: over the blocks of vectors
            var count = min(PRODUCT_BLOCK, k - first)
            run.apply(count, rp.unsafe_offset(first * n), mp.unsafe_offset(first * m))
            first += count
        var back = m * k
        ctx.enqueue_function[operator_move_kernel[ST_TURN]](
            yp, mp, mp, Float32(1.0), Int64(k), Int64(m), Int64(back), Int64(0), Int64(0), Int64(back),
            grid_dim=((back + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
        )
    answer_land(ctx, answer, y, m * k, y_there, MEMBER_F32)
    ctx.synchronize()
    _ = run^  # read by the launches the wait ended
    _ = len(rooms)
    _ = given^
    _ = answer^
