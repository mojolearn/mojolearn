# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE PRODUCT WITH A BLOCK OF VECTORS IN COLUMNS (out of operators/operator_fn_entry.mojo by lane w1238, 2026-12-31): a plan of
operators/steps.mojo run once over the k columns of x, whose runner wants a row a vector. sparse.linalg's operator_apply and the
products of the sparse matrix types (sparse/array_product.mojo) are this one body.

Once per call. On the device x and y are device words where the call has them there, host words else; it waits once at the
runner's making and once at the end. State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import answer_land, answer_words, lent_words
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from operators.cells import operator_move
from operators.device import OperatorDeviceOf, operator_move_kernel
from operators.host_run import OperatorHostOf
from operators.steps import OperatorPlan, OpPtr, ST_TURN, op_at

#: the most vectors of one product: a program's words are held once a vector
comptime PRODUCT_BLOCK = 256
comptime _TPB = 256


def product_turn_host[W: DType, //](d: OpPtr[W], s: OpPtr[W], lines: Int, wide: Int):
    """d = the transpose of the lines x wide words s."""
    var total = lines * wide
    var tasks = max(host_predict_task_count_work(total, total), 1)
    var chunk = host_predict_chunk(total, tasks)

    def part(t: Int) {imm d, imm s, imm lines, imm wide, imm total, imm chunk}:
        for i in range(t * chunk, min(t * chunk + chunk, total)):  # native data loop (this task's elements)
            operator_move[ST_TURN](d, s, s, Scalar[W](1), lines, wide, i)  # (a turn reads no factor)

    host_parallelize(part, tasks)


def product_host[W: DType, //](var plan: OperatorPlan, x: OpPtr[W], k: Int, y: OpPtr[W]) raises:
    """y (m x k) = the operator times x (n x k), in the word W of its plan."""
    var n = plan.cols
    var m = plan.rows
    var run = OperatorHostOf[W](plan^)
    if k == 1:
        run.apply(1, x, y)
        return
    var rows = List[Scalar[W]](unsafe_uninit_length=n * k)  # a row a vector
    var made = List[Scalar[W]](unsafe_uninit_length=m * k)
    var rp = op_at[W](Int(rows.unsafe_ptr()))
    var mp = op_at[W](Int(made.unsafe_ptr()))
    product_turn_host(rp, x, n, k)
    var first = 0
    while first < k:  # driver-loop: over the blocks of vectors
        var count = min(PRODUCT_BLOCK, k - first)
        run.apply(count, rp.unsafe_offset(first * n), mp.unsafe_offset(first * m))
        first += count
    product_turn_host(y, mp, k, m)
    _ = len(rows)  # read through their addresses above
    _ = len(made)


def product_device[W: DType = DType.float32](ctx: DeviceContext, var plan: OperatorPlan, x: Int, x_there: Bool, k: Int, y: Int,
                                             y_there: Bool) raises:
    """`product_host` on the device of `ctx`, the queue of what the call lends and of what the plan's leaves have there: x and y
    addresses (module note)."""
    var n = plan.cols
    var m = plan.rows
    var given = lent_words[W](ctx, x, n * k, x_there)
    var answer = answer_words[W](ctx, y, m * k, y_there)
    var run = OperatorDeviceOf[W](ctx, plan^)
    var xp = op_at[W](Int(given.unsafe_ptr()))
    var yp = op_at[W](Int(answer.unsafe_ptr()))
    var rooms = List[DeviceBuffer[W]]()
    if k == 1:
        run.apply(1, xp, yp)
    else:
        rooms.append(ctx.enqueue_create_buffer[W](n * k))  # a row a vector
        rooms.append(ctx.enqueue_create_buffer[W](m * k))
        var rp = op_at[W](Int(rooms[0].unsafe_ptr()))
        var mp = op_at[W](Int(rooms[1].unsafe_ptr()))
        var into = n * k
        ctx.enqueue_function[operator_move_kernel[ST_TURN, W]](
            rp, xp, xp, Scalar[W](1), Int64(n), Int64(k), Int64(into), Int64(0), Int64(0), Int64(into),
            grid_dim=((into + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
        )
        var first = 0
        while first < k:  # driver-loop: over the blocks of vectors
            var count = min(PRODUCT_BLOCK, k - first)
            run.apply(count, rp.unsafe_offset(first * n), mp.unsafe_offset(first * m))
            first += count
        var back = m * k
        ctx.enqueue_function[operator_move_kernel[ST_TURN, W]](
            yp, mp, mp, Scalar[W](1), Int64(k), Int64(m), Int64(back), Int64(0), Int64(0), Int64(back),
            grid_dim=((back + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
        )
    answer_land(ctx, answer, y, m * k, y_there, MEMBER_F64 if W == DType.uint64 else MEMBER_F32)
    ctx.synchronize()
    _ = run^  # read by the launches the wait ended
    _ = len(rooms)
    _ = given^
    _ = answer^
