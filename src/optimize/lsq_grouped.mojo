# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""least_squares' ROWS [J | r] WITH jac_sparsity (lane w1354): optimize/lsq_whole.mojo's `whole_device_rows` and `whole_host_rows` with a sweep a group of
columns (optimize/grouped_jacobian.mojo) for a sweep a column. What makes the values, the residuals, a tangent's words, the loss and the weights is that
file's own. `structure` holds the words of optimize/grouped_jacobian.mojo.

CARE: entered once a linearization, by a problem that was given a structure. No state."""
from std.math import ceildiv
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import _nd_mul
from core.host_column import host_items
from core.host_parallel import host_parallelize
from core.launch_words import launch_tid as _gid
from optimize.grouped_jacobian import group_seeds
from optimize.linalg_body import PF
from optimize.lsq_cells import LSQ_HAS_W, LSQ_STANDING, lsq_at
from optimize.lsq_whole import (
    WHOLE_TPB, _slot_of, _tasks, _values_device, whole_host_outputs, whole_host_rows_behind, whole_residual_cell, whole_residual_kernel, whole_rows_behind, whole_tangent_kernel,
)
from usermodel.eval import um_header, um_tangent
from usermodel.lower import um_plan_header
from usermodel.words import UH_OUT, UH_SLOTS


@always_inline
def _spread(structure: PF, n: Int, e: Int, k: Int, slope: Float32, weight: Float32, weighs: Bool) -> Float32:
    """Entry (e, k) of J from its group's tangent at row e."""
    if structure[unsafe_offset=1 + n + e * n + k] == Float32(0):
        return Float32(0)
    return _nd_mul(weight, slope) if weighs else slope


def grouped_seed_kernel(plan: PF, ws: PF, structure: PF, n: Int64, first: Int64, cols: Int64):
    """The tangents of groups first .. first + cols - 1, each behind the values as `whole_seed_kernel` lays a column's."""
    var t = _gid()
    if t < Int(n) * Int(cols):
        var c = t // Int(n)
        var unknown = t - c * Int(n)
        var own = Int(structure[unsafe_offset=1 + unknown]) == Int(first) + c
        ws[unsafe_offset=um_header(plan, UH_SLOTS) * (1 + c) + _slot_of(plan, unknown)] = Float32(1) if own else Float32(0)


def grouped_entry_kernel(plan: PF, ws: PF, w: PF, rows: PF, structure: PF, m: Int64, n: Int64, first: Int64, cols: Int64, flags: Int32):
    """Entry (e, k) of J, of the columns whose group is among first .. first + cols - 1."""
    var t = _gid()
    if t < Int(m) * Int(n):
        var e = t // Int(n)
        var k = t - e * Int(n)
        var c = Int(structure[unsafe_offset=1 + k]) - Int(first)
        if c < 0 or c >= Int(cols):
            return
        var o = um_header(plan, UH_OUT)
        var slope = ws[unsafe_offset=um_header(plan, UH_SLOTS) * (1 + c) + o + e] if o >= 0 else Float32(0)
        var weighs = (Int(flags) & LSQ_HAS_W) != 0
        rows[unsafe_offset=e * (Int(n) + 1) + k] = _spread(structure, Int(n), e, k, slope, w[unsafe_offset=e] if weighs else Float32(1), weighs)


def grouped_device_rows(
    ctx: DeviceContext, mut plan: DeviceBuffer[DType.float32], mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[DType.float32], mut w: DeviceBuffer[DType.float32], mut ws: DeviceBuffer[DType.float32],
    mut rows: DeviceBuffer[DType.float32], mut structure: DeviceBuffer[DType.float32], groups: Int, units: List[Int], m: Int, n: Int, span: Int,
    rho_at: Int, flags: Int, loss: Int, f_scale: Float32,
) raises:
    """`whole_device_rows` by groups. Enqueued only."""
    if (flags & LSQ_STANDING) == 0:
        _values_device(ctx, plan, x, ws, units, n)
    ctx.enqueue_function[whole_residual_kernel](
        plan.unsafe_ptr(), ws.unsafe_ptr(), y.unsafe_ptr(), w.unsafe_ptr(), rows.unsafe_ptr(), Int64(m), Int64(n + 1),
        Int64(n), Int32(flags), grid_dim=ceildiv(max(m, 1), WHOLE_TPB), block_dim=WHOLE_TPB)
    for first in range(0, groups, span):  # driver-loop: over the runs of groups the workspace holds
        var cols = min(span, groups - first)
        ctx.enqueue_function[grouped_seed_kernel](
            plan.unsafe_ptr(), ws.unsafe_ptr(), structure.unsafe_ptr(), Int64(n), Int64(first), Int64(cols),
            grid_dim=ceildiv(n * cols, WHOLE_TPB), block_dim=WHOLE_TPB)
        for s in range(len(units)):  # driver-loop: over the program's instructions
            ctx.enqueue_function[whole_tangent_kernel](
                plan.unsafe_ptr(), ws.unsafe_ptr(), Int64(s), Int64(units[s]), Int64(cols),
                grid_dim=ceildiv(max(units[s] * cols, 1), WHOLE_TPB), block_dim=WHOLE_TPB)
        ctx.enqueue_function[grouped_entry_kernel](
            plan.unsafe_ptr(), ws.unsafe_ptr(), w.unsafe_ptr(), rows.unsafe_ptr(), structure.unsafe_ptr(), Int64(m), Int64(n), Int64(first),
            Int64(cols), Int32(flags), grid_dim=ceildiv(m * n, WHOLE_TPB), block_dim=WHOLE_TPB)
    whole_rows_behind(ctx, w, ws, rows, m, n, rho_at, flags, loss, f_scale)


def grouped_host_rows(plan: List[Float32], structure: List[Float32], x_at: Int, m: Int, n: Int, y_at: Int, w_at: Int, flags: Int, loss: Int,
                      f_scale: Float32, mut rows: List[Float32], mut scratch: List[Float32]):
    """`whole_host_rows` by groups, in that form's words (`whole_host_open`)."""
    var slots = um_plan_header(plan, UH_SLOTS)
    var wide = n + 1
    var p_at = Int(plan.unsafe_ptr())
    var r_at = Int(rows.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())
    var g_at = Int(structure.unsafe_ptr())
    var groups = Int(structure[0])
    var tasks = min(_tasks(plan, n), max(groups, 1))  # (the scratch has room for the first count)
    var chunk = ceildiv(groups, tasks)
    var own = 2 * slots + 3 * m
    whole_host_outputs(p_at, s_at, x_at, s_at + 4 * (own + slots), m, flags)

    def residual(e: Int) {imm s_at, imm r_at, imm y_at, imm w_at, imm own, imm slots, imm wide, imm flags}:
        lsq_at(r_at)[unsafe_offset=e * wide + wide - 1] = whole_residual_cell(lsq_at(s_at)[unsafe_offset=own + slots + e], e, lsq_at(y_at), lsq_at(w_at),
                                                                flags)

    host_items(residual, m, 2 * m)

    def task(u: Int) {imm p_at, imm s_at, imm r_at, imm w_at, imm g_at, imm own, imm slots, imm wide, imm m, imm n, imm groups, imm chunk, imm flags}:
        var held = lsq_at(g_at)
        var tan = lsq_at(s_at).unsafe_offset(own).unsafe_offset(u * (slots + m))
        var o = um_header(lsq_at(p_at), UH_OUT)
        var weighs = (flags & LSQ_HAS_W) != 0
        for g in range(u * chunk, min(groups, (u + 1) * chunk)):  # native data loop (one host task's groups)
            group_seeds(lsq_at(p_at), tan, held.unsafe_offset(1), 0, n, g)
            um_tangent(lsq_at(p_at), lsq_at(s_at), tan)
            for k in range(n):  # native data loop (its columns)
                if Int(held[unsafe_offset=1 + k]) != g:
                    continue
                for e in range(m):  # native data loop (one column)
                    var slope = tan[unsafe_offset=o + e] if o >= 0 else Float32(0)
                    lsq_at(r_at)[unsafe_offset=e * wide + k] = _spread(held, n, e, k, slope, lsq_at(w_at)[unsafe_offset=e] if weighs else Float32(1), weighs)

    host_parallelize(task, tasks)
    whole_host_rows_behind(slots, m, n, w_at, flags, loss, f_scale, r_at, s_at)
    _ = len(plan)
    _ = len(structure)
    _ = len(rows)
    _ = len(scratch)
