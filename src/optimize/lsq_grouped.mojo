# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""least_squares' ROWS [J | r] WITH jac_sparsity (lane w1354): optimize/lsq_whole.mojo's `whole_device_rows` and `whole_host_rows` with a sweep a group of
columns (optimize/grouped_jacobian.mojo) for a sweep a column. What makes the values, the residuals, a tangent's words, the loss and the weights is that
file's own. `structure` holds the words of optimize/grouped_jacobian.mojo, numbers of the solve's word W.

CARE: entered once a linearization, by a problem that was given a structure. No state."""
from std.math import ceildiv
from max.gpu.host import DeviceBuffer, DeviceContext
from core.host_column import host_items
from core.host_parallel import host_parallelize
from core.launch_words import launch_tid as _gid
from optimize.grouped_jacobian import group_seeds
from optimize.lsq_cells import LSQ_HAS_W, LSQ_STANDING
from optimize.lsq_whole import (
    WHOLE_TPB, _slot_of, _tasks, _values_device, whole_host_outputs, whole_host_rows_behind, whole_residual_cell, whole_residual_kernel, whole_rows_behind, whole_tangent_kernel,
)
from optimize.width_vectors import is_zero, wbytes, wone, word_at, wzero
from pkpd.width_steps import WPtr, ocount, om
from usermodel.eval import um_header, um_tangent
from usermodel.lower import um_plan_header
from usermodel.words import UH_OUT, UH_SLOTS


@always_inline
def _spread[W: DType, //](structure: WPtr[W], n: Int, e: Int, k: Int, slope: Scalar[W], weight: Scalar[W], weighs: Bool) -> Scalar[W]:
    """Entry (e, k) of J from its group's tangent at row e."""
    if is_zero(structure[unsafe_offset=1 + n + e * n + k]):
        return wzero[W]()
    return om(weight, slope) if weighs else slope


def grouped_seed_kernel[W: DType](plan: WPtr[W], ws: WPtr[W], structure: WPtr[W], n: Int64, first: Int64, cols: Int64):
    """The tangents of groups first .. first + cols - 1, each behind the values as `whole_seed_kernel` lays a column's."""
    var t = _gid()
    if t < Int(n) * Int(cols):
        var c = t // Int(n)
        var unknown = t - c * Int(n)
        var own = ocount(structure[unsafe_offset=1 + unknown]) == Int(first) + c
        ws[unsafe_offset=um_header[W](plan, UH_SLOTS) * (1 + c) + _slot_of(plan, unknown)] = wone[W]() if own else wzero[W]()


def grouped_entry_kernel[W: DType](plan: WPtr[W], ws: WPtr[W], w: WPtr[W], rows: WPtr[W], structure: WPtr[W], m: Int64, n: Int64, first: Int64, cols: Int64,
                                   flags: Int32):
    """Entry (e, k) of J, of the columns whose group is among first .. first + cols - 1."""
    var t = _gid()
    if t < Int(m) * Int(n):
        var e = t // Int(n)
        var k = t - e * Int(n)
        var c = ocount(structure[unsafe_offset=1 + k]) - Int(first)
        if c < 0 or c >= Int(cols):
            return
        var o = um_header[W](plan, UH_OUT)
        var slope = ws[unsafe_offset=um_header[W](plan, UH_SLOTS) * (1 + c) + o + e] if o >= 0 else wzero[W]()
        var weighs = (Int(flags) & LSQ_HAS_W) != 0
        rows[unsafe_offset=e * (Int(n) + 1) + k] = _spread(structure, Int(n), e, k, slope, w[unsafe_offset=e] if weighs else wone[W](), weighs)


def grouped_device_rows[W: DType, //](
    ctx: DeviceContext, mut plan: DeviceBuffer[W], mut x: DeviceBuffer[W],
    mut y: DeviceBuffer[W], mut w: DeviceBuffer[W], mut ws: DeviceBuffer[W],
    mut rows: DeviceBuffer[W], mut structure: DeviceBuffer[W], groups: Int, units: List[Int], m: Int, n: Int, span: Int,
    rho_at: Int, flags: Int, loss: Int, f_scale: Scalar[W],
) raises:
    """`whole_device_rows` by groups. Enqueued only."""
    if (flags & LSQ_STANDING) == 0:
        _values_device(ctx, plan, x, ws, units, n)
    ctx.enqueue_function[whole_residual_kernel[W]](
        plan.unsafe_ptr(), ws.unsafe_ptr(), y.unsafe_ptr(), w.unsafe_ptr(), rows.unsafe_ptr(), Int64(m), Int64(n + 1),
        Int64(n), Int32(flags), grid_dim=ceildiv(max(m, 1), WHOLE_TPB), block_dim=WHOLE_TPB)
    for first in range(0, groups, span):  # driver-loop: over the runs of groups the workspace holds
        var cols = min(span, groups - first)
        ctx.enqueue_function[grouped_seed_kernel[W]](
            plan.unsafe_ptr(), ws.unsafe_ptr(), structure.unsafe_ptr(), Int64(n), Int64(first), Int64(cols),
            grid_dim=ceildiv(n * cols, WHOLE_TPB), block_dim=WHOLE_TPB)
        for s in range(len(units)):  # driver-loop: over the program's instructions
            ctx.enqueue_function[whole_tangent_kernel[W]](
                plan.unsafe_ptr(), ws.unsafe_ptr(), Int64(s), Int64(units[s]), Int64(cols),
                grid_dim=ceildiv(max(units[s] * cols, 1), WHOLE_TPB), block_dim=WHOLE_TPB)
        ctx.enqueue_function[grouped_entry_kernel[W]](
            plan.unsafe_ptr(), ws.unsafe_ptr(), w.unsafe_ptr(), rows.unsafe_ptr(), structure.unsafe_ptr(), Int64(m), Int64(n), Int64(first),
            Int64(cols), Int32(flags), grid_dim=ceildiv(m * n, WHOLE_TPB), block_dim=WHOLE_TPB)
    whole_rows_behind(ctx, w, ws, rows, m, n, rho_at, flags, loss, f_scale)


def grouped_host_rows[W: DType, //](plan: List[Scalar[W]], structure: List[Scalar[W]], x_at: Int, m: Int, n: Int, y_at: Int, w_at: Int, flags: Int,
                                    loss: Int, f_scale: Scalar[W], mut rows: List[Scalar[W]], mut scratch: List[Scalar[W]]):
    """`whole_host_rows` by groups, in that form's words (`whole_host_open`)."""
    var slots = um_plan_header(plan, UH_SLOTS)
    var wide = n + 1
    var p_at = Int(plan.unsafe_ptr())
    var r_at = Int(rows.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())
    var g_at = Int(structure.unsafe_ptr())
    var groups = ocount(structure[0])
    var tasks = min(_tasks(plan, n), max(groups, 1))  # (the scratch has room for the first count)
    var chunk = ceildiv(groups, tasks)
    var own = 2 * slots + 3 * m
    whole_host_outputs[W](p_at, s_at, x_at, s_at + wbytes[W]() * (own + slots), m, flags)

    def residual(e: Int) {imm s_at, imm r_at, imm y_at, imm w_at, imm own, imm slots, imm wide, imm flags}:
        word_at[W](r_at)[unsafe_offset=e * wide + wide - 1] = whole_residual_cell(word_at[W](s_at)[unsafe_offset=own + slots + e], e, word_at[W](y_at),
                                                                                  word_at[W](w_at), flags)

    host_items(residual, m, 2 * m)

    def task(u: Int) {imm p_at, imm s_at, imm r_at, imm w_at, imm g_at, imm own, imm slots, imm wide, imm m, imm n, imm groups, imm chunk, imm flags}:
        var held = word_at[W](g_at)
        var tan = word_at[W](s_at).unsafe_offset(own).unsafe_offset(u * (slots + m))
        var o = um_header[W](word_at[W](p_at), UH_OUT)
        var weighs = (flags & LSQ_HAS_W) != 0
        for g in range(u * chunk, min(groups, (u + 1) * chunk)):  # native data loop (one host task's groups)
            group_seeds(word_at[W](p_at), tan, held.unsafe_offset(1), 0, n, g)
            um_tangent[W](word_at[W](p_at), word_at[W](s_at), tan)
            for k in range(n):  # native data loop (its columns)
                if ocount(held[unsafe_offset=1 + k]) != g:
                    continue
                for e in range(m):  # native data loop (one column)
                    var slope = tan[unsafe_offset=o + e] if o >= 0 else wzero[W]()
                    word_at[W](r_at)[unsafe_offset=e * wide + k] = _spread(held, n, e, k, slope, word_at[W](w_at)[unsafe_offset=e] if weighs else wone[W](), weighs)

    host_parallelize(task, tasks)
    whole_host_rows_behind(slots, m, n, w_at, flags, loss, f_scale, r_at, s_at)
    _ = len(plan)
    _ = len(structure)
    _ = len(rows)
    _ = len(scratch)
