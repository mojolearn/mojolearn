# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A LEAST-SQUARES PROBLEM WHOSE POINTS ARE NOT INDEPENDENT (lane w842, 2026-12-24): least_squares and curve_fit where the
program's residuals are not one expression a data point (usermodel/point.mojo has no plan for it), or where curve_fit's
sigma is a covariance matrix. Before, one host thread walked such a problem in every library.

It is the point form's twin: the same two answers, the m terms of a trial's cost and the m x (n + 1) rows [J | r], which
optimize/lsq_device.mojo (a GPU library) and optimize/lsq_point.mojo (a CPU one) then sum and factor as they do a point
problem's. Only how they are made differs:
  the program   its instructions run in their order, each over all the words it makes at once: a thread a word
                (`whole_value_cell`); for the Jacobian a thread a word and an unknown (`whole_tangent_cell`), as many
                unknowns side by side as the workspace holds. The arithmetic of a word is usermodel/eval.mojo's own cells, so
                a CPU library, which walks the instructions with `um_outputs` and a task an unknown with
                `um_jacobian_column`, makes the same words.
  sigma         the covariance L L^T is factored once (`lsq_lower_factor`) and L is solved against every column of [J | r]:
                WHOLE_BLOCK rows at a time, a thread a column for the block itself, then a thread an entry for what it takes
                from the rows below. An entry's terms are taken in ascending order, as optimize/linalg_body.mojo's
                `opt_cholesky` and pmx/words.mojo's `pmx_forward_solve` take them, on the one substitution cell.
  the loss      a thread a row (optimize/lsq_cells.mojo `lsq_term_of`, `lsq_row_scaled`).

No state: the device's words are the solve's (`LsqDevice`), the host's the caller's lists."""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import _nd_inf, _nd_mul, _nd_sub, ftz
from cholesky.trsm_cell import trsm_pivot, trsm_term
from core.host_column import host_items
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.transfer import transfer_upload_list
from optimize.linalg_body import PF, opt_sqrt
from optimize.lsq_cells import (
    LSQ_HAS_W, LSQ_HAS_Y, LSQ_LOWER, LSQ_SCALED_R, lsq_at, lsq_row_scaled, lsq_term_of,
)
from usermodel.eval import (
    _dot_one, _reduce_one, um_binary, um_binary_tangent, um_header, um_jacobian_column, um_outputs, um_ref, um_unary,
    um_unary_slope,
)
from usermodel.arith import word_int, uadd, umul
from usermodel.lower import um_plan_header
from usermodel.words import (
    UH_INST, UH_NIN, UH_NINST, UH_OUT, UH_OUTN, UH_SLOTS, UI_A, UI_B, UI_C, UI_DST, UI_F, UI_K, UI_OP, UI_R, UI_SAC,
    UI_SAR, UI_SBC, UI_SBR, UI_WORDS, UO_DETACH, UO_REDUCE, uh_in_size, uh_in_slot, um_is_binary, um_is_unary,
)
from x_decomp.linalg_public_device import _DEVCTX_SLOT, _download

#: the rows of a triangle solved, or columns factored, before the ones after them are touched
comptime WHOLE_BLOCK = 64
#: threads a block of a launch
comptime WHOLE_TPB = 256


# ---------------------------------------------------------------- the program's words


@always_inline
def whole_units(op: Int, rows: Int, cols: Int) -> Int:
    """The words an instruction makes."""
    return rows if op == UO_REDUCE else rows * cols


@always_inline
def _slot_of(plan: PF, unknown: Int) -> Int:
    """The scratch word of an unknown (the inputs' words in program order)."""
    var at = 0
    for k in range(um_header(plan, UH_NIN)):  # the program's inputs
        var n = um_header(plan, uh_in_size(k))
        if unknown < at + n:
            return um_header(plan, uh_in_slot(k)) + unknown - at
        at += n
    return 0


@always_inline
def whole_value_cell(plan: PF, val: PF, s: Int, e: Int):
    """Word e of instruction s, from the values before it (usermodel/eval.mojo `um_forward_span`'s element)."""
    var w = plan + um_header(plan, UH_INST) + s * UI_WORDS
    var op = word_int(w[UI_OP])
    var dst = um_ref(plan, val, word_int(w[UI_DST]))
    var a = um_ref(plan, val, word_int(w[UI_A]))
    var sar = word_int(w[UI_SAR])
    var sac = word_int(w[UI_SAC])
    var kk = word_int(w[UI_K])
    if op == UO_REDUCE:
        dst[e] = _reduce_one(a, e * sar, sac, kk)
        return
    var cols = word_int(w[UI_C])
    var i = e // cols
    var j = e - i * cols
    if um_is_unary(op):
        dst[e] = um_unary(op, a[i * sar + j * sac], w[UI_F])
        return
    var b = um_ref(plan, val, word_int(w[UI_B]))
    var sbr = word_int(w[UI_SBR])
    var sbc = word_int(w[UI_SBC])
    if um_is_binary(op):
        dst[e] = um_binary(op, a[i * sar + j * sac], b[i * sbr + j * sbc])
    else:  # UO_MATMUL
        dst[e] = _dot_one(a, i * sar, sac, b, j * sbc, sbr, kk)


@always_inline
def whole_tangent_cell(plan: PF, val: PF, tan: PF, s: Int, e: Int):
    """The derivative of word e of instruction s along the unknown whose tangents stand at `tan` (`um_tangent_span`'s
    element); `val` holds every value."""
    var w = plan + um_header(plan, UH_INST) + s * UI_WORDS
    var op = word_int(w[UI_OP])
    var rd = word_int(w[UI_DST])
    var ra = word_int(w[UI_A])
    var rb = word_int(w[UI_B])
    var y = um_ref(plan, val, rd)
    var a = um_ref(plan, val, ra)
    var has_a = ra >= 0  # a constant has no tangent
    var ta = tan + ra    # read only when has_a
    var sar = word_int(w[UI_SAR])
    var sac = word_int(w[UI_SAC])
    var kk = word_int(w[UI_K])
    if op == UO_REDUCE:
        tan[rd + e] = _reduce_one(ta, e * sar, sac, kk) if has_a else Float32(0)
        return
    var cols = word_int(w[UI_C])
    var i = e // cols
    var j = e - i * cols
    var ia = i * sar + j * sac
    if um_is_unary(op):
        if has_a and op != UO_DETACH:
            tan[rd + e] = umul(ta[ia], um_unary_slope(op, a[ia], y[e], w[UI_F]))
        else:
            tan[rd + e] = Float32(0)
        return
    var b = um_ref(plan, val, rb)
    var has_b = rb >= 0
    var tb = tan + rb    # read only when has_b
    var sbr = word_int(w[UI_SBR])
    var sbc = word_int(w[UI_SBC])
    if um_is_binary(op):
        var ib = i * sbr + j * sbc
        tan[rd + e] = um_binary_tangent(op, a[ia], b[ib], y, e, ta, ia, has_a, tb, ib, has_b)
        return
    var acc = Float32(0)
    if has_a:
        acc = _dot_one(ta, i * sar, sac, b, j * sbc, sbr, kk)
    if has_b:
        acc = uadd(acc, _dot_one(a, i * sar, sac, tb, j * sbc, sbr, kk))
    tan[rd + e] = acc


@always_inline
def whole_residual_cell(r: Float32, e: Int, y: PF, w: PF, flags: Int) -> Float32:
    """The program's word e less the data's, times the point's factor."""
    var v = r
    if (flags & LSQ_HAS_Y) != 0:
        v = _nd_sub(v, y[e])
    if (flags & LSQ_HAS_W) != 0:
        v = _nd_mul(w[e], v)
    return v


# ---------------------------------------------------------------- the triangle


@always_inline
def lower_block_cell(l: PF, m: Int, v: PF, stride: Int, first: Int):
    """Rows first .. first + WHOLE_BLOCK - 1 of L^-1 v, the rows before them taken out already: v's words `stride`
    apart."""
    for i in range(first, min(first + WHOLE_BLOCK, m)):  # the block's rows, each after the ones before it
        var acc = ftz(v[i * stride])
        for k in range(first, i):
            acc = trsm_term(l[i * m + k], v[k * stride], acc)
        v[i * stride] = trsm_pivot(acc, l[i * m + i])


@always_inline
def lower_rest_cell(l: PF, m: Int, v: PF, stride: Int, first: Int, i: Int):
    """What the solved block takes from row i below it."""
    var acc = ftz(v[i * stride])
    for k in range(first, first + WHOLE_BLOCK):
        acc = trsm_term(l[i * m + k], v[k * stride], acc)
    v[i * stride] = acc


@always_inline
def factor_block_cell(a: PF, m: Int, first: Int) -> Bool:
    """The Cholesky factor of the block at column `first`, the columns before it taken out already; False when a pivot is
    not positive."""
    var end = min(first + WHOLE_BLOCK, m)
    for j in range(first, end):  # the block's columns, each after the ones before it
        var d = a[j * m + j]
        for k in range(first, j):
            d = _nd_sub(d, _nd_mul(a[j * m + k], a[j * m + k]))
        if not (d > Float32(0)) or not (d < _nd_inf()):
            return False
        var s = opt_sqrt(d)
        a[j * m + j] = s
        for i in range(j + 1, end):
            var v = ftz(a[i * m + j])
            for k in range(first, j):
                v = trsm_term(a[i * m + k], a[j * m + k], v)
            a[i * m + j] = trsm_pivot(v, s)
    return True


@always_inline
def factor_panel_cell(a: PF, m: Int, first: Int, i: Int):
    """Row i below the block: its words in the block's columns."""
    for j in range(first, first + WHOLE_BLOCK):
        var v = ftz(a[i * m + j])
        for k in range(first, j):
            v = trsm_term(a[i * m + k], a[j * m + k], v)
        a[i * m + j] = trsm_pivot(v, a[j * m + j])


@always_inline
def factor_rest_cell(a: PF, m: Int, first: Int, i: Int, j: Int):
    """What the block's columns take from entry (i, j) behind them, j <= i."""
    if i == j:
        var d = a[i * m + i]
        for k in range(first, first + WHOLE_BLOCK):
            d = _nd_sub(d, _nd_mul(a[i * m + k], a[i * m + k]))
        a[i * m + i] = d
        return
    var v = ftz(a[i * m + j])
    for k in range(first, first + WHOLE_BLOCK):
        v = trsm_term(a[i * m + k], a[j * m + k], v)
    a[i * m + j] = v


# ---------------------------------------------------------------- the device


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(count: Int) -> Int:
    return ceildiv(max(count, 1), WHOLE_TPB)


def whole_load_kernel(plan: PF, x: PF, ws: PF, n: Int64):
    var t = _gid()
    if t < Int(n):
        ws[_slot_of(plan, t)] = x[t]


def whole_value_kernel(plan: PF, ws: PF, s: Int64, units: Int64):
    var e = _gid()
    if e < Int(units):
        whole_value_cell(plan, ws, Int(s), e)


def whole_seed_kernel(plan: PF, ws: PF, n: Int64, first: Int64, cols: Int64):
    """The unknowns' tangents: 1 for the column's own, 0 for every other. The tangents of column c stand behind the
    values, S words a column."""
    var t = _gid()
    if t < Int(n) * Int(cols):
        var c = t // Int(n)
        var unknown = t - c * Int(n)
        var slots = um_header(plan, UH_SLOTS)
        ws[slots * (1 + c) + _slot_of(plan, unknown)] = Float32(1) if unknown == Int(first) + c else Float32(0)


def whole_tangent_kernel(plan: PF, ws: PF, s: Int64, units: Int64, cols: Int64):
    var t = _gid()
    if t < Int(units) * Int(cols):
        var c = t // Int(units)
        whole_tangent_cell(plan, ws, ws + um_header(plan, UH_SLOTS) * (1 + c), Int(s), t - c * Int(units))


def whole_residual_kernel(plan: PF, ws: PF, y: PF, w: PF, dst: PF, m: Int64, stride: Int64, offset: Int64, flags: Int32):
    var e = _gid()
    if e < Int(m):
        dst[e * Int(stride) + Int(offset)] = whole_residual_cell(um_ref(plan, ws, um_header(plan, UH_OUT))[e], e, y, w,
                                                                 Int(flags))


def whole_column_kernel(plan: PF, ws: PF, w: PF, rows: PF, m: Int64, wide: Int64, first: Int64, cols: Int64, flags: Int32):
    """Entry (e, first + c) of J: the output's tangent, times the point's factor."""
    var t = _gid()
    if t < Int(m) * Int(cols):
        var c = t // Int(m)
        var e = t - c * Int(m)
        var o = um_header(plan, UH_OUT)
        var d = ws[um_header(plan, UH_SLOTS) * (1 + c) + o + e] if o >= 0 else Float32(0)
        if (Int(flags) & LSQ_HAS_W) != 0:
            d = _nd_mul(w[e], d)
        rows[e * Int(wide) + Int(first) + c] = d


def whole_block_kernel(l: PF, v: PF, m: Int64, cols: Int64, first: Int64):
    var c = _gid()
    if c < Int(cols):
        lower_block_cell(l, Int(m), v + c, Int(cols), Int(first))


def whole_rest_kernel(l: PF, v: PF, m: Int64, cols: Int64, first: Int64, below: Int64):
    var t = _gid()
    if t < Int(below) * Int(cols):
        var i = t // Int(cols)
        lower_rest_cell(l, Int(m), v + (t - i * Int(cols)), Int(cols), Int(first), Int(first) + WHOLE_BLOCK + i)


def whole_term_kernel(terms: PF, ws: PF, rho_at: Int64, m: Int64, loss: Int32, f_scale: Float32):
    var e = _gid()
    if e < Int(m):
        terms[e] = lsq_term_of(terms[e], Int(loss), f_scale, ws + Int(rho_at) + 3 * e)


def whole_scale_kernel(rows: PF, ws: PF, rho_at: Int64, m: Int64, n: Int64, loss: Int32, f_scale: Float32, flags: Int32):
    var e = _gid()
    if e < Int(m):
        lsq_row_scaled(rows + e * (Int(n) + 1), Int(n), Int(loss), f_scale, ws + Int(rho_at) + 3 * e,
                       (Int(flags) & LSQ_SCALED_R) != 0)


def factor_block_kernel(a: PF, m: Int64, first: Int64, status: MutPointer[Int32, MutAnyOrigin]):
    if _gid() == 0 and status[0] == 0:
        if not factor_block_cell(a, Int(m), Int(first)):
            status[0] = Int32(1)


def factor_panel_kernel(a: PF, m: Int64, first: Int64, below: Int64):
    var i = _gid()
    if i < Int(below):
        factor_panel_cell(a, Int(m), Int(first), Int(first) + WHOLE_BLOCK + i)


def factor_rest_kernel(a: PF, m: Int64, first: Int64, below: Int64):
    var t = _gid()
    if t < Int(below) * Int(below):
        var i = t // Int(below)
        var j = t - i * Int(below)
        var from_row = Int(first) + WHOLE_BLOCK
        if j <= i:
            factor_rest_cell(a, Int(m), Int(first), from_row + i, from_row + j)


def whole_instruction_units(plan: List[Float32]) -> List[Int]:
    """The words each instruction of the plan makes. Host, once a solve."""
    var made = List[Int]()
    var at = um_plan_header(plan, UH_INST)
    for s in range(um_plan_header(plan, UH_NINST)):  # small-loop(the program's instructions)
        var w = at + s * UI_WORDS
        made.append(whole_units(word_int(plan[w + UI_OP]), word_int(plan[w + UI_R]), word_int(plan[w + UI_C])))
    return made^


def _solve_device(ctx: DeviceContext, mut l: DeviceBuffer[DType.float32], mut v: DeviceBuffer[DType.float32], m: Int,
                  cols: Int) raises:
    """v <- L^-1 v, v's m x cols words row major. Enqueued only."""
    for first in range(0, m, WHOLE_BLOCK):  # driver-loop: over the triangle's blocks
        ctx.enqueue_function[whole_block_kernel](l.unsafe_ptr(), v.unsafe_ptr(), Int64(m), Int64(cols), Int64(first),
                                                 grid_dim=_grid(cols), block_dim=WHOLE_TPB)
        var below = m - first - WHOLE_BLOCK
        if below > 0:
            ctx.enqueue_function[whole_rest_kernel](
                l.unsafe_ptr(), v.unsafe_ptr(), Int64(m), Int64(cols), Int64(first), Int64(below),
                grid_dim=_grid(below * cols), block_dim=WHOLE_TPB)


def _values_device(ctx: DeviceContext, mut plan: DeviceBuffer[DType.float32], mut x: DeviceBuffer[DType.float32],
                   mut ws: DeviceBuffer[DType.float32], units: List[Int], n: Int) raises:
    """Every value of the program at x. Enqueued only."""
    ctx.enqueue_function[whole_load_kernel](plan.unsafe_ptr(), x.unsafe_ptr(), ws.unsafe_ptr(), Int64(n),
                                            grid_dim=_grid(n), block_dim=WHOLE_TPB)
    for s in range(len(units)):  # driver-loop: over the program's instructions
        ctx.enqueue_function[whole_value_kernel](plan.unsafe_ptr(), ws.unsafe_ptr(), Int64(s), Int64(units[s]),
                                                 grid_dim=_grid(units[s]), block_dim=WHOLE_TPB)


def whole_device_terms(
    ctx: DeviceContext, mut plan: DeviceBuffer[DType.float32], mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[DType.float32], mut w: DeviceBuffer[DType.float32], mut ws: DeviceBuffer[DType.float32],
    mut terms: DeviceBuffer[DType.float32], units: List[Int], m: Int, n: Int, rho_at: Int, flags: Int, loss: Int,
    f_scale: Float32,
) raises:
    """The m terms of the cost at x. Enqueued only."""
    _values_device(ctx, plan, x, ws, units, n)
    ctx.enqueue_function[whole_residual_kernel](
        plan.unsafe_ptr(), ws.unsafe_ptr(), y.unsafe_ptr(), w.unsafe_ptr(), terms.unsafe_ptr(), Int64(m), Int64(1), Int64(0),
        Int32(flags), grid_dim=_grid(m), block_dim=WHOLE_TPB)
    if (flags & LSQ_LOWER) != 0:
        _solve_device(ctx, w, terms, m, 1)
    ctx.enqueue_function[whole_term_kernel](terms.unsafe_ptr(), ws.unsafe_ptr(), Int64(rho_at), Int64(m), Int32(loss),
                                            f_scale, grid_dim=_grid(m), block_dim=WHOLE_TPB)


def whole_device_rows(
    ctx: DeviceContext, mut plan: DeviceBuffer[DType.float32], mut x: DeviceBuffer[DType.float32],
    mut y: DeviceBuffer[DType.float32], mut w: DeviceBuffer[DType.float32], mut ws: DeviceBuffer[DType.float32],
    mut rows: DeviceBuffer[DType.float32], units: List[Int], m: Int, n: Int, span: Int, rho_at: Int, flags: Int, loss: Int,
    f_scale: Float32,
) raises:
    """[J | r] at x, m x (n + 1) row major; `span`: the unknowns whose tangents the workspace holds. Enqueued only."""
    var wide = n + 1
    _values_device(ctx, plan, x, ws, units, n)
    ctx.enqueue_function[whole_residual_kernel](
        plan.unsafe_ptr(), ws.unsafe_ptr(), y.unsafe_ptr(), w.unsafe_ptr(), rows.unsafe_ptr(), Int64(m), Int64(wide),
        Int64(n), Int32(flags), grid_dim=_grid(m), block_dim=WHOLE_TPB)
    for first in range(0, n, span):  # driver-loop: over the runs of unknowns the workspace holds
        var cols = min(span, n - first)
        ctx.enqueue_function[whole_seed_kernel](plan.unsafe_ptr(), ws.unsafe_ptr(), Int64(n), Int64(first), Int64(cols),
                                                grid_dim=_grid(n * cols), block_dim=WHOLE_TPB)
        for s in range(len(units)):  # driver-loop: over the program's instructions
            ctx.enqueue_function[whole_tangent_kernel](
                plan.unsafe_ptr(), ws.unsafe_ptr(), Int64(s), Int64(units[s]), Int64(cols),
                grid_dim=_grid(units[s] * cols), block_dim=WHOLE_TPB)
        ctx.enqueue_function[whole_column_kernel](
            plan.unsafe_ptr(), ws.unsafe_ptr(), w.unsafe_ptr(), rows.unsafe_ptr(), Int64(m), Int64(wide), Int64(first),
            Int64(cols), Int32(flags), grid_dim=_grid(m * cols), block_dim=WHOLE_TPB)
    if (flags & LSQ_LOWER) != 0:
        _solve_device(ctx, w, rows, m, wide)
    ctx.enqueue_function[whole_scale_kernel](
        rows.unsafe_ptr(), ws.unsafe_ptr(), Int64(rho_at), Int64(m), Int64(n), Int32(loss), f_scale, Int32(flags),
        grid_dim=_grid(m), block_dim=WHOLE_TPB)


# ---------------------------------------------------------------- the host twin


def _solve_host(l_at: Int, v_at: Int, m: Int, cols: Int):
    for first in range(0, m, WHOLE_BLOCK):  # driver-loop: over the triangle's blocks

        def block(c: Int) {imm l_at, imm v_at, imm m, imm cols, imm first}:
            lower_block_cell(lsq_at(l_at), m, lsq_at(v_at) + c, cols, first)

        host_items(block, cols, cols * WHOLE_BLOCK * WHOLE_BLOCK // 2)

        def rest(i: Int) {imm l_at, imm v_at, imm m, imm cols, imm first}:
            for c in range(cols):  # one row's words
                lower_rest_cell(lsq_at(l_at), m, lsq_at(v_at) + c, cols, first, first + WHOLE_BLOCK + i)

        var below = m - first - WHOLE_BLOCK
        host_items(rest, below, below * cols * WHOLE_BLOCK)


def whole_host_open(plan: List[Float32], m: Int, n: Int, mut terms: List[Float32], mut scratch: List[Float32],
                    mut rows: List[Float32]):
    """The solve's words in a CPU library, made once: the terms, the rows, the program's values (2 S words), the losses'
    three words a row, and for each host task the tangents and one column of the Jacobian."""
    var slots = um_plan_header(plan, UH_SLOTS)
    terms = List[Float32](length=m, fill=Float32(0))
    rows = List[Float32](length=m * (n + 1), fill=Float32(0))
    scratch = List[Float32](length=2 * slots + 3 * m + _tasks(plan, n) * (slots + m), fill=Float32(0))


def _tasks(plan: List[Float32], n: Int) -> Int:
    return max(host_predict_task_count_work(n, n * len(plan)), 1)


def whole_host_terms(plan: List[Float32], x_at: Int, m: Int, y_at: Int, w_at: Int, flags: Int, loss: Int, f_scale: Float32,
                     mut terms: List[Float32], mut scratch: List[Float32]):
    """The m terms of the cost at the unknowns at x_at, into `terms`."""
    var slots = um_plan_header(plan, UH_SLOTS)
    var t_at = Int(terms.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())
    um_outputs(lsq_at(Int(plan.unsafe_ptr())), lsq_at(s_at), lsq_at(x_at), lsq_at(t_at))

    def residual(e: Int) {imm t_at, imm y_at, imm w_at, imm flags}:
        lsq_at(t_at)[e] = whole_residual_cell(lsq_at(t_at)[e], e, lsq_at(y_at), lsq_at(w_at), flags)

    host_items(residual, m, 2 * m)
    if (flags & LSQ_LOWER) != 0:
        _solve_host(w_at, t_at, m, 1)

    def term(e: Int) {imm t_at, imm s_at, imm slots, imm loss, imm f_scale}:
        lsq_at(t_at)[e] = lsq_term_of(lsq_at(t_at)[e], loss, f_scale, lsq_at(s_at) + 2 * slots + 3 * e)

    host_items(term, m, 8 * m)
    _ = len(plan)
    _ = len(terms)
    _ = len(scratch)


def whole_host_rows(plan: List[Float32], x_at: Int, m: Int, n: Int, y_at: Int, w_at: Int, flags: Int, loss: Int,
                    f_scale: Float32, mut rows: List[Float32], mut scratch: List[Float32]):
    """[J | r] at the unknowns at x_at into rows, m x (n + 1) row major."""
    var slots = um_plan_header(plan, UH_SLOTS)
    var wide = n + 1
    var p_at = Int(plan.unsafe_ptr())
    var r_at = Int(rows.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())
    var tasks = _tasks(plan, n)
    var chunk = ceildiv(n, tasks)
    var own = 2 * slots + 3 * m  # the tasks' words: each its tangents, then its column
    um_outputs(lsq_at(p_at), lsq_at(s_at), lsq_at(x_at), lsq_at(s_at) + own + slots)

    def residual(e: Int) {imm s_at, imm r_at, imm y_at, imm w_at, imm own, imm slots, imm wide, imm flags}:
        lsq_at(r_at)[e * wide + wide - 1] = whole_residual_cell(lsq_at(s_at)[own + slots + e], e, lsq_at(y_at), lsq_at(w_at),
                                                                flags)

    host_items(residual, m, 2 * m)

    def task(u: Int) {imm p_at, imm s_at, imm r_at, imm w_at, imm own, imm slots, imm wide, imm m, imm n, imm chunk,
                      imm flags}:
        var tan = lsq_at(s_at) + own + u * (slots + m)
        var col = tan + slots
        for k in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's columns)
            um_jacobian_column(lsq_at(p_at), lsq_at(s_at), tan, k, col)
            for e in range(m):  # native data loop (one column)
                lsq_at(r_at)[e * wide + k] = _nd_mul(lsq_at(w_at)[e], col[e]) if (flags & LSQ_HAS_W) != 0 else col[e]

    host_parallelize(task, tasks)
    if (flags & LSQ_LOWER) != 0:
        _solve_host(w_at, r_at, m, wide)

    def scaled(e: Int) {imm r_at, imm s_at, imm slots, imm wide, imm n, imm loss, imm f_scale, imm flags}:
        lsq_row_scaled(lsq_at(r_at) + e * wide, n, loss, f_scale, lsq_at(s_at) + 2 * slots + 3 * e,
                       (flags & LSQ_SCALED_R) != 0)

    host_items(scaled, m, m * wide)
    _ = len(plan)
    _ = len(rows)
    _ = len(scratch)


# ---------------------------------------------------------------- the covariance's factor


def lsq_lower_factor(mut a: List[Float32], m: Int) raises -> Bool:
    """In place: the lower triangle of the symmetric m x m matrix becomes its Cholesky factor, on the library's column;
    False when it is not positive definite."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var a_at = Int(a.unsafe_ptr())
        var good = True
        for first in range(0, m, WHOLE_BLOCK):  # driver-loop: over the factor's blocks
            good = factor_block_cell(lsq_at(a_at), m, first)
            if not good:
                break
            var below = m - first - WHOLE_BLOCK

            def panel(i: Int) {imm a_at, imm m, imm first}:
                factor_panel_cell(lsq_at(a_at), m, first, first + WHOLE_BLOCK + i)

            host_items(panel, below, below * WHOLE_BLOCK * WHOLE_BLOCK // 2)

            def rest(i: Int) {imm a_at, imm m, imm first}:
                for j in range(i + 1):  # one row, up to its diagonal
                    factor_rest_cell(lsq_at(a_at), m, first, first + WHOLE_BLOCK + i, first + WHOLE_BLOCK + j)

            host_items(rest, below, below * below * WHOLE_BLOCK // 2)
        _ = len(a)
        return good
    else:
        var ctx = process_ctx[_DEVCTX_SLOT]()
        var d = transfer_upload_list[DType.float32](ctx, a, m * m, m * m)
        var status = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(status, Int32(0))
        for first in range(0, m, WHOLE_BLOCK):  # driver-loop: over the factor's blocks
            ctx.enqueue_function[factor_block_kernel](d.unsafe_ptr(), Int64(m), Int64(first), status.unsafe_ptr(),
                                                      grid_dim=1, block_dim=1)
            var below = m - first - WHOLE_BLOCK
            if below > 0:
                ctx.enqueue_function[factor_panel_kernel](d.unsafe_ptr(), Int64(m), Int64(first), Int64(below),
                                                          grid_dim=_grid(below), block_dim=WHOLE_TPB)
                ctx.enqueue_function[factor_rest_kernel](d.unsafe_ptr(), Int64(m), Int64(first), Int64(below),
                                                         grid_dim=_grid(below * below), block_dim=WHOLE_TPB)
        var said: List[Int32] = [Int32(0)]
        ctx.enqueue_copy(dst_ptr=said.unsafe_ptr(), src_buf=status)
        a = _download(ctx, d, m * m)  # (waits: the copy above is done too)
        var good = said[0] == 0
        _ = d^
        _ = status^
        return good
