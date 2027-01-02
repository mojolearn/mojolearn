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
                (usermodel/eval.mojo `um_forward_element`); for the Jacobian a thread a word and an unknown (`whole_tangent_cell`), as many
                unknowns side by side as the workspace holds. The arithmetic of a word is usermodel/eval.mojo's own cells, so
                a CPU library, which walks the instructions with `um_outputs` and a task an unknown with
                `um_jacobian_column`, makes the same words.
  sigma         the covariance L L^T is factored once (`lsq_lower_factor`, `lsq_factor_there`) and L is solved against every column of [J | r]:
                WHOLE_BLOCK rows at a time, a thread a column for the block itself, then a thread an entry for what it takes
                from the rows below. An entry's terms are taken in ascending order, as optimize/linalg_body.mojo's
                `opt_cholesky` and pmx/words.mojo's `pmx_forward_solve` take them, on the one substitution cell.
  the loss      a thread a row (optimize/lsq_cells.mojo `lsq_term_of`, `lsq_row_scaled`).

THE WORD W (lane S10e) is pkpd/width_steps.mojo's, a float32 or a binary64 in 64 bits; an instance holds no trace of the other.

No state: the device's words are the solve's (`LsqDevice`), the host's the caller's lists."""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.host_column import host_items
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from core.width_words import uflush, ult, upos_inf
from optimize.lsq_cells import (
    LSQ_HAS_W, LSQ_HAS_Y, LSQ_LOWER, LSQ_SCALED_R, LSQ_STANDING, lsq_row_scaled, lsq_term_of,
)
from optimize.width_vectors import is_pos, wbytes, wone, word_at, wpivot, wterm, wzero
from pkpd.width_steps import WPtr, om, os, osqrt
from usermodel.eval import (
    _dot_one, _reduce_one, um_binary_tangent, um_forward_element, um_header, um_jacobian_column, um_outputs, um_ref,
    um_unary_slope,
)
from usermodel.arith import word_int, uadd, umul
from usermodel.lower import um_plan_header
from usermodel.words import (
    UH_INST, UH_NIN, UH_NINST, UH_OUT, UH_OUTN, UH_SLOTS, UI_A, UI_B, UI_C, UI_DST, UI_F, UI_K, UI_OP, UI_R, UI_SAC,
    UI_SAR, UI_SBC, UI_SBR, UI_WORDS, UO_DETACH, UO_REDUCE, uh_in_size, uh_in_slot, um_is_binary, um_is_unary,
)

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
def _slot_of[W: DType, //](plan: WPtr[W], unknown: Int) -> Int:
    """The scratch word of an unknown (the inputs' words in program order)."""
    var at = 0
    for k in range(um_header[W](plan, UH_NIN)):  # the program's inputs
        var n = um_header[W](plan, uh_in_size(k))
        if unknown < at + n:
            return um_header[W](plan, uh_in_slot(k)) + unknown - at
        at += n
    return 0


@always_inline
def whole_tangent_cell[W: DType, //](plan: WPtr[W], val: WPtr[W], tan: WPtr[W], s: Int, e: Int):
    """The derivative of word e of instruction s along the unknown whose tangents stand at `tan` (`um_tangent_span`'s
    element); `val` holds every value."""
    var w = plan.unsafe_offset(um_header[W](plan, UH_INST)).unsafe_offset(s * UI_WORDS)
    var op = word_int(w[unsafe_offset=UI_OP])
    var rd = word_int(w[unsafe_offset=UI_DST])
    var ra = word_int(w[unsafe_offset=UI_A])
    var rb = word_int(w[unsafe_offset=UI_B])
    var y = um_ref[W](plan, val, rd)
    var a = um_ref[W](plan, val, ra)
    var has_a = ra >= 0  # a constant has no tangent
    var ta = tan.unsafe_offset(ra)    # read only when has_a
    var sar = word_int(w[unsafe_offset=UI_SAR])
    var sac = word_int(w[unsafe_offset=UI_SAC])
    var kk = word_int(w[unsafe_offset=UI_K])
    if op == UO_REDUCE:
        tan[unsafe_offset=rd + e] = _reduce_one[W](ta, e * sar, sac, kk) if has_a else wzero[W]()
        return
    var cols = word_int(w[unsafe_offset=UI_C])
    var i = e // cols
    var j = e - i * cols
    var ia = i * sar + j * sac
    if um_is_unary(op):
        if has_a and op != UO_DETACH:
            tan[unsafe_offset=rd + e] = umul(ta[unsafe_offset=ia], um_unary_slope(op, a[unsafe_offset=ia], y[unsafe_offset=e], w[unsafe_offset=UI_F]))
        else:
            tan[unsafe_offset=rd + e] = wzero[W]()
        return
    var b = um_ref[W](plan, val, rb)
    var has_b = rb >= 0
    var tb = tan.unsafe_offset(rb)    # read only when has_b
    var sbr = word_int(w[unsafe_offset=UI_SBR])
    var sbc = word_int(w[unsafe_offset=UI_SBC])
    if um_is_binary(op):
        var ib = i * sbr + j * sbc
        tan[unsafe_offset=rd + e] = um_binary_tangent[W](op, a[unsafe_offset=ia], b[unsafe_offset=ib], y, e, ta, ia, has_a, tb, ib, has_b)
        return
    var acc = wzero[W]()
    if has_a:
        acc = _dot_one[W](ta, i * sar, sac, b, j * sbc, sbr, kk)
    if has_b:
        acc = uadd(acc, _dot_one[W](a, i * sar, sac, tb, j * sbc, sbr, kk))
    tan[unsafe_offset=rd + e] = acc


@always_inline
def whole_residual_cell[W: DType, //](r: Scalar[W], e: Int, y: WPtr[W], w: WPtr[W], flags: Int) -> Scalar[W]:
    """The program's word e less the data's, times the point's factor."""
    var v = r
    if (flags & LSQ_HAS_Y) != 0:
        v = os(v, y[unsafe_offset=e])
    if (flags & LSQ_HAS_W) != 0:
        v = om(w[unsafe_offset=e], v)
    return v


# ---------------------------------------------------------------- the triangle


#: which triangle of its m x m matrix a solve reads, chosen when it is compiled (lane w1006: a QR's upper triangle R is
#: solved by these same two cells, for optimize/lsq_model.mojo). In each the unknowns are taken in the order the triangle
#: gives them, and row i below is the i-th of that order
comptime TRI_LOWER = 0   # L v = b, L row major: the first unknown first
comptime TRI_UPPER = 1   # R v = b, R row major above its diagonal: the last unknown first
comptime TRI_TURNED = 2  # R^T v = b, of the same R: the first unknown first


@always_inline
def _tri_at[FORM: Int](ld: Int, m: Int, i: Int, k: Int) -> Int:
    """Where the entry of row i and unknown k (k <= i in the solve's order) stands, `ld` words between the matrix's
    rows."""
    comptime if FORM == TRI_UPPER:
        return (m - 1 - i) * ld + m - 1 - k
    elif FORM == TRI_TURNED:
        return k * ld + i
    else:
        return i * ld + k


@always_inline
def _tri_row[FORM: Int](m: Int, i: Int) -> Int:
    """The unknown that is the i-th of the solve's order."""
    comptime if FORM == TRI_UPPER:
        return m - 1 - i
    else:
        return i


@always_inline
def tri_block_cell[W: DType, //, FORM: Int](l: WPtr[W], ld: Int, m: Int, v: WPtr[W], stride: Int, first: Int):
    """Rows first .. first + WHOLE_BLOCK - 1 of the solve, the rows before them taken out already: v's words `stride`
    apart."""
    for i in range(first, min(first + WHOLE_BLOCK, m)):  # the block's rows, each after the ones before it
        var acc = uflush(v[unsafe_offset=_tri_row[FORM](m, i) * stride])
        for k in range(first, i):
            acc = wterm(l[unsafe_offset=_tri_at[FORM](ld, m, i, k)], v[unsafe_offset=_tri_row[FORM](m, k) * stride], acc)
        v[unsafe_offset=_tri_row[FORM](m, i) * stride] = wpivot(acc, l[unsafe_offset=_tri_at[FORM](ld, m, i, i)])


@always_inline
def tri_rest_cell[W: DType, //, FORM: Int](l: WPtr[W], ld: Int, m: Int, v: WPtr[W], stride: Int, first: Int, i: Int):
    """What the solved block takes from row i below it."""
    var acc = uflush(v[unsafe_offset=_tri_row[FORM](m, i) * stride])
    for k in range(first, first + WHOLE_BLOCK):
        acc = wterm(l[unsafe_offset=_tri_at[FORM](ld, m, i, k)], v[unsafe_offset=_tri_row[FORM](m, k) * stride], acc)
    v[unsafe_offset=_tri_row[FORM](m, i) * stride] = acc


@always_inline
def factor_block_cell[W: DType, //](a: WPtr[W], m: Int, first: Int) -> Bool:
    """The Cholesky factor of the block at column `first`, the columns before it taken out already; False when a pivot is
    not positive."""
    var end = min(first + WHOLE_BLOCK, m)
    for j in range(first, end):  # the block's columns, each after the ones before it
        var d = a[unsafe_offset=j * m + j]
        for k in range(first, j):
            d = os(d, om(a[unsafe_offset=j * m + k], a[unsafe_offset=j * m + k]))
        if not is_pos(d) or not ult(d, upos_inf[W]()):
            return False
        var s = osqrt(d)
        a[unsafe_offset=j * m + j] = s
        for i in range(j + 1, end):
            var v = uflush(a[unsafe_offset=i * m + j])
            for k in range(first, j):
                v = wterm(a[unsafe_offset=i * m + k], a[unsafe_offset=j * m + k], v)
            a[unsafe_offset=i * m + j] = wpivot(v, s)
    return True


@always_inline
def factor_panel_cell[W: DType, //](a: WPtr[W], m: Int, first: Int, i: Int):
    """Row i below the block: its words in the block's columns."""
    for j in range(first, first + WHOLE_BLOCK):
        var v = uflush(a[unsafe_offset=i * m + j])
        for k in range(first, j):
            v = wterm(a[unsafe_offset=i * m + k], a[unsafe_offset=j * m + k], v)
        a[unsafe_offset=i * m + j] = wpivot(v, a[unsafe_offset=j * m + j])


@always_inline
def factor_rest_cell[W: DType, //](a: WPtr[W], m: Int, first: Int, i: Int, j: Int):
    """What the block's columns take from entry (i, j) behind them, j <= i."""
    if i == j:
        var d = a[unsafe_offset=i * m + i]
        for k in range(first, first + WHOLE_BLOCK):
            d = os(d, om(a[unsafe_offset=i * m + k], a[unsafe_offset=i * m + k]))
        a[unsafe_offset=i * m + i] = d
        return
    var v = uflush(a[unsafe_offset=i * m + j])
    for k in range(first, first + WHOLE_BLOCK):
        v = wterm(a[unsafe_offset=i * m + k], a[unsafe_offset=j * m + k], v)
    a[unsafe_offset=i * m + j] = v


# ---------------------------------------------------------------- the device


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(count: Int) -> Int:
    return ceildiv(max(count, 1), WHOLE_TPB)


def whole_load_kernel[W: DType](plan: WPtr[W], x: WPtr[W], ws: WPtr[W], n: Int64):
    var t = _gid()
    if t < Int(n):
        ws[unsafe_offset=_slot_of(plan, t)] = x[unsafe_offset=t]


def whole_value_kernel[W: DType](plan: WPtr[W], ws: WPtr[W], s: Int64, units: Int64):
    var e = _gid()
    if e < Int(units):
        um_forward_element[W](plan, ws, Int(s), e)


def whole_seed_kernel[W: DType](plan: WPtr[W], ws: WPtr[W], n: Int64, first: Int64, cols: Int64):
    """The unknowns' tangents: 1 for the column's own, 0 for every other. The tangents of column c stand behind the
    values, S words a column."""
    var t = _gid()
    if t < Int(n) * Int(cols):
        var c = t // Int(n)
        var unknown = t - c * Int(n)
        var slots = um_header[W](plan, UH_SLOTS)
        ws[unsafe_offset=slots * (1 + c) + _slot_of(plan, unknown)] = wone[W]() if unknown == Int(first) + c else wzero[W]()


def whole_tangent_kernel[W: DType](plan: WPtr[W], ws: WPtr[W], s: Int64, units: Int64, cols: Int64):
    var t = _gid()
    if t < Int(units) * Int(cols):
        var c = t // Int(units)
        whole_tangent_cell(plan, ws, ws.unsafe_offset(um_header[W](plan, UH_SLOTS) * (1 + c)), Int(s), t - c * Int(units))


def whole_residual_kernel[W: DType](plan: WPtr[W], ws: WPtr[W], y: WPtr[W], w: WPtr[W], dst: WPtr[W], m: Int64, stride: Int64, offset: Int64, flags: Int32):
    var e = _gid()
    if e < Int(m):
        dst[unsafe_offset=e * Int(stride) + Int(offset)] = whole_residual_cell(um_ref[W](plan, ws, um_header[W](plan, UH_OUT))[unsafe_offset=e], e, y, w,
                                                                 Int(flags))


def whole_column_kernel[W: DType](plan: WPtr[W], ws: WPtr[W], w: WPtr[W], rows: WPtr[W], m: Int64, wide: Int64, first: Int64, cols: Int64, flags: Int32):
    """Entry (e, first + c) of J: the output's tangent, times the point's factor."""
    var t = _gid()
    if t < Int(m) * Int(cols):
        var c = t // Int(m)
        var e = t - c * Int(m)
        var o = um_header[W](plan, UH_OUT)
        var d = ws[unsafe_offset=um_header[W](plan, UH_SLOTS) * (1 + c) + o + e] if o >= 0 else wzero[W]()
        if (Int(flags) & LSQ_HAS_W) != 0:
            d = om(w[unsafe_offset=e], d)
        rows[unsafe_offset=e * Int(wide) + Int(first) + c] = d


def tri_block_kernel[W: DType, FORM: Int](l: WPtr[W], v: WPtr[W], ld: Int64, m: Int64, cols: Int64, first: Int64):
    var c = _gid()
    if c < Int(cols):
        tri_block_cell[FORM](l, Int(ld), Int(m), v.unsafe_offset(c), Int(cols), Int(first))


def tri_rest_kernel[W: DType, FORM: Int](l: WPtr[W], v: WPtr[W], ld: Int64, m: Int64, cols: Int64, first: Int64, below: Int64):
    var t = _gid()
    if t < Int(below) * Int(cols):
        var i = t // Int(cols)
        tri_rest_cell[FORM](l, Int(ld), Int(m), v.unsafe_offset(t - i * Int(cols)), Int(cols), Int(first),
                            Int(first) + WHOLE_BLOCK + i)


def whole_term_kernel[W: DType](terms:WPtr[W], ws: WPtr[W], rho_at: Int64, m: Int64, loss: Int32, f_scale: Scalar[W]):
    var e = _gid()
    if e < Int(m):
        terms[unsafe_offset=e] = lsq_term_of(terms[unsafe_offset=e], Int(loss), f_scale, ws.unsafe_offset(Int(rho_at)).unsafe_offset(3 * e))


def whole_scale_kernel[W: DType](rows:WPtr[W], ws: WPtr[W], rho_at: Int64, m: Int64, n: Int64, loss: Int32, f_scale: Scalar[W], flags: Int32):
    var e = _gid()
    if e < Int(m):
        lsq_row_scaled(rows.unsafe_offset(e * (Int(n) + 1)), Int(n), Int(loss), f_scale, ws.unsafe_offset(Int(rho_at)).unsafe_offset(3 * e),
                       (Int(flags) & LSQ_SCALED_R) != 0)


def factor_block_kernel[W: DType](a: WPtr[W], m: Int64, first: Int64, status: MutPointer[Int32, MutAnyOrigin]):
    if _gid() == 0 and status[unsafe_offset=0] == 0:
        if not factor_block_cell(a, Int(m), Int(first)):
            status[unsafe_offset=0] = Int32(1)


def factor_panel_kernel[W: DType](a: WPtr[W], m: Int64, first: Int64, below: Int64):
    var i = _gid()
    if i < Int(below):
        factor_panel_cell(a, Int(m), Int(first), Int(first) + WHOLE_BLOCK + i)


def factor_rest_kernel[W: DType](a: WPtr[W], m: Int64, first: Int64, below: Int64):
    var t = _gid()
    if t < Int(below) * Int(below):
        var i = t // Int(below)
        var j = t - i * Int(below)
        var from_row = Int(first) + WHOLE_BLOCK
        if j <= i:
            factor_rest_cell(a, Int(m), Int(first), from_row + i, from_row + j)


def whole_instruction_units[W: DType, //](plan: List[Scalar[W]]) -> List[Int]:
    """The words each instruction of the plan makes. Host, once a solve."""
    var made = List[Int]()
    var at = um_plan_header(plan, UH_INST)
    for s in range(um_plan_header(plan, UH_NINST)):  # small-loop(the program's instructions)
        var w = at + s * UI_WORDS
        made.append(whole_units(word_int(plan[w + UI_OP]), word_int(plan[w + UI_R]), word_int(plan[w + UI_C])))
    return made^


def tri_solve_device[W: DType, //, FORM: Int](ctx: DeviceContext, l: WPtr[W], v: WPtr[W], ld: Int, m: Int, cols: Int) raises:
    """v <- the solution of the m x m triangle at l (FORM; `ld` words between its rows) for v's m x cols words, row major.
    Enqueued only: the caller names both buffers past its wait."""
    for first in range(0, m, WHOLE_BLOCK):  # driver-loop: over the triangle's blocks
        ctx.enqueue_function[tri_block_kernel[W, FORM]](l, v, Int64(ld), Int64(m), Int64(cols), Int64(first),
                                                     grid_dim=_grid(cols), block_dim=WHOLE_TPB)
        var below = m - first - WHOLE_BLOCK
        if below > 0:
            ctx.enqueue_function[tri_rest_kernel[W, FORM]](
                l, v, Int64(ld), Int64(m), Int64(cols), Int64(first), Int64(below), grid_dim=_grid(below * cols),
                block_dim=WHOLE_TPB)


def _values_device[W: DType, //](ctx: DeviceContext, mut plan: DeviceBuffer[W], mut x: DeviceBuffer[W],
                   mut ws: DeviceBuffer[W], units: List[Int], n: Int) raises:
    """Every value of the program at x. Enqueued only."""
    ctx.enqueue_function[whole_load_kernel[W]](plan.unsafe_ptr(), x.unsafe_ptr(), ws.unsafe_ptr(), Int64(n),
                                            grid_dim=_grid(n), block_dim=WHOLE_TPB)
    for s in range(len(units)):  # driver-loop: over the program's instructions
        ctx.enqueue_function[whole_value_kernel[W]](plan.unsafe_ptr(), ws.unsafe_ptr(), Int64(s), Int64(units[s]),
                                                 grid_dim=_grid(units[s]), block_dim=WHOLE_TPB)


def whole_device_terms[W: DType, //](
    ctx: DeviceContext, mut plan: DeviceBuffer[W], mut x: DeviceBuffer[W],
    mut y: DeviceBuffer[W], mut w: DeviceBuffer[W], mut ws: DeviceBuffer[W],
    mut terms: DeviceBuffer[W], units: List[Int], m: Int, n: Int, rho_at: Int, flags: Int, loss: Int,
    f_scale: Scalar[W],
) raises:
    """The m terms of the cost at x. Enqueued only."""
    _values_device(ctx, plan, x, ws, units, n)
    whole_terms_behind(ctx, plan, y, w, ws, terms, m, rho_at, flags, loss, f_scale)


def whole_terms_behind[W: DType, //](
    ctx: DeviceContext, mut plan: DeviceBuffer[W], mut y: DeviceBuffer[W],
    mut w: DeviceBuffer[W], mut ws: DeviceBuffer[W], mut terms: DeviceBuffer[W], m: Int,
    rho_at: Int, flags: Int, loss: Int, f_scale: Scalar[W],
) raises:
    """`whole_device_terms` behind the program's values, which stand in `ws` (lane w1255: or were left there by a replay,
    optimize/lsq_asked.mojo). Enqueued only."""
    ctx.enqueue_function[whole_residual_kernel[W]](
        plan.unsafe_ptr(), ws.unsafe_ptr(), y.unsafe_ptr(), w.unsafe_ptr(), terms.unsafe_ptr(), Int64(m), Int64(1), Int64(0),
        Int32(flags), grid_dim=_grid(m), block_dim=WHOLE_TPB)
    if (flags & LSQ_LOWER) != 0:
        tri_solve_device[TRI_LOWER](ctx, w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                    terms.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), m, m, 1)
    ctx.enqueue_function[whole_term_kernel[W]](terms.unsafe_ptr(), ws.unsafe_ptr(), Int64(rho_at), Int64(m), Int32(loss),
                                            f_scale, grid_dim=_grid(m), block_dim=WHOLE_TPB)


def whole_device_rows[W: DType, //](
    ctx: DeviceContext, mut plan: DeviceBuffer[W], mut x: DeviceBuffer[W],
    mut y: DeviceBuffer[W], mut w: DeviceBuffer[W], mut ws: DeviceBuffer[W],
    mut rows: DeviceBuffer[W], units: List[Int], m: Int, n: Int, span: Int, rho_at: Int, flags: Int, loss: Int,
    f_scale: Scalar[W],
) raises:
    """[J | r] at x, m x (n + 1) row major; `span`: the unknowns whose tangents the workspace holds. Enqueued only."""
    var wide = n + 1
    if (flags & LSQ_STANDING) == 0:
        _values_device(ctx, plan, x, ws, units, n)
    ctx.enqueue_function[whole_residual_kernel[W]](
        plan.unsafe_ptr(), ws.unsafe_ptr(), y.unsafe_ptr(), w.unsafe_ptr(), rows.unsafe_ptr(), Int64(m), Int64(wide),
        Int64(n), Int32(flags), grid_dim=_grid(m), block_dim=WHOLE_TPB)
    for first in range(0, n, span):  # driver-loop: over the runs of unknowns the workspace holds
        var cols = min(span, n - first)
        ctx.enqueue_function[whole_seed_kernel[W]](plan.unsafe_ptr(), ws.unsafe_ptr(), Int64(n), Int64(first), Int64(cols),
                                                grid_dim=_grid(n * cols), block_dim=WHOLE_TPB)
        for s in range(len(units)):  # driver-loop: over the program's instructions
            ctx.enqueue_function[whole_tangent_kernel[W]](
                plan.unsafe_ptr(), ws.unsafe_ptr(), Int64(s), Int64(units[s]), Int64(cols),
                grid_dim=_grid(units[s] * cols), block_dim=WHOLE_TPB)
        ctx.enqueue_function[whole_column_kernel[W]](
            plan.unsafe_ptr(), ws.unsafe_ptr(), w.unsafe_ptr(), rows.unsafe_ptr(), Int64(m), Int64(wide), Int64(first),
            Int64(cols), Int32(flags), grid_dim=_grid(m * cols), block_dim=WHOLE_TPB)
    whole_rows_behind(ctx, w, ws, rows, m, n, rho_at, flags, loss, f_scale)


def whole_rows_behind[W: DType, //](
    ctx: DeviceContext, mut w: DeviceBuffer[W], mut ws: DeviceBuffer[W],
    mut rows: DeviceBuffer[W], m: Int, n: Int, rho_at: Int, flags: Int, loss: Int, f_scale: Scalar[W],
) raises:
    """`whole_device_rows` behind the rows [J | r] weighted by the points' factors: the covariance's triangle, the loss.
    Enqueued only."""
    var wide = n + 1
    if (flags & LSQ_LOWER) != 0:
        tri_solve_device[TRI_LOWER](ctx, w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                    rows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), m, m, wide)
    ctx.enqueue_function[whole_scale_kernel[W]](
        rows.unsafe_ptr(), ws.unsafe_ptr(), Int64(rho_at), Int64(m), Int64(n), Int32(loss), f_scale, Int32(flags),
        grid_dim=_grid(m), block_dim=WHOLE_TPB)


# ---------------------------------------------------------------- the host twin


def tri_solve_host[FORM: Int, W: DType = DType.float32](l_at: Int, v_at: Int, ld: Int, m: Int, cols: Int):
    """`tri_solve_device` in a CPU library, the words at the two addresses."""
    for first in range(0, m, WHOLE_BLOCK):  # driver-loop: over the triangle's blocks

        def block(c: Int) {imm l_at, imm v_at, imm ld, imm m, imm cols, imm first}:
            tri_block_cell[FORM](word_at[W](l_at), ld, m, word_at[W](v_at).unsafe_offset(c), cols, first)

        host_items(block, cols, cols * WHOLE_BLOCK * WHOLE_BLOCK // 2)

        def rest(i: Int) {imm l_at, imm v_at, imm ld, imm m, imm cols, imm first}:
            for c in range(cols):  # one row's words
                tri_rest_cell[FORM](word_at[W](l_at), ld, m, word_at[W](v_at).unsafe_offset(c), cols, first,
                                    first + WHOLE_BLOCK + i)

        var below = m - first - WHOLE_BLOCK
        host_items(rest, below, below * cols * WHOLE_BLOCK)


def whole_host_open[W: DType, //](plan: List[Scalar[W]], m: Int, n: Int, mut terms: List[Scalar[W]], mut scratch: List[Scalar[W]],
                    mut rows: List[Scalar[W]]):
    """The solve's words in a CPU library, made once: the terms, the rows, the program's values (2 S words), the losses'
    three words a row, and for each host task the tangents and one column of the Jacobian."""
    var slots = um_plan_header(plan, UH_SLOTS)
    terms = List[Scalar[W]](length=m, fill=wzero[W]())
    rows = List[Scalar[W]](length=m * (n + 1), fill=wzero[W]())
    scratch = List[Scalar[W]](length=2 * slots + 3 * m + _tasks(plan, n) * (slots + m), fill=wzero[W]())


def _tasks[W: DType, //](plan: List[Scalar[W]], n: Int) -> Int:
    return max(host_predict_task_count_work(n, n * len(plan)), 1)


def whole_host_terms[W: DType, //](plan: List[Scalar[W]], x_at: Int, m: Int, y_at: Int, w_at: Int, flags: Int, loss: Int, f_scale: Scalar[W],
                     mut terms: List[Scalar[W]], mut scratch: List[Scalar[W]]):
    """The m terms of the cost at the unknowns at x_at, into `terms`."""
    var slots = um_plan_header(plan, UH_SLOTS)
    var t_at = Int(terms.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())
    um_outputs[W](word_at[W](Int(plan.unsafe_ptr())), word_at[W](s_at), word_at[W](x_at), word_at[W](t_at))
    whole_host_terms_behind(slots, m, y_at, w_at, flags, loss, f_scale, t_at, s_at)
    _ = len(plan)
    _ = len(terms)
    _ = len(scratch)


def whole_host_terms_behind[W: DType, //](slots: Int, m: Int, y_at: Int, w_at: Int, flags: Int, loss: Int, f_scale: Scalar[W], t_at: Int,
                            s_at: Int):
    """`whole_host_terms` behind the program's words, which stand at t_at (lane w1255: or were left there by a replay); the
    caller names the lists of t_at and s_at again after it."""

    def residual(e: Int) {imm t_at, imm y_at, imm w_at, imm flags}:
        word_at[W](t_at)[unsafe_offset=e] = whole_residual_cell(word_at[W](t_at)[unsafe_offset=e], e, word_at[W](y_at), word_at[W](w_at), flags)

    host_items(residual, m, 2 * m)
    if (flags & LSQ_LOWER) != 0:
        tri_solve_host[TRI_LOWER, W](w_at, t_at, m, m, 1)

    def term(e: Int) {imm t_at, imm s_at, imm slots, imm loss, imm f_scale}:
        word_at[W](t_at)[unsafe_offset=e] = lsq_term_of(word_at[W](t_at)[unsafe_offset=e], loss, f_scale, word_at[W](s_at).unsafe_offset(2 * slots).unsafe_offset(3 * e))

    host_items(term, m, 8 * m)


def whole_host_outputs[W: DType](p_at: Int, s_at: Int, x_at: Int, dst_at: Int, m: Int, flags: Int):
    """The program's m words at x into dst, from its values at s_at: made here, or (LSQ_STANDING) as the terms left them."""
    if (flags & LSQ_STANDING) == 0:
        um_outputs[W](word_at[W](p_at), word_at[W](s_at), word_at[W](x_at), word_at[W](dst_at))
        return
    var o = um_ref[W](word_at[W](p_at), word_at[W](s_at), um_header[W](word_at[W](p_at), UH_OUT))
    for e in range(m):  # native data loop (the program's words)
        word_at[W](dst_at)[unsafe_offset=e] = o[unsafe_offset=e]


def whole_host_rows[W: DType, //](plan: List[Scalar[W]], x_at: Int, m: Int, n: Int, y_at: Int, w_at: Int, flags: Int, loss: Int,
                    f_scale: Scalar[W], mut rows: List[Scalar[W]], mut scratch: List[Scalar[W]]):
    """[J | r] at the unknowns at x_at into rows, m x (n + 1) row major."""
    var slots = um_plan_header(plan, UH_SLOTS)
    var wide = n + 1
    var p_at = Int(plan.unsafe_ptr())
    var r_at = Int(rows.unsafe_ptr())
    var s_at = Int(scratch.unsafe_ptr())
    var tasks = _tasks(plan, n)
    var chunk = ceildiv(n, tasks)
    var own = 2 * slots + 3 * m  # the tasks' words: each its tangents, then its column
    whole_host_outputs[W](p_at, s_at, x_at, s_at + wbytes[W]() * (own + slots), m, flags)

    def residual(e: Int) {imm s_at, imm r_at, imm y_at, imm w_at, imm own, imm slots, imm wide, imm flags}:
        word_at[W](r_at)[unsafe_offset=e * wide + wide - 1] = whole_residual_cell(word_at[W](s_at)[unsafe_offset=own + slots + e], e, word_at[W](y_at), word_at[W](w_at),
                                                                flags)

    host_items(residual, m, 2 * m)

    def task(u: Int) {imm p_at, imm s_at, imm r_at, imm w_at, imm own, imm slots, imm wide, imm m, imm n, imm chunk,
                      imm flags}:
        var tan = word_at[W](s_at).unsafe_offset(own).unsafe_offset(u * (slots + m))
        var col = tan.unsafe_offset(slots)
        for k in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's columns)
            um_jacobian_column[W](word_at[W](p_at), word_at[W](s_at), tan, k, col)
            for e in range(m):  # native data loop (one column)
                word_at[W](r_at)[unsafe_offset=e * wide + k] = om(word_at[W](w_at)[unsafe_offset=e], col[unsafe_offset=e]) if (flags & LSQ_HAS_W) != 0 else col[unsafe_offset=e]

    host_parallelize(task, tasks)
    whole_host_rows_behind(slots, m, n, w_at, flags, loss, f_scale, r_at, s_at)
    _ = len(plan)
    _ = len(rows)
    _ = len(scratch)


def whole_host_rows_behind[W: DType, //](slots: Int, m: Int, n: Int, w_at: Int, flags: Int, loss: Int, f_scale: Scalar[W], r_at: Int,
                           s_at: Int):
    """`whole_rows_behind` in a CPU library, the rows at r_at; the caller names the lists of r_at and s_at after it."""
    var wide = n + 1
    if (flags & LSQ_LOWER) != 0:
        tri_solve_host[TRI_LOWER, W](w_at, r_at, m, m, wide)

    def scaled(e: Int) {imm r_at, imm s_at, imm slots, imm wide, imm n, imm loss, imm f_scale, imm flags}:
        lsq_row_scaled(word_at[W](r_at).unsafe_offset(e * wide), n, loss, f_scale, word_at[W](s_at).unsafe_offset(2 * slots).unsafe_offset(3 * e),
                       (flags & LSQ_SCALED_R) != 0)

    host_items(scaled, m, m * wide)


# ---------------------------------------------------------------- the covariance's factor


def lsq_lower_factor[W: DType, //](mut a: List[Scalar[W]], m: Int) raises -> Bool:
    """In place, in a CPU library: the lower triangle of the symmetric m x m matrix becomes its Cholesky factor; False when
    it is not positive definite."""
    var a_at = Int(a.unsafe_ptr())
    var good = True
    for first in range(0, m, WHOLE_BLOCK):  # driver-loop: over the factor's blocks
        good = factor_block_cell(word_at[W](a_at), m, first)
        if not good:
            break
        var below = m - first - WHOLE_BLOCK

        def panel(i: Int) {imm a_at, imm m, imm first}:
            factor_panel_cell(word_at[W](a_at), m, first, first + WHOLE_BLOCK + i)

        host_items(panel, below, below * WHOLE_BLOCK * WHOLE_BLOCK // 2)

        def rest(i: Int) {imm a_at, imm m, imm first}:
            for j in range(i + 1):  # one row, up to its diagonal
                factor_rest_cell(word_at[W](a_at), m, first, first + WHOLE_BLOCK + i, first + WHOLE_BLOCK + j)

        host_items(rest, below, below * below * WHOLE_BLOCK // 2)
    _ = len(a)
    return good


def lsq_factor_there[W: DType, //](ctx: DeviceContext, mut d: DeviceBuffer[W], m: Int) raises -> Bool:
    """`lsq_lower_factor` of the m x m words of `d`, on the device, where the factor stays (lane w1343: it came home to be
    sent up again for the solve). One flag read, one wait."""
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(status, Int32(0))
    for first in range(0, m, WHOLE_BLOCK):  # driver-loop: over the factor's blocks
        ctx.enqueue_function[factor_block_kernel[W]](d.unsafe_ptr(), Int64(m), Int64(first), status.unsafe_ptr(),
                                                  grid_dim=1, block_dim=1)
        var below = m - first - WHOLE_BLOCK
        if below > 0:
            ctx.enqueue_function[factor_panel_kernel[W]](d.unsafe_ptr(), Int64(m), Int64(first), Int64(below),
                                                      grid_dim=_grid(below), block_dim=WHOLE_TPB)
            ctx.enqueue_function[factor_rest_kernel[W]](d.unsafe_ptr(), Int64(m), Int64(first), Int64(below),
                                                     grid_dim=_grid(below * below), block_dim=WHOLE_TPB)
    var said: List[Int32] = [Int32(0)]
    ctx.enqueue_copy(dst_ptr=said.unsafe_ptr(), src_buf=status)
    ctx.synchronize()
    _ = status^  # written by the launches and read by the copy: named after the wait
    return said[0] == 0
