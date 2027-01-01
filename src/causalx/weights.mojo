# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WEIGHTS THAT ARE NOT NEGATIVE AND ADD TO 1 (lane w1363, 2026-12-31): min |C w - d|^2 / 2 over them, a batch of problems at once, by the
convex layers' own solver (cvxlayers/host.mojo, cvxlayers/device.mojo), which cvxlayers.constrained_least_squares calls; and the two
moves that a unit taken for the treated one needs: the other units' columns without its own, and weights with a 0 put back at its place.

THE GPU. One solve of the whole batch and one launch a move; the host reads how each problem ended. State: none."""
from core.device_lent import LentAnswers
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from causalx.steps import cx_refused
from cvxlayers.device import programs_on_device
from cvxlayers.host import programs_on_host
from cvxlayers.request import CvArray, CvRequest, G_A, G_B, G_C, G_G, G_H, G_P
from cvxlayers.words import (
    CvShape, FORM_SQUARES, PW_FORM, PW_JOIN, PW_K, PW_L, PW_M, PW_MAXIT, PW_N, PW_ROWS, PW_SA, PW_SB, PW_SC, PW_SG, PW_SH, PW_SP, PW_Z,
    ST_SOLVED,
)
from decomposition.eig_general_run import GE_TPB, _dfp, _gid, _grid
from decomposition.planar_kit import mx_address, mx_lend
from decomposition.tri_wave_run import Planar, planar_on
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import F32Ptr
from x_decomp.linalg_ops_kit_run import I32_MAX, LinKit, OP_SCALE

#: the convex layers' own defaults (core/schema/functions/cvxlayers.json eps, max_iter)
comptime _EPS = 1e-8
comptime _MOST = 50


@always_inline
def cx_without_cell(u: Int, rows: Int, cols: Int, x: F32Ptr) -> Float32:
    """Word u of the stack of cols matrices (rows, cols - 1): matrix j is x (rows, cols) without its column j."""
    var wide = cols - 1
    var line = u // wide
    var c = u - line * wide
    var j = line // rows
    var r = line - j * rows
    return x.unsafe_load(r * cols + (c + 1 if c >= j else c))


@always_inline
def cx_put_back_cell(u: Int, cols: Int, w: F32Ptr) -> Float32:
    """Word u of (lines, cols): line j the weights w (lines, cols - 1) of the other units, with a 0 at its own place, j's rest by cols."""
    var j = u // cols
    var c = u - j * cols
    var own = j % cols
    if c == own:
        return Float32(0.0)
    return w.unsafe_load(j * (cols - 1) + (c - 1 if c > own else c))


def cxk_move_kernel[BACK: Bool](x: F32Ptr, dst: F32Ptr, rows: Int64, cols: Int64, total: Int64):
    var u = _gid()
    if u < Int(total):
        comptime if BACK:
            dst.unsafe_store(u, cx_put_back_cell(u, Int(cols), x))
        else:
            dst.unsafe_store(u, cx_without_cell(u, Int(rows), Int(cols), x))


def _moved[DEVICE: Bool, BACK: Bool](mut kit: LinKit, x: Int, rows: Int, cols: Int, out_rows: Int, out_cols: Int,
                                     mut held: List[Planar]) raises -> Int:
    var total = out_rows * out_cols
    var rooms = LentAnswers(True)
    var xp = F32Ptr(unsafe_from_address=mx_address(kit, x, rooms))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var made = planar_on(ctx, out_rows, out_cols, False, False)
        ctx.enqueue_function[cxk_move_kernel[BACK]](xp, _dfp(made.there[0]), Int64(rows), Int64(cols), Int64(total),
                                                    grid_dim=_grid(total), block_dim=GE_TPB)
        ctx.synchronize()
        held.append(made^)
    else:
        var made = Planar(out_rows, out_cols, False)
        var dst = F32Ptr(unsafe_from_address=made.at(0))

        def line(i: Int) {imm xp, imm dst, imm rows, imm cols, imm out_cols}:
            for u in range(i * out_cols, (i + 1) * out_cols):  # parallel: this task's row
                comptime if BACK:
                    dst.unsafe_store(u, cx_put_back_cell(u, cols, xp))
                else:
                    dst.unsafe_store(u, cx_without_cell(u, rows, cols, xp))

        host_parallelize(line, out_rows, total)
        held.append(made^)
    _ = rooms^  # read by the launch the wait above ended
    return mx_lend(kit, held[len(held) - 1]).re


def cx_without[DEVICE: Bool](mut kit: LinKit, x: Int, who: String, mut held: List[Planar]) raises -> Int:
    """Of x (rows, cols) the stack of cols matrices without one column each, (cols rows, cols - 1)."""
    var rows = kit.r(x)
    var cols = kit.c(x)
    if rows > I32_MAX // (cols * cols):
        raise cx_refused(who, String(cols) + " placebos of " + String(rows) + " rows pass 2^31 numbers: take placebo = False")
    return _moved[DEVICE, False](kit, x, rows, cols, rows * cols, cols - 1, held)


def cx_put_back[DEVICE: Bool](mut kit: LinKit, w: Int, mut held: List[Planar]) raises -> Int:
    """The weights w (k cols, cols - 1), k rounds of a row a unit, as (k cols, cols), a 0 at each row's own place."""
    var lines = kit.r(w)
    var cols = kit.c(w) + 1
    return _moved[DEVICE, True](kit, w, lines, cols, lines, cols, held)


def cx_simplex[DEVICE: Bool](mut kit: LinKit, c: Int, d: Int, batch: Int, who: String, mut held: List[Planar]) raises -> Int:
    """The weights (batch, n) of the problems |C w - d| whose matrices lie under one another in c (batch rows, n) and whose sides are the
    rows of d (batch, rows). One weight is 1."""
    var ends = List[Int32]()
    var made = cx_simplex_ends[DEVICE](kit, c, d, batch, who, ends, held)
    for b in range(len(ends)):  # small-loop(one word a problem)
        if Int(ends[b]) != ST_SOLVED:
            raise cx_refused(who, "the weights were not found: the numbers of the units are too far apart in size for float32 (problem "
                + String(b) + ", status " + String(Int(ends[b])) + ")")
    return made


def cx_simplex_ends[DEVICE: Bool](mut kit: LinKit, c: Int, d: Int, batch: Int, who: String, mut found: List[Int32],
                                  mut held: List[Planar]) raises -> Int:
    """`cx_simplex`, and how each problem ended, ST_SOLVED or another word, in `found`."""
    var n = kit.c(c)
    var rows = kit.r(c) // batch
    if n == 1:
        found = List[Int32](length=batch, fill=Int32(ST_SOLVED))
        return kit.constant(Float32(1.0), batch, 1)
    if (2 * n + 1) * (2 * n + 1) > I32_MAX:
        raise cx_refused(who, String(n) + " weights are too many for one problem: its system has more than 2147483647 numbers")
    var r = CvRequest(CvShape(n, 1, n, 0, n + 1), List[Int](), batch)
    r.says(PW_N, n)
    r.says(PW_Z, 1)
    r.says(PW_L, n)
    r.says(PW_K, 0)
    r.says(PW_M, n + 1)
    r.says(PW_FORM, FORM_SQUARES)
    r.says(PW_ROWS, rows)
    r.says(PW_JOIN, 0)
    r.says(PW_SP, rows * n if batch > 1 else 0)
    r.says(PW_SC, rows if batch > 1 else 0)
    r.says(PW_SA, 0)
    r.says(PW_SB, 0)
    r.says(PW_SG, 0)
    r.says(PW_SH, 0)
    r.says(PW_MAXIT, _MOST)
    r.iterations = _MOST
    r.eps = _EPS
    # the equation 1'w = 1 and the rows -w <= 0, the same for every problem
    var ones = kit.constant(Float32(1.0), 1, n)
    var one = kit.constant(Float32(1.0), 1, 1)
    var less = kit.ew(OP_SCALE, kit.eye(n, n), scalar=-1.0)
    var none = kit.zeros(1, n)
    var rooms = LentAnswers(True)
    var there = kit.resident
    r.given[G_P] = CvArray(mx_address(kit, c, rooms), batch * rows * n, there)
    r.given[G_C] = CvArray(mx_address(kit, d, rooms), batch * rows, there)
    r.given[G_A] = CvArray(mx_address(kit, ones, rooms), n, there)
    r.given[G_B] = CvArray(mx_address(kit, one, rooms), 1, there)
    r.given[G_G] = CvArray(mx_address(kit, less, rooms), n * n, there)
    r.given[G_H] = CvArray(mx_address(kit, none, rooms), n, there)
    # the answers: the weights where the kit has them, the multipliers and the ends of the solves on the host
    var made: Planar
    comptime if DEVICE:
        made = planar_on(process_ctx[TD_CTX_SLOT](), batch, n, False, False)
    else:
        made = Planar(batch, n, False)
    var multipliers = List[Float32](length=batch * (2 * n + 2), fill=Float32(0.0))
    var ends = List[Int32](length=3 * batch, fill=Int32(0))
    var at = Int(multipliers.unsafe_ptr())
    var to = Int(ends.unsafe_ptr())
    r.answers.append(CvArray(made.at(0), batch * n, DEVICE))
    r.answers.append(CvArray(at, batch, False))
    r.answers.append(CvArray(at + 4 * batch, batch * n, False))
    r.answers.append(CvArray(at + 4 * batch * (n + 1), batch * n, False))
    r.answers.append(CvArray(at + 4 * batch * (2 * n + 1), batch, False))
    r.answers.append(CvArray(to, batch, False))
    r.answers.append(CvArray(to + 4 * batch, batch, False))
    r.answers.append(CvArray(to + 8 * batch, batch, False))
    comptime if DEVICE:
        programs_on_device[False](r)
    else:
        programs_on_host[False](r)
    _ = rooms^  # read by the solve, which has waited
    _ = len(multipliers)  # written through its address by the solve
    found = List[Int32](capacity=batch)
    for b in range(batch):  # small-loop(one word a problem)
        found.append(ends[b])
    held.append(made^)
    return mx_lend(kit, held[len(held) - 1]).re
