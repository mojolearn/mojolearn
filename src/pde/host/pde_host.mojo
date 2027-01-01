# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The PDE family on the host column (lane nf-pde, 2026-12-01): the bodies of pde/pde_body.mojo, every grid point
of a step split across the host's cores in fixed chunks of PDE_HOST_CHUNK points (a chunk count that depends only
on the grid size; the words do not depend on it at all, because each point's body reads only the previous step).
The device column is pde/device/pde_device.mojo: the same sequence of the same bodies, the same words.

The loop over time steps and over the solver's iterations is the driver loop of the method (sequential by nature:
step n + 1 reads step n); everything inside a step is parallel. The reductions are the fixed tree of
`pde_host_reduce` (hazard row 2 of pde/pde_body.mojo), the same pairs the device's shared-memory tree adds.

The spectral solvers call the FFT family's host pass (x_fft/host/fft_host.mojo `fft_host_pass`); its tables are
kept in that family's process store (a SharedSlot found by name, with its layout word), so this binary and the FFT
family's share one store safely.

THE WORD W of a call (lane S10b; pde/pde_plan.mojo A FLOAT64 CALL): the stepping solvers are over it, chosen once (`pde_run_host`); the
spectral solvers are float32's.
"""
from std.memory import bitcast, unsafe_memcpy
from core.host_parallel import host_parallelize
from core.width_words import unum
from x_fft.fft_plan import FftPass
from x_fft.host.fft_host import fft_host_pass
from pde.pde_body import (
    PdePtr, PdeWords, PDE_RB, PDE_RED_SUM, PDE_RED_MAX, PDE_BC_DIRICHLET, pde_tree_combine, pde_dot_term, pde_weight,
    pde_heat_point, pde_jacobi_point, pde_cg_start_point, pde_cg_residual_point, pde_cg_product_point,
    pde_cg_update_point, pde_cg_direction_point, pde_cg_ratio, pde_upwind_point, pde_lax_wendroff_point,
    pde_wave_start_point, pde_leapfrog_point, pde_copy_point, pde_sw_cell_speed, pde_sw_point, pde_sw_step_scalars,
    pde_real_to_complex_point, pde_complex_real_point, pde_square_point, pde_poisson_point, pde_heat_spectral_point,
    pde_dealias_point, pde_burgers_point, pde_reduce_term, PDE_TERM_VALUE, PDE_TERM_SQ, PDE_TERM_DOT,
    PDE_TERM_SPEED,
)
from pde.pde_plan import (
    PdeRequest, PDE_OP_HEAT, PDE_OP_ADVECTION, PDE_OP_WAVE, PDE_OP_SHALLOW_WATER, PDE_OP_POISSON_SPECTRAL,
    PDE_OP_HEAT_SPECTRAL, PDE_OP_BURGERS_SPECTRAL, PDE_HEAT_EXPLICIT, PDE_HEAT_JACOBI, PDE_HEAT_CG,
    PDE_ADV_UPWIND, PDE_SW_ADAPTIVE, PC_R0, PC_G, PC_DIAG, PC_INV_DIAG, PC_NU0, PC_H0, PC_Q0, PC_K01, PC_K02, PC_K12,
    PC_S0, PC_HS0, PC_DT, PC_GRAV, PC_HALF_G, PC_DX, PC_DY, PC_SW_DT, PC_CFL, PC_DMIN, PC_KF0, PC_DT_TOTAL,
    PC_HALF_DT, PC_NU_DT, PC_HR0, PdeStepOf,
)
from pde.pde_rates import (
    PdeGrid, pde_heat_varied_point, pde_varied_residual_point, pde_varied_product_point, pde_varied_jacobi_point,
    pde_upwind_varied_point, pde_wave_varied_start_point, pde_leapfrog_varied_point, pde_coefficient_look,
)
from pde.pde_run import pde_refuse_coefficient, pde_signed

#: Points per host task (a size rule, not a machine rule).
comptime PDE_HOST_CHUNK = 4096

def pde_chunks(total: Int) -> Int:
    return (total + PDE_HOST_CHUNK - 1) // PDE_HOST_CHUNK


def _ptr[W: DType = DType.float32](addr: Int) raises -> PdeWords[W]:
    if addr == 0:
        raise Error("mojolearn: null field address")
    return PdeWords[W](unsafe_from_address=addr)


def _list_ptr[W: DType, //](mut values: List[Scalar[W]]) -> PdeWords[W]:
    return values.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _host_level[W: DType, //](term: Int, kind: Int, a: PdeWords[W], b: PdeWords[W], n: Int, dst: PdeWords[W], n0: Int, n1: Int, n2: Int,
                first: Int, bc: Int, grav: Scalar[W]):
    """One level of the tree: block k of PDE_RB words (zero padded) folded at strides PDE_RB / 2 .. 1 into dst[k]."""
    var blocks = (n + PDE_RB - 1) // PDE_RB

    def task(k: Int) {imm term, imm kind, imm a, imm b, imm n, imm dst, imm n0, imm n1, imm n2, imm first, imm bc,
                      imm grav}:
        var v = List[Scalar[W]](length=PDE_RB, fill=unum[W, 0.0]())
        for t in range(PDE_RB):  # the block's words
            var i = k * PDE_RB + t
            if i < n:
                v[t] = pde_reduce_term(term, a, b, i, n0, n1, n2, first, bc, grav)
        var w = PDE_RB // 2
        while w >= 1:  # the tree's strides
            for t in range(w):  # the pairs of this stride
                v[t] = pde_tree_combine(kind, v[t], v[t + w])
            w = w // 2
        dst[unsafe_offset=k] = v[0]

    host_parallelize(task, blocks, 4 * n)


def pde_host_reduce[W: DType, //](term: Int, kind: Int, a: PdeWords[W], b: PdeWords[W], n: Int, n0: Int, n1: Int, n2: Int, first: Int,
                    bc: Int, grav: Scalar[W]) -> Scalar[W]:
    """The fixed tree of hazard row 2 over the n words of `term`: level 0 reads the terms, every later level the
    previous level's block words, until one word is left."""
    var blocks = (n + PDE_RB - 1) // PDE_RB
    var part = List[Scalar[W]](length=blocks, fill=unum[W, 0.0]())
    var pp = _list_ptr(part)
    _host_level(term, kind, a, b, n, pp, n0, n1, n2, first, bc, grav)
    var count = blocks
    while count > 1:  # driver-loop: over the tree's levels (a function of n only)
        var nb = (count + PDE_RB - 1) // PDE_RB
        var nxt = List[Scalar[W]](length=nb, fill=unum[W, 0.0]())
        var np = _list_ptr(nxt)
        _host_level(PDE_TERM_VALUE, kind, pp, pp, count, np, 1, 1, count, 2, 0, grav)
        _ = len(part)  # read by the level above
        part = nxt^
        pp = _list_ptr(part)
        count = nb
    var result = part[0]
    _ = len(part)
    return result


# ---------------------------------------------------------------- the finite-difference solvers


def _host_copy[W: DType, //](src: PdeWords[W], dst: PdeWords[W], n: Int):
    def task(c: Int) {imm src, imm dst, imm n}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_copy_point(src, dst, i)

    host_parallelize(task, pde_chunks(n), 2 * n)


# A STEP OF EACH SOLVER (lane w1187: the bodies of the drivers' loops, which the backward, pde/host/pde_adjoint_host.mojo, runs
# too). `varied`: the coefficient is times the field k; a step without one reads no k (a compile-time word). `looks` (with `varied`
# alone): the run's first step, whose points look at the field's values too and leave what they find in `mark`, read for that
# alone. `r` is the request's numbers by value (`PdeRequest.step`), read from it once a call.


def host_grid[W: DType, //](r: PdeStepOf[W]) -> PdeGrid:
    return PdeGrid(r.n0, r.n1, r.n2, r.first, r.bc)


@always_inline
def host_heat_step[W: DType, //, varied: Bool, looks: Bool](r: PdeStepOf[W], k: PdeWords[W], mark: PdeWords[W], src: PdeWords[W], dst: PdeWords[W]):
    """One forward-Euler step."""
    var n = r.n
    var gr = host_grid(r)
    var g = r.coef[PC_G]
    comptime if varied:
        var h0 = r.coef[PC_HR0]
        var h1 = r.coef[PC_HR0 + 1]
        var h2 = r.coef[PC_HR0 + 2]

        def task(c: Int) {imm src, imm k, imm mark, imm dst, imm n, imm gr, imm g, imm h0, imm h1, imm h2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                comptime if looks:
                    pde_coefficient_look(k, mark, i, 1, 0, False)
                pde_heat_varied_point(src, k, dst, i, gr, g, h0, h1, h2)

        host_parallelize(task, pde_chunks(n), 64 * n)
    else:
        var c0 = r.coef[PC_R0]
        var c1 = r.coef[PC_R0 + 1]
        var c2 = r.coef[PC_R0 + 2]

        def task_plain(c: Int) {imm src, imm dst, imm n, imm gr, imm g, imm c0, imm c1, imm c2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                pde_heat_point(src, dst, i, gr.n0, gr.n1, gr.n2, gr.first, gr.bc, g, c0, c1, c2)

        host_parallelize(task_plain, pde_chunks(n), 32 * n)


@always_inline
def host_jacobi_sweep[W: DType, //, varied: Bool, looks: Bool](r: PdeStepOf[W], k: PdeWords[W], mark: PdeWords[W], b: PdeWords[W], xs: PdeWords[W], xd: PdeWords[W],
                                                 g: Scalar[W]):
    """One Jacobi sweep of A x = b from xs into xd."""
    var n = r.n
    var gr = host_grid(r)
    comptime if varied:
        var h0 = r.coef[PC_HR0]
        var h1 = r.coef[PC_HR0 + 1]
        var h2 = r.coef[PC_HR0 + 2]

        def jac(c: Int) {imm b, imm xs, imm k, imm mark, imm xd, imm n, imm gr, imm g, imm h0, imm h1, imm h2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                comptime if looks:
                    pde_coefficient_look(k, mark, i, 1, 0, False)
                pde_varied_jacobi_point(b, xs, k, xd, i, gr, g, h0, h1, h2)

        host_parallelize(jac, pde_chunks(n), 64 * n)
    else:
        var inv_diag = r.coef[PC_INV_DIAG]
        var c0 = r.coef[PC_R0]
        var c1 = r.coef[PC_R0 + 1]
        var c2 = r.coef[PC_R0 + 2]

        def jac_plain(c: Int) {imm b, imm xs, imm xd, imm n, imm gr, imm g, imm inv_diag, imm c0, imm c1, imm c2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                pde_jacobi_point(b, xs, xd, i, gr.n0, gr.n1, gr.n2, gr.first, gr.bc, g, inv_diag, c0, c1, c2)

        host_parallelize(jac_plain, pde_chunks(n), 32 * n)


@always_inline
def host_implicit_step[W: DType, //, varied: Bool, looks: Bool](r: PdeStepOf[W], k: PdeWords[W], mark: PdeWords[W], b: PdeWords[W], mut x: PdeWords[W], mut y: PdeWords[W],
                                                  p: PdeWords[W], q: PdeWords[W], g: Scalar[W]):
    """One backward-Euler step, A x = b with g on held edges, by `iters` Jacobi sweeps or conjugate-gradient iterations (a
    fixed count: no stopping test, so every column runs the same work); on return `x` names the solution (Jacobi exchanges x
    and y)."""
    var n = r.n
    var chunks = pde_chunks(n)
    if r.scheme == PDE_HEAT_JACOBI:
        _host_copy(b, x, n)
        var done = 0
        comptime if looks:  # (the first sweep, with the look; there is one: the iterations are >= 1)
            var x0 = x
            var x1 = y
            host_jacobi_sweep[True, True](r, k, mark, b, x0, x1, g)
            x = x1
            y = x0
            done = 1
        for _ in range(done, r.iters):  # driver-loop: over the fixed Jacobi sweeps
            var xs = x
            var xd = y
            host_jacobi_sweep[varied, False](r, k, mark, b, xs, xd, g)
            x = xd
            y = xs
        return
    var n0 = r.n0
    var n1 = r.n1
    var n2 = r.n2
    var first = r.first
    var bc = r.bc
    var gr = host_grid(r)
    var diag = r.coef[PC_DIAG]
    var c0 = r.coef[PC_R0]
    var c1 = r.coef[PC_R0 + 1]
    var c2 = r.coef[PC_R0 + 2]
    var h0 = r.coef[PC_HR0]
    var h1 = r.coef[PC_HR0 + 1]
    var h2 = r.coef[PC_HR0 + 2]
    var xx = x
    var rr_ = y

    def start(c: Int) {imm b, imm xx, imm n, imm n0, imm n1, imm n2, imm first, imm bc, imm g}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_cg_start_point(b, xx, i, n0, n1, n2, first, bc, g)

    host_parallelize(start, chunks, 8 * n)
    comptime if varied:
        def resid(c: Int) {imm b, imm xx, imm k, imm mark, imm rr_, imm p, imm n, imm gr, imm h0, imm h1, imm h2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                comptime if looks:
                    pde_coefficient_look(k, mark, i, 1, 0, False)
                pde_varied_residual_point(b, xx, k, rr_, p, i, gr, h0, h1, h2)

        host_parallelize(resid, chunks, 64 * n)
    else:
        def resid_plain(c: Int) {imm b, imm xx, imm rr_, imm p, imm n, imm n0, imm n1, imm n2, imm first, imm bc, imm diag, imm c0,
                           imm c1, imm c2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                pde_cg_residual_point(b, xx, rr_, p, i, n0, n1, n2, first, bc, diag, c0, c1, c2)

        host_parallelize(resid_plain, chunks, 32 * n)
    var rho = pde_host_reduce(PDE_TERM_SQ, PDE_RED_SUM, rr_, rr_, n, n0, n1, n2, first, bc, unum[W, 0.0]())
    for _ in range(r.iters):  # driver-loop: over the fixed conjugate-gradient iterations
        comptime if varied:
            def prod(c: Int) {imm p, imm k, imm q, imm n, imm gr, imm h0, imm h1, imm h2}:
                var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
                for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                    pde_varied_product_point(p, k, q, i, gr, h0, h1, h2)

            host_parallelize(prod, chunks, 64 * n)
        else:
            def prod_plain(c: Int) {imm p, imm q, imm n, imm n0, imm n1, imm n2, imm first, imm bc, imm diag, imm c0, imm c1,
                              imm c2}:
                var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
                for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                    pde_cg_product_point(p, q, i, n0, n1, n2, first, bc, diag, c0, c1, c2)

            host_parallelize(prod_plain, chunks, 32 * n)
        var pq = pde_host_reduce(PDE_TERM_DOT, PDE_RED_SUM, p, q, n, n0, n1, n2, first, bc, unum[W, 0.0]())
        var alpha = pde_cg_ratio(rho, pq)

        def upd(c: Int) {imm xx, imm rr_, imm p, imm q, imm n, imm alpha}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                pde_cg_update_point(xx, rr_, p, q, i, alpha)

        host_parallelize(upd, chunks, 8 * n)
        var rho_new = pde_host_reduce(PDE_TERM_SQ, PDE_RED_SUM, rr_, rr_, n, n0, n1, n2, first, bc, unum[W, 0.0]())
        var beta = pde_cg_ratio(rho_new, rho)
        rho = rho_new

        def dirn(c: Int) {imm rr_, imm p, imm n, imm beta}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                pde_cg_direction_point(rr_, p, i, beta)

        host_parallelize(dirn, chunks, 4 * n)


@always_inline
def host_upwind_step[W: DType, //, varied: Bool, looks: Bool](r: PdeStepOf[W], k: PdeWords[W], mark: PdeWords[W], planes: Int, src: PdeWords[W], dst: PdeWords[W]):
    """One upwind step (`planes`: the field's, read for the look alone)."""
    var n = r.n
    var gr = host_grid(r)
    var g = r.coef[PC_G]
    var u0 = r.coef[PC_NU0]
    var u1 = r.coef[PC_NU0 + 1]
    var u2 = r.coef[PC_NU0 + 2]
    comptime if varied:
        var plane = r.plane

        def up(c: Int) {imm src, imm k, imm mark, imm planes, imm dst, imm n, imm gr, imm g, imm plane, imm u0, imm u1, imm u2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                comptime if looks:
                    pde_coefficient_look(k, mark, i, planes, plane, True)
                pde_upwind_varied_point(src, k, dst, i, gr, g, plane, u0, u1, u2)

        host_parallelize(up, pde_chunks(n), 32 * n)
    else:
        def up_plain(c: Int) {imm src, imm dst, imm n, imm gr, imm g, imm u0, imm u1, imm u2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                pde_upwind_point(src, dst, i, gr.n0, gr.n1, gr.n2, gr.first, gr.bc, g, u0, u1, u2)

        host_parallelize(up_plain, pde_chunks(n), 32 * n)


@always_inline
def host_lax_wendroff_step[W: DType, //](r: PdeStepOf[W], src: PdeWords[W], dst: PdeWords[W]):
    """One Lax-Wendroff step."""
    var n = r.n
    var gr = host_grid(r)
    var g = r.coef[PC_G]
    var h0 = r.coef[PC_H0]
    var h1 = r.coef[PC_H0 + 1]
    var h2 = r.coef[PC_H0 + 2]
    var q0 = r.coef[PC_Q0]
    var q1 = r.coef[PC_Q0 + 1]
    var q2 = r.coef[PC_Q0 + 2]
    var k01 = r.coef[PC_K01]
    var k02 = r.coef[PC_K02]
    var k12 = r.coef[PC_K12]

    def lw(c: Int) {imm src, imm dst, imm n, imm gr, imm g, imm h0, imm h1, imm h2, imm q0, imm q1, imm q2, imm k01, imm k02,
                    imm k12}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_lax_wendroff_point(src, dst, i, gr.n0, gr.n1, gr.n2, gr.first, gr.bc, g, h0, h1, h2, q0, q1, q2, k01, k02,
                                   k12)

    host_parallelize(lw, pde_chunks(n), 64 * n)


@always_inline
def host_wave_start[W: DType, //, varied: Bool, looks: Bool](r: PdeStepOf[W], k: PdeWords[W], mark: PdeWords[W], prev: PdeWords[W], vel: PdeWords[W], cur: PdeWords[W]):
    """The wave's first step."""
    var n = r.n
    var gr = host_grid(r)
    var g = r.coef[PC_G]
    var dt = r.coef[PC_DT]
    var hs0 = r.coef[PC_HS0]
    var hs1 = r.coef[PC_HS0 + 1]
    var hs2 = r.coef[PC_HS0 + 2]
    comptime if varied:
        def start(c: Int) {imm prev, imm vel, imm k, imm mark, imm cur, imm n, imm gr, imm g, imm dt, imm hs0, imm hs1, imm hs2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                comptime if looks:
                    pde_coefficient_look(k, mark, i, 1, 0, False)
                pde_wave_varied_start_point(prev, vel, k, cur, i, gr, g, dt, hs0, hs1, hs2)

        host_parallelize(start, pde_chunks(n), 32 * n)
    else:
        def start_plain(c: Int) {imm prev, imm vel, imm cur, imm n, imm gr, imm g, imm dt, imm hs0, imm hs1, imm hs2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                pde_wave_start_point(prev, vel, cur, i, gr.n0, gr.n1, gr.n2, gr.first, gr.bc, g, dt, hs0, hs1, hs2)

        host_parallelize(start_plain, pde_chunks(n), 32 * n)


@always_inline
def host_leapfrog_step[W: DType, //, varied: Bool](r: PdeStepOf[W], k: PdeWords[W], pv: PdeWords[W], cu: PdeWords[W], nx: PdeWords[W]):
    """One leapfrog step."""
    var n = r.n
    var gr = host_grid(r)
    var g = r.coef[PC_G]
    var s0 = r.coef[PC_S0]
    var s1 = r.coef[PC_S0 + 1]
    var s2 = r.coef[PC_S0 + 2]
    comptime if varied:
        def leap(c: Int) {imm pv, imm cu, imm k, imm nx, imm n, imm gr, imm g, imm s0, imm s1, imm s2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                pde_leapfrog_varied_point(pv, cu, k, nx, i, gr, g, s0, s1, s2)

        host_parallelize(leap, pde_chunks(n), 32 * n)
    else:
        def leap_plain(c: Int) {imm pv, imm cu, imm nx, imm n, imm gr, imm g, imm s0, imm s1, imm s2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                pde_leapfrog_point(pv, cu, nx, i, gr.n0, gr.n1, gr.n2, gr.first, gr.bc, g, s0, s1, s2)

        host_parallelize(leap_plain, pde_chunks(n), 32 * n)


def host_coefficient_look[W: DType, //](r: PdeStepOf[W], k: PdeWords[W], mark: PdeWords[W], planes: Int):
    """The look alone, over every point: a backward's, which may run no forward step."""
    var n = r.n
    var plane = r.plane
    var signed = pde_signed(r.op)

    def look(c: Int) {imm k, imm mark, imm n, imm planes, imm plane, imm signed}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_coefficient_look(k, mark, i, planes, plane, signed)

    host_parallelize(look, pde_chunks(n), 4 * n)


def _host_heat_explicit[W: DType, //, varied: Bool](r: PdeRequest, k: PdeWords[W], mark: PdeWords[W], src0: PdeWords[W], y_out: PdeWords[W],
                                      mut work: List[Scalar[W]]):
    var wp = _list_ptr(work)
    var src = src0
    var now = r.step[W]()
    var start = 0
    comptime if varied:  # (the first step, with the look at the field; the caller has steps >= 1)
        var dst = wp
        if (r.steps - 1) % 2 == 0:
            dst = y_out
        host_heat_step[True, True](now, k, mark, src, dst)
        src = dst
        start = 1
    for s in range(start, r.steps):  # driver-loop: over the time steps
        # the last step writes the output: step s writes `y_out` when steps - 1 - s is even (an if, not a
        # conditional expression between two pointers: trap sub-lane E, 2026-12-01)
        var dst = wp
        if (r.steps - 1 - s) % 2 == 0:
            dst = y_out
        host_heat_step[varied, False](now, k, mark, src, dst)
        src = dst
    _ = len(work)


def _host_heat_implicit[W: DType, //, varied: Bool](r: PdeRequest, k: PdeWords[W], mark: PdeWords[W], src0: PdeWords[W], y_out: PdeWords[W]):
    """Backward Euler, A u^{n+1} = u^n (`host_implicit_step`)."""
    var n = r.size()
    var bl = List[Scalar[W]](length=n, fill=unum[W, 0.0]())
    var xl = List[Scalar[W]](length=n, fill=unum[W, 0.0]())
    var yl = List[Scalar[W]](length=n, fill=unum[W, 0.0]())
    var ql = List[Scalar[W]](length=n, fill=unum[W, 0.0]())
    var pl = List[Scalar[W]](length=n, fill=unum[W, 0.0]())
    var b = _list_ptr(bl)
    var x = _list_ptr(xl)
    var y = _list_ptr(yl)  # Jacobi's second iterate; the conjugate-gradient residual
    var q = _list_ptr(ql)
    var p = _list_ptr(pl)
    _host_copy(src0, b, n)
    var now = r.step[W]()
    var g = now.coef[PC_G]
    var start = 0
    comptime if varied:  # (the first step, with the look at the field; the caller has steps >= 1)
        host_implicit_step[True, True](now, k, mark, b, x, y, p, q, g)
        var t0 = b
        b = x
        x = t0
        start = 1
    for _ in range(start, r.steps):  # driver-loop: over the time steps
        host_implicit_step[varied, False](now, k, mark, b, x, y, p, q, g)
        # the new step's right-hand side is this step's solution
        var t = b
        b = x
        x = t
    _host_copy(b, y_out, n)
    _ = len(bl)
    _ = len(xl)
    _ = len(yl)
    _ = len(ql)
    _ = len(pl)


def host_coefficient[W: DType, //](r: PdeRequest, other: PdeWords[W]) raises -> PdeWords[W]:
    """The coefficient field's words, or `other`, which nothing reads for one."""
    if r.coefficient == 0:
        return other
    return _ptr[W](r.coefficient)


def _host_heat[varied: Bool, W: DType](r: PdeRequest) raises:
    var src0 = _ptr[W](r.in0)
    var y_out = _ptr[W](r.out0)
    if r.steps == 0:
        _host_copy(src0, y_out, r.size())
        return
    var k = host_coefficient(r, src0)
    var marks = List[Scalar[W]](length=1 if varied else 0, fill=unum[W, 0.0]())  # what the look at the field leaves
    var mark = _list_ptr(marks)
    if r.scheme == PDE_HEAT_EXPLICIT:
        var work = List[Scalar[W]](length=r.size(), fill=unum[W, 0.0]())
        _host_heat_explicit[varied](r, k, mark, src0, y_out, work)
    else:
        _host_heat_implicit[varied](r, k, mark, src0, y_out)
    comptime if varied:
        pde_refuse_coefficient(marks[0], r.op)
    _ = len(marks)


def _host_advection[varied: Bool, W: DType](r: PdeRequest) raises:
    """`varied` with the upwind scheme alone (pde/pde_fn_entry.mojo)."""
    var src = _ptr[W](r.in0)
    var y_out = _ptr[W](r.out0)
    var n = r.size()
    if r.steps == 0:
        _host_copy(src, y_out, n)
        return
    var k = host_coefficient(r, src)
    var upwind = r.scheme == PDE_ADV_UPWIND
    var work = List[Scalar[W]](length=n, fill=unum[W, 0.0]())
    var wp = _list_ptr(work)
    var marks = List[Scalar[W]](length=1 if varied else 0, fill=unum[W, 0.0]())  # what the look at the field leaves
    var mark = _list_ptr(marks)
    var now = r.step[W]()
    var start = 0
    comptime if varied:  # (the first step, with the look at the field)
        var dst = wp
        if (r.steps - 1) % 2 == 0:
            dst = y_out
        host_upwind_step[True, True](now, k, mark, r.planes, src, dst)
        src = dst
        start = 1
    for s in range(start, r.steps):  # driver-loop: over the time steps
        var dst = wp  # an if, not a conditional expression between two pointers
        if (r.steps - 1 - s) % 2 == 0:
            dst = y_out

        # the scheme is decided once per call; each step's closure holds one scheme's loop
        if upwind:
            host_upwind_step[varied, False](now, k, mark, r.planes, src, dst)
        else:
            host_lax_wendroff_step(now, src, dst)
        src = dst
    comptime if varied:
        pde_refuse_coefficient(marks[0], r.op)
    _ = len(marks)
    _ = len(work)


def _host_wave[varied: Bool, W: DType](r: PdeRequest) raises:
    var u0p = _ptr[W](r.in0)
    var y_out = _ptr[W](r.out0)
    var n = r.size()
    if r.steps == 0:
        _host_copy(u0p, y_out, n)
        return
    var k = host_coefficient(r, u0p)
    # without an initial velocity the start step reads zeros (the door passes no buffer)
    var zeros = List[Scalar[W]](length=n if r.in1 == 0 else 1, fill=unum[W, 0.0]())
    var vel = _list_ptr(zeros)  # an if, not a conditional expression between two pointers
    if r.in1 != 0:
        vel = _ptr[W](r.in1)
    var al = List[Scalar[W]](length=n, fill=unum[W, 0.0]())
    var bl = List[Scalar[W]](length=n, fill=unum[W, 0.0]())
    var cl = List[Scalar[W]](length=n, fill=unum[W, 0.0]())
    var prev = _list_ptr(al)
    var cur = _list_ptr(bl)
    var nxt = _list_ptr(cl)
    _host_copy(u0p, prev, n)
    var marks = List[Scalar[W]](length=1 if varied else 0, fill=unum[W, 0.0]())  # what the look at the field leaves
    var mark = _list_ptr(marks)
    var now = r.step[W]()
    host_wave_start[varied, varied](now, k, mark, prev, vel, cur)
    for _ in range(1, r.steps):  # driver-loop: over the time steps after the first
        var pv = prev
        var cu = cur
        var nx = nxt
        host_leapfrog_step[varied](now, k, pv, cu, nx)
        prev = cu
        cur = nx
        nxt = pv
    comptime if varied:
        pde_refuse_coefficient(marks[0], r.op)
    _host_copy(cur, y_out, n)
    _ = len(marks)
    _ = len(zeros)
    _ = len(al)
    _ = len(bl)
    _ = len(cl)


def _host_shallow_water[W: DType](r: PdeRequest) raises:
    var now = r.step[W]()
    var ny = r.n1
    var nx = r.n2
    var cells = ny * nx
    var bc = r.bc
    var grav = now.coef[PC_GRAV]
    var half_g = now.coef[PC_HALF_G]
    var adaptive = r.scheme == PDE_SW_ADAPTIVE
    var cfl = now.coef[PC_CFL]
    var dmin = now.coef[PC_DMIN]
    var dx = now.coef[PC_DX]
    var dy = now.coef[PC_DY]
    var ul = List[Scalar[W]](length=3 * cells, fill=unum[W, 0.0]())
    var vl = List[Scalar[W]](length=3 * cells, fill=unum[W, 0.0]())
    var sl = List[Scalar[W]](length=8, fill=unum[W, 0.0]())
    var u = _list_ptr(ul)
    var v = _list_ptr(vl)
    var s = _list_ptr(sl)
    _host_copy(_ptr[W](r.in0), u, cells)
    _host_copy(_ptr[W](r.in1), _list_ptr(ul).unsafe_offset(cells), cells)
    _host_copy(_ptr[W](r.in2), _list_ptr(ul).unsafe_offset(2 * cells), cells)
    sl[1] = now.coef[PC_SW_DT]
    for _ in range(r.steps):  # driver-loop: over the time steps
        if adaptive:
            sl[0] = pde_host_reduce(PDE_TERM_SPEED, PDE_RED_MAX, u, u, cells, 1, ny, nx, 1, 0, grav)
        pde_sw_step_scalars(s, adaptive, cfl, dmin, dx, dy)
        var ly = sl[3]
        var lx = sl[2]
        var src = u
        var dst = v

        def task(c: Int) {imm src, imm dst, imm cells, imm ny, imm nx, imm bc, imm grav, imm half_g, imm ly, imm lx}:
            var hi = min(cells, (c + 1) * PDE_HOST_CHUNK)
            for j in range(c * PDE_HOST_CHUNK, hi):  # the task's cells
                pde_sw_point(src, dst, j, ny, nx, bc, grav, half_g, ly, lx)

        host_parallelize(task, pde_chunks(cells), 64 * cells)
        u = dst
        v = src
    _host_copy(u, _ptr[W](r.out0), cells)
    _host_copy(u.unsafe_offset(cells), _ptr[W](r.out1), cells)
    _host_copy(u.unsafe_offset(2 * cells), _ptr[W](r.out2), cells)
    var tp = _ptr[W](r.out_t)
    tp[unsafe_offset=0] = sl[4]
    _ = len(ul)
    _ = len(vl)
    _ = len(sl)


# ---------------------------------------------------------------- the spectral solvers


def _host_passes(mut a: PdePtr, mut b: PdePtr, dims: List[Int], inverse: Bool) raises:
    """The complex transform of every axis of the grid, in axis order: a -> b -> a ..; on return `a` holds the
    result (the two names are swapped after every pass). The inverse scales each axis by 1 / n (numpy's
    "backward" norm, the scale word made by the FFT family's rule)."""
    for ax in range(len(dims)):  # driver-loop: over the grid's axes
        var nlen = dims[ax]
        var scale = Float32(1)
        var scaled = False
        if inverse and nlen > 1:
            scale = Float32(Float64(1) / Float64(nlen))
            scaled = True
        fft_host_pass(a, False, dims, FftPass(ax, nlen, nlen, inverse, False, scale, scaled), False, False, False, b)
        var t = a
        a = b
        b = t


def _host_spectral(r: PdeRequest) raises:
    comptime W = DType.float32
    var n = r.size()
    var n0 = r.n0
    var n1 = r.n1
    var n2 = r.n2
    var first = r.first()
    var dims = r.dims()
    var k0 = r.coef[PC_KF0]
    var k1 = r.coef[PC_KF0 + 1]
    var k2 = r.coef[PC_KF0 + 2]
    var dtt = r.coef[PC_DT_TOTAL]
    var op = r.op
    var zl = List[Scalar[W]](length=2 * n, fill=unum[W, 0.0]())
    var wl = List[Scalar[W]](length=2 * n, fill=unum[W, 0.0]())
    var z = _list_ptr(zl)
    var w = _list_ptr(wl)
    var src = _ptr(r.in0)
    var chunks = pde_chunks(n)

    def gather(c: Int) {imm src, imm z, imm n}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_real_to_complex_point(src, z, i)

    host_parallelize(gather, chunks, 4 * n)
    _host_passes(z, w, dims, False)
    var zz = z

    if op == PDE_OP_POISSON_SPECTRAL:
        def poisson(c: Int) {imm zz, imm n, imm n0, imm n1, imm n2, imm first, imm k0, imm k1, imm k2}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's modes
                pde_poisson_point(zz, i, n0, n1, n2, first, k0, k1, k2)

        host_parallelize(poisson, chunks, 32 * n)
    else:
        def heat(c: Int) {imm zz, imm n, imm n0, imm n1, imm n2, imm first, imm k0, imm k1, imm k2, imm dtt}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's modes
                pde_heat_spectral_point(zz, i, n0, n1, n2, first, k0, k1, k2, dtt)

        host_parallelize(heat, chunks, 64 * n)
    _host_passes(z, w, dims, True)
    var y_out = _ptr(r.out0)
    var zr = z

    def take(c: Int) {imm zr, imm y_out, imm n}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_complex_real_point(zr, y_out, i)

    host_parallelize(take, chunks, 4 * n)
    _ = len(zl)
    _ = len(wl)


def _host_burgers(r: PdeRequest) raises:
    """The pseudo-spectral Burgers solver on the 1-D periodic grid of n points: z = the dealiased spectrum of u0;
    per step y = IFFT(z), q = FFT(y^2), z <- the implicit-explicit update (pde_burgers_point); u = Re IFFT(z)."""
    comptime W = DType.float32
    var n = r.size()
    var dims = r.dims()
    var kf = r.coef[PC_KF0 + 2]
    var half_dt = r.coef[PC_HALF_DT]
    var nu_dt = r.coef[PC_NU_DT]
    var zl = List[Scalar[W]](length=2 * n, fill=unum[W, 0.0]())
    var wl = List[Scalar[W]](length=2 * n, fill=unum[W, 0.0]())
    var yl = List[Scalar[W]](length=2 * n, fill=unum[W, 0.0]())
    var ql = List[Scalar[W]](length=2 * n, fill=unum[W, 0.0]())
    var z = _list_ptr(zl)
    var w = _list_ptr(wl)
    var y = _list_ptr(yl)
    var q = _list_ptr(ql)
    var src = _ptr(r.in0)
    var chunks = pde_chunks(n)

    def gather(c: Int) {imm src, imm y, imm n}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_real_to_complex_point(src, y, i)

    host_parallelize(gather, chunks, 4 * n)
    # one axis: one pass, y -> z
    fft_host_pass(y, False, dims, FftPass(0, n, n, False, False, Float32(1), False), False, False, False, z)
    var z0 = z

    def dealias(c: Int) {imm z0, imm n}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for i in range(c * PDE_HOST_CHUNK, hi):  # the task's modes
            pde_dealias_point(z0, i, n)

    host_parallelize(dealias, chunks, 8 * n)
    var inv_scale = Float32(Float64(1) / Float64(n))
    var inv_scaled = n > 1
    var inv_pass = FftPass(0, n, n, True, False, inv_scale if inv_scaled else Float32(1), inv_scaled)
    var fwd_pass = FftPass(0, n, n, False, False, Float32(1), False)
    for _ in range(r.steps):  # driver-loop: over the time steps
        fft_host_pass(z, False, dims, inv_pass, False, False, False, y)

        def square(c: Int) {imm y, imm w, imm n}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
                pde_square_point(y, w, i)

        host_parallelize(square, chunks, 8 * n)
        fft_host_pass(w, False, dims, fwd_pass, False, False, False, q)

        def update(c: Int) {imm z, imm q, imm n, imm kf, imm half_dt, imm nu_dt}:
            var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
            for i in range(c * PDE_HOST_CHUNK, hi):  # the task's modes
                pde_burgers_point(z, q, i, n, kf, half_dt, nu_dt)

        host_parallelize(update, chunks, 64 * n)
    fft_host_pass(z, False, dims, inv_pass, False, False, False, y)
    var y_out = _ptr(r.out0)

    def take(c: Int) {imm y, imm y_out, imm n}:
        var hi = min(n, (c + 1) * PDE_HOST_CHUNK)
        for i in range(c * PDE_HOST_CHUNK, hi):  # the task's points
            pde_complex_real_point(y, y_out, i)

    host_parallelize(take, chunks, 4 * n)
    _ = len(zl)
    _ = len(wl)
    _ = len(yl)
    _ = len(ql)


def _host_steps[W: DType](r: PdeRequest) raises:
    """The stepping solvers in the call's word."""
    var varied = r.coefficient != 0  # (the one compare a constant coefficient pays)
    if r.op == PDE_OP_HEAT:
        if varied:
            _host_heat[True, W](r)
        else:
            _host_heat[False, W](r)
    elif r.op == PDE_OP_ADVECTION:
        if varied:
            _host_advection[True, W](r)
        else:
            _host_advection[False, W](r)
    elif r.op == PDE_OP_WAVE:
        if varied:
            _host_wave[True, W](r)
        else:
            _host_wave[False, W](r)
    else:
        _host_shallow_water[W](r)


def pde_run_host(r: PdeRequest) raises:
    """RUN on the host column: the request's operation, into the door's output words."""
    if r.op >= PDE_OP_HEAT and r.op <= PDE_OP_SHALLOW_WATER:
        if r.wide:
            _host_steps[DType.uint64](r)
        else:
            _host_steps[DType.float32](r)
    elif r.op == PDE_OP_POISSON_SPECTRAL or r.op == PDE_OP_HEAT_SPECTRAL:
        _host_spectral(r)
    elif r.op == PDE_OP_BURGERS_SPECTRAL:
        _host_burgers(r)
    else:
        raise Error("RuntimeError: pde: unknown operation " + String(r.op))
