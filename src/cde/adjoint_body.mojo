# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CONTINUOUS ADJOINT of a controlled equation: the gradient of its answered states by a second solve, from the last time to the first, of
    z' = F X',   a' = -(d(F X')/dz)^T a,   q' = -(d(F X')/dargs)^T a,   r' = -(F^T a) (1, f, f^2),
a the gradient in the state, q args' and r that in b, 2c and 3d of the piece the solve is in, f the time since the piece's start. It is what
integrate.solve_ivp's adjoint='continuous' integrates (optimize/rules_adjoint_ivp.mojo has the derivation), with the path's part beside it.
There the equations are a program handed to solve_ivp; a path is no program, so here they are a field of this family's own solve.

ONE SOLVE, TWO FIELDS. `cd_solve` (cde/solve_body.mojo) steps both; its stops are the forward's counted from the end, so a step lies in one
piece here too. The solver's time is s = CC_SPAN - t, in which the signs above turn. AT A TIME OF THE ANSWER the gradient given there is added
to a and z is the answered state again (`reach`); at a piece's end r goes to the path's gradient and begins at 0 (`left`).

WHAT IT ANSWERS is the derivative of the equation's exact solution, to the tolerances (cdeint_vjp's words); no step of the forward is kept.

The state, CP_M numbers: [z (n) | a (n) | q (CP_K) | r (3 c, where CP_X_BAR)], words of the solve's W (lane w1464): float32, or a binary64 in 64
bits. One thread; the caller's words only; no allocation, no state."""
from core.width_words import unan, uneg
from cde.pull_body import cd_slope_back, cd_spread, cd_zero
from cde.solve_body import CdeSweep
from cde.words import (
    CC_SPAN, CP_AT_ASK, CP_AT_THETA, CP_AT_XB, CP_AT_ZB, CP_C, CP_K, CP_M, CP_N, CP_NT, CP_X_BAR, CP_X_WORDS, cp,
)
from optimize.asked_step_cells import step_asked
from pkpd.bodies import FPtr, IPtr
from pkpd.width_steps import WPtr, oa, ofinite, os


@always_inline
def _fill_path[W: DType, //](spec: IPtr, own: WPtr[W], value: Scalar[W]):
    if cp(spec, CP_X_BAR) == 0:
        return
    for e in range(cp(spec, CP_X_WORDS)):
        own[unsafe_offset=e] = value


@always_inline
def _take[W: DType, //](spec: IPtr, ws: WPtr[W], y: Int, first: WPtr[W], zs: WPtr[W], answer: Int):
    """The gradient given at time `answer` into a, and the answered state into z."""
    var n = cp(spec, CP_N)
    for i in range(n):
        ws[unsafe_offset=y + n + i] = oa(ws[unsafe_offset=y + n + i], first[unsafe_offset=answer * n + i])
        ws[unsafe_offset=y + i] = zs[unsafe_offset=answer * n + i]


struct CdeAdjointField[ASKS: Bool, WORD: DType = DType.float32](CdeSweep):
    """The adjoint equations (module note). `first`: the gradient in the answered states, (CP_NT, n); `own`: the path's gradient."""

    comptime TIMED = True
    comptime VECTOR_TOL = True
    comptime RETRY = True
    comptime CONTROLLED = False
    comptime JUMPS = True
    comptime W = Self.WORD

    @staticmethod
    def rhs(prm: FPtr, pb: Int, spec: IPtr, m: Int, ws: FPtr, x_at: Int, r_at: Int, f_at: Int, t: Float32):
        Self.rhs_in[DType.float32](prm, pb, spec, m, ws, x_at, r_at, f_at, t)

    @staticmethod
    def rhs_in[W: DType](prm: WPtr[W], pb: Int, spec: IPtr, m: Int, ws: WPtr[W], x_at: Int, r_at: Int, f_at: Int, t: Scalar[W]):
        var n = cp(spec, CP_N)
        var k = cp(spec, CP_K)
        var wide = 3 * cp(spec, CP_C)
        var theta = cp(spec, CP_AT_THETA)
        var xb = cp(spec, CP_AT_XB)
        var zb = cp(spec, CP_AT_ZB)
        cd_zero(ws, theta, k)
        cd_zero(ws, xb, wide)
        cd_slope_back[Self.ASKS, True](prm, spec, ws, os(prm[unsafe_offset=CC_SPAN], t), x_at, x_at + n, f_at)
        for i in range(n):
            ws[unsafe_offset=f_at + i] = uneg(ws[unsafe_offset=f_at + i])
            ws[unsafe_offset=f_at + n + i] = ws[unsafe_offset=zb + i]
        for e in range(k):
            ws[unsafe_offset=f_at + 2 * n + e] = ws[unsafe_offset=theta + e]
        for e in range(m - 2 * n - k):
            ws[unsafe_offset=f_at + 2 * n + k + e] = ws[unsafe_offset=xb + e]

    @staticmethod
    def jac(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, j_at: Int, t: Float32):
        """No method here reads one."""
        pass

    @staticmethod
    def begin(spec: IPtr, ws: WPtr[Self.W], y: Int, first: WPtr[Self.W], own: WPtr[Self.W], zs: WPtr[Self.W]) -> Bool:
        """False: the forward stopped before the last time, and its state there is NaN."""
        cd_zero(ws, y, cp(spec, CP_M))
        _take(spec, ws, y, first, zs, cp(spec, CP_NT) - 1)
        var finite = True
        for i in range(cp(spec, CP_N)):
            finite = finite and ofinite(ws[unsafe_offset=y + i])
        _fill_path(spec, own, Scalar[Self.W](0) if finite else unan[Self.W]())
        return finite

    @staticmethod
    def reach(spec: IPtr, ws: WPtr[Self.W], y: Int, first: WPtr[Self.W], zs: WPtr[Self.W], answer: Int):
        _take(spec, ws, y, first, zs, answer)

    @staticmethod
    def left(prm: WPtr[Self.W], spec: IPtr, ws: WPtr[Self.W], y: Int, own: WPtr[Self.W], piece: Int):
        comptime if Self.ASKS:
            if step_asked(rebind[FPtr](ws.unsafe_offset(cp(spec, CP_AT_ASK)))):  # (the step is made again)
                return
        if cp(spec, CP_X_BAR) == 0:
            return
        var r = y + 2 * cp(spec, CP_N) + cp(spec, CP_K)
        cd_spread(prm, spec, ws, r, piece, own)
        cd_zero(ws, r, 3 * cp(spec, CP_C))

    @staticmethod
    def failed(spec: IPtr, ws: WPtr[Self.W], own: WPtr[Self.W], zs: WPtr[Self.W], stop: Int):
        comptime if Self.ASKS:
            if step_asked(rebind[FPtr](ws.unsafe_offset(cp(spec, CP_AT_ASK)))):
                return
        _fill_path(spec, own, unan[Self.W]())
