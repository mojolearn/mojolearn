# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE A SPREAD INTEGRATION BEGINS (lane S11): the first slope dy/dt, a consistent state of a differential-algebraic system, and the first
step's length.

THE SLOPE solves M y' = F(0, y): one system with M, none where M is the identity.

CONSISTENT INITIAL VALUES. Where M has empty rows (stiff/system.mojo `_algebraic`) the caller's variables with a derivative are kept and the
algebraic ones are solved for with the unknown slopes, by Newton's iteration on F(0, y) - M y' = 0 with the matrix M - h J of a short step:
(M - h J) x = h (F - M y'), the algebraic variables take x and the slopes x / h (P. N. Brown, A. C. Hindmarsh, L. R. Petzold, SIAM J. Sci.
Comput. 19 (1998) 1495, doi:10.1137/S1064827595289996), so the matrix is one the steps make and factor anyway. h is a thousandth of the
span, then shorter.

THE FIRST STEP is SciPy's `select_initial_step`, in slopes; of a differential-algebraic system, whose change of slope no evaluation gives,
DASSL's rule: a thousandth of the span, less where the slope is steep. State: none."""
from core.pinned_scalar import pk_a, pk_fma, pk_inf, pk_m, pk_pow, pk_q
from pkpd.implicit_coefficients import _rounding_norm
from spectral.krylov import KrylovOps
from stiff.ask import STIFF_PRE_GIVEN, STIFF_PRE_NONE
from stiff.cells import Copied, Moved, Stretched, Zero
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffWords
from stiff.step_cells import ScaledLess
from stiff.system import StiffOps

comptime _WHERE = "mojolearn.integrate.solve_ivp"
comptime _TRIES = 6
comptime _ITERATIONS = 12


struct StartMoved(StiffCell):
    """Newton's correction x, d: into the state a at the algebraic variables (e: 1 there, n of them) and, times s0, into the slope b at the
    others."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        if e[unsafe_offset=u % g.n] != Float32(0):
            a[unsafe_offset=u] = pk_a(a[unsafe_offset=u], d[unsafe_offset=u])
        else:
            b[unsafe_offset=u] = pk_fma(g.s0, d[unsafe_offset=u], b[unsafe_offset=u])


def mass_matrix[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], slot: Int) raises -> Bool:
    """The slot's matrix is M: False where it is singular."""
    return len(ops.sys.mass) == 0 or ops.sys.matrix(slot, Float32(1), Float32(0), Float32(0), False)


def mass_solve[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], slot: Int, made_now: Bool, b: Int, x: Int,
                                                                  scale: Int, bound: Float32) raises:
    """M x = b in `slot`, whose matrix is M (`made_now`: not yet)."""
    if len(ops.sys.mass) == 0:
        ops.sys.col.cells[Copied](ops.sys.m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=x, b=b))
        return
    var pre = ops.sys.pre
    if pre == STIFF_PRE_GIVEN:  # (it is near the inverse of M - c J, not of M)
        ops.sys.pre = STIFF_PRE_NONE
    var made = (not made_now or mass_matrix(ops, slot)) and ops.solve(slot, b, x, scale, bound)
    ops.sys.pre = pre
    if not made or not (ops.sys.norm(x, scale, Float32(0)) < pk_inf()):
        raise Error("ValueError: " + String(_WHERE) + ": mass is singular, and not by empty rows and columns: the algebraic equations of a "
                    + "differential-algebraic system are the empty rows of its mass")


def consistent_start[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], y: Int, f: Int, slope: Int, scale: Int,
                                                                        span: Float32, tol: Float32) raises:
    """f = F(0, y) and `slope` = dy/dt there, y made consistent first. J is the one at the start when this returns."""
    var m = ops.sys.m
    ops.sys.scale(y, 0, scale)
    ops.sys.linearize(Float32(0), y)
    if ops.sys.algebraic == 0:
        ops.sys.slope([Float32(0)], y, f)
        mass_solve(ops, 0, True, f, slope, scale, tol)
        return
    var x = ops.sys.col.rent(m)
    var r = ops.sys.col.rent(m)
    var massed = ops.sys.col.rent(m)
    var kept = ops.sys.col.rent(m)
    ops.sys.col.cells[Copied](m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=kept, b=y))
    var h = pk_m(Float32(1e-3), span)
    for attempt in range(_TRIES):  # driver-loop: over the lengths of the short step
        if attempt > 0:
            ops.sys.col.cells[Copied](m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=y, b=kept))
            ops.sys.linearize(Float32(0), y)
        ops.sys.col.cells[Zero](m, 1, StiffArgs(), StiffWords(a=slope))
        var old = pk_inf()
        for _ in range(_ITERATIONS):  # driver-loop: over Newton's iterations
            ops.sys.slope([Float32(0)], y, f)
            var product = ops.sys.mass_of(slope, ops.sys.B, massed)
            ops.sys.col.cells[ScaledLess](m, 2, StiffArgs(s0=Float32(1)), StiffWords(a=r, b=f, c=product))
            ops.sys.col.cells[Stretched](m, 1, StiffArgs(s0=h), StiffWords(a=r, b=r))
            if not ops.sys.matrix(0, Float32(1), h, Float32(0), False) or not ops.solve(0, r, x, scale, pk_m(tol, Float32(0.1))):
                break
            var size = ops.sys.norm(x, scale, Float32(1))
            if not (size < pk_inf()):
                break
            ops.sys.col.cells[StartMoved](m, 3, StiffArgs(n=ops.sys.n, s0=pk_q(Float32(1), h)), StiffWords(a=y, b=slope, d=x, e=ops.sys.mask))
            if size <= max(pk_m(tol, Float32(0.1)), _rounding_norm(ops.sys.rtol)):
                ops.sys.slope([Float32(0)], y, f)
                ops.sys.linearize(Float32(0), y)
                return
            if size > Float32(2) * old:
                break
            old = size
            ops.sys.linearize(Float32(0), y)  # (Newton's own matrix at each iterate: the start may be far from consistent)
        h = pk_m(h, Float32(0.1))
    raise Error("ValueError: " + String(_WHERE) + ": no consistent initial state was found for the algebraic equations of this mass: start the "
                + "variables whose rows of mass are empty nearer to a solution of their equations")


def first_step_of[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], y: Int, f: Int, slope: Int, scale: Int,
                                                                     t: Float32, span: Float32, most: Float32, order: Int) raises -> Float32:
    """The first step from time t, `span` to go (pkpd/ode_bodies.mojo `_select_initial_step`, and DASSL's rule)."""
    var m = ops.sys.m
    ops.sys.scale(y, 0, scale)
    var d1 = ops.sys.norm(slope, scale, Float32(1))
    if ops.sys.algebraic > 0:
        var h = pk_m(Float32(1e-3), span)
        if pk_m(d1, h) > Float32(0.5):
            h = pk_q(Float32(0.5), d1)
        return min(h, most)
    var d0 = ops.sys.norm(y, scale, Float32(1))
    var h0 = Float32(1e-6)
    if not (d0 < Float32(1e-5) or d1 < Float32(1e-5)):
        h0 = pk_m(Float32(0.01), pk_q(d0, d1))
    h0 = min(h0, span)
    var ahead = ops.sys.col.rent(m)
    var changed = ops.sys.col.rent(m)
    var moved = ops.sys.col.rent(m)
    ops.sys.col.cells[Moved](m, 2, StiffArgs(s0=h0), StiffWords(a=ahead, b=y, c=slope))
    ops.sys.slope([pk_a(t, h0)], ahead, changed)
    ops.sys.col.cells[ScaledLess](m, 2, StiffArgs(s0=Float32(1)), StiffWords(a=changed, b=changed, c=f))
    mass_solve(ops, 0, True, changed, moved, scale, Float32(0.01))
    var d2 = pk_q(ops.sys.norm(moved, scale, Float32(1)), h0)
    var h1: Float32
    if d1 <= Float32(1e-15) and d2 <= Float32(1e-15):
        h1 = max(Float32(1e-6), pk_m(h0, Float32(1e-3)))
    else:
        h1 = pk_pow(pk_q(Float32(0.01), max(d1, d2)), pk_q(Float32(1), Float32(order + 1)))
    return min(min(min(pk_m(Float32(100), h0), h1), span), most)
