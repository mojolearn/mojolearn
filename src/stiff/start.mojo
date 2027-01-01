# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE A SPREAD INTEGRATION BEGINS (lane S11): the first slope dy/dt, a consistent state of a differential-algebraic system, and the first
step's length.

THE SLOPE solves M y' = F(0, y): one system with M, factored once an integration, none where M is the identity.

CONSISTENT INITIAL VALUES. Where M has empty rows (stiff/system.mojo `_algebraic`) the caller's variables with a derivative are kept and the
algebraic ones are solved for with the unknown slopes, by Newton's iteration on F(0, y) - M y' = 0 (the problem of P. N. Brown, A. C.
Hindmarsh, L. R. Petzold, SIAM J. Sci. Comput. 19 (1998) 1495, doi:10.1137/S1064827595289996).

THE SYSTEM OF A START. Its unknowns are the slopes at the variables with a derivative and the algebraic variables themselves, so its matrix has
M's columns at the first and -J's at the second: (M - h J P) x = h (F - M y'), P the algebraic variables' columns, which then take x and the slopes
x / h. h is a unit alone, a thousandth of the span, in which a slope has y's size: the solution is the same for every h. The matrix has the
places of a step's, whose structure is analysed once. (The reference takes a step's own matrix M - h J, which is this one only for an h short
beside every rate of J: a stiff J, 1 / h^2 of a mesh, has none that float32's times can hold.) It is singular exactly where the algebraic equations do
not determine the algebraic variables: an index above 1.

THE FIRST STEP is SciPy's `select_initial_step`, in slopes; of a differential-algebraic system, whose change of slope no evaluation gives,
DASSL's rule: a thousandth of the span, less where the slope is steep. State: none."""
from core.pinned_scalar import pk_a, pk_fma, pk_inf, pk_m, pk_pow, pk_q
from pkpd.implicit_coefficients import _rounding_norm
from spectral.krylov import KrylovOps
from core.stiff_ask import STIFF_PRE_GIVEN, STIFF_PRE_NONE
from stiff.cells import Added, Copied, Moved, Stretched, Zero
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffWords
from stiff.step_cells import ScaledLess
from stiff.system import StiffOps

comptime _WHERE = "mojolearn.integrate.solve_ivp"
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


def mass_matrix[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O]) raises -> Bool:
    """M factored, or its numbers taken, once an integration: False where it is singular."""
    if len(ops.sys.mass) > 0 and not ops.sys.mass_ready:
        ops.sys.mass_ready = ops.sys.matrix(ops.sys.mass_slot, Float32(1), Float32(0), Float32(0), False)
        return ops.sys.mass_ready
    return True


def mass_solve[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], b: Int, x: Int, scale: Int,
                                                                  bound: Float32) raises:
    """M x = b. `bound`: of x's error in the scaled norm."""
    if len(ops.sys.mass) == 0:
        ops.sys.col.cells[Copied](ops.sys.m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=x, b=b))
        return
    var pre = ops.sys.pre
    if pre == STIFF_PRE_GIVEN:  # (it is near the inverse of M - c J, not of M)
        ops.sys.pre = STIFF_PRE_NONE
    var made = mass_matrix(ops) and ops.solve(ops.sys.mass_slot, b, x, scale, bound)
    ops.sys.pre = pre
    if not made or not (ops.sys.norm(x, scale, Float32(0)) < pk_inf()):
        raise Error("ValueError: " + String(_WHERE) + ": mass is singular, and not by empty rows and columns: the algebraic equations of a "
                    + "differential-algebraic system are the empty rows of its mass")


def consistent_start[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], y: Int, f: Int, slope: Int, scale: Int,
                                                                        span: Float32, tol: Float32, t: Float32 = 0.0) raises:
    """f = F(t, y) and `slope` = dy/dt there, y made consistent first. J is the one at the start when this returns. `span`: the time to go, over
    which an error e of the slope moves the state by at most span e: its bound is Newton's for a state, divided by it."""
    var m = ops.sys.m
    ops.sys.scale(y, 0, scale)
    ops.sys.linearize(t, y)
    if ops.sys.algebraic == 0:
        ops.sys.slope([t], y, f)
        mass_solve(ops, f, slope, scale, pk_q(tol, span))
        return
    var x = ops.sys.start_room()
    var r = x + 4 * m
    var massed = r + 4 * m
    var h = pk_m(Float32(1e-3), span)
    ops.sys.col.cells[Zero](m, 1, StiffArgs(), StiffWords(a=slope))
    var old = pk_inf()
    for _ in range(_ITERATIONS):  # driver-loop: over Newton's iterations
        ops.sys.slope([t], y, f)
        var product = ops.sys.mass_of(slope, ops.sys.B, massed)
        ops.sys.col.cells[ScaledLess](m, 2, StiffArgs(s0=Float32(1)), StiffWords(a=r, b=f, c=product))
        ops.sys.col.cells[Stretched](m, 1, StiffArgs(s0=h), StiffWords(a=r, b=r))
        if (not ops.sys.matrix(0, Float32(1), h, Float32(0), False, True)
                or not ops.solve(0, r, x, scale, pk_m(tol, Float32(0.1)))):
            break
        var size = ops.sys.norm(x, scale, Float32(1))
        if not (size < pk_inf()):
            break
        ops.sys.col.cells[StartMoved](m, 3, StiffArgs(n=ops.sys.n, s0=pk_q(Float32(1), h)), StiffWords(a=y, b=slope, d=x, e=ops.sys.mask))
        if size <= max(pk_m(tol, Float32(0.1)), _rounding_norm(ops.sys.rtol)):
            ops.sys.slope([t], y, f)
            ops.sys.linearize(t, y)
            return
        if size > Float32(2) * old:
            break
        old = size
        ops.sys.linearize(t, y)  # (Newton's own matrix at each iterate: the start may be far from consistent)
    raise Error("ValueError: " + String(_WHERE) + ": no consistent initial state was found for the algebraic equations of this mass: start the "
                + "variables whose rows of mass are empty nearer to a solution of their equations")


struct JumpMoved(StiffCell):
    """a += d, times s0 at the algebraic variables (e: 1 there, n of them)."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var part = g.s0 if e[unsafe_offset=u % g.n] != Float32(0) else Float32(1)
        a[unsafe_offset=u] = pk_fma(part, d[unsafe_offset=u], a[unsafe_offset=u])


struct Algebraic(StiffCell):
    """a = b at the algebraic variables (e: 1 there, n of them), else 0."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = b[unsafe_offset=u] if e[unsafe_offset=u % g.n] != Float32(0) else Float32(0)


def adjoint_jump[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], t: Float32, given: Int, z: Int, held: Int,
                                                                    scale: Int, span: Float32, tol: Float32) raises:
    """What a loss' gradient `given` in the state at time t adds to the adjoint of a differential-algebraic system of index 1: z with
        M^T z - J^T (z at the algebraic equations) = given,
    its numbers at the differential equations the jump of a there, those at the algebraic ones, which are also left in `held`, the multipliers
    by which the loss reads the algebraic variables as functions of the others and of args (Cao, Li, Petzold and Serban, section 3.2). The system is
    a start's (module note), of the transposes, whose algebraic unknowns are the multipliers / h; what a solve leaves over is corrected."""
    var m = ops.sys.m
    var n = ops.sys.n
    ops.sys.scale(given, 0, scale)
    ops.sys.linearize(t, given)  # (a transposed system's J is the forward state's at t)
    var x = ops.sys.start_room()
    var r = x + 4 * m
    var massed = r + 4 * m
    var h = pk_m(Float32(1e-3), span)
    ops.sys.col.cells[Zero](m, 1, StiffArgs(), StiffWords(a=z))
    ops.sys.col.cells[Copied](m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=r, b=given))
    var made = ops.sys.matrix(0, Float32(1), h, Float32(0), False, True)
    var old = pk_inf()
    for _ in range(_ITERATIONS):  # driver-loop: over the corrections
        if not made or not ops.solve(0, r, x, scale, pk_m(tol, Float32(0.1))):
            break
        # (the correction's size in z's own units: a multiplier that is large beside h is no small correction)
        ops.sys.col.cells[Zero](m, 1, StiffArgs(), StiffWords(a=held))
        ops.sys.col.cells[JumpMoved](m, 2, StiffArgs(n=n, s0=h), StiffWords(a=held, d=x, e=ops.sys.mask))
        ops.sys.col.cells[JumpMoved](m, 2, StiffArgs(n=n, s0=h), StiffWords(a=z, d=x, e=ops.sys.mask))
        var size = ops.sys.norm(held, scale, Float32(1))
        ops.sys.col.cells[Algebraic](m, 1, StiffArgs(n=n), StiffWords(a=held, b=z, e=ops.sys.mask))
        if size <= max(pk_m(tol, Float32(0.1)), _rounding_norm(ops.sys.rtol)):
            return
        if not (size < pk_inf()) or size > Float32(2) * old:
            break
        old = size
        # r = given - M^T z + J^T held
        ops.sys.product(held, ops.sys.B, x)
        ops.sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=r, b=given, c=x))
        var product = ops.sys.mass_of(z, ops.sys.B, massed)
        ops.sys.col.cells[ScaledLess](m, 2, StiffArgs(s0=Float32(1)), StiffWords(a=r, b=r, c=product))
    raise Error("ValueError: mojolearn.integrate.solve_ivp_vjp: the algebraic equations of this mass do not determine the variables without a "
                + "derivative at a time of t_eval, so the loss has no gradient there")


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
    var ahead = ops.sys.start_room()
    var changed = ahead + 4 * m
    var moved = changed + 4 * m
    ops.sys.col.cells[Moved](m, 2, StiffArgs(s0=h0), StiffWords(a=ahead, b=y, c=slope))
    ops.sys.slope([pk_a(t, h0)], ahead, changed)
    ops.sys.col.cells[ScaledLess](m, 2, StiffArgs(s0=Float32(1)), StiffWords(a=changed, b=changed, c=f))
    mass_solve(ops, changed, moved, scale, pk_m(Float32(0.01), d1))  # (a hundredth of the slope's own size)
    var d2 = pk_q(ops.sys.norm(moved, scale, Float32(1)), h0)
    var h1: Float32
    if d1 <= Float32(1e-15) and d2 <= Float32(1e-15):
        h1 = max(Float32(1e-6), pk_m(h0, Float32(1e-3)))
    else:
        h1 = pk_pow(pk_q(Float32(0.01), max(d1, d2)), pk_q(Float32(1), Float32(order + 1)))
    return min(min(min(pk_m(Float32(100), h0), h1), span), most)
