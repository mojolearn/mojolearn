# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE A SPREAD INTEGRATION BEGINS (lane S11): the first slope dy/dt, a consistent state of a differential-algebraic system, and the first
step's length. W: the integration's word.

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
from core.pinned_scalar import pk_inf, pk_m
from core.width_words import ueq, ugt, ule, ult, upos_inf
from pkpd.implicit_coefficients import _rounding_norm
from pkpd.width_steps import WPtr, oa, ofma, oint, om, omax, omin, onum, opow, oq
from spectral.krylov import KrylovOps
from core.stiff_ask import STIFF_PRE_GIVEN, STIFF_PRE_NONE
from stiff.cells import Added, Copied, CopiedOf, Moved, Stretched, Zero, ZeroOf
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffArgsOf, StiffCell, StiffWordCell, StiffWords, word_bytes
from stiff.step_cells import ScaledLess
from stiff.system import StiffOps

comptime _WHERE = "mojolearn.integrate.solve_ivp"
comptime _ITERATIONS = 12


struct StartMoved[W: DType](StiffWordCell):
    """Newton's correction x, d: into the state a at the algebraic variables (e: 1 there, n of them) and, times s0, into the slope b at the
    others."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        if not ueq(e[unsafe_offset=u % g.n], onum[Self.E, 0.0]()):
            a[unsafe_offset=u] = oa(a[unsafe_offset=u], d[unsafe_offset=u])
        else:
            b[unsafe_offset=u] = ofma(g.s0, d[unsafe_offset=u], b[unsafe_offset=u])


def mass_matrix[DEVICE: Bool, O: KrylovOps & Movable & Deinitable, W: DType, //](mut ops: StiffOps[DEVICE, O, W]) raises -> Bool:
    """M factored, or its numbers taken, once an integration: False where it is singular."""
    if len(ops.sys.mass) > 0 and not ops.sys.mass_ready:
        ops.sys.mass_ready = ops.sys.matrix(ops.sys.mass_slot, oint[W](1), oint[W](0), oint[W](0), False)
        return ops.sys.mass_ready
    return True


def mass_solve[DEVICE: Bool, O: KrylovOps & Movable & Deinitable, W: DType, //](mut ops: StiffOps[DEVICE, O, W], b: Int, x: Int, scale: Int,
                                                                                bound: Scalar[W]) raises:
    """M x = b. `bound`: of x's error in the scaled norm."""
    if len(ops.sys.mass) == 0:
        ops.sys.col.word_cells[CopiedOf[W]](ops.sys.m, 1, StiffArgsOf[W](s0=oint[W](1)), StiffWords(a=x, b=b))
        return
    var pre = ops.sys.pre
    if pre == STIFF_PRE_GIVEN:  # (it is near the inverse of M - c J, not of M)
        ops.sys.pre = STIFF_PRE_NONE
    var made = mass_matrix(ops) and ops.solve(ops.sys.mass_slot, b, x, scale, bound, True)
    ops.sys.pre = pre
    if not made or not ult(ops.sys.norm(x, scale, oint[W](0)), upos_inf[W]()):
        raise Error("ValueError: " + String(_WHERE) + ": mass is singular, and not by empty rows and columns: the algebraic equations of a "
                    + "differential-algebraic system are the empty rows of its mass")


def consistent_start[DEVICE: Bool, O: KrylovOps & Movable & Deinitable, W: DType, //](
    mut ops: StiffOps[DEVICE, O, W], y: Int, f: Int, slope: Int, scale: Int, span: Scalar[W], tol: Scalar[W], t: Scalar[W]) raises:
    """f = F(t, y) and `slope` = dy/dt there, y made consistent first. J is the one at the start when this returns. `span`: the time to go, over
    which an error e of the slope moves the state by at most span e: its bound is Newton's for a state, divided by it."""
    var m = ops.sys.m
    ops.sys.scale(y, 0, scale)
    ops.sys.linearize(t, y)
    if ops.sys.algebraic == 0:
        ops.sys.slope([t], y, f)
        mass_solve(ops, f, slope, scale, oq(tol, span))
        return
    var x = ops.sys.start_room()
    var r = x + word_bytes[W]() * m
    var massed = r + word_bytes[W]() * m
    var h = om(onum[W, 1e-3](), span)
    var tenth = om(tol, onum[W, 0.1]())
    ops.sys.col.word_cells[ZeroOf[W]](m, 1, StiffArgsOf[W](), StiffWords(a=slope))
    var old = upos_inf[W]()
    for _ in range(_ITERATIONS):  # driver-loop: over Newton's iterations
        ops.sys.slope([t], y, f)
        var product = ops.sys.mass_of(slope, ops.sys.B, massed)
        ops.sys.col.word_cells[ScaledLess[W]](m, 2, StiffArgsOf[W](s0=oint[W](1)), StiffWords(a=r, b=f, c=product))
        ops.sys.col.word_cells[Stretched[W]](m, 1, StiffArgsOf[W](s0=h), StiffWords(a=r, b=r))
        if (not ops.sys.matrix(0, oint[W](1), h, oint[W](0), False, True)
                or not ops.solve(0, r, x, scale, tenth)):
            break
        var size = ops.sys.norm(x, scale, oint[W](1))
        if not ult(size, upos_inf[W]()):
            break
        ops.sys.col.word_cells[StartMoved[W]](m, 3, StiffArgsOf[W](n=ops.sys.n, s0=oq(oint[W](1), h)), StiffWords(a=y, b=slope, d=x, e=ops.sys.mask))
        if ule(size, omax(tenth, _rounding_norm(ops.sys.rtol))):
            ops.sys.slope([t], y, f)
            ops.sys.linearize(t, y)
            return
        if ugt(size, om(oint[W](2), old)):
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
        a[unsafe_offset=u] = ofma(part, d[unsafe_offset=u], a[unsafe_offset=u])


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
    a start's (module note), of the transposes, whose algebraic unknowns are the multipliers / h; what a solve leaves over is corrected. Of a
    gradient, which is float32's."""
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
        ops.sys.col.word_cells[ScaledLess[DType.float32]](m, 2, StiffArgs(s0=Float32(1)), StiffWords(a=r, b=r, c=product))
    raise Error("ValueError: mojolearn.integrate.solve_ivp_vjp: the algebraic equations of this mass do not determine the variables without a "
                + "derivative at a time of t_eval, so the loss has no gradient there")


def first_step_of[DEVICE: Bool, O: KrylovOps & Movable & Deinitable, W: DType, //](
    mut ops: StiffOps[DEVICE, O, W], y: Int, f: Int, slope: Int, scale: Int, t: Scalar[W], span: Scalar[W], most: Scalar[W],
    order: Int) raises -> Scalar[W]:
    """The first step from time t, `span` to go (pkpd/ode_bodies.mojo `_select_initial_step`, and DASSL's rule)."""
    var m = ops.sys.m
    ops.sys.scale(y, 0, scale)
    var d1 = ops.sys.norm(slope, scale, oint[W](1))
    if ops.sys.algebraic > 0:
        var h = om(onum[W, 1e-3](), span)
        if ugt(om(d1, h), onum[W, 0.5]()):
            h = oq(onum[W, 0.5](), d1)
        return omin(h, most)
    var d0 = ops.sys.norm(y, scale, oint[W](1))
    var h0 = onum[W, 1e-6]()
    if not (ult(d0, onum[W, 1e-5]()) or ult(d1, onum[W, 1e-5]())):
        h0 = om(onum[W, 0.01](), oq(d0, d1))
    h0 = omin(h0, span)
    var ahead = ops.sys.start_room()
    var changed = ahead + word_bytes[W]() * m
    var moved = changed + word_bytes[W]() * m
    ops.sys.col.word_cells[Moved[W]](m, 2, StiffArgsOf[W](s0=h0), StiffWords(a=ahead, b=y, c=slope))
    ops.sys.slope([oa(t, h0)], ahead, changed)
    ops.sys.col.word_cells[ScaledLess[W]](m, 2, StiffArgsOf[W](s0=oint[W](1)), StiffWords(a=changed, b=changed, c=f))
    mass_solve(ops, changed, moved, scale, om(onum[W, 0.01](), d1))  # (a hundredth of the slope's own size)
    var d2 = oq(ops.sys.norm(moved, scale, oint[W](1)), h0)
    var h1: Scalar[W]
    if ule(d1, onum[W, 1e-15]()) and ule(d2, onum[W, 1e-15]()):
        h1 = omax(onum[W, 1e-6](), om(h0, onum[W, 1e-3]()))
    else:
        h1 = opow(oq(onum[W, 0.01](), omax(d1, d2)), oq(oint[W](1), oint[W](order + 1)))
    return omin(omin(omin(om(oint[W](100), h0), h1), span), most)
