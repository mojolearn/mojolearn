# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF A SPREAD INTEGRATION (lane S11): the continuous adjoint, with the forward run's linear algebra transposed and no matrix that
run does not make.

THE EQUATIONS. For a loss whose gradient in y(t_k) is w_k, the adjoint a solves M^T da/ds = F_y(t, y(t))^T a backwards, s = t_end - t,
from a = 0, and at each t_k gains M^-T w_k; the gradient in y0 is M^T a at the start (and a w at the start itself), the gradient in args the
integral over the span of (dF/dargs)^T a (Y. Cao, S. Li, L. Petzold, R. Serban, SIAM J. Sci. Comput. 24 (2003) 1076).

THE STORED NUMBERS OF L AND M (`stored`). They are parameters of M y' = L y + f like args: the gradient in L's number at (i, j) is the integral of
a_i y_j, and in M's that of -a_i y'_j. y' is the slope of the kept path's own polynomial.

ALGEBRAIC EQUATIONS (empty rows of M, index 1). The loss reads the algebraic variables as functions of the others and of args, so w_k becomes, by
the implicit function theorem, a gradient in the others alone and one in the parameters (stiff/start.mojo `adjoint_jump`); the adjoint's own
algebraic part is found again after each jump, by the consistent start of the transposed system. y0's algebraic numbers are a guess: their
gradient is 0.

THE GRADIENT OF THE DERIVATIVES (`slopes`: a loss also of S_j = dy/dp_j, whose equation is M S_j' = F_y S_j + F_p e_j). The adjoint l_j of S_j
solves the equation above from S_j's gradients; the adjoint of y gains the integral of d/dy [l_j . (F_y S_j + F_p e_j)], and args' gradient that of
its d/dargs. Second derivatives commute, so both are the slope along (S_j, e_j) of l_j's own pullback (F_y^T l_j, F_p^T l_j): one tangent of
the pullback's program a derivative (stiff/program.mojo `second`), no Hessian. The vectors stand as the forward run's do, the states' adjoints
first. S at the start is the identity or 0 whatever y0 is, so the l_j end there. With M: the same, M^T before every slope.

THE RUNS. The forward integration again, by the call's own method and steps, each step's state and slope kept (stiff/path.mojo): m words each a
step. Then BDF over the transposed system, begun again after each jump. Its J^T a is one pullback of f's program, and its systems are solved as
the forward ones are: the sparse factorization of the transpose, or the Krylov iteration on products with it.

THE INTEGRALS are Gauss and Legendre's three points a step of the adjoint, at its own polynomial.

THE ADJOINT'S TOLERANCES: the call's rtol, and absolute rtol times the size an adjoint has: the largest root mean square of the loss' gradients
over that of M times the constant vector (1 without M), for a jump is M^-T w. It has no unit of y's.

State: none."""
from core.device_lent import LentAnswers, publish_words
from core.fn_f5_shared import f5_addr, f5_field
from core.member_dtypes import MEMBER_F32
from core.result_store import ResultArray
from core.pinned_scalar import pk_a, pk_fma, pk_inf, pk_m, pk_q, pk_s
from pkpd.implicit_coefficients import PK_ODE_OK
from spectral.krylov import KrylovOps
from core.stiff_ask import STIFF_ARK, STIFF_BDF, STIFF_ETDRK4, STIFF_RADAU, StiffAsk
from stiff.cells import Added, Copied, Filled, SlopesIn, StoredGained, TangentsGained, Zero
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffColumn, StiffWords
from stiff.drive import StiffTaken, stiff_integrate, stiff_most_step, stiff_ops
from stiff.path import StiffPath
from stiff.start import adjoint_jump, mass_solve
from stiff.steps_ark import ArkSteps
from stiff.steps_bdf import BdfSteps
from stiff.steps_etd import EtdSteps, etd_points
from stiff.steps_radau import RadauSteps
from stiff.structure import StiffStored
from stiff.system import StiffOps
from usermodel.eval import um_ref


struct ArgsGained(StiffCell):
    """Number u of args' gradient a gains s0 times the sum over the first i3 evaluations, ascending, of their pullbacks' number n + u: b the
    evaluations (i0 words each), d the plan, i1 the answer's reference."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var acc = Float32(0)
        for s in range(g.i3):
            acc = pk_a(acc, um_ref(d, b.unsafe_offset(s * g.i0), g.i1)[unsafe_offset=g.n + u])
        a[unsafe_offset=u] = pk_fma(g.s0, acc, a[unsafe_offset=u])


struct StiffGains(Movable):
    """The gradients that are integrals over the span, on the run's column: args' numbers, and where they are asked the stored numbers of L and of
    M, each with the places of its numbers."""

    var nargs: Int
    var args: Int  # an address, as the others
    var linear: Int
    var linear_count: Int  # 0: not asked, or L is not given
    var linear_dense: Bool
    var linear_rows: Int
    var linear_cols: Int
    var mass: Int
    var mass_count: Int
    var mass_dense: Bool
    var mass_rows: Int
    var mass_cols: Int
    var slope: Int  # m words: the state's slope, for M

    def __init__[DEVICE: Bool](out self, mut col: StiffColumn[DEVICE], ask: StiffAsk) raises:
        self.nargs = ask.nargs
        self.args = col.rent(ask.nargs, True)
        self.linear = 0
        self.linear_count = 0
        self.linear_dense = False
        self.linear_rows = 0
        self.linear_cols = 0
        self.mass = 0
        self.mass_count = 0
        self.mass_dense = False
        self.mass_rows = 0
        self.mass_cols = 0
        self.slope = 0
        if ask.stored and ask.linear.given():
            var places = StiffStored(ask.linear.address, ask.linear.dtype, ask.n, String("integrate.solve_ivp_vjp: linear"))
            self.linear_count = places.count
            self.linear_dense = places.dense
            self.linear = col.rent(places.count, True)
            if not places.dense:
                self.linear_rows = col.put_ints(places.rows)
                self.linear_cols = col.put_ints(places.cols)
        if ask.stored and ask.mass.given():
            var places = StiffStored(ask.mass.address, ask.mass.dtype, ask.n, String("integrate.solve_ivp_vjp: mass"))
            self.mass_count = places.count
            self.mass_dense = places.dense
            self.mass = col.rent(places.count, True)
            self.slope = col.rent(ask.n * ask.B)
            if not places.dense:
                self.mass_rows = col.put_ints(places.rows)
                self.mass_cols = col.put_ints(places.cols)

    @always_inline
    def asked(self) -> Bool:
        return self.nargs > 0 or self.linear_count > 0 or self.mass_count > 0


def _integral[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], mut steps: BdfSteps, from_: Float32, to: Float32,
                                                                 into: StiffGains, room: Int) raises:
    """The part of the integrals between two times of the adjoint, the ends of its last step."""
    var h = pk_s(to, from_)
    var nodes: List[Float32] = [Float32(0.1127016653792583), Float32(0.5), Float32(0.8872983346207417)]
    var weights: List[Float32] = [Float32(5.0 / 18.0), Float32(4.0 / 9.0), Float32(5.0 / 18.0)]
    for k in range(3):  # small-loop(the three points)
        var s = pk_fma(nodes[k], h, from_)
        steps.at(ops, s, room)
        _gained(ops, s, room, pk_m(weights[k], h), into)


def _gained[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], s: Float32, v: Int, weight: Float32,
                                                               into: StiffGains) raises:
    """The gradients gain weight times what the adjoint v (B vectors) gives each at the adjoint's time s: (dF/dargs)^T v and the second derivatives
    beside it, v_i y_j at L's places and -v_i y'_j at M's, summed over the vectors."""
    var n = ops.sys.n
    var B = ops.sys.B
    var points = ops.sys.points
    var others = ops.sys.slopes * points
    var tl = pk_s(ops.sys.path.end, s)
    var signed = pk_m(weight, ops.sys.sign)
    ops.sys.path.state_at(ops.sys.col, tl, ops.sys.state)
    if into.nargs > 0:
        var table = ops.sys.col.table([ops.sys.clock(tl)])
        for i in range(len(ops.sys.pull)):  # small-loop(f's, and g's)
            ops.sys.pull[i].evaluate(ops.sys.col, table, B, ops.sys.state, B, False, v, points)
            # (the states' own adjoints alone: the derivatives' have their part in args by the second derivatives)
            ops.sys.col.cells[ArgsGained](
                into.nargs, 2 * points, StiffArgs(n=n, i0=ops.sys.pull[i].slots, i1=ops.sys.pull[i].out, i3=points, s0=signed),
                StiffWords(a=into.args, b=ops.sys.pull[i].values, d=ops.sys.pull[i].plan))
            if others > 0:
                ops.sys.pull[i].second(ops.sys.col, ops.sys.state + 4 * points * n, others)
                ops.sys.col.cells[TangentsGained](
                    into.nargs, 2 * others,
                    StiffArgs(n=into.nargs, i0=ops.sys.pull[i].slots, i1=ops.sys.pull[i].out, i2=n, i3=others, i4=1, s0=signed),
                    StiffWords(a=into.args, c=ops.sys.pull[i].tangents))
    if into.linear_count > 0:
        ops.sys.col.cells[StoredGained](
            into.linear_count, 2 * B, StiffArgs(n=n, i2=1 if into.linear_dense else 0, i3=B, s0=signed),
            StiffWords(a=into.linear, b=v, c=ops.sys.state, p=into.linear_rows, q=into.linear_cols))
    if into.mass_count > 0:  # (the path's own time runs with the integration, as M y' of it does: no sign)
        ops.sys.path.slope_at(ops.sys.col, tl, into.slope)
        ops.sys.col.cells[StoredGained](
            into.mass_count, 2 * B, StiffArgs(n=n, i2=1 if into.mass_dense else 0, i3=B, s0=-weight),
            StiffWords(a=into.mass, b=v, c=into.slope, p=into.mass_rows, q=into.mass_cols))


def _forward[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], ask: StiffAsk, mut taken: StiffTaken) raises:
    var most = stiff_most_step(ask)
    var times = ask.words(ask.times)
    if ask.method == STIFF_BDF:
        var steps = BdfSteps(ops, most)
        stiff_integrate[BdfSteps](ops, steps, ask, times, taken, True)
    elif ask.method == STIFF_RADAU:
        var steps = RadauSteps(ops, most)
        stiff_integrate[RadauSteps](ops, steps, ask, times, taken, True)
    elif ask.method == STIFF_ARK:
        var steps = ArkSteps(ops, most)
        stiff_integrate[ArkSteps](ops, steps, ask, times, taken, True)
    else:
        var steps = EtdSteps(ops, most, ask.method == STIFF_ETDRK4, etd_points(ask.contour))
        stiff_integrate[EtdSteps](ops, steps, ask, times, taken, True)


def _size_of_mass[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], ones: Int, room: Int) raises -> Float32:
    """The root mean square of M times the constant vector, 1 without M (module note THE ADJOINT'S TOLERANCES). One product, once a gradient."""
    if len(ops.sys.mass) == 0:
        return Float32(1)
    var moved = ops.sys.mass_of(ones, ops.sys.B, room)
    var size = ops.sys.norm(moved, ones, Float32(1))
    return size if size > Float32(0) and size < pk_inf() else Float32(1)


def stiff_gradient[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](ask: StiffAsk, var inner: List[O], var back: List[O]) raises -> List[ResultArray]:
    """The fields grad_y0 (y0's shape) and grad_args (args' numbers), and with `stored` grad_linear and grad_mass (the stored numbers of each, none
    of one that is not given). `inner`, `back`: the iteration's buffers for the call's method and for BDF."""
    comptime where = "mojolearn.integrate.solve_ivp_vjp"
    var m = ask.n * ask.B
    var ops = stiff_ops[DEVICE, O](ask, ask.method, False, StiffPath(m, True), inner^)
    var taken = StiffTaken(m, True)
    _forward(ops, ask, taken)
    if taken.state != PK_ODE_OK:
        raise Error("ValueError: " + String(where) + ": the integration does not reach the end of t_span, so it has no gradient")
    var times = ask.words(ask.times) if ask.t_eval != 0 else taken.path.times.copy()
    if len(times) != ask.columns:
        raise Error("ValueError: " + String(where) + ": grad_y holds " + String(ask.columns) + " times; y has " + String(len(times)))
    var span = ask.span()
    var path = StiffPath(m, True)
    swap(path, taken.path)
    path.end = span
    var rev = stiff_ops[DEVICE, O](ask, STIFF_BDF, True, path^, back^)
    if rev.sys.algebraic > 0 and ask.slopes > 0:
        raise Error("ValueError: " + String(where) + ": grad_dy with a mass that has empty rows: the derivatives of a differential-algebraic "
                    + "system's solution have no gradient here; give grad_y alone")
    var own = ask.points * ask.n  # y0's numbers
    var w = ask.cotangent
    if not ask.cotangent_there and DEVICE:
        w = rev.sys.col.rent(own * ask.columns)
        rev.sys.col.take(ask.cotangent, False, own * ask.columns, w)
    var slope_w = ask.slope_cotangent
    if slope_w != 0 and not ask.slope_cotangent_there and DEVICE:
        slope_w = rev.sys.col.rent((m - own) * ask.columns)
        rev.sys.col.take(ask.slope_cotangent, False, (m - own) * ask.columns, slope_w)
    var into = StiffGains(rev.sys.col, ask)
    var start = rev.sys.col.rent(m, True)  # the loss' own gradient in y0, in its first numbers
    var moved = rev.sys.col.rent(m)
    var room = rev.sys.col.rent(m)
    var held = rev.sys.col.rent(m) if rev.sys.algebraic > 0 else 0
    var ones = rev.sys.col.rent(m)
    rev.sys.col.cells[Filled](m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=ones))
    # the loss' gradients a row a time, and the largest of their root mean squares
    var seeds = rev.sys.col.rent(m * ask.columns)
    rev.sys.col.cells[SlopesIn](m * ask.columns, 1, StiffArgs(n=ask.n, i0=ask.slopes, i2=ask.columns, i3=ask.points),
                                StiffWords(a=w, b=seeds, e=slope_w))
    var size = rev.sys.largest_norm(seeds, ones, ask.B * ask.columns) if len(times) > 0 else Float32(0)
    if size > Float32(0):
        var least = max(pk_m(Float32(ask.rtol), pk_q(size, _size_of_mass(rev, ones, room))), Float32(1e-30))
        rev.sys.atol = rev.sys.col.put(List[Float32](length=ask.n, fill=least))
        rev.sys.atol_least = least
        var steps = BdfSteps(rev, span)
        rev.sys.col.cells[Zero](m, 1, StiffArgs(), StiffWords(a=steps.y))
        for j in range(len(times)):  # driver-loop: over the times, from the last back
            var k = len(times) - 1 - j
            var seed = seeds + 4 * k * m
            var s = pk_s(span, times[k])
            if rev.sys.algebraic > 0:
                adjoint_jump(rev, s, seed, moved, held, steps.scale, span, steps.tol)
                if into.asked():
                    _gained(rev, s, held, Float32(1), into)
            if times[k] <= Float32(0):
                var given = rev.sys.mass_of(moved, ask.B, room) if rev.sys.algebraic > 0 else seed
                rev.sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=start, b=start, c=given))
                continue
            if rev.sys.algebraic == 0:
                rev.sys.scale(seed, 0, steps.scale)
                mass_solve(rev, seed, moved, steps.scale, steps.tol)
            rev.sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=steps.y, b=steps.y, c=moved))
            var until = pk_s(span, times[k - 1]) if k > 0 else span
            if not (until > s):
                continue
            steps.again(rev, s, pk_s(until, s))
            while steps.now() < until:  # driver-loop: over the adjoint's steps
                var from_ = steps.now()
                if steps.step(rev, until) != PK_ODE_OK:
                    raise Error("ValueError: " + String(where) + ": the adjoint equation's steps became shorter than the spacing of "
                                + "float32 times: the gradient grows without bound over t_span")
                if into.asked():
                    _integral(rev, steps, from_, steps.now(), into, room)
        var massed = rev.sys.mass_of(steps.y, ask.B, room)
        rev.sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=start, b=start, c=massed))

    var fields = List[ResultArray]()
    var lent = LentAnswers(ask.y0_there)
    var shape: List[Int] = [ask.n]
    if ask.is_batch:
        shape = [ask.points, ask.n]
    _given(rev.sys.col, String("grad_y0"), start, own, shape, ask.y0_there, lent, fields)
    _given(rev.sys.col, String("grad_args"), into.args, ask.nargs, List[Int](length=1, fill=ask.nargs), ask.y0_there, lent, fields)
    if ask.stored:
        _given(rev.sys.col, String("grad_linear"), into.linear, into.linear_count, List[Int](length=1, fill=into.linear_count), ask.y0_there, lent,
               fields)
        _given(rev.sys.col, String("grad_mass"), into.mass, into.mass_count, List[Int](length=1, fill=into.mass_count), ask.y0_there, lent, fields)
    rev.sys.col.wait()  # (the copies into the answers that stay)
    lent.give_into(fields)
    rev.sys.close()
    ops.sys.close()
    return fields^


def _given[DEVICE: Bool](mut col: StiffColumn[DEVICE], var name: String, src: Int, count: Int, shape: List[Int], there: Bool, mut lent: LentAnswers,
                         mut fields: List[ResultArray]) raises:
    """One answer of `count` words, in the order the answers are asked: on the device where y0 was lent there, else brought home. No number has no
    place to stay in: an empty one is the host's."""
    if there and count > 0:
        var at = lent.make(name^, MEMBER_F32, shape, 4 * count, len(fields))
        col.cells[Copied](count, 1, StiffArgs(s0=Float32(1)), StiffWords(a=at, b=src))
        comptime if DEVICE:
            publish_words(col.ctx[0], at, count, MEMBER_F32)
        return
    var field = f5_field(name, MEMBER_F32, shape, False)
    col.home_into(src, count, f5_addr(field))
    fields.append(field^)
