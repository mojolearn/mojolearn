# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF A SPREAD INTEGRATION (lane S11): the continuous adjoint, with the forward run's linear algebra transposed and no matrix that
run does not make.

THE EQUATIONS. For a loss whose gradient in y(t_k) is w_k, the adjoint a solves M^T da/ds = F_y(t, y(t))^T a backwards, s = t_end - t,
from a = 0, and at each t_k gains M^-T w_k; the gradient in y0 is M^T a at the start (and a w at the start itself), the gradient in args the
integral over the span of (dF/dargs)^T a (Y. Cao, S. Li, L. Petzold, R. Serban, SIAM J. Sci. Comput. 24 (2003) 1076).

ALGEBRAIC EQUATIONS (empty rows of M, index 1). The loss reads the algebraic variables as functions of the others and of args, so w_k becomes, by
the implicit function theorem, a gradient in the others alone and one in args (stiff/start.mojo `adjoint_jump`); the adjoint's own algebraic
part is found again after each jump, by the consistent start of the transposed system. y0's algebraic numbers are a guess: their gradient is 0.

THE RUNS. The forward integration again, by the call's own method and steps, each step's state and slope kept (stiff/path.mojo): m words each a
step. Then BDF over the transposed system, begun again after each jump. Its J^T a is one pullback of f's program, and its systems are solved as
the forward ones are: the sparse factorization of the transpose, or the Krylov iteration on products with it.

THE INTEGRAL is Gauss and Legendre's three points a step of the adjoint, at its own polynomial.

THE ADJOINT'S TOLERANCES: the call's rtol, and absolute rtol times the root mean square of the loss' gradients: it has no unit of y's.

State: none."""
from core.device_lent import LentAnswers, publish_words
from core.fn_f5_shared import f5_addr, f5_field
from core.member_dtypes import MEMBER_F32
from core.result_store import ResultArray
from core.pinned_scalar import pk_a, pk_fma, pk_m, pk_s
from pkpd.implicit_coefficients import PK_ODE_OK
from spectral.krylov import KrylovOps
from stiff.ask import STIFF_ARK, STIFF_BDF, STIFF_ETDRK4, STIFF_RADAU, StiffAsk
from stiff.cells import Added, Copied, Filled, Zero
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffWords
from stiff.drive import StiffTaken, stiff_integrate, stiff_most_step, stiff_ops
from stiff.path import StiffPath
from stiff.start import adjoint_jump, mass_solve
from stiff.steps_ark import ArkSteps
from stiff.steps_bdf import BdfSteps
from stiff.steps_etd import EtdSteps
from stiff.steps_radau import RadauSteps
from stiff.system import StiffOps
from usermodel.eval import um_ref


struct ColumnIn(StiffCell):
    """Column i0 of the n-column rows b, as a vector a."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = b[unsafe_offset=u * g.n + g.i0]


struct ArgsGained(StiffCell):
    """Number u of args' gradient a gains s0 times the sum over the i3 states, ascending, of their pullbacks' number n + u: b the evaluations (i0
    words each), d the plan, i1 the answer's reference."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var acc = Float32(0)
        for s in range(g.i3):
            acc = pk_a(acc, um_ref(d, b.unsafe_offset(s * g.i0), g.i1)[unsafe_offset=g.n + u])
        a[unsafe_offset=u] = pk_fma(g.s0, acc, a[unsafe_offset=u])


def _integral[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], mut steps: BdfSteps, from_: Float32, to: Float32,
                                                                 nargs: Int, dst: Int, room: Int) raises:
    """The part of args' gradient between two times of the adjoint, the ends of its last step."""
    var h = pk_s(to, from_)
    var nodes: List[Float32] = [Float32(0.1127016653792583), Float32(0.5), Float32(0.8872983346207417)]
    var weights: List[Float32] = [Float32(5.0 / 18.0), Float32(4.0 / 9.0), Float32(5.0 / 18.0)]
    for k in range(3):  # small-loop(the three points)
        var s = pk_fma(nodes[k], h, from_)
        steps.at(ops, s, room)
        _args_gained(ops, s, room, pk_m(weights[k], h), nargs, dst)


def _args_gained[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], s: Float32, v: Int, weight: Float32, nargs: Int,
                                                                    dst: Int) raises:
    """dst += weight (dF/dargs)^T v at the adjoint's time s."""
    var tl = pk_s(ops.sys.path.end, s)
    ops.sys.path.state_at(ops.sys.col, tl, ops.sys.state)
    var table = ops.sys.col.table([ops.sys.clock(tl)])
    for i in range(len(ops.sys.pull)):  # small-loop(f's, and g's)
        ref pull = ops.sys.pull[i]
        pull.evaluate(ops.sys.col, table, ops.sys.B, ops.sys.state, ops.sys.B, False, v)
        ops.sys.col.cells[ArgsGained](
            nargs, 2 * ops.sys.B, StiffArgs(n=ops.sys.n, i0=pull.slots, i1=pull.out, i3=ops.sys.B, s0=pk_m(weight, ops.sys.sign)),
            StiffWords(a=dst, b=pull.values, d=pull.plan))


def _forward[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], ask: StiffAsk, mut taken: StiffTaken) raises:
    var most = stiff_most_step(ask)
    if ask.method == STIFF_BDF:
        var steps = BdfSteps(ops, most)
        stiff_integrate(ops, steps, ask, ask.times, taken, True)
    elif ask.method == STIFF_RADAU:
        var steps = RadauSteps(ops, most)
        stiff_integrate(ops, steps, ask, ask.times, taken, True)
    elif ask.method == STIFF_ARK:
        var steps = ArkSteps(ops, most)
        stiff_integrate(ops, steps, ask, ask.times, taken, True)
    else:
        var steps = EtdSteps(ops, most, ask.method == STIFF_ETDRK4)
        stiff_integrate(ops, steps, ask, ask.times, taken, True)


def stiff_gradient[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](ask: StiffAsk, var inner: List[O], var back: List[O]) raises -> List[ResultArray]:
    """The fields grad_y0 (y0's shape) and grad_args (args' numbers). `inner`, `back`: the iteration's buffers for the call's method and for
    BDF."""
    comptime where = "mojolearn.integrate.solve_ivp_vjp"
    var m = ask.n * ask.B
    var ops = stiff_ops[DEVICE, O](ask, ask.method, False, StiffPath(m, True), inner^)
    var taken = StiffTaken(m, True)
    _forward(ops, ask, taken)
    if taken.state != PK_ODE_OK:
        raise Error("ValueError: " + String(where) + ": the integration does not reach the end of t_span, so it has no gradient")
    var times = ask.times.copy() if ask.t_eval != 0 else taken.path.times.copy()
    if len(times) != ask.columns:
        raise Error("ValueError: " + String(where) + ": grad_y holds " + String(ask.columns) + " times; y has " + String(len(times)))
    var span = ask.span()
    var path = StiffPath(m, True)
    swap(path, taken.path)
    path.end = span
    var rev = stiff_ops[DEVICE, O](ask, STIFF_BDF, True, path^, back^)
    ref sys = rev.sys
    var nargs = ask.nargs
    var w = ask.cotangent
    if not ask.cotangent_there and DEVICE:
        w = sys.col.rent(m * ask.columns)
        sys.col.take(ask.cotangent, False, m * ask.columns, w)
    var gained = sys.col.rent(max(nargs, 1), True)
    var start = sys.col.rent(m, True)  # the loss' own gradient in y0
    var seed = sys.col.rent(m)
    var moved = sys.col.rent(m)
    var room = sys.col.rent(m)
    var held = sys.col.rent(m) if sys.algebraic > 0 else 0
    var ones = sys.col.rent(m)
    sys.col.cells[Filled](m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=ones))
    # the size of the loss' gradients: the largest of their root mean squares
    var size = Float32(0)
    for k in range(len(times)):  # driver-loop: over the times, a read each
        sys.col.cells[ColumnIn](m, 1, StiffArgs(n=ask.columns, i0=k), StiffWords(a=seed, b=w))
        size = max(size, sys.norm(seed, ones, Float32(1)))
    if size > Float32(0):
        var least = max(pk_m(ask.rtol, size), Float32(1e-30))
        sys.atol = sys.col.put(List[Float32](length=ask.n, fill=least))
        sys.atol_least = least
        var steps = BdfSteps(rev, span)
        sys.col.cells[Zero](m, 1, StiffArgs(), StiffWords(a=steps.y))
        for j in range(len(times)):  # driver-loop: over the times, from the last back
            var k = len(times) - 1 - j
            sys.col.cells[ColumnIn](m, 1, StiffArgs(n=ask.columns, i0=k), StiffWords(a=seed, b=w))
            var s = pk_s(span, times[k])
            if sys.algebraic > 0:
                adjoint_jump(rev, s, seed, moved, held, steps.scale, span, steps.tol)
                if nargs > 0:
                    _args_gained(rev, s, held, Float32(1), nargs, gained)
            if times[k] <= Float32(0):
                var own = sys.mass_of(moved, ask.B, room) if sys.algebraic > 0 else seed
                sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=start, b=start, c=own))
                continue
            if sys.algebraic == 0:
                sys.scale(seed, 0, steps.scale)
                mass_solve(rev, 0, True, seed, moved, steps.scale, steps.tol)
            sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=steps.y, b=steps.y, c=moved))
            var until = pk_s(span, times[k - 1]) if k > 0 else span
            if not (until > s):
                continue
            steps.again(rev, s, pk_s(until, s))
            while steps.now() < until:  # driver-loop: over the adjoint's steps
                var from_ = steps.now()
                if steps.step(rev, until) != PK_ODE_OK:
                    raise Error("ValueError: " + String(where) + ": the adjoint equation's steps became shorter than the spacing of "
                                + "float32 times: the gradient grows without bound over t_span")
                if nargs > 0:
                    _integral(rev, steps, from_, steps.now(), nargs, gained, room)
        var massed = sys.mass_of(steps.y, ask.B, room)
        sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=start, b=start, c=massed))

    var fields = List[ResultArray]()
    var lent = LentAnswers(ask.y0_there)
    var shape: List[Int] = [ask.n]
    if ask.is_batch:
        shape = [ask.B, ask.n]
    if ask.y0_there:
        var at = lent.make(String("grad_y0"), MEMBER_F32, shape, 4 * m, 0)
        sys.col.cells[Copied](m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=at, b=start))
        var args_at = lent.make(String("grad_args"), MEMBER_F32, List[Int](length=1, fill=nargs), 4 * nargs, 0) if nargs > 0 else 0
        if nargs > 0:
            sys.col.cells[Copied](nargs, 1, StiffArgs(s0=Float32(1)), StiffWords(a=args_at, b=gained))
        comptime if DEVICE:
            publish_words(sys.col.ctx[0], at, m, MEMBER_F32)
            if nargs > 0:
                publish_words(sys.col.ctx[0], args_at, nargs, MEMBER_F32)
        sys.col.wait()
    else:
        var field = f5_field("grad_y0", MEMBER_F32, shape, False)
        sys.col.home_into(start, m, f5_addr(field))
        fields.append(field^)
    if not ask.y0_there or nargs == 0:  # (no number to stay there)
        var numbers = f5_field("grad_args", MEMBER_F32, List[Int](length=1, fill=nargs), False)
        sys.col.home_into(gained, nargs, f5_addr(numbers))
        fields.append(numbers^)
    lent.give_into(fields)
    rev.sys.close()
    ops.sys.close()
    return fields^
