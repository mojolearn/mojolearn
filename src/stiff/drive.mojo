# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF A SPREAD INTEGRATION FROM ONE END OF ITS SPAN TO THE OTHER (lane S11): the system and the iteration's buffers of a method, and
the loop that takes a method's steps and keeps the states at the asked times, or at every step. Used by a forward run (stiff/run.mojo) and
by a gradient's (stiff/adjoint.mojo). One body of both columns. W: the integration's word. State: none."""
from core.neural_context import process_ctx
from core.structured_context import STRUCTURED_CTX_SLOT
from core.width_words import ule, ult
from operators.words import operator_identity
from pkpd.implicit_coefficients import PK_ODE_MAX_STEPS, PK_ODE_OK
from pkpd.width_steps import oint
from spectral.host.krylov_host import KrylovHostOps
from spectral.krylov import KrylovOps
from spectral.krylov_device import KrylovDeviceOps
from core.stiff_ask import SOLVE_SPARSE, STIFF_ARK, STIFF_ETDRK4, STIFF_EULER, STIFF_RADAU, StiffAsk, stiff_word
from stiff.cells import CopiedOf, StartSlopes
from stiff.column import StiffArgsOf, StiffWords, word_bytes
from stiff.path import StiffPathOf
from stiff.steps import StiffSteps
from stiff.steps_etd import etd_points, etd_slots
from stiff.system import StiffOps, StiffSystem, stiff_krylov_basis, stiff_krylov_matrices, stiff_krylov_sizes


struct StiffTakenOf[W: DType](Movable):
    """What an integration gave: the rows at the asked times at `rows`, `reached` of them, or every step in `path`."""

    var path: StiffPathOf[Self.W]
    var rows: Int
    var reached: Int
    var state: Int  # PK_ODE_*

    def __init__(out self, m: Int, slopes: Bool):
        self.path = StiffPathOf[Self.W](m, slopes)
        self.rows = 0
        self.reached = 0
        self.state = PK_ODE_OK


#: of a float32 run
comptime StiffTaken = StiffTakenOf[DType.float32]


def stiff_exponential(method: Int) -> Bool:
    return method == STIFF_EULER or method == STIFF_ETDRK4


def stiff_complex(method: Int) -> Bool:
    """Whether the method solves a complex system."""
    return method == STIFF_RADAU or stiff_exponential(method)


def host_inner(ask: StiffAsk, method: Int) raises -> List[KrylovHostOps]:
    """The buffers of the iteration that solves the method's systems: none for a factorization."""
    var made = List[KrylovHostOps]()
    if ask.solver != SOLVE_SPARSE:
        var wide = ask.n * ask.B * (2 if stiff_complex(method) else 1)
        var words = operator_identity(wide)
        made.append(KrylovHostOps(stiff_krylov_matrices(wide, words), stiff_krylov_sizes(ask.solver, wide, ask.pre)))
        _ = len(words)  # read through its address above
    return made^


def device_inner(ask: StiffAsk, method: Int) raises -> List[KrylovDeviceOps]:
    """`host_inner` on the device."""
    var made = List[KrylovDeviceOps]()
    if ask.solver != SOLVE_SPARSE:
        var wide = ask.n * ask.B * (2 if stiff_complex(method) else 1)
        var words = operator_identity(wide)
        var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
        made.append(KrylovDeviceOps(ctx, stiff_krylov_matrices(wide, words), stiff_krylov_sizes(ask.solver, wide, ask.pre),
                                    stiff_krylov_basis(ask.solver, wide)))
        ctx.synchronize()
        _ = len(words)  # read through its address above
    return made^


def stiff_ops[DEVICE: Bool, O: KrylovOps & Movable & Deinitable, W: DType = DType.float32](
    ask: StiffAsk, method: Int, turned: Bool, var path: StiffPathOf[W], var inner: List[O]) raises -> StiffOps[DEVICE, O, W]:
    """The system of a method. `turned`: the transposed one, along `path`."""
    var slots = 1
    if method == STIFF_RADAU:
        slots = 2
    elif stiff_exponential(method):
        slots = etd_slots(method == STIFF_ETDRK4, etd_points(ask.contour))
    var sys = StiffSystem[DEVICE, W](ask, slots, stiff_complex(method), 3 if method == STIFF_RADAU else 1, turned, path^,
                                     method == STIFF_ARK or stiff_exponential(method))
    return StiffOps[DEVICE, O, W](sys^, inner^)


def stiff_most_step[W: DType = DType.float32](ask: StiffAsk) -> Scalar[W]:
    return stiff_word[W](ask.max_step) if ask.max_step > 0.0 else ask.span[W]()


def stiff_integrate[S: StiffSteps, DEVICE: Bool, O: KrylovOps & Movable & Deinitable](
    mut ops: StiffOps[DEVICE, O, S.E], mut steps: S, ask: StiffAsk, times: List[Scalar[S.E]], mut taken: StiffTakenOf[S.E], keeps: Bool) raises:
    """Every step to the end of the span. `keeps`: each step's state (and slope, as `taken` was made) is kept; else the states at `times`. The
    caller names S, whose word is the other arguments'."""
    comptime W = S.E
    var m = ops.sys.m
    var none = oint[W](0)
    var copy = StiffArgsOf[W](s0=oint[W](1))
    var span = ask.span[W]()
    if ask.slopes > 0:  # (y0 is the states'; the derivatives begin at the identity or at 0)
        var own = ask.points * ask.n
        ops.sys.col.take[W](ask.y0, ask.y0_there, own, steps.state())
        ops.sys.col.word_cells[StartSlopes[W]](m - own, 1, StiffArgsOf[W](n=ask.n, i0=ask.points, i1=1 if ask.of_y0 else 0),
                                               StiffWords(a=steps.state() + word_bytes[W]() * own))
    else:
        ops.sys.col.take[W](ask.y0, ask.y0_there, m, steps.state())
    steps.begin(ops, stiff_word[W](ask.first_step), span)
    if keeps:
        var slope = steps.slope_now(ops) if taken.path.slopes else 0
        taken.path.take(ops.sys.col, none, steps.state(), slope)
    else:
        taken.rows = ops.sys.col.room[W](len(times) * m)
        while taken.reached < len(times) and ule(times[taken.reached], none):  # driver-loop: over the times at the start
            ops.sys.col.word_cells[CopiedOf[W]](m, 1, copy, StiffWords(a=taken.rows + word_bytes[W]() * taken.reached * m, b=steps.state()))
            taken.reached += 1
    var count = 0
    while ult(steps.now(), span):  # driver-loop: over the steps
        if count >= ask.most_steps:
            taken.state = PK_ODE_MAX_STEPS
            return
        taken.state = steps.step(ops, span)
        if taken.state != PK_ODE_OK:
            return
        count += 1
        if keeps:
            var slope = steps.slope_now(ops) if taken.path.slopes else 0
            taken.path.take(ops.sys.col, steps.now(), steps.state(), slope)
            if count == 1 and taken.path.slopes and ops.sys.mask != 0:
                taken.path.mend_start(ops.sys.col, ops.sys.mask, ops.sys.n)
            continue
        while taken.reached < len(times) and ule(times[taken.reached], steps.now()):  # driver-loop: over the times of the step
            var at = times[taken.reached]
            var row = taken.rows + word_bytes[W]() * taken.reached * m
            if at == steps.now():
                ops.sys.col.word_cells[CopiedOf[W]](m, 1, copy, StiffWords(a=row, b=steps.state()))
            else:
                steps.at(ops, at, row)
            taken.reached += 1
