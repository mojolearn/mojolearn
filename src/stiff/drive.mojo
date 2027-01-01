# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF A SPREAD INTEGRATION FROM ONE END OF ITS SPAN TO THE OTHER (lane S11): the system and the iteration's buffers of a method, and
the loop that takes a method's steps and keeps the states at the asked times, or at every step. Used by a forward run (stiff/run.mojo) and
by a gradient's (stiff/adjoint.mojo). One body of both columns. State: none."""
from core.neural_context import process_ctx
from core.structured_context import STRUCTURED_CTX_SLOT
from operators.words import operator_identity
from pkpd.implicit_coefficients import PK_ODE_MAX_STEPS, PK_ODE_OK
from spectral.host.krylov_host import KrylovHostOps
from spectral.krylov import KrylovOps
from spectral.krylov_device import KrylovDeviceOps
from core.stiff_ask import SOLVE_SPARSE, STIFF_ARK, STIFF_ETDRK4, STIFF_EULER, STIFF_RADAU, StiffAsk
from stiff.cells import Copied, StartSlopes
from stiff.column import StiffArgs, StiffWords
from stiff.path import StiffPath
from stiff.steps import StiffSteps
from stiff.steps_etd import etd_points, etd_slots
from stiff.system import StiffOps, StiffSystem, stiff_krylov_basis, stiff_krylov_matrices, stiff_krylov_sizes


struct StiffTaken(Movable):
    """What an integration gave: the rows at the asked times at `rows`, `reached` of them, or every step in `path`."""

    var path: StiffPath
    var rows: Int
    var reached: Int
    var state: Int  # PK_ODE_*

    def __init__(out self, m: Int, slopes: Bool):
        self.path = StiffPath(m, slopes)
        self.rows = 0
        self.reached = 0
        self.state = PK_ODE_OK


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


def stiff_ops[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](ask: StiffAsk, method: Int, turned: Bool, var path: StiffPath,
                                                                 var inner: List[O]) raises -> StiffOps[DEVICE, O]:
    """The system of a method. `turned`: the transposed one, along `path`."""
    var slots = 1
    if method == STIFF_RADAU:
        slots = 2
    elif stiff_exponential(method):
        slots = etd_slots(method == STIFF_ETDRK4, etd_points(ask.contour))
    var sys = StiffSystem[DEVICE](ask, slots, stiff_complex(method), 3 if method == STIFF_RADAU else 1, turned, path^,
                                  method == STIFF_ARK or stiff_exponential(method))
    return StiffOps[DEVICE, O](sys^, inner^)


def stiff_most_step(ask: StiffAsk) -> Float32:
    return ask.max_step if ask.max_step > Float32(0) else ask.span()


def stiff_integrate[S: StiffSteps, DEVICE: Bool, O: KrylovOps & Movable & Deinitable](
    mut ops: StiffOps[DEVICE, O], mut steps: S, ask: StiffAsk, times: List[Float32], mut taken: StiffTaken, keeps: Bool) raises:
    """Every step to the end of the span. `keeps`: each step's state (and slope, as `taken` was made) is kept; else the states at `times`."""
    var m = ops.sys.m
    var span = ask.span()
    if ask.slopes > 0:  # (y0 is the states'; the derivatives begin at the identity or at 0)
        var own = ask.points * ask.n
        ops.sys.col.take(ask.y0, ask.y0_there, own, steps.state())
        ops.sys.col.cells[StartSlopes](m - own, 1, StiffArgs(n=ask.n, i0=ask.points, i1=1 if ask.of_y0 else 0),
                                       StiffWords(a=steps.state() + 4 * own))
    else:
        ops.sys.col.take(ask.y0, ask.y0_there, m, steps.state())
    steps.begin(ops, ask.first_step, span)
    if keeps:
        var slope = steps.slope_now(ops) if taken.path.slopes else 0
        taken.path.take(ops.sys.col, Float32(0), steps.state(), slope)
    else:
        taken.rows = ops.sys.col.rent(len(times) * m)
        while taken.reached < len(times) and times[taken.reached] <= Float32(0):  # driver-loop: over the times at the start
            ops.sys.col.cells[Copied](m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=taken.rows + 4 * taken.reached * m, b=steps.state()))
            taken.reached += 1
    var count = 0
    while steps.now() < span:  # driver-loop: over the steps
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
        while taken.reached < len(times) and times[taken.reached] <= steps.now():  # driver-loop: over the times of the step
            var at = times[taken.reached]
            var row = taken.rows + 4 * taken.reached * m
            if at == steps.now():
                ops.sys.col.cells[Copied](m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=row, b=steps.state()))
            else:
                steps.at(ops, at, row)
            taken.reached += 1
