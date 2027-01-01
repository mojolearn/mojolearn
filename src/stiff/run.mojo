# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPREAD INTEGRATION ANSWERED (lane S11): the method chosen, its steps taken (stiff/drive.mojo) and solve_ivp's result made. The one body of
both columns; stiff/seam_stiff.mojo picks the column of the library.

THE ANSWER has solve_ivp's fields: t, y ((n, times), a batch (B, n, times)), nfev, njev, nlu, status, message, success. The states of a batch
take one sequence of steps, so their counts are equal. y stays on the device where y0 was lent there; else it comes home once, turned there.
With derivatives (integrate.forward_sensitivity) dy, (n, slopes, times) or a batch's (B, n, slopes, times), stands behind y.

State: none: what the run rents is given back before it returns, by a refusal too (the column's owner waits at its end)."""
from checks.numerics import _nd_nan
from core.device_lent import LentAnswers, publish_words
from core.fn_f5_shared import f5_addr, f5_field, f5_flags, f5_floats, f5_text_field, f5_words32
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_U8
from core.result_store import ResultArray
from pkpd.implicit_coefficients import PK_ODE_MAX_STEPS, PK_ODE_OK, PK_ODE_TOO_SMALL
from spectral.krylov import KrylovOps
from stiff.adjoint import stiff_gradient
from core.stiff_ask import (
    SOLVE_AUTO, SOLVE_GMRES, SOLVE_SPARSE, STIFF_ARK, STIFF_BDF, STIFF_ETDRK4, STIFF_PRE_NONE, STIFF_RADAU, StiffAsk,
)
from stiff.cells import Filled, RowsOut, SlopesOut
from stiff.column import StiffArgs, StiffWords
from stiff.drive import StiffTaken, device_inner, host_inner, stiff_exponential, stiff_integrate, stiff_most_step, stiff_ops
from stiff.path import STIFF_PART, StiffPath
from stiff.program import program_pointwise
from stiff.steps_ark import ArkSteps
from stiff.steps_bdf import BdfSteps
from stiff.steps_etd import EtdSteps, etd_points
from stiff.steps_radau import RadauSteps
from stiff.system import StiffOps


def _said(state: Int) -> String:
    if state == PK_ODE_OK:
        return "The solver successfully reached the end of the integration interval."
    if state == PK_ODE_TOO_SMALL:
        return "Required step size is less than spacing between numbers."
    if state == PK_ODE_MAX_STEPS:
        return "The end of the interval was not reached in the most steps one call takes."
    return "The solution is no longer finite."


def _answer[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], taken: StiffTaken, ask: StiffAsk,
                                                               keeps: Bool) raises -> List[ResultArray]:
    """The fields of the result."""
    var reached = len(taken.path.times) if keeps else taken.reached
    var columns = len(ask.times) if ask.is_batch and not keeps else reached
    var m = ops.sys.m
    var fields = List[ResultArray]()
    var t = f5_field("t", MEMBER_F64, List[Int](length=1, fill=columns), False)
    var t_at = f5_floats(f5_addr(t))
    for k in range(columns):  # PACK: the times
        t_at[unsafe_offset=k] = ask.time(taken.path.times[k]) if keeps else f5_floats(ask.t_eval)[unsafe_offset=k]
    fields.append(t^)
    var shape = List[Int]()
    var slope_shape = List[Int]()
    if ask.is_batch:
        shape.append(ask.points)
        slope_shape.append(ask.points)
    shape.append(ask.n)
    shape.append(columns)
    slope_shape.append(ask.n)
    slope_shape.append(ask.slopes)
    slope_shape.append(columns)
    var own = ask.points * ask.n * columns  # the words of y; the derivatives', dy's, are the rest
    var rest = m * columns - own
    var lent = LentAnswers(ask.y0_there)
    var stays = ask.y0_there and columns > 0
    var y = f5_field("y", MEMBER_F32, List[Int](length=1, fill=1) if stays else shape.copy(), False)
    var dy = f5_field("dy", MEMBER_F32, List[Int](length=1, fill=1) if stays or ask.slopes == 0 else slope_shape.copy(), False)
    if columns > 0:
        var at = f5_addr(y)
        var behind = f5_addr(dy)
        if stays:
            at = lent.make(String("y"), MEMBER_F32, shape, 4 * own, 1)
            if ask.slopes > 0:
                behind = lent.make(String("dy"), MEMBER_F32, slope_shape, 4 * rest, 1)
        elif DEVICE:
            at = ops.sys.col.rent(own)
            behind = ops.sys.col.rent(rest)
        if reached < columns:
            ops.sys.col.cells[Filled](own, 1, StiffArgs(s0=_nd_nan()), StiffWords(a=at))
            if rest > 0:
                ops.sys.col.cells[Filled](rest, 1, StiffArgs(s0=_nd_nan()), StiffWords(a=behind))
        var first = 0
        while first < reached:  # driver-loop: over the parts of the rows (one of those at t_eval)
            var rows = min(STIFF_PART, reached - first) if keeps else reached
            var source = taken.path.row(first) if keeps else taken.rows
            if ask.slopes > 0:
                ops.sys.col.cells[SlopesOut](rows * m, 1, StiffArgs(n=ask.n, i0=ask.slopes, i1=first, i2=columns, i3=ask.points),
                                             StiffWords(a=at, b=source, e=behind))
            else:
                ops.sys.col.cells[RowsOut](rows * m, 1, StiffArgs(i1=first, i2=columns, i3=m), StiffWords(a=at, b=source))
            first += rows
        comptime if DEVICE:
            if stays:
                publish_words(ops.sys.col.ctx[0], at, own, MEMBER_F32)
                if rest > 0:
                    publish_words(ops.sys.col.ctx[0], behind, rest, MEMBER_F32)
                ops.sys.col.wait()
            else:
                ops.sys.col.home_into(at, own, f5_addr(y))
                ops.sys.col.home_into(behind, rest, f5_addr(dy))
    if not stays:
        fields.append(y^)
        if ask.slopes > 0:
            fields.append(dy^)
    var states = ask.points if ask.is_batch else 1
    var one = List[Int]()
    if ask.is_batch:
        one.append(ask.points)
    var counts: List[Int] = [ops.sys.nfev, ops.sys.njev, ops.sys.nlu, 0 if taken.state == PK_ODE_OK else -1]
    var names: List[String] = ["nfev", "njev", "nlu", "status"]
    for k in range(4):  # small-loop(the counts and the status)
        var field = f5_field(names[k], MEMBER_I32, one, False)
        var to = f5_words32(f5_addr(field))
        for b in range(states):  # PACK: one a state
            to[unsafe_offset=b] = Int32(counts[k])
        fields.append(field^)
    fields.append(f5_text_field("message", List[String](length=states, fill=_said(taken.state)), 1 if ask.is_batch else 0))
    var success = f5_field("success", MEMBER_U8, one, False)
    var flags = f5_flags(f5_addr(success))
    for b in range(states):  # PACK: one a state
        flags[unsafe_offset=b] = UInt8(1 if taken.state == PK_ODE_OK else 0)
    fields.append(success^)
    lent.give_into(fields)
    return fields^


def _run[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](ask: StiffAsk, var inner: List[O]) raises -> List[ResultArray]:
    var ops = stiff_ops[DEVICE, O](ask, ask.method, False, StiffPath(ask.n * ask.B, False), inner^)
    var taken = StiffTaken(ask.n * ask.B, False)
    var keeps = ask.t_eval == 0
    var most = stiff_most_step(ask)
    if ask.method == STIFF_BDF:
        var steps = BdfSteps(ops, most)
        stiff_integrate(ops, steps, ask, ask.times, taken, keeps)
    elif ask.method == STIFF_RADAU:
        var steps = RadauSteps(ops, most)
        stiff_integrate(ops, steps, ask, ask.times, taken, keeps)
    elif ask.method == STIFF_ARK:
        var steps = ArkSteps(ops, most)
        stiff_integrate(ops, steps, ask, ask.times, taken, keeps)
    else:
        var steps = EtdSteps(ops, most, ask.method == STIFF_ETDRK4, etd_points(ask.contour))
        stiff_integrate(ops, steps, ask, ask.times, taken, keeps)
    var fields = _answer(ops, taken, ask, keeps)
    ops.sys.close()
    return fields^


def solver_of(ask: StiffAsk) -> Int:
    """The linear solver of a call that names none. A factorization needs every entry's place: of L and M, which a linear operator hides, and
    of the programs' Jacobian, which jac_sparsity gives or the program itself (`program_pointwise`). With them it is the one that always
    solves; without them GMRES asks for products alone."""
    if ask.linear.acting() or ask.mass.acting():
        return SOLVE_GMRES
    var exponential = stiff_exponential(ask.method)
    if ask.structure.given() or exponential:
        return SOLVE_SPARSE
    if len(ask.fun) > 0 and not program_pointwise(ask.fun, ask.n):
        return SOLVE_GMRES
    if len(ask.beside) > 0 and ask.method != STIFF_ARK and not program_pointwise(ask.beside, ask.n):
        return SOLVE_GMRES
    return SOLVE_SPARSE


def stiff_solve[DEVICE: Bool](mut ask: StiffAsk) raises:
    """The integration, or the gradient, that `ask` holds, on the column DEVICE names; its linear solver is settled first."""
    if ask.solver == SOLVE_AUTO:
        ask.solver = SOLVE_GMRES if ask.pre != STIFF_PRE_NONE else solver_of(ask)  # (a preconditioner is an iteration's)
    comptime if DEVICE:
        if ask.cotangent != 0:
            ask.fields = stiff_gradient[True](ask, device_inner(ask, ask.method), device_inner(ask, STIFF_BDF))
        else:
            ask.fields = _run[True](ask, device_inner(ask, ask.method))
    else:
        if ask.cotangent != 0:
            ask.fields = stiff_gradient[False](ask, host_inner(ask, ask.method), host_inner(ask, STIFF_BDF))
        else:
            ask.fields = _run[False](ask, host_inner(ask, ask.method))
