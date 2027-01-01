# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPREAD INTEGRATION ANSWERED (lane S11): the method chosen, its steps taken (stiff/drive.mojo) and solve_ivp's result made. The one body of
both columns; stiff/seam_stiff.mojo picks the column of the library.

THE ANSWER has solve_ivp's fields: t, y ((n, times), a batch (B, n, times)), nfev, njev, nlu, status, message, success. The states of a batch
take one sequence of steps, so their counts are equal. y stays on the device where y0 was lent there; else it comes home once, turned there.

State: none: what the run rents is given back before it returns, by a refusal too (the column's owner waits at its end)."""
from checks.numerics import _nd_nan
from core.device_lent import LentAnswers, publish_words
from core.fn_f5_shared import f5_addr, f5_field, f5_flags, f5_floats, f5_mint, f5_text_field, f5_words32
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_U8
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from core.result_store import ResultArray
from pkpd.implicit_coefficients import PK_ODE_MAX_STEPS, PK_ODE_OK, PK_ODE_TOO_SMALL
from spectral.krylov import KrylovOps
from stiff.adjoint import gradient_method, stiff_gradient
from stiff.ask import STIFF_ARK, STIFF_BDF, STIFF_ETDRK4, STIFF_RADAU, StiffAsk
from stiff.cells import Filled, RowsOut
from stiff.column import StiffArgs, StiffWords
from stiff.drive import StiffTaken, device_inner, host_inner, stiff_integrate, stiff_most_step, stiff_ops
from stiff.path import STIFF_PART, StiffPath
from stiff.steps_ark import ArkSteps
from stiff.steps_bdf import BdfSteps
from stiff.steps_etd import EtdSteps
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


def _answer[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut ops: StiffOps[DEVICE, O], taken: StiffTaken, ask: StiffAsk, keeps: Bool) raises:
    """The fields, minted into ask.result."""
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
    if ask.is_batch:
        shape.append(ask.B)
    shape.append(ask.n)
    shape.append(columns)
    var lent = LentAnswers(ask.y0_there)
    var stays = ask.y0_there and columns > 0
    var y = f5_field("y", MEMBER_F32, List[Int](length=1, fill=1) if stays else shape.copy(), False)
    if columns > 0:
        var at = f5_addr(y)
        if stays:
            at = lent.make(String("y"), MEMBER_F32, shape, 4 * m * columns, 1)
        elif DEVICE:
            at = ops.sys.col.rent(m * columns)
        if reached < columns:
            ops.sys.col.cells[Filled](m * columns, 1, StiffArgs(s0=_nd_nan()), StiffWords(a=at))
        var first = 0
        while first < reached:  # driver-loop: over the parts of the rows (one of those at t_eval)
            var rows = min(STIFF_PART, reached - first) if keeps else reached
            ops.sys.col.cells[RowsOut](rows * m, 1, StiffArgs(i1=first, i2=columns, i3=m),
                                       StiffWords(a=at, b=taken.path.row(first) if keeps else taken.rows))
            first += rows
        comptime if DEVICE:
            if stays:
                publish_words(ops.sys.col.ctx[0], at, m * columns, MEMBER_F32)
                ops.sys.col.wait()
            else:
                ops.sys.col.home_into(at, m * columns, f5_addr(y))
    if not stays:
        fields.append(y^)
    var one = List[Int]()
    if ask.is_batch:
        one.append(ask.B)
    var counts: List[Int] = [ops.sys.nfev, ops.sys.njev, ops.sys.nlu, 0 if taken.state == PK_ODE_OK else -1]
    var names: List[String] = ["nfev", "njev", "nlu", "status"]
    for k in range(4):  # small-loop(the counts and the status)
        var field = f5_field(names[k], MEMBER_I32, one, False)
        var to = f5_words32(f5_addr(field))
        for b in range(ask.B):  # PACK: one a state
            to[unsafe_offset=b] = Int32(counts[k])
        fields.append(field^)
    fields.append(f5_text_field("message", List[String](length=ask.B, fill=_said(taken.state)), 1 if ask.is_batch else 0))
    var success = f5_field("success", MEMBER_U8, one, False)
    var flags = f5_flags(f5_addr(success))
    for b in range(ask.B):  # PACK: one a state
        flags[unsafe_offset=b] = UInt8(1 if taken.state == PK_ODE_OK else 0)
    fields.append(success^)
    lent.give_into(fields)
    if len(ask.notices) > 0:
        result_notices_append(fields, ask.notices, List[Int](length=len(ask.notices), fill=MEMBER_NOTICE_CATEGORY_USER))
    f5_mint(fields^, ask.result)


def _run[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](ask: StiffAsk, var inner: List[O]) raises:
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
        var steps = EtdSteps(ops, most, ask.method == STIFF_ETDRK4)
        stiff_integrate(ops, steps, ask, ask.times, taken, keeps)
    _answer(ops, taken, ask, keeps)
    ops.sys.close()


def stiff_solve[DEVICE: Bool](ask: StiffAsk) raises:
    """The integration, or the gradient, that `ask` holds, on the column DEVICE names."""
    var forward = gradient_method(ask.method) if ask.cotangent != 0 else ask.method
    comptime if DEVICE:
        if ask.cotangent != 0:
            stiff_gradient[True](ask, device_inner(ask, forward), device_inner(ask, STIFF_BDF))
        else:
            _run[True](ask, device_inner(ask, forward))
    else:
        if ask.cotangent != 0:
            stiff_gradient[False](ask, host_inner(ask, forward), host_inner(ask, STIFF_BDF))
        else:
            _run[False](ask, host_inner(ask, forward))
