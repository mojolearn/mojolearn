# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH OF THE COMPILED FORMS A CALL RUNS, on this library's column: the equations' form (implicit, or with a mass matrix), the
method (BDF, Radau) and the word (float32, or float64 as its 64 bits) are compile-time words of every kernel and body, chosen here once a call.

`dae_table_v1` is the operation table that optimize/stepper_answer.mojo asks in the place of optimize's own: its one operation is the
integration, OPT_OP_IVP, over dae/stepper.mojo. The call's ints are solve_ivp's (optimize/words.mojo IV_*), and two that solve_ivp
gives another use to: DAE_KEEPS and DAE_WORK. No state."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_entry
from dae.call import DaePull, DaeStart
from dae.run_device import (
    dae_pull_asked_device, dae_pull_device, dae_solve_device, dae_start_asked_device, dae_start_device, dae_turn_asked_device,
    dae_turn_device,
)
from dae.run_host import (
    dae_pull_asked_host, dae_pull_host, dae_solve_host, dae_start_asked_host, dae_start_host, dae_turn_asked_host, dae_turn_host,
)
from dae.system import DAE_NO_MASS
from optimize.asked_stepper import AskedSteps, StepReplay
from optimize.words import IV_ASKS, IV_HYBRID, IV_JAC_FORM, IV_JAC_NARGS, IV_METHOD, IV_STOP_ROW, IV_WIDE, OPT_OP_IVP
from pkpd.codes import PK_METHOD_BDF, PK_METHOD_RADAU

comptime DAE_KEEPS = IV_STOP_ROW   # 1: a row of the record is what the step was, for the backward pass (LSODA's word)
comptime DAE_WORK = IV_JAC_NARGS   # one state's operations, for the host's task count (the Jacobian program's word)


@always_inline
def _implicit(p: List[Int]) -> Bool:
    return p[IV_JAC_FORM] == DAE_NO_MASS


def _solve[IMPLICIT: Bool, M: Int, KEPT: Bool, ASKED: Bool = False, RESETS: Bool = False, W: DType = DType.float32](
    a: List[Int], p: List[Int]) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        dae_solve_host[IMPLICIT, M, KEPT, ASKED, RESETS, W](a, p, p[DAE_WORK])
    else:
        dae_solve_device[IMPLICIT, M, KEPT, ASKED, RESETS, W](a, p)


def _solve_by[IMPLICIT: Bool, M: Int](a: List[Int], p: List[Int]) raises:
    if p[IV_WIDE] != 0:  # lane S10c: in float64, which has no program that calls the library
        if p[DAE_KEEPS] != 0:  # (lane w1467: of a gradient)
            _solve[IMPLICIT, M, True, False, False, DType.uint64](a, p)
        elif p[IV_HYBRID] != 0:
            _solve[IMPLICIT, M, False, False, True, DType.uint64](a, p)
        else:
            _solve[IMPLICIT, M, False, False, False, DType.uint64](a, p)
    elif p[IV_ASKS] != 0:  # the programs call the library: a round (optimize/asked_ivp.mojo)
        if p[DAE_KEEPS] != 0:  # (lane w1265: of a gradient)
            _solve[IMPLICIT, M, True, True](a, p)
        else:
            _solve[IMPLICIT, M, False, True](a, p)
    elif p[DAE_KEEPS] != 0:
        _solve[IMPLICIT, M, True](a, p)
    elif p[IV_HYBRID] != 0:  # lane S5a: events, or given times, reset the state
        _solve[IMPLICIT, M, False, False, True](a, p)
    else:
        _solve[IMPLICIT, M, False](a, p)


def _operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op != OPT_OP_IVP or len(a) != 6:
        raise Error("RuntimeError: mojolearn dae table: unknown operation " + String(op))
    if _implicit(p):
        if p[IV_METHOD] == PK_METHOD_BDF:
            _solve_by[True, PK_METHOD_BDF](a, p)
        else:
            _solve_by[True, PK_METHOD_RADAU](a, p)
    elif p[IV_METHOD] == PK_METHOD_BDF:
        _solve_by[False, PK_METHOD_BDF](a, p)
    else:
        _solve_by[False, PK_METHOD_RADAU](a, p)
    return 0


def dae_table_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                 sink: NativeDescriptorError) abi("C") -> Int:
    return native_descriptor_entry(_operation, "dae", 0, op, aa, na, pp, np, ff, nf, result, context, sink)


def _starts_asked[IMPLICIT: Bool](p: List[Int], c: List[Float32], call: DaeStart, B: Int, work: Int, asked: AskedSteps,
                                  replay: StepReplay) raises -> List[Int32]:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return dae_start_asked_host[IMPLICIT](p, c, call, B, work, asked, replay)
    else:
        return dae_start_asked_device[IMPLICIT](p, c, call, B, asked, replay)


def _asked_starts(p: List[Int], c: List[Float32], call: DaeStart, B: Int, work: Int, asked: AskedSteps) raises -> List[Int32]:
    """`dae_starts` of a call whose programs call the library: they are opened for the starts, and closed on every way out."""
    var replay = StepReplay(asked)
    var status = List[Int32]()
    try:
        if _implicit(p):
            status = _starts_asked[True](p, c, call, B, work, asked, replay)
        else:
            status = _starts_asked[False](p, c, call, B, work, asked, replay)
        replay.end()
    except problem:
        replay.close()
        raise problem^
    return status^


def dae_starts[W: DType, //](p: List[Int], c: List[Scalar[W]], call: DaeStart, B: Int, work: Int, asked: AskedSteps) raises -> List[Int32]:
    """Every state's consistent pair (dae/start_body.mojo); the states' DAE_START_* words."""
    comptime if W == DType.float32:  # (a program that calls the library is run in float32)
        if asked.on:
            return _asked_starts(p, rebind[List[Float32]](c), call, B, work, asked)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return dae_start_host[True, W](p, c, call, B, work) if _implicit(p) else dae_start_host[False, W](p, c, call, B, work)
    else:
        return dae_start_device[True, W](p, c, call, B) if _implicit(p) else dae_start_device[False, W](p, c, call, B)


def _turns_asked[IMPLICIT: Bool](p: List[Int], c: List[Float32], call: DaeStart, B: Int, work: Int, asked: AskedSteps,
                                 replay: StepReplay) raises -> List[Int32]:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return dae_turn_asked_host[IMPLICIT](p, c, call, B, work, asked, replay)
    else:
        return dae_turn_asked_device[IMPLICIT](p, c, call, B, asked, replay)


def _asked_turns(p: List[Int], c: List[Float32], call: DaeStart, B: Int, work: Int, asked: AskedSteps) raises -> List[Int32]:
    """`dae_turns` of a call whose programs call the library (lane w1265), as `_asked_starts`."""
    var replay = StepReplay(asked)
    var status = List[Int32]()
    try:
        if _implicit(p):
            status = _turns_asked[True](p, c, call, B, work, asked, replay)
        else:
            status = _turns_asked[False](p, c, call, B, work, asked, replay)
        replay.end()
    except problem:
        replay.close()
        raise problem^
    return status^


def dae_turns[W: DType, //](p: List[Int], c: List[Scalar[W]], call: DaeStart, B: Int, work: Int, asked: AskedSteps) raises -> List[Int32]:
    """The gradient of a number in every state's consistent pair."""
    comptime if W == DType.float32:  # (a program that calls the library is run in float32)
        if asked.on:
            return _asked_turns(p, rebind[List[Float32]](c), call, B, work, asked)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return dae_turn_host[True, W](p, c, call, B, work) if _implicit(p) else dae_turn_host[False, W](p, c, call, B, work)
    else:
        return dae_turn_device[True, W](p, c, call, B) if _implicit(p) else dae_turn_device[False, W](p, c, call, B)


def _pulls_by[IMPLICIT: Bool, M: Int, W: DType](p: List[Int], c: List[Scalar[W]], call: DaePull, B: Int, work: Int) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        dae_pull_host[IMPLICIT, M, W](p, c, call, work)
    else:
        dae_pull_device[IMPLICIT, M, W](p, c, call, B)


def _pulls_asked[IMPLICIT: Bool, M: Int](p: List[Int], c: List[Float32], call: DaePull, B: Int, work: Int, asked: AskedSteps,
                                         replay: StepReplay) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        dae_pull_asked_host[IMPLICIT, M](p, c, call, work, asked, replay)
    else:
        dae_pull_asked_device[IMPLICIT, M](p, c, call, B, asked, replay)


def _asked_pulls(p: List[Int], c: List[Float32], call: DaePull, B: Int, work: Int, asked: AskedSteps) raises:
    """`dae_pulls` of a call whose programs call the library (lane w1265): they are opened for the range, and closed on every way out."""
    var replay = StepReplay(asked)
    try:
        if _implicit(p):
            if p[IV_METHOD] == PK_METHOD_BDF:
                _pulls_asked[True, PK_METHOD_BDF](p, c, call, B, work, asked, replay)
            else:
                _pulls_asked[True, PK_METHOD_RADAU](p, c, call, B, work, asked, replay)
        elif p[IV_METHOD] == PK_METHOD_BDF:
            _pulls_asked[False, PK_METHOD_BDF](p, c, call, B, work, asked, replay)
        else:
            _pulls_asked[False, PK_METHOD_RADAU](p, c, call, B, work, asked, replay)
        replay.end()
    except problem:
        replay.close()
        raise problem^


def dae_pulls[W: DType, //](p: List[Int], c: List[Scalar[W]], call: DaePull, B: Int, work: Int, asked: AskedSteps) raises:
    """The backward pass of a range of states (dae/pull_body.mojo)."""
    comptime if W == DType.float32:  # (as `dae_turns`)
        if asked.on:
            _asked_pulls(p, rebind[List[Float32]](c), call, B, work, asked)
            return
    if _implicit(p):
        if p[IV_METHOD] == PK_METHOD_BDF:
            _pulls_by[True, PK_METHOD_BDF, W](p, c, call, B, work)
        else:
            _pulls_by[True, PK_METHOD_RADAU, W](p, c, call, B, work)
    elif p[IV_METHOD] == PK_METHOD_BDF:
        _pulls_by[False, PK_METHOD_BDF, W](p, c, call, B, work)
    else:
        _pulls_by[False, PK_METHOD_RADAU, W](p, c, call, B, work)
