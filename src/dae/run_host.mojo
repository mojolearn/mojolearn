# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The differential-algebraic solver on the host column: the states split over the host's workers, each run by the device's own
bodies. The integration is optimize/host/host_ivp.mojo's loop over dae/stepper.mojo; the starts and the backward pass are here.
Which worker runs a state changes no word."""
from std.math import ceildiv
from core.host_parallel import host_parallelize
from dae.call import DaePull, DaeStart
from dae.pull_body import (
    DAE_BACK_INTS, dae_pull_begin, dae_pull_end, dae_pull_end_asked, dae_pull_ints, dae_pull_rows, dae_pull_rows_asked, dae_pull_words,
)
from dae.start_body import (
    DAE_ASKED_INTS, dae_start_asked_unit, dae_start_unit, dae_start_words, dae_turn_asked_unit, dae_turn_unit, dae_turn_words,
)
from dae.stepper import DaeStepper, dae_kept_words
from optimize.asked_stepper import AskedSteps, StepReplay, StepTapes
from optimize.host.host_words import _f, _tasks, _words32
from optimize.host.host_ivp import _at, ivp_run_host
from optimize.linalg_body import PI
from optimize.words import IV_ASKS, IV_ASK_POINT, IV_ASK_ROOM, IV_ASK_ROWS, IV_COUNT, IV_N, IV_NARGS, IV_NT, IV_STEPS


@always_inline
def _i(address: Int) -> PI:
    return PI(unsafe_from_address=address)


def dae_solve_host[IMPLICIT: Bool, M: Int, KEPT: Bool, ASKED: Bool = False, RESETS: Bool = False, W: DType = DType.float32](
    a: List[Int], p: List[Int], work: Int) raises:
    ivp_run_host[M, DaeStepper[IMPLICIT, M, KEPT, ASKED, W], RESETS](a, p, work)


def dae_start_host[IMPLICIT: Bool, W: DType](p: List[Int], c: List[Scalar[W]], call: DaeStart, B: Int, work: Int) raises -> List[Int32]:
    """Every state's consistent pair; the states' DAE_START_* words."""
    var n = p[IV_N]
    var plan = _words32(p)
    var spec = Int(plan.unsafe_ptr())
    var prm = Int(c.unsafe_ptr())
    var words = dae_start_words(_i(spec))
    var status = List[Int32](length=B, fill=Int32(0))
    var status_at = Int(status.unsafe_ptr())
    var y0 = call.y0
    var guessed = call.yp0 != 0
    var yp0 = call.yp0 if guessed else call.y0
    var spare = List[Scalar[W]](unsafe_uninit_length=2 * B * n if call.pair == 0 else 1)  # (written, never read)
    var pair = call.pair if call.pair != 0 else Int(spare.unsafe_ptr())
    var first = call.first
    var slope = call.slope
    var tasks = _tasks(B, work)
    var chunk = ceildiv(B, tasks)

    def task(u: Int) {imm spec, imm prm, imm words, imm status_at, imm y0, imm yp0, imm guessed, imm pair, imm first, imm slope, imm n,
                      imm B, imm chunk}:
        var ws = List[Scalar[W]](unsafe_uninit_length=words)
        var piv = List[Int32](length=n, fill=Int32(0))
        for t in range(u * chunk, min(B, (u + 1) * chunk)):  # native data loop (one host task's states)
            _i(status_at)[unsafe_offset=t] = Int32(dae_start_unit[IMPLICIT, False, W](
                _at[W](prm), _i(spec), _at[W](Int(ws.unsafe_ptr())), _i(Int(piv.unsafe_ptr())), _at[W](y0).unsafe_offset(t * n),
                _at[W](yp0).unsafe_offset(t * n), guessed, _at[W](pair).unsafe_offset(2 * t * n), _at[W](first).unsafe_offset(t * n),
                _at[W](slope).unsafe_offset(t * n)))
        _ = ws^
        _ = piv^

    host_parallelize(task, tasks)
    _ = plan^
    _ = len(c)
    _ = len(spare)
    return status^


def _say_rows(mut q: List[Int], mut plan: List[Int32], rows: Int):
    """The call's ints as a round's units read them: `plan` made again where the tapes' `rows` are no more the ones it says (the
    first round, and one whose tapes grew). One compare a round, where a list was made."""
    if q[IV_ASK_ROWS] == rows:
        return
    q[IV_ASK_ROWS] = rows
    plan = _words32(q)


def dae_start_asked_host[IMPLICIT: Bool](p: List[Int], c: List[Float32], call: DaeStart, B: Int, work: Int, asked: AskedSteps,
                                         replay: StepReplay) raises -> List[Int32]:
    """`dae_start_host` for programs that call the library, in rounds: every state's run, split over the workers, then a replay for
    each state that asked (optimize/asked_stepper.mojo). The states' workspaces stand from round to round."""
    var n = p[IV_N]
    var q = p.copy()
    var tapes = StepTapes(c, B, q[IV_ASK_POINT], q[IV_ASK_ROOM])
    q[IV_COUNT] = B
    q[IV_ASKS] = tapes.first
    var sized = _words32(q)
    var words = dae_start_words(_i(Int(sized.unsafe_ptr())))
    var ws = List[Float32](unsafe_uninit_length=B * words)
    var piv = List[Int32](length=B * n, fill=Int32(0))
    var told = List[Int32](length=B * DAE_ASKED_INTS, fill=Int32(0))
    var ws_at = Int(ws.unsafe_ptr())
    var piv_at = Int(piv.unsafe_ptr())
    var told_at = Int(told.unsafe_ptr())
    var y0 = call.y0
    var guessed = call.yp0 != 0
    var yp0 = call.yp0 if guessed else call.y0
    var spare = List[Float32](unsafe_uninit_length=2 * B * n if call.pair == 0 else 1)  # (written, never read)
    var pair = call.pair if call.pair != 0 else Int(spare.unsafe_ptr())
    var first = call.first
    var slope = call.slope
    var tasks = _tasks(B, work)
    var chunk = ceildiv(B, tasks)
    var start = True
    while True:  # driver-loop: over the rounds (one an evaluation of the state that asks most)
        tapes.round(asked.where)
        _say_rows(q, sized, tapes.rows)
        var spec = Int(sized.unsafe_ptr())
        var prm = tapes.block.base()

        def task(u: Int) {imm spec, imm prm, imm words, imm ws_at, imm piv_at, imm told_at, imm y0, imm yp0, imm guessed, imm pair,
                          imm first, imm slope, imm start, imm n, imm B, imm chunk}:
            for t in range(u * chunk, min(B, (u + 1) * chunk)):  # native data loop (one host task's states)
                dae_start_asked_unit[IMPLICIT](
                    _f(prm), _i(spec), _f(ws_at).unsafe_offset(t * words), _i(piv_at).unsafe_offset(t * n), _f(y0).unsafe_offset(t * n),
                    _f(yp0).unsafe_offset(t * n), guessed, _f(pair).unsafe_offset(2 * t * n), _f(first).unsafe_offset(t * n),
                    _f(slope).unsafe_offset(t * n), _i(told_at).unsafe_offset(t * DAE_ASKED_INTS), t, start)

        host_parallelize(task, tasks)
        _ = len(sized)  # (read through its address)
        start = False
        if not tapes.answered(told_at, DAE_ASKED_INTS, 1, asked, replay):
            break
    var status = List[Int32](capacity=B)
    for t in range(B):  # driver-loop: over the states' status words
        status.append(told[t * DAE_ASKED_INTS])
    _ = tapes^
    _ = len(ws)  # read and written through their addresses up to here
    _ = len(piv)
    _ = len(spare)
    _ = sized^
    return status^


def dae_turn_host[IMPLICIT: Bool, W: DType](p: List[Int], c: List[Scalar[W]], call: DaeStart, B: Int, work: Int) raises -> List[Int32]:
    """The gradient of a number in every state's consistent pair; the states' DAE_START_* words."""
    var n = p[IV_N]
    var k = p[IV_NARGS]
    var plan = _words32(p)
    var spec = Int(plan.unsafe_ptr())
    var prm = Int(c.unsafe_ptr())
    var words = dae_turn_words(_i(spec))
    var status = List[Int32](length=B, fill=Int32(0))
    var status_at = Int(status.unsafe_ptr())
    var guessed = call.yp0 != 0
    var yp0 = call.yp0 if guessed else call.y0
    var tasks = _tasks(B, work)
    var chunk = ceildiv(B, tasks)

    def task(u: Int) {imm call, imm spec, imm prm, imm words, imm status_at, imm yp0, imm guessed, imm n, imm k, imm B, imm chunk}:
        var ws = List[Scalar[W]](unsafe_uninit_length=words)
        var piv = List[Int32](length=n, fill=Int32(0))
        for t in range(u * chunk, min(B, (u + 1) * chunk)):  # native data loop (one host task's states)
            _i(status_at)[unsafe_offset=t] = Int32(dae_turn_unit[IMPLICIT, False, W](
                _at[W](prm), _i(spec), _at[W](Int(ws.unsafe_ptr())), _i(Int(piv.unsafe_ptr())), _at[W](call.y0).unsafe_offset(t * n),
                _at[W](yp0).unsafe_offset(t * n), guessed, _at[W](call.given_y).unsafe_offset(t * n), _at[W](call.given_yp).unsafe_offset(t * n),
                _at[W](call.first).unsafe_offset(t * n), _at[W](call.slope).unsafe_offset(t * n), _at[W](call.args_bar).unsafe_offset(t * k)))
        _ = ws^
        _ = piv^

    host_parallelize(task, tasks)
    _ = plan^
    _ = len(c)
    return status^


def dae_turn_asked_host[IMPLICIT: Bool](p: List[Int], c: List[Float32], call: DaeStart, B: Int, work: Int, asked: AskedSteps,
                                        replay: StepReplay) raises -> List[Int32]:
    """`dae_turn_host` for programs that call the library (lane w1265), in rounds (`dae_start_asked_host`)."""
    var n = p[IV_N]
    var k = p[IV_NARGS]
    var q = p.copy()
    var tapes = StepTapes(c, B, q[IV_ASK_POINT], q[IV_ASK_ROOM])
    q[IV_COUNT] = B
    q[IV_ASKS] = tapes.first
    var sized = _words32(q)
    var words = dae_turn_words(_i(Int(sized.unsafe_ptr())))
    var ws = List[Float32](unsafe_uninit_length=B * words)
    var piv = List[Int32](length=B * n, fill=Int32(0))
    var told = List[Int32](length=B * DAE_ASKED_INTS, fill=Int32(0))
    var ws_at = Int(ws.unsafe_ptr())
    var piv_at = Int(piv.unsafe_ptr())
    var told_at = Int(told.unsafe_ptr())
    var guessed = call.yp0 != 0
    var yp0 = call.yp0 if guessed else call.y0
    var tasks = _tasks(B, work)
    var chunk = ceildiv(B, tasks)
    var start = True
    while True:  # driver-loop: over the rounds
        tapes.round(asked.where)
        _say_rows(q, sized, tapes.rows)
        var spec = Int(sized.unsafe_ptr())
        var prm = tapes.block.base()

        def task(u: Int) {imm call, imm spec, imm prm, imm words, imm ws_at, imm piv_at, imm told_at, imm yp0, imm guessed, imm start, imm n,
                          imm k, imm B, imm chunk}:
            for t in range(u * chunk, min(B, (u + 1) * chunk)):  # native data loop (one host task's states)
                dae_turn_asked_unit[IMPLICIT](
                    _f(prm), _i(spec), _f(ws_at).unsafe_offset(t * words), _i(piv_at).unsafe_offset(t * n), _f(call.y0).unsafe_offset(t * n),
                    _f(yp0).unsafe_offset(t * n), guessed, _f(call.given_y).unsafe_offset(t * n), _f(call.given_yp).unsafe_offset(t * n),
                    _f(call.first).unsafe_offset(t * n), _f(call.slope).unsafe_offset(t * n), _f(call.args_bar).unsafe_offset(t * k),
                    _i(told_at).unsafe_offset(t * DAE_ASKED_INTS), t, start)

        host_parallelize(task, tasks)
        _ = len(sized)  # (read through its address)
        start = False
        if not tapes.answered(told_at, DAE_ASKED_INTS, 1, asked, replay):
            break
    var status = List[Int32](capacity=B)
    for t in range(B):  # driver-loop: over the states' status words
        status.append(told[t * DAE_ASKED_INTS])
    _ = tapes^
    _ = len(ws)  # read and written through their addresses up to here
    _ = len(piv)
    _ = sized^
    return status^


def dae_pull_asked_host[IMPLICIT: Bool, M: Int](p: List[Int], c: List[Float32], call: DaePull, work: Int, asked: AskedSteps,
                                                replay: StepReplay) raises:
    """`dae_pull_host` for programs that call the library (lane w1265): each chunk, then the ends, in rounds: every state's run, split over
    the workers, then a replay for each state that asked."""
    var n = p[IV_N]
    var k = p[IV_NARGS]
    var m = p[IV_NT]
    var count = call.count
    var q = p.copy()
    var tapes = StepTapes(c, count, q[IV_ASK_POINT], q[IV_ASK_ROOM])
    q[IV_COUNT] = count
    q[IV_ASKS] = tapes.first
    var sized = _words32(q)
    var words = dae_pull_words(M, _i(Int(sized.unsafe_ptr())))
    var row = p[IV_STEPS] * (1 + n + dae_kept_words(M, n))  # one state's words of a chunk
    var chunks = len(call.chunks)
    var ws = List[Float32](unsafe_uninit_length=count * words)
    var iw = List[Int32](length=count * dae_pull_ints(n), fill=Int32(0))
    var told = List[Int32](length=count * DAE_BACK_INTS, fill=Int32(0))
    var ws_at = Int(ws.unsafe_ptr())
    var iw_at = Int(iw.unsafe_ptr())
    var told_at = Int(told.unsafe_ptr())
    var tasks = _tasks(count, work)
    var part = ceildiv(count, tasks)
    var guessed = call.start.yp0 != 0
    var y0 = call.start.y0
    var yp0 = call.start.yp0 if guessed else y0
    for back in range(chunks + 1):  # driver-loop: over the chunks, the last first, then the ends
        var which = chunks - 1 - back  # (-1: the ends)
        var start = True
        while True:  # driver-loop: over the rounds
            tapes.round(asked.where)
            _say_rows(q, sized, tapes.rows)
            var spec = Int(sized.unsafe_ptr())
            var prm = tapes.block.base()

            def task(u: Int) {imm call, imm spec, imm prm, imm words, imm row, imm ws_at, imm iw_at, imm told_at, imm part, imm guessed,
                              imm y0, imm yp0, imm n, imm k, imm m, imm count, imm back, imm which, imm start}:
                for t in range(u * part, min(count, (u + 1) * part)):  # native data loop (one host task's states)
                    var b = call.first + t
                    var own = _f(ws_at).unsafe_offset(t * words)
                    var ints = _i(iw_at).unsafe_offset(t * dae_pull_ints(n))
                    var says = _i(told_at).unsafe_offset(t * DAE_BACK_INTS)
                    var given = _f(call.given).unsafe_offset(b * n * m)
                    if back == 0 and start:
                        dae_pull_begin[IMPLICIT, M, True](_f(prm), _i(spec), own, ints)
                    if which >= 0:
                        # (a state that did not reach its end is answered NaN: none of its steps is asked)
                        dae_pull_rows_asked[IMPLICIT, M](_f(prm), _i(spec), own, ints, _f(call.chunks[which]).unsafe_offset(t * row),
                                                         Int(call.counts[which][t]) if call.whole[t] != Int32(0) else 0, given, says, t, start)
                        continue
                    dae_pull_end_asked[IMPLICIT, M](
                        _f(prm), _i(spec), own, ints, _f(call.pair).unsafe_offset(2 * b * n), _f(y0).unsafe_offset(b * n),
                        _f(yp0).unsafe_offset(b * n), guessed, given, call.whole[t] != Int32(0), _f(call.y_bar).unsafe_offset(b * n),
                        _f(call.yp_bar).unsafe_offset(b * n), _f(call.args_bar).unsafe_offset(b * k), says, t, start)

            host_parallelize(task, tasks)
            _ = len(sized)  # (read through its address)
            start = False
            if not tapes.answered(told_at, DAE_BACK_INTS, 1, asked, replay):
                break
    _ = tapes^
    _ = len(ws)  # read and written through their addresses up to here
    _ = len(iw)
    _ = len(told)
    _ = sized^


def dae_pull_host[IMPLICIT: Bool, M: Int, W: DType](p: List[Int], c: List[Scalar[W]], call: DaePull, work: Int) raises:
    """The backward pass of a range of states, each through its chunks, the last first."""
    var n = p[IV_N]
    var k = p[IV_NARGS]
    var m = p[IV_NT]
    var plan = _words32(p)
    var spec = Int(plan.unsafe_ptr())
    var prm = Int(c.unsafe_ptr())
    var words = dae_pull_words(M, _i(spec))
    var row = p[IV_STEPS] * (1 + n + dae_kept_words(M, n))  # one state's words of a chunk
    var chunks = len(call.chunks)
    var tasks = _tasks(call.count, work)
    var part = ceildiv(call.count, tasks)
    var guessed = call.start.yp0 != 0
    var y0 = call.start.y0
    var yp0 = call.start.yp0 if guessed else y0

    def task(u: Int) {imm call, imm spec, imm prm, imm words, imm row, imm chunks, imm part, imm guessed, imm y0, imm yp0, imm n, imm k,
                      imm m}:
        var ws = List[Scalar[W]](unsafe_uninit_length=words)
        var iw = List[Int32](length=dae_pull_ints(n), fill=Int32(0))
        var wp = _at[W](Int(ws.unsafe_ptr()))
        var ip = _i(Int(iw.unsafe_ptr()))
        for t in range(u * part, min(call.count, (u + 1) * part)):  # native data loop (one host task's states)
            var b = call.first + t
            var given = _at[W](call.given).unsafe_offset(b * n * m)
            dae_pull_begin[IMPLICIT, M, False, W](_at[W](prm), _i(spec), wp, ip)
            if call.whole[t] != Int32(0):
                for back in range(chunks):  # driver-loop: over the state's chunks, the last first
                    var which = chunks - 1 - back
                    dae_pull_rows[IMPLICIT, M, False, W](_at[W](prm), _i(spec), wp, ip, _at[W](call.chunks[which]).unsafe_offset(t * row),
                                                         Int(call.counts[which][t]), given)
            dae_pull_end[IMPLICIT, M, False, W](
                _at[W](prm), _i(spec), wp, ip, _at[W](call.pair).unsafe_offset(2 * b * n), _at[W](y0).unsafe_offset(b * n),
                _at[W](yp0).unsafe_offset(b * n), guessed, given, call.whole[t] != Int32(0), _at[W](call.y_bar).unsafe_offset(b * n),
                _at[W](call.yp_bar).unsafe_offset(b * n), _at[W](call.args_bar).unsafe_offset(b * k))
        _ = ws^
        _ = iw^

    host_parallelize(task, tasks)
    _ = plan^
    _ = len(c)
