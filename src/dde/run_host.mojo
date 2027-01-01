# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The delay equations' solver on the host column: the trajectories split over the host's workers in contiguous ranges, each run by the device's own
bodies (dde/solve_body.mojo, dde/pull_body.mojo). A trajectory whose history buffer or events' part is full goes on in a longer
workspace, which its task keeps for those after it. Which worker runs a trajectory, and how long its workspace was, changes no
word. W is the call's word (dde/call.mojo); a gradient, and programs that call the library, are float32's alone."""
from std.math import ceildiv
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from dde.call import DdeCall, DdeCallOf, dde_ints, dde_longer
from dde.pull_body import dd_pull, dd_pull_asked
from dde.solve_body import dd_asked, dd_report_ints, dd_solve, dd_step_at
from dde.words import (
    DP_ASK_D, DP_ASK_ROOM, DP_ASK_ROWS, DD_FULL_HITS, DD_FULL_ROWS, DD_MOST_WORDS, DD_PULLED, DD_RUNNING, DD_TOO_LONG, DI_FAIL, DI_HITS, DI_NFEV, DI_STATE, DI_TAKEN,
    DI_TIMES, DP_ARGS_EACH, DP_AT_HITS, DP_COUNT, DP_HIST_EACH,
    DP_HIT, DP_METHOD, DP_N, DP_NARGS, DP_NE, DP_NHIST, DP_NT, DP_RESETS, DP_WORDS, DP_Y0_EACH, W_ROWS, dd_ints, dd_move,
)
from optimize.asked_stepper import AskedSteps, StepReplay, StepTapes  # lane w1253: programs that call the library
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_METHOD_DOP853, PK_METHOD_RK23, PK_METHOD_RK45
from pkpd.width_steps import WPtr
from usermodel.arith import word_int


@always_inline
def _f(address: Int) -> FPtr:
    return FPtr(unsafe_from_address=address)


@always_inline
def _w[W: DType](address: Int) -> WPtr[W]:
    return WPtr[W](unsafe_from_address=address)


@always_inline
def _i(address: Int) -> IPtr:
    return IPtr(unsafe_from_address=address)


def _steps_of[W: DType, //](spec: IPtr, ws: WPtr[W], iw: IPtr, n: Int) -> List[Scalar[W]]:
    """A trajectory's own times and its states there (dde/call.mojo `steps`)."""
    var count = Int(iw[unsafe_offset=DI_TAKEN]) + 1
    var rows = List[Scalar[W]](length=count * (1 + n), fill=Scalar[W](0))
    for r in range(count):  # PACK: the steps' ends
        var t = Scalar[W](0)
        var at = dd_step_at(spec, ws, iw, r, t)
        rows[r] = t
        for i in range(n):  # PACK: a row a component
            rows[count + i * count + r] = ws[unsafe_offset=at + i]
    return rows^


def _run[W: DType, //, M: Int](mut call: DdeCallOf[W], work: Int, pulls: Bool) raises:
    if call.p[DP_RESETS] != 0:
        _run_by[M, True](call, work, pulls)
    else:
        _run_by[M, False](call, work, pulls)


def _run_by[W: DType, //, M: Int, RESETS: Bool](mut call: DdeCallOf[W], work: Int, pulls: Bool) raises:
    """RESETS: a call with resets (dde/solve_body.mojo), which has no gradient."""
    var n = call.p[DP_N]
    var wide = call.p[DP_HIT]
    var nt = call.p[DP_NT]
    var ne = call.p[DP_NE]
    var nargs = call.p[DP_NARGS]
    var nhist = call.p[DP_NHIST]
    var count = call.p[DP_COUNT]
    var args_step = nargs if call.p[DP_ARGS_EACH] != 0 else 0
    var hist_step = nhist if call.p[DP_HIST_EACH] != 0 else 0
    var y0_step = n if call.p[DP_Y0_EACH] != 0 else 0
    var stepwise = call.stepwise()
    var spare = List[Scalar[W]](unsafe_uninit_length=max(call.answer_words(), 1) if call.ys == 0 else 1)  # (written before it is read)
    var ys = call.ys if call.ys != 0 else Int(spare.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, count * max(work, 1))
    var chunk = ceildiv(count, tasks)
    var prm = Int(call.c.unsafe_ptr())
    var y0 = call.y0.at
    var args = call.args.at
    var hist = call.hist.at
    var given = call.given.at
    var y0_bar = call.y0_bar
    var args_bar = call.args_bar
    var hist_bar = call.hist_bar
    var state = Int(call.state.unsafe_ptr())
    var fail = Int(call.fail.unsafe_ptr())
    var reached = Int(call.reached.unsafe_ptr())
    var nfev = Int(call.nfev.unsafe_ptr())
    var taken = Int(call.taken.unsafe_ptr())
    var hits_out = Int(call.hits.unsafe_ptr())
    var steps_out = Int(call.steps.unsafe_ptr())
    var sizes = call.p.copy()

    def task(u: Int) {imm sizes, imm prm, imm n, imm wide, imm nt, imm ne, imm nargs, imm nhist, imm count, imm y0_step, imm args_step, imm hist_step,
                      imm stepwise, imm ys, imm chunk, imm y0, imm args, imm hist, imm given, imm y0_bar, imm args_bar, imm hist_bar,
                      imm state, imm fail, imm reached, imm nfev, imm taken, imm hits_out, imm steps_out, imm pulls}:
        var p = sizes.copy()
        var ints = dde_ints(p)
        var ws = List[Scalar[W]](unsafe_uninit_length=p[DP_WORDS])
        var iw = List[Int32](length=dd_ints(ne), fill=Int32(0))
        var ip = _i(Int(iw.unsafe_ptr()))
        for b in range(u * chunk, min(count, (u + 1) * chunk)):  # native data loop (one host task's trajectories)
            var start = True
            var going = True
            while going:  # driver-loop: over one trajectory's launches
                dd_solve[M, False, RESETS](
                    _w[W](y0).unsafe_offset(b * y0_step), _w[W](args).unsafe_offset(b * args_step), _w[W](hist).unsafe_offset(b * hist_step),
                    _w[W](prm), _i(Int(ints.unsafe_ptr())), _w[W](Int(ws.unsafe_ptr())), ip, _w[W](ys).unsafe_offset(b * n * nt), start)
                start = False
                var now = Int(ip[unsafe_offset=DI_STATE])
                going = now == DD_RUNNING
                if now == DD_FULL_ROWS or now == DD_FULL_HITS:
                    p = dde_longer(p, now == DD_FULL_ROWS, now == DD_FULL_HITS)
                    if p[DP_WORDS] > DD_MOST_WORDS:
                        ip[unsafe_offset=DI_FAIL] = Int32(DD_TOO_LONG)  # (the call is refused: dde/dde_entry.mojo)
                        _i(fail)[unsafe_offset=b] = Int32(DD_TOO_LONG)
                        return
                    going = True
                    var longer = List[Scalar[W]](unsafe_uninit_length=p[DP_WORDS])
                    var next = dde_ints(p)
                    dd_move(_i(Int(ints.unsafe_ptr())), _i(Int(next.unsafe_ptr())), _w[W](Int(ws.unsafe_ptr())), _w[W](Int(longer.unsafe_ptr())),
                            ip, word_int(ws[W_ROWS]))
                    swap(ws, longer)
                    swap(ints, next)
            _i(state)[unsafe_offset=b] = ip[unsafe_offset=DI_STATE]
            _i(fail)[unsafe_offset=b] = ip[unsafe_offset=DI_FAIL]
            _i(reached)[unsafe_offset=b] = ip[unsafe_offset=DI_TIMES]
            _i(nfev)[unsafe_offset=b] = ip[unsafe_offset=DI_NFEV]
            _i(taken)[unsafe_offset=b] = ip[unsafe_offset=DI_TAKEN]
            var seen = Int(ip[unsafe_offset=DI_HITS]) * wide
            if seen > 0:
                var rows = List[Scalar[W]](capacity=seen)
                rows.extend(Span(ws)[p[DP_AT_HITS] : p[DP_AT_HITS] + seen])
                MutPointer[List[Scalar[W]], MutUntrackedOrigin](unsafe_from_address=hits_out)[unsafe_offset=b] = rows^
            if stepwise:
                MutPointer[List[Scalar[W]], MutUntrackedOrigin](unsafe_from_address=steps_out)[unsafe_offset=b] = _steps_of(
                    _i(Int(ints.unsafe_ptr())), _w[W](Int(ws.unsafe_ptr())), ip, n)
            comptime if W == DType.float32:
                start = pulls
                while start or (pulls and Int(ip[unsafe_offset=DI_STATE]) != DD_PULLED):  # driver-loop: over one trajectory's launches
                    dd_pull[M](_f(prm), _i(Int(ints.unsafe_ptr())), _f(Int(ws.unsafe_ptr())), ip, _f(given).unsafe_offset(b * n * nt),
                               _f(y0_bar).unsafe_offset(b * n), _f(args_bar).unsafe_offset(b * nargs), _f(hist_bar).unsafe_offset(b * nhist), start)
                    start = False
        _ = len(ws)
        _ = len(iw)
        _ = len(ints)

    host_parallelize(task, tasks)
    _ = len(spare)
    _ = len(call.c)
    _ = len(call.state)
    _ = len(call.fail)
    _ = len(call.reached)
    _ = len(call.nfev)
    _ = len(call.taken)
    _ = len(call.hits)
    _ = len(call.steps)


def _say_rows(mut p: List[Int], mut ints: List[Int32], rows: Int):
    """`ints` made again from `p` where the tapes' `rows` are no more the ones it says; one compare a round."""
    if p[DP_ASK_ROWS] == rows:
        return
    p[DP_ASK_ROWS] = rows
    ints = dde_ints(p)


def _run_asked[M: Int](mut call: DdeCall, asked: AskedSteps, replay: StepReplay, pulls: Bool) raises:
    """Lane w1253: every trajectory forward and, `pulls` (lane w1265), its gradient, where the programs call the library: in rounds (dde/solve_body.mojo `dd_asked`), between two
    of them its program replayed (optimize/asked_stepper.mojo). One trajectory after another, in one workspace, on the calling
    thread: what takes the time is a call of the library, which runs one at a time, and has the host's cores itself."""
    var n = call.p[DP_N]
    var ne = call.p[DP_NE]
    var own = dd_ints(ne)
    var spare = List[Float32](unsafe_uninit_length=max(call.answer_words(), 1) if call.ys == 0 else 1)  # (written before it is read)
    var ys = call.ys if call.ys != 0 else Int(spare.unsafe_ptr())
    var p = call.p.copy()
    var ws = List[Float32](length=p[DP_WORDS], fill=Float32(0))
    var iw = List[Int32](length=own, fill=Int32(0))
    var beside = List[Int32](length=dd_report_ints(ne), fill=Int32(0))
    var ip = _i(Int(iw.unsafe_ptr()))
    var ints = dde_ints(p)  # as the bodies read them: made again where `p` changed (the tapes' rows, a longer workspace), not every round
    for b in range(call.p[DP_COUNT]):  # driver-loop: over the trajectories (each a chain of calls of the library)
        var tapes = StepTapes(call.c, 1, p[DP_ASK_D], p[DP_ASK_ROOM])
        var start = True
        var going = True
        while going:  # driver-loop: over one trajectory's rounds
            tapes.round(asked.where)
            _say_rows(p, ints, tapes.rows)
            dd_asked[M](_f(call.y0.at).unsafe_offset(b * n * p[DP_Y0_EACH]), _f(call.args.at).unsafe_offset(b * p[DP_NARGS] * p[DP_ARGS_EACH]),
                        _f(call.hist.at).unsafe_offset(b * p[DP_NHIST] * p[DP_HIST_EACH]), _f(tapes.block.base()),
                        _i(Int(ints.unsafe_ptr())), _f(Int(ws.unsafe_ptr())), ip, _i(Int(beside.unsafe_ptr())),
                        _f(ys).unsafe_offset(b * n * p[DP_NT]), 0, 1, start)
            start = False
            _ = tapes.answered(Int(beside.unsafe_ptr()), dd_report_ints(ne), own, asked, replay)  # (one that asked still runs: below)
            var now = Int(iw[DI_STATE])
            going = now == DD_RUNNING
            if now == DD_FULL_ROWS or now == DD_FULL_HITS:
                p = dde_longer(p, now == DD_FULL_ROWS, now == DD_FULL_HITS)
                if p[DP_WORDS] > DD_MOST_WORDS:
                    call.fail[b] = Int32(DD_TOO_LONG)  # (the call is refused: dde/dde_entry.mojo)
                    return
                going = True
                var longer = List[Float32](length=p[DP_WORDS], fill=Float32(0))
                var next = dde_ints(p)
                dd_move(_i(Int(ints.unsafe_ptr())), _i(Int(next.unsafe_ptr())), _f(Int(ws.unsafe_ptr())), _f(Int(longer.unsafe_ptr())), ip,
                        word_int(ws[W_ROWS]))
                swap(ws, longer)
                swap(ints, next)
                _ = len(next)
        call.state[b] = iw[DI_STATE]
        call.fail[b] = iw[DI_FAIL]
        call.reached[b] = iw[DI_TIMES]
        call.nfev[b] = iw[DI_NFEV]
        call.taken[b] = iw[DI_TAKEN]
        var seen = Int(iw[DI_HITS]) * p[DP_HIT]
        if seen > 0:
            var rows = List[Float32](capacity=seen)
            rows.extend(Span(ws)[p[DP_AT_HITS] : p[DP_AT_HITS] + seen])
            call.hits[b] = rows^
        if call.stepwise():
            call.steps[b] = _steps_of(_i(Int(ints.unsafe_ptr())), _f(Int(ws.unsafe_ptr())), ip, n)
        start = True
        going = pulls
        while going:  # driver-loop: over one trajectory's rounds, backward
            tapes.round(asked.where)
            _say_rows(p, ints, tapes.rows)
            dd_pull_asked[M](_f(tapes.block.base()), _i(Int(ints.unsafe_ptr())), _f(Int(ws.unsafe_ptr())), ip, _i(Int(beside.unsafe_ptr())),
                             _f(call.given.at).unsafe_offset(b * n * p[DP_NT]), _f(call.y0_bar).unsafe_offset(b * n),
                             _f(call.args_bar).unsafe_offset(b * p[DP_NARGS]), _f(call.hist_bar).unsafe_offset(b * p[DP_NHIST]), 0, 1, start)
            start = False
            _ = tapes.answered(Int(beside.unsafe_ptr()), dd_report_ints(ne), own, asked, replay)  # (one that asked is not DD_PULLED)
            going = Int(iw[DI_STATE]) != DD_PULLED
    _ = len(ints)
    _ = len(spare)
    _ = len(ws)
    _ = len(iw)
    _ = len(beside)


def dde_run_host_asked(mut call: DdeCall, asked: AskedSteps, pulls: Bool) raises:
    """Every trajectory of a call whose programs call the library (lane w1253) and, `pulls`, its gradient."""
    var replay = StepReplay(asked)
    try:
        var method = call.p[DP_METHOD]
        if method == PK_METHOD_RK45:
            _run_asked[PK_METHOD_RK45](call, asked, replay, pulls)
        elif method == PK_METHOD_RK23:
            _run_asked[PK_METHOD_RK23](call, asked, replay, pulls)
        else:
            _run_asked[PK_METHOD_DOP853](call, asked, replay, pulls)
        replay.end()
    except problem:
        replay.close()
        raise problem^


def dde_run_host[W: DType, //](mut call: DdeCallOf[W], work: Int, pulls: Bool) raises:
    """Every trajectory forward and, `pulls`, its gradient. `work`: one trajectory's scalar operations (dde/dde_entry.mojo)."""
    var method = call.p[DP_METHOD]
    if method == PK_METHOD_RK45:
        _run[PK_METHOD_RK45](call, work, pulls)
    elif method == PK_METHOD_RK23:
        _run[PK_METHOD_RK23](call, work, pulls)
    else:
        _run[PK_METHOD_DOP853](call, work, pulls)
