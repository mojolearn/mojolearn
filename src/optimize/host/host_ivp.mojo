# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""solve_ivp on the host column (lane w741): operation 6 of the table, the initial states split over the host's workers
as the other operations' problems are (optimize/host/host.mojo's module note). The arithmetic is
optimize/ivp_body.mojo's; the caller's workspace is the states' own, so nothing is copied."""
from std.math import ceildiv
from core.host_parallel import host_parallelize
from optimize.host.host_words import _f, _words32, _tasks
from optimize.hybrid_body import hybrid_problem
from optimize.hybrid_words import hybrid_ints, hybrid_words
from optimize.ivp_body import (
    IvpStepper, ProgramStepper, WideStepper, ivp_ints, ivp_record_words, ivp_words, stepper_asked, stepper_problem,
)
from optimize.linalg_body import PI
from optimize.words import (
    IV_N, IV_NT, IV_NE, IV_COUNT, IV_METHOD, IV_FUN_SLOTS, IV_EVENT_SLOTS, IV_RECORD, IV_STEPS, IV_ROOM, IV_RESUME,
    IV_JAC_SLOTS, IV_NOTES, IN_STATE, IVP_RUNNING, IVP_METHOD_LSODA, IV_DENSE, IVP_METHOD_VODE,
    IV_ASKS, IV_CONTROL, IV_HYBRID, IV_PAIR, IV_RESET_SLOTS, IV_RESET_SPARE, IV_RESUME_ROUND, IV_STRIDE, IV_WIDE,
)
from pkpd.codes import PK_METHOD_RK45, PK_METHOD_RK23, PK_METHOD_DOP853, PK_METHOD_RADAU, PK_METHOD_BDF
from pkpd.width_steps import WPtr


@always_inline
def _at[W: DType](addr: Int) -> WPtr[W]:
    """`_f` over the word of the equations."""
    return WPtr[W](unsafe_from_address=addr)


def _run[M: Int, OWN: Bool = False](a: List[Int], p: List[Int]) raises:
    if p[IV_ASKS] != 0:  # lane w1253: which evaluator, one test a call of the operation
        ivp_run_host[M, ProgramStepper[M, OWN, True]](a, p, 4 * p[IV_FUN_SLOTS])  # (a run: one step, its state kept and put back)
        return
    comptime if not OWN and M != IVP_METHOD_VODE:
        if p[IV_HYBRID] != 0:  # lane S5: with resets, as the device column
            ivp_run_host[M, ProgramStepper[M, OWN], True](a, p, p[IV_STEPS] * p[IV_FUN_SLOTS])
            return
    ivp_run_host[M, ProgramStepper[M, OWN]](a, p, p[IV_STEPS] * p[IV_FUN_SLOTS])


def _run_wide[M: Int, OWN: Bool = False](a: List[Int], p: List[Int]) raises:
    """`_run` in float64."""
    comptime if not OWN and M != IVP_METHOD_VODE:
        if p[IV_HYBRID] != 0:
            ivp_run_host[M, WideStepper[M], True](a, p, p[IV_STEPS] * p[IV_FUN_SLOTS])
            return
    ivp_run_host[M, WideStepper[M, OWN]](a, p, p[IV_STEPS] * p[IV_FUN_SLOTS])


def ivp_run_host[M: Int, S: IvpStepper, RESETS: Bool = False](a: List[Int], p: List[Int], work: Int) raises:
    """Operation 6 for the equations S by the method M (solve_ivp's; dae/run_host.mojo's). `work`: one state's operations a call,
    for the task count. RESETS: IV_HYBRID's loop (optimize/hybrid_body.mojo)."""
    var n = p[IV_N]
    var wide = n * (1 + p[IV_PAIR])  # the words of one state's start
    var count = p[IV_COUNT]
    var plan = _words32(p)
    var words = ivp_words(M, n, p[IV_NE], p[IV_FUN_SLOTS], p[IV_JAC_SLOTS], p[IV_EVENT_SLOTS])
    var ints = ivp_ints[S.ASKS](M, n, p[IV_NE])
    comptime if RESETS:
        words += hybrid_words(p[IV_RESET_SLOTS], p[IV_RESET_SPARE])
        ints += hybrid_ints(p[IV_NE])
    var states = p[IV_NT] * (n + p[IV_NOTES])
    var rows = ivp_record_words(n, p[IV_NE], p[IV_RECORD] != 0, p[IV_STEPS], p[IV_ROOM], p[IV_DENSE])
    var begin = p[IV_RESUME] == 0
    var tasks = _tasks(count, work)
    var chunk = ceildiv(count, tasks)
    var spec = Int(plan.unsafe_ptr())
    var y0 = a[0]
    var prm = a[1]
    var yev = a[2]
    var rec = a[3]
    var ws = a[4]
    var iw = a[5]
    var stride = p[IV_STRIDE]  # lane S2: 0 where the states share one float block

    def task(u: Int) {imm y0, imm prm, imm yev, imm rec, imm ws, imm iw, imm spec, imm wide, imm count, imm words,
                      imm ints, imm states, imm rows, imm begin, imm chunk, imm stride}:
        for t in range(u * chunk, min(count, (u + 1) * chunk)):  # native data loop (one host task's states)
            var own = PI(unsafe_from_address=iw).unsafe_offset(t * ints)
            var start = begin
            var fresh = True
            while start or fresh or Int(own[unsafe_offset=IN_STATE]) == IVP_RUNNING:  # driver-loop: over one state's launches
                comptime if RESETS:
                    hybrid_problem[M, S](_at[S.W](y0).unsafe_offset(t * wide), _at[S.W](prm).unsafe_offset(t * stride), PI(unsafe_from_address=spec),
                                         _at[S.W](ws).unsafe_offset(t * words), own, _at[S.W](yev).unsafe_offset(t * states),
                                         _at[S.W](rec).unsafe_offset(t * rows), start, fresh)
                else:
                    stepper_problem[M, S](_at[S.W](y0).unsafe_offset(t * wide), _at[S.W](prm).unsafe_offset(t * stride), PI(unsafe_from_address=spec),
                                          _at[S.W](ws).unsafe_offset(t * words), own, _at[S.W](yev).unsafe_offset(t * states),
                                          _at[S.W](rec).unsafe_offset(t * rows), start, fresh)
                start = False
                fresh = False

    comptime if S.ASKS:
        # lane w1253: a round: each state's run up to what its tape does not answer (optimize/asked_step_cells.mojo)
        var record_taken = p[IV_RESUME] != IV_RESUME_ROUND

        def asked(u: Int) {imm y0, imm prm, imm yev, imm rec, imm ws, imm iw, imm spec, imm wide, imm count, imm words,
                           imm ints, imm states, imm rows, imm begin, imm chunk, imm record_taken}:
            for t in range(u * chunk, min(count, (u + 1) * chunk)):  # native data loop (one host task's states)
                stepper_asked[M, S](_f(y0).unsafe_offset(t * wide), _f(prm), PI(unsafe_from_address=spec), _f(ws).unsafe_offset(t * words),
                                    PI(unsafe_from_address=iw).unsafe_offset(t * ints), _f(yev).unsafe_offset(t * states),
                                    _f(rec).unsafe_offset(t * rows), t, begin, record_taken)

        host_parallelize(asked, tasks)
    else:
        host_parallelize(task, tasks)
    _ = plan^


def optimize_ivp_host(a: List[Int], p: List[Int]) raises:
    """Operation 6 on the host: the integrations by p[IV_METHOD]."""
    var method = p[IV_METHOD]
    if p[IV_WIDE] != 0:  # float64, as the device column (lanes S10 and S10c)
        if p[IV_CONTROL] != 0:  # ode's 'dopri5' and 'dop853'
            if method == PK_METHOD_RK45:
                _run_wide[PK_METHOD_RK45, True](a, p)
            else:
                _run_wide[PK_METHOD_DOP853, True](a, p)
        elif method == PK_METHOD_BDF:
            _run_wide[PK_METHOD_BDF](a, p)
        elif method == PK_METHOD_RADAU:
            _run_wide[PK_METHOD_RADAU](a, p)
        elif method == PK_METHOD_RK45:
            _run_wide[PK_METHOD_RK45](a, p)
        elif method == PK_METHOD_RK23:
            _run_wide[PK_METHOD_RK23](a, p)
        elif method == PK_METHOD_DOP853:
            _run_wide[PK_METHOD_DOP853](a, p)
        elif method == IVP_METHOD_LSODA:
            _run_wide[IVP_METHOD_LSODA](a, p)
        else:
            _run_wide[IVP_METHOD_VODE](a, p)
    elif p[IV_CONTROL] != 0:  # ode's 'dopri5' and 'dop853'
        if method == PK_METHOD_RK45:
            _run[PK_METHOD_RK45, True](a, p)
        else:
            _run[PK_METHOD_DOP853, True](a, p)
    elif method == PK_METHOD_RK45:
        _run[PK_METHOD_RK45](a, p)
    elif method == PK_METHOD_RK23:
        _run[PK_METHOD_RK23](a, p)
    elif method == PK_METHOD_DOP853:
        _run[PK_METHOD_DOP853](a, p)
    elif method == PK_METHOD_RADAU:
        _run[PK_METHOD_RADAU](a, p)
    elif method == IVP_METHOD_LSODA:
        _run[IVP_METHOD_LSODA](a, p)
    elif method == IVP_METHOD_VODE:
        _run[IVP_METHOD_VODE](a, p)
    else:
        _run[PK_METHOD_BDF](a, p)
