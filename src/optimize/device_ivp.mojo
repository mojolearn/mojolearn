# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""solve_ivp on the device (lane w741): operation 6 of the table (optimize/words.mojo), one thread per initial state as
the pharmacometric subjects run (pkpd/kernels.mojo); the arithmetic is optimize/ivp_body.mojo's, the host column's.
The method is a compile-time parameter of the kernel. A launch takes at most IV_STEPS steps of a state, so that no
launch runs without bound, and the launches repeat until every state has ended or its record is full; between two of
them only the states' ints are read. The caller sends at most `opt_range` states a call. What it holds on the device between
two calls, or was lent there, is read and written where it lies (lane w922a: optimize/ivp_lent.mojo).

FLOAT64 (IV_WIDE; lane S10): the same kernel over 64-bit words, `WideStepper`'s, its start a launch of its own before the steps'
(`stepper_begins`): the double unit on NVIDIA and AMD, integer arithmetic of the same results on Apple."""
from core.device_lent import answer_words, device_view
from core.transfer import transfer_download_i32_into, transfer_upload_ptr, TRANSFER_TIER_IDENTICAL
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys import is_defined
from optimize.device import OPT_TPB, _opt_ctx, _gid, _grid, _plan_i32, _up_bound, _up_words, _down_words, opt_words32
from optimize.hybrid_body import hybrid_problem, hybrid_start
from optimize.hybrid_words import hybrid_ints, hybrid_words
from optimize.ivp_body import (
    IvpStepper, ProgramStepper, WideStepper, ivp_ints, ivp_record_words, ivp_words, stepper_asked, stepper_begins, stepper_problem,
)
from optimize.linalg_body import PF, PI
from optimize.words import (
    IV_N, IV_NT, IV_NE, IV_COUNT, IV_METHOD, IV_FLOATS, IV_FUN_SLOTS, IV_EVENT_SLOTS, IV_RECORD, IV_STEPS, IV_ROOM,
    IV_RESUME, IV_JAC_SLOTS, IV_NOTES, IV_STRIDE, IN_STATE, IVP_RUNNING, IVP_FULL, IVP_METHOD_LSODA, IV_DENSE, IV_PAST,
    IVP_METHOD_VODE, IV_ASKS, IV_CONTROL, IV_LEN, IV_PAIR, IV_RESUME_ROUND, OW_PLAN_BIT, OW_PLAN_INTS,
    IV_HYBRID, IV_RESET_SLOTS, IV_RESET_SPARE, IV_WIDE, OW_STATE_INTS, opt_lent_at,
)
from pkpd.codes import PK_METHOD_RK45, PK_METHOD_RK23, PK_METHOD_DOP853, PK_METHOD_RADAU, PK_METHOD_BDF
from pkpd.width_steps import WPtr

comptime _INT_POOL = ("MojolearnOptimizeIntStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL
                      else "MojolearnOptimizeIntStagesFastV1")


@always_inline
def _hybrid_words(M: Int, spec: PI, n: Int, ne: Int) -> Int:
    """One state's workspace with resets."""
    return (ivp_words(M, n, ne, Int(spec[unsafe_offset=IV_FUN_SLOTS]), Int(spec[unsafe_offset=IV_JAC_SLOTS]), Int(spec[unsafe_offset=IV_EVENT_SLOTS]))
            + hybrid_words(Int(spec[unsafe_offset=IV_RESET_SLOTS]), Int(spec[unsafe_offset=IV_RESET_SPARE])))


def hybrid_start_kernel[M: Int, S: IvpStepper](y0: WPtr[S.W], prm: WPtr[S.W], spec: PI, ws: WPtr[S.W], iw: PI, count: Int32, start: Int32):
    """The starts that a launch of `hybrid_kernel` without them needs before it (optimize/hybrid_body.mojo THE START): state t on thread t."""
    var t = _gid()
    if t >= Int(count):
        return
    var n = Int(spec[unsafe_offset=IV_N])
    var ne = Int(spec[unsafe_offset=IV_NE])
    hybrid_start[M, S](y0.unsafe_offset(t * n * (1 + Int(spec[unsafe_offset=IV_PAIR]))), prm.unsafe_offset(t * Int(spec[unsafe_offset=IV_STRIDE])), spec,
                       ws.unsafe_offset(t * _hybrid_words(M, spec, n, ne)), iw.unsafe_offset(t * (ivp_ints(M, n, ne) + hybrid_ints(ne))), start != Int32(0))


def hybrid_kernel[M: Int, S: IvpStepper, STARTS: Bool](y0: WPtr[S.W], prm: WPtr[S.W], spec: PI, ws: WPtr[S.W], iw: PI, yev: WPtr[S.W],
                                                       rec: WPtr[S.W], count: Int32, start: Int32, fresh: Int32):
    """`ivp_kernel` of a call whose events reset the state (lane S5; optimize/hybrid_body.mojo)."""
    var t = _gid()
    if t >= Int(count):
        return
    var n = Int(spec[unsafe_offset=IV_N])
    var ne = Int(spec[unsafe_offset=IV_NE])
    var row = ivp_record_words(n, ne, spec[unsafe_offset=IV_RECORD] != Int32(0), Int(spec[unsafe_offset=IV_STEPS]), Int(spec[unsafe_offset=IV_ROOM]),
                               Int(spec[unsafe_offset=IV_DENSE]))
    hybrid_problem[M, S, STARTS](
        y0.unsafe_offset(t * n * (1 + Int(spec[unsafe_offset=IV_PAIR]))), prm.unsafe_offset(t * Int(spec[unsafe_offset=IV_STRIDE])), spec,
        ws.unsafe_offset(t * _hybrid_words(M, spec, n, ne)), iw.unsafe_offset(t * (ivp_ints(M, n, ne) + hybrid_ints(ne))), yev.unsafe_offset(t * Int(spec[unsafe_offset=IV_NT]) * n),
        rec.unsafe_offset(t * row), start != Int32(0), fresh != Int32(0))


def ivp_start_kernel[M: Int, S: IvpStepper](y0: WPtr[S.W], prm: WPtr[S.W], spec: PI, ws: WPtr[S.W], iw: PI, count: Int32):
    """`ivp_kernel`'s start alone (module note, FLOAT64): state t on thread t."""
    var t = _gid()
    if t >= Int(count):
        return
    var n = Int(spec[unsafe_offset=IV_N])
    var ne = Int(spec[unsafe_offset=IV_NE])
    var words = ivp_words(M, n, ne, Int(spec[unsafe_offset=IV_FUN_SLOTS]), Int(spec[unsafe_offset=IV_JAC_SLOTS]), Int(spec[unsafe_offset=IV_EVENT_SLOTS]))
    stepper_begins[M, S](y0.unsafe_offset(t * n * (1 + Int(spec[unsafe_offset=IV_PAIR]))), prm.unsafe_offset(t * Int(spec[unsafe_offset=IV_STRIDE])), spec,
                         ws.unsafe_offset(t * words), iw.unsafe_offset(t * ivp_ints(M, n, ne)))


def ivp_kernel[M: Int, S: IvpStepper, STARTS: Bool = True](y0: WPtr[S.W], prm: WPtr[S.W], spec: PI, ws: WPtr[S.W], iw: PI, yev: WPtr[S.W],
                                                           rec: WPtr[S.W], count: Int32, start: Int32, fresh: Int32):
    """State t on thread t, its slices t of the workspace, the ints, the states at t_eval and the record. STARTS False:
    `ivp_start_kernel` made the start."""
    var t = _gid()
    if t >= Int(count):
        return
    var n = Int(spec[unsafe_offset=IV_N])
    var ne = Int(spec[unsafe_offset=IV_NE])
    var words = ivp_words(M, n, ne, Int(spec[unsafe_offset=IV_FUN_SLOTS]), Int(spec[unsafe_offset=IV_JAC_SLOTS]), Int(spec[unsafe_offset=IV_EVENT_SLOTS]))
    var row = ivp_record_words(n, ne, spec[unsafe_offset=IV_RECORD] != Int32(0), Int(spec[unsafe_offset=IV_STEPS]), Int(spec[unsafe_offset=IV_ROOM]),
                               Int(spec[unsafe_offset=IV_DENSE]))
    comptime if S.ASKS:  # lane w1253: the programs call the library: a run of a round (optimize/asked_step_cells.mojo)
        stepper_asked[M, S](rebind[PF](y0.unsafe_offset(t * n * (1 + Int(spec[unsafe_offset=IV_PAIR])))), rebind[PF](prm), spec,
                            rebind[PF](ws.unsafe_offset(t * words)), iw.unsafe_offset(t * ivp_ints[True](M, n, ne)),
                            rebind[PF](yev.unsafe_offset(t * Int(spec[unsafe_offset=IV_NT]) * (n + Int(spec[unsafe_offset=IV_NOTES])))),
                            rebind[PF](rec.unsafe_offset(t * row)), t, start != Int32(0), fresh != Int32(0))
    else:
        # (lane S2: IV_STRIDE is 0 where the states share one float block: one product a thread a launch, outside every loop)
        stepper_problem[M, S, STARTS](y0.unsafe_offset(t * n * (1 + Int(spec[unsafe_offset=IV_PAIR]))),
                              prm.unsafe_offset(t * Int(spec[unsafe_offset=IV_STRIDE])), spec, ws.unsafe_offset(t * words),
                              iw.unsafe_offset(t * ivp_ints(M, n, ne)),
                              yev.unsafe_offset(t * Int(spec[unsafe_offset=IV_NT]) * (n + Int(spec[unsafe_offset=IV_NOTES]))), rec.unsafe_offset(t * row), start != Int32(0),
                              fresh != Int32(0))


#: OWED A/B (lane w1433; w1356 5): -D MOJOLEARN_OPTIMIZE_FAST_IVP_FOLDED, default off. Between two launches one word comes home,
#: whether a state is still running, and the states' ints once, after the last; the default brings every state's ints home a
#: launch. Measured by nothing yet: a launch and a copy more where one launch ends every state, less to copy where many follow.
comptime IVP_RUNNING_FOLDED = is_defined["MOJOLEARN_OPTIMIZE_FAST_IVP_FOLDED"]()


def ivp_running_kernel(iw: PI, count: Int32, own: Int32, running: PI):
    """running[0] is 1 where state t, on thread t, has not ended (every thread that stores it stores the same word)."""
    var t = _gid()
    if t < Int(count) and iw[unsafe_offset=t * Int(own) + IN_STATE] == Int32(IVP_RUNNING):
        running[unsafe_offset=0] = Int32(1)


def _run[M: Int, OWN: Bool = False](a: List[Int], p: List[Int]) raises:
    if p[IV_ASKS] != 0:  # lane w1253: which evaluator, one test a call of the operation
        ivp_run_device[M, ProgramStepper[M, OWN, True]](a, p)
        return
    comptime if not OWN and M != IVP_METHOD_VODE:
        if p[IV_HYBRID] != 0:  # lane S5: with resets; one test a call of the operation
            ivp_run_device[M, ProgramStepper[M, OWN], True](a, p)
            return
    ivp_run_device[M, ProgramStepper[M, OWN]](a, p)


def _run_wide[M: Int, OWN: Bool = False](a: List[Int], p: List[Int]) raises:
    """`_run` in float64."""
    comptime if not OWN and M != IVP_METHOD_VODE:
        if p[IV_HYBRID] != 0:
            ivp_run_device[M, WideStepper[M], True](a, p)
            return
    ivp_run_device[M, WideStepper[M, OWN]](a, p)


def ivp_run_device[M: Int, S: IvpStepper, RESETS: Bool = False](a: List[Int], p: List[Int]) raises:
    """Operation 6 for the equations S by the method M (solve_ivp's; dae/run_device.mojo's). RESETS: IV_HYBRID's loop."""
    var n = p[IV_N]
    var ne = p[IV_NE]
    var count = p[IV_COUNT]
    var resume = p[IV_RESUME] != 0
    var ctx = _opt_ctx()
    var words = count * ivp_words(M, n, ne, p[IV_FUN_SLOTS], p[IV_JAC_SLOTS], p[IV_EVENT_SLOTS])
    var own = ivp_ints[S.ASKS](M, n, ne)  # one state's
    comptime if RESETS:
        words += count * hybrid_words(p[IV_RESET_SLOTS], p[IV_RESET_SPARE])
        own += hybrid_ints(ne)
    var ints = count * own
    var states = count * p[IV_NT] * (n + p[IV_NOTES])
    var rows = count * ivp_record_words(n, ne, p[IV_RECORD] != 0, p[IV_STEPS], p[IV_ROOM], p[IV_DENSE])
    var host_ints = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[5])
    var plan = opt_words32(p)
    var plan_there = 0
    comptime if S.ASKS:  # (a round whose caller keeps these ints on the device: words.mojo OW_PLAN_BIT; they went up every round)
        if opt_lent_at(p, IV_LEN, OW_PLAN_BIT):
            plan_there = p[IV_LEN + OW_PLAN_INTS]
    var dspec = _plan_i32(ctx, plan, plan_there)
    # lane w922a: what the caller holds on the device, or was lent there (words.mojo OW_LENT, bit k for address k)
    var y_stays = opt_lent_at(p, IV_LEN, 2) and states > 0
    var rec_stays = opt_lent_at(p, IV_LEN, 3) and rows > 0
    var held = opt_lent_at(p, IV_LEN, 4)
    var ints_there = p[IV_LEN + OW_STATE_INTS] if len(p) > IV_LEN else 0
    var goes_on = resume
    # (the float block of a caller that keeps it on the device: the states' tapes, from round to round, optimize/asked_ivp.mojo; a
    # block a state, lane S2, optimize/shooting_model.mojo)
    var block_there = opt_lent_at(p, IV_LEN, 1)
    comptime if S.ASKS:
        goes_on = False  # (a state whose start asked begins again from y0)
    var dprm = _up_bound[S.W](ctx, a[1], p[IV_FLOATS], block_there, p, IV_LEN)
    var dy0 = _up_words[S.W](ctx, a[0], 0 if goes_on else count * n * (1 + p[IV_PAIR]), opt_lent_at(p, IV_LEN, 0))
    var drec = answer_words[S.W](ctx, a[3], rows, rec_stays)
    var dyev: DeviceBuffer[S.W]
    var ws: DeviceBuffer[S.W]
    var iw: DeviceBuffer[DType.int32]
    if y_stays:
        dyev = device_view[S.W](ctx, a[2], states)
    elif resume:
        dyev = _up_words[S.W](ctx, a[2], states)
    else:
        dyev = ctx.enqueue_create_buffer[S.W](max(states, 1))
    if held:
        ws = device_view[S.W](ctx, a[4], words)
    elif resume:
        ws = _up_words[S.W](ctx, a[4], words)
    else:
        ws = ctx.enqueue_create_buffer[S.W](words)
    if ints_there != 0:
        iw = device_view[DType.int32](ctx, ints_there, ints)
    elif resume:
        iw = transfer_upload_ptr[DType.int32](ctx, host_ints, ints, ints)
    else:
        iw = ctx.enqueue_create_buffer[DType.int32](ints)
    if not resume and p[IV_STEPS] == 0:  # a solver object keeps the workspace: what no step has written is 0 on every column
        ws.enqueue_fill(Scalar[S.W](0))
    comptime APART = S.W == DType.uint64  # the start is a launch of its own (module note, FLOAT64)
    var start = not resume
    var fresh = True
    var full = False
    comptime if S.ASKS:
        fresh = p[IV_RESUME] != IV_RESUME_ROUND
    comptime if APART and not RESETS:
        if start:
            ctx.enqueue_function[ivp_start_kernel[M, S]](
                dy0.unsafe_ptr(), dprm.unsafe_ptr(), dspec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), Int32(count),
                grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
            start = False
    var running = True
    while running:  # driver-loop: over the launches of at most IV_STEPS steps a state
        comptime if RESETS:
            comptime if APART:  # (the starts after the last launch's resets; a launch of the steps ends at a reset)
                ctx.enqueue_function[hybrid_start_kernel[M, S]](
                    dy0.unsafe_ptr(), dprm.unsafe_ptr(), dspec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(), Int32(count), Int32(1 if start else 0),
                    grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
            ctx.enqueue_function[hybrid_kernel[M, S, not APART]](
                dy0.unsafe_ptr(), dprm.unsafe_ptr(), dspec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(),
                dyev.unsafe_ptr(), drec.unsafe_ptr(), Int32(count), Int32(1 if start else 0), Int32(1 if fresh else 0),
                grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        else:
            ctx.enqueue_function[ivp_kernel[M, S, not APART]](
                dy0.unsafe_ptr(), dprm.unsafe_ptr(), dspec.unsafe_ptr(), ws.unsafe_ptr(), iw.unsafe_ptr(),
                dyev.unsafe_ptr(), drec.unsafe_ptr(), Int32(count), Int32(1 if start else 0), Int32(1 if fresh else 0),
                grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
        comptime if IVP_RUNNING_FOLDED and not S.ASKS:
            var flag = ctx.enqueue_create_buffer[DType.int32](1)
            flag.enqueue_fill(Int32(0))
            ctx.enqueue_function[ivp_running_kernel](iw.unsafe_ptr(), Int32(count), Int32(own), flag.unsafe_ptr(),
                                                     grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
            var told = List[Int32](length=1, fill=Int32(0))
            ctx.enqueue_copy(dst_ptr=told.unsafe_ptr(), src_buf=flag)
            ctx.synchronize()
            _ = flag^  # read by the copy above
            if told[0] != Int32(0):
                start = False
                fresh = False
                continue
        transfer_download_i32_into[_INT_POOL](ctx, iw, ints, host_ints)  # waits for the launch
        start = False
        fresh = False
        running = False
        for t in range(count):  # driver-loop: over the states' status words (what the next launch has to do)
            var state = Int(host_ints[unsafe_offset=t * own + IN_STATE])
            running = running or state == IVP_RUNNING
            full = full or state == IVP_FULL
        comptime if S.ASKS:
            running = False  # (a round is one launch: what still runs asked)
    if (full or p[IV_PAST] != 0) and not held:
        _down_words[S.W](ctx, ws, words, a[4])
    if states > 0 and not y_stays:
        _down_words[S.W](ctx, dyev, states, a[2])
    if rows > 0 and not rec_stays:
        _down_words[S.W](ctx, drec, rows, a[3])
    _ = dy0^
    _ = dprm^
    _ = dspec^
    _ = ws^
    _ = iw^
    _ = dyev^
    _ = drec^
    _ = plan^


def optimize_ivp_device(a: List[Int], p: List[Int]) raises:
    """Operation 6: the integrations by p[IV_METHOD]."""
    var method = p[IV_METHOD]
    if p[IV_WIDE] != 0:  # float64 (lanes S10 and S10c)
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
