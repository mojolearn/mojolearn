# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Typed entries behind program_pyapi.mojo: captured-program execution
# (uploads, the replay, host results and the optional profile counters) and
# the native-options fit's parameter selection. The Python door converts
# arguments and builds results only.
from std.time import perf_counter_ns
from sequence.exec_trait import Exec
from sequence.execution_profile import ExecutionProfile
from sequence.ops import FP
from core.cast_in import CastIn
from autograd.rankn import ShapeN
from autograd.tape import Tape
from autograd.cast_ops import upload_cast, upload_cast_i32
from autograd.ops_api import OpsSession, ops_session, OPS_DEVICE
from autograd.program import OpsProgram, PROGRAM_IN_IDS
from autograd.program_inference_metadata import ProgramOptimization, ProgramPlan
from autograd.program_io import HostArray, ProgramInput
from autograd.program_kept import keep_plan, keep_training, replay_kept
from autograd.program_kept import conditional_fit_refused, fit_refused, plan_refused  # lane w1390, audit w1399
from autograd.program_output_copy import program_outputs_copy
from autograd.program_tools import ProgramTrace
from autograd.program_optimize import _header
from autograd.program_runtime import parameter_buffers, train_program_control, train_program_source
from autograd.program_runtime import train_program_scaled  # lane mixed-precision2
from autograd.program_runtime import train_program_extras, FitExtras  # scvi-2
from autograd.batch_source import BatchSource, batch_source_saved, batch_source_shape


struct ProgramExecPlan(Movable):
    """What a call needs of the program before it runs it: its inputs, parameters and outputs (`program`: the head of the
    description; with `profile` the whole of it, whose nodes the report names), and which kept plan the run takes. The
    plan itself stays with the session (lane w1130; autograd/program_kept.mojo)."""
    var program: OpsProgram
    #: `profile` alone: the original node of each executed one (`source_nodes`)
    var optimization: ProgramOptimization
    var original_nodes: Int
    var pid: Int
    var optimize: Bool
    #: how many plans this program has had made in its life (Program.profile's "plans_built")
    var plans_built: Int

    def __init__(out self, var program: OpsProgram, var optimization: ProgramOptimization, original_nodes: Int,
                 pid: Int, optimize: Bool, plans_built: Int):
        self.program = program^
        self.optimization = optimization^
        self.original_nodes = original_nodes
        self.pid = pid
        self.optimize = optimize
        self.plans_built = plans_built


struct ProgramExecResult(Movable):
    var outputs: List[HostArray]
    var executor: ExecutionProfile
    var upload_bytes: Int
    var input_bytes: Int
    var download_bytes: Int
    var parameter_bytes: Int
    var upload_ns: Int
    var download_ns: Int

    def __init__(out self, var executor: ExecutionProfile):
        self.outputs = List[HostArray]()
        self.executor = executor^
        self.upload_bytes = 0
        self.input_bytes = 0
        self.download_bytes = 0
        self.parameter_bytes = 0
        self.upload_ns = 0
        self.download_ns = 0


def program_execute_prepare[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, owner_sid: Int, optimize: Bool, profile: Bool,
) raises -> ProgramExecPlan:
    if owner_sid != sid:
        raise Error("program must be a Program of this session")
    var s = ops_session[E, KIND](sid)
    var pi = s[]._program_index(pid)
    if s[].tape.is_recording():
        raise Error("program execution requires an inference session")
    # lane w1130: the plan (the passes' description, its replay inventory, its placement) is made at the program's first
    # run of this form and kept; before, every call copied the description and ran the passes over it again
    keep_plan(s[], pi, optimize)
    var original_nodes = s[].programs[pi].n_nodes()
    var plans_built = s[].program_replays[pi][0].plans_built
    var optimization = ProgramOptimization(OpsProgram())
    var p: OpsProgram
    if profile:
        var kept = s[].program_replays[pi][0].take_plan(optimize)
        optimization.source_nodes = kept.optimization.source_nodes.copy()
        p = kept.optimization.program.copy()
        s[].program_replays[pi][0].give_plan(optimize, kept^)
    else:
        p = _header(s[].programs[pi])
    return ProgramExecPlan(p^, optimization^, original_nodes, pid, optimize, plans_built)


def program_execute_run[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, plan: ProgramExecPlan, var inputs: List[ProgramInput], profile: Bool,
) raises -> ProgramExecResult:
    """Upload `inputs`, replay the prepared program without recording and
    download every output to the host. With `profile`, the executor profile
    and the byte and time counters are filled; the per-node rows stay in
    the session's program_trace. The program's kept plan is lent to the run
    and given back on every way out."""
    var s = ops_session[E, KIND](sid)
    var pi = s[]._program_index(plan.pid)
    keep_plan(s[], pi, plan.optimize)  # (there since `program_execute_prepare`: two tests)
    var kept = s[].program_replays[pi][0].take_plan(plan.optimize)
    try:
        return _run_kept[E, KIND](s, kept, inputs^, profile)
    finally:
        s[].program_replays[pi][0].give_plan(plan.optimize, kept^)


def _run_kept[E: Exec & Movable & Deinitable, KIND: Int](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], mut kept: ProgramPlan, var inputs: List[ProgramInput], profile: Bool,
) raises -> ProgramExecResult:
    """`program_execute_run` on the program's plan."""
    ref p = kept.optimization.program
    # Validate every descriptor and parameter before allocation. Earlier
    # dynamic replay leaked input buffers on a later input/parameter error.
    var params = parameter_buffers(s[], p)
    comptime if E.IS_DEVICE:
        if kept.refusal.byte_length() > 0:
            # lane w1390: the device cannot hold this plan at the captured shapes (words made once, with the plan): a
            # run at those shapes is refused here, before its first upload. One length test a run that is not refused
            var asked = List[ShapeN](capacity=len(inputs))
            for k in range(len(inputs)):  # small-loop(a program's inputs: a handful; a refused plan's run alone)
                asked.append(inputs[k].shape)
            plan_refused(kept, asked)
    s[]._code_check()  # lane w1130a: the losses of the session's own graph are searched on its own tape, which steps aside below
    var buffers = List[FP]()
    var shapes = List[ShapeN]()
    var upload_bytes = 0
    var input_bytes = 0
    var parameter_bytes = 0
    for j in range(len(p.param_shapes)):  # driver-loop: over parameter storage accounting
        parameter_bytes += p.param_shapes[j].count() * 4
    s[].program_trace = ProgramTrace()
    s[].program_trace.enabled = profile
    if profile:
        try:
            s[].ex.execution_profile_begin()
        except error:
            s[].program_trace.enabled = False
            raise error
    var started = Int(perf_counter_ns())
    var upload_ns = 0
    var held = Tape()
    swap(held, s[].prog_tape)
    swap(held, s[].tape)
    var temps = List[Int]()
    var phs = List[Int]()
    var outputs = List[HostArray]()
    var download_bytes = 0
    var download_ns = 0
    try:
        s[].tape.no_grad()
        s[].tape.reset()
        # lane w1122 (the planner's inventory, A3): THE INPUTS LIE IN THE SCRATCH TAPE'S STORAGE, which the session
        # keeps from run to run (`Tape.reserve`, as `OpsSession._replay` reserves the fixed-shape run's): a run of a
        # program that ran before allocates nothing on the executor. Before, every run allocated one buffer an input
        # (zero-filled by a launch of its own, then written whole by the upload) and freed it at its end. Every word
        # of a reserved input is written by its upload or its cast before a node reads it, so the kept storage's old
        # words are never read. The inputs take the tape's first slots, as the fixed-shape run's do.
        for k in range(len(inputs)):  # driver-loop: over native uploads
            var sh = inputs[k].shape
            var buf = s[].tape.reserve(s[].ex, max(sh.count(), 1))
            buffers.append(buf)
            shapes.append(sh)
            input_bytes += sh.count() * 4
            upload_bytes += sh.count() * inputs[k].src.itemsize
            if p.in_kinds[k] == PROGRAM_IN_IDS:
                upload_cast_i32(s[].ex, buf, inputs[k].src, "program ids")
            else:
                upload_cast(s[].ex, buf, inputs[k].src)
        if profile:
            s[].ex.sync()
        upload_ns = Int(perf_counter_ns()) - started
        var outs = replay_kept(s[], kept, buffers, shapes, params, temps, phs)
        started = Int(perf_counter_ns())
        # lane w1122 (the planner's inventory, A2): every output's private host array is made and its value
        # materialized first, then the copies are queued together and the run waits ONCE for all of them
        # (autograd/program_output_copy.mojo `program_outputs_copy`); before, one wait an output. The arrays are in
        # `outputs` (a List's words do not move with it), which lives past the copies on every way out.
        var landed = List[FP](capacity=len(outs))
        var sources = List[FP](capacity=len(outs))
        var counts = List[Int](capacity=len(outs))
        for k in range(len(outs)):  # driver-loop: over returned arrays
            # Same handle validation/value materialization as download. No public owner is exposed early.
            var slot = s[]._slot(outs[k])
            var sh = s[].shapes[slot]
            var a = HostArray(sh)
            a.int_words = s[].int_words[slot]  # lane w878: an output of int32 words is answered as int32
            var count = s[].rows[slot] * s[].cols[slot]
            landed.append(FP(unsafe_from_address=Int(a.data.unsafe_ptr())))
            if count > 0:  # (0: a function's empty answer, which no executor buffer holds)
                sources.append(s[].tape.value_of(s[].ex, s[].tensors[slot]))
            else:
                sources.append(landed[k])  # (unread: its count is 0)
            counts.append(count)
            download_bytes += sh.count() * 4
            outputs.append(a^)
        program_outputs_copy[E, KIND == OPS_DEVICE](s[].ex, landed, sources, counts)
        _ = len(outputs)  # the copies wrote these arrays through their addresses (AGENTS.md part 6)
        # lane w1130a: THE CLASS LOSSES' CODES, as `OpsSession.download` checks them after its wait (one length test where
        # no class loss ran). This run never did: a code outside the classes answered a NaN, and the session refused the
        # next thing read back from it, whatever that was. The codes are held to here (op_declared.mojo OPL_KEEPS)
        s[]._code_check()
        download_ns = Int(perf_counter_ns()) - started
    except err:
        # (the inputs are the scratch tape's: nothing of the run is freed here, on this way out or the other)
        s[].program_trace.enabled = False
        s[]._drop_temps(temps)
        kept.placement.finish(s[].tape)
        swap(held, s[].tape)
        swap(held, s[].prog_tape)
        if profile:
            _ = s[].ex.execution_profile_end()
        raise err
    _ = inputs^  # raw addresses erase origins; retain scalar sequence owners through upload
    s[].program_trace.enabled = False
    s[]._drop_temps(temps)
    kept.placement.finish(s[].tape)
    swap(held, s[].tape)
    swap(held, s[].prog_tape)
    var executor = ExecutionProfile()
    if profile:
        executor = s[].ex.execution_profile_end()
    var result = ProgramExecResult(executor^)
    result.outputs = outputs^
    result.upload_bytes = upload_bytes
    result.input_bytes = input_bytes
    result.download_bytes = download_bytes
    result.parameter_bytes = parameter_bytes
    result.upload_ns = upload_ns
    result.download_ns = download_ns
    return result^


def program_fit_parameters[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, otherwise_id: Int, explicit: Bool, selected: List[Int],
) raises -> List[Int]:
    """The parameters a native-options fit trains: the program's, joined
    with the default branch's when `otherwise_id` > 0, or exactly
    `selected` when `explicit`."""
    var s = ops_session[E, KIND](sid)
    var p = s[].program(pid)
    var params = p.params.copy()
    if otherwise_id > 0:
        var other = s[].program(otherwise_id)
        for k in range(len(other.params)):  # driver-loop: over default branch parameter union
            var found = False
            for j in range(len(params)):  # driver-loop: over shared parameter identity
                found = found or params[j] == other.params[k]
            if not found:
                params.append(other.params[k])
    if explicit:
        params = selected.copy()
    else:
        # lane x1: carried state is never a default training parameter
        var weights = List[Int]()
        for k in range(len(params)):  # driver-loop: over the default parameters, dropping carried state
            if not s[].is_state(params[k]):
                weights.append(params[k])
        params = weights^
    return params^


def program_fit_native[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, var owners: List[ProgramInput], var target_owners: List[ProgramInput],
    kind: Int, delta: Float32, opt: Int, params: List[Int], count: Int, batch: Int, shuffle: Bool,
    seed_word: UInt64, curve: FP, condition_id: Int, otherwise_id: Int,
    tol: Float32 = Float32(0.0), n_iter_no_change: Int = 0, scaler_address: Int = 0, period: Int = 0,
    array_first: Int = 0, recompute_every: Int = -1,
) raises -> Tuple[Int, Int, Int]:
    """Train program `pid` over the converted inputs (and targets, unless
    kind is 0, loss='output'); the loss curve goes to `curve`. With
    `n_iter_no_change` > 0 training stops early by scikit-learn SGD's rule
    (`tol`). Returns the branch counts of a conditional program and the
    epochs run. Lane mixed-precision2: `scaler_address` (not 0) is an enabled
    GradScaler's state: the loop's SCALED instance (train_program_scaled).
    Lane driver-gaps: `period` (a ProgramFitPeriod address, autograd/program_runtime.mojo) and `array_first` (THE
    ARRAY POSITION a resumed fit starts at), as train_program_control's."""
    var srcs = List[CastIn]()
    var shapes = List[ShapeN]()
    for k in range(len(owners)):  # driver-loop: over borrowed input descriptors
        srcs.append(owners[k].src)
        shapes.append(owners[k].shape)
    var target = CastIn.f32_c(0, 1, 1)
    if kind != 0:
        target = target_owners[0].src
    var s = ops_session[E, KIND](sid)
    # lane w1176: the description the fit's steps replay (the graph passes, off every gradient's way), looked for once
    # per set of trained parameters and kept with the program; the fit reads it and plans nothing
    # Lane w1223: `recompute_every` (Program.fit's; -1: not asked) goes to the description's maker and no further: the
    # fit reads what is kept.
    if condition_id == 0 and otherwise_id == 0:
        keep_training(s[], pid, params, recompute_every)
        comptime if E.IS_DEVICE:
            fit_refused(s[], pid, shapes, batch)  # lane w1390: a step the device cannot hold (one length test a fit)
    elif recompute_every >= 0:
        raise Error("ValueError: Program.fit: recompute_every does not apply to a fit with a condition (its three "
                    + "programs are replayed as captured); leave it out")
    else:
        comptime if E.IS_DEVICE:
            conditional_fit_refused(s[], pid, condition_id, otherwise_id, params, shapes, batch)  # audit w1399: once a fit
    if scaler_address != 0:
        var scaled = train_program_scaled(s[], pid, srcs, shapes, target, kind, delta, opt, params, count, batch,
                                          shuffle, seed_word, curve, scaler_address, tol, n_iter_no_change, period,
                                          array_first)
        _ = owners^
        _ = target_owners^
        return scaled
    var branches = train_program_control(s[], pid, srcs, shapes, target, kind, delta,
                                        opt, params, count, batch, shuffle, seed_word, curve,
                                        condition_id, otherwise_id, tol, n_iter_no_change, 0, List[Int](), 0, False,
                                        period, array_first)
    _ = owners^
    _ = target_owners^
    return branches


def program_fit_extras[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, var owners: List[ProgramInput], var target_owners: List[ProgramInput],
    var val_owners: List[ProgramInput], var val_target_owners: List[ProgramInput],
    kind: Int, delta: Float32, opt: Int, params: List[Int], count: Int, batch: Int, shuffle: Bool,
    seed_word: UInt64, curve: FP, tol: Float32, n_iter_no_change: Int, mut extras: FitExtras,
    scaler_address: Int = 0, recompute_every: Int = -1,
) raises -> Tuple[Int, Int, Int]:
    """Program.fit with schedule= and / or validation= (lane scvi-2): `program_fit_native` with the held-out
    arrays converted into `extras` (autograd/program_runtime.mojo FitExtras) and Program.fit's EXTRAS instance.
    Fits without those keywords never reach this entry. Lane w1065: `scaler_address` as program_fit_native's."""
    var srcs = List[CastIn]()
    var shapes = List[ShapeN]()
    for k in range(len(owners)):  # driver-loop: over borrowed input descriptors
        srcs.append(owners[k].src)
        shapes.append(owners[k].shape)
    for k in range(len(val_owners)):  # driver-loop: over borrowed held-out descriptors
        extras.val_srcs.append(val_owners[k].src)
        extras.val_shapes.append(val_owners[k].shape)
    var target = CastIn.f32_c(0, 1, 1)
    if kind != 0:
        target = target_owners[0].src
        if len(val_target_owners) > 0:
            extras.val_target = val_target_owners[0].src
    var s = ops_session[E, KIND](sid)
    keep_training(s[], pid, params, recompute_every)  # lane w1176: the steps' description, as program_fit_native's
    comptime if E.IS_DEVICE:
        fit_refused(s[], pid, shapes, batch)  # lane w1390: a step the device cannot hold (one length test a fit)
    var ran = train_program_extras(s[], pid, srcs, shapes, target, kind, delta, opt, params, count, batch, shuffle,
                                   seed_word, curve, tol, n_iter_no_change, extras, scaler_address=scaler_address)
    _ = owners^
    _ = target_owners^
    _ = val_owners^
    _ = val_target_owners^
    return ran


struct ProgramSourceFit(Movable):
    """program_fit_source's answer: the branch counts and epochs run (as program_fit_native's) and the source's
    position after the fit, the one a checkpoint records (autograd/batch_source.mojo THE POSITION)."""
    var branches: Tuple[Int, Int, Int]
    var epoch: Int
    var consumed: Int
    var fingerprint: UInt64

    def __init__(out self, branches: Tuple[Int, Int, Int], epoch: Int, consumed: Int, fingerprint: UInt64):
        self.branches = branches
        self.epoch = epoch
        self.consumed = consumed
        self.fingerprint = fingerprint


def program_fit_source[E: Exec & Movable & Deinitable, KIND: Int](
    sid: Int, pid: Int, mut src: BatchSource, kind: Int, delta: Float32, opt: Int, params: List[Int],
    count: Int, max_steps: Int, curve: FP, condition_id: Int, otherwise_id: Int, scaler_address: Int = 0,
    recompute_every: Int = -1,
) raises -> ProgramSourceFit:
    """Train program `pid` on the batches of the opened source `src` from its consumed position (lane
    batch-source). The caller owns the source and keeps it open across calls (the handle's native owner, lane
    fr2-followups: autograd/batch_source.mojo THE OWNER), so a call costs O(its batches), never a reopen.
    Returns the counts and the consumed position. Lane w1065: `scaler_address` as program_fit_native's."""
    var s = ops_session[E, KIND](sid)
    if condition_id == 0 and otherwise_id == 0:
        keep_training(s[], pid, params, recompute_every)  # lane w1176: the steps' description, as program_fit_native's
    comptime if E.IS_DEVICE:
        # audit w1399: a step of the source's longest batch that the device cannot hold, before the source is read (as an
        # array fit's; a few shape words once a fit)
        var longest = List[ShapeN]()
        for k in range(len(src.spec.inputs)):  # small-loop(a program's inputs: a handful)
            longest.append(batch_source_shape(src, src.spec.inputs[k], min(src.n, src.spec.batch), src.max_len))
        if condition_id == 0 and otherwise_id == 0:
            fit_refused(s[], pid, longest, src.spec.batch)
        else:
            conditional_fit_refused(s[], pid, condition_id, otherwise_id, params, longest, src.spec.batch)
    var branches = train_program_source(s[], pid, src, kind, delta, opt, params, count, max_steps, curve,
                                        condition_id, otherwise_id, scaler_address)
    var at = batch_source_saved[E.IS_DEVICE](src)
    return ProgramSourceFit(branches, at[0], at[1], src.fingerprint)
