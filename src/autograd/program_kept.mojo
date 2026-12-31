# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Lane w1130 (2026-12-30): the plans a session keeps of its programs, and the inference replay that runs on one.
#
# WHERE THEY ARE KEPT: in the program's owner in `OpsSession.program_replays` (autograd/program_inference_metadata.mojo,
# whose note says what a plan is made from and that `program_free` is what drops it). WHO ASKS: the prepared run
# (autograd/program_entries.mojo: optimize, dynamic shapes, profile, a save's report), the run on the caller's device
# arrays (autograd/program_device_execution.mojo) and the control flow (autograd/program_control.mojo, the optimized
# description alone). Before, each of those calls copied the program's description, ran the graph passes and built the
# replay's inventory again.
from sequence.exec_trait import Exec
from sequence.ops import FP
from autograd.ops_api import OpsSession, _SLOT_BITS, _SLOT_MASK
from autograd.program import OpsProgram, PROGRAM_IN_IDS
from autograd.program_inference_metadata import PreparedInferenceReplay, ProgramPlan
from autograd.program_optimize import program_placement, program_plan
from autograd.rankn import ShapeN
# lane w1176: the default run's and the training step's descriptions
from std.sys.compile import is_defined
from autograd.program_inference_metadata import RewrittenRun
from autograd.program_inference_metadata import ProgramOptimization
from autograd.program_optimize import program_optimize, program_optimize_training, program_without_repeats
# lane w1200: the memory plan of a training step (lane w1218: from the one record of the step's description)
from autograd.program_optimize import step_record, step_placement_of
from autograd.program_step_record import GRAPH_STEP_PLACEMENT
# lane w1200b: automatic checkpointing of a training step
from autograd.program_step_record import GRAPH_STEP_CHECKPOINT
from autograd.program_checkpoint import checkpoint_description
# lane w1200b: the constants of a fit
from autograd.program_fold import GRAPH_CONSTANT_FOLD, FOLD_KEPT
from autograd.program_optimize import fold_nodes_of

#: lane w1176a, THE DEFAULT: a fit's step (`keep_training`) computes a repeated operation once, off the gradient's way
#: (autograd/program_optimize.mojo `program_without_repeats`, which states why that only removes work: the operations
#: left are the captured ones, unchanged, in their order, and none is added; the walk that finds them runs once a set of
#: trained parameters). `-D MOJOLEARN_GRAPH_DUPLICATES_OFF=1`: the step runs as captured. (The default RUN's part: below.)
comptime GRAPH_DUPLICATES = not is_defined["MOJOLEARN_GRAPH_DUPLICATES_OFF"]()
#: THE DEFAULT RUN'S PART (lane w1176a made it the default; lane w1200 an experiment again, because the reserved bytes
#: of a placed run were not proved to be no more than the captured run's: ~/mojolearn-evidence/w1200/proofs.md part D).
#: DEFAULT ON BY JUDGMENT (Fable, lane w1223, 2026-12-31; AGENTS.md "Fable judges the optimizer's switches"; no A/B
#: owed): `-D MOJOLEARN_GRAPH_RUN_DUPLICATES_OFF=1` ends it. THE REASONING. The pass removes a launch and a value and
#: adds none: what is proved (part D) is that at every operation the merged run HOLDS a subset of the values the
#: captured run held there, one for one and of the same shapes. What is not proved is a property of the slots, not of
#: the pass: a slot keeps the size of the largest value it ever carried, and which slot a value takes follows the order
#: of the hand-backs, which ANY change of a program moves in either direction. That reserve is bounded by the sum of
#: the merged run's values, which is less than the sum of the captured run's (the bound the placement itself has), so
#: the doubt is "a slot assignment may come out a little worse or a little better", for a run that does strictly
#: less work and holds strictly fewer values. No machine run decides that for programs in general, and nothing of it is
#: a reason to compute one value twice. With GRAPH_DEFAULT_PASSES (below) this switch is moot: the passes hold the merge.
comptime GRAPH_RUN_DUPLICATES = not is_defined["MOJOLEARN_GRAPH_RUN_DUPLICATES_OFF"]()
#: lane w1176a, THE DEFAULT: a fit's step reads the description kept for its set of trained parameters. Keeping it only
#: removes work: a fit makes none where one is kept, and none is made in a step; without a rewrite the fit runs the
#: captured program behind two length tests. `-D MOJOLEARN_GRAPH_STEP_DESCRIPTION_OFF=1`: a fit replays the program as
#: captured, whatever the passes would do.
comptime GRAPH_STEP_DESCRIPTION = not is_defined["MOJOLEARN_GRAPH_STEP_DESCRIPTION_OFF"]()
#: lane w1176: the default run and a fit's step read what EVERY graph pass leaves, the ones that exchange operations for
#: others included (composed views, maps before expansions; chains and the linear layer where their own switches are
#: on). The passes leave every word, every gradient's sum and every random stream as they were.
#: DEFAULT ON BY JUDGMENT (Fable, lane w1223, 2026-12-31; no A/B owed): `-D MOJOLEARN_GRAPH_DEFAULT_PASSES_OFF=1` ends
#: it (the passes are then `optimize=True`'s alone, and the default is the duplicate pass). THE REASONING, pass by pass
#: (autograd/program_optimize.mojo `_passes`), each read through:
#:   reshapes of reshapes   one view node for two, where the inner one is read by the outer alone (`_views`: the lane
#:                          added that condition; a reshape of a view may COPY, autograd/tape.mojo `_reshape_copies`,
#:                          and with a second reader of the inner one the composed form could copy twice where the
#:                          captured form copied once). With it: the same copy or one fewer, one node fewer.
#:   composed permutations  one pending view for two: one fill where there were two, or the same one (the inner one
#:                          kept for another reader is filled as it was).
#:   dead intermediates     removes what the two above left unread, nothing else.
#:   maps before expansions the same scalar function on FEWER words (the pass's own cost rule: only where the expansion
#:                          has more elements than its source), then the expansion it had.
#:   duplicates             GRAPH_RUN_DUPLICATES above.
#: Every one removes work or does the same operations on fewer elements; none depends on a size beyond that rule, a
#: vendor or a device. The planning is once a program (`program_place_fixed`) and once a set of trained parameters
#: (`keep_training`); a program no pass fits pays one length test a run, as it did. The one measurement on record
#: (docs/apple-fast/EXPERIMENTS.md "Graph optimizer default candidate", 2026-10-21, AMD: 1.018 and 1.006, "no gain") timed
#: the form that copied the description and ran the passes again at EVERY call; lane w1130 keeps the plan, so that
#: cost is gone, and a pass that removes launches cannot then be the slower arm.
comptime GRAPH_DEFAULT_PASSES = not is_defined["MOJOLEARN_GRAPH_DEFAULT_PASSES_OFF"]()


def _default_passes(p: OpsProgram, trainable: List[Bool]) -> ProgramOptimization:
    """The description of `p`'s default run (`trainable` empty) or of the step of a fit that trains `trainable`."""
    comptime if GRAPH_DEFAULT_PASSES:
        if len(trainable) == 0:
            return program_optimize(p, True)
        return program_optimize_training(p, trainable)
    else:
        return program_without_repeats(p, trainable)


def _keep_owner[E: Exec & Movable & Deinitable](mut s: OpsSession[E], pi: Int):
    """The owner of what is kept of program `pi` (an index), made at the program's first run of any form."""
    if len(s.program_replays[pi]) == 0:
        var owner = PreparedInferenceReplay(s.programs[pi], _SLOT_BITS, _SLOT_MASK)
        s.program_replays[pi].append(owner^)


def keep_plan[E: Exec & Movable & Deinitable](mut s: OpsSession[E], pi: Int, optimize: Bool):
    """Program `pi`'s plan of the form asked, made if there is none. Two tests at every run but the first."""
    _keep_owner(s, pi)
    if not s.program_replays[pi][0].has_plan(optimize):
        var made = program_plan(s.programs[pi], optimize)
        s.program_replays[pi][0].plans_built += 1
        s.program_replays[pi][0].give_plan(optimize, made^)


def program_place_fixed[E: Exec & Movable & Deinitable](mut s: OpsSession[E], pi: Int):
    """The placement of program `pi`'s fixed-shape run (`OpsSession.run_program`), made once. Asked by the unit that runs
    programs, so that the session itself reaches no graph pass.

    Lane w1176: at the same first run the program's repeated operations are looked for, once (GRAPH_RUN_DUPLICATES, an
    experiment, default off since lane w1200: without it and without the next define the run is the program as captured; with
    -D MOJOLEARN_GRAPH_DEFAULT_PASSES every graph pass is run). Where something was rewritten, the fixed-shape run reads
    that description from then on (`PreparedInferenceReplay.fixed`; `OpsSession._replay_rewritten`) and the placement is
    that description's. Every pass leaves every word of every output as it was (autograd/program_optimize.mojo: a
    duplicate is computed once, the views move no word, a map before an expansion is the same word, a chain's launch is
    its steps' words), so the run's answer is the captured program's, bit for bit, on every library, and no reference
    moves. A program without a repeated operation runs as it was captured and pays one length test a run."""
    _keep_owner(s, pi)
    if not s.program_replays[pi][0].placed:
        comptime if GRAPH_DEFAULT_PASSES or GRAPH_RUN_DUPLICATES:
            var optimization = _default_passes(s.programs[pi], List[Bool]())
            if optimization.rewritten():
                var placed = program_placement(optimization.program)
                var run = RewrittenRun(optimization)
                s.program_replays[pi][0].fixed.append(run^)
                s.program_replays[pi][0].placement = placed^
                s.program_replays[pi][0].placed = True
                return
        var made = program_placement(s.programs[pi])
        s.program_replays[pi][0].placement = made^
        s.program_replays[pi][0].placed = True


def keep_training[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], pid: Int, parameters: List[Int], recompute_every: Int = -1,
) raises:
    """The description a fit of program `pid` that trains `parameters` (handles) replays at every step, looked for once
    per set of trained parameters and kept with the program (lane w1176; `PreparedInferenceReplay.trained`): the program
    without its repeated operations, or, with the experiment's define, as every graph pass leaves it, in both forms off
    every value a gradient may flow through (autograd/program_optimize.mojo `_held_values`), so the forward's words, every gradient and every random stream are the captured
    program's. Asked by the fit's entry (autograd/program_entries.mojo), before the fit; the fit reads what is kept
    (autograd/program_runtime.mojo) and never plans. A second fit with the same parameters pays one compare a parameter;
    a fit that trains another set looks again. A handle that is no parameter of the program is left to the fit's own
    refusal: nothing is kept for such a call."""
    # Lane w1200: with -D MOJOLEARN_GRAPH_STEP_PLACEMENT the step's MEMORY PLAN is made here too, at the same moment and
    # for the same set, of the description the step will replay (the rewritten one, or the program as captured):
    # `PreparedInferenceReplay.step_plan`, dropped and made again with the description.
    # Lane w1200b: with -D MOJOLEARN_GRAPH_STEP_CHECKPOINT the step's description, as the passes above left it (or the
    # program as captured), has its checkpointed segments made nodes (autograd/program_checkpoint.mojo), LAST of the
    # passes (a chain node is never inside a segment: it declares nothing repeatable, and a segment's nested runner has
    # no chain branch: a run of members is cut at one). The memory plan is then made of that description.
    # Lane w1218, ONE RECORD: the step record of the description the step replays is made ONCE here, after every
    # rewrite, and the memory plan and the fit's constants both read it (autograd/program_optimize.mojo, THE ORDER OF
    # THE PASSES, rows 10 to 12): each made its own before.
    # Lane w1223, `recompute_every` (Program.fit's parameter; -1: the fit did not ask): the segments are made ONLY for a
    # fit that asks (0: the count rule; k: the caller's stride: `checkpoint_segments`), and the stride is a part of the
    # kept description's key (`trained_stride`): the same parameters with another stride are another description. A
    # fit that does not ask pays the one compare of that word, where it compared the trained set.
    comptime if not GRAPH_STEP_CHECKPOINT:
        if recompute_every >= 0:
            raise Error("ValueError: Program.fit: recompute_every is not in this library (it was built with "
                        + "MOJOLEARN_GRAPH_STEP_CHECKPOINT_OFF); leave it out, and every activation is kept")
    comptime if (GRAPH_STEP_PLACEMENT or GRAPH_STEP_CHECKPOINT or GRAPH_CONSTANT_FOLD
                 or (GRAPH_STEP_DESCRIPTION and (GRAPH_DEFAULT_PASSES or GRAPH_DUPLICATES))):
        var pi = s._program_index(pid)
        _keep_owner(s, pi)
        var count = len(s.programs[pi].params)
        var trainable = List[Bool](length=count, fill=False)
        var some = False
        for i in range(len(parameters)):  # driver-loop: over the fit's trained parameters, once a fit
            var found = False
            for j in range(count):  # driver-loop: over the program's parameters
                if parameters[i] == s.programs[pi].params[j]:
                    trainable[j] = True
                    found = True
                    some = True
            if not found:
                return
        if not some:
            return
        if (s.program_replays[pi][0].trained_with(trainable)
                and s.program_replays[pi][0].trained_stride == recompute_every):
            return
        s.program_replays[pi][0].trained.clear()
        s.program_replays[pi][0].step_plan.clear()
        s.program_replays[pi][0].step_fold.clear()
        comptime if GRAPH_STEP_DESCRIPTION and (GRAPH_DEFAULT_PASSES or GRAPH_DUPLICATES):
            var optimization = _default_passes(s.programs[pi], trainable)
            comptime if GRAPH_STEP_CHECKPOINT:
                if recompute_every >= 0:
                    checkpoint_description(optimization, trainable, recompute_every)
            if optimization.rewritten():
                var run = RewrittenRun(optimization)
                s.program_replays[pi][0].trained.append(run^)
        elif GRAPH_STEP_CHECKPOINT:
            if recompute_every >= 0:
                var captured = ProgramOptimization(s.programs[pi])
                checkpoint_description(captured, trainable, recompute_every)
                if captured.rewritten():
                    var run = RewrittenRun(captured)
                    s.program_replays[pi][0].trained.append(run^)
        comptime if GRAPH_STEP_PLACEMENT or GRAPH_CONSTANT_FOLD:
            # THE ONE RECORD of the description the step replays (the rewritten one, or the program as captured), made
            # after every rewrite above; `trainable` holds one Bool a parameter. Once a set of trained parameters.
            var replayed = s.programs[pi].copy()
            if len(s.program_replays[pi][0].trained) > 0:
                replayed = s.program_replays[pi][0].trained[0].program.copy()
            var record = step_record(replayed, trainable)
            comptime if GRAPH_STEP_PLACEMENT:
                var plan = step_placement_of(replayed, record)
                if plan.places():
                    s.program_replays[pi][0].step_plan.append(plan^)
            comptime if GRAPH_CONSTANT_FOLD:
                # lane w1200b: the fit's constants, of the description the step replays, for a fit without a schedule
                # (autograd/program_fold.mojo); kept only where a constant is read by a node that is not
                var folds = fold_nodes_of(replayed, record, -1)
                var keeps = False
                for k in range(len(folds)):  # driver-loop: over the description's nodes, once a set of trained parameters
                    if folds[k] == FOLD_KEPT:
                        keeps = True
                if keeps:
                    s.program_replays[pi][0].step_fold = folds^
        s.program_replays[pi][0].trained_for = trainable^
        s.program_replays[pi][0].trained_stride = recompute_every
        s.program_replays[pi][0].trained_made = True
    return


def program_optimized[E: Exec & Movable & Deinitable](mut s: OpsSession[E], pid: Int) raises -> OpsProgram:
    """A copy of program `pid`'s description as the graph passes leave it, from its kept plan."""
    var pi = s._program_index(pid)
    keep_plan(s, pi, True)
    return s.program_replays[pi][0].optimized[0].optimization.program.copy()


def _replay_nodes[E: Exec & Movable & Deinitable, placed: Bool](
    mut s: OpsSession[E], mut kept: ProgramPlan, mut temps: List[Int], phs: List[Int],
) raises:
    """The program's nodes, in their order; with `placed`, each hands back the storage of the values that die at it."""
    ref p = kept.optimization.program
    for k in range(p.n_nodes()):  # driver-loop: over captured operations
        kept.replay.handles.clear()
        for j in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over node arguments
            var rf = p.args[j]
            kept.replay.handles.append(phs[-rf - 1] if rf < 0 else kept.replay.values[rf])
        var h = s._program_op(k, p.code[k], kept.replay.handles, kept.replay.nodes[k].ints, kept.replay.nodes[k].fs)
        temps.append(h)
        kept.replay.values.append(h)
        comptime if placed:
            kept.placement.ran(s.tape, k, p.n_in + k)


def replay_kept[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], mut kept: ProgramPlan, inputs: List[FP], shapes: List[ShapeN], params: List[FP],
    mut temps: List[Int], mut phs: List[Int],
) raises -> List[Int]:
    """The program's outputs (handles on the session's tape in use) from `inputs`, buffers in the tape's first slots:
    autograd/program_runtime.mojo `replay_values_prepared` for inference, with the plan's placement. Loops of their own
    because the training replay runs once a minibatch and pays for no placement (a recorded value lives to the backward);
    here no parameter is trained and no random key moves, so neither is asked a node. The caller finishes the placement
    (`SlotPlacement.finish`) once it has read the outputs, on every way out."""
    kept.replay.values.clear()
    ref p = kept.optimization.program
    for j in range(len(inputs)):  # driver-loop: over program inputs
        var h = s._leaf(inputs[j], shapes[j], p.in_kinds[j] == PROGRAM_IN_IDS)
        temps.append(h)
        kept.replay.values.append(h)
    for j in range(len(params)):  # driver-loop: over program parameters
        var t = s.tape.variable_nd(s.ex, params[j], p.param_shapes[j], False)
        var h = s._add(t, 0, False, 0)
        s.int_words[s._slot(h)] = s.int_words[s._slot(p.params[j])]
        temps.append(h)
        phs.append(h)
    if kept.placement.places():  # (once a run: a program that hands nothing back asks nothing a node)
        kept.placement.begin(s.tape, inputs)
        _replay_nodes[E, True](s, kept, temps, phs)
    else:
        _replay_nodes[E, False](s, kept, temps, phs)
    var outputs = List[Int](capacity=len(p.outs))
    for j in range(len(p.outs)):  # driver-loop: over program outputs
        var rf = p.outs[j]
        outputs.append(phs[-rf - 1] if rf < 0 else kept.replay.values[rf])
    return outputs^
