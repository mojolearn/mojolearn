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
from autograd.program_optimize import program_optimize, program_optimize_training

#: lane w1176: the default run of a program (`program_place_fixed`) and a fit's step (`keep_training`) read the graph
#: passes' description where the passes rewrite. AN EXPERIMENT, DEFAULT OFF until its A/B on the box (AGENTS.md
#: "Experiments"; docs/apple-fast/EXPERIMENTS.md MOJOLEARN_GRAPH_DEFAULT_PASSES, "written, A/B owed"): without the define
#: both run the program as captured, the statements they ran before this lane, and the passes are `optimize=True`'s
#: alone. The passes leave every word, every gradient's sum and every random stream as they were, which makes this
#: ELIGIBLE in an `identical` build (it takes the define); the measurement decides the default.
comptime GRAPH_DEFAULT_PASSES = is_defined["MOJOLEARN_GRAPH_DEFAULT_PASSES"]()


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

    Lane w1176, WITH -D MOJOLEARN_GRAPH_DEFAULT_PASSES (an experiment, default off; without it this function is the
    statements it was) THE DEFAULT RUN IS THE PASSES' DESCRIPTION WHERE THEY REWRITE. At the same first
    run the graph passes are run over the program, once; where one of them rewrote something, the fixed-shape run reads
    their description from then on (`PreparedInferenceReplay.fixed`; `OpsSession._replay_rewritten`) and the placement
    is that description's. Every pass leaves every word of every output as it was (autograd/program_optimize.mojo: the
    views move no word, a duplicate is computed once, a map before an expansion is the same word, a chain's launch is
    its steps' words), so the run's answer is the captured program's, bit for bit, on every library, and no reference
    moves; what changes is how many launches, stores and loads make it. A program no pass fits runs as it was captured
    and pays one length test a run. `optimize=True` (the prepared run) reads the same description, as before."""
    _keep_owner(s, pi)
    if not s.program_replays[pi][0].placed:
        comptime if GRAPH_DEFAULT_PASSES:
            var optimization = program_optimize(s.programs[pi], True)
            if optimization.rewritten():
                var placed = program_placement(optimization.program)
                var run = RewrittenRun(optimization.program)
                s.program_replays[pi][0].fixed.append(run^)
                s.program_replays[pi][0].placement = placed^
                s.program_replays[pi][0].placed = True
                return
        var made = program_placement(s.programs[pi])
        s.program_replays[pi][0].placement = made^
        s.program_replays[pi][0].placed = True


def keep_training[E: Exec & Movable & Deinitable](mut s: OpsSession[E], pid: Int, parameters: List[Int]) raises:
    """The description a fit of program `pid` that trains `parameters` (handles) replays at every step, looked for once
    per set of trained parameters and kept with the program (lane w1176; `PreparedInferenceReplay.trained`): the graph
    passes kept off every value a gradient may flow through (autograd/program_optimize.mojo
    `program_optimize_training`), so the forward's words, every gradient and every random stream are the captured
    program's. Asked by the fit's entry (autograd/program_entries.mojo), before the fit; the fit reads what is kept
    (autograd/program_runtime.mojo) and never plans. A second fit with the same parameters pays one compare a parameter;
    a fit that trains another set looks again. A handle that is no parameter of the program is left to the fit's own
    refusal: nothing is kept for such a call."""
    comptime if GRAPH_DEFAULT_PASSES:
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
        if not some or s.program_replays[pi][0].trained_with(trainable):
            return
        s.program_replays[pi][0].trained.clear()
        var optimization = program_optimize_training(s.programs[pi], trainable)
        if optimization.rewritten():
            var run = RewrittenRun(optimization.program)
            s.program_replays[pi][0].trained.append(run^)
        s.program_replays[pi][0].trained_for = trainable^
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
