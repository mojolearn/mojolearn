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
    programs, so that the session itself reaches no operation's declaration."""
    _keep_owner(s, pi)
    if not s.program_replays[pi][0].placed:
        var made = program_placement(s.programs[pi])
        s.program_replays[pi][0].placement = made^
        s.program_replays[pi][0].placed = True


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
