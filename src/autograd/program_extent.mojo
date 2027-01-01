# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEMORY PLAN WITH THE VALUES' EXTENTS (lane w1390): what a plan can say once the shapes of a program's values are
known, made ONCE with the plan (autograd/program_kept.mojo) and never in a run.

  `planned_shapes`       the shape of every value, as the program was captured, from the shape rule vmap and validate read
                         (autograd/program_shapes.mojo `shape_of_node`) and, for a chain, its operands' broadcast.
  `placement_by_extent`  THE SAME PLACEMENT, ITS HAND-BACKS ORDERED BY EXTENT. `program_placement` says when a value's
                         storage is free; the slot handed back last is the next one taken (`SlotPlacement`). Here a free
                         slot is chosen for each value as a best fit (the smallest that holds it; none: the largest, which
                         grows least; among equals the one freed first), and the plan hands that slot back right before the
                         node that takes it. NOTHING IS ADDED TO A RUN: the plan is the same two lists, in another order.
  `step_order_by_extent` the same choice among the values that die at ONE node of a training step.
  `run_refusal`, `fit_refusal`   the words a run or a fit is refused with where the device cannot hold the program.

WHY THE ANSWER CANNOT CHANGE. A value is handed back at its last reader or LATER, never sooner (the one value handed back
sooner is the in-place form's, autograd/program_optimize.mojo `in_place_operands`, whose own note carries its proof), and
`SlotPlacement.ran` hands back whatever the list names at whatever node names it. Where a value lies moves no word.

THE SAME ON EVERY DEVICE. Nothing here reads a device, a vendor, a capacity or what is free: two devices of different
memory make the same plan. Only `run_refusal`'s and `fit_refusal`'s caller names the device's size, to refuse.

WHAT THE CHOICE FOLLOWS, AND WHAT IT LEAVES AS IT WAS. It follows the session's own tensor operations and chains, each
taken to hold one slot, its value's. An operation it does not know (a layer, a call, a scan: anything above the tensor
operations) may take any number of slots: every value free at such a node is handed back where it died, as before, so
that the node finds them. Where a shape is unknown the placement is `program_placement`'s, unchanged. A run of other
input shapes than the captured ones takes the same plan: the order is then a guess, and the answer is the same words.
What the model does not see (a reshape that copies, a permute that takes no buffer of its own) takes or leaves a slot the
plan did not count: more storage than planned, never a wrong word.

Host words over a program's description, once a plan; serial by nature (which slot is free follows from what was taken).
State: none. No kernel, no launch."""
from std.sys.compile import is_defined

from autograd.op_declared import (
    op_is_view, CHAIN_STEPS_MASK, OPC_CHAIN, OPC_EXPAND, OPC_MEAN, OPC_MEAN_N, OPC_PERMUTE, OPC_SUM, OPC_SUM_N,
    OPC_TRANSPOSE, OPD_TENSOR_LAST, OPL_OWN, OPL_SHARES,
)
from autograd.program import OpsProgram
from autograd.program_fold import FOLD_INSIDE
from autograd.program_inference_metadata import SlotPlacement
from autograd.program_memory import ProgramPeak, run_peak, step_floor
from autograd.program_optimize import _last_readers, _life, in_place_operands, program_placement
from autograd.program_shapes import _shape_if_said
from autograd.program_step_record import StepPlacement
from autograd.program_tools import program_op_name
from autograd.rankn import ShapeN, rn_broadcast

#: THE DEFAULT, BY JUDGMENT (Fable, lane w1390, 2026-12-31; AGENTS.md "Fable judges the optimizer's switches"; no A/B
#: owed): `-D MOJOLEARN_GRAPH_EXTENT_ORDER_OFF=1` ends it (the slot handed back last is the next one taken, whatever
#: its size). THE REASONING: the pass adds no launch, wait, copy, test or word to a run and moves no value's word (the
#: module note); what it changes is which free slot a value takes, and a slot that is taken by a value of its own extent
#: never grows. By hand (checks/native_tests/program_extent_check.mojo): values of 100 and 1 words die, then 1 and 100
#: are wanted: by the order of the hand-backs alone the 1 took the slot of 100 and the 100 grew the slot of 1 to 100
#: (200 words reserved for 101); by extent each takes its own (101). What no reading decides is a program whose
#: unknown operations take slots between a value's death and its taker: there the choice steps aside (module note).
comptime GRAPH_EXTENT_ORDER = not is_defined["MOJOLEARN_GRAPH_EXTENT_ORDER_OFF"]()


def _chain_shape(p: OpsProgram, k: Int, shapes: List[ShapeN], known: List[Bool], values: Int, mut found: Bool) -> ShapeN:
    """The shape of chain node k's value: its operands' broadcast (every step is elementwise and reads the step before
    it: autograd/op_declared.mojo THE CHAIN'S WORDS). `found` False where the chain ends in a reduction, an operand's
    shape is unknown or the words are not a chain's."""
    found = False
    var ia = p.i_at[k]
    var ib = p.i_at[k + 1]
    if p.a_at[k + 1] <= p.a_at[k] or ib <= ia:
        return ShapeN.scalar()
    var steps = p.ints[ia] & CHAIN_STEPS_MASK
    var at = ia + 1
    var code = 0
    for step in range(steps):  # small-loop(a chain's steps: at most seven)
        if at + 3 >= ib or p.ints[at + 3] < 0:
            return ShapeN.scalar()
        code = p.ints[at]
        at += 5 + p.ints[at + 3]  # (its code, its two sources, n, its n integers, its count of floats)
    if steps < 1 or code == OPC_SUM or code == OPC_MEAN or code == OPC_SUM_N or code == OPC_MEAN_N:
        return ShapeN.scalar()
    var shape = ShapeN.scalar()
    var some = False
    for i in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(a chain's operands)
        var r = p.args[i]
        var place = r if r >= 0 else values - r - 1
        if not known[place]:
            return ShapeN.scalar()
        if not some:
            shape = shapes[place]
            some = True
            continue
        try:
            shape = rn_broadcast(shape, shapes[place])
        except:
            return ShapeN.scalar()
    found = True
    return shape


def planned_shapes(p: OpsProgram, mut shapes: List[ShapeN], mut known: List[Bool]):
    """By place (the program's values, then its parameters): each value's shape as the program was captured, and whether
    it is known. The inputs', the parameters' and the outputs' are the program's own words; a node's is the shape rule's
    answer from its operands' (autograd/program_shapes.mojo), a chain's its operands' broadcast. Once a plan."""
    var values = p.n_values()
    shapes.clear()
    known.clear()
    for place in range(values + len(p.params)):  # driver-loop: over the program's values and parameters
        shapes.append(ShapeN.scalar())
        known.append(False)
    for k in range(min(p.n_in, len(p.in_shapes))):  # driver-loop: over the program's inputs
        shapes[k] = p.in_shapes[k]
        known[k] = True
    for j in range(min(len(p.params), len(p.param_shapes))):  # driver-loop: over the program's parameters
        shapes[values + j] = p.param_shapes[j]
        known[values + j] = True
    for k in range(min(len(p.outs), len(p.out_shapes))):  # driver-loop: over the program's outputs
        if p.outs[k] >= p.n_in:
            shapes[p.outs[k]] = p.out_shapes[k]
            known[p.outs[k]] = True
    for node in range(p.n_nodes()):  # driver-loop: over the operations, first to last
        var v = p.n_in + node
        if known[v]:
            continue
        var found = False
        var shape = _shape_if_said(p, node, shapes, known, values, found)
        if not found and p.code[node] == OPC_CHAIN:
            shape = _chain_shape(p, node, shapes, known, values, found)
        if found:
            shapes[v] = shape
            known[v] = True


def _takes(p: OpsProgram, node: Int) -> Int:
    """How many slots of the tape the model counts for `node` in an inference run: 1 (one of the session's own tensor
    operations or a chain, whose value is storage of its own; a transpose and a permute too: a pending view is filled
    into the buffer its own node took, autograd/tape.mojo `transpose`, `_fill_view`), 0 (a reshape, a detach, a
    concatenation of one tensor: the operand's own buffer), -1 (not known here: a layer, a call, a scan, a loss that
    keeps its codes, an undeclared operation)."""
    var code = p.code[node]
    if code > OPD_TENSOR_LAST and code != OPC_CHAIN:
        return -1
    var life = _life(p, node)
    if life == OPL_OWN:
        return 1
    if life == OPL_SHARES:
        if code == OPC_EXPAND or code == OPC_TRANSPOSE or code == OPC_PERMUTE:
            return 1
        return 0 if op_is_view(code, p.a_at[node + 1] - p.a_at[node]) else 1
    return -1


def placement_by_extent(p: OpsProgram, shapes: List[ShapeN], known: List[Bool]) -> SlotPlacement:
    """THE MEMORY PLAN of an inference run of `p` (autograd/program_optimize.mojo `program_placement`), its hand-backs
    ordered by the values' extents (`shapes`, `known`: `planned_shapes`; the module note). `program_placement`'s own
    answer where a shape is unknown, where nothing is handed back, and in a build with the switch off.

    THE MODEL, node by node: the free slots are those of the values that died and that no value took yet. A node that
    takes a slot (`_takes`) is given the best fit among them, which is then its own until it dies; the in-place form's
    operand is its node's, whatever else is free. A node the model does not know empties the free set: those values
    stay handed back where they died. THE PLAN: a value whose slot a node takes is handed back by the node before
    that one, LAST of that node's values, so that it is the next slot taken; every other value where it died."""
    var base = program_placement(p)
    comptime if not GRAPH_EXTENT_ORDER:
        return base^
    else:
        var n = p.n_nodes()
        var values = p.n_values()
        if not base.places() or len(shapes) < values or len(known) < values:
            return base^
        for v in range(values):  # driver-loop: over the program's values
            if not known[v]:
                return base^
        var last = _last_readers(p, List[Bool]())
        var over = in_place_operands(p, last)
        #: by value: the words of the slot it lies in (0: the model does not follow it)
        var capacity = List[Int](length=values, fill=0)
        for k in range(p.n_in):  # driver-loop: over the program's inputs (each lies in a slot of its own)
            capacity[k] = max(shapes[k].count(), 1)
        #: by value: the node that takes its slot (-1: none)
        var taker = List[Int](length=values, fill=-1)
        var free = List[Int]()
        for node in range(n):  # driver-loop: over the operations, once a plan
            var v = p.n_in + node
            var takes = _takes(p, node)
            if takes < 0:
                free.clear()
            elif takes == 1:
                var words = max(shapes[v].count(), 1)
                if over[node] >= 0:
                    taker[over[node]] = node
                    capacity[v] = max(capacity[over[node]], words)
                else:
                    var chosen = -1
                    for at in range(len(free)):  # driver-loop: over the free slots (the best fit)
                        if chosen < 0:
                            chosen = at
                            continue
                        var held = capacity[free[at]]
                        var best = capacity[free[chosen]]
                        if best >= words:
                            if held >= words and held < best:
                                chosen = at
                        elif held > best:
                            chosen = at
                    if chosen < 0:
                        capacity[v] = words
                    else:
                        var given = free[chosen]
                        taker[given] = node
                        # (`Tape._alloc`: a slot too small is made anew at the larger of the words and twice its own)
                        capacity[v] = capacity[given] if capacity[given] >= words else max(words, 2 * capacity[given])
                        # in the order they were freed: the one freed first wins among equals
                        for at in range(chosen, len(free) - 1):  # driver-loop: over the free slots behind it
                            free[at] = free[at + 1]
                        _ = free.pop()
            for i in range(base.dies_at[node], base.dies_at[node + 1]):  # driver-loop: over the values handed back here
                var gone = base.dies[i]
                if last[gone] == node and capacity[gone] > 0:
                    free.append(gone)
        # THE PLAN: a taken value by the node before its taker, after that node's other values; the rest where they died
        var dies_at = List[Int](length=n + 1, fill=0)
        for i in range(len(base.dies)):  # driver-loop: over the plan's values
            var gone = base.dies[i]
            dies_at[(taker[gone] - 1 if taker[gone] >= 0 else last[gone]) + 1] += 1
        for node in range(n):  # driver-loop: over the operations: the counts to starts
            var sooner = dies_at[node]
            dies_at[node + 1] += sooner
        var dies = List[Int](length=len(base.dies), fill=0)
        var filled = List[Int](length=n, fill=0)
        for i in range(len(base.dies)):  # driver-loop: over the plan's values: the ones no node takes
            var gone = base.dies[i]
            if taker[gone] < 0:
                dies[dies_at[last[gone]] + filled[last[gone]]] = gone
                filled[last[gone]] += 1
        for i in range(len(base.dies)):  # driver-loop: over the plan's values: the ones a node takes, last of their node
            var gone = base.dies[i]
            if taker[gone] >= 0:
                var node = taker[gone] - 1
                dies[dies_at[node] + filled[node]] = gone
                filled[node] += 1
        return SlotPlacement(dies_at^, dies^)


def step_order_by_extent(p: OpsProgram, mut plan: StepPlacement, shapes: List[ShapeN], known: List[Bool]):
    """THE SAME CHOICE IN A TRAINING STEP, among the values that die at ONE node: the one of the next node's own extent is
    handed back last, so that node's value takes it. No value is handed back at another node than the plan's: a step's
    gradient buffers take slots the model does not count, and a constant of the fit skips its node
    (autograd/program_step_record.mojo `StepPlacement.skipped`), at which nothing may be waiting. `plan.dies` is
    reordered inside each node's own part; once a plan."""
    comptime if GRAPH_EXTENT_ORDER:
        var n = p.n_nodes()
        if len(plan.dies_at) != n + 1 or len(known) < p.n_values():
            return
        for node in range(n - 1):  # driver-loop: over the operations, once a plan
            var start = plan.dies_at[node]
            var stop = plan.dies_at[node + 1]
            var after = p.n_in + node + 1
            if stop - start < 2 or not known[after] or _takes(p, node + 1) != 1:
                continue
            var want = shapes[after].count()
            var i = stop - 1
            while i >= start:  # small-loop(the values that die at one node)
                var v = p.n_in + plan.dies[i]
                if known[v] and shapes[v].count() == want:
                    plan.dies.swap_elements(i, stop - 1)
                    break
                i -= 1
    return


def _largest_name(p: OpsProgram, peak: ProgramPeak, sources: List[Int]) -> String:
    """The program's largest value, as a refusal names it: an input, or an operation by its number in the program as it
    was captured (`sources`: by node of `p`, the captured node it came from; empty: `p` is the captured program)."""
    var at = peak.largest - p.n_in
    if at < 0:
        return String("input") + String(peak.largest)
    var captured = sources[at] if at < len(sources) else at
    return String("that of operation ") + String(captured) + ", " + program_op_name(p.code[at])


def _unsure_bytes(p: OpsProgram, shapes: List[ShapeN]) -> Int:
    """The bytes of the values that may be an operand's own words though no view: those of every operation that does not
    declare its value storage of its own (an expansion that repeats nothing, a call that answers an operand). A refusal
    leaves them out: a program is refused only where what it SURELY holds is more than the device."""
    var unsure = 0
    for node in range(p.n_nodes()):  # driver-loop: over the operations, once a plan
        var life = _life(p, node)
        # (a view's words are counted for nothing already: autograd/program_memory.mojo `_held`, whose test this is)
        if life == OPL_OWN or (life == OPL_SHARES and p.code[node] != OPC_EXPAND
                               and op_is_view(p.code[node], p.a_at[node + 1] - p.a_at[node])):
            continue
        unsure += 4 * shapes[p.n_in + node].count()
    return unsure


def run_refusal(p: OpsProgram, shapes: List[ShapeN], known: List[Bool], sources: List[Int], device_bytes: Int) -> String:
    """Why a run of `p` at its captured shapes cannot be held by a device of `device_bytes` bytes, in words, with the
    figure and the largest value; empty where it can, where a shape is unknown, or where the device names no limit (0:
    the CPU library; an Apple GPU, whose memory is the machine's and is paged: the caller passes 0 there). The figure is
    `run_peak`'s (autograd/program_memory.mojo): what the plan holds at one time, of the description the run replays.
    Against the whole device: what is free at the run is not known when the plan is made. Once a plan."""
    if device_bytes <= 0 or len(known) < p.n_values():
        return String("")
    var peak = run_peak(p, shapes, known)
    if not peak.known or peak.total() - _unsure_bytes(p, shapes) <= device_bytes:
        return String("")
    return (String("out of memory: a run of this program holds ") + String(peak.total())
            + " bytes at one time and the device has " + String(device_bytes) + " in all; its largest value, "
            + String(peak.largest_bytes) + " bytes, is " + _largest_name(p, peak, sources)
            + " (Program.validate reports the figures without a run; device='cpu' runs it in host memory)")


def fit_refusal(
    p: OpsProgram, shapes: List[ShapeN], known: List[Bool], trainable: List[Bool], plan: StepPlacement,
    sources: List[Int], folds: List[Int], device_bytes: Int,
) -> String:
    """`run_refusal` for a training step of `p` that trains `trainable`, at the captured shapes: against the LEAST the
    step holds at one time (`step_floor`: its forward's values as `plan` holds them, the trained parameters' gradient
    buffers and the parameters; no gradient of a value, which `step_peak` bounds from above). `folds`: the fit's constants
    by node (autograd/program_fold.mojo; none: empty): a step skips the nodes that only a constant reads (FOLD_INSIDE), so
    their values are left out of what it surely holds. Once a trained set."""
    if device_bytes <= 0 or len(known) < p.n_values():
        return String("")
    var peak = step_floor(p, shapes, known, trainable, plan)
    if not peak.known:
        return String("")
    var least = peak.total() - _unsure_bytes(p, shapes)
    for node in range(len(folds)):  # driver-loop: over the operations, once a trained set
        if folds[node] == FOLD_INSIDE:
            least -= 4 * shapes[p.n_in + node].count()
    if least <= device_bytes:
        return String("")
    return (String("out of memory: a training step of this program holds at least ") + String(least)
            + " bytes at one time (its forward's values, the trained parameters' gradients and the parameters) and the "
            + "device has " + String(device_bytes) + " in all; its largest value, " + String(peak.largest_bytes) + " bytes, is "
            + _largest_name(p, peak, sources) + " (a smaller batch holds less; device='cpu' runs it in host memory)")


def _trained_in(p: OpsProgram, parameters: List[Int]) -> List[Bool]:
    """By parameter of `p`: whether it is one of `parameters` (handles)."""
    var trained = List[Bool](length=len(p.params), fill=False)
    for j in range(len(p.params)):  # driver-loop: over the program's parameters
        for i in range(len(parameters)):  # driver-loop: over the fit's trained parameters
            if parameters[i] == p.params[j]:
                trained[j] = True
    return trained^


def conditional_fit_refusal(
    condition: OpsProgram, body: OpsProgram, otherwise: OpsProgram, parameters: List[Int], device_bytes: Int,
) -> String:
    """`fit_refusal` for a fit with a condition that trains `parameters` (handles), whose three programs are replayed as
    captured, with no plan. Every batch runs the condition; which branch it trains is the data's to say. So the fit is
    refused where the condition's run does not fit, or where a step of NEITHER branch does; one branch that fits is a
    fit that may never meet the other. Once a fit, on a device that names a limit."""
    if device_bytes <= 0:
        return String("")
    var shapes = List[ShapeN]()
    var known = List[Bool]()
    var none = List[Int]()
    planned_shapes(condition, shapes, known)
    var why = run_refusal(condition, shapes, known, none, device_bytes)
    if why.byte_length() > 0:
        return why^
    planned_shapes(otherwise, shapes, known)
    why = fit_refusal(otherwise, shapes, known, _trained_in(otherwise, parameters), StepPlacement(), none, none,
                      device_bytes)
    if why.byte_length() == 0:
        return why^
    planned_shapes(body, shapes, known)
    return fit_refusal(body, shapes, known, _trained_in(body, parameters), StepPlacement(), none, none, device_bytes)
