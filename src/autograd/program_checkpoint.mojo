# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Lane w1200b (2026-12-31): AUTOMATIC ACTIVATION CHECKPOINTING IN A FIT'S STEP, THE REWRITE (item 9 of the optimizer's
# list; the design, and what was read for it: ~/mojolearn-evidence/w1200/checkpointing.md).
#
# WHAT IT IS. autograd/program_optimize.mojo `checkpoint_segments` DECIDES, from the step record, which rows of a
# training step's nodes are recomputed in the backward and not retained (the cost rule by counts, the one value that
# crosses a cut). This file makes each such segment ONE node of the session's own checkpoint operation
# (autograd/nn_ckpt.mojo, OPS_CHECKPOINT = 119): the segment as a program of its own, packed by that file's own
# `ckpt_encode`, so the node is the one `Session.checkpoint` records, with one word of difference: its recompute word is
# CKPT_PLANNED (autograd/op_declared.mojo), "the planner made this one".
#
# WHY THE BITS ARE EQUAL (an `identical` build takes the define). nn_ckpt.mojo's module note proves that a checkpointed
# segment equals the plain graph bit for bit on every column, in every leaf's and parameter's gradient and every training
# step: the recompute replays the same nodes with the same kernels in the same order, and the gradients are folded in the
# plain graph's order through the one custom node at the segment's place. That proof is cited, not made again. What this
# pass adds to its assumptions, and keeps: a segment holds only operations that declare OPD_REPEATABLE (no draw), and
# no step that holds a random operation anywhere is rewritten, so no random stream is renumbered
# (`checkpoint_segments`, WHAT IS LEFT ALONE).
#
# WHAT THE MARK IS FOR: THE SHAPES ARE THE RUN'S. A user's segment is a captured program: it holds the shapes its inputs
# and outputs had at capture, and the door checks every call against them (nn_ckpt.mojo `ckpt_check_binding`; the
# session's `_ckpt_outs`). A segment cut from a step's description has no such shapes: a description holds the shapes
# of the program's inputs, parameters and outputs and of no value between them, and a fit's batches differ in rows (the
# last one is short). So a planned segment's input and output shapes are PLACEHOLDERS ((1, 1)), its parameters' shapes
# are the program's own, and the mark tells the door to take the inputs' and the output's shapes from the tensors of the
# call. The door's part (autograd/nn_ckpt.mojo CKPT_RECOMPUTE_PLANNED, `CkptSeg.planned`, `ckpt_check_binding`;
# autograd/ops_api.mojo `_ckpt_outs`, `_ckpt_record`) was applied by lane w1218; its fault arm
# (w1218_planned_segment_shapes_checked.patch) shows what the door did before: a planned node refused IN WORDS at the
# fit's first step. Nothing here is reached without the define.
#
# COMPILED BY DEFAULT since lane w1223's judgment (autograd/program_step_record.mojo GRAPH_STEP_CHECKPOINT: the
# reasoning; -D MOJOLEARN_GRAPH_STEP_CHECKPOINT_OFF=1 takes it out) and RUN ONLY FOR A FIT THAT ASKS, with
# Program.fit(recompute_every=): it exchanges one more forward of every checkpointed node for the storage of the
# activations between cuts, which is the caller's exchange to make.
#
# This file imports the checkpoint's word format (autograd/nn_ckpt.mojo), which the planner's own file does not: the
# decision stays in program_optimize.mojo, a leaf of declarations; the packing is here, reached by
# autograd/program_kept.mojo `keep_training` alone.
from autograd.program import OpsProgram, PROGRAM_IN_FLOAT
from autograd.rankn import ShapeN
from autograd.program_inference_metadata import ProgramOptimization
from autograd.program_optimize import checkpoint_segments, _header, _args, _ints, _append
from autograd.op_declared import OPC_CHECKPOINT, CKPT_WORD_RECOMPUTE, CKPT_PLANNED
from autograd.nn_ckpt import ckpt_encode, CKPT_RECOMPUTE_PLANNED
from autograd.nn_scan import scan_fingerprint


def _segment_program(p: OpsProgram, first: Int, stop: Int, mut entering: List[Int], mut parameters: List[Int]) -> OpsProgram:
    """Nodes [first, stop) of `p` as a program of their own (the file's note). `entering` receives, in first-use order,
    the references of `p` (inputs and earlier node values) the segment reads from outside itself: they are its inputs;
    `parameters` the indices of `p`'s parameters it reads, in first-use order: they are its parameters. Its one output is
    its last node's value. Once a segment of a plan."""
    var seg = OpsProgram()
    seg.live = p.live
    # pass 1: what enters, and which parameters
    for k in range(first, stop):  # driver-loop: over the segment's nodes
        for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
            var r = p.args[i]
            if r < 0:
                var j = -r - 1
                var seen = False
                for q in range(len(parameters)):  # small-loop(the segment's parameters so far)
                    if parameters[q] == j:
                        seen = True
                if not seen:
                    parameters.append(j)
            elif r < p.n_in + first:
                var seen = False
                for q in range(len(entering)):  # small-loop(the segment's inputs so far)
                    if entering[q] == r:
                        seen = True
                if not seen:
                    entering.append(r)
    seg.n_in = len(entering)
    for q in range(len(entering)):  # driver-loop: over the segment's inputs
        var r = entering[q]
        if r < p.n_in:
            seg.in_shapes.append(p.in_shapes[r].copy())  # (a program input: its captured shape; the run's is taken)
            seg.in_kinds.append(p.in_kinds[r])
        else:
            seg.in_shapes.append(ShapeN.matrix(1, 1))  # (a placeholder: the mark says the run's shape is taken)
            seg.in_kinds.append(PROGRAM_IN_FLOAT)  # (`checkpoint_segments`: a member answers float32 words)
    for q in range(len(parameters)):  # driver-loop: over the segment's parameters
        var j = parameters[q]
        seg.params.append(p.params[j])
        seg.param_shapes.append(p.param_shapes[j].copy())
        seg.param_kinds.append(p.param_kind(j))
    # pass 2: the nodes, their references renamed
    for k in range(first, stop):  # driver-loop: over the segment's nodes
        seg.code.append(p.code[k])
        for i in range(p.a_at[k], p.a_at[k + 1]):  # driver-loop: over operand references
            var r = p.args[i]
            var renamed = 0
            if r < 0:
                for q in range(len(parameters)):  # small-loop(the segment's parameters)
                    if parameters[q] == -r - 1:
                        renamed = -q - 1
            elif r >= p.n_in + first:
                renamed = seg.n_in + (r - p.n_in - first)
            else:
                for q in range(len(entering)):  # small-loop(the segment's inputs)
                    if entering[q] == r:
                        renamed = q
            seg.args.append(renamed)
        for i in range(p.i_at[k], p.i_at[k + 1]):  # driver-loop: over the node's recorded integers
            seg.ints.append(p.ints[i])
        for i in range(p.f_at[k], p.f_at[k + 1]):  # driver-loop: over the node's recorded floats
            seg.fs.append(p.fs[i])
        seg.end_node()
    seg.outs.append(seg.n_in + (stop - first) - 1)
    seg.out_shapes.append(ShapeN.matrix(1, 1))  # (a placeholder, as an input's)
    return seg^


def checkpoint_description(mut plan: ProgramOptimization, trainable: List[Bool], every: Int = 0):
    """The description `plan` holds of a training step, with each segment `checkpoint_segments` chose as ONE checkpoint
    node (the file's note). The node stands where the segment's last node stood, takes that node's source, and its
    operands are the segment's inputs, then its parameters (nn_ckpt.mojo: "the handles of the node"); every other node
    keeps its place and its words. A description with no segment is left as it is. Once per (description, trained set,
    stride). `every` (lane w1223): the stride Program.fit(recompute_every=) asked (0: the count rule; k: the caller's)."""
    # (lane w1218: the planner's mark is written here as autograd/op_declared.mojo's number and read by the door as
    # autograd/nn_ckpt.mojo's: two leaves that do not import each other; this file sees both)
    comptime assert CKPT_PLANNED == CKPT_RECOMPUTE_PLANNED, "the planner's checkpoint mark and the door's differ"
    var p = plan.program.copy()
    var n = p.n_nodes()
    var segments = checkpoint_segments(p, trainable, every)
    if len(segments) == 0:
        return
    # by node: the index of the segment that ends at it (its last node), -1; and whether it is inside one
    var ends = List[Int](length=n, fill=-1)
    var inside = List[Bool](length=n, fill=False)
    for g in range(len(segments) // 2):  # driver-loop: over the plan's segments
        ends[segments[2 * g + 1] - 1] = g
        for k in range(segments[2 * g], segments[2 * g + 1]):  # driver-loop: over one segment's nodes
            inside[k] = True
    var q = _header(p)
    var refs = List[Int]()
    var origins = List[Int]()
    var changed = 0
    for i in range(p.n_in):  # driver-loop: over input reference identity
        refs.append(i)
    for k in range(n):  # driver-loop: over the operations: the description with each segment as one node
        if not inside[k]:
            var args = _args(p, k)
            for j in range(len(args)):  # driver-loop: over remap graph references
                if args[j] >= 0:
                    args[j] = refs[args[j]]
            refs.append(q.n_values())
            origins.append(plan.source_nodes[k])
            _append(p, k, q, p.code[k], args, _ints(p, k))
            continue
        if ends[k] < 0:
            refs.append(-1)  # (a value inside a segment: read by its own segment alone)
            continue
        var first = segments[2 * ends[k]]
        var entering = List[Int]()
        var parameters = List[Int]()
        var seg = _segment_program(p, first, k + 1, entering, parameters)
        # the door's own packing; then the planner's mark, and the fingerprint over the words as they now stand (it
        # covers the recompute word: nn_ckpt.mojo WORDS; a planned segment and a user's of the same nodes are two keys)
        var words = ckpt_encode(seg, True, 0)
        var ints = words[0].copy()
        ints[CKPT_WORD_RECOMPUTE] = CKPT_PLANNED
        var hashed = scan_fingerprint(ints, words[1])
        ints[1] = hashed & 0xFFFFFFFF
        ints[2] = (hashed >> 32) & 0xFFFFFFFF
        q.code.append(OPC_CHECKPOINT)
        for j in range(len(entering)):  # driver-loop: over the segment's inputs (the node's first operands)
            q.args.append(refs[entering[j]])
        for j in range(len(parameters)):  # driver-loop: over the segment's parameters (the node's last operands)
            q.args.append(-parameters[j] - 1)
        for i in range(len(ints)):  # driver-loop: over the node's integer words
            q.ints.append(ints[i])
        for i in range(len(words[1])):  # driver-loop: over the node's floats
            q.fs.append(words[1][i])
        q.end_node()
        refs.append(q.n_values() - 1)
        origins.append(plan.source_nodes[k])
        changed += k - first
    for i in range(len(p.outs)):  # driver-loop: over remap outputs
        var r = p.outs[i]
        q.outs.append(r if r < 0 else refs[r])
    plan.program = q^
    plan.source_nodes = origins^
    plan.record("step_checkpoint", n, changed)
