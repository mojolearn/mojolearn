# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BACKWARD RULE OF A RECORDED CHAIN OF ELEMENTWISE STEPS (lane w1199, 2026-12-31; out of autograd/chain_api.mojo, the
statements unchanged; the proofs: ~/mojolearn-evidence/w1199/proofs.md sections 1 and 2; the bodies: autograd/
chain_ops.mojo THE BACKWARD OF A CHAIN).

WHY ITS OWN FILE. autograd/import_rules.mojo (the rule set every backward of a session is handed) reaches a recorded
chain's rule through five small hooks. autograd/chain_api.mojo is the tape's side of the chain's FORWARD (the launch's
words from a run's shapes, the record) and is no leaf of the autograd group: it reads what the planner declares
(autograd/op_declared.mojo) and the mode policy. A rule set that imported it would put all of that into every unit that
runs a backward and never builds a chain. This file holds only what a backward needs: the tag, the experiment's switch
and the launches, over the launch's own saved words. It imports kernel-body files and the fold (autograd/ops.mojo,
import_ops.mojo, chain_ops.mojo, fold.mojo), each a leaf of the group already in a rule set's closure; chain_api.mojo
imports THIS file for the tag, the switch and the axis of a broadcast operand's fold.

CARE. Once per recorded chain node of a backward: one walk over at most six step words an operand that requires a
gradient. State: none. Unsafe memory operations: none."""
from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU  # lane w1251: CHAIN_KERNEL (a leaf of the floor)
from sequence.exec_trait import Exec
from sequence.ops import Args, FP, dummy_ptr
from autograd.ops import ADD, SUBTRACT, MULTIPLY, DIVIDE, LOG, SCALE, AXIS_ALL, AXIS_ROWS, AXIS_COLS, AG_FOLD_LEAF
from autograd.import_ops import (
    CHAIN_TAPE, CHAIN_IMPORT, CHAIN_PAIR, CHAIN_PAIR_REVERSED, CHAIN_AT_SAME, CHAIN_AT_ROW, CHAIN_AT_COLUMN,
    CHAIN_PAIR_IMPORT, IMP_POW, IMP_RECIPROCAL, _chain_word, unary_has_gradient, binary_has_gradient,
)
from autograd.chain_ops import OP_CHN_VJP, OP_CHN_VJP_PART, CHN_READS_OUTPUT, CHN_FOLD_SINGLE, CHN_FOLD_PASSES
from autograd.fold import fold_extent, fold_outputs, fold_single_launch, blocked_fold_finish

#: lane w1251 (FABLE, 2026-12-31): WHETHER THIS BUILD HOLDS THE CHAIN'S KERNELS, the one place that says it (OP_IMP_CHAIN_FWD;
#: with the switches below OP_CHN_VJP, OP_CHN_VJP_PART, OP_CHN_FOLD_PART; in `fast` OP_CHN_FWD_FMA). A CHAIN IS A NODE OF
#: THE PLAN ON EVERY LIBRARY (autograd/program_optimize.mojo GRAPH_CHAIN_FUSION: the planner's rewrite is the same on
#: every vendor and the host column, AGENTS.md "Where Mojolearn meets other frameworks"); HOW THE NODE RUNS is the
#: build's: where the kernels are held, one launch; where they are not, the node's recorded steps, one by one, through
#: the doors they were recorded at (autograd/ops_api.mojo `OpsSession._chain`; autograd/chain_api.mojo `chain_launch`
#: answers nothing there). The two routes store the same words: that IS the chain's proof (the one launch computes what
#: the steps compute), so the columns agree whichever route each takes.
#: THE DEFAULT, BY JUDGMENT (AGENTS.md "Fable judges the optimizer's switches"): HELD on every target but an Apple GPU
#: build's. There the one doubt of lanes w1223 and w1233 stands and a machine decides it: the kernels choose among the
#: families' formulas by a run-time word inside a loop, four lanes of it in the four-element form, and AGENTS.md part 6
#: records what Apple's shader compiler did with such a kernel, and the million inlined instructions past which a kernel
#: is not linked. An Apple build takes the kernels with -D MOJOLEARN_GRAPH_CHAIN_KERNEL=1 (the run that decides it:
#: ~/mojolearn-evidence/w1251/needs.txt; when it passes, the first line below loses its Apple clause). On any target
#: -D MOJOLEARN_GRAPH_CHAIN_KERNEL_OFF=1 leaves the kernels out: the remedy, without an edit, for a target whose compiler
#: refuses one (they were first built by the compile that follows this lane), and every chain then runs its steps.
#: A build made on a machine with an Apple GPU leaves them out for its host column too (the constant is the build's
#: target, not the executor's): the same words, by the steps.
comptime CHAIN_KERNEL = ((not TARGET_HAS_APPLE_GPU or is_defined["MOJOLEARN_GRAPH_CHAIN_KERNEL"]())
                         and not is_defined["MOJOLEARN_GRAPH_CHAIN_KERNEL_OFF"]())
#: a chain a gradient flows through is one node with one backward launch an operand (autograd/chain_api.mojo THE
#: BACKWARD), where the build holds the kernels. ELIGIBLE in an `identical` build: the backward performs the unfused
#: backward's operations in its order.
#: DEFAULT ON BY JUDGMENT (Fable, lane w1251, 2026-12-31; no A/B owed): -D MOJOLEARN_GRAPH_CHAIN_BACKWARD_OFF=1 ends it
#: (the planner then forms no chain on a gradient's way: autograd/program_optimize.mojo GRAPH_CHAIN_BACKWARD reads the
#: same define). THE REASONING: lane w1223 read the proof through (~/mojolearn-evidence/w1199/proofs.md 1, 2, 4: the same
#: VJP functions on the forward's own words, every reader keeps its place among a value's readers, one reading an
#: operand) and left it off for the chain's one doubt, the Apple shader, which CHAIN_KERNEL now answers per target.
#: It removes K - 1 forward launches and K - 1 backward launches a chain of K steps and a store and load of every word
#: between them. Where the kernels are not held the chain of a training step runs its steps, each with its own
#: backward, at the place of the chain's last step: the planner's order rule (`_chain_order_kept`) is exactly that no
#: other reader of a differentiated operand stands between a step and that place, so every gradient is the same sum
#: in the same order on both routes.
comptime CHAIN_BACKWARD = CHAIN_KERNEL and not is_defined["MOJOLEARN_GRAPH_CHAIN_BACKWARD_OFF"]()
#: the custom tag of a recorded chain (autograd/import_rules.mojo hands it to `chain_backward`): above the import
#: family's range (192 .. 207) AND the transformer primitives' four (208 .. 211: autograd/transformer_primitives.mojo
#: GRAPH_RMS_NORM, GRAPH_ROTARY, GRAPH_TRANSFORMER_LINEAR, GRAPH_TRANSFORMER_SOFTMAX), below the state-space primitives'
#: (240 ..); 212 .. 239 hold no other tag of a tape (read: every `comptime .. = 21x / 22x / 23x` of src/autograd).
#: LANE w1263 (Fable, 2026-12-31, the third read): IT WAS 208, THE RMS NORM'S OWN TAG (lane w1199's numbers.txt read
#: "192..207 are the import range's, 240.. the state-space primitives'" and missed the four between). ImportRules asks
#: `tag == CHAIN_TAG` BEFORE it hands a tag to RankNRules, which holds the transformer primitives' rules: with the
#: chain's backward on by default (CHAIN_BACKWARD below), every backward through an rms_norm (a Sequential's layer 35,
#: the session's operation 77, on every rule set that ends in ImportRules) would have been answered by `chain_backward`
#: on the norm's saved words: a wrong gradient on every target that holds the kernels, and the right one on an Apple
#: GPU build alone. Nothing had been compiled or run with the switch on; found by reading the tags.
comptime CHAIN_TAG = 212


@always_inline
def chain_place_axis(place: Int) -> Int:
    """The axes a broadcast operand's gradient is folded over (autograd/tape.mojo `_binary_vjp`: the rows where the
    operand is one row, the columns where it is one column, everything where it is one word)."""
    if place == CHAIN_AT_ROW:
        return AXIS_ROWS
    if place == CHAIN_AT_COLUMN:
        return AXIS_COLS
    return AXIS_ALL


def _through_reads(w: Int) -> Tuple[Bool, Bool]:
    """Which registers the VJP of step word `w` into the register it read reads: (the register the step read, the word
    it stored). Each line is the function autograd/chain_ops.mojo `chain_vjp_through` calls for the step, read for the
    words it uses: `_unary_vjp_value` (relu is handed its result; log reads its input; sigmoid, tanh, exp and sqrt their
    result; a scale neither), `imp_unary_vjp_value` (every kind with a gradient its input, the reciprocal its result),
    `bin_vjp_value` on the register's side (a product reads the other factor and a quotient's dividend edge the divisor:
    neither is a register where the register stood first; where it stood second the quotient's divisor edge reads the
    divisor, which is the register, and the quotient; a step that read the register twice reads it for a product, and
    it and the quotient for a quotient)."""
    var family = w & 3
    var kind = (w >> 2) & 63
    if family == CHAIN_TAPE:
        if kind == LOG:
            return (True, False)
        if kind == SCALE:
            return (False, False)
        return (False, True)
    if family == CHAIN_IMPORT:
        if not unary_has_gradient(kind):
            return (False, False)
        if kind == IMP_RECIPROCAL:
            return (False, True)
        return (True, False)
    if (w & CHAIN_PAIR_IMPORT) != 0:
        # an import-family pair (`imp_binary_vjp_value`): a kind with a gradient reads both operands (the register
        # among them); pow's exponent edge reads the result too: the register's edge where it stood second, and one of
        # the two edges where the step read the register twice
        if not binary_has_gradient(kind):
            return (False, False)
        return (True, kind == IMP_POW and (family != CHAIN_PAIR or ((w >> 8) & 7) == 0))
    if ((w >> 8) & 7) == 0:
        if kind == MULTIPLY:
            return (True, False)
        return (kind == DIVIDE, kind == DIVIDE)
    if family == CHAIN_PAIR:
        return (False, False)
    return (kind == DIVIDE, kind == DIVIDE)


def _operand_reads(w: Int) -> Tuple[Bool, Bool]:
    """`_through_reads` for the VJP into the operand pair step word `w` read beside the register (autograd/
    chain_ops.mojo `chain_vjp_operand`): a product reads the register (the other factor); a quotient's divisor (the
    operand, where the register stood first) reads the quotient, and its dividend (where it stood second) the register,
    which is the divisor."""
    var kind = (w >> 2) & 63
    if (w & CHAIN_PAIR_IMPORT) != 0:
        # (an import-family pair: both operands for a kind with a gradient; pow's exponent, the operand where the
        # register stood first, reads the result)
        if not binary_has_gradient(kind):
            return (False, False)
        return (True, kind == IMP_POW and (w & 3) == CHAIN_PAIR)
    if kind == MULTIPLY:
        return (True, False)
    if kind == DIVIDE:
        if (w & 3) == CHAIN_PAIR:
            return (False, True)
        return (True, False)
    return (False, False)


def _chain_need(a: Args, target: Int) -> Int:
    """Args.i10 of a backward launch into slot `target` (autograd/chain_ops.mojo, the file's note): how many of the
    registers r[0], r[1], .. the walk from the last step down to the target's reads (the forward's steps below the
    highest are run again for them), and whether it reads the last one, which is the stored output. One walk over at most
    six step words, once an operand of a backward."""
    var steps = a.i0
    var made = 0
    var stored = 0
    var s = steps - 1
    while s >= 0:  # small-loop(a chain's steps: at most six)
        var w = _chain_word(a, s)
        var hit = (w & 2) != 0 and ((w >> 8) & 7) == target
        var reads = _through_reads(w)
        if hit:
            reads = _operand_reads(w)
        if reads[0]:
            made = max(made, s + 1)
        if reads[1]:
            if s + 1 == steps:
                stored = CHN_READS_OUTPUT
            else:
                made = max(made, s + 2)
        if hit:
            break
        s -= 1
    return made | stored


def chain_backward[E: Exec](
    mut ex: E, saved: Args, output: FP, upstream: FP, gradients: List[FP],
) raises:
    """THE BACKWARD of a recorded chain (CHAIN_TAG; the module note): one launch an operand that requires a gradient,
    into its destination: OP_CHN_VJP for an operand of the output's shape; for one that broadcasts, the blocked fold of
    its VJP words: OP_CHN_VJP_PART (the leaves), then the fold's own tree where an output has more than one leaf
    (autograd/fold.mojo `blocked_fold_finish`, factor 1: the launches autograd/tape.mojo `_binary_vjp` makes after its
    own leaves). `saved`: the forward launch's words, the wanted operands (i9), each operand's slot (i10) and the
    partials' storage (p10)."""
    comptime if CHAIN_BACKWARD:
        var steps = saved.i0
        var rows = saved.i1
        var cols = saved.i2
        for edge in range(len(gradients)):  # small-loop(a chain's operands: at most seven)
            if ((saved.i9 >> edge) & 1) == 0:
                continue
            var target = (saved.i10 >> (3 * edge)) & 7
            var a = saved
            a.p8 = upstream
            a.p9 = output
            a.p10 = dummy_ptr()
            a.i9 = target
            a.i10 = _chain_need(saved, target)
            a.i11 = 0
            # where the target's word lies, and whether its VJP is the upstream itself (an add's operand, a subtraction's
            # first): the lead (slot 1) has the output's shape and is read by no pair
            var place = CHAIN_AT_SAME
            var passes = False
            if target != 1:
                for s in range(steps):  # small-loop(a chain's steps: at most six)
                    var w = _chain_word(saved, s)
                    if (w & 2) != 0 and ((w >> 8) & 7) == target:
                        place = (w >> 11) & 3
                        var kind = (w >> 2) & 63
                        passes = (w & CHAIN_PAIR_IMPORT) == 0 and (
                            kind == ADD or (kind == SUBTRACT and (w & 3) == CHAIN_PAIR_REVERSED))
            if place == CHAIN_AT_SAME:
                a.p0 = gradients[edge]
                ex.launch[OP_CHN_VJP](a, rows * cols)
                continue
            var axis = chain_place_axis(place)
            var single = fold_single_launch(rows, cols, axis)
            a.i11 = (axis + 1) | (CHN_FOLD_SINGLE if single else 0) | (CHN_FOLD_PASSES if passes else 0)
            var outputs = fold_outputs(rows, cols, axis)
            if single:
                a.p10 = gradients[edge]
                ex.launch[OP_CHN_VJP_PART](a, outputs)
                continue
            a.p0 = saved.p10
            var extent = fold_extent(rows, cols, axis)
            ex.launch[OP_CHN_VJP_PART](a, ((extent + AG_FOLD_LEAF - 1) // AG_FOLD_LEAF) * outputs)
            blocked_fold_finish(ex, gradients[edge], saved.p10, rows, cols, axis, Float32(1))
    else:
        raise Error("ops: a recorded chain's backward is not in this build")
