# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CHAIN OF ELEMENTWISE STEPS AS ONE LAUNCH: the tape's side (lane w1176, 2026-12-30; the design, the proof per
operation and the cost per element are in ~/mojolearn-evidence/w1176/fusion.md).

Operation OPC_CHAIN (autograd/op_declared.mojo, THE CHAIN'S WORDS) is made by the graph passes alone
(autograd/program_optimize.mojo `_fuse_chains`): a run of elementwise operations, each reading the one before it. Its
words hold the steps as they were recorded. `chain_launch` runs them as ONE launch of OP_IMP_CHAIN_FWD
(autograd/import_ops.mojo THE CHAIN) where that launch computes, word for word, what the steps compute one by one, and
answers nothing where it would not; the session then runs the steps through the doors they were recorded at
(autograd/ops_api.mojo `OpsSession._chain`). Either way the answer is the unfused operations' words.

WHERE THE ONE LAUNCH SERVES A RUN (decided from the shapes of this run, never from a size, a vendor or a device):
  every step's words are ones `op_chain_step` admits (the pass made no other chain);
  no operand is differentiated (a recording tape whose operand requires a gradient gets the recorded operations, whose
  backward is theirs: the chain records nothing a backward reads);
  ONE operand's shape is every step's shape (the LEAD: operand 0, or the first step's other operand where operand 0 is
  the one that broadcasts): an operand a step reads beside the register has that very shape (the tape's operation then
  reads both at word t: autograd/tape.mojo `_binary_to`, by autograd/rankn_fold.mojo `_two_d_route` for any rank), or
  both have rank at most 2 and the operand is a (1, cols) row, a (rows, 1) column or one word of it (the tape's
  two-dimensional broadcast: autograd/ops.mojo `_x_at` / `_y_at`), the answer keeping the register's shape. A
  middle-axis broadcast, an operand larger than the register after the first step, and a tensor of no element take the
  steps (the first two run another kernel or change the shape on the way; the last is refused by the step itself).
The session adds: no operand holds int32 words (the steps decide what an integer operand means).

WHAT IT MIRRORS, each stated where it is used: the kind and the parameters each operation's own launch carries
(autograd/ops_api.mojo `_op_run_tensors` for 2..12, `_import_op` for 48..65 and 70).

THE BACKWARD (lane w1199, 2026-12-31; the proofs: ~/mojolearn-evidence/w1199/proofs.md; the bodies: autograd/
chain_ops.mojo). A chain of a TRAINING STEP's description (word [0] carries CHAIN_THROUGH: `chain_through`, the ONE
place that says which chains may be differentiated as one node; the planner's step record is to answer it) whose
operands a gradient flows to is still ONE forward launch, recorded as ONE custom node (CHAIN_TAG) over the chain's
operands, and its backward is one launch an operand that requires a gradient (`chain_backward`): OP_CHN_VJP into an
operand of the output's shape, OP_CHN_VJP_PART and the fold's tree into one that broadcasts. THE CONDITIONS, which
this run decides beside the forward's: every such operand's buffer is read by exactly ONE step of the chain, once (two
readings would be added to each other before they are added to the operand's other readers' terms: another association
of the sum than the tape's, which adds them one by one). Where one fails the chain runs its recorded steps, each with
its own backward. What the planner guarantees for such a chain (autograd/program_optimize.mojo `_fuse_chains`): no other
reader of an operand a gradient may flow to stands between the step that read it and the chain's last step, so the
node, which stands where the last step stood, adds its term in the place the step's term had (autograd/tape.mojo
ACCUMULATION ORDER). An experiment, default off: -D MOJOLEARN_GRAPH_CHAIN_BACKWARD=1 with the chain's own define
(CHAIN_BACKWARD); without it a differentiated operand takes the steps, as before, and no backward body is compiled.

A CHAIN THAT ENDS IN A REDUCTION (lane w1199; autograd/op_declared.mojo `op_chain_fold`: a sum or a mean of the step
before it, as the chain's last step). Where no gradient flows to an operand, one of the launch's four float pairs is
free and the tape's fold word is not armed for it, the reduction's own launches compute the chain's word in their
leaves (`_chain_fold`: autograd/tape.mojo `_reduce`'s statements with the leaf's launch replaced; the same sum in the
same order, the chain's words never stored), behind -D MOJOLEARN_GRAPH_CHAIN_FOLD (CHAIN_FOLD, default off). In every
other case the chain's launch runs (recorded or not, as above) and the tape reduces its value: the recorded
operation itself.

CARE. Once per chain node of a run: two walks over at most six steps' words, no list, no allocation but the output's
own storage (and, for a recorded chain whose broadcast operand's fold has more than one leaf, that fold's partials);
nothing per element is decided here. Once per recorded chain node of a backward: one walk an operand that requires a
gradient. State: none."""
from std.sys.compile import is_defined
from sequence.exec_trait import Exec
from sequence.ops import Args, FP, dummy_ptr
from checks.numerics import identical_div
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.op_declared import (
    CHAIN_MAX_STEPS, CHAIN_MAX_FLOAT_STEPS, CHAIN_REG, CHAIN_NONE, CHAIN_STEP_NONE, CHAIN_STEP_PAIR, op_chain_step,
    op_chain_floats, OPC_SCALE, OPC_GELU, OPC_LEAKY_RELU, OPC_ELU, OPC_HARD_SIGMOID, OPC_HARD_SWISH, OPC_CLIP, OPC_POW,
    CHAIN_STEPS_MASK, CHAIN_THROUGH, op_chain_fold, OPC_SUM, OPC_MEAN, OPC_SUM_N, OPC_MEAN_N,
)
from autograd.import_ops import (
    OP_IMP_CHAIN_FWD, CHAIN_KERNEL_STEPS, CHAIN_KERNEL_FLOAT_PAIRS, CHAIN_KERNEL_SLOTS, CHAIN_TAPE, CHAIN_IMPORT,
    CHAIN_PAIR, CHAIN_PAIR_REVERSED, CHAIN_AT_SAME, CHAIN_AT_ROW, CHAIN_AT_COLUMN, CHAIN_AT_ONE, chain_step_word,
    IMP_ERF, IMP_GELU_ERF, IMP_GELU_TANH, IMP_SOFTPLUS, IMP_SILU, IMP_LEAKY_RELU, IMP_ELU, IMP_HARD_SIGMOID,
    IMP_HARD_SWISH, IMP_CLIP, IMP_ABS, IMP_NOT, IMP_POW_SCALAR,
)
# lane w1199 (THE BACKWARD): the step words as the launch carried them, the kinds whose VJP reads a register, the
# backward's bodies and the fold they finish with
from autograd.import_ops import _chain_word, unary_has_gradient, IMP_RECIPROCAL
from autograd.import_ops import (
    CHAIN_PAIR_IMPORT, IMP_POW, IMP_MINIMUM, IMP_MAXIMUM, IMP_EQ, IMP_AND, IMP_OR, binary_has_gradient,
)
from autograd.op_declared import OPC_MINIMUM, OPC_MAXIMUM, OPC_COMPARE
from autograd.ops import ADD, SUBTRACT, MULTIPLY, DIVIDE, LOG, SCALE, AXIS_ALL, AXIS_ROWS, AXIS_COLS, AG_FOLD_LEAF
from autograd.chain_ops import (
    OP_CHN_VJP, OP_CHN_VJP_PART, OP_CHN_FOLD_PART, CHN_READS_OUTPUT, CHN_FOLD_SINGLE, CHN_FOLD_PASSES,
    OP_CHN_FWD_FMA,
)
from checks.mode_policy import FAST_BUILD
from autograd.fold import fold_extent, fold_outputs, fold_partials, fold_single_launch, blocked_fold_finish

#: the session's codes of the steps (autograd/ops_api.mojo OPS_ADD .. OPS_SCALE, OPS_ERF, OPS_SOFTPLUS, OPS_SILU,
#: OPS_HARD_SWISH, OPS_ABS, OPS_RECIPROCAL; the same numbers: that file imports this one)
comptime _C_ADD = 2
comptime _C_DIV = 5
comptime _C_RELU = 6
comptime _C_SQRT = 11
comptime _C_ERF = 48
comptime _C_SOFTPLUS = 50
comptime _C_SILU = 51
comptime _C_ABS = 57
comptime _C_RECIPROCAL = 64
#: `_chain_place`: the one launch does not serve the two shapes
comptime _NO_PLACE = -1
#: whether this build holds the chain's kernel: the experiment's define (autograd/program_optimize.mojo
#: GRAPH_CHAIN_FUSION reads the same one; docs/apple-fast/EXPERIMENTS.md MOJOLEARN_GRAPH_CHAIN_FUSION), default off
comptime CHAIN_KERNEL = is_defined["MOJOLEARN_GRAPH_CHAIN_FUSION"]()
#: lane w1199: a chain a gradient flows through is one node with one backward launch an operand (the module note, THE
#: BACKWARD). AN EXPERIMENT, DEFAULT OFF until its A/B (docs/apple-fast/EXPERIMENTS.md MOJOLEARN_GRAPH_CHAIN_BACKWARD,
#: "written, A/B owed"); it needs the chain's own define. ELIGIBLE in an `identical` build: the backward performs the
#: unfused backward's operations in its order (~/mojolearn-evidence/w1199/proofs.md).
comptime CHAIN_BACKWARD = CHAIN_KERNEL and is_defined["MOJOLEARN_GRAPH_CHAIN_BACKWARD"]()
#: lane w1199: a chain that ends in a sum or a mean is the fold's own launches, the chain's word computed in the leaf
#: (the module note is autograd/chain_ops.mojo's, A CHAIN INTO A REDUCTION). AN EXPERIMENT, DEFAULT OFF until its A/B
#: (docs/apple-fast/EXPERIMENTS.md MOJOLEARN_GRAPH_CHAIN_FOLD); it needs the chain's own define. ELIGIBLE in an
#: `identical` build: the fold adds the words the chain's launch would store, in the fold's own order.
comptime CHAIN_FOLD = CHAIN_KERNEL and is_defined["MOJOLEARN_GRAPH_CHAIN_FOLD"]()
#: the custom tag of a recorded chain (autograd/import_rules.mojo hands it to `chain_backward`): above the import
#: family's range (192 .. 207), below the state-space primitives' (240 ..); ~/mojolearn-evidence/w1199/numbers.txt
comptime CHAIN_TAG = 208


@always_inline
def _first_int(ints: List[Int], at: Int, n: Int) -> Int:
    return ints[at] if n > 0 else 0


@always_inline
def _float_at(fs: List[Float32], at: Int, k: Int, n: Int) -> Float32:
    """The step's k-th recorded float (its floats start at `at`, `n` of them), 0 where it has fewer."""
    if k < n:
        return fs[at + k]
    return Float32(0)


def _chain_family(code: Int) -> Int:
    """The body the step's own launch runs (autograd/import_ops.mojo CHAIN_TAPE / CHAIN_IMPORT), for a map."""
    return CHAIN_TAPE if code <= OPC_SCALE else CHAIN_IMPORT


def _chain_kind(code: Int, first: Int) -> Int:
    """The kind word the step's own launch carries. The tape's maps (6..12): autograd/ops.mojo RELU .. SCALE, 10..16, in
    the codes' order (`Tape.relu` .. `Tape.scale`). The four pairs (2..5): ADD .. DIVIDE, 1..4. The import family's maps:
    what `OpsSession._import_op` hands `imp_unary` for the code (gelu's kind by its approximate word; 57..64 in the
    kinds' order, IMP_ABS .. IMP_RECIPROCAL)."""
    if code >= _C_ADD and code <= _C_DIV:
        return code - 1
    if code >= _C_RELU and code <= OPC_SCALE:
        return code + 4
    if code == _C_ERF:
        return IMP_ERF
    if code == OPC_GELU:
        return IMP_GELU_TANH if first == 1 else IMP_GELU_ERF
    if code == _C_SOFTPLUS:
        return IMP_SOFTPLUS
    if code == _C_SILU:
        return IMP_SILU
    if code == OPC_LEAKY_RELU:
        return IMP_LEAKY_RELU
    if code == OPC_ELU:
        return IMP_ELU
    if code == OPC_HARD_SIGMOID:
        return IMP_HARD_SIGMOID
    if code == OPC_HARD_SWISH:
        return IMP_HARD_SWISH
    if code == OPC_CLIP:
        return IMP_CLIP
    if code >= _C_ABS and code <= _C_RECIPROCAL:
        return IMP_ABS + (code - _C_ABS)
    if code == OPC_POW:
        return IMP_POW_SCALAR
    return IMP_NOT  # OPC_LOGICAL of one operand, kind word 0


def _pair_kind(code: Int, first: Int) -> Int:
    """The kind word a pair's own launch carries: the tape's four (2..5: ADD .. DIVIDE, 1..4), or (lane w1199) what
    `OpsSession._import_op` hands `imp_binary` for the code: pow of two tensors, minimum, maximum; a comparison by its
    kind word (IMP_EQ + it); logical and / or by theirs (1, 2)."""
    if code <= _C_DIV:
        return code - 1
    if code == OPC_POW:
        return IMP_POW
    if code == OPC_MINIMUM:
        return IMP_MINIMUM
    if code == OPC_MAXIMUM:
        return IMP_MAXIMUM
    if code == OPC_COMPARE:
        return IMP_EQ + first
    return IMP_AND if first == 1 else IMP_OR  # OPC_LOGICAL of two operands


def _chain_place(
    same: Bool, low_rank: Bool, rows: Int, cols: Int, operand_rows: Int, operand_cols: Int, fits: Bool,
) -> Int:
    """Where output word t's operand word lies (autograd/import_ops.mojo CHAIN_AT_*), or _NO_PLACE (the module note).
    `same`: the operand has the register's very shape; `low_rank`: both have rank at most 2; `fits`: the operand
    broadcasts to the register's shape and the answer keeps it; the rest are the two matrix views."""
    if same:
        return CHAIN_AT_SAME
    if not low_rank or not fits:
        return _NO_PLACE
    if operand_rows == rows and operand_cols == cols:
        return CHAIN_AT_SAME
    if operand_rows == 1 and operand_cols == cols:
        return CHAIN_AT_ROW
    if operand_rows == rows and operand_cols == 1:
        return CHAIN_AT_COLUMN
    if operand_rows == 1 and operand_cols == 1:
        return CHAIN_AT_ONE
    return _NO_PLACE


def _broadcasts_into(whole: ShapeN, operand: ShapeN) -> Bool:
    """Whether `operand` broadcasts to `whole` (the register's shape) under the NumPy rule with the answer of that
    shape: no more dims than it, and each dim, aligned from the right, the register's or 1. Never raises: a pair that
    does not fit is the step's own to refuse."""
    if operand.ndim > whole.ndim:
        return False
    for j in range(operand.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
        var mine = operand.d[operand.ndim - 1 - j]
        if mine != 1 and mine != whole.d[whole.ndim - 1 - j]:
            return False
    return True


def _operand_place(tape: Tape, whole: Tensor, operand: Tensor) raises -> Int:
    """`_chain_place` of `operand` against the register `whole`, from the tape's own shapes and matrix views (no value is
    read, nothing is launched)."""
    var shape = tape.shape_of(whole)
    var theirs = tape.shape_of(operand)
    return _chain_place(theirs.same(shape), shape.ndim <= 2 and theirs.ndim <= 2, tape.rows(whole), tape.cols(whole),
                        tape.rows(operand), tape.cols(operand), _broadcasts_into(shape, theirs))


@always_inline
def _slot_of(a: Args, bound: Int, buf: FP) -> Int:
    """The slot (1 .. `bound`) that already holds `buf`, or 0: one buffer is bound to one slot of a launch
    (autograd/ops.mojo, the file's note)."""
    var at = Int(buf)
    if bound >= 1 and Int(a.p1) == at:
        return 1
    if bound >= 2 and Int(a.p2) == at:
        return 2
    if bound >= 3 and Int(a.p3) == at:
        return 3
    if bound >= 4 and Int(a.p4) == at:
        return 4
    if bound >= 5 and Int(a.p5) == at:
        return 5
    if bound >= 6 and Int(a.p6) == at:
        return 6
    if bound >= 7 and Int(a.p7) == at:
        return 7
    return 0


@always_inline
def _slot_bind(mut a: Args, slot: Int, buf: FP):
    if slot == 2:
        a.p2 = buf
    elif slot == 3:
        a.p3 = buf
    elif slot == 4:
        a.p4 = buf
    elif slot == 5:
        a.p5 = buf
    elif slot == 6:
        a.p6 = buf
    else:
        a.p7 = buf


@always_inline
def _word_set(mut a: Args, step: Int, word: Int):
    if step == 0:
        a.i3 = word
    elif step == 1:
        a.i4 = word
    elif step == 2:
        a.i5 = word
    elif step == 3:
        a.i6 = word
    elif step == 4:
        a.i7 = word
    else:
        a.i8 = word


@always_inline
def _pair_set(mut a: Args, pair: Int, first: Float32, second: Float32):
    if pair == 0:
        a.f0 = first
        a.f1 = second
    elif pair == 1:
        a.f2 = first
        a.f3 = second
    elif pair == 2:
        a.f4 = first
        a.f5 = second
    else:
        a.f6 = first
        a.f7 = second


def chain_through(ints: List[Int]) -> Bool:
    """WHICH CHAINS A GRADIENT MAY FLOW THROUGH AS ONE NODE (lane w1199): the one place that says it. Today: the chain's
    first word carries CHAIN_THROUGH, which the graph passes write on the chains of a TRAINING STEP's description and
    on no other (autograd/op_declared.mojo THE CHAIN'S WORDS): a fit's step runs the first-order backward alone, which
    knows the recorded chain's rule; a create_graph backward knows the steps' own nodes only. When the planner's step
    record exists (the one record of what a training step holds, recomputes and fuses), this function is pointed at it
    and nothing else changes. False in a build without the experiment's define."""
    comptime if CHAIN_BACKWARD:
        return len(ints) > 0 and (ints[0] & CHAIN_THROUGH) != 0
    else:
        return False


@always_inline
def _place_axis(place: Int) -> Int:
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
            var axis = _place_axis(place)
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


def chain_steps(ints: List[Int], fs: List[Float32], operands: Int) raises -> Int:
    """The number of steps of a chain's words (autograd/op_declared.mojo THE CHAIN'S WORDS), every word of them checked:
    words the graph passes did not make are refused by name before a step is read. Once a chain node of a run: one walk
    over at most six steps."""
    var word = ints[0] if len(ints) > 0 else 0
    var steps = word & CHAIN_STEPS_MASK
    # (word [0]: the count, alone or with the mark of a training step's chain; anything else is no chain's word)
    # (lane w1199: a reduction may be the last step, after at most CHAIN_MAX_STEPS others: `op_chain_fold`)
    if (word != steps and word != steps + CHAIN_THROUGH) or steps < 2 or steps > CHAIN_MAX_STEPS + 1 or operands < 1:
        raise Error("ops: a chain holds 2 to " + String(CHAIN_MAX_STEPS) + " steps and at least one operand")
    var at = 1
    var f_at = 0
    var folds = False
    for step in range(steps):  # small-loop(a chain's steps: at most six and a reduction)
        if at + 4 > len(ints):
            raise Error("ops: a chain's words end early")
        var code = ints[at]
        var a0 = ints[at + 1]
        var a1 = ints[at + 2]
        var ni = ints[at + 3]
        if ni < 0 or at + 5 + ni > len(ints):
            raise Error("ops: a chain's words end early")
        var nf = ints[at + 4 + ni]
        if nf < 0 or f_at + nf > len(fs):
            raise Error("ops: a chain's words end early")
        var pair_step = a1 != CHAIN_NONE
        if (step == steps - 1 and not pair_step and a0 == CHAIN_REG
                and op_chain_fold(code, 1, ni, _first_int(ints, at + 4, ni))):
            folds = True  # (the chain ends in a reduction of the step before it)
            at += 5 + ni
            f_at += nf
            continue
        var said = op_chain_step(code, 2 if pair_step else 1, ni, _first_int(ints, at + 4, ni), nf,
                                 _float_at(fs, f_at, 0, nf), _float_at(fs, f_at, 1, nf))
        if said == CHAIN_STEP_NONE or (said == CHAIN_STEP_PAIR) != pair_step:
            raise Error("ops: a chain holds a step that is none of its operations (code " + String(code) + ")")
        if a0 != CHAIN_REG and (a0 < 0 or a0 >= operands):
            raise Error("ops: a chain's step names an operand the chain does not have")
        if pair_step:
            if a1 != CHAIN_REG and (a1 < 0 or a1 >= operands):
                raise Error("ops: a chain's step names an operand the chain does not have")
            if a0 != CHAIN_REG and a1 != CHAIN_REG:
                raise Error("ops: a chain's step reads neither the step before it nor the first operand")
        elif a0 != CHAIN_REG:
            raise Error("ops: a chain's map reads the step before it")
        at += 5 + ni
        f_at += nf
    if steps > CHAIN_MAX_STEPS and not folds:
        raise Error("ops: a chain holds 2 to " + String(CHAIN_MAX_STEPS) + " steps and at least one operand")
    return steps


def chain_launch[E: Exec](
    mut tape: Tape, mut ex: E, x: List[Tensor], ints: List[Int], fs: List[Float32],
) raises -> Optional[Tensor]:
    """The chain's answer from ONE launch (a tensor of the first operand's shape; with no gradient, or, for a training
    step's chain whose operands a gradient flows to, recorded as one node: the module note, THE BACKWARD), or nothing
    where the one launch does not serve this run (the module note): then nothing was launched or recorded here (an
    operand's pending view may have been filled, as the step that reads it fills it), and the caller runs the steps.
    Damaged words are refused in words.

    The launch, and so the chain's kernel, is compiled only into a build made with -D MOJOLEARN_GRAPH_CHAIN_FUSION
    (CHAIN_KERNEL: the experiment that makes chains, default off). A build without it forms no chain, instantiates no
    kernel of OP_IMP_CHAIN_FWD on any column, and answers nothing here (a chain handed to it by hand runs its steps)."""
    comptime assert FAST_BUILD or not is_defined["MOJOLEARN_GRAPH_FAST_FMA_CHAIN"](), "MOJOLEARN_GRAPH_FAST_FMA_CHAIN is a `fast` relaxation: an `identical` build does not take it"
    comptime if CHAIN_KERNEL:
        return _chain_launch(tape, ex, x, ints, fs)
    else:
        return None


def _chain_launch[E: Exec](
    mut tape: Tape, mut ex: E, x: List[Tensor], ints: List[Int], fs: List[Float32],
) raises -> Optional[Tensor]:
    """`chain_launch` in a build that holds the chain's kernel."""
    comptime assert CHAIN_MAX_STEPS == CHAIN_KERNEL_STEPS, "the chain's step count and its kernel's differ"
    comptime assert CHAIN_MAX_FLOAT_STEPS == CHAIN_KERNEL_FLOAT_PAIRS, "the chain's float steps and its kernel's differ"
    var operands = len(x)
    var steps = chain_steps(ints, fs, operands)
    if operands > CHAIN_KERNEL_SLOTS:
        return None
    # lane w1199: a chain that ends in a reduction: `steps` is the elementwise steps from here on (the launch's)
    var fold_at = _fold_at(ints, steps)
    if fold_at >= 0:
        steps -= 1
    # lane w1199: the operands a gradient flows to, a bit an operand (0: the chain records nothing, as before that lane)
    var wanted = 0
    if tape.is_recording():
        for j in range(operands):  # small-loop(a chain's operands: at most seven)
            if tape.requires_grad(x[j]):
                if not chain_through(ints):
                    return None
                wanted |= 1 << j
    # THE LEAD: the operand whose shape is every step's (the register's first word). Operand 0; or, where the first step
    # has two operands and operand 0 is the one that broadcasts (a row, a column or one word against the other), that
    # step's other operand: the unfused step's answer has the larger operand's shape either way, and the step word says
    # on which side the register stands
    var lead = 0
    var first_other = CHAIN_REG
    if ints[3] != CHAIN_NONE:
        first_other = ints[3] if ints[2] == CHAIN_REG else ints[2]
    if first_other != CHAIN_REG and _operand_place(tape, x[0], x[first_other]) == _NO_PLACE:
        if _operand_place(tape, x[first_other], x[0]) == _NO_PLACE:
            return None
        lead = first_other
    var shape = tape.shape_of(x[lead])
    var rows = tape.rows(x[lead])
    var cols = tape.cols(x[lead])
    var n = shape.count()
    if n < 1 or rows * cols != n:
        return None
    # THE FIRST WALK (the words were checked by `chain_steps`): every operand's place found, before anything is read or
    # launched. (The first step's operand was placed above, against the lead.)
    var at = 1
    var float_steps = 0
    for step in range(steps):  # small-loop(a chain's steps: at most six)
        var code = ints[at]
        var a0 = ints[at + 1]
        var a1 = ints[at + 2]
        var ni = ints[at + 3]
        if a1 != CHAIN_NONE and step > 0:
            var other = a1 if a0 == CHAIN_REG else a0
            if other != CHAIN_REG and _operand_place(tape, x[lead], x[other]) == _NO_PLACE:
                return None
        if op_chain_floats(code) and a1 == CHAIN_NONE:  # (a map's floats; pow of two tensors carries none)
            float_steps += 1
        at += 5 + ni
    if float_steps > CHAIN_MAX_FLOAT_STEPS:
        return None
    # THE SECOND WALK: the launch's words. Each operand's buffer is read here (a pending view is filled once, as the
    # step that read it would have filled it) and bound to one slot
    var a = Args()
    a.i0 = steps
    a.i1 = rows
    a.i2 = cols
    a.p1 = tape.value_of(ex, x[lead])
    var bound = 1
    var pairs = 0
    # lane w1199 (three integer words, kept for a recorded chain): each operand's slot (three bits an operand), where
    # its word lies (two bits an operand), and how many times the steps read each slot (four bits a slot; the lead's
    # first word is one reading of slot 1)
    var edge_slots = 1 << (3 * lead)
    var edge_places = 0
    var slot_reads = 1 << 4
    var served = True  # the chain's backward serves every operand that wants a gradient (the conditions below)
    at = 1
    var f_at = 0
    for step in range(steps):  # small-loop(a chain's steps: at most six)
        var code = ints[at]
        var a0 = ints[at + 1]
        var a1 = ints[at + 2]
        var ni = ints[at + 3]
        var nf = ints[at + 4 + ni]
        var first = _first_int(ints, at + 4, ni)
        var family = _chain_family(code)
        var kind = _chain_kind(code, first)
        var slot = 0
        var place = CHAIN_AT_SAME
        if a1 != CHAIN_NONE:
            kind = _pair_kind(code, first)
            # the register is the step's first operand (CHAIN_PAIR) or its second (CHAIN_PAIR_REVERSED); in the first
            # step of a chain led by its other operand, the two stand the other way round
            var register_first = a0 == CHAIN_REG
            var other = a1 if register_first else a0
            if step == 0 and lead != 0:
                register_first = not register_first
                other = 0
            family = CHAIN_PAIR if register_first else CHAIN_PAIR_REVERSED
            if other != CHAIN_REG:
                place = _operand_place(tape, x[lead], x[other])
                var buf = tape.value_of(ex, x[other])
                slot = _slot_of(a, bound, buf)
                if slot == 0:
                    bound += 1
                    slot = bound
                    _slot_bind(a, slot, buf)
                edge_slots |= slot << (3 * other)
                edge_places |= place << (2 * other)
                slot_reads += 1 << (4 * slot)
                # an import-family pair's rule writes an operand's gradient elementwise only where the operand has the
                # output's very shape (autograd/import_api.mojo `_binary_vjp`: saved.i6 / i7); any other operand of it
                # takes that rule's own fold, which the chain's backward does not make: the steps then
                if (code > _C_DIV and ((wanted >> other) & 1) != 0
                        and not tape.shape_of(x[other]).same(shape)):
                    served = False
            elif step == 0:
                slot_reads += 1 << 4  # (x op x at the first step: the lead's word is read twice)
        var pair = 0
        if op_chain_floats(code) and a1 == CHAIN_NONE:
            pair = pairs
            pairs += 1
            if code == OPC_HARD_SWISH:
                # x * hard_sigmoid(x) with alpha = 1/6 and beta = 1/2, as `OpsSession._import_op` hands them
                _pair_set(a, pair, identical_div(Float32(1), Float32(6)), Float32(0.5))
            elif code == OPC_HARD_SIGMOID or code == OPC_CLIP:
                _pair_set(a, pair, _float_at(fs, f_at, 0, nf), _float_at(fs, f_at, 1, nf))
            else:
                # one parameter (scale's factor, leaky_relu's and elu's alpha, pow's exponent); the second word is the 0
                # its own launch carries
                _pair_set(a, pair, _float_at(fs, f_at, 0, nf), Float32(0))
        var word = chain_step_word(family, kind, slot, place, pair)
        if a1 != CHAIN_NONE and code > _C_DIV:
            word |= CHAIN_PAIR_IMPORT  # (lane w1199: the import family's pair, autograd/import_ops.mojo `chain_value`)
        _word_set(a, step, word)
        at += 5 + ni
        f_at += nf
    # lane w1199 (THE BACKWARD's condition, before anything is launched): the buffer of every operand a gradient flows to
    # is read by one step, once. (An operand's pending view may have been filled above, as the step that reads it fills
    # it; the steps then find it filled.)
    if wanted != 0:
        if not served:
            return None
        for j in range(operands):  # small-loop(a chain's operands: at most seven)
            if ((wanted >> j) & 1) == 0:
                continue
            var its = (edge_slots >> (3 * j)) & 7
            if its == 0 or ((slot_reads >> (4 * its)) & 15) != 1:
                return None
    # lane w1199 (A CHAIN INTO A REDUCTION): the chain ends in a sum or a mean, no gradient flows, a float pair is free
    # for the fold's factor and the tape's fold word is not armed for this reduction: the fold's own leaves compute the
    # chain's words (no launch of the chain, no stored words). Otherwise the chain's launch, then the tape's reduction
    # of its value: the recorded operation itself.
    if fold_at >= 0:
        var fold_axis = _fold_axis(ints, fold_at)
        if (CHAIN_FOLD and wanted == 0 and pairs < CHAIN_KERNEL_FLOAT_PAIRS
                and not (fold_axis == AXIS_ALL and tape._word_armed)):
            return Optional[Tensor](_chain_fold(tape, ex, a, _fold_mean(ints, fold_at), fold_axis, shape, rows, cols))
    var output = tape.reserve(ex, n)
    a.p0 = output
    _launch_forward(ex, a, n, wanted == 0)
    var answer = _chain_answer(tape, ex, x, a, output, shape, wanted, edge_slots, edge_places, rows, cols)
    if fold_at >= 0:
        var axis = _fold_axis(ints, fold_at)
        if _fold_mean(ints, fold_at):
            return Optional[Tensor](tape.mean(ex, answer, axis))
        return Optional[Tensor](tape.sum(ex, answer, axis))
    return Optional[Tensor](answer)


def _launch_forward[E: Exec](mut ex: E, a: Args, n: Int, free: Bool) raises:
    """The chain's forward launch (OP_IMP_CHAIN_FWD). `fast` ALONE, behind its define (autograd/chain_ops_fast.mojo
    GRAPH_FAST_FMA_CHAIN, lane w1199): where the chain records no gradient (`free`) and holds a multiply that the next
    step's add or subtract takes, the launch is that module's, the pair one fused multiply-add. The dispatch only: no
    `identical` build compiles a statement of it, and defining the switch there is a compile error (`chain_launch`)."""
    comptime if FAST_BUILD:
        from autograd.chain_ops_fast import GRAPH_FAST_FMA_CHAIN, chain_fma_mark
        comptime if GRAPH_FAST_FMA_CHAIN:
            if free:
                var marked = a
                if chain_fma_mark(marked):
                    ex.launch[OP_CHN_FWD_FMA](marked, n)
                    return
    ex.launch[OP_IMP_CHAIN_FWD](a, n)


def _chain_answer[E: Exec](
    mut tape: Tape, mut ex: E, x: List[Tensor], a: Args, output: FP, shape: ShapeN, wanted: Int, edge_slots: Int,
    edge_places: Int, rows: Int, cols: Int,
) raises -> Tensor:
    """The tensor of a chain's launched words: a value with no gradient where no operand wants one; else (lane w1199,
    THE BACKWARD) the recorded chain: a custom node over the operands that keeps the launch's own words, which operands
    want a gradient and where each is bound, and the partials of the largest fold a broadcast operand's gradient takes
    (none where every fold is one leaf an output)."""
    if wanted == 0:
        return tape.variable_nd(ex, output, shape, False)
    comptime if CHAIN_BACKWARD:
        var saved = a
        saved.p0 = dummy_ptr()
        saved.i9 = wanted
        saved.i10 = edge_slots
        var room = 0
        for j in range(len(x)):  # small-loop(a chain's operands: at most seven)
            var place = (edge_places >> (2 * j)) & 3
            if ((wanted >> j) & 1) == 0 or place == CHAIN_AT_SAME:
                continue
            var axis = _place_axis(place)
            if not fold_single_launch(rows, cols, axis):
                room = max(room, fold_partials(rows, cols, axis))
        if room > 0:
            saved.p10 = tape.reserve(ex, room)
        return tape.custom_nd(ex, x, output, shape, CHAIN_TAG, saved)
    else:
        # (unreachable: `chain_through` is False in such a build, so no operand is wanted)
        raise Error("ops: a recorded chain is not in this build")


def _fold_at(ints: List[Int], steps: Int) -> Int:
    """Where the last step's words start when the chain ends in a reduction (`chain_steps` checked the words), else -1.
    One walk over the steps' counts."""
    var at = 1
    for _ in range(steps - 1):  # small-loop(a chain's steps: at most six before the last)
        at += 5 + ints[at + 3]
    if ints[at + 2] == CHAIN_NONE and op_chain_fold(ints[at], 1, ints[at + 3], _first_int(ints, at + 4, ints[at + 3])):
        return at
    return -1


def _fold_axis(ints: List[Int], at: Int) -> Int:
    """The reduction's axis over the matrix view: sum's and mean's own word (-1, 0, 1); the rank-N forms a chain admits
    reduce every word."""
    if ints[at] == OPC_SUM or ints[at] == OPC_MEAN:
        return ints[at + 4]
    return AXIS_ALL


def _fold_mean(ints: List[Int], at: Int) -> Bool:
    return ints[at] == OPC_MEAN or ints[at] == OPC_MEAN_N


def _chain_fold[E: Exec](
    mut tape: Tape, mut ex: E, table: Args, mean: Bool, axis: Int, shape: ShapeN, rows: Int, cols: Int,
) raises -> Tensor:
    """sum (or mean) of a chain's words over `axis` of its matrix view as the fold's own launches, the chain's word
    computed in the leaf (autograd/chain_ops.mojo A CHAIN INTO A REDUCTION): autograd/tape.mojo `_reduce`'s statements
    with the leaves' launch replaced: its output's extents, its factor (1, or 1 / count by `identical_div`), the fold's
    geometry and tree (autograd/fold.mojo `blocked_fold`), and its answer's shape (the leading dims and (1,) for an
    axis-1 fold of a tensor of rank 3 or more). `table`: the chain's launch words, with a float pair free. The answer
    carries no gradient (the caller made sure none flows)."""
    comptime if CHAIN_FOLD:
        var out_rows = rows if axis == AXIS_COLS else 1
        var out_cols = cols if axis == AXIS_ROWS else 1
        var count = fold_extent(rows, cols, axis)
        var output = tape.reserve(ex, out_rows * out_cols)
        var factor = identical_div(Float32(1), Float32(count)) if mean else Float32(1)
        var a = table
        a.f6 = factor
        var single = fold_single_launch(rows, cols, axis)
        a.i11 = (axis + 1) | (CHN_FOLD_SINGLE if single else 0)
        var outputs = fold_outputs(rows, cols, axis)
        if single:
            a.p10 = output
            ex.launch[OP_CHN_FOLD_PART](a, outputs)
        else:
            var partials = tape.reserve(ex, fold_partials(rows, cols, axis))
            a.p0 = partials
            ex.launch[OP_CHN_FOLD_PART](a, ((count + AG_FOLD_LEAF - 1) // AG_FOLD_LEAF) * outputs)
            blocked_fold_finish(ex, output, partials, rows, cols, axis, factor)
        if axis == AXIS_COLS:
            if shape.ndim >= 3:
                return tape.variable_nd(ex, output, shape.with_last(1), False)
            return tape.variable_nd(ex, output, ShapeN.matrix(rows, 1), False)
        return tape.variable(ex, output, out_rows, out_cols, False)
    else:
        raise Error("ops: a chain's own reduction is not in this build")
