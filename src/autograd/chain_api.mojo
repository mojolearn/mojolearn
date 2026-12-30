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

CARE. Once per chain node of a run: two walks over at most six steps' words, no list, no allocation but the output's
own storage; nothing per element is decided here. State: none."""
from std.sys.compile import is_defined
from sequence.exec_trait import Exec
from sequence.ops import Args, FP
from checks.numerics import identical_div
from autograd.tape import Tape, Tensor
from autograd.rankn import ShapeN
from autograd.op_declared import (
    CHAIN_MAX_STEPS, CHAIN_MAX_FLOAT_STEPS, CHAIN_REG, CHAIN_NONE, CHAIN_STEP_NONE, CHAIN_STEP_PAIR, op_chain_step,
    op_chain_floats, OPC_SCALE, OPC_GELU, OPC_LEAKY_RELU, OPC_ELU, OPC_HARD_SIGMOID, OPC_HARD_SWISH, OPC_CLIP, OPC_POW,
)
from autograd.import_ops import (
    OP_IMP_CHAIN_FWD, CHAIN_KERNEL_STEPS, CHAIN_KERNEL_FLOAT_PAIRS, CHAIN_KERNEL_SLOTS, CHAIN_TAPE, CHAIN_IMPORT,
    CHAIN_PAIR, CHAIN_PAIR_REVERSED, CHAIN_AT_SAME, CHAIN_AT_ROW, CHAIN_AT_COLUMN, CHAIN_AT_ONE, chain_step_word,
    IMP_ERF, IMP_GELU_ERF, IMP_GELU_TANH, IMP_SOFTPLUS, IMP_SILU, IMP_LEAKY_RELU, IMP_ELU, IMP_HARD_SIGMOID,
    IMP_HARD_SWISH, IMP_CLIP, IMP_ABS, IMP_NOT, IMP_POW_SCALAR,
)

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


def chain_steps(ints: List[Int], fs: List[Float32], operands: Int) raises -> Int:
    """The number of steps of a chain's words (autograd/op_declared.mojo THE CHAIN'S WORDS), every word of them checked:
    words the graph passes did not make are refused by name before a step is read. Once a chain node of a run: one walk
    over at most six steps."""
    var steps = ints[0] if len(ints) > 0 else 0
    if steps < 2 or steps > CHAIN_MAX_STEPS or operands < 1:
        raise Error("ops: a chain holds 2 to " + String(CHAIN_MAX_STEPS) + " steps and at least one operand")
    var at = 1
    var f_at = 0
    for _ in range(steps):  # small-loop(a chain's steps: at most six)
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
    return steps


def chain_launch[E: Exec](
    mut tape: Tape, mut ex: E, x: List[Tensor], ints: List[Int], fs: List[Float32],
) raises -> Optional[Tensor]:
    """The chain's answer from ONE launch (a tensor of the first operand's shape, no gradient), or nothing where the one
    launch does not serve this run (the module note): then nothing was launched, read or recorded here, and the caller
    runs the steps. Damaged words are refused in words.

    The launch, and so the chain's kernel, is compiled only into a build made with -D MOJOLEARN_GRAPH_CHAIN_FUSION
    (CHAIN_KERNEL: the experiment that makes chains, default off). A build without it forms no chain, instantiates no
    kernel of OP_IMP_CHAIN_FWD on any column, and answers nothing here (a chain handed to it by hand runs its steps)."""
    comptime if CHAIN_KERNEL:
        return _chain_launch(tape, ex, x, ints, fs)
    else:
        var nothing: Optional[Tensor] = None
        return nothing


def _chain_launch[E: Exec](
    mut tape: Tape, mut ex: E, x: List[Tensor], ints: List[Int], fs: List[Float32],
) raises -> Optional[Tensor]:
    """`chain_launch` in a build that holds the chain's kernel."""
    comptime assert CHAIN_MAX_STEPS == CHAIN_KERNEL_STEPS, "the chain's step count and its kernel's differ"
    comptime assert CHAIN_MAX_FLOAT_STEPS == CHAIN_KERNEL_FLOAT_PAIRS, "the chain's float steps and its kernel's differ"
    var none: Optional[Tensor] = None
    var operands = len(x)
    var steps = chain_steps(ints, fs, operands)
    if operands > CHAIN_KERNEL_SLOTS:
        return none
    if tape.is_recording():
        for j in range(operands):  # small-loop(a chain's operands: at most seven)
            if tape.requires_grad(x[j]):
                return none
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
            return none
        lead = first_other
    var shape = tape.shape_of(x[lead])
    var rows = tape.rows(x[lead])
    var cols = tape.cols(x[lead])
    var n = shape.count()
    if n < 1 or rows * cols != n:
        return none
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
                return none
        if op_chain_floats(code):
            float_steps += 1
        at += 5 + ni
    if float_steps > CHAIN_MAX_FLOAT_STEPS:
        return none
    # THE SECOND WALK: the launch's words. Each operand's buffer is read here (a pending view is filled once, as the
    # step that read it would have filled it) and bound to one slot
    var a = Args()
    a.i0 = steps
    a.i1 = rows
    a.i2 = cols
    a.p1 = tape.value_of(ex, x[lead])
    var bound = 1
    var pairs = 0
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
        var slot = 0
        var place = CHAIN_AT_SAME
        if a1 != CHAIN_NONE:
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
        var pair = 0
        if op_chain_floats(code):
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
        _word_set(a, step, chain_step_word(family, _chain_kind(code, first), slot, place, pair))
        at += 5 + ni
        f_at += nf
    var output = tape.reserve(ex, n)
    a.p0 = output
    ex.launch[OP_IMP_CHAIN_FWD](a, n)
    return Optional[Tensor](tape.variable_nd(ex, output, shape, False))
