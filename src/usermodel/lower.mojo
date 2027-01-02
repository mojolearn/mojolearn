# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The LOWERING of a user model (lane nf-usermodels, 2026-12-01): an autograd captured program, in the record form
`program_words` writes (autograd/program.mojo) and `Program.save` stores, into the plan the evaluator runs
(usermodel/words.mojo). Host only, typed Mojo, once per public call, before any work (a refusal names the node, its
operation and the supported alternative). No loop here runs over data during sampling or minimization.

THE RECORD (autograd/program.mojo `program_words`): ints [version, n_in, (ndim, dims...) per input, (version 2 and
3) one kind word per input, n_params, (ndim, dims...) per parameter, (version 3) one kind word per parameter, n_nodes,
per node (code, n_args, the refs, n_ints, the ints, n_floats), n_out, the output refs, (ndim, dims...) per output];
floats: every node's float arguments in node order. A ref r >= 0 is input r (r < n_in) or node r - n_in; r < 0 is
parameter -r - 1. The parameters' values come from the checkpoint's payload (one block per parameter, in order).

THE LANGUAGE (the operation codes are autograd/ops_api.mojo OPS_*, the record's own words; tensors of one or two
dimensions, NumPy broadcasting with a one-dimensional (k,) read as a row (1, k)):
    add 2, sub 3, mul 4, div 5, pow 65 (two tensors, or one and floats [exponent]), minimum 66, maximum 67
    scale 12 (floats [factor]), exp 9, log 10, sqrt 11, sigmoid 7, tanh 8, softplus 50, abs 57, sin 61, cos 62,
    reciprocal 64, relu 6, erf 48
    where 68 (three tensors: the condition, what is taken where it is not 0, what else) and a comparison 69 (two tensors; ints [kind: 0 eq,
    1 gt, 2 lt, 3 ge, 4 le, 5 ne]), 1 or 0, with no gradient in what is compared (lane w1474)
    log1p 320, expm1 321, arctan 322, arcsin 323, tan 324 (lane w1474: usermodel/elementary.mojo; the library's own programs hold them, and
    a Session that loads one replays them: autograd/special_session.mojo)
    sum 15 and mean 16 (ints [axis]: -1 every element, 0 the columns' sums (1, C), 1 the rows' sums (R, 1)); sum_n 35
    and mean_n 36 (ints [keepdims, axes...], no axes: every element)
    matmul 1 and matmul_n 38 (two matrices), transpose 13, reshape 14 (ints [rows, cols]) and reshape_n 33 (ints [0,
    dims...], one dimension may be -1), full 30 (ints [dims...], floats [value]), detach 29
    a slice x[start:stop:step] or a piece of a split 40 (ints [axis, piece, mode, ...], autograd/ops_api.mojo
    OPS_NARROW), concat 39 (any number of tensors; ints [axis]), pad 73 (ints [before by axis..., after by axis...],
    floats [value]): what couples neighbours without a matrix (lane S9). They are strided copies (`_join_parts`), and a
    slice whose words lie together is its operand's words again, no instruction
Everything else (softmax, linear, convolutions, losses, indexing by values, control flow) is refused by name: write it from
the operations above. A mean is the sum times the float32 word 1 / K (`_nd_div`), a fixed product.

THE PLAN'S NUMBERS are float32 words. `um_widen_plan` makes the plan of a 64-bit evaluation, whose numbers are the ones
the caller wrote (autograd/program_literals.mojo) and 1 / K in float64.

THE PLAN'S SCRATCH: every input and every node result gets its own words (S in total; a reshape names its operand's
words again: no copy; so does a slice of words that lie together, from the slice's first word on). Each instruction
writes the words after the last one's. Module state: none.

A PROGRAM THAT HOLDS A FUNCTION NODE (Session.function, record codes 310 and 311; lane w883) is refused by the
function's name (`_refuse_function_node`, which says why by reading usermodel/eval.mojo). DERIVED FORMS of a saved
program (`um_record_value`: the `program` value given as the list of two strs [form, path], form "rot", "dot" or
"rot+dot"; `_derive_record`) are the same record with its inputs in another order or its output contracted to one
value: what the derivative rules of the solvers ask the solvers themselves (optimize/rules_solvers.mojo). A
path is a str and a form a list, so no path is read as a form; a path pays one length test.
"""
from training.checkpoint import read_checkpoint_unchecked, CKPT_SECTION_PROGRAM
from autograd.program_literals import ProgramLiterals, program_literals_read
from autograd.program_table import program_record_start, program_record_tail  # lane w1098
from checks.numerics import _nd_div
from core.d64_words import dfrom_f32, dw
from usermodel.arith import int_word, int_word64, word_int
from usermodel.words import (
    UM_MAGIC, UM_VERSION, UH_MAGIC, UH_VERSION, UH_NINST, UH_SLOTS, UH_D, UH_NIN, uh_in_size, uh_in_slot,
    UH_INST, UH_CONST, UH_NCONST, UH_OUT, UH_OUTN, UH_OUT_ROWS, UH_OUT_COLS, UH_WORDS, UI_WORDS, UI_OP,
    UI_DST, UI_A, UI_B, UI_F, um_is_binary, UO_ADD,
    UO_SUB, UO_MUL, UO_DIV, UO_POW, UO_MIN, UO_MAX, UO_POWF, UO_SCALE, UO_EXP, UO_LOG, UO_SQRT, UO_SIGMOID, UO_TANH,
    UO_SOFTPLUS, UO_ABS, UO_SIN, UO_COS, UO_RECIP, UO_RELU, UO_ERF, UO_COPY, UO_DETACH, UO_REDUCE, UO_MATMUL,
    UO_EQ, UO_LE, UO_LOG1P, UO_LT, UO_NE, UO_PICK, UO_SKIP,
)
from usermodel.elementary import OPS_ARCSIN, OPS_ARCTAN, OPS_EXPM1, OPS_LOG1P, OPS_TAN  # lane w1474

# The record's operation codes (autograd/ops_api.mojo OPS_*; the words a saved program holds).
comptime _OPS_MATMUL = 1
comptime _OPS_ADD = 2
comptime _OPS_SUB = 3
comptime _OPS_MUL = 4
comptime _OPS_DIV = 5
comptime _OPS_RELU = 6
comptime _OPS_SIGMOID = 7
comptime _OPS_TANH = 8
comptime _OPS_EXP = 9
comptime _OPS_LOG = 10
comptime _OPS_SQRT = 11
comptime _OPS_SCALE = 12
comptime _OPS_TRANSPOSE = 13
comptime _OPS_RESHAPE = 14
comptime _OPS_SUM = 15
comptime _OPS_MEAN = 16
comptime _OPS_DETACH = 29
comptime _OPS_FULL = 30
comptime _OPS_RESHAPE_N = 33
comptime _OPS_SUM_N = 35
comptime _OPS_MEAN_N = 36
comptime _OPS_MATMUL_N = 38
comptime _OPS_CONCAT = 39
comptime _OPS_NARROW = 40
comptime _OPS_ERF = 48
comptime _OPS_SOFTPLUS = 50
comptime _OPS_ABS = 57
comptime _OPS_SIN = 61
comptime _OPS_COS = 62
comptime _OPS_RECIPROCAL = 64
comptime _OPS_POW = 65
comptime _OPS_MINIMUM = 66
comptime _OPS_MAXIMUM = 67
comptime _OPS_PAD = 73
#: (lane w1474: the reverse pass alone read these two before the evaluator had them)
comptime _OPS_WHERE = 68
comptime _OPS_COMPARE = 69
#: lane w883: the record's codes of a Session.function node and of one more output of its call
#: (autograd/function_node.mojo): never in the language; refused by the function's name (`_refuse_function_node`)
comptime _OPS_FUNCTION = 310
comptime _OPS_FUNCTION_OUTPUT = 311



def _language() -> String:
    return String("add, sub, mul, div, pow, minimum, maximum, scale, neg, square, exp, log, sqrt, sigmoid, tanh, softplus, "
                  + "abs, sin, cos, reciprocal, relu, erf, where, eq, not_equal, greater, greater_equal, less, less_equal, sum, mean, matmul, "
                  + "transpose, reshape, slice, cat, pad, full and detach")  # (a Session's names; tools/ops/gen_catalog.py reads them into the catalog)

#: the most scratch words one evaluation may hold (S): 16 M float32 words of values
comptime UM_MAX_SLOTS = 1 << 24
#: the same for inputs of a call's own lengths, whose large evaluations are no thread's: their words are the launches'
#: (optimize/program_over.mojo GROUPS), as many as the memory holds and an integer word of the plan can name
comptime UM_MAX_SIZED_SLOTS = 1 << 30


@fieldwise_init
struct UmShape(ImplicitlyCopyable, Movable):
    """A value's shape: its rank (1 or 2) and (rows, cols); a one-dimensional (k,) is (1, k)."""
    var rank: Int
    var rows: Int
    var cols: Int

    def count(self) -> Int:
        return self.rows * self.cols


struct _Words(Movable):
    """The record being read."""
    var at: Int

    def __init__(out self):
        self.at = 0

    def take(mut self, xi: List[Int64], what: String) raises -> Int:
        if self.at >= len(xi):
            raise Error("ValueError: " + what + ": the program record ends early")
        var v = Int(xi[self.at])
        self.at += 1
        return v

    def shape(mut self, xi: List[Int64], what: String, role: String) raises -> UmShape:
        var nd = self.take(xi, what)
        # A rank-0 record shape (a scalar: autograd's sum_n / mean_n over every axis with keepdims 0, or a scalar
        # parameter) is one element, read as (1,): the value the reduce lowering below gives that node (UmShape(1, 1,
        # 1)), so a log-density ending in such a sum lowers (w60a-small; was refused "has 0 dimensions", the record's
        # output shape disagreeing with the lowering's own). Once per shape word, at lowering.
        if nd == 0:
            return UmShape(1, 1, 1)
        if nd < 0 or nd > 2:
            raise Error("ValueError: " + what + ": " + role + " has " + String(nd) + " dimensions; a user model's "
                        + "tensors have one or two")
        var d0 = self.take(xi, what)
        if nd == 1:
            if d0 < 1:
                raise Error("ValueError: " + what + ": " + role + " has an empty dimension")
            return UmShape(1, 1, d0)
        var d1 = self.take(xi, what)
        if d0 < 1 or d1 < 1:
            raise Error("ValueError: " + what + ": " + role + " has an empty dimension")
        return UmShape(2, d0, d1)


struct _Plan(Movable):
    """The plan being written: instructions, constants and the scratch count."""
    var inst: List[Float32]
    var consts: List[Float32]
    var n_inst: Int
    var slots: Int
    #: where the record's float arguments stand (`number`), one entry a pow, scale or full
    var number_index: List[Int]
    var number_place: List[Int]
    var number_count: List[Int]
    #: the instruction words whose number the lowering itself rounded (1 / K), and that number
    var wide: ProgramLiterals
    var most: Int  # the most scratch words

    def __init__(out self, most: Int):
        self.most = most
        self.inst = List[Float32]()
        self.consts = List[Float32]()
        self.n_inst = 0
        self.slots = 0
        self.number_index = List[Int]()
        self.number_place = List[Int]()
        self.number_count = List[Int]()
        self.wide = ProgramLiterals()

    def number(mut self, index: Int, place: Int, count: Int):
        """The record's float word `index` stands in `count` words of the plan from `place` on: an instruction word, or
        the constant word -place - 1 (a reference's rule)."""
        self.number_index.append(index)
        self.number_place.append(place)
        self.number_count.append(count)

    def alloc(mut self, n: Int, what: String) raises -> Int:
        var r = self.slots
        self.slots += n
        if self.slots > self.most:
            raise Error("ValueError: " + what + ": the program's values need more than " + String(self.most)
                        + " float32 words per evaluation")
        return r

    def constant(mut self, values: List[Float32], first: Int, n: Int) -> Int:
        """n words of `values` from `first` as constants; returns their reference (negative)."""
        var at = len(self.consts)
        for e in range(n):  # admission: the parameter's words, once per call
            self.consts.append(values[first + e])
        return -(at + 1)

    def fill(mut self, value: Float32, n: Int) -> Int:
        var at = len(self.consts)
        for _ in range(n):  # admission: a `full` constant's words, once per call
            self.consts.append(value)
        return -(at + 1)

    def emit(mut self, op: Int, dst: Int, a: Int, b: Int, rows: Int, cols: Int, k: Int, sar: Int, sac: Int,
             sbr: Int, sbc: Int, f: Float32):
        self.inst.append(int_word(op))
        self.inst.append(int_word(dst))
        self.inst.append(int_word(a))
        self.inst.append(int_word(b))
        self.inst.append(int_word(rows))
        self.inst.append(int_word(cols))
        self.inst.append(int_word(k))
        self.inst.append(int_word(sar))
        self.inst.append(int_word(sac))
        self.inst.append(int_word(sbr))
        self.inst.append(int_word(sbc))
        self.inst.append(f)
        self.n_inst += 1


def _unary_op(code: Int) -> Int:
    """The plan operation of a unary record code without arguments (0: not one)."""
    if code == _OPS_EXP:
        return UO_EXP
    if code == _OPS_LOG:
        return UO_LOG
    if code == _OPS_SQRT:
        return UO_SQRT
    if code == _OPS_SIGMOID:
        return UO_SIGMOID
    if code == _OPS_TANH:
        return UO_TANH
    if code == _OPS_SOFTPLUS:
        return UO_SOFTPLUS
    if code == _OPS_ABS:
        return UO_ABS
    if code == _OPS_SIN:
        return UO_SIN
    if code == _OPS_COS:
        return UO_COS
    if code == _OPS_RECIPROCAL:
        return UO_RECIP
    if code == _OPS_RELU:
        return UO_RELU
    if code == _OPS_ERF:
        return UO_ERF
    if code >= OPS_LOG1P and code <= OPS_TAN:  # (lane w1474: the two runs of numbers are one order, usermodel/elementary.mojo)
        return UO_LOG1P + (code - OPS_LOG1P)
    return 0


def _comparison(kind: Int, what: String, node: Int, mut turned: Bool) raises -> Int:
    """The plan operation of a comparison (autograd/ops_api.mojo OPS_COMPARE: 0 eq, 1 gt, 2 lt, 3 ge, 4 le, 5 ne); `turned`: of its operands in
    the other order (a > b is b < a)."""
    _need(kind >= 0 and kind <= 5, what, node, "a comparison of no known kind")
    turned = kind == 1 or kind == 3
    if kind == 0:
        return UO_EQ
    if kind == 5:
        return UO_NE
    return UO_LT if kind == 1 or kind == 2 else UO_LE


def _pair_of(mut pl: _Plan, op: Int, a: Int, sa: UmShape, b: Int, sb: UmShape, what: String, node: Int, mut shape: UmShape) raises -> Int:
    """One elementwise instruction of two values, broadcast as NumPy does; its first word, and in `shape` its shape (lane w1474: the statements the
    lowering of an operation of two values was, which a comparison and a choice now share)."""
    _need((sa.rows == sb.rows or sa.rows == 1 or sb.rows == 1)
          and (sa.cols == sb.cols or sa.cols == 1 or sb.cols == 1), what, node,
          "operands of shapes that do not broadcast")
    var rows = sb.rows if sa.rows == 1 else sa.rows
    var cols = sb.cols if sa.cols == 1 else sa.cols
    shape = UmShape(sa.rank if sa.rank >= sb.rank else sb.rank, rows, cols)
    var dst = pl.alloc(rows * cols, what)
    pl.emit(op, dst, a, b, rows, cols, 0,
            sa.cols if (sa.rows == rows and rows > 1) else 0, 1 if (sa.cols == cols and cols > 1) else 0,
            sb.cols if (sb.rows == rows and rows > 1) else 0, 1 if (sb.cols == cols and cols > 1) else 0,
            Float32(0.0))
    return dst


def _binary_op(code: Int) -> Int:
    if code == _OPS_ADD:
        return UO_ADD
    if code == _OPS_SUB:
        return UO_SUB
    if code == _OPS_MUL:
        return UO_MUL
    if code == _OPS_DIV:
        return UO_DIV
    if code == _OPS_POW:
        return UO_POW
    if code == _OPS_MINIMUM:
        return UO_MIN
    if code == _OPS_MAXIMUM:
        return UO_MAX
    return 0


def _need(cond: Bool, what: String, node: Int, text: String) raises:
    if not cond:
        raise Error("ValueError: " + what + ": node " + String(node) + ": " + text)


def _dims(ints: List[Int], first: Int, count: Int, total: Int, what: String, node: Int) raises -> UmShape:
    """A one- or two-dimensional shape from `count` dims at ints[first] (one may be -1: inferred from `total`; total
    < 0: no inference allowed)."""
    _need(count == 1 or count == 2, what, node, "a reshape or full to " + String(count) + " dimensions; a user "
          + "model's tensors have one or two")
    var d0 = ints[first]
    var d1 = ints[first + 1] if count == 2 else 1
    if total >= 0:
        if d0 == -1 and d1 > 0 and total % d1 == 0:
            d0 = total // d1
        elif d1 == -1 and d0 > 0 and total % d0 == 0:
            d1 = total // d0
    _need(d0 >= 1 and d1 >= 1, what, node, "a dimension must be positive")
    if count == 1:
        return UmShape(1, 1, d0)
    return UmShape(2, d0, d1)


# ---------------------------------------------------------------- lane S9: slices, concatenations, padding


@fieldwise_init
struct _Cut(ImplicitlyCopyable, Movable):
    """A slice as the lowering reads it: along the rows (axis 0) or the columns (axis 1) of its operand's (rows, cols), the
    positions start, start + step, .., `length` of them."""
    var axis: Int
    var start: Int
    var length: Int
    var step: Int


@fieldwise_init
struct _Part(ImplicitlyCopyable, Movable):
    """One piece of a concatenation: its element (i, j) is the word at `first` + i `by_row` + j `by_col`."""
    var first: Int
    var rows: Int
    var cols: Int
    var by_row: Int
    var by_col: Int


def _matrix_axis(axis: Int, sh: UmShape, what: String, node: Int) raises -> Int:
    """A tensor's axis as one of its (rows, cols): a vector's only axis is its columns."""
    var a = axis + sh.rank if axis < 0 else axis
    _need(a >= 0 and a < sh.rank, what, node, "axis " + String(axis) + " of a tensor of " + String(sh.rank) + " dimensions")
    return 1 if sh.rank == 1 else a


def _cut_of(ints: List[Int], sh: UmShape, what: String, node: Int) raises -> _Cut:
    """What the words of a slice ask of an operand of shape `sh` (autograd/ops_api.mojo `_piece`: mode 0 the sizes of a
    split's pieces, 1 the number of equal ones, 2 the start, the length and the step)."""
    _need(len(ints) >= 4, what, node, "a slice's words are its axis, its piece, its mode and what the mode takes")
    var axis = _matrix_axis(ints[0], sh, what, node)
    var extent = sh.rows if axis == 0 else sh.cols
    var start = 0
    var length = 0
    var step = 1
    if ints[2] == 0:
        var total = 0
        for k in range(3, len(ints)):  # small-loop(a split's sizes)
            if k - 3 < ints[1]:
                start += ints[k]
            elif k - 3 == ints[1]:
                length = ints[k]
            total += ints[k]
        _need(total == extent, what, node, "a split's sizes sum to " + String(total) + ", the axis has " + String(extent))
    elif ints[2] == 1:
        _need(ints[3] >= 1 and extent % ints[3] == 0, what, node, "a split into parts that are not equal")
        length = extent // ints[3]
        start = ints[1] * length
    else:
        _need(ints[2] == 2 and len(ints) == 6, what, node, "an unknown form of a slice")
        start = ints[3]
        length = ints[4]
        step = ints[5]
    _need(start >= 0 and length >= 1 and step >= 1 and start + (length - 1) * step < extent, what, node,
          "a slice past the " + String(extent) + " positions of its axis")
    return _Cut(axis, start, length, step)


def _cut_shape(sh: UmShape, cut: _Cut) -> UmShape:
    return UmShape(sh.rank, cut.length, sh.cols) if cut.axis == 0 else UmShape(sh.rank, sh.rows, cut.length)


def _joined_shape(shapes: List[UmShape], ints: List[Int], what: String, node: Int, mut axis: Int) raises -> UmShape:
    """The shape of a concatenation, and in `axis` its axis of (rows, cols)."""
    _need(len(shapes) >= 1 and len(ints) == 1, what, node, "concat takes its tensors and one axis")
    var sh = shapes[0]
    axis = _matrix_axis(ints[0], sh, what, node)
    for k in range(1, len(shapes)):  # small-loop(the tensors joined)
        var one = shapes[k]
        _need(one.rank == sh.rank and (one.cols == sh.cols if axis == 0 else one.rows == sh.rows), what, node,
              "concat of tensors whose other axis differs")
        sh = UmShape(sh.rank, sh.rows + one.rows, sh.cols) if axis == 0 else UmShape(sh.rank, sh.rows, sh.cols + one.cols)
    return sh


def _padded_shape(sh: UmShape, ints: List[Int], n_floats: Int, what: String, node: Int, mut before: UmShape) raises -> UmShape:
    """The shape of a padded tensor, and in `before` the rows and columns put before its own."""
    _need(len(ints) == 2 * sh.rank and n_floats == 1, what, node, "pad takes a count before and after every axis and one value")
    for k in range(len(ints)):  # small-loop(the counts: at most four)
        _need(ints[k] >= 0, what, node, "pad by a negative count")
    if sh.rank == 1:
        before = UmShape(1, 0, ints[0])
        return UmShape(1, 1, sh.cols + ints[0] + ints[1])
    before = UmShape(2, ints[0], ints[1])
    return UmShape(2, sh.rows + ints[0] + ints[2], sh.cols + ints[1] + ints[3])


@always_inline
def _word_inside(r: Int, words: Int) -> Int:
    """The reference `words` words behind the first one of reference r (a scratch word, or a constant)."""
    return r + words if r >= 0 else r - words


def _join_parts(mut pl: _Plan, parts: List[_Part], axis: Int, rows: Int, cols: Int, what: String) raises -> Int:
    """The matrix (rows, cols) that the parts make side by side: below one another (axis 0), or beside one another (axis 1),
    which is made of their transposes below one another and then turned, because an instruction writes words that lie
    together. One strided copy a part (UO_COPY), and one more to turn it: the evaluator has no operation of its own for
    them, and their derivatives are the copies'. Its first word."""
    var turn = axis == 1 and rows > 1
    var made = pl.alloc(rows * cols, what)
    var at = made
    for k in range(len(parts)):  # small-loop(the parts)
        var p = parts[k]
        if p.rows * p.cols == 0:
            continue
        if turn:
            pl.emit(UO_COPY, at, p.first, 0, p.cols, p.rows, 0, p.by_col, p.by_row, 0, 0, Float32(0.0))
        else:
            pl.emit(UO_COPY, at, p.first, 0, p.rows, p.cols, 0, p.by_row, p.by_col, 0, 0, Float32(0.0))
        at += p.rows * p.cols
    if not turn:
        return made
    var dst = pl.alloc(rows * cols, what)
    pl.emit(UO_COPY, dst, made, 0, rows, cols, 0, 1, rows, 0, 0, Float32(0.0))
    return dst


def um_lower_record(xi: List[Int64], xf: List[Float32], params: List[Float32], what: String) raises -> List[Float32]:
    """The plan of a program record (module docstring) whose parameters' values are `params` (one block per
    parameter in order; a program without parameters may pass one unused word)."""
    var wide = ProgramLiterals()
    return um_lower_record_wide(xi, xf, params, what, ProgramLiterals(), wide)


def um_lower_record_wide(xi: List[Int64], xf: List[Float32], params: List[Float32], what: String,
                         given: ProgramLiterals, mut wide: ProgramLiterals) raises -> List[Float32]:
    """`um_lower_record`, and in `wide` the plan's words that float32 rounded with the numbers they were rounded from,
    for `um_widen_plan`: the program's own (those the record holds; `given`, by float word, when it holds none) and the
    1 / K of a mean."""
    return um_lower_record_sized(xi, xf, params, what, given, List[Int](), wide)


struct UmRecord(Movable):
    """A program's record as it was saved (module docstring THE RECORD), read once for a call that lowers it more than once."""
    var ints: List[Int64]
    var floats: List[Float32]
    var params: List[Float32]
    var given: ProgramLiterals
    var what: String

    def __init__(out self, var ints: List[Int64], var floats: List[Float32], var params: List[Float32],
                 var given: ProgramLiterals, var what: String):
        self.ints = ints^
        self.floats = floats^
        self.params = params^
        self.given = given^
        self.what = what^

    def lowered(self, lengths: List[Int], mut wide: ProgramLiterals) raises -> List[Float32]:
        """`um_lower_record_sized` of it."""
        return um_lower_record_sized(self.ints, self.floats, self.params, self.what, self.given, lengths, wide)


def um_lower_record_sized(xi: List[Int64], xf: List[Float32], params: List[Float32], what: String,
                          given: ProgramLiterals, lengths: List[Int], mut wide: ProgramLiterals) raises -> List[Float32]:
    """`um_lower_record_wide` with the first len(lengths) inputs, each captured as a vector, holding lengths[k] values in the
    place of the captured count (lane w864: a function of a label's values, scipy.ndimage.labeled_comprehension). Every
    other shape follows from the inputs' as at the capture (a sum's and a mean's count too); what names a length itself (a
    reshape, a `full`, a tensor of data) keeps it, and is refused where it no longer fits."""
    var r = _Words()
    var version = r.take(xi, what)
    _need(version == 1 or version == 2 or version == 3, what, -1, "an unknown program record version "
          + String(version))
    var n_in = r.take(xi, what)
    if n_in < 1:
        raise Error("ValueError: " + what + ": a user model's program has at least one input (the unknowns), not "
                    + String(n_in))
    var pl = _Plan(UM_MAX_SIZED_SLOTS if len(lengths) > 0 else UM_MAX_SLOTS)
    var vref = List[Int]()
    var vshape = List[UmShape]()
    var in_size = List[Int]()
    var in_slot = List[Int]()
    var d = 0
    for k in range(n_in):  # the program's inputs
        var sh = r.shape(xi, what, "input " + String(k))
        if k < len(lengths):
            if sh.rank != 1:
                raise Error("ValueError: " + what + ": input " + String(k) + " is a matrix; a program that is given values "
                            + "of any number takes them as a vector")
            sh = UmShape(1, 1, lengths[k])
        var slot = pl.alloc(sh.count(), what)
        vref.append(slot)
        vshape.append(sh)
        in_size.append(sh.count())
        in_slot.append(slot)
        d += sh.count()
    if version != 1:
        for k in range(n_in):  # the inputs' kinds
            var kind = r.take(xi, what)
            if kind != 0:
                raise Error("ValueError: " + what + ": input " + String(k) + " holds integer ids; a user model's "
                            + "inputs are float32 values")
    var n_p = r.take(xi, what)
    _need(n_p >= 0, what, -1, "a damaged parameter count")
    var pshape = List[UmShape]()
    for j in range(n_p):  # the program's parameters (the model's data)
        pshape.append(r.shape(xi, what, "parameter " + String(j)))
    if version == 3:
        for j in range(n_p):  # the parameters' kinds
            if r.take(xi, what) != 0:
                raise Error("ValueError: " + what + ": parameter " + String(j) + " is carried state; a user model "
                            + "reads its parameters as data")
    var total_p = 0
    for j in range(n_p):  # the parameters' word counts
        total_p += pshape[j].count()
    if not (len(params) == total_p or (total_p == 0 and len(params) <= 1)):
        raise Error("ValueError: " + what + ": the program's parameters hold " + String(len(params)) + " values; "
                    + "their shapes need " + String(total_p))
    var pref = List[Int]()
    var p_at = 0
    for j in range(n_p):  # admission: the data into the plan's constants, once per call
        pref.append(pl.constant(params, p_at, pshape[j].count()))
        p_at += pshape[j].count()
    var nn = r.take(xi, what)
    _need(nn >= 0, what, -1, "a damaged node count")
    var f_at = 0
    for node in range(nn):  # driver-loop: over the program's nodes (lowering, once per call)
        var code = r.take(xi, what)
        var na = r.take(xi, what)
        if na < 0 or (na > 3 and code != _OPS_CONCAT):
            # lane w883: a function node of many inputs is named before the count is called damaged (the same test
            # as before for every other node: nothing is added where the count is in range)
            var words_at = -1  # where the node's integer words begin: after its refs and their count
            if na > 3:
                words_at = r.at + na + 1
            _refuse_function_node(xi, words_at, code, what, node)
            _need(False, what, node, "a damaged argument count")
        var refs = List[Int]()
        for _ in range(na):  # small-loop(a node's input refs)
            var rf = r.take(xi, what)
            _need(rf >= -n_p and rf < n_in + node, what, node, "reads a value that is not before it")
            refs.append(rf)
        var ni = r.take(xi, what)
        if ni < 0 or (ni > 16 and code != _OPS_NARROW):
            # lane w883: a function node's words are its path and its arguments' text, more than any operation of the
            # language takes: it is refused by its function's name (the same test as before for every other node)
            _refuse_function_node(xi, r.at, code, what, node)
            _need(False, what, node, "a damaged integer count")
        var ints = List[Int]()
        for _ in range(ni):  # small-loop(a node's integer arguments)
            ints.append(r.take(xi, what))
        var nf = r.take(xi, what)
        _need(nf >= 0 and f_at + nf <= len(xf), what, node, "a damaged float count")
        var fs = List[Float32]()
        for e in range(nf):  # small-loop(a node's float arguments)
            fs.append(xf[f_at + e])
        f_at += nf
        # the operands' references and shapes
        var oref = List[Int]()
        var oshape = List[UmShape]()
        for k in range(na):  # small-loop(a node's operands)
            var rf = refs[k]
            if rf >= 0:
                oref.append(vref[rf])
                oshape.append(vshape[rf])
            else:
                oref.append(pref[-rf - 1])
                oshape.append(pshape[-rf - 1])
        var bop = _binary_op(code)
        var uop = _unary_op(code)
        if bop != 0 and na == 2:
            var made = oshape[0]
            vref.append(_pair_of(pl, bop, oref[0], oshape[0], oref[1], oshape[1], what, node, made))
            vshape.append(made)
            continue
        if code == _OPS_COMPARE and na == 2 and ni == 1:
            var turned = False
            var op = _comparison(ints[0], what, node, turned)
            var made = oshape[0]
            var first = 1 if turned else 0
            vref.append(_pair_of(pl, op, oref[first], oshape[first], oref[1 - first], oshape[1 - first], what, node, made))
            vshape.append(made)
            continue
        if code == _OPS_WHERE and na == 3:
            # (pick and skip, then their sum: usermodel/elementary.mojo)
            var taken = oshape[0]
            var left = oshape[0]
            var pick = _pair_of(pl, UO_PICK, oref[0], oshape[0], oref[1], oshape[1], what, node, taken)
            var skip = _pair_of(pl, UO_SKIP, oref[0], oshape[0], oref[2], oshape[2], what, node, left)
            var made = taken
            vref.append(_pair_of(pl, UO_ADD, pick, taken, skip, left, what, node, made))
            vshape.append(made)
            continue
        if (uop != 0 and na == 1 and nf == 0) or ((code == _OPS_POW or code == _OPS_SCALE) and na == 1 and nf == 1):
            var sa = oshape[0]
            var op = uop
            var f = Float32(0.0)
            if code == _OPS_POW:
                op = UO_POWF
                f = fs[0]
            elif code == _OPS_SCALE:
                op = UO_SCALE
                f = fs[0]
            var dst = pl.alloc(sa.count(), what)
            pl.emit(op, dst, oref[0], 0, sa.rows, sa.cols, 0, sa.cols, 1, 0, 0, f)
            if nf == 1:
                pl.number(f_at - nf, len(pl.inst) - 1, 1)
            vref.append(dst)
            vshape.append(sa)
            continue
        if code == _OPS_DETACH and na == 1:
            var sa = oshape[0]
            var dst = pl.alloc(sa.count(), what)
            pl.emit(UO_DETACH, dst, oref[0], 0, sa.rows, sa.cols, 0, sa.cols, 1, 0, 0, Float32(0.0))
            vref.append(dst)
            vshape.append(sa)
            continue
        if code == _OPS_TRANSPOSE and na == 1:
            var sa = oshape[0]
            _need(sa.rank == 2, what, node, "transpose takes a matrix")
            var dst = pl.alloc(sa.count(), what)
            # dst(i, j) = A(j, i) = A[j C + i]
            pl.emit(UO_COPY, dst, oref[0], 0, sa.cols, sa.rows, 0, 1, sa.cols, 0, 0, Float32(0.0))
            vref.append(dst)
            vshape.append(UmShape(2, sa.cols, sa.rows))
            continue
        if (code == _OPS_MATMUL or code == _OPS_MATMUL_N) and na == 2:
            var sa = oshape[0]
            var sb = oshape[1]
            _need(sa.rank == 2 and sb.rank == 2 and sa.cols == sb.rows, what, node,
                  "matmul takes two matrices (R, K) and (K, C)")
            var dst = pl.alloc(sa.rows * sb.cols, what)
            pl.emit(UO_MATMUL, dst, oref[0], oref[1], sa.rows, sb.cols, sa.cols, sa.cols, 1, sb.cols, 1,
                    Float32(0.0))
            vref.append(dst)
            vshape.append(UmShape(2, sa.rows, sb.cols))
            continue
        if (code == _OPS_RESHAPE and na == 1 and ni == 2) or (code == _OPS_RESHAPE_N and na == 1 and ni >= 2
                                                               and ints[0] == 0):
            var sa = oshape[0]
            var sh: UmShape
            if code == _OPS_RESHAPE:
                sh = _dims(ints, 0, 2, sa.count(), what, node)
            else:
                sh = _dims(ints, 1, ni - 1, sa.count(), what, node)
            _need(sh.count() == sa.count(), what, node, "a reshape to " + String(sh.count()) + " values of "
                  + String(sa.count()))
            vref.append(oref[0])  # the same words: no copy, no instruction
            vshape.append(sh)
            continue
        if code == _OPS_FULL and na == 0 and ni >= 1 and nf >= 1:
            var sh = _dims(ints, 0, ni, -1, what, node)
            vref.append(pl.fill(fs[0], sh.count()))
            pl.number(f_at - nf, vref[len(vref) - 1], sh.count())
            vshape.append(sh)
            continue
        if (code == _OPS_SUM or code == _OPS_MEAN or code == _OPS_SUM_N or code == _OPS_MEAN_N) and na == 1:
            var sa = oshape[0]
            var axis = -1  # -1 every element, 0 down the rows (per column), 1 along the columns (per row)
            var keep = sa.rank == 2
            if code == _OPS_SUM or code == _OPS_MEAN:
                _need(ni == 1, what, node, "sum and mean take one axis word")
                axis = ints[0]
                if sa.rank == 1 and axis == 0:
                    axis = -1
            else:
                _need(ni >= 1 and ni <= 2, what, node, "sum and mean over one axis or every axis")
                if ints[0] == 0:
                    keep = False
                elif ints[0] == 1:
                    keep = True
                if ni == 2:
                    axis = ints[1]
                    if axis < 0:
                        axis += sa.rank
                    if sa.rank == 1:
                        _need(axis == 0, what, node, "the axis of a one-dimensional tensor is 0")
                        axis = -1
            _need(axis >= -1 and axis <= 1, what, node, "an axis of a matrix is 0 or 1")
            var outn: Int
            var kk: Int
            var sar: Int
            var sac: Int
            var sh: UmShape
            if axis == -1:
                outn = 1
                kk = sa.count()
                sar = 0
                sac = 1
                sh = UmShape(sa.rank if keep else 1, 1, 1)
            elif axis == 0:
                outn = sa.cols
                kk = sa.rows
                sar = 1
                sac = sa.cols
                sh = UmShape(2, 1, sa.cols) if keep else UmShape(1, 1, sa.cols)
            else:
                outn = sa.rows
                kk = sa.cols
                sar = sa.cols
                sac = 1
                sh = UmShape(2, sa.rows, 1) if keep else UmShape(1, 1, sa.rows)
            var dst = pl.alloc(outn, what)
            pl.emit(UO_REDUCE, dst, oref[0], 0, outn, 1, kk, sar, sac, 0, 0, Float32(0.0))
            if code == _OPS_MEAN or code == _OPS_MEAN_N:
                var inv = _nd_div(Float32(1.0), Float32(kk))
                var m = pl.alloc(outn, what)
                pl.emit(UO_SCALE, m, dst, 0, 1, outn, 0, 0, 1, 0, 0, inv)
                pl.wide.keep(len(pl.inst) - 1, inv, 1.0 / Float64(kk))
                dst = m
            vref.append(dst)
            vshape.append(sh)
            continue
        if code == _OPS_NARROW and na == 1:
            var sa = oshape[0]
            var cut = _cut_of(ints, sa, what, node)
            var sh = _cut_shape(sa, cut)
            var first = _word_inside(oref[0], cut.start * sa.cols if cut.axis == 0 else cut.start)
            var apart = cut.axis == 1 and sa.rows > 1 and cut.length < sa.cols  # (a piece of every row)
            if apart or (cut.step > 1 and cut.length > 1):
                var dst = pl.alloc(sh.count(), what)
                pl.emit(UO_COPY, dst, first, 0, sh.rows, sh.cols, 0, sa.cols * (cut.step if cut.axis == 0 else 1),
                        cut.step if cut.axis == 1 else 1, 0, 0, Float32(0.0))
                first = dst
            vref.append(first)  # (words that lie together: the operand's own, no instruction)
            vshape.append(sh)
            continue
        if code == _OPS_CONCAT and na >= 1:
            var axis = 0
            var sh = _joined_shape(oshape, ints, what, node, axis)
            if na == 1:
                vref.append(oref[0])
            else:
                var parts = List[_Part]()
                for k in range(na):  # small-loop(the tensors joined)
                    parts.append(_Part(oref[k], oshape[k].rows, oshape[k].cols, oshape[k].cols, 1))
                vref.append(_join_parts(pl, parts, axis, sh.rows, sh.cols, what))
            vshape.append(sh)
            continue
        if code == _OPS_PAD and na == 1:
            var sa = oshape[0]
            var before = sa
            var sh = _padded_shape(sa, ints, nf, what, node, before)
            var value = pl.fill(fs[0], 1)
            pl.number(f_at - nf, value, 1)
            # the columns first, then the rows: each side one number read again and again (strides 0)
            var middle = oref[0]
            if sh.cols > sa.cols:
                var sides: List[_Part] = [_Part(value, sa.rows, before.cols, 0, 0), _Part(middle, sa.rows, sa.cols, sa.cols, 1),
                                          _Part(value, sa.rows, sh.cols - sa.cols - before.cols, 0, 0)]
                middle = _join_parts(pl, sides, 1, sa.rows, sh.cols, what)
            if sh.rows > sa.rows:
                var ends: List[_Part] = [_Part(value, before.rows, sh.cols, 0, 0), _Part(middle, sa.rows, sh.cols, sh.cols, 1),
                                         _Part(value, sh.rows - sa.rows - before.rows, sh.cols, 0, 0)]
                middle = _join_parts(pl, ends, 0, sh.rows, sh.cols, what)
            vref.append(middle)
            vshape.append(sh)
            continue
        _refuse_function_node(xi, -1, code, what, node)  # lane w883 (on the refusing path only)
        raise Error("ValueError: " + what + ": node " + String(node) + " (operation code " + String(code) + " with "
                    + String(na) + " tensors) is not in the user-model language; write the model from " + _language()
                    + " (a Python callable is never run)")
    _need(f_at == len(xf), what, -1, "the program record holds extra float words")
    var n_out = r.take(xi, what)
    if n_out != 1:
        raise Error("ValueError: " + what + ": a user model's program has exactly one output, not " + String(n_out))
    var orf = r.take(xi, what)
    _need(orf >= -n_p and orf < n_in + nn, what, -1, "the output names no value of the program")
    var out_ref: Int
    var out_shape: UmShape
    if orf >= 0:
        out_ref = vref[orf]
        out_shape = vshape[orf]
    else:
        out_ref = pref[-orf - 1]
        out_shape = pshape[-orf - 1]
    var rec = r.shape(xi, what, "the output")
    _need(rec.count() == out_shape.count() or len(lengths) > 0, what, -1,
          "the recorded output shape disagrees with the program's")
    var numbers = program_literals_read(xi, r.at, xf, total_p, "ValueError: " + what)
    if len(numbers.at) == 0:
        numbers = given.copy()
    # the plan: header, the inputs' table, instructions, constants
    var head = UH_WORDS + 2 * n_in
    for k in range(len(numbers.at)):  # admission: the parameters' float64 numbers (lane S10c), which stand first and are the plan's first constants
        if numbers.at[k] >= 0:
            break
        var j = -1 - numbers.at[k]
        if Float32(numbers.value[k]) != params[j]:
            raise Error("ValueError: " + what + ": the program record holds a number that is not its constant's")
        wide.at.append(head + len(pl.inst) + j)
        wide.value.append(numbers.value[k])
    for k in range(len(pl.wide.at)):  # small-loop(the program's means)
        wide.at.append(head + pl.wide.at[k])
        wide.value.append(pl.wide.value[k])
    var next = 0
    for k in range(len(pl.number_index)):  # small-loop(the program's float arguments, in the record's order)
        while next < len(numbers.at) and numbers.at[next] < pl.number_index[k]:  # small-loop(the same)
            next += 1
        if next < len(numbers.at) and numbers.at[next] == pl.number_index[k]:
            var place = pl.number_place[k]
            var first = head + (place if place >= 0 else len(pl.inst) - place - 1)
            for e in range(pl.number_count[k]):  # admission: a `full` constant's words, once per call
                wide.at.append(first + e)
                wide.value.append(numbers.value[next])
    var plan = List[Float32](length=head, fill=Float32(0.0))
    plan[UH_MAGIC] = int_word(UM_MAGIC)
    plan[UH_VERSION] = int_word(UM_VERSION)
    plan[UH_NINST] = int_word(pl.n_inst)
    plan[UH_SLOTS] = int_word(pl.slots if pl.slots > 0 else 1)
    plan[UH_D] = int_word(d)
    plan[UH_NIN] = int_word(n_in)
    for k in range(n_in):  # the inputs' sizes and scratch words
        plan[uh_in_size(k)] = int_word(in_size[k])
        plan[uh_in_slot(k)] = int_word(in_slot[k])
    plan[UH_INST] = int_word(head)
    plan[UH_CONST] = int_word(head + len(pl.inst))
    plan[UH_NCONST] = int_word(len(pl.consts))
    plan[UH_OUT] = int_word(out_ref)
    plan[UH_OUTN] = int_word(out_shape.count())
    plan[UH_OUT_ROWS] = int_word(out_shape.rows)
    plan[UH_OUT_COLS] = int_word(out_shape.cols)
    for e in range(len(pl.inst)):  # the instruction words
        plan.append(pl.inst[e])
    for e in range(len(pl.consts)):  # admission: the constants, once per call
        plan.append(pl.consts[e])
    return plan^


def um_lower_file(path: String) raises -> List[Float32]:
    """The plan of a saved program (`Program.save(path)`: a captured-program checkpoint, its magic, sizes and both
    hashes checked by training/checkpoint.mojo)."""
    var wide = ProgramLiterals()
    return um_lower_file_wide(path, wide)


def um_lower_file_wide(path: String, mut wide: ProgramLiterals) raises -> List[Float32]:
    """`um_lower_file`, and the words float32 rounded in `wide` (`um_lower_record_wide`)."""
    return um_record_file(path).lowered(List[Int](), wide)


def um_record_file(path: String) raises -> UmRecord:
    """The record of a saved program (`um_lower_file`'s refusals). Its lists are taken from the checkpoint read, not copied."""
    var ck = read_checkpoint_unchecked(path)
    if ck.section_kind != CKPT_SECTION_PROGRAM:
        raise Error("ValueError: '" + path + "' is not a saved program (save one with mojolearn.ops Program.save)")
    var ints = List[Int64]()
    var floats = List[Float32]()
    var params = List[Float32]()
    swap(ints, ck.ext_ints)
    swap(floats, ck.ext_floats)
    swap(params, ck.param)
    # lane w1098: a file whose nodes name captured states has their table first (autograd/program_table.mojo); its function
    # nodes are refused by name in the lowering, as every program's. One compare for a file without a table
    var start = program_record_start(ints, "ValueError: " + um_file_name(path))
    if start > 0:
        ints = program_record_tail(ints, start)
    return UmRecord(ints^, floats^, params^, ProgramLiterals(), um_file_name(path))


# ---------------------------------------------------------------- lane w883: derived forms, and function nodes


def um_record_value(text: String, texts: List[String]) raises -> UmRecord:
    """The record a UserObjective's or a UserModel's `program` value names when it is text: a PATH (one str: `texts`
    empty, `text` the path, read as it is whatever its characters), or a DERIVED FORM of a saved program, the LIST of two
    strs [form, path] with form "rot", "dot" or "rot+dot" (`_derive_record`). The form is a value of another type than a
    path, so no path is ever read as one (lane w883). One length test for a path."""
    if len(texts) == 0:
        return um_record_file(text)
    if len(texts) != 2:
        raise Error("TypeError: a program is the path it was saved to (a str), or a derived form of one, the list "
                    + "[form, path] with form 'rot', 'dot', 'rot+dot', 'adjoint', 'adjoint:y', 'costate' or 'costate:y'; got a list of "
                    + String(len(texts)) + " strs")
    return um_derived_record(um_record_file(texts[1]), texts[0])


def um_derived_record(var record: UmRecord, form: String) raises -> UmRecord:
    """The derived form `form` ("rot", "dot" or "rot+dot": `_derive_record`; lane w1100: "adjoint" or "adjoint:y":
    `_adjoint_record`) of a program's record, read from its file or given by its words (lane w1098: a loaded program
    holds the models it solves by value)."""
    var costate = form == "costate" or form == "costate:y"  # (lane w1224: the adjoint form without args' part)
    if form == "adjoint" or form == "adjoint:y" or costate:
        # (the two lists the form adds to are taken out and put back: no two fields of `record` are lent at once)
        var floats = List[Float32]()
        var params = List[Float32]()
        swap(floats, record.floats)
        swap(params, record.params)
        var augmented = _adjoint_record(record.ints, floats, params, form == "adjoint:y" or form == "costate:y",
                                        not costate, record.what, record.given)
        record.ints = augmented^
        swap(floats, record.floats)
        swap(params, record.params)
        return record^
    var rotate = form == "rot" or form == "rot+dot"
    var contract = form == "dot" or form == "rot+dot"
    if not rotate and not contract:
        raise Error("ValueError: '" + form + "' names no form of a saved program (the forms are 'rot', 'dot', "
                    + "'rot+dot', 'adjoint', 'adjoint:y', 'costate' and 'costate:y')")
    record.ints = _derive_record(record.ints, rotate, contract, record.what)
    return record^


def _shape_words(xi: List[Int64], mut r: _Words, what: String) raises -> List[Int64]:
    """One shape of the record as its words (the rank, then the extents), read past."""
    var words = List[Int64]()
    var nd = r.take(xi, what)
    if nd < 0 or nd > 8:
        raise Error("ValueError: " + what + ": the program record holds a damaged shape")
    words.append(Int64(nd))
    for _ in range(nd):  # small-loop(a shape's axes: at most 8)
        words.append(Int64(r.take(xi, what)))
    return words^


def _derived_ref(rf: Int, n_in: Int, rotate: Bool, contract: Bool) -> Int:
    """Reference rf of the record in its derived form: with `rotate` input 0 is the last input and every other one
    step earlier; with `contract` there is one more input, so every node's reference is one higher."""
    if rf < 0:
        return rf
    if rf < n_in:
        if not rotate:
            return rf
        return n_in - 1 if rf == 0 else rf - 1
    return rf + 1 if contract else rf


def _derive_record(xi: List[Int64], rotate: Bool, contract: Bool, what: String) raises -> List[Int64]:
    """A DERIVED FORM of a program record (module docstring THE RECORD), for the callers that ask a solver about the
    same model in another role (optimize/rules_solvers.mojo: the derivative rules of optimize.curve_fit and
    optimize.least_squares as function nodes). The words are rewritten once per lowering; no float word changes, so the
    record's numbers and its literals stay where they are.
      rotate    the FIRST input becomes the LAST one (curve_fit's model f(xdata, *params) as a function of its
                parameters, xdata then being what args fills): the inputs' shapes and kinds in the new order, every
                reference to an input moved with it
      contract  one more input u, of the output's shape, behind the others, and two more nodes: output * u and the sum
                of every element of that. The program then answers ONE value, sum_i u_i output_i, whose Hessian is
                sum_i u_i Hessian(output_i): what the exact derivative of a least-squares solution adds to J^T J
    With both, the rotation is made first. Host only; no loop over data."""
    var r = _Words()
    var version = r.take(xi, what)
    _need(version == 1 or version == 2 or version == 3, what, -1, "an unknown program record version "
          + String(version))
    var n_in = r.take(xi, what)
    if n_in < 1 or (rotate and n_in < 2):
        raise Error("ValueError: " + what + ": the program has " + String(n_in) + " inputs; it needs the data as its "
                    + "first input and the parameters as the others")
    var shapes = List[List[Int64]]()
    for _ in range(n_in):  # small-loop(the program's inputs)
        shapes.append(_shape_words(xi, r, what))
    var kinds = List[Int64]()
    if version != 1:
        for _ in range(n_in):  # small-loop(the program's inputs)
            kinds.append(Int64(r.take(xi, what)))
    var params_from = r.at
    var n_p = r.take(xi, what)
    _need(n_p >= 0, what, -1, "a damaged parameter count")
    for j in range(n_p):  # small-loop(the program's parameters: their shapes' words, read past)
        _ = _shape_words(xi, r, what)
    if version == 3:
        for j in range(n_p):  # small-loop(the parameters' kinds, read past)
            _ = r.take(xi, what)
    var params_to = r.at
    var nn = r.take(xi, what)
    _need(nn >= 0, what, -1, "a damaged node count")
    var nodes = List[Int64]()
    for node in range(nn):  # driver-loop: over the program's nodes (their words, once per lowering)
        nodes.append(Int64(r.take(xi, what)))
        var na = r.take(xi, what)
        _need(na >= 0, what, node, "a damaged argument count")
        nodes.append(Int64(na))
        for _ in range(na):  # small-loop(a node's input refs)
            nodes.append(Int64(_derived_ref(r.take(xi, what), n_in, rotate, contract)))
        var ni = r.take(xi, what)
        _need(ni >= 0, what, node, "a damaged integer count")
        nodes.append(Int64(ni))
        for _ in range(ni):  # small-loop(a node's integer arguments)
            nodes.append(Int64(r.take(xi, what)))
        nodes.append(Int64(r.take(xi, what)))  # its float count (the floats are not moved)
    var n_out = r.take(xi, what)
    if n_out != 1:
        raise Error("ValueError: " + what + ": a user model's program has exactly one output, not " + String(n_out))
    var answer = _derived_ref(r.take(xi, what), n_in, rotate, contract)
    var answer_shape = _shape_words(xi, r, what)
    var tail_from = r.at
    # the derived record
    var total = n_in + (1 if contract else 0)
    var words = List[Int64](capacity=len(xi) + 32)
    words.append(Int64(version))
    words.append(Int64(total))
    for k in range(n_in):  # small-loop(the program's inputs, in the derived order)
        var which = (k + 1) % n_in if rotate else k
        for e in range(len(shapes[which])):  # small-loop(one shape's words)
            words.append(shapes[which][e])
    if contract:
        for e in range(len(answer_shape)):  # small-loop(one shape's words)
            words.append(answer_shape[e])
    if version != 1:
        for k in range(n_in):  # small-loop(the program's inputs, in the derived order)
            words.append(kinds[(k + 1) % n_in if rotate else k])
        if contract:
            words.append(Int64(0))
    for e in range(params_from, params_to):  # small-loop(the parameters' description words, as they are)
        words.append(xi[e])
    words.append(Int64(nn + (2 if contract else 0)))
    for e in range(len(nodes)):  # driver-loop: over the nodes' rewritten words
        words.append(nodes[e])
    if contract:
        # node nn: output * u (operation 4, two tensors); node nn + 1: the sum of every element (operation 35, the
        # integer word keepdims 0 and no axis); neither has a float word
        words.append(Int64(_OPS_MUL))
        words.append(Int64(2))
        words.append(Int64(answer))
        words.append(Int64(n_in))
        words.append(Int64(0))
        words.append(Int64(0))
        words.append(Int64(_OPS_SUM_N))
        words.append(Int64(1))
        words.append(Int64(total + nn))
        words.append(Int64(1))
        words.append(Int64(0))
        words.append(Int64(0))
        words.append(Int64(1))
        words.append(Int64(total + nn + 1))
        words.append(Int64(1))
        words.append(Int64(1))
    else:
        words.append(Int64(1))
        words.append(Int64(answer))
        for e in range(len(answer_shape)):  # small-loop(one shape's words)
            words.append(answer_shape[e])
    for e in range(tail_from, len(xi)):  # small-loop(the record's literals, as they are)
        words.append(xi[e])
    return words^


# ---------------------------------------------------------------- lane w1100 (audit w1100a): the adjoint form
#
# THE AUGMENTED SYSTEM OF THE CONTINUOUS ADJOINT, AS A PROGRAM OF THE SAME LANGUAGE. For a right-hand side f(t, y, theta)
# of n values, the program of (t, z, theta), z = [y | a | q] of n + n + K values (K the count of theta's numbers), that
# answers [ f(t, y, theta) | -(df/dy)^T a | -(df/dtheta)^T a ]: what an integrator solves BACKWARD in time for the
# gradient of a loss in y0 (a at t0) and in theta (q at t0) (Pontryagin; Chen, Rubanova, Bettencourt and Duvenaud,
# "Neural ordinary differential equations", NeurIPS 2018, section 2 and appendix B, the public mathematics; no code of
# any implementation was read). The products with the transposed Jacobians are written by REVERSE-MODE DIFFERENTIATION
# OF THE RECORD ITSELF, node by node, into more nodes of the language (the rules below are the calculus of each
# operation), so the derived program is one the integrators evaluate and differentiate as any other: an implicit
# method's Jacobian of the augmented system is this program differentiated exactly, as the forward's was.
# THE LAYOUT. Every adjoint value is a matrix of its value's (rows, cols) as the lowering reads them (a (k,) is (1, k)).
# y and a are slices of z, which are z's own words, and the answer is a concatenation: O(n + K) words beside the program's
# own (lane S9; they were products with constant matrices of 0 and 1, N (2 n + K) words). The nodes that cut z come
# first and take no float word; the program's own nodes follow with their references moved; the adjoint's nodes come
# last, so that every float word of the saved program keeps its place and its literal.
# 'adjoint': the saved program takes the time first and the state second (integrate.solve_ivp's order); 'adjoint:y': the
# state first and the time second (integrate.odeint's). The derived program takes the time first under both names: the
# backward integration is integrate.solve_ivp's (audit w1100b). Host only, once per lowering; no loop over data.

#: x times this, cut to [0, 1], twice, is 1 for every x above 0 (a subnormal included) and 0 for every other: the step
#: that the derivative of relu, abs, minimum and maximum is, written with scale, maximum and minimum
comptime _ADJ_BIG = Float32(3.0e38)

#: audit w1333: the session's operations a derivative PROGRAM's rules are written with where `_Adjoint.wide` says the
#: program is replayed by a Session (autograd/ops_api.mojo OPS_WHERE, OPS_COMPARE and the comparison's word: 0 eq, 1 gt,
#: 2 lt, 3 ge, 4 le, 5 ne). The solvers' evaluator has both since lane w1474; no lowering of theirs sets `wide`.
comptime _ADJ_WHERE = _OPS_WHERE
comptime _ADJ_COMPARE = _OPS_COMPARE
comptime _ADJ_EQ = 0
comptime _ADJ_GT = 1
comptime _ADJ_LT = 2
comptime _ADJ_GE = 3
comptime _ADJ_NE = 5


struct _AdjNode(Copyable, Movable):
    """One node of the saved program as the adjoint pass reads it again: its code, its references (moved), its integer
    words and its first float word; `f1`, its second (lane w1301b: a clip's upper bound, a hard sigmoid's offset; 0 for
    every node of the user-model language, none of which has two)."""
    var code: Int
    var refs: List[Int]
    var ints: List[Int]
    var f: Float32
    var f1: Float32
    #: lane w1453: THE NUMBERS `f` AND `f1` WERE ROUNDED FROM (autograd/program_literals.mojo; the words themselves, widened,
    #: where float32 holds the number), and where the first float word stands among the program's own (-1: the node has
    #: none, or it is a node the pass added). A rule that writes a node's number into the derived program writes THIS one
    #: (`_Adjoint.scaled_by`), so that a 64-bit evaluation of a derivative reads 0.1 where the program's own reads 0.1.
    var w: Float64
    var w1: Float64
    var at: Int

    def __init__(out self, code: Int, var refs: List[Int], var ints: List[Int], f: Float32, f1: Float32 = 0.0):
        self.code = code
        self.refs = refs^
        self.ints = ints^
        self.f = f
        self.f1 = f1
        self.w = Float64(f)
        self.w1 = Float64(f1)
        self.at = -1


struct _Adjoint(Movable):
    """The derived record's nodes under construction, with the (rows, cols) of every value."""
    var n_in: Int
    var count: Int
    var words: List[Int64]
    var shapes: List[UmShape]    # the inputs, then the nodes
    var pshapes: List[UmShape]   # the parameters
    var floats: List[Float32]    # the float words of the nodes this pass adds, in node order
    var zero: Int
    var unit: Int
    var idle: List[Bool]  # by value: its adjoint is asked by nobody and not written (empty: every one is)
    #: audit w1333: THE DERIVED PROGRAM IS REPLAYED BY A SESSION (autograd/program_derive.mojo sets it; every lowering
    #: for the solvers leaves it False and writes the nodes it wrote). The rules then have THE SESSION'S OWN CONVENTION
    #: AT A KINK, so that Program.grad, a backward through the same program and Session.hvp agree there, and a derived
    #: program differentiated AGAIN has the derivative of the side the point is on:
    #:   a side of a kink (`step`) is ONE comparison node, a constant of the graph (its rule hands nothing on). The
    #:     solvers' form (x * 3e38 cut to [0, 1], twice) is made of scale, maximum and minimum, whose own rules pass a
    #:     gradient AT x = 0 exactly (0 is a tie of maximum(0, 0) and lies below 1): differentiated again it answered
    #:     3e38 * 3e38 times the upstream there, an infinity, or 0 * infinity, a NaN, in Program.hessian and in the JVP
    #:     of a gradient through relu, abs, leaky_relu, elu, the hard sigmoid and swish, clip, the absolute loss,
    #:     minimum and maximum, where the session's recorded backward answers the side's 0 (autograd/higher.mojo
    #:     `indicator`: "no gradient flows through it");
    #:   minimum and maximum give each operand HALF of the upstream at a tie and the whole of it to an operand that is
    #:     a NaN (autograd/import_ops.mojo `imp_binary_vjp_value`; autograd/higher_import.mojo `_pair_term`), where the
    #:     solvers' form gives a tie to the first operand;
    #:   a power of two tensors has the session's two guards (0 into the base where the exponent is 0; 0 into the
    #:     exponent where the base is 0 and the exponent is not negative), each computed on an operand made safe first,
    #:     so that no 0 * infinity is left for a second derivative; a power with the number 0 hands nothing on.
    var wide: Bool
    #: lane w1453: the float words of `floats` that float32 rounded, by their index THERE, with the numbers they were
    #: rounded from (a program's own number handed on, 1 / sqrt 2, 1 / K). `_adjoint_record` writes them behind the
    #: record with the program's own, moved past the program's float words; autograd/program_derive.mojo likewise.
    var exact: ProgramLiterals

    def __init__(out self, n_in: Int):
        self.wide = False
        self.exact = ProgramLiterals()
        self.idle = List[Bool]()
        self.n_in = n_in
        self.count = 0
        self.words = List[Int64]()
        self.shapes = List[UmShape]()
        self.pshapes = List[UmShape]()
        self.floats = List[Float32]()
        self.zero = -1
        self.unit = -1

    def asked(self, rf: Int) -> Bool:
        """Whether the adjoint of value rf is wanted: a parameter (rf < 0) has none."""
        return rf >= 0 and (rf >= len(self.idle) or not self.idle[rf])

    def shape(self, rf: Int) -> UmShape:
        if rf < 0:
            return self.pshapes[-rf - 1]
        return self.shapes[rf]

    def put(mut self, code: Int, refs: List[Int], ints: List[Int], n_floats: Int, shape: UmShape) -> Int:
        """One more node; its reference."""
        self.words.append(Int64(code))
        self.words.append(Int64(len(refs)))
        for k in range(len(refs)):  # small-loop(a node's input refs)
            self.words.append(Int64(refs[k]))
        self.words.append(Int64(len(ints)))
        for k in range(len(ints)):  # small-loop(a node's integer arguments)
            self.words.append(Int64(ints[k]))
        self.words.append(Int64(n_floats))
        self.shapes.append(shape)
        self.count += 1
        return self.n_in + self.count - 1

    def two(mut self, code: Int, a: Int, b: Int) -> Int:
        """An elementwise operation of two values, broadcast as the lowering broadcasts."""
        var sa = self.shape(a)
        var sb = self.shape(b)
        var rows = sb.rows if sa.rows == 1 else sa.rows
        var cols = sb.cols if sa.cols == 1 else sa.cols
        var rank = sa.rank if sa.rank >= sb.rank else sb.rank
        return self.put(code, [a, b], List[Int](), 0, UmShape(rank, rows, cols))

    def single(mut self, code: Int, a: Int) -> Int:
        return self.put(code, [a], List[Int](), 0, self.shape(a))

    def scaled(mut self, a: Int, factor: Float32) -> Int:
        self.floats.append(factor)
        return self.put(_OPS_SCALE, [a], List[Int](), 1, self.shape(a))

    def raised(mut self, a: Int, exponent: Float32) -> Int:
        self.floats.append(exponent)
        return self.put(_OPS_POW, [a], List[Int](), 1, self.shape(a))

    def filled(mut self, rows: Int, cols: Int, value: Float32) -> Int:
        self.floats.append(value)
        return self.put(_OPS_FULL, List[Int](), [rows, cols], 1, UmShape(2, rows, cols))

    # lane w1453: the three above for a number float32 may not hold. The float word is the number rounded (what the
    # float32 form wrote: one rounding of the same number), and the number is kept beside it (`exact`) when it is another.
    def scaled_by(mut self, a: Int, factor: Float64) -> Int:
        var word = Float32(factor)
        self.exact.keep(len(self.floats), word, factor)
        return self.scaled(a, word)

    def raised_to(mut self, a: Int, exponent: Float64) -> Int:
        var word = Float32(exponent)
        self.exact.keep(len(self.floats), word, exponent)
        return self.raised(a, word)

    def filled_with(mut self, rows: Int, cols: Int, value: Float64) -> Int:
        var word = Float32(value)
        self.exact.keep(len(self.floats), word, value)
        return self.filled(rows, cols, word)

    def laid(mut self, a: Int, rows: Int, cols: Int) -> Int:
        """a as the matrix (rows, cols): the same words."""
        return self.put(_OPS_RESHAPE, [a], [rows, cols], 0, UmShape(2, rows, cols))

    def turned(mut self, a: Int) -> Int:
        var sa = self.shape(a)
        return self.put(_OPS_TRANSPOSE, [a], List[Int](), 0, UmShape(2, sa.cols, sa.rows))

    def product(mut self, a: Int, b: Int) -> Int:
        return self.put(_OPS_MATMUL, [a, b], List[Int](), 0, UmShape(2, self.shape(a).rows, self.shape(b).cols))

    def summed(mut self, a: Int, axis: Int) -> Int:
        """The sum of a matrix down its rows (axis 0: (1, cols)) or along its columns (axis 1: (rows, 1))."""
        var sa = self.shape(a)
        if axis == 0:
            return self.put(_OPS_SUM, [a], [0], 0, UmShape(2, 1, sa.cols))
        return self.put(_OPS_SUM, [a], [1], 0, UmShape(2, sa.rows, 1))

    def cut(mut self, a: Int, axis: Int, start: Int, length: Int) -> Int:
        """Rows (axis 0) or columns (axis 1) start .. start + length - 1 of the matrix a (lane S9)."""
        var sa = self.shape(a)
        if start == 0 and length == (sa.rows if axis == 0 else sa.cols):
            return a
        return self.put(_OPS_NARROW, [a], [axis, 0, 2, start, length, 1], 0,
                        UmShape(2, length, sa.cols) if axis == 0 else UmShape(2, sa.rows, length))

    def padded(mut self, a: Int, above: Int, left: Int, below: Int, right: Int) -> Int:
        """The matrix a with so many rows and columns of 0 around it (lane S9)."""
        if above + left + below + right == 0:
            return a
        var sa = self.shape(a)
        self.floats.append(Float32(0.0))
        return self.put(_OPS_PAD, [a], [above, left, below, right], 1,
                        UmShape(2, above + sa.rows + below, left + sa.cols + right))

    def stacked(mut self, parts: List[Int]) -> Int:
        """Matrices of as many columns below one another (lane S9)."""
        if len(parts) == 1:
            return parts[0]
        var rows = 0
        for k in range(len(parts)):  # small-loop(the parts)
            rows += self.shape(parts[k]).rows
        var cols = self.shape(parts[0]).cols
        return self.put(_OPS_CONCAT, parts, [0], 0, UmShape(2, rows, cols))

    def fitted(mut self, g: Int, target: UmShape) -> Int:
        """The adjoint g of a broadcast result as that of an operand of shape `target`: summed over what was repeated."""
        var v = g
        if target.rows == 1 and self.shape(v).rows > 1:
            v = self.summed(v, 0)
        if target.cols == 1 and self.shape(v).cols > 1:
            v = self.summed(v, 1)
        return v

    def compared(mut self, kind: Int, a: Int, b: Int) -> Int:
        """1.0 where `a kind b` holds (`_ADJ_EQ`, ...), else 0.0, broadcast as `two` broadcasts: a session's comparison
        (`wide` alone), whose rule hands nothing on: a constant of the graph."""
        var sa = self.shape(a)
        var sb = self.shape(b)
        var rows = sb.rows if sa.rows == 1 else sa.rows
        var cols = sb.cols if sa.cols == 1 else sa.cols
        var rank = sa.rank if sa.rank >= sb.rank else sb.rank
        return self.put(_ADJ_COMPARE, [a, b], [kind], 0, UmShape(rank, rows, cols))

    def chosen(mut self, condition: Int, a: Int, b: Int, like: UmShape) -> Int:
        """a where `condition` is not 0, else b, of shape `like` (a session's where; `wide` alone)."""
        return self.put(_ADJ_WHERE, [condition, a, b], List[Int](), 0, like)

    def step(mut self, a: Int) -> Int:
        """1.0 where a is above 0, else 0.0 (`_ADJ_BIG`). For a program a Session replays (`wide`): the comparison
        a > 0, one node and a constant of the graph (the field's note)."""
        if self.zero < 0:
            self.zero = self.filled(1, 1, Float32(0.0))
            self.unit = self.filled(1, 1, Float32(1.0))
        if self.wide:
            return self.compared(_ADJ_GT, a, self.zero)
        var far = self.scaled(a, _ADJ_BIG)
        var low = self.two(_OPS_MAXIMUM, far, self.zero)
        var cut = self.two(_OPS_MINIMUM, low, self.unit)
        var again = self.scaled(cut, _ADJ_BIG)
        return self.two(_OPS_MINIMUM, again, self.unit)

    def ones(mut self) -> Int:
        if self.zero < 0:
            self.zero = self.filled(1, 1, Float32(0.0))
            self.unit = self.filled(1, 1, Float32(1.0))
        return self.unit


def _adj_axis(code: Int, ints: List[Int], sa: UmShape, what: String, node: Int, mut keep: Bool) raises -> Int:
    """The axis a sum or a mean runs over, as `um_lower_record_sized` reads it: -1 every element, 0 down the rows, 1
    along the columns; `keep`: the answer keeps the operand's rank."""
    var axis = -1
    keep = sa.rank == 2
    if code == _OPS_SUM or code == _OPS_MEAN:
        _need(len(ints) == 1, what, node, "sum and mean take one axis word")
        axis = ints[0]
        if sa.rank == 1 and axis == 0:
            axis = -1
    else:
        _need(len(ints) >= 1 and len(ints) <= 2, what, node, "sum and mean over one axis or every axis")
        if ints[0] == 0:
            keep = False
        elif ints[0] == 1:
            keep = True
        if len(ints) == 2:
            axis = ints[1]
            if axis < 0:
                axis += sa.rank
            if sa.rank == 1:
                _need(axis == 0, what, node, "the axis of a one-dimensional tensor is 0")
                axis = -1
    _need(axis >= -1 and axis <= 1, what, node, "an axis of a matrix is 0 or 1")
    return axis


def _adj_shape(b: _Adjoint, at: _AdjNode, n_floats: Int, what: String, node: Int) raises -> UmShape:
    """The shape of the saved program's node `at`, by the lowering's own rules (`um_lower_record_sized`); a node that is
    not of the language is refused here in the lowering's words."""
    var na = len(at.refs)
    var ni = len(at.ints)
    if _binary_op(at.code) != 0 and na == 2:
        var sa = b.shape(at.refs[0])
        var sb = b.shape(at.refs[1])
        _need((sa.rows == sb.rows or sa.rows == 1 or sb.rows == 1)
              and (sa.cols == sb.cols or sa.cols == 1 or sb.cols == 1), what, node,
              "operands of shapes that do not broadcast")
        return UmShape(sa.rank if sa.rank >= sb.rank else sb.rank, sb.rows if sa.rows == 1 else sa.rows,
                       sb.cols if sa.cols == 1 else sa.cols)
    if (at.code == _OPS_COMPARE and na == 2 and ni == 1) or (at.code == _OPS_WHERE and na == 3):  # lane w1474
        var made = b.shape(at.refs[0])
        for k in range(1, na):  # small-loop(the operands)
            var other = b.shape(at.refs[k])
            _need((made.rows == other.rows or made.rows == 1 or other.rows == 1)
                  and (made.cols == other.cols or made.cols == 1 or other.cols == 1), what, node,
                  "operands of shapes that do not broadcast")
            made = UmShape(made.rank if made.rank >= other.rank else other.rank, other.rows if made.rows == 1 else made.rows,
                           other.cols if made.cols == 1 else made.cols)
        return made
    if ((_unary_op(at.code) != 0 and na == 1 and n_floats == 0)
            or ((at.code == _OPS_POW or at.code == _OPS_SCALE) and na == 1 and n_floats == 1)
            or (at.code == _OPS_DETACH and na == 1)):
        return b.shape(at.refs[0])
    if at.code == _OPS_TRANSPOSE and na == 1:
        var sa = b.shape(at.refs[0])
        _need(sa.rank == 2, what, node, "transpose takes a matrix")
        return UmShape(2, sa.cols, sa.rows)
    if (at.code == _OPS_MATMUL or at.code == _OPS_MATMUL_N) and na == 2:
        var sa = b.shape(at.refs[0])
        var sb = b.shape(at.refs[1])
        _need(sa.rank == 2 and sb.rank == 2 and sa.cols == sb.rows, what, node,
              "matmul takes two matrices (R, K) and (K, C)")
        return UmShape(2, sa.rows, sb.cols)
    if (at.code == _OPS_RESHAPE and na == 1 and ni == 2) or (at.code == _OPS_RESHAPE_N and na == 1 and ni >= 2
                                                              and at.ints[0] == 0):
        var sa = b.shape(at.refs[0])
        var sh: UmShape
        if at.code == _OPS_RESHAPE:
            sh = _dims(at.ints, 0, 2, sa.count(), what, node)
        else:
            sh = _dims(at.ints, 1, ni - 1, sa.count(), what, node)
        _need(sh.count() == sa.count(), what, node, "a reshape to " + String(sh.count()) + " values of "
              + String(sa.count()))
        return sh
    if at.code == _OPS_FULL and na == 0 and ni >= 1 and n_floats >= 1:
        return _dims(at.ints, 0, ni, -1, what, node)
    if (at.code == _OPS_SUM or at.code == _OPS_MEAN or at.code == _OPS_SUM_N or at.code == _OPS_MEAN_N) and na == 1:
        var sa = b.shape(at.refs[0])
        var keep = False
        var axis = _adj_axis(at.code, at.ints, sa, what, node, keep)
        if axis == -1:
            return UmShape(sa.rank if keep else 1, 1, 1)
        if axis == 0:
            return UmShape(2, 1, sa.cols) if keep else UmShape(1, 1, sa.cols)
        return UmShape(2, sa.rows, 1) if keep else UmShape(1, 1, sa.rows)
    if at.code == _OPS_NARROW and na == 1:
        var sa = b.shape(at.refs[0])
        return _cut_shape(sa, _cut_of(at.ints, sa, what, node))
    if at.code == _OPS_CONCAT and na >= 1:
        var shapes = List[UmShape]()
        for k in range(na):  # small-loop(the tensors joined)
            shapes.append(b.shape(at.refs[k]))
        var axis = 0
        return _joined_shape(shapes, at.ints, what, node, axis)
    if at.code == _OPS_PAD and na == 1:
        var sa = b.shape(at.refs[0])
        var before = sa
        return _padded_shape(sa, at.ints, n_floats, what, node, before)
    raise Error("ValueError: " + what + ": node " + String(node) + " (operation code " + String(at.code) + " with "
                + String(na) + " tensors) is not in the user-model language; write the model from " + _language()
                + " (the continuous adjoint differentiates the program operation by operation)")


def _adj_give(mut b: _Adjoint, mut adj: List[Int], v: Int, g: Int):
    """g is one more term of the adjoint of value v (a parameter, v < 0, takes none, nor does one nobody asks for): summed
    over what v was repeated to, then added to what v has."""
    if not b.asked(v):
        return
    var term = b.fitted(g, b.shape(v))
    adj[v] = term if adj[v] < 0 else b.two(_OPS_ADD, adj[v], term)


# ---------------------------------------------------------------- lane w1301b: THE SESSION'S OPERATIONS
# (`where` is of the language since lane w1474, by the rule below; a comparison has none: it hands nothing on)
# THE REVERSE PASS'S RULES FOR OPERATIONS OF A SESSION THAT ARE NOT OF THE USER-MODEL LANGUAGE (brief w1301b item 4: the
# derivative of a captured Program as a Program, autograd/program_derive.mojo, served what a Session's backward serves,
# by THE SAME PASS: these are more rules of `_adj_pull`, written as its others are, in nodes a Session replays). NO
# CALLER OF THE LANGUAGE REACHES THEM: `_adj_shape` refuses every such node before a rule is asked for, and the
# solvers' evaluator has no instruction for one. Only autograd/program_derive.mojo admits them (its own shape rule
# for each, `_session_shape`), for programs a Session runs. A node of the language pays nothing for them: `_adj_pull`
# asks for these behind its own rules (a node of two operands that is no pair of the language; a map behind the last
# of the language's).
# EACH SLOPE HAS THE CONVENTION OF THE SESSION'S OWN FIRST-ORDER RULE AT A KINK (read: checks/numerics.mojo
# `identical_leaky_relu_vjp`, `identical_elu_vjp`, `identical_hardsigmoid_vjp`, `identical_hardswish_vjp`;
# autograd/import_ops.mojo `imp_unary_vjp_value` for clip), so that Program.grad and a backward through the same
# program agree there: leaky_relu and elu pass g for x > 0 and the lower slope AT 0; a hard sigmoid's ramp is open at
# both ends; a clip passes g AT its bounds. The mathematics of each rule stands beside it.

comptime _OPS_SOFTMAX = 17
comptime _OPS_LOG_SOFTMAX = 18
comptime _OPS_LINEAR = 19
comptime _OPS_MSE = 24
comptime _OPS_MAE = 25
comptime _OPS_BCE_LOGITS = 27
comptime _OPS_GELU = 49
comptime _OPS_SILU = 51
comptime _OPS_LEAKY_RELU = 52
comptime _OPS_ELU = 53
comptime _OPS_HARD_SIGMOID = 54
comptime _OPS_HARD_SWISH = 55
comptime _OPS_CLIP = 56
#: a loss's reduction word (autograd/session_op_admit.mojo: 0 mean, 1 sum, 3 none)
comptime _LOSS_MEAN = 0
comptime _LOSS_NONE = 3


def _adj_softmax(mut b: _Adjoint, v: Int, g: Int) -> Int:
    """v = softmax(x) along the columns: J^T g = v * (g - sum(g * v) along the columns) (d v_i / d x_j =
    v_i (delta_ij - v_j))."""
    var weighted = b.two(_OPS_MUL, g, v)
    var dot = b.summed(weighted, 1)
    var apart = b.two(_OPS_SUB, g, dot)
    return b.two(_OPS_MUL, v, apart)


def _adj_ramp(mut b: _Adjoint, x: Int, slope: Float64, offset: Float64, mut inside: Int, mut down: Int) -> Int:
    """lin = slope * x + offset, and into `inside` 1.0 where 0 < lin < 1, else 0.0 (the open ramp of a hard sigmoid);
    into `down` 1.0 where lin < 1, else 0.0 (audit w1333: what the hard swish's own value is written with)."""
    var unit = b.ones()
    var scaled_x = b.scaled_by(x, slope)
    var shift = b.filled_with(1, 1, offset)
    var lin = b.two(_OPS_ADD, scaled_x, shift)
    var up = b.step(lin)
    var rest = b.two(_OPS_SUB, unit, lin)
    down = b.step(rest)
    inside = b.two(_OPS_MUL, up, down)
    return lin


def _adj_wide_map(mut b: _Adjoint, at: _AdjNode, v: Int, g: Int) -> Int:
    """THE SESSION'S MAPS OF ONE OPERAND (the note above): the adjoint of the operand x for the adjoint g of v, or -1
    where the operand takes nothing (detach; floor, ceil, round, sign and a logical not: their slope is 0 wherever it
    is defined, as the session's own rule answers)."""
    var code = at.code
    var x = at.refs[0]
    if code == _OPS_SOFTMAX:
        return _adj_softmax(b, v, g)
    if code == _OPS_LOG_SOFTMAX:
        # v = x - log(sum(exp(x))): J^T g = g - exp(v) * sum(g) along the columns
        var total = b.summed(g, 1)
        var shares = b.single(_OPS_EXP, v)
        var taken = b.two(_OPS_MUL, shares, total)
        return b.two(_OPS_SUB, g, taken)
    if (code != _OPS_GELU and code != _OPS_SILU and code != _OPS_LEAKY_RELU and code != _OPS_ELU
            and code != _OPS_HARD_SIGMOID and code != _OPS_HARD_SWISH and code != _OPS_CLIP):
        return -1
    var unit = b.ones()
    var zero = b.zero  # (made with the unit)
    var slope = -1
    if code == _OPS_GELU:
        # v = x Phi(x) (the erf form): dv/dx = Phi(x) + x phi(x), Phi = (1 + erf(x / sqrt 2)) / 2, phi = exp(-x^2 / 2) / sqrt(2 pi)
        var over_root = b.scaled_by(x, Float64(0.7071067811865476))
        var erfed = b.single(_OPS_ERF, over_root)
        var one_more = b.two(_OPS_ADD, unit, erfed)
        var cdf = b.scaled(one_more, Float32(0.5))
        var square = b.two(_OPS_MUL, x, x)
        var under = b.scaled(square, Float32(-0.5))
        var bell = b.single(_OPS_EXP, under)
        var pdf = b.scaled_by(bell, Float64(0.3989422804014327))
        var x_pdf = b.two(_OPS_MUL, x, pdf)
        slope = b.two(_OPS_ADD, cdf, x_pdf)
    elif code == _OPS_SILU:
        # v = x s, s = sigmoid(x): dv/dx = s (1 + x (1 - s))
        var s = b.single(_OPS_SIGMOID, x)
        var rest = b.two(_OPS_SUB, unit, s)
        var x_rest = b.two(_OPS_MUL, x, rest)
        var inner = b.two(_OPS_ADD, unit, x_rest)
        slope = b.two(_OPS_MUL, s, inner)
    elif code == _OPS_LEAKY_RELU or code == _OPS_ELU:
        # 1 for x > 0; at and below 0: alpha (leaky_relu), alpha exp(x) (elu; exp of min(x, 0), so that an x far above
        # 0 gives no infinity times the 0 of `below`)
        var above = b.step(x)
        var below = b.two(_OPS_SUB, unit, above)
        var low = b.scaled_by(below, at.w)
        if code == _OPS_ELU:
            # audit w1333: exp of x on the lower side alone, picked by the side's own constant (x where it is not above
            # 0, else 0: no infinity meets the upper side's 0, for an infinite x either): its derivative AT 0 is the
            # lower side's, alpha, as the recorded backward's (autograd/higher_import.mojo `_activation_slope`), where
            # exp(minimum(x, 0)) had the derivative of a tie there (half of it by the session's rule of a minimum)
            var lower_like = b.shape(x)
            var capped = b.chosen(above, zero, x, lower_like)
            var grown = b.single(_OPS_EXP, capped)
            low = b.two(_OPS_MUL, low, grown)
        slope = b.two(_OPS_ADD, above, low)
    elif code == _OPS_HARD_SIGMOID:
        # v = clamp(a x + b, 0, 1): a strictly inside the ramp, else 0
        var inside = -1
        var beneath_end = -1
        _ = _adj_ramp(b, x, at.w, at.w1, inside, beneath_end)
        slope = b.scaled_by(inside, at.w)
    elif code == _OPS_HARD_SWISH:
        # v = x h, h = clamp(x / 6 + 1 / 2, 0, 1): h + x / 6 inside the ramp, else h. audit w1333: h written as the
        # recorded backward writes it (autograd/higher_import.mojo: lin inside the ramp, 1 from its upper end on, 0
        # below), so that its own derivative is 1 / 6 strictly inside the ramp and 0 AT both ends, the open ramp of
        # the first-order rule; minimum(maximum(lin, 0), 1) had a tie's derivative at each end
        var sixth = Float64(1.0) / Float64(6.0)  # (its float word is the float32 quotient: one rounding of 1 / 6 either way)
        var inside = -1
        var down = -1
        var lin = _adj_ramp(b, x, sixth, Float64(0.5), inside, down)
        var ramp = b.two(_OPS_MUL, inside, lin)
        var past = b.two(_OPS_SUB, unit, down)
        var h = b.two(_OPS_ADD, ramp, past)
        var x_sixth = b.scaled_by(x, sixth)
        var more = b.two(_OPS_MUL, inside, x_sixth)
        slope = b.two(_OPS_ADD, h, more)
    else:
        # clip(x, low, high): 1 where low <= x <= high (the bounds included), else 0
        var low_bound = b.filled_with(1, 1, at.w)
        var high_bound = b.filled_with(1, 1, at.w1)
        var beneath = b.two(_OPS_SUB, low_bound, x)
        var under = b.step(beneath)
        var beyond = b.two(_OPS_SUB, x, high_bound)
        var over = b.step(beyond)
        var not_under = b.two(_OPS_SUB, unit, under)
        var not_over = b.two(_OPS_SUB, unit, over)
        slope = b.two(_OPS_MUL, not_under, not_over)
    return b.two(_OPS_MUL, g, slope)


def _adj_wide(mut b: _Adjoint, at: _AdjNode, v: Int, g: Int, mut adj: List[Int]):
    """THE SESSION'S OPERATIONS OF TWO OR THREE OPERANDS (the note above): where, a linear layer, the elementwise
    losses. A comparison and a logical operation hand nothing on (their slope is 0)."""
    var code = at.code
    var na = len(at.refs)
    if code == _OPS_WHERE and na == 3:
        # v = c ? x : y: g goes to x where c holds and to y elsewhere; c takes nothing
        _ = b.ones()
        var zero = b.zero  # (made with the unit)
        var like = b.shape(v)
        var first: List[Int] = [at.refs[0], g, zero]
        var second: List[Int] = [at.refs[0], zero, g]
        var chosen = b.put(_OPS_WHERE, first, List[Int](), 0, like)
        var other = b.put(_OPS_WHERE, second, List[Int](), 0, like)
        _adj_give(b, adj, at.refs[1], chosen)
        _adj_give(b, adj, at.refs[2], other)
        return
    if code == _OPS_LINEAR and (na == 2 or na == 3):
        # v = act(x @ M + bias), M the weight as (inputs, outputs) (its recorded layout word 1: the weight is
        # (outputs, inputs), M its transpose). With u the adjoint of the product: x takes u @ M^T, M takes x^T @ u,
        # the bias the sum of u down the rows. u = g through the activation, by the activation's own rule on v
        var x = at.refs[0]
        var w = at.refs[1]
        var u = g
        var act = at.ints[0] if len(at.ints) > 0 else 0
        if act == 1:
            var above = b.step(v)  # (relu: v > 0 exactly where the product is)
            u = b.two(_OPS_MUL, g, above)
        elif act == 2:
            var unit = b.ones()
            var rest = b.two(_OPS_SUB, unit, v)
            var slope = b.two(_OPS_MUL, v, rest)
            u = b.two(_OPS_MUL, g, slope)
        elif act == 3:
            var unit = b.ones()
            var square = b.two(_OPS_MUL, v, v)
            var slope = b.two(_OPS_SUB, unit, square)
            u = b.two(_OPS_MUL, g, slope)
        elif act == 4:
            u = _adj_softmax(b, v, g)
        var out_in = len(at.ints) > 1 and at.ints[1] == 1
        if b.asked(x):
            var back = w
            if not out_in:
                back = b.turned(w)
            var to_x = b.product(u, back)
            _adj_give(b, adj, x, to_x)
        if b.asked(w):
            var sx = b.shape(x)
            var rows_of_x = b.laid(x, sx.rows, sx.cols)  # (a one-dimensional x is the row a product reads it as)
            var to_w = -1
            if out_in:
                var u_turned = b.turned(u)
                to_w = b.product(u_turned, rows_of_x)
            else:
                var x_turned = b.turned(rows_of_x)
                to_w = b.product(x_turned, u)
            _adj_give(b, adj, w, to_w)
        if na == 3:
            _adj_give(b, adj, at.refs[2], u)  # (`fitted`: summed down the rows where the bias is one row)
        return
    if (code == _OPS_MSE or code == _OPS_MAE or code == _OPS_BCE_LOGITS) and na == 2:
        # the loss of a prediction x against a target y, element by element, then its reduction: with d = x - y,
        #   mse   d^2:                                    to x 2 d,                to y -2 d
        #   mae   |d|:                                    to x sign(d) (0 at 0),   to y -sign(d)
        #   bce   max(x, 0) - x y + log(1 + exp(-|x|)):   to x sigmoid(x) - y,     to y -x
        # each times g ("none": g has the terms' shape; "sum": g is one number; "mean": g over the count of terms)
        var x = at.refs[0]
        var y = at.refs[1]
        var reduction = at.ints[0] if len(at.ints) > 0 else _LOSS_MEAN
        var share = g
        if reduction == _LOSS_MEAN:
            var terms = b.shape(x).count()  # (read before the call that writes into `b`)
            share = b.scaled_by(g, Float64(1.0) / Float64(terms))  # (lane w1453: 1 / K in float64 beside its word, as the forward's mean)
        var to_x = -1
        var to_y = -1
        if code == _OPS_BCE_LOGITS:
            var s = b.single(_OPS_SIGMOID, x)
            var miss = b.two(_OPS_SUB, s, y)
            to_x = b.two(_OPS_MUL, share, miss)
            var through = b.two(_OPS_MUL, share, x)
            to_y = b.scaled(through, Float32(-1.0))
        else:
            var d = b.two(_OPS_SUB, x, y)
            var slope = -1
            if code == _OPS_MSE:
                slope = b.scaled(d, Float32(2.0))
            else:
                var above = b.step(d)
                var turned = b.scaled(d, Float32(-1.0))
                var below = b.step(turned)
                slope = b.two(_OPS_SUB, above, below)
            to_x = b.two(_OPS_MUL, share, slope)
            to_y = b.scaled(to_x, Float32(-1.0))
        _adj_give(b, adj, x, to_x)
        _adj_give(b, adj, y, to_y)


def _adj_wide_power(mut b: _Adjoint, x: Int, y: Int, v: Int, g: Int, mut to_x: Int, mut to_y: Int):
    """v = x ** y FOR A PROGRAM A SESSION REPLAYS (audit w1333; `_Adjoint.wide`): the session's own first-order rule
    (autograd/import_ops.mojo `imp_binary_vjp_value`) in nodes, each guard computed on an operand made safe first:
      into x: g y x ** (y - 1), and 0 where y = 0 (0 * x ** -1 is no number at x = 0): the power taken with the exponent
              1 there, so the branch that is not read holds 1 and not an infinity;
      into y: g v log(x), and 0 where x = 0 and y >= 0 (0 * log 0 is no number): the logarithm taken of 1 there.
    A guard is a product of comparisons, a constant of the graph; `where` routes the upstream, so a second derivative
    sends 0 into the branch that is not read, and 0 times the finite number it holds is 0 (it was 0 * infinity).
    An operand nobody asks is left as it was handed in."""
    var unit = b.ones()
    var zero = b.zero  # (made with the unit)
    var like = b.shape(v)
    if b.asked(x):
        var exponent_like = b.shape(y)
        var live = b.compared(_ADJ_NE, y, zero)
        var exponent = b.chosen(live, y, unit, exponent_like)
        var less = b.two(_OPS_SUB, exponent, unit)
        var lower = b.two(_OPS_POW, x, less)
        var slope = b.two(_OPS_MUL, exponent, lower)
        var term = b.two(_OPS_MUL, g, slope)
        to_x = b.chosen(live, term, zero, like)
    if b.asked(y):
        var at_zero = b.compared(_ADJ_EQ, x, zero)
        var upward = b.compared(_ADJ_GE, y, zero)
        var dead = b.two(_OPS_MUL, at_zero, upward)
        var base = b.chosen(dead, unit, x, like)
        var logged = b.single(_OPS_LOG, base)
        var grown = b.two(_OPS_MUL, v, logged)
        var term = b.two(_OPS_MUL, g, grown)
        to_y = b.chosen(dead, zero, term, like)


def _adj_wide_end(mut b: _Adjoint, largest: Bool, mine: Int, other: Int, g: Int) -> Int:
    """The share of the upstream g that operand `mine` of minimum(mine, other) (maximum where `largest`) takes, FOR A
    PROGRAM A SESSION REPLAYS (audit w1333; `_Adjoint.wide`): the session's own weights (autograd/import_ops.mojo
    `imp_binary_vjp_value`; the recorded backward's, autograd/higher_import.mojo `_pair_term`): 1 where it is the one
    taken, 1/2 at a tie, 1 where it is a NaN, else 0; made of comparisons, so a constant of the graph."""
    var tie = b.compared(_ADJ_EQ, mine, other)
    var taken = b.compared(_ADJ_GT if largest else _ADJ_LT, mine, other)
    var no_number = b.compared(_ADJ_NE, mine, mine)
    var half = b.scaled(tie, Float32(0.5))
    var some = b.two(_OPS_ADD, half, taken)
    var weight = b.two(_OPS_ADD, some, no_number)
    return b.two(_OPS_MUL, g, weight)


def _adj_pull(mut b: _Adjoint, at: _AdjNode, v: Int, g: Int, mut adj: List[Int], what: String, node: Int) raises:
    """The adjoint g of node `at`'s value v, handed to its operands: one operation's rule of the calculus, in nodes of
    the language. g has v's (rows, cols)."""
    var code = at.code
    var na = len(at.refs)
    if _binary_op(code) != 0 and na == 2:
        var x = at.refs[0]
        var y = at.refs[1]
        # (every value is made by a statement of its own, then handed on: no call on `b` stands inside another)
        var to_x = g
        var to_y = g
        if code == _OPS_SUB:
            to_y = b.scaled(g, Float32(-1.0))
        elif code == _OPS_MUL:
            to_x = b.two(_OPS_MUL, g, y)
            to_y = b.two(_OPS_MUL, g, x)
        elif code == _OPS_DIV:
            to_x = b.two(_OPS_DIV, g, y)                           # g / y
            var through = b.two(_OPS_MUL, to_x, v)                 # g x / y^2
            to_y = b.scaled(through, Float32(-1.0))
        elif b.wide and code == _OPS_POW:
            # (audit w1333: the session's guards at the two edges, for a program a Session replays)
            _adj_wide_power(b, x, y, v, g, to_x, to_y)
        elif b.wide and code != _OPS_ADD:
            # (audit w1333: minimum, maximum with the session's weights: a tie halves)
            to_x = _adj_wide_end(b, code == _OPS_MAXIMUM, x, y, g)
            to_y = _adj_wide_end(b, code == _OPS_MAXIMUM, y, x, g)
        elif code == _OPS_POW:
            # v = x ** y: dv/dx = y x ** (y - 1), dv/dy = v log x
            var unit = b.ones()
            var less = b.two(_OPS_SUB, y, unit)
            var lower = b.two(_OPS_POW, x, less)
            var slope = b.two(_OPS_MUL, y, lower)
            to_x = b.two(_OPS_MUL, g, slope)
            var logged = b.single(_OPS_LOG, x)
            var grown = b.two(_OPS_MUL, v, logged)
            to_y = b.two(_OPS_MUL, g, grown)
        elif code != _OPS_ADD:
            # minimum: x where x <= y, else y; maximum: x where x >= y, else y (a tie goes to the first operand)
            var apart = 0
            if code == _OPS_MINIMUM:
                apart = b.two(_OPS_SUB, x, y)
            else:
                apart = b.two(_OPS_SUB, y, x)
            var second = b.step(apart)
            var unit = b.ones()
            var first = b.two(_OPS_SUB, unit, second)
            to_x = b.two(_OPS_MUL, g, first)
            to_y = b.two(_OPS_MUL, g, second)
        _adj_give(b, adj, x, to_x)
        _adj_give(b, adj, y, to_y)
        return
    if na != 1:
        if na >= 2:
            _adj_wide(b, at, v, g, adj)  # (lane w1301b: where, a linear layer, a loss: THE SESSION'S OPERATIONS below)
        return  # (full: no operand)
    var x = at.refs[0]
    if not b.asked(x):
        return  # (a parameter: data of the model)
    var sx = b.shape(x)
    var to = -1
    if code == _OPS_SCALE:
        to = b.scaled_by(g, at.w)
    elif code == _OPS_POW:
        if b.wide and at.f == Float32(0.0):
            # (audit w1333: x ** 0 is 1 everywhere: the session's rule answers 0, where 0 * x ** -1 is no number at 0)
            return
        # (lane w1453: the exponent less 1 in float64. Its float word is the float32 difference's: where the float64
        # difference is not exact the exponent is below 2^-29 or above 2^53, and both round to -1 or to the exponent)
        var lower = b.raised_to(x, at.w - Float64(1.0))
        var slope = b.scaled_by(lower, at.w)
        to = b.two(_OPS_MUL, g, slope)
    elif code == _OPS_EXP:
        to = b.two(_OPS_MUL, g, v)
    elif code == _OPS_LOG:
        to = b.two(_OPS_DIV, g, x)
    elif code == _OPS_SQRT:
        var share = b.two(_OPS_DIV, g, v)
        to = b.scaled(share, Float32(0.5))
    elif code == _OPS_SIGMOID:
        var unit = b.ones()
        var rest = b.two(_OPS_SUB, unit, v)
        var slope = b.two(_OPS_MUL, v, rest)
        to = b.two(_OPS_MUL, g, slope)
    elif code == _OPS_TANH:
        var unit = b.ones()
        var square = b.two(_OPS_MUL, v, v)
        var slope = b.two(_OPS_SUB, unit, square)
        to = b.two(_OPS_MUL, g, slope)
    elif code == _OPS_SOFTPLUS:
        var slope = b.single(_OPS_SIGMOID, x)
        to = b.two(_OPS_MUL, g, slope)
    elif code == _OPS_ABS:
        var above = b.step(x)
        var turned = b.scaled(x, Float32(-1.0))
        var below = b.step(turned)
        var side = b.two(_OPS_SUB, above, below)  # the sign, 0 at 0
        to = b.two(_OPS_MUL, g, side)
    elif code == _OPS_SIN:
        var slope = b.single(_OPS_COS, x)
        to = b.two(_OPS_MUL, g, slope)
    elif code == _OPS_COS:
        var slope = b.single(_OPS_SIN, x)
        var through = b.two(_OPS_MUL, g, slope)
        to = b.scaled(through, Float32(-1.0))
    elif code == _OPS_RECIPROCAL:
        var square = b.two(_OPS_MUL, v, v)
        var through = b.two(_OPS_MUL, g, square)
        to = b.scaled(through, Float32(-1.0))
    elif code == _OPS_RELU:
        var above = b.step(x)
        to = b.two(_OPS_MUL, g, above)
    elif code == _OPS_ERF:
        # d erf(x) / dx = (2 / sqrt(pi)) exp(-x^2)
        var square = b.two(_OPS_MUL, x, x)
        var under = b.scaled(square, Float32(-1.0))
        var bell = b.single(_OPS_EXP, under)
        var slope = b.scaled_by(bell, Float64(1.1283791670955126))
        to = b.two(_OPS_MUL, g, slope)
    elif code >= OPS_LOG1P and code <= OPS_TAN:
        to = _adj_elementary(b, code, x, v, g)  # (lane w1474)
    elif code == _OPS_TRANSPOSE:
        to = b.turned(g)
    elif code == _OPS_RESHAPE or code == _OPS_RESHAPE_N:
        to = b.laid(g, sx.rows, sx.cols)
    elif code == _OPS_NARROW:
        to = _adj_uncut(b, g, sx, _cut_of(at.ints, sx, what, node))
    elif code == _OPS_PAD:
        var before = sx
        var sv = _padded_shape(sx, at.ints, 1, what, node, before)
        var whole = b.laid(g, sv.rows, sv.cols)
        var rows_of = b.cut(whole, 0, before.rows, sx.rows)
        to = b.cut(rows_of, 1, before.cols, sx.cols)
    elif code == _OPS_SUM or code == _OPS_MEAN or code == _OPS_SUM_N or code == _OPS_MEAN_N:
        var keep = False
        var axis = _adj_axis(code, at.ints, sx, what, node, keep)
        var spread = g
        var over = sx.count()
        if axis == 0:
            over = sx.rows
        elif axis == 1:
            over = sx.cols
            if not keep:
                spread = b.laid(g, sx.rows, 1)  # (the answer of a sum along the columns without its axis is a row)
        if code == _OPS_MEAN or code == _OPS_MEAN_N:
            spread = b.scaled_by(spread, Float64(1.0) / Float64(over))  # (lane w1453: as the forward's mean keeps its 1 / K)
        var whole = b.filled(sx.rows, sx.cols, Float32(1.0))
        to = b.two(_OPS_MUL, whole, spread)
    else:
        to = _adj_wide_map(b, at, v, g)  # (lane w1301b; -1 for detach and for a map whose slope is 0 everywhere)
    if to >= 0:  # (detach: its operand takes nothing)
        _adj_give(b, adj, x, to)


def _adj_elementary(mut b: _Adjoint, code: Int, x: Int, v: Int, g: Int) -> Int:
    """The adjoint g of v = log1p, expm1, arctan, arcsin or tan of x, handed to x (lane w1474; the slopes of usermodel/elementary.mojo)."""
    var unit = b.ones()
    if code == OPS_EXPM1:
        var slope = b.two(_OPS_ADD, v, unit)
        return b.two(_OPS_MUL, g, slope)
    if code == OPS_TAN:
        var square = b.two(_OPS_MUL, v, v)
        var slope = b.two(_OPS_ADD, unit, square)
        return b.two(_OPS_MUL, g, slope)
    if code == OPS_LOG1P:
        var under = b.two(_OPS_ADD, unit, x)
        return b.two(_OPS_DIV, g, under)
    if code == OPS_ARCTAN:
        var square = b.two(_OPS_MUL, x, x)
        var under = b.two(_OPS_ADD, unit, square)
        return b.two(_OPS_DIV, g, under)
    var less = b.two(_OPS_SUB, unit, x)
    var more = b.two(_OPS_ADD, unit, x)
    var product = b.two(_OPS_MUL, less, more)
    var under = b.single(_OPS_SQRT, product)
    return b.two(_OPS_DIV, g, under)


def _adj_uncut(mut b: _Adjoint, g: Int, sx: UmShape, cut: _Cut) -> Int:
    """The adjoint g of a slice of a value of shape `sx`, at the slice's own positions of it and 0 at the others (lane S9):
    the transpose of the slice. A step above 1 puts step - 1 zeros behind every number first, a number a row of a matrix of
    `step` columns."""
    var along_rows = cut.axis == 0
    var extent = sx.rows if along_rows else sx.cols
    var lines = sx.cols if along_rows else sx.rows
    var v = b.laid(g, cut.length, lines) if along_rows else b.laid(g, lines, cut.length)
    var held = cut.length
    if cut.step > 1:
        if along_rows:
            v = b.turned(v)  # (a line a row)
        var column = b.laid(v, lines * cut.length, 1)
        var spread = b.padded(column, 0, 0, 0, cut.step - 1)
        v = b.laid(spread, lines, cut.length * cut.step)
        held = min(cut.length * cut.step, extent - cut.start)
        v = b.cut(v, 1, 0, held)
        if along_rows:
            v = b.turned(v)
    var behind = extent - cut.start - held
    if along_rows:
        return b.padded(v, cut.start, 0, behind, 0)
    return b.padded(v, 0, cut.start, 0, behind)


def _adj_concat(mut b: _Adjoint, at: _AdjNode, g: Int, mut adj: List[Int], what: String, node: Int) raises:
    """v = the tensors of `at` joined: each takes its own piece of g (lane S9)."""
    var shapes = List[UmShape]()
    for k in range(len(at.refs)):  # small-loop(the tensors joined)
        shapes.append(b.shape(at.refs[k]))
    var axis = 0
    var sv = _joined_shape(shapes, at.ints, what, node, axis)
    var whole = b.laid(g, sv.rows, sv.cols)
    var first = 0
    for k in range(len(at.refs)):  # small-loop(as above)
        var length = shapes[k].rows if axis == 0 else shapes[k].cols
        if b.asked(at.refs[k]):
            var piece = b.cut(whole, axis, first, length)
            _adj_give(b, adj, at.refs[k], piece)
        first += length


def _adj_matmul(mut b: _Adjoint, at: _AdjNode, g: Int, mut adj: List[Int]):
    """v = x @ y: the adjoint of x is g @ y^T, that of y is x^T @ g."""
    var x = at.refs[0]
    var y = at.refs[1]
    if b.asked(x):
        var y_turned = b.turned(y)
        var to_x = b.product(g, y_turned)
        _adj_give(b, adj, x, to_x)
    if b.asked(y):
        var x_turned = b.turned(x)
        var to_y = b.product(x_turned, g)
        _adj_give(b, adj, y, to_y)


def _adj_input(rf: Int, state_first: Bool) -> Int:
    """Reference rf of the record with its first two inputs in the order (time, state): exchanged when the program takes
    the state first."""
    return 1 - rf if state_first and rf >= 0 and rf < 2 else rf


# (the three steps every adjoint of a record is written with: the continuous adjoint above and `um_pull_plan`; once per
# lowering)
def _adj_params(xi: List[Int64], mut r: _Words, version: Int, mut b: _Adjoint, mut params: List[Float32],
                what: String) raises -> List[Int]:
    """The record's parameters: their shapes into `b`, their words checked. Answers how many there are, where their shapes
    begin and end and where their kinds end."""
    var n_p = r.take(xi, what)
    _need(n_p >= 0, what, -1, "a damaged parameter count")
    var shapes_from = r.at
    for j in range(n_p):  # small-loop(the program's parameters)
        b.pshapes.append(r.shape(xi, what, "parameter " + String(j)))
    var shapes_to = r.at
    if version == 3:
        for _ in range(n_p):  # small-loop(the parameters' kinds, read past)
            _ = r.take(xi, what)
    var held = 0
    for j in range(n_p):  # small-loop(the parameters' word counts)
        held += b.pshapes[j].count()
    if held == 0:
        params.clear()  # (a program without parameters may carry one unused word: `um_lower_record_sized`)
    elif len(params) != held:
        raise Error("ValueError: " + what + ": the program's parameters hold " + String(len(params)) + " values; "
                    + "their shapes need " + String(held))
    return [n_p, shapes_from, shapes_to, r.at]


def _adj_nodes(xi: List[Int64], mut r: _Words, mut b: _Adjoint, mut own: List[_AdjNode], floats: List[Float32], n_in: Int,
               n_p: Int, state_first: Bool, state_at: Int, y_value: Int, by: Int, what: String) raises -> Int:
    """The program's own nodes into `b` and `own`, a node's reference moved by `by` and input `state_at` (-1: none) read as
    value `y_value`. Answers the output's reference; `r` stands behind the output's shape."""
    var nn = r.take(xi, what)
    _need(nn >= 0, what, -1, "a damaged node count")
    var f_at = 0
    for node in range(nn):  # driver-loop: over the program's nodes (their words, once per lowering)
        var code = r.take(xi, what)
        var na = r.take(xi, what)
        _need(na >= 0 and (na <= 3 or code == _OPS_CONCAT), what, node, "a damaged argument count, or a node that is not of the user-model "
              + "language (write the model from " + _language() + ")")
        var refs = List[Int]()
        for _ in range(na):  # small-loop(a node's input refs)
            var rf = r.take(xi, what)
            _need(rf >= -n_p and rf < n_in + node, what, node, "reads a value that is not before it")
            rf = _adj_input(rf, state_first)
            if rf >= 0 and rf == state_at:
                rf = y_value
            elif rf >= n_in:
                rf += by
            refs.append(rf)
        var ni = r.take(xi, what)
        _need(ni >= 0 and (ni <= 16 or code == _OPS_NARROW), what, node, "a damaged integer count, or a node that is not of the user-model "
              + "language (write the model from " + _language() + ")")
        var ints = List[Int]()
        for _ in range(ni):  # small-loop(a node's integer arguments)
            ints.append(r.take(xi, what))
        var nf = r.take(xi, what)
        _need(nf >= 0 and f_at + nf <= len(floats), what, node, "a damaged float count")
        var first_float = floats[f_at] if nf > 0 else Float32(0.0)
        f_at += nf
        var taken = _AdjNode(code, refs^, ints^, first_float)
        if nf > 0:
            taken.at = f_at - nf  # (lane w1453: where `_adj_exact` looks for the number it was rounded from)
        var sh = _adj_shape(b, taken, nf, what, node)
        _ = b.put(code, taken.refs, taken.ints, nf, sh)
        own.append(taken^)
    var n_out = r.take(xi, what)
    if n_out != 1:
        raise Error("ValueError: " + what + ": a user model's program has exactly one output, not " + String(n_out))
    var answer = r.take(xi, what)
    _need(answer >= -n_p and answer < n_in + nn, what, -1, "the output names no value of the program")
    answer = _adj_input(answer, state_first)
    if answer >= 0 and answer == state_at:
        answer = y_value
    elif answer >= n_in:
        answer += by
    _ = _shape_words(xi, r, what)
    return answer


def _adj_exact(mut own: List[_AdjNode], numbers: ProgramLiterals):
    """lane w1453: each node of `own` whose first float word float32 rounded takes the number it was rounded from
    (`numbers`: by float word, ascending, as the nodes' words are). One walk, once per lowering; one compare for a
    program without such a number."""
    var held = len(numbers.at)
    if held == 0:
        return
    var next = 0
    for k in range(len(own)):  # driver-loop: over the program's nodes (once per lowering)
        var first = own[k].at
        if first < 0:
            continue
        while next < held and numbers.at[next] < first:  # small-loop(the program's numbers)
            next += 1
        if next == held:
            return
        if numbers.at[next] == first:
            own[k].w = numbers.value[next]


def _adj_back(mut b: _Adjoint, own: List[_AdjNode], first: Int, answer: Int, seed: Int, what: String) raises -> List[Int]:
    """The adjoint of every value (-1: none) from `seed`, the adjoint of the answer in any shape; node 0 is value `first`."""
    var adj = List[Int](length=first + len(own), fill=-1)
    if answer >= 0:
        var seeded = b.shape(answer)
        adj[answer] = b.laid(seed, seeded.rows, seeded.cols)
    var node = len(own) - 1
    while node >= 0:  # driver-loop: over the program's nodes, the last first (once per lowering)
        var v = first + node
        var g = adj[v]
        if g >= 0:
            if own[node].code == _OPS_MATMUL or own[node].code == _OPS_MATMUL_N:
                _adj_matmul(b, own[node], g, adj)
            elif own[node].code == _OPS_CONCAT:
                _adj_concat(b, own[node], g, adj, what, node)
            else:
                _adj_pull(b, own[node], v, g, adj, what, node)
        node -= 1
    return adj^


def um_pull_plan(record: UmRecord, n_out: Int) raises -> List[Float32]:
    """THE PULLBACK OF A PROGRAM IN ITS LATER INPUTS (lane w1188): for a program f(x, args) of `n_out` values, the plan of the
    program of (x, args, w), w of f's extent as one more input, that answers (df/dargs)^T w, one number for each of args'
    numbers in order: a linear operator's gradient in its programs' numbers (operators/). Written by the same reverse pass
    over the record as the adjoint form, so it is one more program of the language, evaluated in the same launches.
    THE ANSWER is one run of words over several inputs' gradients. A concatenation makes the same copies, but of one input
    it is that gradient's own words, which may be an input's or a constant's, and the callers read words the evaluation
    wrote. So the record ends in a copy of each gradient, one after another, and answers the last; the lowering gives each result the words after the last one's, so the copies are
    the evaluation's last words, and the plan's header names them all. What x and the values made of it alone would take
    is not written (`_Adjoint.idle`)."""
    ref xi = record.ints
    ref what = record.what
    var floats = record.floats.copy()
    var params = record.params.copy()
    var r = _Words()
    var version = r.take(xi, what)
    _need(version == 1 or version == 2 or version == 3, what, -1, "an unknown program record version " + String(version))
    var n_in = r.take(xi, what)
    if n_in < 2:
        raise Error("ValueError: " + what + ": the program takes no input after its first, so there is no derivative in one")
    var b = _Adjoint(n_in + 1)
    var inputs_from = r.at
    var count = 0
    for k in range(n_in):  # small-loop(the program's inputs)
        b.shapes.append(r.shape(xi, what, "input " + String(k)))
        if k > 0:
            count += b.shapes[k].count()
    var inputs_to = r.at
    b.shapes.append(UmShape(1, 1, n_out))
    var kinds = List[Int64]()
    if version != 1:
        for _ in range(n_in):  # small-loop(the program's inputs)
            kinds.append(Int64(r.take(xi, what)))
        kinds.append(Int64(0))
    var words_at = _adj_params(xi, r, version, b, params, what)
    var n_p = words_at[0]
    var own = List[_AdjNode]()
    var answer = _adj_nodes(xi, r, b, own, floats, n_in, n_p, False, -1, -1, 1, what)
    var tail_from = r.at
    if b.shape(answer).count() != n_out:
        raise Error("ValueError: " + what + ": the program answers " + String(b.shape(answer).count()) + " values, not "
                    + String(n_out))
    var idle = List[Bool](length=n_in + 1, fill=False)
    idle[0] = True
    for node in range(len(own)):  # driver-loop: over the program's nodes (once per lowering)
        var alone = True  # whether it is made of x and of the model's data alone
        for e in range(len(own[node].refs)):  # small-loop(a node's operands)
            var rf = own[node].refs[e]
            alone = alone and (rf < 0 or idle[rf])
        idle.append(alone)
    b.idle = idle^
    var adj = _adj_back(b, own, n_in + 1, answer, n_in, what)
    var each = List[Int]()  # args' gradients, a column each
    for k in range(1, n_in):  # small-loop(args' inputs)
        var wide = b.shapes[k].count()
        if adj[k] < 0:  # (the answer does not read it)
            each.append(b.filled(wide, 1, Float32(0.0)))
        else:
            each.append(b.laid(adj[k], wide, 1))
    var result = -1
    for k in range(len(each)):  # small-loop(args' inputs: the copies, the last nodes)
        result = b.single(_OPS_DETACH, each[k])
    var words = List[Int64](capacity=len(xi) + len(b.words) + 64)
    words.append(Int64(version))
    words.append(Int64(n_in + 1))
    for e in range(inputs_from, inputs_to):  # small-loop(the inputs' shapes, as they are)
        words.append(xi[e])
    words.append(Int64(1))
    words.append(Int64(n_out))
    for k in range(len(kinds)):  # small-loop(the inputs' kinds)
        words.append(kinds[k])
    words.append(Int64(n_p))
    for e in range(words_at[1], words_at[3]):  # small-loop(the parameters' shapes and, in version 3, their kinds)
        words.append(xi[e])
    words.append(Int64(b.count))
    for e in range(len(b.words)):  # driver-loop: over the nodes' words
        words.append(b.words[e])
    words.append(Int64(1))
    words.append(Int64(result))
    words.append(Int64(2))
    words.append(Int64(b.shape(result).rows))
    words.append(Int64(1))
    # (the pass's own numbers, `b.exact`, are not written: an operator has no 64-bit evaluation to read them)
    for e in range(tail_from, len(xi)):  # small-loop(the record's literals, as they are)
        words.append(xi[e])
    for e in range(len(b.floats)):  # small-loop(the added nodes' float words, behind the program's own)
        floats.append(b.floats[e])
    var rounded = ProgramLiterals()  # (for a 64-bit evaluation, which an operator has not)
    var plan = um_lower_record_sized(words, floats, params, what, record.given, List[Int](), rounded)
    # (the copies are the evaluation's last `count` words)
    plan[UH_OUT] = int_word(word_int(plan[UH_SLOTS]) - count)
    plan[UH_OUTN] = int_word(count)
    plan[UH_OUT_ROWS] = int_word(count)
    plan[UH_OUT_COLS] = int_word(1)
    return plan^


def _adjoint_record(xi: List[Int64], mut floats: List[Float32], mut params: List[Float32], state_first: Bool,
                    carried: Bool, what: String, given: ProgramLiterals) raises -> List[Int64]:
    """The ADJOINT FORM of a program record (the note above): the record's words; `floats` gains the float words of the
    nodes added, `params` stays the program's own.
    THE NUMBERS FLOAT32 ROUNDED (lane w1453, lane S18's task 1). The program's own are the record's, or `given` where the
    record holds none (`um_lower_record_sized`'s reading). A rule that writes a node's number into the derivative writes
    the number, not its float32 word (`_AdjNode.w`), and the pass's own constants that float32 does not hold are kept too
    (`_Adjoint.exact`); all of them stand behind the derived record, so that it is differentiated AGAIN with them
    (optimize/record_slopes.mojo: the second and third derivatives of a continuation) and a 64-bit evaluation of the
    adjoint form reads what the program's own reads. The float words are what they were: every one is its number rounded
    once. A record with no such number ends where it ended.
    `state_first`: the record's input 0 is the state and its input 1 the
    time; the derived record's inputs are the time, z and args' under either order. `carried` False (lane w1224, the
    forms 'costate' and 'costate:y'): args' part q is not carried: z is [y | a], 2 n words, and the answer
    [ f | -(df/dy)^T a ]: what a backward integration needs where no gradient of args is asked
    (autograd/solver_node.mojo THE GRADIENT ASKED). args stay inputs: f reads them."""
    var r = _Words()
    var version = r.take(xi, what)
    _need(version == 1 or version == 2 or version == 3, what, -1, "an unknown program record version "
          + String(version))
    var n_in = r.take(xi, what)
    if n_in < 2:
        raise Error("ValueError: " + what + ": the program has " + String(n_in) + " inputs; a right-hand side takes the "
                    + "time, the state and then args' numbers")
    var b = _Adjoint(n_in)
    var in_words = List[List[Int64]]()
    for k in range(n_in):  # small-loop(the program's inputs)
        var from_word = r.at
        var sh = r.shape(xi, what, "input " + String(k))
        var words = List[Int64]()
        for e in range(from_word, r.at):  # small-loop(one shape's words)
            words.append(xi[e])
        in_words.append(words^)
        b.shapes.append(sh)
    if state_first:  # (the first two inputs exchanged here and in every reference: `_adj_input`)
        var state_words = in_words[0].copy()
        in_words[0] = in_words[1].copy()
        in_words[1] = state_words^
        var held_shape = b.shapes[0]
        b.shapes[0] = b.shapes[1]
        b.shapes[1] = held_shape
    var state_at = 1
    if b.shapes[0].count() != 1:
        raise Error("ValueError: " + what + ": the time is one value, and this program's input "
                    + String(1 if state_first else 0) + " holds " + String(b.shapes[0].count()))
    var state_shape = b.shapes[state_at]
    var n = state_shape.count()
    var k_total = 0
    var q_stop = n_in if carried else 2  # (args' inputs whose part of the adjoint is carried: all of them, or none)
    for k in range(2, q_stop):  # small-loop(args' inputs)
        k_total += b.shapes[k].count()
    var big = 2 * n + k_total
    var kinds = List[Int64]()
    if version != 1:
        for _ in range(n_in):  # small-loop(the program's inputs)
            kinds.append(Int64(r.take(xi, what)))
        if state_first:
            var held_kind = kinds[0]
            kinds[0] = kinds[1]
            kinds[1] = held_kind
    var words_at = _adj_params(xi, r, version, b, params, what)
    var n_p = words_at[0]
    # the nodes that cut z (no float word): y in the state's own shape, a as a column. Both are z's own words
    b.shapes[state_at] = UmShape(1, 1, big)
    var column = b.laid(state_at, big, 1)
    var y_column = b.cut(column, 0, 0, n)
    var y_value = 0
    if state_shape.rank == 1:
        y_value = b.put(_OPS_RESHAPE_N, [y_column], [0, n], 0, UmShape(1, 1, n))
    else:
        y_value = b.laid(y_column, state_shape.rows, state_shape.cols)
    var a_column = b.cut(column, 0, n, n)
    var prefix = b.count
    # the program's own nodes, their references moved
    var own = List[_AdjNode]()
    var answer = _adj_nodes(xi, r, b, own, floats, n_in, n_p, state_first, state_at, y_value, prefix, what)
    var tail_from = r.at
    if b.shape(answer).count() != n:
        raise Error("ValueError: " + what + ": the program answers " + String(b.shape(answer).count())
                    + " values for a state of " + String(n) + "; a right-hand side answers dy/dt, one value a component")
    var numbers = program_literals_read(xi, tail_from, floats, len(params), "ValueError: " + what)
    if len(numbers.at) == 0:
        numbers = given.copy()
    _adj_exact(own, numbers)
    # THE ADJOINT PASS: the last node first, from the seed a on the answer
    var adj = _adj_back(b, own, n_in + prefix, answer, a_column, what)
    # the answer [ f | -(df/dy)^T a | -(df/dtheta)^T a ], one column below another; 0 for what f does not read
    var parts = List[Int]()
    parts.append(b.laid(answer, n, 1))
    if adj[y_value] >= 0:
        var state_column = b.laid(adj[y_value], n, 1)
        var pulled = b.scaled(state_column, Float32(-1.0))
        parts.append(pulled)
    else:
        parts.append(b.filled(n, 1, Float32(0.0)))
    for k in range(2, q_stop):  # small-loop(args' inputs)
        var held_here = b.shapes[k].count()
        if adj[k] < 0:
            parts.append(b.filled(held_here, 1, Float32(0.0)))
            continue
        var args_column = b.laid(adj[k], held_here, 1)
        parts.append(b.scaled(args_column, Float32(-1.0)))
    var whole = b.stacked(parts)
    var result = b.put(_OPS_RESHAPE_N, [whole], [0, big], 0, UmShape(1, 1, big))
    # the derived record
    var words = List[Int64](capacity=len(xi) + len(b.words) + 64)
    words.append(Int64(version))
    words.append(Int64(n_in))
    for k in range(n_in):  # small-loop(the program's inputs)
        if k == state_at:
            words.append(Int64(1))
            words.append(Int64(big))
            continue
        for e in range(len(in_words[k])):  # small-loop(one shape's words)
            words.append(in_words[k][e])
    for k in range(len(kinds)):  # small-loop(the inputs' kinds)
        words.append(kinds[k])
    words.append(Int64(n_p))
    for e in range(words_at[1], words_at[3]):  # small-loop(the parameters' shapes and, in version 3, their kinds)
        words.append(xi[e])
    words.append(Int64(b.count))
    for e in range(len(b.words)):  # driver-loop: over the nodes' words
        words.append(b.words[e])
    words.append(Int64(1))
    words.append(Int64(result))
    words.append(Int64(1))
    words.append(Int64(big))
    # the numbers float32 rounded: the program's own where they were, then the pass's, behind the program's float words
    var own_floats = len(floats)
    for e in range(len(b.exact.at)):  # small-loop(the pass's numbers)
        numbers.at.append(own_floats + b.exact.at[e])
        numbers.value.append(b.exact.value[e])
    numbers.put(words)
    for e in range(len(b.floats)):  # small-loop(the added nodes' float words, behind the program's own)
        floats.append(b.floats[e])
    return words^


struct UmAsked(Movable):
    """What `um_record_asked` answers of a record: whether it holds a function node, the words of each of its inputs
    in order and the words of its one output (0 where the record is damaged or has another count of outputs: the
    lowering's own words then refuse it)."""
    var asks: Bool
    var inputs: List[Int]
    var outputs: Int
    #: the output's rows and columns as the lowering says them (`UmShape`: a vector is one row); 0 where `outputs` is, or
    #: where it has more than two axes (then the answer is a vector of its values)
    var rows: Int
    var cols: Int

    def __init__(out self):
        self.asks = False
        self.inputs = List[Int]()
        self.outputs = 0
        self.rows = 0
        self.cols = 0


def _count_of(shape: List[Int64]) -> Int:
    """The elements of a shape's words (the rank, then the extents); a scalar is one."""
    var count = 1
    for e in range(1, len(shape)):  # small-loop(a shape's axes: at most 8)
        count *= Int(shape[e])
    return count


def um_record_asked(xi: List[Int64], what: String) -> UmAsked:
    """WHICH EVALUATOR A RECORD TAKES (lane w1245), read once when a solve is planned and only for a program that packed
    no plan: `asks` when a node is a Session.function node (codes 310 and 311), whose program the point evaluator cannot
    run and the asking evaluator answers (usermodel/asked.mojo). The nodes' words are read past as they are, whatever
    their operation. Never raises: a damaged record answers `asks` False, and the lowering refuses it in its words."""
    var found = UmAsked()
    try:
        _asked_read(xi, what, found)
    except:
        found.asks = False
    return found^


def _asked_read(xi: List[Int64], what: String, mut found: UmAsked) raises:
    """`um_record_asked`'s reading; raises where the record is damaged."""
    if True:
        var r = _Words()
        var version = r.take(xi, what)
        _need(version >= 1 and version <= 3, what, -1, "an unknown program record version")
        var n_in = r.take(xi, what)
        var sizes = List[Int]()
        for _ in range(n_in):  # small-loop(the program's inputs)
            sizes.append(_count_of(_shape_words(xi, r, what)))
        if version != 1:
            for _ in range(n_in):  # small-loop(the inputs' kinds, read past)
                _ = r.take(xi, what)
        var n_p = r.take(xi, what)
        for _ in range(n_p):  # small-loop(the parameters' shapes, read past)
            _ = _shape_words(xi, r, what)
        if version == 3:
            for _ in range(n_p):  # small-loop(the parameters' kinds, read past)
                _ = r.take(xi, what)
        var nn = r.take(xi, what)
        var asks = False
        for _ in range(nn):  # driver-loop: over the program's nodes (their words, once per planned solve)
            var code = r.take(xi, what)
            # (lane w1418: and the pull of a program, 127, autograd/program_pull.mojo: the derived program of one that
            # calls the library is replayed by the asking evaluator as its source is, so a solver, a check of a gradient
            # and the replay's own pulls take a gradient's program as they take any program that calls the library)
            asks = asks or code == _OPS_FUNCTION or code == _OPS_FUNCTION_OUTPUT or code == 127
            var na = r.take(xi, what)
            _need(na >= 0, what, -1, "a damaged argument count")
            r.at += na
            var ni = r.take(xi, what)
            _need(ni >= 0, what, -1, "a damaged integer count")
            r.at += ni
            _ = r.take(xi, what)  # its float count
        var n_out = r.take(xi, what)
        if n_out == 1:
            _ = r.take(xi, what)  # the output's reference
            var shape = _shape_words(xi, r, what)
            found.outputs = _count_of(shape)
            if len(shape) == 3:
                found.rows = Int(shape[1])
                found.cols = Int(shape[2])
            elif len(shape) < 3:
                found.rows = 1
                found.cols = found.outputs
        found.asks = asks
        found.inputs = sizes^


def _refuse_function_node(xi: List[Int64], words_at: Int, code: Int, what: String, node: Int) raises:
    """Refuse node `node` when it is a Session.function node (or one more output of one), naming the function; returns
    for every other code. `words_at`: where in the record the node's integer words begin (-1: not known). DECIDED BY
    READING usermodel/eval.mojo (lane w883): the point evaluator runs a plan's instructions inside the solver's own
    launch, one problem a device thread, with no launch, no allocation and no call out of the kernel, and takes each
    instruction's value, tangent and adjoint from a fixed sequence of seam operations. A public function is a whole
    call of the library (its admission, its buffers, its own launches) and has no such per-point form, so a program
    that holds one cannot be lowered; it is refused here, before any work, on the refusing path only. Lane w1245: the
    callers that take such a program never come here: they ask `um_record_asked` first and hand the solver's body the
    asking evaluator (usermodel/asked.mojo); the words below name them."""
    if code != _OPS_FUNCTION and code != _OPS_FUNCTION_OUTPUT:
        return
    var name = String("")
    if code == _OPS_FUNCTION and words_at >= 0 and words_at + 3 < len(xi):
        # the node's words: [format, key low, key high, n, the n bytes of the function's path, ...]
        var n = Int(xi[words_at + 3])
        if n > 0 and n <= 256 and words_at + 4 + n <= len(xi):
            var bytes = List[UInt8](capacity=n)
            for i in range(n):  # small-loop(the function path's bytes)
                var b = Int(xi[words_at + 4 + i])
                if b >= 32 and b <= 126:
                    bytes.append(UInt8(b))
            if len(bytes) == n:
                name = String(from_utf8=Span(bytes))
    var called = String("a function of the library")
    if name.byte_length() > 0:
        called = "the function '" + name + "'"
    raise Error("ValueError: " + what + ": node " + String(node) + " calls " + called + " (Session.function). A "
                + "program that an optimizer, a root finder or an integrator evaluates is differentiated instruction "
                + "by instruction at every point it tries, and a function call has no such form here. "
                + "mojolearn.optimize.minimize takes such a program, by every method, as its objective and as a "
                + "constraint (the program is run by the library at every point the method asks); so do minimize_scalar, "
                + "root_scalar, newton and the other finders over one number, integrate.solve_ivp, odeint, ode and the solver "
                + "classes, sde.sdeint, dde.solve_dde, dae.solve_dae and dae.consistent_initial_conditions; "
                + "least_squares, curve_fit, leastsq, root, fsolve, fixed_point and the solvers named after root's "
                + "methods take one as their function; so do optimize.elementwise, integrate's quadratures and solve_bvp, "
                + "interpolate.approximate_taylor_polynomial, differentiate and odr. A gradient through such a solve is "
                + "answered for every one of them that has a gradient, but differentiate's of a Hessian (a third derivative). "
                + "optimize.differential_evolution, shgo (each with a constraint that may call the "
                + "library too), basinhopping, dual_annealing, brute, direct, line_search, approx_fprime and check_grad take "
                + "one as their function. The call that reads the program here takes no such program: write that part of the "
                + "model from " + _language() + ", or apply the function to the call's result")


def um_file_name(path: String) -> String:
    """What a refusal calls the program saved at `path`."""
    return "the program '" + path + "'"


def um_widen_plan(plan: List[Float32], wide: ProgramLiterals) -> List[UInt64]:
    """The plan of a binary64 evaluation (usermodel/words.mojo; lane w763): the same words at the same places, each 64
    bits. `wide` (`um_lower_record_wide`) holds the numbers float32 rounded: the program's own, and the 1 / K of a mean;
    every other number is its float32 word, widened exactly (a session's tensors are float32). Once per call, one pass
    over the plan."""
    var at = um_plan_header(plan, UH_INST)
    var consts = um_plan_header(plan, UH_CONST)
    var words = List[UInt64](capacity=len(plan))
    for e in range(consts):  # lowering: the header, the inputs' table and the instructions
        if e >= at and (e - at) % UI_WORDS == UI_F:
            words.append(dfrom_f32(plan[e]))
        else:
            words.append(int_word64(word_int(plan[e])))
    for e in range(consts, len(plan)):  # admission: the constants, once per call
        words.append(dfrom_f32(plan[e]))
    for k in range(len(wide.at)):  # admission: the numbers float32 rounded
        words[wide.at[k]] = dw(wide.value[k])
    return words^


def um_bind_first_input(plan: List[Float32], values: List[Float32], what: String, behind: Int = 0) raises -> List[Float32]:
    """The plan with its FIRST input bound to `values` (lane w730: scipy.optimize.curve_fit's f(xdata, *params), whose
    data is the first input and whose unknowns are the others): `_bind_inputs` of it. Once per call. `behind` (lane
    w996): the data's last `behind` words lie on a device and are not among `values`: the plan this answers ends
    before them (`_bind_inputs`), and no word stands in for them on the host."""
    var n_in = um_plan_header(plan, UH_NIN)
    if n_in < 2:
        raise Error("ValueError: " + what + ": the program has one input; it needs the data as its first input and the "
                    + "parameters as the others")
    var size = um_plan_header(plan, uh_in_size(0))
    if len(values) + behind != size:
        raise Error("ValueError: " + what + ": the program's first input holds " + String(size) + " values, the data "
                    + String(len(values) + behind))
    return _bind_inputs(plan, 0, 1, size, values)


def um_bind_last_inputs(plan: List[Float32], values: List[Float32], what: String, behind: Int = 0) raises -> List[Float32]:
    """The plan with its LAST inputs bound to `values` (lane w829: the args of scipy.optimize's f(x, *args), whose
    variables come first), as many of them as hold that many values. Once per call. `behind` (lane w996): so many of those
    values lie on a device, wherever among them, and are not in `values`."""
    var first = um_plan_header(plan, UH_NIN)
    var size = 0
    var held = len(values) + behind
    while size < held and first > 1:  # small-loop(the program's inputs, the last first)
        first -= 1
        size += um_plan_header(plan, uh_in_size(first))
    if size != held:
        raise Error("TypeError: " + what + ": args holds " + String(held) + " numbers; they fill the program's "
                    + "last inputs, whole, and leave the first one to the variables")
    return _bind_inputs(plan, first, um_plan_header(plan, UH_NIN) - first, size, values)


def _bind_inputs(plan: List[Float32], first: Int, inputs: Int, size: Int, values: List[Float32]) -> List[Float32]:
    """The plan whose inputs first .. first + inputs - 1, `size` words in all, are constants: an evaluation loads and
    differentiates the others only. The inputs are the first values the lowering allocated, in their order
    (`um_lower_record`), so these are the scratch words low .. low + size - 1: a reference inside them becomes a constant
    reference and every later scratch reference moves down by `size`. One copy of the plan and of the values.
    `values` may hold fewer than `size` words (lane w996): the constants it does not hold lie on a device; the header
    counts all `size` (UH_NCONST), the list holds the host's alone, one behind another, and whoever uploads the plan
    knows the device's places among them and copies its words there (optimize/lsq_device.mojo `lsq_device_open`,
    optimize/device.mojo `_up_bound`, optimize/trust_rules_run.mojo). No reader of a plan on the host reads a bound constant: the header, the
    inputs' table and the instructions stand before them."""
    var n_in = um_plan_header(plan, UH_NIN)
    var low = um_plan_header(plan, uh_in_slot(first))
    var n_const = um_plan_header(plan, UH_NCONST)
    var n_inst = um_plan_header(plan, UH_NINST)
    var at = um_plan_header(plan, UH_INST)
    var bound = plan.copy()
    for s in range(n_inst):  # the program's instructions (lowering, once per call)
        var w = at + s * UI_WORDS
        bound[w + UI_DST] = int_word(word_int(plan[w + UI_DST]) - size)  # an instruction never writes an input
        bound[w + UI_A] = int_word(_bound_ref(word_int(plan[w + UI_A]), low, size, n_const))
        if um_is_binary(word_int(plan[w + UI_OP])) or word_int(plan[w + UI_OP]) == UO_MATMUL:
            bound[w + UI_B] = int_word(_bound_ref(word_int(plan[w + UI_B]), low, size, n_const))
    bound[UH_SLOTS] = int_word(max(um_plan_header(plan, UH_SLOTS) - size, 1))
    bound[UH_D] = int_word(um_plan_header(plan, UH_D) - size)
    bound[UH_NIN] = int_word(n_in - inputs)
    for k in range(first, n_in - inputs):  # the inputs after them (the table's last pairs are then unread: UH_INST does not move)
        bound[uh_in_size(k)] = plan[uh_in_size(k + inputs)]
        bound[uh_in_slot(k)] = int_word(um_plan_header(plan, uh_in_slot(k + inputs)) - size)
    bound[UH_OUT] = int_word(_bound_ref(um_plan_header(plan, UH_OUT), low, size, n_const))
    bound[UH_NCONST] = int_word(n_const + size)
    for e in range(len(values)):  # admission: the data's words that are the host's, once per call
        bound.append(values[e])
    return bound^


def _bound_ref(r: Int, low: Int, size: Int, n_const: Int) -> Int:
    """Reference r of a plan after its scratch words low .. low + size - 1 became the constants n_const .. n_const + size
    - 1 (a value's reference is always its first word: usermodel/words.mojo)."""
    if r < low:
        return r
    if r < low + size:
        return -(n_const + r - low + 1)
    return r - size


def um_plan_header[W: DType, //](plan: List[Scalar[W]], w: Int) -> Int:
    """Header word `w` of a plan held on the host."""
    return word_int(plan[w])
