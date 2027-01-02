# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FLOAT64 WIDTH FOR A RULE'S ELEMENTWISE OPERATIONS, AS ONE SESSION OPERATION (lane w1026, 2026-12-29;
~/mojolearn-evidence/w915a/needs.txt item 4; docs/plans/OPEN_WORK_0.9.2.md E0). A derivative rule is a program of session
operations, and the session's width is float32: the library's own functions inside a rule compute in float64 and are
rounded once, but every operation BETWEEN them rounded again, so a derivative that is a difference of float64 function
values (the second differences of digammas in a variance's slope) lost what float32 cannot hold
(metricsfn/rules_quantiles.mojo PRECISION). This operation is those operations in float64.

A WIDE VALUE is an array of float64 numbers in the session's float32 words, two a number (autograd/wide_ops.mojo): a tensor
of the array's own shape but for its last axis, which is twice as long; an array of no axis and a constant are one number,
the tensor (2,). (Not an axis of 2 behind the array's own: an array of eight axes, as many as a tensor has, would have had
no wide value.) It is a value of a rule's program and of nothing else: no session operation but this one reads it (they
would flush or round its halves), and it carries no gradient.

  314 ints [kind, ...]
    WIDE_WIDEN (x)        a float32 tensor as wide values, exact
    WIDE_NARROW (w)       the float32 tensor nearest to wide values: THE ONE ROUNDING of a chain
    WIDE_CONST ()         ints [kind, low, high]: one number, its float64 word in two int32
    WIDE_BINARY (a, b)    ints [kind, which(, comparison)]: add, sub, mul, div, pow, compare (1.0 or 0.0)
    WIDE_UNARY (a)        ints [kind, which]: exp, log, sqrt, abs, sign, floor, and (lane w1478) sin, cos, tanh
    WIDE_WHERE (c, a, b)  a where c is not 0, else b (a second int, 1 or 2, says to the deriver alone that it is the lesser or
                          the greater of a and b)
    WIDE_FIELD (y)        the tensor a function node answered, as wide values: the function's own float64 words where
                          its answer is float64 (no rounding, no copy on the function's own column), else its float32
                          words widened. The session's part (autograd/ops_api.mojo `_wide_field`): it holds the answers
  THE OPERANDS BROADCAST, as the session's own operations' do: each is held once, at its own extents, and a kernel reads the
  number that stands at each place of the answer. Nothing is repeated to the answer's extents before it is combined, so a
  shape given once for n quantiles is widened once, and what a rule computes of the shapes alone is of their size.
  A function inside a wide chain is given a wide value as the float64 array it is ({"@input": i, "@wide": true},
  autograd/function_args.mojo) and broadcasts its arrays itself, so a chain of functions and operations stays in float64
  from the rule's inputs to its one rounding.

A FLOAT64 TENSOR OF A SESSION IS A WIDE VALUE WITH A MARK (lane w1456, 2027-01-03; ~/mojolearn-evidence/w1453/design.md,
~/mojolearn-evidence/w1456/design.md). The sentence above, "a value of a rule's program and of nothing else", was this
module's first form. Since lane w1456 the session MARKS every wide value (autograd/ops_api.mojo `OpsSession.wide_gens`, and since lane w1463 its handle carries `_WIDE_TAG`:
what this operation answers, a float64 array given with dtype='float64', a float64 call's float64 answer), refuses one
in words wherever an operation would read its halves as float32 numbers, reads it back as the float64 array it is, and
carries its GRADIENT: the tape adds two contributions to a marked node as float64 numbers (autograd/tape.mojo
`mark_wide`), and the two casts of Session.to(x, dtype) are custom operations whose programs are the WIDEN and
the NARROW below. The operation itself still records nothing: a gradient passes a wide value through a custom
operation's backward program (a function's derivative rule, a cast), never through a node of this operation.
  WIDE_VIEW, WIDE_TAKE, WIDE_JOIN, WIDE_SUM   lane w1456: the same numbers in another shape; a run, a permutation or a
                        repetition of them; two arrays one after the other; the sum along an axis (`_wide_layout`)

NO SECOND DERIVATIVE. A backward recorded with create_graph=True refuses every function node's rule in words
(autograd/ops_api.mojo `cbw_first_order`: a custom operation's backward program is first order only), a rule in the float32
width as one in this. The refusal below is the same rule said of the operation itself.

CARE: one launch an operation, as the float32 program's operations (a widening and a narrowing more at a chain's ends);
twice the words a value; one descriptor (some thirty words, one upload) more where operands of different extents, none of
them one number, meet, as the session's own broadcasting operations have. On an Apple GPU, which has no float64, the
arithmetic is integer words: the same correctly rounded results. So it is a rule's choice (autograd/function_rules_expr.mojo
`RuleGraph.wide`), taken where the derivative needs it and by no other rule. The loops here are over a node's operands and
axes. State: none. Unsafe memory operations: none."""
from sequence.exec_trait import Exec
from sequence.ops import Args
from autograd.wide_ops import (
    OP_WIDE_WIDEN, OP_WIDE_NARROW, OP_WIDE_CONST, OP_WIDE_ADD, OP_WIDE_SUB, OP_WIDE_MUL, OP_WIDE_DIV, OP_WIDE_POW,
    OP_WIDE_COMPARE, OP_WIDE_EXP, OP_WIDE_LOG, OP_WIDE_SQRT, OP_WIDE_ABS, OP_WIDE_SIGN, OP_WIDE_FLOOR, OP_WIDE_WHERE,
    OP_WIDE_TAKE, OP_WIDE_JOIN, OP_WIDE_SUM, OP_WIDE_MATMUL,
)
from autograd.wide_ops import OP_WIDE_COS, OP_WIDE_SIN, OP_WIDE_TANH  # lane w1478
from autograd.ops import AG_FOLD_LEAF  # (lane w1457: the fold's leaf length and fan-in)
from autograd.rankn import RN_MAX_RANK, ShapeN, rn_broadcast, rn_collapse
from autograd.rankn_fold import _aligned_stride
from autograd.tape import Tape, Tensor

# (the operation's code, its kinds and the binary and unary operations: lane w1110 moved them, unchanged, to
# autograd/rule_op_words.mojo, so that the expression differentiator does not compile the tape; the same names from here)
from autograd.rule_op_words import (
    OPS_WIDE, WIDE_WIDEN, WIDE_NARROW, WIDE_CONST, WIDE_BINARY, WIDE_UNARY, WIDE_WHERE, WIDE_FIELD, WIDE_ADD, WIDE_SUB,
    WIDE_MUL, WIDE_DIV, WIDE_POW, WIDE_COMPARE, WIDE_EXP, WIDE_LOG, WIDE_SQRT, WIDE_ABS, WIDE_SIGN, WIDE_FLOOR,
    WIDE_VIEW, WIDE_TAKE, WIDE_JOIN, WIDE_SUM, WIDE_MATMUL,
)
from autograd.rule_op_words import WIDE_COS, WIDE_SIN, WIDE_TANH  # lane w1478


def wide_shape(shape: ShapeN) -> ShapeN:
    """The shape of the tensor that holds an array of `shape` as wide values."""
    return shape.with_last(2 * shape.cols())


def wide_numbers(shape: ShapeN) raises -> ShapeN:
    """The shape of the array whose wide values a tensor of `shape` holds (`wide_shape`'s inverse; an array of no axis
    and one of one number are the same tensor, (2,), and are answered as (1,)). For the session's read-back and its
    rules' shapes (lane w1456)."""
    if shape.ndim < 1 or shape.d[shape.ndim - 1] % 2 != 0:
        raise Error("ValueError: ops: a wide operand holds two words a number along its last axis")
    return shape.with_last(shape.d[shape.ndim - 1] // 2)


def _wide_layout[E: Exec](mut tape: Tape, mut ex: E, x: List[Tensor], ints: List[Int]) raises -> Tensor:
    """Lane w1456 (~/mojolearn-evidence/w1456/design.md section 4): THE KINDS THAT MOVE WIDE VALUES AND ADD THEM ALONG AN
    AXIS, which a derivative rule whose whole program is float64 is written with (autograd/function_rule_kit.mojo
    `RuleProgram.wide`). Every extent, stride and offset counts NUMBERS of the array, never words.
      WIDE_VIEW (a)     ints [kind, d0, ..]: the same numbers, row-major, as an array of shape (d0, ..) (none: one
                        number): the tape's own view, no launch, no copy
      WIDE_TAKE (a)     ints [kind, r, e0 .. e(r-1), s0 .. s(r-1), offset]: an array of shape (e0, ..) whose number at
                        coordinates c is a's number offset + sum c_k s_k: a run of an axis (the offset), the axes in
                        another order (the strides), an axis read backwards (a negative stride), a value repeated
                        along an axis (stride 0). Every place read is checked to lie in a, here, once
      WIDE_JOIN (a, b)  ints [kind, run_a, run_b, d0, ..]: a then b along one axis, the answer of shape (d0, ..); run_a
                        and run_b are how many numbers of each stand in one block of the answer (the extent along the
                        joined axis times the numbers behind it)
      WIDE_SUM (a)      ints [kind, terms, apart, d0, ..]: the sum along one axis of `terms` numbers that stand `apart`
                        numbers from each other, the answer of shape (d0, ..) (the summed axis kept with length 1 or
                        dropped: the caller's shape). The terms are added in the float32 sums' fixed order (lane
                        w1457: runs of 64 ascending from +0.0, then runs of 64 partials), on every column
      WIDE_MATMUL (a, b)  ints [kind, M, K, N, d0, ..]: the matrix product of a (.., M, K) and b (.., K, N), its K products
                        a number added in WIDE_SUM's order (lane w1463)
    One launch each but the view (a sum of more than 64 terms: one a level). They carry no gradient, as every wide
    operation."""
    if tape.is_recording():
        for k in range(len(x)):  # small-loop(a node's operands: at most two)
            if tape.requires_grad(x[k]):
                raise Error("ValueError: ops: the wide operation has no derivative")
    var kind = ints[0]
    var wanted = 2 if kind == WIDE_JOIN or kind == WIDE_MATMUL else 1
    if len(x) != wanted:
        raise Error("ValueError: ops: the wide operation's operands are not those of its kind")
    var held = wide_numbers(tape.shape_of(x[0])).count()
    var first = 1 if kind == WIDE_VIEW else (2 if kind == WIDE_TAKE else 3)  # (where the answer's extents begin)
    if kind == WIDE_MATMUL:
        first = 4
    var rank = len(ints) - first
    if kind == WIDE_TAKE:
        if len(ints) < 2 or ints[1] < 0 or len(ints) != 3 + 2 * ints[1]:
            raise Error("ValueError: ops: a wide take holds its rank, its extents, a stride an axis and its offset")
        rank = ints[1]
    if rank < 0 or rank > RN_MAX_RANK:
        raise Error("ValueError: ops: a wide operation's answer has at most eight axes")
    var dims = List[Int](capacity=rank)
    for k in range(rank):  # small-loop(the tensor's axes: at most 8)
        if ints[first + k] < 1:
            raise Error("ValueError: ops: a wide operation's extents are positive")
        dims.append(ints[first + k])
    var shape = ShapeN.of(dims)
    var n = shape.count()
    if kind == WIDE_VIEW:
        if n != held:
            raise Error("ValueError: ops: a wide view keeps the count of its numbers")
        return tape.view_nd(ex, x[0], wide_shape(shape))
    var a = Args()
    var source = tape.value_of(ex, x[0])
    a.p0 = source
    if kind == WIDE_TAKE:
        var offset = ints[2 + 2 * rank]
        var least = offset
        var most = offset
        var words: List[Int] = [rank]
        for k in range(rank):  # small-loop(as above)
            words.append(dims[k])
        for k in range(rank):  # small-loop(as above)
            var stride = ints[2 + rank + k]
            words.append(stride)
            if stride > 0:
                most += (dims[k] - 1) * stride
            else:
                least += (dims[k] - 1) * stride
        words.append(offset)
        if least < 0 or most >= held:
            raise Error("ValueError: ops: a wide take reads a place its operand does not hold")
        var described = tape.descriptor(ex, words)
        a.p11 = described
        var dst = tape.reserve(ex, 2 * n)
        a.p5 = dst
        ex.launch[OP_WIDE_TAKE](a, n)
        return tape.variable_nd(ex, dst, wide_shape(shape), False)
    if kind == WIDE_JOIN:
        var run_a = ints[1]
        var run_b = ints[2]
        var other = wide_numbers(tape.shape_of(x[1])).count()
        if (run_a < 1 or run_b < 1 or held % run_a != 0 or other % run_b != 0 or held // run_a != other // run_b
                or n != held + other):
            raise Error("ValueError: ops: the parts of a wide join do not fill its answer")
        var second = tape.value_of(ex, x[1])
        if Int(second) == Int(source):
            a.i6 = 1
        else:
            a.p1 = second
        a.i3 = run_a
        a.i4 = run_b
        var dst = tape.reserve(ex, 2 * n)
        a.p5 = dst
        ex.launch[OP_WIDE_JOIN](a, n)
        return tape.variable_nd(ex, dst, wide_shape(shape), False)
    var terms = ints[1]
    var apart = ints[2]
    var live = terms
    if kind == WIDE_MATMUL:
        # lane w1463 (audit w1457a): THE MATRIX PRODUCT, ints [kind, M, K, N, d0, ..]: a (.., M, K) times b (.., K, N),
        # the stacks' extents the same, the answer of shape (d0, ..) with S M N numbers. Its first launch is the fold's
        # first level with the TERMS MADE WHERE THEY ARE ADDED (autograd/wide_ops.mojo OP_WIDE_MATMUL): a thread adds
        # one run of at most 64 products a[row, k] b[k, column], each rounded once, ascending from +0.0: the numbers and
        # the order the product had when the kit wrote it as two repeated arrays, their product and its sum along K
        # (so NO BIT OF A FLOAT64 PRODUCT CHANGES), without the three tables of S M K N numbers those were: what is
        # held is the answer, and for K above 64 the partials, a sixty-fourth of the products. Rows, columns and runs
        # are all threads of the one launch
        var rows = ints[1]
        var inner = ints[2]
        var columns = ints[3]
        var other = wide_numbers(tape.shape_of(x[1])).count()
        if (rows < 1 or inner < 1 or columns < 1 or held % (rows * inner) != 0
                or other != (held // (rows * inner)) * inner * columns or n != (held // inner) * columns):
            raise Error("ValueError: ops: the operands of a wide matrix product do not fill its answer")
        var groups = (inner + AG_FOLD_LEAF - 1) // AG_FOLD_LEAF
        var products = Args()
        products.p0 = source
        var second = tape.value_of(ex, x[1])
        if Int(second) == Int(source):
            products.i6 = 1
        else:
            products.p1 = second
        products.i1 = rows
        products.i3 = inner
        products.i4 = columns
        var summed = tape.reserve(ex, 2 * n * groups)
        products.p5 = summed
        ex.launch[OP_WIDE_MATMUL](products, n * groups)
        if groups == 1:
            return tape.variable_nd(ex, summed, wide_shape(shape), False)
        source = summed
        live = groups
        apart = columns
    elif terms < 1 or apart < 1 or n % apart != 0 or held != n * terms:
        raise Error("ValueError: ops: a wide sum's terms do not fill its operand")
    # lane w1457 (the brief's item 0): the float32 sums' fold (autograd/wide_ops.mojo OP_WIDE_SUM; autograd/fold.mojo
    # `blocked_fold_finish`): while more than AG_FOLD_LEAF numbers stand along the summed axis, one launch adds each run
    # of 64 of them into one partial (a thread a run, every run of every answer at once); the last launch adds what is
    # left into the answer. At most 64 terms: the one launch there was. A level's partials are tape storage of
    # answers x ceil(live / 64) numbers (a sixty-fourth of what it read).
    # driver-loop: over fold tree levels (ceil(log64(terms)) - 1 of them)
    while live > AG_FOLD_LEAF:
        var groups = (live + AG_FOLD_LEAF - 1) // AG_FOLD_LEAF
        var level = Args()
        level.p0 = source
        var partials = tape.reserve(ex, 2 * n * groups)
        level.p5 = partials
        level.i3 = live
        level.i4 = apart
        ex.launch[OP_WIDE_SUM](level, n * groups)
        source = partials
        live = groups
    a.p0 = source
    a.i3 = live
    a.i4 = apart
    var dst = tape.reserve(ex, 2 * n)
    a.p5 = dst
    ex.launch[OP_WIDE_SUM](a, n)
    return tape.variable_nd(ex, dst, wide_shape(shape), False)


def _numbers_of(tape: Tape, x: Tensor) raises -> ShapeN:
    """The shape of the array whose wide values the tensor x holds."""
    return wide_numbers(tape.shape_of(x))


def wide_op[E: Exec](mut tape: Tape, mut ex: E, x: List[Tensor], ints: List[Int]) raises -> Tensor:
    """The operation of the module note, but WIDE_FIELD (the session's)."""
    if len(ints) < 1 or ints[0] < WIDE_WIDEN or ints[0] > WIDE_WHERE:
        # lane w1456: the kinds that move and add along an axis, on the way that was the refusal's: a kind above tests
        # what it tested
        if len(ints) >= 1 and ints[0] >= WIDE_VIEW and ints[0] <= WIDE_MATMUL:
            return _wide_layout(tape, ex, x, ints)
        raise Error("ValueError: ops: the wide operation takes a kind and its words")
    if tape.is_recording():
        for k in range(len(x)):  # small-loop(a node's operands: at most three)
            if tape.requires_grad(x[k]):
                raise Error("ValueError: ops: the wide operation has no derivative")
    var kind = ints[0]
    var a = Args()
    if kind == WIDE_CONST:
        if len(x) != 0 or len(ints) != 3:
            raise Error("ValueError: ops: a wide constant takes its two words")
        var one = tape.reserve(ex, 2)
        a.p5 = one
        a.i3 = ints[1]
        a.i4 = ints[2]
        ex.launch[OP_WIDE_CONST](a, 1)
        return tape.variable_nd(ex, one, ShapeN.of([2]), False)
    if kind == WIDE_WIDEN:
        if len(x) != 1:
            raise Error("ValueError: ops: widening takes one tensor")
        var shape = tape.shape_of(x[0])
        var n = shape.count()
        var given = tape.value_of(ex, x[0])
        var dst = tape.reserve(ex, 2 * n)
        a.p0 = given
        a.p5 = dst
        ex.launch[OP_WIDE_WIDEN](a, n)
        return tape.variable_nd(ex, dst, wide_shape(shape), False)
    var wanted = 1 if kind == WIDE_NARROW or kind == WIDE_UNARY else (3 if kind == WIDE_WHERE else 2)
    if len(x) != wanted or (kind != WIDE_NARROW and kind != WIDE_WHERE and len(ints) < 2):
        raise Error("ValueError: ops: the wide operation's operands are not those of its kind")
    # the answer's extents: NumPy's broadcast of the operands' (refused in words where they do not)
    var shape = _numbers_of(tape, x[0])
    for k in range(1, len(x)):  # small-loop(as above)
        shape = rn_broadcast(shape, _numbers_of(tape, x[k]))
    var n = shape.count()
    # each operand is read number by number where it holds as many as the answer (its extents are then the answer's, but
    # for ones before them), its one number everywhere where it holds one, and else through its strides
    var strided = False
    for k in range(len(x)):  # small-loop(as above)
        var held = _numbers_of(tape, x[k]).count()
        var dense = 1 if held == n else 0
        if k == 0:
            a.i0 = dense
        elif k == 1:
            a.i1 = dense
        else:
            a.i2 = dense
        strided = strided or (held != n and held != 1)
    if strided:
        var over = shape
        var strides = List[Array[Int, RN_MAX_RANK]]()
        for k in range(len(x)):  # small-loop(as above)
            var own = _numbers_of(tape, x[k])
            var steps = own.strides()
            var line = Array[Int, RN_MAX_RANK](fill=0)
            for j in range(shape.ndim):  # small-loop(the tensor's axes: at most 8)
                line[j] = _aligned_stride(own, steps, shape, j)
            strides.append(line^)
        rn_collapse(over, strides)
        var words: List[Int] = [over.ndim]
        for j in range(over.ndim):  # small-loop(the axes that are left)
            words.append(over.d[j])
        for k in range(len(x)):  # small-loop(as above)
            for j in range(over.ndim):  # small-loop(as above)
                words.append(strides[k][j])
        var described = tape.descriptor(ex, words)
        a.p11 = described
        a.i5 = 1
    # the operands' buffers, each bound once however many operands it is (d == d, V V: autograd/ops.mojo `_ld_right`)
    var first = tape.value_of(ex, x[0])
    a.p0 = first
    if len(x) > 1:
        var second = tape.value_of(ex, x[1])
        if Int(second) == Int(first):
            a.i6 = 1
        else:
            a.p1 = second
        if len(x) > 2:
            var third = tape.value_of(ex, x[2])
            if Int(third) == Int(first):
                a.i7 = 1
            elif Int(third) == Int(second):
                a.i7 = 2
            else:
                a.p2 = third
    if kind == WIDE_NARROW:
        var dst = tape.reserve(ex, n)
        a.p5 = dst
        ex.launch[OP_WIDE_NARROW](a, n)
        return tape.variable_nd(ex, dst, shape, False)
    var dst = tape.reserve(ex, 2 * n)
    a.p5 = dst
    if kind == WIDE_WHERE:
        ex.launch[OP_WIDE_WHERE](a, n)
    elif kind == WIDE_UNARY:
        var which = ints[1]
        if which == WIDE_EXP:
            ex.launch[OP_WIDE_EXP](a, n)
        elif which == WIDE_LOG:
            ex.launch[OP_WIDE_LOG](a, n)
        elif which == WIDE_SQRT:
            ex.launch[OP_WIDE_SQRT](a, n)
        elif which == WIDE_ABS:
            ex.launch[OP_WIDE_ABS](a, n)
        elif which == WIDE_SIGN:
            ex.launch[OP_WIDE_SIGN](a, n)
        elif which == WIDE_FLOOR:
            ex.launch[OP_WIDE_FLOOR](a, n)
        elif which == WIDE_SIN:  # lane w1478: the three of the second range (autograd/wide_ops.mojo OP_WIDE_MORE_FIRST)
            ex.launch[OP_WIDE_SIN](a, n)
        elif which == WIDE_COS:
            ex.launch[OP_WIDE_COS](a, n)
        elif which == WIDE_TANH:
            ex.launch[OP_WIDE_TANH](a, n)
        else:
            raise Error("ValueError: ops: the wide operation has no function " + String(which) + " of one value")
    else:
        var which = ints[1]
        if which == WIDE_ADD:
            ex.launch[OP_WIDE_ADD](a, n)
        elif which == WIDE_SUB:
            ex.launch[OP_WIDE_SUB](a, n)
        elif which == WIDE_MUL:
            ex.launch[OP_WIDE_MUL](a, n)
        elif which == WIDE_DIV:
            ex.launch[OP_WIDE_DIV](a, n)
        elif which == WIDE_POW:
            ex.launch[OP_WIDE_POW](a, n)
        elif which == WIDE_COMPARE:
            if len(ints) != 3 or ints[2] < 0 or ints[2] > 5:
                raise Error("ValueError: ops: a wide comparison takes its kind")
            a.i3 = ints[2]
            ex.launch[OP_WIDE_COMPARE](a, n)
        else:
            raise Error("ValueError: ops: the wide operation has no function " + String(which) + " of two values")
    return tape.variable_nd(ex, dst, wide_shape(shape), False)
