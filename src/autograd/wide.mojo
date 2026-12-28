# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FLOAT64 WIDTH FOR A RULE'S ELEMENTWISE OPERATIONS, AS ONE SESSION OPERATION (lane w1026, 2026-12-29;
~/mojolearn-evidence/w915a/needs.txt item 4; docs/plans/OPEN_WORK_0.9.2.md E0). A derivative rule is a program of session
operations, and the session's width is float32: the library's own functions inside a rule compute in float64 and are
rounded once, but every operation BETWEEN them rounded again, so a derivative that is a difference of float64 function
values (the second differences of digammas in a variance's slope) lost what float32 cannot hold
(autograd/function_rules_quantiles.mojo PRECISION). This operation is those operations in float64.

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
    WIDE_UNARY (a)        ints [kind, which]: exp, log, sqrt, abs, sign, floor
    WIDE_WHERE (c, a, b)  a where c is not 0, else b
    WIDE_FIELD (y)        the tensor a function node answered, as wide values: the function's own float64 words where
                          its answer is float64 (no rounding, no copy on the function's own column), else its float32
                          words widened. The session's part (autograd/ops_api.mojo `_wide_field`): it holds the answers
  THE OPERANDS BROADCAST, as the session's own operations' do: each is held once, at its own extents, and a kernel reads the
  number that stands at each place of the answer. Nothing is repeated to the answer's extents before it is combined, so a
  shape given once for n quantiles is widened once, and what a rule computes of the shapes alone is of their size.
  A function inside a wide chain is given a wide value as the float64 array it is ({"@input": i, "@wide": true},
  autograd/function_args.mojo) and broadcasts its arrays itself, so a chain of functions and operations stays in float64
  from the rule's inputs to its one rounding.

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
)
from autograd.rankn import RN_MAX_RANK, ShapeN, rn_broadcast, rn_collapse
from autograd.rankn_fold import _aligned_stride
from autograd.tape import Tape, Tensor

comptime OPS_WIDE = 314
comptime WIDE_WIDEN = 0
comptime WIDE_NARROW = 1
comptime WIDE_CONST = 2
comptime WIDE_BINARY = 3
comptime WIDE_UNARY = 4
comptime WIDE_WHERE = 5
comptime WIDE_FIELD = 6
#: WIDE_BINARY's operations (ints[1]); a comparison's kind is ints[2]
comptime WIDE_ADD = 0
comptime WIDE_SUB = 1
comptime WIDE_MUL = 2
comptime WIDE_DIV = 3
comptime WIDE_POW = 4
comptime WIDE_COMPARE = 5
#: WIDE_UNARY's operations (ints[1])
comptime WIDE_EXP = 0
comptime WIDE_LOG = 1
comptime WIDE_SQRT = 2
comptime WIDE_ABS = 3
comptime WIDE_SIGN = 4
comptime WIDE_FLOOR = 5


def wide_shape(shape: ShapeN) -> ShapeN:
    """The shape of the tensor that holds an array of `shape` as wide values."""
    return shape.with_last(2 * shape.cols())


def _numbers_of(tape: Tape, x: Tensor) raises -> ShapeN:
    """The shape of the array whose wide values the tensor x holds."""
    var shape = tape.shape_of(x)
    if shape.ndim < 1 or shape.d[shape.ndim - 1] % 2 != 0:
        raise Error("ValueError: ops: a wide operand holds two words a number along its last axis")
    return shape.with_last(shape.d[shape.ndim - 1] // 2)


def wide_op[E: Exec](mut tape: Tape, mut ex: E, x: List[Tensor], ints: List[Int]) raises -> Tensor:
    """The operation of the module note, but WIDE_FIELD (the session's)."""
    if len(ints) < 1 or ints[0] < WIDE_WIDEN or ints[0] > WIDE_WHERE:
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
