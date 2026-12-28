# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BACKWARD OF A TABLE OF DISTANCES AS ONE SESSION OPERATION (lane w1026, 2026-12-29; ~/mojolearn-evidence/w918a/needs.txt
item 2; docs/plans/OPEN_WORK_0.9.2.md E0). A table of cityblock, chebyshev, minkowski, canberra, braycurtis, jensenshannon or
chi2 distances (and the kernels made of them: laplacian, chi2, additive_chi2) has a slope that is a function of each
coordinate of each pair. Written as a program of the session's elementwise operations, its backward held arrays of
m n d numbers, three for cityblock and up to fifteen, where the forward holds m n. This operation folds the pairs inside
its kernels (autograd/pair_adjoint_ops.mojo), so a backward holds the table's m n and the rows' m d and n d, and nothing
more.

  313 (own, other[, G][, P][, w])   ints [what, metric, turned, has G, has P, has w, below one]; floats [exponent]
    what PAIR_ADJOINT_ROWS     the gradient of the rows `own` (r, d) under the table's gradient G: cell (i, f) is the sum
                               over the rows j of `other` (k, d) of G's word of the pair times the metric's slope
    what PAIR_ADJOINT_WEIGHTS  the terms of the weights' gradient in the same layout (r, d): their sum over the rows is
                               the gradient of w
    what PAIR_ADJOINT_PAIRS    one number a pair, (r, k): chebyshev (r, k, 2), the greatest |T| and G over the ties;
                               braycurtis the sum of w |x + y|; jensenshannon the mean of the logarithms under the own row
                               (`turned`: the row of `other`)
    turned                     G and P are laid out (k, r): `own` is the table's second point (the gradient of y)
  It carries no gradient of its own: the backward programs of autograd/function_rules_metrics.mojo hold it, and it runs
  unrecorded there.

THE SLOPES. T = x - y of one coordinate; sign(T) is 1, -1 or 0; D the pair's distance; s the slope in x. Each distance is
symmetric in its two points, so its slope in y is s with the points exchanged (module note of the kernels).
  cityblock      D = sum w |T|: s = sign(T) (the weight once a row, after the sum: the rule's); in w: |T|
  chebyshev      D = max |T| over the coordinates whose weight is above 0: s = sign(T) / c at each of the c coordinates
                 that reach the maximum, 0 at the others (a tie shares, as torch.amax and jax.numpy.max)
  minkowski      D^p = sum w |T|^p: p D^(p-1) dD = p |T|^(p-1) sign(T) dT, s = sign(T) (|T| / D)^(p-1); in w:
                 dD = |T|^p / (p D^(p-1)) = D (|T| / D)^p / p, the kernel's term G D (|T| / D) (|T| / D)^(p-1), over p after the sum
  canberra       D = sum w |T| / B, B = |x| + |y|: d(|T| / B) = sign(T) / B - |T| sign(x) / B^2 = (sign(T) - c sign(x)) / B,
                 c = |T| / B; in w: c
  braycurtis     D = N / S, N = sum w |T|, S = sum w |x + y|: dD = (sign(T) - D sign(x + y)) / S; in w: (|T| - D |x + y|) / S
  jensenshannon  p = x / sum x, m = (p + q) / 2, D^2 L = (sum p log(p / m) + sum q log(q / m)) / 2: d(D^2 L) / dp_f =
                 log(p_f / m_f) / 2 (the terms through m cancel: -(p + q) / (2 m) / 2 = -1/2 against p's own +1/2), and
                 through p = x / sum x: (r_f - sum p r) / sum x, r = log(p / m); so s = (r - mean) / (4 D L sum x)
  chi2           sum T^2 / (x + y): s = 2 T / (x + y) - T^2 / (x + y)^2 = r (2 - r), r = T / (x + y); 1 where x + y = 0,
                 the side its domain (no negative value) leaves

WHAT A CALLER (the rule) GIVES AS G AND P, so that every division a pair needs once is made once a pair and not once a
term: chebyshev P the pair kernel's two words; minkowski P the distance with 1 for 0, and in w G times D; braycurtis G over
the pair's S and P the distance; jensenshannon the rows over their sums, G / (4 D L) and P the pair's mean, the sum then
over the row's sum.

CARE: per node one launch (a pair kernel: m n threads of d terms; a row kernel: r d threads of k terms), on the
session's executor, no host read, no copy of an operand, one reservation of the answer's size. The loops here are over a
node's operands. State: none. Unsafe memory operations: none."""
from sequence.exec_trait import Exec
from sequence.ops import Args
from autograd.pair_adjoint_ops import (
    OP_PAJ_CITYBLOCK, OP_PAJ_CHEBYSHEV, OP_PAJ_MINKOWSKI, OP_PAJ_CANBERRA, OP_PAJ_BRAYCURTIS, OP_PAJ_JENSENSHANNON,
    OP_PAJ_CHI2, OP_PAJ_W_CITYBLOCK, OP_PAJ_W_MINKOWSKI, OP_PAJ_W_CANBERRA, OP_PAJ_W_BRAYCURTIS, OP_PAJ_PAIR_GREATEST,
    OP_PAJ_PAIR_WIDTH, OP_PAJ_PAIR_MEAN,
)
from autograd.rankn import ShapeN
from autograd.tape import Tape, Tensor

comptime OPS_PAIR_ADJOINT = 313
#: what a node computes (ints[0])
comptime PAIR_ADJOINT_ROWS = 0
comptime PAIR_ADJOINT_WEIGHTS = 1
comptime PAIR_ADJOINT_PAIRS = 2
#: the metric (ints[1])
comptime PAIR_CITYBLOCK = 0
comptime PAIR_CHEBYSHEV = 1
comptime PAIR_MINKOWSKI = 2
comptime PAIR_CANBERRA = 3
comptime PAIR_BRAYCURTIS = 4
comptime PAIR_JENSENSHANNON = 5
comptime PAIR_CHI2 = 6
#: how many integer words a node holds
comptime PAIR_ADJOINT_WORDS = 7


def pair_adjoint_words(what: Int, metric: Int, turned: Bool, has_g: Bool, has_p: Bool, has_w: Bool, below: Bool) -> List[Int]:
    """The integer words of one node (module note)."""
    var words: List[Int] = [
        what, metric, 1 if turned else 0, 1 if has_g else 0, 1 if has_p else 0, 1 if has_w else 0, 1 if below else 0,
    ]
    return words^


def _launch_rows[E: Exec](mut ex: E, metric: Int, a: Args, count: Int) raises:
    if metric == PAIR_CITYBLOCK:
        ex.launch[OP_PAJ_CITYBLOCK](a, count)
    elif metric == PAIR_CHEBYSHEV:
        ex.launch[OP_PAJ_CHEBYSHEV](a, count)
    elif metric == PAIR_MINKOWSKI:
        ex.launch[OP_PAJ_MINKOWSKI](a, count)
    elif metric == PAIR_CANBERRA:
        ex.launch[OP_PAJ_CANBERRA](a, count)
    elif metric == PAIR_BRAYCURTIS:
        ex.launch[OP_PAJ_BRAYCURTIS](a, count)
    elif metric == PAIR_JENSENSHANNON:
        ex.launch[OP_PAJ_JENSENSHANNON](a, count)
    elif metric == PAIR_CHI2:
        ex.launch[OP_PAJ_CHI2](a, count)
    else:
        raise Error("ValueError: ops: the pair adjoint has no metric " + String(metric))


def _launch_weights[E: Exec](mut ex: E, metric: Int, a: Args, count: Int) raises:
    if metric == PAIR_CITYBLOCK:
        ex.launch[OP_PAJ_W_CITYBLOCK](a, count)
    elif metric == PAIR_MINKOWSKI:
        ex.launch[OP_PAJ_W_MINKOWSKI](a, count)
    elif metric == PAIR_CANBERRA:
        ex.launch[OP_PAJ_W_CANBERRA](a, count)
    elif metric == PAIR_BRAYCURTIS:
        ex.launch[OP_PAJ_W_BRAYCURTIS](a, count)
    else:
        raise Error("ValueError: ops: the pair adjoint has no gradient of the weights of metric " + String(metric))


def _launch_pairs[E: Exec](mut ex: E, metric: Int, a: Args, count: Int) raises:
    if metric == PAIR_CHEBYSHEV:
        ex.launch[OP_PAJ_PAIR_GREATEST](a, count)
    elif metric == PAIR_BRAYCURTIS:
        ex.launch[OP_PAJ_PAIR_WIDTH](a, count)
    elif metric == PAIR_JENSENSHANNON:
        ex.launch[OP_PAJ_PAIR_MEAN](a, count)
    else:
        raise Error("ValueError: ops: the pair adjoint has no number a pair of metric " + String(metric))


def pair_adjoint[E: Exec](mut tape: Tape, mut ex: E, x: List[Tensor], ints: List[Int], fs: List[Float32]) raises -> Tensor:
    """The operation of the module note."""
    if len(ints) != PAIR_ADJOINT_WORDS or len(fs) != 1 or len(x) < 2:
        raise Error("ValueError: ops: the pair adjoint takes two tensors of rows, seven whole numbers and one number")
    var what = ints[0]
    var metric = ints[1]
    var turned = ints[2] != 0
    var extra = (1 if ints[3] != 0 else 0) + (1 if ints[4] != 0 else 0) + (1 if ints[5] != 0 else 0)
    if what < PAIR_ADJOINT_ROWS or what > PAIR_ADJOINT_PAIRS or len(x) != 2 + extra:
        raise Error("ValueError: ops: the pair adjoint's operands are not those its words name")
    if tape.is_recording():
        for k in range(len(x)):  # small-loop(a node's operands: at most five)
            if tape.requires_grad(x[k]):
                raise Error("ValueError: ops: the pair adjoint has no derivative")
    var own_shape = tape.shape_of(x[0])
    var other_shape = tape.shape_of(x[1])
    if own_shape.ndim != 2 or other_shape.ndim != 2 or own_shape.d[1] != other_shape.d[1]:
        raise Error("ValueError: ops: the pair adjoint takes two tensors of rows with the same number of coordinates")
    var rows = own_shape.d[0]
    var others = other_shape.d[0]
    var d = own_shape.d[1]
    var pairs = rows * others
    # the words of a pair: chebyshev's pair kernel answers two, which its row kernel reads as P
    var p_words = 2 * pairs if metric == PAIR_CHEBYSHEV else pairs
    var a = Args()
    var own = tape.value_of(ex, x[0])
    var other = tape.value_of(ex, x[1])
    a.p0 = own
    if Int(other) == Int(own):  # (a table with itself: one buffer, bound once)
        a.i6 = 1
    else:
        a.p1 = other
    var at = 2
    if ints[3] != 0:
        if tape.shape_of(x[at]).count() != pairs:
            raise Error("ValueError: ops: the pair adjoint's gradient has not the size of the table")
        var g = tape.value_of(ex, x[at])
        a.p2 = g
        at += 1
    if ints[4] != 0:
        if tape.shape_of(x[at]).count() != p_words:
            raise Error("ValueError: ops: the pair adjoint's second table has not the size of the table")
        var held = tape.value_of(ex, x[at])
        a.p3 = held
        at += 1
    if ints[5] != 0:
        if tape.shape_of(x[at]).count() != d:
            raise Error("ValueError: ops: the pair adjoint's weights are not one a coordinate")
        var w = tape.value_of(ex, x[at])
        a.p4 = w
    a.i0 = d
    a.i1 = others
    a.i4 = 1 if ints[5] != 0 else 0
    a.f0 = fs[0]
    if what == PAIR_ADJOINT_PAIRS:
        # (never turned: the answer is laid out as the table, x's rows first; `turned` names the own row of the mean)
        var made: List[Int] = [rows, others]
        if metric == PAIR_CHEBYSHEV:
            made.append(2)
            if ints[3] == 0:
                raise Error("ValueError: ops: the pair adjoint's greatest takes the table's gradient")
        var dst = tape.reserve(ex, p_words)
        a.p5 = dst
        a.i5 = 1 if turned else 0
        _launch_pairs(ex, metric, a, pairs)
        return tape.variable_nd(ex, dst, ShapeN.of(made), False)
    # pair (i, j) of the own row i and the other row j: word i k + j of a table laid out with the own rows first, word
    # j r + i of one laid out with the other's first
    a.i2 = 1 if turned else others
    a.i3 = rows if turned else 1
    a.i5 = 1 if ints[6] != 0 else 0
    var needs_p = (metric == PAIR_CHEBYSHEV or metric == PAIR_MINKOWSKI or metric == PAIR_BRAYCURTIS
                   or metric == PAIR_JENSENSHANNON)
    if (ints[4] != 0) != needs_p or (ints[3] != 0) == (metric == PAIR_CHEBYSHEV):
        raise Error("ValueError: ops: the pair adjoint's tables are not those of its metric")
    var dst = tape.reserve(ex, rows * d)
    a.p5 = dst
    if what == PAIR_ADJOINT_WEIGHTS:
        _launch_weights(ex, metric, a, rows * d)
    else:
        _launch_rows(ex, metric, a, rows * d)
    return tape.variable_nd(ex, dst, ShapeN.of([rows, d]), False)
