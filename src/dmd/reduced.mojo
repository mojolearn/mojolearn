# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""REDUCED MODELS FROM SNAPSHOTS (lane S20, 2027-01-01), real, on the kit of the call's column: a basis of a few columns, a model's
operators in it, the same operators fitted to data, and the rows at which a nonlinear term is sampled. What a model is made into, a saved
program, is sindy/reduced.mojo's.

  rd_basis      proper orthogonal decomposition (Sirovich 1987; Holmes, Lumley and Berkooz 1996): of the snapshots X (m, n), less their mean
                where asked, the r columns B with B' W B = 1 that hold the most of |X|_W^2 = sum_k x_k' W x_k. X = U S V' gives B = U for
                W = 1; for weights w it is taken of sqrt(w) o X and U divided by sqrt(w); for a matrix W of X = Q R (Q = 1 where there are
                fewer rows than snapshots): Q' W Q = P D P', so |X a|_W = |D^(1/2) P' R a|, whose left singular vectors Y give
                B = Q P D^(-1/2) Y: two matrices of the snapshots' count, and no factor of W. THE METHOD OF SNAPSHOTS instead takes
                X' W X = V S^2 V', n x n, and B = X V / S: one product and one small decomposition, but what lies at the squares' own
                rounding is lost: an eigenvalue below `dm_floor` of the largest, a singular value below the root of it
  rd_projected  Galerkin's projection of x' = c + A x + H (x kron x) + B u at x = mean + V z, tested by L: with E = [mean, V] (or V) the
                numbers L' c, L' B, L' A E and L' H (E kron E), whose columns of the mean are a part of the constant and of the linear term.
                H is a list of entries (row, i, j, value), so its projection is T' P with a row an entry: T = value o L[row],
                P = E[i] o E[j] by pairs of columns
  rd_inferred   operator inference (Peherstorfer and Willcox 2016): the operators O = [c A H B] that make least
                |D O' - R'|^2 + sum |weight O_block|^2, D = [1, Z', (Z^2)', U'], R the derivatives. One decomposition of D, with the
                weights' rows below it, serves every row of O. The states and the inputs are taken over their largest number first, so that
                no product of two states leaves float32, and each column of D over its length, so that products of small numbers count as
                much as the numbers: the problem is the same, its operators and weights scaled with it
  rd_points     the rows of the discrete empirical interpolation: the pivots of U's LU with partial pivoting are the greedy choice of
                Chaturantabut and Sorensen (2010): step k takes the row where column k, less its interpolation through the rows before, is
                largest. Or (Drmac and Gugercin 2016) the first pivots of the pivoted QR of U'

THE PRODUCTS z_i z_j OF A REDUCED STATE are taken once each, i >= j, in the order (0, 0), (1, 0), (1, 1), (2, 0), ..: r (r + 1) / 2 of them
(`rd_pairs`); the coefficient of i > j is the sum of the two entries of the full operator.

CARE: once a call; the loops are over modes, pairs of modes and blocks of operators. The host reads singular values, the largest number of
the states and of the inputs and, of the LU, one pivot a mode. No state. Unsafe memory operations: the addresses a device copy and the leaf
x_decomp/lu_rect.mojo take."""
from checks.numerics import pinned_mul_f64
from core.d64_words import dsqrt64
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from decomposition.planar_kit import KitPair, MxIntPtr, mx_over, mx_rows, mx_solve
from decomposition.tri_wave_run import Planar
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from dmd.steps import (
    dm_finite, dm_floor, dm_joined, dm_kept, dm_least, dm_lengths, dm_numbers, dm_over, dm_rank, dm_refused, dm_square, dm_sums, dm_svd,
)
from interpolative.decompose import IpTimes, ip_index, ip_order, ip_qr
from max.gpu.host import DeviceBuffer
from operators.words import OperatorView
from x_decomp.cells import I32Ptr, OP_SQRT, QrWords
from x_decomp.linalg_ops_kit_run import I32_MAX, LinKit, OP_ABS, OP_ADD, OP_DIV, OP_MUL, OP_SCALE, OP_SUB
from x_decomp.lu_rect import _factor_launches, lur_factor_host

#: what the operators of a reduced model are, a bit each: c + A z + H (z^2) + B u
comptime RD_C = 1
comptime RD_A = 2
comptime RD_H = 4
comptime RD_B = 8
comptime RD_KINDS = 4

#: how far a matrix of weights may be from its transpose, as a part of its largest number: what the products that made it in float32 leave
#: of a symmetric one; and how large an eigenvalue of X' W X of the wrong sign may be and still be their rounding
comptime _UNEVEN = Float64(Float32(1e-4))
comptime _UNEVEN_WIDE = Float64(1e-10)  # of a kit of binary64 numbers
#: float32's smallest normal number, and float64's
comptime _SMALLEST = Float64(1.1754943508222875e-38)
comptime _SMALLEST_WIDE = Float64(2.2250738585072014e-308)
#: the whole numbers of H_index one task of the host admits
comptime _ADMITTED = 65536


def rd_pairs(r: Int) -> Int:
    """The products of two of r numbers."""
    return r * (r + 1) // 2


# ---------------------------------------------------------------- the basis


struct RdBasis(Movable):
    """The basis (m, r), its singular values (1, r), the mean (m, 1) and the part of the snapshots' squares the basis holds."""
    var basis: Int
    var s: Int
    var mean: Int
    var energy: Float64

    def __init__(out self, basis: Int, s: Int, mean: Int, energy: Float64):
        self.basis = basis
        self.s = s
        self.mean = mean
        self.energy = energy


def rd_weighed(mut kit: LinKit, weight: Int, x: Int) raises -> Int:
    """W x: of a matrix, of a column of weights, or (-1) x itself."""
    if weight < 0:
        return x
    if kit.c(weight) == 1:
        return kit.ew(OP_MUL, x, weight)
    return kit.mm(weight, x)


def _uneven(kit: LinKit, largest: Float64) -> Float64:
    """The part _UNEVEN of `largest`, rounded to the kit's numbers (of float32 ones that is their product in float32)."""
    return dm_kept(pinned_mul_f64(_UNEVEN_WIDE if kit.wide else _UNEVEN, largest), kit.wide)


def _part_held(values: List[Float64], k: Int, squares: Bool) -> Float64:
    """The part that the first k singular values have of the sum of squares (squares: `values` are the squares)."""
    var held = 0.0
    var total = 0.0
    for i in range(len(values)):  # small-loop(the singular values)
        var one = values[i] if squares else dm_square(values[i])
        total += one
        if i < k:
            held += one
    return held / total


def _indefinite(who: String) -> Error:
    return dm_refused(who, "weight must be a symmetric positive definite matrix")


def _symmetric(mut kit: LinKit, weight: Int, who: String) raises:
    """Refuses a matrix of weights that is not its transpose."""
    var apart = kit.ew(OP_SUB, weight, kit.transpose(weight))
    var asked: List[Int] = [kit.max_of(kit.ew(OP_ABS, apart))]
    asked.append(kit.max_of(kit.ew(OP_ABS, weight)))
    var seen = kit.numbers_of(asked)
    if not (seen[0] <= _uneven(kit, seen[1])):
        raise _indefinite(who)


def _whitened[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, weight: Int, x: Int, who: String, mut y: Int, mut held: List[Planar]) raises -> Int:
    """Of a matrix W: y with |y a| = |x a|_W for every a, and the matrix (m, k) that takes y's left singular vectors to the basis."""
    var g = weight
    var q = -1
    var r = x
    if kit.r(x) >= kit.c(x):
        var upper = KitPair(-1, -1)
        q = ip_qr[DEVICE](a, kit, KitPair(x, -1), upper, held).re
        r = upper.re
        g = kit.mm(q, kit.mm(weight, q), ta=True)
    dm_finite(kit, KitPair(g, -1), who, String("the snapshots' product with weight"))
    var p = dm_svd[DEVICE](a, kit, KitPair(g, -1), held)
    var k = len(p.values)
    # of a symmetric positive definite matrix the two sides' vectors are the same ones
    var along = kit._sum(kit.ew(OP_MUL, p.u.re, p.v.re), True)
    var least = pinned_mul_f64(p.values[0], dm_floor(k, k, kit.wide))
    if not (p.values[k - 1] > least) or not (kit.max_number(kit.ew(OP_SCALE, along, scalar=-1.0)) < 0.0):
        raise _indefinite(who)
    var root = kit.reshape(kit.ew(OP_SQRT, p.s), k, 1)
    y = kit.ew(OP_MUL, kit.mm(p.v.re, r, ta=True), root)
    var back = kit.ew(OP_DIV, p.v.re, kit.reshape(root, 1, k))
    return kit.mm(q, back) if q >= 0 else back


def rd_basis[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, given: Int, center: Bool, svd_rank: Float64, squares: Bool, weight: Int, who: String,
                           mut held: List[Planar]) raises -> RdBasis:
    """The basis of the snapshots `given` (m, n) (module note); squares: by the method of snapshots. weight: -1, a column of positive
    weights or a symmetric positive definite matrix."""
    var m = kit.r(given)
    var n = kit.c(given)
    var x = given
    var mean: Int
    if center:
        var part = 1.0 / Float64(n)
        mean = kit.ew(OP_SCALE, dm_sums(kit, KitPair(given, -1), False).re, scalar=part)
        # the mean of what is left is the first one's rounding: with it equal snapshots leave 0
        var rest = kit.ew(OP_SUB, given, mean)
        mean = kit.ew(OP_ADD, mean, kit.ew(OP_SCALE, dm_sums(kit, KitPair(rest, -1), False).re, scalar=part))
        x = kit.ew(OP_SUB, given, mean)
    else:
        mean = kit.zeros(m, 1)
    var by_rows = weight >= 0 and kit.c(weight) == 1
    var by_matrix = weight >= 0 and not by_rows
    if by_rows and not (kit.max_number(kit.ew(OP_SCALE, weight, scalar=-1.0)) < 0.0):
        raise dm_refused(who, "every number of weight must be positive")
    if by_matrix:
        _symmetric(kit, weight, who)
    var basis: Int
    var s: Int
    var energy: Float64
    if squares:
        var g = kit.mm(x, rd_weighed(kit, weight, x), ta=True)
        dm_finite(kit, KitPair(g, -1), who, String("the product of the snapshots"))
        var f = dm_svd[DEVICE](a, kit, KitPair(g, -1), held)
        # what is at the squares' rounding of the largest is no singular value
        var least = pinned_mul_f64(f.values[0], dm_floor(m, n, kit.wide))
        var along = List[Float64]()  # of a matrix W the sign of each eigenvalue
        if by_matrix:
            along = kit.numbers(kit._sum(kit.ew(OP_MUL, f.u.re, f.v.re), True))
        var uneven = _uneven(kit, f.values[0])
        var roots = List[Float64](capacity=n)
        for i in range(n):  # small-loop(the singular values)
            var below = by_matrix and not (along[i] > 0.0)
            if below and f.values[i] > uneven:
                raise _indefinite(who)
            roots.append(dm_kept(dsqrt64(f.values[i]), kit.wide) if f.values[i] > least and not below else 0.0)
        var k = dm_rank(roots, svd_rank, m, n, who, kit.wide)
        energy = _part_held(f.values, k, True)
        f.cut(kit, k)
        var kept = List[Float64](capacity=k)
        for i in range(k):  # small-loop(the modes)
            kept.append(roots[i])
        s = dm_numbers(kit, kept, 1, k)
        basis = kit.ew(OP_DIV, kit.mm(x, f.v.re), s)
    else:
        var y = x
        var back = -1
        var root = -1
        if by_rows:
            root = kit.ew(OP_SQRT, weight)
            y = kit.ew(OP_MUL, x, root)
        elif by_matrix:
            back = _whitened[DEVICE](a, kit, weight, x, who, y, held)
        var f = dm_svd[DEVICE](a, kit, KitPair(y, -1), held)
        var k = dm_rank(f.values, svd_rank, m, n, who, kit.wide)
        energy = _part_held(f.values, k, False)
        f.cut(kit, k)
        s = f.s
        basis = f.u.re
        if by_rows:
            basis = kit.ew(OP_DIV, basis, root)
        elif back >= 0:
            basis = kit.mm(back, basis)
    if squares or weight >= 0:  # (the sign rule of dm_svd, for a basis made of its vectors)
        basis = kit.ew(OP_MUL, basis, kit.absmax_signs(basis, True))
    dm_finite(kit, KitPair(basis, -1), who, String("the basis"))
    return RdBasis(basis, s, mean, energy)


# ---------------------------------------------------------------- a model's operators in a basis


def _taken(mut kit: LinKit, x: Int, places: List[Int32]) raises -> Int:
    """The columns of x that `places` names, one or more."""
    return kit.take_cols_m(x, ip_index(kit, places, 0, len(places)), len(places))


struct RdPairs(Movable):
    """The pairs i >= j of q numbers, in `rd_pairs`' order."""
    var first: List[Int32]
    var second: List[Int32]

    def __init__(out self, q: Int):
        self.first = List[Int32](capacity=rd_pairs(q))
        self.second = List[Int32](capacity=rd_pairs(q))
        for i in range(q):  # small-loop(the pairs of modes)
            for j in range(i + 1):  # small-loop(as above)
                self.first.append(Int32(i))
                self.second.append(Int32(j))


def rd_products(mut kit: LinKit, x: Int, pairs: RdPairs) raises -> Int:
    """Of every row of x the products of its pairs of numbers."""
    return kit.ew(OP_MUL, _taken(kit, x, pairs.first), _taken(kit, x, pairs.second))


struct RdQuadratic(Copyable, Movable):
    """The entries of a quadratic operator: their values (count, 1), and as rows of indices the row, i and j of each; none: values -1."""
    var values: Int
    var row: Int
    var first: Int
    var second: Int

    def __init__(out self, values: Int = -1, row: Int = -1, first: Int = -1, second: Int = -1):
        self.values = values
        self.row = row
        self.first = first
        self.second = second


struct RdOperators(Movable):
    """c (r, 1), A (r, r), H (r, pairs; -1: none) and B (r, inputs; -1: none) of a reduced model."""
    var c: Int
    var a: Int
    var h: Int
    var b: Int

    def __init__(out self, c: Int, a: Int, h: Int, b: Int):
        self.c = c
        self.a = a
        self.h = h
        self.b = b


def _tested(mut kit: LinKit, h: RdQuadratic, extended: Int, left: Int, who: String) raises -> Int:
    """L' H (E kron E) by the pairs of E's columns (module note)."""
    var q = kit.c(extended)
    var count = kit.r(h.values)
    if count > I32_MAX // rd_pairs(q):
        raise dm_refused(who, String(count) + " entries of H by " + String(rd_pairs(q)) + " pairs of modes pass 2^31 - 1 numbers: give fewer "
            + "columns of basis, or H in parts, whose projections add up")
    var pairs = RdPairs(q)
    var one = kit.take_rows(extended, h.first)
    var two = kit.take_rows(extended, h.second)
    var straight = kit.ew(OP_MUL, _taken(kit, one, pairs.first), _taken(kit, two, pairs.second))
    var products = straight
    if q > 1:
        # the entry (i, j) of the other order, where the two are not one
        var apart = List[Float64](capacity=rd_pairs(q))
        for k in range(rd_pairs(q)):  # small-loop(the pairs of modes)
            apart.append(1.0 if pairs.first[k] != pairs.second[k] else 0.0)
        var turned = kit.ew(OP_MUL, _taken(kit, one, pairs.second), _taken(kit, two, pairs.first))
        products = kit.ew(OP_ADD, straight, kit.ew(OP_MUL, turned, dm_numbers(kit, apart, 1, rd_pairs(q))))
    var tests = kit.ew(OP_MUL, kit.take_rows(left, h.row), h.values)
    return kit.mm(tests, products, ta=True)


def rd_projected[DEVICE: Bool](mut kit: LinKit, basis: Int, a: Int, view: List[OperatorView], h: RdQuadratic, b: Int, constant: Int,
                               mean: Int, test: Int, who: String) raises -> RdOperators:
    """The reduced operators of x' = c + A x + H (x kron x) + B u (module note). A is the kit matrix `a`, or the operator view[0], or neither
    (-1 and an empty list: 0); b (m, inputs) and the constant (m, 1), -1: none; mean -1: 0; test -1: the basis."""
    var r = kit.c(basis)
    var left = basis if test < 0 else test
    var extended = basis if mean < 0 else kit.hstack2(mean, basis)
    var q = kit.c(extended)
    var first = q - r  # the columns of the mean: 1 or none
    var c = -1
    var linear = -1
    if a >= 0:
        linear = kit.mm(left, kit.mm(a, extended), ta=True)
    elif len(view) > 0:
        var times = IpTimes[DEVICE](view[0], False, q, who)
        var images = times.rows(kit, kit.transpose(extended))  # (a row a column of E)
        linear = kit.transpose(kit.mm(images, left))
    if linear >= 0 and first == 1:
        c = kit.take_cols(linear, 0, 1)
        linear = kit.take_cols(linear, 1, q)
    var quadratic = -1
    if h.values >= 0:
        quadratic = _tested(kit, h, extended, left, who)
        if first == 1:
            # the pair (0, 0) is the constant, (i, 0) the linear term of mode i - 1, and the others are in their own order
            var along = List[Int32](capacity=r)
            var inner = List[Int32](capacity=rd_pairs(r))
            for i in range(1, q):  # small-loop(the pairs of modes)
                along.append(Int32(rd_pairs(i)))
                for j in range(1, i + 1):  # small-loop(as above)
                    inner.append(Int32(rd_pairs(i) + j))
            var still = kit.take_cols(quadratic, 0, 1)
            var moved = _taken(kit, quadratic, along)
            quadratic = _taken(kit, quadratic, inner)
            c = still if c < 0 else kit.ew(OP_ADD, c, still)
            linear = moved if linear < 0 else kit.ew(OP_ADD, linear, moved)
    if constant >= 0:
        var own = kit.mm(left, constant, ta=True)
        c = own if c < 0 else kit.ew(OP_ADD, own, c)
    if c < 0:
        c = kit.zeros(r, 1)
    if linear < 0:
        linear = kit.zeros(r, r)
    var forced = kit.mm(left, b, ta=True) if b >= 0 else -1
    dm_finite(kit, KitPair(linear, -1), who, String("the projection of A"))
    dm_finite(kit, KitPair(c, -1), who, String("the projection of the constant and the mean"))
    if quadratic >= 0:
        dm_finite(kit, KitPair(quadratic, -1), who, String("the projection of H"))
    if forced >= 0:
        dm_finite(kit, KitPair(forced, -1), who, String("the projection of B"))
    return RdOperators(c, linear, quadratic, forced)


# ---------------------------------------------------------------- operators fitted to data


def rd_widths(form: Int, r: Int, inputs: Int) -> List[Int]:
    """The columns of each block of the data matrix, 0 for one the form has not."""
    var widths: List[Int] = [1, r, rd_pairs(r), inputs]
    for k in range(RD_KINDS):  # small-loop(the four operators)
        if (form >> k) & 1 == 0:
            widths[k] = 0
    return widths^


def _to_one(most: Float64, wide: Bool) -> Float64:
    """What takes numbers up to `most` to numbers up to 1; 1 where they are all 0."""
    return max(min(1.0 / most, 1.7976931348623157e308), _SMALLEST_WIDE if wide else _SMALLEST) if most > 0.0 else 1.0


def rd_inferred[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, states: Int, ddts: Int, inputs: Int, form: Int, weights: List[Float64], who: String,
                              mut held: List[Planar]) raises -> Int:
    """The operators of states (r, n), derivatives ddts (r, n) and inputs (p, n; -1: none), side by side and turned: (columns of the data, r)
    (module note). weights: one a block."""
    var r = kit.r(states)
    var n = kit.c(states)
    var widths = rd_widths(form, r, kit.r(inputs) if inputs >= 0 else 0)
    var p = 0
    var some = False
    for k in range(RD_KINDS):  # small-loop(the four operators)
        p += widths[k]
        some = some or (widths[k] > 0 and weights[k] != 0.0)
    if n + p > I32_MAX // p:
        raise dm_refused(who, String(n) + " snapshots by " + String(p) + " columns pass 2^31 - 1 numbers: reduce the states further")
    var asked: List[Int] = [kit.max_of(kit.ew(OP_ABS, states))]
    if inputs >= 0:
        asked.append(kit.max_of(kit.ew(OP_ABS, inputs)))
    var largest = kit.numbers_of(asked)
    var by_state = _to_one(largest[0], kit.wide)
    var by_input = _to_one(largest[1], kit.wide) if inputs >= 0 else 1.0
    var z = kit.transpose(states)
    if by_state != 1.0:
        z = kit.ew(OP_SCALE, z, scalar=by_state)
    var blocks = List[KitPair](capacity=RD_KINDS)
    if widths[0] > 0:
        blocks.append(KitPair(kit.constant(Float32(1.0), n, 1), -1))
    if widths[1] > 0:
        blocks.append(KitPair(z, -1))
    if widths[2] > 0:
        blocks.append(KitPair(rd_products(kit, z, RdPairs(r)), -1))
    if widths[3] > 0:
        var u = kit.transpose(inputs)
        blocks.append(KitPair(u if by_input == 1.0 else kit.ew(OP_SCALE, u, scalar=by_input), -1))
    var d = dm_joined(kit, blocks^, True).re
    var right = kit.transpose(ddts)
    # an operator of the numbers taken to 1 is the one asked over this, H twice: so is its weight
    var once: List[Float64] = [1.0, by_state, by_state, by_input]
    var again: List[Float64] = [1.0, 1.0, by_state, 1.0]
    if some:
        var line = List[Float64](capacity=p)
        for k in range(RD_KINDS):  # small-loop(the four operators)
            for _ in range(widths[k]):  # small-loop(the columns of the data)
                line.append(weights[k] * once[k] * again[k])
        d = mx_over(kit, d, kit.ew(OP_MUL, kit.eye(p, p), dm_numbers(kit, line, 1, p)))
        right = mx_over(kit, right, kit.zeros(p, r))
    var lengths = dm_lengths(kit, KitPair(d, -1))
    dm_finite(kit, KitPair(lengths, -1), who, String("the length of a column of the data and its weight"))
    var even = dm_over(kit, KitPair(d, -1), lengths)
    var made = dm_least[DEVICE](a, kit, even, KitPair(right, -1), held)
    var found = kit.ew(OP_DIV, made.re, kit.reshape(lengths, p, 1))  # (over a 0, 0: a column of zeros has no operator)
    if by_state != 1.0 or by_input != 1.0:
        found = kit.ew(OP_MUL, found, _a_block_each(kit, widths, once, p))
        if widths[2] > 0:
            found = kit.ew(OP_MUL, found, _a_block_each(kit, widths, again, p))
    dm_finite(kit, KitPair(found, -1), who, String("an operator"))
    return found


def _a_block_each(mut kit: LinKit, widths: List[Int], numbers: List[Float64], p: Int) raises -> Int:
    """The column (p, 1) that holds a block's number at each of its rows."""
    var line = List[Float64](capacity=p)
    for k in range(RD_KINDS):  # small-loop(the four operators)
        for _ in range(widths[k]):  # small-loop(the columns of the data)
            line.append(numbers[k])
    return dm_numbers(kit, line, p, 1)


def rd_block(mut kit: LinKit, found: Int, first: Int, width: Int) raises -> Int:
    """The operator whose turned rows are first .. first + width - 1 of `found`."""
    return kit.transpose(mx_rows(kit, found, first, first + width))


# ---------------------------------------------------------------- interpolation


def rd_points[DEVICE: Bool](mut kit: LinKit, u: Int, greedy: Bool) raises -> List[Int32]:
    """The rows of u (m, k), k at most m, at which it is interpolated, one a column (module note)."""
    var m = kit.r(u)
    var k = kit.c(u)
    if not greedy:
        var taken = 0
        var order = ip_order(kit, KitPair(kit.transpose(u), -1), k, -1.0, taken)
        var chosen = List[Int32](capacity=k)
        for i in range(k):  # small-loop(the points)
            chosen.append(order[i])
        return chosen^
    var exchanged = List[Int32](length=k, fill=Int32(0))
    if kit.wide:
        _exchanges[DType.uint64, DEVICE](kit, u, exchanged)
    else:
        _exchanges[DType.float32, DEVICE](kit, u, exchanged)
    # the row that stood at place i when step i exchanged it there, followed back through the exchanges before
    var rows = List[Int32](capacity=k)
    for i in range(k):  # small-loop(the points)
        var at = Int(exchanged[i])
        for j in range(i - 1, -1, -1):  # small-loop(the exchanges before)
            if at == j:
                at = Int(exchanged[j])
            elif at == Int(exchanged[j]):
                at = j
        rows.append(Int32(at))
    return rows^


def _exchanges[W: DType, DEVICE: Bool](mut kit: LinKit, u: Int, mut exchanged: List[Int32]) raises:
    """The row exchanges of the LU with partial pivoting of u (m, k), k at most m, one a column; u is left as it is."""
    var m = kit.r(u)
    var k = kit.c(u)
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var hold_f = List[DeviceBuffer[DType.float32]]()
        var hold_i = List[DeviceBuffer[DType.int32]]()
        var work = ctx.enqueue_create_buffer[W](m * k)
        var pivots = ctx.enqueue_create_buffer[DType.int32](k)
        kit.land(u, Int(work.unsafe_ptr()))
        _factor_launches(ctx, QrWords[W](unsafe_from_address=Int(work.unsafe_ptr())), pivots, 1, m, k, hold_f, hold_i)
        ctx.enqueue_copy(dst_ptr=I32Ptr(unsafe_from_address=Int(exchanged.unsafe_ptr())), src_buf=pivots)
        ctx.synchronize()
        # every buffer is read by the launches and the copy above: named past the wait
        _ = work^
        _ = pivots^
        _ = hold_f^
        _ = hold_i^
    else:
        var factor = kit.zeros(m, k)
        var to = QrWords[W](unsafe_from_address=kit.addr(factor))
        var source = QrWords[W](unsafe_from_address=kit.addr(u))
        lur_factor_host(source, to, I32Ptr(unsafe_from_address=Int(exchanged.unsafe_ptr())), 1, m, k)


def rd_interpolator(mut kit: LinKit, u: Int, rows: List[Int32], who: String) raises -> Int:
    """U (U[rows])^-1, (m, k): what takes a vector's numbers at those rows to the vector of U's span that has them."""
    var k = kit.c(u)
    var inside = kit.take_rows(u, ip_index(kit, rows, 0, k))
    var singular = False
    var made = mx_solve(kit, KitPair(kit.transpose(inside), -1), KitPair(kit.transpose(u), -1), singular)
    if singular:
        raise dm_refused(who, "the columns of U depend on each other: give a basis, as pod answers one")
    dm_finite(kit, made, who, String("the interpolation"))
    return kit.transpose(made.re)


def rd_entries(address: Int, count: Int, mut kit: LinKit, rows: Int, cols: Int, mut fine: Bool) raises -> RdQuadratic:
    """H_index, (3, count) int64 numbers at a host address, as three rows of indices of the kit: the row, below `rows`, and i and j, below
    `cols`, a task for every _ADMITTED of them. fine: every number was one."""
    var total = 3 * count
    var tasks = (total + _ADMITTED - 1) // _ADMITTED
    var all = kit.index_zeros(3, count)
    var flags = kit.index_zeros(1, tasks)
    var dst = kit.ptr(all)
    var bad = kit.ptr(flags)
    var src = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)

    def part(t: Int) {imm src, imm dst, imm bad, imm count, imm total, imm rows, imm cols}:
        for e in range(t * _ADMITTED, min((t + 1) * _ADMITTED, total)):  # parallel: this task's numbers
            var at = Int(src[unsafe_offset=e])
            if at < 0 or at >= (rows if e < count else cols):
                bad[unsafe_offset=t] = Float32(1.0)
                at = 0
            dst[unsafe_offset=e] = Float32(at)

    host_parallelize(part, tasks, total)
    fine = True
    for t in range(tasks):  # small-loop(the tasks)
        fine = fine and bad[unsafe_offset=t] == Float32(0.0)
    return RdQuadratic(-1, mx_rows(kit, all, 0, 1), mx_rows(kit, all, 1, 2), mx_rows(kit, all, 2, 3))
