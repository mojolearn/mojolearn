# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE DISTANCES AND THE PAIRWISE KERNELS (lane w918, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d), T4), answered by spatial/rule_rows_spatial.mojo: spatial's distances and metrics.pairwise's, which one table answers
(mojolearn.spatial.distance.v1). This file is autograd/function_rules_metrics.mojo (`git mv`, lane w1110c: its history is this
file's), whose metrics are metricsfn/rules_metrics.mojo. G is the gradient of the answer. Each derivative is that of the
function's own body (neighbors/impl/distance/detail/distance_cells.mojo and kernel_methods/kernel_cells.mojo).

A DISTANCE D of rows x and y, T = x - y, with K the gradient of D^2 / 2 where D is a root:
  euclidean, sqeuclidean, seuclidean, mahalanobis   dx = sum K T, times w, 1 / V or (VI + VI') / 2; K = G / D or 2 G
  nan_euclidean                                     the same over the coordinates both rows have, times d over their number
  cosine, correlation (rows less their means)       dx = -(sum G y^ - x^ sum G s) / |x|, s = 1 - D, ^ a unit row
  cityblock, chebyshev                              G sign(T); chebyshev at its greatest |T|, at each one of a tie
  minkowski                                         G sign(T) (|T| / D)^(p - 1)
  canberra, braycurtis                              G (sign(T) - c sign(x)) / (|x| + |y|); G (sign(T) - D sign(x + y)) /
                                                    sum |x + y|
  jensenshannon                                     p = x / sum x: G (r - sum p r) / (4 D sum x), r = log(p / m)
  haversine                                         G (sin(a) - 2 sin(lat) cos(lat') sin^2(b / 2)) / sin D, G cos cos sin(b) /
                                                    sin D, a and b the differences of latitude and longitude
A table over every pair (cdist, pairwise_distances, distance_matrix, the kernels) of the first two lines is two matrix
products, the rows taken from the columns' mean so that rows far from the origin lose no digit; of the others it holds one
number a pair and a coordinate. Rows with THEMSELVES (Y not given, or the same tensor, and pdist): G + G' off the diagonal,
which is constant. pdist and squareform are transposed by squareform itself. pairwise_distances_argmin_min is rows with
rows: each row and the one its index names, whose gradient is summed at that index.
A KERNEL is a function of the inner product (linear, polynomial by the kernel of one degree less, sigmoid), of the cosine,
or of a distance above (rbf, laplacian, chi2).
In the parameters: w of the euclidean kind, cityblock, minkowski, canberra and braycurtis; V; VI.

AT A CORNER THAT IS SERVED the answer is halfway between the two sides, as linalg.norm's of order 1 and the session's own
abs: T = 0 in cityblock, canberra, braycurtis and laplacian_kernel; one coordinate of 0 in canberra. chi2 at two zero
coordinates: 1, the side its domain (no negative value) leaves. Coordinates that tie in chebyshev (minkowski's p = inf) each take
the whole gradient G sign(T), as torch.cdist's (autograd/PROVENANCE.md; until lane w1026 they shared it): the reference's
convention and no subgradient, for along the tied signs it answers c where D grows at rate 1. (A norm's tie is torch.linalg.norm's
and torch.amax's, which share it: decomposition/rules_linalg.mojo.) Of rows equally near, pairwise_distances_argmin_min's
gradient goes to the one its index names, as torch.min(dim)'s.
TWO EQUAL POINTS (lane w1026; before, refused): the gradient is 0, for every distance here and every order p, as
torch.cdist's (PROVENANCE.md). Along any line through them D is c |t|, so 0 is halfway between its two slopes; for p >= 1
it is the subgradient of least size. Under p < 1 a coordinate equal in two points that differ has an infinite slope and stays refused.
REFUSED BEFORE A GRADIENT IS WRITTEN (function_rule_kit.mojo, THE GUARD): an answer that is not finite; a coordinate equal in
two unequal points under p < 1; two zero coordinates in canberra (it jumps there); an entry of 0 in jensenshannon; opposite
points of haversine; a zero (constant) row in cosine (correlation).
NO RULE (`fn_distances_words` says it): the distances that count (hamming and the boolean ones: constant but for jumps
in the points; their derivative in w is owed, src/core/schema/gradient_reasons.tsv); V or VI made from the data; the weights of the
distances above that are not named; blocks of pairwise_distances_chunked that are part of the rows; metric_kwargs; cdist's and
pdist's `out`.

WIDTHS. The functions compute in float32, the rules in the session's float32. minkowski_distance and minkowski_distance_p
compute in float64 of the session's float32 points, and the session holds their answer in float32: their gradient is float32,
T rounded once and each later step once, so it holds about six digits where the function's own float64 answer holds fifteen.
A session has no float64 tensor to hold more.
MEMORY of a backward (m, n rows, d coordinates; every value of a backward lives until its end). Tables of the euclidean kind,
cosine, correlation and the inner products: arrays of m n, m d and n d. pairwise_distances_argmin_min: m d and n d. Tables of
cityblock, chebyshev, minkowski, canberra, braycurtis, jensenshannon and chi2 (from _FIRST_APART): arrays of m n, m d and
n d too (lane w1026, `_apart_table`): their sums over the rows are no product of matrices, so each side's is one launch of
the pair adjoint (autograd/pair_adjoint.mojo), whose threads fold the other side's rows; until then the program held
arrays of m n d, three for cityblock and up to some fifteen. A table of haversine holds m n 2: its rows are two numbers.
Every GUARD holds arrays of the inputs' or the answer's size. All of it runs on the session's device.
CARE: once per node and set of shapes; the loops are over axes, outputs and arguments. State: none. Unsafe memory operations:
none."""
from std.math import inf
from checks.numerics import identical_log64  # the owned float64 log: a host number that enters the gradient's bits
from autograd.rankn import ShapeN, rn_broadcast
from core.native_json_value import json_float_text
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_GT, RULE_LT, RULE_GE, RULE_NE,
)
from autograd.function_rule_means import _average, _line_where, _one_less, _refuse_lines, _total
# lane w1026: a table's sums over the pairs, folded in kernels (the session operation of autograd/pair_adjoint.mojo; its words
# are a leaf since lane w1110c)
from autograd.pair_adjoint_words import (
    OPS_PAIR_ADJOINT, PAIR_ADJOINT_ROWS, PAIR_ADJOINT_WEIGHTS, PAIR_ADJOINT_PAIRS, PAIR_CITYBLOCK, PAIR_CHEBYSHEV,
    PAIR_MINKOWSKI, PAIR_CANBERRA, PAIR_BRAYCURTIS, PAIR_JENSENSHANNON, PAIR_CHI2, pair_adjoint_words,
)

#: the rules' numbers (of lane w918's range 8886 .. 8899; the first four are the metrics')
comptime FN_RULE_DISTANCES_FIRST = 8890
comptime FN_RULE_DISTANCES_LAST = 8899
comptime _TABLES = 8890
comptime _NEAREST = 8891
comptime _KERNELS = 8892
comptime _PAIRED = 8893
comptime _VECTORS = 8894
comptime _LINES = 8895
comptime _POINTS = 8896
comptime _SQUAREFORM = 8897
comptime _REDUCED = 8898

# session operations the kit has no method for (autograd/ops_api.mojo OPS_*, nn_scatter.mojo, session_ops_extra.mojo)
comptime _LOG = 10
comptime _TAKE = 41           # (x, ids) [axis]
comptime _SEGMENT_SUM = 114   # (rows, ids) [segments]
comptime _SIN = 61
comptime _COS = 62

#: haversine's distance of opposite points is pi: from here on it is one to float32
comptime _OPPOSITE = Float32(3.141592)

# what a distance is, whatever its name
comptime _NONE = -1
comptime _GIVEN = 0           # metric='precomputed'
comptime _EUCLIDEAN = 1
comptime _SQEUCLIDEAN = 2
comptime _SEUCLIDEAN = 3
comptime _MAHALANOBIS = 4
comptime _NAN_EUCLIDEAN = 5
comptime _NAN_SQEUCLIDEAN = 6
comptime _COSINE = 7
comptime _CORRELATION = 8
comptime _SIMILARITY = 9      # the cosine itself (cosine_similarity)
comptime _FIRST_APART = 10    # from here on the rule reads each coordinate of each pair
comptime _CITYBLOCK = 10
comptime _CHEBYSHEV = 11
comptime _MINKOWSKI = 12
comptime _POWERS = 13         # minkowski_distance_p: no root
comptime _CANBERRA = 14
comptime _BRAYCURTIS = 15
comptime _JENSENSHANNON = 16
comptime _HAVERSINE = 17
comptime _CHI2 = 18           # the sum of (x - y)^2 / (x + y)


def fn_distances_find(name: String) raises -> Int:
    """The rule of distance or kernel `name`, -1 for none. Once per function node per session."""
    if name.startswith("spatial."):
        if name == "spatial.distance.cdist" or name == "spatial.distance.pdist" or name == "spatial.distance_matrix":
            return _TABLES
        if name == "spatial.distance.squareform":
            return _SQUAREFORM
        if name == "spatial.distance.jensenshannon":
            return _LINES
        if name == "spatial.minkowski_distance" or name == "spatial.minkowski_distance_p":
            return _POINTS
        if name.startswith("spatial.distance.") and _distance(_last(name)) > _GIVEN:
            return _VECTORS
        return -1
    if not name.startswith("metrics."):
        return -1
    if name.startswith("metrics.pairwise."):
        if name.startswith("metrics.pairwise.paired_"):
            return _PAIRED
        if name.endswith("_distances"):
            return _TABLES
        return _KERNELS if name.endswith("_kernel") or name == "metrics.pairwise.cosine_similarity" else -1
    if (name == "metrics.pairwise_distances" or name == "metrics.euclidean_distances"
            or name == "metrics.nan_euclidean_distances" or name == "metrics.pairwise_distances_chunked"):
        return _TABLES
    if name == "metrics.pairwise_distances_argmin_min":
        return _NEAREST
    if name == "metrics.pairwise_kernels":
        return _KERNELS
    if name == "metrics.dist_to_rdist" or name == "metrics.rdist_to_dist":
        return _REDUCED
    return -1


def fn_distances_words(name: String) raises -> String:
    """What the rule of `name` serves, for the refusal of what it does not; empty: every argument, or a function without a
    rule. Error path only."""
    var rule = fn_distances_find(name)
    if rule == _TABLES or rule == _NEAREST:
        return (String(". Its rule serves the rows, w of the metrics euclidean, sqeuclidean, cityblock, minkowski, canberra ")
                + "and braycurtis, V and VI where they are given, not made from the data; metrics that count (hamming and the "
                + "boolean ones) are constant but for jumps; it serves no `out`, no metric_kwargs and no block of part of the rows; "
                + "gradients are with respect to whichever of X, Y, XA, XB, x, y, w, V and VI it takes")
    if rule == _KERNELS or rule == _PAIRED:
        return String(". Its rule serves X and Y")
    if rule == _VECTORS:
        var text = String(". Its rule serves the two vectors, and the weights but in chebyshev, cosine and correlation, with respect to ")
        if name.endswith(".chebyshev") or name.endswith(".cosine") or name.endswith(".correlation"):
            return text + "u and v"
        return text + "whichever of u, v, w, V and VI it takes"
    if rule == _LINES:
        return String(". Its rule serves p and q")
    if rule == _POINTS:
        return String(". Its rule serves x and y")
    if rule == _SQUAREFORM:
        return String(". Its rule serves X")
    if rule == _REDUCED:
        return String(". Its rule gives gradients with respect to whichever of dist and rdist it takes")
    if name.startswith("spatial.distance.") and _counts(_last(name)):
        return String(". It counts the elements that differ, so in u and v it is constant but for jumps; its derivative in the weights "
                      + "w has no rule")
    return String("")


def fn_distances_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note)."""
    if call.complex:
        return False
    if rule == _TABLES:
        return _tables(call, r)
    if rule == _NEAREST:
        return _nearest(call, r)
    if rule == _KERNELS:
        return _kernels(call, r)
    if rule == _PAIRED:
        return _paired(call, r)
    if rule == _VECTORS:
        return _vectors(call, r)
    if rule == _LINES:
        return _lines(call, r)
    if rule == _POINTS:
        return _points(call, r)
    if rule == _SQUAREFORM:
        return _squareform(call, r)
    return _reduced(call, r)


def _last(name: String) raises -> String:
    """The word after the last point of a function's path."""
    var at = name.rfind(".")
    return String(name[byte=at + 1:])


def _counts(word: String) -> Bool:
    """The distances of scipy.spatial that count elements."""
    return (word == "hamming" or word == "matching" or word == "jaccard" or word == "dice" or word == "rogerstanimoto"
            or word == "russellrao" or word == "sokalsneath" or word == "yule")


# ---------------------------------------------------------------- shared steps
def _safe(mut p: RuleProgram, v: Int) raises -> Int:
    """v with 1 for 0: a divisor whose zeros are refused, or belong to pairs whose gradient is 0 (two equal points)."""
    var zero = p.number(v, Float32(0))
    var at = p.compare(RULE_EQ, v, zero)
    var one = p.number(v, Float32(1))
    return p.pick(at, one, v)


def _over_root(mut p: RuleProgram, g: Int, y: Int) raises -> Int:
    """g over the distance y, 0 where y is 0: over infinity there, `_safe`'s own steps with another number. Two equal rows
    then add nothing to a sum over rows, where g over 1 would add and take away the row itself, and leave its rounding."""
    var at = p.compare(RULE_EQ, y, p.number(y, Float32(0)))
    return p.div(g, p.pick(at, p.number(y, inf[DType.float32]()), y))


# ---------------------------------------------------------------- the distances
def _distance(word: String) -> Int:
    """What the metric `word` is (SciPy's names and aliases, scikit-learn's names), _NONE for one that counts."""
    if word == "precomputed":
        return _GIVEN
    if word == "euclidean" or word == "euclid" or word == "eu" or word == "e" or word == "l2":
        return _EUCLIDEAN
    if word == "sqeuclidean" or word == "sqe" or word == "sqeuclid":
        return _SQEUCLIDEAN
    if (word == "cityblock" or word == "cblock" or word == "cb" or word == "c" or word == "l1" or word == "manhattan"):
        return _CITYBLOCK
    if word == "chebyshev" or word == "chebychev" or word == "cheby" or word == "cheb" or word == "ch":
        return _CHEBYSHEV
    if word == "minkowski" or word == "mi" or word == "m" or word == "pnorm":
        return _MINKOWSKI
    if word == "cosine" or word == "cos":
        return _COSINE
    if word == "correlation" or word == "co":
        return _CORRELATION
    if word == "canberra":
        return _CANBERRA
    if word == "braycurtis":
        return _BRAYCURTIS
    if word == "jensenshannon" or word == "js":
        return _JENSENSHANNON
    if word == "seuclidean" or word == "se" or word == "s":
        return _SEUCLIDEAN
    if word == "mahalanobis" or word == "mahal" or word == "mah":
        return _MAHALANOBIS
    if word == "haversine":
        return _HAVERSINE
    if word == "nan_euclidean":
        return _NAN_EUCLIDEAN
    return _NONE


struct _Pairs(Copyable, Movable):
    """What a distance is taken of: the metric, its number (Minkowski's p, nan_euclidean's missing value, the logarithm of
    jensenshannon's base), and the node's inputs x, y, w, V and VI (-1: not given) with the layout x and y are read in.
    `table`: every row of x with every row of y; else row with row, their extents broadcast. `same`: a table of x with
    itself. `back`: the axis of the coordinates, from the end. `chosen`: the backward's value that names the row of y each row of
    x is measured to (-1: none, y holds the rows themselves)."""
    var code: Int
    var order: Float64
    var table: Bool
    var same: Bool
    var back: Int
    var chosen: Int
    var at: List[Int]
    var x_dims: List[Int]
    var y_dims: List[Int]

    def __init__(out self, code: Int, x: Int, y: Int, var x_dims: List[Int], y_dims: List[Int], table: Bool):
        self.code = code
        self.order = 2.0
        self.table = table
        self.same = table and (y < 0 or y == x)
        self.back = -1
        self.chosen = -1
        self.at = [x, x if self.same else y, -1, -1, -1]
        self.y_dims = x_dims.copy() if self.same else y_dims.copy()
        self.x_dims = x_dims^

    def set_order(mut self, p: Float64):
        """Minkowski's p: 1, 2 and infinity are cityblock, euclidean and chebyshev, with the same weights."""
        self.order = p
        if self.code != _MINKOWSKI and self.code != _POWERS:
            return
        if p - p != 0.0:
            self.code = _CHEBYSHEV
        elif p == 1.0:
            self.code = _CITYBLOCK
        elif p == 2.0:
            self.code = _EUCLIDEAN if self.code == _MINKOWSKI else _SQEUCLIDEAN

    def reads_answer(self) -> Bool:
        """The derivative reads the distance itself."""
        return not (self.code == _SQEUCLIDEAN or self.code == _NAN_SQEUCLIDEAN or self.code == _CITYBLOCK
                    or self.code == _CHEBYSHEV or self.code == _POWERS or self.code == _CANBERRA or self.code == _CHI2)

    def is_angle(self) -> Bool:
        """The distance is one of unit rows."""
        return self.code == _COSINE or self.code == _CORRELATION or self.code == _SIMILARITY

    def has_edges(self) -> Bool:
        """One coordinate alone can leave the distance without a derivative (`_edges`)."""
        return ((self.code == _MINKOWSKI or self.code == _POWERS) and self.order < 1.0) or (
            self.code == _CANBERRA or self.code == _JENSENSHANNON)

    def serves(self, r: RuleBuild) -> Bool:
        """The parameters that need a gradient have one, and those the metric needs were given."""
        if self.code <= _GIVEN:
            return False
        if (self.code == _SEUCLIDEAN and self.at[3] < 0) or (self.code == _MAHALANOBIS and self.at[4] < 0):
            return False
        return not r.wants(self.at[2]) or (
            self.code == _EUCLIDEAN or self.code == _SQEUCLIDEAN or self.code == _CITYBLOCK or self.code == _MINKOWSKI
            or self.code == _CANBERRA or self.code == _BRAYCURTIS)

    def keep(self, mut r: RuleBuild) -> List[Int]:
        """The five inputs in the backward."""
        var held = List[Int]()
        for k in range(5):  # small-loop(the five arguments of a distance)
            if k == 1 and self.same:
                held.append(held[0])
            else:
                held.append(r.keep_input(self.at[k]) if self.at[k] >= 0 else -1)
        return held^

    def read_in(self, call: RuleCall, mut p: RuleProgram, held: List[Int], ids: Int) raises -> List[Int]:
        """The five as numbers, laid out: x, y (its rows `ids` where that is not -1), w (1, d), V (1, d), VI (d, d); w and V of a
        wider layout line up from the right."""
        var made = List[Int]()
        for k in range(5):  # small-loop(the five arguments of a distance)
            if held[k] < 0:
                made.append(-1)
                continue
            if k == 1 and self.same:
                made.append(made[0])
                continue
            var v = p.values(held[k], call.in_ids[self.at[k]])
            if k == 0:
                v = p.reshape(v, self.x_dims)
            elif k == 1:
                v = p.reshape(v, self.y_dims)
                if ids >= 0:
                    v = p.node(_TAKE, [v, ids], [0], List[Float32](), ShapeN.of(self.x_dims))
            elif k < 4:
                v = p.reshape(v, [1, p.shapes[v].count()])
            made.append(v)
        return made^


def _lift(mut p: RuleProgram, s: _Pairs, x: Int, y: Int) raises -> List[Int]:
    """x and y so that their difference is one number a pair and a coordinate."""
    if not s.table:
        return [x, y]
    return [p.reshape(x, [p.dim(x, 0), 1, p.dim(x, 1)]), p.reshape(y, [1, p.dim(y, 0), p.dim(y, 1)])]


def _along(mut p: RuleProgram, v: Int, back: Int) raises -> Int:
    """The sum over the coordinates."""
    return p.sum(v, [p.rank(v) + back])


def _draw(mut p: RuleProgram, table: Bool, k: Int, x: Int, y: Int) raises -> Int:
    """sum_j K_ij (x_i - y_j) of a table, K (x - y) of rows with rows."""
    if not table:
        return p.mul(k, p.sub(x, y))
    var out_of = p.mul(x, p.sum(k, [1]))
    return p.sub(out_of, p.matmul(k, y))


def _turn(mut p: RuleProgram, table: Bool, k: Int) raises -> Int:
    return p.transpose(k) if table else k


def _give_side(mut r: RuleBuild, s: _Pairs, side: Int, v: Int) raises:
    """The gradient v of the rows of x (side 0) or y (1); of rows of y that `chosen` names, summed at the rows they are."""
    if side == 1 and s.chosen >= 0:
        var rows = r.backward.node(_SEGMENT_SUM, [v, s.chosen], [s.y_dims[0]], List[Float32](), ShapeN.of(s.y_dims))
        r.give(s.at[1], rows)
        return
    r.give(s.at[side], v)


def _give_pairs(call: RuleCall, mut r: RuleBuild, s: _Pairs, held: List[Int], g: Int, y: Int) raises:
    """The gradients of a distance under its gradient `g`: one value a pair, (m, n) of a table and with one coordinate of
    length 1 of rows with rows; y the distance (-1: not read), of g's shape or one that broadcasts to it. Of a table with
    itself g is symmetric with nothing on its diagonal."""
    var v = s.read_in(call, r.backward, held, s.chosen)
    if s.code >= _FIRST_APART:
        _apart(r, s, v, g, y)
        return
    if s.is_angle():
        _angles(r, s, v, g, y)
        return
    if s.code == _NAN_EUCLIDEAN or s.code == _NAN_SQEUCLIDEAN:
        _present(r, s, v, g, y)
        return
    var k = r.backward.scale(g, Float32(2)) if s.code == _SQEUCLIDEAN else _over_root(r.backward, g, y)
    var x = v[0]
    var z = v[1]
    if s.table:
        # from the columns' mean: the products below lose what the rows have in common
        var middle = _average(r.backward, z, -1, r.backward.dim(z, 0))
        x = r.backward.sub(x, middle)
        z = x if s.same else r.backward.sub(z, middle)
    var by_parameter = r.wants(s.at[2]) or r.wants(s.at[3]) or r.wants(s.at[4])
    var dx = -1
    if r.wants(s.at[0]) or by_parameter:
        dx = _draw(r.backward, s.table, k, x, z)
    var dz = -1
    if not s.same and (r.wants(s.at[1]) or (by_parameter and s.table)):
        dz = _draw(r.backward, s.table, _turn(r.backward, s.table, k), z, x)
    var form = v[2]
    if s.code == _SEUCLIDEAN:
        form = r.backward.reciprocal(v[3])
    elif s.code == _MAHALANOBIS:
        var both = r.backward.add(v[4], r.backward.transpose(v[4]))
        form = r.backward.scale(both, Float32(0.5))
    for side in range(1 if s.same else 2):  # small-loop(the two sides)
        if not r.wants(s.at[side]):
            continue
        var moved = dx if side == 0 else dz
        if s.code == _MAHALANOBIS:
            moved = r.backward.matmul(moved, form)
        elif form >= 0:
            moved = r.backward.mul(moved, form)
        _give_side(r, s, side, moved)
    if not by_parameter:
        return
    # sum of K T T' over the pairs, halved: of rows with rows T' dX; of a table X' dX + Y' dY (with itself, whose pairs count
    # twice, X' dX)
    var by = x if s.table else r.backward.sub(x, z)
    if s.code == _MAHALANOBIS:
        var second = r.backward.matmul(r.backward.transpose(by), dx)
        if s.table and not s.same:
            second = r.backward.add(second, r.backward.matmul(r.backward.transpose(z), dz))
        r.give(s.at[4], r.backward.scale(second, Float32(0.5)))
        return
    var second = r.backward.mul(by, dx)
    if s.table:
        second = r.backward.sum(second, [0])
        if not s.same:
            second = r.backward.add(second, r.backward.sum(r.backward.mul(z, dz), [0]))
    if s.code == _SEUCLIDEAN:
        var square = r.backward.mul(form, form)
        r.give(s.at[3], r.backward.scale(r.backward.mul(second, square), Float32(-0.5)))
        return
    r.give(s.at[2], r.backward.scale(second, Float32(0.5)))


def _unit(mut p: RuleProgram, x: Int, w: Int, centred: Bool) raises -> List[Int]:
    """[the rows of x over their (weighted) norms, the norms]; `centred`: less their (weighted) means first."""
    var last = p.rank(x) - 1
    var rows = x
    if centred:
        var sums = _total(p, x, w, [last])
        var mean: Int
        if w < 0:
            mean = p.scale(sums, Float32(1.0 / Float64(p.dim(x, last))))
        else:
            mean = p.div(sums, p.sum(w, [1]))
        rows = p.sub(x, mean)
    var norm = p.sqrt(_total(p, p.mul(rows, rows), w, [last]))
    return [p.div(rows, norm), norm]


def _angles(mut r: RuleBuild, s: _Pairs, v: List[Int], g: Int, y: Int) raises:
    """cosine, correlation and the cosine similarity (module note)."""
    var like = y
    var pull = g
    if s.code != _SIMILARITY:
        like = _one_less(r.backward, y)
        pull = r.backward.scale(g, Float32(-1))
    var centred = s.code == _CORRELATION
    var first = _unit(r.backward, v[0], v[2], centred)
    var second = first.copy() if s.same else _unit(r.backward, v[1], v[2], centred)
    var units: List[Int] = [first[0], second[0]]
    var norms: List[Int] = [first[1], second[1]]
    var carried = r.backward.mul(pull, like)
    for side in range(1 if s.same else 2):  # small-loop(the two sides)
        if not r.wants(s.at[side]):
            continue
        var weights = pull if side == 0 else _turn(r.backward, s.table, pull)
        var along = carried if side == 0 else _turn(r.backward, s.table, carried)
        var towards: Int
        if s.table:
            towards = r.backward.matmul(weights, units[1 - side])
            along = r.backward.sum(along, [1])
        else:
            towards = r.backward.mul(weights, units[1 - side])
        var across = r.backward.sub(towards, r.backward.mul(units[side], along))
        var moved = r.backward.div(across, norms[side])
        if v[2] >= 0:
            moved = r.backward.mul(moved, v[2])
        _give_side(r, s, side, moved)


def _there(mut p: RuleProgram, x: Int, missing: Float64) raises -> Int:
    """1.0 where a coordinate is present: no NaN, or not the number that marks a missing one."""
    if missing != missing:
        return p.compare(RULE_EQ, x, x)
    return p.compare(RULE_NE, x, p.number(x, Float32(missing)))


def _present(mut r: RuleBuild, s: _Pairs, v: List[Int], g: Int, y: Int) raises:
    """nan_euclidean_distances: the coordinates both rows have, times d over their number."""
    var mx = _there(r.backward, v[0], s.order)
    var my = mx if s.same else _there(r.backward, v[1], s.order)
    var none = r.backward.number(v[0], Float32(0))
    var z = r.backward.pick(my, v[1], none)
    if not s.table:
        # rows with rows: K T over the coordinates both have
        var both = r.backward.mul(mx, my)
        var apart = r.backward.mul(both, r.backward.sub(r.backward.pick(mx, v[0], none), z))
        var pull = r.backward.scale(g, Float32(2)) if s.code == _NAN_SQEUCLIDEAN else r.backward.div(g, _safe(r.backward, y))
        pull = r.backward.scale(pull, Float32(r.backward.dim(v[0], 1)))
        var moved = r.backward.mul(r.backward.div(pull, _safe(r.backward, r.backward.sum(both, [1]))), apart)
        if r.wants(s.at[0]):
            _give_side(r, s, 0, moved)
        if r.wants(s.at[1]):
            _give_side(r, s, 1, r.backward.scale(moved, Float32(-1)))
        return
    var middle = _average(r.backward, z, -1, r.backward.dim(z, 0))
    z = r.backward.pick(my, r.backward.sub(z, middle), none)
    var x = z if s.same else r.backward.pick(mx, r.backward.sub(v[0], middle), none)
    var number = r.backward.matmul(mx, r.backward.transpose(my))
    var k = r.backward.scale(g, Float32(2)) if s.code == _NAN_SQEUCLIDEAN else _over_root(r.backward, g, y)
    var d = r.backward.dim(v[0], 1)
    k = r.backward.div(r.backward.scale(k, Float32(d)), _safe(r.backward, number))
    for side in range(1 if s.same else 2):  # small-loop(the two sides)
        if not r.wants(s.at[side]):
            continue
        var weights = k if side == 0 else r.backward.transpose(k)
        var own = r.backward.mul(x if side == 0 else z, r.backward.matmul(weights, my if side == 0 else mx))
        var moved = r.backward.sub(own, r.backward.matmul(weights, z if side == 0 else x))
        r.give(s.at[side], r.backward.mul(moved, mx if side == 0 else my))


def _apart(mut r: RuleBuild, s: _Pairs, v: List[Int], given_g: Int, given_y: Int) raises:
    """The distances whose slope is a function of each coordinate of each pair (module note)."""
    if s.table and s.code != _HAVERSINE:  # (haversine's rows are two numbers: its table is m n already)
        _apart_table(r, s, v, given_g, given_y)
        return
    var sides = _lift(r.backward, s, v[0], v[1])
    var g = given_g
    var y = given_y
    if s.table:
        # one coordinate of length 1 after a table's two axes
        g = r.backward.reshape(g, [r.backward.dim(g, 0), r.backward.dim(g, 1), 1])
        if y >= 0:
            y = r.backward.reshape(y, [r.backward.dim(y, 0), r.backward.dim(y, 1), 1])
    var take: List[Bool] = [r.wants(s.at[0]), not s.same and r.wants(s.at[1]), r.wants(s.at[2])]
    var made = _slopes(r.backward, s, sides[0], sides[1], v[2], g, y, take)
    for side in range(1 if s.same else 2):  # small-loop(the two sides)
        if not r.wants(s.at[side]):
            continue
        var moved = made[side]
        if s.table:
            moved = r.backward.sum(moved, [1 - side])
            moved = r.backward.reshape(moved, s.x_dims.copy() if side == 0 else s.y_dims.copy())
        # the sign of y's side and the weights once a row, after the sum over the pairs
        if side == 1 and s.code != _JENSENSHANNON:
            moved = r.backward.scale(moved, Float32(-1))
        if v[2] >= 0 and s.code != _CHEBYSHEV:  # (chebyshev's only choose the coordinates that count)
            moved = r.backward.mul(moved, v[2])
        _give_side(r, s, side, moved)
    if r.wants(s.at[2]):
        # (a table with itself holds each pair twice)
        r.give(s.at[2], r.backward.scale(made[2], Float32(0.5) if s.same else Float32(1.0)))


def _slopes(mut p: RuleProgram, s: _Pairs, a: Int, b: Int, w: Int, g: Int, y: Int, take: List[Bool]) raises -> List[Int]:
    """One number a pair and a coordinate: the gradient of a, that of b with the opposite sign (jensenshannon's: its own), both
    before the weights w of the coordinates, and that of w; -1 (or another's) for one `take` does not ask."""
    if s.code == _HAVERSINE:
        return _great_circle(p, a, b, g, y, take)
    if s.code == _JENSENSHANNON:
        return _divergence(p, s, a, b, g, y, take)
    var t = p.sub(a, b)
    if s.code == _CHI2:
        # (x - y)^2 / (x + y): r (2 - r) and -r (2 + r), r = (x - y) / (x + y); 1 and 1 where both are 0
        var both = p.add(a, b)
        var none = p.compare(RULE_EQ, both, p.number(both, Float32(0)))
        var ratio = p.div(t, _safe(p, both))
        var two = p.number(ratio, Float32(2))
        var one = p.number(ratio, Float32(1))
        var da = -1
        var db = -1
        if take[0]:
            da = p.mul(g, p.pick(none, one, p.mul(ratio, p.sub(two, ratio))))
        if take[1]:
            db = p.mul(g, p.pick(none, p.number(ratio, Float32(-1)), p.mul(ratio, p.add(two, ratio))))
        return [da, db, -1]
    var sign = p.sign(t)
    if s.code == _CITYBLOCK:
        var pull = p.mul(g, sign)
        return [pull, pull, p.mul(g, p.abs(t)) if take[2] else -1]
    var size = p.abs(t)
    if s.code == _CANBERRA or s.code == _BRAYCURTIS:
        # (|x - y| - c |x + y| or c (|x| + |y|)) under a divisor of its own: the coordinate's, or the pair's
        var pulled: Int
        var turn_a: Int
        var turn_b: Int
        var by_w = -1
        if s.code == _CANBERRA:
            var both = _safe(p, p.add(p.abs(a), p.abs(b)))
            var term = p.div(size, both)
            pulled = p.div(g, both)
            turn_a = p.mul(term, p.sign(a))
            turn_b = p.mul(term, p.sign(b))
            if take[2]:
                by_w = p.mul(g, term)
        else:
            var both = p.add(a, b)
            var wide = p.abs(both)
            pulled = p.div(g, _safe(p, _total(p, wide, w, [p.rank(wide) - 1])))
            turn_a = p.mul(y, p.sign(both))
            turn_b = turn_a
            if take[2]:
                by_w = p.mul(pulled, p.sub(size, p.mul(y, wide)))
        var da = -1
        var db = -1
        if take[0]:
            da = p.mul(pulled, p.sub(sign, turn_a))
        if take[1]:
            db = p.mul(pulled, p.add(sign, turn_b))
        return [da, db, by_w]
    var slope = p.mul(g, sign)
    var by_w = -1
    if s.code == _CHEBYSHEV:
        slope = p.mul(slope, _greatest(p, size, w, s.back))
    else:
        # a coordinate of 0 (sign 0) never meets the power's infinity at 0 below p = 1
        var ratio = _safe(p, size) if s.order < 1.0 else size
        if s.code == _MINKOWSKI:
            ratio = p.div(ratio, _safe(p, y))
        var raised = p.power(ratio, Float32(s.order - 1.0))
        slope = p.mul(slope, raised)
        if s.code == _POWERS:
            slope = p.scale(slope, Float32(s.order))
        elif take[2]:
            by_w = p.scale(p.mul(p.mul(g, y), p.mul(ratio, raised)), Float32(1.0 / s.order))
    return [slope, slope, by_w]


def _greatest(mut p: RuleProgram, size: Int, w: Int, back: Int) raises -> Int:
    """1.0 for each coordinate that is the greatest among those whose weight is above 0, every one of a tie (torch.cdist's
    p = inf: src/autograd/PROVENANCE.md); 0 for the others, and for all where no weight is above 0."""
    if w < 0:
        return p.compare(RULE_EQ, size, p.largest(size, [p.rank(size) + back]))
    var counts = p.compare(RULE_GT, w, p.number(w, Float32(0)))
    var among = p.pick(counts, size, p.number(size, Float32(-1)))
    var at = p.compare(RULE_EQ, among, p.largest(among, [p.rank(among) + back]))
    return p.mul(at, counts)


def _divergence(mut p: RuleProgram, s: _Pairs, a: Int, b: Int, g: Int, y: Int, take: List[Bool]) raises -> List[Int]:
    """jensenshannon: d(D^2 L) / dp = log(p / m) / 2, p = x / sum x, L the logarithm of the base."""
    var sa = _along(p, a, s.back)
    var sb = _along(p, b, s.back)
    var pa = p.div(a, sa)
    var pb = p.div(b, sb)
    var middle = p.scale(p.add(pa, pb), Float32(0.5))
    var pulled = p.div(p.scale(g, Float32(0.25 / s.order)), _safe(p, y))
    var made = List[Int]()
    for side in range(2):  # small-loop(the two sides)
        if not take[side]:
            made.append(-1)
            continue
        var share = pa if side == 0 else pb
        var rise = p._unary(_LOG, p.div(share, middle))
        var mean = _along(p, p.mul(share, rise), s.back)
        var centred = p.div(p.sub(rise, mean), sa if side == 0 else sb)
        made.append(p.mul(pulled, centred))
    made.append(-1)
    return made^


def _great_circle(mut p: RuleProgram, a: Int, b: Int, g: Int, y: Int, take: List[Bool]) raises -> List[Int]:
    """haversine, of (latitude, longitude) in radians."""
    var lat_a = p.narrow(a, -1, 0, 1)
    var lat_b = p.narrow(b, -1, 0, 1)
    var turn = p.sub(p.narrow(a, -1, 1, 1), p.narrow(b, -1, 1, 1))
    var rise = p._unary(_SIN, p.sub(lat_a, lat_b))
    var half = p._unary(_SIN, p.scale(turn, Float32(0.5)))
    var part = p.scale(p.mul(half, half), Float32(2))
    var cos_a = p._unary(_COS, lat_a)
    var cos_b = p._unary(_COS, lat_b)
    var pulled = p.div(g, _safe(p, p._unary(_SIN, y)))
    var around = p.mul(pulled, p.mul(p.mul(cos_a, cos_b), p._unary(_SIN, turn)))
    var da = -1
    var db = -1
    if take[0]:
        var first = p.sub(rise, p.mul(p.mul(p._unary(_SIN, lat_a), cos_b), part))
        da = p.join([p.mul(pulled, first), around], -1)
    if take[1]:
        var second = p.add(rise, p.mul(p.mul(p._unary(_SIN, lat_b), cos_a), part))
        db = p.join([p.mul(pulled, second), around], -1)
    return [da, db, -1]


def _edges(mut p: RuleProgram, s: _Pairs, x: Int, y: Int, mut lines: List[Int]) raises:
    """Lines of the guard, above 0 where a coordinate leaves a distance of `has_edges` without a derivative. Of a table none is
    a number a pair and a coordinate: every row of x meets every row of y, so a column decides."""
    if s.table and s.same and s.x_dims[0] < 2:
        return  # (one row with itself: no pair)
    if s.code == _JENSENSHANNON:
        # an entry of 0
        lines.append(_line_where(p, RULE_EQ, x, Float32(0)))
        if not s.same:
            lines.append(_line_where(p, RULE_EQ, y, Float32(0)))
        return
    if s.code == _CANBERRA:
        # a coordinate of 0 in both points: in two rows, or in one of each side
        var in_x = p.compare(RULE_EQ, x, p.number(x, Float32(0)))
        if s.table:
            in_x = p.sum(in_x, [0])
        if s.same:
            lines.append(_line_where(p, RULE_GT, in_x, Float32(1)))
            return
        var in_y = p.compare(RULE_EQ, y, p.number(y, Float32(0)))
        if s.table:
            in_y = p.sum(in_y, [0])
        lines.append(p.line(p.mul(in_x, in_y)))
        return
    # an order below 1: a coordinate equal in both points, whose slope is infinite where another coordinate differs. Two
    # equal points are a corner like any other distance's (along every line through it D is c |t|) and are served
    if not s.table:
        var apart = p.sub(x, y)
        var none = p.number(apart, Float32(0))
        var equal = p.compare(RULE_EQ, apart, none)
        if s.code == _MINKOWSKI:  # (the power itself, sum |T|^p, has an infinite slope at equal points too)
            equal = p.mul(equal, p.largest(p.compare(RULE_NE, apart, none), [p.rank(apart) + s.back]))
        lines.append(p.line(equal))
        return
    # of a table the share of the coordinates that differ, the library's own distance `hamming`: 0 for two equal points
    # (a table with itself: its diagonal), 1 where every one differs
    var members = rule_mark(String("XA"), 0) + ", " + rule_mark(String("XB"), 1) + ", \"metric\": \"hamming\""
    var share = p.call(String("spatial.distance.cdist"), [x, y], members, [s.x_dims[0], s.y_dims[0]])
    lines.append(p.mul(_line_where(p, RULE_LT, share, Float32(1)), _line_where(p, RULE_GT, share, Float32(0))))


def _flat_rows(mut p: RuleProgram, x: Int, centred: Bool) raises -> Int:
    """A line, 1.0 for each row of x that is zero (`centred`: constant)."""
    var last = p.rank(x) - 1
    var width = p.largest(x, [last])
    var down = p.largest(p.scale(x, Float32(-1)), [last])
    if centred:
        width = p.add(width, down)
        return _line_where(p, RULE_EQ, width, Float32(0))
    var top = p.pick(p.compare(RULE_GT, width, down), width, down)
    return _line_where(p, RULE_EQ, top, Float32(0))


def _refuse_pairs(call: RuleCall, mut r: RuleBuild, s: _Pairs) raises:
    """The guard of a distance. (Two equal points are served: module note, TWO EQUAL POINTS.)"""
    var lines = List[Int]()
    var words = String("an answer is not a finite number")
    if s.code == _HAVERSINE:
        lines.append(_line_where(r.guard, RULE_GE, r.n, _OPPOSITE))
        words += ", or two points are opposite, where their distance has no derivative"
    if not (s.is_angle() or s.has_edges()):
        _refuse_lines(r, lines^, words)
        return
    var ids = r.guard.output(r.n, 0, [s.x_dims[0]]) if s.chosen >= 0 else -1
    var v = s.read_in(call, r.guard, s.at, ids)
    if s.is_angle():
        var centred = s.code == _CORRELATION
        lines.append(_flat_rows(r.guard, v[0], centred))
        if not s.same:
            lines.append(_flat_rows(r.guard, v[1], centred))
        words = String("a row is constant (or an answer is not a finite number), where the correlation has no derivative")
        if not centred:
            words = String("a row is zero (or an answer is not a finite number), where its angle has no derivative")
    else:
        _edges(r.guard, s, v[0], v[1], lines)
        if s.code == _CANBERRA:
            words += ", or a coordinate is 0 in both points, where the distance jumps"
        elif s.code == _JENSENSHANNON:
            words += ", or an entry is 0, where the divergence has an infinite derivative"
        else:
            words += ", or a coordinate is equal in both points, where an order below 1 has an infinite derivative"
    _refuse_lines(r, lines^, words)


def _with_itself(mut p: RuleProgram, g: Int, diagonal: Bool) raises -> Int:
    """The gradient of a table of rows with themselves as that of its symmetric pairs: G + G', nothing on the diagonal of a
    distance, which is constant."""
    var both = p.add(g, p.transpose(g))
    if diagonal:
        return both
    return p.mul(both, p.pattern(p.dim(g, 0), RULE_NE))


def _given_arrays(call: RuleCall, names: List[String]) -> Bool:
    """Every array argument of the node is one of `names`."""
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        var known = False
        for j in range(len(names)):  # small-loop(the arguments a rule reads)
            known = known or names[j] == call.array_keys[k]
        if not known:
            return False
    return True


def _tables(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """cdist, pdist, distance_matrix, pairwise_distances (one block of its chunked form too) and the named tables."""
    var name = call.name.copy()
    var x_name = String("X")
    var y_name = String("Y")
    var code: Int
    if name == "spatial.distance.cdist":
        x_name = String("XA")
        y_name = String("XB")
    elif name == "spatial.distance_matrix":
        x_name = String("x")
        y_name = String("y")
    if name == "spatial.distance_matrix":
        code = _MINKOWSKI
    elif name == "metrics.euclidean_distances":
        code = _SQEUCLIDEAN if call.truth("squared", False) else _EUCLIDEAN
    elif name == "metrics.nan_euclidean_distances":
        code = _NAN_SQEUCLIDEAN if call.truth("squared", False) else _NAN_EUCLIDEAN
    elif name.startswith("metrics.pairwise."):
        var word = _last(name)
        code = _distance(String(word[byte=:word.byte_length() - 10]))  # (manhattan, cosine, haversine _distances)
    else:
        code = _distance(call.text("metric", String("euclidean")).lower())
    var known: List[String] = [
        x_name.copy(), y_name.copy(), String("w"), String("V"), String("VI"), String("X_norm_squared"),
        String("Y_norm_squared"),
    ]
    if not _given_arrays(call, known) or r.wants(call.array("X_norm_squared")) or r.wants(call.array("Y_norm_squared")):
        return False
    var x = call.array(x_name)
    var y = call.array(y_name)
    if x < 0 or call.in_shapes[x].ndim != 2 or (y >= 0 and call.in_shapes[y].ndim != 2):
        return False
    var condensed = name == "spatial.distance.pdist"
    if call.out_shape.count() < 1:
        return False
    if not condensed and (call.out_shape.ndim != 2 or call.out_shape.d[0] != call.in_shapes[x].d[0]):
        return False  # (a block of pairwise_distances_chunked that holds part of the rows)
    if code == _GIVEN:
        # the distances are X itself; Y's length is all that is read of it
        if r.wants(y):
            return False
        r.give(x, r.gradient())
        return True
    var y_dims = call.in_shapes[y].dims() if y >= 0 else List[Int]()
    var s = _Pairs(code, x, y, call.in_shapes[x].dims(), y_dims, True)
    s.at[2] = call.array("w")
    s.at[3] = call.array("V")
    s.at[4] = call.array("VI")
    if code == _MINKOWSKI:
        s.set_order(call.real("p", 2.0))
    elif code == _NAN_EUCLIDEAN or code == _NAN_SQEUCLIDEAN:
        s.order = 0.0
        s.order = call.real("missing_values", s.order / s.order)  # (0 / 0: a NaN marks what is missing)
    elif code == _JENSENSHANNON:
        s.order = 1.0
    if not s.serves(r):
        return False
    var held = s.keep(r)
    var answer = r.keep_answer() if s.reads_answer() else -1
    var g = r.gradient()
    if condensed:
        var m = call.in_shapes[x].d[0]
        g = _square(r.backward, g, m)
        if answer >= 0:
            answer = _square(r.backward, answer, m)
    elif s.same:
        g = _with_itself(r.backward, g, False)
    _give_pairs(call, r, s, held, g, answer)
    _refuse_pairs(call, r, s)
    return True


def _square(mut p: RuleProgram, v: Int, m: Int) raises -> Int:
    """The symmetric matrix of a condensed vector, by the library's own squareform."""
    return p.call(String("spatial.distance.squareform"), [v], rule_mark(String("X"), 0), [m, m])


def _nearest(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """pairwise_distances_argmin_min: the distance of each row to the row it is nearest to, rows with rows: the rows the call's
    own indices name (of rows equally near, the one named)."""
    var by_rows = call.whole("axis", 1) == 0
    var x = call.array(String("Y") if by_rows else String("X"))
    var y = call.array(String("X") if by_rows else String("Y"))
    var known: List[String] = [String("X"), String("Y"), String("w"), String("V"), String("VI")]
    if call.output != 1 or x < 0 or y < 0 or not _given_arrays(call, known) or call.at("metric_kwargs") >= 0:
        return False
    if call.in_shapes[x].ndim != 2 or call.in_shapes[y].ndim != 2 or x == y:
        return False  # (x == y: a row is nearest to itself, every distance is 0)
    var code = _distance(call.text("metric", String("euclidean")))
    var s = _Pairs(code, x, y, call.in_shapes[x].dims(), call.in_shapes[y].dims(), False)
    s.at[2] = call.array("w")
    s.at[3] = call.array("V")
    s.at[4] = call.array("VI")
    if s.code == _MINKOWSKI:
        s.set_order(2.0)
    elif s.code == _NAN_EUCLIDEAN:
        s.order = 0.0
        s.order = s.order / s.order
    if not s.serves(r):
        return False
    var m = s.x_dims[0]
    var held = s.keep(r)
    # where each nearest row is: the call's first output, whole numbers (no second run)
    var place = r.forward.output(r.n, 0, [m])
    r.forward.answer(place)
    r.saved.append(len(r.forward.p.outs) - 1)
    s.chosen = r.backward.input(r.forward.shapes[place], True)
    var answer = r.keep_answer() if s.reads_answer() else -1
    var g = r.gradient()
    g = r.backward.reshape(g, [m, 1])
    if answer >= 0:
        answer = r.backward.reshape(answer, [m, 1])
    _give_pairs(call, r, s, held, g, answer)
    _refuse_pairs(call, r, s)
    return True


def _kernels(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """scikit-learn's kernels of every row of X with every row of Y."""
    var word = call.text("metric", String("linear"))
    if call.name != "metrics.pairwise_kernels":
        var full = _last(call.name)
        if full == "cosine_similarity":
            word = String("cosine")
        else:
            word = String(full[byte=:full.byte_length() - 7])
    var x = call.array("X")
    var y = call.array("Y")
    if x < 0 or len(call.array_keys) != (2 if y >= 0 else 1) or call.in_shapes[x].ndim != 2:
        return False
    if y >= 0 and call.in_shapes[y].ndim != 2:
        return False
    if word == "precomputed":
        if r.wants(y):
            return False
        r.give(x, r.gradient())
        return True
    var code = _NONE
    if word == "rbf":
        code = _SQEUCLIDEAN
    elif word == "laplacian":
        code = _CITYBLOCK
    elif word == "chi2" or word == "additive_chi2":
        code = _CHI2
    elif word == "cosine":
        code = _SIMILARITY
    var y_dims = call.in_shapes[y].dims() if y >= 0 else List[Int]()
    var s = _Pairs(code, x, y, call.in_shapes[x].dims(), y_dims, True)
    var d = s.x_dims[1]
    var gamma = call.real("gamma", 1.0 if word == "chi2" else 1.0 / Float64(d))
    if code != _NONE:
        var held = s.keep(r)
        var plain = word == "additive_chi2"
        var answer = r.keep_answer() if not plain else -1
        var g = r.gradient()
        if plain:
            g = r.backward.scale(g, Float32(-1))
        elif word != "cosine":
            g = r.backward.scale(r.backward.mul(g, answer), Float32(-gamma))  # exp(-gamma D): -gamma K dD
        if s.same:
            g = _with_itself(r.backward, g, False)
        _give_pairs(call, r, s, held, g, answer if word == "cosine" else -1)
        _refuse_pairs(call, r, s)
        return True
    if word != "linear" and word != "polynomial" and word != "poly" and word != "sigmoid":
        return False
    # a function of the inner product: its slope there, then one product a side
    var held = s.keep(r)
    var answer = r.keep_answer() if word == "sigmoid" else -1
    var g = r.gradient()
    var v = s.read_in(call, r.backward, held, -1)
    var weight = g
    if word == "sigmoid":
        var slope = _one_less(r.backward, r.backward.mul(answer, answer))
        weight = r.backward.scale(r.backward.mul(g, slope), Float32(gamma))
    elif word != "linear":
        var degree = call.real("degree", 3.0)
        var coef0 = call.real("coef0", 1.0)
        if degree >= 2.0:
            # the kernel of one degree less
            var args: List[Int] = [v[0]]
            var members = rule_mark(String("X"), 0)
            if not s.same:
                args.append(v[1])
                members += ", " + rule_mark(String("Y"), 1)
            members += (", \"degree\": " + json_float_text(degree - 1.0) + ", \"gamma\": " + json_float_text(gamma)
                        + ", \"coef0\": " + json_float_text(coef0))
            var less = r.backward.call(String("metrics.pairwise.polynomial_kernel"), args, members,
                                       [s.x_dims[0], s.y_dims[0]])
            weight = r.backward.mul(g, less)
        elif degree > 1.0:
            var cross = r.backward.scale(r.backward.matmul(v[0], r.backward.transpose(v[1])), Float32(gamma))
            var base = r.backward.add(cross, r.backward.number(cross, Float32(coef0)))
            weight = r.backward.mul(g, r.backward.power(base, Float32(degree - 1.0)))
        weight = r.backward.scale(weight, Float32(degree * gamma))
    if s.same:
        weight = _with_itself(r.backward, weight, True)
    if r.wants(x):
        r.give(x, r.backward.matmul(weight, v[1]))
    if not s.same and r.wants(y):
        r.give(y, r.backward.matmul(r.backward.transpose(weight), v[0]))
    r.refuse_answer(False, String("a kernel value is not a finite number"))
    return True


def _paired(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """paired_distances and its three named forms: row i of X with row i of Y. Its cosine, half the squared distance of the
    unit rows, is 1 less their cosine."""
    var word = _last(call.name)
    if word == "paired_distances":
        word = call.text("metric", String("euclidean"))
    else:
        var named = String(word[byte=7:word.byte_length() - 10])  # a slice of word is copied before it is assigned back
        word = named^
    var x = call.array("X")
    var y = call.array("Y")
    if x < 0 or y < 0 or len(call.array_keys) != 2 or call.in_shapes[x].ndim != 2:
        return False
    return _rows_with_rows(call, r, _distance(word), x, y, call.in_shapes[x].d[0], call.in_shapes[x].d[1], -1, -1, -1)


def _vectors(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """scipy.spatial.distance's functions of two vectors."""
    var u = call.array("u")
    var v = call.array("v")
    var known: List[String] = [String("u"), String("v"), String("w"), String("V"), String("VI")]
    if u < 0 or v < 0 or not _given_arrays(call, known):
        return False
    var code = _distance(_last(call.name))
    if code == _CORRELATION and call.named("centered") and not call.truth("centered", False):
        code = _COSINE
    return _rows_with_rows(call, r, code, u, v, 1, call.in_shapes[u].count(), call.array("w"), call.array("V"),
                           call.array("VI"))


def _rows_with_rows(call: RuleCall, mut r: RuleBuild, code: Int, x: Int, y: Int, m: Int, d: Int, w: Int, v: Int,
                    vi: Int) raises -> Bool:
    """The distance of row i of x and row i of y, both (m, d)."""
    if d < 1 or call.in_shapes[x].count() != m * d or call.in_shapes[y].count() != m * d or call.out_shape.count() != m:
        return False
    var s = _Pairs(code, x, y, [m, d], [m, d], False)
    s.at[2] = w
    s.at[3] = v
    s.at[4] = vi
    if code == _MINKOWSKI:
        s.set_order(call.real("p", 2.0))
    if not s.serves(r):
        return False
    var held = s.keep(r)
    var answer = r.keep_answer() if s.reads_answer() else -1
    var g = r.gradient()
    g = r.backward.reshape(g, [m, 1])
    if answer >= 0:
        answer = r.backward.reshape(answer, [m, 1])
    _give_pairs(call, r, s, held, g, answer)
    _refuse_pairs(call, r, s)
    return True


def _broadcast_rows(call: RuleCall, mut r: RuleBuild, s: _Pairs) raises -> Bool:
    """A distance along one axis of two arrays, their other axes broadcast."""
    var kept = rn_broadcast(call.in_shapes[s.at[0]], call.in_shapes[s.at[1]]).dims()
    kept[len(kept) + s.back] = 1
    if ShapeN.of(kept).count() != call.out_shape.count():
        return False
    var held = s.keep(r)
    var answer = r.keep_answer() if s.reads_answer() else -1
    var g = r.gradient()
    g = r.backward.reshape(g, kept)
    if answer >= 0:
        answer = r.backward.reshape(answer, kept)
    _give_pairs(call, r, s, held, g, answer)
    _refuse_pairs(call, r, s)
    return True


def _lines(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """scipy.spatial.distance.jensenshannon of arrays of any rank."""
    var p = call.array("p")
    var q = call.array("q")
    if p < 0 or q < 0 or len(call.array_keys) != 2 or call.in_shapes[p].ndim < 1 or call.in_shapes[q].ndim < 1:
        return False
    var s = _Pairs(_JENSENSHANNON, p, q, call.in_shapes[p].dims(), call.in_shapes[q].dims(), False)
    var axis = call.whole("axis", 0)
    s.back = axis if axis < 0 else axis - max(call.in_shapes[p].ndim, call.in_shapes[q].ndim)
    # (the function refuses two ranks with an axis counted from the start)
    s.order = 1.0
    if call.at("base") >= 0:
        s.order = identical_log64(call.real("base", 1.0))
    return _broadcast_rows(call, r, s)


def _points(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """scipy.spatial.minkowski_distance and minkowski_distance_p: points along the last axis."""
    var x = call.array("x")
    var y = call.array("y")
    if x < 0 or y < 0 or len(call.array_keys) != 2 or call.in_shapes[x].ndim < 1 or call.in_shapes[y].ndim < 1:
        return False
    var code = _POWERS if call.name.endswith("_p") else _MINKOWSKI
    var s = _Pairs(code, x, y, call.in_shapes[x].dims(), call.in_shapes[y].dims(), False)
    s.set_order(call.real("p", 2.0))
    return _broadcast_rows(call, r, s)


def _squareform(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """squareform: the matrix of a vector holds each value twice; the vector of a matrix is its upper triangle, the
    entries it reads."""
    if len(call.array_keys) != 1 or call.in_shapes[0].count() < 1 or call.out_shape.count() < 1:
        return False
    var g = r.gradient()
    if call.in_shapes[0].ndim == 1:
        var both = r.backward.add(g, r.backward.transpose(g))
        var count = call.in_shapes[0].d[0]
        var members = rule_mark(String("X"), 0) + ", \"force\": \"tovector\", \"checks\": false"
        r.give(0, r.backward.call(String("spatial.distance.squareform"), [both], members, [count]))
        return True
    var m = call.in_shapes[0].d[0]
    var both = _square(r.backward, g, m)
    r.give(0, r.backward.mul(both, r.backward.pattern(m, RULE_LT)))
    return True


def _reduced(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """dist_to_rdist and rdist_to_dist, element by element: D^2, D^p or sin(D / 2)^2, and back."""
    if len(call.array_keys) != 1:
        return False
    var back = call.name == "metrics.rdist_to_dist"
    var code = _distance(call.text("metric", String("euclidean")))
    var order = 1.0
    if code == _EUCLIDEAN or code == _SEUCLIDEAN or code == _MAHALANOBIS:
        order = 2.0
    elif code == _MINKOWSKI:
        order = call.real("p", 2.0)
        if order - order != 0.0:
            return False  # (no power of an infinite order has a slope)
    if code != _HAVERSINE and order == 1.0:
        r.give(0, r.gradient())
        return True
    # both ways the slope is written in the distance D: p D^(p - 1), or sin(D) / 2
    var distance = r.keep_answer() if back else r.keep_input(0)
    var g = r.gradient()
    if not back:
        distance = r.backward.values(distance, call.in_ids[0])
    var slope: Int
    if code == _HAVERSINE:
        slope = r.backward.scale(r.backward._unary(_SIN, distance), Float32(0.5))
    elif order == 2.0:
        slope = r.backward.scale(distance, Float32(2))
    else:
        slope = r.backward.scale(r.backward.power(distance, Float32(order - 1.0)), Float32(order))
    r.give(0, r.backward.div(g, slope) if back else r.backward.mul(g, slope))
    var lines = List[Int]()
    var words = String("an answer is not a finite number")
    if back == (order > 1.0 or code == _HAVERSINE):
        # D^p with p above 1 is flat at 0, so its inverse is infinitely steep there; below 1 the other way round
        var value = r.n if back else r.guard.values(0, call.in_ids[0])
        lines.append(_line_where(r.guard, RULE_EQ, value, Float32(0)))
        words = String("a value is 0 (or an answer is not a finite number), where the derivative is infinite")
        if code == _HAVERSINE:
            lines.append(_line_where(r.guard, RULE_GE, value, _OPPOSITE))
            words += ", as at the distance of opposite points"
    _refuse_lines(r, lines^, words)
    return True


# ---------------------------------------------------------------- a table's sums over the pairs (lane w1026)
def _pair_node(mut p: RuleProgram, what: Int, metric: Int, turned: Bool, own: Int, other: Int, g: Int, held: Int, w: Int,
               below: Bool, exponent: Float32, dims: List[Int]) raises -> Int:
    """One node of the pair adjoint (autograd/pair_adjoint.mojo): `g`, `held` and `w` its G, its P and its weights, -1 for
    one it does not take; `dims` the shape it answers."""
    var args: List[Int] = [own, other]
    if g >= 0:
        args.append(g)
    if held >= 0:
        args.append(held)
    if w >= 0:
        args.append(w)
    var fs: List[Float32] = [exponent]
    return p.node(OPS_PAIR_ADJOINT, args, pair_adjoint_words(what, metric, turned, g >= 0, held >= 0, w >= 0, below), fs,
                  ShapeN.of(dims))


def _apart_table(mut r: RuleBuild, s: _Pairs, v: List[Int], given_g: Int, y: Int) raises:
    """`_apart` of a table: each side's gradient is one launch whose threads fold the other side's rows
    (autograd/pair_adjoint.mojo, which derives every slope), so the backward holds what the forward holds, one number a
    pair, where the elementwise program held one a pair AND a coordinate. `given_g` (m, n) the table's gradient, `y` (m, n)
    the distances (-1: not read). What a pair needs of all its coordinates (chebyshev's greatest, braycurtis'
    sum of |x + y|, jensenshannon's mean) is one launch more, m n threads of d terms. Every distance is symmetric, so y's
    side is x's with the points exchanged: no sign is turned after the sum. Once per node bound."""
    var m = s.x_dims[0]
    var n = s.y_dims[0]
    var d = s.x_dims[1]
    var x = v[0]
    var z = v[1]
    var w = v[2]
    var g = given_g
    var held = -1
    var metric = PAIR_CHI2
    var exponent = Float32(0)
    var below = False
    var sums: List[Int] = [-1, -1]
    var none = Float32(0)
    if s.code == _CITYBLOCK:
        metric = PAIR_CITYBLOCK
    elif s.code == _CHEBYSHEV:
        # the pair's greatest |T|: each coordinate that reaches it takes the pair's gradient
        metric = PAIR_CHEBYSHEV
        held = _pair_node(r.backward, PAIR_ADJOINT_PAIRS, metric, False, x, z, -1, -1, w, False, none, [m, n])
    elif s.code == _MINKOWSKI:
        metric = PAIR_MINKOWSKI
        held = _safe(r.backward, y)
        exponent = Float32(s.order - 1.0)
        below = s.order < 1.0
    elif s.code == _CANBERRA:
        metric = PAIR_CANBERRA
    elif s.code == _BRAYCURTIS:
        metric = PAIR_BRAYCURTIS
        var width = _pair_node(r.backward, PAIR_ADJOINT_PAIRS, metric, False, x, z, -1, -1, w, False, none, [m, n])
        g = r.backward.div(g, _safe(r.backward, width))
        held = y
    elif s.code == _JENSENSHANNON:
        # the rows over their sums; G / (4 D L) once a pair; the sum over a row's own sum after the fold
        metric = PAIR_JENSENSHANNON
        sums[0] = _along(r.backward, x, -1)
        x = r.backward.div(x, sums[0])
        if s.same:
            z = x
        else:
            sums[1] = _along(r.backward, z, -1)
            z = r.backward.div(z, sums[1])
        g = r.backward.div(r.backward.scale(g, Float32(0.25 / s.order)), _safe(r.backward, y))
    elif s.code != _CHI2:
        raise Error("RuntimeError: mojolearn: internal error in a derivative rule: no table of distance " + String(s.code))
    for side in range(1 if s.same else 2):  # small-loop(the two sides)
        if not r.wants(s.at[side]):
            continue
        var own = x if side == 0 else z
        var other = z if side == 0 else x
        var second = held
        if s.code == _JENSENSHANNON:
            second = _pair_node(r.backward, PAIR_ADJOINT_PAIRS, metric, side == 1, x, z, -1, -1, -1, False, none, [m, n])
        var moved = _pair_node(r.backward, PAIR_ADJOINT_ROWS, metric, side == 1, own, other, g, second,
                               w if s.code == _CHEBYSHEV else -1, below, exponent, [m if side == 0 else n, d])
        if s.code == _JENSENSHANNON:
            moved = r.backward.div(moved, sums[side])
        # the weights once a row, after the sum over the pairs (chebyshev's only choose the coordinates that count)
        if w >= 0 and s.code != _CHEBYSHEV:
            moved = r.backward.mul(moved, w)
        _give_side(r, s, side, moved)
    if r.wants(s.at[2]):
        var pulled = g
        if s.code == _MINKOWSKI:
            pulled = r.backward.mul(g, y)
        var terms = _pair_node(r.backward, PAIR_ADJOINT_WEIGHTS, metric, False, x, z, pulled, held, -1, below, exponent,
                               [m, d])
        var total = r.backward.sum(terms, [0])
        if s.code == _MINKOWSKI:
            total = r.backward.scale(total, Float32(1.0 / s.order))
        # (a table with itself holds each pair twice)
        r.give(s.at[2], r.backward.scale(total, Float32(0.5) if s.same else Float32(1.0)))
