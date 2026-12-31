# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY OF THE SPACE-PARTITIONING TREE'S QUERIES (lane w748, 2026-12-23; AGENTS.md "One body per operation",
"A GPU request is never silently served on the CPU"): the distance cells, the node bounds and the walks of
sklearn.neighbors' KDTree and BallTree, written once over pointers. The host column (cluster/space_tree.mojo) runs them
on its cores, one task a share of the queries; the device column (cluster/space_tree_device.mojo) runs them one thread
a query. Nothing here imports a GPU module, launches or allocates.

THE TREE'S WORDS (the same on every column):
  rows    n x d float32, the rows in the tree's order (a node holds a run of consecutive rows)
  norms   n float32 squared norms of those rows (the euclidean form; one word otherwise)
  ints    int32: [0, n) the caller's number of each row of `rows` (idx_array), then `nodes` starts, then `nodes` stops
  nodef   float32: nodes x d lows, nodes x d highs (a node's box), nodes radii, nodes largest squared norms, and for a
          BallTree nodes x d centres
  logw    n float32 logarithms of the rows' weights, in the tree's order (kernel_density with sample_weight)
Node i has the children 2 i + 1 and 2 i + 2 and is a leaf when 2 i + 1 >= nodes.

WHAT IS SEARCHED FOR IS THE BRUTE-FORCE ANSWER, BIT FOR BIT. No distance is defined here. The k nearest are found with
the cells of the device k-NN search (`inner_product_core` and `l2_exp_epilog`, `cityblock_rows`, `chebyshev_rows`,
`minkowski_rows`, `extra_metric_cell`: neighbors/impl/distance/detail/), which the host search states cell for cell
(neighbors/knn_host_predict.mojo), under its composite (distance, row) key and its insertion
(neighbors/smallk_carry.mojo). The rows within a radius are found with the radius search's comparison distance
(`rbc_cmp_dist`, `rbc_cmp_bound`, `rbc_true_dist`: neighbors/impl/ball_cover/common.mojo). The metrics those two do not
have (the boolean metrics, hamming, haversine) are `pair_distance`, pairwise_distances' body, one kernel a metric
(CELL, a compile-time code: AGENTS.md part 6). Ties are broken by the lower row number everywhere.

THE BOUNDS ARE FLOAT32 (a GPU has no float64) AND NEVER LEAVE OUT A ROW THAT COULD CHANGE THE ANSWER.
  a box   the gap of the query to the box along each feature, max(low - q, q - high, 0), folded by the SAME cores the
          cell folds its differences with (`l2_unexp_core`, `l1_core`, `linf_core`, `lp_unexp_core`) in the same order.
          A float subtraction and each of those folds is monotone, and low <= y <= high holds exactly for every row y of
          the node, so the folded gaps are at most the cell's value for every row, in float32, with no rounding to
          allow for; the farthest corner bounds it from above the same way.
  a ball  the cell's own distance c of the query to the centre and the largest such distance R of the centre to a row
          of the node: the triangle inequality with each of the three computed distances widened by its rounding.
On top of both comes `tree_slack`, a relative allowance of 2^-21 (d + 8) (eight times what a float32 fold of d terms
can lose; the minkowski power function's own error for that form), the flushed terms (`_TINY`), and for the k-NN
search's expanded euclidean cell |q|^2 + |y|^2 - 2 q.y the absolute error 2^-21 (d + 8) (|q|^2 + largest |y|^2 of the
node) of its three float32 sums. A bound equal to the worst kept distance does not leave the node out (a tie may hold a
lower row number). A metric whose triangle inequality fails (Bray-Curtis, Dice, minkowski below p = 1) has no bound:
every leaf is read, and the answer is still exact.

THE WALKS HOLD NO STACK AND NO LIST: a thread walks the implicit tree with a node number, its depth and one word of
bits (the k nearest: which child of each ancestor was taken first, the nearer one), so a device thread needs registers
only. The k best keys of a query live in the caller's k slots of the answer. A radius query writes its own run of the
answer and sorts it in place (`tree_heap_sort`: the keys are distinct, so any sort gives the one order): a device
thread cannot grow a list, so the device column walks twice (a count pass, the running sum, a fill pass:
`tree_radius_walk`); the host column walks ONCE into a list that grows (`tree_radius_walk_room`: the same walk, the
same keys). A pair count walks once for all its radii (`tree_pairs_walk`), into the query's own words.

KERNEL DENSITY, two forms of one sum (cluster/clext_trees.mojo `tree_kernel_density` chooses, the same choice on
every column):
  THE EXACT SUM (atol = rtol = 0, and every query on the scan route) is KernelDensity's own: the estimator's score
  body over the rows in the caller's order (kde/host/kde_oracle.mojo `oracle_score_samples_into`, kde/impl/neighbors/
  kernel_density.mojo `kde_score_samples_device`), in the estimator's fixed order of addition, then `tree_density_exact`
  (the weights' total, which the tree's sum is not divided by). So kernel_density(X, h, atol=0, rtol=0,
  return_log=True) is KernelDensity(bandwidth=h).fit(data, sample_weight).score_samples(X) + log(W) bit for bit.
  Served where the estimator serves the request (euclidean, manhattan, chebyshev; weights it admits); elsewhere the
  walk below with nothing cut.
  WITHIN A TOLERANCE (atol or rtol above 0, on a tree that is walked): `tree_density`. Each query walks twice in one
  fixed order (left child first, a leaf's rows ascending): first for the largest log-kernel term m, then for the sum
  of exp(term - m), folded in blocks of 32 terms, 32 blocks, 32 of those, so the sum loses a few float32 steps
  whatever the number of rows; the answer is m + log(sum) less the kernel's norm. The order is the walk's, the same
  on every column. WHAT IS LEFT OUT: a node beyond a compact kernel's support, and a node whose largest possible
  kernel value is at most atol / (W norm) + rtol K(the farthest row of the tree) (scikit-learn's bound on the answer:
  over all such nodes the sum loses less than atol + rtol times the true value). An approximation within the stated
  tolerance, as scikit-learn's is.

THE ROUTE (`tree_route_scan`): below the size at which a walk can pay, a query reads every row. THE SCAN IS THE
BRUTE-FORCE ROUTE ITSELF wherever one exists with the query's contract (cluster/clext_trees.mojo): the k nearest
under a metric of the k-NN search are that search (neighbors/seam_knn.mojo: NearestNeighbors' exact search, its
tiles and its selectors), the kernel density is the estimator's sum above. Where none exists (the k nearest under
a metric only pairwise_distances has; the rows within a radius, whose neighbours search is a ball cover that takes
one radius above zero; the pair counts) the walk's own leaf loop reads the root as one leaf (`TreeDims.scan`): the
same cells in the tree's order, no second body. The rule and its reasoning are beside the function; its threshold
is not measured (docs/plans/OPEN_WORK_0.9.2.md section G)."""
from std.memory import bitcast
from checks.numerics import ftz, identical_log, identical_sqrt
from core.classical_identical_controls.graph_controls import KNN_DIRECT_DISTANCE
from core.lse_line import lse_exp, lse_finish
from kde.impl.neighbors.kernel_density import compute_log_kernel, kde_float32_min, kde_support_distance
from neighbors.classical_distance import direct_squared_distance
from neighbors.impl.ball_cover.common import rbc_cmp_bound, rbc_cmp_dist, rbc_true_dist
from neighbors.impl.distance.detail.distance_cells import (
    chebyshev_rows, cityblock_rows, inner_product_core, l1_core, l2_unexp_core, linf_core, lp_one_over,
    lp_unexp_core, lp_unexp_epilog, minkowski_rows, pair_distance, PD_DICE, PD_HAVERSINE, PD_JACCARD,
    PD_ROGERSTANIMOTO, PD_RUSSELLRAO, PD_SOKALSNEATH, PD_YULE,
)
from neighbors.impl.distance.detail.distance_ops import (
    DIST_BRAY_CURTIS, DIST_CANBERRA, DIST_L1, DIST_L2_SQRT_EXPANDED, DIST_L2_SQRT_UNEXPANDED, DIST_LINF,
    DIST_LP_UNEXPANDED, extra_metric_cell, l2_exp_epilog, metric_is_extra,
)
from neighbors.smallk_carry import SmallkPtrKeys, smallk_carry_insert

comptime TFP = MutPointer[Float32, MutAnyOrigin]
comptime TIP = MutPointer[Int32, MutAnyOrigin]
comptime TKP = MutPointer[UInt64, MutAnyOrigin]

#: a metric code of pairwise_distances (PD_*) in the tree's metric word: TREE_METRIC_PD + PD_*; below it the k-NN
#: search's DIST_* codes. A walk's CELL is 0 for the DIST_* codes (one kernel, the k-NN search's own run-time choice
#: among them) and the metric word itself for a PD_* metric (one kernel a metric).
comptime TREE_METRIC_PD = 100
#: the minkowski distance in a periodic box (THE PERIODIC MINKOWSKI DISTANCE below; a kernel of its own; no pairwise_distances
#: code reaches it)
comptime TREE_METRIC_PERIODIC = 190

#: how a metric bounds a node
comptime TREE_FORM_L2 = 0     # euclidean: bounds in squared space
comptime TREE_FORM_L1 = 1
comptime TREE_FORM_LINF = 2
comptime TREE_FORM_LP = 3     # minkowski, p >= 1
comptime TREE_FORM_PAIR = 4   # another true metric: the distance to the ball's centre, its radius and a margin
comptime TREE_FORM_SCAN = 5   # no triangle inequality: no bound

#: the empty slot of a k-list (neighbors/knn_host_predict.mojo KNN_HOST_KEY_SENTINEL)
comptime TREE_KEY_SENTINEL = UInt64(18446744073709551615)
comptime _LOW_HALF = UInt64(4294967295)
#: 2 ** -21: eight float32 half steps; the allowances below count in it
comptime _STEP2 = Float32(4.76837158203125e-07)
#: four times the smallest normal float32: what a flushed operand and a flushed result can take from one term
comptime _TINY = Float32(4.7e-38)
comptime _F32_LARGE = Float32(3.0e38)
#: the terms of one block of the kernel density's sum
comptime _SUM_BLOCK = 32


@fieldwise_init
struct TreeDims(Copyable, Movable):
    """A tree's sizes and its metric, and the route of this call: scalars only, made once per query call (on the
    device: once per thread from the kernel's words)."""
    var n: Int
    var d: Int
    var nodes: Int
    var ball: Bool
    var form: Int
    var metric: Int
    var p: Float32
    # the route: every row read in the tree's order, the root taken as one leaf (`tree_route_scan`)
    var scan: Bool


# ---------------------------------------------------------------- the layout


@always_inline
def tree_ints_len(n: Int, nodes: Int) -> Int:
    return n + 2 * nodes


@always_inline
def tree_nodef_len(nodes: Int, d: Int, ball: Bool) -> Int:
    return 2 * nodes * d + 2 * nodes + (nodes * d if ball else 0)


@always_inline
def tree_at_start(n: Int) -> Int:
    return n


@always_inline
def tree_at_stop(n: Int, nodes: Int) -> Int:
    return n + nodes


@always_inline
def tree_at_high(nodes: Int, d: Int) -> Int:
    return nodes * d


@always_inline
def tree_at_radius(nodes: Int, d: Int) -> Int:
    return 2 * nodes * d


@always_inline
def tree_at_heavy(nodes: Int, d: Int) -> Int:
    return 2 * nodes * d + nodes


@always_inline
def tree_at_centre(nodes: Int, d: Int) -> Int:
    return 2 * nodes * d + 2 * nodes


@always_inline
def tree_is_leaf(t: TreeDims, node: Int) -> Bool:
    return t.scan or 2 * node + 1 >= t.nodes


def tree_levels(n: Int, leaf_size: Int) -> Int:
    """scikit-learn's number of levels (sklearn/neighbors/_binary_tree.pxi.tp, 1.9.1): the largest L with
    leaf_size * 2 ** (L - 1) <= n - 1, 1 when there is none."""
    var levels = 1
    var reach = min(leaf_size, n) * 2
    while reach <= n - 1:  # small-loop(log2 n: the levels)
        levels += 1
        reach *= 2
    return levels


def tree_level_rows(n: Int, level: Int) -> Int:
    """The rows of the largest node of a level: a node of m rows gives its children m // 2 and m - m // 2."""
    var m = n
    for _ in range(level):  # small-loop(log2 n: the levels above)
        m = m - m // 2
    return m


# ---------------------------------------------------------------- the metric


def space_tree_form(metric: Int) -> Int:
    """How `metric` bounds a node (TREE_FORM_*)."""
    if metric == DIST_L2_SQRT_EXPANDED:
        return TREE_FORM_L2
    if metric == DIST_L1:
        return TREE_FORM_L1
    if metric == DIST_LINF:
        return TREE_FORM_LINF
    if metric == DIST_LP_UNEXPANDED:
        return TREE_FORM_LP
    if metric == DIST_BRAY_CURTIS or metric == TREE_METRIC_PD + PD_DICE or metric == TREE_METRIC_PD + PD_YULE:
        return TREE_FORM_SCAN  # none satisfies the triangle inequality
    return TREE_FORM_PAIR


def space_tree_boolean(metric: Int) -> Bool:
    """The metrics of truth values: their cells read a row as its nonzero pattern (scikit-learn's DistanceMetric), so
    the tree holds 0 and 1: its splits and its balls' centres are then the pattern's, and its balls small."""
    var m = metric - TREE_METRIC_PD
    return (m == PD_JACCARD or m == PD_DICE or m == PD_ROGERSTANIMOTO or m == PD_RUSSELLRAO or m == PD_SOKALSNEATH
            or m == PD_YULE)


def tree_cell_of(metric: Int) -> Int:
    """The walk's compile-time CELL of a metric word (module note)."""
    return metric if metric >= TREE_METRIC_PD else 0


# WHICH CELLS A UNIT'S k-NN INTO THE CALLER'S BUFFERS COMPILES (audit w1099a): each unit that asks a tree for its k nearest
# names the metrics its estimators can ask, and compiles those walks only. A metric outside them is refused by `tree_no_cell`.
#: the k-NN search's own metrics, the walk's CELL 0 (LocalOutlierFactor, the interpolators)
comptime TREE_ASKS_SEARCH = 0
#: those and haversine
comptime TREE_ASKS_HAVERSINE = 1
#: every metric a ball tree serves (HDBSCAN, OPTICS, Isomap, LocallyLinearEmbedding)
comptime TREE_ASKS_EVERY = 2
#: the k-NN search's own metrics and the periodic distance (scipy.spatial's tree functions)
comptime TREE_ASKS_PERIODIC = 3
#: every metric a ball tree serves and yule, which has no tree of its name: its search reads every row (KNeighbors*,
#: NearestNeighbors: core/schema/neighbors.json)
comptime TREE_ASKS_NEIGHBORS = 4


def tree_cell_asked(asks: Int, cell: Int) -> Bool:
    """Whether a unit that asks `asks` (TREE_ASKS_*) compiles the walk of `cell`; read at compile time."""
    if cell == 0:
        return True
    if cell == TREE_METRIC_PERIODIC:
        return asks == TREE_ASKS_PERIODIC
    if cell == TREE_METRIC_PD + PD_HAVERSINE:
        return asks == TREE_ASKS_HAVERSINE or asks == TREE_ASKS_EVERY or asks == TREE_ASKS_NEIGHBORS
    if cell == TREE_METRIC_PD + PD_YULE:
        return asks == TREE_ASKS_NEIGHBORS
    return asks == TREE_ASKS_EVERY or asks == TREE_ASKS_NEIGHBORS


@always_inline
def tree_cover_code(t: TreeDims) -> Int:
    """The radius search's code of the tree's metric (its euclidean distance is summed directly)."""
    return DIST_L2_SQRT_UNEXPANDED if t.form == TREE_FORM_L2 else t.metric


@always_inline
def _pair[M: Int](x: TFP, xo: Int, y: TFP, yo: Int, d: Int) -> Float32:
    """pairwise_distances' body of metric M, unweighted."""
    return pair_distance[M, False](x, xo, y, yo, d, x, x, Float32(2.0), Float32(1.0), Float32(0.0), False, False)


# THE PERIODIC MINKOWSKI DISTANCE (lane w844; scipy.spatial.cKDTree's boxsize). A row holds 2 m words: its m coordinates, each in
# [0, L] of its box, then the m box lengths L (0: that coordinate is not periodic), the same in every row, so the tree's own
# boxes hold them too and nothing else is carried. A coordinate's difference is the shorter way round, min(a, L - a) with
# a = |x - y|; p is the metric's word (1, 2, infinity or another power of at least 1).

comptime _WAY_SUM = 1
comptime _WAY_ROOT = 2
comptime _WAY_MOST = 3
comptime _WAY_POWER = 4


@always_inline
def _periodic_way(p: Float32) -> Int:
    """The fold of a power, chosen once a pair, outside its loop."""
    if p == Float32(2.0):
        return _WAY_ROOT
    if p == Float32(1.0):
        return _WAY_SUM
    return _WAY_MOST if p > _F32_LARGE else _WAY_POWER


@always_inline
def _periodic_step[WAY: Int](acc: Float32, w: Float32, p: Float32) -> Float32:
    comptime if WAY == _WAY_ROOT:
        return l2_unexp_core(acc, w, Float32(0.0))
    elif WAY == _WAY_SUM:
        return l1_core(acc, w, Float32(0.0))
    elif WAY == _WAY_MOST:
        return linf_core(acc, w, Float32(0.0))
    else:
        return lp_unexp_core(acc, w, Float32(0.0), p)


@always_inline
def _periodic_end[WAY: Int](acc: Float32, p: Float32) -> Float32:
    comptime if WAY == _WAY_ROOT:
        return ftz(identical_sqrt(acc))
    elif WAY == _WAY_POWER:
        return lp_unexp_epilog(acc, lp_one_over(p))
    else:
        return acc


@always_inline
def _periodic_pair[WAY: Int, ROOTED: Bool](x: TFP, y: TFP, m: Int, p: Float32) -> Float32:
    var acc = Float32(0.0)
    for f in range(m):  # native data loop (one pair's coordinates)
        var a = abs(ftz(ftz(x.unsafe_load(f)) - ftz(y.unsafe_load(f))))
        var box = y.unsafe_load(m + f)
        if box > Float32(0.0):
            var round = ftz(box - a)
            if round < a:
                a = round if round > Float32(0.0) else Float32(0.0)
        acc = _periodic_step[WAY](acc, a, p)
    comptime if WAY == _WAY_ROOT and not ROOTED:
        return acc
    else:
        return _periodic_end[WAY](acc, p)


@always_inline
def tree_periodic_cell[ROOTED: Bool = True](x: TFP, y: TFP, m: Int, p: Float32) -> Float32:
    """The periodic distance of two rows of 2 m words; not ROOTED, the word a radius is compared with (`tree_bound`): the
    square of it at p = 2, as the open euclidean distance's."""
    var way = _periodic_way(p)
    if way == _WAY_ROOT:
        return _periodic_pair[_WAY_ROOT, ROOTED](x, y, m, p)
    if way == _WAY_SUM:
        return _periodic_pair[_WAY_SUM, ROOTED](x, y, m, p)
    if way == _WAY_MOST:
        return _periodic_pair[_WAY_MOST, ROOTED](x, y, m, p)
    return _periodic_pair[_WAY_POWER, ROOTED](x, y, m, p)


@always_inline
def _periodic_box[WAY: Int](nodef: TFP, node: Int, x: TFP, t: TreeDims, mut near: Float32, mut far: Float32):
    """The range of the periodic distances of a query row to a node's box. Every step is monotone in float32: of a row y
    of the node on the far side of a face, a = |x - y| is at least the gap to the near face and at most the reach to the
    other, so min(a, L - a) is at least the smaller of the gap and L less the reach; and it is never above the reach nor
    (past a rounding) half of L. The folds are the cell's own."""
    var m = t.d // 2
    var high = tree_at_high(t.nodes, t.d)
    var lo = Float32(0.0)
    var hi = Float32(0.0)
    for f in range(m):  # native data loop (one box's sides)
        var v = ftz(x.unsafe_load(f))
        var below = ftz(ftz(nodef.unsafe_load(node * t.d + f)) - v)
        var above = ftz(v - ftz(nodef.unsafe_load(high + node * t.d + f)))
        var gap = below if below > above else above
        var reach = abs(below) if abs(below) > abs(above) else abs(above)
        var box = nodef.unsafe_load(node * t.d + m + f)
        if box > Float32(0.0):
            var round = ftz(box + (above if below > above else below))
            if round < gap:
                gap = round
            var half = Float32(0.5) * box * (Float32(1.0) + _STEP2)
            if half < reach:
                reach = half
        if not (gap > Float32(0.0)):
            gap = Float32(0.0)
        lo = _periodic_step[WAY](lo, gap, t.p)
        hi = _periodic_step[WAY](hi, reach, t.p)
    var s = Float32(4e-6) * Float32(m + 32)
    near = _periodic_end[WAY](lo, t.p) * (Float32(1.0) - s)
    if not (near > Float32(0.0)):
        near = Float32(0.0)
    var top = _periodic_end[WAY](hi, t.p) * (Float32(1.0) + s) + _TINY
    if top <= _F32_LARGE:
        far = top


@always_inline
def _tree_span_periodic[KNN: Bool](nodef: TFP, node: Int, x: TFP, t: TreeDims, mut near: Float32, mut far: Float32):
    """`tree_span` of the periodic distance: a KDTree's box. `near` and `far` hold [0, inf) on entry. The two are distances,
    each past its own allowance of at least 1e-4 (`_periodic_box`'s s); squared for a comparison at p = 2, the product's one
    rounding (6e-8) is far inside it, so no row's squared distance is outside them."""
    var way = _periodic_way(t.p)
    if way == _WAY_ROOT:
        _periodic_box[_WAY_ROOT](nodef, node, x, t, near, far)
        comptime if not KNN:
            near = near * near
            far = far * far
    elif way == _WAY_SUM:
        _periodic_box[_WAY_SUM](nodef, node, x, t, near, far)
    elif way == _WAY_MOST:
        _periodic_box[_WAY_MOST](nodef, node, x, t, near, far)
    else:
        _periodic_box[_WAY_POWER](nodef, node, x, t, near, far)


@always_inline
def tree_knn_cell[CELL: Int](q: TFP, i: Int, y: TFP, j: Int, t: TreeDims, qn: Float32, yn: Float32) -> Float32:
    """The k-NN search's distance of row i of `q` to row j of `y`; `qn` and `yn` their squared norms (read by the
    euclidean form only). The statements of `pinned_distance_tile_direct_kernel` and `metric_distance_kernel`."""
    comptime if CELL == TREE_METRIC_PERIODIC:
        return tree_periodic_cell(q.unsafe_offset(i * t.d), y.unsafe_offset(j * t.d), t.d // 2, t.p)
    elif CELL >= TREE_METRIC_PD:
        return _pair[CELL - TREE_METRIC_PD](q, i * t.d, y, j * t.d, t.d)
    else:
        var d = t.d
        if t.form == TREE_FORM_L2:
            comptime if KNN_DIRECT_DISTANCE:
                return ftz(identical_sqrt(direct_squared_distance(q.unsafe_offset(i * d), y.unsafe_offset(j * d), d)))
            else:
                var acc = Float32(0.0)
                for f in range(d):  # native data loop (one pair's features)
                    acc = inner_product_core(acc, ftz(q.unsafe_load(i * d + f)), ftz(y.unsafe_load(j * d + f)))
                return l2_exp_epilog(acc, qn, yn, True)
        if metric_is_extra(t.metric):
            return extra_metric_cell(q, i, y, j, d, t.metric)
        if t.metric == DIST_L1:
            return cityblock_rows[False](q, i * d, y, j * d, d, q)
        if t.metric == DIST_LINF:
            return chebyshev_rows[False](q, i * d, y, j * d, d, q)
        return minkowski_rows[False](q, i * d, y, j * d, d, t.p, q)


@always_inline
def tree_cmp_cell[CELL: Int](q: TFP, i: Int, y: TFP, j: Int, t: TreeDims) -> Float32:
    """The radius search's comparison distance of row i of `q` to row j of `y` (squared for the euclidean form, and for the
    periodic distance at p = 2)."""
    comptime if CELL == TREE_METRIC_PERIODIC:
        return tree_periodic_cell[False](q.unsafe_offset(i * t.d), y.unsafe_offset(j * t.d), t.d // 2, t.p)
    elif CELL >= TREE_METRIC_PD:
        return _pair[CELL - TREE_METRIC_PD](q, i * t.d, y, j * t.d, t.d)
    else:
        if t.form <= TREE_FORM_LP:
            return rbc_cmp_dist(q, i * t.d, y, j * t.d, t.d, tree_cover_code(t), t.p)
        return tree_knn_cell[CELL](q, i, y, j, t, Float32(0.0), Float32(0.0))


@always_inline
def tree_true[CELL: Int](t: TreeDims, v: Float32) -> Float32:
    """A comparison distance as a distance."""
    comptime if CELL == TREE_METRIC_PERIODIC:
        return _periodic_end[_WAY_ROOT](v, t.p) if _periodic_way(t.p) == _WAY_ROOT else v
    else:
        return rbc_true_dist(tree_cover_code(t), v)


@always_inline
def tree_bound[CELL: Int](t: TreeDims, r: Float32) -> Float32:
    """A radius, 0 or more, in the comparison distance's space: THE ONE RULE OF EVERY RADIUS SEARCH HERE is the squared
    distance against the squared radius, so a row at exactly r gets the same answer from a tree, the brute-force search and
    the ball cover, on every column (a root rounded to float32 may equal a radius the row lies beyond)."""
    comptime if CELL == TREE_METRIC_PERIODIC:
        return rbc_cmp_bound(DIST_L2_SQRT_UNEXPANDED if _periodic_way(t.p) == _WAY_ROOT else DIST_L1, r)
    else:
        return rbc_cmp_bound(tree_cover_code(t), r)


@always_inline
def tree_reach_cell[CELL: Int](centre: TFP, node: Int, rows: TFP, row: Int, t: TreeDims) -> Float32:
    """The distance of a row to a ball's centre, as `tree_span` reads the query's: a ball's radius is the largest."""
    comptime if CELL == TREE_METRIC_PERIODIC:
        return tree_periodic_cell(rows.unsafe_offset(row * t.d), centre.unsafe_offset(node * t.d), t.d // 2, t.p)
    elif CELL >= TREE_METRIC_PD:
        return _pair[CELL - TREE_METRIC_PD](rows, row * t.d, centre, node * t.d, t.d)
    else:
        if t.form <= TREE_FORM_LP:
            return tree_true[CELL](t, rbc_cmp_dist(rows, row * t.d, centre, node * t.d, t.d, tree_cover_code(t), t.p))
        return tree_knn_cell[CELL](rows, row, centre, node, t, Float32(0.0), Float32(0.0))


@always_inline
def tree_centre_value(low: Float32, high: Float32, truth: Bool) -> Float32:
    """A ball's centre along one feature: the middle of the node's box, and for a metric of truth values the truth
    value nearer to it (1 on a tie). Any centre is a correct one (the radius is measured from it); this one needs no
    sum over the rows, so it is the same word however the rows are divided among threads."""
    var middle = ftz(ftz(Float32(0.5) * low) + ftz(Float32(0.5) * high))
    if truth:
        return Float32(1.0) if middle >= Float32(0.5) else Float32(0.0)
    return middle


# The key of the brute-force selectors (`twiddle_in`): the unsigned order is the float order of the value, and in
# `identical` every NaN distance (an overflow's infinity less infinity) is one key after +inf, on every column.
from core.sort_key_words import float_sort_key as tree_twiddle


@always_inline
def tree_key_distance(key: UInt64) -> Float32:
    """The distance in a composite key (non-negative: only its sign bit was flipped)."""
    return bitcast[DType.float32](UInt32(key >> UInt64(32)) ^ UInt32(0x80000000))


# ---------------------------------------------------------------- the bounds


@always_inline
def tree_slack(t: TreeDims) -> Float32:
    """The relative allowance of a bound (module note)."""
    if t.form == TREE_FORM_LP:
        return Float32(4e-6) * Float32(t.d + 32)
    return _STEP2 * Float32(t.d + 8)


@always_inline
def tree_margin(t: TreeDims) -> Float32:
    """What the roundings of the three distances of a TREE_FORM_PAIR bound can add up to. The boolean metrics and
    Hamming are quotients of counts in [0, 1]; Canberra is a sum of d terms in [0, 1], each and their sum rounded.
    Haversine takes twice the arcsine of a root: near a half turn a step of 1e-6 under the root moves the angle by its
    root, 1e-3, three times over with the two factors of 2."""
    if t.metric == TREE_METRIC_PD + PD_HAVERSINE:
        return Float32(1e-2)
    var terms = Float32(t.d) if t.metric == DIST_CANBERRA else Float32(1.0)
    return Float32(4.0) * _STEP2 * Float32(t.d + 8) * terms


@always_inline
def tree_span[CELL: Int, KNN: Bool = False](nodef: TFP, node: Int, q: TFP, i: Int, t: TreeDims, mut near: Float32,
                                            mut far: Float32):
    """The range of the comparison distances of query row i to the rows a node can hold (squared for the euclidean
    form), before `tree_floor` / `tree_ceiling`'s allowance. A form without a bound, and the scan route, answer
    [0, inf). KNN: for the k nearest, whose keys are distances: the periodic distance's range is then not squared.

    WHAT A WALK KERNEL COMPILES OF IT (audit w748a; the metric is the kernel's compile-time CELL): a kernel of a
    metric only pairwise_distances has holds that metric's ball bound and nothing else (no box, no radius-search
    cell: such a metric is a BallTree's and its form is TREE_FORM_PAIR), and Dice's kernel, which has no triangle
    inequality, holds no bound at all (it reads the root as one leaf). Only the kernel of the k-NN search's metrics
    (CELL 0) holds the boxes and the four forms, chosen at run time as that search chooses its metric."""
    near = Float32(0.0)
    far = bitcast[DType.float32](UInt32(0x7F800000))
    if t.form == TREE_FORM_SCAN or t.scan:
        return
    comptime if CELL >= TREE_METRIC_PD:
        _tree_span_pair[CELL, KNN](nodef, node, q, i, t, near, far)
    else:
        _tree_span_search(nodef, node, q, i, t, near, far)


@always_inline
def _tree_span_pair[CELL: Int, KNN: Bool](nodef: TFP, node: Int, q: TFP, i: Int, t: TreeDims, mut near: Float32,
                                          mut far: Float32):
    """`tree_span` of a metric only pairwise_distances has (CELL its code): the triangle inequality on the query's
    distance to the ball's centre, its radius and the three roundings' margin. `near` and `far` hold [0, inf) on
    entry and keep it where there is no bound."""
    comptime if CELL == TREE_METRIC_PD + PD_DICE or CELL == TREE_METRIC_PD + PD_YULE:
        return  # no triangle inequality: no bound is compiled (space_tree_form: TREE_FORM_SCAN)
    elif CELL == TREE_METRIC_PERIODIC:
        if not t.ball:  # (no BallTree takes it)
            _tree_span_periodic[KNN](nodef, node, q.unsafe_offset(i * t.d), t, near, far)
    else:
        if not t.ball:
            return  # a box of such a metric has no bound (no KDTree takes one)
        var centre = nodef.unsafe_offset(tree_at_centre(t.nodes, t.d))
        var radius = nodef.unsafe_load(tree_at_radius(t.nodes, t.d) + node)
        var reach = tree_knn_cell[CELL](q, i, centre, node, t, Float32(0.0), Float32(0.0))
        var margin = tree_margin(t)
        var gap = reach - radius - margin
        near = gap if gap > Float32(0.0) else Float32(0.0)
        far = reach + radius + margin


@always_inline
def _tree_span_search(nodef: TFP, node: Int, q: TFP, i: Int, t: TreeDims, mut near: Float32, mut far: Float32):
    """`tree_span` of the k-NN search's metrics (CELL 0), the form chosen at run time: a ball by its centre and
    radius, a box by its sides. `near` and `far` hold [0, inf) on entry."""
    var d = t.d
    if t.ball:
        var centre = nodef.unsafe_offset(tree_at_centre(t.nodes, d))
        var radius = nodef.unsafe_load(tree_at_radius(t.nodes, d) + node)
        if t.form == TREE_FORM_PAIR:
            var pc = tree_knn_cell[0](q, i, centre, node, t, Float32(0.0), Float32(0.0))
            var pm = tree_margin(t)
            var pgap = pc - radius - pm
            near = pgap if pgap > Float32(0.0) else Float32(0.0)
            far = pc + radius + pm
            return
        var s = Float32(2.0) * tree_slack(t)
        var c = tree_true[0](t, rbc_cmp_dist(q, i * d, centre, node * d, d, tree_cover_code(t), t.p))
        var inner = c * (Float32(1.0) - s) - radius * (Float32(1.0) + s)
        if not (inner > Float32(0.0)):
            inner = Float32(0.0)
        var outer = (c + radius) * (Float32(1.0) + s) + _TINY
        if t.form == TREE_FORM_L2:
            near = inner * inner * (Float32(1.0) - s)
            far = outer * outer * (Float32(1.0) + s)
        else:
            near = inner
            far = outer
        return
    var high = tree_at_high(t.nodes, d)
    var lo = Float32(0.0)
    var hi = Float32(0.0)
    var zero = Float32(0.0)
    for j in range(d):  # native data loop (one box's sides)
        var x = ftz(q.unsafe_load(i * d + j))
        var below = ftz(ftz(nodef.unsafe_load(node * d + j)) - x)
        var above = ftz(x - ftz(nodef.unsafe_load(high + node * d + j)))
        var gap = below if below > above else above
        if not (gap > zero):
            gap = zero
        var reach = abs(below) if abs(below) > abs(above) else abs(above)
        if t.form == TREE_FORM_L2:
            lo = l2_unexp_core(lo, gap, zero)
            hi = l2_unexp_core(hi, reach, zero)
        elif t.form == TREE_FORM_L1:
            lo = l1_core(lo, gap, zero)
            hi = l1_core(hi, reach, zero)
        elif t.form == TREE_FORM_LINF:
            lo = linf_core(lo, gap, zero)
            hi = linf_core(hi, reach, zero)
        else:
            lo = lp_unexp_core(lo, gap, zero, t.p)
            hi = lp_unexp_core(hi, reach, zero, t.p)
    if t.form == TREE_FORM_LP:
        var over = lp_one_over(t.p)
        lo = lp_unexp_epilog(lo, over)
        hi = lp_unexp_epilog(hi, over)
    near = lo
    far = hi


@always_inline
def tree_floor(t: TreeDims, near: Float32) -> Float32:
    """A number no comparison distance of a row of the node is below (`near` from `tree_span`)."""
    if t.form >= TREE_FORM_PAIR:
        return near
    var low = near * (Float32(1.0) - tree_slack(t)) - _TINY * Float32(t.d + 2)
    if not (low > Float32(0.0)):  # also a NaN (infinity less infinity): no bound
        return Float32(0.0)
    return low


@always_inline
def tree_ceiling(t: TreeDims, far: Float32) -> Float32:
    """A number no comparison distance of a row of the node is above; infinity when the float32 sum may have
    overflowed."""
    if t.form >= TREE_FORM_PAIR:
        return far
    var high = far * (Float32(1.0) + tree_slack(t)) + _TINY * Float32(t.d + 2)
    if not (high <= _F32_LARGE):
        return bitcast[DType.float32](UInt32(0x7F800000))
    return high


@always_inline
def tree_knn_floor(t: TreeDims, near: Float32, qn: Float32, heavy: Float32) -> Float32:
    """A number no k-NN distance computed for a row of the node is below. The euclidean cell computes
    |q|^2 + |y|^2 - 2 q.y in float32: each of the three sums is off by at most (d + 4) half steps of its terms'
    magnitudes, and |2 q.y| <= |q|^2 + |y|^2, so the squared distance is off by less than
    2^-21 (d + 8) (|q|^2 + |y|^2) (module note); the other forms' folds are monotone."""
    var low = tree_floor(t, near)
    if t.form != TREE_FORM_L2:
        return low
    low = low - _STEP2 * Float32(t.d + 8) * (qn + heavy)
    if not (low > Float32(0.0)):
        return Float32(0.0)
    return ftz(identical_sqrt(low)) * Float32(0.999996)


# ---------------------------------------------------------------- the k nearest


@always_inline
def tree_knn_walk[CELL: Int, OTHERS: Bool](rows: TFP, norms: TFP, nodef: TFP, ints: TIP, q: TFP, i: Int, qn: Float32,
                                           t: TreeDims, keys: TKP, k: Int):
    """Query row i's k smallest (distance, row number) keys, ascending, into `keys[0 .. k)` (this query's own slots).
    The nearer child of a node is walked first; a child is entered only while its floor is not above the k-th key.

    OTHERS (lane w749b; a compile-time word, so the form without it compiles no compare): the queries are the
    tree's own rows in the caller's order (query i IS the row the caller numbers i), and a row is left out of its
    own neighbours: scikit-learn's kneighbors with X not given. The leaf loop skips the one row whose caller number
    is i; nothing else of the walk changes, so the k keys are the k smallest of the other rows in the same
    (distance, row number) order (what a query of k + 1 with the row's own entry dropped gives)."""
    var best = SmallkPtrKeys(keys.unsafe_origin_cast[MutUntrackedOrigin]())
    for s in range(k):  # small-loop(k, once per query)
        best.set_key(s, TREE_KEY_SENTINEL)
    var d = t.d
    var euclid = t.form == TREE_FORM_L2
    var at_start = tree_at_start(t.n)
    var at_stop = tree_at_stop(t.n, t.nodes)
    var at_heavy = tree_at_heavy(t.nodes, d)
    var node = 0
    var depth = 0
    var flips = UInt64(0)
    var down = True
    var near = Float32(0.0)
    var far = Float32(0.0)
    while True:  # the walk: until the root is left
        if down:
            if tree_is_leaf(t, node):
                var a = 0
                var b = t.n
                if not t.scan:
                    a = Int(ints.unsafe_load(at_start + node))
                    b = Int(ints.unsafe_load(at_stop + node))
                for col in range(a, b):  # native data loop (one leaf's rows)
                    comptime if OTHERS:
                        if Int(ints.unsafe_load(col)) == i:
                            continue  # the query's own row
                    var yn = norms.unsafe_load(col) if euclid else Float32(0.0)
                    var v = tree_knn_cell[CELL](q, i, rows, col, t, qn, yn)
                    smallk_carry_insert(
                        best, (UInt64(tree_twiddle(v)) << UInt64(32)) | UInt64(UInt32(ints.unsafe_load(col))), k)
                down = False
                continue
            var left = 2 * node + 1
            tree_span[CELL, True](nodef, left, q, i, t, near, far)
            var fl = tree_knn_floor(t, near, qn, nodef.unsafe_load(at_heavy + left))
            tree_span[CELL, True](nodef, left + 1, q, i, t, near, far)
            var fr = tree_knn_floor(t, near, qn, nodef.unsafe_load(at_heavy + left + 1))
            var right_first = fr < fl
            var nearer = fr if right_first else fl
            # the farther child's floor is at least the nearer one's: when the nearer is out, both are
            if tree_twiddle(nearer) > UInt32(best.key(k - 1) >> UInt64(32)):
                down = False
                continue
            var bit = UInt64(1) << UInt64(depth)
            flips = (flips | bit) if right_first else (flips & ~bit)
            node = left + 1 if right_first else left
            depth += 1
            continue
        if node == 0:
            break
        var is_right = (node & 1) == 0
        var first_was_right = ((flips >> UInt64(depth - 1)) & UInt64(1)) != 0
        if is_right == first_was_right:
            # this was the first child of its parent: its sibling is still to be judged, against the keys kept now
            var sibling = node - 1 if is_right else node + 1
            tree_span[CELL, True](nodef, sibling, q, i, t, near, far)
            var fs = tree_knn_floor(t, near, qn, nodef.unsafe_load(at_heavy + sibling))
            if not (tree_twiddle(fs) > UInt32(best.key(k - 1) >> UInt64(32))):
                node = sibling
                down = True
                continue
        node = (node - 1) >> 1
        depth -= 1


@always_inline
def tree_next(node: Int) -> Int:
    """The node after a node's whole subtree in the left-first order; 0 when the walk is over."""
    var at = node
    while at != 0 and (at & 1) == 0:  # small-loop(the levels climbed: a right child's parent is done too)
        at = (at - 1) >> 1
    if at == 0:
        return 0
    return at + 1


# ---------------------------------------------------------------- within a radius


@always_inline
def tree_heap_sort(keys: TKP, base: Int, count: Int):
    """`keys[base .. base + count)` ascending, in place (a heap sort: no scratch; the keys are distinct)."""
    var start = count // 2
    var end = count
    while end > 1:  # native data loop (one query's rows, log each)
        if start > 0:
            start -= 1
        else:
            end -= 1
            var last = keys.unsafe_load(base + end)
            keys.unsafe_store(base + end, keys.unsafe_load(base))
            keys.unsafe_store(base, last)
        var root = start
        while True:  # small-loop(log of the run: one sift)
            var child = 2 * root + 1
            if child >= end:
                break
            if child + 1 < end and keys.unsafe_load(base + child) < keys.unsafe_load(base + child + 1):
                child += 1
            var top = keys.unsafe_load(base + root)
            var under = keys.unsafe_load(base + child)
            if not (top < under):
                break
            keys.unsafe_store(base + root, under)
            keys.unsafe_store(base + child, top)
            root = child


@always_inline
def tree_radius_walk[CELL: Int, COMPARED: Bool = False](
    rows: TFP, nodef: TFP, ints: TIP, q: TFP, i: Int, t: TreeDims, r: Float32, fill: Bool, want_distance: Bool,
    by_distance: Bool, hits: TKP, at: Int,
) -> Int:
    """The rows within r of query row i (inclusive); returns their count. With `fill` their keys go to
    `hits[at ..)`, this query's own run, sorted: (row number << 32 | the bits of its distance) ascending, or with
    `by_distance` (distance bits << 32 | row number). A node wholly inside is taken without reading its rows unless
    their distances are wanted. A radius below zero holds no row. The caller counted the run (the device column:
    a count pass, the running sum, this as the fill pass). COMPARED: the distances wanted are the words the radius was
    compared with (`tree_cmp_cell`: squared for the euclidean form), for a caller that compares them with more radii."""
    return _radius_walk[CELL, False, COMPARED](rows, nodef, ints, q, i, t, r, fill, want_distance, by_distance, hits, at, 0)


@always_inline
def tree_radius_walk_room[CELL: Int, COMPARED: Bool = False](
    rows: TFP, nodef: TFP, ints: TIP, q: TFP, i: Int, t: TreeDims, r: Float32, want_distance: Bool, by_distance: Bool,
    hits: TKP, at: Int, room: Int,
) -> Int:
    """`tree_radius_walk` filling a run the caller did NOT count (the host column: one walk a query into a list that
    grows): at most `room` keys are written. Returns the count of the rows within r; when it is above `room` nothing
    of `hits[at ..)` is to be read (the caller makes room and walks this query again), else the run is whole and
    sorted, the same keys the counted fill writes."""
    return _radius_walk[CELL, True, COMPARED](rows, nodef, ints, q, i, t, r, True, want_distance, by_distance, hits, at,
                                             room)


@always_inline
def _radius_walk[CELL: Int, ROOMED: Bool, COMPARED: Bool](
    rows: TFP, nodef: TFP, ints: TIP, q: TFP, i: Int, t: TreeDims, r: Float32, fill: Bool, want_distance: Bool,
    by_distance: Bool, hits: TKP, at: Int, room: Int,
) -> Int:
    """The one walk of a radius query (`tree_radius_walk`, `tree_radius_walk_room`). ROOMED and COMPARED are compile-time:
    the counted form compiles no compare with `room`, and no form asks at a row which distance is wanted."""
    if not (r >= Float32(0.0)):
        return 0
    var bound = tree_bound[CELL](t, r)
    var at_start = tree_at_start(t.n)
    var at_stop = tree_at_stop(t.n, t.nodes)
    var count = 0
    var near = Float32(0.0)
    var far = Float32(0.0)
    var node = 0
    while True:  # the walk: until no node is left
        var enter = False
        tree_span[CELL](nodef, node, q, i, t, near, far)
        if not (tree_floor(t, near) > bound):
            var a = 0
            var b = t.n
            if not t.scan:
                a = Int(ints.unsafe_load(at_start + node))
                b = Int(ints.unsafe_load(at_stop + node))
            if tree_ceiling(t, far) <= bound and not (fill and want_distance):
                var whole = fill
                comptime if ROOMED:
                    whole = fill and count + (b - a) <= room
                if whole:
                    for col in range(a, b):  # native data loop (one node's rows)
                        hits.unsafe_store(at + count + col - a, UInt64(UInt32(ints.unsafe_load(col))) << UInt64(32))
                count += b - a
            elif tree_is_leaf(t, node):
                for col in range(a, b):  # native data loop (one leaf's rows)
                    var v = tree_cmp_cell[CELL](q, i, rows, col, t)
                    if v <= bound:
                        var kept = fill
                        comptime if ROOMED:
                            kept = fill and count < room
                        if kept:
                            var row = UInt64(UInt32(ints.unsafe_load(col)))
                            var bits = UInt64(0)
                            if want_distance:
                                comptime if COMPARED:
                                    bits = UInt64(bitcast[DType.uint32](v))
                                else:
                                    bits = UInt64(bitcast[DType.uint32](tree_true[CELL](t, v)))
                            var key = (row << UInt64(32)) | bits
                            if by_distance:
                                key = (bits << UInt64(32)) | row
                            hits.unsafe_store(at + count, key)
                        count += 1
            else:
                enter = True
        if enter:
            node = 2 * node + 1
            continue
        node = tree_next(node)
        if node == 0:
            break
    var filled = fill
    comptime if ROOMED:
        filled = fill and count <= room
    if filled:
        tree_heap_sort(hits, at, count)
    return count


# ---------------------------------------------------------------- the pair counts


@always_inline
def tree_first_bound(bounds: TFP, m: Int, v: Float32) -> Int:
    """The first of the `m` ascending `bounds` that is at least `v`; m when none is."""
    var low = 0
    var high = m
    while low < high:  # small-loop(log2 m: a bisection of the caller's radii)
        var middle = (low + high) >> 1
        if bounds.unsafe_load(middle) >= v:
            high = middle
        else:
            low = middle + 1
    return low


@always_inline
def tree_pairs_walk[CELL: Int](rows: TFP, nodef: TFP, ints: TIP, q: TFP, i: Int, t: TreeDims, bounds: TFP, m: Int,
                               firsts: TIP, at: Int, stride: Int):
    """ONE walk of query row i for all m radii of a pair count (two_point_correlation). `bounds` are the radii in
    the comparison distance's space (`tree_bound`), ASCENDING, a radius that holds no row (below zero) as -1. Into
    this query's own m words `firsts[at + s * stride]`, s < m: the number of rows whose FIRST radius is s (the
    smallest radius that holds the row). The rows within radius s are then the sum of the words s' <= s: exact
    integers, so the caller's sums give the same counts as a walk a radius.

    A node's rows all have one first radius when the node's floor and its ceiling fall between the same two radii:
    it is then counted without reading a row. Otherwise it is entered; a leaf's rows are each compared with the
    radii from the node's floor up, as the radius query compares a row with its one radius. Which nodes are entered
    moves no count: a row's first radius is decided by its own distance."""
    for radius in range(m):  # small-loop(the caller's radii, once per query)
        firsts.unsafe_store(at + radius * stride, Int32(0))
    var at_start = tree_at_start(t.n)
    var at_stop = tree_at_stop(t.n, t.nodes)
    var near = Float32(0.0)
    var far = Float32(0.0)
    var node = 0
    while True:  # the walk: until no node is left
        var enter = False
        tree_span[CELL](nodef, node, q, i, t, near, far)
        # no row of the node is within a radius before `lowest`; every row is within the radii from `highest` on
        var lowest = tree_first_bound(bounds, m, tree_floor(t, near))
        if lowest < m:
            var a = 0
            var b = t.n
            if not t.scan:
                a = Int(ints.unsafe_load(at_start + node))
                b = Int(ints.unsafe_load(at_stop + node))
            var highest = tree_first_bound(bounds, m, tree_ceiling(t, far))
            if highest <= lowest:
                var whole = at + lowest * stride
                firsts.unsafe_store(whole, firsts.unsafe_load(whole) + Int32(b - a))
            elif tree_is_leaf(t, node):
                for col in range(a, b):  # native data loop (one leaf's rows)
                    var v = tree_cmp_cell[CELL](q, i, rows, col, t)
                    var s = lowest
                    while s < m and not (v <= bounds.unsafe_load(s)):  # small-loop(the radii the node lies across)
                        s += 1
                    if s < m:
                        var one = at + s * stride
                        firsts.unsafe_store(one, firsts.unsafe_load(one) + Int32(1))
            else:
                enter = True
        if enter:
            node = 2 * node + 1
            continue
        node = tree_next(node)
        if node == 0:
            break


@always_inline
def tree_hit_row(key: UInt64, by_distance: Bool) -> Int64:
    """The row number of a radius query's key."""
    return Int64(key & _LOW_HALF) if by_distance else Int64(key >> UInt64(32))


@always_inline
def tree_hit_distance(key: UInt64, by_distance: Bool) -> Float32:
    """The distance of a radius query's key."""
    return bitcast[DType.float32](UInt32(key >> UInt64(32)) if by_distance else UInt32(key & _LOW_HALF))


# ---------------------------------------------------------------- the kernel density


@always_inline
def tree_density[CELL: Int](rows: TFP, nodef: TFP, ints: TIP, logw: TFP, q: TFP, i: Int, t: TreeDims, h: Float32,
                            kernel: Int, weighted: Bool, absolute: Float32, rtol: Float32, norm: Float32,
                            return_log: Bool) -> Float32:
    """The kernel density sum at query row i, sum_r w_r K(d_r, h), or its logarithm (module note, KERNEL DENSITY).
    `absolute` is atol / (W norm factor), made once per call; `norm` the kernel's log norm."""
    var outside = kde_float32_min()  # a compact kernel's value beyond its support
    var none = bitcast[DType.float32](UInt32(0xFF800000))
    var bound = tree_bound[CELL](t, h)  # the support's edge, told as the radius search tells it (kde_support_distance)
    var at_start = tree_at_start(t.n)
    var at_stop = tree_at_stop(t.n, t.nodes)
    var near = Float32(0.0)
    var far = Float32(0.0)
    # the cut, from the farthest row the tree can hold
    var cut = absolute
    if rtol > Float32(0.0) and not t.scan:
        tree_span[CELL](nodef, 0, q, i, t, near, far)
        var farthest = tree_true[CELL](t, tree_ceiling(t, far))
        if farthest <= _F32_LARGE:
            var least = compute_log_kernel(farthest, h, kernel)
            if least != outside:
                cut = ftz(cut + ftz(rtol * lse_exp(least, Float32(0.0))))
    var log_cut = none
    if cut > Float32(0.0):
        log_cut = ftz(identical_log(cut))
    var most = none
    var s0 = Float32(0.0)
    var s1 = Float32(0.0)
    var s2 = Float32(0.0)
    var s3 = Float32(0.0)
    var c0 = 0
    var c1 = 0
    var c2 = 0
    for summing in range(2):  # small-loop(the two walks: the largest term, then the sum)
        if summing == 1 and most == none:
            break
        var node = 0
        while True:  # the walk: until no node is left
            var enter = False
            tree_span[CELL](nodef, node, q, i, t, near, far)
            var nearest = compute_log_kernel(tree_true[CELL](t, tree_floor(t, near)) * Float32(0.999999), h, kernel)
            if nearest != outside and nearest > log_cut:
                if tree_is_leaf(t, node):
                    var a = 0
                    var b = t.n
                    if not t.scan:
                        a = Int(ints.unsafe_load(at_start + node))
                        b = Int(ints.unsafe_load(at_stop + node))
                    for col in range(a, b):  # native data loop (one leaf's rows)
                        var compared = tree_cmp_cell[CELL](q, i, rows, col, t)
                        var term = compute_log_kernel(
                            kde_support_distance(tree_true[CELL](t, compared), compared, bound, h, kernel), h, kernel)
                        if term == outside:
                            continue
                        if weighted:
                            term = ftz(term + logw.unsafe_load(col))
                            if term == none:
                                continue
                        if summing == 0:
                            if term > most:
                                most = term
                            continue
                        s0 = ftz(s0 + lse_exp(term, most))
                        c0 += 1
                        if c0 == _SUM_BLOCK:
                            s1 = ftz(s1 + s0)
                            s0 = Float32(0.0)
                            c0 = 0
                            c1 += 1
                            if c1 == _SUM_BLOCK:
                                s2 = ftz(s2 + s1)
                                s1 = Float32(0.0)
                                c1 = 0
                                c2 += 1
                                if c2 == _SUM_BLOCK:
                                    s3 = ftz(s3 + s2)
                                    s2 = Float32(0.0)
                                    c2 = 0
                else:
                    enter = True
            if enter:
                node = 2 * node + 1
                continue
            node = tree_next(node)
            if node == 0:
                break
    if most == none:
        return none if return_log else Float32(0.0)
    var total = ftz(ftz(ftz(s3 + s2) + s1) + s0)
    var value = ftz(lse_finish(most, total) - norm)
    return value if return_log else lse_exp(value, Float32(0.0))


@always_inline
def tree_density_exact(score: Float32, log_total: Float32, return_log: Bool) -> Float32:
    """The tree's kernel density from KernelDensity's score of the same rows (module note, KERNEL DENSITY: the exact
    sum). The estimator's score is the logarithm of sum_r w_r K(d_r, h) less the logarithm of the weights' total W
    (the rows' number without weights) and the kernel's norm; the tree's sum is not divided by W, so its logarithm
    is the score plus `log_total` = ftz(identical_log(W)), the estimator's own word for it: one rounding, the same
    on every column."""
    var value = ftz(score + log_total)
    return value if return_log else lse_exp(value, Float32(0.0))


# ---------------------------------------------------------------- the route


def tree_route_scan(n: Int, d: Int, k: Int, leaf_size: Int, levels: Int) -> Bool:
    """Whether a query reads every row (True) instead of walking the tree.

    THE COST RULE, in distance cells of d features each, integers only (so every column and every run takes the same
    route). A scan costs n cells a query. A walk reads the leaves the answer's ball overlaps and judges two boxes at
    each node on the way down to each: with m = n / leaves rows a leaf, a ball holding k rows spans about
    c = ceil((k / m) ** (1 / d)) leaves along each feature and so overlaps at most (c + 1) ** d of them (it lies
    across a leaf boundary along every feature at worst), never more than all the leaves. Each leaf read costs its m
    cells and 3 bounds at each of its `levels` ancestors (two children judged, the second one judged again on the way
    back), a bound costing about one cell. A walk's memory reads follow the tree and not the rows' order, and its
    threads leave the loop at different times, which a scan's do not: the walk is charged twice its count. So the
    tree is walked when 2 * leaves_read * (m + 3 * levels) < n, and scanned otherwise: always when the tree is one
    leaf, and in so many dimensions that the ball overlaps every leaf ((c + 1) ** d grows as 2 ** d).

    The factors 2 and 3 are reasoning, not measurements: docs/plans/OPEN_WORK_0.9.2.md section G names the A/B that
    decides them (both routes give the same answer, so the rule moves time only). The radius, pair-count and density
    queries pass k = 1: their answer's size is not known before the walk, and a walk whose nodes lie wholly inside
    the radius reads no row at all."""
    if levels <= 1 or n <= 2 * leaf_size:
        return True
    return tree_walk_cells(n, d, k, levels) >= n


def tree_walk_cells(n: Int, d: Int, k: Int, levels: Int) -> Int:
    """The cells a query of k rows is charged for a walk, 2 * leaves_read * (m + 3 * levels) (`tree_route_scan`, THE COST
    RULE); `levels` above 1."""
    var leaves = 1 << (levels - 1)
    var m = max(n // leaves, 1)
    var per_leaf = (k + m - 1) // m
    # the smallest c with c ** d >= per_leaf
    var c = 1
    while True:  # small-loop(c: at most the d-th root of k / m)
        var power = 1
        for _ in range(d):  # small-loop(d, until the power passes per_leaf)
            power *= c
            if power >= per_leaf:
                break
        if power >= per_leaf:
            break
        c += 1
    var reach = 1
    for _ in range(d):  # small-loop(d, until every leaf is read)
        reach *= c + 1
        if reach >= leaves:
            reach = leaves
            break
    return 2 * reach * (m + 3 * levels)


def tree_surface_cells(n: Int, d: Int, levels: Int) -> Int:
    """The cells a walk within a radius NOT YET KNOWN TO BE SMALL can read: a node wholly inside the radius or beyond it is not
    entered, so the leaves read lie on the ball's surface. Of `leaves` leaves, about leaves ** (1 / d) a side, a ball's 2 d
    sides cross at most 2 d * leaves / side; each costs its rows and 3 bounds at each level, as a walk's leaf does above.
    Never more than every row and every node. The side is the power of two at or below the root, so the count is not below
    the exact one. Once a launch's plan."""
    if levels <= 1:
        return n
    var deep = levels - 1
    var leaves = 1 << deep
    var crossed = min((2 * d) << (deep - deep // d), leaves)
    return min(crossed * (max(n // leaves, 1) + 3 * levels), n + 2 * leaves)
