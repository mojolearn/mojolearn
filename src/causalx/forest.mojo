# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL FOREST (Wager and Athey 2018; Athey, Tibshirani and Wager 2019; lane w1363, 2026-12-31) of the residuals y~ and t~ of
causalx/dml.mojo: trees that split where the effect of t~ on y~ differs, and an effect theta(x) from the rows that share leaves with x.

NO TREE BUILDER OF ITS OWN. Each tree is the library's DecisionTreeRegressor on the targets y~ / t~ with the weights t~^2: the weighted
squared error of a leaf's constant theta is sum t~^2 (y~ / t~ - theta)^2 = sum (y~ - theta t~)^2, so the tree's leaf is
sum t~ y~ / sum t~^2 and its best split the one that makes the sum over the two sides of (sum t~^2) theta^2 largest: the local moment's
criterion.

HONEST. A tree draws max_samples of the rows, finds its splits with one half of them and its leaves' moments with the other. The trees
stand in little bags of subforest_size that draw from one half of all rows each. Every draw is the library's stream words
(causal/folds.mojo stream_order) under random_state, a bag's and a tree's number.

THE EFFECT at x. A leaf holds the means over its rows of t~^2, t~, t~ y~ and y~; they are averaged over the trees, a tree whose leaf has no
row left out, and theta solves the two equations of a line with a free level (fit_intercept), or the one of a line through 0.

ITS ERROR, by the bootstrap of little bags: psi_b the influence of tree b on theta, the variance of the bags' means less the part that the
trees of one bag vary among themselves; what is left may be below 0 by chance, and its mean is taken under the normal law about it,
of standard error max(the two) sqrt(2 / bags), cut off below 0.

THE GPU. A launch a tree for its fit and its rows; one launch for the leaves of every tree's rows, one for the sums by leaf, one thread a
row of X for the effects. THE HOST makes the draws, as the folds', and holds the trees' arrays, which the tree's fit answers there.
State: none."""
from max.gpu.host import DeviceBuffer
from core.abi.abi_core import MEMBER_BLOCK_FAMILY, MEMBER_OP_FIT, member_block_view
from core.d64_words import dfrom_f32
from core.device_lent import LentAnswers, lent_words
from core.host_parallel import host_parallelize
from core.lent_call import LentCall
from core.member_schema_types import SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE, SchemaValue
from core.member_state_drop import member_state_free_made
from core.member_state_table import member_state_find
from core.nested_block import NestedHeld
from core.nested_start import nested_start_fit, nested_start_mask
from core.neural_context import process_ctx
from causal.folds import iteration_seed, stream_order
from causalx.dml import DmlResiduals, cx_named, cx_word
from causalx.groups import cx_groups, cx_sums
from causalx.steps import cx_ones, cx_refused
from checks.numerics import identical_exp, identical_sqrt
from core.io.io_core import member_device_x
from core.special_d64 import sd_ndtr, sd_round_f32
from decomposition.eig_general_run import GE_TPB, _dfp, _dip, _gid, _grid
from decomposition.planar_kit import MxIntPtr, mx_address, mx_lend, mx_over
from decomposition.tri_wave_run import Planar, planar_on
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from ensemble.rsf_body import rsf_walk
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_add, tf_div, tf_mul, tf_sub
from x_decomp.linalg_ops_kit_run import F32_INDEX_MAX, LinKit, OP_DIV, OP_MUL

#: the kinds of the draws, beside causal/folds.mojo's
comptime CF_KIND_BAG = UInt64(0xCF05)
comptime CF_KIND_TREE = UInt64(0xCF06)
#: a leaf's moments: the means of t~^2, t~, t~ y~, y~, and 1 where a row reached it
comptime CF_MOMENTS = 5


struct ForestAsk(Copyable, Movable):
    var who: String
    var trees: Int
    #: -1: no bound
    var max_depth: Int
    var min_samples_split: Int
    var min_samples_leaf: Int
    #: below 1 a share of the columns, from 1 on a number of them, 0 all
    var max_features: Float64
    var max_samples: Float64
    var honest: Bool
    var inference: Bool
    var bag: Int
    var seed: UInt64

    def __init__(out self, var who: String):
        self.who = who^
        self.trees = 100
        self.max_depth = -1
        self.min_samples_split = 10
        self.min_samples_leaf = 5
        self.max_features = 0.0
        self.max_samples = 0.45
        self.honest = True
        self.inference = True
        self.bag = 4
        self.seed = 0


struct ForestMade(Movable):
    """The trees one after another: `offsets` each one's first node, and the count of all; a node's column, threshold and first child
    (its second is the next), -1 in a leaf; its moments (nodes, CF_MOMENTS), a matrix of the kit."""
    var offsets: List[Int32]
    var feature: List[Int32]
    var threshold: List[Float32]
    var left: List[Int32]
    var moments: Int

    def __init__(out self):
        self.offsets = List[Int32]()
        self.feature = List[Int32]()
        self.threshold = List[Float32]()
        self.left = List[Int32]()
        self.moments = -1


# ---------------------------------------------------------------- the cells


@always_inline
def cf_leaf_cell(u: Int, each: Int, rows: F32Ptr, x: F32Ptr, cols: Int, offsets: I32Ptr, feature: I32Ptr, threshold: F32Ptr,
                 left: I32Ptr) -> Float32:
    """The node, among all trees', that row rows[u] of x reaches in tree u / each."""
    var base = Int(offsets.unsafe_load(u // each))
    var row = Int(rows.unsafe_load(u))
    return Float32(base + rsf_walk(feature, threshold, left, base, x.unsafe_offset(row * cols)))


@always_inline
def _truncated(between: Float32, within: Float32, bags: Int) -> Float32:
    """The mean of the normal law about between - within, of standard error max(the two) sqrt(2 / bags), cut off below 0."""
    var guess = tf_sub(between, within)
    var error = tf_mul(between if between > within else within, identical_sqrt(tf_div(Float32(2.0), Float32(bags))))
    if not (error > Float32(0.0)):
        return guess if guess > Float32(0.0) else Float32(0.0)
    var z = tf_div(guess, error)
    var density = tf_mul(Float32(0.3989422804014327), identical_exp(tf_mul(Float32(-0.5), tf_mul(z, z))))
    var above = sd_round_f32(sd_ndtr(dfrom_f32(z)))
    if not (above > Float32(0.0)):
        return Float32(0.0)
    var mean = tf_add(guess, tf_mul(error, tf_div(density, above)))
    return mean if mean > Float32(0.0) else Float32(0.0)


@always_inline
def cf_effect_cell[ERROR: Bool](row: Int, x: F32Ptr, cols: Int, trees: Int, bag: Int, level: Bool, offsets: I32Ptr, feature: I32Ptr,
                                threshold: F32Ptr, left: I32Ptr, moments: F32Ptr, dst: F32Ptr):
    """The effect at one row, dst[2 row], and its standard error, dst[2 row + 1] (ERROR; else 0). Sums over the trees in their order."""
    var xr = x.unsafe_offset(row * cols)
    var a11 = Float32(0.0)
    var a12 = Float32(0.0)
    var b1 = Float32(0.0)
    var b2 = Float32(0.0)
    var a22 = Float32(0.0)
    for t in range(trees):  # small-loop(the trees)
        var base = Int(offsets.unsafe_load(t))
        var m = moments.unsafe_offset(CF_MOMENTS * (base + rsf_walk(feature, threshold, left, base, xr)))
        a11 = tf_add(a11, m.unsafe_load(0))
        a12 = tf_add(a12, m.unsafe_load(1))
        b1 = tf_add(b1, m.unsafe_load(2))
        b2 = tf_add(b2, m.unsafe_load(3))
        a22 = tf_add(a22, m.unsafe_load(4))
    # [a11 a12; a12 a22] (theta, level) = (b1, b2), by the first row of the inverse (g1, g2)
    var theta = Float32(0.0)
    var free = Float32(0.0)
    var g1 = Float32(0.0)
    var g2 = Float32(0.0)
    if level:
        var det = tf_sub(tf_mul(a11, a22), tf_mul(a12, a12))
        if det > Float32(0.0):
            g1 = tf_div(a22, det)
            g2 = tf_div(-a12, det)
            theta = tf_add(tf_mul(g1, b1), tf_mul(g2, b2))
            free = tf_div(tf_sub(b2, tf_mul(a12, theta)), a22)
    elif a11 > Float32(0.0):
        g1 = tf_div(Float32(1.0), a11)
        theta = tf_mul(g1, b1)
    dst.unsafe_store(2 * row, theta)
    dst.unsafe_store(2 * row + 1, Float32(0.0))
    comptime if ERROR:
        var bags = trees // bag
        var between = Float32(0.0)
        var all = Float32(0.0)
        for g in range(bags):  # small-loop(the bags)
            var sum = Float32(0.0)
            for t in range(g * bag, (g + 1) * bag):  # small-loop(a bag's trees)
                var base = Int(offsets.unsafe_load(t))
                var m = moments.unsafe_offset(CF_MOMENTS * (base + rsf_walk(feature, threshold, left, base, xr)))
                var one = tf_sub(tf_sub(m.unsafe_load(2), tf_mul(m.unsafe_load(0), theta)), tf_mul(m.unsafe_load(1), free))
                var two = tf_sub(tf_sub(m.unsafe_load(3), tf_mul(m.unsafe_load(1), theta)), tf_mul(m.unsafe_load(4), free))
                var psi = tf_add(tf_mul(g1, one), tf_mul(g2, two))
                sum = tf_add(sum, psi)
                all = tf_add(all, tf_mul(psi, psi))
            var mean = tf_div(sum, Float32(bag))
            between = tf_add(between, tf_mul(mean, mean))
        between = tf_div(between, Float32(bags))
        var total = tf_div(all, Float32(trees))
        var within = tf_div(tf_sub(total, between), Float32(bag - 1))
        # (g1, g2 are of the trees' sums and psi of one tree: the mean over the trees is the sum's T-th part)
        var variance = _truncated(between, within, bags)
        dst.unsafe_store(2 * row + 1, tf_mul(identical_sqrt(variance), Float32(trees)))


def cfk_leaf_kernel(rows: F32Ptr, x: F32Ptr, offsets: I32Ptr, feature: I32Ptr, threshold: F32Ptr, left: I32Ptr, dst: F32Ptr, each: Int64,
                    cols: Int64, total: Int64):
    var u = _gid()
    if u < Int(total):
        dst.unsafe_store(u, cf_leaf_cell(u, Int(each), rows, x, Int(cols), offsets, feature, threshold, left))


def cfk_effect_kernel[ERROR: Bool](x: F32Ptr, offsets: I32Ptr, feature: I32Ptr, threshold: F32Ptr, left: I32Ptr, moments: F32Ptr, dst: F32Ptr,
                                   cols: Int64, trees: Int64, bag: Int64, level: Int64, total: Int64):
    var row = _gid()
    if row < Int(total):
        cf_effect_cell[ERROR](row, x, Int(cols), Int(trees), Int(bag), level != 0, offsets, feature, threshold, left, moments, dst)


# ---------------------------------------------------------------- the draws


struct _Draws(Movable):
    """Of every tree, `split` rows that find its splits and `each` that find its moments, tree after tree."""
    var splits: List[Int]
    var leaves: List[Int]
    var split: Int
    var each: Int

    def __init__(out self, split: Int, each: Int):
        self.splits = List[Int]()
        self.leaves = List[Int]()
        self.split = split
        self.each = each


def _draws(n: Int, ask: ForestAsk) raises -> _Draws:
    var who = ask.who
    if not (ask.max_samples > 0.0) or ask.max_samples > 1.0 or (ask.inference and ask.max_samples > 0.5):
        raise cx_refused(who, "max_samples must be above 0 and at most " + ("0.5 with inference = True: a bag holds half of the rows"
            if ask.inference else "1") + ", got " + String(ask.max_samples))
    var size = Int(ask.max_samples * Float64(n))
    var split = size // 2 if ask.honest else size
    if split < 2:
        raise cx_refused(who, String(n) + " rows leave a tree " + String(split) + " to find its splits with: two or more are needed")
    var made = _Draws(split, size - split if ask.honest else size)
    for b in range((ask.trees + ask.bag - 1) // ask.bag):  # driver-loop: over the bags
        var from_ = n // 2 if ask.inference else n
        var half = stream_order(iteration_seed(ask.seed, b), CF_KIND_BAG, n)
        for s in range(min(ask.bag, ask.trees - b * ask.bag)):  # driver-loop: over a bag's trees
            var order = stream_order(iteration_seed(ask.seed, b * ask.bag + s), CF_KIND_TREE, from_)
            for i in range(size):  # small-loop(one draw a row of the tree, as the folds are the host's)
                var row = half[order[i]]
                if not ask.honest:
                    made.splits.append(row)
                    made.leaves.append(row)
                elif i < split:
                    made.splits.append(row)
                else:
                    made.leaves.append(row)
    return made^


def _places(mut kit: LinKit, rows: List[Int], first: Int, count: Int) raises -> Int:
    var row = kit.zeros(1, count)
    var p = kit.ptr(row)
    for i in range(count):  # small-loop(one index a row of a tree)
        p[unsafe_offset=i] = Float32(rows[first + i])
    return row


# ---------------------------------------------------------------- the fit


def _tree(ask: ForestAsk, seed: Int, cols: Int) raises -> Int:
    """An unfitted DecisionTreeRegressor with the forest's settings: its handle, this call's (`member_state_free_made`)."""
    var keys: List[String] = ["max_depth", "min_samples_split", "min_samples_leaf", "max_features", "random_state"]
    var values = List[SchemaValue]()
    if ask.max_depth < 0:
        values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("None")))
    else:
        values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(ask.max_depth), String(ask.max_depth)))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(ask.min_samples_split), String(ask.min_samples_split)))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(ask.min_samples_leaf), String(ask.min_samples_leaf)))
    var count = cols
    if ask.max_features >= 1.0:
        count = min(Int(ask.max_features), cols)
    elif ask.max_features > 0.0:
        count = max(Int(ask.max_features * Float64(cols)), 1)
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(count), String(count)))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(seed), String(seed)))
    return cx_named(String("DecisionTreeRegressor"), keys, values)


def _taken(mut made: ForestMade, fitted: Int) raises:
    """The fitted tree's nodes behind those of the trees before it."""
    var entry = member_state_find(fitted)
    var feature = member_block_view(entry[].plan, entry[].state, MEMBER_BLOCK_FAMILY + 1)
    var threshold = member_block_view(entry[].plan, entry[].state, MEMBER_BLOCK_FAMILY + 2)
    var left = member_block_view(entry[].plan, entry[].state, MEMBER_BLOCK_FAMILY + 3)
    var count = feature.rows * feature.cols
    var f = I32Ptr(unsafe_from_address=feature.data)
    var q = F32Ptr(unsafe_from_address=threshold.data)
    var l = I32Ptr(unsafe_from_address=left.data)
    made.offsets.append(Int32(len(made.feature)))
    for i in range(count):  # small-loop(the tree's nodes, which its fit answered on the host)
        made.feature.append(f.unsafe_load(i))
        made.threshold.append(q.unsafe_load(i))
        made.left.append(l.unsafe_load(i))


def forest_fit[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, r: DmlResiduals, x: Int, weights: Int, ask: ForestAsk, mut held: List[Planar]) raises -> ForestMade:
    """The forest of the residuals r on the features x (n, p)."""
    var who = ask.who
    var n = kit.r(x)
    var cols = kit.c(x)
    if kit.c(r.t) != 1:
        raise cx_refused(who, "the forest takes one treatment, got " + String(kit.c(r.t)) + " columns: fit one forest a treatment")
    if ask.trees < 1 or ask.bag < 1:
        raise cx_refused(who, "n_estimators and subforest_size must be at least 1")
    if ask.inference and (ask.bag < 2 or ask.trees % ask.bag != 0 or ask.trees < 2 * ask.bag):
        raise cx_refused(who, "inference = True needs bags of two trees or more, two bags or more, and n_estimators a multiple of "
            + "subforest_size; got " + String(ask.trees) + " and " + String(ask.bag))
    if ask.max_features < 0.0:
        raise cx_refused(who, "max_features must be positive")
    var draws = _draws(n, ask)
    var targets = kit.ew(OP_DIV, r.y, r.t)  # (0 where t~ is 0: its weight is 0)
    var size = kit.ew(OP_MUL, r.t, r.t)
    if weights >= 0:
        size = kit.ew(OP_MUL, size, weights)
    var made = ForestMade()
    var words = LentCall()
    var random = ask.max_features > 0.0
    var handle = _tree(ask, 0, cols)
    try:
        var there = member_device_x(nested_start_mask(handle), MEMBER_OP_FIT)
        for t in range(ask.trees):  # driver-loop: over the trees
            if random and t > 0:  # (each tree draws its own columns)
                var next = _tree(ask, t, cols)
                swap(handle, next)
                member_state_free_made(next)
            var place = _places(kit, draws.splits, t * draws.split, draws.split)
            var xw = cx_word[DEVICE](kit, kit.take_rows(x, place), there, words, held)
            var yw = cx_word[DEVICE](kit, kit.take_rows(targets, place), there, words, held)
            var ww = cx_word[DEVICE](kit, kit.take_rows(size, place), there, words, held)
            var fitted = NestedHeld(nested_start_fit(handle, xw, yw, ww, draws.split, cols, 0))
            _taken(made, fitted.fitted)
            _ = fitted.fitted  # its blocks were read above
    finally:
        member_state_free_made(handle)
    words.keep()
    var nodes = len(made.feature)
    made.offsets.append(Int32(nodes))
    # the moments: every tree's own rows by the leaf they reach, and one row of zeros a node, so that each node is a group
    var each = draws.each
    var total = each * ask.trees
    if nodes >= F32_INDEX_MAX or total + nodes >= F32_INDEX_MAX:
        raise cx_refused(who, String(ask.trees) + " trees of " + String(each) + " rows pass 2^24 rows together: take fewer trees or a smaller "
            + "max_samples")
    var rows = _places(kit, draws.leaves, 0, total)
    var ids = _leaves[DEVICE](kit, made, x, rows, each, total, held)
    var row_t = kit.take_rows(r.t, rows)
    var row_y = kit.take_rows(r.y, rows)
    var one = kit.take_rows(weights, rows) if weights >= 0 else cx_ones(kit, total, 1)
    var wt = kit.ew(OP_MUL, row_t, one)
    var table = kit.hstack2(kit.hstack2(kit.ew(OP_MUL, wt, row_t), wt),
                            kit.hstack2(kit.hstack2(kit.ew(OP_MUL, wt, row_y), kit.ew(OP_MUL, row_y, one)), one))
    var every = kit.zeros(nodes, 1)
    var ep = kit.ptr(every)
    for i in range(nodes):  # small-loop(one a node)
        ep[unsafe_offset=i] = Float32(i)
    var g = cx_groups[DEVICE](kit, mx_over(kit, ids, every), held)
    var sums = cx_sums[DEVICE](kit, g, kit.take_rows(mx_over(kit, table, kit.zeros(nodes, CF_MOMENTS)), g.order), held)
    made.moments = kit.ew(OP_DIV, sums, kit.take_cols(sums, CF_MOMENTS - 1, CF_MOMENTS))
    return made^


def _leaves[DEVICE: Bool](mut kit: LinKit, made: ForestMade, x: Int, rows: Int, each: Int, total: Int, mut held: List[Planar]) raises -> Int:
    """The node each tree's own rows reach, (total, 1)."""
    var cols = kit.c(x)
    var rooms = LentAnswers(True)
    var xp = F32Ptr(unsafe_from_address=mx_address(kit, x, rooms))
    var rp = F32Ptr(unsafe_from_address=mx_address(kit, rows, rooms))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var trees = _DeviceTrees(Int(made.offsets.unsafe_ptr()), Int(made.feature.unsafe_ptr()), Int(made.threshold.unsafe_ptr()),
                                 Int(made.left.unsafe_ptr()), len(made.offsets), len(made.feature))
        var dst = planar_on(ctx, total, 1, False, False)
        ctx.enqueue_function[cfk_leaf_kernel](rp, xp, trees.offsets(), trees.feature(), trees.threshold(), trees.left(), _dfp(dst.there[0]),
                                              Int64(each), Int64(cols), Int64(total), grid_dim=_grid(total), block_dim=GE_TPB)
        ctx.synchronize()
        _ = trees^  # read by the launch the wait ended
        held.append(dst^)
    else:
        var op = I32Ptr(unsafe_from_address=Int(made.offsets.unsafe_ptr()))
        var fp = I32Ptr(unsafe_from_address=Int(made.feature.unsafe_ptr()))
        var qp = F32Ptr(unsafe_from_address=Int(made.threshold.unsafe_ptr()))
        var lp = I32Ptr(unsafe_from_address=Int(made.left.unsafe_ptr()))
        var dst = Planar(total, 1, False)
        var ip = F32Ptr(unsafe_from_address=dst.at(0))

        def tree(t: Int) {imm rp, imm xp, imm op, imm fp, imm qp, imm lp, imm ip, imm each, imm cols}:
            for u in range(t * each, (t + 1) * each):  # parallel: this task's tree
                ip.unsafe_store(u, cf_leaf_cell(u, each, rp, xp, cols, op, fp, qp, lp))

        host_parallelize(tree, total // each, 16 * total)
        held.append(dst^)
    _ = len(made.offsets)  # read through their addresses above
    _ = len(made.feature)
    _ = len(made.threshold)
    _ = len(made.left)
    _ = rooms^
    return mx_lend(kit, held[len(held) - 1]).re


struct _DeviceTrees(Movable):
    """The trees' four arrays on the device, an upload each."""
    var _offsets: DeviceBuffer[DType.int32]
    var _feature: DeviceBuffer[DType.int32]
    var _threshold: DeviceBuffer[DType.float32]
    var _left: DeviceBuffer[DType.int32]

    def __init__(out self, offsets: Int, feature: Int, threshold: Int, left: Int, ends: Int, nodes: Int) raises:
        var ctx = process_ctx[TD_CTX_SLOT]()
        self._offsets = lent_words[DType.int32](ctx, offsets, ends, False)
        self._feature = lent_words[DType.int32](ctx, feature, nodes, False)
        self._threshold = lent_words[DType.float32](ctx, threshold, nodes, False)
        self._left = lent_words[DType.int32](ctx, left, nodes, False)

    def offsets(self) -> I32Ptr:
        return _dip(self._offsets)

    def feature(self) -> I32Ptr:
        return _dip(self._feature)

    def threshold(self) -> F32Ptr:
        return _dfp(self._threshold)

    def left(self) -> I32Ptr:
        return _dip(self._left)


# ---------------------------------------------------------------- what is asked of it


def forest_effects[DEVICE: Bool](mut kit: LinKit, x: Int, offsets: Int, feature: Int, threshold: Int, left: Int, nodes: Int, trees: Int,
                                 moments: Int, bag: Int, level: Bool, error: Bool, mut held: List[Planar]) raises -> Int:
    """(rows of x, 2): the effect at each row and its standard error (0 where `error` does not ask for it). offsets, feature, threshold
    and left: the host addresses of a fitted forest's arrays; moments (nodes, CF_MOMENTS), a matrix of the kit."""
    var rows = kit.r(x)
    var cols = kit.c(x)
    var rooms = LentAnswers(True)
    var xp = F32Ptr(unsafe_from_address=mx_address(kit, x, rooms))
    var mp = F32Ptr(unsafe_from_address=mx_address(kit, moments, rooms))
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var on = _DeviceTrees(offsets, feature, threshold, left, trees + 1, nodes)
        var made = planar_on(ctx, rows, 2, False, False)
        if error:
            ctx.enqueue_function[cfk_effect_kernel[True]](xp, on.offsets(), on.feature(), on.threshold(), on.left(), mp, _dfp(made.there[0]),
                                                          Int64(cols), Int64(trees), Int64(bag), Int64(1 if level else 0), Int64(rows),
                                                          grid_dim=_grid(rows), block_dim=GE_TPB)
        else:
            ctx.enqueue_function[cfk_effect_kernel[False]](xp, on.offsets(), on.feature(), on.threshold(), on.left(), mp, _dfp(made.there[0]),
                                                           Int64(cols), Int64(trees), Int64(bag), Int64(1 if level else 0), Int64(rows),
                                                           grid_dim=_grid(rows), block_dim=GE_TPB)
        ctx.synchronize()
        _ = on^  # read by the launch the wait ended
        held.append(made^)
    else:
        var op = I32Ptr(unsafe_from_address=offsets)
        var fp = I32Ptr(unsafe_from_address=feature)
        var qp = F32Ptr(unsafe_from_address=threshold)
        var lp = I32Ptr(unsafe_from_address=left)
        var made = Planar(rows, 2, False)
        var dst = F32Ptr(unsafe_from_address=made.at(0))

        def line(row: Int) {imm xp, imm op, imm fp, imm qp, imm lp, imm mp, imm dst, imm cols, imm trees, imm bag, imm level, imm error}:
            if error:
                cf_effect_cell[True](row, xp, cols, trees, bag, level, op, fp, qp, lp, mp, dst)
            else:
                cf_effect_cell[False](row, xp, cols, trees, bag, level, op, fp, qp, lp, mp, dst)

        host_parallelize(line, rows, 16 * rows * trees)
        held.append(made^)
    _ = rooms^  # read by the launch the wait above ended
    return mx_lend(kit, held[len(held) - 1]).re
