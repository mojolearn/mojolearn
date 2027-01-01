# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL FOREST (Wager and Athey 2018; Athey, Tibshirani and Wager 2019; lanes w1363 and w1397) of the residuals y~ and t~ of
causalx/crossfit.mojo: trees that split where the effect of t~ on y~ differs, and an effect theta(x), a number a treatment, from the rows that
share leaves with x.

THE TREES ARE THE FOREST BUILDER'S (ensemble/forest_calls.mojo xf_fit, the image RandomForestRegressor fits with), all of them in one fit and
its launches, each on the rows drawn for it here (ensemble/forest_fit_request.mojo XF_W_ROWS). The causal split is what the regression is
given:
  one treatment: the targets y~ / t~ with the weights t~^2. The weighted squared error of a leaf's constant theta is
    sum t~^2 (y~ / t~ - theta)^2 = sum (y~ - theta t~)^2, so the best split is the one that makes the sum over the two sides of
    (sum t~^2) theta^2 largest: the local moment's criterion. Where |t~| is below 1/1024 of the largest one, 1/1024 of it stands in
    its place, for the split alone: the quotient stays a number the builder's sums hold, and such a row weighs next to nothing.
  several: the d targets rho = J^-1 t~ (y~ - t~'theta), J and theta of all rows: how far a row pulls each effect from the whole's. The
    split is the one that parts the means of rho best, summed over the treatments (the 2019 paper's gradient step).

HONEST. A tree draws max_samples of the rows, finds its splits with one half of them and its leaves' moments with the other. The trees stand
in little bags of subforest_size that draw from one half of all rows each. THE DRAWS are core/shuffle_iterator.mojo's permutations, a bag's and
a tree's, of stream words of random_state and the bag's or the tree's number: a tree's i-th row is bag(tree(i)), which each thread says for its
own rows, so nothing is sorted and no list of rows comes from the host.

THE EFFECT at x. A leaf holds the means over its rows of t~t~', t~, t~ y~, y~ and 1; they are averaged over the trees, a tree whose leaf has no
row left out, and theta solves the equations of a line with a free level (fit_intercept), or those of a line through 0, by one L D L'. A
treatment that the leaves' rows do not tell from the level and from those before it has the effect 0.

ITS ERROR, by the bootstrap of little bags: psi_b the influence of tree b on theta, the variance of the bags' means less the part that the
trees of one bag vary among themselves; what is left may be below 0 by chance, and its mean is taken under the normal law about it, of
standard error max(the two) sqrt(2 / bags), cut off below 0.

THE GPU. One launch for the draws, the builder's for the trees, one a block of trees for its rows' leaves and moments (a block holds fewer
than 2^24 rows, which float32 numbers), one for the sums by leaf, one thread a row of X for the effects. The rows, the targets and the
weights never leave it. THE HOST holds the trees' four arrays, which the builder's export writes there. State: none."""
from max.gpu.host import DeviceBuffer
from core.d64_words import dfrom_f32
from core.device_lent import LentAnswers, lent_words
from core.entry_table import entry_ref_gil_free
from core.host_parallel import host_parallelize
from core.lent_call import LentCall
from core.member_schema_types import SchemaValue
from core.member_state_drop import member_state_free_made
from core.member_state_table import member_state_find
from core.neural_context import process_ctx
from core.resample_index_map import draw_permutation_key, resample_key
from core.shuffle_iterator import FeistelBijection
from causalx.crossfit import DmlResiduals, cx_named, cx_word
from causalx.groups import cx_groups, cx_sums
from causalx.steps import cx_ones, cx_refused
from checks.numerics import identical_exp, identical_sqrt
from core.special_d64 import sd_ndtr, sd_round_f32
from decomposition.eig_general_run import GE_TPB, _dfp, _dip, _gid, _grid
from decomposition.planar_kit import KitPair, mx_address, mx_lend
from decomposition.tri_wave_run import Planar, planar_on
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from dmd.steps import dm_joined
from ensemble.forest_calls import xf_dt_default_bins, xf_export_into, xf_export_release, xf_export_sizes, xf_fit
from ensemble.forest_fit_request import ForestFitArgs, TreesRows
from ensemble.rsf_body import rsf_walk
from x_decomp.cells import F32Ptr, I32Ptr, OP_SELECT
from x_decomp.eigh_tridiag_cells import tf_add, tf_div, tf_mul, tf_sub
from x_decomp.linalg_ops_kit_run import F32_INDEX_MAX, LinKit, OP_ABS, OP_DIV, OP_MUL, OP_SCALE, OP_SUB

comptime U32Ptr = MutPointer[UInt32, MutAnyOrigin]
#: the kinds of the draws, beside causal/folds.mojo's
comptime CF_KIND_BAG = UInt64(0xCF05)
comptime CF_KIND_TREE = UInt64(0xCF06)
#: the most treatments of one forest, and the sides of its systems: the level and they
comptime CF_MOST = 8
comptime _SIDE = CF_MOST + 1
comptime _WIDEST = CF_MOST * (CF_MOST + 1) // 2 + 2 * CF_MOST + 2
#: a direction of the leaves' rows of which less than this share is its own is not told from those before it
comptime _OWN_SHARE = Float32(1e-6)
#: the share of the largest |t~| below which the split reads that share (module note)
comptime _FAINT = 1.0 / 1024.0
#: the rows one thread draws
comptime _DRAWS = 64
#: the builder's criterion code of the squared error (ensemble/decisiontree/decisiontree.mojo MSE)
comptime _SQUARED = 2
#: the builder's word for no bound on the depth
comptime _NO_DEPTH = 2147483647


struct ForestAsk(Copyable, Movable):
    var who: String
    var trees: Int
    #: -1: no bound
    var max_depth: Int
    var min_samples_split: Int
    var min_samples_leaf: Int
    #: how many of the columns a split looks at, 1 or more; read by `forest_fit` alone
    var max_features: Int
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
        self.max_features = 1
        self.max_samples = 0.45
        self.honest = True
        self.inference = True
        self.bag = 4
        self.seed = 0


struct ForestMade(Movable):
    """The trees one after another: `offsets` each one's first node, and the count of all; a node's column, threshold and first child
    (its second is the next), -1 in a leaf; its moments (nodes, cf_width(d)), a matrix of the kit."""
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
def cf_width(d: Int) -> Int:
    """A leaf's moments for d treatments: the means of t~_i t~_j (i <= j, row after row), of t~ (d), of t~ y~ (d), of y~, and 1 where a row
    reached it."""
    return d * (d + 1) // 2 + 2 * d + 2


@always_inline
def cf_place(i: Int, j: Int, d: Int) -> Int:
    """Where the moment of i and j stands, i <= j: 0 the level, 1 .. d the treatments."""
    var squares = d * (d + 1) // 2
    if i > 0:
        return (i - 1) * d - (i - 1) * (i - 2) // 2 + (j - i)
    return squares + j - 1 if j > 0 else squares + 2 * d + 1


@always_inline
def cf_side(i: Int, d: Int) -> Int:
    """Where the moment of i with y~ stands."""
    var squares = d * (d + 1) // 2
    return squares + d + i - 1 if i > 0 else squares + 2 * d


@always_inline
def cf_draw_cell(u: Int, runs: Int, size: Int, lead: Int, n: Int, half: Int, bag: Int, trees: Int, seeds: U32Ptr, table: I32Ptr, leaves: F32Ptr):
    """Run u of the draws, _DRAWS rows of tree u / runs: the i-th of its `size` rows into table, and from `lead` on into leaves. half < n: a
    bag draws from so many of the n rows."""
    var t = u // runs
    var first = (u - t * runs) * _DRAWS
    var own = FeistelBijection(half, seeds.unsafe_load(t))
    var of_bag = FeistelBijection(n, seeds.unsafe_load(trees + t // bag))
    for i in range(first, min(first + _DRAWS, size)):  # small-loop(at most _DRAWS rows)
        var row = own(i)
        if half < n:
            row = of_bag(row)
        table.unsafe_store(t * size + i, Int32(row))
        if i >= lead:
            leaves.unsafe_store(t * (size - lead) + i - lead, Float32(row))


@always_inline
def cf_row_cell(u: Int, total: Int, each: Int, first: Int, before: Int, rows: F32Ptr, x: F32Ptr, cols: Int, offsets: I32Ptr, feature: I32Ptr,
                threshold: F32Ptr, left: I32Ptr, y: F32Ptr, t: F32Ptr, w: F32Ptr, d: Int, ids: F32Ptr, lines: F32Ptr):
    """The u-th row of a block of trees from tree `first` on, `each` rows a tree: the node it reaches, numbered from the block's first one,
    `before`, and its moments before they are averaged. Past the block's `total` rows, a row of zeros a node, so that every node is a group."""
    var width = cf_width(d)
    var line = lines.unsafe_offset(u * width)
    if u >= total:
        ids.unsafe_store(u, Float32(u - total))
        for k in range(width):  # small-loop(the moments)
            line.unsafe_store(k, Float32(0.0))
        return
    var base = Int(offsets.unsafe_load(first + u // each))
    var row = Int(rows.unsafe_load(u))
    ids.unsafe_store(u, Float32(base - before + rsf_walk(feature, threshold, left, base, x.unsafe_offset(row * cols))))
    var tr = t.unsafe_offset(row * d)
    var own = w.unsafe_load(row)
    var side = y.unsafe_load(row)
    for i in range(1, d + 1):  # small-loop(the treatments)
        var wt = tf_mul(tr.unsafe_load(i - 1), own)
        for j in range(i, d + 1):  # small-loop(the treatments)
            line.unsafe_store(cf_place(i, j, d), tf_mul(wt, tr.unsafe_load(j - 1)))
        line.unsafe_store(cf_place(0, i, d), wt)
        line.unsafe_store(cf_side(i, d), tf_mul(wt, side))
    line.unsafe_store(cf_side(0, d), tf_mul(side, own))
    line.unsafe_store(cf_place(0, 0, d), own)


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


struct _System(Movable):
    """A = L D L' of the moments of the level (0, where it is free) and the treatments, in that order. A pivot that holds no more than
    _OWN_SHARE of its own moment is 0: its unknown is 0 and the others are solved without it."""
    var lower: Array[Float32, _SIDE * _SIDE]
    var pivot: Array[Float32, _SIDE]
    var first: Int
    var sides: Int

    @always_inline
    def __init__(out self, sums: Array[Float32, _WIDEST], d: Int, level: Bool):
        self.lower = Array[Float32, _SIDE * _SIDE](fill=Float32(0.0))
        self.pivot = Array[Float32, _SIDE](fill=Float32(0.0))
        self.first = 0 if level else 1
        self.sides = d + 1
        for j in range(self.first, self.sides):  # small-loop(the system's sides: 9 at most)
            var own = sums[cf_place(j, j, d)]
            var rest = own
            for i in range(self.first, j):  # small-loop(the sides before it)
                if not (self.pivot[i] > Float32(0.0)):
                    continue
                var v = sums[cf_place(i, j, d)]
                for k in range(self.first, i):  # small-loop(the sides before that)
                    v = tf_sub(v, tf_mul(tf_mul(self.lower[j * _SIDE + k], self.lower[i * _SIDE + k]), self.pivot[k]))
                var l = tf_div(v, self.pivot[i])
                self.lower[j * _SIDE + i] = l
                rest = tf_sub(rest, tf_mul(tf_mul(l, l), self.pivot[i]))
            if rest > tf_mul(_OWN_SHARE, own):
                self.pivot[j] = rest

    @always_inline
    def solve(self, mut b: Array[Float32, _SIDE]):
        """A^-1 b in b's place."""
        for i in range(self.first, self.sides):  # small-loop(the system's sides)
            var v = b[i]
            for k in range(self.first, i):  # small-loop(the sides before it)
                v = tf_sub(v, tf_mul(self.lower[i * _SIDE + k], b[k]))
            b[i] = v
        for back in range(self.sides - self.first):  # small-loop(the sides, from the last)
            var i = self.sides - 1 - back
            if not (self.pivot[i] > Float32(0.0)):
                b[i] = Float32(0.0)
                continue
            var v = tf_div(b[i], self.pivot[i])
            for k in range(i + 1, self.sides):  # small-loop(the sides behind it)
                v = tf_sub(v, tf_mul(self.lower[k * _SIDE + i], b[k]))
            b[i] = v


@always_inline
def cf_effect_cell[ERROR: Bool, EACH: Bool](row: Int, x: F32Ptr, cols: Int, trees: Int, bag: Int, level: Bool, d: Int, offsets: I32Ptr,
                                            feature: I32Ptr, threshold: F32Ptr, left: I32Ptr, moments: F32Ptr, dst: F32Ptr):
    """EACH: every treatment's effect at one row, dst[d row ..]. Else the effect of a unit of every treatment together, dst[2 row], and its
    standard error, dst[2 row + 1] (ERROR; else 0). Sums over the trees in their order."""
    var xr = x.unsafe_offset(row * cols)
    var width = cf_width(d)
    var sums = Array[Float32, _WIDEST](fill=Float32(0.0))
    for t in range(trees):  # small-loop(the trees)
        var base = Int(offsets.unsafe_load(t))
        var m = moments.unsafe_offset(width * (base + rsf_walk(feature, threshold, left, base, xr)))
        for k in range(width):  # small-loop(the moments)
            sums[k] = tf_add(sums[k], m.unsafe_load(k))
    var system = _System(sums, d, level)
    var theta = Array[Float32, _SIDE](fill=Float32(0.0))
    for i in range(system.first, d + 1):  # small-loop(the system's sides)
        theta[i] = sums[cf_side(i, d)]
    system.solve(theta)
    comptime if EACH:
        for i in range(d):  # small-loop(the treatments)
            dst.unsafe_store(d * row + i, theta[i + 1])
    else:
        var effect = theta[1]
        for i in range(2, d + 1):  # small-loop(the treatments)
            effect = tf_add(effect, theta[i])
        dst.unsafe_store(2 * row, effect)
        dst.unsafe_store(2 * row + 1, Float32(0.0))
    comptime if ERROR:
        # the treatments' sum is turn'b with turn = A^-1 (0, 1, .., 1), and tree b moves it by turn'(b_b - A_b theta)
        var turn = Array[Float32, _SIDE](fill=Float32(1.0))
        turn[0] = Float32(0.0)
        system.solve(turn)
        var bags = trees // bag
        var between = Float32(0.0)
        var all = Float32(0.0)
        for g in range(bags):  # small-loop(the bags)
            var sum = Float32(0.0)
            for t in range(g * bag, (g + 1) * bag):  # small-loop(a bag's trees)
                var base = Int(offsets.unsafe_load(t))
                var m = moments.unsafe_offset(width * (base + rsf_walk(feature, threshold, left, base, xr)))
                var psi = Float32(0.0)
                for i in range(system.first, d + 1):  # small-loop(the system's sides)
                    var off = m.unsafe_load(cf_side(i, d))
                    for j in range(system.first, d + 1):  # small-loop(the system's sides)
                        off = tf_sub(off, tf_mul(m.unsafe_load(cf_place(min(i, j), max(i, j), d)), theta[j]))
                    psi = tf_add(psi, tf_mul(turn[i], off))
                sum = tf_add(sum, psi)
                all = tf_add(all, tf_mul(psi, psi))
            var mean = tf_div(sum, Float32(bag))
            between = tf_add(between, tf_mul(mean, mean))
        between = tf_div(between, Float32(bags))
        var total = tf_div(all, Float32(trees))
        var within = tf_div(tf_sub(total, between), Float32(bag - 1))
        # (turn is of the trees' sums and psi of one tree: the mean over the trees is the sum's T-th part)
        var variance = _truncated(between, within, bags)
        dst.unsafe_store(2 * row + 1, tf_mul(identical_sqrt(variance), Float32(trees)))


def cfk_draw_kernel(seeds: U32Ptr, table: I32Ptr, leaves: F32Ptr, runs: Int64, size: Int64, lead: Int64, n: Int64, half: Int64, bag: Int64,
                    trees: Int64):
    var u = _gid()
    if u < Int(runs) * Int(trees):
        cf_draw_cell(u, Int(runs), Int(size), Int(lead), Int(n), Int(half), Int(bag), Int(trees), seeds, table, leaves)


def cfk_row_kernel(rows: F32Ptr, x: F32Ptr, offsets: I32Ptr, feature: I32Ptr, threshold: F32Ptr, left: I32Ptr, y: F32Ptr, t: F32Ptr, w: F32Ptr,
                   ids: F32Ptr, lines: F32Ptr, total: Int64, every: Int64, each: Int64, first: Int64, before: Int64, cols: Int64, d: Int64):
    var u = _gid()
    if u < Int(every):
        cf_row_cell(u, Int(total), Int(each), Int(first), Int(before), rows, x, Int(cols), offsets, feature, threshold, left, y, t, w, Int(d),
                    ids, lines)


def cfk_effect_kernel[ERROR: Bool, EACH: Bool](x: F32Ptr, offsets: I32Ptr, feature: I32Ptr, threshold: F32Ptr, left: I32Ptr, moments: F32Ptr,
                                               dst: F32Ptr, cols: Int64, trees: Int64, bag: Int64, level: Int64, d: Int64, total: Int64):
    var row = _gid()
    if row < Int(total):
        cf_effect_cell[ERROR, EACH](row, x, Int(cols), Int(trees), Int(bag), level != 0, Int(d), offsets, feature, threshold, left, moments, dst)


# ---------------------------------------------------------------- the trees' arrays where a run reads them


struct _TreesAt(Movable):
    """The trees' four arrays: their addresses on the host, or those of an upload each, which this value owns (named after the last run's wait).
    `there`: the thresholds lie on the device already, and are read where they lie."""
    var offsets: Int
    var feature: Int
    var threshold: Int
    var left: Int
    var there: Bool
    var _whole: List[DeviceBuffer[DType.int32]]
    var _real: List[DeviceBuffer[DType.float32]]

    def __init__(out self, offsets: Int, feature: Int, threshold: Int, left: Int, there: Bool):
        self.offsets = offsets
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.there = there
        self._whole = List[DeviceBuffer[DType.int32]]()
        self._real = List[DeviceBuffer[DType.float32]]()

    def up(mut self, ends: Int, nodes: Int) raises:
        """Onto the device: `ends` offsets and `nodes` nodes."""
        var ctx = process_ctx[TD_CTX_SLOT]()
        self._whole.append(lent_words[DType.int32](ctx, self.offsets, ends, False))
        self._whole.append(lent_words[DType.int32](ctx, self.feature, nodes, False))
        self._whole.append(lent_words[DType.int32](ctx, self.left, nodes, False))
        self._real.append(lent_words[DType.float32](ctx, self.threshold, nodes, self.there))
        self.offsets = Int(self._whole[0].unsafe_ptr())
        self.feature = Int(self._whole[1].unsafe_ptr())
        self.left = Int(self._whole[2].unsafe_ptr())
        self.threshold = Int(self._real[0].unsafe_ptr())

    def keep(self):
        """Named after the last run that reads the arrays."""
        pass


# ---------------------------------------------------------------- the draws


struct _Draws(Movable):
    """Every tree's `size` rows, tree after tree, as int32 row numbers, of which the first `split` find its splits; and as the kit's indices
    the `each` rows a tree that find its moments. On the column's own memory."""
    var size: Int
    var split: Int
    var each: Int
    var home: List[Int32]
    var there: List[DeviceBuffer[DType.int32]]
    var leaves: Planar

    def __init__(out self, size: Int, split: Int, each: Int):
        self.size = size
        self.split = split
        self.each = each
        self.home = List[Int32]()
        self.there = List[DeviceBuffer[DType.int32]]()
        self.leaves = Planar(0, 0, False)

    def word(self, mut words: LentCall, trees: Int) raises -> Int:
        """What the builder's fit takes for the rows: their hand-off word, or their host address."""
        if len(self.there) > 0:
            return words.word(Int(self.there[0].unsafe_ptr()), trees * self.size)
        return Int(self.home.unsafe_ptr())


def forest_checked(ask: ForestAsk) raises:
    """The trees and their bags, before anything is fitted."""
    if ask.trees < 1 or ask.bag < 1:
        raise cx_refused(ask.who, "n_estimators and subforest_size must be at least 1")
    if ask.inference and (ask.bag < 2 or ask.trees % ask.bag != 0 or ask.trees < 2 * ask.bag):
        raise cx_refused(ask.who, "inference = True needs bags of two trees or more, two bags or more, and n_estimators a multiple of "
            + "subforest_size; got " + String(ask.trees) + " and " + String(ask.bag))


def _draws[DEVICE: Bool](n: Int, ask: ForestAsk) raises -> _Draws:
    var who = ask.who
    if not (ask.max_samples > 0.0) or ask.max_samples > 1.0 or (ask.inference and ask.max_samples > 0.5):
        raise cx_refused(who, "max_samples must be above 0 and at most " + ("0.5 with inference = True: a bag holds half of the rows"
            if ask.inference else "1") + ", got " + String(ask.max_samples))
    var size = Int(ask.max_samples * Float64(n))
    var split = size // 2 if ask.honest else size
    if split < 2:
        raise cx_refused(who, String(n) + " rows leave a tree " + String(split) + " to find its splits with: two or more are needed")
    var lead = split if ask.honest else 0
    var half = n // 2 if ask.inference else n
    var made = _Draws(size, split, size - lead)
    var trees = ask.trees
    var bag = ask.bag
    var bags = (trees + bag - 1) // bag
    # a stream word a tree, then one a bag
    var of_tree = resample_key(ask.seed, CF_KIND_TREE)
    var of_bag = resample_key(ask.seed, CF_KIND_BAG)
    var seeds = List[UInt32](capacity=trees + bags)
    for t in range(trees):  # small-loop(one word a tree)
        seeds.append(UInt32(draw_permutation_key(of_tree, 0, t) & UInt64(0xFFFFFFFF)))
    for b in range(bags):  # small-loop(one word a bag)
        seeds.append(UInt32(draw_permutation_key(of_bag, 0, b) & UInt64(0xFFFFFFFF)))
    var runs = (size + _DRAWS - 1) // _DRAWS
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var on = lent_words[DType.uint32](ctx, Int(seeds.unsafe_ptr()), trees + bags, False)
        var table = ctx.enqueue_create_buffer[DType.int32](trees * size)
        var leaves = planar_on(ctx, 1, trees * made.each, False, False)
        ctx.enqueue_function[cfk_draw_kernel](on.unsafe_ptr(), _dip(table), _dfp(leaves.there[0]), Int64(runs), Int64(size), Int64(lead), Int64(n),
                                              Int64(half), Int64(bag), Int64(trees), grid_dim=_grid(runs * trees), block_dim=GE_TPB)
        ctx.synchronize()
        _ = on^  # read by the launch the wait ended
        made.there.append(table^)
        made.leaves = leaves^
    else:
        made.home = List[Int32](length=trees * size, fill=Int32(0))
        made.leaves = Planar(1, trees * made.each, False)
        var sp = U32Ptr(unsafe_from_address=Int(seeds.unsafe_ptr()))
        var tp = I32Ptr(unsafe_from_address=Int(made.home.unsafe_ptr()))
        var lp = F32Ptr(unsafe_from_address=made.leaves.at(0))

        def run(u: Int) {imm sp, imm tp, imm lp, imm runs, imm size, imm lead, imm n, imm half, imm bag, imm trees}:
            cf_draw_cell(u, runs, size, lead, n, half, bag, trees, sp, tp, lp)

        host_parallelize(run, runs * trees, 64 * trees * size)
    _ = len(seeds)  # read through its address above
    return made^


# ---------------------------------------------------------------- the fit


struct _Split(Movable):
    """What the builder regresses, so that its split is the causal one (module note): the targets (n, k) and the weights (n, 1), -1 none."""
    var targets: Int
    var weights: Int

    def __init__(out self, targets: Int, weights: Int):
        self.targets = targets
        self.weights = weights


def _split_of(mut kit: LinKit, r: DmlResiduals, weights: Int, who: String) raises -> _Split:
    var d = kit.c(r.t)
    if d == 1:
        var size = kit.ew(OP_ABS, r.t)
        var most = Float64(kit.max_word(size))
        if not (most > 0.0):
            raise cx_refused(who, "the models say the treatment in every row: nothing of it is left to find an effect with")
        var least = most * _FAINT
        var t = kit.ew(OP_SELECT, size, r.t, kit.constant(Float32(least)), scalar=least)
        var square = kit.ew(OP_MUL, t, t)
        if weights >= 0:
            square = kit.ew(OP_MUL, square, weights)
        # (the largest weight is 1: the split does not know their scale, and the builder's sums hold them)
        square = kit.ew(OP_SCALE, square, scalar=1.0 / Float64(kit.max_word(square)))
        return _Split(kit.ew(OP_DIV, r.y, t), square)
    var wt = kit.ew(OP_MUL, r.t, weights) if weights >= 0 else r.t
    var j = kit.ew(OP_SCALE, kit.mm(wt, r.t, ta=True), scalar=1.0 / Float64(kit.r(r.t)))
    var b = kit.ew(OP_SCALE, kit.mm(wt, r.y, ta=True), scalar=1.0 / Float64(kit.r(r.t)))
    var singular = False
    var inverse = kit.gesv(j, kit.eye(d, d), singular)
    if singular:
        raise cx_refused(who, "the treatments' residuals are not independent: one of them, or what is left of it, is a sum of the others")
    var left = kit.ew(OP_SUB, r.y, kit.mm(r.t, kit.mm(inverse, b)))
    var pulls = kit.mm(kit.ew(OP_MUL, r.t, left), inverse, tb=True)
    return _Split(pulls, weights)


def _trees[DEVICE: Bool](mut kit: LinKit, x: Int, split: _Split, draws: _Draws, ask: ForestAsk, mut held: List[Planar]) raises -> ForestMade:
    """Every tree in the forest builder's one fit, on its own rows."""
    var n = kit.r(x)
    var cols = kit.c(x)
    var outputs = kit.c(split.targets)
    var count = ask.max_features
    # (the builder takes a share of the columns and cuts share x cols down to a number: a half more than `count` is cut to it)
    var share = 1.0 if count == cols else (Float64(count) + 0.5) / Float64(cols)
    var words = LentCall()
    var made = ForestMade()
    var image = cx_named(String("RandomForestRegressor"), List[String](), List[SchemaValue]())
    try:
        var key = entry_ref_gil_free(member_state_find(image)[].plan.route.entry)
        # ensemble/rf_fit_options.mojo's slots: rows, columns, no classes, trees, depth, leaves, the share of the columns, bins, rows a leaf and
        # a split, least decrease, no bootstrap, its share, seed, streams, batch
        var ints: List[Int] = [n, cols, 0, ask.trees, ask.max_depth if ask.max_depth >= 0 else _NO_DEPTH, -1, 0, xf_dt_default_bins(key),
                               ask.min_samples_leaf, ask.min_samples_split, 0, 0, 1, Int(ask.seed & UInt64(0x7FFFFFFF)), 4, 4096]
        var floats = List[Float64](capacity=len(ints))
        for k in range(len(ints)):  # small-loop(the request's 16 slots)
            floats.append(Float64(ints[k]))
        floats[6] = share
        var bad = List[UInt8](length=len(ints), fill=UInt8(0))
        var args = ForestFitArgs(cx_word[DEVICE](kit, x, DEVICE, words, held), cx_word[DEVICE](kit, split.targets, DEVICE, words, held),
                                 ints^, floats^, bad^, _SQUARED)
        if split.weights >= 0:
            args.weights = cx_word[DEVICE](kit, split.weights, DEVICE, words, held)
            args.weight_max = Float64(kit.max_word(split.weights))
        args.outputs = outputs if outputs > 1 else 0
        var rows = TreesRows()
        rows.at = draws.word(words, ask.trees)
        rows.each = draws.split
        rows.stride = draws.size
        args.rows = rows
        var handle = xf_fit(key, False, True, args)
        try:
            var sizes = xf_export_sizes(key, handle)
            made.offsets = List[Int32](length=sizes.trees + 1, fill=Int32(0))
            made.feature = List[Int32](length=sizes.nodes, fill=Int32(0))
            made.threshold = List[Float32](length=sizes.nodes, fill=Float32(0.0))
            made.left = List[Int32](length=sizes.nodes, fill=Int32(0))
            # (the leaves' own values, of the rows that found the splits: not read)
            var own = List[Float32](length=sizes.nodes * sizes.outputs, fill=Float32(0.0))
            var dst: List[Int] = [Int(made.offsets.unsafe_ptr()), Int(made.feature.unsafe_ptr()), Int(made.threshold.unsafe_ptr()),
                                  Int(made.left.unsafe_ptr()), Int(own.unsafe_ptr())]
            xf_export_into(key, sizes, dst)
            _ = len(own)  # written through its address above
        finally:
            xf_export_release(key, handle)
    finally:
        member_state_free_made(image)
    words.keep()  # the device words the fit read
    return made^


def forest_fit[DEVICE: Bool](mut kit: LinKit, r: DmlResiduals, x: Int, weights: Int, ask: ForestAsk, mut held: List[Planar]) raises -> ForestMade:
    """The forest of the residuals r on the features x (n, p)."""
    var who = ask.who
    var n = kit.r(x)
    var d = kit.c(r.t)
    if d > CF_MOST:
        raise cx_refused(who, "a forest takes at most " + String(CF_MOST) + " treatments, got " + String(d))
    if ask.min_samples_split < 2 or ask.min_samples_leaf < 1 or ask.max_depth == 0 or ask.max_depth < -1:
        raise cx_refused(who, "min_samples_split must be at least 2, min_samples_leaf and max_depth at least 1")
    var split = _split_of(kit, r, weights, who)
    var draws = _draws[DEVICE](n, ask)
    var made = _trees[DEVICE](kit, x, split, draws, ask, held)
    var nodes = len(made.feature)
    if nodes >= F32_INDEX_MAX or draws.each + nodes >= F32_INDEX_MAX:
        raise cx_refused(who, String(nodes) + " nodes and a tree's " + String(draws.each) + " rows pass 2^24 together: take fewer trees, a larger "
            + "min_samples_leaf or a smaller max_samples")
    made.moments = _moments[DEVICE](kit, made, r, x, weights, draws, held)
    return made^


def _moments[DEVICE: Bool](mut kit: LinKit, made: ForestMade, r: DmlResiduals, x: Int, weights: Int, draws: _Draws,
                           mut held: List[Planar]) raises -> Int:
    """Each node's moments of the rows drawn for the leaves, (nodes, cf_width(d))."""
    var cols = kit.c(x)
    var d = kit.c(r.t)
    var width = cf_width(d)
    var each = draws.each
    var trees = len(made.offsets) - 1
    var nodes = len(made.feature)
    var rooms = LentAnswers(True)
    var xp = F32Ptr(unsafe_from_address=mx_address(kit, x, rooms))
    var yp = F32Ptr(unsafe_from_address=mx_address(kit, r.y, rooms))
    var tp = F32Ptr(unsafe_from_address=mx_address(kit, r.t, rooms))
    var wp = F32Ptr(unsafe_from_address=mx_address(kit, weights if weights >= 0 else cx_ones(kit, kit.r(x), 1), rooms))
    var at = _TreesAt(Int(made.offsets.unsafe_ptr()), Int(made.feature.unsafe_ptr()), Int(made.threshold.unsafe_ptr()), Int(made.left.unsafe_ptr()),
                      False)
    comptime if DEVICE:
        at.up(trees + 1, nodes)
    var op = I32Ptr(unsafe_from_address=at.offsets)
    var fp = I32Ptr(unsafe_from_address=at.feature)
    var qp = F32Ptr(unsafe_from_address=at.threshold)
    var cp = I32Ptr(unsafe_from_address=at.left)
    var parts = List[KitPair]()
    var first = 0
    while first < trees:  # driver-loop: over blocks of trees, each as many as float32 numbers the rows and nodes of
        var before = Int(made.offsets[first])
        var stop = first + 1
        while stop < trees and (stop + 1 - first) * each + Int(made.offsets[stop + 1]) - before < F32_INDEX_MAX:  # small-loop(the trees)
            stop += 1
        var total = (stop - first) * each
        var every = total + Int(made.offsets[stop]) - before
        var rp = F32Ptr(unsafe_from_address=draws.leaves.at(0) + 4 * first * each)
        comptime if DEVICE:
            var ctx = process_ctx[TD_CTX_SLOT]()
            var ids = planar_on(ctx, every, 1, False, False)
            var lines = planar_on(ctx, every, width, False, False)
            ctx.enqueue_function[cfk_row_kernel](rp, xp, op, fp, qp, cp, yp, tp, wp, _dfp(ids.there[0]),
                                                 _dfp(lines.there[0]), Int64(total), Int64(every), Int64(each), Int64(first), Int64(before),
                                                 Int64(cols), Int64(d), grid_dim=_grid(every), block_dim=GE_TPB)
            ctx.synchronize()
            held.append(ids^)
            held.append(lines^)
        else:
            var ids = Planar(every, 1, False)
            var lines = Planar(every, width, False)
            var ip = F32Ptr(unsafe_from_address=ids.at(0))
            var lp = F32Ptr(unsafe_from_address=lines.at(0))

            def run(k: Int) {imm rp, imm xp, imm op, imm fp, imm qp, imm cp, imm yp, imm tp, imm wp, imm ip, imm lp, imm total, imm every,
                             imm each, imm first, imm before, imm cols, imm d}:
                for u in range(k * _DRAWS, min((k + 1) * _DRAWS, every)):  # parallel: this task's rows
                    cf_row_cell(u, total, each, first, before, rp, xp, cols, op, fp, qp, cp, yp, tp, wp, d, ip, lp)

            host_parallelize(run, (every + _DRAWS - 1) // _DRAWS, (16 + width) * every)
            held.append(ids^)
            held.append(lines^)
        var node = mx_lend(kit, held[len(held) - 2]).re
        var line = mx_lend(kit, held[len(held) - 1]).re
        var g = cx_groups[DEVICE](kit, node, held)
        var sums = cx_sums[DEVICE](kit, g, kit.take_rows(line, g.order), held)
        parts.append(KitPair(kit.ew(OP_DIV, sums, kit.take_cols(sums, width - 1, width)), -1))
        first = stop
    at.keep()
    _ = rooms^  # read by the launches the waits above ended
    _ = len(made.offsets)  # read through their addresses above
    _ = len(made.feature)
    _ = len(made.threshold)
    _ = len(made.left)
    _ = len(draws.leaves.re)
    return dm_joined(kit, parts^, False).re


# ---------------------------------------------------------------- what is asked of it


def forest_rows[DEVICE: Bool](mut kit: LinKit, n: Int, ask: ForestAsk, mut held: List[Planar]) raises -> Int:
    """(trees, rows a tree): the rows of n that say each tree's leaves, as the fit with these settings draws them."""
    var draws = _draws[DEVICE](n, ask)
    var made = Planar(0, 0, False)
    swap(made, draws.leaves)
    held.append(made^)
    return kit.reshape(mx_lend(kit, held[len(held) - 1]).re, ask.trees, draws.each)


@always_inline
def cf_node_cell(u: Int, trees: Int, x: F32Ptr, cols: Int, offsets: I32Ptr, feature: I32Ptr, threshold: F32Ptr, left: I32Ptr) -> Float32:
    """The leaf of row u / trees in tree u % trees, numbered over all trees."""
    var row = u // trees
    var base = Int(offsets.unsafe_load(u - row * trees))
    return Float32(base + rsf_walk(feature, threshold, left, base, x.unsafe_offset(row * cols)))


def cfk_node_kernel(x: F32Ptr, offsets: I32Ptr, feature: I32Ptr, threshold: F32Ptr, left: I32Ptr, dst: F32Ptr, cols: Int64, trees: Int64,
                    total: Int64):
    var u = _gid()
    if u < Int(total):
        dst.unsafe_store(u, cf_node_cell(u, Int(trees), x, Int(cols), offsets, feature, threshold, left))


def forest_nodes[DEVICE: Bool](mut kit: LinKit, x: Int, offsets: Int, feature: Int, threshold: Int, there: Bool, left: Int, nodes: Int, trees: Int,
                               mut held: List[Planar]) raises -> Int:
    """(rows of x, trees): the leaf each row reaches in each tree, numbered as the moments' rows. The arrays as in `forest_effects`."""
    var rows = kit.r(x)
    var cols = kit.c(x)
    var total = rows * trees
    var rooms = LentAnswers(True)
    var xp = F32Ptr(unsafe_from_address=mx_address(kit, x, rooms))
    var at = _TreesAt(offsets, feature, threshold, left, there)
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        at.up(trees + 1, nodes)
        var made = planar_on(ctx, rows, trees, False, False)
        ctx.enqueue_function[cfk_node_kernel](xp, I32Ptr(unsafe_from_address=at.offsets), I32Ptr(unsafe_from_address=at.feature),
                                              F32Ptr(unsafe_from_address=at.threshold), I32Ptr(unsafe_from_address=at.left),
                                              _dfp(made.there[0]), Int64(cols), Int64(trees), Int64(total), grid_dim=_grid(total), block_dim=GE_TPB)
        ctx.synchronize()
        held.append(made^)
    else:
        var op = I32Ptr(unsafe_from_address=at.offsets)
        var fp = I32Ptr(unsafe_from_address=at.feature)
        var qp = F32Ptr(unsafe_from_address=at.threshold)
        var lp = I32Ptr(unsafe_from_address=at.left)
        var made = Planar(rows, trees, False)
        var dst = F32Ptr(unsafe_from_address=made.at(0))

        def line(row: Int) {imm xp, imm op, imm fp, imm qp, imm lp, imm dst, imm cols, imm trees}:
            for u in range(row * trees, (row + 1) * trees):  # parallel: this task's row
                dst.unsafe_store(u, cf_node_cell(u, trees, xp, cols, op, fp, qp, lp))

        host_parallelize(line, rows, 16 * total)
        held.append(made^)
    at.keep()
    _ = rooms^  # read by the launch the wait above ended
    return mx_lend(kit, held[len(held) - 1]).re


def forest_effects[DEVICE: Bool](mut kit: LinKit, x: Int, offsets: Int, feature: Int, threshold: Int, there: Bool, left: Int, nodes: Int, trees: Int,
                                 moments: Int, d: Int, bag: Int, level: Bool, error: Bool, each: Bool, mut held: List[Planar]) raises -> Int:
    """`each`: (rows of x, d), every treatment's effect at each row. Else (rows of x, 2): the effect of a unit of every treatment together and
    its standard error (0 where `error` does not ask for it). offsets, feature, threshold and left: the host addresses of a fitted forest's
    arrays, but threshold's on the device where it is `there`; moments (nodes, cf_width(d)), a matrix of the kit."""
    var rows = kit.r(x)
    var cols = kit.c(x)
    var width = d if each else 2
    var rooms = LentAnswers(True)
    var xp = F32Ptr(unsafe_from_address=mx_address(kit, x, rooms))
    var mp = F32Ptr(unsafe_from_address=mx_address(kit, moments, rooms))
    var at = _TreesAt(offsets, feature, threshold, left, there)
    comptime if DEVICE:
        at.up(trees + 1, nodes)
    var op = I32Ptr(unsafe_from_address=at.offsets)
    var fp = I32Ptr(unsafe_from_address=at.feature)
    var qp = F32Ptr(unsafe_from_address=at.threshold)
    var lp = I32Ptr(unsafe_from_address=at.left)
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var made = planar_on(ctx, rows, width, False, False)
        var dst = _dfp(made.there[0])
        var free = Int64(1 if level else 0)
        if each:
            ctx.enqueue_function[cfk_effect_kernel[False, True]](xp, op, fp, qp, lp, mp, dst, Int64(cols), Int64(trees),
                                                                 Int64(bag), free, Int64(d), Int64(rows), grid_dim=_grid(rows), block_dim=GE_TPB)
        elif error:
            ctx.enqueue_function[cfk_effect_kernel[True, False]](xp, op, fp, qp, lp, mp, dst, Int64(cols), Int64(trees),
                                                                 Int64(bag), free, Int64(d), Int64(rows), grid_dim=_grid(rows), block_dim=GE_TPB)
        else:
            ctx.enqueue_function[cfk_effect_kernel[False, False]](xp, op, fp, qp, lp, mp, dst, Int64(cols), Int64(trees),
                                                                  Int64(bag), free, Int64(d), Int64(rows), grid_dim=_grid(rows), block_dim=GE_TPB)
        ctx.synchronize()
        held.append(made^)
    else:
        var made = Planar(rows, width, False)
        var dst = F32Ptr(unsafe_from_address=made.at(0))

        def line(row: Int) {imm xp, imm op, imm fp, imm qp, imm lp, imm mp, imm dst, imm cols, imm trees, imm bag, imm level, imm d, imm error,
                            imm each}:
            if each:
                cf_effect_cell[False, True](row, xp, cols, trees, bag, level, d, op, fp, qp, lp, mp, dst)
            elif error:
                cf_effect_cell[True, False](row, xp, cols, trees, bag, level, d, op, fp, qp, lp, mp, dst)
            else:
                cf_effect_cell[False, False](row, xp, cols, trees, bag, level, d, op, fp, qp, lp, mp, dst)

        host_parallelize(line, rows, 16 * rows * trees)
        held.append(made^)
    at.keep()
    _ = rooms^  # read by the launch the wait above ended
    return mx_lend(kit, held[len(held) - 1]).re
