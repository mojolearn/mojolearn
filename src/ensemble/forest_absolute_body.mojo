# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ABSOLUTE-ERROR SPLIT SEARCH, ONE BODY (criterion='absolute_error' of the tree and forest regressors): what a
thread of a device launch and an item of a host split both run, so every column executes the same statements on the
same integers. Driven by ensemble/forest_absolute_host.mojo (the CPU column) and forest_absolute_device.mojo (a GPU);
the per-level decisions are forest_absolute_plan.mojo's, host code on every column.

THE MEANING is scikit-learn 1.9.1's (sklearn/tree/_criterion.pyx `MAE`, read for behaviour; BSD-3-Clause, PROVENANCE.md):
a node's value is the weighted median of its targets, its impurity the weighted mean of |y - median| (the mean over the
outputs of a fit on several), and a split is scored by the children's summed absolute deviations. The median of a set
is the first target, in ascending order, at which the cumulative weight reaches half the total; when it reaches
EXACTLY half there, the value is the middle of that target and the next one of positive weight (theirs: "the
cumulative weight up to it included is exactly half_weight ... we take the mid-point").

EXACT INTEGERS, SO ANY ORDER OF WORK GIVES ONE ANSWER. Each target is read as y / 2^top truncated to `frac` binary
places (`abs_quant`; `top` the power of two above the largest |y| of the fit, 24 <= frac <= 30, so a target is kept to
the largest target's own float32 spacing or finer) and each weight likewise (1 for a fit without weights in its
criterion). With rows in ascending target order, W the set's weight, S its sum of w y, and a the median position
(prefix weight W_a, prefix sum S_a through a):
    sum w |y - median| = S - 2 S_a + y_a (2 W_a - W)
(the pinball identity; the last term is 0 when the weight splits evenly, so the mid-point needs no arithmetic). Every
sum fits 63 bits by the plan's choice of the two `frac`s (forest_absolute_plan.mojo `abs_scales`). No float is added
or compared in the search: the same words on Metal, CUDA, HIP and the CPU.

WHAT THE FIXED POINT KEEPS AND WHAT IT ROUNDS (audit w1048a; one rule, every column). The ORDER of the targets, each
MEDIAN ROW and every stored VALUE are the float32 targets' own (the sort key is the float's bits, a value is the
row's target or the middle of two): no rounding touches them. Only the summed deviations (a split's score, a node's
impurity, the gains) are sums of the truncated words: a target is exact when it is within 2^y_frac of the largest
magnitude (y_frac >= 24: every float32 within a factor 2^(y_frac - 24) below the largest, and all integers and dyadic
values of that range), and a smaller one is truncated toward zero at 2^(top - y_frac), at most one spacing of the
largest target a row, so an impurity is within that spacing of the real-number one. A weight is kept to w_frac
places below the largest weight (24 for up to 2^12 rows a tree and one output, then one place fewer for every
doubling of rows x outputs, never under 8: beyond 2^28 the fit is refused in words, forest_absolute_plan.mojo
`abs_scales`); a positive weight below 2^-w_frac of the largest weighs nothing in the sums and its row still counts
as a row. Integer weights up to 2^w_frac and their dyadic fractions are exact. Infinite or NaN targets and weights
are refused before the fit.

MISSING VALUES IN X (the binned splitter of a fit whose X holds a NaN, the MISSING form of the view `AbsView`;
ensemble/missing_side.mojo states scikit-learn's rule). Every column's last bin is the missing rows'
(quantiles_missing.mojo), so the rows' codes and the cells are the ones above and code <= b keeps a missing row on the
right. A split that sends them left is written as its bin plus ABS_MISS_LEFT, one word through every stage, and read by
the one test `abs_cut` / `abs_is_right`: right means code > cut and code not the skipped one (the missing bin of such
a split; else a code no row has). Each bin is tried with the missing rows on the right, then on the left; among equal
sums the right wins, then the lowest bin (scikit-learn's right pass runs first).

THE PARALLEL FORM. A tree keeps, for each output, its drawn rows arranged so that every node's rows are one contiguous
run in ascending target order (one stable radix sort a tree, then a stable partition a split). For a node of m rows
and a column of B candidate bins (the forest's quantile bins, or 2 for a drawn threshold):
  * m <= ABS_DIRECT: one thread a (node, column) scans the node's rows for each distinct bin it holds.
  * else the run is cut into K0 = about sqrt(m / 3) LEAF BLOCKS of T0 rows and those into super blocks of ABS_FAN
    (why sqrt(m / 3): a block costs its B cells of three words, a candidate walks one block's T0 = m / K0 rows, so
    3 K0 = m / K0 balances the two for every m and B; forest_absolute_plan.mojo `abs_leaf_rows`):
    one thread a (node, column, leaf block) counts its rows into B cells [rows, weight, weight x target], cumulative
    over the bins (`abs_fill_block`); one a super block makes its leaf blocks cumulative (`abs_fill_super`); one a
    (node, column) makes the super blocks cumulative (`abs_fill_node`). A candidate bin b then finds either child's
    median by a walk of at most ABS_FAN super blocks, ABS_FAN leaf blocks and T0 rows (`abs_hit_block`), one thread a
    (node, column, bin).
Work a level, over its nodes and the k columns a node examines: k (n + B sum sqrt(m)) row and cell words, at most
k (n + B sqrt(n x nodes)); no thread's chain is longer than max(T0, ABS_FAN x B) words; nothing walks a node's rows
in one chain.

TIES, OUR RULE: the split of the smallest summed deviation; among equal sums the lowest column number, then the lowest
bin (a bin no row of the node falls in repeats the bin below it and is not a candidate). A child of no weight is not
a split. THE STORED THRESHOLD of the binned splitter is the class's kind for every criterion: a bin's value, and of
the bins that part the node's rows alike the middle one (`abs_range_middle`). Rows of weight 0 count as rows (min_samples_leaf, n_node_samples) and weigh nothing.

No launch, no allocation, no raise: every function inlines into its caller. No unsafe memory operation: every word is
read and written through core/step_words.mojo `StepWords`."""
from std.memory import bitcast
from checks.numerics import ftz, identical_mul_add
from core.sort_key_words import float_to_sortable
from core.step_words import StepWords
from ensemble.missing_side import missing_is
from ensemble.monotonic_cst import mono_middle, mono_split_ok

comptime AI = StepWords[DType.int32]
comptime AL = StepWords[DType.int64]
comptime AF = StepWords[DType.float32]
comptime AU = StepWords[DType.uint32]

#: A node of at most this many rows is searched without cells. THE COST, for a node of m rows and a column of B bins
#: (audit w1048a): the direct search reads, for each of the d <= min(m, B - 1) distinct bins the node holds, the
#: node's rows about five times (two totals, two or three walks): 5 d m row reads, at most 5 m^2, and it holds no
#: cell. The cells are 3 B (K0 + K1) words written in each of three stages and held (24 B (K0 + K1) bytes a node and
#: column), then about 4 (K0 + T0) words a candidate bin. With K0 = sqrt(m / 3) the two meet near m = B / 4 for a
#: node whose rows all differ (5 m^2 against 9 B sqrt(m / 3)): 64 for the 256 bins the bin tables are sized for, and
#: a smaller B only moves the meeting point down while the direct search stays bounded by 5 x 64^2 reads. Below it a
#: level's many small nodes hold no cells, which is where their memory would go. The same number on every column.
comptime ABS_DIRECT = 64
#: leaf blocks a super block, and super blocks a node, at most
comptime ABS_FAN = 64
#: Int64 words a cell: rows, weight, weight x target
comptime ABS_CELL = 3

#: the frontier node table, Int32 words a node
comptime ABS_NODE = 8
comptime N_START = 0     # its run's first position in the level's arrangement
comptime N_COUNT = 1     # its rows
comptime N_COLS = 2      # its first column word in the column table (unread when every column is examined)
comptime N_K = 3         # the columns it examines this round
comptime N_HASH = 4      # the word its drawn thresholds are hashed from (tree, node, round)
comptime N_SPARE = 5
comptime N_MINW_LO = 6   # the least weight of a child, in weight units: the low and the high 32 bits
comptime N_MINW_HI = 7

#: the item table, Int32 words an item: a node and a run of the columns it examines, with its cells
comptime ABS_ITEM = 12
comptime I_NODE = 0
comptime I_J0 = 1        # the first column slot of the run
comptime I_NC = 2        # the column slots
comptime I_MODE = 3
comptime I_CELLS = 4     # its first cell
comptime I_T0 = 5        # rows a leaf block (0: no cells, the direct search)
comptime I_K0 = 6        # leaf blocks
comptime I_U1 = 7        # the (column, leaf block) units before this item
comptime I_U2 = 8        # the (column, super block) units before it
comptime I_U3 = 9        # the columns before it
comptime I_U4 = 10       # the columns with cells before it
comptime I_SPARE = 11

#: what an item's columns are: the node's examined columns, its chosen split's column, or no column (the node itself)
comptime ABS_MODE_CAND = 0
comptime ABS_MODE_WINNER = 1
comptime ABS_MODE_SELF = 2

#: the stages of a round, in both columns' drivers (a device launch each; a split over the host's cores each)
comptime ST_FILL = 0
comptime ST_SUPER = 1
comptime ST_NODE = 2
comptime ST_MINMAX = 3
comptime ST_DRAW = 4
comptime ST_BIN = 5
comptime ST_COL = 6
comptime ST_MERGE = 7
comptime ST_DETAIL = 8
comptime ST_FLAG = 9
comptime ST_SCATTER = 10

#: a node's best split so far, Int64 words: the summed deviations (-1: none), the column, the bin, the threshold's bits
comptime ABS_BEST = 4

#: a node's detail, Int64 words: [rows left (0: no split), column, bin, threshold bits], then a side and output
#: [weight, deviations, the median's float32 bits]: the left side's outputs, then the right side's
comptime ABS_DETAIL_HEAD = 4
comptime ABS_DETAIL_SIDE = 3

#: the partition table, Int32 words a split node
comptime ABS_PNODE = 7
comptime P_START = 0
comptime P_COUNT = 1
comptime P_LEFT = 2
comptime P_COL = 3
comptime P_BIN = 4
comptime P_THR = 5
comptime P_UNIT = 6
#: rows a thread of the partition's two launches
comptime ABS_PART_ROWS = 256

#: the plan words a launch reads (Int32)
comptime ABS_PLAN = 8
comptime PL_ROWS = 0
comptime PL_SLOTS = 1
comptime PL_OUT = 2
comptime PL_BMAX = 3
comptime PL_MIN_LEAF = 4
comptime PL_FLAGS = 5
comptime PL_SAMPLED = 6
comptime ABS_FLAG_WEIGHTED = 1
comptime ABS_FLAG_RANDOM = 2
comptime ABS_FLAG_ALL_COLS = 4
comptime ABS_FLAG_MONO = 8
#: added to a split's bin word (the module note's MISSING VALUES): the node's missing rows go left; and, in a detail's
#: word alone, the node holds no missing row in the split's column. Above every bin number (a fit's rows a tree and
#: their bins stay far below 2^29: the bin table alone would be 2 GB a column)
comptime ABS_MISS_LEFT = 1 << 30
comptime ABS_MISS_NONE = 1 << 29


@fieldwise_init
struct AbsView[MISSING: Bool](ImplicitlyCopyable, Movable):
    """The arrays and words a cell of the search reads: built once at the top of a launch's thread or a host task.
    MISSING: X holds a NaN, so every column's last bin is the missing rows'. A compile-time word, chosen once a group
    by the two drivers (`grow_group`): the functions below read it under `comptime if` alone, so a fit whose X holds
    no NaN runs no test, load or compare for it in any loop."""

    var order: AI       # the level's arrangement: n_out x slots row numbers, each node's run ascending in its output
    var yq: AI          # n_out x rows quantized targets
    var wq: AI          # rows quantized weights (read only when weighted)
    var codes: AI       # columns x rows bins, column-major (the binned splitter): a whole word a cell, so any n_bins
    var x: AF           # columns x rows, column-major (the drawn-threshold splitter)
    var yv: AF          # rows x n_out targets
    var nbins: AI       # a column's bins
    var nodes: AI
    var bounds: AF      # a node's [lower, upper] (monotonic_cst)
    var node_cols: AI
    var items: AI
    var cells: AL
    var thr: AF         # a column slot's drawn threshold
    var best: AL
    var cst: AI         # a column's constraint
    var n_rows: Int
    var slots: Int
    var n_out: Int
    var bmax: Int
    var min_leaf: Int
    var weighted: Bool
    var random: Bool
    var all_cols: Bool
    var mono: Bool


@always_inline
def abs_view[M: Bool](order: AI, yq: AI, wq: AI, codes: AI, x: AF, yv: AF, nbins: AI, nodes: AI, bounds: AF,
                      node_cols: AI, items: AI, cells: AL, thr: AF, best: AL, cst: AI, plan: AI) -> AbsView[M]:
    """The view of a launch's arguments and its plan words."""
    var flags = Int(plan.load(PL_FLAGS))
    return AbsView[M](order=order, yq=yq, wq=wq, codes=codes, x=x, yv=yv, nbins=nbins, nodes=nodes, bounds=bounds,
                   node_cols=node_cols, items=items, cells=cells, thr=thr, best=best, cst=cst,
                   n_rows=Int(plan.load(PL_ROWS)), slots=Int(plan.load(PL_SLOTS)), n_out=Int(plan.load(PL_OUT)),
                   bmax=Int(plan.load(PL_BMAX)), min_leaf=Int(plan.load(PL_MIN_LEAF)),
                   weighted=(flags & ABS_FLAG_WEIGHTED) != 0, random=(flags & ABS_FLAG_RANDOM) != 0,
                   all_cols=(flags & ABS_FLAG_ALL_COLS) != 0, mono=(flags & ABS_FLAG_MONO) != 0)


@fieldwise_init
struct AbsSum(ImplicitlyCopyable, Movable):
    """Rows, weight and weight x target of a set of rows."""

    var n: Int64
    var w: Int64
    var s: Int64


@fieldwise_init
struct AbsHit(ImplicitlyCopyable, Movable):
    """The row at which a side's cumulative weight reaches its half (-1: none), and the weight and sum through it."""

    var row: Int
    var w_le: Int64
    var s_le: Int64


@fieldwise_init
struct AbsSide(ImplicitlyCopyable, Movable):
    """One child of a candidate split in one output: its totals, its median rows (the same row twice unless the weight
    splits evenly there) and the prefix through the first."""

    var n: Int64
    var w: Int64
    var s: Int64
    var w_le: Int64
    var s_le: Int64
    var row_a: Int
    var row_b: Int


# ---------------------------------------------------------------------------------------------- the fixed point

@always_inline
def abs_exponent(bits: UInt32) -> Int:
    """The power e with |value| < 2^e for the finite float32 of these bits (a subnormal or 0: -125)."""
    var e = Int((bits >> UInt32(23)) & UInt32(255))
    return e - 126 if e > 0 else -125


@always_inline
def abs_quant(bits: UInt32, top: Int, frac: Int) -> Int64:
    """value x 2^(frac - top), truncated toward zero: below 2^frac in magnitude when |value| < 2^top (frac <= 30).
    Integer shifts of the float's own significand: no rounding mode, the same word everywhere."""
    var e = Int((bits >> UInt32(23)) & UInt32(255))
    var m = Int64(Int(bits & UInt32(0x7FFFFF)))
    var shift = frac - top - 149
    if e > 0:
        m = m | Int64(0x800000)
        shift = e - 150 + frac - top
    var q = Int64(0)
    if shift >= 0:
        q = m << Int64(shift)
    elif shift > -24:
        q = m >> Int64(-shift)
    if (bits & UInt32(0x80000000)) != UInt32(0):
        return -q
    return q


@always_inline
def abs_key(bits: UInt32) -> UInt32:
    """A target's sort key: unsigned order = float order (core/sort_key_words.mojo)."""
    return float_to_sortable(bits)


# ---------------------------------------------------------------------------------------------- hashing and draws

@always_inline
def abs_mix(a: UInt32, b: UInt32) -> UInt32:
    """Two words mixed into one (the MurmurHash3 finalizer's steps, public domain; 64-bit products masked to 32 bits,
    so no wrap is relied on)."""
    var mask = UInt64(0xFFFFFFFF)
    var x = UInt64(Int(a)) ^ ((UInt64(Int(b)) * UInt64(0x9E3779B1)) & mask)
    x = x ^ (x >> UInt64(16))
    x = (x * UInt64(0x85EBCA6B)) & mask
    x = x ^ (x >> UInt64(13))
    x = (x * UInt64(0xC2B2AE35)) & mask
    x = x ^ (x >> UInt64(16))
    return UInt32(Int(x))


@always_inline
def abs_threshold(lo: Float32, hi: Float32, word: UInt32) -> Float32:
    """A threshold drawn uniformly from [lo, hi): lo + u (hi - lo) with u the word's top 24 bits over 2^24 (exact), one
    pinned multiply-add; a draw that rounds up to hi, or is not below it, is lo (scikit-learn's random splitter:
    `if threshold == max: threshold = min`). lo == hi gives lo: every row goes left and the column is no split."""
    var u = Float32(Int(word >> UInt32(8))) * Float32(5.9604644775390625e-08)
    var t = ftz(identical_mul_add(u, ftz(hi - lo), lo))
    if not (t < hi):
        t = lo
    if t < lo:
        t = lo
    return t


# ---------------------------------------------------------------------------------------------- tables

@always_inline
def abs_find(table: AI, count: Int, stride: Int, word: Int, u: Int) -> Int:
    """The last of `count` table entries whose `word` is at most u (the entry unit u belongs to: an entry of no units
    shares its base with the next and is never the last). At most log2(count) + 1 steps."""
    var lo = 0
    var hi = count - 1
    while lo < hi:  # small-loop(binary search over the table)
        var mid = (lo + hi + 1) // 2
        if Int(table.load(mid * stride + word)) <= u:
            lo = mid
        else:
            hi = mid - 1
    return lo


@always_inline
def abs_supers(k0: Int) -> Int:
    return (k0 + ABS_FAN - 1) // ABS_FAN


@always_inline
def abs_min_weight[M: Bool, //](v: AbsView[M], f: Int) -> Int64:
    """Node f's least child weight (two table words)."""
    var lo = Int64(Int(v.nodes.load(f * ABS_NODE + N_MINW_LO))) & Int64(0xFFFFFFFF)
    return lo | (Int64(Int(v.nodes.load(f * ABS_NODE + N_MINW_HI))) << Int64(32))


@always_inline
def abs_item_col[M: Bool, //](v: AbsView[M], i: Int, c: Int) -> Int:
    """The column of item i's slot c."""
    var f = Int(v.items.load(i * ABS_ITEM + I_NODE))
    var mode = Int(v.items.load(i * ABS_ITEM + I_MODE))
    if mode == ABS_MODE_SELF:
        return 0
    if mode == ABS_MODE_WINNER:
        return Int(v.best.load(f * ABS_BEST + 1))
    var j = Int(v.items.load(i * ABS_ITEM + I_J0)) + c
    if v.all_cols:
        return j
    return Int(v.node_cols.load(Int(v.nodes.load(f * ABS_NODE + N_COLS)) + j))


@always_inline
def abs_item_thr[M: Bool, //](v: AbsView[M], i: Int, c: Int) -> Float32:
    """The drawn threshold of item i's slot c (0 where codes are bins or the item is the node itself)."""
    var mode = Int(v.items.load(i * ABS_ITEM + I_MODE))
    if not v.random or mode == ABS_MODE_SELF:
        return Float32(0)
    if mode == ABS_MODE_WINNER:
        var f = Int(v.items.load(i * ABS_ITEM + I_NODE))
        return bitcast[DType.float32](UInt32(Int(v.best.load(f * ABS_BEST + 3))))
    return v.thr.load(Int(v.items.load(i * ABS_ITEM + I_U3)) + c)


@always_inline
def abs_col_bins[M: Bool, //](v: AbsView[M], col: Int, mode: Int) -> Int:
    """The bins of a column's codes: 1 for the node itself (every row code 0), 2 under a drawn threshold (3 when X
    holds a NaN: the last is the missing rows', as the binned splitter's last bin is; MISSING VALUES UNDER A DRAWN
    THRESHOLD, the comment block above `abs_minmax_block_missing`)."""
    if mode == ABS_MODE_SELF:
        return 1
    if v.random:
        comptime if M:
            return 3
        return 2
    return Int(v.nbins.load(col))


@always_inline
def abs_tried_bins[M: Bool, //](v: AbsView[M], col: Int) -> AbsCut:
    """A column's last code (`cut`: `abs_col_bins` - 1) and the bins tried as a split (`skip`: bins 0 .. skip - 1),
    read together. They are equal except under a drawn threshold with missing values, where the one candidate is bin
    0 (the numbers at most the threshold against the numbers above it): the bin that sends every number left and the
    missing rows right is the reference's untried edge case (sklearn/tree/_splitter.pyx:643)."""
    if v.random:
        comptime if M:
            return AbsCut(2, 1)
        return AbsCut(1, 1)
    var last = Int(v.nbins.load(col)) - 1
    return AbsCut(last, last)


@always_inline
def abs_drawn_left[M: Bool, //](v: AbsView[M], f: Int, col: Int) -> Bool:
    """THE SIDE node f's missing rows of column col are drawn to under a drawn threshold: the top bit of the draw
    after the threshold's (the same (tree, node, round) word and column: `abs_draw_col`), so the side is a function
    of the cell as the threshold is. Read only by a fit with missing values, once a (node, column)."""
    var word = abs_mix(bitcast[DType.uint32](v.nodes.load(f * ABS_NODE + N_HASH)), UInt32(col))
    return (abs_mix(word, UInt32(0x4D495353)) >> UInt32(31)) != UInt32(0)


@always_inline
def abs_code[M: Bool, //](v: AbsView[M], row: Int, col: Int, mode: Int, thr: Float32) -> Int:
    """A row's code in a column: its quantile bin, or 0 / 1 for at most / above the drawn threshold (the walk's
    compare, `x <= threshold` goes left). The split at bin b sends code <= b left."""
    if mode == ABS_MODE_SELF:
        return 0
    if v.random:
        var value = v.x.load(col * v.n_rows + row)
        comptime if M:
            # a NaN is the column's last code, tested by its bits before any compare reads it
            if missing_is(value):
                return 2
        if value <= thr:
            return 0
        return 1
    return Int(v.codes.load(col * v.n_rows + row))


@fieldwise_init
struct AbsCut(ImplicitlyCopyable, Movable):
    """A split's bin word as the two codes a row's is compared with (`abs_is_right`)."""

    var cut: Int
    var skip: Int


@always_inline
def abs_cut[M: Bool, //](v: AbsView[M], col: Int, b: Int) -> AbsCut:
    """The bin word b of a split on column col, read once before a loop over rows: the missing rows go left when it
    carries ABS_MISS_LEFT (their code, the column's last, is skipped), else they are where their code puts them. A fit
    without missing values has no such word: the cut is the bin."""
    comptime if M:
        if b >= ABS_MISS_LEFT:
            # the column's last code by `abs_col_bins`: the bin table's, or 2 under a drawn threshold
            return AbsCut(b - ABS_MISS_LEFT, abs_col_bins(v, col, ABS_MODE_CAND) - 1)
    return AbsCut(b, -1)


@always_inline
def abs_is_right[M: Bool](code: Int, at: AbsCut) -> Bool:
    """Whether a row of this code goes right of the split."""
    comptime if M:
        return code > at.cut and code != at.skip
    return code > at.cut


@always_inline
def abs_wide[M: Bool, //](v: AbsView[M]) -> Int:
    """The candidate words of a column slot with cells: a word a bin, and with missing values a second run of them,
    the same bins with the missing rows on the left."""
    comptime if M:
        return 2 * v.bmax
    return v.bmax


@always_inline
def abs_row[M: Bool, //](v: AbsView[M], o: Int, pos: Int) -> Int:
    return Int(v.order.load(o * v.slots + pos))


@always_inline
def abs_w[M: Bool, //](v: AbsView[M], row: Int) -> Int64:
    if v.weighted:
        return Int64(Int(v.wq.load(row)))
    return Int64(1)


@always_inline
def abs_y[M: Bool, //](v: AbsView[M], o: Int, row: Int) -> Int64:
    return Int64(Int(v.yq.load(o * v.n_rows + row)))


@always_inline
def abs_cell(cells: AL, at: Int) -> AbsSum:
    return AbsSum(cells.load(ABS_CELL * at), cells.load(ABS_CELL * at + 1), cells.load(ABS_CELL * at + 2))


@always_inline
def abs_cell_put(cells: AL, at: Int, value: AbsSum):
    cells.store(ABS_CELL * at, value.n)
    cells.store(ABS_CELL * at + 1, value.w)
    cells.store(ABS_CELL * at + 2, value.s)


@always_inline
def abs_side_cum[M: Bool](cells: AL, block: Int, b: Int, hi: Int, right: Bool) -> AbsSum:
    """A block's cumulative cell for a side of the split at bin b: code <= b, or (right) the rest up to bin hi. With
    the missing rows on the left (ABS_MISS_LEFT): code <= b and the last bin's own rows."""
    var bin = b
    comptime if M:
        if b >= ABS_MISS_LEFT:
            bin = b - ABS_MISS_LEFT
    var a = abs_cell(cells, block + bin)
    comptime if M:
        if b >= ABS_MISS_LEFT:
            var through = abs_cell(cells, block + hi)
            var numbers = abs_cell(cells, block + hi - 1)
            a = AbsSum(a.n + through.n - numbers.n, a.w + through.w - numbers.w, a.s + through.s - numbers.s)
    if not right:
        return a
    var t = abs_cell(cells, block + hi)
    return AbsSum(t.n - a.n, t.w - a.w, t.s - a.s)


@always_inline
def abs_region[M: Bool, //](v: AbsView[M], i: Int, c: Int, o: Int) -> Int:
    """The first cell of item i's slot c in output o: its K0 leaf blocks, then its super blocks, bmax cells each."""
    var k0 = Int(v.items.load(i * ABS_ITEM + I_K0))
    return Int(v.items.load(i * ABS_ITEM + I_CELLS)) + (c * v.n_out + o) * (k0 + abs_supers(k0)) * v.bmax


# ---------------------------------------------------------------------------------------------- the cells

@always_inline
def abs_fill_block[M: Bool, //](v: AbsView[M], i: Int, c: Int, blk: Int):
    """One (item, column slot, leaf block): its rows counted into the block's cells, cumulative over the bins, in
    every output. A chosen-split item of a node with no split writes nothing."""
    var at = i * ABS_ITEM
    var f = Int(v.items.load(at + I_NODE))
    var mode = Int(v.items.load(at + I_MODE))
    if mode == ABS_MODE_WINNER and v.best.load(f * ABS_BEST) < Int64(0):
        return
    var t0 = Int(v.items.load(at + I_T0))
    var start = Int(v.nodes.load(f * ABS_NODE + N_START))
    var count = Int(v.nodes.load(f * ABS_NODE + N_COUNT))
    var col = abs_item_col(v, i, c)
    var thr = abs_item_thr(v, i, c)
    var nb = abs_col_bins(v, col, mode)
    var lo = blk * t0
    var hi = min(lo + t0, count)
    for o in range(v.n_out):  # small-loop(the outputs)
        var cell = abs_region(v, i, c, o) + blk * v.bmax
        for b in range(nb):  # small-loop(the column's bins)
            abs_cell_put(v.cells, cell + b, AbsSum(Int64(0), Int64(0), Int64(0)))
        for p in range(lo, hi):  # small-loop(the leaf block's rows: at most T0)
            var row = abs_row(v, o, start + p)
            var k = ABS_CELL * (cell + abs_code(v, row, col, mode, thr))
            var w = abs_w(v, row)
            v.cells.store(k, v.cells.load(k) + Int64(1))
            v.cells.store(k + 1, v.cells.load(k + 1) + w)
            v.cells.store(k + 2, v.cells.load(k + 2) + w * abs_y(v, o, row))
        for b in range(1, nb):  # small-loop(the column's bins: cumulative)
            var below = abs_cell(v.cells, cell + b - 1)
            var here = abs_cell(v.cells, cell + b)
            abs_cell_put(v.cells, cell + b, AbsSum(here.n + below.n, here.w + below.w, here.s + below.s))


@always_inline
def abs_fill_super[M: Bool, //](v: AbsView[M], i: Int, c: Int, sb: Int):
    """One (item, column slot, super block): its leaf blocks made cumulative over the blocks before them in the super
    block, and the super block's own cells their total."""
    var at = i * ABS_ITEM
    var f = Int(v.items.load(at + I_NODE))
    var mode = Int(v.items.load(at + I_MODE))
    if mode == ABS_MODE_WINNER and v.best.load(f * ABS_BEST) < Int64(0):
        return
    var k0 = Int(v.items.load(at + I_K0))
    var nb = abs_col_bins(v, abs_item_col(v, i, c), mode)
    var first = sb * ABS_FAN
    var last = min(first + ABS_FAN, k0)
    for o in range(v.n_out):  # small-loop(the outputs)
        var region = abs_region(v, i, c, o)
        for b in range(nb):  # small-loop(the column's bins)
            var run = AbsSum(Int64(0), Int64(0), Int64(0))
            for blk in range(first, last):  # small-loop(the super block's leaf blocks: at most ABS_FAN)
                var here = abs_cell(v.cells, region + blk * v.bmax + b)
                run = AbsSum(run.n + here.n, run.w + here.w, run.s + here.s)
                abs_cell_put(v.cells, region + blk * v.bmax + b, run)
            abs_cell_put(v.cells, region + (k0 + sb) * v.bmax + b, run)


@always_inline
def abs_fill_node[M: Bool, //](v: AbsView[M], i: Int, c: Int):
    """One (item, column slot): its super blocks made cumulative over the node."""
    var at = i * ABS_ITEM
    var f = Int(v.items.load(at + I_NODE))
    var mode = Int(v.items.load(at + I_MODE))
    var k0 = Int(v.items.load(at + I_K0))
    if k0 == 0 or (mode == ABS_MODE_WINNER and v.best.load(f * ABS_BEST) < Int64(0)):
        return
    var k1 = abs_supers(k0)
    var nb = abs_col_bins(v, abs_item_col(v, i, c), mode)
    for o in range(v.n_out):  # small-loop(the outputs)
        var supers = abs_region(v, i, c, o) + k0 * v.bmax
        for b in range(nb):  # small-loop(the column's bins)
            var run = AbsSum(Int64(0), Int64(0), Int64(0))
            for sb in range(k1):  # small-loop(the node's super blocks: at most ABS_FAN)
                var here = abs_cell(v.cells, supers + sb * v.bmax + b)
                run = AbsSum(run.n + here.n, run.w + here.w, run.s + here.s)
                abs_cell_put(v.cells, supers + sb * v.bmax + b, run)


# ---------------------------------------------------------------------------------------------- a side's median

@always_inline
def abs_reached(cum: Int64, total: Int64, strict: Bool) -> Bool:
    """Whether a cumulative weight has reached half the total (strict: passed it)."""
    if strict:
        return Int64(2) * cum > total
    return Int64(2) * cum >= total


@always_inline
def abs_hit_rows[M: Bool, //](v: AbsView[M], o: Int, first: Int, last: Int, col: Int, b: Int, mode: Int, thr: Float32, right: Bool,
                 total: Int64, strict: Bool, before: AbsSum) -> AbsHit:
    """The walk over the positions [first, last) of output o's arrangement, entered with the side's sums `before`
    them: the first row of positive weight at which the side's cumulative weight reaches half of `total`."""
    var cum_w = before.w
    var cum_s = before.s
    var p = first
    var split_at = abs_cut(v, col, b)
    while p < last:  # small-loop(a leaf block's rows, or a small node's)
        var row = abs_row(v, o, p)
        if abs_is_right[M](abs_code(v, row, col, mode, thr), split_at) == right:
            var w = abs_w(v, row)
            cum_w += w
            cum_s += w * abs_y(v, o, row)
            if w > Int64(0) and abs_reached(cum_w, total, strict):
                return AbsHit(row, cum_w, cum_s)
        p += 1
    return AbsHit(-1, cum_w, cum_s)


@always_inline
def abs_hit_block[M: Bool, //](v: AbsView[M], o: Int, i: Int, c: Int, col: Int, b: Int, hi: Int, mode: Int, thr: Float32,
                  right: Bool, total: Int64, strict: Bool) -> AbsHit:
    """`abs_hit_rows` for a node with cells: the super block, then the leaf block, in which the half is reached (the
    cumulative cells), then that leaf block's rows."""
    var at = i * ABS_ITEM
    var f = Int(v.items.load(at + I_NODE))
    var t0 = Int(v.items.load(at + I_T0))
    var k0 = Int(v.items.load(at + I_K0))
    var k1 = abs_supers(k0)
    var start = Int(v.nodes.load(f * ABS_NODE + N_START))
    var count = Int(v.nodes.load(f * ABS_NODE + N_COUNT))
    var region = abs_region(v, i, c, o)
    var supers = region + k0 * v.bmax
    var zero = AbsSum(Int64(0), Int64(0), Int64(0))
    var before = zero
    var sb = 0
    while sb < k1 - 1:  # small-loop(the node's super blocks: at most ABS_FAN)
        var through = abs_side_cum[M](v.cells, supers + sb * v.bmax, b, hi, right)
        if abs_reached(through.w, total, strict):
            break
        before = through
        sb += 1
    var blk = sb * ABS_FAN
    var last = min(blk + ABS_FAN, k0) - 1
    var inside = zero
    while blk < last:  # small-loop(the super block's leaf blocks: at most ABS_FAN)
        var through = abs_side_cum[M](v.cells, region + blk * v.bmax, b, hi, right)
        if abs_reached(before.w + through.w, total, strict):
            break
        inside = through
        blk += 1
    var lo = blk * t0
    return abs_hit_rows(v, o, start + lo, start + min(lo + t0, count), col, b, mode, thr, right, total, strict,
                        AbsSum(before.n + inside.n, before.w + inside.w, before.s + inside.s))


@always_inline
def abs_totals[M: Bool, //](v: AbsView[M], o: Int, i: Int, c: Int, col: Int, b: Int, hi: Int, mode: Int, thr: Float32,
               right: Bool) -> AbsSum:
    """A side's rows, weight and weighted sum: the node's last cumulative cell, or (no cells) one pass over its rows."""
    var at = i * ABS_ITEM
    var f = Int(v.items.load(at + I_NODE))
    var k0 = Int(v.items.load(at + I_K0))
    if k0 > 0:
        return abs_side_cum[M](v.cells, abs_region(v, i, c, o) + (k0 + abs_supers(k0) - 1) * v.bmax, b, hi, right)
    var start = Int(v.nodes.load(f * ABS_NODE + N_START))
    var count = Int(v.nodes.load(f * ABS_NODE + N_COUNT))
    var sum = AbsSum(Int64(0), Int64(0), Int64(0))
    var split_at = abs_cut(v, col, b)
    for p in range(start, start + count):  # small-loop(a small node's rows: at most ABS_DIRECT)
        var row = abs_row(v, o, p)
        if abs_is_right[M](abs_code(v, row, col, mode, thr), split_at) == right:
            var w = abs_w(v, row)
            sum = AbsSum(sum.n + Int64(1), sum.w + w, sum.s + w * abs_y(v, o, row))
    return sum


@always_inline
def abs_hit[M: Bool, //](v: AbsView[M], o: Int, i: Int, c: Int, col: Int, b: Int, hi: Int, mode: Int, thr: Float32, right: Bool,
            total: Int64, strict: Bool) -> AbsHit:
    """The half of a side: by its cells, or (no cells) by one walk of the node's rows."""
    var at = i * ABS_ITEM
    if Int(v.items.load(at + I_K0)) > 0:
        return abs_hit_block(v, o, i, c, col, b, hi, mode, thr, right, total, strict)
    var f = Int(v.items.load(at + I_NODE))
    var start = Int(v.nodes.load(f * ABS_NODE + N_START))
    var count = Int(v.nodes.load(f * ABS_NODE + N_COUNT))
    return abs_hit_rows(v, o, start, start + count, col, b, mode, thr, right, total, strict,
                        AbsSum(Int64(0), Int64(0), Int64(0)))


@always_inline
def abs_side[M: Bool, //](v: AbsView[M], o: Int, i: Int, c: Int, col: Int, b: Int, hi: Int, mode: Int, thr: Float32,
             right: Bool) -> AbsSide:
    """One child of the split at bin b in output o (the module note's median rule). A side of no weight has no rows
    named (-1)."""
    var tot = abs_totals(v, o, i, c, col, b, hi, mode, thr, right)
    if tot.w <= Int64(0):
        return AbsSide(tot.n, tot.w, tot.s, Int64(0), Int64(0), -1, -1)
    var a = abs_hit(v, o, i, c, col, b, hi, mode, thr, right, tot.w, False)
    var row_b = a.row
    if Int64(2) * a.w_le == tot.w:
        row_b = abs_hit(v, o, i, c, col, b, hi, mode, thr, right, tot.w, True).row
    return AbsSide(tot.n, tot.w, tot.s, a.w_le, a.s_le, a.row, row_b)


@always_inline
def abs_sad[M: Bool, //](v: AbsView[M], o: Int, side: AbsSide) -> Int64:
    """The side's summed absolute deviations from its median, in target x weight units (the module note's identity)."""
    if side.row_a < 0:
        return Int64(0)
    return side.s - Int64(2) * side.s_le + abs_y(v, o, side.row_a) * (Int64(2) * side.w_le - side.w)


@always_inline
def abs_median[M: Bool, //](v: AbsView[M], o: Int, side: AbsSide) -> Float32:
    """The side's median as a float32: its median row's target, or the middle of its two (the constraint's own body
    of the two halves added, ensemble/monotonic_cst.mojo `mono_middle`: one rounding)."""
    var a = v.yv.load(side.row_a * v.n_out + o)
    if side.row_b == side.row_a or side.row_b < 0:
        return a
    return mono_middle(a, v.yv.load(side.row_b * v.n_out + o))


@always_inline
def abs_candidate[M: Bool, //](v: AbsView[M], i: Int, c: Int, col: Int, b: Int, hi: Int, thr: Float32) -> Int64:
    """The split of item i's slot c at bin b: its children's summed deviations over the outputs, or -1 when it is no
    split (a child short of min_samples_leaf rows, of the node's least weight or of any weight, or, on a constrained
    column, children that break the constraint or the node's bounds: scikit-learn's `check_monotonicity`)."""
    var f = Int(v.items.load(i * ABS_ITEM + I_NODE))
    var need = Int64(v.min_leaf)
    var least = abs_min_weight(v, f)
    var score = Int64(0)
    for o in range(v.n_out):  # small-loop(the outputs)
        var left = abs_side(v, o, i, c, col, b, hi, ABS_MODE_CAND, thr, False)
        if left.n < need or left.row_a < 0 or left.w < least:
            return Int64(-1)
        var right = abs_side(v, o, i, c, col, b, hi, ABS_MODE_CAND, thr, True)
        if right.n < need or right.row_a < 0 or right.w < least:
            return Int64(-1)
        if v.mono and o == 0:
            var cst = v.cst.load(col)
            if cst != Int32(0) and not mono_split_ok(cst, v.bounds.load(2 * f), v.bounds.load(2 * f + 1),
                                                     abs_median(v, 0, left), abs_median(v, 0, right)):
                return Int64(-1)
        score += abs_sad(v, o, left) + abs_sad(v, o, right)
    return score


# ---------------------------------------------------------------------------------------------- the candidates

@always_inline
def abs_candidate_bin[M: Bool, //](v: AbsView[M], i: Int, c: Int, word: Int, cand: AL):
    """One (item, column slot, candidate word) of a node with cells: the score of the word's bin into `cand` (-1: no
    split; a bin past the column's last split, or one that holds no row of the node, is none). The words from bmax on
    (`abs_wide`) are the bins again with the missing rows on the left: none for a node that holds no missing row in
    the column, nor for a bin with no number at or below it (the missing rows alone: the split that sends every number
    left and them right, already tried)."""
    var at = i * ABS_ITEM
    var slot = (Int(v.items.load(at + I_U4)) + c) * abs_wide(v) + word
    var col = abs_item_col(v, i, c)
    var span = abs_tried_bins(v, col)
    var hi = span.cut
    var b = word
    comptime if M:
        if word >= v.bmax:
            b = word - v.bmax
    if b >= span.skip:
        cand.store(slot, Int64(-1))
        return
    if b > 0:
        var k0 = Int(v.items.load(at + I_K0))
        var top = abs_region(v, i, c, 0) + (k0 + abs_supers(k0) - 1) * v.bmax
        if v.cells.load(ABS_CELL * (top + b)) == v.cells.load(ABS_CELL * (top + b - 1)):
            cand.store(slot, Int64(-1))
            return
    var split = b
    comptime if M:
        if word >= v.bmax:
            var last = Int(v.items.load(at + I_K0))
            var node = abs_region(v, i, c, 0) + (last + abs_supers(last) - 1) * v.bmax
            if (v.cells.load(ABS_CELL * (node + hi)) == v.cells.load(ABS_CELL * (node + hi - 1))
                    or v.cells.load(ABS_CELL * (node + b)) == Int64(0)):
                cand.store(slot, Int64(-1))
                return
            if v.random:
                # a drawn threshold tries ONE side, the cell's drawn one (`abs_candidate_col` reads this word only
                # when it is 'left'): no score is formed for the other
                if not abs_drawn_left(v, Int(v.items.load(at + I_NODE)), col):
                    cand.store(slot, Int64(-1))
                    return
            split = b + ABS_MISS_LEFT
    cand.store(slot, abs_candidate(v, i, c, col, split, hi, abs_item_thr(v, i, c)))


@always_inline
def abs_holds_missing[M: Bool, //](v: AbsView[M], start: Int, count: Int, col: Int, hi: Int, thr: Float32) -> Bool:
    """Whether a small node's run holds a row whose value in column col is missing (its code is the last bin, hi).
    Called by a fit with missing values alone. (Lane w1101c: the code by `abs_code`, so a drawn threshold's rows are
    read too; `thr` is the column's threshold there, unread by the binned splitter.)"""
    for p in range(start, start + count):  # small-loop(a small node's rows: at most ABS_DIRECT)
        if abs_code(v, abs_row(v, 0, p), col, ABS_MODE_CAND, thr) == hi:
            return True
    return False


@always_inline
def abs_candidate_col[M: Bool, //](v: AbsView[M], i: Int, c: Int, cand: AL, colbest: AL):
    """One (item, column slot): its best bin into `colbest` [score, bin] (-1: none), the lowest bin among equal
    scores. A node with cells reads its bins' scores; a small node tries each distinct bin its rows hold."""
    var at = i * ABS_ITEM
    var slot = 2 * (Int(v.items.load(at + I_U3)) + c)
    var col = abs_item_col(v, i, c)
    var span = abs_tried_bins(v, col)
    var hi = span.cut
    var tried = span.skip
    var best = Int64(-1)
    var bin = 0
    if Int(v.items.load(at + I_K0)) > 0:
        var first = (Int(v.items.load(at + I_U4)) + c) * abs_wide(v)
        for b in range(hi):  # small-loop(the column's bins)
            var s = cand.load(first + b)
            if s >= Int64(0) and (best < Int64(0) or s < best):
                best = s
                bin = b
        comptime if M:
            if v.random:
                # a drawn threshold (its bin 1, never tried, is the -1 `abs_candidate_bin` wrote): ONE side, the
                # cell's drawn one. A node that holds a missing row in the column (its cumulative cells: the last
                # code's count) and draws 'left' has the left word alone as its candidate, split or not; every other
                # node keeps bin 0 as scored above.
                var k0 = Int(v.items.load(at + I_K0))
                var node = abs_region(v, i, c, 0) + (k0 + abs_supers(k0) - 1) * v.bmax
                if (v.cells.load(ABS_CELL * (node + hi)) != v.cells.load(ABS_CELL * (node + hi - 1))
                        and abs_drawn_left(v, Int(v.items.load(at + I_NODE)), col)):
                    best = cand.load(first + v.bmax)
                    bin = ABS_MISS_LEFT
            else:
                for b in range(hi):  # small-loop(the column's bins, the missing rows on the left)
                    var other = cand.load(first + v.bmax + b)
                    if other >= Int64(0) and (best < Int64(0) or other < best):
                        best = other
                        bin = b + ABS_MISS_LEFT
    else:
        var f = Int(v.items.load(at + I_NODE))
        var start = Int(v.nodes.load(f * ABS_NODE + N_START))
        var count = Int(v.nodes.load(f * ABS_NODE + N_COUNT))
        var thr = abs_item_thr(v, i, c)
        var gone = False
        comptime if M:
            gone = abs_holds_missing(v, start, count, col, hi, thr)
        for p in range(count):  # small-loop(a small node's rows: at most ABS_DIRECT)
            var b = abs_code(v, abs_row(v, 0, start + p), col, ABS_MODE_CAND, thr)
            if b >= tried:
                continue
            var seen = False
            for q in range(p):  # small-loop(the rows before it: has this bin been tried)
                if abs_code(v, abs_row(v, 0, start + q), col, ABS_MODE_CAND, thr) == b:
                    seen = True
                    break
            if seen:
                continue
            var s = abs_candidate(v, i, c, col, b, hi, thr)
            if s >= Int64(0) and (best < Int64(0) or s < best or (s == best and b < bin)):
                best = s
                bin = b
            comptime if M:
                if not gone:
                    continue
                # the same bin with the missing rows on the left: its word is above every plain bin's, so an equal
                # score keeps the right side
                var word = b + ABS_MISS_LEFT
                if v.random:
                    # a drawn threshold: ONE side, the cell's drawn one; bin 0 is the only bin tried, so `best` is its
                    # plain score here, kept when the draw is 'right' and replaced, split or not, when it is 'left'
                    if abs_drawn_left(v, f, col):
                        best = abs_candidate(v, i, c, col, word, hi, thr)
                        bin = word
                    continue
                var other = abs_candidate(v, i, c, col, word, hi, thr)
                if other >= Int64(0) and (best < Int64(0) or other < best or (other == best and word < bin)):
                    best = other
                    bin = word
    colbest.store(slot, best)
    colbest.store(slot + 1, Int64(bin))


@always_inline
def abs_merge_item[M: Bool, //](v: AbsView[M], i: Int, colbest: AL):
    """One item: its columns' best bins merged into its node's best split (the smallest score, then the lowest column
    number). A node's items come in successive launches, so one thread writes a node's words at a time."""
    var at = i * ABS_ITEM
    var f = Int(v.items.load(at + I_NODE))
    var first = Int(v.items.load(at + I_U3))
    var score = v.best.load(f * ABS_BEST)
    var col = Int(v.best.load(f * ABS_BEST + 1))
    var bin = v.best.load(f * ABS_BEST + 2)
    var thr = v.best.load(f * ABS_BEST + 3)
    for c in range(Int(v.items.load(at + I_NC))):  # small-loop(the item's column slots)
        var s = colbest.load(2 * (first + c))
        if s < Int64(0):
            continue
        var here = abs_item_col(v, i, c)
        if score < Int64(0) or s < score or (s == score and here < col):
            score = s
            col = here
            bin = colbest.load(2 * (first + c) + 1)
            thr = Int64(0)
            if v.random:
                thr = Int64(Int(bitcast[DType.uint32](v.thr.load(first + c))))
    v.best.store(f * ABS_BEST, score)
    v.best.store(f * ABS_BEST + 1, Int64(col))
    v.best.store(f * ABS_BEST + 2, bin)
    v.best.store(f * ABS_BEST + 3, thr)


@always_inline
def abs_value_word[M: Bool, //](v: AbsView[M], o: Int, side: AbsSide) -> Int64:
    """The float32 bits of a side's median (0 for a side of no weight), read where the targets lie."""
    return Int64(0) if side.row_a < 0 else Int64(Int(bitcast[DType.uint32](abs_median(v, o, side))))


@always_inline
def abs_range_middle[M: Bool, //](v: AbsView[M], i: Int, col: Int, b: Int, hi: Int) -> Int:
    """The bin a chosen split at bin b STORES (the binned splitter): the middle of the bins that part the node's rows
    as b does, b up to the bin below the next one the node holds a row in. The rule of this class for every criterion
    (audit w1048a; ensemble/decisiontree/batched_levelalgo/split.mojo `select_split_range_midpoint`: "several
    thresholds can be equally good for the training data while still routing future inference values differently.
    Select the middle split in that equivalent range", start + (end - start + 1) // 2): the training rows go to the
    same sides, and an unseen value between two of the node's values is routed from the middle, not from an edge.
    Once a split node, in its detail thread: at most the column's bins of cell reads, or a small node's rows."""
    var at = i * ABS_ITEM
    var k0 = Int(v.items.load(at + I_K0))
    var next = hi
    if k0 > 0:
        var top = abs_region(v, i, 0, 0) + (k0 + abs_supers(k0) - 1) * v.bmax
        var through = v.cells.load(ABS_CELL * (top + b))
        next = b + 1
        while next < hi and v.cells.load(ABS_CELL * (top + next)) == through:  # small-loop(the column's bins)
            next += 1
    else:
        var f = Int(v.items.load(at + I_NODE))
        var start = Int(v.nodes.load(f * ABS_NODE + N_START))
        for p in range(Int(v.nodes.load(f * ABS_NODE + N_COUNT))):  # small-loop(a small node's rows)
            var code = abs_code(v, abs_row(v, 0, start + p), col, ABS_MODE_WINNER, Float32(0))
            if code > b and code < next:
                next = code
    return b + (next - b) // 2


@always_inline
def abs_missing_middle[M: Bool, //](v: AbsView[M], i: Int, col: Int, word: Int, hi: Int) -> Int:
    """`abs_range_middle` of a fit with missing values: the split's word with its bin moved to the middle one. A split
    that sends every number left and the missing rows right stores the last bin of numbers, whose value is the largest
    finite float32 (missing_side.mojo MISSING_ALL_LEFT: a value above every one the node saw goes with the numbers)."""
    var side = ABS_MISS_LEFT if word >= ABS_MISS_LEFT else 0
    var b = word - side
    var at = i * ABS_ITEM
    var k0 = Int(v.items.load(at + I_K0))
    var beyond = False  # whether the node holds a number above bin b
    if k0 > 0:
        var top = abs_region(v, i, 0, 0) + (k0 + abs_supers(k0) - 1) * v.bmax
        beyond = v.cells.load(ABS_CELL * (top + hi - 1)) != v.cells.load(ABS_CELL * (top + b))
    else:
        var start = Int(v.nodes.load(Int(v.items.load(at + I_NODE)) * ABS_NODE + N_START))
        for p in range(Int(v.nodes.load(Int(v.items.load(at + I_NODE)) * ABS_NODE + N_COUNT))):  # small-loop(a small node's rows)
            var code = Int(v.codes.load(col * v.n_rows + abs_row(v, 0, start + p)))
            if code > b and code < hi:
                beyond = True
    if not beyond:
        return hi - 1 + side
    return abs_range_middle(v, i, col, b, hi) + side


@always_inline
def abs_no_missing[M: Bool, //](v: AbsView[M], i: Int, col: Int, hi: Int, thr: Float32) -> Bool:
    """Whether item i's node holds no missing row in its chosen split's column: the model then stores the side of the
    child with more rows (missing_side.mojo `missing_goes_left_bit`)."""
    var at = i * ABS_ITEM
    var k0 = Int(v.items.load(at + I_K0))
    if k0 > 0:
        var top = abs_region(v, i, 0, 0) + (k0 + abs_supers(k0) - 1) * v.bmax
        return v.cells.load(ABS_CELL * (top + hi)) == v.cells.load(ABS_CELL * (top + hi - 1))
    var f = Int(v.items.load(at + I_NODE))
    return not abs_holds_missing(v, Int(v.nodes.load(f * ABS_NODE + N_START)),
                                 Int(v.nodes.load(f * ABS_NODE + N_COUNT)), col, hi, thr)


@always_inline
def abs_detail[M: Bool, //](v: AbsView[M], i: Int, det: AL):
    """One item of the chosen splits, or of the nodes themselves: the node's detail words (ABS_DETAIL_HEAD, then
    ABS_DETAIL_SIDE a side and output). The node itself is written as a left side holding every row."""
    var at = i * ABS_ITEM
    var f = Int(v.items.load(at + I_NODE))
    var mode = Int(v.items.load(at + I_MODE))
    var d = f * (ABS_DETAIL_HEAD + 2 * ABS_DETAIL_SIDE * v.n_out)
    var col = 0
    var b = 0
    var hi = 0
    var thr = Float32(0)
    if mode == ABS_MODE_WINNER:
        if v.best.load(f * ABS_BEST) < Int64(0):
            det.store(d, Int64(0))
            return
        col = Int(v.best.load(f * ABS_BEST + 1))
        b = Int(v.best.load(f * ABS_BEST + 2))
        hi = abs_col_bins(v, col, mode) - 1
        thr = abs_item_thr(v, i, 0)
        if not v.random:
            # the same rows on each side; the stored bin is the range's middle
            comptime if M:
                b = abs_missing_middle(v, i, col, b, hi)
            else:
                b = abs_range_middle(v, i, col, b, hi)
    det.store(d + 1, Int64(col))
    det.store(d + 2, Int64(b))
    comptime if M:
        if mode == ABS_MODE_WINNER and abs_no_missing(v, i, col, hi, thr):
            det.store(d + 2, Int64(b + ABS_MISS_NONE))
    det.store(d + 3, Int64(Int(bitcast[DType.uint32](thr))))
    for o in range(v.n_out):  # small-loop(the outputs)
        var left = abs_side(v, o, i, 0, col, b, hi, mode, thr, False)
        var k = d + ABS_DETAIL_HEAD + ABS_DETAIL_SIDE * o
        if o == 0:
            det.store(d, left.n)
        det.store(k, left.w)
        det.store(k + 1, abs_sad(v, o, left))
        det.store(k + 2, abs_value_word(v, o, left))
        if mode == ABS_MODE_WINNER:
            var right = abs_side(v, o, i, 0, col, b, hi, mode, thr, True)
            k = d + ABS_DETAIL_HEAD + ABS_DETAIL_SIDE * (v.n_out + o)
            det.store(k, right.w)
            det.store(k + 1, abs_sad(v, o, right))
            det.store(k + 2, abs_value_word(v, o, right))


# ---------------------------------------------------------------------------------------------- drawn thresholds

@always_inline
def abs_minmax_block[M: Bool, //](v: AbsView[M], i: Int, c: Int, blk: Int, mm: AF):
    """One (item, column slot, leaf block) under the drawn-threshold splitter: the least and the greatest value of
    the column over the block's rows, into `mm` at the unit's two words."""
    var at = i * ABS_ITEM
    var f = Int(v.items.load(at + I_NODE))
    var t0 = Int(v.items.load(at + I_T0))
    var k0 = Int(v.items.load(at + I_K0))
    var start = Int(v.nodes.load(f * ABS_NODE + N_START))
    var count = Int(v.nodes.load(f * ABS_NODE + N_COUNT))
    var col = abs_item_col(v, i, c)
    var lo = blk * t0
    var first = v.x.load(col * v.n_rows + abs_row(v, 0, start + lo))
    var least = first
    var most = first
    for p in range(lo + 1, min(lo + t0, count)):  # small-loop(the leaf block's rows)
        var value = v.x.load(col * v.n_rows + abs_row(v, 0, start + p))
        if value < least:
            least = value
        if value > most:
            most = value
    var u = 2 * (Int(v.items.load(at + I_U1)) + c * k0 + blk)
    mm.store(u, least)
    mm.store(u + 1, most)


@always_inline
def abs_draw_col[M: Bool, //](v: AbsView[M], i: Int, c: Int, mm: AF):
    """One (item, column slot) under the drawn-threshold splitter: the column's least and greatest value over the
    node (its leaf blocks' words, or a small node's rows) and the threshold drawn between them, hashed from the
    node's word and the column number, into `thr`."""
    var at = i * ABS_ITEM
    var f = Int(v.items.load(at + I_NODE))
    var k0 = Int(v.items.load(at + I_K0))
    var col = abs_item_col(v, i, c)
    var least = Float32(0)
    var most = Float32(0)
    if k0 > 0:
        var u = 2 * (Int(v.items.load(at + I_U1)) + c * k0)
        least = mm.load(u)
        most = mm.load(u + 1)
        for blk in range(1, k0):  # small-loop(the node's leaf blocks: at most ABS_FAN x ABS_FAN)
            if mm.load(u + 2 * blk) < least:
                least = mm.load(u + 2 * blk)
            if mm.load(u + 2 * blk + 1) > most:
                most = mm.load(u + 2 * blk + 1)
    else:
        var start = Int(v.nodes.load(f * ABS_NODE + N_START))
        least = v.x.load(col * v.n_rows + abs_row(v, 0, start))
        most = least
        for p in range(1, Int(v.nodes.load(f * ABS_NODE + N_COUNT))):  # small-loop(a small node's rows)
            var value = v.x.load(col * v.n_rows + abs_row(v, 0, start + p))
            if value < least:
                least = value
            if value > most:
                most = value
    var word = abs_mix(bitcast[DType.uint32](v.nodes.load(f * ABS_NODE + N_HASH)), UInt32(col))
    v.thr.store(Int(v.items.load(at + I_U3)) + c, abs_threshold(least, most, word))


# MISSING VALUES UNDER A DRAWN THRESHOLD (lane w1101c; scikit-learn 1.9.1's random splitter, restated in
# extratrees/impl/decisiontree/batched_levelalgo/missing_draw.mojo): the threshold is drawn between the least and the
# greatest NON-missing value of the node; the node's missing rows of the column all go to ONE drawn side
# (`abs_drawn_left`); the bin that sends every number left and the missing rows right is not tried. A column whose
# node rows are all missing is no split; one that holds one number and missing rows draws that number (the numbers go
# left) and is a split only when the missing rows are drawn right. Here: a row's code is 0 / 1 for a number at most /
# above the threshold and 2 for a NaN (`abs_code`), the column has three bins (`abs_col_bins`), bin 0 alone is tried
# (`abs_tried_bins`) with the drawn side (`abs_candidate_bin`, `abs_candidate_col`), and the chosen split's word
# carries the side as the binned splitter's does (ABS_MISS_LEFT, ABS_MISS_NONE), so the detail, the plan's stored
# side and the partition are the ones a binned fit with missing values runs. The two functions below are the range
# and the draw of such a fit: second functions, so `abs_minmax_block` and `abs_draw_col` keep their statements.

@always_inline
def abs_minmax_block_missing[M: Bool, //](v: AbsView[M], i: Int, c: Int, blk: Int, mm: AF):
    """`abs_minmax_block` over the block's rows whose value is not a NaN. A block of missing rows alone writes the
    largest finite float32 as its least and the smallest as its greatest (least above greatest: no number)."""
    var at = i * ABS_ITEM
    var f = Int(v.items.load(at + I_NODE))
    var t0 = Int(v.items.load(at + I_T0))
    var k0 = Int(v.items.load(at + I_K0))
    var start = Int(v.nodes.load(f * ABS_NODE + N_START))
    var count = Int(v.nodes.load(f * ABS_NODE + N_COUNT))
    var col = abs_item_col(v, i, c)
    var lo = blk * t0
    var least = bitcast[DType.float32](UInt32(0x7F7FFFFF))
    var most = bitcast[DType.float32](UInt32(0xFF7FFFFF))
    for p in range(lo, min(lo + t0, count)):  # small-loop(the leaf block's rows)
        var value = v.x.load(col * v.n_rows + abs_row(v, 0, start + p))
        if missing_is(value):
            continue
        if value < least:
            least = value
        if value > most:
            most = value
    var u = 2 * (Int(v.items.load(at + I_U1)) + c * k0 + blk)
    mm.store(u, least)
    mm.store(u + 1, most)


@always_inline
def abs_draw_col_missing[M: Bool, //](v: AbsView[M], i: Int, c: Int, mm: AF):
    """`abs_draw_col` of a fit whose X holds a NaN: the range over the node's numbers alone, the same draw. A column
    with no number in the node gets the largest finite float32 as its threshold: no row is at most it or above it
    (its rows are all code 2), so neither side of bin 0 holds a row and the column is no split."""
    var at = i * ABS_ITEM
    var f = Int(v.items.load(at + I_NODE))
    var k0 = Int(v.items.load(at + I_K0))
    var col = abs_item_col(v, i, c)
    var least = bitcast[DType.float32](UInt32(0x7F7FFFFF))
    var most = bitcast[DType.float32](UInt32(0xFF7FFFFF))
    if k0 > 0:
        var u = 2 * (Int(v.items.load(at + I_U1)) + c * k0)
        for blk in range(k0):  # small-loop(the node's leaf blocks: at most ABS_FAN x ABS_FAN)
            if mm.load(u + 2 * blk) < least:
                least = mm.load(u + 2 * blk)
            if mm.load(u + 2 * blk + 1) > most:
                most = mm.load(u + 2 * blk + 1)
    else:
        var start = Int(v.nodes.load(f * ABS_NODE + N_START))
        for p in range(Int(v.nodes.load(f * ABS_NODE + N_COUNT))):  # small-loop(a small node's rows)
            var value = v.x.load(col * v.n_rows + abs_row(v, 0, start + p))
            if missing_is(value):
                continue
            if value < least:
                least = value
            if value > most:
                most = value
    var thr = bitcast[DType.float32](UInt32(0x7F7FFFFF))
    if not (most < least):
        var word = abs_mix(bitcast[DType.uint32](v.nodes.load(f * ABS_NODE + N_HASH)), UInt32(col))
        thr = abs_threshold(least, most, word)
    v.thr.store(Int(v.items.load(at + I_U3)) + c, thr)


# ---------------------------------------------------------------------------------------------- the partition

@always_inline
def abs_flag_rows[M: Bool, //](v: AbsView[M], pnodes: AI, count: Int, u: Int, o: Int, flags: AI):
    """One partition unit (ABS_PART_ROWS positions of a split node's run in output o): 1 at each position whose row
    goes left."""
    var n = abs_find(pnodes, count, ABS_PNODE, P_UNIT, u)
    var at = n * ABS_PNODE
    var start = Int(pnodes.load(at + P_START))
    var col = Int(pnodes.load(at + P_COL))
    var bin = Int(pnodes.load(at + P_BIN))
    var thr = bitcast[DType.float32](pnodes.load(at + P_THR))
    var lo = (u - Int(pnodes.load(at + P_UNIT))) * ABS_PART_ROWS
    var hi = min(lo + ABS_PART_ROWS, Int(pnodes.load(at + P_COUNT)))
    var split_at = abs_cut(v, col, bin)
    for p in range(lo, hi):  # small-loop(the unit's rows)
        var right = abs_is_right[M](abs_code(v, abs_row(v, o, start + p), col, ABS_MODE_CAND, thr), split_at)
        flags.store(start + p, Int32(0) if right else Int32(1))


@always_inline
def abs_scatter_rows[M: Bool, //](v: AbsView[M], pnodes: AI, count: Int, u: Int, o: Int, scan: AI, dst: AI):
    """One partition unit: each of its rows to its place in the next level's arrangement, the left rows first and
    both sides in their old order (so each child's run stays ascending in its output). `scan` holds the exclusive
    prefix counts of the left flags (one word past the last position)."""
    var n = abs_find(pnodes, count, ABS_PNODE, P_UNIT, u)
    var at = n * ABS_PNODE
    var start = Int(pnodes.load(at + P_START))
    var n_left = Int(pnodes.load(at + P_LEFT))
    var lo = (u - Int(pnodes.load(at + P_UNIT))) * ABS_PART_ROWS
    var hi = min(lo + ABS_PART_ROWS, Int(pnodes.load(at + P_COUNT)))
    var base = Int(scan.load(start))
    for p in range(lo, hi):  # small-loop(the unit's rows)
        var before = Int(scan.load(start + p)) - base
        var place = start + n_left + p - before
        if Int(scan.load(start + p + 1)) - base > before:
            place = start + before
        dst.store(o * v.slots + place, v.order.load(o * v.slots + start + p))


# ---------------------------------------------------------------------------------------------- a launch's units
# One function a launch: unit u of the round's items to its (item, column slot, block or bin), then the cell above.
# A device thread and a host task both call these, so the two columns walk the units by the same statements.

@always_inline
def abs_unit_fill[M: Bool, //](v: AbsView[M], n_items: Int, u: Int):
    """Unit u of the (column slot, leaf block) units: `abs_fill_block`."""
    var i = abs_find(v.items, n_items, ABS_ITEM, I_U1, u)
    var k0 = Int(v.items.load(i * ABS_ITEM + I_K0))
    var local = u - Int(v.items.load(i * ABS_ITEM + I_U1))
    abs_fill_block(v, i, local // k0, local % k0)


@always_inline
def abs_unit_minmax[M: Bool, //](v: AbsView[M], n_items: Int, u: Int, mm: AF):
    """Unit u of the (column slot, leaf block) units: `abs_minmax_block`."""
    var i = abs_find(v.items, n_items, ABS_ITEM, I_U1, u)
    var k0 = Int(v.items.load(i * ABS_ITEM + I_K0))
    var local = u - Int(v.items.load(i * ABS_ITEM + I_U1))
    comptime if M:
        abs_minmax_block_missing(v, i, local // k0, local % k0, mm)
    else:
        abs_minmax_block(v, i, local // k0, local % k0, mm)


@always_inline
def abs_unit_super[M: Bool, //](v: AbsView[M], n_items: Int, u: Int):
    """Unit u of the (column slot, super block) units: `abs_fill_super`."""
    var i = abs_find(v.items, n_items, ABS_ITEM, I_U2, u)
    var k1 = abs_supers(Int(v.items.load(i * ABS_ITEM + I_K0)))
    var local = u - Int(v.items.load(i * ABS_ITEM + I_U2))
    abs_fill_super(v, i, local // k1, local % k1)


@always_inline
def abs_unit_node[M: Bool, //](v: AbsView[M], n_items: Int, u: Int):
    """Unit u of the column slots: `abs_fill_node` (a slot without cells does nothing)."""
    var i = abs_find(v.items, n_items, ABS_ITEM, I_U3, u)
    abs_fill_node(v, i, u - Int(v.items.load(i * ABS_ITEM + I_U3)))


@always_inline
def abs_unit_draw[M: Bool, //](v: AbsView[M], n_items: Int, u: Int, mm: AF):
    """Unit u of the column slots: `abs_draw_col`."""
    var i = abs_find(v.items, n_items, ABS_ITEM, I_U3, u)
    comptime if M:
        abs_draw_col_missing(v, i, u - Int(v.items.load(i * ABS_ITEM + I_U3)), mm)
    else:
        abs_draw_col(v, i, u - Int(v.items.load(i * ABS_ITEM + I_U3)), mm)


@always_inline
def abs_unit_bin[M: Bool, //](v: AbsView[M], n_items: Int, u: Int, cand: AL):
    """Unit u of the (column slot with cells, candidate word) units: `abs_candidate_bin`."""
    var wide = abs_wide(v)
    var q = u // wide
    var i = abs_find(v.items, n_items, ABS_ITEM, I_U4, q)
    abs_candidate_bin(v, i, q - Int(v.items.load(i * ABS_ITEM + I_U4)), u % wide, cand)


@always_inline
def abs_unit_col[M: Bool, //](v: AbsView[M], n_items: Int, u: Int, cand: AL, colbest: AL):
    """Unit u of the column slots: `abs_candidate_col`."""
    var i = abs_find(v.items, n_items, ABS_ITEM, I_U3, u)
    abs_candidate_col(v, i, u - Int(v.items.load(i * ABS_ITEM + I_U3)), cand, colbest)


# ---------------------------------------------------------------------------------------------- once a fit or tree

@always_inline
def abs_bin_of(values: AF, base: Int, n: Int, element: Float32) -> Int:
    """The bin of a value among a column's n ascending split values at `base`: the first whose value is not below it,
    the last for a value past them all (the forest's rule, ensemble/host/rf_oracle.mojo `host_lower_bound`: the same
    statements, so `code <= b` is `x <= values[b]`, the walk's compare)."""
    var start = 0
    var end = n - 1
    while start < end:  # small-loop(binary search over the column's split values)
        var mid = (start + end) // 2
        if values.load(base + mid) < element:
            start = mid + 1
        else:
            end = mid
    return start


@always_inline
def abs_code_cell[MISSING: Bool](cell: Int, n_rows: Int, stride: Int, x: AF, values: AF, nbins: AI, codes: AI):
    """One cell of the column-major X: its bin into `codes` (a device launch's thread; the CPU column takes the
    forest's own binned matrix, which holds these words). MISSING: a NaN's bin is the column's last and every number
    is binned among those before it (`bin_dataset_missing_kernel`)."""
    var col = cell // n_rows
    comptime if MISSING:
        var last = Int(nbins.load(col)) - 1
        var value = x.load(cell)
        var bin = last
        if not missing_is(value):
            bin = abs_bin_of(values, col * stride, last, value)
        codes.store(cell, Int32(bin))
        return
    codes.store(cell, Int32(abs_bin_of(values, col * stride, Int(nbins.load(col)), x.load(cell))))


@always_inline
def abs_quant_row(row: Int, n_out: Int, yv: AF, w: AF, yq: AI, wq: AI, n_rows: Int, y_top: Int, y_frac: Int,
                  w_top: Int, w_frac: Int, weighted: Bool):
    """One row's quantized targets and weight."""
    for o in range(n_out):  # small-loop(the outputs)
        yq.store(o * n_rows + row, Int32(Int(abs_quant(bitcast[DType.uint32](yv.load(row * n_out + o)), y_top, y_frac))))
    if weighted:
        wq.store(row, Int32(Int(abs_quant(bitcast[DType.uint32](w.load(row)), w_top, w_frac))))


@always_inline
def abs_magnitude(value: Float32) -> Int32:
    """A float32's bits without its sign: an integer whose order is the magnitude's (a NaN above every number)."""
    return Int32(Int(bitcast[DType.uint32](value) & UInt32(0x7FFFFFFF)))


@always_inline
def abs_sort_word(p: Int, o: Int, n_out: Int, drawn: AI, yv: AF, keys: AU, values: AU):
    """Slot p's sort pair in output o: its row's target key, and the slot."""
    keys.store(p, abs_key(bitcast[DType.uint32](yv.load(Int(drawn.load(p)) * n_out + o))))
    values.store(p, UInt32(p))


@always_inline
def abs_tree_word(p: Int, sampled: Int, values: AU, keys: AU):
    """Sorted place p's second key: the tree its slot belongs to."""
    keys.store(p, UInt32(Int(values.load(p)) // sampled))


@always_inline
def abs_place_word(p: Int, o: Int, slots: Int, drawn: AI, values: AU, order: AI):
    """Sorted place p of output o: the row its slot drew."""
    order.store(o * slots + p, drawn.load(Int(values.load(p))))
