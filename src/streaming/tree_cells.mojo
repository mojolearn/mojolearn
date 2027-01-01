# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOEFFDING TREES, one function a launch; a host task's turn and a device thread run the same ones (streaming/cells.mojo). The driver and the
order of the launches: streaming/learn.mojo. The words: streaming/words.mojo.

THE ALGORITHM (P. Domingos and G. Hulten, Mining High-Speed Data Streams, KDD 2000) takes the rows one after another: a row goes to its leaf and into
the leaf's statistics, and a leaf that has taken `grace_period` more rows splits where the best feature's merit passes the second's by more than
Hoeffding's bound. WHAT DEPENDS ON THE ORDER, and what does not:

  between two splits the tree stands still, so every row's leaf, its features' statistics and what the naive Bayes says of it are found side by
  side, a row, a feature or a class each; a feature's mean and sum of squares are folded over the rows in order by one unit
  the next split is a decision that reads every feature and moves the rows after it, so a round ends at the row where a leaf seeks one

A ROUND is therefore the rows up to the next row at which a leaf seeks a split, or a detector finds a change: exactly what one row after another
would have done, whatever the batches are. A member of an ensemble has its own rows, so the members go on side by side.

A ROUND IS DONE AGAIN where a detector finds a change before its last row: a detector reads what the leaves answered, which needs the round's
statistics; the member is put back as it stood and the round ends at that row (`judge`, `restored`).

THE NUMBERING of the nodes and leaves is by the order of the splits, the lowest free places first, so a record does not depend on the batches
either. No allocation, no state outside the record."""
from core.d64_words import (
    D64, D64_HALF, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_int, dge, dgt, dle, dlog, dlt, dmax, dmin, dmul, dsqrt,
    dsub, dto_f32, dto_int,
)
from optimize.word_column import WordP
from randstreams.stream import (
    rs_permutation_half, rs_permutation_walk, rs_poisson_at, rs_poisson_consts, rs_stream,
)
from streaming.drift_cells import adwin_begin, adwin_fold, adwin_mean
from streaming.split_cells import (
    Moments, bound_of, class_first, class_fold, class_likelihood, class_offer, merit_span, moments_at, moments_fold, moments_less, moments_put,
    moments_variance, number_first, number_fold, number_offer, number_seen,
)
from streaming.words import (
    AC_DRIFT, AC_PRUNE, AC_START, AC_SWITCH, AC_WARN, AD_INNER, AD_WIDTH, FR_ACTS, FR_AFTER, FR_AT, FR_BASE, FR_BAYES, FR_BIRTHS, FR_C, FR_D, FR_DETECTORS,
    FR_GIVEN, FR_HEAD, FR_KEPT, FR_KIND, FR_LABELS, FR_LANES, FR_LATE, FR_LEAF, FR_LEAVES, FR_LEAVES_AT, FR_LIKELY, FR_LINE, FR_LINES, FR_LOOKED,
    FR_MEMBER, FR_MERIT, FR_N, FR_NODES, FR_NODES_AT, FR_OBS, FR_P, FR_POISSON, FR_ROUTED, FR_SAYS, FR_SEEN, FR_STATE, FR_STATS, FR_T, FR_TIMES,
    FR_TAPE, FR_TOLD, FR_W, FR_WATCH, FR_WEIGHT, FR_X, FR_Y, LF_FIRST, LF_HEAD, LF_SECOND, LF_TRIED, LF_USED, LF_WEIGHT, MB_DRIFTS, MB_MADE, MB_RIGHT,
    MB_ROUTES, MB_SEEN, MB_SQUARES, MB_WARNINGS, MT_FORM, MT_MERIT, MT_VALUE, MT_WORDS, ND_ALTERNATE, ND_COUNT, ND_DEPTH, ND_FEATURE, ND_FIRST, ND_FORM,
    ND_LEAF, ND_PARENT, ND_ROUTE, ND_STATUS, ND_VALUE, ND_WORDS, NF_AT_MOST, NF_EACH, NF_IS, NS_BRANCH, NS_FREE, NS_LEAF, RD_ACTS, RD_AGAIN, RD_CURSOR,
    RD_CUT, RD_EVENT, RD_LIMIT, TH_BINARY, TH_BRANCH, TH_CRITERION, TH_DECAY, TH_DELTA, TH_DEPTH, TH_DRIFT_DELTA, TH_GRACE, TH_HEAD, TH_LAMBDA,
    TH_LEAST_SPLIT, TH_MEDIAN, TH_NB_LEAST, TH_POOR, TH_PREDICTION, TH_PREPRUNE, TH_RADIUS, TH_RATE, TH_ROWS, TH_ROWS_HIGH, TH_SEED_HIGH, TH_SEED_LOW,
    TH_SHARE, TH_SPLITS, TH_SUBSET, TH_SWITCH, TH_TAU, TH_WARN_DELTA, TH_WEIGHTED, TH_WINDOW, TK_ADAPTIVE, TK_BOOSTING, TK_FOREST, TK_FOREST_REGRESSOR,
    TP_ADAPTIVE, TP_BAYES, adwin_words, is_adaptive, is_forest, place, put_place, put_rows_behind, put_whole, rows_behind, seed_of, whole,
)

#: the detectors inside a tree: River's ADWIN with its defaults but for delta
comptime WATCH_CLOCK = 32
comptime WATCH_LEAST = 5
comptime WATCH_GRACE = 10
comptime WATCH_DELTA = UInt64(0x3F60624DD2F1A9FC)  # 0.002
comptime _TINY = UInt64(0x3C9CD2B297D889BC)         # 1e-16
comptime _MOST_MEAN = UInt64(0x4170000000000000)    # 2^24, the largest mean of a Poisson draw (randstreams/stream.mojo)
comptime _THREE = UInt64(0x4008000000000000)
# ---- the tape of a row down one route of a member (FR_TAPE; read by streaming/back_cells.mojo), then the line its leaf had, then the births behind it
comptime TP_LEAF = 0       # 1 + its leaf's place, 0 where the row did not go down the route
comptime TP_WHICH = 1      # which leaf that was (LF_USED): a place is taken again once its leaf is gone
comptime TP_BY_LINE = 2    # 1: it was answered by the line (down the first route)
comptime TP_COUNT = 3      # the weight its leaf had taken before it
comptime TP_MEAN = 4       # the mean that stood there, its parent's where the leaf had taken none
comptime TP_WEIGHT = 5     # the weight the member took it with
comptime TP_HEIR = 6       # 1 + the birth, counted in words from FR_TAPE on, of the child whose statistics began with this row, 0 for none
comptime TP_SPLIT = 7      # how many children the leaf was split into behind this row, 0 where it was not
comptime TP_SEEN = 8       # the errors behind the member's mean square before this row (down the first route)
comptime TP_HEAD = 9
# ---- a birth: a child's leaf, which it is, the weight and the mean it was born with, then room for the gradients in the two
comptime BT_LEAF = 0
comptime BT_WHICH = 1
comptime BT_WEIGHT = 2
comptime BT_MEAN = 3
comptime BT_IN_MEAN = 4
comptime BT_IN_WEIGHT = 5
comptime BT_WORDS = 6


struct Grove(ImplicitlyCopyable, Movable):
    """The sizes and the places of a run, read out of the frame once a unit."""

    var d: Int
    var c: Int
    var stats: Int       # the words of a leaf's label statistics
    var routes: Int
    var nodes: Int
    var leaves: Int
    var member: Int
    var leaf: Int
    var obs: Int
    var kind: Int
    var state: Int
    var first: Int       # the first member's place
    var detectors_at: Int
    var nodes_at: Int
    var watch_at: Int
    var leaves_at: Int
    var stats_at: Int
    var line_at: Int
    var looked_at: Int
    var seen_at: Int
    var base: Int
    var w: Int
    var round_at: Int

    @always_inline
    def __init__(out self, w: WordP):
        self.d = place(w, FR_D)
        self.c = place(w, FR_C)
        self.stats = max(self.c, 1) if self.c > 0 else 3
        self.routes = place(w, FR_P)
        self.nodes = place(w, FR_NODES)
        self.leaves = place(w, FR_LEAVES)
        self.member = place(w, FR_MEMBER)
        self.leaf = place(w, FR_LEAF)
        self.obs = place(w, FR_OBS)
        self.kind = place(w, FR_KIND)
        self.state = place(w, FR_STATE)
        self.first = self.state + place(w, FR_HEAD)
        self.detectors_at = place(w, FR_DETECTORS)
        self.nodes_at = place(w, FR_NODES_AT)
        self.watch_at = place(w, FR_WATCH)
        self.leaves_at = place(w, FR_LEAVES_AT)
        self.stats_at = place(w, FR_STATS)
        self.line_at = place(w, FR_LINE)
        self.looked_at = place(w, FR_LOOKED)
        self.seen_at = place(w, FR_SEEN)
        self.base = place(w, FR_BASE)
        self.w = place(w, FR_W)
        self.round_at = place(w, FR_AT)

    @always_inline
    def member_at(self, m: Int) -> Int:
        return self.first + m * self.member

    @always_inline
    def route_at(self, m: Int, p: Int) -> Int:
        return self.member_at(m) + MB_ROUTES + 2 * p

    @always_inline
    def node_at(self, m: Int, k: Int) -> Int:
        return self.member_at(m) + self.nodes_at + k * ND_WORDS

    @always_inline
    def watch_of(self, m: Int, k: Int) -> Int:
        return self.member_at(m) + self.watch_at + k * adwin_words(AD_INNER)

    @always_inline
    def leaf_at(self, m: Int, l: Int) -> Int:
        return self.member_at(m) + self.leaves_at + l * self.leaf

    @always_inline
    def round_of(self, m: Int) -> Int:
        """Of member m of the run, counted from `base`."""
        return self.round_at + m * (RD_EVENT + self.routes)

    @always_inline
    def row_at(self, m: Int, p: Int, j: Int) -> Int:
        """Row j of the round down route p of member m of the run."""
        return (m * self.routes + p) * self.w + j


@always_inline
def _head(w: WordP, g: Grove, field: Int) -> D64:
    return w[unsafe_offset=g.state + field]


@always_inline
def _head_whole(w: WordP, g: Grove, field: Int) -> Int:
    return whole(w, g.state + field)


@always_inline
def _categories(w: WordP, g: Grove, f: Int) -> Int:
    return whole(w, g.state + TH_HEAD + f)


# ---------------------------------------------------------------- the way of a row


@always_inline
def _child(w: WordP, node: Int, x: WordP) -> Int:
    """The child of the branch at `node` a row goes to."""
    var v = x[unsafe_offset=whole(w, node + ND_FEATURE)]
    var form = whole(w, node + ND_FORM)
    var first = whole(w, node + ND_FIRST)
    if form == NF_EACH:
        return first + dto_int(v)
    var goes_first = dle(v, w[unsafe_offset=node + ND_VALUE]) if form == NF_AT_MOST else deq(v, w[unsafe_offset=node + ND_VALUE])
    return first if goes_first else first + 1


@always_inline
def descend(w: WordP, g: Grove, m: Int, root: Int, x: WordP) -> Int:
    """The leaf's node a row ends at."""
    var k = root
    while whole(w, g.node_at(m, k) + ND_STATUS) == NS_BRANCH:  # the depth of the tree
        k = _child(w, g.node_at(m, k), x)
    return k


@always_inline
def _reaches(w: WordP, g: Grove, m: Int, node: Int, x: WordP) -> Bool:
    """Whether a row of the member passes `node`, which may stand in an alternate beside another one."""
    var k = node
    while True:  # up to the member's own root
        var parent = whole(w, g.node_at(m, k) + ND_PARENT)
        if parent >= 0:
            if _child(w, g.node_at(m, parent), x) != k:
                return False
            k = parent
            continue
        var route = whole(w, g.node_at(m, k) + ND_ROUTE)
        if route == 0:
            return True
        k = whole(w, g.route_at(m, route))


@always_inline
def routed(u: Int, w: WordP):
    """SC_ROUTE. Row u % W of the round of member u // W: its weight, and its leaf down each route."""
    var g = Grove(w)
    var m = u // g.w
    var j = u - m * g.w
    var row = place(w, g.round_of(m) + RD_CURSOR) + j
    var n = place(w, FR_N)
    for p in range(g.routes):  # the routes
        put_place(w, place(w, FR_ROUTED) + g.row_at(m, p, j), 0)
    if row >= n:
        return
    var weight = D64_ONE
    if place(w, FR_GIVEN) != 0:
        weight = w[unsafe_offset=place(w, FR_GIVEN) + row]
    if place(w, FR_TIMES) != 0:
        weight = w[unsafe_offset=place(w, FR_TIMES) + row]
    elif dgt(_head(w, g, TH_LAMBDA), D64_ZERO):
        weight = dmul(weight, dfrom_int(_drawn(w, g, g.base + m, _rows_learned(w, g) + row)))
    w[unsafe_offset=place(w, FR_WEIGHT) + m * g.w + j] = weight
    var x = w.unsafe_offset(place(w, FR_X) + row * g.d)
    put_place(w, place(w, FR_ROUTED) + g.row_at(m, 0, j), 1 + descend(w, g, g.base + m, 0, x))
    for p in range(1, g.routes):  # the alternates
        var root = whole(w, g.route_at(g.base + m, p) + 1)
        if root >= 0 and _reaches(w, g, g.base + m, root, x):
            put_place(w, place(w, FR_ROUTED) + g.row_at(m, p, j), 1 + descend(w, g, g.base + m, root, x))


@always_inline
def _seed(w: WordP, g: Grove) -> UInt64:
    return seed_of(w, g.state + TH_SEED_LOW, g.state + TH_SEED_HIGH)


@always_inline
def _rows_learned(w: WordP, g: Grove) -> Int:
    """The rows behind the record: the place of the next draw."""
    return rows_behind(w, g.state + TH_ROWS, g.state + TH_ROWS_HIGH)


@always_inline
def _drawn(w: WordP, g: Grove, m: Int, row: Int) -> Int:
    """How often member m takes the row `row` of the stream: number `row` of the Poisson draws of stream m, those of RandomStream(seed, m).poisson.
    The words of the mean are the frame's, made once a call."""
    var consts = SIMD[DType.float32, 8](0.0)
    for k in range(8):  # the draw's constants
        consts[k] = dto_f32(w[unsafe_offset=place(w, FR_POISSON) + k])
    return Int(rs_poisson_at(rs_stream(_seed(w, g), UInt64(m) << 32), UInt64(row), dto_f32(_head(w, g, TH_LAMBDA)), consts))


# ---------------------------------------------------------------- the labels


@always_inline
def _is_settled(w: WordP, g: Grove, stats: Int) -> Bool:
    """Whether a leaf's labels leave nothing to split: one class, or one whose share passes max_share_to_split; no variance."""
    if g.c == 0:
        return not dgt(w[unsafe_offset=stats + 2], D64_ZERO)
    var total = D64_ZERO
    var largest = D64_ZERO
    var seen = 0
    for c in range(g.c):  # the classes
        var n = w[unsafe_offset=stats + c]
        total = dadd(total, n)
        largest = dmax(largest, n)
        if dgt(n, D64_ZERO):
            seen += 1
    return seen < 2 or dgt(largest, dmul(_head(w, g, TH_SHARE), total))


@always_inline
def _has_room(w: WordP, g: Grove, m: Int) -> Bool:
    """Whether the member has two leaves left for a split."""
    var free = 0
    for l in range(g.leaves):  # the leaves
        if whole(w, g.leaf_at(m, l) + LF_USED) == 0:
            free += 1
            if free == 2:
                return True
    return False


@always_inline
def tape_words(d: Int, births: Int) -> Int:
    """The words of one row's tape down one route."""
    return TP_HEAD + d + 1 + births * BT_WORDS


@always_inline
def tape_at(w: WordP, m: Int, p: Int, row: Int) -> Int:
    """The tape of row `row` down route p of member m."""
    return place(w, FR_TAPE) + ((m * place(w, FR_P) + p) * place(w, FR_N) + row) * tape_words(place(w, FR_D), place(w, FR_BIRTHS))


@always_inline
def labels_taken[TAPES: Bool](m: Int, w: WordP):
    """SC_LABELS. The labels of the round of member m, row after row: into the leaves' statistics, each leaf's own written out as they stood before
    the row (and after it, where that is asked). The round ends at the first row after which a leaf seeks a split. TAPES: with the row's tapes, of a
    regressor."""
    var g = Grove(w)
    var at = g.round_of(m)
    var member = g.base + m
    for k in range(RD_EVENT + g.routes):  # the round's words but the cursor and the limit
        if k != RD_CURSOR and k != RD_LIMIT:
            put_place(w, at + k, 0)
    var after = place(w, FR_AFTER)
    var rows = min(g.w, place(w, FR_N) - place(w, at + RD_CURSOR))
    if place(w, at + RD_LIMIT) > 0:
        rows = min(rows, place(w, at + RD_LIMIT))
    var grace = _head(w, g, TH_GRACE)
    var deepest = _head_whole(w, g, TH_DEPTH)
    var cut = 0
    for j in range(rows):  # the rows, in order: whether one seeks a split depends on those before it
        var weight = w[unsafe_offset=place(w, FR_WEIGHT) + m * g.w + j]
        var y = w[unsafe_offset=place(w, FR_Y) + place(w, at + RD_CURSOR) + j]
        var sought = False
        for p in range(g.routes):  # the routes
            var node = place(w, place(w, FR_ROUTED) + g.row_at(m, p, j)) - 1
            comptime if TAPES:  # (a round that was done again may have gone down the route here)
                put_place(w, tape_at(w, m, p, place(w, at + RD_CURSOR) + j) + TP_LEAF, 0)
            if node < 0:
                continue
            var node_at = g.node_at(member, node)
            var leaf = g.leaf_at(member, whole(w, node_at + ND_LEAF))
            var stats = leaf + g.stats_at
            var told = place(w, FR_LABELS) + g.row_at(m, p, j) * (1 + after) * g.stats
            for e in range(g.stats):  # the statistics
                w[unsafe_offset=told + e] = w[unsafe_offset=stats + e]
            comptime if TAPES:
                var tape = tape_at(w, m, p, place(w, at + RD_CURSOR) + j)
                put_place(w, tape + TP_LEAF, 1 + whole(w, node_at + ND_LEAF))
                put_place(w, tape + TP_WHICH, whole(w, leaf + LF_USED))
                w[unsafe_offset=tape + TP_COUNT] = w[unsafe_offset=leaf + LF_WEIGHT]
                w[unsafe_offset=tape + TP_MEAN] = w[unsafe_offset=stats + 1]
                w[unsafe_offset=tape + TP_WEIGHT] = weight
                put_place(w, tape + TP_HEIR, 0)
                put_place(w, tape + TP_SPLIT, 0)
            if dgt(weight, D64_ZERO):
                if not dgt(w[unsafe_offset=leaf + LF_WEIGHT], D64_ZERO):
                    for e in range(g.stats):  # (what the leaf answered by until it had a row of its own: its parent's)
                        w[unsafe_offset=stats + e] = D64_ZERO
                if g.c > 0:
                    var c = stats + dto_int(y)
                    w[unsafe_offset=c] = dadd(w[unsafe_offset=c], weight)
                else:
                    var own = w.unsafe_offset(stats)
                    moments_put(own, moments_fold(moments_at(own), y, weight))
                var taken = dadd(w[unsafe_offset=leaf + LF_WEIGHT], weight)
                w[unsafe_offset=leaf + LF_WEIGHT] = taken
                if dge(dsub(taken, w[unsafe_offset=leaf + LF_TRIED]), grace):
                    w[unsafe_offset=leaf + LF_TRIED] = taken
                    if whole(w, node_at + ND_DEPTH) < deepest and not _is_settled(w, g, stats) and _has_room(w, g, member):
                        put_place(w, at + RD_EVENT + p, 1 + node)
                        sought = True
            if after != 0:
                for e in range(g.stats):  # the statistics
                    w[unsafe_offset=told + g.stats + e] = w[unsafe_offset=stats + e]
        cut = j + 1
        if sought:
            break
    put_place(w, at + RD_CUT, cut)


# ---------------------------------------------------------------- the features


@always_inline
def features_seen(u: Int, w: WordP):
    """SC_OBSERVE. Of the round of a member, down one route, one feature in the leaves of one lane (a leaf's place modulo the lanes): the rows, in
    order, into the observers; before a row goes in, the logarithm of its likelihood in each class, where the naive Bayes is asked."""
    var g = Grove(w)
    var lanes = place(w, FR_LANES)
    var f = u // lanes
    var lane = u - f * lanes
    var q = f // g.d
    f -= q * g.d
    var m = q // g.routes
    var p = q - m * g.routes
    var at = g.round_of(m)
    var member = g.base + m
    var categories = _categories(w, g, f)
    var bayes = place(w, FR_BAYES) != 0
    var after = place(w, FR_AFTER)
    var radius = _head(w, g, TH_RADIUS)
    for j in range(place(w, at + RD_CUT)):  # the rows, in order: a mean is folded
        var node = place(w, place(w, FR_ROUTED) + g.row_at(m, p, j)) - 1
        if node < 0:
            continue
        var l = whole(w, g.node_at(member, node) + ND_LEAF)
        if l % lanes != lane:
            continue
        var leaf = g.leaf_at(member, l)
        var looked = whole(w, leaf + g.looked_at + f) != 0
        var o = w.unsafe_offset(leaf + g.seen_at + f * g.obs)
        var row = place(w, at + RD_CURSOR) + j
        var x = w[unsafe_offset=place(w, FR_X) + row * g.d + f]
        var y = w[unsafe_offset=place(w, FR_Y) + row]
        var weight = w[unsafe_offset=place(w, FR_WEIGHT) + m * g.w + j]
        var told = place(w, FR_LIKELY) + (g.row_at(m, p, j) * (1 + after) * g.d + f) * g.c
        for turn in range(2):  # before the row, and after it
            if bayes and (turn == 0 or after != 0):
                for c in range(g.c):  # the classes
                    w[unsafe_offset=told + turn * g.d * g.c + c] = class_likelihood(o, categories, c, x) if looked else D64_ZERO
            if turn == 0 and looked and dgt(weight, D64_ZERO):
                if g.c > 0:
                    class_fold(o, categories, dto_int(y), x, weight)
                else:
                    number_fold(o, categories, radius, x, y, weight)


@always_inline
def line_fitted[TAPES: Bool](u: Int, w: WordP):
    """SC_LINE. A regressor's: of the round of a member, down one route, the line of each leaf of one lane: its answer at each row, then a step of
    the gradient of the squared error by that row. TAPES: with the line each row found."""
    var g = Grove(w)
    var lanes = place(w, FR_LANES)
    var q = u // lanes
    var lane = u - q * lanes
    var m = q // g.routes
    var p = q - m * g.routes
    var at = g.round_of(m)
    var rate = _head(w, g, TH_RATE)
    for j in range(place(w, at + RD_CUT)):  # the rows, in order: each step starts from the one before
        var node = place(w, place(w, FR_ROUTED) + g.row_at(m, p, j)) - 1
        if node < 0:
            continue
        var l = whole(w, g.node_at(g.base + m, node) + ND_LEAF)
        if l % lanes != lane:
            continue
        var line = w.unsafe_offset(g.leaf_at(g.base + m, l) + g.line_at)
        var row = place(w, at + RD_CURSOR) + j
        var x = w.unsafe_offset(place(w, FR_X) + row * g.d)
        var says = _line_says(line, x, g.d)
        w[unsafe_offset=place(w, FR_LINES) + g.row_at(m, p, j)] = says
        comptime if TAPES:
            for k in range(g.d + 1):  # the line's numbers
                w[unsafe_offset=tape_at(w, m, p, row) + TP_HEAD + k] = line[unsafe_offset=k]
        var weight = w[unsafe_offset=place(w, FR_WEIGHT) + m * g.w + j]
        if not dgt(weight, D64_ZERO):
            continue
        var step = dmul(rate, dmul(weight, dmul(D64_TWO, dsub(says, w[unsafe_offset=place(w, FR_Y) + row]))))
        line[unsafe_offset=0] = dsub(line[unsafe_offset=0], step)
        for f in range(g.d):  # the features
            line[unsafe_offset=1 + f] = dsub(line[unsafe_offset=1 + f], dmul(step, x[unsafe_offset=f]))


@always_inline
def _line_says(line: WordP, x: WordP, d: Int) -> D64:
    var sum = line[unsafe_offset=0]
    for f in range(d):  # the features
        sum = dadd(sum, dmul(line[unsafe_offset=1 + f], x[unsafe_offset=f]))
    return sum


# ---------------------------------------------------------------- what a leaf answers


@always_inline
def _shares(counts: WordP, classes: Int, to: WordP) -> Int:
    """The classes' shares of the counts, to `to`; the class of the largest, the first of equal ones, -1 where there are none."""
    var total = D64_ZERO
    var best = -1
    for c in range(classes):  # the classes
        var n = counts[unsafe_offset=c]
        total = dadd(total, n)
        if dgt(n, D64_ZERO) and (best < 0 or dgt(n, counts[unsafe_offset=best])):
            best = c
    for c in range(classes):  # the classes
        to[unsafe_offset=c] = ddiv(counts[unsafe_offset=c], total) if best >= 0 else D64_ZERO
    return best


@always_inline
def _bayes(counts: WordP, classes: Int, to: WordP) -> Int:
    """The same by the naive Bayes: `to` holds the sums of the features' logarithms and is given the classes' probabilities. Where no class is
    possible, the shares."""
    var total = D64_ZERO
    for c in range(classes):  # the classes
        total = dadd(total, counts[unsafe_offset=c])
    var best = -1
    for c in range(classes):  # the classes
        var v = D64_NEG_INF
        if dgt(counts[unsafe_offset=c], D64_ZERO):
            v = dadd(to[unsafe_offset=c], dlog(ddiv(counts[unsafe_offset=c], total)))
        to[unsafe_offset=c] = v
        if dgt(v, D64_NEG_INF) and (best < 0 or dgt(v, to[unsafe_offset=best])):
            best = c
    if best < 0:
        return _shares(counts, classes, to)
    var most = to[unsafe_offset=best]
    var sum = D64_ZERO
    for c in range(classes):  # the classes
        var v = dexp(dsub(to[unsafe_offset=c], most)) if dgt(to[unsafe_offset=c], D64_NEG_INF) else D64_ZERO
        to[unsafe_offset=c] = v
        sum = dadd(sum, v)
    for c in range(classes):  # the classes
        to[unsafe_offset=c] = ddiv(to[unsafe_offset=c], sum)
    return best


@always_inline
def _asks_bayes(w: WordP, g: Grove, leaf: Int) -> Bool:
    """Whether the leaf answers by its naive Bayes as it stands."""
    var way = _head_whole(w, g, TH_PREDICTION)
    var weight = w[unsafe_offset=leaf + LF_WEIGHT]
    if not dgt(weight, D64_ZERO) or dlt(weight, _head(w, g, TH_NB_LEAST)):
        return False
    return way == TP_BAYES or (way == TP_ADAPTIVE and dge(w[unsafe_offset=leaf + LF_SECOND], w[unsafe_offset=leaf + LF_FIRST]))


@always_inline
def leaf_answer(w: WordP, g: Grove, member: Int, node: Int, x: WordP, to: WordP) -> Int:
    """What the leaf of `node` says of a row: the classes' probabilities to `to`, the class."""
    var leaf = g.leaf_at(member, whole(w, g.node_at(member, node) + ND_LEAF))
    var counts = w.unsafe_offset(leaf + g.stats_at)
    if not _asks_bayes(w, g, leaf):
        return _shares(counts, g.c, to)
    for c in range(g.c):  # the classes
        var sum = D64_ZERO
        for f in range(g.d):  # the features
            if whole(w, leaf + g.looked_at + f) != 0:
                sum = dadd(sum, class_likelihood(w.unsafe_offset(leaf + g.seen_at + f * g.obs), _categories(w, g, f), c, x[unsafe_offset=f]))
        to[unsafe_offset=c] = sum
    return _bayes(counts, g.c, to)


@always_inline
def leaf_number(w: WordP, g: Grove, member: Int, node: Int, x: WordP) -> D64:
    """A regressor's leaf: the mean of its targets, its line, or whichever has the smaller faded error (the line where they are equal)."""
    var leaf = g.leaf_at(member, whole(w, g.node_at(member, node) + ND_LEAF))
    var way = _head_whole(w, g, TH_PREDICTION)
    if way == TP_BAYES or (way == TP_ADAPTIVE and not dlt(w[unsafe_offset=leaf + LF_FIRST], w[unsafe_offset=leaf + LF_SECOND])):
        return _line_says(w.unsafe_offset(leaf + g.line_at), x, g.d)
    return w[unsafe_offset=leaf + g.stats_at + 1]


@always_inline
def says_words(classes: Int) -> Int:
    """What is kept of a row at a leaf: 1 + the majority's class, 1 + the naive Bayes', plain integers, then the probabilities of both."""
    return 2 + 2 * classes


@always_inline
def said(u: Int, w: WordP):
    """SC_SAY. Row u % W of the round down one route of a member: what the leaf's majority and its naive Bayes say of it, by the statistics that
    stood there before the row (and, in a second part, after it)."""
    var g = Grove(w)
    var q = u // g.w
    var j = u - q * g.w
    var m = q // g.routes
    if j >= place(w, g.round_of(m) + RD_CUT) or place(w, place(w, FR_ROUTED) + u) == 0:
        return
    var after = place(w, FR_AFTER)
    for turn in range(1 + after):  # before the row, and after it
        var to = place(w, FR_SAYS) + (u * (1 + after) + turn) * says_words(g.c)
        var counts = w.unsafe_offset(place(w, FR_LABELS) + (u * (1 + after) + turn) * g.stats)
        put_place(w, to, 1 + _shares(counts, g.c, w.unsafe_offset(to + 2)))
        put_place(w, to + 1, 0)
        var rows = D64_ZERO
        for c in range(g.c):  # the classes
            rows = dadd(rows, counts[unsafe_offset=c])
        if place(w, FR_BAYES) == 0 or dlt(rows, _head(w, g, TH_NB_LEAST)):
            continue
        var likely = place(w, FR_LIKELY) + (u * (1 + after) + turn) * g.d * g.c
        var sums = w.unsafe_offset(to + 2 + g.c)
        for c in range(g.c):  # the classes
            var sum = D64_ZERO
            for f in range(g.d):  # the features
                sum = dadd(sum, w[unsafe_offset=likely + f * g.c + c])
            sums[unsafe_offset=c] = sum
        put_place(w, to + 1, 1 + _bayes(counts, g.c, sums))


# ---------------------------------------------------------------- the judge


@always_inline
def _act(w: WordP, g: Grove, m: Int, at: Int, node: Int, what: Int):
    var k = place(w, at + RD_ACTS)
    var to = place(w, FR_ACTS) + 2 * (m * g.nodes + k)
    put_place(w, to, node)
    put_place(w, to + 1, what)
    put_place(w, at + RD_ACTS, k + 1)


@always_inline
def _watched(w: WordP, g: Grove, m: Int, at: Int, node: Int, wrong: D64):
    """An adaptive tree's (A. Bifet and R. Gavalda, Adaptive Learning from Evolving Data Streams, 2009): the error of a row into the window of every
    node it passed, from its leaf up. A branch whose error grew is given an alternate; one that has an alternate is compared with it once both windows
    are wider than drift_window_threshold: by sqrt(2 e (1 - e) ln(2 / switch_significance) (1 / W + 1 / W')) the better of the two stays."""
    var member = g.base + m
    var k = node
    while k >= 0:  # up to the route's root
        var window = w.unsafe_offset(g.watch_of(member, k))
        var before = adwin_mean(window)
        var changed = adwin_fold(window, wrong)
        var node_at = g.node_at(member, k)
        if whole(w, node_at + ND_STATUS) == NS_BRANCH:
            var beside = whole(w, node_at + ND_ALTERNATE)
            if beside == 0:
                if changed and dgt(adwin_mean(window), before):
                    _act(w, g, m, at, k, AC_START)
            else:
                var other = w.unsafe_offset(g.watch_of(member, whole(w, g.route_at(member, beside) + 1)))
                var least = _head_whole(w, g, TH_WINDOW)
                if whole(window, AD_WIDTH) > least and whole(other, AD_WIDTH) > least:
                    var mine = adwin_mean(window)
                    var its = adwin_mean(other)
                    var both = dadd(ddiv(D64_ONE, dfrom_int(whole(window, AD_WIDTH))), ddiv(D64_ONE, dfrom_int(whole(other, AD_WIDTH))))
                    var spread = dmul(dmul(D64_TWO, mine), dsub(D64_ONE, mine))
                    var bound = dsqrt(dmax(dmul(dmul(spread, dlog(ddiv(D64_TWO, _head(w, g, TH_SWITCH)))), both), D64_ZERO))
                    if dgt(dsub(mine, its), bound):
                        _act(w, g, m, at, k, AC_SWITCH)
                    elif dgt(dsub(its, mine), bound):
                        _act(w, g, m, at, k, AC_PRUNE)
        k = whole(w, node_at + ND_PARENT)


@always_inline
def _forest_watched(w: WordP, g: Grove, m: Int, at: Int, wrong: D64):
    """A forest's member: the error of a row into its warning's detector, then into its drift's (one of delta 0 is not asked)."""
    var own = g.member_at(g.base + m) + g.detectors_at
    for which in range(2):  # the warning's detector, then the drift's
        var delta = TH_WARN_DELTA if which == 0 else TH_DRIFT_DELTA
        if dgt(_head(w, g, delta), D64_ZERO):
            if adwin_fold(w.unsafe_offset(own + which * adwin_words(AD_INNER)), wrong):
                _act(w, g, m, at, 0, AC_WARN if which == 0 else AC_DRIFT)


@always_inline
def _mean_square(w: WordP, own: Int) -> D64:
    """Of the errors of the member whose head stands at `own`; 0 of none."""
    var seen = w[unsafe_offset=own + MB_SEEN]
    return ddiv(w[unsafe_offset=own + MB_SQUARES], seen) if dgt(seen, D64_ZERO) else D64_ZERO


@always_inline
def _numbers_judged[TAPES: Bool](w: WordP, g: Grove, m: Int, at: Int, j: Int):
    """`judged` of row j of a regressor's round. WHAT ITS DETECTORS READ is the size of the error beside what the member's errors have been, a number
    from 0 to 1 as their bound asks: |y - answer| / (3 r), 1 where it is more, r the root of the mean square of the member's own errors with this one
    (0 where r is 0). One r for every node and every tree beside the member's, so that two trees' windows can be compared."""
    var member = g.base + m
    var row = place(w, at + RD_CURSOR) + j
    var weight = w[unsafe_offset=place(w, FR_WEIGHT) + m * g.w + j]
    var y = w[unsafe_offset=place(w, FR_Y) + row]
    var way = _head_whole(w, g, TH_PREDICTION)
    var told = place(w, FR_TOLD)
    var own = g.member_at(member)
    for p in range(g.routes):  # the routes
        var node = place(w, place(w, FR_ROUTED) + g.row_at(m, p, j)) - 1
        if node < 0:
            continue
        var leaf = g.leaf_at(member, whole(w, g.node_at(member, node) + ND_LEAF))
        var mean = w[unsafe_offset=place(w, FR_LABELS) + g.row_at(m, p, j) * 3 + 1]
        var line = w[unsafe_offset=place(w, FR_LINES) + g.row_at(m, p, j)]
        var first = w[unsafe_offset=leaf + LF_FIRST]
        var second = w[unsafe_offset=leaf + LF_SECOND]
        var by_line = way == TP_BAYES or (way == TP_ADAPTIVE and not dlt(first, second))
        var answer = line if by_line else mean
        comptime if TAPES:
            if p == 0:
                put_place(w, tape_at(w, m, 0, row) + TP_BY_LINE, 1 if by_line else 0)
                w[unsafe_offset=tape_at(w, m, 0, row) + TP_SEEN] = w[unsafe_offset=own + MB_SEEN]
        if p == 0 and told != 0:
            if g.kind == TK_FOREST_REGRESSOR:
                w[unsafe_offset=told + 2 * (member * place(w, FR_N) + row)] = answer
                w[unsafe_offset=told + 2 * (member * place(w, FR_N) + row) + 1] = _mean_square(w, own)
            else:
                w[unsafe_offset=told + row] = answer
        if g.watch_at != 0 or g.kind == TK_FOREST_REGRESSOR:
            var off = dsub(y, answer)
            if p == 0:
                w[unsafe_offset=own + MB_SEEN] = dadd(w[unsafe_offset=own + MB_SEEN], D64_ONE)
                w[unsafe_offset=own + MB_SQUARES] = dadd(w[unsafe_offset=own + MB_SQUARES], dmul(off, off))
            if dgt(weight, D64_ZERO):
                var scale = dmul(_THREE, dsqrt(_mean_square(w, own)))
                var size = dmin(ddiv(dabs(off), scale), D64_ONE) if dgt(scale, D64_ZERO) else D64_ZERO
                if g.watch_at != 0:
                    _watched(w, g, m, at, node, size)
                elif p == 0:
                    _forest_watched(w, g, m, at, size)
        if way == TP_ADAPTIVE and dgt(weight, D64_ZERO):
            var fade = _head(w, g, TH_DECAY)
            var off = dsub(y, mean)
            var off_line = dsub(y, line)
            w[unsafe_offset=leaf + LF_FIRST] = dadd(dmul(fade, first), dmul(off, off))
            w[unsafe_offset=leaf + LF_SECOND] = dadd(dmul(fade, second), dmul(off_line, off_line))


@always_inline
def judged[TAPES: Bool](m: Int, w: WordP):
    """SC_JUDGE. The round of member m, row after row: which of its two ways each leaf answers by, whether that is right, and the detectors that
    read it. SERIAL: each row's answer depends on how the leaf did at the rows before it. A change found before the round's last row ends the round
    there: it is done again."""
    var g = Grove(w)
    var at = g.round_of(m)
    var member = g.base + m
    var after = place(w, FR_AFTER)
    var told = place(w, FR_TOLD)
    var n = place(w, FR_N)
    var adaptive = _head_whole(w, g, TH_PREDICTION) == TP_ADAPTIVE
    var cut = place(w, at + RD_CUT)
    for j in range(cut):  # the rows, in order
        var row = place(w, at + RD_CURSOR) + j
        var weight = w[unsafe_offset=place(w, FR_WEIGHT) + m * g.w + j]
        var label = 0
        if g.c == 0:
            _numbers_judged[TAPES](w, g, m, at, j)
        else:
            label = 1 + dto_int(w[unsafe_offset=place(w, FR_Y) + row])
        for p in range(g.routes if g.c > 0 else 0):  # a classifier's routes
            var node = place(w, place(w, FR_ROUTED) + g.row_at(m, p, j)) - 1
            if node < 0:
                continue
            var leaf = g.leaf_at(member, whole(w, g.node_at(member, node) + ND_LEAF))
            var says = place(w, FR_SAYS) + g.row_at(m, p, j) * (1 + after) * says_words(g.c)
            var majority = place(w, says)
            var bayes = place(w, says + 1)
            # (the weight the leaf had before this row is that of the labels as they stood: none at a leaf that answers by its parent's)
            var by_bayes = place(w, FR_BAYES) != 0 and bayes != 0 and _by_bayes(w, g, leaf)
            var wrong = D64_ZERO if (bayes if by_bayes else majority) == label else D64_ONE
            if p == 0:
                if told != 0:
                    _tell(w, g, told + ((g.base + m) * n + row) * g.c, says + 2 + (g.c if by_bayes else 0), _vote_of(w, g, member))
                if g.kind == TK_FOREST:
                    var own = g.member_at(member)
                    w[unsafe_offset=own + MB_SEEN] = dadd(w[unsafe_offset=own + MB_SEEN], D64_ONE)
                    w[unsafe_offset=own + MB_RIGHT] = dadd(w[unsafe_offset=own + MB_RIGHT], dsub(D64_ONE, wrong))
            if dgt(weight, D64_ZERO):
                if adaptive:
                    if majority == label:
                        w[unsafe_offset=leaf + LF_FIRST] = dadd(w[unsafe_offset=leaf + LF_FIRST], weight)
                    if bayes == label:
                        w[unsafe_offset=leaf + LF_SECOND] = dadd(w[unsafe_offset=leaf + LF_SECOND], weight)
                if g.kind == TK_ADAPTIVE:
                    _watched(w, g, m, at, node, wrong)
                if g.kind == TK_FOREST and p == 0:
                    _forest_watched(w, g, m, at, wrong)
            if after != 0 and p == 0:
                var next = says + says_words(g.c)
                var late = place(w, next + 1) if place(w, FR_BAYES) != 0 and place(w, next + 1) != 0 and _by_bayes(w, g, leaf) else place(w, next)
                put_place(w, place(w, FR_LATE) + row, late)
        if place(w, at + RD_ACTS) > 0 and j < cut - 1:
            put_place(w, at + RD_LIMIT, j + 1)
            put_place(w, at + RD_AGAIN, 1)
            return


@always_inline
def _by_bayes(w: WordP, g: Grove, leaf: Int) -> Bool:
    """`_asks_bayes` inside a round, where the leaf's weight stands at the round's end already: by the two ways' record alone. (nb_threshold is asked
    of the labels as they stood: `said` writes 0 for the naive Bayes below it.)"""
    var way = _head_whole(w, g, TH_PREDICTION)
    return way == TP_BAYES or (way == TP_ADAPTIVE and dge(w[unsafe_offset=leaf + LF_SECOND], w[unsafe_offset=leaf + LF_FIRST]))


@always_inline
def _tell(w: WordP, g: Grove, to: Int, shares: Int, vote: D64):
    """The member's part of the ensemble's answer: its probabilities times its vote."""
    for c in range(g.c):  # the classes
        w[unsafe_offset=to + c] = dmul(vote, w[unsafe_offset=shares + c])


@always_inline
def _vote_of(w: WordP, g: Grove, member: Int) -> D64:
    """What a member's answer counts: a forest's its share of right answers so far (1 where that is 0), boosting's ln((1 - e) / e) of its share e of
    weight answered wrong, none where that is a half or more, any other 1."""
    var own = g.member_at(member)
    var right = w[unsafe_offset=own + MB_RIGHT]
    var seen = w[unsafe_offset=own + MB_SEEN]
    if g.kind == TK_FOREST and _head_whole(w, g, TH_WEIGHTED) != 0 and dgt(right, D64_ZERO):
        return ddiv(right, seen)
    if g.kind == TK_BOOSTING:
        var all = dadd(right, seen)
        if not dgt(all, D64_ZERO):
            return D64_ZERO
        var e = dmax(ddiv(seen, all), _TINY)
        return dmax(dlog(ddiv(dsub(D64_ONE, e), e)), D64_ZERO) if dlt(e, D64_ONE) else D64_ZERO
    return D64_ONE


# ---------------------------------------------------------------- a split


@always_inline
def offered(u: Int, w: WordP, own: WordP):
    """SC_MERIT. What one feature offers the leaf that seeks a split down one route of a member. `own`: a side's counts, max(2, categories) times."""
    var g = Grove(w)
    var q = u // g.d
    var f = u - q * g.d
    var m = q // g.routes
    var node = place(w, g.round_of(m) + RD_EVENT + q - m * g.routes) - 1
    if node < 0 or place(w, g.round_of(m) + RD_AGAIN) != 0:
        return
    var leaf = g.leaf_at(g.base + m, whole(w, g.node_at(g.base + m, node) + ND_LEAF))
    var to = w.unsafe_offset(place(w, FR_MERIT) + u * MT_WORDS)
    to[unsafe_offset=MT_MERIT] = D64_NEG_INF
    if whole(w, leaf + g.looked_at + f) == 0:
        return
    var o = w.unsafe_offset(leaf + g.seen_at + f * g.obs)
    var categories = _categories(w, g, f)
    var binary = _head_whole(w, g, TH_BINARY) != 0
    if g.c == 0:
        number_offer(o, categories, _head(w, g, TH_LEAST_SPLIT), binary, to)
    else:
        class_offer(o, categories, w.unsafe_offset(leaf + g.stats_at), g.c, _head_whole(w, g, TH_CRITERION), _head_whole(w, g, TH_SPLITS),
                    _head(w, g, TH_BRANCH), binary, own, to)


@always_inline
def _leaf_made(w: WordP, g: Grove, member: Int, node: Int, parent_leaf: Int) -> Int:
    """An empty leaf for `node`, on the lowest free place, which there is; the features it looks at: those of its parent's leaf (-1: every one), or
    drawn, `max_features` of them, by the count of the leaves the member has made."""
    var l = 0
    while whole(w, g.leaf_at(member, l) + LF_USED) != 0:  # the leaves
        l += 1
    var leaf = g.leaf_at(member, l)
    for k in range(g.leaf):  # its words
        w[unsafe_offset=leaf + k] = D64_ZERO
    var made = whole(w, g.member_at(member) + MB_MADE)
    put_whole(w, leaf + LF_USED, 1 + made)
    put_whole(w, g.node_at(member, node) + ND_LEAF, l)
    put_whole(w, g.member_at(member) + MB_MADE, made + 1)
    var subset = _head_whole(w, g, TH_SUBSET)
    if subset == 0 or subset >= g.d:
        for f in range(g.d):  # the features
            put_whole(w, leaf + g.looked_at + f, 1 if parent_leaf < 0 else whole(w, parent_leaf + g.looked_at + f))
    else:
        var draws = rs_stream(_seed(w, g), (UInt64(member) << 32) | UInt64(1 + made))
        var half = rs_permutation_half(UInt64(g.d))
        for j in range(subset):  # the features drawn
            put_whole(w, leaf + g.looked_at + Int(rs_permutation_walk(draws, UInt64(g.d), half, UInt64(j))), 1)
    return leaf


@always_inline
def _node_made(w: WordP, g: Grove, member: Int, node: Int, parent: Int, depth: Int, route: Int):
    """`node` as a leaf's, its detector empty; the leaf itself is `_leaf_made`'s."""
    var at = g.node_at(member, node)
    for k in range(ND_WORDS):  # its words
        w[unsafe_offset=at + k] = D64_ZERO
    put_whole(w, at + ND_STATUS, NS_LEAF)
    put_whole(w, at + ND_PARENT, parent)
    put_whole(w, at + ND_DEPTH, depth)
    put_whole(w, at + ND_ROUTE, route)
    if g.watch_at != 0:
        adwin_begin(w.unsafe_offset(g.watch_of(member, node)), WATCH_DELTA, WATCH_CLOCK, AD_INNER, WATCH_LEAST, WATCH_GRACE)


@always_inline
def _free_run(w: WordP, g: Grove, member: Int, count: Int) -> Int:
    """The first of `count` free nodes side by side, the lowest such place; -1: none. And `count` free leaves."""
    var leaves = 0
    for l in range(g.leaves):  # the leaves
        if whole(w, g.leaf_at(member, l) + LF_USED) == 0:
            leaves += 1
    if leaves < count:
        return -1
    var run = 0
    for k in range(g.nodes):  # the nodes
        run = run + 1 if whole(w, g.node_at(member, k) + ND_STATUS) == NS_FREE else 0
        if run == count:
            return k + 1 - count
    return -1


@always_inline
def _split(w: WordP, g: Grove, m: Int, p: Int, node: Int):
    """The leaf of `node` is split where its best offer passes the second by the bound, or the bound is below tau. Not splitting is an offer of
    merit 0 (merit_preprune)."""
    var member = g.base + m
    var node_at = g.node_at(member, node)
    var leaf = g.leaf_at(member, whole(w, node_at + ND_LEAF))
    var offers = place(w, FR_MERIT) + (m * g.routes + p) * g.d * MT_WORDS
    var best = D64_ZERO if _head_whole(w, g, TH_PREPRUNE) != 0 else D64_NEG_INF
    var second = D64_NEG_INF
    var by = -1
    for f in range(g.d):  # the features
        var merit = w[unsafe_offset=offers + f * MT_WORDS + MT_MERIT]
        if dgt(merit, best):
            second = best
            best = merit
            by = f
        elif dgt(merit, second):
            second = merit
    if by < 0:
        return
    var stats = w.unsafe_offset(leaf + g.stats_at)
    var span = D64_ONE if g.c == 0 else merit_span(_head_whole(w, g, TH_CRITERION), stats, g.c)
    var bound = bound_of(span, _head(w, g, TH_DELTA), w[unsafe_offset=leaf + LF_WEIGHT])
    var tied = dlt(bound, _head(w, g, TH_TAU))
    var wins: Bool
    if g.c == 0:
        wins = dgt(best, D64_ZERO) and (tied or dlt(ddiv(second, best), dsub(D64_ONE, bound)))
    else:
        wins = tied or dgt(dsub(best, second), bound)
    if not wins:
        if _head_whole(w, g, TH_POOR) != 0:
            for f in range(g.d):  # the features that are behind by more than the bound are looked at no more
                if dgt(dsub(best, w[unsafe_offset=offers + f * MT_WORDS + MT_MERIT]), bound):
                    put_whole(w, leaf + g.looked_at + f, 0)
        return
    var offer = offers + by * MT_WORDS
    var form = whole(w, offer + MT_FORM)
    var value = w[unsafe_offset=offer + MT_VALUE]
    var categories = _categories(w, g, by)
    var count = categories if form == NF_EACH else 2
    var first = _free_run(w, g, member, count)
    if first < 0:
        return
    var o = w.unsafe_offset(leaf + g.seen_at + by * g.obs)
    for side in range(count):  # the children
        _node_made(w, g, member, first + side, node, whole(w, node_at + ND_DEPTH) + 1, 0)
        var child = _leaf_made(w, g, member, first + side, leaf)
        var to = w.unsafe_offset(child + g.stats_at)
        var taken = D64_ZERO
        if g.c > 0:
            for c in range(g.c):  # the classes
                var n: D64
                if form == NF_EACH:
                    n = o[unsafe_offset=c * categories + side]
                else:
                    n = class_first(o, form, value, categories, c)
                    if side == 1:
                        n = dsub(_class_seen(o, categories, c), n)
                to[unsafe_offset=c] = n
                taken = dadd(taken, n)
        else:
            var part: Moments
            if form == NF_EACH:
                part = moments_at(o.unsafe_offset(3 * side))
            else:
                part = number_first(o, form, value)
                if side == 1:
                    part = moments_less(number_seen(o, categories), part)
            moments_put(to, part)
            taken = part[0]
            for k in range(g.d + 1):  # the line goes on from the parent's
                w[unsafe_offset=child + g.line_at + k] = w[unsafe_offset=leaf + g.line_at + k]
            w[unsafe_offset=child + LF_FIRST] = w[unsafe_offset=leaf + LF_FIRST]
            w[unsafe_offset=child + LF_SECOND] = w[unsafe_offset=leaf + LF_SECOND]
        if not dgt(taken, D64_ZERO):
            for e in range(g.stats):  # (a category no row had: it answers by the parent's labels until it has one)
                to[unsafe_offset=e] = stats[unsafe_offset=e]
        w[unsafe_offset=child + LF_WEIGHT] = taken
        w[unsafe_offset=child + LF_TRIED] = taken
    put_whole(w, leaf + LF_USED, 0)
    put_whole(w, node_at + ND_STATUS, NS_BRANCH)
    put_whole(w, node_at + ND_FEATURE, by)
    w[unsafe_offset=node_at + ND_VALUE] = value
    put_whole(w, node_at + ND_FORM, form)
    put_whole(w, node_at + ND_FIRST, first)
    put_whole(w, node_at + ND_COUNT, count)


@always_inline
def _class_seen(o: WordP, categories: Int, c: Int) -> D64:
    """The rows of class c the observer has seen."""
    if categories == 0:
        return o[unsafe_offset=5 * c]
    var sum = D64_ZERO
    for v in range(categories):  # the categories
        sum = dadd(sum, o[unsafe_offset=c * categories + v])
    return sum


# ---------------------------------------------------------------- the changes of structure


@always_inline
def _stands_under(w: WordP, g: Grove, member: Int, node: Int, top: Int, but: Int) -> Bool:
    """Whether `node` is `top` or stands under it, by way of the alternates too, but for the one of route `but`."""
    var k = node
    while True:  # up to the member's own root
        if k == top:
            return True
        var parent = whole(w, g.node_at(member, k) + ND_PARENT)
        if parent < 0:
            var route = whole(w, g.node_at(member, k) + ND_ROUTE)
            if route == 0 or route == but:
                return False
            parent = whole(w, g.route_at(member, route))
        k = parent


@always_inline
def _freed(w: WordP, g: Grove, member: Int, top: Int, but: Int):
    """`top` and what stands under it is free again, but for the alternate of route `but`. (A free node's words stay until it is taken, so the way up
    is found whatever the order.)"""
    for k in range(g.nodes):  # the nodes
        var at = g.node_at(member, k)
        if whole(w, at + ND_STATUS) == NS_FREE or not _stands_under(w, g, member, k, top, but):
            continue
        if whole(w, at + ND_STATUS) == NS_LEAF:
            put_whole(w, g.leaf_at(member, whole(w, at + ND_LEAF)) + LF_USED, 0)
        put_whole(w, at + ND_STATUS, NS_FREE)
    for p in range(1, g.routes):  # the routes whose tree is gone
        var root = whole(w, g.route_at(member, p) + 1)
        if root >= 0 and whole(w, g.node_at(member, root) + ND_STATUS) == NS_FREE:
            put_whole(w, g.route_at(member, p), -1)
            put_whole(w, g.route_at(member, p) + 1, -1)


@always_inline
def _started(w: WordP, g: Grove, member: Int, node: Int):
    """An empty alternate beside `node`, where a route, a node and a leaf are left for it."""
    var route = 0
    for p in range(1, g.routes):  # the routes
        if route == 0 and whole(w, g.route_at(member, p) + 1) < 0:
            route = p
    var root = _free_run(w, g, member, 1)
    if route == 0 or root < 0:
        return
    _node_made(w, g, member, root, -1, whole(w, g.node_at(member, node) + ND_DEPTH), route)
    _ = _leaf_made(w, g, member, root, -1)
    put_whole(w, g.route_at(member, route), node)
    put_whole(w, g.route_at(member, route) + 1, root)
    put_whole(w, g.node_at(member, node) + ND_ALTERNATE, route)


@always_inline
def _pruned(w: WordP, g: Grove, member: Int, node: Int):
    """The alternate beside `node`, if there is one, goes."""
    var route = whole(w, g.node_at(member, node) + ND_ALTERNATE)
    if route == 0:
        return
    _freed(w, g, member, whole(w, g.route_at(member, route) + 1), -1)
    put_whole(w, g.node_at(member, node) + ND_ALTERNATE, 0)


@always_inline
def _switched(w: WordP, g: Grove, member: Int, node: Int):
    """The alternate beside `node` takes its place: the words of its root are written over the node's, so the node's parent still names it."""
    var at = g.node_at(member, node)
    var route = whole(w, at + ND_ALTERNATE)
    var root = whole(w, g.route_at(member, route) + 1)
    var root_at = g.node_at(member, root)
    _freed(w, g, member, node, route)
    for k in range(ND_WORDS):  # the root's words but for where it stands
        if k != ND_PARENT and k != ND_DEPTH and k != ND_ROUTE:
            w[unsafe_offset=at + k] = w[unsafe_offset=root_at + k]
    if whole(w, at + ND_STATUS) == NS_BRANCH:
        var first = whole(w, at + ND_FIRST)
        for side in range(whole(w, at + ND_COUNT)):  # its children
            put_whole(w, g.node_at(member, first + side) + ND_PARENT, node)
    var beside = whole(w, at + ND_ALTERNATE)
    if beside != 0:
        put_whole(w, g.route_at(member, beside), node)
    if g.watch_at != 0:
        for k in range(adwin_words(AD_INNER)):  # its detector
            w[unsafe_offset=g.watch_of(member, node) + k] = w[unsafe_offset=g.watch_of(member, root) + k]
    put_whole(w, root_at + ND_STATUS, NS_FREE)
    put_whole(w, g.route_at(member, route), -1)
    put_whole(w, g.route_at(member, route) + 1, -1)


@always_inline
def forest_detector(w: WordP, g: Grove, member: Int, which: Int):
    """An empty detector of a forest's member: 0 the warning's, 1 the drift's."""
    adwin_begin(w.unsafe_offset(g.member_at(member) + g.detectors_at + which * adwin_words(AD_INNER)),
                _head(w, g, TH_WARN_DELTA if which == 0 else TH_DRIFT_DELTA), WATCH_CLOCK, AD_INNER, WATCH_LEAST, WATCH_GRACE)


@always_inline
def _forest_act(w: WordP, g: Grove, member: Int, what: Int):
    """Of an adaptive random forest: a warning starts a new tree beside the member's; a drift puts it, or an empty one, in the member's place."""
    var own = g.member_at(member)
    if what == AC_WARN:
        _pruned(w, g, member, 0)
        _started(w, g, member, 0)
        forest_detector(w, g, member, 0)
        put_whole(w, own + MB_WARNINGS, whole(w, own + MB_WARNINGS) + 1)
        return
    if whole(w, g.node_at(member, 0) + ND_ALTERNATE) != 0:
        _switched(w, g, member, 0)
    else:
        _freed(w, g, member, 0, -1)
        _node_made(w, g, member, 0, -1, 0, 0)
        _ = _leaf_made(w, g, member, 0, -1)
    forest_detector(w, g, member, 0)
    forest_detector(w, g, member, 1)
    w[unsafe_offset=own + MB_RIGHT] = D64_ZERO
    w[unsafe_offset=own + MB_SEEN] = D64_ZERO
    w[unsafe_offset=own + MB_SQUARES] = D64_ZERO
    put_whole(w, own + MB_DRIFTS, whole(w, own + MB_DRIFTS) + 1)


comptime DECIDE_WHOLE = 0
comptime DECIDE_SPLIT = 1
comptime DECIDE_CHANGES = 2


@always_inline
def decided[PART: Int](m: Int, route: Int, w: WordP):
    """SC_DECIDE. The end of the round of member m: the splits that were sought, then the changes the detectors found, the ones nearest the root
    first; the next round begins behind the last row. PART: DECIDE_SPLIT, the split down `route` alone, DECIDE_CHANGES, what follows the splits: the
    tapes are written between them, while the words of a leaf that was split still stand."""
    var g = Grove(w)
    var at = g.round_of(m)
    if place(w, at + RD_AGAIN) != 0:
        return
    var member = g.base + m
    comptime if PART != DECIDE_CHANGES:
        for p in range(g.routes):  # the routes
            var node = place(w, at + RD_EVENT + p) - 1
            if node >= 0 and (PART == DECIDE_WHOLE or p == route):
                _split(w, g, m, p, node)
    comptime if PART != DECIDE_SPLIT:
        _changed(w, g, m, at, member)


@always_inline
def _changed(w: WordP, g: Grove, m: Int, at: Int, member: Int):
    """What `decided` does behind the splits."""
    var acts = place(w, at + RD_ACTS)
    for k in range(acts):  # the changes
        var which = k if is_forest(g.kind) else acts - 1 - k
        var act = place(w, FR_ACTS) + 2 * (m * g.nodes + which)
        var node = place(w, act)
        var what = place(w, act + 1)
        if is_forest(g.kind):
            _forest_act(w, g, member, what)
            continue
        var node_at = g.node_at(member, node)
        if whole(w, node_at + ND_STATUS) != NS_BRANCH:
            continue  # (it went with a tree above it)
        var has = whole(w, node_at + ND_ALTERNATE) != 0
        if what == AC_START and not has:
            _started(w, g, member, node)
        elif what == AC_SWITCH and has:
            _switched(w, g, member, node)
        elif what == AC_PRUNE and has:
            _pruned(w, g, member, node)
    put_place(w, at + RD_CURSOR, place(w, at + RD_CURSOR) + place(w, at + RD_CUT))
    put_place(w, at + RD_LIMIT, 0)


# ---------------------------------------------------------------- the round's bookkeeping

comptime KEEP_RUN = 64


@always_inline
def kept(u: Int, back: Bool, w: WordP):
    """SC_KEEP, SC_RESTORE. KEEP_RUN words of a member: set aside before a round; put back where the round is done again."""
    var g = Grove(w)
    var runs = (g.member + KEEP_RUN - 1) // KEEP_RUN
    var m = u // runs
    var first = (u - m * runs) * KEEP_RUN
    if back and place(w, g.round_of(m) + RD_AGAIN) == 0:
        return
    var own = g.member_at(g.base + m)
    var aside = place(w, FR_KEPT) + m * g.member
    for k in range(first, min(first + KEEP_RUN, g.member)):  # the unit's words
        if back:
            w[unsafe_offset=own + k] = w[unsafe_offset=aside + k]
        else:
            w[unsafe_offset=aside + k] = w[unsafe_offset=own + k]


comptime ROUND_LEFT = 1
comptime ROUND_ROUTE = 2


@always_inline
def was_split(w: WordP, g: Grove, m: Int, route: Int) -> Int:
    """The node down `route` of member m that the round being decided has split, -1 for none."""
    var at = g.round_of(m)
    var node = place(w, at + RD_EVENT + route) - 1
    if node >= 0 and place(w, at + RD_AGAIN) == 0 and whole(w, g.node_at(m, node) + ND_STATUS) == NS_BRANCH:
        return node
    return -1


@always_inline
def rows_left[TAPES: Bool](members: Int, to: Int, w: WordP):
    """SC_LEFT. What the driver decides by, a plain integer: ROUND_LEFT where a member has rows left. TAPES: asked before the round is decided, of what
    it will be then, and ROUND_ROUTE times the number of routes, from the first on, among which are all that seek a split."""
    var g = Grove(w)
    var left = 0
    var upto = 0
    for m in range(members):  # the members
        var behind = place(w, g.round_of(m) + RD_CURSOR)
        comptime if TAPES:
            if place(w, g.round_of(m) + RD_AGAIN) != 0:
                left = ROUND_LEFT
                continue
            behind += place(w, g.round_of(m) + RD_CUT)
            for p in range(g.routes):  # the routes
                if place(w, g.round_of(m) + RD_EVENT + p) != 0:
                    upto = max(upto, p + 1)
        if behind < place(w, FR_N):
            left = ROUND_LEFT
    put_place(w, to, left + ROUND_ROUTE * upto)


# ---------------------------------------------------------------- boosting


@always_inline
def times_drawn(row: Int, lambdas: Int, w: WordP):
    """SC_TIMES. N. C. Oza and S. Russell, Online Bagging and Boosting, 2001: how often the member takes the row, a Poisson draw of the row's own
    mean, times the weight it was given."""
    var g = Grove(w)
    var mean = dto_f32(w[unsafe_offset=lambdas + row])
    var count = rs_poisson_at(rs_stream(_seed(w, g), UInt64(g.base) << 32), UInt64(_rows_learned(w, g) + row), mean, rs_poisson_consts(mean))
    var weight = dfrom_int(Int(count))
    if place(w, FR_GIVEN) != 0:
        weight = dmul(weight, w[unsafe_offset=place(w, FR_GIVEN) + row])
    w[unsafe_offset=place(w, FR_TIMES) + row] = weight


@always_inline
def reweighed(lambdas: Int, w: WordP):
    """SC_REWEIGH. The means the next member's draws take, row after row: lower where this member, once it learned the row, answers it right, by the
    weight of its right answers so far; higher where it answers it wrong. SERIAL: each row reads the sums the ones before it left."""
    var g = Grove(w)
    var own = g.member_at(g.base)
    var behind = _rows_learned(w, g)
    for row in range(place(w, FR_N)):  # the rows, in order
        var seen = dfrom_int(behind + row + 1)
        var mean = w[unsafe_offset=lambdas + row]
        var right = place(w, place(w, FR_LATE) + row) == 1 + dto_int(w[unsafe_offset=place(w, FR_Y) + row])
        var field = own + (MB_RIGHT if right else MB_SEEN)
        var sum = dadd(w[unsafe_offset=field], mean)
        w[unsafe_offset=field] = sum
        if dgt(sum, D64_ZERO):
            w[unsafe_offset=lambdas + row] = dmin(dmul(mean, ddiv(seen, dmul(D64_TWO, sum))), _MOST_MEAN)


@always_inline
def late_answer(w: WordP, own: WordP):
    """SC_LATE. What the member answers of the round's last row now: the round's own answer was found before its leaf was split. `own`: a word a
    class."""
    var g = Grove(w)
    var at = g.round_of(0)
    var row = place(w, at + RD_CURSOR) - 1
    if place(w, at + RD_CUT) == 0 or row < 0:
        return
    var x = w.unsafe_offset(place(w, FR_X) + row * g.d)
    put_place(w, place(w, FR_LATE) + row, 1 + leaf_answer(w, g, g.base, descend(w, g, g.base, 0, x), x, own))


# ---------------------------------------------------------------- the answers


@always_inline
def vote_written(m: Int, to: Int, w: WordP):
    """SC_VOTE. What member m's answer counts."""
    var g = Grove(w)
    w[unsafe_offset=to + m] = _vote_of(w, g, m)


@always_inline
def _told_class(sums: WordP, classes: Int) -> Int:
    """The class of the largest sum, the first of equal ones (class 0 where every one is 0: a model that has learned nothing), and the sums as shares
    of their total. (A plain integer below 0 would read as a NaN where an answer's words are published.)"""
    var total = D64_ZERO
    var best = 0
    for c in range(classes):  # the classes
        total = dadd(total, sums[unsafe_offset=c])
        if dgt(sums[unsafe_offset=c], sums[unsafe_offset=best]):
            best = c
    if dgt(total, D64_ZERO):
        for c in range(classes):  # the classes
            sums[unsafe_offset=c] = ddiv(sums[unsafe_offset=c], total)
    return best


@always_inline
def _numbers_shared(w: WordP, g: Grove, members: Int, own: WordP):
    """What the answer of each of a forest's regressors counts, to the third run of `members` words of `own`, whose first holds the answers and whose
    second the means of their squared errors so far. Their shares sum to 1. The median: 1 for the answer in the middle, a half each for the two there
    are of an even number (of equal answers the lower member is the lower one). The mean: alike, or, weighted, (S - s) / ((members - 1) S), s the
    member's squared error and S the sum of them all: the larger its error, the less it counts."""
    var total = D64_ZERO
    for m in range(members):  # the members
        total = dadd(total, own[unsafe_offset=members + m])
    var median = _head_whole(w, g, TH_MEDIAN) != 0
    var weighted = _head_whole(w, g, TH_WEIGHTED) != 0 and members > 1 and dgt(total, D64_ZERO)
    var alike = ddiv(D64_ONE, dfrom_int(members))
    for m in range(members):  # the members
        var share = alike
        if median:
            var rank = 0
            for k in range(members):  # how many answers are below it
                if dlt(own[unsafe_offset=k], own[unsafe_offset=m]) or (k < m and deq(own[unsafe_offset=k], own[unsafe_offset=m])):
                    rank += 1
            share = D64_ONE if rank == members // 2 else D64_ZERO
            if members % 2 == 0:
                share = D64_HALF if rank == members // 2 or rank == members // 2 - 1 else D64_ZERO
        elif weighted:
            share = ddiv(dsub(total, own[unsafe_offset=members + m]), dmul(dfrom_int(members - 1), total))
        own[unsafe_offset=2 * members + m] = share


@always_inline
def _number_joined(w: WordP, g: Grove, members: Int, own: WordP) -> D64:
    """The forest's number, of its members' (`_numbers_shared`)."""
    _numbers_shared(w, g, members, own)
    var sum = D64_ZERO
    for m in range(members):  # the members
        sum = dadd(sum, dmul(own[unsafe_offset=2 * members + m], own[unsafe_offset=m]))
    return sum


@always_inline
def _numbers_found(w: WordP, g: Grove, x: WordP, members: Int, own: WordP):
    """The answers of a forest's regressors to the row x, and the means of their squared errors so far."""
    for m in range(members):  # the members
        own[unsafe_offset=m] = leaf_number(w, g, m, descend(w, g, m, 0, x), x)
        own[unsafe_offset=members + m] = _mean_square(w, g.member_at(m))


@always_inline
def answered(row: Int, votes: Int, to: Int, labels: Int, w: WordP, own: WordP):
    """SC_ANSWER. Row `row` of X by every member: the classes' probabilities at `to` and the class, a plain integer, at `labels`; or a regressor's
    number at `to`. `own`: a word a class; of a forest of regressors three a member."""
    var g = Grove(w)
    var x = w.unsafe_offset(place(w, FR_X) + row * g.d)
    if g.kind == TK_FOREST_REGRESSOR:
        _numbers_found(w, g, x, place(w, FR_T), own)
        w[unsafe_offset=to + row] = _number_joined(w, g, place(w, FR_T), own)
        return
    if g.c == 0:
        w[unsafe_offset=to + row] = leaf_number(w, g, 0, descend(w, g, 0, 0, x), x)
        return
    var sums = w.unsafe_offset(to + row * g.c)
    for c in range(g.c):  # the classes
        sums[unsafe_offset=c] = D64_ZERO
    for m in range(place(w, FR_T)):  # the members
        _ = leaf_answer(w, g, m, descend(w, g, m, 0, x), x, own)
        for c in range(g.c):  # the classes
            sums[unsafe_offset=c] = dadd(sums[unsafe_offset=c], dmul(w[unsafe_offset=votes + m], own[unsafe_offset=c]))
    put_place(w, labels + row, _told_class(sums, g.c))


@always_inline
def _possible(w: WordP, g: Grove, leaf: Int, x: WordP) -> Bool:
    """Whether the naive Bayes finds a class possible at a row; where it finds none the leaf answers its shares, which are constant."""
    for c in range(g.c):  # the classes
        var fine = dgt(w[unsafe_offset=leaf + g.stats_at + c], D64_ZERO)
        for f in range(g.d):  # the features
            if fine and whole(w, leaf + g.looked_at + f) != 0:
                fine = dgt(class_likelihood(w.unsafe_offset(leaf + g.seen_at + f * g.obs), _categories(w, g, f), c, x[unsafe_offset=f]), D64_NEG_INF)
        if fine:
            return True
    return False


@always_inline
def pulled(row: Int, votes: Int, bars: Int, to: Int, w: WordP, own: WordP):
    """SC_PULL. The gradient in row `row` of X of a number whose gradient in the row's answers stands at `bars`, a word a class (or the one of a
    regressor), to `to`. The leaf a row reaches is constant between the thresholds, and so are a majority's shares and a mean. A naive Bayes has
    p_c = e^(l_c) / sum_k e^(l_k), so with s_c = d l_c / d x_f = -(x_f - mean_c) / variance_c the gradient is sum_c p_c s_c (g_c - sum_k p_k g_k);
    a line's is its slope. The members' parts are weighted by their votes over the votes' sum, a forest of regressors' by their shares: which answer
    is the median is a decision, held. `own`: as `answered`'s."""
    var g = Grove(w)
    var x = w.unsafe_offset(place(w, FR_X) + row * g.d)
    var sums = w.unsafe_offset(to + row * g.d)
    for f in range(g.d):  # the features
        sums[unsafe_offset=f] = D64_ZERO
    var total = D64_ZERO
    var members = place(w, FR_T)
    if g.kind == TK_FOREST_REGRESSOR:
        _numbers_found(w, g, x, members, own)
        _numbers_shared(w, g, members, own)
    for m in range(members):  # the members
        var leaf = g.leaf_at(m, whole(w, g.node_at(m, descend(w, g, m, 0, x)) + ND_LEAF))
        if g.c == 0:
            var way = _head_whole(w, g, TH_PREDICTION)
            if way == TP_BAYES or (way == TP_ADAPTIVE and not dlt(w[unsafe_offset=leaf + LF_FIRST], w[unsafe_offset=leaf + LF_SECOND])):
                var bar = w[unsafe_offset=bars + row]
                if g.kind == TK_FOREST_REGRESSOR:
                    bar = dmul(bar, own[unsafe_offset=2 * members + m])
                for f in range(g.d):  # the features
                    sums[unsafe_offset=f] = dadd(sums[unsafe_offset=f], dmul(bar, w[unsafe_offset=leaf + g.line_at + 1 + f]))
            continue
        var vote = w[unsafe_offset=votes + m]
        if leaf_answer(w, g, m, descend(w, g, m, 0, x), x, own) < 0:
            continue  # (a member that has learned nothing adds nothing)
        total = dadd(total, vote)
        if not _asks_bayes(w, g, leaf) or not _possible(w, g, leaf, x):
            continue
        var bar = w.unsafe_offset(bars + row * g.c)
        var mean = D64_ZERO
        for c in range(g.c):  # the classes
            mean = dadd(mean, dmul(own[unsafe_offset=c], bar[unsafe_offset=c]))
        for f in range(g.d):  # the features
            if _categories(w, g, f) > 0 or whole(w, leaf + g.looked_at + f) == 0:
                continue
            var part = D64_ZERO
            for c in range(g.c):  # the classes
                var seen = moments_at(w.unsafe_offset(leaf + g.seen_at + f * g.obs + 5 * c))
                var variance = moments_variance(seen)
                if dgt(own[unsafe_offset=c], D64_ZERO) and dgt(variance, D64_ZERO):
                    var slope = ddiv(dsub(seen[1], x[unsafe_offset=f]), variance)
                    part = dadd(part, dmul(dmul(own[unsafe_offset=c], slope), dsub(bar[unsafe_offset=c], mean)))
            sums[unsafe_offset=f] = dadd(sums[unsafe_offset=f], dmul(vote, part))
    if dgt(total, D64_ZERO):
        for f in range(g.d):  # the features
            sums[unsafe_offset=f] = ddiv(sums[unsafe_offset=f], total)


@always_inline
def tallied(row: Int, members: Int, labels: Int, w: WordP, own: WordP):
    """SC_TALLY. The same of a row that is learned, from what each member said of it before it learned it (FR_TOLD): the class alone, or a forest of
    regressors' number."""
    var g = Grove(w)
    if g.c == 0:
        for m in range(members):  # the members
            var said_at = place(w, FR_TOLD) + 2 * (m * place(w, FR_N) + row)
            own[unsafe_offset=m] = w[unsafe_offset=said_at]
            own[unsafe_offset=members + m] = w[unsafe_offset=said_at + 1]
        w[unsafe_offset=labels + row] = _number_joined(w, g, members, own)
        return
    for c in range(g.c):  # the classes
        var sum = D64_ZERO
        for m in range(members):  # the members
            sum = dadd(sum, w[unsafe_offset=place(w, FR_TOLD) + (m * place(w, FR_N) + row) * g.c + c])
        own[unsafe_offset=c] = sum
    put_place(w, labels + row, _told_class(own, g.c))


@always_inline
def node_told(u: Int, to: Int, w: WordP):
    """SC_NODE. Node u % nodes of member u // nodes, as seven runs of numbers: what it is (0 nothing, or of an alternate; 1 a leaf; 2 a branch), its
    parent, the feature, value and first child of a branch, its depth, and the rows a leaf has taken; 0 for what it has not."""
    var g = Grove(w)
    var m = u // g.nodes
    var at = g.node_at(m, u - m * g.nodes)
    var total = place(w, FR_T) * g.nodes
    var status = whole(w, at + ND_STATUS)
    var top = u - m * g.nodes
    if status != NS_FREE:
        while whole(w, g.node_at(m, top) + ND_PARENT) >= 0:  # up to its root
            top = whole(w, g.node_at(m, top) + ND_PARENT)
    var own = status != NS_FREE and top == 0
    var branch = own and status == NS_BRANCH
    put_place(w, to + u, status if own else 0)
    put_place(w, to + total + u, max(whole(w, at + ND_PARENT), 0) if own else 0)
    put_place(w, to + 2 * total + u, whole(w, at + ND_FEATURE) if branch else 0)
    w[unsafe_offset=to + 3 * total + u] = w[unsafe_offset=at + ND_VALUE] if branch else D64_ZERO
    put_place(w, to + 4 * total + u, whole(w, at + ND_FIRST) if branch else 0)
    put_place(w, to + 5 * total + u, whole(w, at + ND_DEPTH) if own else 0)
    var weight = D64_ZERO
    if own and not branch:
        weight = w[unsafe_offset=g.leaf_at(m, whole(w, at + ND_LEAF)) + LF_WEIGHT]
    w[unsafe_offset=to + 6 * total + u] = weight


@always_inline
def member_told(m: Int, to: Int, w: WordP):
    """And member m's three counts: its warnings, its drifts and the alternates that stand, plain integers."""
    var g = Grove(w)
    var own = g.member_at(m)
    var standing = 0
    for p in range(1, g.routes):  # the alternates
        if whole(w, g.route_at(m, p) + 1) >= 0:
            standing += 1
    var total = place(w, FR_T)
    put_place(w, to + m, whole(w, own + MB_WARNINGS))
    put_place(w, to + total + m, whole(w, own + MB_DRIFTS))
    put_place(w, to + 2 * total + m, standing)


# ---------------------------------------------------------------- the beginning, and what is refused


@always_inline
def member_begun(m: Int, w: WordP):
    """SC_ADD with KIND 1. Member m with one empty leaf; its words are 0."""
    var g = Grove(w)
    for p in range(g.routes):  # the routes
        put_whole(w, g.route_at(m, p), -1)
        put_whole(w, g.route_at(m, p) + 1, 0 if p == 0 else -1)
    _node_made(w, g, m, 0, -1, 0, 0)
    _ = _leaf_made(w, g, m, 0, -1)
    if is_forest(g.kind):
        forest_detector(w, g, m, 0)
        forest_detector(w, g, m, 1)


@always_inline
def cleared(u: Int, at: Int, count: Int, value: D64, w: WordP):
    """SC_CLEAR. KEEP_RUN words of the `count` from `at` on are `value`: 0, or with KIND 1 one."""
    for k in range(u * KEEP_RUN, min((u + 1) * KEEP_RUN, count)):  # the unit's words
        w[unsafe_offset=at + k] = value


@always_inline
def rows_counted(w: WordP):
    """SC_ADD with KIND 2. The rows of this run are behind the record: the places of the next draws."""
    var g = Grove(w)
    put_rows_behind(w, g.state + TH_ROWS, g.state + TH_ROWS_HIGH, _rows_learned(w, g) + place(w, FR_N))


comptime CHECK_RUN = 1024
comptime BAD_LABEL = 1
comptime BAD_CATEGORY = 2
comptime BAD_WEIGHT = 4


@always_inline
def checked(u: Int, to: Int, labels: Bool, w: WordP):
    """SC_CHECK. What is wrong in run u of CHECK_RUN rows: a label that is no class, a category that is none of the feature's, a weight below 0."""
    var g = Grove(w)
    var bad = 0
    for row in range(u * CHECK_RUN, min((u + 1) * CHECK_RUN, place(w, FR_N))):  # the run's rows
        if labels and g.c > 0 and not _is_code(w[unsafe_offset=place(w, FR_Y) + row], g.c):
            bad |= BAD_LABEL
        if labels and place(w, FR_GIVEN) != 0 and dlt(w[unsafe_offset=place(w, FR_GIVEN) + row], D64_ZERO):
            bad |= BAD_WEIGHT
        for f in range(g.d):  # the features
            var categories = _categories(w, g, f)
            if categories > 0 and not _is_code(w[unsafe_offset=place(w, FR_X) + row * g.d + f], categories):
                bad |= BAD_CATEGORY
    put_place(w, to + u, bad)


@always_inline
def _is_code(v: D64, count: Int) -> Bool:
    """Whether v, a finite number, is one of 0 .. count - 1."""
    if dlt(v, D64_ZERO) or not dlt(v, dfrom_int(count)):
        return False
    return deq(v, dfrom_int(dto_int(v)))


@always_inline
def joined(from_: Int, count: Int, to: Int, w: WordP):
    """SC_ADD. Every mark of `count` plain integers, in one."""
    var bad = 0
    for k in range(count):  # the runs
        bad |= place(w, from_ + k)
    put_place(w, to, bad)
