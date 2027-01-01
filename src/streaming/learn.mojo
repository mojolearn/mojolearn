# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DRIVER OF THE TREES AND THEIR ENSEMBLES: a record made, a batch learned, a batch answered, a record described.

A BATCH IS LEARNED IN ROUNDS (streaming/tree_cells.mojo says why): each round is ten launches or fewer over every member at once, and ends, for a
member, at the row where its tree changes. The host reads one number a round, whether rows are left, and decides nothing else. A batch without a
split is one round for each `W` rows, W a bound on the scratch and not on the answer.

  route, labels, line, observe, say, judge, offer, decide, restore, left

BOOSTING's members follow one another, since what a member is given depends on how the one before it did at the same rows: a run of rounds a member.

State: none."""
from core.d64_words import dfrom_f32, dv, dw
from core.device_lent import lent_home_counted
from core.device_room import device_room, room_bounded
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from randstreams.stream import rs_poisson_consts
from streaming.back_cells import back_words
from streaming.request import Given
from streaming.tree_cells import (
    BAD_CATEGORY, BAD_LABEL, BAD_WEIGHT, CHECK_RUN, KEEP_RUN, ROUND_LEFT, ROUND_PARTED, parted_words, says_words,
)
from streaming.words import (
    AD_INNER, FR_ACTS, FR_AFTER, FR_AT, FR_BASE, FR_BAYES, FR_BIRTHS, FR_C, FR_D, FR_DETECTORS, FR_GIVEN, FR_HEAD, FR_KEPT, FR_KIND, FR_LABELS, FR_LANES, FR_LATE,
    FR_LEAF, FR_LEAVES, FR_LEAVES_AT, FR_LEN, FR_LIKELY, FR_LINE, FR_LINES, FR_LOOKED, FR_MEMBER, FR_MERIT, FR_N, FR_NODES, FR_NODES_AT, FR_OBS, FR_P,
    FR_PARTED, FR_POISSON, FR_ROUTED, FR_SAYS, FR_SEEN, FR_STATE, FR_STATS, FR_T, FR_TAPE, FR_TIMES, FR_TOLD, FR_W, FR_WATCH, FR_WEIGHT, FR_X, FR_Y, LF_HEAD,
    MB_ROUTES, MT_WORDS, ND_WORDS, RD_EVENT, SC_ADD, SC_ANSWER, SC_CHECK, SC_CLEAR, SC_DECIDE, SC_HEIR, SC_JUDGE, SC_KEEP, SC_LABELS, SC_LATE,
    SC_LEARN_BACK, SC_LEFT, SC_LINE, SC_MERIT, SC_NODE, SC_OBSERVE, SC_PULL, SC_RESTORE, SC_REWEIGH, SC_ROUTE, SC_SAY, SC_TALLY, SC_TIMES, SC_VOTE, TH_C,
    TH_CATEGORIES, TH_D, TH_HEAD, TH_KIND, TH_LAMBDA, TH_LEAVES, TH_NODES, TH_OBS, TH_PREDICTION, TH_ROUTES, TH_T, TK_BOOSTING, TK_FOREST_REGRESSOR,
    TP_ADAPTIVE, TP_MAJORITY, adwin_words, is_adaptive, is_forest,
)

#: the 64-bit words of a round's rows, and the most rows of one: one unit folds them in order
comptime _ROUND_WORDS = 4194304
comptime _ROUND_ROWS = 1024
#: the words of what the members said of the rows of a block
comptime _TOLD_WORDS = 16777216
#: the numbers the one unit of a backward launch works through: a GPU ends a launch that runs for seconds
comptime _BACK_WORK = 4194304


struct TreeShape(Copyable, Movable):
    """The sizes of a model's record, by its head."""

    var head: List[Float64]
    var d: Int
    var c: Int
    var t: Int
    var nodes: Int
    var leaves: Int
    var obs: Int
    var routes: Int
    var kind: Int
    var stats: Int
    var line_at: Int
    var looked_at: Int
    var seen_at: Int
    var leaf: Int
    var detectors_at: Int
    var nodes_at: Int
    var watch_at: Int
    var leaves_at: Int
    var member: Int

    def __init__(out self, head: List[Float64]):
        self.head = head.copy()
        self.d = Int(head[TH_D])
        self.c = Int(head[TH_C])
        self.t = Int(head[TH_T])
        self.nodes = Int(head[TH_NODES])
        self.leaves = Int(head[TH_LEAVES])
        self.obs = Int(head[TH_OBS])
        self.routes = Int(head[TH_ROUTES])
        self.kind = Int(head[TH_KIND])
        self.stats = self.c if self.c > 0 else 3
        self.line_at = LF_HEAD + self.stats
        self.looked_at = self.line_at + (self.d + 1 if self.c == 0 else 0)
        self.seen_at = self.looked_at + self.d
        self.leaf = self.seen_at + self.d * self.obs
        self.detectors_at = MB_ROUTES + 2 * self.routes
        self.nodes_at = self.detectors_at + (2 * adwin_words(AD_INNER) if is_forest(self.kind) else 0)
        var after = self.nodes_at + self.nodes * ND_WORDS
        self.watch_at = after if is_adaptive(self.kind) else 0
        self.leaves_at = after + (self.nodes * adwin_words(AD_INNER) if is_adaptive(self.kind) else 0)
        self.member = self.leaves_at + self.leaves * self.leaf

    def told(self) -> Int:
        """What a member says of a row, where the members' answers are put together: its classes' probabilities, or its number and its error."""
        if self.kind == TK_FOREST_REGRESSOR:
            return 2
        return self.c

    def own(self) -> Int:
        """The words a unit that puts them together has of its own."""
        return 3 * self.t if self.kind == TK_FOREST_REGRESSOR else max(self.c, 1)

    def before(self) -> Int:
        """The words before the first member."""
        return TH_HEAD + self.d

    def words(self) -> Int:
        return self.before() + self.t * self.member

    def says(self) -> Int:
        return Int(self.head[TH_PREDICTION])

    def categories(self) -> Int:
        """The most categories of a feature."""
        return Int(self.head[TH_CATEGORIES])


struct Frame(Movable):
    """The whole numbers at the head of a column's words, and the words given out so far."""

    var words: List[UInt64]
    var total: Int

    def __init__(out self, g: TreeShape):
        """The record stands first."""
        self.words = List[UInt64](length=FR_LEN, fill=UInt64(0))
        self.total = FR_LEN
        self.room(FR_STATE, g.words())
        self.set(FR_D, g.d)
        self.set(FR_C, g.c)
        self.set(FR_P, g.routes)
        self.set(FR_T, g.t)
        self.set(FR_MEMBER, g.member)
        self.set(FR_DETECTORS, g.detectors_at)
        self.set(FR_NODES_AT, g.nodes_at)
        self.set(FR_WATCH, g.watch_at)
        self.set(FR_LEAVES_AT, g.leaves_at)
        self.set(FR_NODES, g.nodes)
        self.set(FR_LEAVES, g.leaves)
        self.set(FR_LEAF, g.leaf)
        self.set(FR_STATS, LF_HEAD)
        self.set(FR_LINE, g.line_at)
        self.set(FR_LOOKED, g.looked_at)
        self.set(FR_SEEN, g.seen_at)
        self.set(FR_OBS, g.obs)
        self.set(FR_KIND, g.kind)
        self.set(FR_HEAD, g.before())

    def set(mut self, field: Int, value: Int):
        self.words[field] = UInt64(value)

    def at(self, field: Int) -> Int:
        return Int(self.words[field])

    def room(mut self, field: Int, count: Int):
        """The next `count` words are the part `field`."""
        self.words[field] = UInt64(self.total)
        self.total += max(count, 0)

    def more(mut self, count: Int) -> Int:
        """The place of `count` words no cell finds by the frame."""
        var at = self.total
        self.total += max(count, 0)
        return at


def _came_home() raises:
    """A number of a column's words brought to the host for the driver to decide by: a session's record says so."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        lent_home_counted()


# ---------------------------------------------------------------- a record


def tree_made_on[C: WordColumn](g: TreeShape, nominal: List[Int], to: Given) raises:
    """A model that has learned nothing: a leaf a member."""
    var frame = Frame(g)
    var state = frame.at(FR_STATE)
    var c = C(frame.total, 1)
    c.put(0, frame.words.copy())
    c.run[SC_CLEAR]((g.words() + KEEP_RUN - 1) // KEEP_RUN, 0, 0, KEEP_RUN, QuadArgs(state, g.words()))
    var head = List[UInt64](capacity=g.before())
    for k in range(TH_HEAD):  # small-loop(the settings)
        head.append(dw(g.head[k]))
    for f in range(g.d):  # small-loop(the features' categories)
        head.append(dw(Float64(nominal[f])))
    c.finish()  # (the launch above clears the words this copy writes)
    c.put(state, head^)
    c.run[SC_ADD, 1](g.t, 0, 0, g.leaf + 64 * g.leaves, QuadArgs())
    c.give(state, g.words(), to.address, to.wide, to.there)
    c.finish()


def _checked_on[C: WordColumn](mut c: C, n: Int, at: Int, labels: Bool, g: TreeShape, where: String) raises:
    """Refuses a label that is no class, a category that is none of its feature's and a negative weight: one number comes home."""
    if g.c == 0 and g.categories() == 0 and not labels:
        return
    var runs = (n + CHECK_RUN - 1) // CHECK_RUN
    c.run[SC_CHECK](runs, 0, 0, CHECK_RUN * (2 + g.d), QuadArgs(at, 1 if labels else 0))
    c.run[SC_ADD](1, 0, 0, runs, QuadArgs(at, runs, at + runs))
    _came_home()
    var bad = Int(c.take(at + runs, 1)[0])
    if (bad & BAD_LABEL) != 0:
        raise Error("ValueError: " + where + ": y must hold the classes 0 to " + String(g.c - 1) + " as whole numbers")
    if (bad & BAD_CATEGORY) != 0:
        raise Error("ValueError: " + where + ": a feature of nominal_attributes must hold the categories 0 to " + String(g.categories() - 1)
                    + " as whole numbers")
    if (bad & BAD_WEIGHT) != 0:
        raise Error("ValueError: " + where + ": w must not be negative")


# ---------------------------------------------------------------- learning


struct LearnPlan(Movable):
    """Which launches a batch needs."""

    var judges: Bool
    var bayes: Bool
    var line: Bool
    var keeps: Bool
    var boosts: Bool
    var lanes: Int
    var left: Int
    var lambdas: Int

    def __init__(out self, g: TreeShape, tells: Bool):
        self.boosts = g.kind == TK_BOOSTING
        self.keeps = is_forest(g.kind) or is_adaptive(g.kind)
        self.judges = tells or self.keeps or self.boosts or g.says() == TP_ADAPTIVE
        self.bayes = g.c > 0 and self.judges and g.says() != TP_MAJORITY
        self.line = g.c == 0 and g.says() != TP_MAJORITY
        self.lanes = 1
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            self.lanes = min(8, g.leaves)  # (units of one leaf's rows each: how many changes no word)
        self.left = 0
        self.lambdas = 0


def _rounds_on[C: WordColumn, TAPES: Bool](mut c: C, g: TreeShape, frame: Frame, plan: LearnPlan) raises:
    """Every row of the frame's block into the frame's members. TAPES: and a regressor's tapes, what its gradient reads; behind a round that split a
    leaf one launch more finds the child that each row behind it began."""
    comptime TAPED = 1 if TAPES else 0
    var members = frame.at(FR_T)
    var w = frame.at(FR_W)
    var p = g.routes
    c.put(0, frame.words.copy())
    c.put(frame.at(FR_AT), List[UInt64](length=members * (RD_EVENT + p), fill=UInt64(0)))
    var runs = (g.member + KEEP_RUN - 1) // KEEP_RUN
    var classes = max(g.c, 1)
    while True:  # driver-loop: over the rounds: a tree's next split is sought in the statistics its last one left
        if plan.keeps:
            c.run[SC_KEEP](members * runs, 0, 0, KEEP_RUN, QuadArgs())
        c.run[SC_ROUTE](members * w, 0, 0, 64 * p, QuadArgs())
        c.run[SC_LABELS, TAPED](members, 0, 0, w * p * (16 + 2 * g.stats), QuadArgs())
        if plan.line:
            c.run[SC_LINE, TAPED](members * p * plan.lanes, 0, 0, w * (8 + 4 * g.d), QuadArgs())
        c.run[SC_OBSERVE](members * p * g.d * plan.lanes, 0, 0, w * (24 + (40 * classes if plan.bayes else 0)), QuadArgs())
        if plan.judges:
            if g.c > 0:
                c.run[SC_SAY](members * p * w, 0, 0, classes * (8 + (g.d + 40 if plan.bayes else 0)), QuadArgs())
            c.run[SC_JUDGE, TAPED](members, 0, 0, w * p * (32 + (2000 if plan.keeps else 0)), QuadArgs())
        c.run[SC_MERIT](members * p * g.d, max(g.categories(), 2) * classes, 0, 4096 * classes, QuadArgs())
        c.run[SC_DECIDE, TAPED](members, 0, 0, 16 * g.d + 4 * g.leaf + 8 * g.nodes, QuadArgs())
        if plan.boosts:
            c.run[SC_LATE](1, classes, 0, 64 * classes * g.d, QuadArgs())
        if plan.keeps:
            c.run[SC_RESTORE](members * runs, 0, 0, KEEP_RUN, QuadArgs())
        c.run[SC_LEFT, TAPED](1, 0, 0, members, QuadArgs(members, plan.left))
        _came_home()
        var left = c.take(plan.left, 1)[0]
        comptime if TAPES:
            if (left & UInt64(ROUND_PARTED)) != UInt64(0):
                c.run[SC_HEIR](members * frame.at(FR_N), 0, 0, 64 * p, QuadArgs())
        if (left & UInt64(ROUND_LEFT)) == UInt64(0):
            return


def tree_learned_on[C: WordColumn](g: TreeShape, state: Given, x: Given, y: Given, weights: Given, n: Int, to: Given, says: Given,
                                   where: String) raises:
    """n rows into the record at `state`, the record after them to `to`; `says` (where it has an address): what the model answered of each row before
    it learned it."""
    _learned_on[C, False](g, state, x, y, weights, n, to, says, List[Given](), where)


def tree_learned_back_on[C: WordColumn](g: TreeShape, state: Given, x: Given, y: Given, weights: Given, n: Int, bar: Given, to: List[Given],
                                        where: String) raises:
    """The gradients in n rows, their targets and their weights (`to`, in this order) of a number whose gradients in what a regressor answered of
    each row before it learned it are `bar`. The rows are learned again, and the record after them is not handed back."""
    var bars: List[Given] = [bar, to[0], to[1], to[2]]
    _learned_on[C, True](g, state, x, y, weights, n, Given(), Given(), bars, where)


def _members_at_once(members: Int, bytes: Int) raises -> Int:
    """How many members' tapes, of so many bytes each, are held together: as many as the device has room for (core/device_room.mojo). It changes no word:
    a member is learned and gone back through by its own rows and draws, and what it asks of the others (their answers and errors) stands before the
    first of them is gone back through. The CPU library holds them all but for a check's bound."""
    var bounded = False
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return max(room_bounded(members, bytes, bounded), 1)
    else:
        return max(device_room(sequence_ctx(), members, bytes), 1)


struct BackParts(ImplicitlyCopyable, Movable):
    """Where the gradients of n rows stand in the column, a run of rows a member: those given, those made, and a forest's in its answers and errors."""

    var given: Int
    var in_y: Int
    var in_w: Int
    var in_x: Int
    var parts: Int
    var errs: Int

    def __init__(out self, given: Int, all: Int, n: Int, d: Int, forest: Bool):
        self.given = given
        self.in_y = given + n
        self.in_w = self.in_y + all
        self.in_x = self.in_w + all
        self.parts = self.in_x + all * d if forest else given
        self.errs = self.parts + all if forest else given


def _shared_back_on[C: WordColumn](mut c: C, g: TreeShape, n: Int, p: BackParts) raises:
    """Of a forest's answers those of its members and their errors."""
    c.run[SC_LEARN_BACK, 2](n, g.own(), 0, g.t * (g.own() + 16), QuadArgs(p.parts, p.errs, i5=p.given, i6=g.t))


def _swept_on[C: WordColumn](mut c: C, g: TreeShape, members: Int, n: Int, line: Bool, p: BackParts) raises:
    """The rows of the frame's members backwards over their tapes."""
    var each = g.routes * (32 + 8 * g.d)
    var left = n
    while left > 0:  # driver-loop: over the launches of a long batch, from its last rows to its first (streaming/back_cells.mojo)
        var count = min(max(_BACK_WORK // each, 1), left)
        left -= count
        var at = QuadArgs(p.parts, p.errs, p.in_x, p.in_y, p.in_w, left, count)
        if line:
            c.run[SC_LEARN_BACK, 1](members, 0, 0, count * each, at)
        else:
            c.run[SC_LEARN_BACK, 0](members, 0, 0, count * 32 * g.routes, at)


def _pulled_back_on[C: WordColumn](mut c: C, g: TreeShape, mut frame: Frame, plan: LearnPlan, state: Given, n: Int, group: Int, taped: Int,
                                   p: BackParts) raises:
    """The members learned with their tapes and gone back through, `group` of them at a time. Where that is not all of a forest it learns once more
    without tapes first: what a member counts depends on every one's errors."""
    var forest = g.kind == TK_FOREST_REGRESSOR
    if group < g.t:
        c.finish()
        _rounds_on[C, False](c, g, frame, plan)
        _shared_back_on[C](c, g, n, p)
    var first = 0
    while first < g.t:  # driver-loop: over the runs of members whose tapes the device holds together (one where it holds them all)
        var members = min(group, g.t - first)
        c.finish()  # (the launches before read the record and the frame that the copies below write)
        if group < g.t:
            c.load(frame.at(FR_STATE), state.address, g.words(), state.wide, state.there)
            frame.set(FR_BASE, first)
            frame.set(FR_T, members)
        c.run[SC_CLEAR]((taped + KEEP_RUN - 1) // KEEP_RUN, 0, 0, KEEP_RUN, QuadArgs(frame.at(FR_TAPE), taped))
        _rounds_on[C, True](c, g, frame, plan)
        if forest and group >= g.t:
            _shared_back_on[C](c, g, n, p)
        _swept_on[C](c, g, members, n, plan.line, p)
        first += members
    if g.t > 1:
        c.run[SC_LEARN_BACK, 3](n, 0, 0, g.t * (g.d + 2), QuadArgs(0, 0, p.in_x, p.in_y, p.in_w, g.t))


def _learned_on[C: WordColumn, TAPES: Bool](g: TreeShape, state: Given, x: Given, y: Given, weights: Given, n: Int, to: Given, says: Given,
                                            bars: List[Given], where: String) raises:
    """The body of the two: TAPES, with what the gradient reads, and then the gradient (`bars`: what is given, then where the three go)."""
    var tells = TAPES or says.address != 0
    var plan = LearnPlan(g, tells)
    var members = 1 if plan.boosts else g.t
    var block = n
    if not TAPES and (tells or plan.boosts):
        block = max(min(n, _TOLD_WORDS // (g.t * max(g.told(), 1))), 1)
    var after = 1 if plan.boosts else 0
    var row = g.routes * (2 + (1 + after) * (g.stats + (g.d * g.c if plan.bayes else 0) + (says_words(g.c) if plan.judges and g.c > 0 else 0))) + 1
    var w = max(min(min(block, _ROUND_ROWS), _ROUND_WORDS // (members * row)), 1)
    var frame = Frame(g)
    frame.room(FR_X, n * g.d)
    frame.room(FR_Y, n)
    if weights.address != 0:
        frame.room(FR_GIVEN, n)
    var x_at = frame.at(FR_X)
    var y_at = frame.at(FR_Y)
    var weights_at = frame.at(FR_GIVEN)
    frame.set(FR_W, w)
    frame.set(FR_T, members)
    frame.set(FR_AFTER, after)
    frame.set(FR_BAYES, 1 if plan.bayes else 0)
    frame.set(FR_LANES, plan.lanes)
    frame.room(FR_AT, members * (RD_EVENT + g.routes))
    frame.room(FR_ROUTED, members * g.routes * w)
    frame.room(FR_WEIGHT, members * w)
    frame.room(FR_LABELS, members * g.routes * w * (1 + after) * g.stats)
    frame.room(FR_LIKELY, members * g.routes * w * (1 + after) * g.d * g.c if plan.bayes else 0)
    frame.room(FR_SAYS, members * g.routes * w * (1 + after) * says_words(g.c) if plan.judges else 0)
    frame.room(FR_MERIT, members * g.routes * g.d * MT_WORDS)
    frame.room(FR_ACTS, 2 * members * g.nodes)
    frame.room(FR_LINES, members * g.routes * w)
    frame.room(FR_POISSON, 8)
    if plan.keeps:
        frame.room(FR_KEPT, members * g.member)
    var births = max(g.categories(), 2)
    var group = members
    if TAPES and members > 1:
        group = _members_at_once(members, 8 * back_words(n, 1, g.routes, g.leaves, g.d, births))
    var taped = back_words(n, group, g.routes, g.leaves, g.d, births) if TAPES else 0
    if TAPES:
        frame.room(FR_TAPE, taped)
        frame.set(FR_BIRTHS, births)
        frame.room(FR_PARTED, group * g.routes * parted_words(g.obs))
    # what is given, then of each member the gradients in y, in w and in X, and a forest's in its answers and in its errors
    var forest = g.kind == TK_FOREST_REGRESSOR
    var made = frame.more(n + g.t * n * (g.d + 2 + (2 if forest else 0)) if TAPES else 0)
    var told = frame.more(g.t * block * g.told() if tells else 0)
    if plan.boosts:
        frame.room(FR_LATE, block)
        frame.room(FR_TIMES, block)
        plan.lambdas = frame.more(block)
    var answers = frame.more(n if tells else 0)
    plan.left = frame.more(1)
    var checks = frame.more((n + CHECK_RUN - 1) // CHECK_RUN + 1)

    var c = C(frame.total, 1)
    c.load(frame.at(FR_STATE), state.address, g.words(), state.wide, state.there)
    c.load(x_at, x.address, n * g.d, x.wide, x.there)
    c.load(y_at, y.address, n, y.wide, y.there)
    c.load(weights_at, weights.address, n, weights.wide, weights.there)
    if TAPES:
        c.load(made, bars[0].address, n, bars[0].wide, bars[0].there)
    var mean = rs_poisson_consts(Float32(g.head[TH_LAMBDA]))
    var consts = List[UInt64](capacity=8)
    for k in range(8):  # small-loop(the draws' constants)
        consts.append(dfrom_f32(mean[k]))
    c.put(frame.at(FR_POISSON), consts^)
    frame.set(FR_N, n)
    c.put(0, frame.words.copy())
    _checked_on[C](c, n, checks, True, g, where)
    comptime if TAPES:
        frame.set(FR_TOLD, told if g.told() > 0 else answers)
        var p = BackParts(made, g.t * n, n, g.d, forest)
        _pulled_back_on[C](c, g, frame, plan, state, n, group, taped, p)
        c.give(p.in_x, n * g.d, bars[1].address, bars[1].wide, bars[1].there)
        c.give(p.in_y, n, bars[2].address, bars[2].wide, bars[2].there)
        c.give(p.in_w, n, bars[3].address, bars[3].wide, bars[3].there)
        c.finish()
        return

    var first = 0
    while first < n:  # driver-loop: over the blocks of rows, whose answers' words are bounded
        var count = min(block, n - first)
        frame.set(FR_N, count)
        frame.set(FR_X, x_at + first * g.d)
        frame.set(FR_Y, y_at + first)
        if weights.address != 0:
            frame.set(FR_GIVEN, weights_at + first)
        if tells:
            frame.set(FR_TOLD, told if g.told() > 0 else answers + first)
        if plan.boosts:
            c.run[SC_CLEAR, 1]((count + KEEP_RUN - 1) // KEEP_RUN, 0, 0, KEEP_RUN, QuadArgs(plan.lambdas, count))
            for m in range(g.t):  # driver-loop: over the members, each of which is given what the one before it left
                frame.set(FR_BASE, m)
                c.finish()  # (a launch of the member before may still read the frame this copy writes)
                c.put(0, frame.words.copy())
                c.run[SC_TIMES](count, 0, 0, 64, QuadArgs(plan.lambdas))
                _rounds_on[C, False](c, g, frame, plan)
                c.run[SC_REWEIGH](1, 0, 0, 16 * count, QuadArgs(plan.lambdas))
        else:
            c.finish()
            _rounds_on[C, False](c, g, frame, plan)
        if tells and g.told() > 0:
            c.run[SC_TALLY](count, g.own(), 0, g.t * (g.own() + 8), QuadArgs(g.t, answers + first))
        c.run[SC_ADD, 2](1, 0, 0, 1, QuadArgs())
        first += count
    c.give(frame.at(FR_STATE), g.words(), to.address, to.wide, to.there)
    c.give(answers, n, says.address, says.wide, says.there)
    c.finish()


# ---------------------------------------------------------------- the answers


def tree_answered_on[C: WordColumn](g: TreeShape, state: Given, x: Given, n: Int, labels: Given, shares: Given, where: String) raises:
    """Of n rows the class (`labels`) and the classes' probabilities (`shares`, n x classes), or a regressor's number (`shares`, n)."""
    var classes = max(g.c, 1)
    var frame = Frame(g)
    frame.room(FR_X, n * g.d)
    frame.set(FR_N, n)
    var votes = frame.more(g.t)
    var to = frame.more(n * classes)
    var told = frame.more(n)
    var checks = frame.more((n + CHECK_RUN - 1) // CHECK_RUN + 1)
    var c = C(frame.total, 1)
    c.put(0, frame.words.copy())
    c.load(frame.at(FR_STATE), state.address, g.words(), state.wide, state.there)
    c.load(frame.at(FR_X), x.address, n * g.d, x.wide, x.there)
    if g.categories() > 0:
        _checked_on[C](c, n, checks, False, g, where)
    c.run[SC_VOTE](g.t, 0, 0, 64, QuadArgs(votes))
    c.run[SC_ANSWER](n, g.own(), 0, g.t * (64 + 40 * classes * g.d + g.own()), QuadArgs(votes, to, told))
    c.give(told, n, labels.address, labels.wide, labels.there)
    c.give(to, n * classes, shares.address, shares.wide, shares.there)
    c.finish()


def tree_pulled_on[C: WordColumn](g: TreeShape, state: Given, x: Given, n: Int, bar: Given, to: Given, where: String) raises:
    """The gradient in n rows of a number whose gradient in the probabilities (n x classes), or in a regressor's answers (n), is `bar`."""
    var classes = max(g.c, 1)
    var frame = Frame(g)
    frame.room(FR_X, n * g.d)
    frame.set(FR_N, n)
    var votes = frame.more(g.t)
    var bars = frame.more(n * classes)
    var made = frame.more(n * g.d)
    var checks = frame.more((n + CHECK_RUN - 1) // CHECK_RUN + 1)
    var c = C(frame.total, 1)
    c.put(0, frame.words.copy())
    c.load(frame.at(FR_STATE), state.address, g.words(), state.wide, state.there)
    c.load(frame.at(FR_X), x.address, n * g.d, x.wide, x.there)
    c.load(bars, bar.address, n * classes, bar.wide, bar.there)
    if g.categories() > 0:
        _checked_on[C](c, n, checks, False, g, where)
    c.run[SC_VOTE](g.t, 0, 0, 64, QuadArgs(votes))
    c.run[SC_PULL](n, g.own(), 0, g.t * (64 + 48 * classes * g.d + g.own()), QuadArgs(votes, bars, made))
    c.give(made, n * g.d, to.address, to.wide, to.there)
    c.finish()


def tree_told_on[C: WordColumn](g: TreeShape, state: Given, to: List[Given], counts: List[Given]) raises:
    """Every node of every member, seven numbers each (streaming/tree_cells.mojo `node_told`), and three numbers a member."""
    var frame = Frame(g)
    var total = g.t * g.nodes
    var at = frame.more(7 * total)
    var own = frame.more(3 * g.t)
    var c = C(frame.total, 1)
    c.put(0, frame.words.copy())
    c.load(frame.at(FR_STATE), state.address, g.words(), state.wide, state.there)
    c.run[SC_NODE](total, 0, 0, 64, QuadArgs(at))
    c.run[SC_NODE, 1](g.t, 0, 0, 16, QuadArgs(own))
    for k in range(7):  # small-loop(the numbers of a node)
        c.give(at + k * total, total, to[k].address, to[k].wide, to[k].there)
    for k in range(3):  # small-loop(the numbers of a member)
        c.give(own + k * g.t, g.t, counts[k].address, counts[k].wide, counts[k].there)
    c.finish()
