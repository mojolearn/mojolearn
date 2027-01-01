# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A REGRESSOR ANSWERED OF A STREAM, BACKWARDS: the gradients in the rows, the targets and the weights of a number whose gradients in the
answers of `test_then_learn_values` are given, through a Hoeffding tree, one that follows a stream that changes, or a forest of them. One function a
launch, over the tapes the learning left (streaming/tree_cells.mojo TP_*), one a row, route and member.

WHAT IS HELD, being a decision: which leaf a row reached down each route, how often a member drew it, when a leaf was split and by what, which slot of
an observer a value fell into, whether a leaf answered by its mean or its line, what a detector found and which tree began, took another's place or
went for it, which member's answer is the median, and the model before the first row. WHAT IS LEFT is smooth:

  a leaf's mean      after a row of weight w and target y, with n the weight before it:  n' = n + w,  mean' = mean + w (y - mean) / n'
  a leaf's line      c = 2 rate w (line.(1, x) - y),  line' = line - c (1, x)
  a child's birth    its mean and its weight are those of the rows its parent's observer had folded on its side; its line is its parent's
  a member's answer  the mean, or line.(1, x)
  a forest's         a sum of its members' by their shares; where errors weigh them, a_m (S - s_m) / ((T - 1) S), s_m the mean of the squares of
                     the member's errors before the row and S their sum: q' = q + (y - a_m)^2, s_m = q / (how many there are)

So with M, N and L the gradients in a leaf's mean, weight and line, and Q that in a member's sum q, from the last row to the first:

  a split behind the row   L += the children's L; a child born without a row had its parent's mean: M += the child's M
  the row was answered     with g the gradient in a_m and e that in s_m, and off = y - a_m:  in y: 2 off Q;  g -= 2 off Q;  Q += e / (how many)
  the row began an heir    (born with weight W and mean b, whose M and N are whole now)  in y: M w / W;  in w: M (y - b) / W + N
  the row was learned      with S = -L.(1, x), t = 2 rate w:  in y: -t S;  in w: 2 rate (says - y) S;  in x: -c L[1:] + t S line[1:];  L += t S (1, x)
                           in y: M w / n';  in w: M n (y - mean) / n'^2 + N;  N -= M w (y - mean) / n'^2;  M *= n / n'
  and its leaf had said    by the line  L += g (1, x), in x: g line[1:];  by the mean  M += g

A weight w is the row's own times its draw k, so the gradient in the row's own is k times that in w. WHICH LEAF: a leaf's place in the record is taken
again once the leaf is gone, so the sweep keeps its gradients by the place with the number of the leaf they are of (LF_USED), and begins anew where a
tape names another one: nothing of a tree that began empty reaches the one that stood there before.

SERIAL from the last row to the first, one unit a member, as the learning is from the first to the last: a leaf's gradients pass from row to row, a
split's from the children to their leaf, and a forest member's errors from every row to the ones before. THE MEMBERS are gone through as many at a time
as the device has room for (streaming/learn.mojo): a member reads no other's tapes. No allocation, no state outside the words."""
from core.d64_words import D64_TWO, D64_ZERO, dadd, ddiv, dfrom_int, dgt, dmul, dneg, dsub
from optimize.word_column import WordP
from streaming.split_cells import number_side
from streaming.tree_cells import (
    BT_IN_MEAN, BT_IN_WEIGHT, BT_LEAF, BT_MEAN, BT_WEIGHT, BT_WHICH, BT_WORDS, Grove, PD_FEATURE, PD_FORM, PD_HEAD, PD_LAST, PD_TAPE, PD_VALUE,
    PD_WHICH, TP_BY_LINE, TP_COUNT, TP_HEAD, TP_HEIR, TP_LEAF, TP_MEAN, TP_SEEN, TP_SPLIT, TP_WEIGHT, TP_WHICH, _numbers_shared, changes_made,
    parted_at, split_sought, tape_at, tape_words,
)
from streaming.words import (
    FR_GIVEN, FR_N, FR_T, FR_TAPE, FR_TOLD, FR_X, FR_Y, LF_USED, LF_WEIGHT, ND_COUNT, ND_FEATURE, ND_FIRST, ND_FORM, ND_LEAF, ND_STATUS, ND_VALUE,
    NS_BRANCH, RD_AGAIN, RD_CURSOR, RD_CUT, RD_EVENT, TH_MEDIAN, TH_RADIUS, TH_RATE, TH_WEIGHTED, TK_FOREST_REGRESSOR, place, put_place, whole,
)

# ---- a place for a leaf in a member's sweep, behind every tape: whose gradients they are (0: nobody's), then that in its line
comptime BN_WHICH = 0
comptime BN_IN_MEAN = 1
comptime BN_IN_WEIGHT = 2
comptime BN_HEAD = 3


def _sweep_words(leaves: Int, d: Int) -> Int:
    """Of one member: the gradient in the sum of its squared errors, then its leaves' places."""
    return 1 + leaves * (BN_HEAD + d + 1)


def back_words(n: Int, members: Int, routes: Int, leaves: Int, d: Int, births: Int) -> Int:
    """The words of the tapes of n rows and of the members' sweeps."""
    return members * (routes * n * tape_words(d, births) + _sweep_words(leaves, d))


@always_inline
def _sweep_at(w: WordP, g: Grove, m: Int) -> Int:
    return tape_at(w, place(w, FR_T), 0, 0) + m * _sweep_words(g.leaves, g.d)


@always_inline
def _leaf_back(w: WordP, g: Grove, m: Int, l: Int) -> Int:
    return _sweep_at(w, g, m) + 1 + l * (BN_HEAD + g.d + 1)


@always_inline
def _leaf_of(w: WordP, g: Grove, m: Int, tape: Int) -> Int:
    """The place of the gradients in the leaf a tape names: 0 where those of another one stood."""
    var own = _leaf_back(w, g, m, place(w, tape + TP_LEAF) - 1)
    var which = place(w, tape + TP_WHICH)
    if place(w, own + BN_WHICH) != which:
        for k in range(BN_HEAD + g.d + 1):  # the leaf's numbers
            w[unsafe_offset=own + k] = D64_ZERO
        put_place(w, own + BN_WHICH, which)
    return own


@always_inline
def _birth_at(tape: Int, d: Int, side: Int) -> Int:
    return tape + TP_HEAD + d + 1 + side * BT_WORDS


@always_inline
def decided_taped(m: Int, w: WordP):
    """SC_DECIDE with KIND 1: `decided` (streaming/tree_cells.mojo), and of each split what the tapes keep, written before the next one may take the
    leaf's words again."""
    var g = Grove(w)
    var at = g.round_of(m)
    for p in range(g.routes):  # the routes
        put_place(w, parted_at(w, g, m, p) + PD_LAST, 0)
    if place(w, at + RD_AGAIN) != 0:
        return
    var last = place(w, at + RD_CURSOR) + place(w, at + RD_CUT) - 1
    for p in range(g.routes):  # the routes
        var node = place(w, at + RD_EVENT + p) - 1
        if node < 0:
            continue
        split_sought(w, g, m, p, node)
        if whole(w, g.node_at(g.base + m, node) + ND_STATUS) == NS_BRANCH:
            _born_told(w, g, m, p, node, last)
    changes_made(w, g, m, at)


@always_inline
def _born_told(w: WordP, g: Grove, m: Int, route: Int, node: Int, last: Int):
    """The leaf of `node`, down `route` of member m of the run, was split behind row `last`: the row's tape is given the children and what they were born
    with, and the round (PD_*) what tells a row's side of the split."""
    var member = g.base + m
    var tape = tape_at(w, m, route, last)
    var node_at = g.node_at(member, node)
    var parted = parted_at(w, g, m, route)
    put_place(w, parted + PD_LAST, 1 + last)
    put_place(w, parted + PD_WHICH, place(w, tape + TP_WHICH))
    put_place(w, parted + PD_TAPE, tape)
    put_place(w, parted + PD_FEATURE, whole(w, node_at + ND_FEATURE))
    put_place(w, parted + PD_FORM, whole(w, node_at + ND_FORM))
    w[unsafe_offset=parted + PD_VALUE] = w[unsafe_offset=node_at + ND_VALUE]
    var seen = g.leaf_at(member, place(w, tape + TP_LEAF) - 1) + g.seen_at + whole(w, node_at + ND_FEATURE) * g.obs
    for k in range(g.obs):  # the feature's observer
        w[unsafe_offset=parted + PD_HEAD + k] = w[unsafe_offset=seen + k]
    var first = whole(w, node_at + ND_FIRST)
    var count = whole(w, node_at + ND_COUNT)
    put_place(w, tape + TP_SPLIT, count)
    for side in range(count):  # the children
        var l = whole(w, g.node_at(member, first + side) + ND_LEAF)
        var leaf = g.leaf_at(member, l)
        var birth = _birth_at(tape, g.d, side)
        put_place(w, birth + BT_LEAF, l)
        put_place(w, birth + BT_WHICH, whole(w, leaf + LF_USED))
        w[unsafe_offset=birth + BT_WEIGHT] = w[unsafe_offset=leaf + LF_WEIGHT]
        w[unsafe_offset=birth + BT_MEAN] = w[unsafe_offset=leaf + g.stats_at + 1]
        w[unsafe_offset=birth + BT_IN_MEAN] = D64_ZERO
        w[unsafe_offset=birth + BT_IN_WEIGHT] = D64_ZERO


@always_inline
def heir_found(u: Int, w: WordP):
    """SC_HEIR. Row u % n of member u // n of the run, where it was learned by a leaf the round has just split, whichever route it took there: the child
    whose statistics began with it. Every split of the round in one launch: each has words of its own (PD_*)."""
    var g = Grove(w)
    var n = place(w, FR_N)
    var m = u // n
    var row = u - m * n
    for p in range(g.routes):  # the routes: an alternate's leaf keeps its place when its tree takes the first one's
        var tape = tape_at(w, m, p, row)
        if place(w, tape + TP_LEAF) == 0 or not dgt(w[unsafe_offset=tape + TP_WEIGHT], D64_ZERO):
            continue  # (a row of weight 0 was not folded)
        for route in range(g.routes):  # the round's splits, of which one at most is of the row's leaf
            var parted = parted_at(w, g, m, route)
            if row >= place(w, parted + PD_LAST) or place(w, tape + TP_WHICH) != place(w, parted + PD_WHICH):
                continue
            var side = number_side(w.unsafe_offset(parted + PD_HEAD), place(w, parted + PD_FORM), w[unsafe_offset=parted + PD_VALUE],
                                   w[unsafe_offset=g.state + TH_RADIUS], w[unsafe_offset=place(w, FR_X) + row * g.d + place(w, parted + PD_FEATURE)])
            put_place(w, tape + TP_HEIR, 1 + _birth_at(place(w, parted + PD_TAPE), g.d, side) - place(w, FR_TAPE))


@always_inline
def shares_back(row: Int, bars: Int, parts: Int, errs: Int, members: Int, w: WordP, own: WordP):
    """SC_LEARN_BACK with KIND 2. Of a forest's answer of row `row`, whose gradient stands at `bars`: the gradients in its `members` members' answers, to
    `parts`, and in the means of their squared errors before the row, to `errs`, a run of rows a member. `own`: three words a member."""
    var g = Grove(w)
    var n = place(w, FR_N)
    var bar = w[unsafe_offset=bars + row]
    var answers = D64_ZERO
    var errors = D64_ZERO
    for m in range(members):  # the members
        var said_at = place(w, FR_TOLD) + 2 * (m * n + row)
        own[unsafe_offset=m] = w[unsafe_offset=said_at]
        own[unsafe_offset=members + m] = w[unsafe_offset=said_at + 1]
        answers = dadd(answers, own[unsafe_offset=m])
        errors = dadd(errors, own[unsafe_offset=members + m])
    _numbers_shared(w, g, members, own)
    var told = D64_ZERO
    for m in range(members):  # the members
        told = dadd(told, dmul(own[unsafe_offset=2 * members + m], own[unsafe_offset=m]))
        w[unsafe_offset=parts + m * n + row] = dmul(bar, own[unsafe_offset=2 * members + m])
    # (as `_numbers_shared` asks: else a share does not move with the errors)
    var weighted = whole(w, g.state + TH_MEDIAN) == 0 and whole(w, g.state + TH_WEIGHTED) != 0 and members > 1 and dgt(errors, D64_ZERO)
    for m in range(members):  # the members
        var slope = D64_ZERO
        if weighted:
            # d/ds_m of (S A - sum a s) / ((T - 1) S), A the answers' sum
            slope = ddiv(dsub(ddiv(dsub(answers, own[unsafe_offset=m]), dfrom_int(members - 1)), told), errors)
        w[unsafe_offset=errs + m * n + row] = dmul(bar, slope)


@always_inline
def members_joined(row: Int, in_x: Int, in_y: Int, in_w: Int, members: Int, w: WordP):
    """SC_LEARN_BACK with KIND 3. The members' gradients in row `row`, its target and its weight, summed into the first member's."""
    var n = place(w, FR_N)
    var d = Grove(w).d
    for m in range(1, members):  # the members
        for f in range(d):  # the features
            var at = in_x + row * d + f
            w[unsafe_offset=at] = dadd(w[unsafe_offset=at], w[unsafe_offset=at + m * n * d])
        w[unsafe_offset=in_y + row] = dadd(w[unsafe_offset=in_y + row], w[unsafe_offset=in_y + m * n + row])
        w[unsafe_offset=in_w + row] = dadd(w[unsafe_offset=in_w + row], w[unsafe_offset=in_w + m * n + row])


@always_inline
def _children_back(w: WordP, g: Grove, m: Int, tape: Int, lines: Bool):
    """A split behind the row of `tape`: the children's gradients go to their leaf and to the births, which the rows they began with read."""
    var own = _leaf_of(w, g, m, tape)
    for side in range(place(w, tape + TP_SPLIT)):  # the children
        var birth = _birth_at(tape, g.d, side)
        var its = _leaf_back(w, g, m, place(w, birth + BT_LEAF))
        if place(w, its + BN_WHICH) != place(w, birth + BT_WHICH):
            continue  # (no row behind this one came to the child)
        if lines:
            for k in range(g.d + 1):  # the line's numbers
                w[unsafe_offset=own + BN_HEAD + k] = dadd(w[unsafe_offset=own + BN_HEAD + k], w[unsafe_offset=its + BN_HEAD + k])
        if dgt(w[unsafe_offset=birth + BT_WEIGHT], D64_ZERO):
            w[unsafe_offset=birth + BT_IN_MEAN] = w[unsafe_offset=its + BN_IN_MEAN]
            w[unsafe_offset=birth + BT_IN_WEIGHT] = w[unsafe_offset=its + BN_IN_WEIGHT]
        else:
            w[unsafe_offset=own + BN_IN_MEAN] = dadd(w[unsafe_offset=own + BN_IN_MEAN], w[unsafe_offset=its + BN_IN_MEAN])


@always_inline
def learned_back(m: Int, bars: Int, errs: Int, in_x: Int, in_y: Int, in_w: Int, first: Int, count: Int, lines: Bool, w: WordP):
    """SC_LEARN_BACK. Member m of the run, its rows first + count - 1 down to first (module note). `bars` the gradients in the members' answers, `errs`,
    of a forest, those in their mean squared errors, `in_x`, `in_y`, `in_w` what is made, each a run of rows a member, of all the members; `lines`
    whether the leaves have lines. The gradients in the leaves stay in their words for the launch of the rows before."""
    var g = Grove(w)
    var n = place(w, FR_N)
    var step = dmul(D64_TWO, w[unsafe_offset=g.state + TH_RATE])
    var in_squares = _sweep_at(w, g, m)
    for back in range(count):  # the rows, from the last to the first: each reads what the ones behind it left
        var row = first + count - 1 - back
        var at = (g.base + m) * n + row
        var x = w.unsafe_offset(place(w, FR_X) + row * g.d)
        var y = w[unsafe_offset=place(w, FR_Y) + row]
        var bar = w[unsafe_offset=bars + at]
        var to_x = w.unsafe_offset(in_x + at * g.d)
        var to_y = D64_ZERO
        var to_w = D64_ZERO
        for f in range(g.d):  # the features
            to_x[unsafe_offset=f] = D64_ZERO
        for back_p in range(g.routes):  # the routes, the last split first
            var tape = tape_at(w, m, g.routes - 1 - back_p, row)
            if place(w, tape + TP_LEAF) != 0 and place(w, tape + TP_SPLIT) != 0:
                _children_back(w, g, m, tape, lines)
        if g.kind == TK_FOREST_REGRESSOR:
            var held = w[unsafe_offset=in_squares]
            var off = dsub(y, w[unsafe_offset=place(w, FR_TOLD) + 2 * at])
            var turn = dmul(dmul(D64_TWO, off), held)
            to_y = turn
            bar = dsub(bar, turn)
            var seen = w[unsafe_offset=tape_at(w, m, 0, row) + TP_SEEN]
            # (behind a tree that was replaced the sum began at 0)
            w[unsafe_offset=in_squares] = dadd(held, ddiv(w[unsafe_offset=errs + at], seen)) if dgt(seen, D64_ZERO) else D64_ZERO
        var weight = w[unsafe_offset=tape_at(w, m, 0, row) + TP_WEIGHT]
        for p in range(g.routes):  # the routes
            var tape = tape_at(w, m, p, row)
            if place(w, tape + TP_LEAF) == 0:
                continue
            var own = _leaf_of(w, g, m, tape)
            var line = w.unsafe_offset(tape + TP_HEAD)
            var in_line = w.unsafe_offset(own + BN_HEAD)
            var heir = place(w, tape + TP_HEIR) - 1
            if heir >= 0:
                var birth = place(w, FR_TAPE) + heir
                var share = ddiv(w[unsafe_offset=birth + BT_IN_MEAN], w[unsafe_offset=birth + BT_WEIGHT])
                to_y = dadd(to_y, dmul(share, weight))
                to_w = dadd(to_w, dadd(dmul(share, dsub(y, w[unsafe_offset=birth + BT_MEAN])), w[unsafe_offset=birth + BT_IN_WEIGHT]))
            if dgt(weight, D64_ZERO):
                if lines:
                    var says = line[unsafe_offset=0]
                    var sum = in_line[unsafe_offset=0]
                    for f in range(g.d):  # the features
                        says = dadd(says, dmul(line[unsafe_offset=1 + f], x[unsafe_offset=f]))
                        sum = dadd(sum, dmul(in_line[unsafe_offset=1 + f], x[unsafe_offset=f]))
                    var in_step = dneg(sum)
                    var pull = dmul(step, weight)
                    var move = dmul(pull, dsub(says, y))
                    var in_says = dmul(pull, in_step)
                    to_y = dsub(to_y, in_says)
                    to_w = dadd(to_w, dmul(dmul(step, dsub(says, y)), in_step))
                    for f in range(g.d):  # the features
                        var part = dsub(dmul(in_says, line[unsafe_offset=1 + f]), dmul(move, in_line[unsafe_offset=1 + f]))
                        to_x[unsafe_offset=f] = dadd(to_x[unsafe_offset=f], part)
                        in_line[unsafe_offset=1 + f] = dadd(in_line[unsafe_offset=1 + f], dmul(in_says, x[unsafe_offset=f]))
                    in_line[unsafe_offset=0] = dadd(in_line[unsafe_offset=0], in_says)
                var before = w[unsafe_offset=tape + TP_COUNT]
                var after = dadd(before, weight)
                # (a leaf without a row begins with this one)
                var off = dsub(y, w[unsafe_offset=tape + TP_MEAN]) if dgt(before, D64_ZERO) else D64_ZERO
                var in_mean = ddiv(w[unsafe_offset=own + BN_IN_MEAN], after)
                var in_weight = w[unsafe_offset=own + BN_IN_WEIGHT]
                var turn = ddiv(dmul(in_mean, off), after)
                to_y = dadd(to_y, dmul(in_mean, weight))
                to_w = dadd(to_w, dadd(dmul(turn, before), in_weight))
                w[unsafe_offset=own + BN_IN_WEIGHT] = dsub(in_weight, dmul(turn, weight))
                w[unsafe_offset=own + BN_IN_MEAN] = dmul(in_mean, before)
            if p != 0:
                continue  # (an alternate answers nothing)
            if place(w, tape + TP_BY_LINE) != 0:
                in_line[unsafe_offset=0] = dadd(in_line[unsafe_offset=0], bar)
                for f in range(g.d):  # the features
                    in_line[unsafe_offset=1 + f] = dadd(in_line[unsafe_offset=1 + f], dmul(bar, x[unsafe_offset=f]))
                    to_x[unsafe_offset=f] = dadd(to_x[unsafe_offset=f], dmul(bar, line[unsafe_offset=1 + f]))
            else:
                w[unsafe_offset=own + BN_IN_MEAN] = dadd(w[unsafe_offset=own + BN_IN_MEAN], bar)
        if place(w, FR_GIVEN) != 0 and dgt(weight, D64_ZERO):
            to_w = dmul(to_w, ddiv(weight, w[unsafe_offset=place(w, FR_GIVEN) + row]))  # (how often the member drew the row)
        else:
            to_w = dmul(to_w, weight)
        w[unsafe_offset=in_y + at] = to_y
        w[unsafe_offset=in_w + at] = to_w
