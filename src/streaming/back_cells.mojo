# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A REGRESSION TREE ANSWERED OF A STREAM, BACKWARDS: the gradients in the rows, the targets and the weights of a number whose gradients in the
answers of `test_then_learn_values` are given. One function a launch, over the tape the learning left (streaming/tree_cells.mojo TP_*).

WHAT IS HELD, being a decision: which leaf a row reached, when a leaf was split and by what, which slot of an observer a value fell into, whether a
leaf answered by its mean or its line, and the model before the first row. WHAT IS LEFT is smooth:

  a leaf's mean      after a row of weight w and target y, with n the weight before it:  n' = n + w,  mean' = mean + w (y - mean) / n'
  a leaf's line      c = 2 rate w (line.(1, x) - y),  line' = line - c (1, x)
  a child's birth    its mean and its weight are those of the rows its parent's observer had folded on its side; its line is its parent's
  an answer          the mean, or line.(1, x)

So with M, N and L the gradients in a node's mean, weight and line, from the last row to the first:

  a split behind the row   L += the children's L; a child born without a row had its parent's mean: M += the child's M
  the row began an heir    (born with weight W and mean b, whose M and N are whole now)  in y: M w / W;  in w: M (y - b) / W + N
  the row was learned      with S = -L.(1, x), t = 2 rate w:  in y: -t S;  in w: 2 rate (says - y) S;  in x: -c L[1:] + t S line[1:];  L += t S (1, x)
                           in y: M w / n';  in w: M n (y - mean) / n'^2 + N;  N -= M w (y - mean) / n'^2;  M *= n / n'
  the row was answered     with g its gradient:  by the line  L += g (1, x), in x: g line[1:];  by the mean  M += g

SERIAL from the last row to the first, one unit, as the learning is from the first to the last. No allocation, no state outside the words."""
from core.d64_words import D64, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, dgt, dmul, dneg, dsub
from optimize.word_column import WordP
from streaming.split_cells import number_side
from streaming.tree_cells import Grove, TP_BY_LINE, TP_COUNT, TP_HEAD, TP_HEIR, TP_MEAN, TP_NODE, TP_SPLIT, tape_at, was_split
from streaming.words import (
    FR_GIVEN, FR_N, FR_X, FR_Y, LF_WEIGHT, ND_COUNT, ND_FEATURE, ND_FIRST, ND_FORM, ND_LEAF, ND_VALUE, RD_CURSOR, TH_RADIUS, TH_RATE, place, put_place,
    whole,
)

# ---- a node of the sweep, behind the rows' tapes: what it was born with, its gradients, then that in its line
comptime BN_WEIGHT = 0
comptime BN_MEAN = 1
comptime BN_IN_MEAN = 2
comptime BN_IN_WEIGHT = 3
comptime BN_HEAD = 4


def back_words(n: Int, nodes: Int, d: Int) -> Int:
    """The words of the tape of n rows and of the sweep's nodes."""
    return n * (TP_HEAD + d + 1) + nodes * (BN_HEAD + d + 1)


@always_inline
def _node_back(w: WordP, g: Grove, node: Int) -> Int:
    return tape_at(w, place(w, FR_N)) + node * (BN_HEAD + g.d + 1)


@always_inline
def born_told(w: WordP):
    """SC_BORN. Behind a round: the last row's tape says which node was split, and its children's places what they were born with."""
    var g = Grove(w)
    var node = was_split(w, g)
    if node < 0:
        return
    put_place(w, tape_at(w, place(w, g.round_of(0) + RD_CURSOR) - 1) + TP_SPLIT, 1 + node)
    var node_at = g.node_at(0, node)
    var first = whole(w, node_at + ND_FIRST)
    for side in range(whole(w, node_at + ND_COUNT)):  # the children
        var leaf = g.leaf_at(0, whole(w, g.node_at(0, first + side) + ND_LEAF))
        w[unsafe_offset=_node_back(w, g, first + side) + BN_WEIGHT] = w[unsafe_offset=leaf + LF_WEIGHT]
        w[unsafe_offset=_node_back(w, g, first + side) + BN_MEAN] = w[unsafe_offset=leaf + g.stats_at + 1]


@always_inline
def heir_found(row: Int, w: WordP):
    """SC_HEIR. Row `row`, where it was learned by the node the round just split: the child whose statistics began with it. (The words of the leaf
    that node had stay until the next split takes its place.)"""
    var g = Grove(w)
    var node = was_split(w, g)
    if node < 0 or row >= place(w, g.round_of(0) + RD_CURSOR) or place(w, tape_at(w, row) + TP_NODE) != 1 + node:
        return
    if place(w, FR_GIVEN) != 0 and not dgt(w[unsafe_offset=place(w, FR_GIVEN) + row], D64_ZERO):
        return  # (a row of weight 0 was not folded)
    var node_at = g.node_at(0, node)
    var f = whole(w, node_at + ND_FEATURE)
    var o = w.unsafe_offset(g.leaf_at(0, whole(w, node_at + ND_LEAF)) + g.seen_at + f * g.obs)
    var side = number_side(o, whole(w, node_at + ND_FORM), w[unsafe_offset=node_at + ND_VALUE], w[unsafe_offset=g.state + TH_RADIUS],
                           w[unsafe_offset=place(w, FR_X) + row * g.d + f])
    put_place(w, tape_at(w, row) + TP_HEIR, 1 + whole(w, node_at + ND_FIRST) + side)


@always_inline
def learned_back(bars: Int, in_x: Int, in_y: Int, in_w: Int, first: Int, count: Int, lines: Bool, w: WordP):
    """SC_LEARN_BACK. Rows first + count - 1 down to first (module note); `bars` the gradients in the answers, `in_x`, `in_y`, `in_w` the answers,
    `lines` whether the leaves have lines. The gradients in the nodes stay in their words for the launch of the rows before."""
    var g = Grove(w)
    var step = dmul(D64_TWO, w[unsafe_offset=g.state + TH_RATE])
    for back in range(count):  # the rows, from the last to the first: each reads what the ones behind it left
        var row = first + count - 1 - back
        var tape = tape_at(w, row)
        var own = _node_back(w, g, place(w, tape + TP_NODE) - 1)
        var x = w.unsafe_offset(place(w, FR_X) + row * g.d)
        var y = w[unsafe_offset=place(w, FR_Y) + row]
        var weight = w[unsafe_offset=place(w, FR_GIVEN) + row] if place(w, FR_GIVEN) != 0 else D64_ONE
        var bar = w[unsafe_offset=bars + row]
        var line = w.unsafe_offset(tape + TP_HEAD)
        var in_line = w.unsafe_offset(own + BN_HEAD)
        var to_x = w.unsafe_offset(in_x + row * g.d)
        var to_y = D64_ZERO
        var to_w = D64_ZERO
        for f in range(g.d):  # the features
            to_x[unsafe_offset=f] = D64_ZERO
        var parted = place(w, tape + TP_SPLIT) - 1
        if parted >= 0:
            var child = whole(w, g.node_at(0, parted) + ND_FIRST)
            for side in range(whole(w, g.node_at(0, parted) + ND_COUNT)):  # the children
                var its = _node_back(w, g, child + side)
                if lines:
                    for k in range(g.d + 1):  # the line's numbers
                        in_line[unsafe_offset=k] = dadd(in_line[unsafe_offset=k], w[unsafe_offset=its + BN_HEAD + k])
                if not dgt(w[unsafe_offset=its + BN_WEIGHT], D64_ZERO):
                    w[unsafe_offset=own + BN_IN_MEAN] = dadd(w[unsafe_offset=own + BN_IN_MEAN], w[unsafe_offset=its + BN_IN_MEAN])
        var heir = place(w, tape + TP_HEIR) - 1
        if heir >= 0:
            var its = _node_back(w, g, heir)
            var share = ddiv(w[unsafe_offset=its + BN_IN_MEAN], w[unsafe_offset=its + BN_WEIGHT])
            to_y = dmul(share, weight)
            to_w = dadd(dmul(share, dsub(y, w[unsafe_offset=its + BN_MEAN])), w[unsafe_offset=its + BN_IN_WEIGHT])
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
                    to_x[unsafe_offset=f] = dsub(dmul(in_says, line[unsafe_offset=1 + f]), dmul(move, in_line[unsafe_offset=1 + f]))
                    in_line[unsafe_offset=1 + f] = dadd(in_line[unsafe_offset=1 + f], dmul(in_says, x[unsafe_offset=f]))
                in_line[unsafe_offset=0] = dadd(in_line[unsafe_offset=0], in_says)
            var n = w[unsafe_offset=tape + TP_COUNT]
            var after = dadd(n, weight)
            var off = dsub(y, w[unsafe_offset=tape + TP_MEAN]) if dgt(n, D64_ZERO) else D64_ZERO  # (a leaf without a row begins with this one)
            var in_mean = ddiv(w[unsafe_offset=own + BN_IN_MEAN], after)
            var in_weight = w[unsafe_offset=own + BN_IN_WEIGHT]
            var turn = ddiv(dmul(in_mean, off), after)
            to_y = dadd(to_y, dmul(in_mean, weight))
            to_w = dadd(to_w, dadd(dmul(turn, n), in_weight))
            w[unsafe_offset=own + BN_IN_WEIGHT] = dsub(in_weight, dmul(turn, weight))
            w[unsafe_offset=own + BN_IN_MEAN] = dmul(in_mean, n)
        if place(w, tape + TP_BY_LINE) != 0:
            in_line[unsafe_offset=0] = dadd(in_line[unsafe_offset=0], bar)
            for f in range(g.d):  # the features
                in_line[unsafe_offset=1 + f] = dadd(in_line[unsafe_offset=1 + f], dmul(bar, x[unsafe_offset=f]))
                to_x[unsafe_offset=f] = dadd(to_x[unsafe_offset=f], dmul(bar, line[unsafe_offset=1 + f]))
        else:
            w[unsafe_offset=own + BN_IN_MEAN] = dadd(w[unsafe_offset=own + BN_IN_MEAN], bar)
        w[unsafe_offset=in_y + row] = to_y
        w[unsafe_offset=in_w + row] = to_w
