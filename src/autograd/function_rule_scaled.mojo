# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A MATRIX SCALED BY ITS OWN COLUMNS OR BY ITS OWN ROWS (audit w1097a, lane w887; a module of its own since lane w1110e; AGENTS.md
"Where a body lives"). Over n rows, with Y the answer and G its gradient:
  standard   Y = (X - f) / s: dX = G / s - mean(G / s) - (X - f) sum(G Y) / (n s^2); cluster.vq.whiten does not centre, so its second
             term is left out
  range      Y = a + c (X - m) / w, w = M - m: G c / w, and at the row of the least value c sum G (X - M) / w^2 more, at the row of the
             greatest c sum G (X - m) / w^2 less
  largest    Y = X / w, w = max |X|: G / w, and at that row sign(X) sum(G X) / w^2 less
Refused in a column without a spread (which the functions divide by 1) and where two rows tie for an extreme.
  rows       Y = x / N, N a row's norm (`scaled_by_rows`)

One body of each for the functions and for the classes' fit_transform: read by the rules of preprocessing's functions
(x_prep/rules_scales.mojo), of cluster.vq.whiten (cluster/rules_bandwidth.mojo) and of the scalers' classes.

CARE: each runs when a rule is bound, once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, RULE_EQ, RULE_GT, RULE_NE


def _least(mut p: RuleProgram, x: Int) raises -> Int:
    """The least value of each column, (1, d)."""
    var turned = p.scale(x, Float32(-1))
    var most = p.largest(turned, [0])
    return p.scale(most, Float32(-1))


def _extreme_guard(mut r: RuleBuild, x: Int, turned: Bool, sizes: Bool) raises:
    """Refused where two rows tie for a column's greatest or least value (`sizes`: its greatest size), or the column has no
    spread (no size)."""
    ref q = r.guard
    var rows = q.transpose(x) if turned else x
    if sizes:
        rows = q.abs(rows)
    var most = q.largest(rows, [0])
    var at = q.compare(RULE_EQ, rows, most)
    var ties = q.sum(at, [0])
    var one = q.number(ties, Float32(1))
    var flag = q.compare(RULE_GT, ties, one)
    var none = q.number(most, Float32(0))
    var level = none
    if not sizes:
        level = _least(q, rows)
        var at_least = q.compare(RULE_EQ, rows, level)
        var low_ties = q.sum(at_least, [0])
        var several = q.compare(RULE_GT, low_ties, one)
        flag = q.add(flag, several)
    var flat = q.compare(RULE_EQ, most, level)
    flag = q.add(flag, flat)
    r.refuse_if(flag, String("two rows tie for an extreme of a column, where it has no derivative, or a column has no spread"))


def scaled_by_columns(call: RuleCall, mut r: RuleBuild, x: Int, what: String, turned: Bool) raises -> Bool:
    """A matrix scaled by its own columns (`turned`: its rows), module note: `what` is "standard" (with_mean, with_std),
    "range" (feature_range) or "largest"."""
    if call.in_shapes[x].ndim != 2 or call.in_ids[x]:
        return False
    var n = call.in_shapes[x].d[1 if turned else 0]
    var centred = call.name != "cluster.vq.whiten" and call.truth("with_mean", True)
    var divided = call.truth("with_std", True)
    if what == "standard" and not divided:
        var g = r.gradient()
        if centred:
            var along: List[Int] = [1 if turned else 0]
            var total = r.backward.sum(g, along)
            var middle = r.backward.scale(total, Float32(1) / Float32(n))
            g = r.backward.sub(g, middle)
        r.give(x, g)
        return True
    var held = r.keep_input(x)
    var y = r.keep_answer() if what == "standard" else -1
    var g = r.gradient()
    ref p = r.backward
    if turned:
        held = p.transpose(held)
        g = p.transpose(g)
        if y >= 0:
            y = p.transpose(y)
    var back: Int
    if what == "standard":
        var total = p.sum(held, [0])
        var middle = p.scale(total, Float32(1) / Float32(n))
        var off = p.sub(held, middle)
        var squares = p.mul(off, off)
        var sums = p.sum(squares, [0])  # n s^2
        var variance = p.scale(sums, Float32(1) / Float32(n))
        var s = p.sqrt(variance)
        back = p.div(g, s)
        if centred:
            var flow = p.sum(back, [0])
            var level = p.scale(flow, Float32(1) / Float32(n))
            back = p.sub(back, level)
        var weighted = p.mul(g, y)
        var along = p.sum(weighted, [0])
        var share = p.div(along, sums)
        var part = p.mul(off, share)
        back = p.sub(back, part)
        ref q = r.guard
        var rows = q.transpose(x) if turned else x
        var most = q.largest(rows, [0])
        var level = _least(q, rows)
        var flat = q.compare(RULE_EQ, most, level)
        var itself = q.sub(most, most)
        var none = q.number(itself, Float32(0))
        var odd = q.compare(RULE_NE, itself, none)
        var flag = q.add(flat, odd)
        r.refuse_if(flag, String("a column has no spread, so it is not divided by its deviation, or holds a value that is not finite"))
    elif what == "range":
        var low = 0.0
        var high = 1.0
        var bounds = call.at("feature_range")
        if bounds >= 0:
            if len(call.values[bounds].numbers) != 2:
                return False
            low = call.values[bounds].numbers[0]
            high = call.values[bounds].numbers[1]
        var most = p.largest(held, [0])
        var least = _least(p, held)
        var width = p.sub(most, least)
        var each = p.scale(g, Float32(high - low))
        var over = p.div(each, width)
        var from_most = p.sub(held, most)
        var from_least = p.sub(held, least)
        var up = p.mul(over, from_most)
        var down = p.mul(over, from_least)
        var up_sum = p.sum(up, [0])
        var down_sum = p.sum(down, [0])
        var up_share = p.div(up_sum, width)
        var down_share = p.div(down_sum, width)
        var at_least = p.compare(RULE_EQ, held, least)
        var at_most = p.compare(RULE_EQ, held, most)
        var gained = p.mul(at_least, up_share)
        var lost = p.mul(at_most, down_share)
        back = p.add(over, gained)
        back = p.sub(back, lost)
        _extreme_guard(r, x, turned, False)
    else:
        var sizes = p.abs(held)
        var most = p.largest(sizes, [0])
        back = p.div(g, most)
        var weighted = p.mul(back, held)
        var total = p.sum(weighted, [0])
        var share = p.div(total, most)
        var at = p.compare(RULE_EQ, sizes, most)
        var side = p.sign(held)
        var where_at = p.mul(at, side)
        var part = p.mul(where_at, share)
        back = p.sub(back, part)
        _extreme_guard(r, x, turned, True)
    if turned:
        back = r.backward.transpose(back)
    r.give(x, back)
    return True


def scaled_by_rows(call: RuleCall, mut r: RuleBuild, x: Int) raises -> Bool:
    """Y = x / N: dX = (G - N'(x) sum(G Y)) / N, N' = Y for the Euclidean norm, sign(x) for the sum of the absolute values,
    and sign(x) at the largest one for the maximum. The class leaves a row of zeros as it is, and every row beside it has
    the norm 1: the map jumps there, so that row is refused. |x| at 0 takes the slope 0, as the session's own abs."""
    var kind = call.text("norm", String("l2"))
    if kind != "l2" and kind != "l1" and kind != "max":
        return False
    var given = r.keep_input(x)
    var y = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    var size: Int
    var slope: Int
    if kind == "l2":
        var square = p.mul(given, given)
        var total = p.sum(square, [1])
        size = p.sqrt(total)
        slope = y
    else:
        var sizes = p.abs(given)
        slope = p.sign(given)
        if kind == "l1":
            size = p.sum(sizes, [1])
        else:
            size = p.largest(sizes, [1])
            var at = p.compare(RULE_EQ, sizes, size)
            slope = p.mul(slope, at)
    var weighted = p.mul(g, y)
    var along = p.sum(weighted, [1])
    var part = p.mul(slope, along)
    var apart = p.sub(g, part)
    var back = p.div(apart, size)
    r.give(x, back)
    ref q = r.guard
    if kind == "max":
        # (two columns that tie for the largest value, as those of a row of zeros do: the norm has a corner)
        var a = q.abs(x)
        var most = q.largest(a, [1])
        var at = q.compare(RULE_EQ, a, most)
        var ties = q.sum(at, [1])
        var single = q.number(ties, Float32(1))
        var several = q.compare(RULE_GT, ties, single)
        var none = q.number(most, Float32(0))
        var empty = q.compare(RULE_EQ, most, none)
        var flag = q.add(several, empty)
        r.refuse_if(flag, String("two columns of a row tie for its largest value, where the maximum has no derivative, ")
                    + "or the row is all zeros")
        return True
    var parts = q.mul(x, x) if kind == "l2" else q.abs(x)
    var total = q.sum(parts, [1])
    var none = q.number(total, Float32(0))
    var empty = q.compare(RULE_EQ, total, none)
    r.refuse_if(empty, String("a row of zeros has no direction: the map jumps there"))
    return True
