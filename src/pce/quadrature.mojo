# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULES OF generate_quadrature AND THE POLYNOMIALS' INDICES: nodes and weights of a joint law of independent variables, and
which products of its variables' polynomials an expansion holds.

THE RULES OF ONE VARIABLE (`rule_of`). Gauss' of n points is exact to degree 2 n - 1: its nodes are the eigenvalues of the
recurrence's symmetric tridiagonal matrix, a node a unit (pce/cells.mojo `_node`). Clenshaw and Curtis' of n + 1 points
cos(pi i / n) lies on the support's two ends and between them, its weights times the density and then divided by their sum: for a
law with bounded support. A law of fewer points than a Gauss rule asks for gives its own points.

THE RULE OF LEJA (`leja_line`; A. Narayan and J. D. Jakeman, 2014) begins at the mean, and each further node is where
sqrt(density) prod |x - x_j| is greatest on the support, the least such x of two as great: the nodes of a rule are those of the one
before it and one more. Its maximum is looked for between every two nodes and beyond the outermost ones, at _LEJA_POINTS places of each
interval and again between the neighbours of the best of them; the places between a node and an end at infinity are powers of two of the
deviation apart. The weights are the means of the nodes' Lagrange polynomials, by Gauss' rule: exact to degree n of n + 1 nodes.

THE GRIDS. The full one has every node of a variable beside every one of the others, the first variable's changing slowest; it is made
where the call runs. The sparse one (Smolyak's, `sparse_grid`) sums the full grids of the levels l with l_d at most the order o_d of
its variable and |l| <= L, the greatest order: with s = L - |l| and m the variables with l_d < o_d, each has the factor
(-1)^s C(m - 1, s), and 1 where m is 0: how often the products of the rules' differences that the grid sums hold it. Of one order for all
these are the (-1)^s C(D - 1, s) of the levels with s < D. Points that meet are counted once: which points meet decides how many there
are, so their list is made on the host, once, in the order of their numbers.

CARE: once a call. No state."""
from std.builtin.sort import sort
from core.cell_call import CellCall
from core.d64_math import choose_exact
from core.d64_words import (
    D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon0, ddiv, deq, dfrom_int, dgt, disnan, dlt, dmul, dneg, dpow, dsqrt, dsub, dv,
    dw,
)
from core.device_sort64 import sortable64
from core.native_descriptor_abi import NativeDescriptorCall
from pce.cells import PC_CLENSHAW, PC_LEJA, PC_NODE, PceCells
from pce.laws import ASK_DENSITY, ASK_LOG_DENSITY, asked_of, same_words
from pce.recurrence import Recurrence, law_recurrence
from pce.words import PCE_DEGREE, PCE_POLYNOMIALS, Joint, pce_refused

comptime RULE_GAUSSIAN = 0
comptime RULE_CLENSHAW_CURTIS = 1
comptime RULE_LEJA = 2
comptime RULE_BY_LAW = 3  # none named: each variable's by its law (`rule_for`)
#: the highest order of Leja's rule, the places of an interval, and how often they are laid (sixteen times as near each time, to where
#: float64's digits of the height tell no more)
comptime LEJA_MOST = 200
comptime _LEJA_POINTS = 33
comptime _LEJA_ROUNDS = 8
#: the most points of a grid, and of a sparse one's grids before they meet
comptime GRID_MOST = 1 << 30
comptime SPARSE_MOST = 1 << 24


struct Rule(Copyable, Movable):
    """The nodes, ascending, and the weights of one variable's rule, on the host, and whether they are Gauss'."""
    var x: List[UInt64]
    var w: List[UInt64]
    var gauss: Bool

    def __init__(out self, var x: List[UInt64], var w: List[UInt64], gauss: Bool):
        self.x = x^
        self.w = w^
        self.gauss = gauss


def _words(numbers: List[Float64]) -> List[UInt64]:
    var words = List[UInt64](capacity=len(numbers))
    for k in range(len(numbers)):  # small-loop(the nodes of one rule)
        words.append(dcanon0(dw(numbers[k])))
    return words^


def gauss_numbers(one: List[UInt64], two: List[UInt64], first: Int, points: Int) -> List[UInt64]:
    """The numbers of PC_NODE for the rule of `points` points of the recurrence that begins at `first` of the two lists."""
    var symmetric = True
    var lo = one[first]
    var hi = one[first]
    for k in range(points):  # small-loop(the matrix of one rule)
        var a = one[first + k]
        var reach = dsqrt(two[first + k]) if k > 0 else D64_ZERO
        if k + 1 < points:
            reach = dadd(reach, dsqrt(two[first + k + 1]))
        var below = dsub(a, reach)
        var above = dadd(a, reach)
        lo = below if dlt(below, lo) else lo
        hi = above if dgt(above, hi) else hi
        symmetric = symmetric and deq(a, one[first])
    # (a little past the bounds of the eigenvalues, so that the outermost lie inside)
    var margin = dmul(dw(1e-12), dadd(dadd(dabs(lo), dabs(hi)), dw(1e-290)))
    var numbers: List[UInt64] = [UInt64(points), UInt64(1 if symmetric else 0), dsub(lo, margin), dadd(hi, margin)]
    for k in range(points):  # small-loop(the matrix of one rule)
        numbers.append(one[first + k])
    for k in range(points):  # small-loop(as above)
        numbers.append(two[first + k])
    return numbers^


def _gauss[DEVICE: Bool](joint: Joint, d: Int, order: Int, compute: NativeDescriptorCall) raises -> Rule:
    var recurrence = law_recurrence(joint, d, order + 2, compute)
    var points = order + 1
    for k in range(1, order + 1):  # small-loop(the degrees)
        if not dgt(recurrence.two[k], D64_ZERO):
            points = k
            break
    var call = CellCall[PceCells, DEVICE]()
    var p = call.says(gauss_numbers(recurrence.one, recurrence.two, 0, points))
    var x = call.room(points)
    var w = call.room(points)
    call.run[PC_NODE](points, 400 * points, p, 0, 0, 0, x, w)
    var nodes = call.home(x)
    var weights = call.home(w)
    call.finish()
    return Rule(_words(nodes), _words(weights), True)


def _support(joint: Joint, d: Int) raises -> Tuple[UInt64, UInt64]:
    """The two ends of variable d's support."""
    var law = joint.law(d)
    var at = law.parts[0].corner_word()
    var lo = joint.laws[d][at]
    var hi = joint.laws[d][at + 1]
    for k in range(1, len(law.parts)):  # small-loop(a mixture's components)
        var corner = law.parts[k].corner_word()
        lo = joint.laws[d][corner] if dlt(joint.laws[d][corner], lo) else lo
        hi = joint.laws[d][corner + 1] if dgt(joint.laws[d][corner + 1], hi) else hi
    return (lo, hi)


def _finite_ends(ends: Tuple[UInt64, UInt64]) -> Bool:
    return dlt(dabs(ends[0]), dw(1e300)) and dlt(dabs(ends[1]), dw(1e300))


def _clenshaw_curtis[DEVICE: Bool](joint: Joint, d: Int, order: Int, instead: Int, compute: NativeDescriptorCall) raises -> Rule:
    """`instead`: the order of the Gauss rule answered where the density has no weights at these nodes; -1: that is refused."""
    var ends = _support(joint, d)
    var lo = ends[0]
    var hi = ends[1]
    if joint.law(d).discrete() or not _finite_ends(ends):
        raise pce_refused("rule='clenshaw_curtis' lies on the two ends of a continuous law's support, and variable " + String(d)
                          + " has none that are finite: use rule='gaussian', or mojolearn.stats.truncate")
    var n = order + 1
    var call = CellCall[PceCells, DEVICE]()
    var p = call.says([UInt64(order), lo, hi])
    var x = call.room(n)
    call.run[PC_CLENSHAW](n, 40, p, 0, 0, 0, x, 0)
    var density = call.room(n)
    asked_of[DEVICE](joint, d, call.place(x), call.place(density), n, ASK_DENSITY, compute)
    var w = call.room(n)
    call.run[PC_CLENSHAW, 1](n, 40 * n, p, 0, density, 0, w, 0)
    var nodes = call.home(x)
    var weights = _words(call.home(w))
    call.finish()
    var total = D64_ZERO
    for k in range(n):  # small-loop(the nodes of one rule)
        total = dadd(total, weights[k])
    if not (dgt(total, D64_ZERO) and dlt(total, dw(1e300))):
        if instead >= 0:
            return _gauss[DEVICE](joint, d, instead, compute)
        raise pce_refused("the density of variable " + String(d) + " is not finite at an end of its support, or 0 at every node: use "
                          + "rule='gaussian'")
    for k in range(n):  # small-loop(as above)
        weights[k] = ddiv(weights[k], total)
    return Rule(_words(nodes), weights^, False)


def _leja_values[DEVICE: Bool](joint: Joint, d: Int, var points: List[UInt64], nodes: List[UInt64],
                               compute: NativeDescriptorCall) raises -> List[Float64]:
    """log(sqrt(density) prod |x - x_j|) at the points."""
    var n = len(points)
    var numbers: List[UInt64] = [UInt64(len(nodes))]
    numbers.extend(nodes.copy())
    var call = CellCall[PceCells, DEVICE]()
    var x = call.says(points^)
    var p = call.says(numbers^)
    var log = call.room(n)
    asked_of[DEVICE](joint, d, call.place(x), call.place(log), n, ASK_LOG_DENSITY, compute)
    var made = call.room(n)
    call.run[PC_LEJA](n, 40 * len(nodes), p, x, log, 0, made, 0)
    var values = call.home(made)
    call.finish()
    return values^


def _with_node(line: List[UInt64], x: UInt64) -> List[UInt64]:
    """The ascending nodes `line` and x."""
    var made = List[UInt64](capacity=len(line) + 1)
    var placed = False
    for k in range(len(line)):  # small-loop(the nodes of one rule)
        if not placed and dlt(x, line[k]):
            made.append(x)
            placed = True
        made.append(line[k])
    if not placed:
        made.append(x)
    return made^


def leja_line[DEVICE: Bool](joint: Joint, d: Int, order: Int, compute: NativeDescriptorCall) raises -> List[UInt64]:
    """The first order + 1 nodes of Leja's rule of variable d, in the order they are found (module note)."""
    if joint.law(d).discrete():
        raise pce_refused("rule='leja' is of continuous laws, and variable " + String(d) + "'s is discrete: use rule='gaussian'")
    if order > LEJA_MOST:
        raise pce_refused("rule='leja' above order " + String(LEJA_MOST) + " is not served: use rule='gaussian'")
    var start = law_recurrence(joint, d, 2, compute)
    var spread = dsqrt(start.two[1])
    var ends = _support(joint, d)
    var bounded_below = dlt(dabs(ends[0]), dw(1e300))
    var bounded_above = dlt(dabs(ends[1]), dw(1e300))
    var line: List[UInt64] = [dcanon0(start.one[0])]
    var ranked = line.copy()  # ascending
    var last = _LEJA_POINTS - 1
    for m in range(1, order + 1):  # driver-loop: over the nodes: each is where the ones before it leave most
        # an interval below every node and one above the last: from `near`, to `far`
        var near = List[UInt64]()
        var far = List[UInt64]()
        for k in range(m + 1):  # small-loop(the intervals)
            near.append(ends[0] if k == 0 else ranked[k - 1])
            far.append(ends[1] if k == m else ranked[k])
        var best = List[UInt64](length=m + 1, fill=D64_ZERO)
        var heights = List[Float64](length=m + 1, fill=dv(D64_NEG_INF))
        for turn in range(_LEJA_ROUNDS):  # driver-loop: over the narrowings
            var points = List[UInt64](capacity=(m + 1) * _LEJA_POINTS)
            for k in range(m + 1):  # small-loop(the intervals)
                var outward = turn == 0 and ((k == 0 and not bounded_below) or (k == m and not bounded_above))
                var reach = dmul(spread, dw(0.000244140625))  # 2^-12
                for t in range(_LEJA_POINTS):  # small-loop(the places of one interval)
                    if outward:
                        points.append(dsub(ranked[0], reach) if k == 0 else dadd(ranked[m - 1], reach))
                        reach = dmul(D64_TWO, reach)
                    elif t == last:
                        points.append(far[k])
                    else:
                        points.append(dadd(near[k], dmul(dsub(far[k], near[k]), ddiv(dfrom_int(t), dfrom_int(last)))))
            var values = _leja_values[DEVICE](joint, d, points.copy(), line, compute)
            for k in range(m + 1):  # small-loop(the intervals)
                var outward = turn == 0 and ((k == 0 and not bounded_below) or (k == m and not bounded_above))
                var at = k * _LEJA_POINTS
                var top = 0
                for t in range(_LEJA_POINTS):  # small-loop(the places of one interval)
                    var value = values[at + t]
                    if disnan(dw(value)) or value > 1e300:
                        raise pce_refused("rule='leja': the density of variable " + String(d) + " is not finite somewhere in its support: use "
                                          + "rule='gaussian'")
                    if value > values[at + top]:
                        top = t
                if outward and top == last:
                    raise pce_refused("rule='leja' has no node " + String(m) + ": the tail of variable " + String(d) + "'s density falls too "
                                      + "slowly. Truncate it (mojolearn.stats.truncate) or lower the order")
                best[k] = points[at + top]
                heights[k] = values[at + top]
                if outward and top == 0:
                    near[k] = ranked[0] if k == 0 else ranked[m - 1]
                else:
                    near[k] = points[at + max(top - 1, 0)]
                far[k] = points[at + min(top + 1, last)]
        var most = 0
        for k in range(1, m + 1):  # small-loop(the intervals)
            if heights[k] > heights[most]:
                most = k
        if not (heights[most] > -1e300):
            raise pce_refused("rule='leja': the density of variable " + String(d) + " is 0 wherever a node could be: use rule='gaussian'")
        line.append(dcanon0(best[most]))
        ranked = _with_node(ranked, line[m])
    return line^


def leja_rule[DEVICE: Bool](joint: Joint, d: Int, line: List[UInt64], order: Int, compute: NativeDescriptorCall) raises -> Rule:
    """Leja's rule of the first order + 1 nodes of `line`."""
    var nodes = List[UInt64]()
    for k in range(order + 1):  # small-loop(the nodes of one rule)
        nodes = _with_node(nodes, line[k])
    var exact = _gauss[DEVICE](joint, d, order // 2, compute)
    var numbers: List[UInt64] = [UInt64(order + 1), UInt64(len(exact.x))]
    numbers.extend(nodes.copy())
    var call = CellCall[PceCells, DEVICE]()
    var p = call.says(numbers^)
    var x = call.says(exact.x.copy())
    var w = call.says(exact.w.copy())
    var made = call.room(order + 1)
    call.run[PC_LEJA, 1](order + 1, 8 * (order + 1) * len(exact.x), p, x, w, 0, made, 0)
    var weights = _words(call.home(made))
    call.finish()
    return Rule(nodes^, weights^, False)


def rule_for(joint: Joint, d: Int, rule: Int) raises -> Int:
    """The rule of variable d: the one named, or where none is (RULE_BY_LAW) Clenshaw and Curtis' of a continuous law with two finite
    ends, and Gauss' of one without and of a discrete one: its own values and their masses once it asks for as many."""
    if rule != RULE_BY_LAW:
        return rule
    if joint.law(d).discrete() or not _finite_ends(_support(joint, d)):
        return RULE_GAUSSIAN
    return RULE_CLENSHAW_CURTIS


def rule_of[DEVICE: Bool](joint: Joint, d: Int, named: Int, order: Int, growth: Bool, compute: NativeDescriptorCall) raises -> Rule:
    """The rule of order `order` of variable d: order + 1 points, or with `growth` 2^order + 1 (1 at order 0) of Clenshaw and Curtis',
    each of which holds the points of the order before. Where no rule is named and the density is not finite at an end, or 0 at every
    node, it is Gauss' of order + 1 points."""
    var rule = rule_for(joint, d, named)
    if rule == RULE_GAUSSIAN:
        return _gauss[DEVICE](joint, d, order, compute)
    if rule == RULE_LEJA:
        return leja_rule[DEVICE](joint, d, leja_line[DEVICE](joint, d, order, compute), order, compute)
    var instead = order if named == RULE_BY_LAW else -1
    if not growth:
        return _clenshaw_curtis[DEVICE](joint, d, order, instead, compute)
    if order > 20:
        raise pce_refused("a rule of 2^" + String(order) + " points is not served")
    return _clenshaw_curtis[DEVICE](joint, d, (1 << order) if order > 0 else 0, instead, compute)


# ---------------------------------------------------------------- the sparse grid


struct Grid(Movable):
    """A grid's nodes (D, n), variable after variable, and its weights."""
    var x: List[UInt64]
    var w: List[UInt64]

    def __init__(out self, var x: List[UInt64], var w: List[UInt64]):
        self.x = x^
        self.w = w^


def sparse_grid[DEVICE: Bool](joint: Joint, rule: Int, orders: List[Int], growth: Bool, compute: NativeDescriptorCall) raises -> Grid:
    """Smolyak's grid of an order a variable (module note)."""
    var variables = joint.variables()
    var order = 0  # the greatest
    for d in range(variables):  # small-loop(the variables)
        order = max(order, orders[d])
    # every variable's rules, and the distinct numbers among all its nodes, ascending
    var rules = List[List[Rule]]()
    var distinct = List[List[UInt64]]()
    var places = List[List[List[Int]]]()  # where each node of each rule stands among them
    for d in range(variables):  # driver-loop: over the variables
        if d > 0 and orders[d] == orders[d - 1] and same_words(joint.laws[d], joint.laws[d - 1]):  # (the variable before has made them)
            var same_rules = rules[d - 1].copy()
            var same_numbers = distinct[d - 1].copy()
            var same_places = places[d - 1].copy()
            rules.append(same_rules^)
            distinct.append(same_numbers^)
            places.append(same_places^)
            continue
        var own = List[Rule]()
        var every = List[UInt64]()
        var line = List[UInt64]()
        if rule == RULE_LEJA:  # (the nodes of every level are the first ones of one line)
            line = leja_line[DEVICE](joint, d, orders[d], compute)
        for one_level in range(orders[d] + 1):  # driver-loop: over the levels
            var made: Rule
            if rule == RULE_LEJA:
                made = leja_rule[DEVICE](joint, d, line, one_level, compute)
            else:
                made = rule_of[DEVICE](joint, d, rule, one_level, growth, compute)
            for k in range(len(made.x)):  # small-loop(the nodes of one rule)
                every.append(made.x[k])
            own.append(made^)
        var total = len(every)

        def ascending(a: UInt64, b: UInt64) {imm total} -> Bool:
            _ = total
            return sortable64(a) < sortable64(b)

        sort(Span(every), ascending)
        var kept = List[UInt64]()
        for k in range(len(every)):  # small-loop(the nodes of one variable's rules)
            if k == 0 or every[k] != every[k - 1]:
                kept.append(every[k])
        var stands = List[List[Int]]()
        for one_level in range(len(own)):  # small-loop(the levels)
            var row = List[Int](capacity=len(own[one_level].x))
            for k in range(len(own[one_level].x)):  # small-loop(the nodes of one rule)
                row.append(_place_of(kept, own[one_level].x[k]))
            stands.append(row^)
        places.append(stands^)
        rules.append(own^)
        distinct.append(kept^)
    var radix = 1
    for d in range(variables):  # small-loop(the variables)
        if radix > (1 << 62) // len(distinct[d]):
            raise pce_refused("a sparse grid of " + String(variables) + " variables at order " + String(order) + " is not served")
        radix *= len(distinct[d])
    # the levels' grids, a point known by the numbers of its nodes: the first variable's leads
    var found = Dict[Int, Int]()
    var points = List[Int]()
    var weights = List[UInt64]()
    var met = 0
    var level = List[Int](length=variables, fill=0)
    while True:  # driver-loop: over the levels l with |l| <= order, none above its variable's
        var sum = 0
        var open = 0
        for d in range(variables):  # small-loop(the variables)
            sum += level[d]
            open += 1 if level[d] < orders[d] else 0
        if open == 0 or order - sum < open:
            var factor = D64_ONE if open == 0 else dfrom_int(choose_exact(open - 1, order - sum))
            if open > 0 and (order - sum) % 2 == 1:
                factor = dneg(factor)
            var size = 1
            for d in range(variables):  # small-loop(the variables)
                size *= len(rules[d][level[d]].x)
            met += size
            if met > SPARSE_MOST:
                raise pce_refused("a sparse grid of more than " + String(SPARSE_MOST) + " points is not served")
            for t in range(size):  # driver-loop: over the points of one level's grid (which of them meet is the structure sought)
                var left = t
                var key = 0
                var place = 1
                var weight = factor
                for back in range(variables):  # small-loop(the variables)
                    var d = variables - 1 - back
                    var count = len(rules[d][level[d]].x)
                    var node = left % count
                    left //= count
                    key += place * places[d][level[d]][node]
                    place *= len(distinct[d])
                    weight = dmul(weight, rules[d][level[d]].w[node])
                var at = found.get(key, -1)
                if at < 0:
                    found[key] = len(points)
                    points.append(key)
                    weights.append(weight)
                else:
                    weights[at] = dadd(weights[at], weight)
        if not _next_level(level, orders, order):
            break
    var n = len(points)
    var order_of = List[UInt64](capacity=n)
    for k in range(n):  # small-loop(the points: a structure)
        order_of.append(UInt64(points[k]))

    def rising(a: UInt64, b: UInt64) {imm n} -> Bool:
        _ = n
        return a < b

    sort(Span(order_of), rising)
    var x = List[UInt64](length=variables * n, fill=D64_ZERO)
    var w = List[UInt64](capacity=n)
    for k in range(n):  # small-loop(as above)
        var left = Int(order_of[k])
        w.append(weights[found.get(left, 0)])
        for back in range(variables):  # small-loop(the variables)
            var d = variables - 1 - back
            x[d * n + k] = distinct[d][left % len(distinct[d])]
            left //= len(distinct[d])
    return Grid(x^, w^)


def _place_of(distinct: List[UInt64], x: UInt64) -> Int:
    """Where x stands among the distinct numbers, ascending."""
    var lo = 0
    var hi = len(distinct) - 1
    while lo < hi:  # small-loop(the halvings of a short list)
        var middle = (lo + hi) // 2
        if sortable64(distinct[middle]) < sortable64(x):
            lo = middle + 1
        else:
            hi = middle
    return lo


def _next_level(mut level: List[Int], orders: List[Int], order: Int) -> Bool:
    """The next multi-index with entries of at most `orders` and a sum of at most `order`, the last entry changing fastest; False past
    the last."""
    var d = len(level) - 1
    while d >= 0:  # small-loop(the variables)
        level[d] += 1
        var sum = 0
        for e in range(d + 1):  # small-loop(the variables)
            sum += level[e]
        if sum <= order and level[d] <= orders[d]:
            return True
        level[d] = 0
        d -= 1
    return False


# ---------------------------------------------------------------- the polynomials an expansion holds


def expansion_degrees(orders: List[Int], truncation: Float64, least: List[Int]) raises -> List[Int]:
    """The degrees of the polynomials, (P, D): every one of at most o_d, the order of its variable, with (sum of (i_d / o_d)^q)^(1/q)
    <= 1, q the truncation: 1 the total degree (of one order for all), below 1 hyperbolic, infinite the full product. By the total
    degree, then by the degrees from the first variable on. `least`: the points of each variable's law, which bound its degrees."""
    var variables = len(orders)
    var kept = List[List[Int]]()  # by total degree
    var infinite = truncation > 1e300
    var most = 0
    var all = 0
    for d in range(variables):  # small-loop(the variables)
        most = max(most, orders[d])
        all += orders[d]
    var whole = all if infinite or truncation > 1.0 else most
    for _ in range(whole + 1):  # small-loop(the total degrees)
        kept.append(List[Int]())
    var share = List[UInt64](length=variables * (most + 1), fill=D64_ZERO)  # (i / o_d)^q
    for d in range(variables):  # small-loop(the variables)
        for i in range(1, orders[d] + 1):  # small-loop(the degrees)
            if not infinite:
                share[d * (most + 1) + i] = dpow(ddiv(dfrom_int(i), dfrom_int(orders[d])), dw(truncation))
    var bound = dw(1.0 + 1e-9)
    var index = List[Int](length=variables, fill=0)
    var sums = List[UInt64](length=variables + 1, fill=D64_ZERO)  # of the shares before each variable
    var many = 0
    while True:  # driver-loop: over the polynomials of a model
        var total = 0
        for d in range(variables):  # small-loop(the variables)
            total += index[d]
        many += 1
        if many > PCE_POLYNOMIALS:
            raise pce_refused("an expansion of more than " + String(PCE_POLYNOMIALS) + " polynomials is not served")
        kept[total].extend(index.copy())
        # the next one: the last variable that can grow does, those after it return to 0
        var turn = variables - 1
        while turn >= 0:  # small-loop(the variables)
            var degree = index[turn] + 1
            var fits = degree <= orders[turn] and degree < least[turn]
            if fits and not infinite:
                fits = not dgt(dadd(sums[turn], share[turn * (most + 1) + degree]), bound)
            if fits:
                index[turn] = degree
                for e in range(turn, variables):  # small-loop(the variables)
                    sums[e + 1] = dadd(sums[e], share[e * (most + 1) + index[e]])
                break
            index[turn] = 0
            turn -= 1
        if turn < 0:
            break
    var degrees = List[Int](capacity=many * variables)
    for total in range(whole + 1):  # small-loop(the total degrees)
        degrees.extend(kept[total].copy())
    return degrees^


def expansion_recurrence(joint: Joint, order: Int, compute: NativeDescriptorCall) raises -> Recurrence:
    """The 2 N + 2 numbers of each kind of every variable's recurrence, one variable after another; a law equal to the one before it
    is not asked again."""
    if order > PCE_DEGREE:
        raise pce_refused("an order above " + String(PCE_DEGREE) + " is not served")
    var each = 2 * order + 2
    var made = Recurrence(1)  # (its lists filled from the start below)
    made.one.clear()
    made.two.clear()
    for d in range(joint.variables()):  # driver-loop: over the variables
        if d > 0 and same_words(joint.laws[d], joint.laws[d - 1]):
            for k in range(each):  # small-loop(the degrees)
                var a = made.one[(d - 1) * each + k]
                var b = made.two[(d - 1) * each + k]
                made.one.append(a)
                made.two.append(b)
            continue
        var own = law_recurrence(joint, d, each, compute)
        made.one.extend(own.one.copy())
        made.two.extend(own.two.copy())
    return made^


def product_degrees(degrees: List[Int], variables: Int) raises -> List[Int]:
    """The degrees of the polynomials that the squares of combinations of these are made of: these first, in their order, then every
    other one of at most twice the highest total degree and twice each variable's highest."""
    var many = len(degrees) // variables
    var most = List[Int](length=variables, fill=0)
    var total = 0
    for j in range(many):  # small-loop(the polynomials: the structure)
        var sum = 0
        for d in range(variables):  # small-loop(the variables)
            most[d] = max(most[d], degrees[j * variables + d])
            sum += degrees[j * variables + d]
        total = max(total, sum)
    var radix = 1
    for d in range(variables):  # small-loop(the variables)
        if radix > (1 << 62) // (2 * most[d] + 1):
            raise pce_refused("the third and fourth moments of a polynomial of so many variables are not served: take them of samples")
        radix *= 2 * most[d] + 1
    var known = Dict[Int, Int]()
    for j in range(many):  # small-loop(the polynomials: the structure)
        var key = 0
        for d in range(variables):  # small-loop(the variables)
            key = key * (2 * most[d] + 1) + degrees[j * variables + d]
        known[key] = j
    var made = degrees.copy()
    var index = List[Int](length=variables, fill=0)
    var sum = 0
    while True:  # driver-loop: over the products' polynomials
        var key = 0
        for d in range(variables):  # small-loop(the variables)
            key = key * (2 * most[d] + 1) + index[d]
        if known.get(key, -1) < 0:
            made.extend(index.copy())
            if len(made) // variables > PCE_POLYNOMIALS:
                raise pce_refused("the third and fourth moments of a polynomial of so many variables are not served: take them of samples")
        var turn = variables - 1
        while turn >= 0:  # small-loop(the variables)
            if index[turn] < 2 * most[turn] and sum < 2 * total:
                index[turn] += 1
                sum += 1
                break
            sum -= index[turn]
            index[turn] = 0
            turn -= 1
        if turn < 0:
            break
    return made^
