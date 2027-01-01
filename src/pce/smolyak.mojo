# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SMOLYAK'S GRID OUT OF THE VARIABLES' RULES, a leaf (lane w1419; the body of pce/quadrature.mojo's `sparse_grid` behind its rules, moved here
unchanged, so that differentiate/propagate_entry.mojo, which expands a program in normal variables, joins the same levels with the same factors in
the same order without the laws and the kernels of the family: as pce/degrees.mojo is for the terms).

The grid sums the full grids of the levels l with l_d at most the order o_d of its variable and |l| <= L, the greatest order: with s = L - |l| and
m the variables with l_d < o_d, each has the factor (-1)^s C(m - 1, s), and 1 where m is 0. Points that meet are counted once: which points meet
decides how many there are, so their list is made on the host, once, in the order of their numbers, the first variable's leading.

Host, once a call. No state."""
from std.builtin.sort import sort
from core.d64_math import choose_exact
from core.d64_words import D64_ONE, D64_ZERO, dabs, dadd, dfrom_int, dmul, dneg  # (dabs: the fault arm w1297-smolyak-sign writes it)
from core.device_sort64 import sortable64

#: the most points of a sparse grid's grids before they meet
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


struct Grid(Movable):
    """A grid's nodes (D, n), variable after variable, and its weights."""
    var x: List[UInt64]
    var w: List[UInt64]

    def __init__(out self, var x: List[UInt64], var w: List[UInt64]):
        self.x = x^
        self.w = w^


def smolyak_places(own: List[Rule], mut kept: List[UInt64]) raises -> List[List[Int]]:
    """Of one variable's rules, a level each: into `kept` the distinct numbers among all their nodes, ascending, and, answered, where each node of
    each rule stands among them."""
    var every = List[UInt64]()
    for one_level in range(len(own)):  # small-loop(the levels)
        for k in range(len(own[one_level].x)):  # small-loop(the nodes of one rule)
            every.append(own[one_level].x[k])
    var total = len(every)

    def ascending(a: UInt64, b: UInt64) {imm total} -> Bool:
        _ = total
        return sortable64(a) < sortable64(b)

    sort(Span(every), ascending)
    for k in range(len(every)):  # small-loop(the nodes of one variable's rules)
        if k == 0 or every[k] != every[k - 1]:
            kept.append(every[k])
    var stands = List[List[Int]]()
    for one_level in range(len(own)):  # small-loop(the levels)
        var row = List[Int](capacity=len(own[one_level].x))
        for k in range(len(own[one_level].x)):  # small-loop(the nodes of one rule)
            row.append(_place_of(kept, own[one_level].x[k]))
        stands.append(row^)
    return stands^


def smolyak_joined(rules: List[List[Rule]], distinct: List[List[UInt64]], places: List[List[List[Int]]], orders: List[Int], order: Int,
                   who: String) raises -> Grid:
    """Smolyak's grid (module note) of the variables' rules, a level each from 0 to the variable's order; `distinct` and `places` are
    `smolyak_places`' of each variable, `order` the greatest order, `who` the function a refusal names."""
    var variables = len(rules)
    var radix = 1
    for d in range(variables):  # small-loop(the variables)
        if radix > (1 << 62) // len(distinct[d]):
            raise Error("ValueError: " + who + ": a sparse grid of " + String(variables) + " variables at order " + String(order) + " is not served")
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
                raise Error("ValueError: " + who + ": a sparse grid of more than " + String(SPARSE_MOST) + " points is not served")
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
