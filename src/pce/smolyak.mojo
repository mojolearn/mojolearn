# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SMOLYAK'S GRID OUT OF THE VARIABLES' RULES, a leaf (lane w1419; the body of pce/quadrature.mojo's `sparse_grid` behind its rules, moved here
unchanged, so that differentiate/propagate_entry.mojo, which expands a program in normal variables, joins the same levels with the same factors in
the same order without the laws and the kernels of the family: as pce/degrees.mojo is for the terms).

The grid sums the full grids of the levels l with l_d at most the order o_d of its variable and |l| <= L, the greatest order: with s = L - |l| and
m the variables with l_d < o_d, each has the factor (-1)^s C(m - 1, s), and 1 where m is 0. Points that meet are counted once: which points meet
decides how many there are, so their list is made on the host, once, in the order of their numbers, the first variable's leading.

Host, once a call; the points and their order across its cores. No state."""
from std.builtin.sort import sort
from core.d64_math import choose_exact
from core.d64_words import D64_ONE, D64_ZERO, dabs, dadd, dfrom_int, dmul, dneg  # (dabs: the fault arm w1297-smolyak-sign writes it)
from core.device_sort64 import sortable64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.host_sort64 import host_sort_ids64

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
    # every rule's nodes, one rule behind another: where a node stands among its variable's numbers, and its weight
    var stands = List[Int]()
    var masses = List[UInt64]()
    var wide = order + 1
    var starts = List[Int](length=variables * wide, fill=0)
    for d in range(variables):  # small-loop(the variables)
        for one_level in range(len(rules[d])):  # small-loop(the levels)
            starts[d * wide + one_level] = len(stands)
            for k in range(len(rules[d][one_level].x)):  # small-loop(the nodes of one rule)
                stands.append(places[d][one_level][k])
                masses.append(rules[d][one_level].w[k])
    # the levels' grids one behind another: its first point, a rule's nodes and where they stand a variable; and its factor
    var grids = List[Int]()
    var factors = List[UInt64]()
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
            factors.append(factor)
            grids.append(met - size)
            for d in range(variables):  # small-loop(the variables)
                grids.append(len(rules[d][level[d]].x))
                grids.append(starts[d * wide + level[d]])
        if not _next_level(level, orders, order):
            break
    # each point of each grid: the number its nodes make, the first variable's leading, and its weight
    var sizes = List[Int](capacity=variables)
    for d in range(variables):  # small-loop(the variables)
        sizes.append(len(distinct[d]))
    var keys = List[UInt64](length=met, fill=UInt64(0))
    var each = List[UInt64](length=met, fill=D64_ZERO)
    var row = 1 + 2 * variables
    var levels = len(factors)
    var grids_at = Int(grids.unsafe_ptr())
    var factors_at = Int(factors.unsafe_ptr())
    var stands_at = Int(stands.unsafe_ptr())
    var masses_at = Int(masses.unsafe_ptr())
    var sizes_at = Int(sizes.unsafe_ptr())
    var keys_at = Int(keys.unsafe_ptr())
    var each_at = Int(each.unsafe_ptr())
    var work = met * (4 + 8 * variables)
    var tasks = max(host_predict_task_count_work(met, work), 1)
    var chunk = host_predict_chunk(met, tasks)

    def laid(u: Int) {imm grids_at, imm factors_at, imm stands_at, imm masses_at, imm sizes_at, imm keys_at, imm each_at, imm row, imm levels,
                      imm variables, imm met, imm chunk}:
        var g = _ints(grids_at)
        var own = 0  # the grid the point is of: the last one that begins at it or before
        for t in range(u * chunk, min((u + 1) * chunk, met)):  # parallel: this task's points
            while own + 1 < levels and g[unsafe_offset=(own + 1) * row] <= t:
                own += 1
            var left = t - g[unsafe_offset=own * row]
            var key = 0
            var place = 1
            var weight = _wide(factors_at)[unsafe_offset=own]
            for back in range(variables):  # small-loop(the variables)
                var d = variables - 1 - back
                var count = g[unsafe_offset=own * row + 1 + 2 * d]
                var node = g[unsafe_offset=own * row + 2 + 2 * d] + left % count
                left //= count
                key += place * _ints(stands_at)[unsafe_offset=node]
                place *= _ints(sizes_at)[unsafe_offset=d]
                weight = dmul(weight, _wide(masses_at)[unsafe_offset=node])
            # (2^52 more: the bits of positive float64 numbers, none below the normal ones, in the keys' order; a key is below 2^62)
            _wide(keys_at)[unsafe_offset=t] = UInt64(key) + UInt64(1 << 52)
            _wide(each_at)[unsafe_offset=t] = weight

    host_parallelize(laid, tasks, work)
    _ = len(grids)  # (read through their addresses until here)
    _ = len(factors)
    _ = len(stands)
    _ = len(masses)
    _ = len(sizes)
    # the points that meet side by side, each grid's behind those of the grids before it
    var ranked = host_sort_ids64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=keys_at), met)
    var points = List[Int]()
    var w = List[UInt64]()
    for t in range(met):  # small-loop(the points: which of them meet is the structure sought)
        var at = ranked[t]
        var key = Int(keys[at] - UInt64(1 << 52))
        if len(points) > 0 and points[len(points) - 1] == key:
            w[len(w) - 1] = dadd(w[len(w) - 1], each[at])
        else:
            points.append(key)
            w.append(each[at])
    var n = len(points)
    var x = List[UInt64](length=variables * n, fill=D64_ZERO)
    for d in range(variables):  # small-loop(the variables, the last first)
        var own = variables - 1 - d
        for k in range(n):  # small-loop(the points: a structure)
            x[own * n + k] = distinct[own][points[k] % len(distinct[own])]
            points[k] //= len(distinct[own])
    return Grid(x^, w^)


@always_inline
def _ints(address: Int) -> MutPointer[Int, MutUntrackedOrigin]:
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=address)


@always_inline
def _wide(address: Int) -> MutPointer[UInt64, MutUntrackedOrigin]:
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address)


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
