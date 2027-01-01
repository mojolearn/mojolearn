# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""trust-constr's factorization_method 'AugmentedSystem' (lane w1077, 2026-12-28), SciPy's for constraints given as a sparse
matrix (_trustregion_constr/projections.py): the projections by a factor of the symmetric system

    K = [[I, C'], [C, -diag(s^2)]]        n variables, then the rows

that is [[I, A'], [A, 0]] of A = [C, diag(s)] with the slacks taken out first: each has the pivot 1 and one row, so taking it
out adds nothing to the factor. A A' is not formed.

THE FACTOR is L D L', D diagonal, in an order that keeps L sparse. K is quasidefinite (its variables' pivots are at least 1,
its rows' at most 0 in every order: R. J. Vanderbei, SIAM J. Optimization 5, 1995), so no pivot is looked for in the numbers.
`system_plan`, on the host, once a call: the order (minimum degree: W. F. Tinney and J. W. Walker, Proc. IEEE 55, 1967; the
first of equal ones) and the places of L's entries, from the places of C's nonzeros, which no step moves: the rows are linear,
and a program's are never of this kind. A row waits until a variable with at least a tenth of its largest coefficient is
taken out, so its pivot is not a rounding error. The room is L's entries and two words an unknown, not (n + rows)^2.
`system_factor`, by the column's own body: L's columns from the left, one after another; no factor where a row depends on
those before it, and the caller goes on to the singular values, as SciPy does.

A PLAN's words, float32 that hold integers up to 2^24: the unknowns q; the unknown of each place of the order (q words: j a
variable, n + i row i); where each column's entries start, and the end (q + 1); the places of the entries, ascending in a
column. THE ROOM (`own`): D (q), a solve's vector (q), L's entries by the columns.

Every product `_nd_mul`, every sum in the order written: one body on every column."""
from checks.numerics import _nd_div, _nd_mul, _nd_sub
from optimize.linalg_body import PF, opt_abs, opt_dot
from optimize.lsq_cells import lsq_at
from optimize.min_methods_body import GRAD_NOISE
from optimize.slsqp_body import _rows, opt_slsqp_rows

comptime _MOST_ENTRIES = 16777216   # 2^24: the integers a float32 word holds
comptime _WORTH = Float32(0.1)      # the least part of a row's largest coefficient that makes the row's pivot


def system_room(plan: List[Float32]) -> Int:
    """The words a problem's factor and solves need (0: no plan)."""
    if len(plan) == 0:
        return 0
    var count = Int(plan[0])
    return 2 * count + Int(plan[2 * count + 1])


def system_plan(block: List[Float32], n: Int, meq: Int, mineq: Int, where: String) raises -> List[Float32]:
    """The plan of minimize's rows and bounds (`block`, optimize/slsqp_body.mojo `_rows`); empty: no row. Serial by nature:
    each choice reads the graph the one before left."""
    var cap = opt_slsqp_rows(n, meq, mineq)
    var made = List[Float32](length=cap * n + 2 * cap, fill=Float32(0))
    var C = lsq_at(Int(made.unsafe_ptr()))
    var rows = _rows[True](lsq_at(Int(block.unsafe_ptr())), n, meq, mineq, C, C.unsafe_offset(cap * n),
                           C.unsafe_offset(cap * n + cap))
    var plan = List[Float32]()
    if rows == 0:
        return plan^
    var count = n + rows
    var joined = List[UInt8](length=count * count, fill=UInt8(0))
    var degree = List[Int](length=count, fill=0)
    var ready = List[Bool](length=count, fill=False)
    var taken = List[Bool](length=count, fill=False)
    var worth = List[Float32](length=rows, fill=Float32(0))
    for j in range(n):  # admission: the variables
        ready[j] = True
    for i in range(rows):  # admission: the rows' nonzeros
        for j in range(n):  # admission: one row
            var v = made[i * n + j]
            if v != Float32(0):
                joined[(n + i) * count + j] = UInt8(1)
                joined[j * count + n + i] = UInt8(1)
                degree[j] += 1
                degree[n + i] += 1
                worth[i] = max(worth[i], abs(v))
    var order = List[Int](capacity=count)
    var near = List[Int](capacity=count)
    for _ in range(count):  # admission: the places of the order
        var best = -1
        for t in range(count):  # admission: the unknowns that are left
            if not taken[t] and ready[t] and (best < 0 or degree[t] < degree[best]):
                best = t
        if best < 0:  # rows without a coefficient: no factor, which `system_factor` finds
            for t in range(count):  # admission: the first of them
                if not taken[t]:
                    best = t
                    break
        taken[best] = True
        order.append(best)
        near.clear()
        for t in range(count):  # admission: its neighbours
            if joined[best * count + t] != UInt8(0) and not taken[t]:
                near.append(t)
        for a in range(len(near)):  # admission: they become one another's
            degree[near[a]] -= 1
            for b in range(a + 1, len(near)):  # admission: the later ones
                if joined[near[a] * count + near[b]] == UInt8(0):
                    joined[near[a] * count + near[b]] = UInt8(1)
                    joined[near[b] * count + near[a]] = UInt8(1)
                    degree[near[a]] += 1
                    degree[near[b]] += 1
            if best < n and near[a] >= n:
                var i = near[a] - n
                if made[i * n + best] != Float32(0) and abs(made[i * n + best]) >= _WORTH * worth[i]:
                    ready[near[a]] = True
    plan.append(Float32(count))
    for k in range(count):  # admission: the order
        plan.append(Float32(order[k]))
    var places = List[Float32]()
    for k in range(count):  # admission: the columns
        plan.append(Float32(len(places)))
        for t in range(k + 1, count):  # admission: one column
            if joined[order[k] * count + order[t]] != UInt8(0):
                places.append(Float32(t))
        if len(places) > _MOST_ENTRIES:
            raise Error("ValueError: " + where + ": the factor of the augmented system holds more than 16777216 entries; "
                        + "give factorization_method='NormalEquation'")
    plan.append(Float32(len(places)))
    plan.extend(places^)
    return plan^


def system_factor(plan: PF, own: PF, C: PF, s: PF, n: Int) -> Bool:
    """L and D of K at the slacks' scales `s`, into `own`; False: a row depends on the others."""
    var count = Int(plan[unsafe_offset=0])
    var node = plan.unsafe_offset(1)
    var start = node.unsafe_offset(count)
    var place = start.unsafe_offset(count + 1)
    var L = own.unsafe_offset(2 * count)
    for k in range(count):  # small-loop(over the unknowns): K's words
        var p = Int(node[unsafe_offset=k])
        own[unsafe_offset=k] = Float32(1)
        if p >= n:
            own[unsafe_offset=k] = -_nd_mul(s[unsafe_offset=p - n], s[unsafe_offset=p - n])
        for e in range(Int(start[unsafe_offset=k]), Int(start[unsafe_offset=k + 1])):  # small-loop(over one column)
            var r = Int(node[unsafe_offset=Int(place[unsafe_offset=e])])
            var w = Float32(0)
            if p < n and r >= n:
                w = C[unsafe_offset=(r - n) * n + p]
            elif p >= n and r < n:
                w = C[unsafe_offset=(p - n) * n + r]
            L[unsafe_offset=e] = w
    for k in range(count):  # small-loop(over the columns)
        var d = own[unsafe_offset=k]
        var p = Int(node[unsafe_offset=k])
        if p >= n:
            var row = C.unsafe_offset((p - n) * n)
            var size = opt_dot(row, row, n)
            var slack = _nd_mul(s[unsafe_offset=p - n], s[unsafe_offset=p - n])
            if not (opt_abs(d) > _nd_mul(GRAD_NOISE, size if size > slack else slack)):
                return False
        var first = Int(start[unsafe_offset=k])
        var end = Int(start[unsafe_offset=k + 1])
        for e in range(first, end):  # small-loop(over the later columns this one reaches)
            var l = _nd_div(L[unsafe_offset=e], d)
            var t = Int(place[unsafe_offset=e])
            own[unsafe_offset=t] = _nd_sub(own[unsafe_offset=t], _nd_mul(l, L[unsafe_offset=e]))
            var at = Int(start[unsafe_offset=t])
            for g in range(e + 1, end):  # small-loop(over the entries below it, all of them places of column t)
                while place[unsafe_offset=at] != place[unsafe_offset=g]:  # small-loop(up to the same place)
                    at += 1
                L[unsafe_offset=at] = _nd_sub(L[unsafe_offset=at], _nd_mul(l, L[unsafe_offset=g]))
        for e in range(first, end):  # small-loop(over one column)
            L[unsafe_offset=e] = _nd_div(L[unsafe_offset=e], d)
    return True


def system_solve(plan: PF, own: PF):
    """In place: K^-1 of the vector in `own` (behind D), in the plan's order."""
    var count = Int(plan[unsafe_offset=0])
    var start = plan.unsafe_offset(1 + count)
    var place = start.unsafe_offset(count + 1)
    var t = own.unsafe_offset(count)
    var L = t.unsafe_offset(count)
    for k in range(count):  # small-loop(over the columns): L
        for e in range(Int(start[unsafe_offset=k]), Int(start[unsafe_offset=k + 1])):  # small-loop(over one column)
            var i = Int(place[unsafe_offset=e])
            t[unsafe_offset=i] = _nd_sub(t[unsafe_offset=i], _nd_mul(L[unsafe_offset=e], t[unsafe_offset=k]))
    for back in range(count):  # small-loop(over the columns from the last): D, then L'
        var k = count - 1 - back
        var acc = _nd_div(t[unsafe_offset=k], own[unsafe_offset=k])
        for e in range(Int(start[unsafe_offset=k]), Int(start[unsafe_offset=k + 1])):  # small-loop(over one column)
            acc = _nd_sub(acc, _nd_mul(L[unsafe_offset=e], t[unsafe_offset=Int(place[unsafe_offset=e])]))
        t[unsafe_offset=k] = acc


def system_rows(plan: PF, own: PF, n: Int, y: PF):
    """In place: y <- (A A')^-1 y, the rows' part of K^-1 (0, -y)."""
    var count = Int(plan[unsafe_offset=0])
    var node = plan.unsafe_offset(1)
    var t = own.unsafe_offset(count)
    for k in range(count):  # small-loop(over the unknowns)
        var p = Int(node[unsafe_offset=k])
        t[unsafe_offset=k] = -y[unsafe_offset=p - n] if p >= n else Float32(0)
    system_solve(plan, own)
    for k in range(count):  # small-loop(over the unknowns)
        var p = Int(node[unsafe_offset=k])
        if p >= n:
            y[unsafe_offset=p - n] = t[unsafe_offset=k]


def system_project(plan: PF, own: PF, s: PF, n: Int, v: PF):
    """In place: v less its part in A's rows, the unknowns' part of the system's solution on (v, 0); done twice, as every
    projection of the method."""
    var count = Int(plan[unsafe_offset=0])
    var node = plan.unsafe_offset(1)
    var t = own.unsafe_offset(count)
    for _ in range(2):  # small-loop(the projection and its refinement)
        for k in range(count):  # small-loop(over the unknowns)
            var p = Int(node[unsafe_offset=k])
            t[unsafe_offset=k] = v[unsafe_offset=p] if p < n else -_nd_mul(s[unsafe_offset=p - n], v[unsafe_offset=p])
        system_solve(plan, own)
        for k in range(count):  # small-loop(over the unknowns)
            var p = Int(node[unsafe_offset=k])
            if p < n:
                v[unsafe_offset=p] = t[unsafe_offset=k]
            else:  # the slack that was taken out
                v[unsafe_offset=p] = _nd_sub(v[unsafe_offset=p], _nd_mul(s[unsafe_offset=p - n], t[unsafe_offset=k]))
