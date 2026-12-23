# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sparse LU's defining properties on systems larger than a verify test holds (lane w786;
decomposition/sparse_lu_run.mojo), each recomputed here in float64 from the answers: Pr A Pc = L U entry by entry with L
unit lower and U upper triangular, the multipliers of partial pivoting at most 1, every ordering a permutation, A x = b,
the same words of L and U whatever the panel, the quotas of spilu's columns, and the triangular solves' own residual. The
matrix is a five-point grid with a wind, whose fronts are small and large, with parents and without.

A CPU build checks the host column, a GPU build the device column and, word for word, the host column against it."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from core.d64_words import dv, dw
from decomposition.sparse_lu_run import LU_RAN_DEVICE, LU_RAN_HOST, LuRules, SparseLu
from decomposition.sparse_matrix64 import SpCsr, SpD64, SpI32, sp_turned
from decomposition.sparse_work_run import tri_solve
from decomposition.structured_run import StWords, st_wait

comptime SIDE = 24


def _grid_matrix(side: Int, centre: Float64) raises -> SpCsr:
    """-4 north, -1 west, `centre`, -3 east, -2 south: a small centre makes the pivoting exchange rows."""
    var n = side * side
    var held = SpCsr(n, n, 5 * n)
    var at = 0
    for r in range(n):
        var places: List[Int] = [r - side, r - 1, r, r + 1, r + side]
        var values: List[Float64] = [-4.0, -1.0, centre, -3.0, -2.0]
        var inside: List[Bool] = [r >= side, r % side > 0, True, r % side < side - 1, r + side < n]
        for k in range(5):
            if inside[k]:
                held.idx.host[at] = Int32(places[k])
                held.val.host[at] = dw(values[k])
                at += 1
        held.ptr.host[r + 1] = Int32(at)
    return held^


struct _Factors(Movable):
    var low: SpCsr
    var up: SpCsr
    var perm_r: SpI32
    var perm_c: SpI32
    var ran: Int

    def __init__(out self, n: Int) raises:
        self.low = SpCsr(1, 1, 0)
        self.up = SpCsr(1, 1, 0)
        self.perm_r = SpI32(n)
        self.perm_c = SpI32(n)
        self.ran = 0


def _factored[DEVICE: Bool](a: SpCsr, rules: LuRules) raises -> _Factors:
    var lu = SparseLu[DEVICE](a, sp_turned(a), rules)
    var made = _Factors(a.rows)
    lu.factors(made.low, made.up, made.perm_r, made.perm_c)
    made.ran = lu.ran
    return made^


def _solved[DEVICE: Bool](a: SpCsr, rules: LuRules, b: SpD64, width: Int) raises -> SpD64:
    var lu = SparseLu[DEVICE](a, sp_turned(a), rules)
    lu.open_sides(width)
    lu.y.load(Int(b.at()), a.rows * width)
    lu.solve(width)
    var x = SpD64(a.rows * width)
    lu.y.store(Int(x.at()), a.rows * width)
    st_wait[DEVICE]()
    b.keep()
    return x^


def _permutation(p: SpI32, n: Int, what: String) raises:
    var seen = List[Bool](length=n, fill=False)
    for k in range(n):
        var at = Int(p.host[k])
        require(at >= 0 and at < n and not seen[at], what + " is not a permutation")
        seen[at] = True


def _product(a: SpCsr, f: _Factors, limit: Float64, what: String) raises:
    """Pr A Pc = L U, row by row."""
    var n = a.rows
    _permutation(f.perm_r, n, what + ": perm_r")
    _permutation(f.perm_c, n, what + ": perm_c")
    var from_row = List[Int](length=n, fill=0)
    for r in range(n):
        from_row[Int(f.perm_r.host[r])] = r
    var row = List[Float64](length=n, fill=0.0)
    for i in range(n):
        for j in range(n):
            row[j] = 0.0
        var last = -1
        for e in range(Int(f.low.ptr.host[i]), Int(f.low.ptr.host[i + 1])):
            var k = Int(f.low.idx.host[e])
            var l = dv(f.low.val.host[e])
            last = k
            require(abs(l) <= limit, what + ": a multiplier of " + String(l))
            for u in range(Int(f.up.ptr.host[k]), Int(f.up.ptr.host[k + 1])):
                require(Int(f.up.idx.host[u]) >= k, what + ": U is not upper triangular")
                row[Int(f.up.idx.host[u])] += l * dv(f.up.val.host[u])
            if k == i:
                require(l == 1.0, what + ": L's diagonal is not one")
        require(last == i, what + ": L is not lower triangular")
        var r = from_row[i]
        for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
            row[Int(f.perm_c.host[Int(a.idx.host[e])])] -= dv(a.val.host[e])
        for j in range(n):
            require(abs(row[j]) <= 1e-11, what + ": L U differs from A by " + String(row[j]))


def _same_csr(x: SpCsr, y: SpCsr, what: String) raises:
    require(x.nnz() == y.nnz(), what + ": another number of entries")
    for r in range(x.rows + 1):
        require(x.ptr.host[r] == y.ptr.host[r], what + ": other rows")
    for e in range(x.nnz()):
        require(x.idx.host[e] == y.idx.host[e] and x.val.host[e] == y.val.host[e], what + ": another word")


def _orderings[DEVICE: Bool]() raises:
    var ran = LU_RAN_DEVICE if DEVICE else LU_RAN_HOST
    var a = _grid_matrix(SIDE, 1.0)
    for spec in range(4):
        var f = _factored[DEVICE](a, LuRules(spec))
        require(f.ran == ran, "the factorization ran on the other column")
        _product(a, f, 1.0, "permc_spec " + String(spec))
        var rules = LuRules(spec)
        rules.panel = 5
        var other = _factored[DEVICE](a, rules)
        _same_csr(f.low, other.low, "L under another panel")
        _same_csr(f.up, other.up, "U under another panel")


def _systems[DEVICE: Bool]() raises:
    var a = _grid_matrix(SIDE, 1.0)
    var n = a.rows
    var b = SpD64(3 * n)
    for i in range(3 * n):
        b.host[i] = dw(Float64((i * 37) % 17 - 8))
    var x = _solved[DEVICE](a, LuRules(3), b, 3)
    for r in range(n):
        for c in range(3):
            var left = dv(b.host[3 * r + c])
            for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
                left -= dv(a.val.host[e]) * dv(x.host[3 * Int(a.idx.host[e]) + c])
            require(abs(left) <= 1e-8, "A x differs from b by " + String(left))


def _incomplete[DEVICE: Bool]() raises:
    var a = _grid_matrix(SIDE, 12.0)
    var turned = sp_turned(a)
    var rules = LuRules(3)
    rules.threshold = 0.1
    rules.drop = 2
    rules.drop_tol = 1e-4
    rules.fill_factor = 1.0
    var f = _factored[DEVICE](a, rules)
    require(f.low.nnz() + f.up.nnz() <= a.nnz() + a.rows, "spilu keeps more than fill_factor allows")
    var under = sp_turned(f.low)
    for c in range(a.rows):
        var at = Int(f.perm_c.host[c])
        var given = Int(turned.ptr.host[c + 1] - turned.ptr.host[c])
        require(Int(under.ptr.host[at + 1] - under.ptr.host[at]) <= 1 + given // 2, "a column of L passes its quota")


def _triangles[DEVICE: Bool]() raises:
    var f = _factored[DEVICE](_grid_matrix(SIDE, 1.0), LuRules(3))
    var n = f.low.rows
    var b = SpD64(n)
    for i in range(n):
        b.host[i] = dw(Float64(i % 7) - 3.0)
    var y = StWords[DType.uint64, DEVICE](n, Int(b.at()))
    _ = tri_solve[DEVICE](f.low, True, True, y, 1)
    var x = SpD64(n)
    y.store(Int(x.at()), n)
    st_wait[DEVICE]()
    for r in range(n):
        var left = dv(b.host[r])
        for e in range(Int(f.low.ptr.host[r]), Int(f.low.ptr.host[r + 1])):
            left -= dv(f.low.val.host[e]) * dv(x.host[Int(f.low.idx.host[e])])
        require(abs(left) <= 1e-9, "L x differs from b by " + String(left))


def test_every_ordering_factors_the_matrix() raises:
    comptime if CPU_COLUMN_BUILD:
        _orderings[False]()
    else:
        _orderings[True]()


def test_the_solutions_solve() raises:
    comptime if CPU_COLUMN_BUILD:
        _systems[False]()
    else:
        _systems[True]()


def test_the_quotas_hold() raises:
    comptime if CPU_COLUMN_BUILD:
        _incomplete[False]()
    else:
        _incomplete[True]()


def test_the_triangles_solve() raises:
    comptime if CPU_COLUMN_BUILD:
        _triangles[False]()
    else:
        _triangles[True]()


def test_the_columns_agree() raises:
    """A GPU build: the device's words are the host's."""
    comptime if not CPU_COLUMN_BUILD:
        var a = _grid_matrix(SIDE, 1.0)
        var host = _factored[False](a, LuRules(3))
        var device = _factored[True](a, LuRules(3))
        _same_csr(host.low, device.low, "L")
        _same_csr(host.up, device.up, "U")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
