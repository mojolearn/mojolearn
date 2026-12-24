# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sparse LU's defining properties on systems larger than a verify test holds (lanes w786 and w791;
decomposition/sparse_square_run.mojo), each recomputed here in float64 from the answers: Pr A Pc = L U entry by entry with
L unit lower and U upper triangular, the multipliers of partial pivoting at most 1, every ordering a permutation, A x = b,
the same words of L and U whatever the panel and by fronts as by columns, spilu's storage within fill_factor under each of
its rules, and the triangular solves' own residual. The matrix is a five-point grid with a wind, whose fronts are small and
large, with parents and without. Beside it: the sparse exponential of order 324, where the 1-norms are estimated, against
the Taylor series of expm_multiply, and the singular values of a grid's Laplacian against their closed form.

A CPU build checks the host column, a GPU build the device column and, word for word, the host column against it."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from core.d64_words import dv, dw
from decomposition.sparse_algebra_run import sp_expm, sp_power
from decomposition.sparse_column_lu_run import ColumnRules, DROP_AREA, DROP_COLUMN, DROP_PROWS, column_lu
from decomposition.sparse_lu_run import LU_RAN_DEVICE, LU_RAN_HOST, LuRules
from decomposition.sparse_matrix64 import SpCsr, SpD64, SpI32, sp_fetched, sp_sent, sp_turned
from decomposition.sparse_spectral_run import singular_value
from decomposition.sparse_square_run import SquareSolver
from decomposition.sparse_work_run import expm_action, expm_shift, tri_solve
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
    var lu = SquareSolver[DEVICE](a, sp_turned(a), rules)
    require(not lu.singular, "a regular matrix reads singular")
    require(lu.by_columns == (rules.most == 0), "the factorization took the other way")
    var made = _Factors(a.rows)
    lu.factors(made.low, made.up, made.perm_r, made.perm_c)
    made.ran = lu.ran
    return made^


def _solved[DEVICE: Bool](a: SpCsr, rules: LuRules, b: List[Float64], width: Int) raises -> SpD64:
    var lu = SquareSolver[DEVICE](a, sp_turned(a), rules)
    var x = SpD64(a.rows * width)
    lu.solve_words(b, width, Int(x.at()), False)
    x.keep()  # written through its words above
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
        var narrow = LuRules(spec)
        narrow.most = 0
        var columns = _factored[DEVICE](a, narrow)
        require(columns.ran == ran, "the factorization by columns ran on the other column")
        _same_csr(f.low, columns.low, "L by columns")
        _same_csr(f.up, columns.up, "U by columns")
        for k in range(a.rows):
            require(f.perm_r.host[k] == columns.perm_r.host[k] and f.perm_c.host[k] == columns.perm_c.host[k],
                    "the permutations by columns")


def _systems[DEVICE: Bool]() raises:
    var a = _grid_matrix(SIDE, 1.0)
    var n = a.rows
    var b = List[Float64]()
    for i in range(3 * n):
        b.append(Float64((i * 37) % 17 - 8))
    for way in range(2):
        var rules = LuRules(3)
        if way == 1:
            rules.most = 0
        var x = _solved[DEVICE](a, rules, b, 3)
        for r in range(n):
            for c in range(3):
                var left = b[3 * r + c]
                for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
                    left -= dv(a.val.host[e]) * dv(x.host[3 * Int(a.idx.host[e]) + c])
                require(abs(left) <= 1e-8, "A x differs from b by " + String(left))


def _incomplete[DEVICE: Bool]() raises:
    var a = _grid_matrix(SIDE, 12.0)
    var turned = sp_turned(a)
    var shares: List[Int] = [DROP_PROWS, DROP_COLUMN, DROP_AREA]
    for k in range(3):
        var rules = ColumnRules(3, 0.1)
        rules.drop_tol = 1e-4
        rules.fill_factor = 2.0
        rules.share = shares[k]
        var f = column_lu[DEVICE](a, turned, rules)
        require(not f.singular, "an incomplete factorization meets a zero pivot")
        _permutation(f.perm_r, a.rows, "spilu's perm_r")
        _permutation(f.perm_c, a.rows, "spilu's perm_c")
        # (each pivot is kept whatever the room: the order beside fill_factor nnz(A))
        require(f.low.nnz() + f.up.nnz() <= 2 * a.nnz() + 2 * a.rows, "spilu keeps more than fill_factor allows")
    # with nothing dropped it is splu
    var whole = column_lu[DEVICE](a, turned, ColumnRules(3, 1.0))
    var f = _factored[DEVICE](a, LuRules(3))
    _same_csr(whole.low, f.low, "L with nothing dropped")
    _same_csr(whole.up, f.up, "U with nothing dropped")


def _exponential[DEVICE: Bool]() raises:
    """exp(A) of order 324 (its norms estimated) times a vector, against the Taylor series of the same product."""
    var a = _grid_matrix(18, 1.0)
    for e in range(a.nnz()):
        a.val.host[e] = dw(dv(a.val.host[e]) * 0.25)
    var n = a.rows
    var ran = 0
    var x = sp_expm[DEVICE](a, ran)
    require(ran == (LU_RAN_DEVICE if DEVICE else LU_RAN_HOST), "the exponential ran on the other column")
    var b = SpD64(n)
    for i in range(n):
        b.host[i] = dw(Float64((i * 5) % 7) - 3.0)
    var turned = sp_turned(a)
    var norm = 0.0
    var mean = expm_shift[DEVICE](turned, norm)
    var f = StWords[DType.uint64, DEVICE](n, 0, False)
    _ = expm_action[DEVICE](a, norm, mean, 1.0, b, 1, f)
    var want = SpD64(n)
    sp_fetched(f, want.host, n)
    st_wait[DEVICE]()
    f.keep()
    for r in range(n):
        var sum = 0.0
        for e in range(Int(x.ptr.host[r]), Int(x.ptr.host[r + 1])):
            sum += dv(x.val.host[e]) * dv(b.host[Int(x.idx.host[e])])
        require(abs(sum - dv(want.host[r])) <= 1e-9, "exp(A) b differs by " + String(sum - dv(want.host[r])))
    # a power against the products one by one
    var power = sp_power[DEVICE](a, 6, ran)
    var v = List[Float64]()
    for i in range(n):
        v.append(dv(b.host[i]))
    for _ in range(6):
        var after = List[Float64](length=n, fill=0.0)
        for r in range(n):
            for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
                after[r] += dv(a.val.host[e]) * v[Int(a.idx.host[e])]
        v = after^
    for r in range(n):
        var sum = 0.0
        for e in range(Int(power.ptr.host[r]), Int(power.ptr.host[r + 1])):
            sum += dv(power.val.host[e]) * dv(b.host[Int(power.idx.host[e])])
        require(abs(sum - v[r]) <= 1e-9, "A^6 b differs by " + String(sum - v[r]))


def _second_difference(n: Int) raises -> SpCsr:
    """2 on the diagonal, -1 beside it: its singular values are 4 sin^2(k pi / (2 (n + 1))), k = 1 .. n."""
    var made = SpCsr(n, n, 3 * n - 2)
    var at = 0
    for r in range(n):
        for c in range(max(r - 1, 0), min(r + 2, n)):
            made.idx.host[at] = Int32(c)
            made.val.host[at] = dw(2.0 if c == r else -1.0)
            at += 1
        made.ptr.host[r + 1] = Int32(at)
    return made^


def _singular_values[DEVICE: Bool]() raises:
    # order 59: sin(pi / 120) = 0.026176948307873152, cos(pi / 120) = 0.9996573249755573, whose squares times 4 are
    # the least and the largest; the basis (32) begins again before the largest settles
    var ran = 0
    var most = singular_value[DEVICE](_second_difference(59), True, ran)
    var least = singular_value[DEVICE](_second_difference(59), False, ran)
    require(abs(most - 3.9972590695091477) <= 1e-13, "the largest singular value is " + String(most))
    require(abs(least - 0.0027409304908522865) <= 1e-13, "the least singular value is " + String(least))


def _triangles[DEVICE: Bool]() raises:
    var f = _factored[DEVICE](_grid_matrix(SIDE, 1.0), LuRules(3))
    var n = f.low.rows
    var b = SpD64(n)
    for i in range(n):
        b.host[i] = dw(Float64(i % 7) - 3.0)
    var y = sp_sent[DType.uint64, DEVICE](b.host, n)
    _ = tri_solve[DEVICE](f.low, True, True, y, 1)
    var x = SpD64(n)
    sp_fetched(y, x.host, n)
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


def test_the_exponential_and_a_power() raises:
    comptime if CPU_COLUMN_BUILD:
        _exponential[False]()
    else:
        _exponential[True]()


def test_the_singular_values() raises:
    comptime if CPU_COLUMN_BUILD:
        _singular_values[False]()
    else:
        _singular_values[True]()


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
