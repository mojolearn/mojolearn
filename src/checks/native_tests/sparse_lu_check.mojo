# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sparse LU's defining properties on systems larger than a verify test holds (lanes w786 and w791;
decomposition/sparse_square_run.mojo), each recomputed here in float64 from the answers: Pr A Pc = L U entry by entry with
L unit lower and U upper triangular, the multipliers of partial pivoting at most 1, every ordering a permutation, A x = b
to the error its elimination allows, the same words of L and U whatever the panel and by fronts as by columns, spilu's
storage within fill_factor under each of its rules, and the triangular solves' own residual. The matrix is a five-point
grid with a wind, whose fronts are small and large, with parents and without. Beside it: the sparse exponential of order
324, where the 1-norms are estimated, against the Taylor series of expm_multiply, and the singular values of a grid's
Laplacian against their closed form.

A CPU build checks the host column, a GPU build the device column and, word for word, the host column against it."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from core.d64_words import dv, dw
from decomposition.sparse_algebra_run import sp_expm, sp_power
from decomposition.sparse_column_lu_run import ColumnRules, DROP_AREA, DROP_COLUMN, DROP_PROWS, _Rooms, column_lu
from decomposition.sparse_lu_cells import F_COLS, F_ROWS, LU_RUN_WORDS
from decomposition.sparse_lu_order import PERMC_AUTO, PERMC_COLAMD, PERMC_SHALLOW, column_order
from decomposition.sparse_lu_plan import column_tree, lu_plan
from decomposition.sparse_lu_run import LU_RAN_DEVICE, LU_RAN_HOST, LuRules, lu_room
from decomposition.sparse_matrix64 import SpCsr, SpD64, SpI32, sp_fetched, sp_sent, sp_turned
from decomposition.sparse_series import SeriesSides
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
    """A x = b, each row by the error its own elimination allows: |b - A x| <= 3 n u |L| |U| |x|, the row's words after
    the permutations, u = 2^-53 (Higham, Accuracy and Stability of Numerical Algorithms, theorem 9.4: (A + E) x = b with
    |E| <= 3 n u |L| |U|, whatever the conditioning), and the rounding of this check's own sum, 7 u (|A| |x| + |b|).
    Lane w855: it was |b - A x| <= 1e-8, a bound that ignores the size of x. Here x is large: the couplings (-4, -2)
    down and (-1, -3) across make A = D S D^-1 with S symmetric and D's entries spread over 2^(23/2) 3^(23/2) = 8.9e8,
    so the terms of A x round by more than 1e-8 each (the refused residual was exactly 2^-26, one unit in the last place
    of a term near 2^26). Lane w859: by rows, not by the largest x: one bound for all of them (n u ||A|| ||x||) let the
    rows where x is small be wrong in every digit."""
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
        var f = _factored[DEVICE](a, rules)
        var u = 1.1102230246251565e-16
        for c in range(3):
            # |U| |x| and |L| of it, in the factors' order: row r of A is row perm_r[r] of L U, its column j column
            # perm_c[j] (`_product`)
            var sizes = List[Float64](length=n, fill=0.0)
            for r in range(n):
                sizes[Int(f.perm_c.host[r])] = abs(dv(x.host[3 * r + c]))
                require(abs(dv(x.host[3 * r + c])) < 1e300, "a solution that is not finite")
            var upper = List[Float64](length=n, fill=0.0)
            var both = List[Float64](length=n, fill=0.0)
            for i in range(n):
                for e in range(Int(f.up.ptr.host[i]), Int(f.up.ptr.host[i + 1])):
                    upper[i] += abs(dv(f.up.val.host[e])) * sizes[Int(f.up.idx.host[e])]
            for i in range(n):
                for e in range(Int(f.low.ptr.host[i]), Int(f.low.ptr.host[i + 1])):
                    both[i] += abs(dv(f.low.val.host[e])) * upper[Int(f.low.idx.host[e])]
            for r in range(n):
                var left = b[3 * r + c]
                var terms = abs(left)
                for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
                    var term = dv(a.val.host[e]) * dv(x.host[3 * Int(a.idx.host[e]) + c])
                    left -= term
                    terms += abs(term)
                var limit = u * (3.0 * Float64(n) * both[Int(f.perm_r.host[r])] + 7.0 * terms)
                require(abs(left) <= limit, "A x differs from b by " + String(left) + ", the bound " + String(limit))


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
    # a room is a most under 'interp' too (lane w798: the rank cuts where the line would overfill it)
    var lined = ColumnRules(3, 0.1)
    lined.fill_factor = 2.0
    lined.share = DROP_PROWS
    lined.interp = True
    var cut = column_lu[DEVICE](a, turned, lined)
    require(not cut.singular, "an interpolated incomplete factorization meets a zero pivot")
    require(cut.low.nnz() + cut.up.nnz() <= 2 * a.nnz() + 2 * a.rows,
            "spilu with interp keeps more than fill_factor allows")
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
    var sides = SeriesSides[DEVICE](sp_turned(sp_turned(a)))
    var norm = 0.0
    var mean = expm_shift[DEVICE](sides.turned, n, sides.entries, norm)
    var f = StWords[DType.uint64, DEVICE](n, 0, False)
    var right = sp_sent[DType.uint64, DEVICE](b.host, n)
    _ = expm_action[DEVICE](sides.straight, n, sides.entries, norm, mean, 1.0, right, 1, f)
    sides.keep()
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


def _csr(rows: Int, cols: Int, ptr: List[Int], idx: List[Int], val: List[Float64]) raises -> SpCsr:
    """A matrix written out by hand."""
    var held = SpCsr(rows, cols, len(idx))
    for r in range(rows + 1):
        held.ptr.host[r] = Int32(ptr[r])
    for e in range(len(idx)):
        held.idx.host[e] = Int32(idx[e])
        held.val.host[e] = dw(val[e])
    return held^


def _sibling[DEVICE: Bool]() raises:
    """Lane w798: [[0, 0, 2, 1], [0, 1, 1, 1], [4, 4, 2, 0], [2, 0, 0, 0]], whose columns 0 and 1 are siblings in the
    elimination tree of A + A^T while column 1's pivot is row 3, the row column 0's front fills and hands up (relax 1:
    two fronts). Worked by hand in core/schema/verify_lanes.d/sparse_linalg_w798.json: rows 2, 3, 0, 1 of A are the rows
    of L U, L has 7 entries and U 8, and A x = (10, 9, 18, 2) is (1, 2, 3, 4) with no rounding. By fronts and by columns."""
    var ptr: List[Int] = [0, 2, 5, 8, 9]
    var idx: List[Int] = [2, 3, 1, 2, 3, 0, 1, 2, 0]
    var val: List[Float64] = [2.0, 1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 2.0, 2.0]
    var a = _csr(4, 4, ptr, idx, val)
    var rows: List[Int] = [2, 3, 0, 1]
    var b: List[Float64] = [10.0, 9.0, 18.0, 2.0]
    for way in range(2):
        var rules = LuRules(0)
        rules.relax = 1
        if way == 1:
            rules.most = 0
        var f = _factored[DEVICE](a, rules)
        _product(a, f, 1.0, "the pivot from the sibling")
        for i in range(4):
            require(Int(f.perm_r.host[i]) == rows[i] and Int(f.perm_c.host[i]) == i,
                    "the pivot from the sibling: another row is the pivot")
        require(f.low.nnz() == 7 and f.up.nnz() == 8, "the pivot from the sibling: other entries of the factors")
        var x = _solved[DEVICE](a, rules, b, 1)
        for i in range(4):
            require(dv(x.host[i]) == Float64(i + 1), "the pivot from the sibling: x differs, " + String(dv(x.host[i])))


def _is_order(order: List[Int32], n: Int, what: String) raises:
    require(len(order) == n, what + ": not every column is in the order")
    var seen = List[Bool](length=n, fill=False)
    for k in range(n):
        var at = Int(order[k])
        require(at >= 0 and at < n and not seen[at], what + " is not a permutation")
        seen[at] = True


def _orders_of_any_structure() raises:
    """Lane w798: every permc_spec word answers a permutation for a structure with an empty column, an empty row and a
    stored zero (6 x 6), and for one with a row and a column past COLAMD's dense bound max(16, 10 sqrt(121)) = 110 and
    an empty column (121 x 121: row 0 holds every column but 9, every row holds column 0, row r its own r but row 9)."""
    var ptr: List[Int] = [0, 5, 7, 7, 9, 10, 12]
    var idx: List[Int] = [0, 1, 2, 3, 5, 0, 3, 1, 5, 2, 0, 5]
    var val: List[Float64] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.0, 9.0, 1.0, 2.0]
    var small = _csr(6, 6, ptr, idx, val)
    var small_turned = sp_turned(small)
    var n = 121
    var wide_ptr = List[Int]()
    var wide_idx = List[Int]()
    var wide_val = List[Float64]()
    wide_ptr.append(0)
    for r in range(n):
        if r == 0:
            for c in range(n):
                if c != 9:
                    wide_idx.append(c)
                    wide_val.append(1.0)
        else:
            wide_idx.append(0)
            wide_val.append(1.0)
            if r != 9:
                wide_idx.append(r)
                wide_val.append(2.0)
        wide_ptr.append(len(wide_idx))
    var wide = _csr(n, n, wide_ptr, wide_idx, wide_val)
    var wide_turned = sp_turned(wide)
    for spec in range(6):  # (PERMC_SHALLOW, the shift-invert operator's, and PERMC_AUTO, None's, among them)
        _is_order(column_order(spec, small, small_turned), 6, "the order " + String(spec) + " of the small structure")
        _is_order(column_order(spec, wide, wide_turned), n, "the order " + String(spec) + " of the wide structure")


def _a_chain_has_a_shallow_tree() raises:
    """PERMC_SHALLOW on the tridiagonal matrix of 4096 rows. Its columns meet two places away in A^T A, so a round takes
    every third column first and leaves pairs; every later round takes at least a third of the pairs of what is then a
    chain, no two of them neighbours: at most 1 + log(1366) / log(3 / 2) < 19 rounds, and a column's level rises by at most
    two a round (a pair is two columns). An ordering that peels the chain from its end has 4096 levels."""
    var n = 4096
    var a = _second_difference(n)
    var t = sp_turned(a)
    _is_order(column_order(PERMC_SHALLOW, a, t), n, "the shallow order of a chain")
    var levels = column_tree(a, t, PERMC_SHALLOW).levels
    require(levels <= 38, "the elimination tree of a chain of 4096 columns has " + String(levels) + " levels")


def _the_default_order[DEVICE: Bool]() raises:
    """permc_spec=None (PERMC_AUTO). The tridiagonal matrix (-1, 2, -1) of 4096 rows takes the shallow order (at most 38
    levels, above) and 'COLAMD' keeps its chain of 4096. Its solutions are the same system's: with b = A (1, .., 1) =
    (1, 0, .., 0, 1) each x is 1 to 3 n u |L| |U| |x| times the norm n^2 / 8 of A's inverse, 3 x 4096 x 1.1e-16 x 8 x 2.1e6
    < 3e-5, and twice that for the second side, which is twice the first: x is 1 and 2. A grid with a wind, whose tree
    of COLAMD is not deep, or costs less, keeps a solution of its own words by fronts and by columns."""
    var n = 4096
    var a = _second_difference(n)
    var b = List[Float64](length=2 * n, fill=0.0)
    for c in range(2):
        b[c] = Float64(c + 1)
        b[2 * (n - 1) + c] = Float64(c + 1)
    for spec in range(2):
        var lu = SquareSolver[DEVICE](a, sp_turned(a), LuRules(PERMC_AUTO if spec == 0 else PERMC_COLAMD))
        require(not lu.singular and not lu.by_columns, "the chain was not factored by fronts")
        require(lu.levels <= 38 if spec == 0 else lu.levels == n,
                "the chain's tree has " + String(lu.levels) + " levels under order " + String(spec))
        var x = SpD64(2 * n)
        lu.solve_words(b, 2, Int(x.at()), False)
        x.keep()  # written through its words above
        for i in range(2 * n):
            require(abs(dv(x.host[i]) - Float64(i % 2 + 1)) <= 1e-4, "the chain's x differs at " + String(i))
    var grid = _grid_matrix(SIDE, 1.0)
    var sides = List[Float64]()
    for i in range(grid.rows):
        sides.append(Float64((i * 37) % 17 - 8))
    var narrow = LuRules(PERMC_AUTO)
    narrow.most = 0
    var by_fronts = _solved[DEVICE](grid, LuRules(PERMC_AUTO), sides, 1)
    var by_columns = _solved[DEVICE](grid, narrow, sides, 1)
    for i in range(grid.rows):
        require(by_fronts.host[i] == by_columns.host[i], "the default order: fronts and columns differ at " + String(i))


def _a_plan_is_kept[DEVICE: Bool]() raises:
    """`SquareSolver.remake`: a grid with a large centre, which exchanges no row, then the same structure with a small one,
    which does. By fronts and by columns, the second matrix's solutions and its two blocks' are the words of a solver made
    for it alone."""
    var first = _grid_matrix(SIDE, 16.0)
    var second = _grid_matrix(SIDE, 1.0)
    var sides = List[Float64]()
    for i in range(2 * second.rows):
        sides.append(Float64((i * 37) % 17 - 8))
    for way in range(2):
        var rules = LuRules(PERMC_AUTO)
        if way == 1:
            rules.most = 0
        var alone = _solved[DEVICE](second, rules, sides, 2)
        var lu = SquareSolver[DEVICE](first, sp_turned(first), rules)
        require(lu.by_columns == (way == 1), "the kept plan took the other way")
        var x = SpD64(2 * second.rows)
        lu.solve_words(sides, 2, Int(x.at()), False)
        lu.remake(second, sp_turned(second))
        require(not lu.singular, "a regular matrix reads singular on a kept plan")
        for again in range(2):  # (the second time on what the first solve kept)
            lu.solve_words(sides, 2, Int(x.at()), False)
            x.keep()  # written through its words above
            for i in range(2 * second.rows):
                require(x.host[i] == alone.host[i], "a kept plan: solve " + String(again) + " of way " + String(way)
                        + " differs at " + String(i))


def _band(n: Int, b: Int) raises -> SpCsr:
    """2 b on the diagonal and -1 on the b diagonals each side."""
    var made = SpCsr(n, n, (2 * b + 1) * n - b * (b + 1))
    var at = 0
    for r in range(n):
        for c in range(max(r - b, 0), min(r + b + 1, n)):
            made.idx.host[at] = Int32(c)
            made.val.host[at] = dw(Float64(2 * b) if c == r else -1.0)
            at += 1
        made.ptr.host[r + 1] = Int32(at)
    return made^


def _a_band_is_judged_by_its_cost() raises:
    """permc_spec=None on two bands (decomposition/sparse_lu_plan.mojo WHAT THE SHALLOW ORDER MAY ADD), by the counts there: a
    level is worth 4096 x 64 / 3 = 87,381 steps. COLAMD peels a band from its end, about a front of one pivot a column.
    b = 50, 32 groups of 101 columns: COLAMD's fronts are 3232 (51 x 101 + 50 x 100) = 3.3e7 words and steps in about 3100
    levels, 2.7e8 more; the shallow order's are at most 32 x 30.7 x 50^3 = 1.2e8 in a few levels: it is taken, though a
    front of COLAMD's holds more than 4096 words. b = 200 on 3208 columns: COLAMD's 2808 fronts of 201 x 401 words and
    200 x 400 steps are 4.5e8, more than its 2809 levels are worth, 2.5e8: its tree is not what costs, and it stays."""
    var narrow = _band(3232, 50)
    var plan = lu_plan(narrow, sp_turned(narrow), PERMC_AUTO, 8, 1 << 40)
    require(len(plan.small_at) <= 40, "the narrow band has " + String(len(plan.small_at)) + " levels of fronts")
    var wide = _band(3208, 200)
    var turned = sp_turned(wide)
    var own = lu_plan(wide, turned, PERMC_AUTO, 8, 1 << 40)
    var named = lu_plan(wide, turned, PERMC_COLAMD, 8, 1 << 40)
    require(len(own.small_at) == len(named.small_at), "the wide band does not keep COLAMD's levels")
    for k in range(wide.rows):
        require(own.column(k) == named.column(k), "the wide band does not keep COLAMD's order at " + String(k))


def _runs_of_a_solve() raises:
    """A solve's runs (decomposition/sparse_lu_plan.mojo): every front is in one run at most, a run's words are at most
    LU_RUN_WORDS, and the fronts of no run are the ones between run_end and level_at of the levels."""
    var a = _grid_matrix(SIDE, 1.0)
    var plan = lu_plan(a, sp_turned(a), PERMC_COLAMD, 8, 1 << 40)
    require(plan.runs > 1, "the grid's small subtrees make no run")
    var seen = List[Bool](length=plan.fronts, fill=False)
    var walked = 0
    for r in range(plan.runs):
        var words = 0
        for g in range(Int(plan.x[plan.runs_at + 2 * r]), Int(plan.x[plan.runs_at + 2 * r + 1]) + 1):
            require(not seen[g], "a front is in two runs")
            seen[g] = True
            walked += 1
            words += plan.word(g, F_ROWS) * plan.word(g, F_COLS)
        require(words <= LU_RUN_WORDS, "a run holds " + String(words) + " words")
    for l in range(len(plan.small_at)):
        for at in range(plan.level_at[l], plan.level_at[l + 1]):
            require(seen[Int(plan.x[at])] == (at < plan.run_end[l]), "a front is solved twice, or never")
        walked += plan.level_at[l + 1] - plan.run_end[l]
    require(walked == plan.fronts, "a solve takes " + String(walked) + " fronts of " + String(plan.fronts))


def _rooms_within_the_bound() raises:
    """Lane w798: a level's rooms are cut to what fill_factor nnz(A) has left (decomposition/sparse_column_lu_run.mojo
    THE BOUND), by hand with m = 8, nnz(A) = 20, gamma = 1 under 'area', a level of one column at place 2 with 4 of A's
    entries, 16 seen before it. First: L holds 14 with its 2 pivots and U 6, so 18 beside the diagonals and 2 are left.
    The rule alone gives L 20 (1 - 3/16) - 14 = 2.25, one multiplier beside the pivot, and U 9 - 6 = 3; the cut leaves L
    its 1 and U the 1 that is left. Then: L holds 4 and U 17, 19 beside the diagonals, 1 left: the rule gives L
    16.25 - 4 = 12.25, at most the order 8, 7 multipliers; the cut leaves 1, and U, already past its 9, none."""
    var rules = ColumnRules(0, 0.1)
    rules.share = DROP_AREA
    rules.fill_factor = 1.0
    var own: List[Int] = [4]
    var room = List[Int32](length=2, fill=Int32(-1))
    var first = _Rooms(rules, 8, 20)
    first.seen = 16.0
    first.in_l = 14.0
    first.in_u = 6.0
    first.level(2, own, room)
    require(Int(room[0]) == 1 and Int(room[1]) == 1, "the rooms pass the bound: " + String(Int(room[0])) + ", "
        + String(Int(room[1])))
    var second = _Rooms(rules, 8, 20)
    second.seen = 16.0
    second.in_l = 4.0
    second.in_u = 17.0
    second.level(2, own, room)
    require(Int(room[0]) == 1 and Int(room[1]) == 0, "the rooms pass the bound: " + String(Int(room[0])) + ", "
        + String(Int(room[1])))


def _room_decides[DEVICE: Bool]() raises:
    """Lane w798: fronts above the room of the call's memory take the way by columns, and both ways answer the same
    words. The sibling's matrix with relax 1 has fronts of 2 x 3 and 3 x 3 words, 15: a room of 15 is fronts, of 14
    columns. The record's levels are the column tree's, a chain of 4, on both. On the grid the solutions of three
    right sides are the same words by fronts and by columns (a row of L and of U takes its columns ascending on
    both), and so are the levels. The room read from the column's memory is a count of words above zero."""
    var ptr: List[Int] = [0, 2, 5, 8, 9]
    var idx: List[Int] = [2, 3, 1, 2, 3, 0, 1, 2, 0]
    var val: List[Float64] = [2.0, 1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 2.0, 2.0]
    var small = _csr(4, 4, ptr, idx, val)
    var fits = LuRules(0)
    fits.relax = 1
    fits.most = 15
    var by_fronts = SquareSolver[DEVICE](small, sp_turned(small), fits)
    require(not by_fronts.by_columns, "fronts within the room were not taken")
    var tight = LuRules(0)
    tight.relax = 1
    tight.most = 14
    var by_columns = SquareSolver[DEVICE](small, sp_turned(small), tight)
    require(by_columns.by_columns, "fronts above the room were taken")
    require(by_fronts.levels == 4 and by_columns.levels == 4, "the record's levels are not the column tree's")
    require(lu_room[DEVICE]() > 0, "the column's memory gives no room")
    var a = _grid_matrix(SIDE, 1.0)
    var n = a.rows
    var b = List[Float64]()
    for i in range(3 * n):
        b.append(Float64((i * 37) % 17 - 8))
    var wide = LuRules(3)
    var narrow = LuRules(3)
    narrow.most = 0
    var x = _solved[DEVICE](a, wide, b, 3)
    var y = _solved[DEVICE](a, narrow, b, 3)
    for i in range(3 * n):
        require(x.host[i] == y.host[i], "a solution differs by fronts and by columns at " + String(i))
    var one = SquareSolver[DEVICE](a, sp_turned(a), wide)
    var other = SquareSolver[DEVICE](a, sp_turned(a), narrow)
    require(one.levels == other.levels, "the record's levels differ by fronts and by columns")


def _threads_change_no_word[DEVICE: Bool]() raises:
    """Lane w798: a large front solved a row a thread, by blocks of columns, makes the words one thread makes walking
    each row in the order (L ascending, U descending). The matrix is the verify test's 70 x 70, a[i, j] = (70 i + j) mod
    71 without its zero diagonal: one front of 70 pivots and 4900 words, past what one unit takes. Its solutions of two
    right sides by blocks of 32 columns, by blocks of 5, and by columns (whose triangles a single thread walks row
    after row, the levels being one chain) are the same words."""
    var n = 70
    var ptr = List[Int]()
    var idx = List[Int]()
    var val = List[Float64]()
    ptr.append(0)
    for i in range(n):
        for j in range(n):
            var one = (70 * i + j) % 71
            if one != 0:
                idx.append(j)
                val.append(Float64(one))
        ptr.append(len(idx))
    var a = _csr(n, n, ptr, idx, val)
    var b = List[Float64]()
    for i in range(2 * n):
        b.append(Float64((i * 29) % 13) - 6.0)
    var whole = LuRules(0)
    var lu = SquareSolver[DEVICE](a, sp_turned(a), whole)
    require(not lu.singular and not lu.by_columns, "the 70 x 70 front was not taken by fronts")
    require(lu.fronts.plan.fronts == 1 and lu.fronts.plan.pivots[0] >= 64, "the matrix is not one front of 64 columns or more")
    var x = _solved[DEVICE](a, whole, b, 2)
    var short = LuRules(0)
    short.panel = 5
    var y = _solved[DEVICE](a, short, b, 2)
    var columns = LuRules(0)
    columns.most = 0
    var z = _solved[DEVICE](a, columns, b, 2)
    for i in range(2 * n):
        require(x.host[i] == y.host[i], "a solution differs with the panel at " + String(i))
        require(x.host[i] == z.host[i], "a row a thread and one thread a row differ at " + String(i))


def test_a_row_a_thread_makes_one_thread_s_words() raises:
    comptime if CPU_COLUMN_BUILD:
        _threads_change_no_word[False]()
    else:
        _threads_change_no_word[True]()


def test_the_memory_decides_the_way_and_no_word() raises:
    comptime if CPU_COLUMN_BUILD:
        _room_decides[False]()
    else:
        _room_decides[True]()


def test_a_pivot_from_a_sibling_subtree() raises:
    comptime if CPU_COLUMN_BUILD:
        _sibling[False]()
    else:
        _sibling[True]()


def test_every_word_orders_any_structure() raises:
    _orders_of_any_structure()


def test_a_chain_has_a_shallow_tree() raises:
    _a_chain_has_a_shallow_tree()


def test_the_default_order_follows_the_tree() raises:
    comptime if CPU_COLUMN_BUILD:
        _the_default_order[False]()
    else:
        _the_default_order[True]()


def test_a_kept_plan_makes_the_words_of_a_new_one() raises:
    comptime if CPU_COLUMN_BUILD:
        _a_plan_is_kept[False]()
    else:
        _a_plan_is_kept[True]()


def test_a_band_is_judged_by_its_cost() raises:
    _a_band_is_judged_by_its_cost()


def test_a_solve_takes_every_front_once() raises:
    _runs_of_a_solve()


def test_the_rooms_keep_the_bound() raises:
    _rooms_within_the_bound()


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
