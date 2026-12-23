# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SAMPLE GENERATORS OF sklearn.datasets (lane w743, 2026-12-23; scikit-learn 1.9.1
sklearn/datasets/_samples_generator.py): the bodies. The entry that reads the call and makes the answer's fields is
randstreams/datasets_fn_entry.mojo.

THE DRAWS are the library's one counter-based stream (randstreams/stream.mojo): draw i of a purpose is a pure function
of (random_state, purpose, i), so a row is computed from its own number alone, on any core, and a shuffle is a
permutation of the row numbers read before the row is computed (no row is written twice, nothing is copied). The laws
are scikit-learn's; the numbers are not NumPy's.

HOST FUNCTIONS ON EVERY COLUMN: the answer is an array the caller holds in host memory and nothing is read from a
device; the rows are the independent units and run across the host's workers. One body, so one set of bits. float32
throughout, every product pinned (`identical_mul`, `identical_mul_add`), every function of checks/numerics.mojo's
seams. The two factorizations are the library's own host bodies: the QR of make_low_rank_matrix
(x_decomp/qr_sliced_host.mojo) and the symmetric eigenproblem of make_spd_matrix (x_decomp/eigh_ops_host.mojo).

No state. A `List` whose address a task reads is named again after the tasks."""
from std.builtin.sort import sort
from std.math import floor
from std.memory import bitcast
from astro.math import as_atan
from checks.numerics import (
    identical_cos, identical_div, identical_exp, identical_mul, identical_mul64, identical_mul_add, identical_sin,
    identical_sqrt,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from randstreams.fill import RS_NORMAL, RS_UNIFORM, rs_fill_host, rs_permutation_host
from randstreams.stream import (
    RandStream, rs_binomial_at, rs_integer_at, rs_normal_at, rs_permutation_at, rs_poisson_at, rs_poisson_consts,
    rs_stream, rs_uniform_at,
)
from x_decomp.eigh_ops_host import eigh_op_sym_host
from x_decomp.qr_cells import F32Ptr
from x_decomp.qr_sliced_host import qs_geqrf_host, qs_orgqr_host

comptime DsF = MutPointer[Float32, MutUntrackedOrigin]
comptime DsI = MutPointer[Int64, MutUntrackedOrigin]
comptime DsB = MutPointer[UInt8, MutUntrackedOrigin]

#: THE STREAM IDS: bits 48 .. 63 this family's tag, 40 .. 47 the purpose, 0 .. 39 a row (0 for a whole-array draw)
comptime _TAG: UInt64 = UInt64(0x6473) << 48
comptime _P_X = 1
comptime _P_NOISE = 2
comptime _P_ROWS = 3
comptime _P_COLS = 4
comptime _P_CENTERS = 5
comptime _P_CORNERS = 6
comptime _P_BITS = 7
comptime _P_MAPS = 8
comptime _P_MIX = 9
comptime _P_REPEAT = 10
comptime _P_FLIP = 11
comptime _P_LABEL = 12
comptime _P_SHIFT = 13
comptime _P_SCALE = 14
comptime _P_COEF = 15
comptime _P_LEFT = 16
comptime _P_RIGHT = 17
comptime _P_SPREAD = 18
comptime _P_LENGTH = 19
comptime _P_WORDS = 20
comptime _P_ROW_SIZES = 21
comptime _P_COL_SIZES = 22

comptime _PI = Float64(3.141592653589793)


@always_inline
def ds_stream(seed: UInt64, purpose: Int, row: Int = 0) -> RandStream:
    return rs_stream(seed, _TAG | (UInt64(purpose) << 40) | UInt64(row))


@always_inline
def ds_f(address: Int) -> DsF:
    """The float32 words of a field or of a list the caller names again after its last use."""
    return DsF(unsafe_from_address=address)


@always_inline
def ds_i(address: Int) -> DsI:
    return DsI(unsafe_from_address=address)


@always_inline
def ds_b(address: Int) -> DsB:
    return DsB(unsafe_from_address=address)


@always_inline
def _fl(values: List[Float32]) -> DsF:
    return ds_f(Int(values.unsafe_ptr()))


@always_inline
def _il(values: List[Int64]) -> DsI:
    return ds_i(Int(values.unsafe_ptr()))


def _tasks(rows: Int, per_row: Int) -> Int:
    return max(host_predict_task_count_work(rows, rows * per_row), 1)


def _order(n: Int, shuffle: Bool, s: RandStream) raises -> List[Int64]:
    """Output row r is generated row order[r]: a permutation of the stream, or r itself."""
    var order = List[Int64](length=max(n, 1), fill=Int64(0))
    if shuffle and n > 1:
        rs_permutation_host(_il(order), n, s)
    else:
        for i in range(n):  # native data loop (the row numbers in order)
            order[i] = Int64(i)
    return order^


def ds_starts(sizes: List[Int]) -> List[Int64]:
    """The first row of each group and, last, the row count."""
    var starts = List[Int64](capacity=len(sizes) + 1)
    var at = 0
    starts.append(Int64(0))
    for k in range(len(sizes)):  # driver-loop: over the groups
        at += sizes[k]
        starts.append(Int64(at))
    return starts^


@always_inline
def _group(starts: DsI, count: Int, row: Int) -> Int:
    """The group that holds `row`: the last whose first row is not past it (empty groups are stepped over)."""
    var low = 0
    var high = count
    while high - low > 1:  # bisection of the groups
        var middle = (low + high) // 2
        if starts[middle] <= Int64(row):
            low = middle
        else:
            high = middle
    return low


# ---------------------------------------------------------------- blobs, circles, moons


def ds_blobs(x: DsF, y: DsI, n: Int, d: Int, starts: List[Int64], centers: List[Float32], stds: List[Float32],
             shuffle: Bool, seed: UInt64) raises:
    """make_blobs: row i of group k is centers[k] + stds[k] z."""
    var order = _order(n, shuffle, ds_stream(seed, _P_ROWS))
    var groups = len(stds)
    var op = _il(order)
    var sp = _il(starts)
    var cp = _fl(centers)
    var dp = _fl(stds)
    var draws = ds_stream(seed, _P_X)
    var tasks = _tasks(n, 32 * d)
    var chunk = host_predict_chunk(n, tasks)

    def rows(t: Int) {imm x, imm y, imm n, imm d, imm groups, imm op, imm sp, imm cp, imm dp, imm draws, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
            var i = Int(op[r])
            var k = _group(sp, groups, i)
            var std = dp[k]
            for j in range(d):  # native data loop (one row's features)
                x[r * d + j] = rs_normal_at(draws, UInt64(i * d + j), cp[k * d + j], std)
            y[r] = Int64(k)

    host_parallelize(rows, tasks)
    _ = len(order) + len(starts) + len(centers) + len(stds)


def ds_uniform_table(count: Int, low: Float32, high: Float32, seed: UInt64) raises -> List[Float32]:
    """make_blobs' centers: `count` uniforms in [low, high)."""
    var values = List[Float32](length=max(count, 1), fill=Float32(0.0))
    rs_fill_host(_fl(values), count, ds_stream(seed, _P_CENTERS), 0, RS_UNIFORM, low, high - low)
    return values^


def ds_rings(x: DsF, y: DsI, outer: Int, inner: Int, moons: Bool, factor: Float32, noise: Float32, shuffle: Bool,
             seed: UInt64) raises:
    """make_circles (two whole circles, the end point left out, the inner one times `factor`) and make_moons (two half
    circles with both ends, the second one 1 - cos, 1 - sin - 0.5)."""
    var n = outer + inner
    var order = _order(n, shuffle, ds_stream(seed, _P_ROWS))
    var op = _il(order)
    var draws = ds_stream(seed, _P_NOISE)
    var outer_step = Float64(0.0)
    var inner_step = Float64(0.0)
    if moons:
        if outer > 1:
            outer_step = _PI / Float64(outer - 1)
        if inner > 1:
            inner_step = _PI / Float64(inner - 1)
    else:
        if outer > 0:
            outer_step = 2.0 * _PI / Float64(outer)
        if inner > 0:
            inner_step = 2.0 * _PI / Float64(inner)
    var tasks = _tasks(n, 128)
    var chunk = host_predict_chunk(n, tasks)

    def rows(t: Int) {imm x, imm y, imm n, imm op, imm outer, imm moons, imm factor, imm noise, imm draws,
                      imm outer_step, imm inner_step, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's points)
            var i = Int(op[r])
            var second = i >= outer
            var at = Float32(identical_mul64(Float64(i - outer), inner_step)) if second else Float32(
                identical_mul64(Float64(i), outer_step))
            var a = identical_cos(at)
            var b = identical_sin(at)
            if second:
                if moons:
                    a = Float32(1.0) - a
                    b = (Float32(1.0) - b) - Float32(0.5)
                else:
                    a = identical_mul(a, factor)
                    b = identical_mul(b, factor)
            if noise > Float32(0.0):
                a += rs_normal_at(draws, UInt64(2 * r), Float32(0.0), noise)
                b += rs_normal_at(draws, UInt64(2 * r + 1), Float32(0.0), noise)
            x[2 * r] = a
            x[2 * r + 1] = b
            y[r] = Int64(1) if second else Int64(0)

    host_parallelize(rows, tasks)
    _ = len(order)


# ---------------------------------------------------------------- the closed-form regressions and surfaces

comptime DS_FRIEDMAN1 = 0
comptime DS_FRIEDMAN2 = 1
comptime DS_FRIEDMAN3 = 2
comptime DS_HASTIE = 3
comptime DS_UNCORRELATED = 4
comptime DS_S_CURVE = 5
comptime DS_SWISS_ROLL = 6
comptime DS_SWISS_HOLE = 7


@always_inline
def _signed_unit(x: Float32) -> Float32:
    """numpy.sign."""
    if x > Float32(0.0):
        return Float32(1.0)
    return Float32(-1.0) if x < Float32(0.0) else Float32(0.0)


def ds_formula[KIND: Int](x: DsF, y: DsF, n: Int, d: Int, noise: Float32, seed: UInt64) raises:
    """The generators whose row is a formula of its own draws: X (n x d) and the target or the position y."""
    var draws = ds_stream(seed, _P_X)
    var errors = ds_stream(seed, _P_NOISE)
    var corners = ds_stream(seed, _P_CORNERS)
    var tasks = _tasks(n, 32 * d + 128)
    var chunk = host_predict_chunk(n, tasks)

    def rows(t: Int) {imm x, imm y, imm n, imm d, imm noise, imm draws, imm errors, imm corners, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
            var row = x + i * d
            var first = UInt64(i * d)
            var target = Float32(0.0)
            comptime if KIND == DS_HASTIE or KIND == DS_UNCORRELATED:
                for j in range(d):  # native data loop (one row's features)
                    row[j] = rs_normal_at(draws, first + UInt64(j), Float32(0.0), Float32(1.0))
            elif KIND == DS_FRIEDMAN1 or KIND == DS_FRIEDMAN2 or KIND == DS_FRIEDMAN3:
                for j in range(d):  # native data loop (one row's features)
                    row[j] = rs_uniform_at(draws, first + UInt64(j), Float32(0.0), Float32(1.0))
            comptime if KIND == DS_FRIEDMAN1:
                var c = row[2] - Float32(0.5)
                target = identical_mul(Float32(10.0), identical_sin(identical_mul(Float32(_PI),
                                                                                  identical_mul(row[0], row[1]))))
                target = identical_mul_add(Float32(20.0), identical_mul(c, c), target)
                target = identical_mul_add(Float32(10.0), row[3], target)
                target = identical_mul_add(Float32(5.0), row[4], target)
                target += rs_normal_at(errors, UInt64(i), Float32(0.0), noise)
            elif KIND == DS_FRIEDMAN2 or KIND == DS_FRIEDMAN3:
                row[0] = identical_mul(row[0], Float32(100.0))
                row[1] = identical_mul_add(row[1], Float32(520.0 * _PI), Float32(40.0 * _PI))
                row[3] = identical_mul_add(row[3], Float32(10.0), Float32(1.0))
                var b = identical_mul(row[1], row[2]) - identical_div(Float32(1.0), identical_mul(row[1], row[3]))
                comptime if KIND == DS_FRIEDMAN2:
                    target = identical_sqrt(identical_mul_add(row[0], row[0], identical_mul(b, b)))
                else:
                    target = as_atan(identical_div(b, row[0]))
                target += rs_normal_at(errors, UInt64(i), Float32(0.0), noise)
            elif KIND == DS_HASTIE:
                var squares = Float32(0.0)
                for j in range(d):  # native data loop (one row's features)
                    squares = identical_mul_add(row[j], row[j], squares)
                target = Float32(1.0) if squares > Float32(9.34) else Float32(-1.0)
            elif KIND == DS_UNCORRELATED:
                target = identical_mul_add(Float32(2.0), row[1], row[0])
                target = identical_mul_add(Float32(-2.0), row[2], target)
                target = identical_mul_add(Float32(-1.5), row[3], target)
                target += rs_normal_at(errors, UInt64(i), Float32(0.0), Float32(1.0))
            elif KIND == DS_S_CURVE:
                target = identical_mul(Float32(3.0 * _PI), rs_uniform_at(draws, first, Float32(-0.5), Float32(1.0)))
                row[0] = identical_sin(target)
                row[1] = rs_uniform_at(draws, first + 1, Float32(0.0), Float32(2.0))
                row[2] = identical_mul(_signed_unit(target), identical_cos(target) - Float32(1.0))
            else:
                var height: Float32
                comptime if KIND == DS_SWISS_ROLL:
                    target = rs_uniform_at(draws, first, Float32(1.5 * _PI), Float32(3.0 * _PI))
                    height = rs_uniform_at(draws, first + 1, Float32(0.0), Float32(21.0))
                else:
                    # one of the eight cells around the middle one of a 3 x 3 grid
                    var cell = Int(rs_integer_at(corners, UInt64(i), 0, 8))
                    if cell >= 4:
                        cell += 1
                    target = rs_uniform_at(draws, first, Float32(_PI * (1.5 + Float64(cell // 3))), Float32(_PI))
                    height = rs_uniform_at(draws, first + 1, Float32(7 * (cell % 3)), Float32(7.0))
                row[0] = identical_mul(target, identical_cos(target))
                row[1] = height
                row[2] = identical_mul(target, identical_sin(target))
            comptime if KIND >= DS_S_CURVE:
                if noise > Float32(0.0):
                    for j in range(3):  # small-loop(the three coordinates)
                        row[j] += rs_normal_at(errors, first + UInt64(j), Float32(0.0), noise)
            y[i] = target

    host_parallelize(rows, tasks)


# ---------------------------------------------------------------- matrices


def _orthonormal(m: Int, k: Int, s: RandStream) raises -> List[Float32]:
    """The m x k factor Q of the QR factorization of a standard normal matrix (m >= k >= 1)."""
    var a = List[Float32](length=m * k, fill=Float32(0.0))
    rs_fill_host(_fl(a), m * k, s, 0, RS_NORMAL, Float32(0.0), Float32(1.0))
    var tau = List[Float32](length=k, fill=Float32(0.0))
    var q = List[Float32](length=m * k, fill=Float32(0.0))
    var ap = F32Ptr(unsafe_from_address=Int(a.unsafe_ptr()))
    var tp = F32Ptr(unsafe_from_address=Int(tau.unsafe_ptr()))
    qs_geqrf_host(ap, tp, m, k)
    qs_orgqr_host(ap, tp, F32Ptr(unsafe_from_address=Int(q.unsafe_ptr())), m, k, k, k)
    _ = len(a) + len(tau)
    return q^


def ds_low_rank(dst: DsF, n: Int, d: Int, rank: Int, tail: Float32, seed: UInt64) raises:
    """make_low_rank_matrix: U diag(s) V' with s_k = (1 - tail) exp(-(k / rank)^2) + tail exp(-0.1 k / rank)."""
    var m = min(n, d)
    var u = _orthonormal(n, m, ds_stream(seed, _P_LEFT))
    var v = _orthonormal(d, m, ds_stream(seed, _P_RIGHT))
    var s = List[Float32](length=m, fill=Float32(0.0))
    for k in range(m):  # driver-loop: over the singular values, once per call
        var at = identical_div(Float32(k), Float32(rank))
        var bell = identical_exp(-identical_mul(at, at))
        var slow = identical_exp(identical_mul(Float32(-0.1), at))
        s[k] = identical_mul_add(Float32(1.0) - tail, bell, identical_mul(tail, slow))
    var up = _fl(u)
    var vp = _fl(v)
    var sp = _fl(s)
    var tasks = _tasks(n, d * m)
    var chunk = host_predict_chunk(n, tasks)

    def rows(t: Int) {imm dst, imm n, imm d, imm m, imm up, imm vp, imm sp, imm chunk}:
        var scaled = List[Float32](length=m, fill=Float32(0.0))
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
            for k in range(m):  # native data loop (the row of U diag(s))
                scaled[k] = identical_mul(up[i * m + k], sp[k])
            for j in range(d):  # native data loop (one row's features)
                var total = Float32(0.0)
                for k in range(m):  # native data loop (one product's terms)
                    total = identical_mul_add(scaled[k], vp[j * m + k], total)
                dst[i * d + j] = total

    host_parallelize(rows, tasks)
    _ = len(u) + len(v) + len(s)


def ds_spd(dst: DsF, n: Int, seed: UInt64) raises:
    """make_spd_matrix: U (1 1' + diag(u)) U' with U the eigenvectors of A' A, A uniform on [0, 1), u uniform on
    [0, 1) (scikit-learn adds 1 to every entry of diag(u), not to its diagonal alone)."""
    var a = List[Float32](length=n * n, fill=Float32(0.0))
    rs_fill_host(_fl(a), n * n, ds_stream(seed, _P_X), 0, RS_UNIFORM, Float32(0.0), Float32(1.0))
    var gram = List[Float32](length=n * n, fill=Float32(0.0))
    var ap = _fl(a)
    var gp = _fl(gram)
    var tasks = _tasks(n, n * n)
    var chunk = host_predict_chunk(n, tasks)

    def gram_rows(t: Int) {imm ap, imm gp, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
            var row = gp + i * n
            for k in range(n):  # native data loop (the rows of A)
                var left = ap[k * n + i]
                for j in range(n):  # native data loop (one row of A)
                    row[j] = identical_mul_add(left, ap[k * n + j], row[j])

    host_parallelize(gram_rows, tasks)
    var w = List[Float32](length=n, fill=Float32(0.0))
    var vectors = List[Float32](length=n * n, fill=Float32(0.0))
    if eigh_op_sym_host(F32Ptr(unsafe_from_address=Int(gram.unsafe_ptr())),
                        F32Ptr(unsafe_from_address=Int(w.unsafe_ptr())),
                        F32Ptr(unsafe_from_address=Int(vectors.unsafe_ptr())), n) != 0:
        raise Error("LinAlgError: Eigenvalues did not converge")
    var spread = List[Float32](length=n, fill=Float32(0.0))
    rs_fill_host(_fl(spread), n, ds_stream(seed, _P_SPREAD), 0, RS_UNIFORM, Float32(0.0), Float32(1.0))
    var sums = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):  # native data loop (the row sums of U)
        var total = Float32(0.0)
        for k in range(n):  # native data loop (one row of U)
            total += vectors[i * n + k]
        sums[i] = total
    var vp = _fl(vectors)
    var up = _fl(spread)
    var sp = _fl(sums)

    def rows(t: Int) {imm dst, imm vp, imm up, imm sp, imm n, imm chunk}:
        var scaled = List[Float32](length=n, fill=Float32(0.0))
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
            for k in range(n):  # native data loop (the row of U diag(u))
                scaled[k] = identical_mul(vp[i * n + k], up[k])
            for j in range(i + 1):  # native data loop (the row's lower half, written on both sides)
                var total = identical_mul(sp[i], sp[j])
                for k in range(n):  # native data loop (one product's terms)
                    total = identical_mul_add(scaled[k], vp[j * n + k], total)
                dst[i * n + j] = total
                dst[j * n + i] = total

    host_parallelize(rows, tasks)
    _ = len(a) + len(gram) + len(w) + len(vectors) + len(spread) + len(sums)


def ds_sparse_spd(dst: DsF, n: Int, alpha: Float64, unit_diagonal: Bool, low: Float32, high: Float32,
                  seed: UInt64) raises:
    """make_sparse_spd_matrix: L' L, L = -I plus round((1 - alpha) n^2) entries uniform on [low, high) at distinct
    places of an n x n matrix, of which the strictly lower ones are kept and both axes permuted. `dst` holds zeros."""
    var cells = n * n
    var count = Int(floor(identical_mul64(1.0 - alpha, Float64(cells)) + 0.5))
    var places = ds_stream(seed, _P_WORDS)
    var values = ds_stream(seed, _P_X)
    var order = _order(n, True, ds_stream(seed, _P_ROWS))
    var position = List[Int64](length=n, fill=Int64(0))
    for i in range(n):  # native data loop (the permutation's inverse)
        position[Int(order[i])] = Int64(i)
    # L's entry (i, j) is the draw at (order[j], order[i]); its rows, then the same entries by column in row order
    var row_of = List[Int]()
    var col_of = List[Int]()
    var value_of = List[Float32]()
    var row_starts = List[Int64](length=n + 1, fill=Int64(0))
    for q in range(count):  # native data loop (the drawn places)
        var cell = Int(rs_permutation_at(places, UInt64(cells), UInt64(q)))
        var r = cell // n
        var c = cell - r * n
        if r <= c:
            continue
        row_of.append(Int(position[c]))
        col_of.append(Int(position[r]))
        value_of.append(rs_uniform_at(values, UInt64(q), low, high - low))
        row_starts[Int(position[c]) + 1] += 1
    for i in range(n):  # native data loop (the row starts; one place more a row for the diagonal)
        row_starts[i + 1] += row_starts[i] + 1
    var held = len(value_of) + n
    var next_at = row_starts.copy()
    var cols = List[Int64](length=held, fill=Int64(0))
    var words = List[Float32](length=held, fill=Float32(0.0))
    for i in range(n):  # native data loop (the diagonal)
        var at = Int(next_at[i])
        cols[at] = Int64(i)
        words[at] = Float32(-1.0)
        next_at[i] += 1
    for q in range(len(value_of)):  # native data loop (the kept entries)
        var i = row_of[q]
        var at = Int(next_at[i])
        cols[at] = Int64(col_of[q])
        words[at] = value_of[q]
        next_at[i] += 1
    var col_starts = List[Int64](length=n + 1, fill=Int64(0))
    for q in range(held):  # native data loop (the entries of each column)
        col_starts[Int(cols[q]) + 1] += 1
    for j in range(n):  # native data loop (the column starts)
        col_starts[j + 1] += col_starts[j]
    var fill_at = col_starts.copy()
    var col_rows = List[Int64](length=held, fill=Int64(0))
    var col_words = List[Float32](length=held, fill=Float32(0.0))
    for i in range(n):  # native data loop (the rows, so that a column's rows ascend)
        for q in range(Int(row_starts[i]), Int(row_starts[i + 1])):  # native data loop (one row's entries)
            var at = Int(fill_at[Int(cols[q])])
            col_rows[at] = Int64(i)
            col_words[at] = words[q]
            fill_at[Int(cols[q])] += 1
    var rs = _il(row_starts)
    var rc = _il(cols)
    var rw = _fl(words)
    var cs = _il(col_starts)
    var cr = _il(col_rows)
    var cw = _fl(col_words)
    var tasks = _tasks(n, (held // n + 1) * (held // n + 1) + n)
    var chunk = host_predict_chunk(n, tasks)

    def rows(t: Int) {imm dst, imm n, imm rs, imm rc, imm rw, imm cs, imm cr, imm cw, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
            var row = dst + i * n
            for p in range(Int(cs[i]), Int(cs[i + 1])):  # native data loop (column i of L, rows ascending)
                var k = Int(cr[p])
                var left = cw[p]
                for q in range(Int(rs[k]), Int(rs[k + 1])):  # native data loop (row k of L)
                    var j = Int(rc[q])
                    row[j] = identical_mul_add(left, rw[q], row[j])

    host_parallelize(rows, tasks)
    if unit_diagonal:
        var root = List[Float32](length=n, fill=Float32(0.0))
        for i in range(n):  # native data loop (the diagonal)
            root[i] = identical_div(Float32(1.0), identical_sqrt(dst[i * n + i]))
        var dp = _fl(root)

        def scale(t: Int) {imm dst, imm n, imm dp, imm chunk}:
            for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
                for j in range(n):  # native data loop (one row)
                    dst[i * n + j] = identical_mul(dst[i * n + j], identical_mul(dp[i], dp[j]))
                dst[i * n + i] = Float32(1.0)

        host_parallelize(scale, tasks)
        _ = len(root)
    _ = len(row_starts) + len(cols) + len(words) + len(col_starts) + len(col_rows) + len(col_words)


# ---------------------------------------------------------------- regression, sparse codes


def ds_regression(x: DsF, y: DsF, coef: DsF, n: Int, d: Int, informative: Int, targets: Int, bias: Float32,
                  rank: Int, tail: Float32, noise: Float32, shuffle: Bool, seed: UInt64) raises:
    """make_regression: X normal (rank < 1) or of low rank, coefficients 100 u on the first `informative` features,
    y = X w + bias + noise z; the rows and the features permuted. `coef` holds d x targets words."""
    var order = _order(n, shuffle, ds_stream(seed, _P_ROWS))
    var features = _order(d, shuffle, ds_stream(seed, _P_COLS))
    var truth = List[Float32](length=d * targets, fill=Float32(0.0))
    rs_fill_host(_fl(truth), informative * targets, ds_stream(seed, _P_COEF), 0, RS_UNIFORM, Float32(0.0),
                 Float32(100.0))
    var base = List[Float32]()
    var given = rank > 0
    if given:
        base = List[Float32](length=n * d, fill=Float32(0.0))
        ds_low_rank(_fl(base), n, d, rank, tail, seed)
    var op = _il(order)
    var fp = _il(features)
    var wp = _fl(truth)
    var bp = _fl(base)
    var draws = ds_stream(seed, _P_X)
    var errors = ds_stream(seed, _P_NOISE)
    var tasks = _tasks(n, 32 * d + informative * targets)
    var chunk = host_predict_chunk(n, tasks)

    def rows(t: Int) {imm x, imm y, imm n, imm d, imm informative, imm targets, imm bias, imm noise, imm given,
                      imm op, imm fp, imm wp, imm bp, imm draws, imm errors, imm chunk}:
        var row = List[Float32](length=d, fill=Float32(0.0))
        for r in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
            var i = Int(op[r])
            for j in range(d):  # native data loop (one row's features)
                row[j] = bp[i * d + j] if given else rs_normal_at(draws, UInt64(i * d + j), Float32(0.0), Float32(1.0))
            for c in range(targets):  # native data loop (the targets)
                var total = Float32(0.0)
                for j in range(informative):  # native data loop (one product's terms)
                    total = identical_mul_add(row[j], wp[j * targets + c], total)
                total += bias
                if noise > Float32(0.0):
                    total += rs_normal_at(errors, UInt64(i * targets + c), Float32(0.0), noise)
                y[r * targets + c] = total
            for j in range(d):  # native data loop (one row's features, permuted)
                x[r * d + j] = row[Int(fp[j])]

    host_parallelize(rows, tasks)
    for j in range(d):  # native data loop (the coefficients in the features' order)
        for c in range(targets):  # small-loop(the targets)
            coef[j * targets + c] = truth[Int(features[j]) * targets + c]
    _ = len(order) + len(features) + len(truth) + len(base)


def ds_sparse_codes(data: DsF, atoms: DsF, codes: DsF, n: Int, components: Int, d: Int, nonzero: Int,
                    seed: UInt64) raises:
    """make_sparse_coded_signal: `components` normal atoms of unit length (components x d), one code a row with
    `nonzero` normal words at distinct places (n x components, zeros on entry), data = codes atoms."""
    rs_fill_host(atoms, components * d, ds_stream(seed, _P_COEF), 0, RS_NORMAL, Float32(0.0), Float32(1.0))
    var atom_tasks = _tasks(components, 4 * d)
    var atom_chunk = host_predict_chunk(components, atom_tasks)

    def unit(t: Int) {imm atoms, imm components, imm d, imm atom_chunk}:
        for k in range(t * atom_chunk, min((t + 1) * atom_chunk, components)):  # native data loop (this task's atoms)
            var squares = Float32(0.0)
            for j in range(d):  # native data loop (one atom)
                squares = identical_mul_add(atoms[k * d + j], atoms[k * d + j], squares)
            var length = identical_sqrt(squares)
            for j in range(d):  # native data loop (one atom)
                atoms[k * d + j] = identical_div(atoms[k * d + j], length)

    host_parallelize(unit, atom_tasks)
    var draws = ds_stream(seed, _P_X)
    var tasks = _tasks(n, nonzero * (d + 128))
    var chunk = host_predict_chunk(n, tasks)

    def rows(t: Int) {imm data, imm atoms, imm codes, imm n, imm components, imm d, imm nonzero, imm draws, imm seed,
                      imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
            var places = ds_stream(seed, _P_ROWS, i)
            var row = data + i * d
            for j in range(d):  # native data loop (one row)
                row[j] = Float32(0.0)
            for q in range(nonzero):  # native data loop (one row's nonzero words)
                var k = Int(rs_permutation_at(places, UInt64(components), UInt64(q)))
                var word = rs_normal_at(draws, UInt64(i * nonzero + q), Float32(0.0), Float32(1.0))
                codes[i * components + k] = word
                for j in range(d):  # native data loop (one atom)
                    row[j] = identical_mul_add(word, atoms[k * d + j], row[j])

    host_parallelize(rows, tasks)


# ---------------------------------------------------------------- classification


def ds_classification(x: DsF, y: DsI, n: Int, d: Int, informative: Int, redundant: Int, repeated: Int, classes: Int,
                      per_class: Int, starts: List[Int64], flip: Float32, sep: Float32, hypercube: Bool,
                      shift: List[Float32], scale: List[Float32], features: List[Int64], shuffle: Bool,
                      seed: UInt64) raises:
    """make_classification: clusters around the vertices of a cube, each stretched by its own random matrix; then the
    redundant (random combinations), repeated and useless features; labels replaced with probability `flip`; every
    feature (x + shift) scale; rows and features permuted. `starts` the clusters' first rows, `shift` / `scale` one
    word a feature (empty: drawn), `features` the output columns' own features."""
    var clusters = classes * per_class
    var mixed = informative + redundant
    var low = min(informative, 30)
    var corners = ds_stream(seed, _P_CORNERS)
    var bits = ds_stream(seed, _P_BITS)
    var centers = List[Float32](length=clusters * informative, fill=Float32(0.0))
    for k in range(clusters):  # driver-loop: over the clusters
        var vertex = Int(rs_permutation_at(corners, UInt64(1) << UInt64(low), UInt64(k)))
        for c in range(informative):  # small-loop(one center)
            var up: Bool
            if c < informative - low:
                up = rs_integer_at(bits, UInt64(k * (informative - low) + c), 0, 2) == 1
            else:
                up = ((vertex >> (informative - 1 - c)) & 1) == 1
            var word = sep if up else -sep
            if not hypercube:
                word = identical_mul(word, rs_uniform_at(corners, UInt64(1) << UInt64(32) | UInt64(k), Float32(0.0),
                                                         Float32(1.0)))
                word = identical_mul(word, rs_uniform_at(corners, UInt64(1) << UInt64(33) | UInt64(c), Float32(0.0),
                                                         Float32(1.0)))
            centers[k * informative + c] = word
    var maps = List[Float32](length=clusters * informative * informative, fill=Float32(0.0))
    rs_fill_host(_fl(maps), len(maps), ds_stream(seed, _P_MAPS), 0, RS_UNIFORM, Float32(-1.0), Float32(2.0))
    var mix = List[Float32](length=max(informative * redundant, 1), fill=Float32(0.0))
    rs_fill_host(_fl(mix), informative * redundant, ds_stream(seed, _P_MIX), 0, RS_UNIFORM, Float32(-1.0),
                 Float32(2.0))
    var copies = List[Int64](length=max(repeated, 1), fill=Int64(0))
    var copy_draws = ds_stream(seed, _P_REPEAT)
    for q in range(repeated):  # driver-loop: over the repeated features
        var u = rs_uniform_at(copy_draws, UInt64(q), Float32(0.0), Float32(1.0))
        copies[q] = Int64(Int(identical_mul_add(Float32(mixed - 1), u, Float32(0.5))))
    var shifts = shift.copy()
    if len(shifts) == 0:
        shifts = List[Float32](length=d, fill=Float32(0.0))
        rs_fill_host(_fl(shifts), d, ds_stream(seed, _P_SHIFT), 0, RS_UNIFORM, -sep, Float32(2.0) * sep)
    var scales = scale.copy()
    if len(scales) == 0:
        scales = List[Float32](length=d, fill=Float32(0.0))
        rs_fill_host(_fl(scales), d, ds_stream(seed, _P_SCALE), 0, RS_UNIFORM, Float32(1.0), Float32(100.0))
    var order = _order(n, shuffle, ds_stream(seed, _P_ROWS))
    var op = _il(order)
    var fp = _il(features)
    var gp = _il(starts)
    var cp = _fl(centers)
    var mp = _fl(maps)
    var bp = _fl(mix)
    var qp = _il(copies)
    var hp = _fl(shifts)
    var lp = _fl(scales)
    var draws = ds_stream(seed, _P_X)
    var flips = ds_stream(seed, _P_FLIP)
    var labels = ds_stream(seed, _P_LABEL)
    var tasks = _tasks(n, 32 * d + informative * mixed)
    var chunk = host_predict_chunk(n, tasks)

    def rows(t: Int) {imm x, imm y, imm n, imm d, imm informative, imm mixed, imm redundant, imm repeated, imm classes,
                      imm clusters, imm flip, imm op, imm fp, imm gp, imm cp, imm mp, imm bp, imm qp, imm hp, imm lp,
                      imm draws, imm flips, imm labels, imm chunk}:
        var row = List[Float32](length=d, fill=Float32(0.0))
        for r in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
            var i = Int(op[r])
            var k = _group(gp, clusters, i)
            var center = cp + k * informative
            var stretch = mp + k * informative * informative
            for c in range(informative):  # native data loop (the cluster's center)
                row[c] = center[c]
            for c in range(informative, mixed):  # native data loop (the redundant features)
                row[c] = Float32(0.0)
            for j in range(informative):  # native data loop (the row's normal words)
                var z = rs_normal_at(draws, UInt64(i * d + j), Float32(0.0), Float32(1.0))
                for c in range(informative):  # native data loop (one row of the cluster's matrix)
                    row[c] = identical_mul_add(z, stretch[j * informative + c], row[c])
            for j in range(informative):  # native data loop (the informative features)
                for c in range(redundant):  # native data loop (one row of the mixing matrix)
                    row[informative + c] = identical_mul_add(row[j], bp[j * redundant + c], row[informative + c])
            for q in range(repeated):  # native data loop (the repeated features)
                row[mixed + q] = row[Int(qp[q])]
            for j in range(mixed + repeated, d):  # native data loop (the useless features)
                row[j] = rs_normal_at(draws, UInt64(i * d + j), Float32(0.0), Float32(1.0))
            for j in range(d):  # native data loop (one row's features, moved, scaled and permuted)
                var from_feature = Int(fp[j])
                x[r * d + j] = identical_mul(row[from_feature] + hp[from_feature], lp[from_feature])
            var label = Int64(k % classes)
            if rs_uniform_at(flips, UInt64(i), Float32(0.0), Float32(1.0)) < flip:
                label = rs_integer_at(labels, UInt64(i), 0, UInt64(classes))
            y[r] = label

    host_parallelize(rows, tasks)
    _ = len(starts) + len(centers) + len(maps) + len(mix) + len(copies) + len(shifts) + len(scales) + len(order)
    _ = len(features)


def ds_feature_order(d: Int, shuffle: Bool, seed: UInt64) raises -> List[Int64]:
    """make_classification's permutation of the features."""
    return _order(d, shuffle, ds_stream(seed, _P_COLS))


def _label_count_law(expected: Int, classes: Int, least: Int) -> List[Float64]:
    """The cumulative law of a Poisson(expected) count given that it is in [least, classes] (scikit-learn draws until
    it is), not normalized: the masses relative to the largest, by the ratio of neighbours."""
    var mass = List[Float64](length=classes + 1, fill=0.0)
    var top = min(max(expected, least), classes)
    var mean = Float64(expected)
    mass[top] = 1.0
    for k in range(top, least, -1):  # small-loop(the label counts below the largest mass, once per call)
        mass[k - 1] = identical_mul64(mass[k], Float64(k)) / mean if expected > 0 else 0.0
    for k in range(top, classes):  # small-loop(the label counts above it)
        mass[k + 1] = identical_mul64(mass[k], mean) / Float64(k + 1)
    var total = Float64(0.0)
    for k in range(classes + 1):  # small-loop(the label counts)
        total += mass[k]
        mass[k] = total
    return mass^


def ds_multilabel(x: DsF, y: DsI, prior: DsF, word_law: DsF, n: Int, d: Int, classes: Int, expected: Int, length: Int,
                  unlabeled: Bool, seed: UInt64) raises:
    """make_multilabel_classification: a sample's label count is Poisson(expected) kept to 0 (or 1) .. classes, its
    labels are drawn one after the other without repetition by the class probabilities, its length is Poisson(length)
    kept positive, and its words are drawn from the mean word law of its labels (any word when it has none). `x` and
    `y` hold zeros on entry; `prior` (classes) and `word_law` (d x classes) are written."""
    rs_fill_host(prior, classes, ds_stream(seed, _P_COEF), 0, RS_UNIFORM, Float32(0.0), Float32(1.0))
    var total = Float32(0.0)
    for k in range(classes):  # driver-loop: over the classes
        total += prior[k]
    for k in range(classes):  # driver-loop: over the classes
        prior[k] = identical_div(prior[k], total)
    rs_fill_host(word_law, d * classes, ds_stream(seed, _P_MIX), 0, RS_UNIFORM, Float32(0.0), Float32(1.0))
    var sums = List[Float32](length=classes, fill=Float32(0.0))
    for j in range(d):  # native data loop (the word law's rows)
        for k in range(classes):  # native data loop (one row)
            sums[k] += word_law[j * classes + k]
    for j in range(d):  # native data loop (the word law's rows)
        for k in range(classes):  # native data loop (one row)
            word_law[j * classes + k] = identical_div(word_law[j * classes + k], sums[k])
    var counts = _label_count_law(expected, classes, 0 if unlabeled else 1)
    var count_law = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
    var length_words = rs_poisson_consts(Float32(length))
    var mean_length = Float32(length)
    var picks = ds_stream(seed, _P_LABEL)
    var tasks = _tasks(n, 64 * length + d * (expected + 1))
    var chunk = host_predict_chunk(n, tasks)

    def rows(t: Int) {imm x, imm y, imm prior, imm word_law, imm n, imm d, imm classes, imm count_law, imm length_words,
                      imm mean_length, imm picks, imm seed, imm chunk}:
        var law = List[Float32](length=d, fill=Float32(0.0))
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's samples)
            var at = UInt64(i) * UInt64(classes + 1)
            var u = identical_mul64(Float64(rs_uniform_at(picks, at, Float32(0.0), Float32(1.0))), count_law[classes])
            var size = 0
            while size < classes and count_law[size] <= u:  # small-loop(the label counts)
                size += 1
            var left = Float32(1.0)
            for q in range(size):  # native data loop (the sample's labels)
                var aim = rs_uniform_at(picks, at + UInt64(q + 1), Float32(0.0), left)
                var chosen = -1
                var passed = Float32(0.0)
                for k in range(classes):  # native data loop (the classes not drawn yet)
                    if y[i * classes + k] != 0:
                        continue
                    chosen = k
                    passed += prior[k]
                    if aim < passed:
                        break
                y[i * classes + chosen] = 1
                left = Float32(0.0)
                for k in range(classes):  # native data loop (what the classes left weigh)
                    if y[i * classes + k] == 0:
                        left += prior[k]
            var lengths = ds_stream(seed, _P_LENGTH, i)
            var words = 0
            var attempt = UInt64(0)
            while words == 0:  # a length of 0 is drawn again: probability exp(-length) at most 0.37 each time
                words = Int(rs_poisson_at(lengths, attempt, mean_length, length_words))
                attempt += 1
            var draws = ds_stream(seed, _P_WORDS, i)
            var row = x + i * d
            if size == 0:
                for q in range(words):  # native data loop (the sample's words)
                    row[Int(rs_integer_at(draws, UInt64(q), 0, UInt64(d)))] += Float32(1.0)
                continue
            var passed = Float32(0.0)
            for j in range(d):  # native data loop (the cumulative word law of the sample's labels)
                for k in range(classes):  # native data loop (the sample's labels)
                    if y[i * classes + k] != 0:
                        passed += word_law[j * classes + k]
                law[j] = passed
            for q in range(words):  # native data loop (the sample's words)
                var aim = rs_uniform_at(draws, UInt64(q), Float32(0.0), passed)
                var low = 0
                var high = d - 1
                while low < high:  # bisection of the cumulative law: the first word at or past `aim`
                    var middle = (low + high) // 2
                    if law[middle] < aim:
                        low = middle + 1
                    else:
                        high = middle
                row[low] += Float32(1.0)

    host_parallelize(rows, tasks)
    _ = len(counts)


def ds_quantiles(x: DsF, y: DsI, n: Int, d: Int, classes: Int, mean: List[Float32], cov: Float32, shuffle: Bool,
                 seed: UInt64) raises:
    """make_gaussian_quantiles: normal rows sorted by their squared distance from the mean (ties by the draw's own
    number); class k is the k-th run of n // classes of them, the last class taking the rest."""
    var draws = ds_stream(seed, _P_X)
    var keys = List[UInt64](length=n, fill=UInt64(0))
    var kp = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(keys.unsafe_ptr()))
    var tasks = _tasks(n, 32 * d)
    var chunk = host_predict_chunk(n, tasks)

    def distances(t: Int) {imm kp, imm n, imm d, imm draws, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
            var squares = Float32(0.0)
            for j in range(d):  # native data loop (one row's features)
                var z = rs_normal_at(draws, UInt64(i * d + j), Float32(0.0), Float32(1.0))
                squares = identical_mul_add(z, z, squares)
            # squares >= 0: its bits order as the value does
            kp[i] = (bitcast[DType.uint32](squares).cast[DType.uint64]() << 32) | UInt64(i)

    host_parallelize(distances, tasks)
    sort(keys)
    var order = _order(n, shuffle, ds_stream(seed, _P_ROWS))
    var op = _il(order)
    var mp = _fl(mean)
    var std = identical_sqrt(cov)
    var step = n // classes

    def rows(t: Int) {imm x, imm y, imm kp, imm op, imm mp, imm std, imm step, imm n, imm d, imm classes, imm draws,
                      imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
            var place = Int(op[r])
            var i = Int(kp[place] & UInt64(0xFFFFFFFF))
            for j in range(d):  # native data loop (one row's features)
                x[r * d + j] = rs_normal_at(draws, UInt64(i * d + j), mp[j], std)
            y[r] = Int64(min(place // step, classes - 1))

    host_parallelize(rows, tasks)
    _ = len(keys) + len(order) + len(mean)


# ---------------------------------------------------------------- biclusters


def _multinomial(total: Int, groups: Int, s: RandStream) -> List[Int]:
    """The sizes of `groups` equally likely groups of `total`: each is binomial of what is left."""
    var sizes = List[Int](length=groups, fill=0)
    var left = total
    for k in range(groups - 1):  # driver-loop: over the groups
        var taken = Int(rs_binomial_at(s, UInt64(k), Int64(left), identical_div(Float32(1.0), Float32(groups - k))))
        sizes[k] = taken
        left -= taken
    sizes[groups - 1] = left
    return sizes^


def _axis_labels(total: Int, groups: Int, shuffle: Bool, sizes: RandStream, places: RandStream) raises -> List[Int64]:
    """The group of each output row (or column): the groups' runs in order, then permuted."""
    var starts = ds_starts(_multinomial(total, groups, sizes))
    var order = _order(total, shuffle, places)
    var labels = List[Int64](length=total, fill=Int64(0))
    var sp = _il(starts)
    for r in range(total):  # native data loop (one axis)
        labels[r] = Int64(_group(sp, groups, Int(order[r])))
    _ = len(starts)
    return labels^


def ds_biclusters(x: DsF, rows_of: DsB, cols_of: DsB, n: Int, d: Int, row_groups: Int, col_groups: Int,
                  checkerboard: Bool, noise: Float32, low: Float32, high: Float32, shuffle: Bool, seed: UInt64) raises:
    """make_biclusters (a value on each diagonal block, 0 elsewhere) and make_checkerboard (a value on every block):
    the data, and one 0 / 1 row per bicluster over the rows and over the columns."""
    var row_labels = _axis_labels(n, row_groups, shuffle, ds_stream(seed, _P_ROW_SIZES), ds_stream(seed, _P_ROWS))
    var col_labels = _axis_labels(d, col_groups, shuffle, ds_stream(seed, _P_COL_SIZES), ds_stream(seed, _P_COLS))
    var rp = _il(row_labels)
    var cp = _il(col_labels)
    var values = ds_stream(seed, _P_CENTERS)
    var errors = ds_stream(seed, _P_NOISE)
    var span = high - low
    var tasks = _tasks(n, 32 * d)
    var chunk = host_predict_chunk(n, tasks)

    def rows(t: Int) {imm x, imm n, imm d, imm rp, imm cp, imm col_groups, imm checkerboard, imm noise, imm low,
                      imm span, imm values, imm errors, imm chunk}:
        # the values of one row's blocks, read once for the rows of one group
        var held = List[Float32](length=col_groups, fill=Float32(0.0))
        var held_group = -1
        for r in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (this task's rows)
            var a = Int(rp[r])
            if a != held_group:
                for b in range(col_groups):  # small-loop(the column groups)
                    if checkerboard:
                        held[b] = rs_uniform_at(values, UInt64(a * col_groups + b), low, span)
                    else:
                        held[b] = rs_uniform_at(values, UInt64(a), low, span) if a == b else Float32(0.0)
                held_group = a
            for j in range(d):  # native data loop (one row)
                var word = held[Int(cp[j])]
                if noise > Float32(0.0):
                    word += rs_normal_at(errors, UInt64(r * d + j), Float32(0.0), noise)
                x[r * d + j] = word

    host_parallelize(rows, tasks)
    var count = row_groups * col_groups if checkerboard else row_groups
    for c in range(count):  # driver-loop: over the biclusters
        var a = c // col_groups if checkerboard else c
        var b = c % col_groups if checkerboard else c
        for r in range(n):  # native data loop (one indicator row)
            rows_of[c * n + r] = UInt8(1) if Int(row_labels[r]) == a else UInt8(0)
        for j in range(d):  # native data loop (one indicator row)
            cols_of[c * d + j] = UInt8(1) if Int(col_labels[j]) == b else UInt8(0)
    _ = len(row_labels) + len(col_labels)
