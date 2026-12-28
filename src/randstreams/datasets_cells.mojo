# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CELLS OF THE SAMPLE GENERATORS (audit w743a, 2026-12-23; scikit-learn 1.9.1
sklearn/datasets/_samples_generator.py): every word a generator writes, as a function of its own place (r, j). One body:
a GPU runs one thread a cell (randstreams/datasets_device.mojo), the host column the same cells across its cores
(randstreams/datasets_host.mojo), so the columns agree bit for bit. The order of the launches is
randstreams/datasets_run.mojo's. No launch, no allocation, no float64 (Metal has none).

THE DRAWS are the library's one counter-based stream (randstreams/stream.mojo): draw i of a purpose is a pure function
of (random_state, purpose, i), so a cell computes its own draws and a shuffle is a permutation of the row numbers read
before the row is made. The laws are scikit-learn's; the numbers are not NumPy's. Every product, quotient, sum and
function goes through checks/numerics.mojo's seams and `ftz`.

A cell reads its launch's sizes in `DsArgs` (named where `ds_cell` hands them on) and the column's words: `x`, `y`, `z`
the float32 answers, `l` the int64 one, `w` and `v` the float32 and int64 work words (tables, permutations, sums)."""
from std.memory import bitcast
from astro.math import as_atan
from checks.numerics import (
    ftz, identical_cos, identical_div, identical_exp, identical_mul, identical_mul_add, identical_sin, identical_sqrt,
)
from randstreams.stream import (
    RandStream, rs_integer_at, rs_normal_at, rs_permutation_walk, rs_poisson_at, rs_stream, rs_uniform_at,
)

comptime DsF = MutPointer[Float32, MutUntrackedOrigin]
comptime DsI = MutPointer[Int64, MutUntrackedOrigin]

#: THE STREAM IDS: bits 48 .. 63 this family's tag, 40 .. 47 the purpose, 0 .. 39 a row (0 for a whole-array draw)
comptime _TAG: UInt64 = UInt64(0x6473) << 48
comptime DS_P_X = 1
comptime DS_P_NOISE = 2
comptime DS_P_ROWS = 3
comptime DS_P_COLS = 4
comptime DS_P_CENTERS = 5
comptime DS_P_CORNERS = 6
comptime DS_P_BITS = 7
comptime DS_P_MAPS = 8
comptime DS_P_MIX = 9
comptime DS_P_REPEAT = 10
comptime DS_P_FLIP = 11
comptime DS_P_LABEL = 12
comptime DS_P_SHIFT = 13
comptime DS_P_SCALE = 14
comptime DS_P_COEF = 15
comptime DS_P_LEFT = 16
comptime DS_P_RIGHT = 17
comptime DS_P_SPREAD = 18
comptime DS_P_LENGTH = 19
comptime DS_P_WORDS = 20
comptime DS_P_ROW_SIZES = 21
comptime DS_P_COL_SIZES = 22
comptime DS_P_AIMS = 23

comptime _PI = 3.141592653589793


@always_inline
def ds_stream(seed: UInt64, purpose: Int, row: Int = 0) -> RandStream:
    return rs_stream(seed, _TAG | (UInt64(purpose) << 40) | UInt64(row))


@fieldwise_init
struct DsArgs(ImplicitlyCopyable, Movable):
    """The scalars of one launch: the seed, eight sizes or places, three numbers. Which is which: `ds_cell`."""
    var seed: UInt64
    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    var i4: Int
    var i5: Int
    var i6: Int
    var i7: Int
    var f0: Float32
    var f1: Float32
    var f2: Float32


def ds_args(seed: UInt64, i0: Int = 0, i1: Int = 0, i2: Int = 0, i3: Int = 0, i4: Int = 0, i5: Int = 0, i6: Int = 0,
            i7: Int = 0, f0: Float32 = 0.0, f1: Float32 = 0.0, f2: Float32 = 0.0) -> DsArgs:
    return DsArgs(seed, i0, i1, i2, i3, i4, i5, i6, i7, f0, f1, f2)


# ---------------------------------------------------------------- the flushed operations


@always_inline
def _m(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(a, b))


@always_inline
def _fma(a: Float32, b: Float32, c: Float32) -> Float32:
    return ftz(identical_mul_add(a, b, c))


@always_inline
def _d(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


@always_inline
def _a(a: Float32, b: Float32) -> Float32:
    return ftz(a + b)


@always_inline
def _s(a: Float32, b: Float32) -> Float32:
    return ftz(a - b)


# ---------------------------------------------------------------- shared by the generators


@always_inline
def ds_placed(seed: UInt64, purpose: Int, n: Int, half: Int, r: Int) -> Int:
    """The generated row (or column) that output place r shows: r itself with `half` 0 (no shuffle), else element r of
    the stream's permutation of [0, n) (`half`: rs_permutation_half(n))."""
    if half == 0:
        return r
    return Int(rs_permutation_walk(ds_stream(seed, purpose), UInt64(n), half, UInt64(r)))


@always_inline
def ds_group(starts: DsI, count: Int, row: Int) -> Int:
    """The group that holds `row`: the last whose first row is not past it (empty groups are stepped over)."""
    var low = 0
    var high = count
    while high - low > 1:  # bisection of the groups
        var middle = (low + high) // 2
        if starts[unsafe_offset=middle] <= Int64(row):
            low = middle
        else:
            high = middle
    return low


# ---------------------------------------------------------------- blobs, circles, moons


@always_inline
def ds_blob_label(r: Int, seed: UInt64, n: Int, half: Int, groups: Int, order_at: Int, l: DsI, v: DsI):
    """A sample's generated row, and its blob. `v`: the blobs' first rows at 0."""
    var i = ds_placed(seed, DS_P_ROWS, n, half, r)
    v[unsafe_offset=order_at + r] = Int64(i)
    l[unsafe_offset=r] = Int64(ds_group(v, groups, i))


@always_inline
def ds_blob_word(r: Int, j: Int, seed: UInt64, d: Int, groups: Int, order_at: Int, x: DsF, l: DsI, w: DsF, v: DsI):
    """Feature j of a sample of blob k: centers[k, j] + stds[k] z. `w`: the centers, then the spreads."""
    var k = Int(l[unsafe_offset=r])
    x[unsafe_offset=r * d + j] = rs_normal_at(ds_stream(seed, DS_P_X), UInt64(Int(v[unsafe_offset=order_at + r]) * d + j), w[unsafe_offset=k * d + j],
                                w[unsafe_offset=groups * d + k])


@always_inline
def ds_ring_point(r: Int, seed: UInt64, n: Int, outer: Int, half: Int, moons: Bool, factor: Float32, noise: Float32,
                  x: DsF, l: DsI):
    """make_circles (two whole circles, the end point left out, the inner one times `factor`) and make_moons (two half
    circles with both ends, the second one 1 - cos, 1 - sin - 1/2). The angle is counted in quarter turns: a whole number
    of them and a rest below one, both from integers, so the points on the axes are exact."""
    var i = ds_placed(seed, DS_P_ROWS, n, half, r)
    var second = i >= outer
    var at = i - outer if second else i
    var count = n - outer if second else outer
    var parts = max(count - 1, 1) if moons else count
    var steps = 2 * at if moons else 4 * at
    var quarter = steps // parts
    var angle = _m(_d(Float32(steps - quarter * parts), Float32(parts)), Float32(0.5 * _PI))
    var c = ftz(identical_cos(angle))
    var s = ftz(identical_sin(angle))
    var a = c
    var b = s
    if quarter == 1:
        a = _s(Float32(0.0), s)
        b = c
    elif quarter == 2:
        a = _s(Float32(0.0), c)
        b = _s(Float32(0.0), s)
    elif quarter == 3:
        a = s
        b = _s(Float32(0.0), c)
    if second:
        if moons:
            a = _s(Float32(1.0), a)
            b = _s(_s(Float32(1.0), b), Float32(0.5))
        else:
            a = _m(a, factor)
            b = _m(b, factor)
    if noise > Float32(0.0):
        var errors = ds_stream(seed, DS_P_NOISE)
        a = _a(a, rs_normal_at(errors, UInt64(2 * r), Float32(0.0), noise))
        b = _a(b, rs_normal_at(errors, UInt64(2 * r + 1), Float32(0.0), noise))
    x[unsafe_offset=2 * r] = a
    x[unsafe_offset=2 * r + 1] = b
    l[unsafe_offset=r] = Int64(1) if second else Int64(0)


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
def ds_formula_word[KIND: Int](r: Int, j: Int, seed: UInt64, d: Int, x: DsF):
    """Feature j of a row: normal, or uniform on [0, 1) (make_friedman2 and 3 stretch columns 0, 1 and 3)."""
    var draws = ds_stream(seed, DS_P_X)
    var at = UInt64(r * d + j)
    comptime if KIND == DS_HASTIE or KIND == DS_UNCORRELATED:
        x[unsafe_offset=r * d + j] = rs_normal_at(draws, at, Float32(0.0), Float32(1.0))
    else:
        var u = rs_uniform_at(draws, at, Float32(0.0), Float32(1.0))
        comptime if KIND != DS_FRIEDMAN1:
            if j == 0:
                u = _m(u, Float32(100.0))
            elif j == 1:
                u = _fma(u, Float32(520.0 * _PI), Float32(40.0 * _PI))
            elif j == 3:
                u = _fma(u, Float32(10.0), Float32(1.0))
        x[unsafe_offset=r * d + j] = u


@always_inline
def ds_formula_target[KIND: Int](r: Int, seed: UInt64, d: Int, noise: Float32, x: DsF, y: DsF):
    """The target of a row of `ds_formula_word`."""
    var row = x.unsafe_offset(r * d)
    var target: Float32
    comptime if KIND == DS_FRIEDMAN1:
        var c = _s(row[unsafe_offset=2], Float32(0.5))
        target = _m(Float32(10.0), ftz(identical_sin(_m(Float32(_PI), _m(row[unsafe_offset=0], row[unsafe_offset=1])))))
        target = _fma(Float32(20.0), _m(c, c), target)
        target = _fma(Float32(10.0), row[unsafe_offset=3], target)
        target = _fma(Float32(5.0), row[unsafe_offset=4], target)
    elif KIND == DS_HASTIE:
        var squares = Float32(0.0)
        for j in range(d):  # small-loop(the ten features)
            squares = _fma(row[unsafe_offset=j], row[unsafe_offset=j], squares)
        target = Float32(1.0) if squares > Float32(9.34) else Float32(-1.0)
    elif KIND == DS_UNCORRELATED:
        target = _fma(Float32(2.0), row[unsafe_offset=1], row[unsafe_offset=0])
        target = _fma(Float32(-2.0), row[unsafe_offset=2], target)
        target = _fma(Float32(-1.5), row[unsafe_offset=3], target)
    else:
        var b = _s(_m(row[unsafe_offset=1], row[unsafe_offset=2]), _d(Float32(1.0), _m(row[unsafe_offset=1], row[unsafe_offset=3])))
        comptime if KIND == DS_FRIEDMAN2:
            target = ftz(identical_sqrt(_fma(row[unsafe_offset=0], row[unsafe_offset=0], _m(b, b))))
        else:
            target = as_atan(_d(b, row[unsafe_offset=0]))
    comptime if KIND != DS_HASTIE:
        if noise > Float32(0.0):
            target = _a(target, rs_normal_at(ds_stream(seed, DS_P_NOISE), UInt64(r), Float32(0.0), noise))
    y[unsafe_offset=r] = target


@always_inline
def ds_surface_point[KIND: Int](r: Int, seed: UInt64, noise: Float32, x: DsF, y: DsF):
    """A point of the S curve or the swiss roll (with the hole: one of the eight cells around the middle one of a
    3 x 3 grid) and its position along the curve."""
    var draws = ds_stream(seed, DS_P_X)
    var first = UInt64(3 * r)
    var position: Float32
    var a: Float32
    var b: Float32
    var c: Float32
    comptime if KIND == DS_S_CURVE:
        position = _m(Float32(3.0 * _PI), rs_uniform_at(draws, first, Float32(-0.5), Float32(1.0)))
        a = ftz(identical_sin(position))
        b = rs_uniform_at(draws, first + 1, Float32(0.0), Float32(2.0))
        c = _s(ftz(identical_cos(position)), Float32(1.0))
        if position < Float32(0.0):  # numpy.sign(t) (cos t - 1)
            c = _s(Float32(0.0), c)
        elif position == Float32(0.0):
            c = Float32(0.0)
    else:
        comptime if KIND == DS_SWISS_ROLL:
            position = rs_uniform_at(draws, first, Float32(1.5 * _PI), Float32(3.0 * _PI))
            b = rs_uniform_at(draws, first + 1, Float32(0.0), Float32(21.0))
        else:
            var cell = Int(rs_integer_at(ds_stream(seed, DS_P_CORNERS), UInt64(r), 0, 8))
            if cell >= 4:
                cell += 1
            position = rs_uniform_at(draws, first, _m(Float32(_PI), Float32(1.5) + Float32(cell // 3)), Float32(_PI))
            b = rs_uniform_at(draws, first + 1, Float32(7 * (cell % 3)), Float32(7.0))
        a = _m(position, ftz(identical_cos(position)))
        c = _m(position, ftz(identical_sin(position)))
    if noise > Float32(0.0):
        var errors = ds_stream(seed, DS_P_NOISE)
        a = _a(a, rs_normal_at(errors, first, Float32(0.0), noise))
        b = _a(b, rs_normal_at(errors, first + 1, Float32(0.0), noise))
        c = _a(c, rs_normal_at(errors, first + 2, Float32(0.0), noise))
    x[unsafe_offset=3 * r] = a
    x[unsafe_offset=3 * r + 1] = b
    x[unsafe_offset=3 * r + 2] = c
    y[unsafe_offset=r] = position


# ---------------------------------------------------------------- matrices


@always_inline
def ds_singular_value(k: Int, rank: Int, tail: Float32) -> Float32:
    """make_low_rank_matrix's profile: (1 - tail) exp(-(k / rank)^2) + tail exp(-0.1 k / rank)."""
    var at = _d(Float32(k), Float32(rank))
    var bell = ftz(identical_exp(-_m(at, at)))
    var slow = ftz(identical_exp(_m(Float32(-0.1), at)))
    return _fma(_s(Float32(1.0), tail), bell, _m(tail, slow))


@always_inline
def ds_spd_root(r: Int, j: Int, seed: UInt64, n: Int, vectors_at: Int, root_at: Int, w: DsF):
    """Row r of the n x (n + 1) matrix G = [U diag(sqrt u) | U 1], u uniform on [0, 1): G G' is
    U (1 1' + diag(u)) U', scikit-learn's matrix (it adds 1 to every entry of diag(u), not to its diagonal alone)."""
    var vectors = w.unsafe_offset(vectors_at + r * n)
    var word: Float32
    if j < n:
        var u = rs_uniform_at(ds_stream(seed, DS_P_SPREAD), UInt64(j), Float32(0.0), Float32(1.0))
        word = _m(vectors[unsafe_offset=j], ftz(identical_sqrt(u)))
    else:
        word = Float32(0.0)
        for k in range(n):  # one row of U
            word = _a(word, vectors[unsafe_offset=k])
    w[unsafe_offset=root_at + r * (n + 1) + j] = word


@fieldwise_init
struct SparsePlan(ImplicitlyCopyable, Movable):
    """The work words of make_sparse_spd_matrix: `m` entries (the drawn places, then the diagonal). Side 0 lists the
    factor by rows, side 1 by columns: an entry's key, the entries' order by it, the first entry of each line, and in
    that order each entry's other index (`v`) and value (`w`)."""
    var n: Int
    var m: Int

    @always_inline
    def key(self, side: Int) -> Int:
        return side * self.m

    @always_inline
    def order(self, side: Int) -> Int:
        return (2 + side) * self.m

    @always_inline
    def other(self, side: Int) -> Int:
        return (4 + side) * self.m

    @always_inline
    def start(self, side: Int) -> Int:
        return 6 * self.m + side * (self.n + 1)

    @always_inline
    def rows(self) -> Int:
        return 6 * self.m + 2 * (self.n + 1)

    @always_inline
    def places(self) -> Int:
        return self.rows() + self.n

    @always_inline
    def longs(self) -> Int:
        return self.places() + self.n

    @always_inline
    def value(self, side: Int) -> Int:
        return side * self.m

    @always_inline
    def root(self) -> Int:
        return 2 * self.m

    @always_inline
    def floats(self) -> Int:
        return 2 * self.m + self.n


@always_inline
def ds_sparse_key(q: Int, seed: UInt64, p: SparsePlan, half: Int, v: DsI):
    """Entry q of the factor A = -I + the strictly lower ones of m - n distinct places of an n x n matrix: its place by
    rows and by columns, or n^2 (past every place) when its place is not below the diagonal."""
    var count = p.m - p.n
    var row = q - count
    var col = row
    if q < count:
        var place = Int(rs_permutation_walk(ds_stream(seed, DS_P_WORDS), UInt64(p.n * p.n), half, UInt64(q)))
        row = place // p.n
        col = place - row * p.n
    var kept = row >= col and (row > col or q >= count)
    v[unsafe_offset=p.key(0) + q] = Int64(row * p.n + col if kept else p.n * p.n)
    v[unsafe_offset=p.key(1) + q] = Int64(col * p.n + row if kept else p.n * p.n)


@always_inline
def ds_sparse_start(line: Int, side: Int, p: SparsePlan, v: DsI):
    """The first entry of row (side 0) or column (side 1) `line` in the sorted list; line n is the end."""
    var aim = Int64(line * p.n)
    var low = 0
    var high = p.m
    while low < high:  # bisection of the sorted keys
        var middle = (low + high) // 2
        if v[unsafe_offset=p.key(side) + Int(v[unsafe_offset=p.order(side) + middle])] < aim:
            low = middle + 1
        else:
            high = middle
    v[unsafe_offset=p.start(side) + line] = Int64(low)


@always_inline
def ds_sparse_entry(e: Int, side: Int, seed: UInt64, p: SparsePlan, low: Float32, span: Float32, w: DsF, v: DsI):
    """Sorted entry e: its column (side 0) or row (side 1) and its value."""
    var q = Int(v[unsafe_offset=p.order(side) + e])
    v[unsafe_offset=p.other(side) + e] = v[unsafe_offset=p.key(side) + q] % Int64(p.n)
    w[unsafe_offset=p.value(side) + e] = Float32(-1.0) if q >= p.m - p.n else rs_uniform_at(ds_stream(seed, DS_P_X), UInt64(q),
                                                                             low, span)


@always_inline
def ds_sparse_row(r: Int, p: SparsePlan, x: DsF, w: DsF, v: DsI):
    """Row r of P A A' P', P the permutation of the rows: for each entry (a, k) of A's row a, times column k of A. The
    terms of an entry are added in ascending k. The row holds zeros on entry."""
    var a = Int(v[unsafe_offset=p.rows() + r])
    for e in range(Int(v[unsafe_offset=p.start(0) + a]), Int(v[unsafe_offset=p.start(0) + a + 1])):  # row a of A
        var k = Int(v[unsafe_offset=p.other(0) + e])
        var left = w[unsafe_offset=p.value(0) + e]
        for f in range(Int(v[unsafe_offset=p.start(1) + k]), Int(v[unsafe_offset=p.start(1) + k + 1])):  # column k of A
            var at = r * p.n + Int(v[unsafe_offset=p.places() + Int(v[unsafe_offset=p.other(1) + f])])
            x[unsafe_offset=at] = _fma(left, w[unsafe_offset=p.value(1) + f], x[unsafe_offset=at])


@always_inline
def ds_sparse_unit(r: Int, j: Int, p: SparsePlan, x: DsF, w: DsF):
    """D X D with D = diag(X)^(-1/2) (read in `w`: X's diagonal is written here), the diagonal 1."""
    var at = r * p.n + j
    x[unsafe_offset=at] = Float32(1.0) if r == j else _m(x[unsafe_offset=at], _m(w[unsafe_offset=p.root() + r], w[unsafe_offset=p.root() + j]))


# ---------------------------------------------------------------- regression, sparse codes


@fieldwise_init
struct RegressionPlan(ImplicitlyCopyable, Movable):
    """The work words of make_regression: `w` the coefficients of the informative features (informative x targets), then
    the low-rank X and what makes it; `v` the rows' order, the features' order and its inverse."""
    var n: Int
    var d: Int
    var informative: Int
    var targets: Int

    @always_inline
    def base(self) -> Int:
        return self.informative * self.targets

    @always_inline
    def features(self) -> Int:
        return self.n

    @always_inline
    def places(self) -> Int:
        return self.n + self.d

    @always_inline
    def longs(self) -> Int:
        return self.n + 2 * self.d


@always_inline
def ds_regression_word(r: Int, j: Int, seed: UInt64, p: RegressionPlan, given: Bool, x: DsF, w: DsF, v: DsI):
    var at = Int(v[unsafe_offset=r]) * p.d + Int(v[unsafe_offset=p.features() + j])
    x[unsafe_offset=r * p.d + j] = w[unsafe_offset=p.base() + at] if given else rs_normal_at(ds_stream(seed, DS_P_X), UInt64(at), Float32(0.0),
                                                                 Float32(1.0))


@always_inline
def ds_regression_target(r: Int, t: Int, seed: UInt64, p: RegressionPlan, bias: Float32, noise: Float32, x: DsF,
                         y: DsF, w: DsF, v: DsI):
    """Target t of a sample: its informative features in their generated order times their coefficients, + bias."""
    var total = Float32(0.0)
    for f in range(p.informative):  # one product's terms
        total = _fma(x[unsafe_offset=r * p.d + Int(v[unsafe_offset=p.places() + f])], w[unsafe_offset=f * p.targets + t], total)
    total = _a(total, bias)
    if noise > Float32(0.0):
        total = _a(total, rs_normal_at(ds_stream(seed, DS_P_NOISE), UInt64(Int(v[unsafe_offset=r]) * p.targets + t), Float32(0.0),
                                       noise))
    y[unsafe_offset=r * p.targets + t] = total


@always_inline
def ds_regression_coef(r: Int, t: Int, p: RegressionPlan, z: DsF, w: DsF, v: DsI):
    var f = Int(v[unsafe_offset=p.features() + r])
    z[unsafe_offset=r * p.targets + t] = w[unsafe_offset=f * p.targets + t] if f < p.informative else Float32(0.0)


@always_inline
def ds_atom_length(k: Int, d: Int, z: DsF, w: DsF):
    var squares = Float32(0.0)
    for j in range(d):  # one atom
        squares = _fma(z[unsafe_offset=k * d + j], z[unsafe_offset=k * d + j], squares)
    w[unsafe_offset=k] = ftz(identical_sqrt(squares))


@always_inline
def ds_code_pick(r: Int, q: Int, seed: UInt64, n: Int, components: Int, nonzero: Int, half: Int, y: DsF, w: DsF,
                 v: DsI):
    """Nonzero word q of a sample's code: its atom (distinct ones) and its normal value, kept in `v` and, past the
    atoms' lengths, in `w` for the product, and written into the code, which holds zeros."""
    var k = Int(rs_permutation_walk(ds_stream(seed, DS_P_ROWS, r), UInt64(components), half, UInt64(q)))
    var word = rs_normal_at(ds_stream(seed, DS_P_X), UInt64(r * nonzero + q), Float32(0.0), Float32(1.0))
    v[unsafe_offset=r * nonzero + q] = Int64(k)
    w[unsafe_offset=components + r * nonzero + q] = word
    y[unsafe_offset=r * components + k] = word


@always_inline
def ds_code_data(r: Int, j: Int, d: Int, components: Int, nonzero: Int, x: DsF, z: DsF, w: DsF, v: DsI):
    """data = code x dictionary, over the code's nonzero words."""
    var total = Float32(0.0)
    for q in range(nonzero):  # one product's nonzero terms
        total = _fma(w[unsafe_offset=components + r * nonzero + q], z[unsafe_offset=Int(v[unsafe_offset=r * nonzero + q]) * d + j], total)
    x[unsafe_offset=r * d + j] = total


# ---------------------------------------------------------------- classification


@fieldwise_init
struct ClassPlan(ImplicitlyCopyable, Movable):
    """The work words of make_classification. `v`: the clusters' first rows, the features' order, the repeated features'
    sources, each sample's generated row and cluster. `w`: the clusters' centers and matrices, the redundant features'
    matrix, each feature's shift and scale, the normal words, the informative and redundant features."""
    var n: Int
    var d: Int
    var informative: Int
    var redundant: Int
    var repeated: Int
    var clusters: Int

    @always_inline
    def features(self) -> Int:
        return self.clusters + 1

    @always_inline
    def copies(self) -> Int:
        return self.features() + self.d

    @always_inline
    def order(self) -> Int:
        return self.copies() + self.repeated

    @always_inline
    def cluster(self) -> Int:
        return self.order() + self.n

    @always_inline
    def longs(self) -> Int:
        return self.cluster() + self.n

    @always_inline
    def mixed(self) -> Int:
        return self.informative + self.redundant

    @always_inline
    def maps(self) -> Int:
        return self.clusters * self.informative

    @always_inline
    def mix(self) -> Int:
        return self.maps() * (1 + self.informative)

    @always_inline
    def shift(self) -> Int:
        return self.mix() + self.informative * self.redundant

    @always_inline
    def scale(self) -> Int:
        return self.shift() + self.d

    @always_inline
    def normals(self) -> Int:
        return self.scale() + self.d

    @always_inline
    def base(self) -> Int:
        return self.normals() + self.n * self.informative

    @always_inline
    def floats(self) -> Int:
        return self.base() + self.n * self.mixed()


@always_inline
def ds_class_center(k: Int, c: Int, seed: UInt64, p: ClassPlan, half: Int, hypercube: Bool, sep: Float32, w: DsF):
    """Coordinate c of cluster k's center: a vertex of the cube of side 2 sep, distinct for each cluster (the last 30
    coordinates distinct, any before them drawn); without `hypercube` scaled by a draw a cluster and a draw a feature."""
    var low = min(p.informative, 30)
    var corners = ds_stream(seed, DS_P_CORNERS)
    var up: Bool
    if c < p.informative - low:
        up = rs_integer_at(ds_stream(seed, DS_P_BITS), UInt64(k * (p.informative - low) + c), 0, 2) == 1
    else:
        var vertex = Int(rs_permutation_walk(corners, UInt64(1) << UInt64(low), half, UInt64(k)))
        up = ((vertex >> (p.informative - 1 - c)) & 1) == 1
    var word = sep if up else -sep
    if not hypercube:
        word = _m(word, rs_uniform_at(corners, (UInt64(1) << UInt64(32)) | UInt64(k), Float32(0.0), Float32(1.0)))
        word = _m(word, rs_uniform_at(corners, (UInt64(1) << UInt64(33)) | UInt64(c), Float32(0.0), Float32(1.0)))
    w[unsafe_offset=k * p.informative + c] = word


@always_inline
def ds_class_copy(q: Int, seed: UInt64, p: ClassPlan, v: DsI):
    var u = rs_uniform_at(ds_stream(seed, DS_P_REPEAT), UInt64(q), Float32(0.0), Float32(1.0))
    v[unsafe_offset=p.copies() + q] = Int64(Int(_fma(Float32(p.mixed() - 1), u, Float32(0.5))))


@always_inline
def ds_class_label(r: Int, seed: UInt64, p: ClassPlan, classes: Int, half: Int, flip: Float32, l: DsI, v: DsI):
    """A sample's generated row, its cluster k, and its class k mod classes, replaced with probability `flip`."""
    var i = ds_placed(seed, DS_P_ROWS, p.n, half, r)
    var k = ds_group(v, p.clusters, i)
    v[unsafe_offset=p.order() + r] = Int64(i)
    v[unsafe_offset=p.cluster() + r] = Int64(k)
    var label = Int64(k % classes)
    if rs_uniform_at(ds_stream(seed, DS_P_FLIP), UInt64(i), Float32(0.0), Float32(1.0)) < flip:
        label = rs_integer_at(ds_stream(seed, DS_P_LABEL), UInt64(i), 0, UInt64(classes))
    l[unsafe_offset=r] = label


@always_inline
def ds_class_normal(r: Int, j: Int, seed: UInt64, p: ClassPlan, w: DsF, v: DsI):
    w[unsafe_offset=p.normals() + r * p.informative + j] = rs_normal_at(
        ds_stream(seed, DS_P_X), UInt64(Int(v[unsafe_offset=p.order() + r]) * p.d + j), Float32(0.0), Float32(1.0))


@always_inline
def ds_class_informative(r: Int, c: Int, p: ClassPlan, w: DsF, v: DsI):
    """The cluster's center plus the row's normal words times column c of the cluster's own matrix."""
    var k = Int(v[unsafe_offset=p.cluster() + r])
    var stretch = p.maps() + k * p.informative * p.informative + c
    var total = w[unsafe_offset=k * p.informative + c]
    for j in range(p.informative):  # one product's terms
        total = _fma(w[unsafe_offset=p.normals() + r * p.informative + j], w[unsafe_offset=stretch + j * p.informative], total)
    w[unsafe_offset=p.base() + r * p.mixed() + c] = total


@always_inline
def ds_class_redundant(r: Int, c: Int, p: ClassPlan, w: DsF):
    var row = p.base() + r * p.mixed()
    var total = Float32(0.0)
    for j in range(p.informative):  # one product's terms
        total = _fma(w[unsafe_offset=row + j], w[unsafe_offset=p.mix() + j * p.redundant + c], total)
    w[unsafe_offset=row + p.informative + c] = total


@always_inline
def ds_class_word(r: Int, j: Int, seed: UInt64, p: ClassPlan, x: DsF, w: DsF, v: DsI):
    """Column j of the answer: feature f of the row (informative or redundant, a copy of one, or a normal word), moved
    and scaled."""
    var f = Int(v[unsafe_offset=p.features() + j])
    var word: Float32
    if f < p.mixed():
        word = w[unsafe_offset=p.base() + r * p.mixed() + f]
    elif f < p.mixed() + p.repeated:
        word = w[unsafe_offset=p.base() + r * p.mixed() + Int(v[unsafe_offset=p.copies() + f - p.mixed()])]
    else:
        word = rs_normal_at(ds_stream(seed, DS_P_X), UInt64(Int(v[unsafe_offset=p.order() + r]) * p.d + f), Float32(0.0),
                            Float32(1.0))
    x[unsafe_offset=r * p.d + j] = _m(_a(word, w[unsafe_offset=p.shift() + f]), w[unsafe_offset=p.scale() + f])


# ---------------------------------------------------------------- multilabel


@fieldwise_init
struct LabelPlan(ImplicitlyCopyable, Movable):
    """The work words (`w`) of make_multilabel_classification: the class probabilities, the cumulative law of the label
    count (0 .. classes), the eight words of the length's Poisson law, the word law's column sums and each class'
    cumulative word law (classes x d)."""
    var d: Int
    var classes: Int

    @always_inline
    def counts(self) -> Int:
        return self.classes

    @always_inline
    def lengths(self) -> Int:
        return 2 * self.classes + 1

    @always_inline
    def sums(self) -> Int:
        return self.lengths() + 8

    @always_inline
    def words(self) -> Int:
        return self.sums() + self.classes

    @always_inline
    def floats(self) -> Int:
        return self.words() + self.classes * self.d


@always_inline
def ds_law_sum(k: Int, p: LabelPlan, z: DsF, w: DsF):
    var total = Float32(0.0)
    for j in range(p.d):  # one column of the word law
        total = _a(total, z[unsafe_offset=j * p.classes + k])
    w[unsafe_offset=p.sums() + k] = total


@always_inline
def ds_law_running(k: Int, p: LabelPlan, z: DsF, w: DsF):
    var total = Float32(0.0)
    for j in range(p.d):  # one column of the word law
        total = _a(total, z[unsafe_offset=j * p.classes + k])
        w[unsafe_offset=p.words() + k * p.d + j] = total


@always_inline
def ds_label_sample(r: Int, seed: UInt64, p: LabelPlan, length: Float32, x: DsF, l: DsI, w: DsF):
    """One sample. Its label count is drawn by the cumulative law; its labels one after the other without repetition by
    the class probabilities; its length is Poisson, drawn until it is positive; each word from the word law of one of
    its labels, every label as likely (scikit-learn draws from the labels' laws added up: each sums to 1, so the two are
    one law), any word when it has no label."""
    var labels = l.unsafe_offset(r * p.classes)
    var row = x.unsafe_offset(r * p.d)
    for k in range(p.classes):  # one row of the indicators
        labels[unsafe_offset=k] = Int64(0)
    for j in range(p.d):  # one row of the counts
        row[unsafe_offset=j] = Float32(0.0)
    var picks = ds_stream(seed, DS_P_LABEL)
    var at = UInt64(r) * UInt64(p.classes + 1)
    var u = rs_uniform_at(picks, at, Float32(0.0), Float32(1.0))
    var size = 0
    while size < p.classes and w[unsafe_offset=p.counts() + size] <= u:  # the label counts
        size += 1
    var left = Float32(1.0)
    for q in range(size):  # the sample's labels
        var aim = rs_uniform_at(picks, at + UInt64(q + 1), Float32(0.0), left)
        var chosen = -1
        var passed = Float32(0.0)
        for k in range(p.classes):  # the classes not drawn yet
            if labels[unsafe_offset=k] != 0:
                continue
            chosen = k
            passed = _a(passed, w[unsafe_offset=k])
            if aim < passed:
                break
        labels[unsafe_offset=chosen] = Int64(1)
        left = Float32(0.0)
        for k in range(p.classes):  # what the classes left weigh
            if labels[unsafe_offset=k] == 0:
                left = _a(left, w[unsafe_offset=k])
    var lengths = ds_stream(seed, DS_P_LENGTH, r)
    var law = SIMD[DType.float32, 8](
        w[unsafe_offset=p.lengths()], w[unsafe_offset=p.lengths() + 1], w[unsafe_offset=p.lengths() + 2], w[unsafe_offset=p.lengths() + 3], w[unsafe_offset=p.lengths() + 4],
        w[unsafe_offset=p.lengths() + 5], w[unsafe_offset=p.lengths() + 6], w[unsafe_offset=p.lengths() + 7])
    var words = 0
    var attempt = UInt64(0)
    while words == 0:  # a length of 0 is drawn again: probability exp(-length), at most 0.37 each time
        words = Int(rs_poisson_at(lengths, attempt, length, law))
        attempt += 1
    var draws = ds_stream(seed, DS_P_WORDS, r)
    var aims = ds_stream(seed, DS_P_AIMS, r)
    for q in range(words):  # the sample's words
        if size == 0:
            var word = Int(rs_integer_at(draws, UInt64(q), 0, UInt64(p.d)))
            row[unsafe_offset=word] = _a(row[unsafe_offset=word], Float32(1.0))
            continue
        var skip = Int(rs_integer_at(draws, UInt64(q), 0, UInt64(size)))
        var label = 0
        for k in range(p.classes):  # the sample's label number `skip`
            if labels[unsafe_offset=k] != 0:
                if skip == 0:
                    label = k
                    break
                skip -= 1
        var running = w.unsafe_offset(p.words() + label * p.d)
        var aim = rs_uniform_at(aims, UInt64(q), Float32(0.0), running[unsafe_offset=p.d - 1])
        var low = 0
        var high = p.d - 1
        while low < high:  # bisection of the cumulative law: the first word past `aim`
            var middle = (low + high) // 2
            if running[unsafe_offset=middle] <= aim:
                low = middle + 1
            else:
                high = middle
        row[unsafe_offset=low] = _a(row[unsafe_offset=low], Float32(1.0))


# ---------------------------------------------------------------- nested normal shells


@always_inline
def ds_shell_key(r: Int, seed: UInt64, d: Int, v: DsI):
    """A drawn row's squared distance from the mean, in units of the variance; it is not negative, so its bits order as
    it does."""
    var draws = ds_stream(seed, DS_P_X)
    var squares = Float32(0.0)
    for j in range(d):  # one row's features
        var z = rs_normal_at(draws, UInt64(r * d + j), Float32(0.0), Float32(1.0))
        squares = _fma(z, z, squares)
    v[unsafe_offset=r] = bitcast[DType.uint32](squares).cast[DType.int64]()


@always_inline
def ds_shell_label(r: Int, seed: UInt64, n: Int, half: Int, step: Int, classes: Int, l: DsI, v: DsI):
    """The place of an output row among the rows sorted by distance: its class is the run of `step` places it is in, the
    last class taking the rest; the drawn row there is kept for the features. `v`: keys, sorted order, drawn rows."""
    var place = ds_placed(seed, DS_P_ROWS, n, half, r)
    v[unsafe_offset=2 * n + r] = v[unsafe_offset=n + place]
    l[unsafe_offset=r] = Int64(min(place // step, classes - 1))


# ---------------------------------------------------------------- biclusters


@always_inline
def ds_block_word(r: Int, j: Int, seed: UInt64, d: Int, col_groups: Int, checkerboard: Bool, rows_at: Int, cols_at: Int,
                  noise: Float32, x: DsF, w: DsF, v: DsI):
    """The value of the block an entry is in (make_checkerboard: one a pair of groups; make_biclusters: one on each
    diagonal block, 0 elsewhere), plus noise."""
    var a = Int(v[unsafe_offset=rows_at + r])
    var b = Int(v[unsafe_offset=cols_at + j])
    var word: Float32
    if checkerboard:
        word = w[unsafe_offset=a * col_groups + b]
    else:
        word = w[unsafe_offset=a] if a == b else Float32(0.0)
    if noise > Float32(0.0):
        word = _a(word, rs_normal_at(ds_stream(seed, DS_P_NOISE), UInt64(r * d + j), Float32(0.0), noise))
    x[unsafe_offset=r * d + j] = word


@always_inline
def ds_member(c: Int, r: Int, labels: DsI, apart: Int, groups: Int) -> UInt8:
    """Whether output row (or column) r is in bicluster c: its group is (c // apart) % groups."""
    return UInt8(1) if Int(labels[unsafe_offset=r]) == (c // apart) % groups else UInt8(0)


# ---------------------------------------------------------------- the launches

comptime DS_CELL_NORMAL = 0
comptime DS_CELL_UNIFORM = 1
comptime DS_CELL_PLACED = 2
comptime DS_CELL_INVERSE = 3
comptime DS_CELL_CLEAR_X = 4
comptime DS_CELL_CLEAR_Y = 5
comptime DS_CELL_NORMAL_Z = 6
comptime DS_CELL_UNIFORM_Z = 7
comptime DS_CELL_GROUP = 8
comptime DS_CELL_SCALE = 9
comptime DS_CELL_BLOB_LABEL = 10
comptime DS_CELL_BLOB_WORD = 11
comptime DS_CELL_RING = 12
comptime DS_CELL_SPD_ROOT = 13
comptime DS_CELL_SPARSE_KEY = 14
comptime DS_CELL_SPARSE_START = 15
comptime DS_CELL_SPARSE_ENTRY = 16
comptime DS_CELL_SPARSE_ROW = 17
comptime DS_CELL_SPARSE_ROOT = 18
comptime DS_CELL_SPARSE_UNIT = 19
comptime DS_CELL_REGRESSION_WORD = 20
comptime DS_CELL_REGRESSION_TARGET = 21
comptime DS_CELL_REGRESSION_COEF = 22
comptime DS_CELL_ATOM_LENGTH = 23
comptime DS_CELL_ATOM_UNIT = 24
comptime DS_CELL_CODE_PICK = 25
comptime DS_CELL_CODE_DATA = 26
comptime DS_CELL_CLASS_CENTER = 27
comptime DS_CELL_CLASS_COPY = 28
comptime DS_CELL_CLASS_LABEL = 29
comptime DS_CELL_CLASS_NORMAL = 30
comptime DS_CELL_CLASS_INFORMATIVE = 31
comptime DS_CELL_CLASS_REDUNDANT = 32
comptime DS_CELL_CLASS_WORD = 33
comptime DS_CELL_LAW_SUM = 34
comptime DS_CELL_LAW_UNIT = 35
comptime DS_CELL_LAW_RUNNING = 36
comptime DS_CELL_LABEL_SAMPLE = 37
comptime DS_CELL_SHELL_KEY = 38
comptime DS_CELL_SHELL_LABEL = 39
comptime DS_CELL_SHELL_WORD = 40
comptime DS_CELL_BLOCK_WORD = 41
comptime DS_CELL_MIRROR = 42
#: + the kind of a closed-form generator (DS_FRIEDMAN1 .. DS_SWISS_HOLE)
comptime DS_CELL_FORMULA_WORD = 48
comptime DS_CELL_FORMULA_TARGET = 56
comptime DS_CELL_SURFACE = 64


@always_inline
def ds_cell[CELL: Int](r: Int, j: Int, a: DsArgs, x: DsF, y: DsF, z: DsF, l: DsI, w: DsF, v: DsI):
    """Cell (r, j) of the launch CELL, a compile-time choice."""
    comptime if CELL == DS_CELL_NORMAL:  # i0 the first word, i1 the columns, i2 the purpose
        w[unsafe_offset=a.i0 + r * a.i1 + j] = rs_normal_at(ds_stream(a.seed, a.i2), UInt64(r * a.i1 + j), a.f0, a.f1)
    elif CELL == DS_CELL_UNIFORM:  # i0 the first word, i1 the columns, i2 the purpose; f0 the least, f1 the width
        w[unsafe_offset=a.i0 + r * a.i1 + j] = rs_uniform_at(ds_stream(a.seed, a.i2), UInt64(r * a.i1 + j), a.f0, a.f1)
    elif CELL == DS_CELL_PLACED:  # i0 the first word, i1 the count, i2 the purpose, i3 the permutation's half
        v[unsafe_offset=a.i0 + r] = Int64(ds_placed(a.seed, a.i2, a.i1, a.i3, r))
    elif CELL == DS_CELL_INVERSE:  # i0 the permutation, i1 its inverse
        v[unsafe_offset=a.i1 + Int(v[unsafe_offset=a.i0 + r])] = Int64(r)
    elif CELL == DS_CELL_CLEAR_X:  # i0 the columns
        x[unsafe_offset=r * a.i0 + j] = Float32(0.0)
    elif CELL == DS_CELL_CLEAR_Y:  # i0 the columns
        y[unsafe_offset=r * a.i0 + j] = Float32(0.0)
    elif CELL == DS_CELL_NORMAL_Z:  # i0 the columns, i1 the purpose
        z[unsafe_offset=r * a.i0 + j] = rs_normal_at(ds_stream(a.seed, a.i1), UInt64(r * a.i0 + j), Float32(0.0), Float32(1.0))
    elif CELL == DS_CELL_UNIFORM_Z:  # i0 the columns, i1 the purpose
        z[unsafe_offset=r * a.i0 + j] = rs_uniform_at(ds_stream(a.seed, a.i1), UInt64(r * a.i0 + j), Float32(0.0), Float32(1.0))
    elif CELL == DS_CELL_GROUP:  # i0 the first word, i1 the count, i2 the purpose, i3 the half, i4 the starts, i5 groups
        v[unsafe_offset=a.i0 + r] = Int64(ds_group(v.unsafe_offset(a.i4), a.i5, ds_placed(a.seed, a.i2, a.i1, a.i3, r)))
    elif CELL == DS_CELL_SCALE:  # i0 the matrix, i1 its columns, i2 one factor a column
        w[unsafe_offset=a.i0 + r * a.i1 + j] = _m(w[unsafe_offset=a.i0 + r * a.i1 + j], w[unsafe_offset=a.i2 + j])
    elif CELL == DS_CELL_BLOB_LABEL:
        ds_blob_label(r, a.seed, a.i0, a.i1, a.i2, a.i3, l, v)
    elif CELL == DS_CELL_BLOB_WORD:
        ds_blob_word(r, j, a.seed, a.i0, a.i1, a.i2, x, l, w, v)
    elif CELL == DS_CELL_RING:
        ds_ring_point(r, a.seed, a.i0, a.i1, a.i2, a.i3 != 0, a.f0, a.f1, x, l)
    elif CELL == DS_CELL_SPD_ROOT:
        ds_spd_root(r, j, a.seed, a.i0, a.i1, a.i2, w)
    elif CELL == DS_CELL_SPARSE_KEY:
        ds_sparse_key(r, a.seed, SparsePlan(a.i0, a.i1), a.i2, v)
    elif CELL == DS_CELL_SPARSE_START:
        ds_sparse_start(r, j, SparsePlan(a.i0, a.i1), v)
    elif CELL == DS_CELL_SPARSE_ENTRY:
        ds_sparse_entry(r, j, a.seed, SparsePlan(a.i0, a.i1), a.f0, a.f1, w, v)
    elif CELL == DS_CELL_SPARSE_ROW:
        ds_sparse_row(r, SparsePlan(a.i0, a.i1), x, w, v)
    elif CELL == DS_CELL_SPARSE_ROOT:
        w[unsafe_offset=2 * a.i1 + r] = _d(Float32(1.0), ftz(identical_sqrt(x[unsafe_offset=r * a.i0 + r])))
    elif CELL == DS_CELL_SPARSE_UNIT:
        ds_sparse_unit(r, j, SparsePlan(a.i0, a.i1), x, w)
    elif CELL == DS_CELL_REGRESSION_WORD:
        ds_regression_word(r, j, a.seed, RegressionPlan(a.i0, a.i1, a.i2, a.i3), a.i4 != 0, x, w, v)
    elif CELL == DS_CELL_REGRESSION_TARGET:
        ds_regression_target(r, j, a.seed, RegressionPlan(a.i0, a.i1, a.i2, a.i3), a.f0, a.f1, x, y, w, v)
    elif CELL == DS_CELL_REGRESSION_COEF:
        ds_regression_coef(r, j, RegressionPlan(a.i0, a.i1, a.i2, a.i3), z, w, v)
    elif CELL == DS_CELL_ATOM_LENGTH:
        ds_atom_length(r, a.i0, z, w)
    elif CELL == DS_CELL_ATOM_UNIT:  # i0 the columns
        z[unsafe_offset=r * a.i0 + j] = _d(z[unsafe_offset=r * a.i0 + j], w[unsafe_offset=r])
    elif CELL == DS_CELL_CODE_PICK:
        ds_code_pick(r, j, a.seed, a.i0, a.i1, a.i2, a.i3, y, w, v)
    elif CELL == DS_CELL_CODE_DATA:
        ds_code_data(r, j, a.i0, a.i1, a.i2, x, z, w, v)
    elif CELL == DS_CELL_CLASS_CENTER:
        ds_class_center(r, j, a.seed, ClassPlan(a.i0, a.i1, a.i2, a.i3, a.i4, a.i5), a.i6, a.i7 != 0, a.f0, w)
    elif CELL == DS_CELL_CLASS_COPY:
        ds_class_copy(r, a.seed, ClassPlan(a.i0, a.i1, a.i2, a.i3, a.i4, a.i5), v)
    elif CELL == DS_CELL_CLASS_LABEL:
        ds_class_label(r, a.seed, ClassPlan(a.i0, a.i1, a.i2, a.i3, a.i4, a.i5), a.i6, a.i7, a.f0, l, v)
    elif CELL == DS_CELL_CLASS_NORMAL:
        ds_class_normal(r, j, a.seed, ClassPlan(a.i0, a.i1, a.i2, a.i3, a.i4, a.i5), w, v)
    elif CELL == DS_CELL_CLASS_INFORMATIVE:
        ds_class_informative(r, j, ClassPlan(a.i0, a.i1, a.i2, a.i3, a.i4, a.i5), w, v)
    elif CELL == DS_CELL_CLASS_REDUNDANT:
        ds_class_redundant(r, j, ClassPlan(a.i0, a.i1, a.i2, a.i3, a.i4, a.i5), w)
    elif CELL == DS_CELL_CLASS_WORD:
        ds_class_word(r, j, a.seed, ClassPlan(a.i0, a.i1, a.i2, a.i3, a.i4, a.i5), x, w, v)
    elif CELL == DS_CELL_LAW_SUM:
        ds_law_sum(r, LabelPlan(a.i0, a.i1), z, w)
    elif CELL == DS_CELL_LAW_UNIT:  # (r, j): a word and a class
        z[unsafe_offset=r * a.i1 + j] = _d(z[unsafe_offset=r * a.i1 + j], w[unsafe_offset=LabelPlan(a.i0, a.i1).sums() + j])
    elif CELL == DS_CELL_LAW_RUNNING:
        ds_law_running(r, LabelPlan(a.i0, a.i1), z, w)
    elif CELL == DS_CELL_LABEL_SAMPLE:
        ds_label_sample(r, a.seed, LabelPlan(a.i0, a.i1), a.f0, x, l, w)
    elif CELL == DS_CELL_SHELL_KEY:
        ds_shell_key(r, a.seed, a.i0, v)
    elif CELL == DS_CELL_SHELL_LABEL:
        ds_shell_label(r, a.seed, a.i0, a.i1, a.i2, a.i3, l, v)
    elif CELL == DS_CELL_SHELL_WORD:  # i0 the rows, i1 the columns; f0 the standard deviation; `w` the mean
        x[unsafe_offset=r * a.i1 + j] = rs_normal_at(ds_stream(a.seed, DS_P_X), UInt64(Int(v[unsafe_offset=2 * a.i0 + r]) * a.i1 + j), w[unsafe_offset=j], a.f0)
    elif CELL == DS_CELL_BLOCK_WORD:
        ds_block_word(r, j, a.seed, a.i0, a.i1, a.i2 != 0, a.i3, a.i4, a.f0, x, w, v)
    elif CELL == DS_CELL_MIRROR:  # i0 the side: the upper half from the lower (a `fast` product may fold them apart)
        if j > r:
            x[unsafe_offset=r * a.i0 + j] = x[unsafe_offset=j * a.i0 + r]
    elif CELL >= DS_CELL_SURFACE:
        ds_surface_point[CELL - DS_CELL_SURFACE](r, a.seed, a.f0, x, y)
    elif CELL >= DS_CELL_FORMULA_TARGET:
        ds_formula_target[CELL - DS_CELL_FORMULA_TARGET](r, a.seed, a.i0, a.f0, x, y)
    else:
        ds_formula_word[CELL - DS_CELL_FORMULA_WORD](r, j, a.seed, a.i0, x)


# ---------------------------------------------------------------- a dense answer as a CSR matrix


@always_inline
def ds_row_entries[T: DType](r: Int, cols: Int, source: MutPointer[Scalar[T], MutUntrackedOrigin]) -> Int32:
    """The nonzero words of row r."""
    var found = Int32(0)
    for j in range(cols):  # one row
        if source[unsafe_offset=r * cols + j] != Scalar[T](0):
            found += 1
    return found


@always_inline
def ds_row_compress[T: DType](r: Int, rows: Int, cols: Int, source: MutPointer[Scalar[T], MutUntrackedOrigin],
                              starts: MutPointer[Int32, MutUntrackedOrigin], indptr: DsI,
                              indices: MutPointer[Int32, MutUntrackedOrigin],
                              data: MutPointer[Scalar[T], MutUntrackedOrigin]):
    """Row r's offset, columns (ascending) and values; r = rows writes the last offset only."""
    var at = Int(starts[unsafe_offset=r])
    indptr[unsafe_offset=r] = Int64(at)
    if r == rows:
        return
    for j in range(cols):  # one row
        var word = source[unsafe_offset=r * cols + j]
        if word != Scalar[T](0):
            indices[unsafe_offset=at] = Int32(j)
            data[unsafe_offset=at] = word
            at += 1
