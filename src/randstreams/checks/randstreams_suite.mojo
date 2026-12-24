# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the random-streams family (lane nf-randstreams, 2026-12-01), on the host column, against
closed forms, an independent Philox written here and properties derived in the check (no external oracle):

  0  layout: rs_block of a stream with stream_hi != 0 equals an independent Philox4x32-10 (UInt64 arithmetic, the
     counter (block lo, block hi, stream lo, stream hi), key (seed lo, seed hi)); with stream_hi = 0 it equals
     core/philox_neural.mojo neural_block.
  1  one body: every fill (uniform, normal, exponential, gamma, integers) of draws first .. first + n - 1 equals the
     `_at` function of each index, word for word, and a slice equals those elements of the whole fill.
  2  moments, n = 65536, 5 standard errors: uniform [0, 1) mean 1/2, variance 1/12, every value a multiple of 2^-24;
     normal mean 0, variance 1; exponential(2) mean 2; gamma(2.5, 1.5) mean 3.75, variance 5.625; gamma(0.4) mean
     0.4 (the boost); gamma(0) is 0.
  3  integers: rs_lemire against closed forms (r = 2^32: x >> 32 and x << 32; r = 3, x = 2^64 - 1: 2 and 2^64 - 3);
     [-5, 7) values in range with every value's count within 5 standard errors of n / 12; [0, 2^32) in range.
  4  permutation: n in {1, 2, 5, 1000, 4097}: each value of [0, n) exactly once; two streams differ at n = 1000.
  5  Sobol: the first four unscrambled points of d = 3 are (0,0,0), (1/2,1/2,1/2), (3/4,1/4,1/4), (1/4,3/4,3/4)
     (Gray-code order); every dimension of the first 256 points, plain and scrambled, puts one point in each
     [j/256, (j+1)/256); dimensions 1 and 2 of the first 256 points are a (0, 8, 2)-net (one point in every
     elementary box of area 2^-8), plain and scrambled. Past the compiled dimensions (d = 40, 32 and 64 bits; audit
     w789): point 5 by hand, from the host's table and from the plan a device is given; scrambled, both give the same
     points, one of the first 64 in each [j/64, (j+1)/64) of every dimension. Before that, with no packaged file at the
     place named: refused, and served once the file is there.
  6  Halton: unscrambled dimension 1 is van der Corput (0, 1/2, 1/4, 3/4, ...); dimension 2 at i = 1 is
     floor(2^24 / 3) * 2^-24; scrambled dimension 1 puts one of the first 256 points in each [j/256, (j+1)/256).
No module state; the standalone wrapper is randstreams/checks/randstreams_main.mojo.
"""
from std.memory import bitcast
from std.math import sqrt
from std.os import getenv, setenv
from core.philox_neural import neural_block
from checks.native_tests.testsuite_cases import require
from randstreams.stream import (
    RandStream, rs_stream, rs_block, rs_uniform_at, rs_normal_at, rs_exponential_at, rs_gamma_consts, rs_gamma_at,
    rs_integer_at, rs_lemire,
)
from randstreams.fill import (
    rs_fill_host, rs_fill_int_host, rs_permutation_host, RS_UNIFORM, RS_NORMAL, RS_EXPONENTIAL, RS_GAMMA,
)
from randstreams.qmc import QmcTable, sobol_table, halton_table, qmc_fill_host
from randstreams.stream_admit import rs_qmc_base2_count
from randstreams.stream import rs_poisson_consts, rs_permutation_half
from randstreams.draws import (
    RsDraw, rsd_run_host, RSD_OP_ELEMENT, RSD_OP_DIRICHLET, RSD_OP_MVN, RSD_OP_WEIGHTED, RSD_BETA, RSD_BINOMIAL,
    RSD_POISSON, RSD_STANDARD_T, RSD_LOGNORMAL, RSD_CHOICE_CDF, RSD_CHOICE_PERM,
)

comptime MASK32: UInt64 = 0xFFFFFFFF


# ---------------------------------------------------------------- the independent Philox


def oracle_block(seed: UInt64, stream: UInt64, block: UInt64) -> List[UInt64]:
    """Philox4x32-10 at counter (block lo, block hi, stream lo, stream hi), key (seed lo, seed hi), in UInt64."""
    var c0 = block & MASK32
    var c1 = block >> 32
    var c2 = stream & MASK32
    var c3 = stream >> 32
    var k0 = seed & MASK32
    var k1 = (seed >> 32) & MASK32
    for r in range(10):  # small-loop(the ten Philox rounds)
        var p0 = UInt64(0xD2511F53) * c0
        var p1 = UInt64(0xCD9E8D57) * c2
        var n0 = ((p1 >> 32) ^ c1 ^ k0) & MASK32
        var n1 = p1 & MASK32
        var n2 = ((p0 >> 32) ^ c3 ^ k1) & MASK32
        var n3 = p0 & MASK32
        c0 = n0
        c1 = n1
        c2 = n2
        c3 = n3
        if r < 9:
            k0 = (k0 + UInt64(0x9E3779B9)) & MASK32
            k1 = (k1 + UInt64(0xBB67AE85)) & MASK32
    var out: List[UInt64] = [c0, c1, c2, c3]
    return out^


def check_layout() raises:
    var seed = UInt64(0xFEDCBA9876543210)
    var stream = UInt64(0x0000000700000005)
    var s = rs_stream(seed, stream)
    for blk in range(64):  # small-loop(64 blocks)
        var b = UInt64(blk) * UInt64(0x100000001)
        var got = rs_block(s, b)
        var want = oracle_block(seed, stream, b)
        for q in range(4):  # small-loop(the four words)
            require(got[q].cast[DType.uint64]() == want[q], "layout: block " + String(blk) + " word " + String(q))
    var s0 = rs_stream(seed, UInt64(9))
    for blk in range(16):  # small-loop(16 blocks)
        var a = rs_block(s0, UInt64(blk))
        var n = neural_block(UInt32(seed & MASK32), UInt32(seed >> 32), UInt32(9), UInt64(blk))
        for q in range(4):  # small-loop(the four words)
            require(a[q] == n[q], "layout: the neural block differs at block " + String(blk))


# ---------------------------------------------------------------- one body, slices


def _fill(kind: Int, n: Int, s: RandStream, first: UInt64, a: Float32, b: Float32) raises -> List[Float32]:
    var out = List[Float32](length=n, fill=Float32(0.0))
    rs_fill_host(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(out.unsafe_ptr())), n, s, first,
                 kind, a, b)
    return out^


def _same(x: Float32, y: Float32) -> Bool:
    return bitcast[DType.uint32](x) == bitcast[DType.uint32](y)


def check_one_body() raises:
    var s = rs_stream(UInt64(12345), UInt64(77))
    var kinds: List[Int] = [RS_UNIFORM, RS_NORMAL, RS_EXPONENTIAL, RS_GAMMA]
    var pa: List[Float32] = [-2.0, 1.0, 0.5, 2.5]
    var pb: List[Float32] = [5.0, 2.0, 0.0, 1.5]
    for k in range(len(kinds)):  # small-loop(four kinds)
        var kind = kinds[k]
        var whole = _fill(kind, 1003, s, UInt64(0), pa[k], pb[k])
        var part = _fill(kind, 501, s, UInt64(37), pa[k], pb[k])
        var dc = rs_gamma_consts(pa[k])
        for i in range(501):  # small-loop(the slice)
            require(_same(part[i], whole[37 + i]), "slice: kind " + String(kind) + " element " + String(37 + i))
        for i in range(1003):  # small-loop(every element)
            var want: Float32
            var ix = UInt64(i)
            if kind == RS_UNIFORM:
                want = rs_uniform_at(s, ix, pa[k], pb[k])
            elif kind == RS_NORMAL:
                want = rs_normal_at(s, ix, pa[k], pb[k])
            elif kind == RS_EXPONENTIAL:
                want = rs_exponential_at(s, ix, pa[k])
            else:
                want = rs_gamma_at(s, ix, pa[k], pb[k], dc[0], dc[1])
            require(_same(whole[i], want), "one body: kind " + String(kind) + " element " + String(i))
    var ints = List[Int64](length=777, fill=Int64(0))
    rs_fill_int_host(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(ints.unsafe_ptr())), 777, s,
                     UInt64(11), Int64(-100), UInt64(1000))
    for i in range(777):  # small-loop(every element)
        require(ints[i] == rs_integer_at(s, UInt64(11 + i), Int64(-100), UInt64(1000)), "one body: integer " + String(i))


# ---------------------------------------------------------------- moments


def _mean_var(v: List[Float32]) -> Tuple[Float64, Float64]:
    var n = len(v)
    var m = 0.0
    for i in range(n):  # small-loop(the sample)
        m += Float64(v[i])
    m /= Float64(n)
    var q = 0.0
    for i in range(n):  # small-loop(the sample)
        var d = Float64(v[i]) - m
        q += d * d
    return (m, q / Float64(n - 1))


def _near(got: Float64, want: Float64, sd: Float64, what: String) raises:
    require(abs(got - want) <= 5.0 * sd, what + ": " + String(got) + ", expected " + String(want) + " within "
            + String(5.0 * sd))


def check_moments() raises:
    comptime N = 65536
    var rn = Float64(N)
    var s = rs_stream(UInt64(2026), UInt64(12))
    var u = _fill(RS_UNIFORM, N, s, UInt64(0), 0.0, 1.0)
    var scale = Float32(16777216.0)
    for i in range(N):  # small-loop(the sample)
        require(u[i] >= Float32(0.0) and u[i] < Float32(1.0), "uniform out of [0, 1)")
        var t = u[i] * scale
        require(Float32(Int(t)) == t, "uniform: not a multiple of 2^-24")
    var mu = _mean_var(u)
    _near(mu[0], 0.5, sqrt(1.0 / 12.0 / rn), "uniform mean")
    _near(mu[1], 1.0 / 12.0, sqrt(1.0 / 180.0 / rn), "uniform variance")
    var z = _fill(RS_NORMAL, N, rs_stream(UInt64(2026), UInt64(13)), UInt64(0), 0.0, 1.0)
    var mz = _mean_var(z)
    _near(mz[0], 0.0, sqrt(1.0 / rn), "normal mean")
    _near(mz[1], 1.0, sqrt(2.0 / rn), "normal variance")
    var e = _fill(RS_EXPONENTIAL, N, rs_stream(UInt64(2026), UInt64(14)), UInt64(0), 2.0, 0.0)
    var me = _mean_var(e)
    _near(me[0], 2.0, 2.0 / sqrt(rn), "exponential mean")
    var g = _fill(RS_GAMMA, N, rs_stream(UInt64(2026), UInt64(15)), UInt64(0), 2.5, 1.5)
    var mg = _mean_var(g)
    _near(mg[0], 3.75, sqrt(5.625 / rn), "gamma(2.5, 1.5) mean")
    # var of the sample variance of a gamma: (mu4 - sigma^4) / n, mu4 = 3 k (k + 2) theta^4 for gamma(k, theta)
    var th4 = 1.5 * 1.5 * 1.5 * 1.5
    _near(mg[1], 5.625, sqrt((3.0 * 2.5 * 4.5 * th4 - 5.625 * 5.625) / rn), "gamma(2.5, 1.5) variance")
    var gb = _fill(RS_GAMMA, N, rs_stream(UInt64(2026), UInt64(16)), UInt64(0), 0.4, 1.0)
    var mb = _mean_var(gb)
    _near(mb[0], 0.4, sqrt(0.4 / rn), "gamma(0.4) mean")
    for i in range(N):  # small-loop(the sample)
        require(gb[i] >= Float32(0.0), "gamma(0.4) negative")
    var g0 = _fill(RS_GAMMA, 64, rs_stream(UInt64(1), UInt64(1)), UInt64(0), 0.0, 1.0)
    for i in range(64):  # small-loop(the sample)
        require(g0[i] == Float32(0.0), "gamma(0) is not 0")


# ---------------------------------------------------------------- integers


def check_integers() raises:
    var x = UInt64(0x0123456789ABCDEF)
    var m = rs_lemire(x, UInt64(1) << 32)
    require(m[0] == (x >> 32) and m[1] == (x << 32), "lemire: r = 2^32")
    var top = rs_lemire(UInt64(0xFFFFFFFFFFFFFFFF), UInt64(3))
    require(top[0] == UInt64(2) and top[1] == UInt64(0xFFFFFFFFFFFFFFFD), "lemire: r = 3, x = 2^64 - 1")
    comptime N = 60000
    var s = rs_stream(UInt64(99), UInt64(3))
    var v = List[Int64](length=N, fill=Int64(0))
    rs_fill_int_host(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(v.unsafe_ptr())), N, s, UInt64(0),
                     Int64(-5), UInt64(12))
    var counts = List[Int](length=12, fill=0)
    for i in range(N):  # small-loop(the sample)
        require(v[i] >= Int64(-5) and v[i] < Int64(7), "integers out of [-5, 7)")
        counts[Int(v[i] + 5)] += 1
    var p = 1.0 / 12.0
    for c in range(12):  # small-loop(the twelve values)
        _near(Float64(counts[c]), Float64(N) * p, sqrt(Float64(N) * p * (1.0 - p)), "integers count of " + String(c - 5))
    var w = List[Int64](length=4096, fill=Int64(0))
    rs_fill_int_host(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(w.unsafe_ptr())), 4096, s, UInt64(0),
                     Int64(0), UInt64(1) << 32)
    for i in range(4096):  # small-loop(the sample)
        require(w[i] >= 0 and w[i] < Int64(4294967296), "integers out of [0, 2^32)")


# ---------------------------------------------------------------- permutation


def _perm(n: Int, s: RandStream) raises -> List[Int64]:
    var out = List[Int64](length=n, fill=Int64(-1))
    rs_permutation_host(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(out.unsafe_ptr())), n, s)
    return out^


def check_permutation() raises:
    var sizes: List[Int] = [1, 2, 5, 1000, 4097]
    for k in range(len(sizes)):  # small-loop(five sizes)
        var n = sizes[k]
        var p = _perm(n, rs_stream(UInt64(5), UInt64(k)))
        var seen = List[Int](length=n, fill=0)
        for i in range(n):  # small-loop(the permutation)
            require(p[i] >= 0 and p[i] < Int64(n), "permutation: value out of range at n = " + String(n))
            seen[Int(p[i])] += 1
        for i in range(n):  # small-loop(the permutation)
            require(seen[i] == 1, "permutation: " + String(i) + " seen " + String(seen[i]) + " times, n = " + String(n))
    var a = _perm(1000, rs_stream(UInt64(5), UInt64(100)))
    var b = _perm(1000, rs_stream(UInt64(5), UInt64(101)))
    var differ = 0
    for i in range(1000):  # small-loop(the permutation)
        if a[i] != b[i]:
            differ += 1
    require(differ > 900, "permutation: two streams agree at " + String(1000 - differ) + " of 1000 places")


# ---------------------------------------------------------------- Sobol and Halton


def _points(sobol: Bool, d: Int, scramble: Bool, seed: UInt64, n: Int) raises -> List[Float32]:
    var t = sobol_table(d, scramble, seed) if sobol else halton_table(d, scramble, seed)
    var out = List[Float32](length=n * d, fill=Float32(-1.0))
    qmc_fill_host(t, UInt64(0), n, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(out.unsafe_ptr())))
    return out^


def _strata(v: List[Float32], d: Int, j: Int, n: Int, what: String) raises:
    """Dimension j of the first n (a power of two up to 2^24) points: one point in each [k/n, (k+1)/n)."""
    var seen = List[Int](length=n, fill=0)
    for i in range(n):  # small-loop(the points)
        var c = Int(v[i * d + j] * Float32(n))
        require(c >= 0 and c < n, what + ": out of [0, 1)")
        seen[c] += 1
    for c in range(n):  # small-loop(the strata)
        require(seen[c] == 1, what + ": stratum " + String(c) + " holds " + String(seen[c]) + " points")


def check_sobol() raises:
    var p = _points(True, 3, False, UInt64(0), 4)
    var want: List[Float32] = [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.75, 0.25, 0.25, 0.25, 0.75, 0.75]
    for e in range(12):  # small-loop(four points of three dimensions)
        require(p[e] == want[e], "sobol: unscrambled point " + String(e // 3) + " dimension " + String(e % 3))
    for sc in range(2):  # small-loop(plain, scrambled)
        var v = _points(True, 37, sc == 1, UInt64(31337), 256)
        for j in range(37):  # small-loop(every dimension)
            _strata(v, 37, j, 256, "sobol scramble=" + String(sc) + " dimension " + String(j + 1))
        for a in range(9):  # small-loop(the box shapes 2^a x 2^(8-a))
            var nx = 1 << a
            var ny = 1 << (8 - a)
            var seen = List[Int](length=256, fill=0)
            for i in range(256):  # small-loop(the points)
                var cx = Int(v[i * 37] * Float32(nx))
                var cy = Int(v[i * 37 + 1] * Float32(ny))
                seen[cx * ny + cy] += 1
            for c in range(256):  # small-loop(the boxes)
                require(seen[c] == 1, "sobol: dimensions 1 and 2 are not a (0, 8, 2)-net, box shape "
                        + String(nx) + " x " + String(ny) + ", scramble=" + String(sc))


#: the packaged numbers' file, from the repository root, where the checks run
comptime SOBOL_NUMBERS = "python_capi/mojolearn_capi/models/sobol_directions.bin"


def _sobol_fill(t: QmcTable, first: Int, n: Int) raises -> List[UInt64]:
    """Points first .. first + n - 1 of a table as float64 words, by the host's fill."""
    var words = List[UInt64](length=n * t.d, fill=UInt64(0))
    qmc_fill_host[DType.uint64](t, UInt64(first), n,
                                MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())))
    _ = len(words)
    return words^


def check_sobol_packaged() raises:
    # random_base2(34), which an engine of more than 33 bits serves (scipy's 2**m)
    require(rs_qmc_base2_count(0, 34, String("Sobol.random_base2")) == 17179869184, "sobol: 2^34 points")
    var before = String(getenv("MOJOLEARN_MODELS_DIR", ""))
    var file = String(SOBOL_NUMBERS)
    # the program's first read of the numbers finds no file: refused, and the next one, which does, is served
    _ = setenv("MOJOLEARN_MODELS_DIR", "/mojolearn-no-such-directory", True)
    var said = String("")
    try:
        _ = sobol_table(38, False, UInt64(0))
    except error:
        said = String(error)
    require(said.find("sobol_directions.bin is not at /mojolearn-no-such-directory") >= 0,
            "sobol: 38 dimensions without the packaged numbers: '" + said + "'")
    _ = setenv("MOJOLEARN_MODELS_DIR", String(file[byte=0:file.rfind("/")]), True)
    # point 5 of 40 dimensions in eighths, by hand (core/schema/verify_lanes.d/qmc_sobol_w789.json's source note)
    var eighths: List[Int] = [7, 7, 1, 3, 7, 5, 7, 3, 3, 1, 3, 7, 7, 1, 7, 3, 7, 3, 3, 5,
                              5, 5, 7, 3, 3, 3, 7, 1, 5, 5, 7, 5, 3, 3, 1, 1, 1, 3, 7, 3]
    for bits in range(32, 65, 32):  # small-loop(a table of 32-bit words, a wide one)
        var table = sobol_table(40, False, UInt64(0), bits)
        var plan = sobol_table(40, False, UInt64(0), bits, on_device=True)
        require(len(plan.words) < len(table.words), "sobol: a device's sequence of 40 dimensions is not held as its plan")
        var a = _sobol_fill(table, 5, 1)
        var b = _sobol_fill(plan, 5, 1)
        for j in range(40):  # small-loop(the dimensions)
            var want = bitcast[DType.uint64](Float64(eighths[j]) * 0.125)
            require(a[j] == want, "sobol: point 5, dimension " + String(j + 1) + ", bits " + String(bits))
            require(b[j] == want, "sobol: point 5 from the plan, dimension " + String(j + 1) + ", bits " + String(bits))
        var s = _sobol_fill(sobol_table(40, True, UInt64(3), bits), 0, 64)
        var t = _sobol_fill(sobol_table(40, True, UInt64(3), bits, on_device=True), 0, 64)
        for j in range(40):  # small-loop(the dimensions)
            var seen = List[Int](length=64, fill=0)
            for i in range(64):  # small-loop(the points)
                require(s[i * 40 + j] == t[i * 40 + j], "sobol: the plan's scrambled points are not the table's")
                seen[Int(bitcast[DType.float64](s[i * 40 + j]) * 64.0)] += 1
            for c in range(64):  # small-loop(the strata)
                require(seen[c] == 1, "sobol scrambled dimension " + String(j + 1) + ", bits " + String(bits) + ": stratum "
                        + String(c) + " holds " + String(seen[c]) + " points")
    _ = setenv("MOJOLEARN_MODELS_DIR", before, True)


def check_halton() raises:
    var p = _points(False, 2, False, UInt64(0), 8)
    var vdc: List[Float32] = [0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875]
    for i in range(8):  # small-loop(eight points)
        require(p[i * 2] == vdc[i], "halton: dimension 1 point " + String(i))
    var third = Float32(5592405.0) * bitcast[DType.float32](UInt32(0x33800000))
    require(p[2 + 1] == third, "halton: dimension 2 at i = 1 is " + String(p[3]))
    var s = _points(False, 4, True, UInt64(8), 256)
    _strata(s, 4, 0, 256, "halton scrambled dimension 1")
    var plain = _points(False, 4, False, UInt64(8), 256)
    var differ = 0
    for e in range(256 * 4):  # small-loop(the points)
        require(s[e] >= Float32(0.0) and s[e] < Float32(1.0), "halton scrambled: out of [0, 1)")
        if s[e] != plain[e]:
            differ += 1
    require(differ > 512, "halton: the scramble moved only " + String(differ) + " of 1024 values")


def run_checks() raises:
    check_layout()
    check_one_body()
    check_moments()
    check_integers()
    check_permutation()
    check_sobol()
    check_sobol_packaged()
    check_halton()
    check_draw_moments()
    check_dirichlet_mvn_choice()


# ---------------------------------------------------------------- the parameterised draws (lane w530-t18, task T18)
# Moments and supports with stated bounds (5 standard errors of the estimate, from the distribution's own moments,
# worked here independently of the samplers), on the host column's run (randstreams/draws.mojo rsd_run_host). The
# exact first draws of a known Philox block are verify's (core/schema/verify_lanes.d/randstream_draws.json).


def _consts2(shapes: List[Float32], half: Bool) -> List[Float32]:
    var out = List[Float32]()
    for i in range(len(shapes)):  # small-loop(the parameters)
        var dc = rs_gamma_consts(Float32(0.5) * shapes[i] if half else shapes[i])
        out.append(dc[0])
        out.append(dc[1])
    return out^


def _floats(var q: RsDraw, n: Int) raises -> List[Float32]:
    var out = List[Float32](length=max(n, 1), fill=Float32(0.0))
    q.outf = Int(out.unsafe_ptr())
    rsd_run_host(q)
    return out^


def _counts(var q: RsDraw, n: Int) raises -> List[Float32]:
    """The int64 counts (or indices) as float32 for the moment helpers (every value below 2^24 here)."""
    var ints = List[Int64](length=max(n, 1), fill=Int64(0))
    q.outi = Int(ints.unsafe_ptr())
    rsd_run_host(q)
    var out = List[Float32](capacity=n)
    for i in range(n):  # small-loop(the sample)
        out.append(Float32(Int(ints[i])))
    return out^


def _scalar_draw(kind: Int, n: Int, stream: UInt64, a: Float32, b: Float32) -> RsDraw:
    var q = RsDraw(RSD_OP_ELEMENT, kind, n, UInt64(2026), stream)
    var p0: List[Float32] = [a]
    var p1: List[Float32] = [b]
    if kind == RSD_BETA:
        q.c0 = _consts2(p0, False)
        q.c1 = _consts2(p1, False)
    elif kind == RSD_STANDARD_T:
        q.c0 = _consts2(p0, True)
    elif kind == RSD_POISSON:
        var k8 = rs_poisson_consts(a)
        for w in range(8):  # small-loop(eight words)
            q.c0.append(k8[w])
    q.p0 = p0^
    q.p1 = p1^
    return q^


def check_draw_moments() raises:
    comptime N = 32768
    var rn = Float64(N)
    var b = _floats(_scalar_draw(RSD_BETA, N, 30, 2.0, 3.0), N)
    var mb = _mean_var(b)
    _near(mb[0], 0.4, sqrt(0.04 / rn), "beta(2, 3) mean")
    for i in range(N):  # small-loop(the sample)
        require(b[i] >= Float32(0.0) and b[i] <= Float32(1.0), "beta(2, 3) outside [0, 1]")
    var bs = _floats(_scalar_draw(RSD_BETA, N, 31, 0.05, 0.05), N)
    var mbs = _mean_var(bs)
    _near(mbs[0], 0.5, sqrt(0.0025 / (0.01 * 1.1) / rn), "beta(0.05, 0.05) mean (gammas that underflow float32)")
    for i in range(N):  # small-loop(the sample)
        require(bs[i] == bs[i] and bs[i] >= Float32(0.0) and bs[i] <= Float32(1.0), "beta(0.05, 0.05) not in [0, 1]")
    for which in range(3):  # small-loop(three binomial cases: inversion, BTRS, BTRS large with the flip)
        var n_t = Float32(10.0) if which == 0 else (Float32(1000.0) if which == 1 else Float32(1000000.0))
        var p = Float32(0.5) if which == 0 else (Float32(0.3) if which == 1 else Float32(0.7))
        var x = _counts(_scalar_draw(RSD_BINOMIAL, N, UInt64(40 + which), n_t, p), N)
        var mx = _mean_var(x)
        var mean = Float64(n_t) * Float64(p)
        var var_ = mean * (1.0 - Float64(p))
        _near(mx[0], mean, sqrt(var_ / rn), "binomial mean, case " + String(which))
        _near(mx[1], var_, sqrt(2.0 * var_ * var_ / rn + var_ / rn), "binomial variance, case " + String(which))
        for i in range(N):  # small-loop(the sample)
            require(x[i] >= Float32(0.0) and x[i] <= n_t, "binomial outside [0, n], case " + String(which))
    var lams: List[Float32] = [0.0, 4.0, 47.5, 100000.0]
    for c in range(len(lams)):  # small-loop(four Poisson cases: zero, inversion, PTRS, PTRS large)
        var lam = lams[c]
        var x = _counts(_scalar_draw(RSD_POISSON, N, UInt64(50 + c), lam, 0.0), N)
        var mx = _mean_var(x)
        var l = Float64(lam)
        if lam == Float32(0.0):
            require(mx[0] == 0.0 and mx[1] == 0.0, "poisson(0) is not 0")
            continue
        _near(mx[0], l, sqrt(l / rn), "poisson mean, lam " + String(lam))
        _near(mx[1], l, sqrt((l + 2.0 * l * l) / rn), "poisson variance, lam " + String(lam))
    var t = _floats(_scalar_draw(RSD_STANDARD_T, N, 60, 5.0, 0.0), N)
    var mt = _mean_var(t)
    _near(mt[0], 0.0, sqrt(5.0 / 3.0 / rn), "standard_t(5) mean")
    _near(mt[1], 5.0 / 3.0, sqrt((25.0 - 25.0 / 9.0) / rn), "standard_t(5) variance")
    var ln = _floats(_scalar_draw(RSD_LOGNORMAL, N, 61, 0.0, 0.5), N)
    var mln = _mean_var(ln)
    _near(mln[0], 1.1331484530668263, sqrt(0.36465 / rn), "lognormal(0, 0.5) mean")
    for i in range(N):  # small-loop(the sample)
        require(ln[i] > Float32(0.0), "lognormal not positive")


def check_dirichlet_mvn_choice() raises:
    comptime R = 16384
    var rr = Float64(R)
    # Dirichlet(1, 2, 3, 0): rows on the simplex, component means alpha_j / 6, the zero component exactly 0
    var qd = RsDraw(RSD_OP_DIRICHLET, 0, R, UInt64(2026), UInt64(70))
    var alpha: List[Float32] = [1.0, 2.0, 3.0, 0.0]
    qd.k = 4
    qd.c0 = _consts2(alpha, False)
    qd.p0 = alpha^
    var d = _floats(qd^, R * 4)
    var m0 = 0.0
    for r in range(R):  # small-loop(the rows)
        var total = 0.0
        for j in range(4):  # small-loop(a row)
            total += Float64(d[r * 4 + j])
        require(abs(total - 1.0) <= 1.0e-5, "dirichlet: a row sums to " + String(total))
        require(d[r * 4 + 3] == Float32(0.0), "dirichlet: the zero concentration is not 0")
        m0 += Float64(d[r * 4])
    _near(m0 / rr, 1.0 / 6.0, sqrt(5.0 / (36.0 * 7.0) / rr), "dirichlet component 0 mean")
    # multivariate normal: mean (1, -1), covariance [[2, 0.6], [0.6, 1]] through its lower Cholesky factor
    var qm = RsDraw(RSD_OP_MVN, 0, R, UInt64(2026), UInt64(71))
    qm.k = 2
    var mean: List[Float32] = [1.0, -1.0]
    var l11 = sqrt(2.0)
    var l21 = 0.6 / l11
    var factor: List[Float32] = [Float32(l11), 0.0, Float32(l21), Float32(sqrt(1.0 - l21 * l21))]
    qm.p0 = mean^
    qm.p1 = factor^
    var x = _floats(qm^, R * 2)
    var s0 = 0.0
    var s1 = 0.0
    for r in range(R):  # small-loop(the rows)
        s0 += Float64(x[2 * r])
        s1 += Float64(x[2 * r + 1])
    s0 /= rr
    s1 /= rr
    var c01 = 0.0
    for r in range(R):  # small-loop(the rows)
        c01 += (Float64(x[2 * r]) - s0) * (Float64(x[2 * r + 1]) - s1)
    c01 /= rr - 1.0
    _near(s0, 1.0, sqrt(2.0 / rr), "multivariate normal mean 0")
    _near(s1, -1.0, sqrt(1.0 / rr), "multivariate normal mean 1")
    _near(c01, 0.6, sqrt((2.0 * 1.0 + 0.36) / rr), "multivariate normal covariance")
    # choice with p (the cumulative table): the frequencies, never the zero-weight entry
    var qc = RsDraw(RSD_OP_ELEMENT, RSD_CHOICE_CDF, R, UInt64(2026), UInt64(72))
    var cdf: List[Float32] = [0.1, 0.1, 0.3, 1.0]
    qc.p0 = cdf^
    qc.pop = 4
    var ix = _counts(qc^, R)
    var hits = List[Int](length=4, fill=0)
    for i in range(R):  # small-loop(the sample)
        hits[Int(ix[i])] += 1
    require(hits[1] == 0, "choice: the zero-weight entry was drawn")
    _near(Float64(hits[3]) / rr, 0.7, sqrt(0.21 / rr), "choice: the frequency of the 0.7 entry")
    # choice without replacement: the first 500 draws of a permutation of 1000 are distinct
    var qp = RsDraw(RSD_OP_ELEMENT, RSD_CHOICE_PERM, 500, UInt64(2026), UInt64(73))
    qp.pop = 1000
    qp.h = rs_permutation_half(UInt64(1000))
    var pv = _counts(qp^, 500)
    var seen = List[Bool](length=1000, fill=False)
    for i in range(500):  # small-loop(the sample)
        require(not seen[Int(pv[i])], "choice without replacement drew an index twice")
        seen[Int(pv[i])] = True
    # weighted without replacement: distinct, never a zero weight, the heaviest entry first most often
    var first_heavy = 0
    for rep in range(256):  # small-loop(repeated draws on their own streams)
        var qw = RsDraw(RSD_OP_WEIGHTED, 0, 5, UInt64(2026), UInt64(1000 + rep))
        qw.take = 3
        # weights 0.7, 0.1, 0.1, 0, 0.1 as their logs (the zero weight's log is -inf)
        var logp: List[Float32] = [-0.35667494, -2.3025851, -2.3025851, 0.0, -2.3025851]
        logp[3] = bitcast[DType.float32](UInt32(0xFF800000))
        qw.p0 = logp^
        var w = _counts(qw^, 3)
        require(w[0] != w[1] and w[0] != w[2] and w[1] != w[2], "weighted choice drew an index twice")
        for j in range(3):  # small-loop(the kept indices)
            require(Int(w[j]) != 3, "weighted choice drew a zero weight")
        if Int(w[0]) == 0:
            first_heavy += 1
    _near(Float64(first_heavy) / 256.0, 0.7, sqrt(0.21 / 256.0), "weighted choice: the 0.7 entry first")
