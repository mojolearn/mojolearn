# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The core's exact float64 sum against its definition (audit parity-tests E, chunk 6, 2026-12-09; from e8b04101e1^
bindings/mojolearn/tests/test_portable_math_fast.py `test_fsum_fast_path_is_the_exact_sum`). `fsum_f64`
(core/array_helpers_impl.mojo) is the helper the products sum with (nearest-centroid shrink, labels, the voting
meta-estimators): the exact sum rounded once to nearest-even, the last NaN, one kind of infinity, +0.0 for a zero sum,
status 1 for +inf with -inf or a finite exact sum outside binary64.

    test_fsum_edge_cases     the old test's literal lists, each sum written out: [-0.0] and [-0.0, -0.0] -> +0.0;
                             [1, -1] -> +0.0; ten 0.1 -> 1.0; [1e308, 1e308, -1e308] -> 1e308 (an intermediate
                             overflow, a finite exact sum); [1e308, 1e308] -> status 1; [inf] -> inf; [-inf, 1] ->
                             -inf; [inf, -inf] -> status 1; [nan, 1] and [1, -nan] -> that NaN's words;
                             [2^-1074, 2^-1074, -2024 2^-1074] -> -2022 2^-1074 (subnormal); [1e16, 1, -1e16] -> 1;
                             [2^53, 1, 1] -> 2^53 + 2; [2^53, 1] -> 2^53 (the tie to even)
    test_fsum_random_sweep   the old test's 3,900-odd random lists (seed 20260928, 1 to 48 terms of every magnitude,
                             subnormals and powers of two), their exact sums pinned by tools/oracle/gen_parity_fsum.py
                             in fixtures/parity_fsum/: every status, and every sum word for word

Every case is an independent unit across the host cores (`check_cases`). The old test's Python-only inputs (ints, a
bool, an int beyond binary64, an iterator, a tuple) were the old Python helper's conversions and went with it.
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, fixture_path, read_fixture_bytes, read_i32_file, require
from core.array_helpers_impl import fsum_f64

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime PARITY_FSUM_EDGE_CASES = 15


def _sum(mut terms: List[Float64], mut status: Int) -> Float64:
    var dst: List[Float64] = [0.0]
    status = fsum_f64(_F64P(unsafe_from_address=Int(terms.unsafe_ptr())),
                      _F64P(unsafe_from_address=Int(dst.unsafe_ptr())), len(terms))
    var value = dst[0]
    _ = terms
    return value


def _f(bits: UInt64) -> Float64:
    return bitcast[DType.float64](bits)


def _expect_words(mut terms: List[Float64], want: Float64, what: String) raises:
    var status = -1
    var got = _sum(terms, status)
    require(status == 0, what + ": status " + String(status))
    require(bitcast[DType.uint64](got) == bitcast[DType.uint64](want), what + ": got " + String(got) + ", want "
            + String(want))


def _expect_refused(mut terms: List[Float64], what: String) raises:
    var status = -1
    _ = _sum(terms, status)
    require(status == 1, what + ": status " + String(status) + ", want 1")


def edge_case(unit: Int) raises:
    var inf = _f(0x7FF0000000000000)
    var ninf = _f(0xFFF0000000000000)
    var nan = _f(0x7FF8000000000000)
    var neg_nan = _f(0xFFF8000000000000)
    var two53 = Float64(9007199254740992.0)
    if unit == 0:
        var t: List[Float64] = [-0.0]
        _expect_words(t, 0.0, "[-0.0]")
    elif unit == 1:
        var t: List[Float64] = [-0.0, -0.0]
        _expect_words(t, 0.0, "[-0.0, -0.0]")
    elif unit == 2:
        var t: List[Float64] = [1.0, -1.0]
        _expect_words(t, 0.0, "[1, -1]")
    elif unit == 3:
        var t = List[Float64](length=10, fill=0.1)
        _expect_words(t, 1.0, "ten 0.1")
    elif unit == 4:
        var t: List[Float64] = [1e308, 1e308, -1e308]
        _expect_words(t, 1e308, "[1e308, 1e308, -1e308]")
    elif unit == 5:
        var t: List[Float64] = [1e308, 1e308]
        _expect_refused(t, "[1e308, 1e308]")
    elif unit == 6:
        var t: List[Float64] = [inf]
        _expect_words(t, inf, "[inf]")
    elif unit == 7:
        var t: List[Float64] = [ninf, 1.0]
        _expect_words(t, ninf, "[-inf, 1]")
    elif unit == 8:
        var t: List[Float64] = [inf, ninf]
        _expect_refused(t, "[inf, -inf]")
    elif unit == 9:
        var t: List[Float64] = [nan, 1.0]
        _expect_words(t, nan, "[nan, 1]")
    elif unit == 10:
        var t: List[Float64] = [1.0, neg_nan]
        _expect_words(t, neg_nan, "[1, -nan]")
    elif unit == 11:
        # 5e-324 is 1 x 2^-1074; 1e-320 is 2024 x 2^-1074; the sum -2022 x 2^-1074 (0x7E6 with the sign bit)
        var t: List[Float64] = [_f(1), _f(1), -_f(0x7E8)]
        _expect_words(t, _f(0x80000000000007E6), "subnormal sum")
    elif unit == 12:
        var t: List[Float64] = [1e16, 1.0, -1e16]
        _expect_words(t, 1.0, "[1e16, 1, -1e16]")
    elif unit == 13:
        var t: List[Float64] = [two53, 1.0, 1.0]
        _expect_words(t, 9007199254740994.0, "[2^53, 1, 1]")
    else:
        var t: List[Float64] = [two53, 1.0]
        _expect_words(t, two53, "[2^53, 1]")


def test_fsum_edge_cases() raises:
    check_cases("parity_fsum edge", PARITY_FSUM_EDGE_CASES, edge_case)


def _f64_file(path: String) raises -> List[Float64]:
    var raw = read_fixture_bytes(path)
    require(len(raw) % 8 == 0, path + ": not float64 words")
    var n = len(raw) // 8
    var values = List[Float64](length=n, fill=0.0)
    for i in range(n):  # driver-loop: over the fixture's words (a few hundred kilobytes, read once)
        var w = UInt64(0)
        for b in range(8):  # small-loop: the word's bytes
            w |= UInt64(raw[8 * i + b]) << UInt64(8 * b)
        values[i] = bitcast[DType.float64](w)
    return values^


def test_fsum_random_sweep() raises:
    var counts = read_i32_file(fixture_path("parity_fsum", "counts.i32"))
    var status = read_i32_file(fixture_path("parity_fsum", "status.i32"))
    var terms = _f64_file(fixture_path("parity_fsum", "terms.f64"))
    var want = _f64_file(fixture_path("parity_fsum", "want.f64"))
    var n = len(counts)
    require(n > 3000 and len(status) == n and len(want) == n, "parity_fsum fixtures disagree on the case count")
    var starts = List[Int](length=n + 1, fill=0)
    for i in range(n):  # driver-loop: the cases' offsets (a prefix sum, before the parallel run)
        starts[i + 1] = starts[i] + Int(counts[i])
    require(starts[n] == len(terms), "parity_fsum: terms.f64 does not hold every case's terms")
    var cp = counts.unsafe_ptr()
    var sp = status.unsafe_ptr()
    var tp = terms.unsafe_ptr()
    var wp = want.unsafe_ptr()
    var op = starts.unsafe_ptr()

    def one(unit: Int) raises {imm cp, imm sp, imm tp, imm wp, imm op}:
        var k = Int(cp[unit])
        var case_terms = List[Float64](length=k, fill=0.0)
        for j in range(k):  # small-loop: the case's terms (at most 48)
            case_terms[j] = tp[op[unit] + j]
        var got_status = -1
        var got = _sum(case_terms, got_status)
        require(got_status == Int(sp[unit]), "case " + String(unit) + ": status " + String(got_status) + ", want "
                + String(sp[unit]))
        if got_status == 0:
            require(bitcast[DType.uint64](got) == bitcast[DType.uint64](wp[unit]),
                    "case " + String(unit) + ": sum " + String(got) + ", want " + String(wp[unit]))

    check_cases("parity_fsum sweep", n, one)
    _ = counts
    _ = status
    _ = terms
    _ = want
    _ = starts


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
