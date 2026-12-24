# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The matrix exponential over the six scales the old Python test swept (audit parity-tests E, chunk 6, 2026-12-09;
from e8b04101e1^ bindings/mojolearn/tests/test_pmx_numerics.py `test_expm_against_taylor`): a fixed 5 x 5 matrix with
entries in [-1, 1) times 0.001, 0.05, 0.4, 1.5, 6 and 40 (every degree branch of the scaled Pade/Taylor and, at 40,
many squarings), through pkpd/expm_bodies.mojo `pk_expm` (the body every column runs), against this check's own
float64 reference: scale by 2^-12, 30 Taylor terms, 12 squarings, of the float32-rounded input (the old test's
reference, written here). Tolerance: the old test's, 5e-5 times the largest reference word. checks/native_tests/
pkpd_check.mojo covers a 4 x 4 matrix at two scales only.

Every scale is an independent unit across the host cores (`check_cases`).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_MMAX
from pkpd.expm_call import PK_EXPM_OK
from pkpd.expm_bodies import pk_expm, pk_expm_ws_words

comptime _N = 5
comptime PARITY_EXPM_SCALES = 6


def _fp(mut v: List[Float32]) -> FPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _ip(mut v: List[Int32]) -> IPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _scale(unit: Int) -> Float32:
    if unit == 0:
        return 0.001
    if unit == 1:
        return 0.05
    if unit == 2:
        return 0.4
    if unit == 3:
        return 1.5
    if unit == 4:
        return 6.0
    return 40.0


def _base() -> List[Float32]:
    """A fixed matrix with entries in [-1, 1) (64-bit LCG, top 24 bits), column-major."""
    var a = List[Float32](length=_N * _N, fill=Float32(0))
    var state = UInt64(0x9E3779B97F4A7C15) ^ UInt64(3)
    for i in range(_N * _N):  # small-loop: 25 words
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        a[i] = Float32(Int((state >> 40) & 0xFFFFFF)) / Float32(8388608.0) - Float32(1.0)
    return a^


def _expm64(a: List[Float32], n: Int) -> List[Float64]:
    var m = List[Float64](length=n * n, fill=0.0)
    for i in range(n * n):  # small-loop: the matrix
        m[i] = Float64(a[i]) / 4096.0
    var acc = List[Float64](length=n * n, fill=0.0)
    var term = List[Float64](length=n * n, fill=0.0)
    for i in range(n):  # small-loop: the diagonal
        acc[i + i * n] = 1.0
        term[i + i * n] = 1.0
    for k in range(1, 31):  # small-loop: the Taylor terms
        var nxt = List[Float64](length=n * n, fill=0.0)
        for j in range(n):  # small-loop: columns
            for i in range(n):  # small-loop: rows
                var s = 0.0
                for q in range(n):  # small-loop: the inner product
                    s += term[i + q * n] * m[q + j * n]
                nxt[i + j * n] = s / Float64(k)
        term = nxt^
        for i in range(n * n):  # small-loop: the matrix
            acc[i] += term[i]
    for _ in range(12):  # small-loop: the squarings
        var sq = List[Float64](length=n * n, fill=0.0)
        for j in range(n):  # small-loop: columns
            for i in range(n):  # small-loop: rows
                var s = 0.0
                for q in range(n):  # small-loop: the inner product
                    s += acc[i + q * n] * acc[q + j * n]
                sq[i + j * n] = s
        acc = sq^
    return acc^


def expm_scale_case(unit: Int) raises:
    var base = _base()
    var a = List[Float32](length=_N * _N, fill=Float32(0))
    var s = _scale(unit)
    for i in range(_N * _N):  # small-loop: the matrix
        a[i] = base[i] * s
    var want = _expm64(a, _N)
    var src = a.copy()
    var dst = List[Float32](length=_N * _N, fill=Float32(0))
    var ws = List[Float32](length=pk_expm_ws_words(_N), fill=Float32(0))
    var piv = List[Int32](length=PK_MMAX, fill=Int32(0))
    var status = pk_expm(_fp(ws), 0, _ip(piv), 0, _N, _fp(src), 0, _fp(dst), 0)
    require(status == PK_EXPM_OK, "pk_expm status " + String(status) + " at scale " + String(s))
    var big = 0.0
    for i in range(_N * _N):  # small-loop: the matrix
        big = max(big, abs(want[i]))
    for i in range(_N * _N):  # small-loop: the matrix
        require(abs(Float64(dst[i]) - want[i]) <= 5e-5 * big, "expm word " + String(i) + " at scale " + String(s)
                + ": " + String(dst[i]) + " vs " + String(want[i]))
    _ = ws
    _ = piv
    _ = src


def test_expm_against_float64_taylor_at_six_scales() raises:
    check_cases("parity_pmx_expm", PARITY_EXPM_SCALES, expm_scale_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
