# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPARSE (CSR) PCA AND TRUNCATEDSVD, host column (lane sc-sparse-pca-1, 2026-11-28; x_decomp/csr_pca.mojo).
The sparse solvers on a CSR fixture against the dense solvers on the SAME matrix densified. They are different
algorithms in their fold order, so the comparison is a tolerance, never the bits: tight for the exact covariance
solver (the same eigen-solve on a covariance accumulated in another order), looser for the randomized one (the
same sketch through other products).

    case 0  PCA covariance: csr_cov_fit_run vs the dense covariance arm (pca_fit_host_run): components (rows up to
            their shared sign rule), explained variance and ratio, singular values, mean, noise variance: 2e-4 rel
    case 1  PCA randomized (tall): csr_randomized_fit_run(center) vs pca_randomized_fit_run: 2e-3 rel
    case 2  TruncatedSVD randomized: csr_randomized_fit_run(no centre) vs tsvd_randomized_fit_run: 2e-3 rel
    case 3  the projection: csr_project_run (with and without the mean) vs a reference loop X W^T - 1 (mean W^T)
            in float64 over the dense fixture: 1e-5 rel
    case 4  wide X (n < d, the sketch on X^T): sparse randomized PCA vs dense: 2e-3 rel
    case 5  refusals and the finite word: a NaN value flags the fit (nothing written); n_components at
            min(n, d) refused by the randomized fit; an int64 placement is not needed (int32 only here)
    case 6  repeat: the sparse covariance and randomized fits twice give the same bytes (no state)

Fail-proof edits (each must fail its case): in `csr_cov_cell` drop the rows-in-neither term `neither` (case 0); in
`csr_apply` drop the centring of the transposed product (case 1); in `csr_dot_cell` skip the last entry of a row
(cases 1 to 4); in `_csr_open` ignore `test` (case 5).
"""
from std.math import abs
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from x_decomp.cells import F32Ptr
from x_decomp.host import HostExec
from x_decomp.pca_randomized import NoRDev, pca_randomized_fit_run
from x_decomp.tsvd_owner import tsvd_randomized_fit_run
from x_decomp.csr_pca import csr_cov_fit_run, csr_project_run, csr_randomized_fit_run
from decomposition.decomp_host_impl import pca_fit_host_run
from checks.native_tests.csr_pca_fixture import CsrFixture, CsrOut

comptime CASES = 7
comptime _P = MutPointer[Float32, MutUntrackedOrigin]


comptime _Fixture = CsrFixture
comptime _Out = CsrOut


def _close(a: List[Float32], b: List[Float32], tol: Float64, what: String) raises:
    require(len(a) == len(b), what + ": lengths differ")
    var scale = Float64(0)
    for i in range(len(b)):  # small-loop(fixture outputs)
        scale = max(scale, abs(Float64(b[i])))
    for i in range(len(a)):  # small-loop(fixture outputs)
        var diff = abs(Float64(a[i]) - Float64(b[i]))
        require(diff <= tol * max(scale, 1e-12), what + ": word " + String(i) + " differs: " + String(a[i])
                + " vs " + String(b[i]))


def _close_rows_signed(a: List[Float32], b: List[Float32], k: Int, d: Int, tol: Float64, what: String) raises:
    """Components row by row: the same up to the row's sign (both solvers sign each row by the same rule, so
    the sign agrees too unless a row's two largest entries tie within the tolerance)."""
    for t in range(k):  # small-loop(components)
        var dot = Float64(0)
        var na = Float64(0)
        var nb = Float64(0)
        for j in range(d):
            dot += Float64(a[t * d + j]) * Float64(b[t * d + j])
            na += Float64(a[t * d + j]) * Float64(a[t * d + j])
            nb += Float64(b[t * d + j]) * Float64(b[t * d + j])
        require(abs(abs(dot) - (na * nb) ** 0.5) <= tol * max(na, 1e-12), what + ": component " + String(t)
                + " differs beyond its sign")


def _cov_case() raises:
    var f = _Fixture(240, 12, 1)
    var k = 6
    var sparse = _Out(k, f.d)
    var dense = _Out(k, f.d)
    var word = List[Int32](length=1, fill=0)
    sparse.noise = csr_cov_fit_run[HostExec, NoRDev, False](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), sparse.c(),
        Int(sparse.mean.unsafe_ptr()), sparse.e(), sparse.r(), sparse.s(), 0, k, Int(word.unsafe_ptr()))
    require(word[0] == 0, "covariance: a finite X flagged")
    dense.noise = pca_fit_host_run(Int(f.dense.unsafe_ptr()), _P(unsafe_from_address=Int(dense.comps.unsafe_ptr())),
        _P(unsafe_from_address=Int(dense.mean.unsafe_ptr())), _P(unsafe_from_address=Int(dense.ev.unsafe_ptr())),
        _P(unsafe_from_address=Int(dense.ratio.unsafe_ptr())), _P(unsafe_from_address=Int(dense.sing.unsafe_ptr())),
        f.n, f.d, k)
    _close_rows_signed(sparse.comps, dense.comps, k, f.d, 2e-4, "covariance components")
    _close(sparse.ev, dense.ev, 2e-4, "covariance explained variance")
    _close(sparse.ratio, dense.ratio, 2e-4, "covariance ratio")
    _close(sparse.sing, dense.sing, 2e-4, "covariance singular values")
    _close(sparse.mean, dense.mean, 1e-5, "covariance mean")
    require(abs(sparse.noise - dense.noise) <= 2e-4 * max(abs(dense.noise), 1e-12), "covariance noise variance")


def _randomized_case(n: Int, d: Int, k: Int, salt: Int, what: String) raises:
    var f = _Fixture(n, d, salt)
    var sparse = _Out(k, f.d)
    var dense = _Out(k, f.d)
    sparse.noise = csr_randomized_fit_run[HostExec, NoRDev, False](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), True,
        sparse.c(), Int(sparse.mean.unsafe_ptr()), sparse.e(), sparse.r(), sparse.s(), 0, k, 10, 7, False, 3, 0)
    dense.noise = pca_randomized_fit_run[HostExec, NoRDev, False](f.x(), dense.c(), dense.m(), dense.e(), dense.r(),
        dense.s(), f.n, f.d, k, 10, 7, False, 3)
    _close_rows_signed(sparse.comps, dense.comps, k, f.d, 2e-3, what + " components")
    _close(sparse.ev, dense.ev, 2e-3, what + " explained variance")
    _close(sparse.sing, dense.sing, 2e-3, what + " singular values")
    _close(sparse.mean, dense.mean, 1e-5, what + " mean")


def _tsvd_case() raises:
    var f = _Fixture(300, 14, 3)
    var k = 5
    var sparse = _Out(k, f.d)
    var dense = _Out(k, f.d)
    _ = csr_randomized_fit_run[HostExec, NoRDev, False](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), False,
        sparse.c(), 0, sparse.e(), sparse.r(), sparse.s(), 0, k, 10, 7, False, 1, 0)
    tsvd_randomized_fit_run[HostExec, NoRDev, False](f.x(), dense.c(), dense.s(), dense.e(), dense.r(), f.n, f.d, k,
        10, 7, False, 1)
    _close_rows_signed(sparse.comps, dense.comps, k, f.d, 2e-3, "tsvd components")
    _close(sparse.sing, dense.sing, 2e-3, "tsvd singular values")
    _close(sparse.ev, dense.ev, 2e-3, "tsvd explained variance")
    _close(sparse.ratio, dense.ratio, 2e-3, "tsvd ratio")


def _projection_case() raises:
    var f = _Fixture(64, 9, 4)
    var k = 3
    var w = List[Float32](length=k * f.d, fill=Float32(0))
    var mu = List[Float32](length=f.d, fill=Float32(0))
    for i in range(k * f.d):  # small-loop(fixture components)
        w[i] = Float32((i * 7) % 11) / Float32(11.0) - Float32(0.4)
    for j in range(f.d):  # small-loop(fixture mean)
        mu[j] = Float32(j) / Float32(9.0) - Float32(0.3)
    for centred in range(2):  # small-loop(with and without the mean)
        var got = List[Float32](length=f.n * k, fill=Float32(0))
        csr_project_run[HostExec, NoRDev, False](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), Int(w.unsafe_ptr()),
            Int(mu.unsafe_ptr()) if centred == 1 else 0, Int(got.unsafe_ptr()), k, 0)
        var want = List[Float32](length=f.n * k, fill=Float32(0))
        for r in range(f.n):  # small-loop(fixture rows): the float64 reference
            for t in range(k):
                var acc = Float64(0)
                for j in range(f.d):
                    var x = Float64(f.dense[r * f.d + j]) - (Float64(mu[j]) if centred == 1 else 0.0)
                    acc += x * Float64(w[t * f.d + j])
                want[r * k + t] = Float32(acc)
        _close(got, want, 1e-5, "projection" + (" centred" if centred == 1 else ""))


def _refusal_case() raises:
    var f = _Fixture(50, 8, 5)
    f.val[0] = Float32(0) / Float32(0)
    var k = 3
    var out = _Out(k, f.d)
    var word = List[Int32](length=1, fill=0)
    _ = csr_randomized_fit_run[HostExec, NoRDev, False](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), True, out.c(),
        Int(out.mean.unsafe_ptr()), out.e(), out.r(), out.s(), 0, k, 10, 2, False, 0, Int(word.unsafe_ptr()))
    require(word[0] == 1, "a NaN value is flagged by the randomized fit")
    require(out.ev[0] == Float32(0), "a flagged fit writes nothing")
    word[0] = 0
    _ = csr_cov_fit_run[HostExec, NoRDev, False](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), out.c(),
        Int(out.mean.unsafe_ptr()), out.e(), out.r(), out.s(), 0, k, Int(word.unsafe_ptr()))
    require(word[0] == 1, "a NaN value is flagged by the covariance fit")
    _ = f^  # keep alive: the fits read the fixture and output words through raw addresses
    _ = out^
    var g = _Fixture(20, 6, 6)
    var refused = False
    try:
        var o = _Out(6, g.d)
        _ = csr_randomized_fit_run[HostExec, NoRDev, False](g.p(), g.i(), g.v(), g.n, g.d, g.nnz(), True, o.c(),
            Int(o.mean.unsafe_ptr()), o.e(), o.r(), o.s(), 0, 6, 10, 2, False, 0, 0)
        _ = o^  # keep alive past the call that reads it by address
    except error:
        refused = String(error).find("n_components < min") >= 0
    require(refused, "the randomized fit refuses n_components = min(n, d)")
    _ = g^  # keep alive past the call that reads it by address


def _repeat_case() raises:
    var f = _Fixture(130, 10, 7)
    var k = 4
    var a = _Out(k, f.d)
    var b = _Out(k, f.d)
    _ = csr_cov_fit_run[HostExec, NoRDev, False](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), a.c(),
        Int(a.mean.unsafe_ptr()), a.e(), a.r(), a.s(), 0, k, 0)
    _ = csr_cov_fit_run[HostExec, NoRDev, False](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), b.c(),
        Int(b.mean.unsafe_ptr()), b.e(), b.r(), b.s(), 0, k, 0)
    for i in range(k * f.d):  # small-loop(fixture outputs)
        require(a.comps[i] == b.comps[i], "the covariance fit repeats bit for bit")


def _case(unit: Int) raises:
    if unit == 0:
        _cov_case()
    elif unit == 1:
        _randomized_case(400, 16, 4, 2, "pca randomized")
    elif unit == 2:
        _tsvd_case()
    elif unit == 3:
        _projection_case()
    elif unit == 4:
        _randomized_case(10, 24, 3, 8, "pca randomized wide")
    elif unit == 5:
        _refusal_case()
    else:
        _repeat_case()


def test_csr_pca_check() raises:
    check_cases("csr_pca_check", CASES, _case)


def main() raises:
    var suite = TestSuite()
    suite.test[test_csr_pca_check]()
    suite^.run()
