# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPARSE (CSR) PCA AND TRUNCATEDSVD across columns (lane sc-sparse-pca-1, 2026-11-28): the GPU binding's
solvers (DevExec / DevRDev / RES True: the products, the transpose, the moments and the covariance on the
device) give the SAME BYTES as the host column's (HostExec / NoRDev / RES False) on the same CSR, for the exact
covariance fit, the randomized PCA fit (tall and wide), the randomized TruncatedSVD fit, and the projection.
That is the identical contract of x_decomp/csr_cells.mojo (one body per operation, fixed folds) checked directly.

Fail-proof edit (must fail): in `csr_gram_block_kernel` swap the block order of two blocks (a 5000-row fixture
has three row blocks), or contract the multiply-add in `csr_dot_cell` on the device only.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases_serial, require
from checks.native_tests.csr_pca_fixture import CsrFixture as _Fixture, CsrOut as _Out
from x_decomp.cells import F32Ptr
from x_decomp.device import DevExec
from x_decomp.host import HostExec
from x_decomp.pca_randomized import NoRDev
from x_decomp.pca_randomized_dev import DevRDev
from x_decomp.csr_pca import csr_cov_fit_run, csr_project_run, csr_randomized_fit_run

comptime CASES = 4


def _same(a: List[Float32], b: List[Float32], what: String) raises:
    require(len(a) == len(b), what + ": lengths differ")
    for i in range(len(a)):  # small-loop(fixture outputs)
        require(a[i] == b[i] or (a[i] != a[i] and b[i] != b[i]), what + ": word " + String(i) + " differs")


def _cov() raises:
    var f = _Fixture(5000, 20, 11)
    var k = 7
    var g = _Out(k, f.d)
    var h = _Out(k, f.d)
    g.noise = csr_cov_fit_run[DevExec, DevRDev, True](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), g.c(),
        Int(g.mean.unsafe_ptr()), g.e(), g.r(), g.s(), 0, k, 0)
    h.noise = csr_cov_fit_run[HostExec, NoRDev, False](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), h.c(),
        Int(h.mean.unsafe_ptr()), h.e(), h.r(), h.s(), 0, k, 0)
    _same(g.comps, h.comps, "covariance components")
    _same(g.ev, h.ev, "covariance explained variance")
    _same(g.mean, h.mean, "covariance mean")
    require(g.noise == h.noise, "covariance noise variance")
    _ = f^  # keep alive: both fits read the fixture through raw addresses


def _randomized(n: Int, d: Int, k: Int, center: Bool, what: String) raises:
    var f = _Fixture(n, d, 12)
    var g = _Out(k, f.d)
    var h = _Out(k, f.d)
    var proj_g = List[Float32](length=n * k, fill=Float32(0))
    var proj_h = List[Float32](length=n * k, fill=Float32(0))
    _ = csr_randomized_fit_run[DevExec, DevRDev, True](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), center, g.c(),
        Int(g.mean.unsafe_ptr()) if center else 0, g.e(), g.r(), g.s(), Int(proj_g.unsafe_ptr()), k, 10, 4, False,
        5, 0)
    _ = csr_randomized_fit_run[HostExec, NoRDev, False](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), center, h.c(),
        Int(h.mean.unsafe_ptr()) if center else 0, h.e(), h.r(), h.s(), Int(proj_h.unsafe_ptr()), k, 10, 4, False,
        5, 0)
    _same(g.comps, h.comps, what + " components")
    _same(g.sing, h.sing, what + " singular values")
    _same(g.ev, h.ev, what + " explained variance")
    _same(proj_g, proj_h, what + " projection")
    _ = f^  # keep alive: both fits read the fixture through raw addresses


def _project() raises:
    var f = _Fixture(700, 9, 13)
    var k = 3
    var w = List[Float32](length=k * f.d, fill=Float32(0.25))
    var mu = List[Float32](length=f.d, fill=Float32(0.5))
    var g = List[Float32](length=f.n * k, fill=Float32(0))
    var h = List[Float32](length=f.n * k, fill=Float32(0))
    csr_project_run[DevExec, DevRDev, True](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), Int(w.unsafe_ptr()),
        Int(mu.unsafe_ptr()), Int(g.unsafe_ptr()), k, 0)
    csr_project_run[HostExec, NoRDev, False](f.p(), f.i(), f.v(), f.n, f.d, f.nnz(), Int(w.unsafe_ptr()),
        Int(mu.unsafe_ptr()), Int(h.unsafe_ptr()), k, 0)
    _same(g, h, "projection")
    _ = f^  # keep alive: both projections read these through raw addresses
    _ = mu^
    _ = w^


def _case(unit: Int) raises:
    if unit == 0:
        _cov()
    elif unit == 1:
        _randomized(3000, 18, 5, True, "pca randomized")
    elif unit == 2:
        _randomized(12, 40, 4, False, "tsvd randomized wide")
    else:
        _project()


def test_csr_pca_columns() raises:
    check_cases_serial("csr_pca_columns", CASES, _case)


def main() raises:
    var suite = TestSuite()
    suite.test[test_csr_pca_columns]()
    suite^.run()
