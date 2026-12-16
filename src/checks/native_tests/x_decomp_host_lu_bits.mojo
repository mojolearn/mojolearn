# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host column's LU (x_decomp/host.mojo HostExec.lu, x_decomp/host_simd.mojo lu_rows) and its right-looking
lu_solve (HostExec.lu_solve -> lu_solve_rl -> x_decomp/cells.mojo trs_tri_cols) against the decomp lane's host oracles
(x_decomp/checks/xd_oracles.mojo `oracle_lu`, `oracle_lu_solve`, `oracle_lu_solve_t`), bit for bit, on the CPU column
(lane faults r2-linalg, 2026-12-07).

x_decomp/checks/dense_check.mojo holds the same host bodies to the same oracles, but beside the device column, so it
builds and runs on a GPU build only; this driver is the CPU column's. `identical` is a bit-exact contract, so a change
of rounding (a split multiply-add, a reversed fold) or of the pivot tie rule is a failure here. Each fixture first shows
it SEPARATES the pinned spelling from the alternative (`require_separates`), so an equality means something:
  0  LU n = 100 past the SIMD width (lu_rows' vector body): fused vs split trailing update
  1  LU with exact pivot ties (dense_check's `tie_matrix`, n = 9) and a tie below the diagonal by hand
     ([[1, 0, 0], [2, 1, 0], [-2, 0, 1]]: pivots [1, 2, 2], LAPACK's first-of-equals rule)
  2  lu_solve 'N' and 'T', n = 9, five right-hand sides: the forward fold ascending vs descending
The three fixtures are independent units across the host cores (`check_cases`).

    tools/with_identical_mode.sh pixi run mojo run -I . checks/native_tests/x_decomp_host_lu_bits.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases
from x_decomp.checks.xd_oracles import oracle_lu, oracle_lu_solve, oracle_lu_solve_t
from x_decomp.checks.seam_util import count_diff_f32, count_diff_i32, iptr, ptr, require_separates, same, seam_fixture, zeros
from x_decomp.checks.dense_check import tie_matrix
from x_decomp.host import HostExec


comptime HOST_LU_FIXTURES = 3


def _lu_wide() raises:
    """lu_rows' SIMD body: n = 100, diagonally loaded so no pivot is near zero."""
    var ln = 100
    var la = seam_fixture(ln, ln, UInt64(90))
    for i in range(ln):
        la[i * ln + i] = la[i * ln + i] + Float32(3)
    var lw = oracle_lu(la, ln)
    var lw_split = oracle_lu(la, ln, 2)
    require_separates("host LU fused vs split trailing update", count_diff_f32(lw[0], lw_split[0]))
    var lh = la.copy()
    var lp = List[Int32](length=ln, fill=Int32(0))
    var linfo = zeros(1)
    HostExec.lu(ptr(lh), iptr(lp), ptr(linfo), ln)
    _ = linfo^  # keep-alive: an address helper's argument (LASTUSE helpers)
    same("host LU factor n 100", count_diff_f32(lh, lw[0]))
    same("host LU pivots n 100", count_diff_i32(lp, lw[1]))


def _lu_ties() raises:
    """The pivot tie rule: ties to the LOWEST row (strict >)."""
    var n = 9
    var a = tie_matrix(n)
    var want = oracle_lu(a, n)
    var alt = oracle_lu(a, n, 1)
    require_separates("5307 pivot tie (lowest row vs last)", count_diff_i32(want[1], alt[1]))
    var lu_h = a.copy()
    var piv_h = List[Int32](length=n, fill=Int32(0))
    var info = zeros(1)
    HostExec.lu(ptr(lu_h), iptr(piv_h), ptr(info), n)
    same("5307 lu pivots host", count_diff_i32(piv_h, want[1]))
    same("5307 lu factors host", count_diff_f32(lu_h, want[0]))
    # by hand: step 0 meets |2| at rows 1 and 2 (row 0 holds 1), takes row 1; after the elimination column 1 holds
    # -0.5 (row 1) and 1 (row 2), so step 1 takes row 2; every word below is exact
    var a3: List[Float32] = [1.0, 0.0, 0.0, 2.0, 1.0, 0.0, -2.0, 0.0, 1.0]
    var w3: List[Float32] = [2.0, 1.0, 0.0, -1.0, 1.0, 1.0, 0.5, -0.5, 0.5]
    var p3: List[Int32] = [1, 2, 2]
    var lu3 = a3.copy()
    var piv3 = List[Int32](length=3, fill=Int32(0))
    HostExec.lu(ptr(lu3), iptr(piv3), ptr(info), 3)
    _ = info^  # keep-alive: an address helper's argument (LASTUSE helpers)
    same("5307 lu tie below the diagonal, pivots host", count_diff_i32(piv3, p3))
    same("5307 lu tie below the diagonal, factors host", count_diff_f32(lu3, w3))


def _lu_solve() raises:
    """lu_solve 'N' and 'T' (DEVIATION 5308's folds) on the tie matrix's factors."""
    var n = 9
    var nrhs = 5
    var f = oracle_lu(tie_matrix(n), n)
    var bsrc = seam_fixture(n, nrhs, 13)
    for t in range(len(bsrc)):
        if abs(bsrc[t]) > Float32(100):
            bsrc[t] = bsrc[t] * Float32(1e-6)
    var want = oracle_lu_solve(f[0], f[1], bsrc, n, nrhs)
    require_separates("5308 lu_solve forward order", count_diff_f32(want, oracle_lu_solve(f[0], f[1], bsrc, n, nrhs, 2)))
    var xh = bsrc.copy()
    HostExec.lu_solve(ptr(f[0]), iptr(f[1]), ptr(xh), n, nrhs)
    same("5308 lu_solve host", count_diff_f32(xh, want))
    var want_t = oracle_lu_solve_t(f[0], f[1], bsrc, n, nrhs)
    require_separates("5308 lu_solve 'T' forward order", count_diff_f32(want_t, oracle_lu_solve_t(f[0], f[1], bsrc, n, nrhs, 2)))
    var xth = bsrc.copy()
    HostExec.lu_solve(ptr(f[0]), iptr(f[1]), ptr(xth), n, nrhs, 1)
    _ = f^  # keep-alive: an address helper's argument (LASTUSE helpers)
    same("5308 lu_solve trans host", count_diff_f32(xth, want_t))


def check_unit(unit: Int) raises:
    if unit == 0:
        _lu_wide()
    elif unit == 1:
        _lu_ties()
    else:
        _lu_solve()


def test_host_lu_bits() raises:
    check_cases("x_decomp host LU bits", HOST_LU_FIXTURES, check_unit)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
