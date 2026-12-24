# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The dense linear algebra against its pinned NumPy / SciPy fixtures (lane oracle-G3b, 2026-12-04).

`linalg.expm`, `linalg.expm_multiply`, `Cholesky`, `solve`, `lu_factor`, `lu_solve`, `lstsq`, `linalg.qr`,
`linalg.eigh`, `linalg.svd` and `linalg.svdvals` each have one file under checks/oracle_fixtures/linalg_dense/
(written once, offline, by tools/oracle/gen_linalg_dense.py; the file names the reference and its version). Every
case runs the host column's RUN of its door:
  - expm / expm_multiply: pkpd/units.mojo `pk_expm_unit` / `pk_expm_affine_unit` (the units pkpd/pkpd_host_run.mojo
    runs across the host cores; A row-major as the door hands it),
  - Cholesky: cholesky/host/chol_oracle.mojo `chol_host_potrf`, `chol_host_solve` (the CPU fit and solve),
  - solve / lu_factor / lu_solve / lstsq: the door's host-kit steps (bindings/linalg_decomp_native_pack.mojo) on a
    DKit over the host x_decomp image with the entries the host binding exports (`x_decomp_idn_flags`):
    `ld_gesv_run` or `kit.lu` + `ld_lu_solve_run`, `kit.lu`, `ld_lstsq_run`,
  - qr / eigh / svd / svdvals: the door's routes on the LinKit of the host image (linalg_numpy_cases.mojo
    `qr_mode`, `qr_r_route`, `eigh_route`, `svd_route`, `svdvals_route`, with the host qr_r / svdvals bodies).
Sign conventions (gen_linalg_dense.py docstring): diag(R) >= 0 for qr; each singular / eigen vector's entry of
largest magnitude positive. The files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_linalg_dense.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, OracleFile, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.entry_table import EntryRef, entry_ref_word, entry_ref_call
from core.hostptr import f32_ptr
from x_decomp.descriptor_schema import XD_OPERATION_COUNT, XD_CAPABILITIES
from x_decomp.descriptor_host import x_decomp_host_v1
from x_decomp.linalg_host_impl import qr_r_host_run, svdvals_host_run
from x_decomp.linalg_ops_kit_run import LinKit
from x_decomp.decomp_kit_run import DKit, DK_HAS_IDN_FLAGS
from x_decomp.linalg_decomp_run import LstsqOut, ld_gesv_run, ld_lu_solve_run, ld_lstsq_run
from checks.native_tests.linalg_numpy_cases import (
    NumpyLinalgCalls, qr_mode, qr_r_route, eigh_route, svd_route, svdvals_route,
)
from cholesky.host.chol_oracle import chol_host_potrf, chol_host_solve, chol_host_jitter_pinned
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_MMAX
from pkpd.expm_call import PK_EXPM_OK
from pkpd.expm_bodies import pk_expm_ws_words
from pkpd.units import pk_expm_unit, pk_expm_affine_unit
from pkpd.pkpd_dispatch import pkpd_affine_words

comptime LINALG_DENSE_ORACLE_FILES = 11


struct HostLinalg(NumpyLinalgCalls):
    """The host column's qr_r and svdvals bodies (as linalg_numpy_contract.mojo's)."""
    @staticmethod
    def qr(source: List[Float32], rows: Int, cols: Int, dst: Int) raises:
        qr_r_host_run(source, rows, cols, f32_ptr(dst))

    @staticmethod
    def singular(source: List[Float32], rows: Int, cols: Int, dst: Int) raises:
        svdvals_host_run(source, rows, cols, f32_ptr(dst))


def _host_entry() -> EntryRef:
    return EntryRef(x_decomp_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, XD_OPERATION_COUNT))


def _fp(mut v: List[Float32]) -> FPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _ip(mut v: List[Int32]) -> IPtr:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _dk_words(mut kit: DKit, m: Int) raises -> List[Float64]:
    var count = kit.size(m)
    var out = List[Float64](length=max(count, 1), fill=0.0)
    var src = kit.ptr(m)
    for i in range(count):  # driver-loop: over one small result's cells (a widening copy)
        out[i] = Float64(src[i])
    return out^


# ---------------------------------------------------------------- expm
def _expm(c: OracleCase) raises -> List[List[Float64]]:
    var b = c.items
    var n = c.word("N", 0)
    var a = c.ins[0].words.copy()
    var words = pk_expm_ws_words(n)
    var dst = List[Float32](length=b * n * n, fill=Float32(0))
    var ws = List[Float32](length=b * words, fill=Float32(0))
    var piv = List[Int32](length=b * PK_MMAX, fill=Int32(0))
    var status = List[Int32](length=b, fill=Int32(0))
    for i in range(b):  # driver-loop: over the batch's matrices (the host column splits these across cores)
        pk_expm_unit(_fp(a), _fp(dst), _ip(status), _fp(ws), _ip(piv), n, words, i)
    for i in range(b):  # small-loop(one status word per matrix)
        if Int(status[i]) != PK_EXPM_OK:
            raise Error("expm status " + String(Int(status[i])))
    var out = List[List[Float64]]()
    out.append(widen(dst))
    _ = a^
    _ = ws^
    _ = piv^
    return out^


def _expm_multiply(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var m = c.word("M", 0)
    var a = c.ins[0].words.copy()
    var x0 = c.ins[1].words.copy()
    var u = c.ins[2].words.copy()
    var times = c.ins[3].words.copy()
    var words = pkpd_affine_words(n)
    var dst = List[Float32](length=m * n, fill=Float32(0))
    var ws = List[Float32](length=m * words, fill=Float32(0))
    var piv = List[Int32](length=m * PK_MMAX, fill=Int32(0))
    var status = List[Int32](length=m, fill=Int32(0))
    for k in range(m):  # driver-loop: over the (matrix, time) units of one matrix
        pk_expm_affine_unit(_fp(a), _fp(x0), _fp(u), _fp(times), _fp(dst), _ip(status), _fp(ws), _ip(piv), n, m,
                            words, k)
    for k in range(m):  # small-loop(one status word per unit)
        if Int(status[k]) != PK_EXPM_OK:
            raise Error("expm_multiply status " + String(Int(status[k])))
    var out = List[List[Float64]]()
    out.append(widen(dst))
    _ = a^
    _ = x0^
    _ = u^
    _ = times^
    _ = ws^
    _ = piv^
    return out^


# ---------------------------------------------------------------- Cholesky
def _chol(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var nrhs = c.word("NRHS", 1)
    var jitter = chol_host_jitter_pinned() if c.word("PROFILE_JITTER", 0) != 0 else Float32(0.0)
    var f = chol_host_potrf(c.ins[0].words, n, jitter)
    var out = List[List[Float64]]()
    out.append(widen(f.l))
    if f.info == 0:
        out.append(widen(chol_host_solve(f, c.ins[1].words, nrhs)))
    else:
        out.append(List[Float64](length=n * nrhs, fill=0.0))
    var logdet: List[Float64] = [Float64(f.logdet)]
    out.append(logdet^)
    var info: List[Float64] = [Float64(f.info)]
    out.append(info^)
    return out^


# ---------------------------------------------------------------- solve / lu_factor / lu_solve / lstsq
def _dkit() -> DKit:
    # the host binding exports `x_decomp_idn_flags` only (bindings/_mojolearn_x_decomp_host.mojo), so the door's
    # UNPACK (decomp_kit_native_door.mojo `decomp_kit_unpack`) sets DK_HAS_IDN_FLAGS alone
    return DKit(_host_entry(), True, False, DK_HAS_IDN_FLAGS)


def _solve(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var nrhs = c.word("NRHS", 1)
    var a_words = c.ins[0].words.copy()
    var b_words = c.ins[1].words.copy()
    var kit = _dkit()
    var out = List[List[Float64]]()
    try:
        var a = kit.borrow(Int(a_words.unsafe_ptr()), n, n)
        var bm = kit.borrow(Int(b_words.unsafe_ptr()), n, nrhs)
        var x: Int
        if (kit.flags(DK_HAS_IDN_FLAGS) & 2) != 0:
            # solve_call's gesv route: one entry, the factor and pivots resident
            var solved = ld_gesv_run(kit, a, bm)
            x = solved[0]
        else:
            # lu_factor(a) then lu_solve(pair, b), no refinement on the host column (its qfix word is 0)
            var factor = kit.lu(a)
            x = ld_lu_solve_run(kit, factor[0], kit.iaddr(factor[1]), bm, 0, -1)
        out.append(_dk_words(kit, x))
    finally:
        kit.close()
    _ = a_words^
    _ = b_words^
    return out^


def _lu_factor(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var a_words = c.ins[0].words.copy()
    var kit = _dkit()
    var out = List[List[Float64]]()
    try:
        var a = kit.borrow(Int(a_words.unsafe_ptr()), n, n)
        var factor = kit.lu(a)
        out.append(_dk_words(kit, factor[0]))
        var pp = IPtr(unsafe_from_address=kit.iaddr(factor[1]))
        var piv = List[Float64](length=n, fill=0.0)
        for i in range(n):  # driver-loop: over one small pivot vector (a widening copy)
            piv[i] = Float64(Int(pp[i]))
        out.append(piv^)
        var info: List[Float64] = [Float64(factor[2])]
        out.append(info^)
    finally:
        kit.close()
    _ = a_words^
    return out^


def _lu_solve(c: OracleCase) raises -> List[List[Float64]]:
    var n = c.word("N", 0)
    var nrhs = c.word("NRHS", 1)
    var trans = c.word("TRANS", 0)
    var a_words = c.ins[0].words.copy()
    var b_words = c.ins[1].words.copy()
    var kit = _dkit()
    var out = List[List[Float64]]()
    try:
        var a = kit.borrow(Int(a_words.unsafe_ptr()), n, n)
        var bm = kit.borrow(Int(b_words.unsafe_ptr()), n, nrhs)
        var factor = kit.lu(a)
        var x = ld_lu_solve_run(kit, factor[0], kit.iaddr(factor[1]), bm, trans, -1)
        out.append(_dk_words(kit, x))
    finally:
        kit.close()
    _ = a_words^
    _ = b_words^
    return out^


def _lstsq(c: OracleCase) raises -> List[List[Float64]]:
    var m = c.word("ROWS", 0)
    var n = c.word("COLS", 0)
    var nrhs = c.word("NRHS", 1)
    var a_words = c.ins[0].words.copy()
    var b_words = c.ins[1].words.copy()
    var kit = _dkit()
    var out = List[List[Float64]]()
    try:
        var a = kit.borrow(Int(a_words.unsafe_ptr()), m, n)
        var bm = kit.borrow(Int(b_words.unsafe_ptr()), m, nrhs)
        var r = ld_lstsq_run(kit, a, bm, c.real("RCOND", 0.0))
        out.append(_dk_words(kit, r.x))
        if r.resid >= 0:
            out.append(_dk_words(kit, r.resid))
        else:
            out.append(List[Float64](length=nrhs, fill=-1.0))
        var rank: List[Float64] = [Float64(r.rank)]
        out.append(rank^)
        out.append(_dk_words(kit, r.s))
    finally:
        kit.close()
    _ = a_words^
    _ = b_words^
    return out^


# ---------------------------------------------------------------- qr / eigh / svd / svdvals
def _sign_columns(mut u: List[Float64], rows: Int, cols: Int, mut vh: List[Float64], vh_cols: Int, has_vh: Bool):
    """Each column of the row-major rows x cols `u` times the sign of its entry of largest magnitude (the first of
    equals), and row j of the row-major `vh` (vh_cols wide) with column j."""
    for j in range(cols):  # driver-loop: over the vectors (a normalization pass)
        var best = -1.0
        var sign = 1.0
        for i in range(rows):  # driver-loop: over one column's entries (a comparison pass)
            var x = u[i * cols + j]
            if abs(x) > best:
                best = abs(x)
                sign = 1.0 if x >= 0.0 else -1.0
        if sign < 0.0:
            for i in range(rows):  # driver-loop: over one column
                u[i * cols + j] = -u[i * cols + j]
            if has_vh and (j + 1) * vh_cols <= len(vh):
                for k in range(vh_cols):  # driver-loop: over one row
                    vh[j * vh_cols + k] = -vh[j * vh_cols + k]


def _lin(c: OracleCase) raises -> List[List[Float64]]:
    var entry = _host_entry()
    var kit = LinKit(entry, entry_ref_call(entry, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]()))
    var out = List[List[Float64]]()
    var a = c.ins[0].words.copy()
    try:
        if c.op == "QR":
            var rows = c.word("ROWS", 0)
            var cols = c.word("COLS", 0)
            var mode = c.word("MODE", 0)
            var qv: List[Float64] = [0.0]
            var q_cols = 0
            var q_rows = 0
            var rv: List[Float64]
            var r_rows: Int
            var r_cols: Int
            if mode == 3:
                var rm = qr_r_route[HostLinalg](kit, a, rows, cols)
                rv = rm.v.copy()
                r_rows = rm.r
                r_cols = rm.c
            else:
                var pair = qr_mode(kit, a, rows, cols, mode)
                qv = pair.first.v.copy()
                q_rows = pair.first.r
                q_cols = pair.first.c
                rv = pair.second.v.copy()
                r_rows = pair.second.r
                r_cols = pair.second.c
            var kk = min(r_rows, r_cols)
            for i in range(kk):  # driver-loop: over R's diagonal (the sign normalization)
                if rv[i * r_cols + i] < 0.0:
                    for j in range(r_cols):  # driver-loop: over one row of R
                        rv[i * r_cols + j] = -rv[i * r_cols + j]
                    if mode != 3 and i < q_cols:
                        for k in range(q_rows):  # driver-loop: over one column of Q
                            qv[k * q_cols + i] = -qv[k * q_cols + i]
            out.append(qv^)
            out.append(rv^)
        elif c.op == "SVDVALS":
            var s = svdvals_route[HostLinalg](kit, a, c.word("ROWS", 0), c.word("COLS", 0))
            out.append(s.v.copy())
        elif c.op == "SVD":
            var parts = svd_route(kit, a, c.word("ROWS", 0), c.word("COLS", 0), False, False)
            var u = parts.u.v.copy()
            var vh = parts.vh.v.copy()
            _sign_columns(u, parts.u.r, parts.u.c, vh, parts.vh.c, True)
            out.append(u^)
            out.append(parts.s.v.copy())
            out.append(vh^)
        elif c.op == "EIGH":
            var n = c.word("N", 0)
            var pair = eigh_route(kit, a, n, c.word("UPLO", 1))
            var v = pair.second.v.copy()
            var none: List[Float64] = [0.0]
            _sign_columns(v, n, n, none, 0, False)
            out.append(pair.first.v.copy())
            out.append(v^)
        else:
            raise Error("unknown linalg_dense operation " + c.op)
    finally:
        kit.close()
    _ = a^
    return out^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "EXPM":
        return _expm(c)
    if c.op == "EXPM_MULTIPLY":
        return _expm_multiply(c)
    if c.op == "CHOL":
        return _chol(c)
    if c.op == "SOLVE":
        return _solve(c)
    if c.op == "LU_FACTOR":
        return _lu_factor(c)
    if c.op == "LU_SOLVE":
        return _lu_solve(c)
    if c.op == "LSTSQ":
        return _lstsq(c)
    return _lin(c)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _linalg_dense_file(unit: Int) raises:
    var paths = oracle_index("linalg_dense")
    var fx = oracle_read(paths[unit], "linalg_dense")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_linalg_dense_oracle() raises:
    var n = len(oracle_index("linalg_dense"))
    require(n == LINALG_DENSE_ORACLE_FILES, "src/checks/oracle_fixtures/linalg_dense/INDEX lists " + String(n)
            + " files, expected " + String(LINALG_DENSE_ORACLE_FILES))
    check_cases("linalg_dense oracle", n, _linalg_dense_file)


# (lane faults r2-linalg, 2026-12-07) The pinned QR fixtures are compared after the diag(R) >= 0 normalization above,
# so they cannot see R's sign. `numpy.linalg.qr(a, mode='r')` (LAPACK geqrf, dlarfg: beta = -sign(alpha) ||x||, and
# sign(+0) = +) fixes it, and the host body follows that rule (decomposition/host/pca_full_oracle.mojo
# host_qr_panel_slice: r_jj = -normx when a_jj >= 0). Three matrices whose R is exact by hand, through the host
# column's qr_r body itself (qr_r_host_run, the C route's 'r' mode for a tall matrix):
#   0  [[3], [4]]                 R = [[-5]]            (alpha 3 > 0)
#   1  [[-3], [4]]                R = [[5]]             (alpha -3 < 0)
#   2  [[3, 0], [4, 0], [0, 2]]   R = [[-5, 0], [0, -2]] (column 1 untouched by the first reflector; alpha +0)
def _qr_r_sign_case(unit: Int) raises:
    var rows = 3 if unit == 2 else 2
    var cols = 2 if unit == 2 else 1
    var a0: List[Float32] = [3.0, 4.0]
    var w0: List[Float32] = [-5.0]
    var a1: List[Float32] = [-3.0, 4.0]
    var w1: List[Float32] = [5.0]
    var a2: List[Float32] = [3.0, 0.0, 4.0, 0.0, 0.0, 2.0]
    var w2: List[Float32] = [-5.0, 0.0, 0.0, -2.0]
    var a = a2.copy() if unit == 2 else (a1.copy() if unit == 1 else a0.copy())
    var want = w2.copy() if unit == 2 else (w1.copy() if unit == 1 else w0.copy())
    var dst = List[Float32](length=cols * cols, fill=Float32(7.0))
    qr_r_host_run(a, rows, cols, f32_ptr(Int(dst.unsafe_ptr())))
    for i in range(cols * cols):  # small-loop(R's words)
        require(dst[i] == want[i], "qr_r sign case " + String(unit) + " at " + String(i) + ": got " + String(dst[i])
                + ", LAPACK's Householder sign gives " + String(want[i]))


def test_qr_r_householder_sign() raises:
    check_cases("qr_r Householder sign", 3, _qr_r_sign_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
