#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the dense linear algebra (lane oracle-G3b, 2026-12-04): `linalg.expm`, `linalg.expm_multiply`,
`Cholesky`, `solve`, `lu_factor`, `lu_solve`, `lstsq`, `linalg.qr`, `linalg.eigh`, `linalg.svd`, `linalg.svdvals`.

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_linalg_dense.py [--write]

Without --write it reports which files under checks/oracle_fixtures/linalg_dense/ differ from what it would write
(exit 1 when any does); with --write it rewrites them. NumPy and SciPy (versions on each file's `reference` line) are
called here, offline, ONCE per regeneration, in float64 on the float32-rounded inputs; nothing here is imported by a
test or the product. The check is checks/native_tests/oracle_linalg_dense.mojo (host column).

Conventions the check applies to our outputs before comparing (the reference gets the same here):
  - qr: R's rows (and Q's columns) are multiplied by the sign of R's diagonal, so diag(R) >= 0: the factorization
    of a full-rank matrix is unique up to those signs (LAPACK's and ours need not agree on them). 'complete' is only
    pinned for square matrices (a tall matrix's extra Q columns are any orthonormal completion).
  - svd / eigh: each singular / eigen vector is multiplied by the sign of its entry of largest magnitude (the
    matching row of Vh with it); the generator asserts that entry leads the next by 5 % so float32 noise cannot
    move the choice, and that the values are separated (vectors are unique up to sign).
Tolerances are float32-appropriate and stated per case: a backward-stable float32 factorization has entries within
c n eps32 of the scale (||A||), and a vector or a solve is within that times the conditioning (the gap or cond(A)).
"""
import math
import sys
import pathlib

import numpy as np
import scipy
import scipy.linalg as sla
import scipy.sparse.linalg as ssla

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "linalg_dense"
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_linalg_dense.py --write"
EPS32 = float(np.finfo(np.float32).eps)
NP = f"NumPy {np.__version__}"
SP = f"SciPy {scipy.__version__}"
#: cholesky/host/chol_oracle.mojo CHOL_HOST_JITTER_BITS 0x35800000: the profile's ridge, 2^-20
CHOL_PROFILE_JITTER = 2.0 ** -20


def _rng(seed):
    return np.random.default_rng(seed)


def _mat(seed, r, c, scale=1.0):
    return f32(_rng(seed).standard_normal((r, c)) * scale)


# ---------------------------------------------------------------- expm / expm_multiply
def gen_expm():
    f = Fixture(FAMILY, "mojolearn.linalg.expm", f"{SP} scipy.linalg.expm (float64)",
                "mojolearn.linalg.expm(A)", REGEN)
    cases = [
        ("one", np.array([[0.7]])),
        ("zero_3", np.zeros((3, 3))),
        ("diag_4", np.diag([1.0, -2.0, 0.5, 3.0])),
        ("nilpotent_3", np.array([[0.0, 1.0, 2.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])),
        ("rotation_2", np.array([[0.0, -1.2], [1.2, 0.0]])),
        ("small_norm_5", _mat(11, 5, 5, 0.002)),          # degree 3
        ("mid_norm_5", _mat(12, 5, 5, 0.05)),             # degree 5 / 7
        ("unit_8", _mat(13, 8, 8, 0.4)),                  # degree 9 / 13
        ("scaled_6", _mat(14, 6, 6, 3.0)),                # scaling and squaring
        ("decay_4", np.array([[-1.0, 0.0, 0.0, 0.0], [1.0, -0.2, 0.3, 0.0], [0.0, 0.1, -0.5, 0.0],
                              [0.0, 0.0, 0.2, -0.05]])),  # a compartment matrix
        ("max_17", _mat(15, 17, 17, 0.3)),                # the largest supported n
    ]
    for name, a in cases:
        a = f32(a)
        n = a.shape[0]
        e = sla.expm(a)
        norm1 = np.abs(a).sum(axis=0).max()
        atol = 64.0 * n * EPS32 * (1.0 + norm1) * max(1.0, np.abs(e).max())
        c = f.case(name).op("EXPM").items(1).word("N", n)
        c.input(a, n * n)
        c.output(e, n * n, 0.0, atol)
        c.why("float32 scaling and squaring: 64 n eps32 (1 + ||A||_1) max(1, max |expm(A)|) absolute "
              "(each squaring doubles the relative error of the Pade value).")
    # a batch of three matrices in one call (one unit each)
    batch = [_mat(16 + k, 3, 3, 0.8) for k in range(3)]
    c = f.case("batch_3x3").op("EXPM").items(3).word("N", 3)
    c.input(np.stack(batch), 9)
    es = np.stack([sla.expm(m) for m in batch])
    c.output(es, 9, 0.0, 64.0 * 3 * EPS32 * 4.0 * max(1.0, np.abs(es).max()))
    c.why("three independent units of one call: the same bound per matrix (||A||_1 <= 3 here).")
    c = f.case("nan_refused").op("EXPM").items(1).word("N", 2)
    c.input([1.0, float("nan"), 0.0, 1.0], 4)
    c.outslot(4, 4)
    c.refuse("expm status 2")
    return f


def _expm_affine64(a, x0, u, t):
    n = a.shape[0]
    m = np.zeros((n + 1, n + 1))
    m[:n, :n] = t * a
    m[:n, n] = t * u
    e = sla.expm(m)
    return e[:n, :n] @ x0 + e[:n, n]


def gen_expm_multiply():
    f = Fixture(FAMILY, "mojolearn.linalg.expm_multiply",
                f"{SP} scipy.sparse.linalg.expm_multiply (float64); with an input rate u, scipy.linalg.expm of "
                "the augmented matrix [[t A, t u], [0, 0]] (Van Loan 1978), as the docstring defines it",
                "mojolearn.linalg.expm_multiply(A, B, t=times, u=u)", REGEN)
    k = np.array([[-1.0, 0.0], [1.0, -0.2]])
    cases = [
        ("two_cmt_grid", k, [100.0, 0.0], [0.0, 0.0], np.linspace(0.0, 24.0, 7)),
        ("two_cmt_infusion", k, [0.0, 0.0], [5.0, 0.0], np.array([0.5, 2.0, 10.0])),
        ("rand_4", _mat(21, 4, 4, 0.5), _mat(22, 1, 4)[0], [0.0] * 4, np.array([0.0, 0.3, 1.0, 2.5])),
        ("rand_4_input", _mat(23, 4, 4, 0.5), _mat(24, 1, 4)[0], _mat(25, 1, 4)[0], np.array([0.25, 1.0, 3.0])),
        ("max_16", _mat(26, 16, 16, 0.2), _mat(27, 1, 16)[0], [0.0] * 16, np.array([1.0])),
    ]
    for name, a, x0, u, times in cases:
        a, x0, u, times = f32(a), f32(x0), f32(u), f32(times)
        n = a.shape[0]
        if not np.any(u):
            want = np.stack([ssla.expm_multiply(t * a, x0) for t in times])
        else:
            want = np.stack([_expm_affine64(a, x0, u, t) for t in times])
        scale = max(1.0, np.abs(want).max(), np.abs(x0).max())
        tmax = float(np.max(times))
        atol = 64.0 * (n + 1) * EPS32 * (1.0 + tmax * np.abs(a).sum(axis=0).max()) * scale
        c = f.case(name).op("EXPM_MULTIPLY").items(1).word("N", n).word("M", len(times))
        c.input(a, n * n).input(x0, n).input(u, n).input(times, 0)
        c.output(want, len(times) * n, 0.0, atol)
        c.why("one float32 exponential of the (n + 1) augmented matrix per time: 64 (n + 1) eps32 "
              "(1 + t ||A||_1) max(1, |x|) absolute (t A is rounded to float32 first).")
    return f


# ---------------------------------------------------------------- Cholesky
def _spd(seed, n, shift):
    m = _rng(seed).standard_normal((n, n))
    a = f32(m @ m.T / n + shift * np.eye(n))
    return f32((a + a.T) / 2.0)


def gen_cholesky():
    f = Fixture(FAMILY, "mojolearn.Cholesky",
                f"{NP} numpy.linalg.cholesky, numpy.linalg.slogdet, {SP} scipy.linalg.cho_solve and "
                "scipy.linalg.lapack.dpotrf's info (float64)",
                "mojolearn.Cholesky(jitter=j).fit(A): L_, info_, logdet_; .solve(B)", REGEN)
    cases = [("n1", 1, 0.0, 0.5, 1), ("n4", 4, 0.0, 1.0, 2), ("n9_profile", 9, CHOL_PROFILE_JITTER, 0.5, 3),
             ("n33", 33, 0.0, 0.2, 1), ("n64_ill", 64, 0.0, 1e-3, 2)]
    for k, (name, n, jitter, shift, nrhs) in enumerate(cases):
        a = _spd(31 + k, n, shift)
        b = _mat(41 + k, n, nrhs)
        aj = a + f32(np.float32(jitter)) * np.eye(n)
        el = np.linalg.cholesky(aj)
        x = sla.cho_solve((el, True), b)
        logdet = np.linalg.slogdet(aj)[1]
        cond = np.linalg.cond(aj)
        lmax = np.abs(el).max()
        c = f.case(name).op("CHOL").items(1).word("N", n).word("NRHS", nrhs).word("PROFILE_JITTER",
                                                                                   1 if jitter else 0)
        c.input(a, n * n).input(b, n * nrhs)
        c.output(el, n * n, 0.0, 32.0 * n * EPS32 * max(1.0, lmax) * math.sqrt(cond))
        c.output(x, n * nrhs, 0.0, 32.0 * n * EPS32 * cond * max(1.0, np.abs(x).max()))
        c.output([logdet], 1, 0.0, 32.0 * n * EPS32 * max(1.0, abs(logdet)) + 16.0 * n * EPS32 * math.sqrt(cond))
        c.output([0.0], 1, 0.0, 0.0)
        c.why("float32 potrf: L within 32 n eps32 max(1, max |L|) sqrt(cond) (Higham thm 10.8), the solve within "
              "32 n eps32 cond(A) max |x|, logdet the sum of n logs of the diagonal; info exact.")
    # not positive definite: the leading minor of order 3 fails (info 3, LAPACK's 1-based order)
    a = f32(np.diag([4.0, 2.0, -1.0, 5.0]))
    info = sla.lapack.dpotrf(a, lower=1)[1]
    assert info == 3
    c = f.case("not_pd_info3").op("CHOL").items(1).word("N", 4).word("NRHS", 1).word("PROFILE_JITTER", 0)
    c.input(a, 16).input([1.0, 1.0, 1.0, 1.0], 1)
    c.outslot(16, 16).outslot(4, 4).outslot(1, 1)
    c.output([float(info)], 1, 0.0, 0.0)
    c.why("LAPACK dpotrf's info: the order of the first leading minor that is not positive definite; exact.")
    c = f.case("asymmetric_refused").op("CHOL").items(1).word("N", 2).word("NRHS", 1).word("PROFILE_JITTER", 0)
    c.input([2.0, 1.0, 0.0, 2.0], 4).input([1.0, 1.0], 1)
    c.outslot(4, 4).outslot(2, 2).outslot(1, 1).outslot(1, 1)
    c.refuse("symmetric")
    return f


# ---------------------------------------------------------------- solve / lu_factor / lu_solve / lstsq
def _cond_solve_tol(a, x):
    n = a.shape[0]
    return 32.0 * n * EPS32 * np.linalg.cond(a) * max(1.0, np.abs(x).max())


def gen_solve():
    # lane w530-t6: the four functions are linalg's (moved from the top level)
    f = Fixture(FAMILY, "mojolearn.linalg.solve", f"{NP} numpy.linalg.solve (float64)", "mojolearn.linalg.solve(a, b)",
                REGEN)
    for k, (n, nrhs) in enumerate(((1, 1), (3, 1), (7, 2), (16, 4), (40, 1))):
        a = _mat(51 + k, n, n) + f32(2.0 * np.eye(n))
        a = f32(a)
        b = _mat(61 + k, n, nrhs)
        x = np.linalg.solve(a, b)
        c = f.case(f"n{n}_rhs{nrhs}").op("SOLVE").items(1).word("N", n).word("NRHS", nrhs)
        c.input(a, n * n).input(b, n * nrhs)
        c.output(x, n * nrhs, 0.0, _cond_solve_tol(a, x))
        c.why("partial-pivoting LU in float32: 32 n eps32 cond(A) max(1, max |x|) absolute.")
    return f


def _pivot_margin_ok(a):
    """Every partial-pivoting choice wins by 5 % (float32 noise cannot move it)."""
    u = np.array(a, dtype=np.float64)
    n = u.shape[0]
    for k in range(n - 1):
        col = np.abs(u[k:, k])
        order = np.argsort(-col, kind="stable")
        if len(col) > 1 and col[order[0]] > 0 and col[order[1]] > 0.95 * col[order[0]]:
            return False
        p = k + order[0]
        u[[k, p]] = u[[p, k]]
        if u[k, k] != 0:
            u[k + 1:, k:] -= np.outer(u[k + 1:, k] / u[k, k], u[k, k:])
    return True


def _lu_matrix(seed, n):
    s = seed
    while True:
        a = _mat(s, n, n) + f32(np.eye(n))
        if _pivot_margin_ok(a):
            return f32(a)
        s += 1000


def gen_lu_factor():
    f = Fixture(FAMILY, "mojolearn.linalg.lu_factor", f"{SP} scipy.linalg.lu_factor (float64; LAPACK dgetrf)",
                "mojolearn.linalg.lu_factor(a)", REGEN)
    for k, n in enumerate((1, 2, 5, 12, 31)):
        a = _lu_matrix(71 + k, n)
        lu, piv = sla.lu_factor(a)
        c = f.case(f"n{n}").op("LU_FACTOR").items(1).word("N", n)
        c.input(a, n * n)
        c.output(lu, n * n, 0.0, 64.0 * n * EPS32 * max(1.0, np.abs(lu).max()) * np.linalg.cond(a) ** 0.5)
        c.output(piv, n, 0.0, 0.0)
        c.output([0.0], 1, 0.0, 0.0)
        c.why("pivots exact (every choice wins by 5 %, asserted); the factor within 64 n eps32 max(1, max |LU|) "
              "sqrt(cond A); info 0.")
    # an exactly singular matrix: the zero pivot is kept, info is its 1-based column (getrf)
    a = f32([[1.0, 2.0], [2.0, 4.0]])
    lu, piv = sla.lu_factor(a, check_finite=True)
    c = f.case("singular_2").op("LU_FACTOR").items(1).word("N", 2)
    c.input(a, 4)
    c.output(lu, 4, 0.0, 0.0)
    c.output(piv, 2, 0.0, 0.0)
    c.output([2.0], 1, 0.0, 0.0)
    c.why("exact arithmetic (powers of two): U[1, 1] = 4 - 2 * 2 = 0 is kept, info 2 as getrf's.")
    return f


def gen_lu_solve():
    f = Fixture(FAMILY, "mojolearn.linalg.lu_solve", f"{SP} scipy.linalg.lu_solve(lu_factor(a), b, trans) (float64)",
                "mojolearn.linalg.lu_solve(mojolearn.linalg.lu_factor(a), b, trans=trans)", REGEN)
    for k, (n, nrhs, trans) in enumerate(((1, 1, 0), (4, 1, 0), (6, 3, 1), (9, 2, 2), (20, 1, 1))):
        a = _lu_matrix(81 + k, n)
        b = _mat(91 + k, n, nrhs)
        x = sla.lu_solve(sla.lu_factor(a), b, trans=trans)
        c = f.case(f"n{n}_rhs{nrhs}_trans{trans}").op("LU_SOLVE").items(1).word("N", n).word("NRHS", nrhs)
        c.word("TRANS", trans)
        c.input(a, n * n).input(b, n * nrhs)
        c.output(x, n * nrhs, 0.0, _cond_solve_tol(a, x))
        c.why("A x = b (trans 0) or A^T x = b (1 and 2, real): 32 n eps32 cond(A) max(1, max |x|) absolute.")
    return f


def gen_lstsq():
    # lane w641 (T3): the cut stays numpy's eps32 max(m, n), given explicitly as cond (the check calls the body
    # `ld_lstsq_run` with this cut); linalg.lstsq's own default is SciPy's eps32 since then
    f = Fixture(FAMILY, "mojolearn.linalg.lstsq", f"{NP} numpy.linalg.lstsq (float64), rcond = eps32 max(m, n) "
                "(the float32 machine epsilon times max(m, n), given as cond)", "mojolearn.linalg.lstsq(a, b, cond)", REGEN)
    for k, (m, n, nrhs, rank) in enumerate(((5, 3, 1, 3), (20, 4, 2, 4), (12, 12, 1, 12), (4, 7, 1, 4),
                                             (30, 6, 1, 3), (1, 1, 1, 1))):
        if rank < min(m, n):
            a = f32(_mat(101 + k, m, rank) @ _mat(111 + k, rank, n))
        else:
            a = _mat(101 + k, m, n)
        b = _mat(121 + k, m, nrhs)
        rcond = EPS32 * max(m, n)
        x, resid, rnk, s = np.linalg.lstsq(a, b, rcond=rcond)
        if resid.size == 0:
            resid = np.full(nrhs, -1.0)
        smax = s[0]
        kept = s[s > rcond * smax]
        cond = smax / kept[-1]
        if rnk < min(m, n):
            # the dropped values sit at the float32 rounding of the product (~eps32 s_max): 100x below the cut, and
            # the kept ones 100x above it, so the float32 SVD's own error cannot move the rank
            assert s[rnk] < 0.01 * rcond * smax and kept[-1] > 100.0 * rcond * smax, (m, n, s)
        c = f.case(f"m{m}_n{n}_rhs{nrhs}_rank{rank}").op("LSTSQ").items(1).word("ROWS", m).word("COLS", n)
        c.word("NRHS", nrhs).float("RCOND", rcond)
        c.input(a, m * n).input(b, m * nrhs)
        c.output(x, n * nrhs, 0.0, 64.0 * max(m, n) * EPS32 * cond * cond * max(1.0, np.abs(x).max()))
        c.output(resid, nrhs, 0.0, 64.0 * max(m, n) * EPS32 * cond * max(1.0, float(np.abs(b).max()) ** 2 * m))
        c.output([float(rnk)], 1, 0.0, 0.0)
        c.output(s, len(s), 0.0, 32.0 * max(m, n) * EPS32 * smax)
        c.why("float32 SVD least squares: the solution within 64 max(m, n) eps32 cond^2 max(1, |x|) (the LS "
              "perturbation bound), residues (-1 when NumPy returns none) within 64 max(m, n) eps32 cond m max |b|^2, "
              "rank exact (every value 100x away from the cut), s within 32 max(m, n) eps32 s_max.")
    return f


# ---------------------------------------------------------------- qr / eigh / svd / svdvals
def _sign_vectors(u, vh=None):
    """Each column of u times the sign of its largest-magnitude entry (and vh's row with it)."""
    u = u.copy()
    vh = None if vh is None else vh.copy()
    for j in range(u.shape[1]):
        col = np.abs(u[:, j])
        order = np.argsort(-col, kind="stable")
        if len(col) > 1:
            assert col[order[1]] < 0.95 * col[order[0]], "sign entry too close"
        sg = 1.0 if u[order[0], j] >= 0 else -1.0
        u[:, j] *= sg
        if vh is not None:
            vh[j, :] *= sg
    return u, vh


def _sep_matrix(seed, m, n):
    """A random matrix whose singular values are separated by 2 % and whose singular vectors have a clear
    largest entry (re-drawn until both hold)."""
    s = seed
    while True:
        a = _mat(s, m, n)
        u, sv, vh = np.linalg.svd(a, full_matrices=False)
        gaps = np.diff(sv[::-1]) if len(sv) > 1 else np.array([1.0])
        try:
            _sign_vectors(u, vh)
            ok = (len(sv) < 2 or gaps.min() > 0.02 * sv[0]) and sv[-1] > 0.02 * sv[0]
        except AssertionError:
            ok = False
        if ok:
            return a
        s += 1000


def gen_qr():
    f = Fixture(FAMILY, "mojolearn.linalg.qr", f"{NP} numpy.linalg.qr (float64)",
                "mojolearn.linalg.qr(a, mode=mode)", REGEN)
    modes = {"reduced": 0, "complete": 1, "r": 3}
    for k, (m, n, mode) in enumerate(((1, 1, "reduced"), (6, 4, "reduced"), (40, 5, "reduced"), (5, 5, "complete"),
                                      (4, 7, "reduced"), (16, 4, "r"), (3, 8, "r"), (300, 6, "reduced"))):
        a = _mat(131 + k, m, n)
        if mode == "r":
            r = np.linalg.qr(a, mode="r")
            q = None
        else:
            q, r = np.linalg.qr(a, mode=mode)
        d = np.sign(np.diag(r))
        d[d == 0] = 1.0
        kk = len(d)
        r = r.copy()
        r[:kk, :] *= d[:, None]
        sv = np.linalg.svd(a, compute_uv=False)
        cond = sv[0] / sv[min(m, n) - 1]
        c = f.case(f"{mode}_{m}x{n}").op("QR").items(1).word("ROWS", m).word("COLS", n).word("MODE", modes[mode])
        c.input(a, m * n)
        if q is not None:
            q = q.copy()
            q[:, :kk] *= d[None, :]
            c.output(q, q.size, 0.0, 32.0 * max(m, n) * EPS32 * cond)
        else:
            c.outslot(1, 1)
        c.output(r, r.size, 0.0, 32.0 * max(m, n) * EPS32 * sv[0])
        c.why("Householder QR in float32, signs normalized to diag(R) >= 0: R within 32 max(m, n) eps32 ||A||_2, "
              "Q within 32 max(m, n) eps32 cond(A).")
    return f


def gen_svdvals():
    f = Fixture(FAMILY, "mojolearn.linalg.svdvals", f"{NP} numpy.linalg.svd(compute_uv=False) (float64)",
                "mojolearn.linalg.svdvals(a)", REGEN)
    for k, (m, n) in enumerate(((1, 1), (8, 3), (48, 5), (5, 9), (6, 6), (200, 12))):
        a = _mat(141 + k, m, n)
        s = np.linalg.svd(a, compute_uv=False)
        c = f.case(f"{m}x{n}").op("SVDVALS").items(1).word("ROWS", m).word("COLS", n)
        c.input(a, m * n)
        c.output(s, len(s), 0.0, 32.0 * max(m, n) * EPS32 * s[0])
        c.why("descending; Weyl: each value within 32 max(m, n) eps32 s_max of the float64 values.")
    a = f32(_mat(150, 10, 2) @ _mat(151, 2, 6))
    s = np.linalg.svd(a, compute_uv=False)
    c = f.case("rank2_10x6").op("SVDVALS").items(1).word("ROWS", 10).word("COLS", 6)
    c.input(a, 60)
    c.output(s, len(s), 0.0, 32.0 * 10 * EPS32 * s[0])
    c.why("rank 2: the four zero values within the same 32 max(m, n) eps32 s_max (never negative).")
    return f


def gen_svd():
    f = Fixture(FAMILY, "mojolearn.linalg.svd", f"{NP} numpy.linalg.svd(full_matrices=False) (float64)",
                "mojolearn.linalg.svd(a, full_matrices=False)", REGEN)
    for k, (m, n) in enumerate(((1, 1), (7, 3), (48, 5), (4, 9), (6, 6), (300, 4))):
        a = _sep_matrix(161 + k, m, n)
        u, s, vh = np.linalg.svd(a, full_matrices=False)
        u, vh = _sign_vectors(u, vh)
        gap = min([s[-1]] + [s[i] - s[i + 1] for i in range(len(s) - 1)]) if len(s) > 1 else s[0]
        vtol = 32.0 * max(m, n) * EPS32 * s[0] / gap
        c = f.case(f"{m}x{n}").op("SVD").items(1).word("ROWS", m).word("COLS", n)
        c.input(a, m * n)
        c.output(u, u.size, 0.0, vtol)
        c.output(s, len(s), 0.0, 32.0 * max(m, n) * EPS32 * s[0])
        c.output(vh, vh.size, 0.0, vtol)
        c.why("float32 SVD, each vector's largest entry made positive (with its Vh row): values within 32 max(m, n) "
              "eps32 s_max, vectors within that over the smallest gap (Wedin).")
    return f


def gen_eigh():
    f = Fixture(FAMILY, "mojolearn.linalg.eigh", f"{NP} numpy.linalg.eigh (float64)",
                "mojolearn.linalg.eigh(a, lower=(uplo == 'L'))", REGEN)
    for k, (n, uplo) in enumerate(((1, "L"), (3, "L"), (5, "U"), (8, "L"), (16, "U"), (24, "L"))):
        s = 171 + k
        while True:
            g = _mat(s, n, n)
            a = f32((g + g.T) / 2.0)
            w, v = np.linalg.eigh(a)
            gaps = np.diff(w)
            try:
                _sign_vectors(v)
                if n == 1 or gaps.min() > 0.02 * np.abs(w).max():
                    break
            except AssertionError:
                pass
            s += 1000
        # the other triangle holds noise: eigh reads only the UPLO triangle
        noisy = a.copy()
        il = np.triu_indices(n, 1) if uplo == "L" else np.tril_indices(n, -1)
        noisy[il] = f32(_rng(s + 7).standard_normal(len(il[0])) * 9.0)
        w2, v2 = np.linalg.eigh(noisy, UPLO=uplo)
        assert np.allclose(w2, w)
        v2, _ = _sign_vectors(v2)
        scale = np.abs(w).max()
        gap = gaps.min() if n > 1 else scale
        c = f.case(f"n{n}_{uplo}").op("EIGH").items(1).word("N", n).word("UPLO", 1 if uplo == "L" else 2)
        c.input(noisy, n * n)
        c.output(w2, n, 0.0, 32.0 * n * EPS32 * scale)
        c.output(v2, n * n, 0.0, 32.0 * n * EPS32 * scale / gap)
        c.why("ascending eigenvalues within 32 n eps32 max |w|; each vector's largest entry made positive, within "
              "that over the smallest gap (Davis-Kahan); the other triangle is noise eigh must not read.")
    return f


def main():
    write = main_args(sys.argv[1:])
    fixtures = [gen_expm(), gen_expm_multiply(), gen_cholesky(), gen_solve(), gen_lu_factor(), gen_lu_solve(),
                gen_lstsq(), gen_qr(), gen_svdvals(), gen_svd(), gen_eigh()]
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
