#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the statespace family (lane oracle-G5c, 2026-12-04): `statespace.KalmanFilter`'s filter,
smoother and log-likelihood against pykalman's equations.

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_statespace.py [--write] [--jobs N]

pykalman is not in the oracle venv, so the reference is a float64 NumPy transcription of the equations pykalman 0.9
documents and implements (`standard.py`: `_filter_predict`, `_filter_correct`, `_smooth_update`,
`_loglikelihoods`): x[0] is the state at the first observation BEFORE it is seen (no transition into step 0); a
missing (NaN) observation skips the correction (the filtered state is the prediction) and adds nothing to the
log-likelihood; the smoother is Rauch-Tung-Striebel. It runs on the float32-rounded inputs (the words the door hands
the native entry). Without --write it reports which files under checks/oracle_fixtures/statespace/ differ (exit 1);
with --write it rewrites them. The check is checks/native_tests/oracle_statespace.mojo.

The family's words:
- SS_KF_FILTER / SS_KF_SMOOTH / SS_KF_LOGLIK: NF (filters), NT (steps), N (state), M (observation); float32 slots
  the observations (NF x NT x M, NaN missing), F (N x N), H (M x N), Q (N x N), R (M x M), the transition offset (N),
  the observation offset (M), the initial mean (N), the initial covariance (N x N); every model array shared by the
  filters. Outputs: FILTER and SMOOTH the means (NF x NT x N) and covariances (NF x NT x N x N); LOGLIK the
  log-likelihood per filter.
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "statespace"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_statespace.py --write"
REFERENCE = ("pykalman 0.9 KalmanFilter equations (standard.py _filter_predict, _filter_correct, _smooth_update,"
             " _loglikelihoods), transcribed in float64 NumPy (pykalman is not in the oracle venv)")


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def kalman(z, F, H, Q, R, b, d, x0, P0):
    """One filter in float64: the filtered and predicted moments, the log-likelihood."""
    nt, n = z.shape[0], F.shape[0]
    xf, Pf, xp, Pp = (np.zeros((nt, n)), np.zeros((nt, n, n)), np.zeros((nt, n)), np.zeros((nt, n, n)))
    ll = 0.0
    for t in range(nt):
        if t == 0:
            xp[t], Pp[t] = x0, P0
        else:
            xp[t] = F @ xf[t - 1] + b
            Pp[t] = F @ Pf[t - 1] @ F.T + Q
        if np.any(np.isnan(z[t])):
            xf[t], Pf[t] = xp[t], Pp[t]
            continue
        S = H @ Pp[t] @ H.T + R
        v = z[t] - (H @ xp[t] + d)
        K = Pp[t] @ H.T @ np.linalg.inv(S)
        xf[t] = xp[t] + K @ v
        Pf[t] = Pp[t] - K @ H @ Pp[t]
        m = len(v)
        ll += -0.5 * (m * np.log(2 * np.pi) + np.linalg.slogdet(S)[1] + v @ np.linalg.solve(S, v))
    return xf, Pf, xp, Pp, ll


def rts(F, xf, Pf, xp, Pp):
    nt = xf.shape[0]
    xs, Ps = xf.copy(), Pf.copy()
    for t in range(nt - 2, -1, -1):
        G = Pf[t] @ F.T @ np.linalg.inv(Pp[t + 1])
        xs[t] = xf[t] + G @ (xs[t + 1] - xp[t + 1])
        Ps[t] = Pf[t] + G @ (Ps[t + 1] - Pp[t + 1]) @ G.T
    return xs, Ps


WHY = ("float32 square-root filter against the float64 equations: each step rounds a few n x n products and a"
       " Cholesky factor in float32 (eps 6e-8) and the error is damped by the filter's contraction, so the means and"
       " covariances agree to rtol 2e-4 plus 2e-5 of the slot's largest value; the log-likelihood is a float32 sum"
       " of NT terms of size ~|ll| / NT: rtol 2e-5 plus 2e-3")


def model_case(fix, name, op, zs, F, H, Q, R, b, d, x0, P0):
    zs = f32(zs)
    F, H, Q, R, b, d, x0, P0 = (f32(a) for a in (F, H, Q, R, b, d, x0, P0))
    nf, nt, m = zs.shape
    n = F.shape[0]
    c = fix.case(name).op(op).items(nf).word("NF", nf).word("NT", nt).word("N", n).word("M", m)
    c.input(zs, nt * m).input(F, 0).input(H, 0).input(Q, 0).input(R, 0).input(b, 0).input(d, 0).input(x0, 0)
    c.input(P0, 0)
    runs = [kalman(z, F, H, Q, R, b, d, x0, P0) for z in zs]
    if op == "SS_KF_LOGLIK":
        lls = np.array([r_[4] for r_ in runs])
        c.output(lls, 1, 2e-5, 2e-3)
    else:
        if op == "SS_KF_FILTER":
            means = np.stack([r_[0] for r_ in runs])
            covs = np.stack([r_[1] for r_ in runs])
        else:
            sm = [rts(F, *r_[:4]) for r_ in runs]
            means = np.stack([s[0] for s in sm])
            covs = np.stack([s[1] for s in sm])
        c.output(means, nt * n, 2e-4, 2e-5 * max(1.0, np.max(np.abs(means))))
        c.output(covs, nt * n * n, 2e-4, 2e-5 * np.max(np.abs(covs)))
    return c.why(WHY)


def local_level(r, nf, nt):
    level = np.cumsum(r.normal(0, 0.3, (nf, nt)), axis=1) + 2.0
    z = (level + r.normal(0, 1.0, (nf, nt)))[:, :, None]
    z[:, 7, 0] = np.nan
    z[:, 8, 0] = np.nan
    return z, (np.eye(1), np.eye(1), np.array([[0.09]]), np.array([[1.0]]), np.zeros(1), np.zeros(1),
               np.array([1.5]), np.array([[4.0]]))


def tracking(r, nf, nt, dt=1.0):
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    H = np.zeros((2, 4))
    H[0, 0] = H[1, 1] = 1.0
    q = 0.05
    Q = q * np.array([[dt ** 3 / 3, 0, dt ** 2 / 2, 0], [0, dt ** 3 / 3, 0, dt ** 2 / 2],
                      [dt ** 2 / 2, 0, dt, 0], [0, dt ** 2 / 2, 0, dt]])
    R = np.array([[0.5, 0.1], [0.1, 0.3]])
    z = np.zeros((nf, nt, 2))
    for f_ in range(nf):
        x = np.array([0.0, 0.0, 1.0, -0.5]) + r.normal(0, 0.3, 4)
        for t in range(nt):
            z[f_, t] = H @ x + r.multivariate_normal(np.zeros(2), R)
            x = F @ x + r.multivariate_normal(np.zeros(4), Q)
    z[0, 5] = np.nan
    return z, (F, H, Q, R, np.zeros(4), np.zeros(2), np.zeros(4), 10.0 * np.eye(4))


def general(r, nf, nt):
    n, m = 3, 2
    A = r.normal(0, 1, (n, n))
    F = 0.8 * A / np.max(np.abs(np.linalg.eigvals(A)))
    H = r.normal(0, 1, (m, n))
    L = r.normal(0, 0.3, (n, n))
    Q = L @ L.T + 0.05 * np.eye(n)
    M = r.normal(0, 0.3, (m, m))
    R = M @ M.T + 0.2 * np.eye(m)
    b, d = r.normal(0, 0.2, n), r.normal(0, 0.5, m)
    x0 = r.normal(0, 1, n)
    P0 = 2.0 * np.eye(n)
    z = np.zeros((nf, nt, m))
    for f_ in range(nf):
        x = x0 + r.normal(0, 1, n)
        for t in range(nt):
            z[f_, t] = H @ x + d + r.multivariate_normal(np.zeros(m), R)
            x = F @ x + b + r.multivariate_normal(np.zeros(n), Q)
    return z, (F, H, Q, R, b, d, x0, P0)


def gen_kf():
    fix = Fixture(FAMILY, "mojolearn.statespace.KalmanFilter", REFERENCE,
                  "mojolearn.statespace.KalmanFilter(F, H, Q, R, b, d, x0, P0).filter(X) / .smooth(X) /"
                  " .loglikelihood(X)", REGEN)
    r = rng("kf")
    for tag, (z, mdl) in (("local_level_missing", local_level(r, 2, 30)), ("tracking", tracking(r, 2, 25)),
                          ("general_offsets", general(r, 3, 20))):
        for op in ("SS_KF_FILTER", "SS_KF_SMOOTH", "SS_KF_LOGLIK"):
            model_case(fix, f"{tag}_{op[6:].lower()}", op, z, *mdl)
    return fix


BUILDERS = [gen_kf]


def build(unit):
    return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(BUILDERS)))) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
