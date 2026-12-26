#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of lane new-finance (2026-12-06): the covariance estimators and functions (scikit-learn), GARCH
with Student-t innovations (arch) and the minimum-CVaR portfolios (the Rockafellar-Uryasev program solved by SciPy's
HiGHS, checked against PyPortfolioOpt's EfficientCVaR when it is installed).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_finance.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/finance/ differ from what it would write (exit 1
when any does); with --write it rewrites them. The reference libraries are called here, offline, once per
regeneration; nothing here is imported by a test or by the product (a testing tool: AGENTS.md "Correctness nets").

The words of every case (checks/native_tests/oracle_finance.mojo maps them onto the native calls):

  COV_FIT     words KIND (0 EmpiricalCovariance, 1 ShrunkCovariance, 2 LedoitWolf, 3 OAS), N, D, N2, CENTERED;
              float SHRINKAGE; in X (N x D float32), X2 (N2 x D); outputs covariance_ (D x D), location_ (D),
              shrinkage_ (1; 0 for the empirical and the constant-shrinkage estimators: scikit-learn has no
              shrinkage_ there, the slot holds the program's lambda: 0 and SHRINKAGE), mahalanobis(X2) (N2),
              score(X2) (1). covariance_/location_ to float32 rounding of a float64 reference over the same float32
              data (rtol 1e-4 and an absolute floor at 1e-6 of the largest entry); the Mahalanobis distances and
              the score through the pseudo-inverse rtol 2e-3 (d > n makes the precision ill-conditioned: those
              cases compare covariance_ and shrinkage_ only, their other slots `outslot`).
  COV_LOGLIK  words D; in EMP (D x D), PREC (D x D); output log_likelihood (1), rtol 1e-4.
  GARCH_T     words N, P, O, Q, MEAN, DIST (1 Student-t); in y (N float32); outputs params (mu, omega, alpha, beta,
              nu), the log-likelihood, the conditional volatility (N). Different optimisers (arch: SLSQP with the
              stationarity constraint; Mojolearn: Nelder-Mead in arch's box): the parameters within 0.03
              (omega relative 25 %, nu relative 25 %: the likelihood is flat along nu), the log-likelihood within
              0.5, the volatility rtol 3e-2.
  CVAR        words N, T, METHOD (0 min_cvar / efficient_return, 1 efficient_risk), HAS_TARGET; floats BETA, TARGET;
              in R (T x N float32), MU (N); outputs the CVaR (the program's optimum) and the status. NEVER THE
              WEIGHTS: equivalent portfolios differ in their weights; the optimum is unique. The CVaR within
              2e-3 + 1e-2 relative (PDLP in float32 against HiGHS in float64).
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "finance"
SEED = 20261206
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_finance.py --write"
KINDS = {"EmpiricalCovariance": 0, "ShrunkCovariance": 1, "LedoitWolf": 2, "OAS": 3}


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


# ---------------------------------------------------------------- covariance

def gen_covariance(name):
    import sklearn
    from sklearn import covariance as skc
    cls = getattr(skc, name)
    fix = Fixture(FAMILY, "mojolearn.covariance." + name, f"scikit-learn {sklearn.__version__} "
                  f"sklearn.covariance.{name}", f"mojolearn {name}(...).fit(X): covariance_, location_, shrinkage_, "
                  "mahalanobis(X2), score(X2)", REGEN)
    r = rng(name)
    for (n, d, n2, centered, shrink) in [(50, 5, 20, False, 0.1), (200, 10, 30, True, 0.3), (30, 40, 10, False, 0.5)]:
        # correlated data: a random mixing of independent columns, a location away from zero
        mix = r.normal(size=(d, d)) / np.sqrt(d) + np.eye(d)
        X = f32(r.normal(size=(n, d)) @ mix + r.normal(size=d) * 3.0)
        X2 = f32(r.normal(size=(n2, d)) @ mix)
        kw = {"assume_centered": centered}
        if name == "ShrunkCovariance":
            kw["shrinkage"] = shrink
        est = cls(**kw).fit(X)
        lam = float(getattr(est, "shrinkage_", shrink if name == "ShrunkCovariance" else 0.0))
        k = fix.case(f"{name}_n{n}_d{d}_{'centered' if centered else 'located'}").op("COV_FIT")
        k.word("KIND", KINDS[name]).word("N", n).word("D", d).word("N2", n2).word("CENTERED", int(centered))
        k.float("SHRINKAGE", shrink).items(n)
        k.input(X, 0).input(X2, 0)
        scale = float(np.max(np.abs(est.covariance_)))
        k.output(est.covariance_, 1, 1e-4, 1e-6 * scale)
        k.output(est.location_, 1, 1e-4, 1e-6 * max(1.0, float(np.max(np.abs(est.location_)))))
        k.output([lam], 1, 1e-4, 1e-6)
        if d < n:
            k.output(est.mahalanobis(X2), 1, 2e-3, 1e-4)
            k.output([est.score(X2)], 1, 2e-3, 1e-3)
        else:
            k.outslot(n2, 1)
            k.outslot(1, 1)
        k.why("float32 data and float32 programs against scikit-learn in float64 on the same float32 words: "
              "covariance_ / location_ / shrinkage_ to float32 rounding; the distances and the score go through "
              "the pseudo-inverse (rtol 2e-3; d > n: not compared)")
    return fix


def gen_log_likelihood():
    import sklearn
    from sklearn.covariance import log_likelihood
    fix = Fixture(FAMILY, "mojolearn.covariance.log_likelihood", f"scikit-learn {sklearn.__version__} "
                  "sklearn.covariance.log_likelihood", "mojolearn covariance.log_likelihood(emp_cov, precision)", REGEN)
    r = rng("log_likelihood")
    for d in (3, 8):
        a = r.normal(size=(d, d))
        emp = f32(a @ a.T / d + np.eye(d))
        b = r.normal(size=(d, d))
        prec = f32(b @ b.T / d + 0.5 * np.eye(d))
        k = fix.case(f"spd_d{d}").op("COV_LOGLIK").word("D", d).items(d)
        k.input(emp, 0).input(prec, 0)
        k.output([log_likelihood(emp, prec)], 1, 1e-4, 1e-4)
        k.why("float32 programs against float64: the elementwise sum and log det to float32 rounding")
    return fix


# ---------------------------------------------------------------- GARCH, Student-t

def gen_garch_t():
    import arch
    from arch import arch_model
    fix = Fixture(FAMILY, "mojolearn.GARCH_t", f"arch {arch.__version__} arch_model(y, mean, vol='GARCH', p=1, q=1, "
                  "dist='t', rescale=False).fit(disp='off')", "mojolearn GARCH(p=1, q=1, mean, dist='t').fit(y)",
                  REGEN)
    from arch.univariate import GARCH, StudentsT, ZeroMean
    for (n, mean, nu) in [(1000, "Constant", 6.0), (1500, "Zero", 8.0)]:
        # a seeded simulation (arch's distributions take their own generator)
        sim = ZeroMean(None, volatility=GARCH(p=1, q=1), distribution=StudentsT(seed=np.random.default_rng(
            [SEED, n])))
        data = sim.simulate([0.05, 0.08, 0.88, nu], n, burn=500)
        y = f32(np.asarray(data["data"]) + (0.1 if mean == "Constant" else 0.0))
        res = arch_model(y, mean=mean, vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(disp="off")
        params = np.asarray(res.params, dtype=float)
        if mean == "Zero":
            params = np.concatenate([[0.0], params])
        k = fix.case(f"garch11_t_{mean.lower()}_n{n}").op("GARCH_T")
        k.word("N", n).word("P", 1).word("O", 0).word("Q", 1).word("MEAN", int(mean == "Constant")).word("DIST", 1)
        k.items(n).input(y, 0)
        # mu, omega, alpha, beta, nu: absolute 0.03 on mu / alpha / beta, relative 25 % on omega and nu
        k.output(params[[0, 2, 3]], 1, 0.0, 0.03)
        k.output(params[[1, 4]], 1, 0.25, 0.0)
        k.output([res.loglikelihood], 1, 0.0, 0.5)
        k.output(np.asarray(res.conditional_volatility), 1, 3e-2, 0.0)
        k.why("different optimisers (arch SLSQP under the stationarity constraint, Mojolearn Nelder-Mead in arch's "
              "box); the likelihood is flat along nu: parameters to 0.03 (omega, nu 25 %), log-likelihood 0.5, "
              "volatility 3 %")
    return fix


# ---------------------------------------------------------------- minimum CVaR

def _cvar_lp(R, mu, beta, method, target):
    """The Rockafellar-Uryasev program over z = (w, alpha, u), long only, sum 1 (HiGHS, float64)."""
    from scipy.optimize import linprog
    T, n = R.shape
    kappa = 1.0 / ((1.0 - beta) * T)
    nv = n + 1 + T
    A = np.zeros((T, nv))
    A[:, :n] = -R
    A[:, n] = -1.0
    A[np.arange(T), n + 1 + np.arange(T)] = -1.0
    b = np.zeros(T)
    rows, rhs = [A], [b]
    c = np.zeros(nv)
    if method == 1:
        c[:n] = -mu
        extra = np.zeros(nv)
        extra[n] = 1.0
        extra[n + 1:] = kappa
        rows.append(extra[None, :])
        rhs.append([target])
    else:
        c[n] = 1.0
        c[n + 1:] = kappa
        if target is not None:
            extra = np.zeros(nv)
            extra[:n] = -mu
            rows.append(extra[None, :])
            rhs.append([-target])
    aeq = np.zeros((1, nv))
    aeq[0, :n] = 1.0
    bounds = [(0.0, 1.0)] * n + [(None, None)] + [(0.0, None)] * T
    res = linprog(c, A_ub=np.vstack(rows), b_ub=np.concatenate(rhs), A_eq=aeq, b_eq=[1.0], bounds=bounds,
                  method="highs")
    w = res.x[:n]
    alpha = res.x[n]
    cvar = alpha + kappa * np.sum(np.maximum(-R @ w - alpha, 0.0))
    return res, w, cvar


def gen_cvar():
    import scipy
    fix = Fixture(FAMILY, "mojolearn.portfolio.min_cvar", f"scipy {scipy.__version__} linprog(method='highs') on "
                  "the Rockafellar-Uryasev program (PyPortfolioOpt EfficientCVaR's program)",
                  "mojolearn portfolio.min_cvar / cvar_efficient_return / cvar_efficient_risk", REGEN)
    r = rng("cvar")
    # One size (lane w942, 2026-12-26: was also (250, 8, 0.9), most of the 25 s of oracle_finance.mojo). The formed program
    # is (T + 1) x (n + 1 + T) and every PDHG iteration two dense products over it, so T = 250 costs six times T = 100
    # an iteration, on the same body: portfolio/cvar_body.mojo has no branch on T, n or beta (beta 0.5 is judged by
    # the closed-form cases of src/capi/tests/function_conformance_new_finance.json).
    for (T, n, beta) in [(100, 5, 0.95)]:
        R = f32(r.normal(0.001, 0.02, size=(T, n)) + r.normal(0, 0.01, size=(T, 1)))
        mu = f32(R.mean(axis=0))
        res, w, cvar = _cvar_lp(R, mu, beta, 0, None)
        try:  # PyPortfolioOpt's own answer when it is installed: the same program
            from pypfopt import EfficientCVaR
            ef = EfficientCVaR(mu, R, beta=beta)
            ef.min_cvar()
            got = ef.portfolio_performance()[1]
            assert abs(got - cvar) < 1e-6 * max(1.0, abs(cvar)), (got, cvar)
        except ImportError:
            pass
        mid = float(mu @ w) + 0.5 * (float(np.max(mu)) - float(mu @ w))
        for name, method, target in [("min_cvar", 0, None), ("efficient_return", 0, mid),
                                     ("efficient_risk", 1, 1.5 * cvar)]:
            res2, w2, cv2 = _cvar_lp(R, mu, beta, method, target)
            k = fix.case(f"{name}_T{T}_n{n}").op("CVAR").word("N", n).word("T", T).word("METHOD", method)
            k.word("HAS_TARGET", 0 if target is None else 1).float("BETA", beta)
            k.float("TARGET", 0.0 if target is None else target).items(T)
            k.input(R, 0).input(mu, 0)
            if method == 1:
                k.output([float(mu @ w2)], 1, 1e-2, 2e-4)   # efficient_risk: the return reached
            else:
                k.output([cv2], 1, 1e-2, 2e-3)              # the least CVaR
            k.output([1.0], 1, 0.0, 0.0)                    # solved
            k.why("PDLP in float32 against HiGHS in float64 on one program: the optimum (CVaR, or the return under "
                  "the CVaR ceiling) to 1e-2 relative; never the weights (equivalent portfolios differ in them)")
    return fix


BUILDERS = [("cov", "EmpiricalCovariance"), ("cov", "ShrunkCovariance"), ("cov", "LedoitWolf"), ("cov", "OAS"),
            ("loglik", None), ("garch", None), ("cvar", None)]


def build(unit):
    kind, arg = unit
    if kind == "cov":
        return gen_covariance(arg)
    if kind == "loglik":
        return gen_log_likelihood()
    if kind == "garch":
        return gen_garch_t()
    return gen_cvar()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit, across the cores
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(BUILDERS)))) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
