#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the quantitative-finance family `mojolearn.mcrisk` (lane oracle-G7, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_mcrisk.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/mcrisk/ differ from what it would write (exit 1
when any does); with --write it rewrites them. The references are called here, offline, once per regeneration;
nothing here is imported by a test or by the product.

References:
- black_scholes, black_scholes_merton, delta, gamma, vega, theta, rho, implied_volatility: py_vollib's analytical
  formulas (`py_vollib.black_scholes_merton` and its `greeks.analytical`; py_vollib is not in the environment), written
  below in float64 with scipy.special.ndtr / the normal density, evaluated on the float32 words the door hands the
  native entry. The implied volatility is SciPy's brentq root (xtol 1e-15) of that float64 price.
- value_at_risk, expected_shortfall, var_es: the documented historical definitions (numpy float64 sort of the float32
  words): VaR = -x_(k), ES = -mean of the k smallest, k = max(1, floor(n (1 - c) + 1e-9)).
- stress_test: the float64 matrix product scenarios @ positions.
- GaussianCopula, StudentTCopula, ClaytonCopula, GumbelCopula, FrankCopula: statsmodels (version on each file's line)
  `pdf`, `logpdf`, `cdf` and `fit_corr_param`.
The simulation and Monte Carlo functions (simulate_*, mc_*, monte_carlo_var) have no same-stream reference: their
invariant checks are in checks/native_tests/oracle_mcrisk.mojo (no fixture).

The fixture's words (checks/native_tests/oracle_mcrisk.mojo maps them onto the host entries of mcrisk/host_run.mojo):
op MC_BS with WHAT (mcrisk/bs.mojo BS_*), inputs S, K, t, r, sigma, q, cp (+1 call, -1 put), each with its stride
(1, or 0 = broadcast), `items` the option count; op MC_IV with MAXITER and float TOL, inputs price, S, K, t, r, q, cp;
op MC_VAR with float CONF, words N, M, input the (N, M) C-order P&L, outputs VaR (M) and ES (M); op MC_STRESS with
words S, M, inputs positions (M) and scenarios (S, M); op MC_COPULA with words FAMILY (mcrisk/copula.mojo COP_*),
TASK (COP_LOGPDF 1, COP_PDF 2, COP_CDF 3, COP_FIT 4), N, D, input 0 the raw parameter words (corr d x d [, df] or
theta; one zero word for a fit), input 1 the observations (N, D); a fit's output is float64 (d x d, or theta).
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
import scipy.optimize as so
import scipy.special as sp
from scipy import stats as scipy_stats
import statsmodels
from statsmodels.distributions.copula.api import (
    ClaytonCopula, FrankCopula, GaussianCopula, GumbelCopula, StudentTCopula,
)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "mcrisk"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_mcrisk.py --write"
VOLLIB = (f"py_vollib's analytical Black-Scholes-Merton formulas (not in the environment) in float64 with"
          f" scipy {scipy.__version__} scipy.special.ndtr")
SM = f"statsmodels {statsmodels.__version__} statsmodels.distributions.copula.api"
WHAT = {"price": 0, "delta": 1, "gamma": 2, "vega": 3, "theta": 4, "rho": 5}
COP = {"gauss": 0, "t": 1, "clayton": 2, "gumbel": 3, "frank": 4}
TASK = {"logpdf": 1, "pdf": 2, "cdf": 3, "fit": 4}


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn.mcrisk." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


# ------------------------------------------------------------------------------------------- the closed form


def bsm(what, cp, s, k, t, r, sig, q):
    """py_vollib.black_scholes_merton (price) and greeks.analytical, float64, vectorised."""
    sqt = np.sqrt(t)
    d1 = (np.log(s / k) + (r - q + 0.5 * sig * sig) * t) / (sig * sqt)
    d2 = d1 - sig * sqt
    sf = s * np.exp(-q * t)
    kf = k * np.exp(-r * t)
    pdf1 = np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi)
    n1, n2 = sp.ndtr(cp * d1), sp.ndtr(cp * d2)
    if what == "price":
        return cp * (sf * n1 - kf * n2)
    if what == "delta":
        return cp * np.exp(-q * t) * n1
    if what == "gamma":
        return np.exp(-q * t) * pdf1 / (s * sig * sqt)
    if what == "vega":
        return sf * pdf1 * sqt * 0.01
    if what == "theta":
        first = sf * pdf1 * sig / (2 * sqt)
        return (-first - cp * r * kf * n2 + cp * q * sf * n1) / 365.0
    return cp * t * kf * n2 * 0.01


def option_grid(r, n, scale=1.0, q_on=True):
    s = r.uniform(60, 140, n) * scale
    k = r.uniform(60, 140, n) * scale
    t = r.uniform(0.05, 3.0, n)
    rr = r.uniform(0.0, 0.08, n)
    sig = r.uniform(0.08, 0.7, n)
    q = r.uniform(0.0, 0.05, n) if q_on else np.zeros(n)
    cp = np.where(r.uniform(size=n) < 0.5, 1.0, -1.0)
    return [f32(v) for v in (s, k, t, rr, sig, q, cp)]


# Tolerances. Every word of the native body is float32 (log, exp, the normal CDF and density of mcrisk/arith.mojo):
# d1 carries a few float32 ulps of its terms, so a cell is within a few 1e-6 of its magnitude scale. Each output's
# scale: price ~ S (atol 2e-5 S: deep out-of-the-money prices are differences of two float32 words of size S N(d)),
# delta ~ 1, gamma ~ 1 / (S sigma sqrt t), vega ~ S sqrt t / 100, theta ~ S sigma / (2 sqrt t) / 365, rho ~ K t / 100.
def bs_tol(what, s, k, t, sig):
    smax = float(np.max(np.abs(s)))
    kmax = float(np.max(np.abs(k)))
    if what == "price":
        return 1e-4, 2e-5 * max(smax, kmax)
    if what == "delta":
        return 1e-5, 4e-6
    if what == "gamma":
        g = float(np.max(1.0 / (s * sig * np.sqrt(t))))
        return 1e-4, 1e-6 * g
    if what == "vega":
        return 1e-4, 2e-7 * smax * float(np.max(np.sqrt(t)))
    if what == "theta":
        return 2e-4, 2e-8 * smax * float(np.max(sig / np.sqrt(t)))
    return 1e-4, 2e-7 * kmax * float(np.max(t))


BS_WHY = ("float32 body (log, exp, normal CDF/density each within a few ulps): rtol 1e-4 to 2e-4 and an absolute"
          " floor of a few 1e-6 of the output's scale (price ~ S, vega ~ S sqrt t / 100, theta ~ S sigma / (2 sqrt t)"
          " / 365, rho ~ K t / 100), because a deep out-of-the-money value is the difference of two float32 words of"
          " the scale's size")


def bs_case(fix, name, what, cols, strides):
    s, k, t, rr, sig, q, cp = cols
    n = max(c.size for c in cols)
    full = [np.broadcast_to(c, (n,)) for c in cols]
    want = bsm(what, full[6], full[0], full[1], full[2], full[3], full[4], full[5])
    c = fix.case(name).op("MC_BS").word("WHAT", WHAT[what]).items(n)
    for col, st in zip(cols, strides):
        c.input(col, st)
    rtol, atol = bs_tol(what, full[0], full[1], full[2], full[4])
    c.output(want, 1, rtol, atol).why(BS_WHY)


def gen_bs(name, what, merton):
    pub = {"price": "black_scholes_merton" if merton else "black_scholes"}.get(what, what)
    call = (f"mojolearn.mcrisk.{pub}(flag, S, K, t, r, sigma" + (", q" if merton or what != "price" else "")
            + ")")
    fix = fx(pub, VOLLIB + f": {'black_scholes_merton' if merton else 'black_scholes'}"
             + ("" if what == "price" else f" greeks.analytical.{what}"), call)
    r = rng(pub)
    q_on = merton or what != "price"
    one = [1, 1, 1, 1, 1, 1, 1]
    bs_case(fix, name + "grid", what, option_grid(r, 48, q_on=q_on), one)
    s, k, t, rr, sig, q, cp = option_grid(r, 12, q_on=q_on)
    # broadcast: one spot, rate, volatility, dividend and flag against twelve strikes and expiries
    bs_case(fix, name + "broadcast", what, [s[:1], k, t, rr[:1], sig[:1], q[:1], f32([1.0])], [0, 1, 1, 0, 0, 0, 0])
    # one option, a put, the textbook S = K
    bs_case(fix, name + "atm_put", what, [f32([100.0]), f32([100.0]), f32([1.0]), f32([0.05]), f32([0.2]),
                                           f32([0.02 if q_on else 0.0]), f32([-1.0])], one)
    # deep in and out of the money, short and long expiries, low and high volatility
    s = f32([100, 100, 100, 100, 100, 100, 100, 100])
    k = f32([40, 250, 40, 250, 99, 101, 100, 100])
    t = f32([0.5, 0.5, 0.5, 0.5, 1.0 / 365, 1.0 / 365, 10.0, 0.25])
    rr = f32([0.03, 0.03, 0.03, 0.03, 0.01, 0.01, 0.05, 0.0])
    sig = f32([0.2, 0.2, 0.2, 0.2, 0.3, 0.3, 0.15, 0.02])
    q = f32([0.01 if q_on else 0.0] * 8)
    cp = f32([1, 1, -1, -1, 1, -1, 1, -1])
    bs_case(fix, name + "extremes", what, [s, k, t, rr, sig, q, cp], one)
    # a large price scale (S and K near 1e4): the same relative words
    bs_case(fix, name + "scale_1e4", what, option_grid(r, 8, scale=100.0, q_on=q_on), one)
    return fix


def gen_black_scholes():
    return gen_bs("", "price", False)


def gen_black_scholes_merton():
    return gen_bs("", "price", True)


def gen_delta():
    return gen_bs("", "delta", True)


def gen_gamma():
    return gen_bs("", "gamma", True)


def gen_vega():
    return gen_bs("", "vega", True)


def gen_theta():
    return gen_bs("", "theta", True)


def gen_rho():
    return gen_bs("", "rho", True)


def gen_implied_volatility():
    fix = fx("implied_volatility", VOLLIB + f": the root (scipy.optimize.brentq, xtol 1e-15) of the float64"
             f" price at the float32 price word", "mojolearn.mcrisk.implied_volatility(price, S, K, t, r, flag, q,"
             " tol=1e-6, maxiter=100)")
    r = rng("iv")
    s, k, t, rr, sig, q, cp = option_grid(r, 40)
    # keep vega per unit of volatility above 0.5 (the inverse is well conditioned): K within 30% of S, t >= 0.1
    k = f32(np.clip(k, s * 0.75, s * 1.3))
    t = f32(np.maximum(t, 0.1))
    price = f32(bsm("price", cp, s, k, t, rr, sig, q))
    want = np.empty(price.size)
    atol = 0.0
    for i in range(price.size):
        f = lambda v: bsm("price", cp[i], s[i], k[i], t[i], rr[i], v, q[i]) - price[i]  # noqa: E731
        want[i] = so.brentq(f, 1e-6, 10.0, xtol=1e-15, rtol=4 * np.finfo(float).eps)
        vega = bsm("vega", cp[i], s[i], k[i], t[i], rr[i], want[i], q[i]) * 100.0
        # the float32 price body's error (2e-6 of S) over vega, plus the stopping tolerance 1e-6
        atol = max(atol, 2e-6 * s[i] / vega + 2e-6)
    c = fix.case("grid").op("MC_IV").word("MAXITER", 100).float("TOL", 1e-6).items(price.size)
    for col in (price, s, k, t, rr, q, cp):
        c.input(col, 1)
    c.output(want, 1, 0.0, atol)
    c.why("the volatility of the float64 price at the float32 price word; the float32 body's price error (2e-6 of S)"
          " over vega per unit volatility (>= 0.5 on this grid) plus the stopping tolerance 1e-6")
    # out of bounds: below the intrinsic value and at or above the upper bound answer NaN
    pr = f32([1.0, 100.0, 0.5, 200.0])
    c = fix.case("no_solution_nan").op("MC_IV").word("MAXITER", 100).float("TOL", 1e-6).items(4)
    for col in (pr, f32([100.0] * 4), f32([80.0, 80.0, 120.0, 120.0]), f32([1.0] * 4), f32([0.05] * 4),
                f32([0.0] * 4), f32([1, 1, -1, -1])):
        c.input(col, 1)
    c.output([np.nan] * 4, 1, 0.0, 0.0)
    c.why("a call price below S - K e^-rt, a call price at S, a put price below its intrinsic value and a put price"
          " above K e^-rt have no volatility: NaN, as py_vollib raises for them (documented: NaN with a status word)")
    return fix


# ------------------------------------------------------------------------------------------- historical risk


def tail(n, conf):
    return max(1, int(n * (1.0 - conf) + 1e-9))


def var_es_ref(x, conf):
    n = x.shape[0]
    k = tail(n, conf)
    srt = np.sort(x, axis=0)
    return -srt[k - 1], -srt[:k].mean(axis=0)


def var_case(fix, name, x, conf, which):
    x = f32(x)
    if x.ndim == 1:
        x = x[:, None]
    v, e = var_es_ref(x, conf)
    c = fix.case(name).op("MC_VAR").float("CONF", conf).word("N", x.shape[0]).word("M", x.shape[1])
    c.items(x.shape[1]).input(x, 0)
    scale = float(np.max(np.abs(x))) if x.size else 1.0
    if which in (0, 1):
        c.output(v, 1, 0.0, 0.0)
    else:
        c.outslot(x.shape[1], 1)
    if which in (0, 2):
        c.output(e, 1, 2e-6, 2e-7 * scale)
    else:
        c.outslot(x.shape[1], 1)
    c.why("VaR is one input word, exactly; ES is a float32 tree sum of k words over k: rtol 2e-6 plus 2e-7 of the"
          " largest |P&L|")


def gen_risk(pub, which):
    call = {0: "var_es(pnl, confidence)", 1: "value_at_risk(pnl, confidence)",
            2: "expected_shortfall(pnl, confidence)"}[which]
    fix = fx(pub, "the documented historical definitions (numpy float64 sort of the float32 words): VaR = -x_(k),"
             " ES = -mean of the k smallest, k = max(1, floor(n (1 - c) + 1e-9))", "mojolearn.mcrisk." + call)
    r = rng(pub)
    var_case(fix, "normal_1000_99", r.normal(0, 1, 1000), 0.99, which)
    var_case(fix, "cols_500x4_95", r.standard_t(3, (500, 4)), 0.95, which)
    var_case(fix, "k_two_of_twenty_90", r.normal(0, 1, 20), 0.9, which)
    ties = np.round(r.normal(0, 2, 200))
    var_case(fix, "ties_at_quantile", ties, 0.9, which)
    var_case(fix, "one_scenario", [-3.5], 0.99, which)
    var_case(fix, "all_equal", np.full(50, 2.25), 0.9, which)
    var_case(fix, "large_scale", r.normal(0, 1, 300) * 1e6, 0.975, which)
    var_case(fix, "all_gains", r.uniform(1, 2, 100), 0.95, which)
    c = fix.case("empty_refused").op("MC_VAR").float("CONF", 0.99).word("N", 0).word("M", 1).items(1)
    c.input([0.0], 0).outslot(1, 1).outslot(1, 1).refuse("pnl has no scenario")
    c = fix.case("confidence_one_refused").op("MC_VAR").float("CONF", 1.0).word("N", 3).word("M", 1).items(1)
    c.input([1.0, 2.0, 3.0], 0).outslot(1, 1).outslot(1, 1).refuse("confidence must be in (0, 1)")
    return fix


def gen_var_es():
    return gen_risk("var_es", 0)


def gen_value_at_risk():
    return gen_risk("value_at_risk", 1)


def gen_expected_shortfall():
    return gen_risk("expected_shortfall", 2)


def gen_stress_test():
    fix = fx("stress_test", "numpy float64 scenarios @ positions on the float32 words",
             "mojolearn.mcrisk.stress_test(positions, scenarios)")
    r = rng("stress")
    for name, s, m, scale in [("grid_20x6", 20, 6, 1.0), ("one_factor", 7, 1, 1.0), ("one_scenario", 1, 9, 1.0),
                              ("large_positions", 10, 5, 1e6)]:
        pos = f32(r.normal(0, 1, m) * scale)
        sh = f32(r.normal(0, 0.05, (s, m)))
        want = sh @ pos
        c = fix.case(name).op("MC_STRESS").word("S", s).word("M", m).items(s).input(pos, 0).input(sh, 0)
        bound = float(np.max(np.abs(sh) @ np.abs(pos)))
        c.output(want, 1, 0.0, 2 * m * 6e-8 * bound + 1e-30)
        c.why("a float32 fold of m products, ascending: m rounding errors of at most 2^-24 of the sum of |products|")
    return fix


# ------------------------------------------------------------------------------------------- copulas


def unif(r, n, d, lo=0.05, hi=0.95):
    return f32(r.uniform(lo, hi, (n, d)))


def cop_case(fix, name, family, task, d, raw, u, want, rtol, atol, why):
    c = fix.case(name).op("MC_COPULA").word("FAMILY", COP[family]).word("TASK", TASK[task])
    c.word("N", u.shape[0]).word("D", d).items(u.shape[0]).input(raw, 0).input(u, 0)
    c.output(want, 1, rtol, atol).why(why)


ELL_WHY = ("float32 normal quantiles and a float32 quadratic form: the log density within 3e-4 absolute plus 1e-4"
           " relative (the density the same, relative); margins in [0.05, 0.95]")
T_WHY = ("float32 t quantile by the pinned bisection (48 steps after bracketing) and float32 lgamma: the log density"
         " within 5e-4 absolute plus 2e-4 relative; margins in [0.05, 0.95]")
ARCH_WHY = ("float32 pow, log and exp of the closed forms: within 2e-4 relative plus 5e-5 absolute; margins in"
            " [0.05, 0.95]")


def ell_raw(corr, df=None):
    raw = list(np.asarray(corr, dtype=np.float64).ravel())
    if df is not None:
        raw.append(df)
    return f32(raw)


def gen_gaussian():
    fix = fx("GaussianCopula", SM + ".GaussianCopula(corr, k_dim).logpdf / pdf / fit_corr_param",
             "mojolearn.mcrisk.GaussianCopula(corr, k_dim).logpdf(u) / pdf(u) / fit_corr_param(data)")
    r = rng("gauss")
    corr2 = np.array([[1.0, 0.6], [0.6, 1.0]])
    corr3 = np.array([[1.0, 0.5, -0.3], [0.5, 1.0, 0.2], [-0.3, 0.2, 1.0]])
    for name, corr in (("d2", corr2), ("d3", corr3)):
        d = corr.shape[0]
        raw = ell_raw(corr)
        cop = GaussianCopula(corr=f32(corr), k_dim=d)
        u = unif(r, 25, d)
        cop_case(fix, "logpdf_" + name, "gauss", "logpdf", d, raw, u, cop.logpdf(u), 1e-4, 3e-4, ELL_WHY)
        cop_case(fix, "pdf_" + name, "gauss", "pdf", d, raw, u, cop.pdf(u), 4e-4, 1e-6, ELL_WHY)
    # identity correlation: the log density is 0 everywhere
    u = unif(r, 6, 2)
    cop_case(fix, "logpdf_independent", "gauss", "logpdf", 2, ell_raw(np.eye(2)), u, np.zeros(6), 0.0, 1e-5,
             "identity correlation: the quadratic form cancels the margins' squares (float32, 1e-5)")
    fit_cases(fix, "gauss", GaussianCopula, r)
    c = fix.case("not_positive_definite").op("MC_COPULA").word("FAMILY", 0).word("TASK", 1).word("N", 1)
    c.word("D", 3).items(1).input(ell_raw([[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]]), 0)
    c.input(f32([[0.5, 0.5, 0.5]]), 0).outslot(1, 1).refuse("not positive definite")
    return fix


def gen_student_t():
    fix = fx("StudentTCopula", SM + ".StudentTCopula(corr, df, k_dim).logpdf / pdf / fit_corr_param",
             "mojolearn.mcrisk.StudentTCopula(corr, df, k_dim).logpdf(u) / pdf(u) / fit_corr_param(data)")
    r = rng("tcop")
    for name, corr, df in (("d2_df4", np.array([[1.0, -0.4], [-0.4, 1.0]]), 4.0),
                           ("d3_df7", np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.5], [0.1, 0.5, 1.0]]), 7.0)):
        d = corr.shape[0]
        cop = StudentTCopula(corr=f32(corr), df=df, k_dim=d)
        u = unif(r, 20, d)
        raw = ell_raw(corr, df)
        cop_case(fix, "logpdf_" + name, "t", "logpdf", d, raw, u, cop.logpdf(u), 2e-4, 5e-4, T_WHY)
        cop_case(fix, "pdf_" + name, "t", "pdf", d, raw, u, cop.pdf(u), 6e-4, 1e-6, T_WHY)
    fit_cases(fix, "t", lambda k_dim=2: StudentTCopula(df=5.0, k_dim=k_dim), r)
    return fix


def arch_cases(fix, family, cls, thetas, r, tasks=("logpdf", "pdf", "cdf"), dims=(2,)):
    for theta in thetas:
        for d in dims:
            cop = cls(theta=float(np.float32(theta)), k_dim=d)
            u = unif(r, 20, d)
            raw = f32([theta])
            tag = f"{theta:g}".replace("-", "m").replace(".", "p")
            for task in tasks:
                want = getattr(cop, task)(u)
                why = ARCH_WHY
                if task == "logpdf" and family == "frank" and theta < 0:
                    # statsmodels' FrankCopula.logpdf takes log(theta) and answers NaN for a negative theta, while
                    # its pdf is right: the reference is log(pdf)
                    want = np.log(cop.pdf(u))
                    why = ARCH_WHY + "; the reference is log(statsmodels pdf): its logpdf is NaN for theta < 0"
                cop_case(fix, f"{task}_d{d}_theta{tag}", family, task, d, raw, u, want, 2e-4, 5e-5, why)


def fit_cases(fix, family, cls, r):
    """fit_corr_param from Kendall's tau-b: a positive, a negative, and a tied sample (statsmodels' kendalltau is
    tau-b, as the native counts)."""
    is_ell = family in ("gauss", "t")
    rows = [("fit_positive", 0.8), ("fit_negative", -0.7)]
    for name, rho in rows:
        z = r.normal(size=(60, 2))
        z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho * rho) * z[:, 1]
        fit_one(fix, family, cls, name, f32(z), is_ell)
    z = np.round(r.normal(size=(40, 2)) * 2) / 2
    z[:, 1] += z[:, 0]
    fit_one(fix, family, cls, "fit_ties", f32(z), is_ell)
    if is_ell:
        z = r.normal(size=(50, 3))
        z[:, 2] += 0.7 * z[:, 0]
        fit_one(fix, family, cls, "fit_d3", f32(z), is_ell)


def fit_one(fix, family, cls, name, x, is_ell):
    d = x.shape[1]
    cop = cls(k_dim=d)
    p = cop.fit_corr_param(x)
    if is_ell:
        if np.ndim(p) == 0:
            want = np.array([[1.0, p], [p, 1.0]])
        else:
            want = np.asarray(p)
        rtol, atol, why = 1e-12, 1e-15, ("tau-b from exact integer counts; sin(pi tau / 2) in float64 (the portable"
                                         " binary64 sine): rtol 1e-12")
    else:
        want = np.array([p])
        if family == "frank":
            rtol, atol, why = 1e-5, 1e-6, ("tau-b exact; theta the pinned bisection (200 steps) of tau(theta) with"
                                           " Debye D1 by Simpson's rule on 2000 intervals (error ~1e-13) against"
                                           " statsmodels' root of its quadrature: rtol 1e-5")
            tau = scipy_stats.kendalltau(x[:, 0], x[:, 1])[0]
            if tau < 0:
                # DELIBERATE DIFFERENCE (lane oracle-3, 2026-12-05): statsmodels' tau_frank answers its Taylor
                # expansion (x / 9 - x^3 / 900 + ... - 691 x^11 / 4249941696000) for every theta <= 1, so for a
                # negative theta the expansion stands in far outside its range: it never reaches tau = -0.577
                # (its extreme is about -0.49 near -6) and least_squares stops at theta = -6.0016, whose true tau
                # is -0.514. Frank's tau is odd in theta (tau(-theta) = -tau(theta)), so the reference is
                # -theta_from_tau(-tau): statsmodels' own root on its Debye branch (theta > 1) for |tau|.
                want = np.array([-cop.theta_from_tau(-tau)])
                why = why + ("; DELIBERATE DIFFERENCE for tau < 0: -theta_from_tau(-tau) (Frank's tau is odd),"
                             " because statsmodels' fit uses its theta <= 1 Taylor expansion for every negative"
                             " theta and answers -6.0016 (true tau -0.514) for tau -0.577")
        else:
            rtol, atol, why = 1e-12, 1e-15, "tau-b exact; the closed form of tau in float64: rtol 1e-12"
    c = fix.case(name).op("MC_COPULA").word("FAMILY", COP[family]).word("TASK", TASK["fit"])
    c.word("N", x.shape[0]).word("D", d).items(x.shape[0]).input([0.0], 0).input(x, 0)
    c.output(want, 1, rtol, atol).why(why)


def gen_clayton():
    fix = fx("ClaytonCopula", SM + ".ClaytonCopula(theta, k_dim).logpdf / pdf / cdf / fit_corr_param",
             "mojolearn.mcrisk.ClaytonCopula(theta, k_dim).logpdf(u) / pdf(u) / cdf(u) / fit_corr_param(data)")
    r = rng("clayton")
    arch_cases(fix, "clayton", ClaytonCopula, [0.5, 2.0, 6.0], r, dims=(2, 3))
    fit_cases(fix, "clayton", ClaytonCopula, r)
    c = fix.case("negative_theta_refused").op("MC_COPULA").word("FAMILY", 2).word("TASK", 2).word("N", 1)
    c.word("D", 2).items(1).input([-0.5], 0).input(f32([[0.5, 0.5]]), 0).outslot(1, 1)
    c.refuse("theta must be positive")
    return fix


def gen_gumbel():
    fix = fx("GumbelCopula", SM + ".GumbelCopula(theta).logpdf / pdf / cdf / fit_corr_param",
             "mojolearn.mcrisk.GumbelCopula(theta).logpdf(u) / pdf(u) / cdf(u) / fit_corr_param(data)")
    r = rng("gumbel")
    arch_cases(fix, "gumbel", GumbelCopula, [1.2, 1.5, 4.0], r)
    for name, rho in (("fit_positive", 0.8),):
        z = r.normal(size=(60, 2))
        z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho * rho) * z[:, 1]
        fit_one(fix, "gumbel", GumbelCopula, name, f32(z), False)
    # a negative tau: statsmodels answers 1 / (1 - tau) < 1, outside Gumbel's theta >= 1; Mojolearn answers 1
    # (independence, the boundary of the family) -- a deliberate, documented difference
    z = r.normal(size=(60, 2))
    z[:, 1] = -0.7 * z[:, 0] + 0.7 * z[:, 1]
    c = fix.case("fit_negative_tau_is_independence").op("MC_COPULA").word("FAMILY", 3).word("TASK", 4)
    c.word("N", 60).word("D", 2).items(60).input([0.0], 0).input(f32(z), 0)
    c.output([1.0], 1, 0.0, 0.0)
    c.why("DELIBERATE DIFFERENCE: statsmodels' fit answers 1 / (1 - tau) < 1 for tau < 0, a value GumbelCopula itself"
          " refuses; Mojolearn answers theta = 1 (independence, the family's boundary), exactly")
    return fix


def gen_frank():
    fix = fx("FrankCopula", SM + ".FrankCopula(theta).logpdf / pdf / cdf / fit_corr_param",
             "mojolearn.mcrisk.FrankCopula(theta).logpdf(u) / pdf(u) / cdf(u) / fit_corr_param(data)")
    r = rng("frank")
    # negative theta (negative dependence) is statsmodels' too: the density and cdf take any nonzero theta
    arch_cases(fix, "frank", FrankCopula, [-4.0, 0.5, 5.0, 20.0], r)
    fit_cases(fix, "frank", FrankCopula, r)
    c = fix.case("zero_theta_refused").op("MC_COPULA").word("FAMILY", 4).word("TASK", 2).word("N", 1)
    c.word("D", 2).items(1).input([0.0], 0).input(f32([[0.5, 0.5]]), 0).outslot(1, 1)
    c.refuse("theta must be nonzero")
    return fix


BUILDERS = [gen_black_scholes, gen_black_scholes_merton, gen_delta, gen_gamma, gen_vega, gen_theta, gen_rho,
            gen_implied_volatility, gen_var_es, gen_value_at_risk, gen_expected_shortfall, gen_stress_test,
            gen_gaussian, gen_student_t, gen_clayton, gen_gumbel, gen_frank]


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
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
