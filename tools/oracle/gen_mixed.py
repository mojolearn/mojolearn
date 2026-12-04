#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the mixed models (`mojolearn.mixedmodels.GEE`, `MixedLM`; lane oracle-G4, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_mixed.py [--write] [--jobs N]

Without --write it reports which files differ from what it would write (exit 1 when any does). statsmodels (its
version on each file's `reference` line) is called here, offline, ONCE per regeneration.

The files are in checks/oracle_fixtures/mixedmodels_owed/: their native check (checks/native_tests/
oracle_mixedmodels_owed.mojo, or the files moved to mixedmodels/ with a check) is not written yet, so
tools/oracle/build_endpoint_map.py marks the rows `owed ... check owed`. MixedGLM has no fixture: its reference is
lme4's glmer (nAGQ=1, the docstring), which is not in the environment, and statsmodels' mixed GLMs are Bayesian.

Words: ROWS, COLS (exog, float64 in64 slot 1, C order), endog float64 slot 0, groups float64 slot 2 (integer
labels, rows sorted by group); GEE: FAMILY 0 gaussian, 1 binomial, 2 poisson; COV 0 independence, 1 exchangeable,
2 autoregressive (time = the row's index within its group, grid=False); MAXITER, float CTOL. MixedLM: RE_COLS with
exog_re float64 slot 3 (absent: a random intercept); REML 0 / 1.
Outputs (GEE): params, bse (robust), the naive covariance, scale, dep_params. (MixedLM): fe_params, cov_re,
scale, bse_fe, llf.
"""
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import statsmodels
import statsmodels.api as sm

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "mixedmodels_owed"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_mixed.py --write"
SM = f"statsmodels {statsmodels.__version__}"


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def sig10(v):
    """10 significant digits: run-to-run stable expectations (the tolerances are far wider)."""
    return np.array([float(f"{t:.10g}") for t in np.ravel(v)])


def panel(r, groups, per, p):
    g = np.repeat(np.arange(groups), per)
    x = np.column_stack([np.ones(groups * per), r.normal(size=(groups * per, p - 1))])
    u = r.normal(scale=0.7, size=groups)[g]
    return g, x, u


def gen_gee():
    fix = Fixture(FAMILY, "mojolearn.mixedmodels.GEE", f"{SM} statsmodels.genmod.generalized_estimating_equations.GEE"
                  "(endog, exog, groups, time, family, cov_struct).fit(maxiter, ctol)",
                  "mojolearn.mixedmodels.GEE(endog, exog, groups, time, family, cov_struct).fit()", REGEN)
    r = rng("gee")
    fams = [("gaussian", sm.families.Gaussian()), ("binomial", sm.families.Binomial()),
            ("poisson", sm.families.Poisson())]
    covs = [("independence", lambda: sm.cov_struct.Independence()),
            ("exchangeable", lambda: sm.cov_struct.Exchangeable()),
            ("autoregressive", lambda: sm.cov_struct.Autoregressive(grid=False))]
    for fi, (fname, fam) in enumerate(fams):
        for ci, (cname, cov) in enumerate(covs):
            g, x, u = panel(r, 25, 6, 3)
            eta = x @ np.array([0.3, 0.8, -0.5]) + u
            if fname == "gaussian":
                y = eta + r.normal(size=eta.size)
            elif fname == "binomial":
                y = (r.random(eta.size) < 1 / (1 + np.exp(-eta))).astype(float)
            else:
                y = r.poisson(np.exp(0.5 * eta)).astype(float)
            t = np.tile(np.arange(6), 25).astype(float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = sm.GEE(y, x, groups=g, time=t, family=fam, cov_struct=cov()).fit(maxiter=60, ctol=1e-8)
            c = fix.case(f"{fname}_{cname}").op("GEE_FIT").word("FAMILY", fi).word("COV", ci).word("MAXITER", 60)
            c.float("CTOL", 1e-8).word("ROWS", x.shape[0]).word("COLS", x.shape[1])
            c.input64(y, 0).input64(x, 0).input64(g.astype(float), 0)
            c.output(sig10(res.params), 1, 1e-6, 1e-8).output(sig10(res.bse), 1, 1e-5, 1e-8)
            c.output(sig10(res.cov_naive), 1, 1e-5, 1e-10).output(sig10([res.scale]), 1, 1e-6, 1e-10)
            c.output(sig10([float(np.ravel(res.cov_struct.dep_params)[0]) if cname != "independence" else 0.0]), 1,
                     1e-5, 1e-8)
            c.why("float64 on both sides, iterated to ctol 1e-8 (statsmodels starts from a GLM fit, Mojolearn from"
                  " zeros: the same root): params rtol 1e-6, robust bse and the naive covariance rtol 1e-5, scale"
                  " rtol 1e-6, the working correlation rtol 1e-5")
    return fix


def gen_mixedlm():
    fix = Fixture(FAMILY, "mojolearn.mixedmodels.MixedLM", f"{SM} statsmodels.regression.mixed_linear_model.MixedLM"
                  "(endog, exog, groups, exog_re).fit(reml)", "mojolearn.mixedmodels.MixedLM(endog, exog, groups,"
                  " exog_re).fit(reml=...)", REGEN)
    r = rng("mixedlm")
    for name, re_slope, reml in (("intercept_reml", False, True), ("intercept_ml", False, False),
                                 ("slope_reml", True, True)):
        g, x, u = panel(r, 30, 8, 3)
        slope = r.normal(scale=0.4, size=30)[g]
        y = x @ np.array([1.0, 0.5, -0.3]) + u + (slope * x[:, 1] if re_slope else 0.0) + r.normal(scale=0.8,
                                                                                                   size=g.size)
        exog_re = x[:, :2] if re_slope else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sm.MixedLM(y, x, groups=g, exog_re=exog_re).fit(reml=reml)
        c = fix.case(name).op("MIXEDLM_FIT").word("ROWS", x.shape[0]).word("COLS", x.shape[1]).word("REML", int(reml))
        c.word("RE_COLS", 2 if re_slope else 1).input64(y, 0).input64(x, 0).input64(g.astype(float), 0)
        if re_slope:
            c.input64(exog_re, 0)
        k = x.shape[1]
        c.output(sig10(res.fe_params), 1, 1e-5, 1e-7).output(sig10(res.cov_re), 1, 1e-3, 1e-5)
        c.output(sig10([res.scale]), 1, 1e-4, 1e-8).output(sig10(res.bse_fe[:k]), 1, 1e-4, 1e-8)
        c.output(sig10([res.llf]), 1, 1e-7, 1e-7)
        c.why("float64 optimum of the (RE)ML likelihood reached by different optimizers: fixed effects rtol 1e-5,"
              " the random-effects covariance rtol 1e-3 + 1e-5 (flat likelihood in it), scale and bse rtol 1e-4,"
              " the log-likelihood at the optimum rtol 1e-7")
    return fix


BUILDERS = [gen_gee, gen_mixedlm]


def build(unit):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return unit()


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each endpoint's fixture is an independent unit: one process per unit
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
