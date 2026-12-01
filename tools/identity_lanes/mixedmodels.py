# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE MIXED-MODELS FAMILY'S LANES (release family `mixedmodels`; lane nf-mixed, 2026-12-01).
#
# tools/identity_break.py executes this file in its own namespace after `functions` (fragments load in id order),
# so the `_functions_*` helpers defined there exist. Every lane here loads the mixed-models host binding
# (`_mojolearn_x_mixedmodels_host`) and nothing of another family, so a change of the family re-records only these
# lanes. Every fit and read has both columns (GPU-gap round, lane cov-nf-b, 2026-12-01: the word bodies
# mixedmodels/*_words.mojo on the device image `_mojolearn_x_mixedmodels` and on the host image), so every lane runs
# both sides. Fixtures are light and seeded (the hashed stream `_hw`, then
# float64 adds, multiplies, divides and comparisons only: IEEE on every box, so every box gets the same input words).
# RECORD OWED for every lane below.


def _mixed_panel(groups, per, tag):
    """groups x per rows, the rows of a group interleaved with the others (the layout must gather them): an intercept
    and two covariates (a hashed column and a two-level one), a time that runs backwards inside each group, a group
    effect, a Gaussian response, a binary response and a count response built from them by comparisons and
    rational functions only."""
    n = groups * per
    g = (np.arange(n) % groups).astype(np.int64)
    t = (per - 1 - np.arange(n) // groups).astype(np.float64)
    a = np.round(_hw((n,), tag + ":a", -1.0, 1.0).astype(np.float64), 3)
    c = (_hw((n,), tag + ":c", 0.0, 1.0) > 0.5).astype(np.float64)
    X = np.ascontiguousarray(np.stack([np.ones(n), a, c], axis=1))
    effect = np.round(_hw((groups,), tag + ":u", -0.8, 0.8).astype(np.float64), 3)[g]
    noise = np.round(_hw((n,), tag + ":e", -0.5, 0.5).astype(np.float64), 3)
    eta = (0.3 + 0.8 * a) - 0.5 * c + effect
    y_gauss = eta + noise
    # P(y = 1) = 1 / (1 + 2^-eta) stand-in: the rational 0.5 + eta / (2 (1 + |eta|)), compared with a hashed uniform
    prob = 0.5 + eta / (2.0 * (1.0 + np.abs(eta)))
    y_bin = (_hw((n,), tag + ":b", 0.0, 1.0).astype(np.float64) < prob).astype(np.float64)
    # counts: the floor of a positive rational rate times a hashed uniform in [0, 3)
    rate = 1.0 + eta / (1.0 + np.abs(eta))
    y_cnt = np.floor(rate * _hw((n,), tag + ":k", 0.0, 3.0).astype(np.float64))
    expo = 1.0 + np.round(_hw((n,), tag + ":x", 0.0, 2.0).astype(np.float64), 2)
    return X, g, t, y_gauss, y_bin, y_cnt, expo


@lane("fn-mixed-gee")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.mixedmodels.GEE (lane nf-mixed, 2026-12-01; RECORD OWED): 40 groups x 4 rows of `_mixed_panel` (40
    groups: two leaves of the 32-group fold, so the fixed tree runs on both columns; GPU-gap round, bits change);
    the Gaussian fit under each working correlation (AR(1) on the time order), the binomial exchangeable fit, the
    Poisson AR(1) fit with an exposure and the naive covariance, the fixed-dependence fit (update_dep False) and a
    fit stopped by maxiter; each part digests the coefficients, both covariances, the scale, the dependence
    parameter, the fitted values, the iterations, conf_int, cov_params and predict on eight new rows. BOTH SIDES
    (GPU-gap round, lane cov-nf-b, 2026-12-01): the device column and the host column run the one word body
    mixedmodels/gee_words.mojo. Arms (cpu+gpu, in the word bodies): coverage-mixed-gee-score, -gee-naive,
    -gee-robust, -gee-alpha (exch, ar1, bin, pois), -gee-ar1-interior (ar1, pois), -offset-exposure (pois),
    mixed-gee (the exchangeable inverse: exch, bin, fixed), -gee-binomial-mean-w (bin, short), -gee-poisson-mean-w
    (pois), -gee-tree (every part: the two leaves' fold), -means-predict and -conf-int (every part, predict and
    conf_int); gpu only (the device column's own code; every part moves on the device side only):
    coverage-mixed-gather-device, -reads-device-conf-int and -gee-device-rows."""
    import mojolearn.mixedmodels as mm
    Xp, g, t, yg, yb, yk, expo = _mixed_panel(40, 4, "fn-mixed-gee")
    new = np.ascontiguousarray(Xp[:8])

    def parts(r):
        return _functions_d(r.params, r.cov_robust, r.cov_naive, r.bse, r.pvalues, float(r.scale),
                            float(r.dep_params), r.fittedvalues, int(r.n_iter), bool(r.converged),
                            r.conf_int(0.1), r.predict(new), r.cov_params())

    return _functions_resident(ml, "GEE", lambda p: dict(
        indep=parts(mm.GEE(yg, Xp, g).fit()),
        exch=parts(mm.GEE(yg, Xp, g, cov_struct=mm.Exchangeable()).fit()),
        ar1=parts(mm.GEE(yg, Xp, g, time=t, cov_struct=mm.Autoregressive()).fit()),
        bin=parts(mm.GEE(yb, Xp, g, family=mm.Binomial(), cov_struct=mm.Exchangeable()).fit()),
        pois=parts(mm.GEE(yk, Xp, g, time=t, family=mm.Poisson(), cov_struct=mm.Autoregressive(),
                          exposure=expo).fit(cov_type="naive")),
        fixed=parts(mm.GEE(yg, Xp, g, cov_struct="exchangeable", update_dep=False).fit(ddof_scale=0)),
        short=parts(mm.GEE(yb, Xp, g, family="binomial").fit(maxiter=2))), form="scalar")


@lane("fn-mixed-lmm")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.mixedmodels.MixedLM (lane nf-mixed, 2026-12-01; RECORD OWED): 24 groups x 5 rows of `_mixed_panel`;
    the REML and ML random-intercept fits and the REML random intercept and slope fit; each part digests the fixed
    effects, their covariance, cov_re, the scale, llf, the BLUPs, the fitted values, the optimizer's counts and
    conf_int, cov_params and predict (the model's own rows and four new rows). BOTH SIDES (GPU-gap round, lane
    cov-nf-b, 2026-12-01). Arms (cpu+gpu, in the word bodies unless named): mixed-lmm (log|V_i|), -lmm-blup, -lmm-suff,
    -lmm-finish-reml (reml, slope), -lmm-cov-scale, -nm-expand, -conf-int, -means-predict, -gee-tree (every part:
    the shared fold); -gather-device and -lmm-device-blup (gpu only)."""
    import mojolearn.mixedmodels as mm
    Xp, g, _t, yg, _yb, _yk, _x = _mixed_panel(24, 5, "fn-mixed-lmm")
    new = np.ascontiguousarray(Xp[:4])
    Z = np.ascontiguousarray(Xp[:, :2])

    def parts(r):
        return _functions_d(r.fe_params, r.cov_params_default, r.cov_re, float(r.scale), float(r.llf),
                            r.random_effects, r.fittedvalues, int(r.n_iter), int(r.n_eval), bool(r.converged),
                            r.conf_int(), r.cov_params(), r.predict(), r.predict(new))

    return _functions_resident(ml, "MixedLM", lambda p: dict(
        reml=parts(mm.MixedLM(yg, Xp, g).fit()),
        ml=parts(mm.MixedLM(yg, Xp, g).fit(reml=False)),
        slope=parts(mm.MixedLM(yg, Xp, g, exog_re=Z).fit(maxiter=400))), form="scalar")


@lane("fn-mixed-glmm")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.mixedmodels.MixedGLM (lane nf-mixed, 2026-12-01; RECORD OWED): 20 groups x 6 rows of
    `_mixed_panel`; the binomial and the Poisson random-intercept fits by the Laplace approximation (each Nelder-Mead
    run capped at 150 iterations: the cap is part of the fixture, the stop rule is reached on other data); each part
    digests the fixed effects, their covariance, cov_re, the conditional modes, llf, the fitted means and the
    optimizer's counts, conf_int, cov_params and predict on four new rows (the fixed-effects mean); pois_big (counts
    above 64, a 60-iteration cap) reaches the Stirling branch of the pinned log y! (GPU-gap round: bits change).
    BOTH SIDES (GPU-gap round, lane cov-nf-b, 2026-12-01). Arms (cpu+gpu, in the word bodies unless named):
    mixed-glmm (the Laplace log|H|), -glmm-means, -glmm-halving, -glmm-info, -glmm-logfact (pois, pois_big),
    -gee-binomial-mean-w (bin), -gee-poisson-mean-w (pois, pois_big), -nm-expand, -conf-int, -means-predict;
    -gather-device and -glmm-device-mode (gpu only)."""
    import mojolearn.mixedmodels as mm
    Xp, g, _t, _yg, yb, yk, _x = _mixed_panel(20, 6, "fn-mixed-glmm")
    X2 = np.ascontiguousarray(Xp[:, :2])
    new = np.ascontiguousarray(X2[:4])

    def parts(r):
        return _functions_d(r.fe_params, r.cov_params_default, r.cov_re, r.random_effects, float(r.llf),
                            float(r.deviance), r.fittedvalues, int(r.n_iter), int(r.n_eval), bool(r.converged),
                            r.conf_int(), r.cov_params(), r.predict(new))

    return _functions_resident(ml, "MixedGLM", lambda p: dict(
        bin=parts(mm.MixedGLM(yb, X2, g, family=mm.Binomial()).fit(maxiter=150)),
        pois=parts(mm.MixedGLM(yk, X2, g, family="poisson").fit(maxiter=150)),
        pois_big=parts(mm.MixedGLM(yk + 70.0, X2, g, family="poisson").fit(maxiter=60))), form="scalar")


_batch_decl(_FUNCTIONS_BATCH_NA, "fn-mixed-gee", "fn-mixed-lmm", "fn-mixed-glmm")
