# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE NEW-API LANE OF THE MIXED-MODELS FAMILY (lane verify-new-api, 2026-12-02; RECORD OWED: the release's one
# verification records it).
#
# Andrew, 2026-12-02: every exposed API endpoint new since 0.8.66 is verified on its CPU, GPU and digest paths, each
# with a fault-injection arm that verify catches. The mixed-models lanes (tools/identity_lanes/mixedmodels.py) pass
# the family and the working correlation by their top-level names (`mm.Binomial()`, `mm.Exchangeable()`) or leave
# them to the defaults, so no lane ran the statsmodels-style namespaces `mojolearn.mixedmodels.families` and
# `mojolearn.mixedmodels.cov_struct`, nor an explicit `Gaussian()` or `Independence()` (the defaults' own classes).
# This lane fits GEE through them, requires the explicit Gaussian / Independence fit to equal the default fit word
# for word (the door must read an explicit instance as it reads the default), and digests the GEEResults with its
# `digest_` (the digest path of the results object GEE.fit returns); it also reads the digest_ of the results objects
# MixedLM.fit and MixedGLM.fit return, which no lane read (GEE, MixedLM and MixedGLM hold no fitted state themselves:
# tools/coverage_four.py RESULT_DIGEST).
#
# It loads only the mixed-models bindings (`_mojolearn_x_mixedmodels_host`, and `_mojolearn_x_mixedmodels` on a GPU;
# bindings/lane_tests/new_api_mixedmodels.json). Both sides. Fixtures are light: `_mixed_panel`
# (tools/identity_lanes/mixedmodels.py, called at run time), 16 groups of 4 rows.
#
# tools/identity_break.py executes this file in the harness's namespace (`_load_lane_fragments`): every lane name is
# literal, nothing existing is rebound, every helper is prefixed `_new_api_mixed_`. The lane is one independent unit
# (its own fixture and fits); its parts are a few bounded fits run in order.

_NEW_API_MIXED_BATCH_NA = ("n/a:function (a fit over the whole panel it is given; a row subset is another fit, so "
                           "there is no row-wise batch proposition)")


def _new_api_mixed_parts(res, new):
    """A GEE result's answer: its coefficients, both covariances, scale, dependence parameter, fitted values,
    iterations, predict on new rows, and its digest_ (read twice, it must not move)."""
    first = res.digest_
    if res.digest_ != first:
        raise RuntimeError(f"GEEResults.digest_ moved between two reads: {first}")
    return _functions_d(res.params, res.cov_robust, res.cov_naive, float(res.scale), float(res.dep_params),
                        res.fittedvalues, int(res.n_iter), res.predict(new),
                        np.frombuffer(first.encode("ascii"), dtype=np.uint8))


@lane("fn-mixedmodels-explicit")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.mixedmodels.families and mojolearn.mixedmodels.cov_struct (lane verify-new-api, 2026-12-02; RECORD
    OWED): 16 groups x 4 rows of `_mixed_panel`. Parts: gauss_indep (GEE with families.Gaussian() and
    cov_struct.Independence(), which must equal the default fit's answer word for word), bin_exch
    (families.Binomial() with cov_struct.Exchangeable()), pois_ar1 (families.Poisson() with
    cov_struct.Autoregressive() on the time order). Each part is a GEEResults (checked) and digests its answer and
    its digest_. And the digest path of MixedLM and MixedGLM: lmm (the REML random-intercept fit) and glmm (the
    binomial Laplace fit through families.Binomial(), Nelder-Mead capped at 60 iterations: the cap is part of the
    fixture), each a MixedLMResults / MixedGLMResults (checked) whose digest_ is read twice and through
    mojolearn.digest, with its training_digest_. Both sides. Arms: vna-mixed-gee-score (cpu+gpu: the score of the one
    word body), vna-mixed-gee-binomial-mean-w (cpu+gpu: bin_exch, glmm), vna-mixed-lmm-logdet (cpu+gpu: lmm),
    vna-mixed-glmm-laplace (cpu+gpu: glmm), vna-mixed-gather-device (gpu: the device gather), vna-core-digest-chunk-tail
    (the digest walk)."""
    mm = ml.mixedmodels
    Xp, g, t, yg, yb, yk, _expo = _mixed_panel(16, 4, "fn-mixedmodels-explicit")
    new = np.ascontiguousarray(Xp[:6])

    def fit(model):
        res = model.fit()
        if not isinstance(res, mm.GEEResults):
            raise TypeError(f"GEE.fit returned {type(res).__name__}, not GEEResults")
        return res

    def gauss_indep():
        explicit = _new_api_mixed_parts(fit(mm.GEE(yg, Xp, g, family=mm.families.Gaussian(),
                                                   cov_struct=mm.cov_struct.Independence())), new)
        default = _new_api_mixed_parts(fit(mm.GEE(yg, Xp, g)), new)
        if explicit != default:
            raise AssertionError("GEE with families.Gaussian() and cov_struct.Independence() differs from the "
                                 "default fit (the same model)")
        return explicit

    def results_digest(res, kind):
        # MixedLM.fit / MixedGLM.fit return a new results object: its digest_ is the model's digest path
        if not isinstance(res, kind):
            raise TypeError(f"fit returned {type(res).__name__}, not {kind.__name__}")
        first = res.digest_
        if res.digest_ != first or ml.digest(res) != first:
            raise RuntimeError(f"{kind.__name__}.digest_ read twice, or through mojolearn.digest, gives two values")
        return _functions_d(res.fe_params, res.cov_re, float(res.llf),
                            np.frombuffer(first.encode("ascii"), dtype=np.uint8),
                            np.frombuffer(res.training_digest_.encode("ascii"), dtype=np.uint8))

    X2 = np.ascontiguousarray(Xp[:, :2])
    return _functions_resident(ml, "GEE", lambda p: dict(
        lmm=results_digest(mm.MixedLM(yg, Xp, g).fit(), mm.MixedLMResults),
        glmm=results_digest(mm.MixedGLM(yb, X2, g, family=mm.families.Binomial()).fit(maxiter=60),
                            mm.MixedGLMResults),
        gauss_indep=gauss_indep(),
        bin_exch=_new_api_mixed_parts(fit(mm.GEE(yb, Xp, g, family=mm.families.Binomial(),
                                                 cov_struct=mm.cov_struct.Exchangeable())), new),
        pois_ar1=_new_api_mixed_parts(fit(mm.GEE(yk, Xp, g, time=t, family=mm.families.Poisson(),
                                                 cov_struct=mm.cov_struct.Autoregressive())), new)), form="scalar")


_batch_decl(_NEW_API_MIXED_BATCH_NA, "fn-mixedmodels-explicit")
