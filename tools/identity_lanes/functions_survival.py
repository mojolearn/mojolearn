# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SURVIVAL FAMILY'S LANES (release family `survival`; lanes survival-1, survival-2 and survival-3, 2026-11-29).
#
# tools/identity_break.py executes this file in its own namespace after `functions` (fragments load in id order),
# so the `_functions_*` helpers defined there exist. Every lane here loads the survival bindings
# (`_mojolearn_x_survival_host`, and `_mojolearn_x_survival` on a GPU) and nothing of another family, so a survival
# change re-records only these lanes.
# Kaplan-Meier runs on the host cores of every installation: its lanes are one-sided, missing their GPU side
# (`_one_sided`). The log-rank tests have a GPU route since lane cov-audit-all (2026-12-01): their lane records both. The Cox model and the metrics have a GPU route (lane survival-3, the GPU binding
# `_mojolearn_x_survival`, the same bodies as the host column): their lanes record both sides, and the GPU column
# must equal the CPU column word for word. Fixtures are light: seeded, generated, 1200 subjects at most.



def _functions_survival_fixture(n, tag):
    """n subjects: durations on a grid of tenths in [0.1, 20] (many tied times), about a third censored, an entry
    time (left truncation) for every other subject, positive weights in hundredths, and four groups of unequal
    size. Float64 rounding in NumPy is IEEE on every box, so every box gets the same input words."""
    u = _hw((n,), tag + ":t", 0.0, 1.0).astype(np.float64)
    dur = np.round(0.1 + 19.9 * u * u, 1)
    ev = (_hw((n,), tag + ":e", 0.0, 3.0) > 1.0).astype(np.float64)
    ent = np.where(np.arange(n) % 2 == 0, np.round(dur * 0.3, 1), 0.0)
    w = np.round(_hw((n,), tag + ":w", 0.5, 3.0).astype(np.float64), 2)
    g = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 3], dtype=np.int32)[np.arange(n) % 10]
    return dur, ev, ent, w, g


@lane("fn-survival-km")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.KaplanMeierFitter (lane survival-1, 2026-11-29; RECORD OWED): 1200 subjects of `_functions_survival_fixture`;
    the plain fit, the weighted fit with left truncation, the log and plain bands at alpha 0.1, a caller's timeline;
    each part digests the timeline, estimate, band, Greenwood sums, event table, medians and the reads at fixed
    times (step, interpolated, at-risk counts, percentiles)."""
    dur, ev, ent, w, _g = _functions_survival_fixture(1200, "fn-survival-km")
    at = np.array([0.0, 0.5, 2.0, 5.0, 7.5, 12.0, 25.0])

    def parts(km):
        return _functions_d(km.timeline_, km.survival_function_, km.confidence_interval_, km.variance_,
                            km.event_table_, float(km.median_survival_time_), km.median_confidence_interval_,
                            km.survival_function_at_times(at), km.survival_function_at_times(at, interpolate=True),
                            km.cumulative_density_at_times(at), km.at_risk_counts(at),
                            km.percentile(np.array([0.9, 0.5, 0.25])),
                            km.predict(at))  # lane audit-verify (2026-11-29): predict, lifelines' alias

    return _functions_resident(ml, "KaplanMeierFitter", lambda p: dict(
        plain=parts(ml.KaplanMeierFitter().fit(dur, ev)),
        entry=parts(ml.KaplanMeierFitter().fit(dur, ev, entry=ent, weights=w)),
        log=parts(ml.KaplanMeierFitter(alpha=0.1, ci_transform="log").fit(dur, ev, weights=w)),
        lin=parts(ml.KaplanMeierFitter(ci_transform="plain").fit(dur, ev, entry=ent)),
        timeline=parts(ml.KaplanMeierFitter().fit(dur, ev, timeline=np.linspace(0.0, 20.0, 41))),
        # lane audit-verify (2026-11-29): fit_right_censoring, lifelines' explicit name, with a weight and an alpha
        right=parts(ml.KaplanMeierFitter().fit_right_censoring(dur, ev, weights=w, alpha=0.2))), form="scalar")


@lane("fn-survival-logrank")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.logrank_test and multivariate_logrank_test (lane survival-1, 2026-11-29; RECORD OWED): 1200
    subjects of `_functions_survival_fixture` in four groups; the two-group test (groups 0 and 1, weighted, with t_0) and the
    four-group test under each weighting."""
    dur, ev, _ent, w, g = _functions_survival_fixture(1200, "fn-survival-logrank")
    a = g == 0
    b = g == 1

    def parts(r):
        return _functions_d(float(r.test_statistic), float(r.p_value), int(r.degrees_of_freedom))

    return _functions_resident(ml, "logrank_test", lambda p: dict(
        two=parts(ml.logrank_test(dur[a], dur[b], ev[a], ev[b])),
        two_w=parts(ml.logrank_test(dur[a], dur[b], ev[a], ev[b], t_0=12.0, weights_A=w[a], weights_B=w[b])),
        k=parts(ml.multivariate_logrank_test(dur, g, ev)),
        wil=parts(ml.multivariate_logrank_test(dur, g, ev, weights=w, weightings="wilcoxon")),
        tw=parts(ml.multivariate_logrank_test(dur, g, ev, weightings="tarone-ware")),
        peto=parts(ml.multivariate_logrank_test(dur, g, ev, weightings="peto")),
        fh=parts(ml.multivariate_logrank_test(dur, g, ev, weightings="fleming-harrington", p=1.0, q=0.5)),
        t0=parts(ml.multivariate_logrank_test(dur, g, ev, t_0=8.0))), form="scalar")


def _functions_survival_cox_fixture(n, tag):
    """n subjects with three covariates (a hashed-stream column, a correlated one, a two-level one), durations on a
    grid of tenths (tied times), about a third censored, positive weights in hundredths, two strata, four clusters.
    Rounded in float64, IEEE on every box: every box gets the same input words."""
    a = _hw((n,), tag + ":a", -1.0, 1.0).astype(np.float64)
    b = np.round(0.5 * a + _hw((n,), tag + ":b", -0.5, 0.5).astype(np.float64), 3)
    c = (_hw((n,), tag + ":c", 0.0, 1.0) > 0.5).astype(np.float64)
    X = np.ascontiguousarray(np.stack([np.round(a, 3), b, c], axis=1))
    u = _hw((n,), tag + ":t", 0.0, 1.0).astype(np.float64)
    # The covariate's effect on the time is 1 / (1 + x/2 + x*x/8), the second-order Pade-like stand-in for
    # exp(-x/2) on [-1, 1] (lane diverge-recipes-1, 2026-12-01; was np.exp, the platform's transcendental, whose words
    # differ between macOS arm64 and Linux x86: the fixture must be IEEE adds, multiplies and divides only). Still
    # positive and decreasing in x. Bits change for fn-survival-cox and fn-survival-metrics (RECORD OWED).
    x0 = X[:, 0]
    dur = np.round(0.1 + 9.9 * u / (1.0 + 0.5 * x0 + 0.125 * (x0 * x0)), 1)
    ev = (_hw((n,), tag + ":e", 0.0, 3.0) > 1.0).astype(np.float64)
    w = np.round(_hw((n,), tag + ":w", 0.5, 2.0).astype(np.float64), 2)
    strata = (np.arange(n) % 2).astype(np.int32)
    cluster = (np.arange(n) % 4).astype(np.int32)
    return X, dur, ev, w, strata, cluster


@lane("fn-survival-cox")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.CoxPHFitter (lane survival-2, 2026-11-29; GPU side and left truncation lane survival-3; RECORD OWED):
    400 subjects of `_functions_survival_cox_fixture`; the Efron fit, the Breslow fit with an elastic-net penalty, the
    stratified weighted robust fit with clusters, the left-truncated robust fit stratified at the constructor; each part digests the coefficients, variance, baseline, concordance,
    log-likelihoods and the predictions (partial hazard, survival function at fixed times, median, expectation)."""
    Xc, dur, ev, w, strata, cluster = _functions_survival_cox_fixture(400, "fn-survival-cox")
    ent = np.where(np.arange(400) % 2 == 0, np.round(dur * 0.3, 1), 0.0)
    at = np.array([0.5, 1.0, 2.5, 5.0])

    def parts(c, s=None):
        return _functions_d(c.params_, c.variance_matrix_, c.baseline_hazard_, c.baseline_cumulative_hazard_,
                            float(c.log_likelihood_), float(c.log_likelihood_null_), float(c.concordance_index_),
                            int(c.iterations_), c.predict_partial_hazard(Xc[:32], strata=s),
                            c.predict_survival_function(Xc[:32], times=at, strata=s),
                            c.predict_median(Xc[:32], strata=s), c.predict_expectation(Xc[:32], strata=s),
                            float(c.log_likelihood_ratio_test().p_value),
                            # lane audit-verify (2026-11-29): the three predictions no part reached
                            c.predict_log_partial_hazard(Xc[:32], strata=s),
                            c.predict_cumulative_hazard(Xc[:32], times=at, strata=s),
                            c.predict_percentile(Xc[:32], p=0.75, strata=s))

    # lane ref-gaps-1: 300 of the 400 subjects tied at one time with an event: one tie group above COX_TIE_SPLIT
    # (its Efron terms split one per thread, survival/cox.mojo cox_tie_term_body), the Efron fit
    big_dur = np.where(np.arange(400) < 300, np.float64(1.0), dur)
    big_ev = np.where(np.arange(400) < 300, 1, ev)
    return _functions_resident(ml, "CoxPHFitter", lambda p: dict(
        big_tie=parts(ml.CoxPHFitter().fit(Xc, big_dur, big_ev)),
        efron=parts(ml.CoxPHFitter().fit(Xc, dur, ev)),
        breslow=parts(ml.CoxPHFitter(ties="breslow", penalizer=0.05, l1_ratio=0.5).fit(Xc, dur, ev)),
        strata=parts(ml.CoxPHFitter().fit(Xc, dur, ev, strata=strata, weights=w, cluster=cluster),
                     s=strata[:32]),
        entry=parts(ml.CoxPHFitter(strata=strata).fit(Xc, dur, ev, entry=ent, robust=True), s=strata[:32])),
        form="scalar")


@lane("fn-survival-metrics")
def _(ml, X, yc, yr, Xh=None):
    """The survival metrics (lane survival-2, 2026-11-29; GPU side lane survival-3; RECORD OWED): 600 subjects (400 training, 200 test) of
    `_functions_survival_cox_fixture` with a linear risk score and survival curves from it; Harrell's C in both
    conventions, Uno's C with and without tau, the cumulative/dynamic AUC at four times, the Brier scores and the
    integrated Brier score."""
    Xc, dur, ev, _w, _s, _c = _functions_survival_cox_fixture(600, "fn-survival-metrics")
    # lane diverge-recipes-1 (2026-12-01): the score and the curves are elementwise IEEE operations in a fixed order;
    # they were `Xc @ beta` (the host BLAS's fold) and np.exp (the platform's transcendental), and brier, censored and
    # ibs differed by MACHINE on both sides (sides-diverge-1). Bits change (RECORD OWED).
    risk = np.round((Xc[:, 0] * 0.8 + Xc[:, 1] * -0.3) + Xc[:, 2] * 0.5, 3)
    # lane audit-verify (2026-11-29): one tied, comparable pair in the training rows and one in the test rows (equal
    # risk; times 1.0 and 2.0 inside every row's range, the earlier an event), so the tie rule's arm
    # (coverage-survival-metrics-ties) moves the Harrell and Uno parts for certain
    for a in (0, 400):  # glue: the two fixed pairs
        risk[a + 1] = risk[a]
        dur[a], dur[a + 1], ev[a] = 1.0, 2.0, 1.0
    train = (ev[:400].astype(bool), dur[:400])
    # test times at most the largest training time: past it scikit-survival (and mojolearn) raise while G > 0
    test = (ev[400:].astype(bool), np.minimum(dur[400:], dur[:400].max()))
    rt = risk[400:]
    times = np.array([1.0, 2.0, 3.0, 4.0])
    # S(t | r) = 1 / (1 + h t / 10) with h = 1 + (r - min r) >= 1: decreasing in t and in the risk, in (0, 1]
    hz = 1.0 + (rt - rt.min())
    surv = np.ascontiguousarray(np.round(1.0 / (1.0 + (hz[:, None] * times[None, :]) / 10.0), 6))
    return _functions_resident(ml, "concordance_index", lambda p: dict(
        harrell=_functions_d(ml.concordance_index(dur, -risk, ev)),
        censored=_functions_d(ml.concordance_index_censored(ev.astype(bool), dur, risk)),
        ipcw=_functions_d(ml.concordance_index_ipcw(train, test, rt)),
        ipcw_tau=_functions_d(ml.concordance_index_ipcw(train, test, rt, tau=3.0)),
        auc=_functions_d(ml.cumulative_dynamic_auc(train, test, rt, times)),
        brier=_functions_d(ml.brier_score(train, test, surv, times)),
        ibs=_functions_d(ml.integrated_brier_score(train, test, surv, times))), form="scalar")


def _functions_survival_hex(text):
    """A digest string (64 hex digits) as its 32 bytes, for `_h`."""
    return np.frombuffer(bytes.fromhex(text), dtype=np.uint8).copy()


def _functions_survival_digests(ml, model, answer):
    """`model.digest_`, `model.training_digest_`, `mojolearn.digest(model)` (which must be `digest_`) and
    `mojolearn.digest(answer)` for one fitted survival model (lane cov-audit-all, 2026-12-01)."""
    d = model.digest_
    if ml.digest(model) != d:
        raise RuntimeError(f"mojolearn.digest({type(model).__name__}) differs from its digest_")
    return _functions_d(_functions_survival_hex(d), _functions_survival_hex(model.training_digest_),
                        _functions_survival_hex(ml.digest(answer)))


@lane("fn-survival-digest-km")
def _(ml, X, yc, yr, Xh=None):
    """`digest_` and `training_digest_` of KaplanMeierFitter, and the public `mojolearn.digest` of its answers and of
    a log-rank result object (lane cov-audit-all, 2026-12-01: digests for everything, so a user compares fits of
    their own data across devices; RECORD OWED). 300 subjects of `_functions_survival_fixture`, the weighted fit with
    left truncation; a read-only call between two reads must not move the digest."""
    dur, ev, ent, w, g = _functions_survival_fixture(300, "fn-survival-digest-km")
    at = np.array([0.0, 2.0, 7.5, 25.0])
    km = ml.KaplanMeierFitter().fit(dur, ev, entry=ent, weights=w)
    before = km.digest_
    answer = km.survival_function_at_times(at)
    if km.digest_ != before:
        raise RuntimeError("KaplanMeierFitter.digest_ moved across a read-only call")
    a, b = g == 0, g == 1
    test = ml.logrank_test(dur[a], dur[b], ev[a], ev[b])
    return _functions_resident(ml, "KaplanMeierFitter", lambda p: dict(
        km=_functions_survival_digests(ml, km, answer),
        logrank=_functions_d(_functions_survival_hex(ml.digest(test))),
        values=_functions_d(_functions_survival_hex(ml.digest((answer, float(km.median_survival_time_),
                                                               {"at": at}))))), form="scalar")


@lane("fn-survival-digest-cox")
def _(ml, X, yc, yr, Xh=None):
    """`digest_` and `training_digest_` of CoxPHFitter (the Newton-Raphson steps are its training record) and the
    public `mojolearn.digest` of a prediction, on both sides (lane cov-audit-all, 2026-12-01; RECORD OWED). 200
    subjects of `_functions_survival_cox_fixture`, the Efron fit and the Breslow fit with an elastic-net penalty."""
    Xc, dur, ev, _w, _s, _c = _functions_survival_cox_fixture(200, "fn-survival-digest-cox")
    at = np.array([0.5, 2.5])
    efron = ml.CoxPHFitter().fit(Xc, dur, ev)
    breslow = ml.CoxPHFitter(ties="breslow", penalizer=0.05, l1_ratio=0.5).fit(Xc, dur, ev)
    return _functions_resident(ml, "CoxPHFitter", lambda p: dict(
        efron=_functions_survival_digests(ml, efron, efron.predict_survival_function(Xc[:16], times=at)),
        breslow=_functions_survival_digests(ml, breslow, breslow.predict_partial_hazard(Xc[:16]))), form="scalar")


_one_sided("fn-survival-km", missing="gpu",
           reason="KaplanMeierFitter runs on the host cores in float64 (a sort and one pass); device='gpu' is refused by name")
# lane cov-audit-all (2026-12-01): logrank_test and multivariate_logrank_test run on the device too (survival/
# survival_device.mojo logrank_zv_device, the bodies of survival/logrank_bodies.mojo), so fn-survival-logrank records
# both sides; its one-sided record is gone
_one_sided("fn-survival-digest-km", missing="gpu",
           reason="KaplanMeierFitter and logrank_test run on the host cores in float64; device='gpu' is refused by name")
_batch_decl(_FUNCTIONS_BATCH_NA, "fn-survival-km", "fn-survival-logrank", "fn-survival-cox", "fn-survival-metrics",
            "fn-survival-digest-km", "fn-survival-digest-cox")
