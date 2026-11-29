# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SURVIVAL FAMILY'S LANES (release family `survival`; lanes survival-1 and survival-2, 2026-11-29).
#
# tools/identity_break.py executes this file in its own namespace after `functions` (fragments load in id order),
# so the `_functions_*` helpers defined there exist. Every lane here loads the survival host binding
# (`_mojolearn_x_survival_host`) and nothing of another family, so a survival change re-records only these lanes.
# The survival family runs on the host cores of every installation (no GPU route yet): each lane is one-sided,
# missing its GPU side (`_one_sided`). Fixtures are light: seeded, generated, 1200 subjects at most.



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
                            km.percentile(np.array([0.9, 0.5, 0.25])))

    return _functions_resident(ml, "KaplanMeierFitter", lambda p: dict(
        plain=parts(ml.KaplanMeierFitter().fit(dur, ev)),
        entry=parts(ml.KaplanMeierFitter().fit(dur, ev, entry=ent, weights=w)),
        log=parts(ml.KaplanMeierFitter(alpha=0.1, ci_transform="log").fit(dur, ev, weights=w)),
        lin=parts(ml.KaplanMeierFitter(ci_transform="plain").fit(dur, ev, entry=ent)),
        timeline=parts(ml.KaplanMeierFitter().fit(dur, ev, timeline=np.linspace(0.0, 20.0, 41)))), form="scalar")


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


_one_sided("fn-survival-km", missing="gpu",
           reason="KaplanMeierFitter runs on the host cores in float64 (a sort and one pass); device='gpu' is refused by name")
_one_sided("fn-survival-logrank", missing="gpu",
           reason="logrank_test and multivariate_logrank_test run on the host cores in float64; device='gpu' is refused by name")
_batch_decl(_FUNCTIONS_BATCH_NA, "fn-survival-km", "fn-survival-logrank")
