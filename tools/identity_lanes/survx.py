# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SURVX FAMILY'S LANES (release family `survx`; lane nf-survx, 2026-12-01; RECORD OWED).
#
# tools/identity_break.py executes this file in its own namespace after `functions` (fragments load in id order), so
# the `_functions_*` helpers defined there exist. Every lane here loads the survx host binding
# (`_mojolearn_x_survx_host`) and nothing of another family (bindings/lane_tests/survx.json): the Fine-Gray and
# cause-specific fits run the survival family's Cox door compiled INTO that binding, not the survival binding.
# Every survx estimator runs on the host cores in float64: the lanes are one-sided, missing their GPU side
# (`_one_sided`). Fixtures are light (AGENTS.md "Verification has light fixtures"): seeded, generated, 600 subjects at
# most, every code path once; float64 inputs from IEEE adds, multiplies, divides and rounding only (no np.exp or
# BLAS), so every box gets the same input words.


def _survx_fixture(n, tag, p=2):
    """n subjects: p covariates (rounded hashed streams), durations on a grid of tenths in [0.1, 10] that shrink with
    the first covariate (many tied times, every one positive), event codes 0 (about a third), 1 and 2, an entry time
    for every third subject (left truncation, before its duration), positive weights in hundredths."""
    cols = [np.round(_hw((n,), f"{tag}:x{j}", -1.0, 1.0).astype(np.float64), 3) for j in range(p)]  # glue: p columns
    X = np.ascontiguousarray(np.stack(cols, axis=1))
    x0 = X[:, 0]
    u = _hw((n,), tag + ":t", 0.0, 1.0).astype(np.float64)
    dur = np.round(0.1 + 9.9 * u / (1.0 + 0.5 * x0 + 0.125 * (x0 * x0)), 1)
    dur = np.maximum(dur, 0.1)
    codes = np.floor(_hw((n,), tag + ":e", 0.0, 2.999).astype(np.float64))
    ent = np.where(np.arange(n) % 3 == 0, np.round(dur * 0.4, 1) - 0.05, 0.0)
    ent = np.maximum(ent, 0.0)
    w = np.round(_hw((n,), tag + ":w", 0.5, 2.0).astype(np.float64), 2)
    return X, dur, codes, ent, w


@lane("fn-survx-aj")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.AalenJohansenFitter (lane nf-survx, 2026-12-01; RECORD OWED): 600 subjects of `_survx_fixture`;
    cause 1 plain; cause 2 with left truncation, weights and alpha 0.1; cause 1 on a caller's timeline without the
    variance. Each part digests the timeline, the incidence, the variance, the band, the event table and the reads at
    fixed times. CPU only (one-sided). Arms: coverage-survx-aj-increment, -aj-variance, and (coverage round,
    2026-12-01) -aj-read (the reads) and -aj-band (plain, entry)."""
    _X, dur, codes, ent, w = _survx_fixture(600, "fn-survx-aj")
    at = np.array([0.0, 0.5, 2.0, 5.0, 7.5, 12.0])

    def parts(aj, var=True):
        extra = (aj.variance_, aj.confidence_interval_) if var else ()
        return _functions_d(aj.timeline_, aj.cumulative_density_, aj.event_table_,
                            aj.cumulative_density_at_times(at), float(aj.cumulative_density_at_times(3.0)), *extra)

    return _functions_resident(ml, "AalenJohansenFitter", lambda p: dict(
        plain=parts(ml.AalenJohansenFitter().fit(dur, codes, event_of_interest=1)),
        entry=parts(ml.AalenJohansenFitter(alpha=0.1).fit(dur, codes, event_of_interest=2, entry=ent, weights=w)),
        timeline=parts(ml.AalenJohansenFitter(calculate_variance=False).fit(
            dur, codes, event_of_interest=1, timeline=np.linspace(0.0, 10.0, 21)), var=False)), form="scalar")


@lane("fn-survx-finegray")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.FineGrayFitter (lane nf-survx, 2026-12-01; RECORD OWED): 300 subjects of `_survx_fixture` (two
    covariates); cause 1 with Breslow ties and the robust variance over subjects; cause 2 weighted with Efron ties,
    an L2 penalty and the model-based variance. Each part digests the coefficients, the variance, the standard
    errors, the subdistribution baseline, the log-likelihood, the iterations, the row count and the cumulative
    incidence of 32 subjects at fixed times. CPU only (one-sided). Arms: coverage-survx-fg-weight, and (coverage
    round, 2026-12-01) -fg-predict and coverage-survx-cox-gradient (the survival Cox body compiled into this
    binding)."""
    Xs, dur, codes, _ent, w = _survx_fixture(300, "fn-survx-finegray")
    at = np.array([0.5, 1.0, 2.5, 5.0, 8.0])

    def parts(fg):
        return _functions_d(fg.params_, fg.variance_matrix_, fg.standard_errors_, fg.baseline_cumulative_hazard_,
                            float(fg.log_likelihood_), int(fg.iterations_), int(fg.n_rows_),
                            fg.predict_cumulative_incidence(Xs[:32], times=at))

    return _functions_resident(ml, "FineGrayFitter", lambda p: dict(
        breslow=parts(ml.FineGrayFitter().fit(Xs, dur, codes, event_of_interest=1)),
        efron=parts(ml.FineGrayFitter(penalizer=0.05, ties="efron").fit(Xs, dur, codes, event_of_interest=2,
                                                                         weights=w, robust=False))), form="scalar")


@lane("fn-survx-csh")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.CauseSpecificCoxFitter (lane nf-survx, 2026-12-01; RECORD OWED): 300 subjects of `_survx_fixture`
    (two covariates, causes 1 and 2), the plain fit and the weighted, left-truncated, robust fit. Each part digests
    the stacked coefficients and standard errors, each cause's baseline hazard, and both causes' cumulative incidence
    of 32 subjects at fixed times. CPU only (one-sided). Arms: coverage-survx-csh-order, and (coverage round,
    2026-12-01) coverage-survx-cox-gradient (the survival Cox body compiled into this binding)."""
    Xs, dur, codes, ent, w = _survx_fixture(300, "fn-survx-csh")
    ent = np.minimum(ent, dur - 0.05)  # entry strictly before the duration (the Cox model's rule)
    at = np.array([0.5, 1.0, 2.5, 5.0, 8.0])

    def parts(cs):
        return _functions_d(cs.params_, cs.standard_errors_, cs.fitters_[1].baseline_hazard_,
                            cs.fitters_[2].baseline_hazard_,
                            cs.predict_cumulative_incidence(Xs[:32], times=at, event_of_interest=1),
                            cs.predict_cumulative_incidence(Xs[:32], times=at, event_of_interest=2))

    return _functions_resident(ml, "CauseSpecificCoxFitter", lambda p: dict(
        plain=parts(ml.CauseSpecificCoxFitter().fit(Xs, dur, codes)),
        entry=parts(ml.CauseSpecificCoxFitter(ties="breslow").fit(Xs, dur, codes, weights=w, entry=ent,
                                                                    robust=True))), form="scalar")


@lane("fn-survx-aft")
def _(ml, X, yc, yr, Xh=None):
    """The accelerated failure time models (lane nf-survx, 2026-12-01; RECORD OWED): 400 subjects of `_survx_fixture`
    (two covariates; an event is code 1 or 2, censored code 0); Weibull, exponential, log-normal and log-logistic
    fits, the Weibull also weighted with an L2 penalty and intercept-only. Each part digests the parameters, the
    variance, the log-likelihood, the iterations and the predictions of 32 subjects (survival and cumulative hazard
    at fixed times, median, 0.25 percentile, expectation). CPU only (one-sided). Arms: coverage-survx-aft-loglogistic,
    -aft-lognormal-tail, and (coverage round, 2026-12-01) -aft-weibull-event (weibull, weibull_w, exponential,
    intercept), -aft-percentile, -aft-expectation and -aft-predict-hazard (weibull, weibull_w, exponential)."""
    Xs, dur, codes, _ent, w = _survx_fixture(400, "fn-survx-aft")
    ev = (codes > 0.0).astype(np.float64)
    at = np.array([0.5, 1.0, 2.5, 5.0, 8.0])

    def parts(m, Xp):
        return _functions_d(m.params_, m.variance_matrix_, float(m.log_likelihood_), int(m.iterations_),
                            m.predict_survival_function(Xp, times=at), m.predict_cumulative_hazard(Xp, times=at),
                            m.predict_median(Xp), m.predict_percentile(Xp, p=0.25), m.predict_expectation(Xp))

    X32 = Xs[:32]
    return _functions_resident(ml, "WeibullAFTFitter", lambda p: dict(
        weibull=parts(ml.WeibullAFTFitter().fit(Xs, dur, ev), X32),
        weibull_w=parts(ml.WeibullAFTFitter(penalizer=0.1).fit(Xs, dur, ev, weights=w), X32),
        exponential=parts(ml.ExponentialAFTFitter().fit(Xs, dur, ev), X32),
        lognormal=parts(ml.LogNormalAFTFitter().fit(Xs, dur, ev), X32),
        loglogistic=parts(ml.LogLogisticAFTFitter().fit(Xs, dur, ev), X32),
        intercept=_functions_d(ml.WeibullAFTFitter().fit(None, dur, ev).params_)), form="scalar")


_one_sided("fn-survx-aj", missing="gpu",
           reason="AalenJohansenFitter runs on the host cores in float64 (a sort and passes over the unique times); "
                  "device='gpu' is refused by name")
_one_sided("fn-survx-finegray", missing="gpu",
           reason="FineGrayFitter runs on the host cores in float64 (the weighted rows and the survival Cox door's host "
                  "column); device='gpu' is refused by name")
_one_sided("fn-survx-csh", missing="gpu",
           reason="CauseSpecificCoxFitter runs on the host cores in float64 (the survival Cox door's host column); "
                  "device='gpu' is refused by name")
_one_sided("fn-survx-aft", missing="gpu",
           reason="the accelerated failure time models run on the host cores in float64; device='gpu' is refused by "
                  "name")
_batch_decl(_FUNCTIONS_BATCH_NA, "fn-survx-aj", "fn-survx-finegray", "fn-survx-csh", "fn-survx-aft")
