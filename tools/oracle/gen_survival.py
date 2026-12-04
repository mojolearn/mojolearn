#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the survival family (lane oracle-G5, 2026-12-04): `KaplanMeierFitter`, `logrank_test`,
`multivariate_logrank_test` and `concordance_index`, against lifelines 0.30; the scikit-survival metrics
(`concordance_index_censored`, `concordance_index_ipcw`, `cumulative_dynamic_auc`, `brier_score`,
`integrated_brier_score`) against scikit-survival 0.28 (lane oracle-G5c).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_survival.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/survival/ differ from what it would write (exit
1 when any does); with --write it rewrites them. lifelines is called here, offline, ONCE per regeneration; nothing
here is imported by a test or by the product. The format is tools/oracle/oracle_fixture.py's; the check is
checks/native_tests/oracle_survival.mojo. The family computes in float64 and its inputs are admitted as float64, so
every input is an `in64` slot and the tolerances are float64 ones (a few hundred roundings of a sum of logarithms or
of a quadratic form).

The family's words:
- SURV_OP_KM: N, HAS_ENTRY, N_TIMELINE, CI (0 log-log, 1 log, 2 plain: survival/km.mojo KM_CI_*), the float ALPHA;
  slots durations, events, weights, then entry when HAS_ENTRY, then the timeline when N_TIMELINE > 0. Outputs, in
  order: [rows, points], the timeline, the survival function, and (OUTS 2 and more) the band ((lower, upper) per
  point), the median, then (OUTS 3) Greenwood's sum and (OUTS 4) the event table (time, removed, observed,
  censored, entrance, at risk per row). The words the door forms: z = the normal quantile of 1 - alpha / 2.
- SURV_OP_LOGRANK: N, K, WEIGHTING (survival/logrank.mojo LR_*: 0 log-rank, 1 wilcoxon, 2 tarone-ware, 3 peto,
  4 fleming-harrington), floats T0 (-1: none), P, Q; slots durations, events, weights, group codes (0..K-1, the label
  step's sorted order; the two-sample test's A is 0, B is 1). Outputs: the statistic, the p-value.
- SURV_OP_PAIRS: N, FORM (0 lifelines: the scores are survival times, negated into risks as the door does; 1
  scikit-survival: risks), float TOL; slots times, scores, events. Outputs: the concordance index, then (FORM 1) the
  counts (concordant, discordant, tied_risk, tied_time).
- SURV_OP_IPCW (lane oracle-G5c): N, NTR, HAS_TAU, floats TAU, TOL; slots test times, test events, risks, training
  times, training events. Outputs as SURV_OP_PAIRS FORM 1.
- SURV_OP_AUC: N, NTR, NT, COLS (1, or NT: one risk column per time), float TOL; slots test times, test events, risks
  (N x COLS), training times, training events, the evaluation times. Outputs: the AUC per time, the mean AUC.
- SURV_OP_BRIER: N, NTR, NT, INTEGRATED (1: integrated_brier_score); slots test times, test events, survival
  probabilities (N x NT), training times, training events, the evaluation times. Outputs: brier_score's (times,
  scores), or integrated_brier_score's one value.
- SURV_OP_COX: N, P, K (strata), HAS_STRATA, HAS_ENTRY, HAS_CLUSTER, N_CLUSTERS, ROBUST, BASELINE, floats PENALIZER,
  L1_RATIO; slots X (N x P), durations, events, weights, strata codes, cluster codes, entry times (zeros when unused;
  codes 0..K-1 in sorted label order). Efron ties. Outputs: params_, standard_errors_, log_likelihood_, the null
  log-likelihood, concordance_index_, then (BASELINE) the baseline timeline and cumulative hazard (times x K).
"""
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import lifelines
import numpy as np
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from lifelines.utils import concordance_index

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "survival"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_survival.py --write"
LIFELINES = f"lifelines {lifelines.__version__}"
WEIGHTINGS = [None, "wilcoxon", "tarone-ware", "peto", "fleming-harrington"]


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def survival_data(r, n, ties=True):
    t = r.exponential(5.0, n)
    if ties:
        t = np.ceil(t)          # tied times: several events and censorings at one time
    c = r.exponential(8.0, n)
    if ties:
        c = np.ceil(c)
    e = (t <= c).astype(float)
    return np.minimum(t, c), e


# ---------------------------------------------------------------------------------------------------- Kaplan-Meier

KM_WHY = ("float64 throughout: S is the exponential of a sum of logarithms (lifelines' form) and the band a few"
          " transcendental functions of S and Greenwood's sum: rtol 1e-12 plus 1e-14; the timeline, the counts of the"
          " event table and the median are exact")


def r_band(sf, green, alpha, ci):
    """The 'log' and 'plain' bands as R's survival::survfit documents them (conf.type 'log': exp(log S +- z se);
    'plain': S +- z S se, se = sqrt(Greenwood's sum)), clipped to [0, 1], [1, 1] where S = 1 and [0, 0] where S =
    0; float64 from lifelines' S and Greenwood sum (lifelines has the log-log band only)."""
    from scipy.stats import norm
    z = norm.ppf(1 - alpha / 2)
    se = np.sqrt(green)
    if ci == 1:
        lo, hi = sf * np.exp(-z * se), np.minimum(sf * np.exp(z * se), 1.0)
    else:
        lo, hi = np.maximum(sf - z * sf * se, 0.0), np.minimum(sf + z * sf * se, 1.0)
    lo = np.where(sf >= 1.0, 1.0, np.where(sf <= 0.0, 0.0, lo))
    hi = np.where(sf >= 1.0, 1.0, np.where(sf <= 0.0, 0.0, hi))
    return np.column_stack([lo, hi])


def km_case(fix, name, dur, ev, wt=None, entry=None, timeline=None, alpha=0.05, outs=4, why=KM_WHY, ci=0):
    n = len(dur)
    kmf = KaplanMeierFitter(alpha=alpha)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kmf.fit(dur, ev, timeline=timeline, entry=entry, weights=wt)
    c = fix.case(name).op("SURV_OP_KM").items(n).word("N", n).word("HAS_ENTRY", int(entry is not None))
    c.word("N_TIMELINE", 0 if timeline is None else len(timeline)).word("CI", ci).word("OUTS", outs)
    c.float("ALPHA", alpha)
    c.input64(dur, 1).input64(ev, 1).input64(np.ones(n) if wt is None else wt, 1)
    if entry is not None:
        c.input64(entry, 1)
    if timeline is not None:
        c.input64(timeline, 1)
    table = kmf.event_table
    m = len(kmf.timeline)
    c.output([len(table), m], 1, 0.0, 0.0)
    c.output(kmf.timeline, 1, 0.0, 0.0)
    c.output(kmf.survival_function_.values.ravel(), 1, 1e-12, 1e-14)
    if outs >= 2:
        sf = kmf.survival_function_.values.ravel()
        band = kmf.confidence_interval_.values if ci == 0 else r_band(sf, kmf._cumulative_sq_.values.ravel(), alpha, ci)
        c.output(np.asarray(band).ravel(), 2, 1e-12, 1e-14)
        c.output([kmf.median_survival_time_], 1, 0.0, 0.0)
    if outs >= 3:
        c.output(kmf._cumulative_sq_.values.ravel(), 1, 1e-12, 1e-14)
    if outs >= 4:
        rows = np.column_stack([table.index.values.astype(float), table[["removed", "observed", "censored",
                                                                         "entrance", "at_risk"]].values])
        c.output(rows.ravel(), 6, 1e-12, 1e-12)
    return c.why(why)


def gen_km():
    fix = fx("KaplanMeierFitter", f"{LIFELINES} lifelines.KaplanMeierFitter(alpha).fit(durations, event_observed,"
             " timeline, entry, weights): timeline, survival_function_, confidence_interval_ (exponential"
             " Greenwood), median_survival_time_, _cumulative_sq_ (Greenwood), event_table",
             "mojolearn.KaplanMeierFitter(alpha=a).fit(durations, event_observed, timeline=t, entry=e, weights=w)")
    r = rng("km")
    km_case(fix, "hand_table", np.array([1.0, 2.0, 2.0, 3.0, 5.0]), np.array([1.0, 1.0, 0.0, 1.0, 0.0]))
    d, e = survival_data(r, 120)
    km_case(fix, "ties_censoring", d, e)
    d, e = survival_data(r, 60, ties=False)
    km_case(fix, "continuous_alpha_10", d, e, alpha=0.10)
    km_case(fix, "log_band", d, e, ci=1, why=KM_WHY + "; the 'log' band is R survival's conf.type='log' formula")
    km_case(fix, "plain_band", d, e, alpha=0.2, ci=2,
            why=KM_WHY + "; the 'plain' band is R survival's conf.type='plain' formula, clipped to [0, 1]")
    d, e = survival_data(r, 40)
    e[:] = 1.0
    km_case(fix, "all_events_reaches_zero", d, e)
    d, e = survival_data(r, 30)
    e[:] = 0.0
    e[0] = 1.0
    km_case(fix, "one_event_median_never", d, e)
    d, e = survival_data(r, 80)
    entry = np.floor(r.uniform(0, 1, 80) * d * 0.6)
    km_case(fix, "left_truncation", d, e, entry=entry)
    d, e = survival_data(r, 50)
    km_case(fix, "given_timeline", d, e, timeline=np.array([0.0, 0.5, 1.0, 2.5, 4.0, 7.0, 30.0]), outs=1,
            why=KM_WHY + "; with a given timeline only the timeline and S are compared (lifelines builds its band"
            " from the event-table rows, not the timeline's)")
    d, e = survival_data(r, 45)
    km_case(fix, "integer_weights", d, e, wt=r.integers(1, 4, 45).astype(float), outs=2)
    w = r.uniform(0.5, 2.0, 45)
    km_case(fix, "fractional_weights", d, e, wt=w,
            why=KM_WHY + "; lifelines 0.30 truncates the weighted at-risk counts to uint64 in Greenwood's sum"
                         " (kaplan_meier_fitter.py `_additive_var`) and the body does the same (survival/km_words.mojo"
                         " `km_terms_unit`), so the band and Greenwood's sum are compared with fractional weights too")
    return fix


# ---------------------------------------------------------------------------------------------------- log-rank

LR_WHY = ("float64 Z and V over the event times and a (k-1) x (k-1) generalized inverse: the statistic within rtol"
          " 1e-10 plus 1e-12 (V's elimination); the p-value the float64 chi-square tail of it: rtol 1e-9 plus 1e-15")


def lr_case(fix, name, dur, ev, codes, k, weighting=None, t0=-1.0, p=0.0, q=0.0, wt=None, res=None):
    n = len(dur)
    c = fix.case(name).op("SURV_OP_LOGRANK").items(n).word("N", n).word("K", k)
    c.word("WEIGHTING", WEIGHTINGS.index(weighting)).float("T0", t0).float("P", p).float("Q", q)
    c.input64(dur, 1).input64(ev, 1).input64(np.ones(n) if wt is None else wt, 1).input64(codes, 1)
    c.output([res.test_statistic], 1, 1e-10, 1e-12).output([res.p_value], 1, 1e-9, 1e-15)
    return c.why(LR_WHY)


def gen_logrank():
    fix = fx("logrank_test", f"{LIFELINES} lifelines.statistics.logrank_test(durations_A, durations_B,"
             " event_observed_A, event_observed_B, t_0, weights_A, weights_B, weightings, p, q)",
             "mojolearn.logrank_test(dA, dB, eA, eB, t_0=t0, weightings=w, p=p, q=q)")
    r = rng("logrank")
    da, ea = survival_data(r, 50)
    db, eb = survival_data(r, 40)
    db = db * 1.3
    dur, ev = np.concatenate([da, db]), np.concatenate([ea, eb])
    codes = np.r_[np.zeros(50), np.ones(40)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for w in WEIGHTINGS:
            kw = {"p": 1.0, "q": 0.5} if w == "fleming-harrington" else {}
            res = logrank_test(da, db, ea, eb, weightings=w, **kw)
            lr_case(fix, "weighting_" + (w or "none").replace("-", "_"), dur, ev, codes, 2, w,
                    p=kw.get("p", 0.0), q=kw.get("q", 0.0), res=res)
        res = logrank_test(da, db, ea, eb, t_0=6.0)
        lr_case(fix, "truncated_t0", dur, ev, codes, 2, t0=6.0, res=res)
        res = logrank_test([1.0, 3.0], [2.0, 4.0])
        lr_case(fix, "hand_two_by_two", np.array([1.0, 3.0, 2.0, 4.0]), np.ones(4), np.array([0.0, 0, 1, 1]), 2,
                res=res)
        wa, wb = r.integers(1, 4, 50).astype(float), r.integers(1, 4, 40).astype(float)
        res = logrank_test(da, db, ea, eb, weights_A=wa, weights_B=wb)
        lr_case(fix, "case_weights", dur, ev, codes, 2, wt=np.r_[wa, wb], res=res)
    return fix


def gen_multivariate_logrank():
    fix = fx("multivariate_logrank_test", f"{LIFELINES} lifelines.statistics.multivariate_logrank_test("
             "event_durations, groups, event_observed, weights, t_0, weightings, p, q)",
             "mojolearn.multivariate_logrank_test(durations, groups, event_observed, t_0=t0, weightings=w)")
    r = rng("mlogrank")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, k, w, t0 in (("three_groups", 3, None, -1.0), ("four_groups_wilcoxon", 4, "wilcoxon", -1.0),
                               ("three_groups_peto_t0", 3, "peto", 5.0)):
            n = 40 * k
            g = r.integers(0, k, n)
            d, e = survival_data(r, n)
            d = d * (1.0 + 0.2 * g)
            res = multivariate_logrank_test(d, g, e, t_0=t0, weightings=w)
            lr_case(fix, name, d, e, g.astype(float), k, w, t0=t0, res=res)
        res = multivariate_logrank_test([1.0, 2.0, 3.0], [0, 1, 2], [1, 1, 1])
        lr_case(fix, "hand_three_singletons", np.array([1.0, 2.0, 3.0]), np.ones(3), np.array([0.0, 1.0, 2.0]), 3,
                res=res)
    return fix


# ---------------------------------------------------------------------------------------------------- concordance

def gen_concordance():
    fix = fx("concordance_index", f"{LIFELINES} lifelines.utils.concordance_index(event_times, predicted_scores,"
             " event_observed)", "mojolearn.concordance_index(event_times, predicted_scores, event_observed)")
    r = rng("cindex")
    why = ("pair counts are exact integers (halves for tied scores) and the index one float64 division: rtol 1e-15")
    for name, n, ties, score_ties in (("continuous", 80, False, False), ("tied_times", 90, True, False),
                                      ("tied_scores", 70, False, True), ("tied_both", 100, True, True)):
        d, e = survival_data(r, n, ties=ties)
        s = d * r.uniform(0.5, 1.5, n)
        if score_ties:
            s = np.round(s)
        cidx = concordance_index(d, s, e)
        c = fix.case(name).op("SURV_OP_PAIRS").items(n).word("N", n).word("FORM", 0).float("TOL", 0.0)
        c.input64(d, 1).input64(s, 1).input64(e, 1).output([cidx], 1, 1e-15, 0.0).why(why)
    c = fix.case("no_events_refused").op("SURV_OP_PAIRS").items(3).word("N", 3).word("FORM", 0).float("TOL", 0.0)
    c.input64([1.0, 2.0, 3.0], 1).input64([1.0, 2.0, 3.0], 1).input64([0.0, 0.0, 0.0], 1)
    try:
        concordance_index([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0, 0, 0])
        raise AssertionError("lifelines answered with no comparable pair")
    except ZeroDivisionError:
        pass
    c.why("lifelines raises ZeroDivisionError ('No admissable pairs'); Mojolearn raises ValueError with its own"
          " words: the case pins Mojolearn's refusal")
    c.refuse("no comparable pairs")
    return fix


# ---------------------------------------------------------------------------------------------- scikit-survival metrics
# (lane oracle-G5c, 2026-12-04) The survival family's metrics against scikit-survival 0.28 `sksurv.metrics`.

def _sksurv():
    import sksurv
    import sksurv.metrics as skm
    return f"scikit-survival {sksurv.__version__}", skm


def surv_pair(e, t):
    from sksurv.util import Surv
    return Surv.from_arrays(event=np.asarray(e, dtype=bool), time=np.asarray(t, dtype=float))


def metric_data(r, n_train, n_test, ties=True, close_train=True):
    """A training and a test sample of one population; with `close_train` the training data ends with a subject
    censored past every test time (G reaches 0 only there, so no test time is past a positive G)."""
    dtr, etr = survival_data(r, n_train, ties)
    dte, ete = survival_data(r, n_test, ties)
    if close_train:
        top = max(dtr.max(), dte.max()) + 1.0
        dtr[-1], etr[-1] = top, 0.0
    return dtr, etr, dte, ete


def risk_of(r, d, tie_grid=0.0):
    """A risk that ranks the test times roughly backwards (higher risk, earlier event), optionally on a grid (ties)."""
    s = -np.log(d + 0.5) + r.normal(0.0, 0.6, len(d))
    return np.round(s / tie_grid) * tie_grid if tie_grid > 0 else s


CINDEX_WHY = ("the pair counts are exact integers and the index one float64 division of a weighted (1 / G^2) or"
              " unweighted fixed-order sum: rtol 1e-13 on the index; the counts exact")


def gen_censored():
    lib, skm = _sksurv()
    fix = fx("concordance_index_censored", f"{lib} sksurv.metrics.concordance_index_censored(event_indicator,"
             " event_time, estimate, tied_tol): (cindex, concordant, discordant, tied_risk, tied_time)",
             "mojolearn.concordance_index_censored(event_indicator, event_time, estimate, tied_tol=tol)")
    r = rng("censored")
    for name, n, ties, grid, tol in (("continuous", 80, False, 0.0, 1e-8), ("tied_times", 90, True, 0.0, 1e-8),
                                     ("tied_risks", 70, True, 0.5, 1e-8), ("wide_tol", 60, True, 0.0, 0.25),
                                     ("zero_tol", 60, True, 0.5, 0.0)):
        d, e = survival_data(r, n, ties=ties)
        s = risk_of(r, d, grid)
        res = skm.concordance_index_censored(e.astype(bool), d, s, tied_tol=tol)
        c = fix.case(name).op("SURV_OP_PAIRS").items(n).word("N", n).word("FORM", 1).float("TOL", tol)
        c.input64(d, 1).input64(s, 1).input64(e, 1)
        c.output([res[0]], 1, 1e-13, 0.0).output(list(res[1:]), 1, 0.0, 0.0).why(CINDEX_WHY)
    d = np.array([1.0, 1.0, 2.0, 3.0])
    e = np.array([1.0, 0.0, 1.0, 0.0])
    s = np.array([3.0, 2.0, 2.0, 1.0])
    res = skm.concordance_index_censored(e.astype(bool), d, s)
    c = fix.case("hand_event_censored_same_time").op("SURV_OP_PAIRS").items(4).word("N", 4).word("FORM", 1)
    c.float("TOL", 1e-8).input64(d, 1).input64(s, 1).input64(e, 1)
    c.output([res[0]], 1, 1e-15, 0.0).output(list(res[1:]), 1, 0.0, 0.0)
    c.why("five pairs by hand; the censoring at the event's time is comparable and counted in tied_time")
    c = fix.case("all_censored_refused").op("SURV_OP_PAIRS").items(3).word("N", 3).word("FORM", 1)
    c.float("TOL", 1e-8).input64([1.0, 2.0, 3.0], 1).input64([3.0, 2.0, 1.0], 1).input64([0.0, 0.0, 0.0], 1)
    try:
        skm.concordance_index_censored(np.zeros(3, bool), np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0]))
        raise AssertionError("scikit-survival answered with every subject censored")
    except ValueError:
        pass
    c.why("scikit-survival raises ValueError('All samples are censored'); Mojolearn raises ValueError 'no comparable"
          " pairs' (its own words): the case pins Mojolearn's refusal")
    c.refuse("no comparable pairs")
    return fix


def ipcw_case(fix, skm, name, dtr, etr, dte, ete, s, tau=None, tol=1e-8, refuse=None):
    n, ntr = len(dte), len(dtr)
    c = fix.case(name).op("SURV_OP_IPCW").items(n).word("N", n).word("NTR", ntr)
    c.word("HAS_TAU", int(tau is not None)).float("TAU", 0.0 if tau is None else tau).float("TOL", tol)
    c.input64(dte, 1).input64(ete, 1).input64(s, 1).input64(dtr, 1).input64(etr, 1)
    try:
        res = skm.concordance_index_ipcw(surv_pair(etr, dtr), surv_pair(ete, dte), s, tau=tau, tied_tol=tol)
    except ValueError as err:
        if refuse is None:
            raise
        return c.why(f"scikit-survival raises ValueError ({err}); Mojolearn's words are pinned").refuse(refuse)
    if refuse is not None:
        raise AssertionError(f"{name}: scikit-survival answered")
    c.output([res[0]], 1, 1e-13, 0.0).output(list(res[1:]), 1, 0.0, 0.0)
    return c.why(CINDEX_WHY + "; G is the Kaplan-Meier curve of the training censorings (exact rationals rounded"
                 " once per factor, then a product)")


def gen_ipcw():
    lib, skm = _sksurv()
    fix = fx("concordance_index_ipcw", f"{lib} sksurv.metrics.concordance_index_ipcw(survival_train, survival_test,"
             " estimate, tau, tied_tol): (cindex, concordant, discordant, tied_risk, tied_time)",
             "mojolearn.concordance_index_ipcw((e_train, t_train), (e_test, t_test), estimate, tau=tau)")
    r = rng("ipcw")
    dtr, etr, dte, ete = metric_data(r, 150, 80)
    s = risk_of(r, dte)
    ipcw_case(fix, skm, "tied_times", dtr, etr, dte, ete, s)
    ipcw_case(fix, skm, "tau_6", dtr, etr, dte, ete, s, tau=6.0)
    ipcw_case(fix, skm, "tied_risks", dtr, etr, dte, ete, risk_of(r, dte, 0.5))
    dtr, etr, dte, ete = metric_data(r, 120, 70, ties=False)
    ipcw_case(fix, skm, "continuous", dtr, etr, dte, ete, risk_of(r, dte))
    # the training data's last subject an event: G stays positive at its end, a test event past it is refused
    dtr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    etr = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
    ipcw_case(fix, skm, "test_event_past_training_refused", dtr, etr, np.array([1.5, 2.5, 6.0]),
              np.array([1.0, 1.0, 1.0]), np.array([3.0, 2.0, 1.0]),
              refuse="time must be smaller than largest observed time point")
    # G reaches 0 at the last training time (a censoring there): a test event at it reads a zero weight
    etr2 = np.array([1.0, 0.0, 1.0, 0.0, 0.0])
    ipcw_case(fix, skm, "zero_censoring_survival_refused", dtr, etr2, np.array([1.5, 2.5, 5.0]),
              np.array([1.0, 1.0, 1.0]), np.array([3.0, 2.0, 1.0]),
              refuse="censoring survival function is zero")
    return fix


def auc_case(fix, skm, name, dtr, etr, dte, ete, est, times, tol=1e-8):
    n, ntr, nt = len(dte), len(dtr), len(times)
    est = np.asarray(est, dtype=float)
    cols = 1 if est.ndim == 1 else est.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        auc, mean = skm.cumulative_dynamic_auc(surv_pair(etr, dtr), surv_pair(ete, dte), est, times, tied_tol=tol)
    c = fix.case(name).op("SURV_OP_AUC").items(n).word("N", n).word("NTR", ntr).word("NT", nt).word("COLS", cols)
    c.float("TOL", tol)
    c.input64(dte, 1).input64(ete, 1).input64(est, cols).input64(dtr, 1).input64(etr, 1).input64(times, 1)
    c.output(auc, 1, 1e-12, 1e-15).output([mean], 1, 1e-12, 1e-15)
    return c.why("each AUC is a ratio of fixed-order float64 sums of 1 / G weights over exact control counts"
                  " (scikit-survival: a cumulative sum and a trapezoid over the ROC steps, the same value in another"
                  " rounding order); the mean a short weighted sum: rtol 1e-12 plus 1e-15")


def gen_auc():
    lib, skm = _sksurv()
    fix = fx("cumulative_dynamic_auc", f"{lib} sksurv.metrics.cumulative_dynamic_auc(survival_train,"
             " survival_test, estimate, times, tied_tol): (auc, mean_auc)",
             "mojolearn.cumulative_dynamic_auc((e_train, t_train), (e_test, t_test), estimate, times)")
    r = rng("auc")
    dtr, etr, dte, ete = metric_data(r, 150, 90)
    times = np.array([1.0, 2.5, 4.0, 6.0, 9.0])
    auc_case(fix, skm, "one_column", dtr, etr, dte, ete, risk_of(r, dte), times)
    auc_case(fix, skm, "tied_risks", dtr, etr, dte, ete, risk_of(r, dte, 0.5), times)
    est = np.column_stack([risk_of(r, dte) for _ in times])
    auc_case(fix, skm, "column_per_time", dtr, etr, dte, ete, est, times)
    auc_case(fix, skm, "one_time", dtr, etr, dte, ete, risk_of(r, dte), np.array([3.0]))
    dtr, etr, dte, ete = metric_data(r, 110, 70, ties=False)
    lo, hi = dte.min(), dte.max()
    auc_case(fix, skm, "continuous", dtr, etr, dte, ete, risk_of(r, dte), np.linspace(lo, lo + 0.6 * (hi - lo), 6))
    # the earliest test subject censored: the first time has no case, its AUC and the mean are NaN (0 / 0)
    dtr, etr, dte, ete = metric_data(r, 80, 50, ties=False)
    first = np.argmin(dte)
    ete[first] = 0.0
    second = np.sort(dte)[1]
    times = np.array([dte[first], 0.5 * (second + dte[first]), np.quantile(dte, 0.5)])
    auc_case(fix, skm, "no_case_at_first_time", dtr, etr, dte, ete, risk_of(r, dte), times)
    return fix


def brier_inputs(r, dte):
    """Predicted survival probabilities at the times: an exponential curve per subject, rounded to a 1/64 grid in
    one case so 0 and 1 occur."""
    rate = np.exp(r.normal(-1.6, 0.5, len(dte)))
    return rate


def brier_case(fix, skm, name, dtr, etr, dte, ete, est, times, integrated):
    n, ntr, nt = len(dte), len(dtr), len(times)
    c = fix.case(name).op("SURV_OP_BRIER").items(n).word("N", n).word("NTR", ntr).word("NT", nt)
    c.word("INTEGRATED", int(integrated))
    c.input64(dte, 1).input64(ete, 1).input64(est, nt).input64(dtr, 1).input64(etr, 1).input64(times, 1)
    if integrated:
        ibs = skm.integrated_brier_score(surv_pair(etr, dtr), surv_pair(ete, dte), est, times)
        c.output([ibs], 1, 1e-12, 1e-15)
    else:
        tt, bs = skm.brier_score(surv_pair(etr, dtr), surv_pair(ete, dte), est, times)
        c.output(tt, 1, 0.0, 0.0).output(bs, 1, 1e-12, 1e-15)
    return c.why("each score is a fixed-order float64 mean of n terms S^2 / G or (1 - S)^2 / G (numpy: a pairwise"
                 " sum), the integral a short trapezoid sum: rtol 1e-12 plus 1e-15; the times are returned as given")


def gen_brier_family(integrated):
    lib, skm = _sksurv()
    name = "integrated_brier_score" if integrated else "brier_score"
    fix = fx(name, f"{lib} sksurv.metrics.{name}(survival_train, survival_test, estimate, times)"
             + ("" if integrated else ": (times, brier_scores)"),
             f"mojolearn.{name}((e_train, t_train), (e_test, t_test), estimate, times)")
    r = rng(name)
    dtr, etr, dte, ete = metric_data(r, 150, 90)
    times = np.array([1.0, 2.5, 4.0, 6.0, 9.0])
    rate = brier_inputs(r, dte)
    est = np.exp(-np.outer(rate, times))
    brier_case(fix, skm, "tied_times", dtr, etr, dte, ete, est, times, integrated)
    brier_case(fix, skm, "grid_probabilities", dtr, etr, dte, ete, np.round(est * 64.0) / 64.0, times, integrated)
    dtr, etr, dte, ete = metric_data(r, 110, 70, ties=False)
    lo, hi = dte.min(), dte.max()
    times = np.linspace(lo, lo + 0.7 * (hi - lo), 7)
    est = np.exp(-np.outer(brier_inputs(r, dte), times))
    brier_case(fix, skm, "continuous", dtr, etr, dte, ete, est, times, integrated)
    # training data inside the test range: the last training subject censored, so G is 0 past it (no refusal) and
    # every term that reads it is 0 (scikit-survival's division by infinity)
    dtr, etr, dte, ete = metric_data(r, 60, 60, close_train=False)
    keep = dtr < np.quantile(dte, 0.8)
    dtr, etr = dtr[keep], etr[keep]
    etr[np.argmax(dtr)] = 0.0
    times = np.unique(np.quantile(dte, [0.1, 0.3, 0.6]))
    est = np.exp(-np.outer(brier_inputs(r, dte), times))
    brier_case(fix, skm, "zero_censoring_survival_past_training", dtr, etr, dte, ete, est, times, integrated)
    return fix


def gen_brier():
    return gen_brier_family(False)


def gen_ibs():
    return gen_brier_family(True)


# ---------------------------------------------------------------------------------------------------- Cox
# (lane oracle-G5c) CoxPHFitter against lifelines' CoxPHFitter (Efron ties: lifelines has no other).

COX_WHY = ("Newton-Raphson on the standardized covariates to lifelines' stop rule (precision 1e-7 on the Newton"
           " decrement, 1e-9 on the relative log-likelihood change): both stop within that of the optimum, so the"
           " coefficients agree to rtol 1e-5 plus 1e-6 and the standard errors to rtol 1e-4; the log-likelihoods"
           " (flat at the optimum) to rtol 1e-9; the null log-likelihood and the concordance are exact sums at a fixed"
           " point (rtol 1e-12); the baseline cumulative hazard (Breslow, a cumulative sum of ratios at the fitted"
           " coefficients) to rtol 1e-5 plus 1e-9")


def cox_data(r, n, p, ties=True):
    x = r.normal(0.0, 1.0, (n, p))
    x[:, 0] = r.integers(0, 2, n)            # one binary covariate
    lin = x @ np.linspace(0.6, -0.4, p)
    t = r.exponential(5.0 * np.exp(-lin))
    c = r.exponential(9.0, n)
    if ties:
        t, c = np.ceil(t), np.ceil(c)
    e = (t <= c).astype(float)
    return x, np.minimum(t, c), e


def cox_case(fix, name, x, d, e, w=None, strata=None, entry=None, cluster=None, robust=False, penalizer=0.0,
             l1=0.0, baseline=True, why=COX_WHY, beta_rtol=1e-5):
    import pandas as pd
    from lifelines import CoxPHFitter as LCox
    n, p = x.shape
    cols = [f"x{j}" for j in range(p)]
    df = pd.DataFrame(x, columns=cols)
    df["T"], df["E"] = d, e
    kw = {}
    if w is not None:
        df["W"] = w
        kw["weights_col"] = "W"
    if strata is not None:
        df["S"] = strata
        kw["strata"] = ["S"]
    if entry is not None:
        df["ENT"] = entry
        kw["entry_col"] = "ENT"
    if cluster is not None:
        df["CL"] = cluster
        kw["cluster_col"] = "CL"
    m = LCox(penalizer=penalizer, l1_ratio=l1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(df, "T", "E", robust=robust, **kw)
    k = 1 if strata is None else len(np.unique(strata))
    c = fix.case(name).op("SURV_OP_COX").items(n).word("N", n).word("P", p).word("K", k)
    c.word("HAS_STRATA", int(strata is not None)).word("HAS_ENTRY", int(entry is not None))
    c.word("HAS_CLUSTER", int(cluster is not None))
    c.word("N_CLUSTERS", 0 if cluster is None else len(np.unique(cluster))).word("ROBUST", int(robust))
    c.word("BASELINE", int(baseline)).float("PENALIZER", penalizer).float("L1_RATIO", l1)
    c.input64(x, p).input64(d, 1).input64(e, 1).input64(np.ones(n) if w is None else w, 1)
    c.input64(np.zeros(n) if strata is None else strata, 1).input64(np.zeros(n) if cluster is None else cluster, 1)
    c.input64(np.zeros(n) if entry is None else entry, 1)
    c.output(m.params_.values, 1, beta_rtol, 0.1 * beta_rtol).output(m.standard_errors_.values, 1, 10 * beta_rtol, 1e-7)
    c.output([m.log_likelihood_], 1, 1e-9, 0.0).output([m._ll_null_], 1, 1e-12, 0.0)
    c.output([m.concordance_index_], 1, 1e-12, 0.0)
    if baseline:
        bch = m.baseline_cumulative_hazard_
        c.output(bch.index.values.astype(float), 1, 0.0, 0.0).output(bch.values, k, beta_rtol, 1e-9)
    return c.why(why)


def gen_cox():
    fix = fx("CoxPHFitter", f"{LIFELINES} lifelines.CoxPHFitter(penalizer, l1_ratio).fit(df, duration_col,"
             " event_col, weights_col, strata, entry_col, cluster_col, robust): params_, standard_errors_,"
             " log_likelihood_, _ll_null_, concordance_index_, baseline_cumulative_hazard_",
             "mojolearn.CoxPHFitter(penalizer=c, l1_ratio=r).fit(X, durations, event_observed, strata=s,"
             " weights=w, cluster=g, robust=b, entry=e)")
    r = rng("cox")
    x, d, e = cox_data(r, 200, 3)
    cox_case(fix, "efron_ties", x, d, e)
    cox_case(fix, "ridge", x, d, e, penalizer=0.1)
    cox_case(fix, "elastic_net", x, d, e, penalizer=0.05, l1=0.5,
             why=COX_WHY + "; the L1 term is lifelines' smoothed absolute value with the sharpness 1.3^iteration, so"
             " the optimum moves with the iteration count: the coefficients to rtol 1e-4 plus 1e-5", beta_rtol=1e-4)
    cox_case(fix, "robust", x, d, e, robust=True)
    cox_case(fix, "integer_weights", x, d, e, w=r.integers(1, 4, 200).astype(float))
    cox_case(fix, "strata", x, d, e, strata=r.integers(0, 2, 200).astype(float))
    cox_case(fix, "cluster", x, d, e, cluster=r.integers(0, 25, 200).astype(float))
    entry = np.floor(r.uniform(0.0, 0.6, 200) * d)
    entry = np.minimum(entry, d - 0.5)
    cox_case(fix, "left_truncation", x, d, e, entry=entry, baseline=False,
             why=COX_WHY + "; with entry times only the fit is compared: lifelines' baseline hazard ignores the entry"
             " times (coxph_fitter.py `_compute_baseline_hazard` sums every subject with T >= t)")
    x, d, e = cox_data(r, 150, 4, ties=False)
    cox_case(fix, "continuous_four", x, d, e)
    return fix


BUILDERS = [gen_km, gen_logrank, gen_multivariate_logrank, gen_concordance, gen_censored, gen_ipcw, gen_auc,
            gen_brier, gen_ibs, gen_cox]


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
