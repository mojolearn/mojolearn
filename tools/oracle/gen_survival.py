#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the survival family (lane oracle-G5, 2026-12-04): `KaplanMeierFitter`, `logrank_test`,
`multivariate_logrank_test` and `concordance_index`, against lifelines 0.30.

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
- SURV_OP_PAIRS: N, FORM (0 lifelines: the scores are survival times, negated into risks as the door does), float
  TOL; slots times, scores, events. Output: the concordance index.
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


BUILDERS = [gen_km, gen_logrank, gen_multivariate_logrank, gen_concordance]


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
