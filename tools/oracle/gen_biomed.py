#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the biomedical additions (lane NEW-BIOMED, 2026-12-06): CoxTimeVaryingFitter and
add_covariate_to_timeline against lifelines, ComBat against neuroCombat, compare_annotations / correct_peaks /
calc_rr / calc_mean_hr against wfdb, the Pan-Tompkins detector against the expert beat annotations of MIT-BIH
Arrhythmia Database excerpts (PhysioNet, read by wfdb), and the Cox elastic-net path against scikit-survival's
CoxnetSurvivalAnalysis.

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_biomed.py [--write] [--jobs N]

(the venv also needs: neuroCombat, wfdb, scikit-survival; the MIT-BIH excerpts are downloaded by wfdb from
physionet.org once per regeneration.) Without --write it reports which files under checks/oracle_fixtures/biomed/
differ; with --write it rewrites them. The references are called here, offline, ONCE per regeneration; nothing here
is imported by a test or by the product. The format is tools/oracle/oracle_fixture.py's; the check is
checks/native_tests/oracle_biomed_suite.mojo. Every input the product reads as float32 (the member tables, the ECG
lines) is rounded to float32 BEFORE the reference sees it, so both read the same numbers.

The family's words (one op per endpoint):
- BIO_OP_COX_TV: N, C, START_COL, STOP_COL, EVENT_COL, ID_COL, WEIGHTS_COL, STRATA_COL (-1: none), ROBUST, TIES
  (0 efron), floats PENALIZER, L1_RATIO; slot the table (in: float32, N x C). Outputs: params_, standard_errors_
  (when SE is 1), log_likelihood_, then (BASELINE 1) the baseline timeline and cumulative hazard.
- BIO_OP_TIMELINE: N, C, M, Q, ID_COL, START_COL, STOP_COL, EVENT_COL, CUMSUM, float DELAY; slots the long table
  (in64, N x C), cv id (M), cv time (M), cv values (M x Q). Outputs: the interval count, the base block (rows x C),
  the covariates block (rows x Q).
- BIO_OP_COMBAT: N, C, BATCH_COL, N_CAT, N_CONT, CAT0.., CONT0.., EB, PARAMETRIC, MEAN_ONLY, HAS_REF, HELD (rows
  of a held-out table, 0: none), float REF; slots the table (in: float32, N x C), then the held-out table. Outputs:
  the harmonized features (N x d), gamma_star (b x d), delta_star (b x d), var_pooled (d), then (HELD) the held-out
  table's harmonized features.
- BIO_OP_COMPARE: M (lines), A, B, WINDOW; slots ref (in64, M x A, -1 padded), test (in64, M x B). Outputs: tp, fp,
  fn, sensitivity, positive predictivity, false positive rate (M each), matching_sample_nums (M x A).
- BIO_OP_CORRECT: M, N, K, RADIUS, SMOOTH, DIR (0 up, 1 down, 2 both, 3 compare); slots sig (in: float32, M x N),
  peaks (in64, M x K). Outputs: the corrected peaks (M x K).
- BIO_OP_RR: M, K, UNITS (0 samples, 1 seconds), floats FS, MIN_RR (-1: none), MAX_RR (-1: none); slot the beats
  (in64, M x K). Outputs: rr (M x K, NaN padded), mean_hr (M).
- BIO_OP_DETECT: M, N, A (reference beats, -1 padded), WINDOW, floats FS; slots sig (in: float32, M x N), ref
  (in64, M x A). Outputs: the sensitivity and positive predictivity of the detections against the reference
  (wanted 1.0 within ATOL), the mean |ref - detected| in samples (wanted 0 within the timing tolerance).
- BIO_OP_PATH: N, P, R (alphas), TIES (1 breslow), floats L1_RATIO, ALPHA_MIN_RATIO; slots X (in64, N x P, already
  standardized), durations, events, alphas (the reference's own alphas_). Outputs: the coefficient path (R x P),
  the grid our solver computes (R), the deviance ratio (R).
"""
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "biomed"
SEED = 20261206
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_biomed.py --write"


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def f32(a):
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def padded(rows, width):
    out = -np.ones((len(rows), width))
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


# ---------------------------------------------------------------- CoxTimeVaryingFitter


def tv_data(r, n_subjects, ties):
    """Subjects followed on (0, T]; an exposure that switches on at a random time for half of them (a covariate
    changing midway), a fixed covariate z; integer times when `ties` (tied events, events at other intervals'
    starts and stops)."""
    import pandas as pd
    from lifelines.utils import add_covariate_to_timeline, to_long_format
    z = r.normal(0.0, 1.0, n_subjects)
    switch = np.where(r.random(n_subjects) < 0.5, r.uniform(1.0, 6.0, n_subjects), np.inf)
    t = r.exponential(8.0 * np.exp(-0.4 * z), n_subjects)
    t = np.where(t > switch, switch + r.exponential(4.0, n_subjects), t)   # exposure shortens the rest
    c = r.exponential(12.0, n_subjects)
    if ties:
        t, c, switch = np.ceil(t), np.ceil(c), np.ceil(switch)
    T = np.minimum(t, c)
    E = (t <= c).astype(float)
    base = pd.DataFrame({"id": np.arange(n_subjects, dtype=float), "T": T, "E": E, "z": f32(z)})
    long = to_long_format(base, duration_col="T")
    cv_rows = []
    for i in range(n_subjects):
        cv_rows.append({"id": float(i), "t": 0.0, "x": 0.0})
        if np.isfinite(switch[i]) and 0.0 < switch[i] < T[i]:
            cv_rows.append({"id": float(i), "t": float(switch[i]), "x": 1.0})
    cv = pd.DataFrame(cv_rows)
    df = add_covariate_to_timeline(long, cv, id_col="id", duration_col="t", event_col="E")
    return df[["start", "stop", "E", "id", "x", "z"]].astype(float)


def tv_case(fix, name, df, penalizer=0.0, l1=0.0, robust=False, strata=None, se=True, baseline=True, why="", rtol=1e-5):
    from lifelines import CoxTimeVaryingFitter
    cols = list(df.columns)
    table = f32(df.values)
    import pandas as pd
    d = pd.DataFrame(table, columns=cols)
    kw = {}
    if strata is not None:
        kw["strata"] = [strata]
    m = CoxTimeVaryingFitter(penalizer=penalizer, l1_ratio=l1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(d, id_col="id", event_col="E", start_col="start", stop_col="stop", robust=robust, **kw)
    n, c_ = table.shape
    c = fix.case(name).op("BIO_OP_COX_TV").items(n).word("N", n).word("C", c_)
    c.word("START_COL", cols.index("start")).word("STOP_COL", cols.index("stop")).word("EVENT_COL", cols.index("E"))
    c.word("ID_COL", cols.index("id")).word("WEIGHTS_COL", -1)
    c.word("STRATA_COL", -1 if strata is None else cols.index(strata)).word("ROBUST", int(robust)).word("TIES", 0)
    c.word("SE", int(se)).word("BASELINE", int(baseline)).float("PENALIZER", penalizer).float("L1_RATIO", l1)
    c.input(table, c_)
    c.output(m.params_.values, 1, rtol, 0.1 * rtol)
    if se:
        c.output(m.standard_errors_.values, 1, 10 * rtol, 1e-7)
    else:
        c.outslot(len(m.params_), 1)
    c.output([m.log_likelihood_], 1, 1e-9, 0.0)
    if baseline:
        b = m.baseline_cumulative_hazard_
        c.output(b.index.values.astype(float), 1, 0.0, 0.0).output(b.values[:, 0], 1, rtol, 1e-9)
    return c.why("lifelines CoxTimeVaryingFitter, Newton to precision 1e-5 (its default) on float64 of the same"
                 " float32 table; the coefficients agree to the convergence tolerance, the log-likelihood to 1e-9 "
                 "relative; the baseline cumulative hazard at the event times (no strata), " + why)


def gen_cox_tv():
    import lifelines
    fix = fx("CoxTimeVaryingFitter", f"lifelines {lifelines.__version__} CoxTimeVaryingFitter(penalizer, l1_ratio)"
             ".fit(df, id_col, event_col, start_col, stop_col, robust, strata): params_, standard_errors_,"
             " log_likelihood_, baseline_cumulative_hazard_",
             "mojolearn.CoxTimeVaryingFitter(penalizer=c, l1_ratio=r).fit(table, event_col=, start_col=, stop_col=,"
             " id_col=, robust=, strata=)")
    r = rng("cox_tv")
    df = tv_data(r, 120, ties=True)
    tv_case(fix, "tied_integer_times", df,
            why="integer times: tied events, events exactly at other intervals' starts and stops")
    df2 = tv_data(r, 150, ties=False)
    tv_case(fix, "exposure_switch_continuous", df2, why="continuous times, exposure switching on midway")
    tv_case(fix, "robust_params", df, robust=True, se=False,
            why="robust=True: the coefficients only (lifelines' sandwich is not clustered by id; the C form's is)")
    df3 = df.copy()
    df3["s"] = (df3["id"] % 2).astype(float)
    tv_case(fix, "strata", df3, strata="s", baseline=False,
            why="two strata: the fit only (lifelines pools the strata in its baseline)")
    tv_case(fix, "penalized_scale", df, penalizer=0.05, l1=0.0, se=False, baseline=False, rtol=1e-4,
            why="a ridge penalty: the C form uses CoxPHFitter's scale n * penalizer * beta^2 / 2 on the"
                " standardized coefficients; a difference here is lifelines' time-varying fitter using another"
                " scale (lane NEW-BIOMED doubt 1)")
    return fix


# ---------------------------------------------------------------- add_covariate_to_timeline


def gen_timeline():
    import lifelines
    import pandas as pd
    from lifelines.utils import add_covariate_to_timeline, to_long_format
    fix = fx("add_covariate_to_timeline", f"lifelines {lifelines.__version__} utils.to_long_format +"
             " add_covariate_to_timeline(long_form, cv, id_col, duration_col, event_col, cumulative_sum, delay)",
             "mojolearn.survival.add_covariate_to_timeline(long_form, cv_id, cv_time, cv_values, id_col=,"
             " event_col=, start_col=, stop_col=, cumulative_sum=, delay=)")
    r = rng("timeline")
    for name, cumsum, delay in (("plain", False, 0.0), ("cumulative_sum", True, 0.0), ("delay", False, 1.0)):
        k = 12
        T = np.ceil(r.uniform(5.0, 20.0, k))
        base = pd.DataFrame({"id": np.arange(k, dtype=float), "T": T, "E": (r.random(k) < 0.6).astype(float),
                             "age": np.round(r.uniform(30, 70, k))})
        long = to_long_format(base, duration_col="T")
        rows = []
        for i in range(k):
            times = np.unique(np.concatenate([[0.0], np.floor(r.uniform(1.0, T[i] - 1.0 - delay, 3))]))
            for j, tt in enumerate(times):
                # values distinct across subjects (lifelines' redundancy rule compares across subject boundaries)
                rows.append({"id": float(i), "t": float(tt), "dose": float(100 * i + j + 1)})
        cv = pd.DataFrame(rows)
        out = add_covariate_to_timeline(long, cv.copy(), id_col="id", duration_col="t", event_col="E",
                                        cumulative_sum=cumsum, delay=delay)
        cv_col = "cumsum_dose" if cumsum else "dose"
        base_cols = list(long.columns)
        got_base = out[base_cols].values.astype(float)
        got_cov = out[[cv_col]].values.astype(float)
        c = fix.case(name).op("BIO_OP_TIMELINE").items(len(long)).word("N", len(long)).word("C", len(base_cols))
        c.word("M", len(cv)).word("Q", 1).word("ID_COL", base_cols.index("id"))
        c.word("START_COL", base_cols.index("start")).word("STOP_COL", base_cols.index("stop"))
        c.word("EVENT_COL", base_cols.index("E")).word("CUMSUM", int(cumsum)).float("DELAY", delay)
        c.input64(long.values.astype(float), len(base_cols)).input64(cv["id"].values, 1)
        c.input64(cv["t"].values, 1).input64(cv[["dose"]].values, 1)
        c.output([float(len(out))], 1, 0.0, 0.0).output(got_base, len(base_cols), 0.0, 0.0).output(got_cov, 1, 0.0, 0.0)
        c.why("exact: the same rows (changes strictly inside each subject's follow-up, values distinct across"
              " subjects so lifelines' cross-subject redundancy rule never fires)")
    return fix


# ---------------------------------------------------------------- ComBat


def combat_data(r, n_per, sites, d, cov=True):
    rows = []
    for s, shift in zip(sites, np.linspace(-1.0, 1.5, len(sites))):
        for _ in range(n_per):
            age = r.uniform(20, 80)
            sex = float(r.integers(0, 2))
            feats = 0.02 * age + 0.3 * sex + shift + r.normal(0.0, 0.5 + 0.2 * s, d)
            rows.append([float(s), age, sex] + list(feats))
    return f32(np.array(rows))


def combat_case(fix, name, table, cat, cont, eb=True, parametric=True, mean_only=False, ref=None, held=None, why=""):
    import pandas as pd
    from neuroCombat import neuroCombat, neuroCombatFromTraining
    n, cols = table.shape
    feat_cols = [j for j in range(cols) if j != 0 and j not in cat and j not in cont]
    covars = pd.DataFrame({"batch": table[:, 0]})
    for j in cat:
        covars[f"c{j}"] = table[:, j]
    for j in cont:
        covars[f"c{j}"] = table[:, j]
    dat = table[:, feat_cols].T
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = neuroCombat(dat=dat, covars=covars, batch_col="batch", categorical_cols=[f"c{j}" for j in cat] or None,
                          continuous_cols=[f"c{j}" for j in cont] or None, eb=eb, parametric=parametric,
                          mean_only=mean_only, ref_batch=ref)
    est = res["estimates"]
    c = fix.case(name).op("BIO_OP_COMBAT").items(n).word("N", n).word("C", cols).word("BATCH_COL", 0)
    c.word("N_CAT", len(cat)).word("N_CONT", len(cont))
    for k, j in enumerate(cat):
        c.word(f"CAT{k}", j)
    for k, j in enumerate(cont):
        c.word(f"CONT{k}", j)
    c.word("EB", int(eb)).word("PARAMETRIC", int(parametric)).word("MEAN_ONLY", int(mean_only))
    c.word("HAS_REF", int(ref is not None)).float("REF", 0.0 if ref is None else float(ref))
    c.word("HELD", 0 if held is None else held.shape[0])
    c.input(table, cols)
    if held is not None:
        c.input(held, cols)
    c.output(res["data"].T, len(feat_cols), 2e-6, 2e-6)
    c.output(np.asarray(est["gamma.star"]), len(feat_cols), 1e-7, 1e-9)
    c.output(np.asarray(est["delta.star"]), len(feat_cols), 1e-7, 1e-9)
    c.output(np.asarray(est["var.pooled"]).ravel(), 1, 1e-9, 0.0)
    if held is not None:
        out = neuroCombatFromTraining(dat=held[:, feat_cols].T, batch=held[:, 0], estimates=est)
        c.output(np.asarray(out["data"]).T, len(feat_cols), 2e-6, 2e-6)
    return c.why("neuroCombat in float64 on the same float32 table; the harmonized data is written as float32 (one"
                 " rounding: 2e-6 relative), the estimates in float64 (the solve's fold order: 1e-7); " + why)


def gen_combat():
    import neuroCombat
    fix = fx("ComBat", f"neuroCombat {getattr(neuroCombat, '__version__', 'unknown')} neuroCombat(dat, covars,"
             " batch_col, categorical_cols, continuous_cols, eb, parametric, mean_only, ref_batch) and"
             " neuroCombatFromTraining: data, estimates gamma.star, delta.star, var.pooled",
             "mojolearn.ComBat(batch_col=0, categorical_cols=, continuous_cols=, eb=, parametric=, mean_only=,"
             " ref_batch=).fit_transform(table); .transform(held_out)")
    r = rng("combat")
    t = combat_data(r, 20, [1, 2, 3], 6)
    combat_case(fix, "parametric_covariates", t, [2], [1], why="age continuous, sex categorical")
    combat_case(fix, "nonparametric", t, [2], [1], parametric=False,
                why="the non-parametric prior (here in logarithms; neuroCombat's direct form does not underflow at"
                    " 20 subjects per site)")
    combat_case(fix, "least_squares", t, [], [], eb=False, why="eb=False, no covariates")
    combat_case(fix, "mean_only", t, [], [1], mean_only=True, why="mean_only with a continuous covariate")
    combat_case(fix, "reference_batch", t, [2], [1], ref=2.0, why="ref_batch=2: its rows unchanged")
    combat_case(fix, "least_squares_reference", t, [2], [1], eb=False, ref=3.0,
                why="eb=False with ref_batch: find_non_eb_adjustments also sets the reference's gamma* = 0, delta* = 1")
    combat_case(fix, "nonparametric_mean_only", t, [], [1], parametric=False, mean_only=True,
                why="non-parametric with mean_only: delta_hat = 1 before int_eprior, so delta* = 1")
    train = combat_data(r, 25, [1, 2], 5)
    held = combat_data(r, 6, [1, 2], 5)
    combat_case(fix, "held_out", train, [], [], held=held,
                why="the fitted parameters applied to held-out subjects of the training sites (no covariates, where"
                    " neuroCombatFromTraining and the C form's transform agree)")
    return fix


# ---------------------------------------------------------------- wfdb processing


class LicensedFixture(Fixture):
    """A fixture whose stored file carries a licence notice as '#' comment lines right after the GENERATED line
    (the oracle grammar skips '#' lines): for fixtures that store third-party data."""

    def __init__(self, family, endpoint, reference, call, regenerate, notice):
        super().__init__(family, endpoint, reference, call, regenerate)
        self.notice = list(notice)

    def text(self):
        first, rest = super().text().split("\n", 1)
        return "\n".join([first] + ["# " + line for line in self.notice]) + "\n" + rest


# The MIT-BIH Arrhythmia Database's terms, as its PhysioNet page states them (physionet.org/content/mitdb/1.0.0/,
# read 2026-12-06): open access under the Open Data Commons Attribution License v1.0; attribution and citation.
MITDB_NOTICE = (
    "THIRD-PARTY DATA: the signal excerpts and beat annotations of the cases below are from the MIT-BIH Arrhythmia",
    "Database (George Moody and Roger Mark, version 1.0.0, PhysioNet, 2005, https://doi.org/10.13026/C2F305),",
    "open access under the Open Data Commons Attribution License v1.0",
    "(https://physionet.org/content/mitdb/view-license/1.0.0/). Attribution: Moody GB, Mark RG. The impact of the",
    "MIT-BIH Arrhythmia Database. IEEE Eng in Med and Biol 20(3):45-50 (May-June 2001),",
    "https://doi.org/10.1109/51.932724. Excerpts: records 100, 105, 119 and 208, lead 0, the first 30 seconds",
    "(rounded to float32), and their beat annotations (beats within 0.5 s of either end left out).",
)


def gen_compare():
    import wfdb
    from wfdb.processing import compare_annotations
    fix = fx("compare_annotations", f"wfdb {wfdb.__version__} processing.compare_annotations(ref_sample,"
             " test_sample, window_width): tp, fp, fn, sensitivity (= tp / n_ref), positive_predictivity,"
             " fp / n_test (the false positive rate, from wfdb's counts), matching_sample_nums",
             "mojolearn.ecg.compare_annotations(ref_sample, test_sample, window_width)")
    r = rng("compare")
    refs, tests = [], []
    for _ in range(4):
        ref = np.cumsum(r.integers(200, 400, 30))
        keep = ref[r.random(len(ref)) > 0.1]                       # missed beats
        jitter = keep + r.integers(-12, 13, len(keep))
        extra = r.integers(ref[0], ref[-1], 3)                     # false detections
        test = np.unique(np.concatenate([jitter, extra]))
        refs.append(ref)
        tests.append(test)
    # a contested case: two reference beats close to one test beat
    refs.append(np.array([100, 130, 400, 700]))
    tests.append(np.array([118, 405, 690, 1000]))
    # an exact-window pair (|diff| == window: no match) and a test beat two contested reference beats could take
    refs.append(np.array([100, 300, 520]))
    tests.append(np.array([120, 319, 700]))
    refs.append(np.array([100, 108, 116, 124]))
    tests.append(np.array([100, 125]))
    window = 20

    def case(name, refs, tests, window):
        a, b = max(map(len, refs)), max(map(len, tests))
        c = fix.case(name).op("BIO_OP_COMPARE").items(len(refs)).word("M", len(refs)).word("A", a).word("B", b)
        c.word("WINDOW", window).input64(padded(refs, a), a).input64(padded(tests, b), b)
        outs = [[], [], [], [], [], []]
        matching = []
        for ref, test in zip(refs, tests):
            cmp = compare_annotations(ref, test, window)
            outs[0].append(cmp.tp)
            outs[1].append(cmp.fp)
            outs[2].append(cmp.fn)
            outs[3].append(cmp.sensitivity)
            outs[4].append(cmp.positive_predictivity)
            outs[5].append(cmp.fp / cmp.n_test if cmp.n_test else float("nan"))
            matching.append(cmp.matching_sample_nums)
        for o in outs:
            c.output(o, 1, 1e-15, 0.0)
        c.output(padded(matching, a), a, 0.0, 0.0)
        c.why("exact: integer matching and ratios of counts")

    case("batched", refs, tests, window)
    case("wide_window", refs[-1:], tests[-1:], 30)
    return fix


def gen_correct():
    import wfdb
    from wfdb.processing import correct_peaks
    fix = fx("correct_peaks", f"wfdb {wfdb.__version__} processing.correct_peaks(sig, peak_inds, search_radius,"
             " smooth_window_size, peak_dir)", "mojolearn.ecg.correct_peaks(sig, peak_inds, search_radius,"
             " smooth_window_size, peak_dir)")
    r = rng("correct")
    n = 3000
    t = np.arange(n)
    for code, name in ((0, "up"), (1, "down"), (2, "both"), (3, "compare")):
        sigs, peaks, outs = [], [], []
        for line in range(2):
            true = np.arange(150 + 37 * line, n - 150, 280)
            sign = -1.0 if (line == 1 and name in ("down", "compare")) else 1.0
            sig = 0.2 * np.sin(2 * np.pi * t / 900.0) + r.normal(0.0, 0.01, n)
            for p0 in true:
                sig += sign * np.exp(-0.5 * ((t - p0) / 4.0) ** 2)
            sig = f32(sig)
            guess = true + r.integers(-15, 16, len(true))
            sigs.append(sig)
            peaks.append(guess)
            outs.append(correct_peaks(sig, guess, search_radius=25, smooth_window_size=60, peak_dir=name))
        k = max(map(len, peaks))
        c = fix.case(name).op("BIO_OP_CORRECT").items(2).word("M", 2).word("N", n).word("K", k)
        c.word("RADIUS", 25).word("SMOOTH", 60).word("DIR", code)
        c.input(np.array(sigs), n).input64(padded(peaks, k), k).output(padded(outs, k), k, 0.0, 0.0)
        c.why("exact sample indices: the smoothed signal's extrema are well separated (float32 words on both sides)")
    # the window's ends: a peak closer than search_radius to the start (wfdb's early-peak rule) and one whose
    # window reaches the last sample
    true = np.r_[10, np.arange(300, n - 300, 280), n - 6]
    sig = 0.2 * np.sin(2 * np.pi * t / 900.0) + r.normal(0.0, 0.01, n)
    for p0 in true:
        sig += np.exp(-0.5 * ((t - p0) / 4.0) ** 2)
    sig = f32(sig)
    guess = true + r.integers(-15, 16, len(true))
    guess[0] = 3
    guess[-1] = n - 20
    k = len(guess)
    c = fix.case("window_ends").op("BIO_OP_CORRECT").items(1).word("M", 1).word("N", n).word("K", k)
    c.word("RADIUS", 25).word("SMOOTH", 60).word("DIR", 0)
    c.input(sig[None, :], n).input64(guess[None, :].astype(float), k)
    c.output(np.asarray(correct_peaks(sig, guess, search_radius=25, smooth_window_size=60, peak_dir="up"))[None, :],
             k, 0.0, 0.0)
    c.why("exact sample indices at both ends of the signal (wfdb 6.x shift_peaks' window [i - r, i + r])")
    return fix


def gen_rr():
    import wfdb
    from wfdb.processing import calc_mean_hr, calc_rr
    fix = fx("calc_rr", f"wfdb {wfdb.__version__} processing.calc_rr(qrs_locs, fs, min_rr, max_rr, rr_units) and"
             " calc_mean_hr(rr, fs, rr_units)", "mojolearn.ecg.calc_rr(...); mojolearn.ecg.calc_mean_hr(...)")
    r = rng("rr")
    fs = 360.0
    beats = [np.cumsum(r.integers(200, 420, 40)) for _ in range(3)]
    k = max(map(len, beats))
    # bounds equal to intervals that occur (wfdb keeps rr > min_rr and rr < max_rr: the equal ones are dropped)
    d0 = np.sort(np.diff(beats[0]))
    for name, units, lo, hi in (("samples", "samples", None, None), ("seconds_bounded", "seconds", 0.6, 1.1),
                                ("bounds_on_intervals", "samples", float(d0[5]), float(d0[-5])),
                                ("min_zero", "samples", 0.0, None)):
        rrs, hrs = [], []
        for b in beats:
            rr = calc_rr(b, fs=fs, min_rr=lo, max_rr=hi, rr_units=units)
            rrs.append(rr)
            hrs.append(calc_mean_hr(rr, fs=fs, rr_units=units))
        c = fix.case(name).op("BIO_OP_RR").items(3).word("M", 3).word("K", k).word("UNITS", int(units == "seconds"))
        c.float("FS", fs).float("MIN_RR", -1.0 if lo is None else lo).float("MAX_RR", -1.0 if hi is None else hi)
        c.input64(padded(beats, k), k)
        rr_tab = np.full((3, k), np.nan)
        for i, rr in enumerate(rrs):
            rr_tab[i, :len(rr)] = rr
        c.output(rr_tab, k, 1e-15, 0.0).output(hrs, 1, 1e-12, 0.0)
        c.why("one division per interval; the mean heart rate a sum of at most 40 terms")
    return fix


def gen_detect():
    import wfdb
    from wfdb import processing
    fix = LicensedFixture(
        FAMILY, "mojolearn.pan_tompkins_detect",
        f"wfdb {wfdb.__version__} rdrecord / rdann of the MIT-BIH Arrhythmia Database (PhysioNet mitdb 1.0.0), the"
        " expert beat annotations as the reference; wfdb's XQRS on the same excerpt for the record (its statistics"
        " in `why`)",
        "mojolearn.ecg.pan_tompkins_detect(sig, fs); compare_annotations(ref, detected, 0.15 * fs)", REGEN,
        MITDB_NOTICE)
    beat_symbols = set("NLRBAaJSVrFejnE/fQ?")
    for record in ("100", "105", "119", "208"):
        # a small excerpt (30 s: the 2 s learning phase and some 35 beats) keeps the stored fixture small
        sampto = 360 * 30
        rec = wfdb.rdrecord(record, pn_dir="mitdb", sampto=sampto)
        ann = wfdb.rdann(record, "atr", pn_dir="mitdb", sampto=sampto)
        fs = float(rec.fs)
        sig = f32(rec.p_signal[:, 0])
        ref = np.array([s for s, sym in zip(ann.sample, ann.symbol) if sym in beat_symbols])
        ref = ref[(ref > int(0.5 * fs)) & (ref < sampto - int(0.5 * fs))]
        xq = processing.XQRS(sig=sig, fs=fs)
        xq.detect(verbose=False)
        window = int(0.15 * fs)
        xcmp = processing.compare_annotations(ref, xq.qrs_inds, window)
        c = fix.case("mitdb_" + record).op("BIO_OP_DETECT").items(1).word("M", 1).word("N", len(sig))
        c.word("A", len(ref)).word("WINDOW", window).float("FS", fs)
        c.input(sig[None, :], len(sig)).input64(ref[None, :].astype(float), len(ref))
        c.output([1.0], 1, 0.0, 0.03).output([1.0], 1, 0.0, 0.03).output([0.0], 1, 0.0, 0.04 * fs)
        c.why(f"record {record}, lead 0, the first 30 s (beats within 0.5 s of either end left out): sensitivity"
              f" and positive predictivity within 0.03 of 1 and the mean timing error within 40 ms; wfdb's XQRS on"
              f" this excerpt: sensitivity {xcmp.specificity:.4f}, positive predictivity"
              f" {xcmp.positive_predictivity:.4f}")
    return fix


# ---------------------------------------------------------------- the Cox elastic-net path


def gen_path():
    import sksurv
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv
    fix = fx("cox_elastic_net_path", f"scikit-survival {sksurv.__version__} CoxnetSurvivalAnalysis(n_alphas,"
             " l1_ratio, alpha_min_ratio, normalize=False, tol=1e-10).fit(X_standardized, y): alphas_, coef_,"
             " deviance_ratio_ (Breslow ties)", "mojolearn.survival.cox_elastic_net_path(X, durations,"
             " event_observed, alphas=, l1_ratio=, ties='breslow')")
    r = rng("path")
    n, p = 150, 12
    X = r.normal(0.0, 1.0, (n, p))
    lin = 0.8 * X[:, 0] - 0.6 * X[:, 1] + 0.4 * X[:, 2]
    t = r.exponential(5.0 * np.exp(-lin))
    c = r.exponential(9.0, n)
    E = (t <= c)
    T = np.minimum(t, c)
    Xs = (X - X.mean(0)) / X.std(0, ddof=1)
    m = CoxnetSurvivalAnalysis(n_alphas=15, l1_ratio=0.5, alpha_min_ratio=0.01, normalize=False, tol=1e-10,
                               max_iter=1000000)
    m.fit(Xs, Surv.from_arrays(E, T))
    alphas = m.alphas_
    cs = fix.case("continuous_times").op("BIO_OP_PATH").items(n).word("N", n).word("P", p).word("R", len(alphas))
    cs.word("TIES", 1).float("L1_RATIO", 0.5).float("ALPHA_MIN_RATIO", 0.01)
    cs.input64(Xs, p).input64(T, 1).input64(E.astype(float), 1).input64(alphas, 1)
    cs.output(m.coef_.T, p, 1e-3, 3e-3).output(alphas, 1, 1e-9, 0.0).output(m.deviance_ratio_, 1, 1e-3, 1e-4)
    cs.why("coordinate descent's exact L1 against the Newton solver's smoothed absolute value (lifelines'"
           " softabs): a coefficient the exact problem sets to 0 is near 0 here, so the path to 3e-3 absolute and"
           " 1e-3 relative; the grid (the gradient at 0, Breslow, no ties) to 1e-9; the deviance ratio (no ties:"
           " the saturated partial likelihood is 0) to 1e-3")
    return fix


BUILDERS = [gen_cox_tv, gen_timeline, gen_combat, gen_compare, gen_correct, gen_rr, gen_detect, gen_path]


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
