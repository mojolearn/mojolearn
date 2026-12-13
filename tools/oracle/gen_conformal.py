#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the conformal family (`mojolearn.conformal.*`; lane oracle-G1, 2026-12-04).

    ~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_conformal.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/conformal/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Nothing here is imported by a test or by the product.

Reference (lane oracle-G1b, 2026-12-04: MAPIE 1.6.0 is now in the oracle environment). Where MAPIE's public API takes
what the endpoint takes, the expectation IS MAPIE's answer: SplitConformalRegressor (absolute score) with a prefit
estimator that returns the given predictions, SplitConformalClassifier (LAC) with a prefit classifier that returns
the given probabilities, CrossConformalRegressor (plus / minmax / base) fitted with LinearRegression on predefined
folds (the generator refits the same fold models to hand the endpoint their out-of-fold and test predictions, the
same sklearn calls, the same bits), ConformalizedQuantileRegressor with three prefit estimators (symmetric and
asymmetric correction), and mapie.metrics. MAPIE 1.6 takes the ceil((m + 1) c)-th smallest score
(np.quantile(k / m, method="lower")), the order statistic Mojolearn returns. Every other case is the float64 numpy
transcription of the documented formula (each case's `why` says which): the residual-normalized split (MAPIE fits
its own residual model), APS / RAPS sets, the fold aggregate, ACI (Gibbs and Candes 2021, eqs. 2-3) and the edges
MAPIE refuses.

DELIBERATE DOCUMENTED DIFFERENCES from MAPIE 1.6 (recorded on the cases that show them):
- k > m: MAPIE raises (split, CQR, cross: "the number of calibration samples is too low"); Mojolearn clips to the
  largest score (allow_infinite_bounds=False, its documented default) or returns infinite bounds (True).
- APS: MAPIE always randomizes the calibration score (cumulative probability minus u times the true class's
  probability, u uniform); Mojolearn's score is the deterministic cumulative probability (include_last_label decides
  only the prediction set). RAPS: MAPIE picks k_reg on a held-out part of the conformalize rows; Mojolearn takes it
  given or from all of them.

The fixture's words (the check checks/native_tests/oracle_conformal.mojo builds conformal/request.mojo's ConfReq from
them and runs conformal/run.mojo `run_request_host`, the host column the door hands the request to): `op` the CR_*
operation; every case gives seven in64 slots in the order in0, in1, in2, in3, in4, in5, levels (an unused slot holds
one 0 word and its bit in USE is clear: its address is 0); words M, N, NL, K, KIND, LAST, KREG, FLAG, CLIP, SEED,
USE; floats W0, W1. The output slots are out0, out1, ... in order (uint8 sets and int32 folds compared as float64).
"""
import math
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import warnings

import numpy as np
import mapie
import mapie.metrics.classification as MAPIE_C
import mapie.metrics.regression as MAPIE_R
from mapie.classification import SplitConformalClassifier
from mapie.regression import ConformalizedQuantileRegressor, CrossConformalRegressor, SplitConformalRegressor
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import PredefinedSplit

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, main_args, write_family  # noqa: E402

FAMILY = "conformal"
SEED = 20261204
REGEN = "~/mojolearn-evidence/oracle-venv/bin/python -I tools/oracle/gen_conformal.py --write"
NUMPY = f"numpy {np.__version__} float64 transcription"
MAPIE = f"MAPIE {mapie.__version__}"
warnings.filterwarnings("ignore")


class _Column(RegressorMixin, BaseEstimator):
    """A prefit regressor whose prediction is column j of X: hands MAPIE the endpoint's given predictions."""

    def __init__(self, j=0):
        self.j = j

    def fit(self, X=None, y=None):
        self.fitted_ = True
        return self

    def predict(self, X):
        return np.asarray(X, dtype=np.float64)[:, self.j].copy()


class _Proba(ClassifierMixin, BaseEstimator):
    """A prefit classifier whose probabilities are X itself."""

    def __init__(self, k=2):
        self.k = k

    def fit(self, X=None, y=None):
        self.classes_ = np.arange(self.k)
        self.fitted_ = True
        return self

    def predict_proba(self, X):
        return np.asarray(X, dtype=np.float64).copy()

    def predict(self, X):
        return np.argmax(np.asarray(X), axis=1)
EXACT = "an order statistic and one IEEE add, subtract or product per value: the same float64 words, exact"
MEAN = "a mean of n counts or widths: the fixed chunked sum may differ from numpy's pairwise sum in the last ulps"
LAC, APS, RAPS = 0, 1, 2
LAST_FALSE, LAST_TRUE = 0, 1
PLUS, MINMAX, BASE = 0, 1, 2


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn.conformal." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def rank(m, c):
    """k = ceil(fl((m + 1) * c)) (the one float64 product)."""
    return math.ceil(float(m + 1) * float(c))


def order_stat(sorted_, k, clip):
    m = len(sorted_)
    if k <= 0:
        return -math.inf
    if k > m:
        return float(sorted_[-1]) if clip and m > 0 else math.inf
    return float(sorted_[k - 1])


def order_stat_low(sorted_, k, clip):
    m = len(sorted_)
    if k <= 0:
        return float(sorted_[0]) if clip and m > 0 else -math.inf
    if k > m:
        return math.inf
    return float(sorted_[k - 1])


def request(c, op, ins, words, floats=None):
    """ins: up to 7 arrays for in0 .. in5, levels (None = unused)."""
    c.op(op)
    use = 0
    for i in range(7):
        a = ins[i] if i < len(ins) else None
        if a is None:
            c.input64([0.0], 1)
        else:
            use |= 1 << i
            c.input64(np.asarray(a, dtype=np.float64).ravel(), 1)
    for k, v in words.items():
        c.word(k, v)
    c.word("USE", use)
    for k, v in (floats or {}).items():
        c.float(k, v)
    return c


# ---------------------------------------------------------------- split regression


def split_ref(y, yc, yhat, levels, clip, sigma=None, sigma_c=None):
    norm = sigma is not None
    scores = np.abs(yc - y)
    if norm:
        scores = scores / sigma_c
    srt = np.sort(scores)
    m, n, nl = len(y), len(yhat), len(levels)
    out = np.zeros((n, 2, nl))
    for li, c in enumerate(levels):
        q = order_stat(srt, rank(m, c), clip)
        s = sigma if norm else np.ones(n)
        w = q * s if norm else np.full(n, q)
        out[:, 0, li] = yhat - w
        out[:, 1, li] = yhat + w
    return out, scores, srt


def build_split_interval():
    f = fx("split_conformal_interval", f"{MAPIE} SplitConformalRegressor (absolute score) and {NUMPY} of the residual-normalized "
           "score (Lei et al. 2018)",
           "conformal.split_conformal_interval(y_pred, y_conformalize, y_pred_conformalize, confidence_level=...)")
    r = rng("split")
    for name, m, n, levels, clip, norm in [
            ("random_m50_three_levels", 50, 8, [0.8, 0.9, 0.95], 1, False),
            ("normalized_m40", 40, 6, [0.9], 1, True),
            ("level_past_m_clip", 5, 3, [0.5, 0.95], 1, False),
            ("level_past_m_infinite", 5, 3, [0.5, 0.95], 0, False),
            ("one_row", 1, 2, [0.4, 0.9], 1, False),
            ("integer_rank_m19", 19, 4, [0.9, 0.5], 1, False)]:
        y = r.normal(size=m) * 3.0
        yc = y + r.normal(size=m)
        yhat = r.normal(size=n) * 3.0
        sig = np.abs(r.normal(size=n)) + 0.5 if norm else None
        sig_c = np.abs(r.normal(size=m)) + 0.5 if norm else None
        out, scores, srt = split_ref(y, yc, yhat, levels, bool(clip), sig, sig_c)
        from_mapie = not norm and rank(m, max(levels)) <= m
        if from_mapie:
            scr = SplitConformalRegressor(_Column(0).fit(), confidence_level=levels, prefit=True)
            _, got = scr.conformalize(yc[:, None], y).predict_interval(yhat[:, None])
            assert np.array_equal(got, out), name  # the transcription agrees bit for bit
            out = got
        c = f.case(name).items(n)
        request(c, "CR_SPLIT", [y, yc, sig_c, yhat, sig, None, levels],
                {"M": m, "N": n, "NL": len(levels), "FLAG": int(norm), "CLIP": clip})
        c.output(out, 2 * len(levels), 0.0, 0.0)
        c.output(scores, 1, 0.0, 0.0)
        c.output(srt, 1, 0.0, 0.0)
        why = EXACT + ("; MAPIE SplitConformalRegressor(prefit, absolute).predict_interval" if from_mapie else
                       "; transcription (MAPIE's residual_normalized fits its own residual model)" if norm else
                       "; transcription (MAPIE raises at this level)")
        if name.startswith("level_past_m"):
            why += ("; k = 6 > m = 5 at 0.95: MAPIE raises unless allow_infinite_bounds, Mojolearn clips to the largest"
                    " score (CLIP 1, its documented default) or gives infinite bounds (CLIP 0)")
        c.why(why)
    return f


# ---------------------------------------------------------------- split classification


def rank_order(row):
    """Classes by probability descending, ties by index ascending."""
    return sorted(range(len(row)), key=lambda k: (-row[k], k))


def penalty(r, k_reg, lam):
    return 0.0 if lam == 0.0 or r <= k_reg else lam * float(r - k_reg)


def class_score(row, cls, kind, k_reg, lam):
    if kind == LAC:
        return 1.0 - row[cls]
    order = rank_order(row)
    r = order.index(cls) + 1
    cum = 0.0
    for j in range(r):
        cum += row[order[j]]
    return cum + penalty(r, k_reg, lam)


def class_set(row, kind, last, q, k_reg, lam):
    k = len(row)
    s = np.zeros(k)
    if kind == LAC:
        for j in range(k):
            s[j] = 1.0 if (1.0 - row[j]) <= q else 0.0
        return s
    order = rank_order(row)
    cum = 0.0
    for j in range(k):
        cum += row[order[j]]
        v = cum + penalty(j + 1, k_reg, lam)
        if last == LAST_FALSE:
            if q < v:
                break
            s[order[j]] = 1.0
        else:
            s[order[j]] = 1.0
            if q <= v:
                break
    return s


def build_split_set():
    f = fx("split_conformal_set", f"{MAPIE} SplitConformalClassifier (LAC) and {NUMPY} of APS (Romano et al. 2020) and "
           "RAPS (Angelopoulos et al. 2021) sets",
           "conformal.split_conformal_set(y_pred_proba, y_conformalize, y_pred_proba_conformalize, ...)")
    r = rng("set")
    for name, kind, last, k_reg, lam, m, n, k, levels in [
            ("lac_k4", LAC, LAST_TRUE, -1, 0.0, 40, 6, 4, [0.8, 0.9]),
            ("aps_last_true", APS, LAST_TRUE, -1, 0.0, 60, 6, 5, [0.7, 0.9]),
            ("aps_last_false", APS, LAST_FALSE, -1, 0.0, 60, 6, 5, [0.7, 0.9]),
            ("raps_given_kreg", RAPS, LAST_TRUE, 1, 0.1, 50, 6, 5, [0.8]),
            ("lac_two_classes_one_row", LAC, LAST_TRUE, -1, 0.0, 1, 3, 2, [0.4]),
            ("aps_level_past_m", APS, LAST_TRUE, -1, 0.0, 4, 3, 3, [0.95])]:
        pc = r.dirichlet(np.ones(k), size=m)
        yc = np.array([r.choice(k, p=p) for p in pc], dtype=np.float64)
        pt = r.dirichlet(np.ones(k), size=n)
        lam_used = lam if kind == RAPS else 0.0
        kr = k_reg if kind == RAPS else 0
        scores = np.sort([class_score(pc[i], int(yc[i]), kind, kr, lam_used) for i in range(m)])
        qs = [order_stat(scores, rank(m, c), False) for c in levels]
        sets = np.zeros((n, k, len(levels)))
        for li, q in enumerate(qs):
            for i in range(n):
                sets[i, :, li] = class_set(pt[i], kind, last, q, kr, lam_used)
        from_mapie = kind == LAC and rank(m, max(levels)) <= m
        if from_mapie:
            scc = SplitConformalClassifier(_Proba(k).fit(), confidence_level=levels, conformity_score="lac", prefit=True)
            try:
                _, got = scc.conformalize(pc, yc.astype(np.int64)).predict_set(pt)
            except ValueError:  # MAPIE refuses fewer than 1 / (1 - c) calibration rows
                from_mapie = False
            else:
                got = got.astype(np.float64)
                assert np.array_equal(got, sets), name
                sets = got
        c = f.case(name).items(n)
        request(c, "CR_CLASS", [pc, yc, None, pt, None, None, levels],
                {"M": m, "N": n, "NL": len(levels), "K": k, "KIND": kind, "LAST": last, "KREG": k_reg},
                {"W0": lam})
        c.output(sets, k * len(levels), 0.0, 0.0)
        c.output(qs, 1, 0.0, 0.0)
        c.output([float(kr)] * len(levels), 1, 0.0, 0.0)
        why = EXACT + " (sums in rank order, as the method adds them; Dirichlet draws leave no score on a tie)"
        if from_mapie:
            why += "; MAPIE SplitConformalClassifier(prefit, lac).predict_set"
        elif kind == LAC:
            why += "; transcription (MAPIE refuses fewer than 1 / (1 - c) calibration rows)"
        else:
            why += ("; transcription; DOCUMENTED DIFFERENCE: MAPIE randomizes the APS / RAPS calibration score "
                    "(minus u p_true) and picks RAPS's k_reg on held-out rows; Mojolearn's score is deterministic")
        if name == "aps_level_past_m":
            why += "; k = 5 > m = 4: the quantile is +inf and every class is in the set (no clip for sets)"
        c.why(why)
    return f


# ---------------------------------------------------------------- metrics


def build_metrics():
    out = []
    r = rng("metrics")
    n, nl = 37, 2
    y = r.normal(size=n)
    lo = y[:, None] - np.abs(r.normal(size=(n, nl))) + 0.4 * r.normal(size=(n, nl))
    hi = lo + np.abs(r.normal(size=(n, nl))) + 0.1
    iv = np.stack([lo, hi], axis=1)  # (n, 2, nl)
    cov = [float(v) for v in MAPIE_R.regression_coverage_score(y, iv)]
    wid = [float(v) for v in MAPIE_R.regression_mean_width_score(iv)]
    f = fx("regression_coverage_score", f"{MAPIE} mapie.metrics regression_coverage_score (the share of rows "
           "with lower <= y <= upper)", "conformal.regression_coverage_score(y_true, y_intervals)")
    c = f.case("random_two_levels").items(n)
    request(c, "CR_REG_COVERAGE", [y, iv], {"N": n, "NL": nl}).output(cov, 1, 0.0, 1e-15).why(MEAN)
    edge = np.array([1.0, 2.0, 3.0])
    ivb = np.array([[[1.0], [1.0]], [[2.5], [3.0]], [[-np.inf], [np.inf]]])
    c = f.case("closed_ends_and_infinite").items(3)
    request(c, "CR_REG_COVERAGE", [edge, ivb], {"N": 3, "NL": 1}).output([2.0 / 3.0], 1, 0.0, 1e-15)
    c.why(MEAN + "; an end equal to y covers it (closed interval), the infinite interval covers every y; "
          "transcription: MAPIE's regression_coverage_score refuses infinite ends, Mojolearn admits them (the "
          "infinite bounds its intervals return)")
    out.append(f)
    f = fx("regression_mean_width_score", f"{MAPIE} mapie.metrics regression_mean_width_score (the mean of "
           "upper - lower)", "conformal.regression_mean_width_score(y_intervals)")
    c = f.case("random_two_levels").items(n)
    request(c, "CR_REG_WIDTH", [None, iv], {"N": n, "NL": nl}).output(wid, 1, 1e-14, 1e-15).why(MEAN)
    out.append(f)
    k = 4
    codes = r.integers(0, k, size=n).astype(np.float64)
    sets = (r.random(size=(n, k, nl)) < 0.5).astype(np.float64)
    ccov = [float(v) for v in MAPIE_C.classification_coverage_score(codes.astype(np.int64), sets.astype(bool))]
    cwid = [float(v) for v in MAPIE_C.classification_mean_width_score(sets.astype(bool))]
    f = fx("classification_coverage_score", f"{MAPIE} mapie.metrics classification_coverage_score (the share "
           "of rows whose set holds the true class)", "conformal.classification_coverage_score(y_true, y_pred_set)")
    c = f.case("random_two_levels").items(n)
    request(c, "CR_CLASS_COVERAGE", [codes, None, sets], {"N": n, "NL": nl, "K": k}).output(ccov, 1, 0.0, 1e-15)
    c.why(MEAN + "; the sets travel as float64 0 / 1 and the check narrows them to the door's uint8")
    out.append(f)
    f = fx("classification_mean_width_score", f"{MAPIE} mapie.metrics classification_mean_width_score (the "
           "mean set size)", "conformal.classification_mean_width_score(y_pred_set)")
    c = f.case("random_two_levels").items(n)
    request(c, "CR_CLASS_WIDTH", [None, None, sets], {"N": n, "NL": nl, "K": k}).output(cwid, 1, 1e-14, 1e-15)
    c.why(MEAN + "; the sets travel as float64 0 / 1 and the check narrows them to the door's uint8")
    out.append(f)
    return out


# ---------------------------------------------------------------- cross conformal


def cross_ref(y, oof, folds, mu, yhat, method, levels, clip):
    n = len(y)
    nt = mu.shape[1]
    resid = np.abs(y - oof)
    srt = np.sort(resid)
    out = np.zeros((nt, 2, len(levels)))
    for li, c in enumerate(levels):
        k = rank(n, c)
        for j in range(nt):
            if method == PLUS:
                m_i = mu[folds.astype(int), j]
                lo = np.sort(m_i - resid)
                hi = np.sort(m_i + resid)
                out[j, 0, li] = order_stat_low(lo, (n + 1) - k, clip)
                out[j, 1, li] = order_stat(hi, k, clip)
            elif method == MINMAX:
                q = order_stat(srt, k, clip)
                out[j, 0, li] = mu[:, j].min() - q
                out[j, 1, li] = mu[:, j].max() + q
            else:
                q = order_stat(srt, k, clip)
                out[j, 0, li] = yhat[j] - q
                out[j, 1, li] = yhat[j] + q
    return out


def build_cross():
    f = fx("cross_conformal_interval", f"{MAPIE} CrossConformalRegressor (plus, minmax, base) and {NUMPY} of CV+ past n and "
           "the fold aggregate (Barber et al. 2021, Predictive inference with the jackknife+, section 3)",
           "conformal.cross_conformal_interval(y_true, y_pred_oof, folds, y_pred_folds, method=...)")
    r = rng("cross")
    for name, method, n, kf, nt, levels, clip in [
            ("plus_k5", PLUS, 30, 5, 4, [0.8, 0.9], 1),
            ("minmax_k3", MINMAX, 24, 3, 5, [0.9], 1),
            ("base_k4", BASE, 20, 4, 3, [0.75, 0.9], 1),
            ("plus_level_past_n_infinite", PLUS, 6, 3, 2, [0.95], 0),
            ("plus_level_past_n_clip", PLUS, 6, 3, 2, [0.95], 1)]:
        from_mapie = "past_n" not in name
        folds = np.array([i % kf for i in range(n)], dtype=np.float64)
        r.shuffle(folds)
        if from_mapie:
            # LinearRegression on predefined folds: the endpoint gets the fold models' out-of-fold and test
            # predictions (and for `base` the full-data model's), refitted here by the same sklearn calls
            X = r.normal(size=(n, 2))
            y = X @ np.array([1.0, -2.0]) + r.normal(size=n)
            Xt = r.normal(size=(nt, 2))
            oof = np.zeros(n)
            mu = np.zeros((kf, nt))
            for fo in range(kf):
                est = LinearRegression().fit(X[folds != fo], y[folds != fo])
                oof[folds == fo] = est.predict(X[folds == fo])
                mu[fo] = est.predict(Xt)
            yhat = LinearRegression().fit(X, y).predict(Xt) if method == BASE else None
            ccr = CrossConformalRegressor(LinearRegression(), confidence_level=levels,
                                          method=["plus", "minmax", "base"][method], cv=PredefinedSplit(folds))
            _, got = ccr.fit_conformalize(X, y).predict_interval(Xt)
            out = cross_ref(y, oof, folds, mu, yhat, method, levels, bool(clip))
            assert np.array_equal(got, out), name
            out = got
        else:
            y = r.normal(size=n) * 2.0
            oof = y + r.normal(size=n)
            mu = r.normal(size=(kf, nt)) * 2.0
            yhat = None
            out = cross_ref(y, oof, folds, mu, yhat, method, levels, bool(clip))
        c = f.case(name).items(nt)
        request(c, "CR_CROSS", [y, oof, folds, mu, yhat, None, levels],
                {"N": n, "K": kf, "M": nt, "NL": len(levels), "KIND": method, "CLIP": clip})
        c.output(out, 2 * len(levels), 0.0, 0.0)
        why = EXACT + "; CV+ lower end the ((n + 1) - k)-th smallest of mu_{-f(i)}(x) - R_i, upper the k-th of mu + R"
        why += ("; MAPIE CrossConformalRegressor(LinearRegression, PredefinedSplit).predict_interval" if from_mapie
                else "; transcription (MAPIE raises at this level)")
        if "past_n" in name:
            why += "; k = 7 > n = 6: infinite ends (CLIP 0) or the extreme words (CLIP 1)"
        c.why(why)
    # the fold models' aggregate (MAPIE's agg_function mean / median)
    for name, how, kf, nt in [("aggregate_mean", 0, 5, 6), ("aggregate_median_even", 1, 4, 6),
                              ("aggregate_median_odd", 1, 5, 3)]:
        mu = r.normal(size=(kf, nt))
        want = mu.mean(axis=0) if how == 0 else np.median(mu, axis=0)
        c = f.case(name).items(nt)
        request(c, "CR_AGGREGATE", [None, None, None, mu], {"K": kf, "M": nt, "KIND": how})
        c.output(want, 1, 1e-15, 1e-16)
        c.why("the mean adds the folds in order and divides once (numpy's pairwise sum may differ in the last ulp);"
              " the median is the middle word or the half-sum of the two middle words")
    return f


# ---------------------------------------------------------------- conformalized quantile regression


def build_cqr():
    f = fx("conformalized_quantile_interval", f"{MAPIE} ConformalizedQuantileRegressor and {NUMPY} of its edges (Romano et al. 2019, "
           "eqs. 6-8 and the asymmetric variant, theorem 2)",
           "conformal.conformalized_quantile_interval(y_pred_low, y_pred_high, y_conformalize, ...)")
    r = rng("cqr")
    for name, m, n, conf, sym, clip in [("symmetric_m40", 40, 6, 0.9, 1, 1), ("asymmetric_m40", 40, 6, 0.8, 0, 1),
                                        ("asymmetric_past_m_infinite", 5, 2, 0.9, 0, 0),
                                        ("symmetric_one_row_clip", 1, 2, 0.9, 1, 1)]:
        y = r.normal(size=m) * 2.0
        lo_c = y - np.abs(r.normal(size=m)) + 0.5 * r.normal(size=m)
        hi_c = lo_c + np.abs(r.normal(size=m)) + 0.2
        lo = r.normal(size=n)
        hi = lo + np.abs(r.normal(size=n)) + 0.2
        s_low = lo_c - y
        s_high = y - hi_c
        s_sym = np.maximum(s_low, s_high)
        if sym:
            q_lo = q_hi = order_stat(np.sort(s_sym), rank(m, conf), bool(clip))
        else:
            k = math.ceil(float(m + 1) * ((1.0 + conf) * 0.5))
            q_lo = order_stat(np.sort(s_low), k, bool(clip))
            q_hi = order_stat(np.sort(s_high), k, bool(clip))
        out = np.stack([lo - q_lo, hi + q_hi], axis=1)
        from_mapie = "past_m" not in name and "one_row" not in name
        if from_mapie:
            xc = np.stack([lo_c, hi_c, 0.5 * (lo_c + hi_c)], axis=1)
            xt = np.stack([lo, hi, 0.5 * (lo + hi)], axis=1)
            cqr = ConformalizedQuantileRegressor([_Column(0).fit(), _Column(1).fit(), _Column(2).fit()],
                                                 confidence_level=conf, prefit=True)
            _, got = cqr.conformalize(xc, y).predict_interval(xt, symmetric_correction=bool(sym))
            assert np.array_equal(got[:, :, 0], out), name
            out = got[:, :, 0]
        c = f.case(name).items(n)
        request(c, "CR_CQR", [y, lo_c, hi_c, lo, hi, None, None],
                {"M": m, "N": n, "FLAG": sym, "CLIP": clip}, {"W0": conf})
        c.output(out, 2, 0.0, 0.0)
        why = (EXACT + "; scores E_low = lo - y, E_high = y - hi, symmetric max(E_low, E_high) at rank ceil((m + 1) c);"
               " asymmetric each tail at ceil((m + 1)(1 + c) / 2)")
        why += ("; MAPIE ConformalizedQuantileRegressor(prefit).predict_interval" if from_mapie
                else "; transcription (MAPIE raises at this level)")
        if "past_m" in name:
            why += "; k = 6 > m = 5: infinite ends"
        c.why(why)
    return f


# ---------------------------------------------------------------- adaptive conformal inference


def aci_ref(y, yhat, conf, gamma, window):
    n = len(y)
    scores = np.abs(y - yhat)
    target = 1.0 - conf
    alpha = target
    out = np.zeros((n, 2))
    alphas = np.zeros(n)
    for t in range(n):
        hist = scores[:t] if window == 0 else scores[max(0, t - window):t]
        h = len(hist)
        k = math.ceil(float(h + 1) * (1.0 - alpha))
        if k <= 0:
            q = -math.inf
        elif k > h:
            q = math.inf
        else:
            q = float(np.sort(hist)[k - 1])
        out[t] = (yhat[t] - q, yhat[t] + q)
        alphas[t] = alpha
        err = 1.0 if scores[t] > q else 0.0
        alpha = alpha + gamma * (target - err)
    return out, alphas


def build_aci():
    f = fx("adaptive_conformal_interval", f"{NUMPY} of adaptive conformal inference (Gibbs and Candes 2021, "
           "Adaptive conformal inference under distribution shift, eqs. 2-3, with the split quantile at rank "
           "ceil((h + 1)(1 - alpha_t)) over the h earlier residuals)",
           "conformal.adaptive_conformal_interval(y_true, y_pred, confidence_level=..., gamma=..., window=...)")
    r = rng("aci")
    for name, n, conf, gamma, window in [("full_history", 60, 0.9, 0.05, 0), ("window_10", 50, 0.8, 0.02, 10),
                                         ("large_gamma_empty_steps", 40, 0.5, 0.6, 0),
                                         ("one_step", 1, 0.9, 0.005, 0)]:
        drift = np.linspace(0.0, 3.0, n)
        y = np.cumsum(r.normal(size=n)) + drift * r.normal(size=n)
        yhat = y + r.normal(size=n) * (1.0 + drift)
        out, alphas = aci_ref(y, yhat, conf, gamma, window)
        c = f.case(name).items(n)
        request(c, "CR_ACI", [y, yhat], {"N": n, "KREG": window}, {"W0": conf, "W1": gamma})
        c.output(out, 2, 0.0, 0.0)
        c.output(alphas, 1, 0.0, 0.0)
        why = (EXACT + "; alpha_{t+1} = alpha_t + gamma (alpha - err_t) in step order, err_t = 1 when the step's "
               "score exceeds Q_t; k <= 0 is the empty interval (+inf, -inf), k > h the infinite one")
        c.why(why)
    return f


# ---------------------------------------------------------------- the four estimator classes (lane oracle-G1b)
# Each class's predict step is one request of its own (bindings/conformal_estimator_door.mojo): predict_interval /
# predict_set read the sorted conformalization scores (or quantiles) the conformalize step published. The cases hand
# those, from MAPIE-matched data, to that request and expect MAPIE's class answer. The conformalize step's request
# (CR_SPLIT, CR_CLASS, CR_CQR and the cross fold models) is the function fixtures' own.


def cls_fx(name, call):
    return Fixture(FAMILY, "mojolearn.conformal." + name, f"{MAPIE} mapie.{'classification' if 'Classifier' in name else 'regression'}.{name}",
                   call, REGEN)


CLS_WHY = EXACT + "; the class's predict request over the scores its conformalize step sorted"


def build_classes():
    out = []
    r = rng("classes")
    f = cls_fx("SplitConformalRegressor", "SplitConformalRegressor(prefit=True).conformalize(...).predict_interval(X)")
    for name, m, n, levels in [("m50_three_levels", 50, 8, [0.8, 0.9, 0.95]), ("m19_integer_rank", 19, 4, [0.9, 0.5])]:
        y = r.normal(size=m) * 3.0
        yc = y + r.normal(size=m)
        yhat = r.normal(size=n) * 3.0
        _, got = SplitConformalRegressor(_Column(0).fit(), confidence_level=levels, prefit=True).conformalize(
            yc[:, None], y).predict_interval(yhat[:, None])
        srt = np.sort(np.abs(yc - y))
        c = f.case(name).items(n)
        request(c, "CR_SORTED_IV", [srt, None, None, yhat, None, None, levels],
                {"M": m, "N": n, "NL": len(levels), "FLAG": 0, "CLIP": 1})
        c.output(got, 2 * len(levels), 0.0, 0.0).why(CLS_WHY)
    out.append(f)
    f = cls_fx("SplitConformalClassifier", "SplitConformalClassifier(prefit=True, 'lac').conformalize(...).predict_set(X)")
    for name, m, n, k, levels in [("lac_k4", 40, 6, 4, [0.8, 0.9]), ("lac_k3", 30, 5, 3, [0.7])]:
        pc = r.dirichlet(np.ones(k), size=m)
        yc = np.array([r.choice(k, p=p) for p in pc], dtype=np.int64)
        pt = r.dirichlet(np.ones(k), size=n)
        _, got = SplitConformalClassifier(_Proba(k).fit(), confidence_level=levels, conformity_score="lac",
                                          prefit=True).conformalize(pc, yc).predict_set(pt)
        scores = np.sort([1.0 - pc[i, yc[i]] for i in range(m)])
        qs = [order_stat(scores, rank(m, cl), False) for cl in levels]
        c = f.case(name).items(n)
        request(c, "CR_CLASS_SETS", [qs, [0.0] * len(levels), None, pt, None, None, None],
                {"N": n, "K": k, "NL": len(levels), "KIND": LAC, "LAST": LAST_TRUE}, {"W0": 0.0})
        c.output(got.astype(np.float64), k * len(levels), 0.0, 0.0)
        c.why(CLS_WHY + "; in0 the LAC quantile per level (the k-th smallest of 1 - p_true), in1 the k_reg words")
    out.append(f)
    f = cls_fx("CrossConformalRegressor", "CrossConformalRegressor(LinearRegression(), method=..., cv=PredefinedSplit)"
               ".fit_conformalize(X, y).predict_interval(X_test)")
    for name, method, n, kf, nt, levels in [("plus_k5", PLUS, 30, 5, 4, [0.8, 0.9]), ("minmax_k3", MINMAX, 24, 3, 5, [0.9]),
                                            ("base_k4", BASE, 20, 4, 3, [0.75, 0.9])]:
        folds = np.array([i % kf for i in range(n)], dtype=np.float64)
        r.shuffle(folds)
        X = r.normal(size=(n, 2))
        y = X @ np.array([1.0, -2.0]) + r.normal(size=n)
        Xt = r.normal(size=(nt, 2))
        oof = np.zeros(n)
        mu = np.zeros((kf, nt))
        for fo in range(kf):
            est = LinearRegression().fit(X[folds != fo], y[folds != fo])
            oof[folds == fo] = est.predict(X[folds == fo])
            mu[fo] = est.predict(Xt)
        yhat = LinearRegression().fit(X, y).predict(Xt) if method == BASE else None
        _, got = CrossConformalRegressor(LinearRegression(), confidence_level=levels,
                                         method=["plus", "minmax", "base"][method],
                                         cv=PredefinedSplit(folds)).fit_conformalize(X, y).predict_interval(Xt)
        resid = np.abs(y - oof)
        c = f.case(name).items(nt)
        request(c, "CR_CROSS_IV", [resid, None, folds, mu, yhat, np.sort(resid), levels],
                {"N": n, "K": kf, "M": nt, "NL": len(levels), "KIND": method, "CLIP": 1})
        c.output(got, 2 * len(levels), 0.0, 0.0).why(CLS_WHY + "; in0 the out-of-fold residuals, in5 them sorted")
    out.append(f)
    f = cls_fx("ConformalizedQuantileRegressor", "ConformalizedQuantileRegressor(prefit=True).conformalize(...)"
               ".predict_interval(X, symmetric_correction=...)")
    for name, m, n, conf, sym in [("symmetric_m40", 40, 6, 0.9, 1), ("asymmetric_m30", 30, 5, 0.8, 0)]:
        y = r.normal(size=m) * 2.0
        lo_c = y - np.abs(r.normal(size=m)) + 0.5 * r.normal(size=m)
        hi_c = lo_c + np.abs(r.normal(size=m)) + 0.2
        lo = r.normal(size=n)
        hi = lo + np.abs(r.normal(size=n)) + 0.2
        xc = np.stack([lo_c, hi_c, 0.5 * (lo_c + hi_c)], axis=1)
        xt = np.stack([lo, hi, 0.5 * (lo + hi)], axis=1)
        _, got = ConformalizedQuantileRegressor([_Column(0).fit(), _Column(1).fit(), _Column(2).fit()],
                                                confidence_level=conf, prefit=True).conformalize(xc, y).predict_interval(
            xt, symmetric_correction=bool(sym))
        s_low, s_high = lo_c - y, y - hi_c
        c = f.case(name).items(n)
        request(c, "CR_CQR_IV", [np.sort(s_low), np.sort(s_high), np.sort(np.maximum(s_low, s_high)), lo, hi, None,
                                 None], {"M": m, "N": n, "FLAG": sym, "CLIP": 1}, {"W0": conf})
        c.output(got[:, :, 0], 2, 0.0, 0.0).why(CLS_WHY + "; in0 / in1 / in2 the sorted low, high and symmetric scores")
    out.append(f)
    return out


BUILDERS = ["split_interval", "split_set", "metrics", "cross", "cqr", "aci", "classes"]


def build(name):
    got = globals()["build_" + name]()
    return got if isinstance(got, list) else [got]


def main():
    argv = sys.argv[1:]
    jobs = os.cpu_count() or 1
    if "--jobs" in argv:
        k = argv.index("--jobs")
        jobs = int(argv[k + 1])
        del argv[k:k + 2]
    write = main_args(argv)
    # each builder is an independent unit: one process per unit across `jobs` workers
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = [f for group in pool.map(build, BUILDERS) for f in group]
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
