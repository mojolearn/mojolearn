#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Oracle fixtures of the statistics family (`mojolearn.stats.mannwhitneyu`, `ranksums`, `wilcoxon`, `ttest_ind`,
`ttest_rel`, `ttest_1samp`, `false_discovery_control`, `multipletests`; lane oracle-framework, 2026-12-04; their one
public path is the module `stats`, lane w530-t14).

    python3 -I tools/oracle/gen_stats.py [--write] [--jobs N]

Without --write it reports which files under checks/oracle_fixtures/stats/ differ from what it would write (exit 1
when any does); with --write it rewrites them. Run with the repository's test environment (`pixi run -e test`):
SciPy is called here, offline, ONCE per regeneration; nothing here is imported by a test or by the product.

References: scipy.stats (the version on each file's `reference` line) for the seven SciPy functions;
`multipletests` is statsmodels' (not in the environment): its corrected p-values for fdr_bh / fdr_by are SciPy's
false_discovery_control of the same p-values (statsmodels' fdrcorrection is the same formula), and for bonferroni,
sidak, holm, holm-sidak and simes-hochberg the float64 closed forms of statsmodels 0.14 `multipletests`
(stats/multitest.py) transcribed below; the remaining methods (hommel, the two-stage and gbs procedures) wait for an
environment with statsmodels.

The fixture's words are this family's (the check checks/native_tests/oracle_stats.mojo maps them onto the door's
flags): ALTERNATIVE 0 two-sided, 1 less, 2 greater; METHOD 0 asymptotic, 1 exact, 2 auto; POLICY 0 propagate,
1 omit, 2 raise; ZERO 0 wilcox, 1 pratt, 2 zsplit; CONT, EQUAL_VAR, PAIRED, POP_GIVEN, IS_SORTED, RETURNSORTED 0 / 1;
ADJ 0 bh, 1 by; MT the index into MT_METHODS; MAXITER; X_N, X_SI, X_SC (and Y_*) the operand's samples along the
axis and its strides (sample i of feature c at i * SI + c * SC, the door's layout); `items` the feature count;
floats TRIM, POPMEAN, ALPHA. Data inputs are float32 words (the door admits the samples as float32), p-values float64.
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy
import scipy.stats as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle_fixture import Fixture, f32, main_args, write_family  # noqa: E402

FAMILY = "stats"
SEED = 20261204
REGEN = "python3 -I tools/oracle/gen_stats.py --write"
SCIPY = f"scipy {scipy.__version__}"
ALT = {"two-sided": 0, "less": 1, "greater": 2}
METHOD = {"asymptotic": 0, "exact": 1, "auto": 2}
POLICY = {"propagate": 0, "omit": 1, "raise": 2}
ZERO = {"wilcox": 0, "pratt": 1, "zsplit": 2}
MT_METHODS = ["bonferroni", "sidak", "holm-sidak", "holm", "fdr_bh", "fdr_by", "simes-hochberg"]
NAN_REFUSAL = "The input contains nan values"


def fx(name, reference, call):
    return Fixture(FAMILY, "mojolearn." + name, reference, call, REGEN)


def rng(tag):
    return np.random.default_rng([SEED, sum(map(ord, tag))])


def layout(c, prefix, x, axis):
    """The operand's words and its layout words (the door's `_layout_of`): a vector is n samples of one feature; a
    C-order (rows, cols) matrix along axis 0 is rows samples of cols features (SI = cols, SC = 1), along axis 1
    cols samples of rows features (SI = 1, SC = cols)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        n, si, sc, d = x.size, 1, 0, 1
    elif axis == 0:
        n, si, sc, d = x.shape[0], x.shape[1], 1, x.shape[1]
    else:
        n, si, sc, d = x.shape[1], 1, x.shape[1], x.shape[0]
    c.word(prefix + "_N", n).word(prefix + "_SI", si).word(prefix + "_SC", sc)
    c.input(x if x.size else np.zeros(1, np.float32), 0)
    return d


def arr(v):
    return np.atleast_1d(np.asarray(v, dtype=np.float64))


# ---------------------------------------------------------------------------------------------------- rank tests

RANK_WHY = ("the rank sums are exact integers in float32 (U, R and the signed-rank sums below 2^24): the statistic"
            " within 1e-9; z is a float32 quotient (rtol 2e-6); an asymptotic p-value is the float64 normal tail of"
            " that z (rtol 2e-5 plus 2e-7), an exact one the float64 ratio of exact counts (rtol 1e-12)")


def rank_outputs(c, res, method_used, zstat, statistic_is_z=False):
    stat = arr(res.statistic)
    c.output(stat, 1, 2e-6 if statistic_is_z else 0.0, 1e-6 if statistic_is_z else 1e-9)
    if method_used == "exact":
        c.output(arr(res.pvalue), 1, 1e-12, 1e-15)
    else:
        c.output(arr(res.pvalue), 1, 2e-5, 2e-7)
    if zstat:
        c.output(arr(res.zstatistic), 1, 2e-6, 1e-6)
    return c.why(RANK_WHY)


def two_samples(r, n1, n2, d, shift=0.5, scale=1.0, ties=False):
    x = r.normal(shift, 1.0, size=(n1, d)) * scale
    y = r.normal(0.0, 1.0, size=(n2, d)) * scale
    if ties:
        x, y = np.round(x * 2) / 2, np.round(y * 2) / 2
    return x, y


def mwu_used(n1, n2, method, has_ties, omit):
    if method != "auto":
        return method
    return "exact" if min(n1, n2) <= 8 and not has_ties else "asymptotic"


def gen_mannwhitneyu():
    fix = fx("stats.mannwhitneyu", f"{SCIPY} scipy.stats.mannwhitneyu(x, y, use_continuity, alternative, axis, method,"
             f" nan_policy)", "mojolearn.stats.mannwhitneyu(x, y, use_continuity=cont, alternative=alt, axis=axis,"
             " method=m, nan_policy=p)")
    r = rng("mwu")
    rows = [("asymptotic_cols", 30, 25, 6, "asymptotic", "two-sided", True, 0, False, 1.0),
            ("asymptotic_less_nocont", 20, 22, 3, "asymptotic", "less", False, 0, False, 1.0),
            ("exact_small", 6, 5, 4, "exact", "two-sided", True, 0, False, 1.0),
            ("exact_greater", 7, 4, 2, "exact", "greater", True, 0, False, 1.0),
            ("auto_small_is_exact", 8, 6, 3, "auto", "two-sided", True, 0, False, 1.0),
            ("ties_asymptotic", 25, 30, 4, "asymptotic", "two-sided", True, 0, True, 1.0),
            ("axis1_rows", 12, 15, 5, "asymptotic", "two-sided", True, 1, False, 1.0),
            ("one_feature_matrix", 15, 12, 1, "asymptotic", "two-sided", True, 0, False, 1.0),
            ("one_sample_each", 1, 1, 2, "exact", "two-sided", True, 0, False, 1.0),
            ("large_scale", 20, 20, 2, "asymptotic", "two-sided", True, 0, False, 1e15),
            ("small_scale", 20, 20, 2, "asymptotic", "two-sided", True, 0, False, 1e-15)]
    for name, n1, n2, d, method, alt, cont, axis, ties, scale in rows:
        x, y = two_samples(r, n1, n2, d, scale=scale, ties=ties)
        x, y = f32(x), f32(y)
        if axis == 1:
            x, y = x.T.copy(), y.T.copy()
        res = st.mannwhitneyu(x, y, use_continuity=cont, alternative=alt, axis=axis, method=method)
        c = fix.case(name).op("STATS_OP_MANNWHITNEYU").word("ALTERNATIVE", ALT[alt]).word("CONT", int(cont))
        c.word("METHOD", METHOD[method]).word("POLICY", 0)
        dd = layout(c, "X", x, axis)
        layout(c, "Y", y, axis)
        c.items(dd)
        rank_outputs(c, res, mwu_used(n1, n2, method, ties, False), method == "asymptotic")
    # NaN: propagate gives NaN, omit leaves it out, raise refuses
    x, y = two_samples(r, 12, 10, 2)
    x[3, 0] = np.nan
    x, y = f32(x), f32(y)
    for policy in ("propagate", "omit"):
        res = st.mannwhitneyu(x, y, alternative="two-sided", axis=0, method="asymptotic", nan_policy=policy)
        c = fix.case("nan_" + policy).op("STATS_OP_MANNWHITNEYU").word("ALTERNATIVE", 0).word("CONT", 1)
        c.word("METHOD", 0).word("POLICY", POLICY[policy])
        c.items(layout(c, "X", x, 0))
        layout(c, "Y", y, 0)
        rank_outputs(c, res, "asymptotic", True)
    c = fix.case("nan_raise").op("STATS_OP_MANNWHITNEYU").word("ALTERNATIVE", 0).word("CONT", 1).word("METHOD", 0)
    c.word("POLICY", 2)
    c.items(layout(c, "X", x, 0))
    layout(c, "Y", y, 0)
    try:
        st.mannwhitneyu(x, y, axis=0, method="asymptotic", nan_policy="raise")
        raise AssertionError("SciPy answered a NaN under nan_policy='raise'")
    except ValueError as e:
        assert NAN_REFUSAL in str(e)
    c.refuse(NAN_REFUSAL)
    c = fix.case("empty_x").op("STATS_OP_MANNWHITNEYU").word("ALTERNATIVE", 0).word("CONT", 1).word("METHOD", 0)
    c.word("POLICY", 0).items(1)
    c.word("X_N", 0).word("X_SI", 1).word("X_SC", 0).input(np.zeros(1), 0)
    layout(c, "Y", f32(np.arange(5.0)), 0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isnan(st.mannwhitneyu(np.array([]), np.arange(5.0)).statistic)
    c.why("SciPy 1.18 answers an empty sample with NaN and a SmallSampleWarning; Mojolearn refuses it (the edge-shape"
          " policy: an empty sample is refused, tools/ops/edge_shapes_classical.py), so the case pins the refusal")
    c.refuse("`x` and `y` must be of nonzero size")
    return fix


def gen_ranksums():
    fix = fx("stats.ranksums", f"{SCIPY} scipy.stats.ranksums(x, y, alternative, axis, nan_policy)",
             "mojolearn.stats.ranksums(x, y, alternative=alt, axis=axis, nan_policy=p)")
    r = rng("ranksums")
    for name, n1, n2, d, alt, axis, ties, scale in (("cols", 30, 25, 6, "two-sided", 0, False, 1.0),
                                                     ("less", 12, 18, 3, "less", 0, False, 1.0),
                                                     ("greater_axis1", 10, 14, 4, "greater", 1, False, 1.0),
                                                     ("ties", 20, 20, 3, "two-sided", 0, True, 1.0),
                                                     ("vector", 9, 11, 0, "two-sided", 0, False, 1.0),
                                                     ("large_scale", 20, 20, 2, "two-sided", 0, False, 1e15)):
        x, y = two_samples(r, n1, n2, max(d, 1), scale=scale, ties=ties)
        if d == 0:
            x, y = x[:, 0], y[:, 0]
        x, y = f32(x), f32(y)
        if axis == 1:
            x, y = x.T.copy(), y.T.copy()
        res = st.ranksums(x, y, alternative=alt, axis=axis)
        c = fix.case(name).op("STATS_OP_RANKSUMS").word("ALTERNATIVE", ALT[alt]).word("POLICY", 0)
        c.items(layout(c, "X", x, axis))
        layout(c, "Y", y, axis)
        rank_outputs(c, res, "asymptotic", False, statistic_is_z=True)
    x, y = two_samples(r, 10, 10, 2)
    x[0, 1] = np.nan
    x, y = f32(x), f32(y)
    res = st.ranksums(x, y, axis=0, nan_policy="omit")
    c = fix.case("nan_omit").op("STATS_OP_RANKSUMS").word("ALTERNATIVE", 0).word("POLICY", 1)
    c.items(layout(c, "X", x, 0))
    layout(c, "Y", y, 0)
    rank_outputs(c, res, "asymptotic", False, statistic_is_z=True)
    c = fix.case("nan_raise").op("STATS_OP_RANKSUMS").word("ALTERNATIVE", 0).word("POLICY", 2)
    c.items(layout(c, "X", x, 0))
    layout(c, "Y", y, 0)
    c.refuse(NAN_REFUSAL)
    return fix


def gen_wilcoxon():
    fix = fx("stats.wilcoxon", f"{SCIPY} scipy.stats.wilcoxon(x, y, zero_method, correction, alternative, method, axis,"
             f" nan_policy)", "mojolearn.stats.wilcoxon(x, y, zero_method=z, correction=cont, alternative=alt, method=m,"
             " axis=axis, nan_policy=p)")
    r = rng("wilcoxon")
    rows = [("one_sample_asymptotic", 30, 4, None, "wilcox", False, "two-sided", "asymptotic", 0),
            ("paired_asymptotic_cont", 25, 3, True, "wilcox", True, "greater", "asymptotic", 0),
            ("exact_small", 12, 3, None, "wilcox", False, "two-sided", "exact", 0),
            ("exact_less_paired", 10, 2, True, "wilcox", False, "less", "exact", 0),
            ("auto_small", 15, 2, None, "wilcox", False, "two-sided", "auto", 0),
            ("pratt_zeros", 20, 2, None, "pratt", False, "two-sided", "asymptotic", 0),
            ("zsplit_zeros", 20, 2, None, "zsplit", False, "two-sided", "asymptotic", 0),
            ("axis1", 18, 3, None, "wilcox", False, "two-sided", "asymptotic", 1),
            ("vector", 16, 0, None, "wilcox", False, "two-sided", "asymptotic", 0)]
    for name, n, d, paired, zm, cont, alt, method, axis in rows:
        x = r.normal(0.4, 1.0, size=(n, max(d, 1)))
        y = r.normal(0.0, 1.0, size=(n, max(d, 1))) if paired else None
        if zm != "wilcox":
            x = np.round(x * 2) / 2  # zeros and ties
        if d == 0:
            x = x[:, 0]
        x = f32(x)
        y = f32(y) if y is not None else None
        if axis == 1:
            x = x.T.copy()
            y = y.T.copy() if y is not None else None
        res = st.wilcoxon(x, y, zero_method=zm, correction=cont, alternative=alt, method=method, axis=axis)
        c = fix.case(name).op("STATS_OP_WILCOXON").word("ALTERNATIVE", ALT[alt]).word("CONT", int(cont))
        c.word("METHOD", METHOD[method]).word("ZERO", ZERO[zm]).word("POLICY", 0).word("PAIRED", int(bool(paired)))
        c.items(layout(c, "X", x, axis))
        if paired:
            layout(c, "Y", y, axis)
        used = method
        if method == "auto":
            used = "exact" if n <= 50 and zm == "wilcox" else "asymptotic"
        rank_outputs(c, res, used, method == "asymptotic")
    x = f32(r.normal(0.3, 1.0, size=(14, 2)))
    x[2, 0] = np.nan
    res = st.wilcoxon(x, axis=0, method="asymptotic", nan_policy="omit")
    c = fix.case("nan_omit").op("STATS_OP_WILCOXON").word("ALTERNATIVE", 0).word("CONT", 0).word("METHOD", 0)
    c.word("ZERO", 0).word("POLICY", 1).word("PAIRED", 0)
    c.items(layout(c, "X", x, 0))
    rank_outputs(c, res, "asymptotic", True)
    c = fix.case("nan_raise").op("STATS_OP_WILCOXON").word("ALTERNATIVE", 0).word("CONT", 0).word("METHOD", 0)
    c.word("ZERO", 0).word("POLICY", 2).word("PAIRED", 0)
    c.items(layout(c, "X", x, 0))
    c.refuse(NAN_REFUSAL)
    return fix


# ---------------------------------------------------------------------------------------------------- t-tests

T_WHY = ("float32 means and variances of samples whose mean is within a few deviations of 0: the statistic, df,"
         " standard error and estimate within rtol 1e-5 (plus 1e-6 of the data scale); the p-value is the float64"
         " Student tail of those float32 words: rtol 1e-4 plus 1e-7")


def t_outputs(c, res, scale=1.0):
    c.output(arr(res.statistic), 1, 1e-5, 1e-6)
    c.output(arr(res.pvalue), 1, 1e-4, 1e-7)
    c.output(arr(res.df), 1, 1e-5, 1e-6)
    c.output(arr(res._standard_error), 1, 1e-5, 1e-6 * scale)
    c.output(arr(res._estimate), 1, 1e-5, 1e-6 * scale)
    return c.why(T_WHY)


def gen_ttest_ind():
    fix = fx("stats.ttest_ind", f"{SCIPY} scipy.stats.ttest_ind(a, b, axis, equal_var, nan_policy, alternative, trim)"
             f" (statistic, pvalue, df and the result's standard error and estimate)",
             "mojolearn.stats.ttest_ind(a, b, axis=axis, equal_var=ev, nan_policy=p, alternative=alt, trim=t)")
    r = rng("ttest_ind")
    rows = [("student", 20, 25, 5, True, "two-sided", 0.0, 0, 1.0),
            ("welch_less", 15, 30, 3, False, "less", 0.0, 0, 1.0),
            ("yuen_trim", 20, 16, 3, False, "two-sided", 0.2, 0, 1.0),
            ("axis1_greater", 12, 14, 4, True, "greater", 0.0, 1, 1.0),
            ("vector", 9, 11, 0, True, "two-sided", 0.0, 0, 1.0),
            ("large_scale", 20, 20, 2, False, "two-sided", 0.0, 0, 1e15),
            ("small_scale", 20, 20, 2, True, "two-sided", 0.0, 0, 1e-15)]
    for name, n1, n2, d, ev, alt, trim, axis, scale in rows:
        x, y = two_samples(r, n1, n2, max(d, 1), scale=scale)
        if d == 0:
            x, y = x[:, 0], y[:, 0]
        x, y = f32(x), f32(y)
        if axis == 1:
            x, y = x.T.copy(), y.T.copy()
        res = st.ttest_ind(x, y, axis=axis, equal_var=ev, alternative=alt, trim=trim)
        c = fix.case(name).op("STATS_OP_TTEST_IND").word("ALTERNATIVE", ALT[alt]).word("EQUAL_VAR", int(ev))
        c.word("POLICY", 0).float("TRIM", trim)
        c.items(layout(c, "X", x, axis))
        layout(c, "Y", y, axis)
        t_outputs(c, res, scale)
    x, y = two_samples(r, 12, 12, 2)
    x[5, 1] = np.nan
    x, y = f32(x), f32(y)
    for policy in ("propagate", "omit"):
        res = st.ttest_ind(x, y, axis=0, nan_policy=policy)
        c = fix.case("nan_" + policy).op("STATS_OP_TTEST_IND").word("ALTERNATIVE", 0).word("EQUAL_VAR", 1)
        c.word("POLICY", POLICY[policy]).float("TRIM", 0.0)
        c.items(layout(c, "X", x, 0))
        layout(c, "Y", y, 0)
        t_outputs(c, res)
    c = fix.case("nan_raise").op("STATS_OP_TTEST_IND").word("ALTERNATIVE", 0).word("EQUAL_VAR", 1).word("POLICY", 2)
    c.float("TRIM", 0.0)
    c.items(layout(c, "X", x, 0))
    layout(c, "Y", y, 0)
    c.refuse(NAN_REFUSAL)
    return fix


def gen_ttest_rel():
    fix = fx("stats.ttest_rel", f"{SCIPY} scipy.stats.ttest_rel(a, b, axis, nan_policy, alternative) (statistic, pvalue,"
             f" df and the result's standard error and estimate)",
             "mojolearn.stats.ttest_rel(a, b, axis=axis, nan_policy=p, alternative=alt)")
    r = rng("ttest_rel")
    for name, n, d, alt, axis, scale in (("cols", 20, 5, "two-sided", 0, 1.0), ("less_axis1", 15, 3, "less", 1, 1.0),
                                         ("vector_greater", 12, 0, "greater", 0, 1.0),
                                         ("large_scale", 16, 2, "two-sided", 0, 1e15)):
        x = r.normal(0.3, 1.0, size=(n, max(d, 1))) * scale
        y = x + r.normal(0.2, 0.5, size=x.shape) * scale
        if d == 0:
            x, y = x[:, 0], y[:, 0]
        x, y = f32(x), f32(y)
        if axis == 1:
            x, y = x.T.copy(), y.T.copy()
        res = st.ttest_rel(x, y, axis=axis, alternative=alt)
        c = fix.case(name).op("STATS_OP_TTEST_REL").word("ALTERNATIVE", ALT[alt]).word("POLICY", 0).word("PAIRED", 1)
        c.items(layout(c, "X", x, axis))
        layout(c, "Y", y, axis)
        t_outputs(c, res, scale)
    x = f32(r.normal(size=(10, 2)))
    y = f32(r.normal(size=(10, 2)))
    x[4, 0] = np.nan
    c = fix.case("nan_raise").op("STATS_OP_TTEST_REL").word("ALTERNATIVE", 0).word("POLICY", 2).word("PAIRED", 1)
    c.items(layout(c, "X", x, 0))
    layout(c, "Y", y, 0)
    c.refuse(NAN_REFUSAL)
    return fix


def gen_ttest_1samp():
    fix = fx("stats.ttest_1samp", f"{SCIPY} scipy.stats.ttest_1samp(a, popmean, axis, nan_policy, alternative) (statistic,"
             f" pvalue, df and the result's standard error and estimate)",
             "mojolearn.stats.ttest_1samp(a, popmean, axis=axis, nan_policy=p, alternative=alt)")
    r = rng("ttest_1samp")
    for name, n, d, alt, axis, pop, per_feature, scale in (
            ("cols", 20, 5, "two-sided", 0, 0.1, False, 1.0), ("less_axis1", 15, 3, "less", 1, 0.5, False, 1.0),
            ("per_feature_popmean", 18, 4, "two-sided", 0, None, True, 1.0),
            ("vector_greater", 12, 0, "greater", 0, -0.2, False, 1.0),
            ("one_feature_matrix", 25, 1, "two-sided", 0, 0.0, False, 1.0),
            ("large_scale", 16, 2, "two-sided", 0, 0.0, False, 1e15)):
        x = r.normal(0.3, 1.0, size=(n, max(d, 1))) * scale
        if d == 0:
            x = x[:, 0]
        x = f32(x)
        if axis == 1:
            x = x.T.copy()
        popv = f32(r.normal(0.0, 0.3, size=max(d, 1))) if per_feature else float(np.float32(pop))
        res = st.ttest_1samp(x, popv, axis=axis, alternative=alt)
        c = fix.case(name).op("STATS_OP_TTEST_1SAMP").word("ALTERNATIVE", ALT[alt]).word("POLICY", 0)
        c.word("PAIRED", 0).word("POP_GIVEN", int(per_feature))
        c.items(layout(c, "X", x, axis))
        if per_feature:
            c.input(popv, 1)
        else:
            c.float("POPMEAN", popv)
        t_outputs(c, res, scale)
    x = f32(r.normal(0.2, 1.0, size=(11, 3)))
    x[0, 2] = np.nan
    res = st.ttest_1samp(x, 0.0, axis=0, nan_policy="omit")
    c = fix.case("nan_omit").op("STATS_OP_TTEST_1SAMP").word("ALTERNATIVE", 0).word("POLICY", 1).word("PAIRED", 0)
    c.word("POP_GIVEN", 0).float("POPMEAN", 0.0)
    c.items(layout(c, "X", x, 0))
    t_outputs(c, res)
    c = fix.case("nan_raise").op("STATS_OP_TTEST_1SAMP").word("ALTERNATIVE", 0).word("POLICY", 2).word("PAIRED", 0)
    c.word("POP_GIVEN", 0).float("POPMEAN", 0.0)
    c.items(layout(c, "X", x, 0))
    c.refuse(NAN_REFUSAL)
    return fix


# ---------------------------------------------------------------------------------------------------- corrections


def gen_false_discovery_control():
    fix = fx("stats.false_discovery_control", f"{SCIPY} scipy.stats.false_discovery_control(ps, axis, method)",
             "mojolearn.stats.false_discovery_control(ps, axis=axis, method=m)")
    r = rng("fdr")
    for name, m, d, method, axis in (("bh_vector", 40, 0, "bh", 0), ("by_vector", 25, 0, "by", 0),
                                     ("bh_sets_axis0", 30, 4, "bh", 0), ("by_sets_axis1", 20, 10, "by", 1),
                                     ("one_value", 1, 0, "bh", 0), ("many_sets", 12, 9, "bh", 0)):
        ps = r.uniform(0, 1, size=(m, max(d, 1))) ** 3
        ps[0] = 0.0
        if m > 3:
            ps[1] = ps[2]  # a tie
            ps[-1] = 1.0
        if d == 0:
            ps = ps[:, 0]
        if axis == 1:
            ps = ps.T.copy()
        want = st.false_discovery_control(ps, axis=axis, method=method)
        c = fix.case(name).op("STATS_OP_FDR").word("ADJ", 0 if method == "bh" else 1)
        if ps.ndim == 1:
            n, si, sc, dd = ps.size, 1, 0, 1
        elif axis == 0:
            n, si, sc, dd = ps.shape[0], ps.shape[1], 1, ps.shape[1]
        else:
            n, si, sc, dd = ps.shape[1], 1, ps.shape[1], ps.shape[0]
        c.items(dd).word("X_N", n).word("X_SI", si).word("X_SC", sc).input64(ps, 0)
        c.output(np.asarray(want).ravel(), 0, 1e-12, 1e-15)
        c.why("float64 in and out (core/padjust64.mojo): a running minimum of p m / k (times sum 1/i for 'by'):"
              " rtol 1e-12 (an order of a few float64 roundings)")
    c = fix.case("out_of_range").op("STATS_OP_FDR").word("ADJ", 0).items(1)
    c.word("X_N", 3).word("X_SI", 1).word("X_SC", 0).input64([0.1, 1.5, 0.2], 0)
    try:
        st.false_discovery_control([0.1, 1.5, 0.2])
        raise AssertionError("SciPy answered a p-value above 1")
    except ValueError as e:
        assert "between 0" in str(e)
    c.refuse("between 0 and 1")
    c = fix.case("nan_refused").op("STATS_OP_FDR").word("ADJ", 1).items(1)
    c.word("X_N", 3).word("X_SI", 1).word("X_SC", 0).input64([0.1, np.nan, 0.2], 0)
    try:
        st.false_discovery_control([0.1, np.nan, 0.2])
        raise AssertionError("SciPy answered a NaN p-value")
    except ValueError as e:
        assert "between 0" in str(e)
    c.refuse("between 0 and 1")
    return fix


def statsmodels_multipletests(p, alpha, method):
    """statsmodels 0.14 stats/multitest.py `multipletests` (is_sorted=False, returnsorted=False) for the methods
    with a closed form here, float64: (reject, corrected, alphacSidak, alphacBonf)."""
    p = np.asarray(p, float)
    m = p.size
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    sidak = 1 - (1 - alpha) ** (1.0 / m)
    bonf = alpha / m
    if method == "bonferroni":
        q = np.minimum(ps * m, 1)
        rej = ps <= bonf
    elif method == "sidak":
        q = -np.expm1(m * np.log1p(-ps))
        rej = ps <= sidak
    elif method == "holm-sidak":
        stepdown = -np.expm1(np.arange(m, 0, -1) * np.log1p(-ps))
        q = np.minimum(1, np.maximum.accumulate(stepdown))
        notreject = ps > -np.expm1(np.log1p(-alpha) / np.arange(m, 0, -1))
        nr = np.nonzero(notreject)[0]
        rej = np.ones(m, bool)
        if nr.size:
            rej[nr[0]:] = False
    elif method == "holm":
        q = np.minimum(1, np.maximum.accumulate(ps * np.arange(m, 0, -1)))
        notreject = ps > alpha / np.arange(m, 0, -1)
        nr = np.nonzero(notreject)[0]
        rej = np.ones(m, bool)
        if nr.size:
            rej[nr[0]:] = False
    elif method in ("fdr_bh", "fdr_by"):
        q = np.sort(st.false_discovery_control(p, method="bh" if method == "fdr_bh" else "by"))
        cm = 1.0 if method == "fdr_bh" else np.sum(1.0 / np.arange(1, m + 1))
        ecdf = np.arange(1, m + 1) / m
        below = ps <= ecdf * alpha / cm
        rej = np.zeros(m, bool)
        if below.any():
            rej[:np.nonzero(below)[0].max() + 1] = True
    elif method == "simes-hochberg":
        q = np.minimum(1, np.minimum.accumulate((np.arange(m, 0, -1) * ps)[::-1])[::-1])
        notreject = ps > alpha / np.arange(m, 0, -1)
        rej = np.zeros(m, bool)
        idx = np.nonzero(~notreject)[0]
        if idx.size:
            rej[:idx.max() + 1] = True
    else:
        raise ValueError(method)
    out_q = np.empty(m)
    out_r = np.empty(m, bool)
    out_q[order] = q
    out_r[order] = rej
    return out_r, out_q, sidak, bonf


def gen_multipletests():
    fix = fx("stats.multipletests", f"statsmodels 0.14 stats/multitest.py multipletests (not in the environment): fdr_bh /"
             f" fdr_by corrected values from {SCIPY} scipy.stats.false_discovery_control; bonferroni, sidak,"
             f" holm-sidak, holm and simes-hochberg as statsmodels' float64 closed forms (tools/oracle/gen_stats.py)",
             "mojolearn.stats.multipletests(pvals, alpha=a, method=m)")
    r = rng("multipletests")
    p = r.uniform(0, 1, 30) ** 4
    p[3] = p[7]
    p[0] = 0.0
    for k, method in enumerate(MT_METHODS):
        for alpha in (0.05, 0.2):
            rej, q, sidak, bonf = statsmodels_multipletests(p, alpha, method)
            c = fix.case(f"{method}_{alpha}").op("STATS_OP_MULTIPLETESTS").word("MT", k).word("IS_SORTED", 0)
            c.word("RETURNSORTED", 0).word("MAXITER", -1).float("ALPHA", alpha).items(1)
            c.word("X_N", p.size).word("X_SI", 1).word("X_SC", 0).input64(p, 0)
            c.output(rej.astype(float), 1, 0.0, 0.0).output(q, 1, 1e-12, 1e-15)
            c.output([sidak], 1, 1e-14, 0.0).output([bonf], 1, 1e-15, 0.0)
            c.why("float64 in and out: reject flags exact, corrected p-values within rtol 1e-12, the Sidak level"
                  " through the portable pow within rtol 1e-14")
    c = fix.case("out_of_range").op("STATS_OP_MULTIPLETESTS").word("MT", 0).word("IS_SORTED", 0)
    c.word("RETURNSORTED", 0).word("MAXITER", -1).float("ALPHA", 0.05).items(1)
    c.word("X_N", 2).word("X_SI", 1).word("X_SC", 0).input64([0.5, -0.1], 0)
    c.refuse("between 0 and 1")
    return fix


BUILDERS = [gen_mannwhitneyu, gen_ranksums, gen_wilcoxon, gen_ttest_ind, gen_ttest_rel, gen_ttest_1samp,
            gen_false_discovery_control, gen_multipletests]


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
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        fixtures = list(pool.map(build, BUILDERS))
    differ = write_family(FAMILY, fixtures, write)
    sys.exit(1 if differ and not write else 0)


if __name__ == "__main__":
    main()
