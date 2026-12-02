# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE STATISTICS FAMILY'S LANES (release family `stats`; lanes stats-kit-1 and stats-kit-2, 2026-11-29; RECORD OWED).
#
# mojolearn.mannwhitneyu / ranksums / wilcoxon (fn-stats-rank), ttest_ind / ttest_rel / ttest_1samp
# (fn-stats-ttest), false_discovery_control / multipletests (fn-stats-fdr): one x_prep program each
# (x_prep/stats_tests.mojo on rank_genes_groups' kernels) through the statistics host binding `_mojolearn_x_stats_host`,
# which evaluates the float64 p-values (core/tails64.mojo); the corrections are the x_prep image's SC_OP_PADJUST /
# SC_OP_MULTITEST (core/padjust_words.mojo; fn-stats-fdr is two-sided since lane gpu-owed, 2026-12-02). tools/identity_break.py executes this file in its own
# namespace after functions.py, whose `_functions_*` helpers it calls at run time. Fixtures are generated from
# the hashed stream (`_hw`), rounded in float64 before the one float32 cast where ties are wanted, so every box
# gets the same input words; each lane runs in well under a second per cell.


def _functions_stats_sample(shape, tag, lo, hi, tenths=True):
    """float32 values of the hashed stream in [lo, hi); `tenths`: rounded to tenths in float64 first (ties and
    zeros), then one cast."""
    v = np.asarray(_hw(shape, tag, lo, hi), dtype=np.float64)
    if tenths:
        v = np.round(v, 1)
    return np.ascontiguousarray(v.astype(np.float32))


def _functions_stats_test(r, *names):
    """The digest of a test result's named attributes, in the order given."""
    out = []
    for name in names:  # glue: a result's attribute names, in order
        out.append(getattr(r, name))
    return _functions_d(*out)


@lane("fn-stats-rank")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.mannwhitneyu, ranksums and wilcoxon (lane stats-kit-1, 2026-11-29; RECORD OWED): 300 x 6 and
    240 x 6 samples in tenths (tied ranks) for the asymptotic tests, every alternative, with and without the
    continuity correction, along either axis, with NaNs propagated and omitted; 6 x 3 and 7 x 3 untied samples
    for the exact U counts ('exact' and 'auto'); 200 x 5 differences in tenths (zeros and ties) under each zero
    method; 12 x 4 untied differences (the exact signed-rank counts) and 10 x 4 tied ones (the sign-flip
    enumeration of 'auto'); a paired call."""
    x = _functions_stats_sample((300, 6), "fn-stats-rank:x", 0.0, 4.0)
    y = _functions_stats_sample((240, 6), "fn-stats-rank:y", 0.4, 4.4)
    xn = x.copy()
    xn[::37, 2] = np.float32(np.nan)
    xs = _functions_stats_sample((6, 3), "fn-stats-rank:xs", 0.0, 10.0, tenths=False)
    ys = _functions_stats_sample((7, 3), "fn-stats-rank:ys", 1.0, 11.0, tenths=False)
    da = _functions_stats_sample((200, 5), "fn-stats-rank:da", -2.0, 2.4)
    dan = da.copy()
    dan[5::41, 1] = np.float32(np.nan)
    db = _functions_stats_sample((12, 4), "fn-stats-rank:db", -4.0, 6.0, tenths=False)
    dc = _functions_stats_sample((10, 4), "fn-stats-rank:dc", -1.0, 1.4)
    sp = ("statistic", "pvalue")
    spz = ("statistic", "pvalue", "zstatistic")
    # lane devices-gaps-a: long samples of one or two features, the sample route (bindings/stats_tests_run.mojo
    # `st_par_chunk`: under 1024 features and at least 4096 pooled samples); the two-feature pair along axis 1
    # takes the copy before the sort
    xl = _functions_stats_sample((5000,), "fn-stats-rank:xl", 0.0, 4.0)
    yl = _functions_stats_sample((4200,), "fn-stats-rank:yl", 0.4, 4.4)
    xln = xl.copy()
    xln[7::53] = np.float32(np.nan)
    x2 = _functions_stats_sample((2, 2600), "fn-stats-rank:x2", 0.0, 4.0)
    y2 = _functions_stats_sample((2, 2300), "fn-stats-rank:y2", 0.3, 4.3)
    dl = _functions_stats_sample((4500,), "fn-stats-rank:dl", -2.0, 2.4)
    el = _functions_stats_sample((4500,), "fn-stats-rank:el", -2.2, 2.2)
    dln = dl.copy()
    dln[3::61] = np.float32(np.nan)
    return _functions_resident(ml, "mannwhitneyu", lambda p: dict(
        mwu_long=_functions_stats_test(ml.mannwhitneyu(xl, yl), *sp),
        mwu_long_omit=_functions_stats_test(ml.mannwhitneyu(xln, yl, nan_policy="omit", alternative="less"), *sp),
        mwu_long_axis1=_functions_stats_test(ml.mannwhitneyu(x2, y2, axis=1, method="asymptotic"), *spz),
        rs_long=_functions_stats_test(ml.ranksums(xl, yl, alternative="greater"), *sp),
        w_long=_functions_stats_test(ml.wilcoxon(dl), *sp),
        w_long_pratt=_functions_stats_test(ml.wilcoxon(dl, zero_method="pratt", method="asymptotic"), *spz),
        w_long_zsplit=_functions_stats_test(ml.wilcoxon(dl, zero_method="zsplit", correction=True,
                                                        method="asymptotic"), *spz),
        w_long_pair=_functions_stats_test(ml.wilcoxon(dl, el, alternative="greater"), *sp),
        w_long_omit=_functions_stats_test(ml.wilcoxon(dln, nan_policy="omit"), *sp),
        mwu=_functions_stats_test(ml.mannwhitneyu(x, y), *sp),
        mwu_less=_functions_stats_test(ml.mannwhitneyu(x, y, use_continuity=False, alternative="less",
                                                       method="asymptotic"), *spz),
        mwu_greater=_functions_stats_test(ml.mannwhitneyu(x, y, alternative="greater", method="asymptotic"), *spz),
        mwu_exact=_functions_stats_test(ml.mannwhitneyu(xs, ys, method="exact"), *sp),
        mwu_auto=_functions_stats_test(ml.mannwhitneyu(xs, ys, alternative="less"), *sp),
        mwu_axis1=_functions_stats_test(ml.mannwhitneyu(np.ascontiguousarray(x.T), np.ascontiguousarray(y.T),
                                                        axis=1), *sp),
        mwu_nan=_functions_stats_test(ml.mannwhitneyu(xn, y), *sp),
        mwu_omit=_functions_stats_test(ml.mannwhitneyu(xn, y, nan_policy="omit"), *sp),
        rs=_functions_stats_test(ml.ranksums(x, y), *sp),
        rs_greater=_functions_stats_test(ml.ranksums(x, y, alternative="greater"), *sp),
        w=_functions_stats_test(ml.wilcoxon(da), *sp),
        w_pratt=_functions_stats_test(ml.wilcoxon(da, zero_method="pratt", correction=True, method="asymptotic"),
                                      *spz),
        w_zsplit=_functions_stats_test(ml.wilcoxon(da, zero_method="zsplit", alternative="less",
                                                   method="asymptotic"), *spz),
        w_pair=_functions_stats_test(ml.wilcoxon(da[:100], da[100:], alternative="greater"), *sp),
        w_exact=_functions_stats_test(ml.wilcoxon(db), *sp),
        w_exact_less=_functions_stats_test(ml.wilcoxon(db, alternative="less", method="exact"), *sp),
        w_perm=_functions_stats_test(ml.wilcoxon(dc), *sp),
        w_omit=_functions_stats_test(ml.wilcoxon(dan, nan_policy="omit"), *sp),
        w_flat=_functions_stats_test(ml.wilcoxon(da, axis=None), *sp),
        # lane stats-resample-1 (RECORD OWED): the PermutationMethod nulls, enumerated (C(13, 6) = 1716 splits, 2^10
        # sign flips) and sampled (a few hundred resamples), per-feature route and sample route
        mwu_perm=_functions_stats_test(ml.mannwhitneyu(xs, ys, method=ml.PermutationMethod()), *sp),
        mwu_perm_sampled=_functions_stats_test(ml.mannwhitneyu(
            x[:40], y[:30], alternative="less", method=ml.PermutationMethod(n_resamples=499, rng=7)), *sp),
        mwu_perm_omit=_functions_stats_test(ml.mannwhitneyu(
            xn[:80], y[:60], nan_policy="omit", method=ml.PermutationMethod(n_resamples=199, rng=3)), *sp),
        mwu_perm_long=_functions_stats_test(ml.mannwhitneyu(
            xl, yl, method=ml.PermutationMethod(n_resamples=49, rng=2)), *sp),
        w_perm_method=_functions_stats_test(ml.wilcoxon(dc, method=ml.PermutationMethod()), *sp),
        w_perm_sampled=_functions_stats_test(ml.wilcoxon(
            da[:60], zero_method="zsplit", method=ml.PermutationMethod(n_resamples=499, rng=1)), *sp),
        w_perm_long=_functions_stats_test(ml.wilcoxon(
            dl, alternative="greater", method=ml.PermutationMethod(n_resamples=99, rng=2)), *sp)), form="scalar")


@lane("fn-stats-ttest")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.ttest_ind, ttest_rel and ttest_1samp (lane stats-kit-1, 2026-11-29; RECORD OWED): 400 x 6 and
    350 x 6 continuous samples; Student's and Welch's tests, Yuen's trimmed test at 0.2 (Student) and 0.1
    (Welch), every alternative, along either axis, NaNs propagated and omitted; the paired test of the first
    300 rows; the one-sample test against one popmean and against one per feature. Each part digests the
    statistic, p-value, degrees of freedom, standard error and estimate."""
    a = _functions_stats_sample((400, 6), "fn-stats-ttest:a", -1.0, 1.5, tenths=False)
    b = _functions_stats_sample((350, 6), "fn-stats-ttest:b", -1.2, 1.1, tenths=False)
    an = a.copy()
    an[3::29, 4] = np.float32(np.nan)
    pops = np.ascontiguousarray(np.linspace(-0.5, 0.75, 6).astype(np.float32))
    tp = ("statistic", "pvalue", "df", "standard_error", "estimate")
    # lane devices-gaps-a: long samples of one feature (the sample route, bindings/stats_tests_run.mojo
    # `st_par_chunk`) and a two-feature pair along axis 1 (the copy before Yuen's sort)
    al = _functions_stats_sample((5000,), "fn-stats-ttest:al", -1.0, 1.5, tenths=False)
    bl = _functions_stats_sample((4500,), "fn-stats-ttest:bl", -1.2, 1.1, tenths=False)
    aln = al.copy()
    aln[5::47] = np.float32(np.nan)
    a2 = _functions_stats_sample((2, 2600), "fn-stats-ttest:a2", -1.0, 1.5, tenths=False)
    b2 = _functions_stats_sample((2, 2400), "fn-stats-ttest:b2", -1.2, 1.1, tenths=False)
    return _functions_resident(ml, "ttest_ind", lambda p: dict(
        long_student=_functions_stats_test(ml.ttest_ind(al, bl), *tp),
        long_welch_omit=_functions_stats_test(ml.ttest_ind(aln, bl, equal_var=False, nan_policy="omit"), *tp),
        long_trim=_functions_stats_test(ml.ttest_ind(al, bl, trim=0.2), *tp),
        long_trim_axis1=_functions_stats_test(ml.ttest_ind(a2, b2, axis=1, trim=0.1, equal_var=False), *tp),
        long_rel=_functions_stats_test(ml.ttest_rel(al[:4500], bl, alternative="less"), *tp),
        long_one=_functions_stats_test(ml.ttest_1samp(aln, 0.25, nan_policy="omit"), *tp),
        student=_functions_stats_test(ml.ttest_ind(a, b), *tp),
        welch=_functions_stats_test(ml.ttest_ind(a, b, equal_var=False, alternative="greater"), *tp),
        trim=_functions_stats_test(ml.ttest_ind(a, b, trim=0.2), *tp),
        trim_welch=_functions_stats_test(ml.ttest_ind(a, b, trim=0.1, equal_var=False, alternative="less"), *tp),
        axis1=_functions_stats_test(ml.ttest_ind(np.ascontiguousarray(a.T), np.ascontiguousarray(b.T), axis=1),
                                    *tp),
        nan=_functions_stats_test(ml.ttest_ind(an, b), *tp),
        omit=_functions_stats_test(ml.ttest_ind(an, b, nan_policy="omit", equal_var=False), *tp),
        rel=_functions_stats_test(ml.ttest_rel(a[:300], b[:300]), *tp),
        rel_less=_functions_stats_test(ml.ttest_rel(a[:300], b[:300], alternative="less"), *tp),
        one=_functions_stats_test(ml.ttest_1samp(a, 0.25), *tp),
        one_vec=_functions_stats_test(ml.ttest_1samp(a, pops, alternative="greater"), *tp),
        one_omit=_functions_stats_test(ml.ttest_1samp(an, 0.0, nan_policy="omit"), *tp),
        # lane stats-kit-2: the confidence intervals (Student's quantile), two-sided and one-sided
        ci=_functions_d(*ml.ttest_ind(a, b).confidence_interval()),
        ci_less=_functions_d(*ml.ttest_rel(a[:300], b[:300], alternative="less").confidence_interval(0.9)),
        # lane stats-resample-1 (RECORD OWED): the PermutationMethod and MonteCarloMethod nulls (enumerated
        # C(9, 4) = 126 splits; sampled; Yuen's; the sample route)
        perm_exact=_functions_stats_test(ml.ttest_ind(a[:5], b[:4], method=ml.PermutationMethod()), *tp),
        perm=_functions_stats_test(ml.ttest_ind(
            a[:40], b[:35], method=ml.PermutationMethod(n_resamples=499, rng=4)), *tp),
        perm_welch_trim=_functions_stats_test(ml.ttest_ind(
            a[:40], b[:35], equal_var=False, trim=0.2, alternative="greater",
            method=ml.PermutationMethod(n_resamples=199, rng=5)), *tp),
        perm_omit=_functions_stats_test(ml.ttest_ind(
            an[:90], b[:60], nan_policy="omit", method=ml.PermutationMethod(n_resamples=199, rng=9)), *tp),
        mc=_functions_stats_test(ml.ttest_ind(a[:40], b[:35], method=ml.MonteCarloMethod(n_resamples=499, rng=6)),
                                 *tp),
        mc_trim=_functions_stats_test(ml.ttest_ind(
            a[:20], b[:15], trim=0.1, alternative="less", method=ml.MonteCarloMethod(n_resamples=199, rng=8)), *tp),
        perm_long=_functions_stats_test(ml.ttest_ind(
            al, bl, method=ml.PermutationMethod(n_resamples=19, rng=1)), *tp)),
        form="scalar")


@lane("fn-stats-fdr")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.false_discovery_control and multipletests (lane stats-kit-1, 2026-11-29; RECORD OWED): 2500 x 4
    float64 p-values (cubes of the hashed stream, so many are small, a fifth rounded to three decimals, so values tie;
    more than one block of the blocked running minimum and maximum); Benjamini-Hochberg along axis 0,
    Benjamini-Yekutieli along axis 1 (many sets: one set per thread) and over all values; every multipletests method
    at alpha 0.1 (lane gpu-owed, 2026-12-02: simes-hochberg, hommel, the two-stage and gbs methods joined, so every
    unit of core/padjust_words.mojo runs on both sides), the sorted input and the sorted output forms, and five methods on
    one set of more than two blocks (lane gpu-owed-2)."""
    # the cube as two IEEE multiplies (lane diverge-recipes-1, 2026-12-01; was `** 3`, which NumPy hands to the
    # platform's pow(): its words differ between macOS arm64 and Linux x86, so every part of this host-only lane
    # differed between the arm64 and the x86 CPU column, sides-diverge-1). Bits change (RECORD OWED).
    v = np.asarray(_hw((2500, 4), "fn-stats-fdr:p", 0.0, 1.0), dtype=np.float64)
    u = (v * v) * v
    u[::5] = np.round(u[::5], 3)
    ps = np.ascontiguousarray(u)  # lane stats-kit-2: float64 p-values, as the corrections admit them
    col = np.ascontiguousarray(ps[:, 0])
    srt = np.ascontiguousarray(np.sort(ps[:, 1]))
    parts = {}
    for method in ("bonferroni", "sidak", "holm", "hs", "fdr_bh", "fdr_by", "sh", "hommel", "fdr_tsbh", "fdr_tsbky",
                   "fdr_gbs"):  # glue: the methods, in order
        parts["mt_" + method] = lambda method=method: _functions_d(ml.multipletests(col, alpha=0.1, method=method))
    # lane gpu-owed-2 (2026-12-02): one set longer than two blocks of core/padjust_words.mojo PJ_CHUNK (16384), so
    # multipletests' blocked running extrema and blocked step decisions cross block boundaries on both sides
    w = np.asarray(_hw((2 * 16384 + 1000,), "fn-stats-fdr:wide", 0.0, 1.0), dtype=np.float64)
    wide = np.ascontiguousarray((w * w) * w)
    for method in ("holm", "fdr_bh", "sh", "fdr_tsbky", "fdr_gbs"):  # glue: the methods of the wide set, in order
        parts["mt_wide_" + method] = lambda method=method: _functions_d(ml.multipletests(wide, alpha=0.1,
                                                                                         method=method))
    return _functions_resident(ml, "false_discovery_control", lambda p: dict(
        bh=_functions_d(ml.false_discovery_control(ps)),
        by_axis1=_functions_d(ml.false_discovery_control(ps, axis=1, method="by")),
        flat=_functions_d(ml.false_discovery_control(ps, axis=None)),
        mt_sorted=_functions_d(ml.multipletests(srt, method="fdr_bh", is_sorted=True)),
        mt_returnsorted=_functions_d(ml.multipletests(col, method="holm", returnsorted=True)),
        **{k: f() for k, f in parts.items()}), form="scalar")  # glue: the per-method parts


# lane gpu-owed (2026-12-02): the one-sided record is removed; the corrections run on the GPU set (SC_OP_PADJUST,
# SC_OP_MULTITEST) and both sides are recorded and must agree.
_batch_decl(_FUNCTIONS_BATCH_NA, "fn-stats-rank", "fn-stats-ttest", "fn-stats-fdr")
