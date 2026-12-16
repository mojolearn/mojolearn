# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The hypothesis tests' size rules, method words and confidence intervals in the core (lane checks-a, 2026-12-09;
suite module, no `main`: checks/native_tests/parity_a_stats_check.mojo runs each check). From the old package's
bindings/mojolearn/tests/test_stats.py at e8b04101e1^ (`test_mannwhitneyu_refusals`, `test_wilcoxon`,
`test_multipletests`, `test_ttests`, `test_confidence_interval`), the parts no current check holds:
checks/native_tests/oracle_stats.mojo pins the values and the empty-sample and NaN refusals through the stored SciPy
fixtures; these are the bounds and words around them, on the core's own functions (x_prep/stats_tests_run.mojo).

    check_mwu_sizes        `st_mwu_words`: method='exact' needs C(n1 + n2, n1) below 2**62 (40 x 40 refused in the
                           core's words; 5 x 6 admitted, kmax = n1 n2 / 2 = 15); 'auto' takes the exact counts only
                           when a size is at most 8 (SciPy's rule: 5 x 6 kmax min(15, 4 * 6) = 15; 20 x 30 none);
                           'asymptotic' never; an empty sample is refused
    check_wilcoxon_sizes   `st_signed_rank_hw`: method='exact' past 60 samples refused in the core's words; the words
                           per feature max(2 (floor(n (n + 1) / 4) + 1), 14) where an exact null is asked (exact n,
                           auto n <= 50), 0 otherwise
    check_multitest_words  `st_multitest_method`: statsmodels' spellings map to their method; 'lfdr' is refused naming
                           the supported FDR methods; an unknown word is "method not recognized";
                           `st_multitest_levels`: (NaN, NaN) for no test, alphacBonf = alpha / m and
                           alphacSidak = 1 - (1 - alpha)^(1 / m) (m = 1: 1 - 0.95, word for word)
    check_trim_sizes       `st_trim_sizes`: Yuen's g = int(m * trim) for every m = 0 .. max(nx, ny); none for trim 0
    check_t_interval       `st_t_ci`: TtestResult.confidence_interval with df 10, standard error 2, estimate 1:
                           two-sided 0.95 is 1 -+ 2 t(0.975, 10), 'less' (-inf, 1 + 2 t(0.95, 10)), 'greater'
                           (1 - 2 t(0.95, 10), inf); t(0.975, 10) = 2.2281388519649385 and t(0.95, 10) =
                           1.8124611228107335 (Student's t quantiles, SciPy's stdtrit; the printed tables' 2.228 and
                           1.812), to 1e-9 relative

Every check's cases are independent units across the host cores (`check_cases`).
"""
from std.math import isnan, isinf
from checks.native_tests.testsuite_cases import check_cases, require
from x_prep.stats_tests_run import (
    st_mwu_words, st_signed_rank_hw, st_multitest_method, st_multitest_levels, st_trim_sizes, st_t_ci,
)
from x_prep.stats_tests import ST_M_ASYMPTOTIC, ST_M_EXACT, ST_M_AUTO, ST_F_FITS, ST_ALT_TWO, ST_ALT_LESS, ST_ALT_GREATER
from core.padjust_words import (
    ADJ_BONFERRONI, ADJ_SIDAK, ADJ_HOLM, ADJ_HOLM_SIDAK, ADJ_BH, ADJ_BY, MT_SIMES_HOCHBERG, MT_HOMMEL, MT_FDR_TSBH,
    MT_FDR_TSBKY, MT_FDR_GBS,
)

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _T975_10 = 2.2281388519649385
comptime _T95_10 = 1.8124611228107335


def _said(problem: Error) -> String:
    return String(problem)


def mwu_case(unit: Int) raises:
    if unit == 0:
        var text = String("")
        try:
            _ = st_mwu_words(40, 40, ST_M_EXACT, False)
        except problem:
            text = _said(problem)
        require(text.startswith("ValueError: mannwhitneyu: method='exact' counts the arrangements")
                and "these sizes (40, 40) exceed it" in text, "exact 40 x 40: '" + text + "'")
    elif unit == 1:
        var w = st_mwu_words(5, 6, ST_M_EXACT, False)
        require(w.fits == ST_F_FITS and w.kmax == 15, "exact 5 x 6: fits " + String(w.fits) + " kmax "
                + String(w.kmax))
    elif unit == 2:
        var w = st_mwu_words(5, 6, ST_M_AUTO, False)
        require(w.fits == ST_F_FITS and w.kmax == 15, "auto 5 x 6: kmax " + String(w.kmax) + ", want 15")
    elif unit == 3:
        var w = st_mwu_words(20, 30, ST_M_AUTO, False)
        require(w.fits == ST_F_FITS and w.kmax == -1, "auto 20 x 30: kmax " + String(w.kmax) + ", want -1")
    elif unit == 4:
        var w = st_mwu_words(5, 6, ST_M_ASYMPTOTIC, False)
        require(w.kmax == -1, "asymptotic 5 x 6: kmax " + String(w.kmax) + ", want -1")
    else:
        var text = String("")
        try:
            _ = st_mwu_words(0, 3, ST_M_AUTO, False)
        except problem:
            text = _said(problem)
        require(text == "ValueError: mannwhitneyu: `x` and `y` must be of nonzero size.", "empty x: '" + text + "'")


def check_mwu_sizes() raises:
    check_cases("parity_a_stats mannwhitneyu sizes", 6, mwu_case)


def wilcoxon_case(unit: Int) raises:
    if unit == 0:
        var text = String("")
        try:
            _ = st_signed_rank_hw(61, ST_M_EXACT, False)
        except problem:
            text = _said(problem)
        require(text.startswith("ValueError: wilcoxon: method='exact'") and "at most 60 samples; got 61" in text,
                "exact 61: '" + text + "'")
        return
    # (n, method, want): exact 60: floor(1830 / 2) = 915, 2 * 916; auto 10: floor(55 / 2) = 27, 2 * 28;
    # exact 4: floor(10 / 2) = 5, max(12, 14); auto 51 asks no exact null; asymptotic none
    var ns: List[Int] = [60, 10, 4, 51, 10]
    var methods: List[Int] = [ST_M_EXACT, ST_M_AUTO, ST_M_EXACT, ST_M_AUTO, ST_M_ASYMPTOTIC]
    var wants: List[Int] = [1832, 56, 14, 0, 0]
    var k = unit - 1
    var got = st_signed_rank_hw(ns[k], methods[k], False)
    require(got == wants[k], "n " + String(ns[k]) + " method " + String(methods[k]) + ": " + String(got)
            + " words, want " + String(wants[k]))


def check_wilcoxon_sizes() raises:
    check_cases("parity_a_stats wilcoxon sizes", 6, wilcoxon_case)


def multitest_case(unit: Int) raises:
    if unit == 0:
        var words: List[String] = ["b", "bonf", "bonferroni", "s", "sidak", "hs", "holm-sidak", "h", "holm", "fdr_bh",
                                   "fdr_i", "fdr_p", "fdri", "fdrp", "fdr_by", "fdr_n", "fdr_c", "fdrn", "fdrcorr",
                                   "sh", "simes-hochberg", "ho", "hommel", "fdr_tsbh", "fdr_2sbh", "fdr_tsbky",
                                   "fdr_2sbky", "fdr_twostage", "fdr_gbs"]
        var codes: List[Int] = [ADJ_BONFERRONI, ADJ_BONFERRONI, ADJ_BONFERRONI, ADJ_SIDAK, ADJ_SIDAK, ADJ_HOLM_SIDAK,
                                ADJ_HOLM_SIDAK, ADJ_HOLM, ADJ_HOLM, ADJ_BH, ADJ_BH, ADJ_BH, ADJ_BH, ADJ_BH, ADJ_BY,
                                ADJ_BY, ADJ_BY, ADJ_BY, ADJ_BY, MT_SIMES_HOCHBERG, MT_SIMES_HOCHBERG, MT_HOMMEL,
                                MT_HOMMEL, MT_FDR_TSBH, MT_FDR_TSBH, MT_FDR_TSBKY, MT_FDR_TSBKY, MT_FDR_TSBKY,
                                MT_FDR_GBS]
        for i in range(len(words)):  # small-loop(statsmodels' 29 spellings)
            var got = st_multitest_method(words[i])
            require(got == codes[i], "'" + words[i] + "' maps to " + String(got) + ", want " + String(codes[i]))
    elif unit == 1:
        var text = String("")
        try:
            _ = st_multitest_method(String("lfdr"))
        except problem:
            text = _said(problem)
        require(text.startswith("ValueError: multipletests: method 'lfdr'") and "is not supported" in text,
                "lfdr: '" + text + "'")
    elif unit == 2:
        var text = String("")
        try:
            _ = st_multitest_method(String("fdr_xx"))
        except problem:
            text = _said(problem)
        require(text == "ValueError: multipletests: method not recognized", "unknown method: '" + text + "'")
    else:
        var none = st_multitest_levels(0.05, 0)
        require(isnan(none[0]) and isnan(none[1]), "no test: the levels are not (NaN, NaN)")
        var four = st_multitest_levels(0.05, 4)
        require(four[1] == 0.05 / 4.0, "alphacBonf of 4 tests: " + String(four[1]))
        var one = st_multitest_levels(0.05, 1)
        # statsmodels' float64 1 - 0.95 (0.050000000000000044), at run time: the literal `1.0 - 0.95` folds exactly
        # to 0.05 before it is rounded
        var alpha = Float64(0.05)
        require(one[0] == Float64(1.0) - (Float64(1.0) - alpha) and one[1] == alpha, "one test: alphacSidak " + String(one[0])
                + ", alphacBonf " + String(one[1]))


def check_multitest_words() raises:
    check_cases("parity_a_stats multipletests words", 4, multitest_case)


def check_trim_sizes() raises:
    var g = st_trim_sizes(3, 5, 0.25)
    var want: List[Int] = [0, 0, 0, 0, 1, 1]
    require(len(g) == len(want), "trim 0.25 over sizes 0 .. 5: " + String(len(g)) + " counts")
    for m in range(len(want)):  # small-loop(six sizes)
        require(g[m] == want[m], "trim 0.25, size " + String(m) + ": g " + String(g[m]) + ", want " + String(want[m]))
    require(len(st_trim_sizes(3, 5, 0.0)) == 0, "trim 0 gave trimmed counts")


def _near(got: Float64, want: Float64) -> Bool:
    return abs(got - want) <= 1e-9 * abs(want)


def t_ci_case(unit: Int) raises:
    var df: List[Float64] = [10.0]
    var se: List[Float64] = [2.0]
    var est: List[Float64] = [1.0]
    var bounds = List[Float64](length=2, fill=0.0)
    var alt = ST_ALT_TWO if unit == 0 else (ST_ALT_LESS if unit == 1 else ST_ALT_GREATER)
    st_t_ci(_F64P(unsafe_from_address=Int(df.unsafe_ptr())), _F64P(unsafe_from_address=Int(se.unsafe_ptr())),
            _F64P(unsafe_from_address=Int(est.unsafe_ptr())), 1, alt, 0.95,
            _F64P(unsafe_from_address=Int(bounds.unsafe_ptr())))
    _ = len(df)  # read through their addresses above
    _ = len(se)
    _ = len(est)
    var lo = bounds[0]
    var hi = bounds[1]
    if unit == 0:
        require(_near(lo, 1.0 - 2.0 * _T975_10) and _near(hi, 1.0 + 2.0 * _T975_10),
                "two-sided 0.95: (" + String(lo) + ", " + String(hi) + ")")
    elif unit == 1:
        require(isinf(lo) and lo < 0.0 and _near(hi, 1.0 + 2.0 * _T95_10), "less 0.95: (" + String(lo) + ", "
                + String(hi) + ")")
    else:
        require(_near(lo, 1.0 - 2.0 * _T95_10) and isinf(hi) and hi > 0.0, "greater 0.95: (" + String(lo) + ", "
                + String(hi) + ")")


def check_t_interval() raises:
    check_cases("parity_a_stats t interval", 3, t_ci_case)


def run_checks() raises:
    check_mwu_sizes()
    check_wilcoxon_sizes()
    check_multitest_words()
    check_trim_sizes()
    check_t_interval()
