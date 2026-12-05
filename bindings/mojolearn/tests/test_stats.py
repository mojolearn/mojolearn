# SPDX-License-Identifier: Apache-2.0
"""mojolearn.mannwhitneyu, ranksums, wilcoxon, ttest_ind, ttest_rel, ttest_1samp, false_discovery_control and
multipletests at the Python API boundary (lane stats-kit-1, 2026-11-29): admission and refusals, axis, keepdims and
nan_policy, the result objects returned. The expected values are SciPy's documented examples and hand-computed
cases (the same as checks/native_tests/x_prep_stats_tests_check.mojo, which checks the kernels); the statistics are
float32 and the p-values float64 (lane stats-kit-2), so the tolerances of the statistics are float32's."""
import math

import numpy as np
import pytest

import mojolearn

MALES = [19, 22, 16, 29, 24]
FEMALES = [20, 11, 17, 12]
D15 = [6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75]
PS = [0.01, 0.04, 0.03, 0.2]


def test_mannwhitneyu_result_object():
    res = mojolearn.mannwhitneyu(MALES, FEMALES, method="exact")
    assert type(res).__name__ == "MannwhitneyuResult"
    assert isinstance(res.statistic, float) and isinstance(res.pvalue, float)
    u, p = res
    assert u == 17.0 and res[0] == 17.0 and len(res) == 2
    assert math.isclose(p, 1 / 9, rel_tol=1e-6)
    assert not hasattr(res, "zstatistic")
    asy = mojolearn.mannwhitneyu(MALES, FEMALES, method="asymptotic")
    assert math.isclose(asy.pvalue, 0.11134688653314041, rel_tol=2e-5)
    assert hasattr(asy, "zstatistic")
    nocc = mojolearn.mannwhitneyu(MALES, FEMALES, use_continuity=False, method="asymptotic")
    assert math.isclose(nocc.pvalue, 0.0864107329737, rel_tol=2e-5)
    less = mojolearn.mannwhitneyu(FEMALES, MALES, alternative="less", method="exact")
    assert less.statistic == 3.0 and math.isclose(less.pvalue, 1 / 18, rel_tol=1e-6)


def test_mannwhitneyu_refusals():
    with pytest.raises(ValueError, match="alternative"):
        mojolearn.mannwhitneyu(MALES, FEMALES, alternative="bigger")
    with pytest.raises(ValueError, match="method"):
        mojolearn.mannwhitneyu(MALES, FEMALES, method="permutation")
    with pytest.raises(ValueError, match="method"):
        mojolearn.mannwhitneyu(MALES, FEMALES, method=object())
    with pytest.raises(ValueError, match="use_continuity"):
        mojolearn.mannwhitneyu(MALES, FEMALES, use_continuity="yes")
    with pytest.raises(ValueError):  # an empty sample (the admission or SciPy's "nonzero size" refusal)
        mojolearn.mannwhitneyu([], FEMALES)
    with pytest.raises(ValueError, match="2\\*\\*62"):
        mojolearn.mannwhitneyu(np.arange(40.0), np.arange(40.0) + 0.5, method="exact")
    with pytest.raises(ValueError, match="same shape"):
        mojolearn.mannwhitneyu(np.ones((5, 3)), np.ones((4, 2)))


def test_batched_axis_keepdims():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 4)).astype(np.float32)
    y = rng.normal(size=(25, 4)).astype(np.float32)
    res = mojolearn.mannwhitneyu(x, y)
    # lane stats-kit-2: float64 results, as SciPy's
    assert np.asarray(res.statistic).shape == (4,) and np.asarray(res.pvalue).dtype == np.float64
    assert np.asarray(res.statistic).dtype == np.float64
    by_rows = mojolearn.mannwhitneyu(np.ascontiguousarray(x.T), np.ascontiguousarray(y.T), axis=1)
    np.testing.assert_array_equal(np.asarray(by_rows.statistic), np.asarray(res.statistic))
    np.testing.assert_array_equal(np.asarray(by_rows.pvalue), np.asarray(res.pvalue))
    kept = mojolearn.mannwhitneyu(x, y, keepdims=True)
    assert np.asarray(kept.pvalue).shape == (1, 4)
    one = mojolearn.mannwhitneyu(x[:, 1], y[:, 1])
    assert isinstance(one.pvalue, float) and one.pvalue == float(np.asarray(res.pvalue)[1])
    flat = mojolearn.mannwhitneyu(x, y, axis=None)
    assert isinstance(flat.statistic, float)


def test_nan_policy():
    x = np.array([19, np.nan, 22, 16, 29, 24], dtype=np.float32)
    prop = mojolearn.mannwhitneyu(x, FEMALES)
    assert math.isnan(prop.statistic) and math.isnan(prop.pvalue)
    omit = mojolearn.mannwhitneyu(x, FEMALES, nan_policy="omit", method="exact")
    assert omit.statistic == 17.0
    with pytest.raises(ValueError, match="nan"):
        mojolearn.mannwhitneyu(x, FEMALES, nan_policy="raise")
    with pytest.raises(ValueError, match="nan_policy"):
        mojolearn.ttest_ind(x, FEMALES, nan_policy="ignore")


def test_ranksums():
    res = mojolearn.ranksums(MALES, FEMALES)
    assert type(res).__name__ == "RanksumsResult" and not hasattr(res, "zstatistic")
    assert math.isclose(res.statistic, 1.7146428199482247, rel_tol=2e-6)
    assert math.isclose(res.pvalue, 0.0864107329737, rel_tol=2e-5)


def test_wilcoxon():
    res = mojolearn.wilcoxon(D15)
    assert type(res).__name__ == "WilcoxonResult"
    assert res.statistic == 24.0 and math.isclose(res.pvalue, 0.041259765625, rel_tol=1e-6)
    greater = mojolearn.wilcoxon(D15, alternative="greater")
    assert greater.statistic == 96.0 and math.isclose(greater.pvalue, 0.0206298828125, rel_tol=1e-6)
    asy = mojolearn.wilcoxon(D15, method="asymptotic")
    assert math.isclose(asy.zstatistic, -2.0446665, rel_tol=2e-6)
    paired = mojolearn.wilcoxon(np.array(D15) + 100.0, np.full(15, 100.0))
    assert paired.statistic == 24.0
    zeros = [0, 0, 1, -2, 3, 4, -5, 6]
    assert mojolearn.wilcoxon(zeros, zero_method="pratt", alternative="greater").statistic == 22.0
    assert mojolearn.wilcoxon(zeros, zero_method="zsplit", alternative="greater").statistic == 23.5
    assert math.isclose(mojolearn.wilcoxon(zeros).pvalue, 0.5625, rel_tol=1e-6)
    with pytest.raises(ValueError, match="zero_method"):
        mojolearn.wilcoxon(D15, zero_method="drop")
    with pytest.raises(ValueError, match="same length"):
        mojolearn.wilcoxon([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="60"):
        mojolearn.wilcoxon(np.arange(1.0, 70.0), method="exact")


def test_ttests():
    res = mojolearn.ttest_ind(FEMALES, MALES, alternative="less")
    assert type(res).__name__ == "TtestResult"
    t, p = res
    assert math.isclose(t, -2.239334696520584, rel_tol=2e-6)
    assert math.isclose(p, 0.030068441095757924, rel_tol=2e-4)
    assert res.df == 7.0 and res.estimate == -7.0
    welch = mojolearn.ttest_ind(FEMALES, MALES, equal_var=False)
    assert math.isclose(welch.df, 6.9288375, rel_tol=1e-5)
    a = (56, 128.6, 12, 123.8, 64.34, 78, 763.3)
    b = (1.1, 2.9, 4.2)
    yuen = mojolearn.ttest_ind(a, b, trim=0.2)
    assert math.isclose(yuen.statistic, 3.4463884028073513, rel_tol=1e-4) and yuen.df == 6.0
    one = mojolearn.ttest_1samp([5.1, 4.9, 5.6, 5.8, 6.0], 5.0)
    assert math.isclose(one.statistic, 2.3040755, rel_tol=1e-5) and one.df == 4.0
    rel = mojolearn.ttest_rel([5.0, 6.0, 7.0, 9.0], [4.0, 6.5, 5.0, 7.0])
    assert math.isclose(rel.statistic, 1.9044331, rel_tol=1e-5) and rel.df == 3.0
    x = np.random.default_rng(1).normal(size=(20, 3)).astype(np.float32)
    vec = mojolearn.ttest_1samp(x, np.array([0.0, 0.5, -0.5], dtype=np.float32))
    assert np.asarray(vec.statistic).shape == (3,)
    with pytest.raises(ValueError, match="trim"):
        mojolearn.ttest_ind(a, b, trim=0.5)
    with pytest.raises(ValueError, match="method"):
        mojolearn.ttest_ind(a, b, method=object())
    with pytest.raises(ValueError, match="popmean"):
        mojolearn.ttest_1samp(x, [0.0, 1.0])


def test_false_discovery_control():
    bh = np.asarray(mojolearn.false_discovery_control(PS))
    np.testing.assert_allclose(bh, [0.04, 0.16 / 3, 0.16 / 3, 0.2], rtol=2e-6)
    by = np.asarray(mojolearn.false_discovery_control(PS, method="by"))
    np.testing.assert_allclose(by, np.minimum(1.0, bh * 25.0 / 12.0), rtol=2e-6)
    m = np.array([PS, PS[::-1]], dtype=np.float32)
    rows = np.asarray(mojolearn.false_discovery_control(m, axis=1))
    cols = np.asarray(mojolearn.false_discovery_control(np.ascontiguousarray(m.T), axis=0))
    assert rows.shape == (2, 4) and cols.shape == (4, 2)
    np.testing.assert_array_equal(rows, cols.T)
    assert np.asarray(mojolearn.false_discovery_control(m, axis=None)).shape == (8,)
    with pytest.raises(ValueError, match="between 0 and 1"):
        mojolearn.false_discovery_control([0.1, 1.5])
    with pytest.raises(ValueError, match="between 0 and 1"):
        mojolearn.false_discovery_control([0.1, float("nan")])
    with pytest.raises(ValueError, match="method"):
        mojolearn.false_discovery_control(PS, method="holm")


def test_multipletests():
    reject, corrected, sidak, bonf = mojolearn.multipletests(PS, method="holm")
    np.testing.assert_allclose(np.asarray(corrected), [0.04, 0.09, 0.09, 0.2], rtol=2e-6)
    np.testing.assert_array_equal(np.asarray(reject), [1, 0, 0, 0])
    assert math.isclose(bonf, 0.0125) and math.isclose(sidak, 1 - 0.95 ** 0.25)
    _, hs, _, _ = mojolearn.multipletests(PS)  # the default 'hs'
    np.testing.assert_allclose(np.asarray(hs), [0.03940399, 0.087327, 0.087327, 0.2], rtol=1e-5)
    _, bf, _, _ = mojolearn.multipletests(PS, method="bonferroni")
    np.testing.assert_allclose(np.asarray(bf), [0.04, 0.16, 0.12, 0.8], rtol=2e-6)
    _, srt, _, _ = mojolearn.multipletests(PS, method="fdr_bh", returnsorted=True)
    np.testing.assert_allclose(np.asarray(srt), [0.04, 0.16 / 3, 0.16 / 3, 0.2], rtol=2e-6)
    assert np.asarray(reject).dtype == np.bool_  # statsmodels' bool reject (NumPy is imported here)
    # hommel, hand-computed from statsmodels' loop (multitest.py:259-267) on the sorted [0.01, 0.03, 0.04, 0.2]
    rej_ho, ho, _, _ = mojolearn.multipletests(PS, method="hommel")
    np.testing.assert_allclose(np.asarray(ho), [0.04, 0.08, 0.06, 0.2], rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(rej_ho), [True, False, False, False])
    # simes-hochberg: running minimum from the top of k p, step-up on p <= alpha / k
    rej_sh, sh, _, _ = mojolearn.multipletests(PS, method="sh")
    np.testing.assert_allclose(np.asarray(sh), [0.04, 0.08, 0.08, 0.2], rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(rej_sh), [True, False, False, False])
    for method in ("fdr_tsbh", "fdr_tsbky", "fdr_gbs"):
        r, c, _, _ = mojolearn.multipletests(PS, method=method)
        assert np.asarray(c).shape == (4,) and np.asarray(r).shape == (4,)
    with pytest.raises(ValueError, match="not supported"):
        mojolearn.multipletests(PS, method="lfdr")
    empty = mojolearn.multipletests([], method="holm")
    assert np.asarray(empty[0]).shape == (0,) and math.isnan(empty[2]) and math.isnan(empty[3])
    with pytest.raises(ValueError, match="not recognized"):
        mojolearn.multipletests(PS, method="nope")
    with pytest.raises(ValueError, match="1-D"):
        mojolearn.multipletests(np.full((2, 2), 0.1))


def test_device_word():
    with pytest.raises(ValueError):
        mojolearn.ttest_ind(FEMALES, MALES, device="tpu")


def test_corrections_device_cpu_matches_default():
    """The corrections run on the call's image (the GPU set too, lane gpu-owed): device='cpu' returns the default
    call's words."""
    ps = np.array([0.01, 0.04, 0.03, 0.2])
    assert np.asarray(mojolearn.false_discovery_control(ps, device="cpu")).tolist() == \
        np.asarray(mojolearn.false_discovery_control(ps)).tolist()
    assert np.asarray(mojolearn.multipletests(ps, device="cpu")[1]).tolist() == \
        np.asarray(mojolearn.multipletests(ps)[1]).tolist()


def test_float64_pvalues_below_float32():
    """Lane stats-kit-2: a p-value far below float32's smallest (about 1e-45) is returned, not flushed to 0, and
    the corrections keep it (float64 tails and corrections, as SciPy's)."""
    x = np.arange(400.0, dtype=np.float32)
    y = np.arange(400.0, dtype=np.float32) + 1000.0  # no overlap: U = 0, z about -24.5
    p = mojolearn.ttest_ind(x, x + 190.0).pvalue  # t about -23 on 798 degrees of freedom
    assert isinstance(p, float) and 0.0 < p < 1e-50
    z = mojolearn.mannwhitneyu(x, y, method="asymptotic").pvalue
    assert 0.0 < z < 1e-60
    adj = np.asarray(mojolearn.false_discovery_control([1e-80, 0.5]))
    assert adj.dtype == np.float64 and 0.0 < adj[0] <= 2e-80


def test_confidence_interval():
    """Lane stats-kit-2: TtestResult.confidence_interval (SciPy's): estimate -/+ t(0.975; df) * standard error,
    one-sided bounds for one-sided tests, refusal outside [0, 1]."""
    res = mojolearn.ttest_1samp([5.1, 4.9, 5.6, 5.8, 6.0], 5.0)
    ci = res.confidence_interval()
    assert type(ci).__name__ == "ConfidenceInterval"
    low, high = ci
    half = 2.7764451051977987 * res.standard_error
    assert math.isclose(low, res.estimate - half, rel_tol=1e-12)
    assert math.isclose(high, res.estimate + half, rel_tol=1e-12)
    less = mojolearn.ttest_1samp([5.1, 4.9, 5.6, 5.8, 6.0], 5.0, alternative="less").confidence_interval(0.9)
    assert less.low == -math.inf and less.high > res.estimate
    many = mojolearn.ttest_ind(np.ones((6, 3)) + np.arange(6.0)[:, None], np.zeros((5, 3)) + np.arange(5.0)[:, None])
    band = many.confidence_interval(confidence_level=0.99)
    assert np.asarray(band.low).shape == (3,) and np.asarray(band.low).dtype == np.float64
    with pytest.raises(ValueError, match="confidence_level"):
        res.confidence_interval(confidence_level=1.5)


# lane stats-resample-1: the resampling methods. Hand-enumerated exact permutation p-values (the same cases as
# checks/native_tests/x_prep_stats_tests_check.mojo `test_permutation_*`): Mann-Whitney's 126 splits of the
# documentation example (U >= 17 in 7, so two-sided 14 / 126); the 2**15 sign flips of D15 (r+ >= 96 in 676); the
# 2**8 flips of the zeros example (0.5625); Student's t of FEMALES against MALES over its 126 splits (t is increasing
# in the first sample's sum, 60: five splits sum at most 60, so 'less' 5 / 126 and two-sided 10 / 126).


def test_permutation_method_fields():
    pm = mojolearn.PermutationMethod()
    assert pm.n_resamples == 9999 and pm.batch is None and pm.rng is None and pm.random_state is None
    assert pm._asdict() == {"n_resamples": 9999, "batch": None}
    assert mojolearn.PermutationMethod(5, rng=3)._asdict() == {"n_resamples": 5, "batch": None, "rng": 3}
    mc = mojolearn.MonteCarloMethod(n_resamples=99, rng=1)
    assert mc._asdict() == {"n_resamples": 99, "batch": None, "rvs": None, "rng": 1}


def test_permutation_exact_known_values():
    res = mojolearn.mannwhitneyu(MALES, FEMALES, method=mojolearn.PermutationMethod())
    assert res.statistic == 17.0 and math.isclose(res.pvalue, 14 / 126, rel_tol=1e-12)
    assert not hasattr(res, "zstatistic")
    greater = mojolearn.mannwhitneyu(MALES, FEMALES, alternative="greater",
                                     method=mojolearn.PermutationMethod(n_resamples=math.inf))
    assert math.isclose(greater.pvalue, 7 / 126, rel_tol=1e-12)
    w = mojolearn.wilcoxon(D15, method=mojolearn.PermutationMethod(n_resamples=40000))
    assert w.statistic == 24.0 and math.isclose(w.pvalue, 2 * 676 / 2 ** 15, rel_tol=1e-12)
    assert not hasattr(w, "zstatistic")
    zeros = mojolearn.wilcoxon([0, 0, 1, -2, 3, 4, -5, 6], method=mojolearn.PermutationMethod())
    assert math.isclose(zeros.pvalue, 0.5625, rel_tol=1e-12)
    t = mojolearn.ttest_ind(FEMALES, MALES, alternative="less", method=mojolearn.PermutationMethod())
    asy = mojolearn.ttest_ind(FEMALES, MALES, alternative="less")
    assert t.statistic == asy.statistic and t.df == asy.df and t.standard_error == asy.standard_error
    assert math.isclose(t.pvalue, 5 / 126, rel_tol=1e-12)
    two = mojolearn.ttest_ind(FEMALES, MALES, method=mojolearn.PermutationMethod(batch=7))
    assert math.isclose(two.pvalue, 10 / 126, rel_tol=1e-12)


def test_resampled_pvalues_are_counts():
    """A sampled null: p = (count + 1) / (n_resamples + 1), reproducible from the seed (the same words on a repeat)."""
    pm = mojolearn.PermutationMethod(n_resamples=99, rng=5)  # 99 < 126 splits: sampled
    p = mojolearn.mannwhitneyu(MALES, FEMALES, method=pm).pvalue
    assert 0.0 < p <= 1.0 and abs(p * 100 - round(p * 100)) < 1e-9
    assert mojolearn.mannwhitneyu(MALES, FEMALES, method=pm).pvalue == p
    mc = mojolearn.ttest_ind(FEMALES, MALES, method=mojolearn.MonteCarloMethod(n_resamples=999, rng=3))
    assert 0.0 < mc.pvalue <= 1.0 and abs(mc.pvalue * 1000 - round(mc.pvalue * 1000)) < 1e-9
    assert mc.statistic == mojolearn.ttest_ind(FEMALES, MALES).statistic
    trimmed = mojolearn.ttest_ind((56, 128.6, 12, 123.8, 64.34, 78, 763.3), (1.1, 2.9, 4.2), trim=0.2,
                                  method=mojolearn.MonteCarloMethod(n_resamples=199, rng=2))
    assert 0.0 < trimmed.pvalue <= 1.0 and trimmed.df == 6.0
    w = mojolearn.wilcoxon(D15, method=mojolearn.PermutationMethod(rng=11))  # 2**15 > 9999: sampled
    assert abs(w.pvalue * 10000 - round(w.pvalue * 10000)) < 1e-9
    x = np.random.default_rng(4).normal(size=(12, 3)).astype(np.float32)
    y = np.random.default_rng(5).normal(size=(10, 3)).astype(np.float32)
    batched = mojolearn.ttest_ind(x, y, method=mojolearn.PermutationMethod(n_resamples=199, rng=1))
    one = mojolearn.ttest_ind(x[:, 2], y[:, 2], method=mojolearn.PermutationMethod(n_resamples=199, rng=1))
    assert np.asarray(batched.pvalue).shape == (3,)
    # each feature's stream is its own: feature 2 of a batch is not the 1-D call's stream, only its sizes
    assert 0.0 < float(np.asarray(batched.pvalue)[2]) <= 1.0 and 0.0 < one.pvalue <= 1.0


def test_resampling_refusals():
    with pytest.raises(TypeError, match="rvs"):
        mojolearn.ttest_ind(FEMALES, MALES, method=mojolearn.MonteCarloMethod(rvs=lambda size: np.zeros(size)))
    with pytest.raises(TypeError, match="Generator"):
        mojolearn.mannwhitneyu(MALES, FEMALES, method=mojolearn.PermutationMethod(rng=np.random.default_rng(0)))
    with pytest.raises(TypeError, match="random_state"):
        mojolearn.wilcoxon(D15, method=mojolearn.PermutationMethod(random_state=1, rng=2))
    with pytest.raises(ValueError, match="n_resamples"):
        mojolearn.mannwhitneyu(MALES, FEMALES, method=mojolearn.PermutationMethod(n_resamples=0))
    with pytest.raises(ValueError, match="n_resamples"):
        mojolearn.ttest_ind(FEMALES, MALES, method=mojolearn.MonteCarloMethod(n_resamples=math.inf))
    with pytest.raises(ValueError, match="batch"):
        mojolearn.ttest_ind(FEMALES, MALES, method=mojolearn.PermutationMethod(batch=0))
    with pytest.raises(ValueError, match="MonteCarloMethod"):
        mojolearn.mannwhitneyu(MALES, FEMALES, method=mojolearn.MonteCarloMethod())
    with pytest.raises(ValueError, match="seed"):
        mojolearn.ttest_ind(FEMALES, MALES, method=mojolearn.PermutationMethod(rng=-1))

    class PermutationMethod:  # another library's object of the same name
        n_resamples = 9999
    with pytest.raises(ValueError, match="another library"):
        mojolearn.wilcoxon(D15, method=PermutationMethod())
