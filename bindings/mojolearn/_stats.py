# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Statistical tests and multiple-testing corrections (lane stats-kit-1, 2026-11-29; own family since stats-kit-2).

Every public function is one native call of the statistics family's entry (`_stats_door.CALL`,
bindings/stats_family_door.mojo), which reads the inputs, runs one x_prep program for a test (x_prep/stats_tests.mojo,
on the kernels of `rank_genes_groups`), evaluates the float64 p-values and fills the result. The public names are
read through `_expansion_stats._EXPORTS`.
"""
from . import _stats_door

__all__ = ["mannwhitneyu", "ranksums", "wilcoxon", "ttest_ind", "ttest_rel", "ttest_1samp",
           "false_discovery_control", "multipletests", "MannwhitneyuResult", "RanksumsResult", "WilcoxonResult",
           "TtestResult", "ConfidenceInterval", "PermutationMethod", "MonteCarloMethod"]


class _TestResult:
    """Result of a statistical test. It unpacks as ``statistic, pvalue``.

    Like SciPy's result objects (``scipy._lib._bunch._make_tuple_bunch``) it compares and hashes as the tuple
    ``(statistic, pvalue)`` and has ``_fields``, ``_extra_fields`` and ``_asdict()``.
    """

    _fields = ("statistic", "pvalue")
    _extra_fields = ()
    _field_defaults = {}

    def __iter__(self):
        return iter((self.statistic, self.pvalue))

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return (self.statistic, self.pvalue)[index]

    def __eq__(self, other):
        return tuple(self) == (tuple(other) if isinstance(other, (_TestResult, tuple)) else other)

    def __hash__(self):
        return hash(tuple(self))

    def _asdict(self):
        """The fields and the extra attributes as a dict, as SciPy's ``_asdict``."""
        return {name: getattr(self, name) for name in self._fields + self._extra_fields if hasattr(self, name)}

    def __repr__(self):
        return f"{type(self).__name__}(statistic={self.statistic!r}, pvalue={self.pvalue!r})"


class MannwhitneyuResult(_TestResult):
    """Result of :func:`mannwhitneyu`.

    Attributes
    ----------
    statistic : float or Array
        The Mann-Whitney U statistic of the first sample.
    pvalue : float or Array
        The p-value for the chosen alternative.
    zstatistic : float or Array
        The standardized statistic; present when ``method="asymptotic"``.
    """


class RanksumsResult(_TestResult):
    """Result of :func:`ranksums`.

    Attributes
    ----------
    statistic : float or Array
        The standardized rank-sum statistic of the first sample.
    pvalue : float or Array
        The p-value for the chosen alternative.
    """


class WilcoxonResult(_TestResult):
    """Result of :func:`wilcoxon`.

    Attributes
    ----------
    statistic : float or Array
        The smaller of the positive and negative rank sums for a two-sided test, else the positive rank sum.
    pvalue : float or Array
        The p-value for the chosen alternative.
    zstatistic : float or Array
        The standardized statistic; present when ``method="asymptotic"``.
    """


class TtestResult(_TestResult):
    """Result of :func:`ttest_ind`, :func:`ttest_rel` and :func:`ttest_1samp`.

    Attributes
    ----------
    statistic : float or Array
        The t statistic.
    pvalue : float or Array
        The p-value for the chosen alternative.
    df : float or Array
        Degrees of freedom of the t distribution.
    standard_error : float or Array
        Standard error of the estimate (the statistic's denominator).
    estimate : float or Array
        The difference of the means (two samples), the mean difference (paired) or the sample mean (one
        sample, as SciPy's ``ttest_1samp``: the statistic is formed from the mean minus ``popmean``).

    Methods
    -------
    confidence_interval(confidence_level=0.95)
        The confidence interval of the estimate, as a :class:`ConfidenceInterval` with fields ``low`` and
        ``high``.
    """

    _extra_fields = ("df",)

    # SciPy keeps these two private (TtestResult.__init__, scipy/stats/_stats_py.py:6058-6060)
    @property
    def _standard_error(self):
        return self.standard_error

    @property
    def _estimate(self):
        return self.estimate

    def __repr__(self):
        return (f"TtestResult(statistic={self.statistic!r}, pvalue={self.pvalue!r}, df={self.df!r})")

    def confidence_interval(self, confidence_level=0.95):
        """Compute a confidence interval around the estimate.

        Follows ``scipy.stats``' ``TtestResult.confidence_interval``: Student's quantiles of the test's degrees
        of freedom at the chosen level (two-sided, or the one-sided bound of the test's alternative, the other
        end infinite), times the standard error, plus the estimate. Computation is float64.

        Parameters
        ----------
        confidence_level : float, default 0.95
            The confidence level, in [0, 1].

        Returns
        -------
        ci : ConfidenceInterval
            Fields ``low`` and ``high``: floats for one feature, else float64 Arrays.

        Examples
        --------
        >>> import mojolearn
        >>> res = mojolearn.ttest_1samp([5.1, 4.9, 5.6, 5.8, 6.0], 5.0)
        >>> ci = res.confidence_interval(confidence_level=0.9)
        >>> ci.low < res.estimate < ci.high
        True
        """
        # one native call; the door reads this result's fields (lane audit-python: they were read here)
        return _stats_door.CALL(_stats_door.T_CI, (ConfidenceInterval(), self, confidence_level),
                                _stats_door.CONTEXT)


class ConfidenceInterval:
    """A confidence interval: ``low`` and ``high`` (floats or float64 Arrays). It unpacks as ``low, high`` and
    compares as that tuple, like SciPy's ``ConfidenceInterval`` namedtuple."""

    _fields = ("low", "high")

    def __eq__(self, other):
        return tuple(self) == (tuple(other) if isinstance(other, (ConfidenceInterval, tuple)) else other)

    def __hash__(self):
        return hash(tuple(self))

    def _asdict(self):
        return {"low": self.low, "high": self.high}

    def __iter__(self):
        return iter((self.low, self.high))

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return (self.low, self.high)[index]

    def __repr__(self):
        return f"ConfidenceInterval(low={self.low!r}, high={self.high!r})"


class PermutationMethod:
    """Configuration of a permutation version of a hypothesis test.

    Passed as ``method=`` to :func:`mannwhitneyu`, :func:`wilcoxon` and :func:`ttest_ind`, like
    ``scipy.stats.PermutationMethod``: the p-value compares the test's own statistic with its null distribution
    over rearrangements of the data (the two samples' observations reassigned for the independent-sample tests,
    the signs of the differences flipped for :func:`wilcoxon`). When every arrangement fits in `n_resamples`, all
    are enumerated and the p-value is exact; otherwise `n_resamples` random arrangements are drawn and the p-value
    is ``(count + 1) / (n_resamples + 1)``. The arrangements are drawn from a counter-based stream of the seed, so
    the p-value is the same on every device.

    Parameters
    ----------
    n_resamples : int or float('inf'), default 9999
        The number of random arrangements; ``float('inf')`` enumerates every arrangement.
    batch : int, optional
        Accepted for compatibility. Every arrangement of every feature is computed in one pass, so it has no effect.
    random_state : int, optional
        Seed of the arrangements (the legacy name of `rng`).
    rng : int, optional
        Seed of the arrangements. None uses seed 0, so results are reproducible; NumPy Generator and RandomState
        objects are not supported.

    Examples
    --------
    >>> import mojolearn
    >>> res = mojolearn.mannwhitneyu([19, 22, 16, 29, 24], [20, 11, 17, 12],
    ...                              method=mojolearn.PermutationMethod())
    >>> round(res.pvalue, 4)
    0.1111
    """

    def __init__(self, n_resamples=9999, batch=None, random_state=None, *, rng=None):
        self.n_resamples = n_resamples
        self.batch = batch
        self.random_state = random_state
        self.rng = rng

    def _asdict(self):
        """The fields as a dict, as SciPy's ``_asdict`` (the seeds only when given)."""
        out = {"n_resamples": self.n_resamples, "batch": self.batch}
        if self.rng is not None:
            out["rng"] = self.rng
        if self.random_state is not None:
            out["random_state"] = self.random_state
        return out

    def __repr__(self):
        return (f"PermutationMethod(n_resamples={self.n_resamples!r}, batch={self.batch!r}, "
                f"random_state={self.random_state!r}, rng={self.rng!r})")


class MonteCarloMethod:
    """Configuration of a Monte Carlo version of a hypothesis test.

    Passed as ``method=`` to :func:`ttest_ind`, like ``scipy.stats.MonteCarloMethod``: the p-value compares the
    test's own statistic with its distribution over `n_resamples` pairs of samples of the same sizes drawn from
    the standard normal distribution (SciPy's default for ``ttest_ind``), ``(count + 1) / (n_resamples + 1)``. The
    draws come from a counter-based stream of the seed, so the p-value is the same on every device.

    Parameters
    ----------
    n_resamples : int, default 9999
        The number of Monte Carlo samples.
    batch : int, optional
        Accepted for compatibility. Every sample of every feature is computed in one pass, so it has no effect.
    rvs : None
        Only None: the null samples are standard normal. A callable raises TypeError.
    rng : int, optional
        Seed of the draws. None uses seed 0, so results are reproducible; NumPy Generator and RandomState objects
        are not supported.

    Examples
    --------
    >>> import mojolearn
    >>> res = mojolearn.ttest_ind([20, 11, 17, 12], [19, 22, 16, 29, 24],
    ...                           method=mojolearn.MonteCarloMethod(n_resamples=999, rng=1))
    >>> 0 < res.pvalue <= 1
    True
    """

    def __init__(self, n_resamples=9999, batch=None, rvs=None, rng=None):
        self.n_resamples = n_resamples
        self.batch = batch
        self.rvs = rvs
        self.rng = rng

    def _asdict(self):
        """The fields as a dict, as SciPy's ``_asdict``."""
        return {"n_resamples": self.n_resamples, "batch": self.batch, "rvs": self.rvs, "rng": self.rng}

    def __repr__(self):
        return (f"MonteCarloMethod(n_resamples={self.n_resamples!r}, batch={self.batch!r}, rvs={self.rvs!r}, "
                f"rng={self.rng!r})")


# the two classes, handed to the native door with every call that takes `method`: it admits them by exact type
_RESAMPLING = (PermutationMethod, MonteCarloMethod)


def mannwhitneyu(x, y, use_continuity=True, alternative="two-sided", axis=0, method="auto", *,
                 nan_policy="propagate", keepdims=False, device=None):
    """Perform the Mann-Whitney U rank test on two independent samples.

    Follows ``scipy.stats.mannwhitneyu``: the U statistic of `x` is its rank sum in the pooled sample (ties
    taking their average rank) less ``n_x (n_x + 1) / 2``. The asymptotic p-value uses the normal
    approximation with the tie-corrected variance; the exact p-value counts every arrangement of the two
    samples. Each feature (each slice along the other axis of a 2-D input) is tested independently.
    The statistic is computed in float32 (rank sums and exact counts are exact integers); the p-value and the
    returned values are float64.

    Parameters
    ----------
    x, y : array-like of rank 1 or 2
        The samples. 2-D inputs must have the same number of features (no broadcasting).
    use_continuity : bool, default True
        Apply the continuity correction (1/2) to the asymptotic statistic.
    alternative : {'two-sided', 'less', 'greater'}, default 'two-sided'
        The alternative hypothesis.
    axis : int or None, default 0
        Axis along which the samples run; None tests all values of each input as one sample.
    method : {'auto', 'asymptotic', 'exact'} or PermutationMethod, default 'auto'
        'auto' is SciPy's rule: 'exact' when either sample has at most 8 values and no value ties anywhere in
        the call (per feature, with that feature's own sizes and ties, when ``nan_policy="omit"`` left NaNs
        out), and the exact counts fit 64-bit integers; else 'asymptotic'. 'exact' raises ValueError when
        ``C(n_x + n_y, n_x)`` exceeds ``2**62``. A :class:`PermutationMethod` compares U with its permutation
        distribution (every split of the pooled sample when there are at most `n_resamples` of them).
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        'propagate' returns NaN for a feature holding NaN, 'omit' leaves NaNs out, 'raise' raises ValueError.
    keepdims : bool, default False
        Keep the tested axis as a dimension of length one.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device.

    Returns
    -------
    result : MannwhitneyuResult
        ``statistic`` and ``pvalue`` (floats for one feature, else float64 Arrays); ``zstatistic`` with
        ``method="asymptotic"``. It unpacks as ``statistic, pvalue``.

    Examples
    --------
    >>> import mojolearn
    >>> res = mojolearn.mannwhitneyu([19, 22, 16, 29, 24], [20, 11, 17, 12])
    >>> res.statistic
    17.0
    """
    return _stats_door.CALL(_stats_door.MANNWHITNEYU,
                        (MannwhitneyuResult(), device, x, y, use_continuity, alternative, axis, method, nan_policy,
                         keepdims, _RESAMPLING), _stats_door.CONTEXT)


def ranksums(x, y, alternative="two-sided", *, axis=0, nan_policy="propagate", keepdims=False, device=None):
    """Compute the Wilcoxon rank-sum statistic for two samples.

    Follows ``scipy.stats.ranksums``: the rank sum of `x` in the pooled sample (ties averaged), standardized
    with the normal approximation and no tie or continuity correction. Each feature is tested independently.
    The statistic is computed in float32 (rank sums are exact integers); the p-value is float64.

    Parameters
    ----------
    x, y : array-like of rank 1 or 2
        The samples. 2-D inputs must have the same number of features.
    alternative : {'two-sided', 'less', 'greater'}, default 'two-sided'
        The alternative hypothesis.
    axis : int or None, default 0
        Axis along which the samples run; None tests all values as one sample.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        How NaN values are handled.
    keepdims : bool, default False
        Keep the tested axis as a dimension of length one.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    result : RanksumsResult
        ``statistic`` (the z statistic) and ``pvalue``.

    Examples
    --------
    >>> import mojolearn
    >>> res = mojolearn.ranksums([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], alternative="less")
    >>> res.statistic < 0
    True
    """
    return _stats_door.CALL(_stats_door.RANKSUMS,
                        (RanksumsResult(), device, x, y, alternative, axis, nan_policy, keepdims), _stats_door.CONTEXT)


def wilcoxon(x, y=None, zero_method="wilcox", correction=False, alternative="two-sided", method="auto", *, axis=0,
             nan_policy="propagate", keepdims=False, device=None):
    """Calculate the Wilcoxon signed-rank test.

    Follows ``scipy.stats.wilcoxon``: the differences ``x - y`` (or `x` alone) are ranked by absolute value,
    ties taking their average rank, and the positive and negative rank sums compared with their null
    distribution. Each feature is tested independently. The statistic is computed in float32 (rank sums and exact
    counts are exact integers); the p-value and the returned values are float64.

    Parameters
    ----------
    x : array-like of rank 1 or 2
        The first measurements, or the differences when `y` is None.
    y : array-like, optional
        The second measurements, of the same shape as `x`.
    zero_method : {'wilcox', 'pratt', 'zsplit'}, default 'wilcox'
        'wilcox' drops zero differences; 'pratt' ranks them and drops their ranks; 'zsplit' splits their ranks
        between the two sums.
    correction : bool, default False
        Apply the continuity correction to the asymptotic statistic.
    alternative : {'two-sided', 'less', 'greater'}, default 'two-sided'
        The alternative hypothesis.
    method : {'auto', 'asymptotic', 'exact'} or PermutationMethod, default 'auto'
        A :class:`PermutationMethod` compares the positive rank sum with its distribution over sign flips of
        the differences (every assignment when ``2**n`` is at most `n_resamples`).
        'auto' is SciPy's rule, decided over the whole call (over each feature when ``nan_policy="omit"``
        left NaNs out, with that feature's own count and ties): with n the number of samples (every pair,
        the zero differences included, as SciPy's ``d.shape[-1]``), 'asymptotic' when n > 50; else 'exact' when no
        difference is zero and no two absolute differences tie; else the exact sign-flip enumeration (SciPy's
        permutation test over every sign assignment) when n <= 13; else 'asymptotic'. 'exact' counts the
        signed-rank null distribution of the kept differences (ties and zeros as ranked) and takes at most 60
        samples.
    axis : int or None, default 0
        Axis along which the samples run; None tests all values as one sample.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        How NaN values are handled.
    keepdims : bool, default False
        Keep the tested axis as a dimension of length one.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    result : WilcoxonResult
        ``statistic`` and ``pvalue``; ``zstatistic`` with ``method="asymptotic"``.

    Examples
    --------
    >>> import mojolearn
    >>> d = [6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75]
    >>> mojolearn.wilcoxon(d).statistic
    24.0
    """
    return _stats_door.CALL(_stats_door.WILCOXON,
                        (WilcoxonResult(), device, x, y, zero_method, correction, alternative, method, axis,
                         nan_policy, keepdims, _RESAMPLING), _stats_door.CONTEXT)


def ttest_ind(a, b, *, axis=0, equal_var=True, nan_policy="propagate", alternative="two-sided", trim=0, method=None,
              keepdims=False, device=None):
    """Calculate the t-test for the means of two independent samples.

    Follows ``scipy.stats.ttest_ind``: Student's t-test with the pooled variance, Welch's t-test with
    ``equal_var=False``, or Yuen's trimmed t-test with ``trim > 0``. Each feature is tested independently.
    The statistic is computed in float32; the p-value and the returned values are float64.

    Parameters
    ----------
    a, b : array-like of rank 1 or 2
        The samples. 2-D inputs must have the same number of features.
    axis : int or None, default 0
        Axis along which the samples run; None tests all values as one sample.
    equal_var : bool, default True
        Assume equal population variances (Student); False is Welch's test.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        How NaN values are handled.
    alternative : {'two-sided', 'less', 'greater'}, default 'two-sided'
        The alternative hypothesis.
    trim : float, default 0
        Fraction trimmed from each end of each sample (``int(trim * n)`` values), in [0, 0.5).
    method : None, PermutationMethod or MonteCarloMethod, default None
        None uses the t distribution. A :class:`PermutationMethod` compares t with its distribution over
        reassignments of the pooled observations (every one when there are at most `n_resamples`); a
        :class:`MonteCarloMethod` with its distribution over standard normal samples of the same sizes. The
        statistic, ``df``, ``standard_error`` and ``estimate`` are the same as with None.
    keepdims : bool, default False
        Keep the tested axis as a dimension of length one.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    result : TtestResult
        ``statistic``, ``pvalue``, ``df``, ``standard_error`` and ``estimate``.

    Examples
    --------
    >>> import mojolearn
    >>> res = mojolearn.ttest_ind([20, 11, 17, 12], [19, 22, 16, 29, 24], alternative="less")
    >>> res.df
    7.0
    """
    return _stats_door.CALL(_stats_door.TTEST_IND,
                        (TtestResult(), device, a, b, axis, equal_var, nan_policy, alternative, trim, method,
                         keepdims, _RESAMPLING), _stats_door.CONTEXT)


def ttest_rel(a, b, axis=0, nan_policy="propagate", alternative="two-sided", *, keepdims=False, device=None):
    """Calculate the t-test on two related samples.

    Follows ``scipy.stats.ttest_rel``: the one-sample t-test of the differences ``a - b`` against zero. Each
    feature is tested independently. The statistic is computed in float32; the p-value is float64.

    Parameters
    ----------
    a, b : array-like of rank 1 or 2
        Paired measurements of the same shape.
    axis : int or None, default 0
        Axis along which the samples run; None tests all values as one sample.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        How NaN values are handled (a pair with a NaN is left out under 'omit').
    alternative : {'two-sided', 'less', 'greater'}, default 'two-sided'
        The alternative hypothesis.
    keepdims : bool, default False
        Keep the tested axis as a dimension of length one.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    result : TtestResult
        ``statistic``, ``pvalue``, ``df``, ``standard_error`` and ``estimate``.

    Examples
    --------
    >>> import mojolearn
    >>> res = mojolearn.ttest_rel([5.0, 6.0, 7.0, 9.0], [4.0, 6.5, 5.0, 7.0])
    >>> res.df
    3.0
    """
    return _stats_door.CALL(_stats_door.TTEST_REL,
                        (TtestResult(), device, a, b, axis, nan_policy, alternative, keepdims), _stats_door.CONTEXT)


def ttest_1samp(a, popmean, axis=0, nan_policy="propagate", alternative="two-sided", *, keepdims=False,
                device=None):
    """Calculate the t-test for the mean of one group of scores.

    Follows ``scipy.stats.ttest_1samp``. Each feature is tested independently. The statistic is computed in float32; the p-value is float64.

    Parameters
    ----------
    a : array-like of rank 1 or 2
        The sample.
    popmean : float or array-like
        The expected mean under the null hypothesis: one value, or one per feature.
    axis : int or None, default 0
        Axis along which the samples run; None tests all values as one sample.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        How NaN values are handled.
    alternative : {'two-sided', 'less', 'greater'}, default 'two-sided'
        The alternative hypothesis.
    keepdims : bool, default False
        Keep the tested axis as a dimension of length one.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs.

    Returns
    -------
    result : TtestResult
        ``statistic``, ``pvalue``, ``df``, ``standard_error`` and ``estimate``.

    Examples
    --------
    >>> import mojolearn
    >>> res = mojolearn.ttest_1samp([5.1, 4.9, 5.6, 5.8, 6.0], 5.0)
    >>> res.df
    4.0
    """
    return _stats_door.CALL(_stats_door.TTEST_1SAMP,
                        (TtestResult(), device, a, popmean, axis, nan_policy, alternative, keepdims),
                        _stats_door.CONTEXT)


def false_discovery_control(ps, *, axis=0, method="bh", device=None):
    """Adjust p-values to control the false discovery rate.

    Follows ``scipy.stats.false_discovery_control``: the Benjamini-Hochberg (``'bh'``) or
    Benjamini-Yekutieli (``'by'``) adjusted p-values, each set of p-values along `axis` adjusted on its own.
    The statistic is computed in float32; the p-value and the returned values are float64.

    Parameters
    ----------
    ps : array-like of rank 1 or 2
        The p-values, each in [0, 1].
    axis : int or None, default 0
        Axis along which each set of p-values runs; None adjusts all values together (and returns them
        flattened).
    method : {'bh', 'by'}, default 'bh'
        The procedure.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and 'gpu'
        requires a GPU installation. The correction is computed in float64.

    Returns
    -------
    ps_adjusted : Array
        The adjusted p-values, float64, in the input's shape.

    Raises
    ------
    ValueError
        If a p-value is NaN or outside [0, 1], or `method` is unknown.

    Examples
    --------
    >>> import mojolearn
    >>> mojolearn.false_discovery_control([0.01, 0.04, 0.03, 0.5]).shape
    (4,)
    """
    return _stats_door.CALL(_stats_door.FDR, (None, device, ps, axis, method), _stats_door.CONTEXT)


def multipletests(pvals, alpha=0.05, method="hs", maxiter=1, is_sorted=False, returnsorted=False, *, device=None):
    """Test results and p-value correction for multiple tests.

    Follows statsmodels' ``stats.multitest.multipletests``: the same corrected values and the same reject
    decisions (each method's own step rule on the sorted p-values). The support-line method 'lfdr' raises
    ValueError. Computation is float64.

    Parameters
    ----------
    pvals : array-like of rank 1
        The p-values, each in [0, 1]. An empty input gives empty results and NaN corrected alphas.
    alpha : float, default 0.05
        Family-wise error rate (or false discovery rate for the 'fdr' methods).
    method : str, default 'hs'
        The correction: 'bonferroni' ('b', 'bonf'), 'sidak' ('s'), 'holm-sidak' ('hs'), 'holm' ('h'),
        'simes-hochberg' ('sh'), 'hommel' ('ho'), 'fdr_bh' ('fdr_i', 'fdr_p', 'fdri', 'fdrp'), 'fdr_by'
        ('fdr_n', 'fdr_c', 'fdrn', 'fdrcorr'), 'fdr_tsbh' ('fdr_2sbh'), 'fdr_tsbky' ('fdr_2sbky',
        'fdr_twostage'), 'fdr_gbs'.
    maxiter : int or None, default 1
        Stages of the two-stage FDR methods ('fdr_tsbh', 'fdr_tsbky'); -1 or None iterates to convergence, 0 is
        the single stage. Ignored by the other methods.
    is_sorted : bool, default False
        The p-values are already sorted ascending.
    returnsorted : bool, default False
        Return the results in sorted order instead of the input's.
    device : {None, 'gpu', 'cpu'}, default None
        Where the computation runs. None uses this installation's device, 'cpu' runs on the CPU and 'gpu'
        requires a GPU installation. The correction is computed in float64.

    Returns
    -------
    reject : numpy.ndarray of bool, or Array
        True for the hypotheses rejected at `alpha`: a NumPy bool array when NumPy is imported, else a uint8
        (0 / 1) Array.
    pvals_corrected : Array
        The corrected p-values, float64.
    alphacSidak : float
        The Sidak-corrected alpha, ``1 - (1 - alpha) ** (1 / m)``.
    alphacBonf : float
        The Bonferroni-corrected alpha, ``alpha / m``.

    Examples
    --------
    >>> import mojolearn
    >>> reject, corrected, _, bonf = mojolearn.multipletests([0.01, 0.02, 0.3], method="holm")
    >>> bonf
    0.016666666666666666
    """
    return _stats_door.CALL(_stats_door.MULTIPLETESTS,
                        (None, device, pvals, alpha, method, maxiter, is_sorted, returnsorted), _stats_door.CONTEXT)
