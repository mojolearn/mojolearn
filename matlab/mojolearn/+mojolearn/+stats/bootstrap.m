function varargout = bootstrap(varargin)
%BOOTSTRAP  Compute a two-sided bootstrap confidence interval of a statistic (scipy.stats.bootstrap). Each sample in `data` is resampled with replacement `n_resamples` times, the statistic is computed on every resample, and the confidence interval is read from that bootstrap distribution by the chosen `method`: 'BCa' (bias-corrected and accelerated, the default), 'percentile' or 'basic'. Differences from SciPy: `statistic` is the name of one of this library's statistics ('mean', 'std', 'quantile', 'pearson', 'diff_means', 'trimmed_mean'; STATISTICS gives their codes), never a Python callable; the samples are float32 and the statistics are computed in float32 with a fixed reduction order, so the same seed gives the same bits on every vendor; the resamples come from this library's counter-based generator, not NumPy's, so a seed gives other resamples than SciPy's; each sample is 1-D (`axis` is 0 or -1); a NaN or an infinity in `data` is refused (SciPy propagates it); with `paired=False` the two-sample statistic is 'diff_means' ('pearson' is refused by name: pass paired=True); where SciPy returns NaN endpoints with a DegenerateDataWarning (every resample on one side of the estimate, a constant jackknife, a constant column under 'pearson'), the endpoints are NaN as SciPy's, with that warning. Example: `stats.bootstrap((x,), 'mean', rng=0).confidence_interval`.
%   [confidence_interval, bootstrap_distribution, standard_error, point_estimate, sorted_distribution, order_low, order_high, warning] = mojolearn.stats.bootstrap(data, statistic, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     data: an array (F32), or a cell of them. A sequence of samples, each a 1-D array of at least two observations: one sample for 'mean', 'std', 'quantile' and 'trimmed_mean'; two for 'pearson' (paired=True, the same length) and 'diff_means' (paired or not). Non-finite values are refused.
%     bootstrap_result: an array (F32), optional. A previous call's result on the same data and statistic, as SciPy takes it (its `bootstrap_distribution` is read), or that `bootstrap_distribution` array itself: its values come first in the new bootstrap distribution, then `n_resamples` new resamples (0 re-reads the interval with another `method` or `confidence_level` without resampling).
%     statistic: The statistic, by name: 'mean', 'std' (ddof=1), 'quantile' (q_or_prop the q, the 'linear' rule), 'trimmed_mean' (q_or_prop the proportion cut from each end, as scipy.stats.trim_mean) of one sample; 'pearson' (the correlation of two paired samples) and 'diff_means' (mean of the first sample minus mean of the second) of two. SciPy takes a callable; this library computes the named statistic natively and does not call Python (str|int, required).
%     n_resamples: The number of resamples performed to form the bootstrap distribution (0 only with bootstrap_result) (int, default 9999).
%     batch: The number of resamples held in memory at once (SciPy's memory bound): None holds them all; a positive int processes them in groups of at most `batch` (on the device the sorted resamples of 'quantile' and 'trimmed_mean', on the CPU one resample per thread in at most `batch` threads). The answer, its bits included, does not depend on it (int|None, default null).
%     vectorized: SciPy's description of how a callable statistic is called. True, False and None are accepted and change nothing: every named statistic is computed natively over all the resamples at once (it is always vectorized) (bool|None, default null).
%     paired: Whether the statistic treats corresponding elements of the two samples as paired: True resamples the indices of the observations and uses the same indices for both samples (they must have the same length); False resamples each sample independently. One sample ignores it (bool, default false).
%     axis: The axis of the samples along which the statistic is computed: 0 or -1, the one axis of a 1-D sample (a sample of more dimensions is refused) (int, default 0).
%     confidence_level: The confidence level of the confidence interval, in (0, 1) (float|int, default 0.95).
%     alternative: 'two-sided', or 'less' (the lower bound -inf) or 'greater' (the upper bound +inf) for a one-sided interval whose other bound is the two-sided interval's at twice the tail (str|int, default "two-sided").
%     method: 'BCa' (bias-corrected and accelerated: the bias correction from the share of resamples below the estimate, the acceleration from the jackknife), 'percentile' or 'basic' (the reverse percentile interval), case-insensitive, or its code in METHODS. 'percentile' and 'basic' compute no jackknife (str|int, default "BCa").
%     rng: The seed of the resamples. None (the default) is the fixed seed 0: with no seed the resamples are the same on every call, where SciPy draws new ones; pass an int of your own for different resamples. One seed gives the same bits on every vendor. SciPy also takes a numpy Generator; this library's generator is its own counter-based stream, seeded by an int. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     random_state: SciPy's legacy name of `rng`, still accepted by SciPy 1.18: the same seed through the same stream. Giving both `rng` and `random_state` is refused. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     q_or_prop: This library's parameter of the named statistic: q of 'quantile', proportiontocut of 'trimmed_mean'; refused with another statistic, which has no such number (float|int, default 0.5).
%     r_first: This library's index of the first resample: with a seeded rng, resamples r_first .. r_first + n_resamples - 1 of one stream, so a slice equals the same slice of one whole run (int, default 0).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%     devices: Distinct GPU indices to spread the resamples over (the first the root); None runs on one device. The answer is the one-device answer. A CPU library runs on its cores and does not read it (list|tuple|None, default null).
%   Outputs, in this order: confidence_interval, bootstrap_distribution, standard_error, point_estimate, sorted_distribution, order_low, order_high, warning
%     confidence_interval: The bootstrap confidence interval (low, high), SciPy's ConfidenceInterval; alternative='less' answers low = -inf and 'greater' high = +inf.
%     bootstrap_distribution: The bootstrap distribution: the value of the statistic for each resample (bootstrap_result's values first), in resample order.
%     standard_error: The bootstrap standard error: the sample standard deviation (ddof=1) of the bootstrap distribution.
%     point_estimate: This library's field: the statistic on the original samples.
%     sorted_distribution: This library's field: the bootstrap distribution sorted ascending.
%     order_low: This library's field: the position in sorted_distribution at or below the low end.
%     order_high: This library's field: the position in sorted_distribution at or below the high end.
%     warning: 1: an end of the interval is NaN (SciPy's DegenerateDataWarning); else 0.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent spec;
if isempty(spec)
    entry = mojolearn.internal.ml_function_spec('stats.bootstrap');
    spec = entry.spec;
end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('stats.bootstrap', spec, varargin{:});
end
