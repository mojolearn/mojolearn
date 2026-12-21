function varargout = permutation_test(varargin)
%PERMUTATION_TEST  Perform a permutation test of a statistic on the samples in `data` (scipy.stats.permutation_test). The null distribution is the statistic over rearrangements of the data: 'independent' reassigns the pooled observations to the two samples, 'samples' swaps the observations of each pair (one sample: flips the sign of each observation). When the distinct rearrangements number at most `n_resamples`, every one is enumerated and the p-value is exact, as SciPy's; otherwise `n_resamples` are drawn at random and the p-value is (count + 1) / (n_resamples + 1). Differences from SciPy: `statistic` is the name of one of this library's statistics ('diff_means', 'mean' and 'std' of the first sample), never a Python callable; the samples are float32 and the statistic is computed in float32 with a fixed reduction order, so the same seed gives the same bits on every vendor; the random rearrangements come from this library's counter-based generator, not NumPy's; each sample is 1-D; a NaN or an infinity in `data` is refused (SciPy propagates it); permutation_type='pairings' is refused by name. Example: `stats.permutation_test((x, y), 'diff_means', rng=0).pvalue`.
%   [statistic, pvalue, null_distribution, count_less, count_greater] = mojolearn.stats.permutation_test(data, statistic, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     data: an array (F32), or a cell of them.
%     statistic: The statistic, by name: 'diff_means' (mean of the first sample minus mean of the second), 'mean' or 'std' (ddof=1) of the first sample; with permutation_type='samples', 'diff_means' (two samples) or 'mean' (one). SciPy takes a callable; this library computes the named statistic natively and does not call Python (str|int, required).
%     permutation_type: 'independent' (the observations are reassigned to the samples: C(n_x + n_y, n_x) distinct partitions) or 'samples' (the observations of each pair are swapped, or one sample's signs flipped: 2**n arrangements), case-insensitive; 'pairings' is refused by name (str, default "independent").
%     vectorized: SciPy's description of how a callable statistic is called. True, False and None are accepted and change nothing: every named statistic is computed natively over all the rearrangements at once (it is always vectorized) (bool|None, default null).
%     n_resamples: The number of random rearrangements; when the distinct rearrangements are at most this many, all of them are enumerated instead (the exact test) and the null distribution holds each once (int, default 9999).
%     batch: The number of rearrangements held in memory at once (SciPy's memory bound): None holds them all; a positive int holds at most `batch` (on the CPU one rearrangement per thread in at most `batch` threads; on the device no rearrangement is ever materialised: each is computed in place from the samples). The answer, its bits included, does not depend on it (int|None, default null).
%     alternative: The alternative hypothesis: 'less' (the share of the null at or below the observed statistic), 'greater' (at or above) or 'two-sided' (twice the smaller, at most 1); a null value within 100 float32 epsilons of the observed statistic counts as equal, as SciPy's tolerance (str|int, default "two-sided").
%     axis: The axis of the samples along which the statistic is computed: 0 or -1, the one axis of a 1-D sample (a sample of more dimensions is refused) (int, default 0).
%     rng: The seed of the random rearrangements: None draws a new seed from the operating system at every call, as SciPy's; an int gives the same rearrangements (and the same bits on every vendor) at every call; the exact test reads no seed. SciPy also takes a numpy Generator; this library's generator is its own counter-based stream, seeded by an int. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     random_state: SciPy's legacy name of `rng`, still accepted by SciPy 1.18: the same seed through the same stream. Giving both `rng` and `random_state` is refused. Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a reproducible sequence (int|None|estimator, default null).
%     r_first: This library's index of the first random rearrangement of a seeded stream (a slice equals the same slice of one whole run); a nonzero r_first always draws at random, never enumerates (int, default 0).
%     numeric_mode: Numeric mode of this call: None or this library's own (str|None, default null).
%     device: Where the computation runs: None uses this library's column (str|None, default null).
%     devices: Distinct GPU indices to spread the random rearrangements over (the first the root); None runs on one device. The answer is the one-device answer. The exact test runs on one device. A CPU library runs on its cores and does not read it (list|tuple|None, default null).
%   Outputs, in this order: statistic, pvalue, null_distribution, count_less, count_greater
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent spec;
if isempty(spec)
    entry = mojolearn.internal.ml_function_spec('stats.permutation_test');
    spec = entry.spec;
end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('stats.permutation_test', spec, varargin{:});
end
