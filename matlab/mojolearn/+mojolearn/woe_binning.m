function varargout = woe_binning(varargin)
%WOE_BINNING  Optimal weight-of-evidence binning of every feature against a binary target (optbinning's OptimalBinning per column).
%   [n_features, max_n_bins, dtype, n_bins, n_prebins, n_valid, splits, categories, category_bins, status, monotonic_trend, count, event, non_event, event_rate, woe, iv, js, total_iv, total_js, _binning] = mojolearn.woe_binning(X, y, Name, Value, ...)
%   Arguments that are not text may be given by position, in this order; every one by name.
%     X: an array (F32). The records, one row each and one column per feature.
%     y: an array (labels). The binary target of each record; the larger label is the event.
%     special_codes: an array (F32), optional. Values kept in a bin of their own; None for none.
%     user_splits: an array (F32), optional. The prebins, in place of prebinning_method's; None for its own. For numerical features the split points, a flat list; for categorical ones the groups of categories, one row a group, a shorter group filled up with NaN (a flat list: each category a group of its own). A category in no group goes to the others bin, and one given twice is refused. The groups stand in the order of their event rates, equal ones as given. Every feature uses the same ones, at most 256 prebins.
%     user_splits_fixed: an array (BOOL), optional. One boolean a split of user_splits (a group of categories: the split after it): True keeps the split in the binning. A fixed split beside a prebin without events or without non-events is refused.
%     dtype: The type of every feature, 'numerical' (None is the same) or 'categorical', or one type per feature (a list of them) (str|None|list, default "numerical").
%     prebinning_method: Prebinning of numerical features: 'cart' a best-first Gini tree, 'quantile' equal-frequency quantiles, 'uniform' an equal-width grid, 'mdlp' Fayyad and Irani's recursive entropy splits, which stop where the gain no longer pays for the split's description length. A split of 'mdlp' is the midpoint of two values or, as in optbinning, a value that holds both classes, whose rows the table then counts in the bin above; of rows of one value the non-events are read first. 'mdlp' takes no max_n_prebins: every split is found with at least min_prebin_size of the rows on both sides, so there are at most 1 / min_prebin_size prebins, and min_prebin_size must be at least 1/256; without max_n_bins that bound is also the tables' max_n_bins. Categorical features are always prebinned by the tree (str, default "cart").
%     max_n_prebins: Maximum number of prebins (2 to 256) (int, default 20).
%     min_prebin_size: Minimum fraction of records in a prebin, in (0, 0.5] (int|float, default 0.05).
%     min_n_bins: Lower bound on the number of bins (None: none) (int|None, default null).
%     max_n_bins: Upper bound on the number of bins (None: max_n_prebins) (int|None, default null).
%     min_bin_size: Lower bound on the fraction of records in a bin, in (0, 0.5] (None: none) (int|float|None, default null).
%     max_bin_size: Upper bound on the fraction of records in a bin, in (0, 1] (None: none) (int|float|None, default null).
%     min_bin_n_nonevent: Lower bound on a bin's non-event count (int|None, default null).
%     max_bin_n_nonevent: Upper bound on a bin's non-event count (int|None, default null).
%     min_bin_n_event: Lower bound on a bin's event count (int|None, default null).
%     max_bin_n_event: Upper bound on a bin's event count (int|None, default null).
%     monotonic_trend: The event-rate trend over the bins (None: no trend). 'peak' and 'valley' find the change point of largest total IV; 'peak_heuristic' and 'valley_heuristic' place it at the prebin of the highest or the lowest event rate, and hold the bins that end before it and the bins that end at or after it each to their own order. 'convex' and 'concave' hold every three bins, consecutive or not: the outer two event rates sum to at least (at most, for 'concave') twice the middle one's. The automatic words run one trend, picked before the search by optbinning's fixed decision trees over the shape of the prebins' event rates (not the trend of largest total IV): 'auto' picks ascending, descending, peak or valley; 'auto_heuristic' makes the same choice, with peak_heuristic and valley_heuristic for the last two; 'auto_asc_desc' picks ascending or descending by a tree of its own. The result's monotonic_trend is the trend that ran. A categorical feature, whose categories stand in event-rate order, is ascending under every trend but None. The search for 'convex' and 'concave' takes at most 1048576 steps, whatever the device; past them the best binning found is returned and status is 'FEASIBLE', not 'OPTIMAL' (str|None, default "auto").
%     min_event_rate_diff: Minimum event-rate difference between consecutive bins, in [0, 1] (int|float, default 0).
%     cat_cutoff: Categories that hold a smaller fraction of the feature's values (the missing and special ones do not count) go to the others bin, in (0, 1] (None: none). A cutoff that leaves no category is refused. With user_splits the groups are kept as given and no category is cut off (int|float|None, default null).
%     divergence: The merge's objective: 'iv' (str, default "iv").
%     solver: 'cp', 'mip' and 'dp' name exact solvers of one problem, the binning of largest total IV under the constraints; under all three names this library finds that optimum by one exact dynamic programme over the prebins (no constraint-programming or mixed-integer solver runs), and binnings that tie are separated by a fixed order. The heuristic 'ls' raises NotImplementedError (str, default "cp").
%     max_pvalue: The largest p-value allowed between bins, in (0, 1] (None: no limit): two bins whose event rates a two-sample z test (pooled variance) does not tell apart at this level are not both kept. max_pvalue_policy says which bins are compared (int|float|None, default null).
%     gamma: Regularization against dominating bins, >= 0: the binning maximizes the total IV minus gamma times the largest bin's share of the binned records less the smallest bin's (0: the total IV alone). total_iv is the IV without that term. With gamma above 0 the search takes at most 1048576 steps, whatever the device; past them the best binning found is returned and status is 'FEASIBLE', not 'OPTIMAL' (int|float, default 0).
%     cat_unknown: What woe_transform answers for a category that was not in the fit. None: the weight of evidence of the mean event rate, 0, for the metric 'woe'; the mean event rate for 'event_rate'; -1 for 'indices'. For the metric 'indices' and for scorecard_score the value is read as a row of the table and must be a whole number: scorecard_score adds that row's points, and the missing row's for None or -1. Needs a categorical feature (int|float|None, default null).
%     class_weight: The weight of the records of each class: a dict {class: weight} (1 for a class it does not name; a weight is above 0), or 'balanced', the number of rows of y over twice the class's count. The weights enter the 'cart' prebinning's tree and every event rate: the table's event_rate, the trend, min_event_rate_diff, max_pvalue and the mean event rate of a category that was not in the fit. The counts stay counts of records, and woe, iv and js are the same with and without weights for the same bins (dict|str|None, default null).
%     outlier_detector: Leaves the outliers of each numerical feature out of its binning and its table. 'range': the values outside an interval that holds the share interval_length of them, widened by k times its length on each side; the interval has equal tails (between two percentiles, outlier_params method 'ETI'), or is the shortest one (method 'HDI'). 'zscore': the values whose modified z-score, 0.6745 (x - median) / MAD, is above threshold in size (str|None, default null).
%     split_digits: The decimals the split points are rounded to before the values are counted (0: whole numbers, -1: tens, -2: hundreds), at most 8. None: the splits as they are found. Needs a numerical feature (int|None, default null).
%     outlier_params: The detector's own parameters. For 'range': 'interval_length' (default 0.5), 'k' (default 1.5) and 'method', 'ETI' (the default: an interval with equal tails, its ends linear percentiles) or 'HDI' (the shortest interval: of the intervals from a sorted value to the one interval_length times the count, rounded up, further on, the first shortest). For 'zscore': 'threshold' (default 3.5) (dict|None, default null).
%     max_pvalue_policy: Which bins max_pvalue compares: 'consecutive' each bin with the next, 'all' every two bins. 'all' is found by an exact search over the binnings, which takes at most 1048576 steps; past them the best binning found is returned and status is 'FEASIBLE', not 'OPTIMAL' (str, default "consecutive").
%     mip_solver: optbinning's back end of solver='mip': 'bop' or 'cbc'. Under both names the optimum is found by this library's one exact dynamic programme, and no mixed-integer solver runs. Any other name raises ValueError (str, default "bop").
%     time_limit: Accepted (positive); the dynamic programme has no time limit (int|float, default 100).
%     verbose: Accepted; nothing is printed (bool, default false).
%     device: Where the computation runs: None uses this library's device (str|None, default null).
%   Outputs, in this order: n_features, max_n_bins, dtype, n_bins, n_prebins, n_valid, splits, categories, category_bins, status, monotonic_trend, count, event, non_event, event_rate, woe, iv, js, total_iv, total_js, _binning
%     n_features: The number of features.
%     max_n_bins: The bins' bound the tables are laid out by (the tables have max_n_bins + 3 columns).
%     dtype: Each feature's type, 'numerical' or 'categorical' (n_features values).
%     n_bins: Each feature's number of bins (n_features,).
%     n_prebins: Each feature's number of prebins (n_features,).
%     n_valid: Each feature's non-missing, non-special records (n_features,), without the outliers the outlier_detector left out.
%     splits: The list of each feature's split points, concatenated feature by feature (feature j's n_splits[j] of them; a value equal to a split goes to the bin above it).
%     categories: The list of each feature's categories, concatenated feature by feature (n_categories[j] of feature j's).
%     category_bins: Each category's bin, as categories.
%     status: Each feature's status: 'OPTIMAL'; 'INFEASIBLE' when no binning meets the constraints; 'NO_VALUES'; and, with max_pvalue_policy='all' only, 'FEASIBLE' for the best binning found when the search met its limit, 'UNKNOWN' when it had found none (n_features values).
%     monotonic_trend: The trend each feature used (n_features values; 'none' for no trend).
%     count: Records per bin, (n_features, max_n_bins + 3): column max_n_bins the special bin, + 1 missing, + 2 others.
%     event: Events per bin, as count.
%     non_event: Non-events per bin, as count.
%     event_rate: Event rate per bin, as count; the records count by their class's weight when class_weight is given.
%     woe: Weight of evidence per bin, as count.
%     iv: Information value per bin, as count.
%     js: Jensen-Shannon term per bin, as count.
%     total_iv: Each feature's information value (n_features,).
%     total_js: Each feature's Jensen-Shannon divergence (n_features,).
%     _binning: The fitted binning's words, (w, n_features), column per feature: the binning argument of woe_transform, select_features_by_iv, scorecard_points and scorecard_score.
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.
persistent spec;
if isempty(spec)
    entry = mojolearn.internal.ml_function_spec('woe_binning');
    spec = entry.spec;
end
[varargout{1:max(nargout, 1)}] = mojolearn.Model.call_function('woe_binning', spec, varargin{:});
end
