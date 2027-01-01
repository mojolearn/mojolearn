# Conformal prediction (family `conformal`)

Lane nf-conformal, 2026-12-01 (post-release; plan group 3, `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md`
"Conformal prediction (split, cross, adaptive, conformalized quantile regression)").

Prediction intervals and prediction sets with a finite-sample coverage guarantee, computed from predictions and
targets. Every public name is in `mojolearn.conformal` and is one native call of the family's host binding
`_mojolearn_x_conformal_host`.

## Methods and public names

| Method | Array-level function | MAPIE-style wrapper |
|---|---|---|
| Split conformal regression, absolute and normalized scores | `split_conformal_interval` | `SplitConformalRegressor` (absolute) |
| Split conformal classification, LAC / APS / RAPS | `split_conformal_set` | `SplitConformalClassifier` |
| Cross-conformal regression: CV+, jackknife+, minmax, base | `conformal_folds`, `cross_conformal_interval` | `CrossConformalRegressor` |
| Conformalized quantile regression | `conformalized_quantile_interval` | `ConformalizedQuantileRegressor` |
| Adaptive conformal inference (time series) | `adaptive_conformal_interval` | (array function only) |
| Metrics | `regression_coverage_score`, `regression_mean_width_score`, `classification_coverage_score`, `classification_mean_width_score` | |

The array functions work with any estimator's output. The wrappers clone, fit and query a mojolearn estimator
through the model-selection owner's compiled estimator entry (`family_msel_estimator_clone`,
`family_msel_estimator_call`), never through its Python methods; a user class or a scikit-learn estimator is refused
by the plan table. MAPIE's defaults: `LinearRegression()`, `LogisticRegression()`, `QuantileRegressor(alpha=0.0)`.

Shapes follow MAPIE v1: intervals `(n, 2, n_confidence_levels)` float64; sets `(n, n_classes,
n_confidence_levels)` as uint8 0 / 1 (the package's Array has no bool dtype; `.astype(bool)` gives MAPIE's mask).

## Where it runs

The host cores, float64, every installation; `device="gpu"` is refused by name (the plan row is a CPU method; the
cost is the user's model). Every lane is one-sided (missing its GPU side). Row-independent loops (scores, bounds,
sets, label coding, fold placement, metrics) run across the cores through `host_parallelize`; sorts are the
parallel stable sort `src/core/host_sort64.mojo`; CV+ ranks each test row in its own task. Adaptive conformal inference
is sequential by nature (each step's level reads the previous step's miss); its residual sort is parallel and each
step reads a Fenwick tree in O(log n). The wrappers' fold models are fitted one after another, each fit running
across the cores inside the estimator.

## The pinned decisions (rows for the paper's hazards table)

1. **The rank.** `k = ceil(fl((m + 1) * c))`: one correctly rounded float64 product of the caller's level word (the
   pinned multiply, never fused, never float32, never recomputed from `1 - alpha`), then its ceiling. Decimal levels
   give the textbook rank (`10 * 0.9` rounds to 9.0, k = 9). Two-sided tails use the level `fl(1 + c) * 0.5`; the
   CV+ lower rank is `(m + 1) - k`.
2. **The order statistic.** The k-th smallest VALUE; equal scores are one word, and `-0.0` is folded to `+0.0`
   before every sort, so no tie order can move the answer.
3. **Too few scores.** `k > m`: `+inf`, or the largest score with `allow_infinite_bounds=False` (MAPIE's clip);
   `k <= 0`: `-inf` (ACI's empty interval when its level reaches 1).
4. **Folds.** Row i's fold is a pure function of `(seed, i, n, n_splits)`: rows ordered by the 52 high bits of the
   Philox position key `draw_permutation_key(resample_key(seed, 0x434F4E4600000001), 0, i)`, ties by row index,
   cut into scikit-learn KFold run sizes. Leave-one-out draws nothing. (Not the bits of `mojolearn.model_selection.
   KFold(shuffle=True)`, which has its own stream.)
5. **Uniform draws** (randomized APS / RAPS): `draw_unit_float(resample_key(seed, kind), 0, i)`, kind
   `0x434F4E4600000002` for the conformalization rows and `...03` for the test rows; one draw per row.
6. **The class order** (APS / RAPS): probability descending, class index ascending; the cumulative scores are
   added in that order, the same fold at conformalization and at prediction.
7. **Set membership.** LAC: `1 - p_k <= Q` (inclusive, no tolerance: the same expression and word as the
   score; check MAPIE's own comparison for a tolerance when the comparison is run).
   APS / RAPS with `include_last_label=True`: ranks up to the first whose cumulative score reaches `Q` (`>=`);
   `False`: ranks whose cumulative score is `<= Q`; `"randomized"`: the True set, the last rank dropped when
   `U <= (v_L - Q) / step_L`.
8. **ACI's update.** `alpha_{t+1} = alpha_t + fl(gamma * (alpha - err_t))`, in step order, not clipped; a miss is
   the step's score word strictly greater than its `Q_t`.
9. **Sums.** Mean widths: fixed chunks of 2048 rows folded ascending, then the chunk totals ascending. Coverage
   and set sizes: integer counts. The fold mean: fold order, divided once; the median of an even count:
   `(a + b) * 0.5`.

## Deviations from MAPIE (stated in the docstrings)

- `conformity_score="gamma"` is not offered (refused by name); `"residual_normalized"` takes the caller's per-row
  scale (`sigma`, `sigma_conformalize`) in the array function. `SplitConformalRegressor` fits the scales: a
  `LinearRegression` of the logs of the residuals (at least 1e-8) on three quarters of the conformalization rows, drawn by
  `random_state` (None a fixed seed); `conformity_scores_` holds the other quarter's scores alone, where MAPIE's has NaN for the
  rows it fits on. The cross methods refuse the word, as MAPIE's do.
- RAPS: `k_reg` given or estimated per level on the conformalization rows; `lambda_reg` given (default 0.01), no
  grid search over lambda. "top_k" is not offered.
- `CrossConformalRegressor.cv` takes an int (>= 2) or -1; splitter objects and `groups` are refused (the array
  function takes any folds). The fold shuffle is this family's stream (row 4).
- The APS calibration score is randomized only for `include_last_label="randomized"` (both quantiles are kept at
  conformalize, so `predict_set` takes either rule without a second pass).
- `ConformalizedQuantileRegressor.symmetric_correction` defaults to False (per-tail corrections). A single estimator
  must be `QuantileRegressor` (its `quantile` is set natively); otherwise pass `[lower, upper, median]`.
- Adaptive conformal inference is an array function over absolute residuals (no `TimeSeriesRegressor` / EnbPI).
- `minimize_interval_width` is accepted and has no effect for the symmetric scores offered.

## Comparison against the reference (when Andrew asks; not run)

Library: MAPIE 1.x (`mapie.regression.SplitConformalRegressor`, `CrossConformalRegressor`,
`ConformalizedQuantileRegressor`, `mapie.classification.SplitConformalClassifier`, `mapie.metrics`), plus the
reference formulas for ACI (Gibbs and Candes 2021). Pin on both arms: the same prefit estimator predictions (feed
MAPIE `prefit=True` with the arrays' estimator, or compare the array functions against MAPIE's conformity-score
classes), `confidence_level` values with `(m + 1) c` away from integers (both rank rules agree), `cv` folds passed
explicitly to MAPIE as index pairs from `conformal_folds`, RAPS with `size_raps` replaced by a fixed `k_reg` and one
`lambda`, APS with `include_last_label=True`. Correctness: identical intervals and sets except where MAPIE's
`np.quantile(..., method="higher")` level `ceil((n + 1) c) / n` rounds to another index (report those rows). Cost:
the conformal step alone (the estimator excluded) at n = 10^4 .. 10^6 calibration rows.

## Verification lanes (the core verify, src/core/schema/verify_lanes.d/G7.json; the old tools/identity_lanes/conformal.py and bindings/lane_tests/conformal.json are deleted)

`fn-conformal-split-regression`, `fn-conformal-split-classification`, `fn-conformal-cross`, `fn-conformal-cqr`,
`fn-conformal-aci` (conformal), `fn-conformal-split-estimators` (conformal + linear). Sabotage patches:
`src/conformal/sabotage/*.patch` (rows in `tools/identity_lanes/coverage_sabotage.tsv`).
