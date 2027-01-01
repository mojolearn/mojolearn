# The causal family: causal inference and uplift

Lane nf-causal, 2026-12-01 (plan group 3 of `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md`: "Causal inference"
and "Uplift and heterogeneous effect models"). Release family `causal`; host binding `_mojolearn_x_causal_host`;
public module `mojolearn.causal`; lanes `fn-causal-ipw`, `fn-causal-dr`, `fn-causal-match`, `fn-causal-uplift`.

## Methods

| Public name | Reference it follows | Source |
|---|---|---|
| `LogisticRegressionPropensityModel`, `compute_propensity_score` | causalml `causalml.propensity` | `src/causal/propensity.mojo`, `src/causal/nuisance.mojo` |
| `trim_propensity` (Crump et al. 2009, or fixed bounds) | Crump, Hotz, Imbens, Mitnik (2009) | `src/causal/propensity.mojo` |
| `overlap_diagnostics`, `OverlapResult` | the usual balance table (Austin and Stuart 2015) | `src/causal/propensity.mojo` |
| `IPWEstimator` (ATE / ATT; Horvitz-Thompson, Hajek, stabilized) | DoWhy `backdoor.propensity_score_weighting`, causalml `estimate_ate` | `src/causal/ipw.mojo` |
| `DRLearner` (cross-fitted AIPW; linear CATE final stage) | econml `DRLearner` / `LinearDRLearner` | `src/causal/folds.mojo`, `src/causal/dr.mojo` |
| `NearestNeighborMatch` (caliper, ratio, with / without replacement) | causalml `NearestNeighborMatch` | `src/causal/matching.mojo` |
| `SLearner`, `TLearner`, `XLearner` | econml `econml.metalearners` | `src/causal/meta.mojo` |
| `uplift_curve`, `qini_curve`, `perfect_uplift_curve`, `perfect_qini_curve`, `uplift_auc_score`, `qini_auc_score` | scikit-uplift `sklift.metrics` | `src/causal/uplift.mojo` |

Every nuisance model is the tree's own solver, called natively from this family's binding
(`src/causal/nuisance.mojo`): the propensity model is LogisticRegression's quasi-Newton fit (`qn_fit_host_run`), the
outcome models LinearRegression's least squares (`host_ols_fit`) or Ridge's eigen solve (`host_ridge_fit`), the
predictions the classical host predict bodies. A public method is one native call; no Python runs a fit. A propensity model
that is any other classifier with `predict_proba`, or an outcome or effect model that is any other regressor (a tree, a
pipeline, a search), is fitted and asked as itself (`src/causal/given_models.mojo`, `src/causal/device_given.mojo`).

## Instruments, panels, synthetic controls, double machine learning, causal forests (`src/causalx`, unit `causalx`, lane w1363, 2026-12-31)

Written, not generated, not compiled, not run.

| Public name | Reference it follows | Source |
|---|---|---|
| `IV2SLS`, `IVLIML`, `IVGMM` (`iv2sls_fit`, `ivliml_fit`, `ivgmm_fit`) | linearmodels `iv` | `iv.mojo` |
| `did_2x2` | the textbook two by two, as least squares | `iv.mojo`, the entry's `_did` |
| `PanelOLS` (`panel_ols_fit`), `demean`, `event_study` | linearmodels `panel`; Cameron, Gelbach and Miller (2011) | `panel.mojo` |
| `att_gt` | Callaway and Sant'Anna (2021), R's `did`; with covariates Sant'Anna and Zhao (2020) | `staggered.mojo`, `covariates.mojo` |
| `synthetic_control` | Abadie, Diamond and Hainmueller (2010); ridge: Ben-Michael, Feller and Rothstein (2021) | `synth.mojo`, `weights.mojo`, `importance.mojo` (V = 'search') |
| `synthetic_did` | Arkhangelsky et al. (2021), R's `synthdid` | `synth.mojo` |
| `LinearDML`, `SparseLinearDML` and the `linear_dml_*` functions | econml `dml`; Chernozhukov et al. (2018) | `crossfit.mojo`, `dml.mojo` |
| `CausalForestDML` and the `causal_forest_*` functions | econml `dml`; Athey, Tibshirani and Wager (2019) | `forest.mojo` |

What is shared and not written again: least squares is the linalg kit's singular value decomposition; the simplex weights, the treated
unit's and every placebo's, are one batch of the convex layers' solver, and so is each round of the search for V; the causal forest's
trees grow in one fit of the forest builder (`ensemble/forest_calls.mojo`), each on the rows drawn for it
(`ensemble/forest_fit_request.mojo` XF_W_ROWS), the causal split being the regression of the residuals' ratio with the squared treatment
residual as weight, or with several treatments of the rows' pulls on the effects; the models of Y and T are any estimators, fitted through
`core/nested_start.mojo`, and the default linear ones of all folds are one factorization; the folds are `DRLearner`'s.

Draws: folds as above; a causal forest's bags and trees are permutations of `core/shuffle_iterator.mojo` by the kinds 0xCF05 and 0xCF06
under `random_state`, a bag's and a tree's number, said by each thread for its own rows.
Gradients: `src/causalx/rules_causalx.mojo` (22960 to 22982); what has none: `src/core/schema/gradient_reasons.tsv`.
Tests: `verify_lanes.d/causalx_w1363.json` and `causalx_w1397.json`, `src/capi/tests/function_conformance_w1363.json` and
`function_conformance_w1397.json`; fault arms `src/causalx/sabotage/`.

## Where it runs

Every public name runs on the CPU and the GPU column (`"devices": ["cpu", "gpu"]` in `src/core/schema/causal.json` and
`src/core/schema/functions/causal.json`). The meta-learners are compositions of the linear family's fits (no second
copy of a solver), and the curves are a sort and prefix sums.

Parallel plan: every pass over the rows is split across the host cores (`host_parallelize`, chunks of rows); every
sum is the fixed fold below; independent fits (the 3k cross-fitting fits, the meta-learners' two or three fits per
stage) are the tasks of one host split (each fit is serial inside; a nested split runs serially). The one sequential
step is greedy matching without replacement (a taken control leaves the pool), visited in a fixed order.

## The pinned decisions (rows for the paper's hazards table)

| Decision | Pinned rule |
|---|---|
| Every float64 sum | Chunks of 1024 terms folded ascending, then the chunk totals in chunk order (`src/causal/common.mojo` `fixed_sum`; prefix sums `fixed_prefix`). The chunk is a constant, never the core count. |
| Products feeding sums | `identical_mul64` (never fused); exp and log the portable float64 pair; sqrt IEEE; a NaN output is one word. |
| Propensity clip | Below `lower` becomes `lower`, above `upper` becomes `upper`; a value on a bound is kept. |
| Trimming band | Kept when `lower <= e <= upper` (both edges inclusive). |
| Crump's alpha | g = 1/(e(1-e)) sorted ascending, ties by row; S_k the fixed prefix sum; k* the largest k with g_(k) <= 2 S_k / k (equality inside); gamma = 2 S_k*/k*. |
| Cross-fitting folds | Row keys from the counter-based stream (`draw_permutation_key(resample_key(seed, 0xCF01), 0, row)`), ordered by (key >> 12, row); within each arm the j-th row in that order is in fold j mod k. `random_state=None` is seed 0. |
| Matching tie | Controls sorted by (score, row); a treated row's matches are its `ratio` eligible controls with the smallest (distance, control row). |
| Caliper | Eligible when distance <= caliper * std(score) (ddof 0), inclusive. |
| Treated visiting order | `shuffle=True`: the stream's order under `random_state` and kind 0xCF02 (ties by row); `shuffle=False`: row order. |
| Uplift curve points | Rows ordered by (-uplift, row); a point at the last row of every run of equal uplift (float64 word equality, -0.0 equals 0.0), so the order inside a tie never shows. |
| Zero denominators | A curve ratio with no treated or no control rows reads 0 (scikit-uplift's rule). |

How far a one-bit difference grows: the effect estimates stay small (sums of smooth terms) except where a decision
is made on a float: the propensity clip and the trimming band (a row in or out), Crump's k*, the matching choice (a
different control), the fold assignment (integer keys, no float) and the curve's tie runs. Each of those is a rule
above, made on the words the identical bodies produce.

## Fixtures and fault arms

The core verify's causal lanes (`src/core/schema/verify_lanes.d/G7.json`; the old `tools/identity_lanes/causal.py` is
deleted): four one-sided lanes (no GPU side), 240 to 300 rows each, inputs from the hashed
stream rounded in float64 (IEEE operations only). Fault arms (one per body), patches in `src/causal/sabotage/`:
`ipw_hajek.patch` (the Hajek normalizer), `dr_pseudo_outcome.patch` (the AIPW treated residual),
`match_tie_rule.patch` (equal distances to the larger row), `uplift_qini_ratio.patch` (the Qini ratio),
`meta_x_blend.patch` (the X-learner's propensity weighting).

Native checks (`src/causal/checks/`, wrapper `src/causal/checks/causal_check_main.mojo`): hand-computed IPW estimates and
standard errors on dyadic data, Crump's alpha in closed form, the overlap table, the fold's stated order, an
intercept-only propensity fit, the folds' balance, AIPW and the meta-learners on a noiseless linear model (each
arm's least squares exact), hand-worked matches (ties, caliper, ratio, greedy), hand-worked uplift and Qini curves
and their scores. (The old package's Python boundary tests, `python/mojolearn/tests/test_causal_*.py`, are deleted
with it; the adapter's are under `python_capi/tests/`.)

## The comparison to run later (not run)

Correctness, not bit equality, against the field's reference at pinned settings:

- IPW: DoWhy 0.12 `CausalModel(...).estimate_effect(method_name="backdoor.propensity_score_weighting",
  method_params={"weighting_scheme": "ips_normalized_weight"})` (Hajek) and `"ips_weight"` (Horvitz-Thompson), with
  `propensity_score_model=sklearn.linear_model.LogisticRegression(C=1.0, tol=1e-4, max_iter=1000)` and the same clip
  bounds; compare the estimate (1e-4 relative: the propensity solvers differ in their stopping test).
- AIPW: econml 0.15 `DRLearner(model_propensity=LogisticRegression(C=1), model_regression=LinearRegression(),
  model_final=StatsModelsLinearRegression(), cv=<the same fold labels passed as an iterable of splits>,
  min_propensity=1e-6)`; econml's outcome model is one regression on (X, W, T), so compare against a two-model
  AIPW built from econml's `_ModelNuisance` replaced by per-arm LinearRegression, or against `zepid.AIPTW` with
  per-arm outcome models. Compare `ate_`, `ate_stderr_` and the final coefficients.
- Matching: causalml 0.15 `NearestNeighborMatch(caliper=..., replace=..., ratio=..., shuffle=False)` on one score
  column; ties differ by construction (causalml takes the first index pandas finds), so compare on untied scores.
- Meta-learners: econml `SLearner(overall_model=LinearRegression())`, `TLearner(models=LinearRegression())`,
  `XLearner(models=LinearRegression(), propensity_model=LogisticRegression(C=1))`: effects to 1e-4.
- Curves: scikit-uplift 0.5 `sklift.metrics` functions of the same names on the same inputs: exact on integer
  outcomes, 1e-12 relative otherwise.
- Cost: the same calls timed on the same box at the pinned settings, our arm the host binding.
