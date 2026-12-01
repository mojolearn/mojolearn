# survx: the edits to shared files the integrator makes (lane nf-survx, 2026-12-01)

The lane created only new files. Everything below is an edit to a shared file (or a generated file) that the
integrator makes on the integration branch. Nothing here is compiled or run yet.

## 1. New files outside the lane's list (said here so they are not a surprise)

The host-family convention fixes two names that the create list (`bindings/survx_*`) does not cover; the lane
created them as new files, owned by survx only:
- `bindings/_mojolearn_x_survx_host.mojo` (the module body `build__mojolearn_x_survx_host`)
- `bindings/build_x_survx_host.sh` (the two-line shim to `bindings/build_host_family.sh x_survx`)

Generate the per-binding entry with the existing tool (it writes `bindings/entry/entry__mojolearn_x_survx_host.mojo`):
`python3 tools/merged_bindings.py entries` (after the merged_groups edit below).

## 2. Package names

- `python/mojolearn/__init__.py` `_LAZY_NAMES`, after the `_expansion_stats` block:
  ```
      # lane nf-survx (2026-12-01): competing risks and parametric survival (python/mojolearn/survx.py)
      "survx": None,
      "AalenJohansenFitter": ".survx", "FineGrayFitter": ".survx", "CauseSpecificCoxFitter": ".survx",
      "WeibullAFTFitter": ".survx", "ExponentialAFTFitter": ".survx", "LogNormalAFTFitter": ".survx",
      "LogLogisticAFTFitter": ".survx",
  ```
- `python/mojolearn/host_surface.py` `EXPANSION_LANES`: append
  ```
                     # lane nf-survx (2026-12-01): the survx family (python/mojolearn/_surface_survx.py)
                     "survx"
  ```
- Copy `survx/registration/_surface_survx.py` to `python/mojolearn/_surface_survx.py` (literal data; the fragment
  path is fixed by `host_surface.expansion_fragment_path`).

## 3. Build and family registries

- `bindings/merged_groups.json`: a host group with one member, beside `_mojolearn_native_x_stats_host`:
  ```
      "_mojolearn_native_x_survx_host": [
       "_mojolearn_x_survx_host"
      ]
  ```
  and a `_doc` line: `"2026-12-01 (lane nf-survx): _mojolearn_native_x_survx_host holds the one binding
  _mojolearn_x_survx_host (release family survx: Aalen-Johansen, Fine-Gray, cause-specific Cox, AFT models; it compiles
  the survival family's Cox door and tables in as well); new sources, no build has recorded its peak. One more host group."`
- `bindings/development_groups.json`, host side, after `"x_stats"`:
  ```
        "x_survx": [
          "_mojolearn_x_survx_host"
        ],
  ```
- `bindings/release_families.json`:
  - `families`: `"survx": ["_mojolearn_x_survx_host"]` (after `"stats"`);
  - `python.rules`: `["survx.py", "survx"]`, `["_survx*.py", "survx"]`, `["_surface_survx.py", "survx"]`, and
    `["tests/test_survx_*.py", "-"]` only if the existing `["tests/*", "-"]` rule does not already cover it (it does);
  - then `python3 tools/release_families.py derive --write` for `lanes`, `lane_shared` and `shared_sets` (the four
    lanes are declared in `bindings/lane_tests/survx.json`, so they derive to `survx` alone).
  - Note for the change rule: a change to `survival/cox.mojo`, `survival/km.mojo`, `survival/scan.mojo`,
    `survival/common.mojo`, `survival/run.mojo` or `bindings/survival_cox_door.mojo` / `survival_unpack.mojo` changes
    this binding too (they are compiled into it), so it rebuilds survx; the binding's source closure says so.
- `tools/release_github_build.py`, the job table, beside the stats host row:
  ```
      # lane nf-survx (2026-12-01): the survx family's host group (it compiles the survival Cox door and tables in) starts
      # at the survival host's row; no RECORDED_UNIT_PEAK_GIB row until a build records its peak.
      ("host", "_mojolearn_native_x_survx_host", "cuda"): 14, ("host", "_mojolearn_native_x_survx_host", "hip"): 13,
  ```
- Any packaging list that enumerates host bindings by name (the wheel audit and pack lists; grep for
  `_mojolearn_x_stats_host` and add `_mojolearn_x_survx_host` beside each).

## 4. Verification

- Lanes: `tools/identity_lanes/survx.py` (fn-survx-aj, fn-survx-finegray, fn-survx-csh, fn-survx-aft), declared in
  `bindings/lane_tests/survx.json` (all `survx`). All four are one-sided (missing gpu) and batch-declared n/a like the
  survival function lanes.
- `tools/identity_break.py` `LANE_REVISIONS` (new lanes, RECORD OWED):
  ```
      "fn-survx-aj": "nf-survx-20261201-1",
      "fn-survx-finegray": "nf-survx-20261201-1",
      "fn-survx-csh": "nf-survx-20261201-1",
      "fn-survx-aft": "nf-survx-20261201-1",
  ```
  Floors: none set by the lane (the first record sets them).
- `tools/identity_lanes/coverage_sabotage.tsv` (TAB separated: arm, patch, bindings, side, lanes, why):
  ```
  coverage-survx-aj-variance	survx/sabotage/aj_variance.patch	build_x_survx_host	cpu	fn-survx-aj	survx/aj.mojo aj_var_terms_body divides the second variance term by n^2 for n^3 (lane nf-survx): every variance_ and band of the lane moves. Not yet measured.
  coverage-survx-aj-increment	survx/sabotage/aj_increment.patch	build_x_survx_host	cpu	fn-survx-aj	survx/aj.mojo aj_increment_body weights a row's cause hazard by S(t_s) for S(t_{s-1}) (lane nf-survx): every cumulative incidence moves. Not yet measured.
  coverage-survx-fg-weight	survx/sabotage/fg_weight.patch	build_x_survx_host	cpu	fn-survx-finegray	survx/finegray.mojo fg_rows_body divides the IPCW weight by G(T_i) for G(T_i-) (lane nf-survx): the weights of competing subjects with a censoring at their own time move, so the coefficients and every curve move. Not yet measured.
  coverage-survx-csh-order	survx/sabotage/csh_order.patch	build_x_survx_host	cpu	fn-survx-csh	survx/csh.mojo csh_row_body reads the survival after the first cause's step at that time (lane nf-survx): both causes' cumulative incidence moves. Not yet measured.
  coverage-survx-aft-loglogistic	survx/sabotage/aft_loglogistic.patch	build_x_survx_host	cpu	fn-survx-aft	survx/aft.mojo aft_g halves the log-logistic censored score (lane nf-survx): the log-logistic part's parameters and predictions move. Not yet measured.
  coverage-survx-aft-lognormal-tail	survx/sabotage/aft_lognormal_tail.patch	build_x_survx_host	cpu	fn-survx-aft	survx/aft.mojo log_q reads the two-sided tail for Q(w), w >= 0 (lane nf-survx): the log-normal part's fit and predictions move. Not yet measured.
  ```
  Every patch was checked with `git apply --check` against the lane's head.
- Native checks: copy `survx/registration/native_check_survx.mojo` to `checks/native_tests/survx_check.mojo`
  (`# native-check: cpu`; it runs `survx/checks/survx_checks.mojo` `run_checks()`). The standalone runner is
  `survx/checks/run_survx_checks.mojo`.
- Python boundary tests: `python/mojolearn/tests/test_survx_boundary.py` (needs the built host binding).

## 5. Docs and README

- `docs-site/`: an API page for the module `mojolearn.survx` with the seven public names (the module `__all__`), in the
  survival section after `CoxPHFitter`; until the lanes are recorded and the comparison of docs/families/survx.md is
  run, list the seven names in `docs-site/api_exclude.txt` with reason "new family survx, not yet verified".
- README family table: a row "Competing risks and parametric survival | AalenJohansenFitter, FineGrayFitter,
  CauseSpecificCoxFitter, Weibull/Exponential/LogNormal/LogLogistic AFTFitter | CPU" after the survival row, when the
  family is verified.

## 6. Depends on

- No other nf lane. It depends on the `survival` family's existing functions, called unchanged:
  `survival.km.km_fit`, `km_event_table`, `km_sorted`; `survival.common` (sort, segments, portable math, tails);
  `survival.scan.seg_scan`, `fixed_column_sums`, `flag_starts`; `survival.cox` (`column_moments`, `cholesky`,
  `chol_solve`, `chol_inverse`, `CoxStep`, `cox_step_from_sums`, `tri_index`, `tri_count`, `COX_SURVIVAL_FUNCTION`);
  `survival.run` (`CoxPredictRequest`, `cox_predict_host`); `bindings/survival_cox_door.mojo` (`survival_cox_fit`,
  `_Mat`, `_mat`, `_text`, `_option`, `_percent`); `bindings/survival_unpack.mojo` (`_vec`, `_Vec`, `_weights`,
  `_events`, `_ones`, `_f64_out`, `_device`, `_alpha`); `core/tails64.mojo` (`normal_sf2`, `log1p64`, `log_gamma`).
  A signature change to any of these must update survx in the same change.

## 7. What should later move into `survival`

- `survx/common.mojo` `prefix_columns`, `int_offsets`, `codes_admissible`, `distinct_causes`: general table helpers
  that belong in `survival/common.mojo` / `survival/scan.mojo`.
- The survival Cox door's PACK (the summary dict, the z / p / interval loop) is repeated in
  `bindings/survx_aft_door.mojo` for the AFT parameters; one shared PACK helper in `bindings/survival_unpack.mojo`
  taking (params, variance, alpha) would serve both.
- The error-class mapping of `bindings/survx_family_door.mojo` `survx_python_error` is a copy of
  `bindings/survival_family_door.mojo` `survival_python_error` (importing that file would compile the survival
  family's whole dispatch, Kaplan-Meier and metrics doors included, into the survx binding).
- If the survival family gains a GPU route for the Fine-Gray rows (the Cox fit already has one), `fg_expand` moves
  next to the Cox model and FineGrayFitter becomes a survival estimator with `device=` like CoxPHFitter.

## Coverage round (2026-12-01)

Lane cov-nf-b (fork cov-nf-b-cpuonly). Nothing compiled or run; RECORD OWED with the family's lanes.

### `tools/identity_lanes/coverage_sabotage.tsv`: append under the family's comment line

```
coverage-survx-aft-weibull-event	survx/sabotage/aft_weibull_event.patch	build_x_survx_host	cpu	fn-survx-aft	survx/aft.mojo aft_g halves the event row's g' of the Weibull and exponential likelihood (lane cov-nf-b): the weibull, weibull_w, exponential and intercept parts' parameters and predictions move. Not yet measured.
coverage-survx-aft-percentile	survx/sabotage/aft_percentile.patch	build_x_survx_host	cpu	fn-survx-aft	survx/aft.mojo aft_quantile_eps adds 1e-3 to the Weibull / exponential quantile eps (lane cov-nf-b): predict_median and predict_percentile of the weibull, weibull_w and exponential parts move. Not yet measured.
coverage-survx-aft-expectation	survx/sabotage/aft_expectation.patch	build_x_survx_host	cpu	fn-survx-aft	survx/aft.mojo aft_expectation reads Gamma(1 + sigma / 2) for the Weibull mean (lane cov-nf-b): predict_expectation of the weibull and weibull_w parts moves. Not yet measured.
coverage-survx-aft-predict-hazard	survx/sabotage/aft_predict_hazard.patch	build_x_survx_host	cpu	fn-survx-aft	survx/aft.mojo aft_predict_body scales w by 0.999 in the Weibull / exponential cumulative hazard (lane cov-nf-b): predict_survival_function and predict_cumulative_hazard of the weibull, weibull_w and exponential parts move. Not yet measured.
coverage-survx-aj-read	survx/sabotage/aj_read.patch	build_x_survx_host	cpu	fn-survx-aj	survx/aj.mojo aj_read adds 1e-9 to every read incidence (lane cov-nf-b): cumulative_density_at_times of every part moves. Not yet measured.
coverage-survx-aj-band	survx/sabotage/aj_band.patch	build_x_survx_host	cpu	fn-survx-aj	survx/aj.mojo aj_band halves r in the upper log(-log) bound (lane cov-nf-b): confidence_interval_ of the plain and entry parts moves. Not yet measured.
coverage-survx-fg-predict	survx/sabotage/fg_predict.patch	build_x_survx_host	cpu	fn-survx-finegray	survx/finegray.mojo fg_one_minus scales the survival-scale curve by 0.999 (lane cov-nf-b): predict_cumulative_incidence of both parts moves. Not yet measured.
coverage-survx-cox-gradient	survival/sabotage/cox_gradient.patch	build_x_survx_host	cpu	fn-survx-finegray,fn-survx-csh	survival/cox.mojo cox_group_body, the survival family's Cox body that the survx host binding compiles in for the Fine-Gray and cause-specific fits (the survival arm coverage-survival-cox-gradient's patch, built into the survx binding; lane cov-nf-b): every coefficient, variance and prediction of both lanes moves. Not yet measured.
```

### Digest (no shared edit needed)

- `python/mojolearn/_digest_rows_survx.py` (new; matches the `_digest_rows_*.py` rule of `bindings/release_families.json`, family `shared`): the fit records leave `digest_` and enter `training_digest_`; CauseSpecificCoxFitter is hashed through `_fitters`.
- Proposed to the owner of `python/mojolearn/_digest_fields.py` (lane cov-audit-all), optional: the public names `iterations_`, `log_likelihood_`, `log_likelihood_null_`, `AIC_`, `BIC_`, `AIC_partial_`, `score_`, `concordance_index_` in `TRAINING` (then the per-class rows here can go); and a walk rule for a dictionary with integer keys (then `_fitters` can go).
- `docs/api/DIGEST_FIELDS.md` is regenerated by `tools/gen_digest_fields.py` (RUN OWED).
- Compile: `bindings/survx_cr_door.mojo` changed (`survx_cs_fit` keeps `_fitters`): `_mojolearn_native_x_survx_host`.
