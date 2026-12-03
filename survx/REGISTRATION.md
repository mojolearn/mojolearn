# survx: the edits to shared files the integrator makes (lane nf-survx, 2026-12-01)

The lane created only new files. Everything below is an edit to a shared file (or a generated file) that the
integrator makes on the integration branch. Nothing here is compiled or run yet.

## 1. New files outside the lane's list (said here so they are not a surprise)

The host-family convention fixes two names that the create list (`bindings/survx_*`) does not cover; the lane
created them as new files, owned by survx only:
- `bindings/_mojolearn_x_survx_host.mojo` (the module body `build__mojolearn_x_survx_host`)
- `bindings/build_x_survx_host.sh` (the two-line shim to `bindings/build_host_family.sh x_survx`)

Generate the per-binding entry with the existing tool (it writes `build/entry/entry__mojolearn_x_survx_host.mojo`):
the per-binding build (`tools/merged_bindings.py entry`) (after the merged_groups edit below).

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

## GPU-gap round (2026-12-01)

Lane cov-nf-b (fork cov-nf-b-cpuonly, survx part), after Andrew's GPU-gap order (every method gets a GPU path, one
body for both columns). Nothing compiled or run (Andrew's no-compile order). The binary64 words are lane cov-nf-c's
`core/d64_words.mojo` (cherry-picked onto lane/cov-nf-b, 30f101c2d5: ONE copy for the merge).

### What runs where now

- Reads (`predict_*`, `cumulative_density_at_times`, `predict_cumulative_incidence`): ONE body per read in
  `survx/reads.mojo` over binary64 words, run by the host column (`survx_reads_host`) and by the new GPU image
  `_mojolearn_x_survx` (`survx/survx_device.mojo`, one row per thread). The host words are unchanged (statement for
  statement the float64 bodies they replace: `survx/dmath.mojo` for log Gamma, Q(a, x), the normal tail, log1p).
- AFT fits: the per-row terms are ONE body (`survx/aft_body.mojo`); `aft_newton` is generic over the column
  (`AftSteps` host, `DeviceAftSteps` device: the survival family's Cox pattern, one P-word upload and one sums download
  per Newton evaluation). Host words unchanged.
- Fine-Gray and cause-specific Cox fits: the Cox steps run on the survival family's GPU image (`survival_gpu_image`,
  now connected into the survx context) through the survival Cox door, on the caller's device.
- LEFT ON THE HOST (owed to kernels): the Aalen-Johansen fit (device='gpu' refused by name; its lane stays
  one-sided), the Fine-Gray row expansion (`fg_expand`) before its Cox fit, and each AFT fit's prepare (moments,
  standardizing, log times, start sums, timeline sort) and P x P Newton algebra.
- Removed: the float64 bodies the one-body code replaces (survx/aft.mojo `softplus`, `sigmoid`, `_mills_series`,
  `log_q`, `mills`, `aft_g`, `aft_row_body`, `aft_expectation`, `aft_predict_body`, `aft_predict`; survx/aj.mojo
  `aj_read`; survx/finegray.mojo `fg_one_minus`; the whole of survx/csh.mojo), and the survival host predict + host
  1 - S of the Fine-Gray read (now one body).

### `bindings/merged_groups.json`

- `dirs.fast.groups` and `dirs.identical.groups`: add `"_mojolearn_native_survx": ["_mojolearn_x_survx"]` beside
  `_mojolearn_native_survival`; add a `_doc` line: "2026-12-01 (lane cov-nf-b, GPU-gap round): _mojolearn_native_survx
  holds the survx family's GPU binding _mojolearn_x_survx (the reads and the AFT fits on the device; darwin_metal1 like
  every family GPU binding); no build has recorded its peak."
- `darwin_metal1`: add `"_mojolearn_x_survx"` after `"_mojolearn_x_survival"`.

### `bindings/development_groups.json`

- `groups.identical`: add `"x_survx": ["_mojolearn_x_survx"]` (the host section keeps `x_survx`).

### `bindings/release_families.json`

- family `survx`: `["_mojolearn_x_survx", "_mojolearn_x_survx_host"]`.
- run `python3 tools/release_families.py derive --write` (the survx lanes now declare `["survival", "survx"]` in
  `bindings/lane_tests/survx.json`: they load the survival GPU image).

### Generated (orchestrator)

- `python3 tools/host_routes_table.py --write` (`python/mojolearn/_surface_survx.py` now names the GPU binding).
- the per-binding build (`tools/merged_bindings.py entry`) (`build/entry/entry__mojolearn_x_survx.mojo` was written by hand in
  the generator's form).

### `tools/identity_lanes/coverage_sabotage.tsv`

REPLACE the six nf-survx rows (coverage-survx-aj-variance, -aj-increment, -fg-weight, -csh-order, -aft-loglogistic,
-aft-lognormal-tail) and do NOT append the coverage-round rows above: the rows below supersede them. Every patch
applies to this branch (`git apply --check`).

```
coverage-survx-aj-variance	survx/sabotage/aj_variance.patch	build_x_survx_host	cpu	fn-survx-aj	survx/aj.mojo aj_var_terms_body divides the second variance term by n^2 for n^3 (lane nf-survx): every variance_ and band of the lane moves. The Aalen-Johansen fit is host only (its lane is one-sided). (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aj-increment	survx/sabotage/aj_increment.patch	build_x_survx_host	cpu	fn-survx-aj	survx/aj.mojo aj_increment_body weights a row's cause hazard by S(t_s) for S(t_{s-1}) (lane nf-survx): every cumulative incidence moves. Host only fit (one-sided lane). (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-fg-weight	survx/sabotage/fg_weight.patch	build_x_survx_host	cpu+gpu	fn-survx-finegray	survx/finegray.mojo fg_rows_body divides the IPCW weight by G(T_i) for G(T_i-) (lane nf-survx): the row expansion runs on the host for both sides (owed to kernels), so the coefficients and every curve move on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-csh-order	survx/sabotage/csh_order.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-csh	survx/reads.mojo csh_read_body (one body, both columns) reads the survival after the first cause's step at that time (lane nf-survx, re-cut by cov-nf-b for the GPU-gap round): both causes' cumulative incidence moves on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aft-loglogistic	survx/sabotage/aft_loglogistic.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aft	survx/aft_body.mojo d_aft_g halves the log-logistic censored score (one body, both columns; re-cut by cov-nf-b): the loglogistic part's parameters and predictions move on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aft-lognormal-tail	survx/sabotage/aft_lognormal_tail.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aft	survx/dmath.mojo d_log_q reads the two-sided tail for Q(w), w >= 0 (one body, both columns; re-cut by cov-nf-b): the lognormal part's fit and predictions move on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aft-weibull-event	survx/sabotage/aft_weibull_event.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aft	survx/aft_body.mojo d_aft_g halves the event row's g' of the Weibull and exponential likelihood (re-cut onto the one body): the weibull, weibull_w, exponential and intercept parts move on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aft-percentile	survx/sabotage/aft_percentile.patch	build_x_survx_host	cpu+gpu	fn-survx-aft	survx/aft.mojo aft_quantile_eps adds 1e-3 to the Weibull / exponential quantile eps: a per-call host scalar the door hands both columns, so predict_median and predict_percentile move on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aft-expectation	survx/sabotage/aft_expectation.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aft	survx/dmath.mojo d_aft_expectation reads Gamma(1 + sigma / 2) for the Weibull mean (one body, both columns): predict_expectation of the weibull and weibull_w parts moves on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aft-predict-hazard	survx/sabotage/aft_predict_hazard.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aft	survx/reads.mojo aft_read_body scales w by 0.999 in the Weibull / exponential cumulative hazard (one body, both columns): the survival and hazard reads move on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aj-read	survx/sabotage/aj_read.patch	build_x_survx,build_x_survx_host	cpu	fn-survx-aj	survx/reads.mojo aj_read_body adds 1e-9 to every read incidence (one body, both columns; the AJ lane is one-sided, so only its host side is judged): cumulative_density_at_times of every part moves. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aj-band	survx/sabotage/aj_band.patch	build_x_survx_host	cpu	fn-survx-aj	survx/aj.mojo aj_band halves r in the upper log(-log) bound: confidence_interval_ of the plain and entry parts moves (host only fit, one-sided lane). (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-fg-predict	survx/sabotage/fg_predict.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-finegray	survx/reads.mojo fg_read_body scales the survival-scale curve by 0.999 before 1 - S (one body, both columns): predict_cumulative_incidence of both parts moves on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-cox-gradient	survival/sabotage/cox_gradient.patch	build_x_survx_host,build_x_survival	cpu+gpu	fn-survx-finegray,fn-survx-csh	survival/cox.mojo cox_group_body, the survival family's Cox body that the survx host binding compiles in (host column) and the survival GPU image runs (device column) for the Fine-Gray and cause-specific fits: every coefficient, variance and prediction of both lanes moves on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aft-read-gpu	survx/sabotage/aft_read_gpu.patch	build_x_survx	gpu	fn-survx-aft	survx/survx_device.mojo k_survx_aft flips the last bit of each row's first read word (the device column only): the read parts of every AFT model move on the device side, the host side stays put. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aft-rows-gpu	survx/sabotage/aft_rows_gpu.patch	build_x_survx	gpu	fn-survx-aft	survx/survx_device.mojo k_survx_aft_rows flips bit 30 of each row's intercept gradient term (the device column only): the device Newton steps move the fitted parameters of every AFT part on the device side, the host side stays put. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-csh-read-gpu	survx/sabotage/csh_read_gpu.patch	build_x_survx	gpu	fn-survx-csh	survx/survx_device.mojo k_survx_csh flips the last bit of each subject's first incidence word (the device column only): predict_cumulative_incidence moves on the device side. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-fg-read-gpu	survx/sabotage/fg_read_gpu.patch	build_x_survx	gpu	fn-survx-finegray	survx/survx_device.mojo k_survx_fg flips the last bit of each subject's first incidence word (the device column only): predict_cumulative_incidence moves on the device side. (lane cov-nf-b, GPU-gap round). Not yet measured.
```

### Compile (orchestrator)

- `_mojolearn_native_x_survx_host` (host: survx/reads.mojo, aft_body.mojo, dmath.mojo, core/d64_words.mojo,
  core/soft_f64.mojo) and the new GPU group `_mojolearn_native_survx` (`sh bindings/build_x_survx.sh`: survx/
  survx_device.mojo, which imports survival/survival_device.mojo for `dev_colsum` and `Scratch`), every target and
  the Apple unit (Metal: no Float64 in any survx kernel; the words are integer soft binary64).
- Native check `checks/native_tests/survx_check.mojo` (the reads through `survx_reads_host`).

### GPU-gap round, items 3 and 4 (AFT preparation and Newton on the device)

The AFT fit's preparation (moments by the survival family's device kernels and sums, standardizing, log times, the
start's two passes, the timeline by a device sort) and its Newton schedule (survx/aft_newton.mojo: the step, the
damped Cholesky direction, the candidate and the acceptance as bodies over one state of words) now run on the
device with no host step inside an iteration: one two-word flag read per evaluation, the final state downloaded
once for the P x P variance finish (`aft_finish`, the host finish of both columns). The host column runs the same
bodies (`aft_newton_host`). Host bits: unchanged by intent (the same operations in the same order; `dmax` for the
damping's largest diagonal). Removed: survx/aft.mojo `AftEvaluator`, `aft_penalize`, `aft_direction`,
`AftSteps.evaluate` and the float64 Newton loop. Re-cut: aft_rows_gpu. New rows:

```
coverage-survx-aft-newton-candidate	survx/sabotage/aft_newton_candidate.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aft	survx/aft_newton.mojo aft_candidate_body takes 0.999 t delta (one body: the host driver and the device's one-thread kernel): every AFT part's Newton path, parameters and predictions move on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aft-start-mean	survx/sabotage/aft_start_mean.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aft	survx/aft_body.mojo aft_start_mid_body starts the intercept at 0.999 ybar (one body, both columns' preparation): every AFT part's Newton path and fitted words move on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
```

### GPU-gap round, item 2 (the Fine-Gray rows on the device)

survx/finegray.mojo is now bodies over binary64 words and Int32 indices (`fg_table_body`, `fg_shift_body`,
`fg_total_body`, `fg_terms_body`, `fg_curve_body`, `fg_flag_body`, `fg_qmax_body`, `fg_count_body`,
`fg_rows_body`), run by the host column (`fg_expand`) and by the GPU image (survx/survx_device.mojo
`fg_expand_device`: the survival family's Sorter, unique segments, `dev_seg_scan` and the integer exclusive scan
between them; t_max by a tree of chunk maxima, exact in any order). The door asks the image for the rows with room
for one row per subject and, when the expansion is longer, once more with the exact room (`_fg_rows_on_image`,
bindings/survx_cr_door.mojo). Host bits unchanged by intent (the same operations in the same order; the offsets
are the same integers). The fg_weight row of the GPU-gap section above now targets survx/finegray.mojo's word body
(re-cut; still cpu+gpu, now with bindings build_x_survx,build_x_survx_host). New row:

```
coverage-survx-fg-rows-gpu	survx/sabotage/fg_rows_gpu.patch	build_x_survx	gpu	fn-survx-finegray	survx/survx_device.mojo k_fg_rows flips bit 20 of each subject's first row weight (the device column only): the Fine-Gray fit's coefficients and curves move on the device side (lane cov-nf-b, GPU-gap round). Not yet measured.
```

### GPU-gap round, item 1 (the Aalen-Johansen fit on the device)

The lead's decision (2026-12-01): survx's own event-table and all-cause curve bodies. survx/aj.mojo no longer calls
survival/km.mojo: the keys, the base key, the table rows, km's blocked at-risk scan, km's product-limit log terms
and scan, the increments, the variance terms and the output read are ONE word body each, run by `aj_fit` (host)
and `aj_fit_device` (survx/survx_device.mojo: core/device_sort64.mojo's (key, index) order, the survival family's
unique segments and `dev_seg_scan`). The fold orders are km's and survx's own as before (km's chunked scans with
chunk-order offsets; survival/scan.mojo's prefixes), so the host words are unchanged by intent: AJ CPU bits do not
change. device='gpu' is admitted; fn-survx-aj records both sides (its `_one_sided` is removed).

For the survival family's owner (not edited here): survival/km.mojo may later call survx's body
(survx/aj.mojo `aj_rows_body`, `aj_removed_part_body` .. `aj_km_scan_body`) to remove the duplicate KM arithmetic.

Rows (they supersede the aj-* rows above):

```
coverage-survx-aj-variance	survx/sabotage/aj_variance.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aj	survx/aj.mojo aj_var_terms_body divides the second variance term by n^2 for n^3 (one word body, both columns): every variance_ and band of fn-survx-aj moves on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aj-increment	survx/sabotage/aj_increment.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aj	survx/aj.mojo aj_increment_body weights a row's cause hazard by S(t_s) for S(t_{s-1}) (one word body, both columns): every cumulative incidence moves on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aj-band	survx/sabotage/aj_band.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aj	survx/aj.mojo aj_out_body halves r in the upper log(-log) bound (one word body, both columns): confidence_interval_ of the plain and entry parts moves on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aj-read	survx/sabotage/aj_read.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aj	survx/reads.mojo aj_read_body adds 1e-9 to every read incidence (one body, both columns): cumulative_density_at_times of every part moves on both sides (fn-survx-aj now records both). (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aj-km-curve	survx/sabotage/aj_km_curve.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aj	survx/aj.mojo aj_km_terms_body divides the Kaplan-Meier log term by n + 1 (one word body, both columns): the all-cause curve and with it every incidence, variance and band move on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aj-risk	survx/sabotage/aj_risk.patch	build_x_survx,build_x_survx_host	cpu+gpu	fn-survx-aj	survx/aj.mojo aj_risk_body adds 1 to every at-risk weight (one word body, both columns): event_table_ and every estimate move on both sides. (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-survx-aj-out-gpu	survx/sabotage/aj_out_gpu.patch	build_x_survx	gpu	fn-survx-aj	survx/survx_device.mojo k_aj_out flips the last bit of every output incidence word (the device column only): cumulative_density_ moves on the device side (lane cov-nf-b, GPU-gap round). Not yet measured.
```
