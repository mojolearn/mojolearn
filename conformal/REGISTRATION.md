# conformal: what the integrator registers (lane nf-conformal, 2026-12-01)

The lane created files only under its own names and edited no shared file. Everything below is the integrator's,
in this order. Nothing here was compiled or run (RECORD OWED for every lane).

## 1. Renames (`git mv`, then fix the one header comment each names)

| from | to |
|---|---|
| `bindings/conformal_x_host_door.mojo` | `bindings/_mojolearn_x_conformal_host.mojo` (module body `build__mojolearn_x_conformal_host`) |
| `bindings/conformal_build_x_host.sh` | `bindings/build_x_conformal_host.sh` (the two-line shim to `build_host_family.sh x_conformal`) |
| `python/mojolearn/_conformal_surface.py` | `python/mojolearn/_surface_conformal.py` |
| `python/mojolearn/_conformal_expansion.py` | `python/mojolearn/_expansion_conformal.py` |
| `conformal/checks/conformal_native_check.mojo` | `checks/native_tests/conformal.mojo` (`# native-check: cpu`) |

Then the per-binding build (`tools/merged_bindings.py entry`) (writes `build/entry/entry__mojolearn_x_conformal_host.mojo`).

## 2. Binding registries

`bindings/merged_groups.json` (host set; a `_doc` line like stats-kit-2's):

```json
    "_mojolearn_native_x_conformal_host": [
     "_mojolearn_x_conformal_host"
    ],
```

`bindings/development_groups.json` (host set):

```json
      "x_conformal": [
        "_mojolearn_x_conformal_host"
      ],
```

`bindings/release_families.json`:

- `families`: `"conformal": ["_mojolearn_x_conformal_host"]`
- `lanes`: `"fn-conformal-split-regression": "conformal"`, `"fn-conformal-split-classification": "conformal"`,
  `"fn-conformal-cross": "conformal"`, `"fn-conformal-cqr": "conformal"`, `"fn-conformal-aci": "conformal"`,
  `"fn-conformal-split-estimators": "conformal"` (its tested set is declared in `bindings/lane_tests/conformal.json`
  as `[conformal, linear]`; `derive --write` keeps the declaration)
- `python` rules: `["conformal.py", "conformal"]`, `["_conformal*.py", "conformal"]`,
  `["_surface_conformal.py", "conformal"]`, `["_expansion_conformal.py", "conformal"]`

`tools/release_github_build.py`:

- peak row beside the stats host's: `("host", "_mojolearn_native_x_conformal_host", "cuda"): 14,
  ("host", "_mojolearn_native_x_conformal_host", "hip"): 13,` (no RECORDED_UNIT_PEAK_GIB row until a build records it)
- `MERGED_JOBS_PER_SET`: one more host compile (comment line: "Lane nf-conformal (2026-12-01) adds one host compile
  (the conformal host)").

Packaging: the host builders find the binding by its family name; add `x_conformal` wherever the survival or stats
host family is listed by name in the Linux and macOS build sets and wheel lists if the integrator's list is literal
(the lane found no literal `x_stats_host` in `packaging/`, so none may be needed).

## 3. Python registries

`python/mojolearn/__init__.py`: the lazy submodule, as fft's:

```python
    # lane nf-conformal (2026-12-01): conformal prediction (MAPIE's names), loaded on first touch
    "conformal": None,
```

and `"conformal",` in the public name list beside `"fft",`.

`python/mojolearn/_families.py`:

- `load_all()` list, after `"fft",`: `"conformal", "_conformal_estimators",` (the wrappers' module connects the
  native estimator entry and loads linear; `load_all` is verify's, which loads every family anyway)
- the expansion door tuple: `"_expansion_conformal",  # lane nf-conformal`
- the list of door modules and the modules their names live in:
  `"_expansion_conformal", "conformal", "_conformal_door", "_conformal_estimators",`

`python/mojolearn/host_surface.py` `EXPANSION_LANES`: `"conformal"` (comment: `# lane nf-conformal (2026-12-01):
mojolearn.conformal (_surface_conformal.py)`); `python/mojolearn/_host_routes.py` `EXPANSION_LANES`: `'conformal'`
(regenerate it if it is generated). `GPU_BINDINGS` is empty: no route, no `_backend._MODULES` GPU row.

Public names (module `mojolearn.conformal`): `split_conformal_interval`, `split_conformal_set`,
`regression_coverage_score`, `regression_mean_width_score`, `classification_coverage_score`,
`classification_mean_width_score`, `conformal_folds`, `cross_conformal_interval`, `conformalized_quantile_interval`,
`adaptive_conformal_interval`, `SplitConformalRegressor`, `SplitConformalClassifier`, `CrossConformalRegressor`,
`ConformalizedQuantileRegressor` (the four classes are lazy names of `_conformal_estimators.py`).

## 4. Verification

Lanes (`tools/identity_lanes/conformal.py`, all one-sided, missing the GPU side; batch n/a declared):
`fn-conformal-split-regression` (@floor rows 400), `fn-conformal-split-classification`, `fn-conformal-cross`,
`fn-conformal-cqr`, `fn-conformal-aci` (@floor steps 300), `fn-conformal-split-estimators`. New lanes: no
`LANE_REVISIONS` entry is needed for a first record; if the integrator's gate wants one, use
`"nf-conformal-20261201-1"` with the `NON_SIZE_REVISIONS` sentence "2026-12-01 (lane nf-conformal): new lane;
fixture sizes as written".

The fragment loads BEFORE `functions.py` (id order): it reads `_functions_d` and `_functions_resident` only inside the
lane bodies, and defines its own `_CONFORMAL_BATCH_NA`.

Sabotage rows for `tools/identity_lanes/coverage_sabotage.tsv` (TAB separated: arm, patch, bindings, side, lanes,
why):

```
coverage-conformal-rank	conformal/sabotage/rank_low.patch	build_x_conformal_host	cpu	fn-conformal-split-regression,fn-conformal-split-classification,fn-conformal-cross,fn-conformal-cqr,fn-conformal-aci,fn-conformal-split-estimators	conformal/common.mojo rank_at_least returns one rank too low (lane nf-conformal): every conformal quantile of the family moves. Not yet measured.
coverage-conformal-normalized	conformal/sabotage/normalized_scale.patch	build_x_conformal_host	cpu	fn-conformal-split-regression	conformal/split.mojo score_body drops the scale from the residual_normalized score (lane nf-conformal): part normalized moves. Not yet measured.
coverage-conformal-aps	conformal/sabotage/aps_cum.patch	build_x_conformal_host	cpu	fn-conformal-split-classification	conformal/classify.mojo class_scores leaves the true class out of its own cumulative score (lane nf-conformal): the APS and RAPS parts move. Not yet measured.
coverage-conformal-width	conformal/sabotage/width_mean.patch	build_x_conformal_host	cpu	fn-conformal-split-regression	conformal/metrics.mojo regression_width divides by n + 1 (lane nf-conformal): part width moves. Not yet measured.
coverage-conformal-wrapper	conformal/sabotage/wrapper_scores.patch	build_x_conformal_host	cpu	fn-conformal-split-estimators	bindings/conformal_estimator_door.mojo scr_conformalize keeps the scores sorted, not as given (lane nf-conformal): part regressor moves. Not yet measured.
coverage-conformal-folds	conformal/sabotage/fold_runs.patch	build_x_conformal_host	cpu	fn-conformal-cross,fn-conformal-split-estimators	conformal/common.mojo fold_of_position deals positions round robin, not in runs (lane nf-conformal): part folds of fn-conformal-cross and part cross of the estimators lane move. Not yet measured.
coverage-conformal-plus	conformal/sabotage/plus_lower_rank.patch	build_x_conformal_host	cpu	fn-conformal-cross	conformal/cross.mojo plus_intervals takes the lower rank one too low (lane nf-conformal): part plus moves. Not yet measured.
coverage-conformal-cross-wrapper	conformal/sabotage/cross_wrapper_fold.patch	build_x_conformal_host	cpu	fn-conformal-split-estimators	bindings/conformal_estimator_door.mojo ccr_fit_conformalize trains each fold model without the NEXT fold (lane nf-conformal; the lane's 180 rows in three equal folds keep the row counts equal): part cross moves. Not yet measured.
coverage-conformal-cqr	conformal/sabotage/cqr_tail_rank.patch	build_x_conformal_host	cpu	fn-conformal-cqr	conformal/cqr.mojo cqr_intervals gives the per-tail corrections the two-sided rank (lane nf-conformal): part tails moves. Not yet measured.
coverage-conformal-aci	conformal/sabotage/aci_update_sign.patch	build_x_conformal_host	cpu	fn-conformal-aci	conformal/aci.mojo aci_run moves the level the wrong way (lane nf-conformal): parts all, window and wild move (fixed has gamma 0 and stays). Not yet measured.
```

## 5. Native checks

`checks/native_tests/conformal.mojo` (after the rename) runs `conformal/checks/conformal_suite.mojo` `run_checks()`:
11 independent cases across the cores (ranks, order statistic, split regression, LAC / APS / RAPS, metrics, fixed
sum, labels, folds, cross, CQR, ACI). Add a row to `tools/ops/native_testsuite_costs.tsv` if the grouping needs one.

Python boundary tests: `python/mojolearn/tests/test_conformal_split.py`, `test_conformal_cross.py`,
`test_conformal_cqr.py`, `test_conformal_aci.py`, `test_conformal_estimators.py`.

## 6. Docs (only once the lanes are recorded and green: "Omit, never caveat")

`docs-site/tools/gen_api.py` row (after survival's):

```python
    ("conformal", "Conformal prediction",
     "Prediction intervals and sets with a finite-sample coverage guarantee: split, cross (CV+, jackknife+), "
     "conformalized quantile regression and adaptive conformal inference, with MAPIE's estimator wrappers.",
     ("mojolearn.conformal", "mojolearn._conformal_estimators"), {"conformal"}),
```

`docs-site/user_guide/index.md`: `conformal` after `survival`, with a user guide page written from the module
docstrings. README table: append to the "statistics and survival" row: ", conformal prediction intervals and sets
(split, CV+ / jackknife+, conformalized quantile regression, adaptive)".

## 7. Depends on other nf lanes

None. The random streams are the tree's existing Philox position map (`core/resample_index_map.mojo`), with this
family's own kind words; nf-randstreams is not needed. The quantile regressor is the existing
`mojolearn.QuantileRegressor`; the native estimator entry is model selection's (release family shared).

## 8. State compiled into this binding (Care: "a second binary")

The binding compiles the conformal sources and, through `bindings/conformal_estimator_door.mojo`, the import closure
of `bindings/prep_native_estimator_door.mojo` (it calls `prep_entry_call` only: the model-selection entry runs in its
own binary). No module state of its own; the shared helpers it imports (`native_loaded_module`'s admitted-module
registry, `host_parallelize`'s region counter) are process-level SharedSlots keyed by name, the same pattern every
host binding already compiles, so a second copy reads the one slot.

## Coverage round (2026-12-01)

Lane cov-nf-c. The four properties for every public name of `mojolearn.conformal`. Nothing compiled or run.

### Sabotage rows (`tools/identity_lanes/coverage_sabotage.tsv`, append after the nf-conformal block; TAB separated)

```
# lane cov-nf-c (2026-12-01): the conformal family's coverage-round arms, RECORD OWED (release only)
coverage-conformal-reg-coverage	conformal/sabotage/reg_coverage_hi.patch	build_x_conformal_host	cpu	fn-conformal-split-regression	conformal/metrics.mojo regression_coverage reads each upper bound as the lower (lane cov-nf-c): regression_coverage_score moves. Not yet measured.
coverage-conformal-class-coverage	conformal/sabotage/class_coverage_label.patch	build_x_conformal_host	cpu	fn-conformal-split-classification	conformal/metrics.mojo class_coverage looks up the next class, not the true one (lane cov-nf-c): classification_coverage_score moves. Not yet measured.
coverage-conformal-class-width	conformal/sabotage/class_width_count.patch	build_x_conformal_host	cpu	fn-conformal-split-classification	conformal/metrics.mojo class_width counts the classes left out of each set (lane cov-nf-c): classification_mean_width_score moves. Not yet measured.
```

Amend two existing rows (their faults sit in bodies the wrappers also run; the estimator lane now reads them):

- `coverage-conformal-aps`: lanes `fn-conformal-split-classification` -> `fn-conformal-split-classification,fn-conformal-split-estimators`
  (SplitConformalClassifier(conformity_score="aps") calibrates through conformal/classify.mojo class_scores).
- `coverage-conformal-cqr`: lanes `fn-conformal-cqr` -> `fn-conformal-cqr,fn-conformal-split-estimators`
  (ConformalizedQuantileRegressor.predict_interval runs conformal/cqr.mojo cqr_intervals with the per-tail correction).

### Other shared files

- `docs/api/DIGEST_FIELDS.md`: regenerate with `python3 tools/gen_digest_fields.py` (it reads the rows this family's module now enters through `_digest_fields.rows`); no hand edit.
- No `LANE_REVISIONS` entry: fn-conformal-split-estimators was never recorded; its fixture grew (each wrapper's
  predict, the four digests).
- `tools/sabotage_patches_apply_check.py` prints the three new patches as ORPHAN until the rows above are in the table.

### Bindings to build

None changed (the wrappers' digest is the shared `digest_` entry; the rows are Python declarations).

## GPU-gap round (2026-12-01)

Lane cov-nf-c-gpu-conformal (branch `lane/cov-nf-c-gpu-conformal`): every one of the 14 public names gets a GPU path
from the same bodies (conformal/words.mojo, float64 as UInt64 words; host column conformal/run.mojo, device column
conformal/device.mojo; one request form conformal/request.mojo; routing bindings/conformal_column_door.mojo). Nothing
compiled. The shared-file lines below are plain additions or amendments; generated files list their command.

### Bindings to build

- NEW GPU binding `_mojolearn_x_conformal`: module body `bindings/_mojolearn_x_conformal.mojo`, build script
  `bindings/build_x_conformal.sh` (identical and fast; NVIDIA, AMD, Metal: `--target-accelerator metal:1` on macOS).
  Generated entry: the per-binding build (`tools/merged_bindings.py entry`) (writes `build/entry/entry__mojolearn_x_conformal.mojo`).
- REBUILD the host binding `_mojolearn_x_conformal_host` (bindings/build_x_conformal_host.sh): new exports
  `x_conformal_run`, `x_conformal_numeric_mode`, `x_conformal_vendor` (the host column behind the GPU names).

### Shared files (exact lines; each mirrors the bayes family's `_mojolearn_x_bayes` line in the same file)

- `bindings/merged_groups.json`: GPU groups (identical and fast directory sets, beside `_mojolearn_native_bayes`):
  `"_mojolearn_native_conformal": ["_mojolearn_x_conformal"]`; `darwin_metal1` list: `"_mojolearn_x_conformal"`;
  `_doc`: `"2026-12-01 (lane cov-nf-c-gpu-conformal): _mojolearn_native_conformal holds the conformal family's GPU
  binding _mojolearn_x_conformal (release family conformal)."`
- `bindings/development_groups.json`: GPU `"x_conformal": ["_mojolearn_x_conformal"]`.
- `bindings/release_families.json` `families`: `"conformal": ["_mojolearn_x_conformal", "_mojolearn_x_conformal_host"]`
  (was the host binding alone).
- `python/mojolearn/_host_routes.py`: regenerate (`python3 tools/host_routes_table.py --write`): adds
  `'_mojolearn_x_conformal'` to the GPU-binding tuples and `'_mojolearn_x_conformal': '_mojolearn_x_conformal_host'`
  to the route maps (python/mojolearn/_surface_conformal.py now declares `GPU_BINDINGS` and `routes`).
- `tools/release_github_build.py` build peaks: `("identical", "_mojolearn_native_conformal", "cuda"): 13,
  ("identical", "_mojolearn_native_conformal", "hip"): 13, ("fast", "_mojolearn_native_conformal", "cuda"): 11,
  ("fast", "_mojolearn_native_conformal", "hip"): 11,` with the comment `# lane cov-nf-c-gpu-conformal (2026-12-01):
  the conformal GPU group starts at the bayes rows; no RECORDED_UNIT_PEAK_GIB row yet.`
- Packaging / smoke lists and `_backend` module lists: every list that names `_mojolearn_x_bayes` gets
  `_mojolearn_x_conformal` beside it.
- `tools/metal_float64_lint_allow.txt` (the lint reaches the foundation's host branches by name from the conformal
  kernels; `python3 tools/metal_float64_lint.py` showed exactly these 4 unlisted sites, all outside conformal/):
  `core/d64_words.mojo:dw  # SAFE-HOST: called only in the host (else) branch of `comptime if is_gpu()` in dadd / dsub / dmul / ddiv / dsqrt / dexp / dlog; a kernel compiles the core/soft_f64 branch`
  `core/d64_words.mojo:dv  # SAFE-HOST: as dw (the host branch of `comptime if is_gpu()`), and the host-only callers of conformal/*.mojo`
  `checks/numerics.mojo:identical_mul64  # SAFE-HOST: reached by name from core/d64_words.mojo dmul's host (else) branch of `comptime if is_gpu()`; the device branch is sf64_mul`
  (If lane cov-nf-c or cov-nf-b already listed them, nothing to add.)
- Native check: `conformal/checks/conformal_device_check.mojo` -> `checks/native_tests/conformal_device.mojo` (the
  suite `conformal/checks/conformal_device_suite.mojo` stays; on a GPU box it compares every request op's device
  and host words, on a CPU build it runs the host side).

### Sabotage rows (`tools/identity_lanes/coverage_sabotage.tsv`; TAB separated)

AMEND (replace each row of the same arm name; the patches were re-cut against the shared word bodies, so each now
moves both columns):

```
coverage-conformal-rank	conformal/sabotage/rank_low.patch	build_x_conformal,build_x_conformal_host	cpu+gpu	fn-conformal-split-regression,fn-conformal-split-classification,fn-conformal-cross,fn-conformal-cqr,fn-conformal-aci,fn-conformal-split-estimators	conformal/common.mojo rank_at_least returns one rank too low (lane nf-conformal): every conformal quantile of the family moves. Re-cut by lane cov-nf-c-gpu-conformal against conformal/words.mojo, the body both columns run: cpu+gpu. Not yet measured.
coverage-conformal-normalized	conformal/sabotage/normalized_scale.patch	build_x_conformal,build_x_conformal_host	cpu+gpu	fn-conformal-split-regression	conformal/split.mojo score_body drops the scale from the residual_normalized score (lane nf-conformal): part normalized moves. Re-cut by lane cov-nf-c-gpu-conformal against conformal/words.mojo, the body both columns run: cpu+gpu. Not yet measured.
coverage-conformal-aps	conformal/sabotage/aps_cum.patch	build_x_conformal,build_x_conformal_host	cpu+gpu	fn-conformal-split-classification	conformal/classify.mojo class_scores leaves the true class out of its own cumulative score (lane nf-conformal): the APS and RAPS parts move. Re-cut by lane cov-nf-c-gpu-conformal against conformal/words.mojo, the body both columns run: cpu+gpu. Not yet measured.
coverage-conformal-width	conformal/sabotage/width_mean.patch	build_x_conformal,build_x_conformal_host	cpu+gpu	fn-conformal-split-regression	conformal/metrics.mojo regression_width divides by n + 1 (lane nf-conformal): part width moves. Re-cut by lane cov-nf-c-gpu-conformal against conformal/words.mojo, the body both columns run: cpu+gpu. Not yet measured.
coverage-conformal-wrapper	conformal/sabotage/wrapper_scores.patch	build_x_conformal_host	cpu+gpu	fn-conformal-split-estimators	bindings/conformal_estimator_door.mojo scr_conformalize keeps the scores sorted, not as given (lane nf-conformal): part regressor moves. The door runs in the host binding on both sides (lane cov-nf-c-gpu-conformal): cpu+gpu. Not yet measured.
coverage-conformal-folds	conformal/sabotage/fold_runs.patch	build_x_conformal,build_x_conformal_host	cpu+gpu	fn-conformal-cross,fn-conformal-split-estimators	conformal/common.mojo fold_of_position deals positions round robin, not in runs (lane nf-conformal): part folds of fn-conformal-cross and part cross of the estimators lane move. Re-cut by lane cov-nf-c-gpu-conformal against conformal/words.mojo, the body both columns run: cpu+gpu. Not yet measured.
coverage-conformal-plus	conformal/sabotage/plus_lower_rank.patch	build_x_conformal,build_x_conformal_host	cpu+gpu	fn-conformal-cross	conformal/cross.mojo plus_intervals takes the lower rank one too low (lane nf-conformal): part plus moves. Re-cut by lane cov-nf-c-gpu-conformal against conformal/words.mojo, the body both columns run: cpu+gpu. Not yet measured.
coverage-conformal-cross-wrapper	conformal/sabotage/cross_wrapper_fold.patch	build_x_conformal_host	cpu+gpu	fn-conformal-split-estimators	bindings/conformal_estimator_door.mojo ccr_fit_conformalize trains each fold model without the NEXT fold (lane nf-conformal; the lane's 180 rows in three equal folds keep the row counts equal): part cross moves. The door runs in the host binding on both sides (lane cov-nf-c-gpu-conformal): cpu+gpu. Not yet measured.
coverage-conformal-cqr	conformal/sabotage/cqr_tail_rank.patch	build_x_conformal,build_x_conformal_host	cpu+gpu	fn-conformal-cqr	conformal/cqr.mojo cqr_intervals gives the per-tail corrections the two-sided rank (lane nf-conformal): part tails moves. Re-cut by lane cov-nf-c-gpu-conformal against conformal/words.mojo, the body both columns run: cpu+gpu. Not yet measured.
coverage-conformal-aci	conformal/sabotage/aci_update_sign.patch	build_x_conformal,build_x_conformal_host	cpu+gpu	fn-conformal-aci	conformal/aci.mojo aci_run moves the level the wrong way (lane nf-conformal): parts all, window and wild move (fixed has gamma 0 and stays). Re-cut by lane cov-nf-c-gpu-conformal against conformal/words.mojo, the body both columns run: cpu+gpu. Not yet measured.
coverage-conformal-reg-coverage	conformal/sabotage/reg_coverage_hi.patch	build_x_conformal,build_x_conformal_host	cpu+gpu	fn-conformal-split-regression	conformal/metrics.mojo regression_coverage reads each upper bound as the lower (lane cov-nf-c): regression_coverage_score moves. Re-cut by lane cov-nf-c-gpu-conformal against conformal/words.mojo, the body both columns run: cpu+gpu. Not yet measured.
coverage-conformal-class-coverage	conformal/sabotage/class_coverage_label.patch	build_x_conformal,build_x_conformal_host	cpu+gpu	fn-conformal-split-classification	conformal/metrics.mojo class_coverage looks up the next class, not the true one (lane cov-nf-c): classification_coverage_score moves. Re-cut by lane cov-nf-c-gpu-conformal against conformal/words.mojo, the body both columns run: cpu+gpu. Not yet measured.
coverage-conformal-class-width	conformal/sabotage/class_width_count.patch	build_x_conformal,build_x_conformal_host	cpu+gpu	fn-conformal-split-classification	conformal/metrics.mojo class_width counts the classes left out of each set (lane cov-nf-c): classification_mean_width_score moves. Re-cut by lane cov-nf-c-gpu-conformal against conformal/words.mojo, the body both columns run: cpu+gpu. Not yet measured.
```

ADD (device-only arms on conformal/device.mojo):

```
coverage-conformal-device-level-q	conformal/sabotage/device_level_q.patch	build_x_conformal	gpu	fn-conformal-split-regression,fn-conformal-cross,fn-conformal-split-estimators	conformal/device.mojo k_level_q ranks over m, not m + 1: every device split, minmax and base quantile moves (lane cov-nf-c-gpu-conformal); the host column is untouched. Not yet measured.
coverage-conformal-device-gather	conformal/sabotage/device_gather.patch	build_x_conformal	gpu	fn-conformal-split-regression,fn-conformal-split-classification,fn-conformal-cross,fn-conformal-cqr,fn-conformal-split-estimators	conformal/device.mojo k_gather gathers the device sort descending: every device order statistic moves (lane cov-nf-c-gpu-conformal); the host column is untouched. Not yet measured.
coverage-conformal-device-class-q	conformal/sabotage/device_class_q.patch	build_x_conformal	gpu	fn-conformal-split-classification,fn-conformal-split-estimators	conformal/device.mojo k_class_q ranks over m + 2: the device class quantiles move (lane cov-nf-c-gpu-conformal); the host column is untouched. Not yet measured.
coverage-conformal-device-class-draw	conformal/sabotage/device_class_draw.patch	build_x_conformal	gpu	fn-conformal-split-classification	conformal/device.mojo k_class_sets reads the next row's uniform: the randomized APS part moves on the device (lane cov-nf-c-gpu-conformal); the host column is untouched. Not yet measured.
coverage-conformal-device-count	conformal/sabotage/device_count.patch	build_x_conformal	gpu	fn-conformal-split-regression,fn-conformal-split-classification	conformal/device.mojo k_count_finish counts one row too many: every device coverage and mean set size moves (lane cov-nf-c-gpu-conformal); the host column is untouched. Not yet measured.
coverage-conformal-device-width	conformal/sabotage/device_width.patch	build_x_conformal	gpu	fn-conformal-split-regression	conformal/device.mojo k_width_part drops the first row of each chunk: the device mean width moves (lane cov-nf-c-gpu-conformal); the host column is untouched. Not yet measured.
coverage-conformal-device-folds	conformal/sabotage/device_folds.patch	build_x_conformal	gpu	fn-conformal-cross,fn-conformal-split-estimators	conformal/device.mojo k_fold_place deals positions from the end: the device folds move (lane cov-nf-c-gpu-conformal); the host column is untouched. Not yet measured.
coverage-conformal-device-plus	conformal/sabotage/device_plus.patch	build_x_conformal	gpu	fn-conformal-cross,fn-conformal-split-estimators	conformal/device.mojo k_plus drops the last training row: the device CV+ ends move (lane cov-nf-c-gpu-conformal); the host column is untouched. Not yet measured.
coverage-conformal-device-minmax	conformal/sabotage/device_minmax.patch	build_x_conformal	gpu	fn-conformal-cross	conformal/device.mojo k_minmax skips the last fold: the device minmax ends move (lane cov-nf-c-gpu-conformal); the host column is untouched. Not yet measured.
coverage-conformal-device-aggregate	conformal/sabotage/device_aggregate.patch	build_x_conformal	gpu	fn-conformal-split-estimators	conformal/device.mojo k_aggregate swaps mean and median: the device point predictions move (lane cov-nf-c-gpu-conformal); the host column is untouched. Not yet measured.
coverage-conformal-device-cqr	conformal/sabotage/device_cqr.patch	build_x_conformal	gpu	fn-conformal-cqr	conformal/device.mojo k_cqr_bounds gives the upper end the lower correction: the device per-tail part moves (lane cov-nf-c-gpu-conformal); the host column is untouched. Not yet measured.
coverage-conformal-device-aci	conformal/sabotage/device_aci.patch	build_x_conformal	gpu	fn-conformal-aci	conformal/device.mojo k_aci_place puts each step one sorted position late: the device window parts move (lane cov-nf-c-gpu-conformal); the host column is untouched. Not yet measured.
```

### Lanes

`tools/identity_lanes/conformal.py`: the six `_one_sided(..., missing="gpu")` records are removed; every conformal
lane runs both sides. No fixture changed; device=None now takes the GPU on a GPU box. RECORD OWED (first two-sided
record), no LANE_REVISIONS entry needed beyond the family's first record.
