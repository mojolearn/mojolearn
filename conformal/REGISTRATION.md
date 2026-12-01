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

Then `python3 tools/merged_bindings.py entries` (writes `bindings/entry/entry__mojolearn_x_conformal_host.mojo`).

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
