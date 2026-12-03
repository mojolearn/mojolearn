# survx: the random survival forest's registration (lane nf-portfolio-rsf, 2026-12-01)

A separate file beside survx/REGISTRATION.md (lane nf-survx's), so neither lane edits the other's. The lane created
only new files; every edit below is to a shared or existing file, exact. Release family: `survx` (two more bindings).
Public name: `mojolearn.survx.RandomSurvivalForest` (module `python/mojolearn/_survx_rsf.py`). Nothing here is compiled
or run yet.

## 1. The forest's host builder (the CPU column): DONE

The edit is in `ensemble/host/rf_oracle.mojo` (applied during registration; the patch file
`survx/registration/rf_oracle_logrank.patch` was deleted by lane bugfix-f on 2026-12-02 because it no longer applied,
its every line being in the file already). The edit imports `survx.rsf_body.rsf_host_logrank_gain`; adds `comptime RF_LOGRANK = 8`;
admits it in `rf_host_check_params` (both the range test and the classification criterion test); adds the branch
`elif classification and criterion == RF_LOGRANK: gain = rsf_host_logrank_gain(counts, i, nb, n_classes)` in
`_node_best_split`. No existing criterion's path changes (no bits change for any forest). Every binding that compiles
rf_oracle.mojo then also compiles survx/rsf_body.mojo (float32 arithmetic only, no GPU import); the release family
derivation must see it in those closures. The device builder needs no edit (survx/rsf_objective.mojo is a new
`ObjectiveLike`).

## 2. Renames (git mv)

| lane file | registered name |
|---|---|
| `bindings/survx_rsf_binding_door.mojo` | `bindings/_mojolearn_x_survx_rsf.mojo` |
| `bindings/survx_rsf_binding_host_door.mojo` | `bindings/_mojolearn_x_survx_rsf_host.mojo` |
| `bindings/survx_rsf_build_x.sh` | `bindings/build_x_survx_rsf.sh` |
| `bindings/survx_rsf_build_x_host.sh` | `bindings/build_x_survx_rsf_host.sh` |
| `python/mojolearn/_survx_rsf_surface.py` | `python/mojolearn/_surface_survx_rsf.py` |

Then the per-binding build (`tools/merged_bindings.py entry`) (entries for both bindings).

## 3. Build registries

- `bindings/merged_groups.json`: `dirs.fast.groups` and `dirs.identical.groups`:
  `"_mojolearn_native_survx_rsf": ["_mojolearn_x_survx_rsf"]`; `dirs.host.groups`:
  `"_mojolearn_native_survx_rsf_host": ["_mojolearn_x_survx_rsf_host"]`; `darwin_metal1`: append
  `"_mojolearn_x_survx_rsf"`; `_doc`: `"2026-12-01 (lane nf-portfolio-rsf): _mojolearn_native_survx_rsf / _host hold the random survival forest (survx family); they compile the random forest's builder (ensemble/randomforest.mojo fit_forest with survx/rsf_objective.mojo; ensemble/host/rf_oracle.mojo on the host), so their peak is the RF image's; new sources, no build has recorded it."`
- `bindings/development_groups.json`: `groups.identical`: `"x_survx_rsf": ["_mojolearn_x_survx_rsf"]`;
  `groups.host`: `"x_survx_rsf": ["_mojolearn_x_survx_rsf_host"]`.
- `bindings/release_families.json`: `families.survx` becomes
  `["_mojolearn_x_survx_host", "_mojolearn_x_survx_rsf", "_mojolearn_x_survx_rsf_host"]`; `python` rules:
  `["_surface_survx_rsf.py", "survx"]` (`_survx*.py` already covers `_survx_rsf.py`); then
  `python3 tools/release_families.py derive --write`.
- `tools/release_github_build.py` job table: the RF image's rows for `_mojolearn_native_survx_rsf` and
  `_mojolearn_native_survx_rsf_host` (cuda and hip), copied from the random forest's group rows (they compile the
  same builder).
- Packaging lists that enumerate bindings by name: add `_mojolearn_x_survx_rsf` beside `_mojolearn_x_optimize` and
  `_mojolearn_x_survx_rsf_host` beside `_mojolearn_x_survx_host`.

## 4. Python registries

- `python/mojolearn/survx.py`: after its imports add
  `from ._survx_rsf import RandomSurvivalForest  # lane nf-portfolio-rsf (2026-12-01)` and append
  `"RandomSurvivalForest"` to its `__all__`.
- `python/mojolearn/__init__.py` `_LAZY_NAMES`, in the survx block: `"RandomSurvivalForest": ".survx",`.
- `python/mojolearn/host_surface.py` `EXPANSION_LANES`: append
  `# lane nf-portfolio-rsf (2026-12-01): the random survival forest (_surface_survx_rsf.py)` / `"survx_rsf",`; an
  expansion door is required for every expansion lane: create `python/mojolearn/_expansion_survx_rsf.py` as a copy of
  `_expansion_survx.py` with `__all__ = ()` (the class lives in `mojolearn.survx`).
- `python/mojolearn/_host_routes.py`: regenerate (`'_mojolearn_x_survx_rsf': '_mojolearn_x_survx_rsf_host'`).
- `python/mojolearn/_digest_fields.py` `EXTRA_BY_NAME`:
  `"RandomSurvivalForest": ("_offsets", "_colid", "_quesval", "_left", "_curves", "_slots"),  # lane nf-portfolio-rsf`
  (the private fitted arrays every prediction reads; rule 3 already takes `unique_times_` and `n_features_in_`).
- `SUPPORT_MATRIX.md` row (from the fragment):
  `| x_survx_rsf | \`_mojolearn_x_survx_rsf_host.so\` | \`_mojolearn_x_survx_rsf\` | fn-survx-rsf | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |`

## 5. Verification

- Lane `fn-survx-rsf` (fragment `tools/identity_lanes/survx_rsf.py`, created). `bindings/lane_tests/survx.json`: add
  `"fn-survx-rsf": "survx"`. `tools/identity_break.py` `LANE_REVISIONS`: `"fn-survx-rsf": "nf-portfolio-rsf-20261201-1",`
  (RECORD OWED; no floor). Unlike the other survx lanes it is two-sided (GPU and CPU).
- `tools/identity_lanes/coverage_endpoints_declared.tsv`:
  - `mojolearn.survx.RandomSurvivalForest.fit	fn-survx-rsf	the lane fits three forests (lane nf-portfolio-rsf, 2026-12-01)`
  - `mojolearn.survx.RandomSurvivalForest.predict	fn-survx-rsf	risk scores of 24 subjects per part`
  - `mojolearn.survx.RandomSurvivalForest.predict_cumulative_hazard_function	fn-survx-rsf	per part`
  - `mojolearn.survx.RandomSurvivalForest.predict_survival_function	fn-survx-rsf	per part`
- `tools/identity_lanes/coverage_sabotage.tsv` (every patch passed `git apply --check` against the lane's head; the
  cpu gain arm needs patch 1 applied first, since it edits the function that branch calls):

| arm | patch | bindings | side | lanes | why |
|---|---|---|---|---|---|
| coverage-survx-rsf-gain-gpu | survx/sabotage/rsf_gain_gpu.patch | build_x_survx_rsf | gpu | fn-survx-rsf | survx/rsf_objective.mojo `GainStrided` adds 1e-3 per bin index to the log-rank statistic (the device builder only): splits move, every part moves on the device side. Not yet measured. |
| coverage-survx-rsf-gain-cpu | survx/sabotage/rsf_gain_cpu.patch | build_x_survx_rsf_host | cpu | fn-survx-rsf | survx/rsf_body.mojo `rsf_host_logrank_gain` (the host builder's branch only) adds 1e-3 per bin index: splits move on the host side. Not yet measured. |
| coverage-survx-rsf-curves-cpu | survx/sabotage/rsf_curves_cpu.patch | build_x_survx_rsf_host | cpu | fn-survx-rsf | survx/rsf_body.mojo `rsf_leaf_curves` scales each hazard step by 1.001 on the CPU bindings only (hazard row F4): every curve and prediction moves on the host side. Not yet measured. |
| coverage-survx-rsf-average-gpu | survx/sabotage/rsf_average_gpu.patch | build_x_survx_rsf | gpu | fn-survx-rsf | survx/rsf_body.mojo `rsf_predict_row` scales 1 / n_trees by 0.999 on the GPU bindings only (F6): every prediction moves on the device side. Not yet measured. |

- Native checks: `survx/checks/rsf_suite.mojo` (`run_checks()`), standalone `survx/checks/run_rsf_checks.mojo`; for
  the runner create `checks/native_tests/survx_rsf_check.mojo` (`# native-check: cpu gpu`, importing
  `survx.checks.rsf_suite.run_checks`). It needs patch 1 on the CPU build.
- Python boundary tests: `python/mojolearn/tests/test_survx_rsf_boundary.py` (created; needs the built bindings).

## 6. Docs

- `docs-site/`: add `RandomSurvivalForest` to the `mojolearn.survx` API page; until the lane is recorded and the
  comparison in docs/families/survx-rsf.md is run, list it in `docs-site/api_exclude.txt` with reason
  "new estimator, not yet verified".
- README survival row, when verified: add `RandomSurvivalForest` (CPU and GPU).

## 7. Builds the orchestrator runs

- `bindings/build_x_survx_rsf.sh` (GPU image; it compiles the random forest's device builder, so expect the RF
  image's compile time) and `bindings/build_x_survx_rsf_host.sh`.
- The laptop `-O0` check: both units, and `survx/checks/run_rsf_checks.mojo` with and without
  `-D MOJOLEARN_COLUMN_CPU` (after patch 1).

## 8. Depends on

- The random forest (unchanged): `ensemble/randomforest.mojo` (`fit_forest`, `RF_params`),
  `ensemble/decisiontree/batched_levelalgo/objectives.mojo` (`ObjectiveLike`, `ClassificationObjectiveFunction`),
  `.../bins.mojo` (`ClassificationBin`, `BinScales`), `.../split.mojo` (`Split`, `count_left`), `.../dataset.mojo`
  (`DatasetView`), `ensemble/decisiontree/decisiontree.mojo` (`DecisionTreeParams`), `ensemble/device_layout.mojo`
  (`upload_forest_x`, `device_has_nan_f32`), `ensemble/host/rf_oracle.mojo` (`rf_host_fit`, `RfHostParams`, plus
  patch 1). A change to the `ObjectiveLike` trait or to these signatures updates survx/rsf_objective.mojo in the
  same change.
- The optimize family's door helpers (`bindings/optimize_door.mojo`: `_opt_int`, `_opt_real`, `_opt_flag`,
  `_opt_admit`, `_python_error`, `_inf32`), the tree's float32 admission path, imported not copied.
- No other nf lane.
