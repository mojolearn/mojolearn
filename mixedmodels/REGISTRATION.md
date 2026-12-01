# Registration of the mixed-models family (lane nf-mixed, 2026-12-01)

Every edit to a SHARED file that the integrator makes when merging `lane/nf-mixed`. The lane created only its own
files (listed at the end). Pattern families: `survival` (host binding, door, glue) and `stats` (host-only family).

Public names (module `mojolearn.mixedmodels`, file `python/mojolearn/mixedmodels.py`): `GEE`, `GEEResults`,
`MixedLM`, `MixedLMResults`, `MixedGLM`, `MixedGLMResults`, `families`, `cov_struct`, `Gaussian`, `Binomial`,
`Poisson`, `Independence`, `Exchangeable`, `Autoregressive`.

## 1. `bindings/release_families.json`

- `families` (after `"stats"`):

      "mixedmodels": [
       "_mojolearn_x_mixedmodels_host"
      ]

- python rules (after the `_expansion_stats.py` row):

      ["mixedmodels.py", "mixedmodels"],
      ["_mixedmodels*.py", "mixedmodels"],
      ["_surface_mixedmodels.py", "mixedmodels"],

- Then `python3 tools/release_families.py derive --write` (the declared lanes come from
  `bindings/lane_tests/mixedmodels.json`, which the lane created).

## 2. `bindings/development_groups.json` (beside `"x_stats"`)

      "x_mixedmodels": [
        "_mojolearn_x_mixedmodels_host"
      ],

## 3. `bindings/merged_groups.json`

- host set, after `_mojolearn_native_x_stats_host`:

      "_mojolearn_native_x_mixedmodels_host": [
       "_mojolearn_x_mixedmodels_host"
      ]

- `_doc` line: `"2026-12-01 (lane nf-mixed): _mojolearn_native_x_mixedmodels_host holds the one binding
  _mojolearn_x_mixedmodels_host (release family mixedmodels: GEE, MixedLM, MixedGLM, host cores, float64); new
  sources, no build has recorded its peak. One more host group."`

## 4. The per-binding entry

`python3 tools/merged_bindings.py entries` writes `bindings/entry/entry__mojolearn_x_mixedmodels_host.mojo` (the
module body is `build__mojolearn_x_mixedmodels_host()` in `bindings/_mojolearn_x_mixedmodels_host.mojo`; the build
shim `bindings/build_x_mixedmodels_host.sh` execs `build_host_family.sh x_mixedmodels`).

## 5. `tools/release_github_build.py`

- peak rows (the stats host's placeholders, until a build records the real peak):
  `("host", "_mojolearn_native_x_mixedmodels_host", "cuda"): 14, ("host", "_mojolearn_native_x_mixedmodels_host", "hip"): 13,`
- `MERGED_JOBS_PER_SET` (88): one more host job; raise it if the count check refuses.

## 6. `python/mojolearn/host_surface.py`

- `EXPANSION_LANES`: append `# lane nf-mixed (2026-12-01): mojolearn.mixedmodels (_surface_mixedmodels.py)` and
  `"mixedmodels"`.
- Create `python/mojolearn/_surface_mixedmodels.py` with exactly:

```python
"""THE MIXED-MODELS LANE'S HOST SURFACE FRAGMENT (lane nf-mixed, 2026-12-01).

Owned by the `mixedmodels` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The mixed-models family (release family `mixedmodels`, bindings/release_families.json):
generalized estimating equations, linear mixed models (ML, REML) and generalized
linear mixed models (Laplace), one host binding `_mojolearn_x_mixedmodels_host`
loaded by the glue itself (python/mojolearn/_mixedmodels_door.py). CPU only: no
GPU binding.
"""
GPU_BINDINGS = ()
FAMILIES = (
    dict(
        family="x_mixedmodels",
        binding="_mojolearn_x_mixedmodels_host",
        routes=None,
        loaded_by="python/mojolearn/_mixedmodels_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            # lane nf-mixed (2026-12-01); RECORD OWED
            "fn-mixed-gee",
            "fn-mixed-lmm",
            "fn-mixed-glmm",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=("GEE", "MixedLM", "MixedGLM"),
        display="generalized estimating equations and linear / generalized linear mixed models",
        host_modules=(
            "mixedmodels/common.mojo", "mixedmodels/nm.mojo", "mixedmodels/gee.mojo", "mixedmodels/lmm.mojo",
            "mixedmodels/glmm.mojo", "core/tails64.mojo",
            "bindings/mixedmodels_family_door.mojo", "bindings/mixedmodels_gee_door.mojo",
            "bindings/mixedmodels_lmm_door.mojo", "bindings/mixedmodels_results_door.mojo",
            "bindings/mixedmodels_unpack.mojo",
        ),
        exports=(
            "x_mixedmodels_call",
            "x_mixedmodels_host_numeric_mode", "x_mixedmodels_host_vendor", "x_mixedmodels_host_column",
            "x_mixedmodels_host_sabotage",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the mixed-models family (host cores, every installation).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-mixed-gee": "GEE: Gaussian, binomial and Poisson; independence, exchangeable and AR(1); robust and naive covariance; offset and exposure; conf_int and predict",
    "fn-mixed-lmm": "MixedLM: random intercept (REML, ML) and random intercept and slope; fixed-effect covariance, cov_re, BLUPs",
    "fn-mixed-glmm": "MixedGLM: binomial and Poisson random intercepts by the Laplace approximation; conditional modes, covariance of the fixed effects",
}
PUBLIC_PENDING_LANES = {
    "fn-mixed-gee": "no reference",
    "fn-mixed-lmm": "no reference",
    "fn-mixed-glmm": "no reference",
}
```

## 7. `python/mojolearn/__init__.py`

- the lazy table, beside `"fft": None`: `# lane nf-mixed (2026-12-01): mojolearn.mixedmodels (statsmodels'
  names), loaded on first touch` and `"mixedmodels": None,`; and `"mixedmodels"` in the names list beside `"fft"`.
- Optional top-level names (the integrator's call, one line each in the lazy table):
  `"GEE": ".mixedmodels", "MixedLM": ".mixedmodels", "MixedGLM": ".mixedmodels"`. The lanes and tests import
  `mojolearn.mixedmodels` and do not need them.

## 8. `python/mojolearn/_families.py`

- the `load_all()` module list, beside `"fft"`: `# lane nf-mixed (2026-12-01): mojolearn.mixedmodels is lazy;
  load_all() (verify) loads it` and `"mixedmodels",`.

## 9. Native checks

- Move (or copy) `mixedmodels/checks/mixedmodels_check.mojo` to `checks/native_tests/mixedmodels_check.mojo`
  (column `cpu`, the `# native-check: cpu` header); it imports `mixedmodels.checks.mixedmodels_cases`. Add its
  cost row to `tools/ops/native_testsuite_costs.tsv` if the grouping tool asks for one.

## 10. `tools/identity_lanes/coverage_sabotage.tsv` (TAB separated)

    coverage-mixed-gee-exchangeable	mixedmodels/sabotage/gee_exchangeable_inverse.patch	build_x_mixedmodels_host	cpu	fn-mixed-gee	mixedmodels/gee.mojo gee_group_body reads the group size m as m - 1 in the exchangeable inverse's c = alpha / (1 - alpha + m alpha) (lane nf-mixed): every exchangeable fit (parts exch, bin) moves; CPU implementation in the mixed-models host binding (one-sided lane). Not yet measured.
    coverage-mixed-lmm-logdet	mixedmodels/sabotage/lmm_logdet.patch	build_x_mixedmodels_host	cpu	fn-mixed-lmm	mixedmodels/lmm.mojo lmm_group_body halves each group's log|V_i| (lane nf-mixed): the profiled objective, the optimum, cov_re, the scale, llf and the BLUPs move in every part; one-sided lane. Not yet measured.
    coverage-mixed-glmm-laplace	mixedmodels/sabotage/glmm_laplace_logdet.patch	build_x_mixedmodels_host	cpu	fn-mixed-glmm	mixedmodels/glmm.mojo glmm_group_body drops log|H_i| from the Laplace term (lane nf-mixed): the objective, the optimum, the modes and llf move in both parts; one-sided lane. Not yet measured.

## 11. `tools/identity_break.py`

- `LANE_REVISIONS`: nothing (new lanes, no record yet). The fragment `tools/identity_lanes/mixedmodels.py`
  registers `fn-mixed-gee`, `fn-mixed-lmm`, `fn-mixed-glmm` (one-sided, missing gpu) and their batch n/a.

## 12. docs-site and README

- `docs-site/user_guide/mixedmodels.md` (a page like `survival.md`: what the three models are for, a table of
  names, one example each from the class docstrings) and its line in `docs-site/user_guide/index.md` after
  `survival`; `docs-site/api_exclude.txt`: nothing.
- README table, the `statistics and survival` row: append `, generalized estimating equations, linear and
  generalized linear mixed models` (or a new row `repeated measures | GEE (exchangeable, AR(1), robust
  covariance), linear mixed models (REML, ML, BLUPs), generalized linear mixed models (Laplace)`).

## 13. Depends on other nf lanes

None. The family calls only existing shared code (`core/tails64.mojo`, `core/host_sort64.mojo`,
`core/host_parallel.mojo`, `checks/numerics.mojo`, `bindings/normal_dist_helpers_run.mojo` and the admission
helpers of `bindings/`). The nlme family's Laplace (`nlme/laplace_hd*.mojo`) was read for its stages, not called
(module note of `mixedmodels/glmm.mojo`).

## Files the lane created

- Mojo: `mixedmodels/{__init__,common,nm,gee,lmm,glmm}.mojo`, `mixedmodels/checks/{__init__,mixedmodels_cases,mixedmodels_check}.mojo`
- binding: `bindings/_mojolearn_x_mixedmodels_host.mojo`, `bindings/build_x_mixedmodels_host.sh`,
  `bindings/mixedmodels_{family_door,gee_door,lmm_door,results_door,unpack}.mojo`
- Python: `python/mojolearn/mixedmodels.py`, `python/mojolearn/_mixedmodels_door.py`,
  `python/mojolearn/tests/test_mixedmodels_{gee,mixed}.py`
- verify: `tools/identity_lanes/mixedmodels.py`, `bindings/lane_tests/mixedmodels.json`,
  `mixedmodels/sabotage/{gee_exchangeable_inverse,lmm_logdet,glmm_laplace_logdet}.patch`
- docs: `docs/families/mixedmodels.md`, this file
