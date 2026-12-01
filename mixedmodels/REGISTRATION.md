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

## Coverage round (2026-12-01)

Lane cov-nf-b (fork cov-nf-b-cpuonly). Nothing compiled or run; RECORD OWED with the family's lanes.

### `tools/identity_lanes/coverage_sabotage.tsv`: append under the family's comment line

```
coverage-mixed-gee-ar1-interior	mixedmodels/sabotage/gee_ar1_interior.patch	build_x_mixedmodels_host	cpu	fn-mixed-gee	mixedmodels/gee.mojo gee_group_body halves alpha^2 in the AR(1) inverse's interior diagonal (lane cov-nf-b): the ar1 and pois parts move. Not yet measured.
coverage-mixed-gee-alpha	mixedmodels/sabotage/gee_alpha.patch	build_x_mixedmodels_host	cpu	fn-mixed-gee	mixedmodels/gee.mojo gee_alpha scales the moment estimate by 0.9 (lane cov-nf-b): dep_params and everything after it in the exch, ar1, bin and pois parts move. Not yet measured.
coverage-mixed-gee-score	mixedmodels/sabotage/gee_score.patch	build_x_mixedmodels_host	cpu	fn-mixed-gee	mixedmodels/gee.mojo gee_group_body scales each row's residual in the estimating function by 0.999 (lane cov-nf-b): every part's coefficients move (the independence part has no other arm). Not yet measured.
coverage-mixed-gee-naive	mixedmodels/sabotage/gee_naive.patch	build_x_mixedmodels_host	cpu	fn-mixed-gee	mixedmodels/gee.mojo gee_fit scales the naive covariance by 0.999 (lane cov-nf-b): cov_naive of every part and bse / conf_int of the pois part move. Not yet measured.
coverage-mixed-gee-robust	mixedmodels/sabotage/gee_robust.patch	build_x_mixedmodels_host	cpu	fn-mixed-gee	mixedmodels/gee.mojo gee_fit scales the sandwich by 0.999 (lane cov-nf-b): cov_robust of every part and bse / conf_int of the robust parts move. Not yet measured.
coverage-mixed-binomial-mean	mixedmodels/sabotage/binomial_mean.patch	build_x_mixedmodels_host	cpu	fn-mixed-gee,fn-mixed-glmm	mixedmodels/common.mojo mm_mean_body scales the logistic argument by 0.999 (lane cov-nf-b): the GEE bin and short parts and the MixedGLM bin part move. Not yet measured.
coverage-mixed-poisson-mean	mixedmodels/sabotage/poisson_mean.patch	build_x_mixedmodels_host	cpu	fn-mixed-gee,fn-mixed-glmm	mixedmodels/common.mojo mm_mean_body scales the log-link argument by 0.999 (lane cov-nf-b): the GEE pois part and the MixedGLM pois part move. Not yet measured.
coverage-mixed-means-predict	mixedmodels/sabotage/means_predict.patch	build_x_mixedmodels_host	cpu	fn-mixed-gee,fn-mixed-lmm,fn-mixed-glmm	mixedmodels/common.mojo mm_means adds 1e-9 to every linear predictor (lane cov-nf-b): every predict, and GEE's fittedvalues, move. Not yet measured.
coverage-mixed-lmm-blup	mixedmodels/sabotage/lmm_blup.patch	build_x_mixedmodels_host	cpu	fn-mixed-lmm	mixedmodels/lmm.mojo lmm_blup_body scales every BLUP by 0.999 (lane cov-nf-b): random_effects and fittedvalues of every part move. Not yet measured.
coverage-mixed-glmm-means	mixedmodels/sabotage/glmm_means.patch	build_x_mixedmodels_host	cpu	fn-mixed-glmm	mixedmodels/glmm.mojo glmm_means scales the random part of each row's predictor by 0.999 (lane cov-nf-b): fittedvalues of both parts move. Not yet measured.
coverage-mixed-nm-expand	mixedmodels/sabotage/nm_expand.patch	build_x_mixedmodels_host	cpu	fn-mixed-lmm,fn-mixed-glmm	mixedmodels/nm.mojo MmNelderMead expands by 1.5 for 2 (lane cov-nf-b): the search path, the optimum and every count of the MixedLM and MixedGLM parts move. Not yet measured.
coverage-mixed-conf-int	mixedmodels/sabotage/conf_int.patch	build_x_mixedmodels_host	cpu	fn-mixed-gee,fn-mixed-lmm,fn-mixed-glmm	bindings/mixedmodels_results_door.mojo mm_conf_int widens z by 1.001 (lane cov-nf-b): conf_int of every part moves. Not yet measured.
```

### Digest (no shared edit needed)

- `python/mojolearn/_digest_rows_mixedmodels.py` (new; family `shared` by the `_digest_rows_*.py` rule): the Results' answer fields for `digest_`, the optimizer's records for `training_digest_`.
- `docs/api/DIGEST_FIELDS.md` is regenerated by `tools/gen_digest_fields.py` (RUN OWED).
- Compile: the family's Mojo is unchanged except comments (`mixedmodels/__init__.mojo`, `bindings/mixedmodels_family_door.mojo`); the sabotage patches build `_mojolearn_native_x_mixedmodels_host`.


## GPU-gap round (2026-12-01)

Lane cov-nf-b (fork cov-nf-b-mixed), Andrew's GPU-gap order. GEE now runs on the device column: the one word body
`mixedmodels/gee_words.mojo` (core/d64_words.mojo float64 words, cherry-picked from lane cov-nf-c at 30f101c2d5 on
lane/cov-nf-b; merge it once) is run by the host column (`mixedmodels/gee.mojo`) and by the device column
(`mixedmodels/gee_device.mojo`) through the table "mojolearn.mixedmodels.v1" (`mixedmodels/plan.mojo`,
`mixedmodels/native.mojo`, `mixedmodels/host/native.mojo`) that the GEE door selects per call. Host bits of GEE do
not change (statement-for-statement transcription); the fn-mixed-gee FIXTURE changes (40 groups x 4 rows: two fold
leaves), so its bits change (never recorded). LEFT for a later lane: MixedLM, MixedGLM (the Nelder-Mead fits; lmm.mojo,
glmm.mojo, nm.mojo), and the result reads conf_int / predict / cov_params, which still run on the host cores.

### Shared files (exact additions)

`bindings/merged_groups.json`, `dirs.fast.groups` and `dirs.identical.groups`:

```
    "_mojolearn_native_mixedmodels": [
     "_mojolearn_x_mixedmodels"
    ],
```

`darwin_metal1`: append `"_mojolearn_x_mixedmodels"`.

`bindings/development_groups.json`, `groups.identical`: `"x_mixedmodels": ["_mojolearn_x_mixedmodels"]`.

`bindings/release_families.json`, `families.mixedmodels`: add `"_mojolearn_x_mixedmodels"` beside
`"_mojolearn_x_mixedmodels_host"`.

`python/mojolearn/host_surface.py`: nothing (the fragment `_surface_mixedmodels.py` now names the GPU binding, its
routes and its exports). Then the generated files:

```
python3 tools/merged_bindings.py entries          # rewrites bindings/entry/entry__mojolearn_x_mixedmodels.mojo
                                                  # (the lane wrote it by hand, identical to the generator's form)
python3 tools/host_routes_table.py --write        # _host_routes.py gains _mojolearn_x_mixedmodels -> _host
python3 tools/release_families.py derive --write
```

`tools/identity_break.py`: nothing; the lane fragment no longer declares fn-mixed-gee one-sided.

### `tools/identity_lanes/coverage_sabotage.tsv`

REPLACE the rows of the same arm names (the GEE patches were re-cut onto the word body; the shared-entry rows now
move fn-mixed-gee on both sides, because the result reads run in the host binding's entry for either side):

```
coverage-mixed-gee-exchangeable	mixedmodels/sabotage/gee_exchangeable_inverse.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee	mixedmodels/gee_words.mojo gee_group_body_w reads the group size m as m - 1 in the exchangeable inverse's c (the one word body both columns run): the exch, bin and fixed parts move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-gee-ar1-interior	mixedmodels/sabotage/gee_ar1_interior.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee	mixedmodels/gee_words.mojo gee_group_body_w halves alpha^2 in the AR(1) interior diagonal: the ar1 and pois parts move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-gee-alpha	mixedmodels/sabotage/gee_alpha.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee	mixedmodels/gee_words.mojo gee_alpha_w scales the moment estimate by 0.9: the exch, ar1, bin and pois parts move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-gee-score	mixedmodels/sabotage/gee_score.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee	mixedmodels/gee_words.mojo gee_group_body_w scales each row's score term by 0.999: every part moves on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-gee-naive	mixedmodels/sabotage/gee_naive.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee	mixedmodels/gee_words.mojo gee_final_w scales the naive covariance by 0.999: every part's cov_naive (and pois's bse) moves on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-gee-robust	mixedmodels/sabotage/gee_robust.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee	mixedmodels/gee_words.mojo gee_final_w scales the sandwich by 0.999: every part's cov_robust moves on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-binomial-mean	mixedmodels/sabotage/binomial_mean.patch	build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee,fn-mixed-glmm	mixedmodels/common.mojo mm_mean_body's logistic at 0.999 eta: MixedGLM's binomial fit (host only) and every GEE results' predict (the result reads run in the host binding's entry on both sides) move; the GEE fit itself is the word body's (coverage-mixed-gee-binomial-mean-w) (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-poisson-mean	mixedmodels/sabotage/poisson_mean.patch	build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee,fn-mixed-glmm	mixedmodels/common.mojo mm_mean_body's exp at 0.999 eta: MixedGLM's Poisson fit and GEE's Poisson predict (host entry, both sides) move (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-means-predict	mixedmodels/sabotage/means_predict.patch	build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee,fn-mixed-lmm,fn-mixed-glmm	mixedmodels/common.mojo mm_means adds 1e-9 to eta: every predict part moves (the result reads run in the host binding's entry on both sides; the LMM and GLMM lanes are one-sided) (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-conf-int	mixedmodels/sabotage/conf_int.patch	build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee,fn-mixed-lmm,fn-mixed-glmm	bindings/mixedmodels_results_door.mojo scales z by 1.001: every conf_int part moves (host entry, both sides of fn-mixed-gee) (lane cov-nf-b, GPU-gap round). Not yet measured.
```

ADD:

```
coverage-mixed-gee-binomial-mean-w	mixedmodels/sabotage/gee_binomial_mean_w.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee	mixedmodels/gee_words.mojo mmw_mean's logistic at 0.999 eta: the bin and short parts move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-gee-poisson-mean-w	mixedmodels/sabotage/gee_poisson_mean_w.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee	mixedmodels/gee_words.mojo mmw_mean's exp at 0.999 eta: the pois part moves on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-gee-tree	mixedmodels/sabotage/gee_tree.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee	mixedmodels/gee_words.mojo mmw_tree_pair subtracts the right leaf (the fixed tree over the 32-group leaves; the fixture's 40 groups are two leaves): every part moves on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-gee-device-rows	mixedmodels/sabotage/gee_device_rows.patch	build_x_mixedmodels	gpu	fn-mixed-gee	mixedmodels/gee_device.mojo gee_row_kernel stores the residual as the fitted value (the device column only): every part's fittedvalues moves on the device side, the host side stays put (lane cov-nf-b, GPU-gap round). Not yet measured.
```

### Build and run (orchestrator)

- GitHub build: `sh bindings/build_x_mixedmodels.sh` (new GPU binding, group `_mojolearn_native_mixedmodels`) on
  every target, and the Apple unit (metal:1); `-O0` laptop check of `_mojolearn_native_x_mixedmodels_host`.
- Native check: `mixedmodels_check` (its GEE body case now calls `gee_group_body_w`).
- GPU smoke: fn-mixed-gee once per side (it is two-sided now).


### GPU-gap round, part 2: MixedLM, MixedGLM and the result reads (final rows)

MixedLM (`lmm_words.mojo`, `lmm_device.mojo`), MixedGLM (`glmm_words.mojo`, `glmm_device.mojo`) and the reads
conf_int / predict with the rows' offset + log exposure (`reads_words.mojo`, `reads.mojo`, `reads_device.mojo`) now
run on both columns through the table (operations LMM_FIT, GLMM_FIT, CONF_INT, PREDICT). The rows below SUPERSEDE
every row of the same arm name above (and in the coverage round). RETIRE, with the reason "subsumed by
coverage-mixed-gee-binomial-mean-w / -poisson-mean-w: the float64 mm_mean_body they faulted was replaced by the word
body (GPU-gap round)": the rows `coverage-mixed-binomial-mean` and `coverage-mixed-poisson-mean` (their patches are
deleted). Bits: the host column of every fit keeps its words EXCEPT the Poisson log y! constant (llf / aic / bic of a
Poisson MixedGLM; glmm_words.mojo note); the fixtures fn-mixed-gee (40 x 4) and fn-mixed-glmm (+ pois_big) change.

```
coverage-mixed-lmm-logdet	mixedmodels/sabotage/lmm_logdet.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-lmm	mixedmodels/lmm_words.mojo lmm_group_body_w halves each group's log|V_i| (re-cut onto the word body): the objective, the optimum and every part move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-lmm-blup	mixedmodels/sabotage/lmm_blup.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-lmm	mixedmodels/lmm_words.mojo lmm_blup_w scales every BLUP by 0.999: random_effects and the fitted values move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-glmm-laplace	mixedmodels/sabotage/glmm_laplace_logdet.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-glmm	mixedmodels/glmm_words.mojo glmm_group_body_w drops log|H_i| from the Laplace term: the objective, the optimum and every part move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-glmm-means	mixedmodels/sabotage/glmm_means.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-glmm	mixedmodels/glmm_words.mojo glmm_mean_row_w scales the random part of eta by 0.999: the fitted means move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-means-predict	mixedmodels/sabotage/means_predict.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee,fn-mixed-lmm,fn-mixed-glmm	mixedmodels/reads_words.mojo mm_predict_row_w adds 1e-9 to eta: every predict part moves on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-conf-int	mixedmodels/sabotage/conf_int.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee,fn-mixed-lmm,fn-mixed-glmm	mixedmodels/reads_words.mojo mm_conf_int_w scales z by 1.001: every conf_int part moves on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-nm-expand	mixedmodels/sabotage/nm_expand.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-lmm,fn-mixed-glmm	mixedmodels/nm.mojo MmNelderMead's expansion at 2.5 / 1.5 (the optimizer is the driver of both images, so both builds carry it): the optimum and every part move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-gee-binomial-mean-w	mixedmodels/sabotage/gee_binomial_mean_w.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee,fn-mixed-glmm	mixedmodels/gee_words.mojo mmw_mean's logistic at 0.999 eta (GEE, MixedGLM and predict share it): gee bin and short, glmm bin move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-gee-poisson-mean-w	mixedmodels/sabotage/gee_poisson_mean_w.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee,fn-mixed-glmm	mixedmodels/gee_words.mojo mmw_mean's exp at 0.999 eta: gee pois, glmm pois and pois_big move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-gee-tree	mixedmodels/sabotage/gee_tree.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee,fn-mixed-lmm,fn-mixed-glmm	mixedmodels/gee_words.mojo mmw_tree_pair subtracts the right leaf (the one fold of every pass; gee's 40 groups are two leaves, and the Poisson log y! constant folds its row leaves by it): gee's parts move on both sides; lmm and glmm fold one leaf each and are named for the shared fold's record only (they may read unmoved) (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-lmm-suff	mixedmodels/sabotage/lmm_suff.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-lmm	mixedmodels/lmm_words.mojo lmm_suff_body_w scales y'y by 1.001: RSS, the objective and every part move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-lmm-finish-reml	mixedmodels/sabotage/lmm_finish_reml.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-lmm	mixedmodels/lmm_words.mojo lmm_finish_w drops log|X'V^-1X| from the REML objective: the reml and slope parts move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-lmm-cov-scale	mixedmodels/sabotage/lmm_cov_scale.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-lmm	mixedmodels/lmm_words.mojo lmm_cov_w scales sigma^2 by 0.999: scale, cov_fe and cov_re of every part move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-glmm-halving	mixedmodels/sabotage/glmm_halving.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-glmm	mixedmodels/glmm_words.mojo glmm_group_body_w's acceptance test turned strict (hazard row: the step-halving tie rule): the inner searches that meet an equal value move on both sides (bin and pois reach a converged step whose h equals the last) (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-glmm-info	mixedmodels/sabotage/glmm_info.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-glmm	mixedmodels/glmm_words.mojo glmm_info_body_w scales X'WX by 0.999: cov_fe and bse of every part move on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-glmm-logfact	mixedmodels/sabotage/glmm_logfact.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-glmm	mixedmodels/glmm_words.mojo glmm_logfact_leaf_w scales each log y! by 0.999: llf of pois and pois_big moves on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-offset-exposure	mixedmodels/sabotage/offset_exposure.patch	build_x_mixedmodels,build_x_mixedmodels_host	cpu+gpu	fn-mixed-gee	mixedmodels/reads_words.mojo mm_offset_row_w scales log(exposure) by 0.999: gee's pois part moves on both sides (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-gather-device	mixedmodels/sabotage/gather_device.patch	build_x_mixedmodels	gpu	fn-mixed-gee,fn-mixed-lmm,fn-mixed-glmm	mixedmodels/lmm_words.mojo mm_gather_row_w gives sorted position 0 the row order[1] (the device column gathers; the host column gathers with mm_gather): every part moves on the device side only (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-lmm-device-blup	mixedmodels/sabotage/lmm_device_blup.patch	build_x_mixedmodels	gpu	fn-mixed-lmm	mixedmodels/lmm_device.mojo lmm_blup_kernel overwrites each group's first BLUP word with beta[0] (device only): random_effects and the fitted values move on the device side (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-glmm-device-mode	mixedmodels/sabotage/glmm_device_mode.patch	build_x_mixedmodels	gpu	fn-mixed-glmm	mixedmodels/glmm_device.mojo glmm_mode_kernel overwrites each group's first mode word with L[0, 0] (device only): random_effects moves on the device side (lane cov-nf-b, GPU-gap round). Not yet measured.
coverage-mixed-reads-device-conf-int	mixedmodels/sabotage/reads_device_conf_int.patch	build_x_mixedmodels	gpu	fn-mixed-gee,fn-mixed-lmm,fn-mixed-glmm	mixedmodels/reads_device.mojo mm_conf_int_kernel writes each lower bound as the coefficient (device only): every conf_int part moves on the device side (lane cov-nf-b, GPU-gap round). Not yet measured.
```

Files to compile (both images): mixedmodels/{common,wptr,gee_words,gee,gee_device,lmm_words,lmm,lmm_device,glmm_words,
glmm,glmm_device,reads_words,reads,reads_device,nm,plan,native,host/native}.mojo, bindings/mixedmodels_{family,gee,
lmm,results,route}_door.mojo, bindings/mixedmodels_unpack.mojo (its `mm_device`, the refusal of device='gpu', is
removed: the doors admit the device through bindings/mixedmodels_route_door.mojo), bindings/_mojolearn_x_mixedmodels{,_host}.mojo, the native check mixedmodels/checks/mixedmodels_cases.mojo.
