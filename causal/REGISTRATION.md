# causal: the shared-file edits the integrator makes (lane nf-causal, 2026-12-01)

The lane created only its own files (`causal/`, `bindings/causal_*`, `bindings/_mojolearn_x_causal_host.mojo`,
`bindings/build_x_causal_host.sh`, `bindings/lane_tests/causal.json`, `python/mojolearn/causal.py`,
`python/mojolearn/_causal_door.py`, `python/mojolearn/tests/test_causal_*.py`, `tools/identity_lanes/causal.py`,
`docs/families/causal.md`). The binding module and its build shim are named `_mojolearn_x_causal_host.mojo` and
`build_x_causal_host.sh` because `bindings/build_host_family.sh x_causal` builds `bindings/_mojolearn_x_causal_host.mojo`
(the survival and statistics families' convention). Everything below is an edit to a shared file, as exact lines.

## 1. Generated entry (run, do not hand-write)

the per-binding build (`tools/merged_bindings.py entry`) writes `build/entry/entry__mojolearn_x_causal_host.mojo` (the same three
lines as `entry__mojolearn_x_survival_host.mojo`, names changed).

## 2. bindings/release_families.json

- `families`: add `"causal": ["_mojolearn_x_causal_host"]`.
- `python.rules`: add, beside the survival rows,
  `["causal.py", "causal"]`, `["_causal*.py", "causal"]`, `["_surface_causal.py", "causal"]`,
  `["_expansion_causal.py", "causal"]`.
  (The existing `["_causal_lm_fixtures.py", "-"]` and `["_native_parallel_causal_worker.py", "neural"]` rows must stay
  BEFORE `_causal*.py` so the first match keeps them where they are; check the matcher's order rule.)
- `lanes` is derived (`python3 tools/release_families.py derive --write`); the four lanes are DECLARED in
  `bindings/lane_tests/causal.json` (each `"causal"`).

## 3. bindings/merged_groups.json

- `dirs.host.groups`: add `"_mojolearn_native_x_causal_host": ["_mojolearn_x_causal_host"]`.
- `_doc`: append "2026-12-01 (lane nf-causal): _mojolearn_native_x_causal_host holds the one binding
  _mojolearn_x_causal_host (release family causal: propensity, IPW, AIPW, matching, meta-learners, uplift curves; it
  compiles the CPU LogisticRegression / LinearRegression / Ridge solvers in natively); new sources, no build has
  recorded its peak. One more host group."

## 4. bindings/development_groups.json

- `groups.host`: add `"x_causal": ["_mojolearn_x_causal_host"]`.

## 5. tools/release_github_build.py

- Peak table, beside the stats row:
  `# lane nf-causal (2026-12-01): the causal family's host group starts at the survival host's row (its closure adds the`
  `# glm host oracles); no RECORDED_UNIT_PEAK_GIB row until a build records its peak.`
  `("host", "_mojolearn_native_x_causal_host", "cuda"): 14, ("host", "_mojolearn_native_x_causal_host", "hip"): 13,`
- `MERGED_JOBS_PER_SET`: +1 host compile, with the comment line
  `#: Lane nf-causal (2026-12-01) adds one host compile (the causal host).` (recount the spare with the other nf lanes
  of the same wave).

## 6. python/mojolearn: the surface fragment, the door and the lazy names

The lane may not create `_surface_causal.py` or `_expansion_causal.py`; their full text follows.

`python/mojolearn/_surface_causal.py`:

```python
"""THE CAUSAL LANE'S HOST SURFACE FRAGMENT (lane nf-causal, 2026-12-01).

Owned by the `causal` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The causal family (release family `causal`, bindings/release_families.json):
propensity scores, trimming, overlap, inverse probability weighting, the
cross-fitted doubly robust learner, propensity-score matching, the S-, T- and
X-learner and the uplift curves; one host binding `_mojolearn_x_causal_host`
loaded by the glue itself (python/mojolearn/_causal_door.py). No GPU binding.
"""
GPU_BINDINGS = ()
FAMILIES = (
    dict(
        family="x_causal",
        binding="_mojolearn_x_causal_host",
        routes="_mojolearn_x_causal_host",
        loaded_by="python/mojolearn/_causal_door.py",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("fn-causal-ipw", "fn-causal-dr", "fn-causal-match", "fn-causal-uplift"),
        inference_lanes=(),
        forest_kinds=(),
        classes=("LogisticRegressionPropensityModel", "IPWEstimator", "DRLearner", "NearestNeighborMatch",
                 "SLearner", "TLearner", "XLearner"),
        display="causal inference and uplift (propensity, IPW, AIPW, matching, meta-learners, uplift curves)",
        host_modules=(
            "causal/common.mojo", "causal/nuisance.mojo", "causal/propensity.mojo", "causal/ipw.mojo",
            "causal/folds.mojo", "causal/dr.mojo", "causal/matching.mojo", "causal/meta.mojo", "causal/uplift.mojo",
            "bindings/causal_family_door.mojo", "bindings/causal_unpack.mojo", "bindings/causal_ipw_door.mojo",
            "bindings/causal_dr_door.mojo", "bindings/causal_match_door.mojo", "bindings/causal_uplift_door.mojo",
        ),
        exports=(
            "x_causal_call",
            "x_causal_host_numeric_mode", "x_causal_host_vendor", "x_causal_host_column", "x_causal_host_sabotage",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the causal family (host cores, every installation).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-causal-ipw": "LogisticRegressionPropensityModel, compute_propensity_score, trim_propensity, overlap_diagnostics, IPWEstimator (ATE, ATT; Horvitz-Thompson, Hajek, stabilized; Crump and bounds trimming)",
    "fn-causal-dr": "DRLearner: stratified cross-fitting folds, out-of-fold nuisances, AIPW ATE and ATT, linear CATE final model",
    "fn-causal-match": "NearestNeighborMatch: caliper, ratio, with and without replacement, shuffled order, ATT on matched pairs",
    "fn-causal-uplift": "SLearner, TLearner, XLearner; uplift_curve, qini_curve, perfect curves, uplift_auc_score, qini_auc_score",
}
PUBLIC_PENDING_LANES = {
    "fn-causal-ipw": "no reference",
    "fn-causal-dr": "no reference",
    "fn-causal-match": "no reference",
    "fn-causal-uplift": "no reference",
}
```

`python/mojolearn/_expansion_causal.py` (the survival door's shape: names resolved lazily from `causal.py`):

```python
"""THE CAUSAL LANE'S DOOR (lane nf-causal, 2026-12-01).

Owned by the `causal` expansion lane (`host_surface.EXPANSION_LANES`, fragment `_surface_causal.py`). Every name is
defined in `causal.py` (mojolearn.causal) and reached through the family's one entry (`_causal_door.py`). This door
imports nothing at its top: a name is resolved by importing `causal` at its first read and is then kept here.
"""
__all__ = ["LogisticRegressionPropensityModel", "compute_propensity_score", "trim_propensity",
           "overlap_diagnostics", "OverlapResult", "IPWEstimator", "DRLearner", "NearestNeighborMatch", "SLearner",
           "TLearner", "XLearner", "uplift_curve", "qini_curve", "perfect_uplift_curve", "perfect_qini_curve",
           "uplift_auc_score", "qini_auc_score"]

_EXPORTS = dict.fromkeys(__all__, "causal")
_DIR = frozenset(_EXPORTS) | {"__all__", "__builtins__", "__cached__", "__doc__", "__file__", "__loader__",
                              "__name__", "__package__", "__spec__", "_EXPORTS", "_DIR"}


def __getattr__(name):
    # glue: once per name, at its first read: import the one module that defines it
    where = _EXPORTS.get(name)
    if where is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(f"{__package__}.{where}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(_DIR)  # glue: module attribute names for dir
```

`python/mojolearn/host_surface.py` `EXPANSION_LANES`: append
`# lane nf-causal (2026-12-01): the causal family (python/mojolearn/_surface_causal.py)` and `"causal"`.

`python/mojolearn/_families.py`:
- the load-all module tuple: `# lane nf-causal: the causal door and the module its names live in` then
  `"_expansion_causal", "causal",`
- `EXPANSION_DOORS`: `"_expansion_causal",  # lane nf-causal`
- `SPLIT_DOORS`: add `"._expansion_causal"`.

`python/mojolearn/__init__.py` `_LAZY_NAMES` (beside the survival block):
`# _expansion_causal (lane nf-causal: the causal inference and uplift family)` and, for each of the 17 names of
`_expansion_causal.__all__`, `"<name>": "._expansion_causal",`. Also the module itself: `"causal": None,` as
`"fft": None` is listed (so `mojolearn.causal` resolves lazily), if the package lists submodules there.

The identity lanes call `ml.<name>` for these names, so the `_LAZY_NAMES` rows are required before a record.

## 7. tools/identity_break.py

- `LANE_REVISIONS`: no entry needed for new lanes (none of the statistics lanes has one); if the integrator wants
  explicit revisions: `"fn-causal-ipw": "nf-causal-20261201-1"`, `"fn-causal-dr": "nf-causal-20261201-1"`,
  `"fn-causal-match": "nf-causal-20261201-1"`, `"fn-causal-uplift": "nf-causal-20261201-1"`.
- Fixture floors (`tools/fixture_floors.py`): the lanes' rows are 300 (ipw, match) and 240 (dr, uplift); set each
  floor at those row counts if the floors table needs a row per new lane.
- The fragment `tools/identity_lanes/causal.py` loads BEFORE `functions.py` (id order): it reads no `_functions_*` name
  at load time; its lane bodies call `_functions_d` and `_functions_resident` at run time only.

## 8. tools/identity_lanes/coverage_sabotage.tsv (one row per arm; side cpu: one-sided lanes)

```
coverage-causal-ipw-hajek	causal/sabotage/ipw_hajek.patch	build_x_causal_host	cpu	fn-causal-ipw	causal/ipw.mojo ipw (the Hajek normalizer of the treated arm) divides by sum w1 + 1 (lane nf-causal): every Hajek and stabilized estimate, error and mean moves; the causal host binding (CPU column; one-sided lane). Not yet measured.
coverage-causal-dr-pseudo	causal/sabotage/dr_pseudo_outcome.patch	build_x_causal_host	cpu	fn-causal-dr	causal/dr.mojo dr_fit (the AIPW pseudo-outcome) weights the treated residual by 1 / (2 e) (lane nf-causal): the ATE, its error, the pseudo-outcome and the final model move. Not yet measured.
coverage-causal-match-tie	causal/sabotage/match_tie_rule.patch	build_x_causal_host	cpu	fn-causal-match	causal/matching.mojo _better (THE TIE RULE) gives equal distances to the larger control row (lane nf-causal): the lane's scores in thousandths tie, so the pairs and the ATT move. Not yet measured.
coverage-causal-uplift-qini	causal/sabotage/uplift_qini_ratio.patch	build_x_causal_host	cpu	fn-causal-uplift	causal/uplift.mojo curve (the Qini ratio) counts one control too many (lane nf-causal): the Qini curves and qini_auc_score move. Not yet measured.
coverage-causal-meta-xblend	causal/sabotage/meta_x_blend.patch	build_x_causal_host	cpu	fn-causal-uplift	causal/meta.mojo meta_effect (the X-learner's combination) weights the treated-arm CATE model by the propensity (lane nf-causal): the X-learner's effects and mean move. Not yet measured.
```

## 9. The native check wrapper

Copy `causal/checks/causal_check_main.mojo` to `checks/native_tests/causal_check.mojo` (header `# native-check: cpu`;
compiled with `-D MOJOLEARN_COLUMN_CPU` like the survival check), or point the native-check runner at it.

## 10. docs-site, README

- `docs-site/`: one page "Causal inference and uplift" listing the 17 names of `mojolearn.causal` (generated from the
  docstrings like the survival page).
- README table row: `| Causal inference and uplift | propensity scores, IPW, cross-fitted AIPW (DRLearner), matching, S/T/X-learners, uplift and Qini curves | CPU |`.

## 11. Requests (depends on other lanes or families)

- None on another nf lane. The stream is the tree's (`core/resample_index_map.mojo`), not nf-randstreams'; if that
  lane makes the public stream the one source of keys, `causal/folds.mojo` `stream_order` is the one adapter to move.
- GPU route of the meta-learners (the plan's "CPU and GPU" for uplift): it needs the GPU logistic fit
  (`glm/logistic_native_device.mojo` behind `LOGISTIC_NATIVE_ABI`) and a device least-squares fit composed inside one
  device binding of this family. The bodies here are row-parallel and written once; a device route adds the launches.
  Not done in this lane (one pass, code only); it is the next item for this family.

## Coverage round (2026-12-01)

Lane cov-nf-c. The four properties for every public name of `mojolearn.causal`. Nothing compiled or run.

### Sabotage rows (`tools/identity_lanes/coverage_sabotage.tsv`, append after the nf-causal block; TAB separated)

```
# lane cov-nf-c (2026-12-01): the causal family's coverage-round arms, RECORD OWED (release only)
coverage-causal-propensity	causal/sabotage/propensity_column.patch	build_x_causal_host	cpu	fn-causal-ipw,fn-causal-dr,fn-causal-uplift	causal/nuisance.mojo logit_proba returns the control column 1 - e (lane cov-nf-c): every propensity score (LogisticRegressionPropensityModel, compute_propensity_score), every IPW and DR estimate and the X-learner's blend move. Not yet measured.
coverage-causal-crump	causal/sabotage/crump_gamma.patch	build_x_causal_host	cpu	fn-causal-ipw	causal/propensity.mojo crump_alpha takes gamma one too large (lane cov-nf-c): the band of trim_propensity(method='crump') on the lane's wide scores and the kept rows move. Not yet measured.
coverage-causal-overlap	causal/sabotage/overlap_smd_weighted.patch	build_x_causal_host	cpu	fn-causal-ipw	causal/propensity.mojo overlap leaves the control arm unweighted in the weighted standardized difference (lane cov-nf-c): OverlapResult.smd_weighted and its digest_ move. Not yet measured.
coverage-causal-folds	causal/sabotage/crossfit_fold_shift.patch	build_x_causal_host	cpu	fn-causal-dr	causal/folds.mojo crossfit_folds puts every row one fold on (lane cov-nf-c): DRLearner.folds_ and, with three folds, every out-of-fold nuisance move. Not yet measured.
coverage-causal-meta-s	causal/sabotage/meta_s_coef.patch	build_x_causal_host	cpu	fn-causal-uplift	causal/meta.mojo meta_effect (S) reads the last covariate's coefficient in place of T's (lane cov-nf-c): SLearner.effect, ate and predict move. Not yet measured.
coverage-causal-meta-t	causal/sabotage/meta_t_diff.patch	build_x_causal_host	cpu	fn-causal-uplift	causal/meta.mojo meta_effect (T) returns mu0 - mu1 (lane cov-nf-c): TLearner.effect, ate and predict and the curves of the T-learner's effect move. Not yet measured.
coverage-causal-uplift-curve	causal/sabotage/uplift_curve_scale.patch	build_x_causal_host	cpu	fn-causal-uplift	causal/uplift.mojo curve (the uplift branch) scales by one row too few (lane cov-nf-c): uplift_curve, perfect_uplift_curve and uplift_auc_score move. Not yet measured.
coverage-causal-perfect-qini	causal/sabotage/perfect_qini_end.patch	build_x_causal_host	cpu	fn-causal-uplift	causal/uplift.mojo perfect_qini puts the end point one unit high (lane cov-nf-c): perfect_qini_curve and both qini_auc_score parts move. Not yet measured.
```

### Other shared files

- `docs/api/DIGEST_FIELDS.md`: regenerate with `python3 tools/gen_digest_fields.py` (it reads the rows this family's module now enters through `_digest_fields.rows`); no hand edit.
- No `LANE_REVISIONS` entry: the four lanes were never recorded (RECORD OWED); their fixtures grew (the digests,
  the Crump band on wide scores), bits of a first record only.
- `tools/sabotage_patches_apply_check.py` prints the eight patches as ORPHAN until the rows above are in the table.

### Bindings to build

`_mojolearn_x_causal_host` (bindings/causal_ipw_door.mojo: the overlap result is marked fitted, one attribute per call).

## GPU-gap round (2026-12-01)

Lane cov-nf-c-gpu-causal (branch `lane/cov-nf-c-gpu-causal`). Nothing compiled, imported or run. The causal family
gets a device column: a NEW GPU binding `_mojolearn_x_causal` (bindings/_mojolearn_x_causal.mojo, entry
`x_causal_run(words, count)`, causal/device.mojo + causal/device_match.mojo + causal/device_fold.mojo) beside the host
binding, connected at import by python/mojolearn/_causal_door.py into the context as `causal_gpu_image`, exactly as
`mojolearn.bayes` connects `_mojolearn_x_bayes`. Every step is one `@always_inline` body of causal/bodies.mojo (UInt64
words of core/d64_words.mojo) called by the host loop and by the kernel.

### Names moved to the GPU (device None / 'gpu' / 'cpu'): all 17 public names
`LogisticRegressionPropensityModel` (fit, fit_predict, predict), `compute_propensity_score`, `trim_propensity`,
`overlap_diagnostics` (OverlapResult), `IPWEstimator`, `DRLearner`, `NearestNeighborMatch`, `SLearner`, `TLearner`,
`XLearner`, `uplift_curve`, `qini_curve`, `perfect_uplift_curve`, `perfect_qini_curve`, `uplift_auc_score`,
`qini_auc_score`. No "cannot".

### The fits: the linear family's MEMBERS (no second copy of a solver)
Every nuisance, outcome and final fit is `logistic_member_v2` (LogisticRegression, kind 0) or `linear_member_v2`
(LinearRegression kind 0, Ridge kind 1) through core/member_abi.mojo (causal/nuisance.mojo). The door admits each with
the family's own admission (`logistic_member_admit` / `linear_member_admit`, bindings/causal_members_unpack.mojo) on a
copy of a template's fields carrying the causal call's parameters and `device` word, so the member's route is the
call's column: the GPU image's QN / least-squares solver on a device call, the host image's on the CPU column. The
fits return their words; the predictions, pseudo-outcomes, imputed effects, blends and folds run on the call's column
(causal/device_dr.mojo `op_dr`, `op_x_impute`, `op_effect`; the host twins in causal/dr.mojo and causal/meta.mojo, one
body each in causal/bodies.mojo). Deleted: the direct `qn_fit_host_run` / `host_ols_fit` / `host_ridge_fit` calls,
their column centring (`col_means`) and the glm host oracles they compiled into the causal host binding.
Host steps that stay (stated): THE FOLDS (causal/folds.mojo, a seeded integer permutation, before the first fit); the
member calls' own transfers (a member's views are host words: core/member_abi.mojo); the X-learner's per-arm gather of
the device-imputed effects between its two member stages.

**depends on** (shared, exact entries): core/member_abi.mojo `member_new`, `member_call`, `member_free`,
`member_kind_capabilities`, `member_resolve_family`, MEMBER_OP_FIT / MEMBER_OP_EXPORT, MEMBER_BLOCK_COEF / _SCALARS /
_FAMILY; providers/python/member_logistic_boundary_door.mojo `logistic_member_admit`;
providers/python/member_linear_boundary_door.mojo `linear_member_admit`; the member tables published by the
estimators images (identical and fast, every vendor).

### python/mojolearn/_families.py `DEPENDS` (shared)
Add `"causal": ("model_selection", "linear_model"),` (python/mojolearn/_causal_door.py enters `_connect_members` in the
estimator hub's pass: it needs the linear model family's members and the hub's plan table connected).

### Bits
- Host column unchanged for the scores, clip, Crump, trimming, overlap, IPW, curves and scores (the same IEEE
  operations in the same order, now spelled as the shared bodies).
- BITS CHANGE (host column): every fit of LogisticRegressionPropensityModel, compute_propensity_score, IPWEstimator
  (from X), DRLearner and the S/T/X-learners is now the member's own fit (LinearRegression / Ridge with their own
  intercept handling in place of the causal centring; LogisticRegression with the estimator's own checked arguments).
- BITS CHANGE: `NearestNeighborMatch` WITHOUT replacement. The serial greedy visit is replaced by THE ROUNDS
  (causal/matching.mojo docstring): parallel proposals, a control accepts the proposer with the smallest (distance,
  visit position). Pairs, `n_matched_` when ratio > 1 with contested controls, the ATT and its error can change;
  each row's controls are listed in the order it received them. With replacement: unchanged. The skip lists and the
  serial visit loop are deleted (nothing else used them). Lane fn-causal-match was never recorded: no revision.

### bindings/merged_groups.json
- GPU groups (both directory sets where `_mojolearn_native_bayes` appears, identical and fast):
  `"_mojolearn_native_causal": ["_mojolearn_x_causal"]`.
- `darwin_metal1` list: `"_mojolearn_x_causal"` (bindings/build_x_causal.sh passes `--target-accelerator metal:1`).
- `_doc`: `"2026-12-01 (lane cov-nf-c-gpu-causal): _mojolearn_native_causal holds the causal family's GPU binding
  _mojolearn_x_causal (scores, trimming, overlap, IPW, matching, uplift curves; release family causal)."`

### bindings/development_groups.json
- GPU: `"x_causal": ["_mojolearn_x_causal"]` (the host entry `"x_causal": ["_mojolearn_x_causal_host"]` stays).

### bindings/release_families.json
- `families`: `"causal": ["_mojolearn_x_causal", "_mojolearn_x_causal_host"]` (replaces the host-only entry).

### python/mojolearn/_surface_causal.py (the family's fragment; edit in place)
- `GPU_BINDINGS = ("_mojolearn_x_causal",)`; in the family dict `routes="_mojolearn_x_causal",` (replacing
  `routes=None` and its comment); `exports` gains `"x_causal_run", "x_causal_numeric_mode", "x_causal_vendor",`;
  `host_modules` gains `"causal/bodies.mojo", "causal/request.mojo"`; `wheel_note`: "Ships: the causal family (host
  cores, every installation) and its GPU binding (scores, trimming, overlap, IPW, matching, uplift curves)."
- `python/mojolearn/_host_routes.py`: regenerate (`python3 tools/host_routes_table.py --write`).

### Generated entry
the per-binding build (`tools/merged_bindings.py entry`) writes `build/entry/entry__mojolearn_x_causal.mojo` (module body
`build__mojolearn_x_causal`).

### Packaging, smoke and `_backend` lists
Every list naming `_mojolearn_x_bayes` gets `_mojolearn_x_causal` beside it (packaging/linux, packaging/macos, the
smoke lists, `_backend._MODULES`, the FAST set if bayes is in it). Builds IDENTICAL and FAST like bayes.

### tools/release_github_build.py
`("identical", "_mojolearn_native_causal", "cuda"): 13, ("identical", "_mojolearn_native_causal", "hip"): 13,`
`("fast", "_mojolearn_native_causal", "cuda"): 11, ("fast", "_mojolearn_native_causal", "hip"): 11,` with the comment
`# lane cov-nf-c-gpu-causal (2026-12-01): the causal GPU group starts at the bayes rows (it compiles the glm QN
decision closure); no RECORDED_UNIT_PEAK_GIB row yet.` and `MERGED_JOBS_PER_SET` +1 GPU compile.

### tools/metal_float64_lint_allow.txt (the device bodies reach these by name only through the host branch)
```
core/d64_words.mojo:dw  # SAFE-HOST: called only in the `else` (host) branch of `comptime if is_gpu()` in dadd / dsub / dmul / ddiv / dsqrt / dexp / dlog; the kernel branch is core/soft_f64 word arithmetic
core/d64_words.mojo:dv  # SAFE-HOST: as dw (host branch of `comptime if is_gpu()` only)
checks/numerics.mojo:identical_mul64  # SAFE-HOST: reached by name from core/d64_words.mojo dmul's host branch (`else` of `comptime if is_gpu()`); the kernel branch is sf64_mul
checks/numerics.mojo:identical_exp64  # SAFE-HOST: reached by name from core/d64_words.mojo dexp's host branch; the kernel branch is sf64_exp
checks/numerics.mojo:identical_log64  # SAFE-HOST: reached by name from core/d64_words.mojo dlog's host branch; the kernel branch is sf64_log
```
(Lane cov-nf-b may add the same lines for its own d64 bodies: keep one copy.) The existing `pinned_mul_f64`,
`portable_exp64`, `portable_log64` lines name only survival/w64.mojo: append "and core/d64_words.mojo's host branch"
to each reason if the lint reaches them through d64 too.

### Native check
Copy `causal/checks/causal_device_check_main.mojo` to `checks/native_tests/causal_device_check.mojo` unchanged
(`# native-check: gpu`): every device request against the host function, word for word, at 300 and 2100 rows.

### tools/identity_lanes/coverage_sabotage.tsv: REPLACE the seven rows of the arms now on the shared bodies
(`coverage-causal-ipw-hajek`, `coverage-causal-match-tie`, `coverage-causal-uplift-qini`, `coverage-causal-propensity`,
`coverage-causal-crump`, `coverage-causal-overlap`, `coverage-causal-uplift-curve`), APPEND the device-only arms; TAB
separated:
```
# lane cov-nf-c-gpu-causal (2026-12-01): the causal GPU-gap arms, RECORD OWED (release only)
coverage-causal-ipw-hajek	causal/sabotage/ipw_hajek.patch	build_x_causal,build_x_causal_host	cpu+gpu	fn-causal-ipw	causal/bodies.mojo ipw_stats (the body both columns run) divides the treated Hajek sum by sum w1 + 1: every Hajek and stabilized estimate, error and mean moves on both sides. Not yet measured.
coverage-causal-match-tie	causal/sabotage/match_tie_rule.patch	build_x_causal,build_x_causal_host	cpu+gpu	fn-causal-match	causal/bodies.mojo tie_better (THE TIE RULE, both columns) gives equal distances to the larger control row: the lane's tied scores move the pairs and the ATT on both sides. Not yet measured.
coverage-causal-uplift-qini	causal/sabotage/uplift_qini_ratio.patch	build_x_causal,build_x_causal_host	cpu+gpu	fn-causal-uplift	causal/bodies.mojo curve_point (the Qini ratio, both columns) counts one control too many: the Qini curves and qini_auc_score move on both sides. Not yet measured.
coverage-causal-propensity	causal/sabotage/propensity_column.patch	build_x_causal,build_x_causal_host	cpu+gpu	fn-causal-ipw,fn-causal-dr,fn-causal-uplift	causal/bodies.mojo proba_word returns 1 - e: every propensity score moves on both sides (IPW, DRLearner and the X-learner included). Not yet measured.
coverage-causal-crump	causal/sabotage/crump_gamma.patch	build_x_causal,build_x_causal_host	cpu+gpu	fn-causal-ipw	causal/bodies.mojo crump_alpha_word takes gamma one too large: the Crump band on the lane's wide scores and the kept rows move on both sides. Not yet measured.
coverage-causal-overlap	causal/sabotage/overlap_smd_weighted.patch	build_x_causal,build_x_causal_host	cpu+gpu	fn-causal-ipw	causal/bodies.mojo smd_word pools the treated variance twice: OverlapResult.smd_unweighted, smd_weighted and its digest_ move on both sides. Not yet measured.
coverage-causal-uplift-curve	causal/sabotage/uplift_curve_scale.patch	build_x_causal,build_x_causal_host	cpu+gpu	fn-causal-uplift	causal/bodies.mojo curve_point (the uplift branch) scales by one row too few: uplift_curve, perfect_uplift_curve and uplift_auc_score move on both sides. Not yet measured.
coverage-causal-perfect-qini	causal/sabotage/perfect_qini_end.patch	build_x_causal_host	cpu	fn-causal-uplift	causal/uplift.mojo perfect_qini (the host column) puts the end point one unit high: perfect_qini_curve and qini_auc_score move on the host side; the device is untouched. Not yet measured.
coverage-causal-gpu-predict	causal/sabotage/gpu_predict.patch	build_x_causal	gpu	fn-causal-ipw	causal/device.mojo k_proba clips every device score to the lower bound: LogisticRegressionPropensityModel.predict and every IPW from X move on the device; the host is untouched. Not yet measured.
coverage-causal-gpu-crump	causal/sabotage/gpu_crump.patch	build_x_causal	gpu	fn-causal-ipw	causal/device.mojo k_crump_search takes k* one too small: the device Crump band and kept rows move. Not yet measured.
coverage-causal-gpu-overlap	causal/sabotage/gpu_overlap.patch	build_x_causal	gpu	fn-causal-ipw	causal/device.mojo k_arm_final drops a factor of the ESS: the device overlap diagnostics move. Not yet measured.
coverage-causal-gpu-ipw	causal/sabotage/gpu_ipw.patch	build_x_causal	gpu	fn-causal-ipw	causal/device.mojo k_ipw_se omits the square root: every device IPW error, interval and p-value moves. Not yet measured.
coverage-causal-gpu-curve	causal/sabotage/gpu_curve.patch	build_x_causal	gpu	fn-causal-uplift	causal/device.mojo k_points puts every device x one row short: the device curves and scores move. Not yet measured.
coverage-causal-gpu-score	causal/sabotage/gpu_score.patch	build_x_causal	gpu	fn-causal-uplift	causal/device.mojo k_score reads the baseline at the wrong point: the device uplift and Qini scores move. Not yet measured.
coverage-causal-gpu-fold	causal/sabotage/gpu_fold.patch	build_x_causal	gpu	fn-causal-ipw,fn-causal-match,fn-causal-uplift	causal/device_fold.mojo k_fold_chunks drops each device fold's last term: every device sum moves. Not yet measured.
coverage-causal-gpu-match	causal/sabotage/gpu_match.patch	build_x_causal	gpu	fn-causal-match	causal/device_match.mojo km_propose ignores the caliper in the device rounds: the lane's caliper 0.05 part moves on the device. Not yet measured.
coverage-causal-folds	causal/sabotage/crossfit_fold_shift.patch	build_x_causal_host	cpu+gpu	fn-causal-dr	causal/folds.mojo crossfit_folds puts every row one fold on; the door computes THE FOLDS for both columns, so DRLearner.folds_ and the out-of-fold nuisances move on both sides. Not yet measured. (REPLACES the cov-nf-c row of the same name.)
coverage-causal-dr-pseudo	causal/sabotage/dr_pseudo_outcome.patch	build_x_causal,build_x_causal_host	cpu+gpu	fn-causal-dr	causal/bodies.mojo dr_pseudo_row weights the treated residual by 1 / (2 e) on both columns: the ATE, its error, the pseudo-outcome and the final model move. Not yet measured. (REPLACES the nf-causal row of the same name.)
coverage-causal-meta-xblend	causal/sabotage/meta_x_blend.patch	build_x_causal,build_x_causal_host	cpu+gpu	fn-causal-uplift	causal/bodies.mojo x_blend_word weights the treated-arm CATE model by the propensity on both columns: the X-learner's effects and mean move. Not yet measured. (REPLACES the nf-causal row of the same name.)
coverage-causal-x-impute	causal/sabotage/x_impute.patch	build_x_causal,build_x_causal_host	cpu+gpu	fn-causal-uplift	causal/bodies.mojo x_impute_row takes the treated rows against mu1: the X-learner's tau1 and effects move on both sides. Not yet measured.
coverage-causal-member	causal/sabotage/member_intercept.patch	build_x_causal_host	cpu+gpu	fn-causal-dr,fn-causal-uplift	causal/nuisance.mojo linear_fit reads every linear member's intercept a quarter high (the door's RUN, both columns): every outcome and final model moves. Not yet measured.
coverage-causal-gpu-dr	causal/sabotage/gpu_dr.patch	build_x_causal	gpu	fn-causal-dr	causal/device_dr.mojo k_dr_nuisance reads mu0 from the treated model: the device DR estimate moves. Not yet measured.
coverage-causal-gpu-effect	causal/sabotage/gpu_effect.patch	build_x_causal	gpu	fn-causal-uplift	causal/device_dr.mojo k_effect returns mu0 - mu1 for the T-learner: the device effects and the curves of them move. Not yet measured.
coverage-causal-gpu-impute	causal/sabotage/gpu_impute.patch	build_x_causal	gpu	fn-causal-uplift	causal/device_dr.mojo k_impute swaps mu0 and mu1: the device X-learner moves. Not yet measured.
coverage-causal-gpu-match-replace	causal/sabotage/gpu_match_replace.patch	build_x_causal	gpu	fn-causal-match	causal/device_match.mojo km_replace drops the last sorted control: the device with-replacement pairs move. Not yet measured.
```

### Lanes
Every causal lane runs both sides (all four `_one_sided` records removed in tools/identity_lanes/causal.py).
bindings/lane_tests/causal.json: fn-causal-ipw, fn-causal-dr, fn-causal-uplift declare [causal, linear] (the members);
fn-causal-match causal. No `LANE_REVISIONS` (never recorded).

### README / SUPPORT_MATRIX
README causal row: last column `CPU` -> `CPU and GPU`. SUPPORT_MATRIX: as bayes' row.

### What the orchestrator compiles
`bindings/build_x_causal.sh` (NEW GPU binding; identical and fast; NVIDIA, AMD, Metal) and
`bindings/build_x_causal_host.sh` (changed: causal_unpack device rule, every door, the host bodies, the members'
admission: it now compiles providers/python/member_logistic_boundary_door.mojo and member_linear_boundary_door.mojo in
and no longer the glm host oracles).
