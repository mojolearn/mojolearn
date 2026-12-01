# causal: the shared-file edits the integrator makes (lane nf-causal, 2026-12-01)

The lane created only its own files (`causal/`, `bindings/causal_*`, `bindings/_mojolearn_x_causal_host.mojo`,
`bindings/build_x_causal_host.sh`, `bindings/lane_tests/causal.json`, `python/mojolearn/causal.py`,
`python/mojolearn/_causal_door.py`, `python/mojolearn/tests/test_causal_*.py`, `tools/identity_lanes/causal.py`,
`docs/families/causal.md`). The binding module and its build shim are named `_mojolearn_x_causal_host.mojo` and
`build_x_causal_host.sh` because `bindings/build_host_family.sh x_causal` builds `bindings/_mojolearn_x_causal_host.mojo`
(the survival and statistics families' convention). Everything below is an edit to a shared file, as exact lines.

## 1. Generated entry (run, do not hand-write)

`python3 tools/merged_bindings.py entries` writes `bindings/entry/entry__mojolearn_x_causal_host.mojo` (the same three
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
