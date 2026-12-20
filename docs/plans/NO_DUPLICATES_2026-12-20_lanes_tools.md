# w510: duplicates in Mojolearn (read-only inventory, tree ~/mojolearn-wt/w506 at b51c010fa0)

Relaunch of 2026-12-20 (the first attempt ended on a network failure before writing). Sections B and C first,
then A for the core table (`src/capi/mojolearn_api.json`) only; w512 covers A across everything shipped.
Method: rg/sed/git reads, and `jq` as a read-only JSON filter; nothing compiled, generated or run. Scratch tables in
`~/mojolearn-evidence/briefs-20261220/w510-scratch/`.

Classes: TRUE = true duplicate (merge); NEC = necessary (reason given); PARAM = can be a parameter / case / second call
of the other (which one named).

Sections: B, then C, then A (core table), then the summary.

## B. Verify lanes (done first)

Scope read: `src/core/schema/verify_lanes.json` and the 37 files of `src/core/schema/verify_lanes.d/` (2,864 lanes,
extracted to `w510-scratch/lanes_all.jsonl`), the estimators' own lanes as listed in `src/core/verify_coverage.tsv`
(871 own lanes, `w510-scratch/own_lanes.tsv`) and their sources in `src/capi/tests/conformance.cases` / the schema's
`conformance_verify`, the function cases in `src/capi/tests/function_estimator_cases_*.json`, and branch lane/w509.
Method: each lane's body normalized (lane name, note, old_case, profile, same_as, expect, tamper, batch, cost_allow
removed; keys sorted; the generator's defaults filled in: `fixture` "shared" (tools/ops/gen_verify_table.py:789,1108),
`construct` {}, call `input` "x"), then grouped. Exact groups: `w510-scratch/exact_dups2.txt`; groups that differ
only in a `device` value: `dev_dups.txt`; same fit, different digested method: `samefit_groups.txt`; default-construct
lanes whose method another lane already digests: `g8_classical_twins.tsv`.

### B1. Same body, same inputs (exact, after normalization)

| # | lane kept | lane that duplicates it | proof | class | merge size | order |
|---|---|---|---|---|---|---|
| B1.1 | `Pipeline` own lane (`src/core/schema/pipeline.json:11` conformance_verify: make StandardScaler + LogisticRegression, refs steps scaler/clf, call predict_proba, shared fixture) | `identity.pipeline.scaler-logistic` (`verify_lanes.d/pipeline.json:3`; also on lane/w509 `pipeline.json:3`) | same make, refs, fixture, call; verify_coverage.tsv:294 lists both executing Pipeline[fit,call:predict_proba] | TRUE | delete one lane entry (1 file + regenerated table/coverage/references); no public change | 1 |
| B1.2 | `identity.x-prep-lda-methods.log_proba` (`G2.json:318`) | `identity.api.LinearDiscriminantAnalysis.predict_log_proba` (`G8.json:58`) | both: LDA, default construct, shared fixture, predict_log_proba | TRUE | delete G8 entry; no public change | 1 |
| B1.3 | `identity.x-prep-lda-methods.joint` (`G2.json:315`) | `identity.api.LinearDiscriminantAnalysis.predict_joint_log_proba` (`G8.json:59`) | identical body | TRUE | as B1.2 | 1 |
| B1.4 | `identity.x-prep-gaussian-nb-methods.joint` (`G2.json:333`) | `identity.api.GaussianNB.predict_joint_log_proba` (`G8.json:53`) | identical body | TRUE | as B1.2 | 1 |
| B1.5 | `identity.x-decomp-robust-cov` (`G5.json:871`) | `identity.x-decomp-robust-cov-fit-predict` (`G2.json:233`) | EllipticEnvelope(contamination 0.05, support_fraction 0.7, random_state 1), shared fixture, fitted state digested, both | TRUE | delete one | 1 |
| B1.6 | `identity.sequence-adafactor` (`G6a.json:979`) | `identity.sequence-adafactor-device` (`G3.json:44`) | Adafactor(lr .03, beta2_decay -.6, d 2, wd .1), the same 2x3 bind_params + step calls, state digested; G3's own note says the resident-against-host equality moved to a property map | TRUE | delete one | 1 |
| B1.7 | `identity.fn-metrics-entropy` (`G4.json:527`) | `identity.metrics-classification.entropy.base2` (`G1.json:1240`) | metrics.entropy base 2 on the same six labels [0,0,1,1,1,2] | TRUE | delete one | 1 |
| B1.8 | `identity.gbdt-cat-rmse.rmse_onehot` (`G1.json:405`) | `identity.gbdt-cat-noise.rmse_onehot_defaults` (`G1.json:481`) | identical construct (n_est 3, depth 6, lr .1, l2 3, borders 128, Plain, rs 7, RMSE, cat_features [2], Bayesian, temp 1, strength 1) and identical data | TRUE | delete one | 1 |
| B1.9 | `GEE` own lane (`conformance.cases:196`; endog/exog/groups) | `Gaussian` own lane (`mixedmodels.json:385`, conformance.cases:199) and `Independence` own lane (`mixedmodels.json:422`, conformance.cases:202) | the three E records carry byte-identical construct values (hash 234546834d19 over the endog/exog/groups block); Gaussian() and Independence() are GEE's defaults, so all three fit the same GEE; AGENTS.md part 2 "a named constructor whose body an existing lane runs is covered by that lane" | TRUE | replace the two `conformance_verify` entries by `verify_none` sentences naming GEE's lane (as w509 did for make_pipeline); coverage exemptions; no public change | 2 |
| B1.10 | `GEE` own lane | `identity.fn-mixedmodels-explicit.default` (`G7.json:685`, `{"estimator":"GEE"}` and nothing else) | same as the own lane (default construct, shared fixture, fit digest) | TRUE | delete; re-point `identity.fn-mixedmodels-explicit.gauss-indep` (`G7.json:686`) `same_as` at the GEE own lane (needs the generator to accept an own lane's name in same_as: check `tools/ops/gen_verify_table.py` same_as resolution) | 2 |
| B1.11 | `seed.mlp_unseeded` (`verify_lanes.json:1130`) | `seed.mlp_unseeded_again` (`verify_lanes.json:1134`, same_as) | identical body | NEC: the second fit in the same process catches a process-global seed counter that the recorded reference cannot (the first fit would still match the reference) | keep; reason is in its note | - |

### B2. Same body, differ only by `device: "cpu"` (19 lanes force the CPU route; 17 are twins)

`identity.from-arrays.{rfr,rfc,etr,etc}` / `.cpu` (`G3.json:~80-100`), `identity.load-model.{rfr-predict,rfc-proba}` /
`.cpu`, `identity.cover2.{standard-scaler,minmax-scaler,gbdt,forest}.save-load` / `.cpu`, `identity.cover2.gbdt.from-text`
/ `.cpu`, `identity.byte-lm-infer.sha256` / `.cpu` (`cover2.json:142` and neighbours; `G10.json` 4). Each `.cpu` note says
"held to the lane without a device" (example `G3.json:94`, `cover2.json:143`). On the CPU column both lanes run the
same code twice; on a GPU column the `.cpu` lane runs the GPU library's CPU route.
Class: PARAM. The multi-driver check (`src/core/verify_run.mojo`, w507) already re-runs a lane with a changed devices
value and requires the same digest; the same mechanism with "device cpu" on every GPU column covers these and every
other lane's CPU route, and the 17 `.cpu` lanes go. Coverage lost: none (wider). Size: verify_run.mojo (one re-run
kind), 3 schema files, generator; no public change. Order 4 (after B1, since it touches verify's runner).

### B3. One fit, several lanes, each digesting another method (100 groups, 266 lanes; `samefit_groups.txt`)

Examples: `identity.fn-survx-aft.weibull*` (6 lanes, one WeibullAFTFitter fit, digests fit / survival / cumhaz / median /
percentile / expectation); the same for lognormal, loglogistic, exponential AFT; `identity.trees-dt-clf-methods*`,
`identity.m-rf-methods*`, `identity.fn-statespace-kf.*`, `identity.fn-seqmc-hmm-categorical.*`, the `*-score` lanes
beside their fit lanes (`identity.x-sgd-clf` / `-score`, ...). Every lane refits. A lane has ONE digest
(`src/core/verify_types.mojo:405-409` `digest_call`). Class: PARAM (a lane with several digested calls, one digest
each or one combined) would turn 266 lanes into 100 and cut the refits; coverage lost: none if each call's tamper arm
is kept. NEC as things stand (one digest per lane is the verify's design). Size: verify_types.mojo, verify_run.mojo,
gen_verify_table.py, ~15 schema files; no public change. Order 6 (largest change, smallest gain per lane; Andrew to
decide whether lanes should carry several digests).

### B4. Default-construct G8 lanes whose estimator and method another lane already digests (44 lanes; `g8_classical_twins.tsv`)

G8's own source says it adds "a lane for every numerical endpoint check whose path (estimator, distinguishing params,
method ...) no existing core lane runs" (`G8.json` source), yet 44 of its `identity.api.<Estimator>.<method>` lanes
digest a method a G2/G5 lane already digests on the same estimator, at the default construct (three of them exactly:
B1.2-B1.4). Examples: `identity.api.DecisionTreeClassifier.apply` (`G8.json`) vs `identity.trees-dt-clf-methods`
(`G2.json`, max_depth 8, entropy); `identity.api.RandomForestRegressor.{apply,predict_with_leaves,staged_predict}` vs
`identity.m-rf-methods.reg_*`; `identity.api.GaussianMixture.{aic,bic}` vs `identity.gmm-methods.{aic,bic}`;
`identity.api.GradientBoosting.get_leaf_values` vs `identity.m-gbdt-readbacks.leaf_values`; the
`{Bernoulli,Categorical,Complement,Multinomial}NB.predict_joint_log_proba` lanes vs the `x-prep-*-nb-methods.joint` lanes.
Class: TRUE for the method (same body); the default-construct fit they add is the estimator's own lane's fit. Check
before deleting: `identity.api.KernelDensity.score_samples` (default gaussian kernel: keep unless `identity.kde` is
gaussian), `identity.api.IsolationForest.decision_function` (default vs `identity.iforest-tuned`). Excluded as not
duplicates: `identity.api.IncrementalPCA.partial_fit` and `identity.api.LatentDirichletAllocation.partial_fit`
(partial_fit is another body than fit). Size: one file (G8.json), regenerated tables; no public change. Order 3.

### B5. The five driver lanes of 2026-12-20 (`verify_lanes.d/multi_gpu_drivers.json:132-170`) against the lanes above them

| lane | against | finding | class |
|---|---|---|---|
| `distributed.driver_isolation_forest_score` (:146) | `distributed.driver_isolation_forest` (:93) | its first call IS :93's whole lane (same make IsolationForest(16, rs 0), same X 64x4 "hash", devices [0], `parallel_ensemble.fit_isolation_forest`); :93 digests the forest, :146 the scores of 32 more rows | PARAM: :93 becomes redundant once a lane can digest two calls (B3); until then keep both (a forest difference that leaves 32 scores equal would be missed). No public change |
| `distributed.driver_ordered_rmse` (:155), `distributed.driver_feature_freq` (:164) | `distributed.driver_boosting` (:100) | three lanes, three public functions (`parallel_ensemble.fit_boosting` / `fit_ordered_rmse` / `fit_feature_freq`), one multi-device body (`gbdt/methods/pointwise_multi_gpu.mojo` per each note); different estimators, so the lanes are not duplicates of each other; the FUNCTIONS are (section A, row A1) | lanes NEC (different estimator paths); they follow A1: when the three functions become one `devices=` parameter of `fit`, these become three `devices` lanes of the estimators' own fit |
| `distributed.driver_graph_single` (:132) | `parallel_graph.fit_graph` function lane (eight rows, default linkage) | different route (single linkage vs tree) by its note | NEC |
| `distributed.driver_umap_transform` (:139) | `parallel_graph.transform_umap` function lane | the function lane transforms its own training rows (no search); this lane reaches the search | NEC |
| (above :132) `distributed.driver_logistic` (:116) / `_binary` (:124) | each other | same function and make, labels k 3 vs k 2 select the C>1 vs C==1 objectives | NEC (two routes) |
| (above) every `distributed.driver_*` | the `parallel_*` function's own lane (`verify_coverage.tsv:813-849`) | same public function twice: the function's own lane (its first conformance case, 8 rows, `src/capi/tests/function_estimator_cases_p1a.json`/`p1b.json`) and the driver lane (split-sized); the function case already states `same_as: {method: fit}` (e.g. `function_estimator_cases_p1b.json:14-17`) | PARAM: make the function's first case the split-sized fixture and drop the driver lane, or (better, with A1) both disappear into the estimators' lanes with a `devices` value |
| `identity.psd-boosting-reg` (`G9.json:121`) | `parallel_ensemble.fit_boosting` own lane + `distributed.driver_boosting` | same function, a GBDT regressor, no devices value (so it tests nothing the other two do not) | TRUE: delete |
| `identity.psd-gram-pca` (`G9.json:114`) | `distributed.driver_gram_tsvd` (y=None Gram form, TruncatedSVD) and the function lane (Ridge) | the PCA member's y=None form through `fit_gram_estimator` without devices | PARAM: give it the devices value and split-sized rows, or drop it if PCA's centering is the TSVD Gram route; check `fit_gram_estimator`'s member dispatch first |

### B6. Branch lane/w509 (`~/mojolearn-wt/w509`, head b24d12ba56), `verify_lanes.d/pipeline.json`

- w509 already deleted the three named-constructor lanes (make_column_transformer, make_union, make_pipeline;
  commit 8dbc6d3d9e) and added `identity.column-transformer.passthrough-remainder` (`pipeline.json:10`): no other lane runs
  ColumnTransformer (`verify_coverage.tsv:32` covered 0), so it is NOT a duplicate.
- `identity.pipeline.scaler-logistic` (`pipeline.json:3`) is still there and is B1.1's duplicate of Pipeline's own lane:
  w509 should delete it in the same branch.
- `src/core/verify_coverage.tsv` on w509 is not regenerated (still says ColumnTransformer covered 0 and lists the
  named constructors with old sentences): RUN OWED for the orchestrator (`python3 tools/ops/gen_verify_table.py`) at the
  merge.

### B7. Not duplicates (checked)

- `same_as` lanes (129; `w510-scratch/same_as.tsv`): each runs a second route that must give the first one's digest
  (checkpoint restore, reload, explicit spec vs default). NEC by construction; only B1.10's target is itself a duplicate.
- GP kernel own lanes (`gp_kernels.json:9-196`): every kernel at non-default values; not GPR's default kernel lane.
- ParticleFilter / LinearGauss / StochVol / BearingsOnly own lanes (`seqmc.json:289-446`): different models or seeds.
- `Sequential` / `Session` program lanes: grouped by my key only because their bodies are call lists; each builds a
  different program.

Section B counts: TRUE 53 lanes to delete (B1.1, B1.5-B1.8: 5; B1.9: 2; B1.10: 1; B4: 44, which include B1.2-B1.4; psd-boosting-reg: 1); PARAM 4 kinds
(B2: 17 lanes; B3: 266 lanes in 100 groups; driver/function pairs: 20 functions; psd-gram-pca); NEC listed with reasons.

## C. Checks, tools and code paths with a twin

Scope read: `tools/` (507 entries) and `tools/ops/` (188) by name and header, then each candidate pair's callers
(`rg -l`); the release tool package; the verify runner; the Session schema's save/load family. Every row below has its
proof; pairs that turned out to be different jobs are listed at the end of the section.

| # | names | proof | class | merge size | order |
|---|---|---|---|---|---|
| C1 | `tools/ops/wheel_verify_smoke.sh` step `core-verify` vs step `verify` | `wheel_verify_smoke.sh:239-241` runs `core_verify_column.sh` (every lane + tamper, through the tree's `python_capi` adapter) over the installed library; `:245-262` then runs `python -m mojolearn verify` (every lane) and `verify --tamper-test` of the installed package over the same library; `:253` says "the per-unit parallel run of the same lanes is the core-verify step" | TRUE (every lane and the tamper run twice on one library per smoke) | keep the public command (what "The verify command is protected" protects), give it the per-unit parallel split (`verify --units`, as core_verify_column.sh uses), and reduce the other step to the lane-list comparison; 2 files (`wheel_verify_smoke.sh`, `.py`); no public change | 1 |
| C2 | three in-repo evidence homes and writers: `tools/ops/verdict_table.py` -> `docs/tests/latest/` (rows include every verify unit); `tools/verification_evidence.py` -> `verification/latest/<column>/` (installed by `tools/box_persist.py:524-527`, called from `gpu_smoke_job.sh`, `cpu_box_checks_job.sh`, `proving_job.sh`); `tools/release_evidence_set.py` -> `bench/results/release_evidence/` (`release_tool/publication.py:558-561`, `state.py:277`) | AGENTS.md part 2 "Evidence is stored once ... ONE HOME ... one fixed place per kind (`docs/tests/latest/` for the checks)"; `verification/` holds only EVIDENCE.md and README.md today and `bench/results/release_evidence/` is absent, so two of the three writers write homes that no longer exist in the tree | TRUE (two writers of the same kind of record) | one writer (`verdict_table.py`) with a kind column for identity columns and the release record; delete `verification_evidence.py` and its `install` call, `release_evidence_set.py` (or fold its manifest into verdict_table); ~8 files; no public change | 2 |
| C3 | the `release.py` shim in tools/ (deleted since) vs `tools/release_capi.py` vs `pixi run release` | its lines 4-6 "`python3 <the shim> ...` is `pixi run release ...` ... This name stays because the rules and the tools' docs say `tools/release.py candidate`"; body (`:15-19`) only imports release_capi and calls main | TRUE ("the rules say it" is wording, not a necessity) | change AGENTS.md "Compiles" and the tool docs to `pixi run release candidate`, delete the shim; AGENTS.md change is Andrew's; ~5 files; no public change | 5 |
| C4 | `tools/ops/compile_slot.sh` vs `tools/compile_slot.sh` | `tools/ops/compile_slot.sh:2-3` "Moved to tools/compile_slot.sh (2026-10-28); this path forwards so old references keep working"; `rg` finds no caller of `tools/ops/compile_slot.sh` outside `tools/ops/README.md:3` | TRUE (dead forwarding door) | delete the shim and the README sentence; 2 files | 1 |
| C5 | fault-arm registries and runners: `tools/identity_lanes/*.checks` + `tools/ops/native_fault_runner.py`; `tools/identity_lanes/coverage_sabotage.tsv` + `tools/ops/core_fault_runner.py`; pixi.toml `check-*-sabotage` tasks + `tools/ops/gpu_fault_gate.py` CHEAP_ARMS (`gpu_fault_gate.py:52,216-225`) | three lists of the same thing (a patch that must make a check fail) and three runners deciding "was it caught" (`native_fault_runner.py:6,17`, `core_fault_runner.py:6,42`) | PARAM: one arm table (arm, patch, the check or lane it must move, columns) and one runner taking the column; `stand_in_sabotage.py/.json` is a different target (the adapters' stand-in library) and stays | ~6 files + pixi tasks; no public change | 3 |
| C5b | `tools/ops/gpu_fault_gate.py` "once per pod job ... between releases" (`:1-12`; `box_job_lib.sh:223-232` `fault_gate`) | AGENTS.md part 1 "RELEASE-ONLY WORK": "the sabotage arms, host and GPU (building and running them)" are release only | defect found while reading (not a duplicate): a round's pod job runs release-only arms | remove `fault_gate` from the round's pod job | 1 |
| C6 | `tools/ops/check_verify_coverage.py` + `verify_coverage_exempt.tsv` (67 rows) vs `tools/ops/api_coverage_audit.py` "verify" column + `api_coverage_declared.tsv` property `verify` | both decide "does every public entry have a verify lane, else why" (`check_verify_coverage.py:2-5`; `api_coverage_audit.py:9,84-96,409-448` reads the same generated table); the `verify` property of api_coverage_declared.tsv has 0 rows | PARAM: api_coverage_audit takes the verify column from verify_coverage.tsv and its reasons from the one exemption list; drop the `verify` property | 2 files; no public change | 4 |
| C7 | three source fences for "the core is Mojo only": `tools/ops/check_src_mojo_only.py`, `check_python_only_in_adapter.py`, `check_pypi_in_adapter.py`, beside `tools/ops/core_only_build.sh` | AGENTS.md part 2: "What checks this rule is the build: the core compiles and runs with no adapter tree present (`tools/ops/core_only_build.sh`)"; the three scripts each read source text for overlapping rules (`check_src_mojo_only.py:2-5` src holds only Mojo and its data; `check_python_only_in_adapter.py:1` Python only in the Python adapter; `check_pypi_in_adapter.py:2`) | PARAM: one fence script with the three rules as its table (src/ file kinds, Python lines, PyPI words), or drop the parts core_only_build.sh already proves; Andrew decides whether the source fences stay at all (the retired-guards sentence of part 2) | 3-4 files + merge_checks.sh | 6 |
| C8 | `tools/record_identity_column.sh` vs `tools/release_core_columns.py` (both wrap `tools/ops/core_verify_column.sh` + `gen_verify_table.py --record`) | `record_identity_column.sh:78-95` (priors, `core_verify_column.sh`, store, record); `release_core_columns.py:32,68` (the release's columns through the same `COLUMN_TOOL`); record_identity_column.sh's only callers are `release_changed.py` and a test | PARAM: one column door (release_core_columns.py) with a by-hand mode; AGENTS.md "A release rebuilds..." names record_identity_column.sh (wording change is Andrew's) | 3 files | 5 |
| C9 | `tools/run_python_tests.py` (python_capi/tests) vs `tools/run_tool_tests.sh` (tools tests) | two parallel per-file pytest runners with their own inventory, worker count and logs (`run_python_tests.py:2-11`, `run_tool_tests.sh:7-25`); also `run_python_tests.py:2` names `check_python_gates.py`, which does not exist | PARAM: one runner taking the suite (a root and its interpreter); fix the dead `check_python_gates.py` reference in the same change | 2 files + pixi.toml:1649 | 4 |
| C10 | framework-adapter smokes: `tools/adapter_gate.py`, `tools/adapter_wheel_smoke.py`, `tools/check_native_adapters.py`, `check_max_adapter.py`, `check_anndata_adapter.py`, `check_mudata_adapter.py`, `check_medimage_adapter.py` (run by `wheel_verify_smoke.py` `adapters`), beside `tools/ops/adapter_forms.sh` and `tools/ops/adapter_tests_job.sh` | `adapter_gate.py:3-5` cites "Framework adapters are the same API in another format" (2026-10-24), which AGENTS.md part 2 withdraws (2026-12-16: "No rule gives them a separate qualification, smoke or gate"; each adapter "is tested by its forms test only ... One install check per language at the release") | TRUE against the current rule: a second test path for MAX/Torch/AnnData/MuData/medimage; `adapter_forms.sh` is the one test, the release's install check the other | delete or fold into the release install check; ~10 files; no public change; listed for the orchestrator because verify-smoke wiring changes | 3 |
| C11 | `tools/ops/multi_gpu_checks_job.sh` + `tools/dev/multi_gpu_checks.py` vs the verify's multi-driver check (`src/core/verify_run.mojo:4818-4851`) and `tools/ops/cross_vendor_once.sh` | `multi_gpu_checks_job.sh:2-6`: optional two-GPU job, "nothing reads its result"; Andrew 2026-12-19 (AGENTS.md part 2): the multi-driver check in verify plus one cross-vendor run on request "AND NONE OF THIS OTHER BULLSHIT" | TRUE (a third multi-device check) | delete the job, `tools/dev/multi_gpu_checks.py`, its test and `docs/dev/MULTI_GPU_CHECKS.md`; references in `src/core/schema/functions/parallel_classical.json` and `src/parallel/parallel_classical_fn_entry.mojo` are comments to update | 2 |
| C12 | `src/core/schema/nn_session.json:160-164` `Session.load_control`, `load_training`, `load_program`, `load_partitioned`, `load_distributed` (and `Program.save`, `save_control`, `save_training`) | five load names for one operation (restore a saved program), told apart by what was saved; the file's kind decides which body runs | PARAM (one `load(path, devices=None)` reading the kind from the file's header; one `save(path, training=...)`): this is a public interface change, so it is listed for Andrew; also counted in A | core schema + session admission (`autograd/session_member.mojo`) + every generated adapter; public change YES | A-list |
| C13 | `lq` in two places: `tools/ops/lq` and the live copies `~/mojolearn-evidence/lq/lq`, `~/mojolearn-ops/lq` | `tools/ops/README.md:3` "Live copies: ~/mojolearn-evidence/lq/lq and ~/mojolearn-ops/" | TRUE (copies kept in step by hand) | run lq from the checkout only; outside the repo, a user decision | 6 |

Checked and NOT duplicates: `src/core/verify_lanes.mojo` vs `src/capi/split/front/core/verify_lanes.mojo` (NEC: the single
and the split build; both generated by `gen_verify_table.py:126-127,3794-3839`); `check_imports_defined.py` vs
`check_names_used_defined.py` (two directions of one break, stated in their headers: NEC); `tools/ops/adapter_forms.sh`
vs `tools/ops/adapter_tests_job.sh` (stand-in library vs the real library; AGENTS.md allows both); `tools/smoke_worker.py`
/ `smoke_inproc.py` (the measurement board's smoke, not a test of the product); `stand_in_sabotage` (adapters' stand-in).

Section C counts: TRUE 7 (C1, C2, C3, C4, C10, C11, C13); PARAM 5 (C5, C6, C7, C8, C9) + C12 (public, see A); defect 2
found while reading (C5b release-only arms in a round; C9 dead `check_python_gates.py` reference).

## A. Public names in the core table (`src/capi/mojolearn_api.json`: 443 estimators, 559 functions)

Scope: the core table only (w512 covers everything shipped). Read: `w510-scratch/estimators.tsv`, `functions.tsv`,
`parallel_fns.tsv` (from the manifest), `fn_entries.tsv` (every function's entry table and operation, from
`src/core/schema/functions/*.json`), the function cases of `src/capi/tests/function_estimator_cases_*.json`, and
`src/parallel/parallel_fn_entry.mojo`. Method: (1) functions that share one entry table and operation
(`fn_same_entry.txt`, 15 groups); (2) declared aliases (`alias_of`, `public_alias`, `deprecated_text`, "under its
other name"); (3) function names whose CamelCase is an estimator; (4) names with Parallel/Distributed/Sharded/
from_*/for_* patterns; (5) the `parallel_*` modules followed to the member call. All of A's merges change the public
interface, so per AGENTS.md part 2 each is listed for Andrew before it is done.

### A1. The `parallel_*` functions are the estimators' own operations plus a device list (39 functions; 23 GPU only)

Proof that the body is the estimator's: `src/parallel/parallel_fn_entry.mojo:276-326` `_coop_fit` checks the class and
devices, sets `call.devices` / `call.device_count` (:297-298), binds the plan (`par_coop_enter`, :320) and calls
`member_state_fit` (:322), "the estimator's own fit (`member_state_fit`, the C fit's core half)" (:279-280); the
shard routes (forest, scaler, forecasting, GPC, cross_val_score) run the member per shard and join
(`parallel_fn_entry.mojo:13-35` op table). The member ABI already carries the device list and a capability bit for
it: `src/core/member_abi.mojo:231-240` `MEMBER_CAN_DEVICE_PLAN` ("splits over call.devices exactly as the family's
plain owner does under the bound device plan ... same split, same order, same bits"). And 35 of the functions'
conformance cases state the answer equals the estimator method (`same_as`; `w510-scratch/par_same_as.tsv`, e.g.
`function_estimator_cases_p1b.json:14-17` fit_boosting = GradientBoosting.fit).

| function | equals | parameter that replaces it |
|---|---|---|
| parallel_classical.fit_logistic, fit_gram_estimator, fit_kmeans, fit_coordinate_descent, fit_svm, fit_gaussian_process, fit_dbscan, fit_gaussian_mixture, fit_hdbscan, fit_cholesky, fit_kernel_method, fit_arima, fit_exponential_smoothing | `<estimator>.fit` (same_as fit) | the estimator's `device` accepting a device list (or a `devices` keyword of fit); `series_per_shard` (ARIMA, ETS) a fit keyword |
| parallel_classical.predict_svm, predict_gaussian_process, predict_gaussian_mixture, solve_cholesky, apply_kernel_method, transform_rbf_sampler | decision_function / predict / predict_proba / solve / transform (same_as) | the same; `rows_per_shard` a method keyword |
| parallel_ensemble.fit_boosting, fit_forest, fit_isolation_forest, fit_ordered_rmse, fit_feature_freq, score_isolation_forest | fit / score_samples (same_as) | the same; `trees_per_shard` a fit keyword |
| parallel_forecasting.predict_arima, forecast_arima, predict_exponential_smoothing, forecast_exponential_smoothing | predict / forecast (same_as) | the same; `series_per_shard` |
| parallel_gaussian_process.fit_/predict_gaussian_process_classifier | fit / predict_proba | the same |
| parallel_graph.fit_graph, transform_umap | fit / transform | the same |
| parallel_preprocessing.fit_scaler, transform_scaler | fit / transform (and inverse_transform via `inverse`) | the same; `columns_per_shard` |
| parallel_model_selection.cross_val_score | top-level `cross_val_score` (functions.tsv: estimator, cv, scoring, n_jobs, error_score, device) | `devices` on cross_val_score (scikit-learn's own parallelism word there is `n_jobs`) |
| parallel_classical.bootstrap, permutation_test, monte_carlo_integrate | `resample.bootstrap`, `resample.permutation_test`, `resample.monte_carlo_integrate` (identical parameter lists but `devices` for `device`: functions.tsv) | `device` accepting a list on the resample functions |
| parallel_training.ordered_sum_gradients | no twin | NEC (an operation of its own) |
| parallel_classical.device_plan_log | no twin (diagnostic) | NEC, or a field of the run's profile |

Class: TRUE for the 38 functions with a twin (one operation, two names, the difference is "which devices": exactly the
case AGENTS.md part 2 "No duplicates" names). What would be lost: nothing of the work; (a) the explicit shard-width
words become keywords of the estimator's method; (b) the 23 GPU-only functions today refuse on a CPU library
(`parallel_fns.tsv` devices ["gpu"]); the merged form must keep that refusal in words for a device list on a CPU
library, and plain one-device calls are unchanged; (c) the module names `parallel_*` go from every adapter. Merge size:
large: `src/core/schema/functions/parallel_*.json` (8 files), the estimators' schema params (`device` kind widened or
a `devices` param) for about 40 estimators, `src/parallel/parallel_fn_entry.mojo`/`parallel_classical_fn_entry.mojo`
rows moved under the member fit's admission (the plan bind happens once per call: no cost in a loop), the function
cases folded into member cases, every generated adapter, the verify lanes of B5. Public interface change: YES.
Order: 1 for Andrew's decision (largest single merge; it also dissolves B5's driver/function pairs).

### A2. Parallel estimator classes that are a base estimator plus devices (public change YES)

| class | equals | parameter | proof |
|---|---|---|---|
| `ParallelForestPredictor(estimator, devices)` | the forest's predict | forest `device` list at predict | `src/core/schema/parallel.json:8` "Predict with a fitted forest whose trees are held across several GPUs" |
| `ParallelQueries(estimator, devices, rows_per_shard)` | neighbors / KernelDensity queries | method keyword `devices` | `parallel.json:39` "the answers are the estimator's own" |
| `ReferenceShardedNeighbors(estimator, devices, ...)` | brute k-NN kneighbors / predict / predict_proba | `devices` at fit (where the reference rows live) | `parallel.json:81` "the answers are the estimator's own" |
| `DistributedIVFIndex`, `DistributedIVFIndex.from_index(index, devices)` | the IVF indexes' search | `devices` on the IVF index | `parallel.json:116,146` |
| `ParallelCausalLM(plan, weights, layer_devices, ...)`, `ParallelCausalLM.load` | `CausalLM` (same parameters but `device` -> `layer_devices`) | Hugging Face's `device_map` on CausalLM | `lm_causal.json:160` "Output and state mathematics are the ordinary CausalLM path" |
| `ParallelByteLanguageModelTrainer`, `.from_checkpoint` | `SmallByteLanguageModelTrainer` + devices / logical_shards | `devices`, `logical_shards` on the trainer | `cross_vendor.json:164` "every schedule runs the same identical model kernels" |

Class: PARAM (one class each, the device placement a parameter). Lost: nothing of the work; the "copy at creation"
semantics of ParallelForestPredictor (`parallel.json:8`) must be kept by the base estimator's placement. Size: 2-3
schema files, the state kinds in core, adapters. Order 2 (after A1, same parameter).

### A3. Same body under two names (entry-table proof)

| # | names | proof | class | size / public |
|---|---|---|---|---|
| A3.1 | `lowbit.materialize` / `lowbit.unpack` | `functions/lowbit.json:49` doc "lowbit.unpack under its other name (the same function)"; both `mojolearn.linalg.functions.v1#28` | TRUE | delete materialize; public YES (small) |
| A3.2 | `pharmacometrics.expm`, `pharmacometrics.expm_multiply` / `linalg.expm`, `linalg.expm_multiply` | same entry `linalg.functions.v1#17`, `#18` (`fn_same_entry.txt`; `functions/pharmacometrics.json:3` "the same Python objects as linalg.expm") | TRUE (SciPy has one name, `scipy.linalg.expm`) | delete the pharmacometrics pair; public YES |
| A3.3 | nine top-level causal functions (`compute_propensity_score`, `trim_propensity`, `overlap_diagnostics`, `uplift_curve`, `qini_curve`, `perfect_uplift_curve`, `perfect_qini_curve`, `uplift_auc_score`, `qini_auc_score`) / `causal.*` | entries `causal.functions.v1#0..#8` shared (`functions/causal_top.json:3`) | TRUE (CausalML keeps them in `causalml.metrics`/`propensity`, one path) | delete the top-level file; public YES |
| A3.4 | top-level `matmul` / `linalg.matmul` | `linalg.functions.v1#0` (`functions/linalg_matmul.json:3`) | NEC: NumPy itself has both `numpy.matmul` and `numpy.linalg.matmul` | keep; write the reason beside it |
| A3.5 | `linalg_fast.to_bf16`, `from_bf16`, `matmul_bf16` / `linalg.to_bf16`, `from_bf16`, `matmul_bf16` (and `linalg_fast.has_bf16`) | `functions/linalg_fast.json:19-60` (Apple fast GPU kernel, modes ["fast"]) vs `functions/linalg.json:84,102,158` (modes identical and fast) | PARAM: the library's mode (`numeric_mode`) chooses the fast route; AGENTS.md part 2: "`fast` is `identical` with named relaxations switched on, never a separate implementation"; `has_bf16` moves to `linalg` | delete module `linalg_fast` (4 functions); public YES |
| A3.6 | `LanguageModelTrainer` (+ `.parameter_registry`) / `SmallByteLanguageModelTrainer`; `LanguageModelConfig` / `ByteLanguageModelConfig` | `lm_byte.json:106` and `:279` `"alias_of"`, `"public_alias": true`; `byte_lm.functions.v1#0` shared | TRUE (no reference name to keep) | delete the aliases; public YES |
| A3.7 | `GPT2Tokenizer` / `BpeTokenizer` | `lm_tokenizer.json:75-78` `alias_of`, "deprecated alias of the same class" | TRUE (no users yet: no upgrade path is owed) | delete; public YES |
| A3.8 | `Session.bce_with_logits(logits, target, weight, reduction)` / `Session.binary_cross_entropy_with_logits(input, target, weight, pos_weight, reduction)` | `nn_session.json:145` and `:272` | TRUE: the second is PyTorch's name and a superset (pos_weight) | keep torch's; public YES |
| A3.9 | `Session.clip` (number bounds) / `Session.clamp` (tensor bounds) | `nn_session.json:89`, `:219` ("for a number bound use clip") | names NEC (PyTorch has `torch.clip` as an alias of `torch.clamp`); bodies PARAM: torch.clamp takes numbers or tensors, so one admission and body taking either, both names on it | public YES (clamp accepts numbers) |
| A3.10 | `Session.load_control`, `load_training`, `load_program`, `load_partitioned`, `load_distributed`; `Program.save`, `save_control`, `save_training` | `nn_session.json:160-164` (section C12) | PARAM: one `load(path, devices=None)` reading the kind from the file, one `save(path, ...)` | public YES |
| A3.11 | `SmallByteLanguageModelTrainer.from_checkpoint`, `.from_checkpoint_binary`, `.for_inference_from_checkpoint` (and `.from_checkpoint_bytes`) | `lm_byte.json:287,313,339,401` | PARAM: one `from_checkpoint(path, inference=False)` that reads the file's format; `from_checkpoint_bytes` is a different input form (NEC by AGENTS.md's "different input form") | public YES |
| A3.12 | `OrderedRMSE(n_estimators, max_depth, learning_rate, l2_leaf_reg, border_count)` + fit keyword `permutation` / `GradientBoosting(boosting_type='Ordered', loss='RMSE')` | `gbdt.json:264-270` (its kind-4 words are "the GradientBoosting config (loss RMSE, boost_from_average False ...)"); `gbdt.json:48` boosting_type spellings Plain / Ordered | PARAM: CatBoost's `boosting_type='Ordered'`, with `permutation` a fit keyword of GradientBoosting | public YES; also folds `parallel_ensemble.fit_ordered_rmse` |

### A4. Duplicates the references themselves have (NEC; keep, reason written beside each)

- `make_pipeline` / `Pipeline`, `make_union` / `FeatureUnion`, `make_column_transformer` / `ColumnTransformer` (scikit-learn
  has both; their verify lanes are the classes' lanes: lane/w509).
- `covariance.empirical_covariance`, `shrunk_covariance`, `ledoit_wolf`, `oas` / `EmpiricalCovariance`, `ShrunkCovariance`,
  `LedoitWolf`, `OAS`; `manifold.spectral_embedding` / `SpectralEmbedding` (scikit-learn has the functions and the classes;
  one body each must be checked: `covariance.v1#0` is one entry for the four functions).
- `GradientBoostingClassifier` / `GradientBoostingRegressor` (scikit-learn names, `gbdt.json:108,188`) beside
  `GradientBoosting` (CatBoost's): two references; one body.
- `BatchNorm1d` / `BatchNorm2d` (PyTorch), `MixedLM` / `MixedGLM` (statsmodels), `Session.attention` /
  `Session.multi_head_attention` (torch's scaled_dot_product_attention and MultiheadAttention: two operations).
- `neuralops.gcn_conv`, `sage_conv` / `GCNConv`, `SAGEConv` (torch's functional / module pair; `functions/neuralops.json:7-8`
  "GCNConv as a function of its parameters"): keep both names, check they call one body ("One body per operation").

Section A counts (core table only): TRUE 38 parallel functions + A3.1, A3.2 (2), A3.3 (9), A3.6 (3), A3.7, A3.8 = 55
names; PARAM: A2 (8 classes), A3.5 (4), A3.9 bodies, A3.10 (8 methods), A3.11 (3), A3.12 (1); NEC: A3.4 and A4.

## Summary and recommended order

Counts: A (core table): TRUE 55 names, PARAM 25 names in 6 groups, NEC 1 + the A4 list. B: TRUE 53 lanes (B1 with B4 overlapping by three,
B4's 44, psd-boosting-reg), PARAM 4 kinds (17 `.cpu` lanes; 266 method lanes in 100 groups; 20 driver/function pairs;
psd-gram-pca), NEC with reasons (seed again, 129 same_as, driver routes). C: TRUE 7, PARAM 5 (+C12 public), 2 defects.

The ten largest:
1. A1: 38 `parallel_*` functions -> a device list on the estimators' own methods (public; dissolves B5's pairs).
2. B3: 266 lanes that refit one model per digested method -> lanes with several digested calls (verify design change).
3. A2: 8 Parallel/Distributed classes -> a device placement parameter on the base estimator / CausalLM `device_map`.
4. B4: 44 G8 default-construct lanes that repeat another lane's estimator and method.
5. B2: 17 `.cpu` twin lanes -> a CPU re-run kind beside the multi-driver check.
6. C10: the framework-adapter smoke path (7 tools) that the 2026-12-16 rule withdrew.
7. C2: three evidence writers / homes -> verdict_table.py's one home.
8. C5: three fault-arm registries and runners -> one table, one runner (and C5b: arms out of the round).
9. A3.3 + A3.5 + A3.6/7: 16 second names (top-level causal, linalg_fast, LM aliases, GPT2Tokenizer).
10. C1: every lane and the tamper run twice in each verify smoke.

Order: first the lanes and tools that change no public name (B1, B4, psd-boosting-reg, C1, C4, C5b, C11; then C2, C5,
C10, C6, C9, B2), one item at a time with its proof; at the same time list for Andrew the public merges in this order:
A1 with A2 (one parameter for "which devices"), A3.1-A3.8, A3.10-A3.12; then B3 (whether a lane may carry several
digests); C3/C8 need an AGENTS.md wording change (Andrew's). RUN OWED for the orchestrator at each merge:
`python3 tools/ops/gen_verify_table.py` (and on lane/w509 now: its `src/core/verify_coverage.tsv` is stale).
