# Fault coverage map: what is tested where (agent task w597, 2026-12-21)

Andrew, 2026-12-21: "Reconcile native fault tests against verify coverage before adding duplicate tests." This is the
one map of every public estimator and function: the verify tests that execute it, whether one of them judges an
answer, the fault arms that break it (a patch or a define), the test that must fail when the arm is applied, and a
verdict. The table, one row per public name with file:line in every row, is
[`fault_coverage_map_2026-12-21.tsv`](fault_coverage_map_2026-12-21.tsv). Read at ae17506376 (lane/w506's one newer
commit, a761838355, changes none of the sources below). Nothing was compiled, built or run; the joins were made with
git, rg, grep, sed, sort, join and cut, scratch files under `~/mojolearn-evidence/w597/`.

## How the table was made (the sources and their rules)

- **Public names:** the 1,177 rows of `src/core/verify_coverage.tsv` (466 estimators, 711 functions; generated from
  `capi/mojolearn_api.json` by `tools/ops/gen_verify_table.py`). The brief says 467 estimators; the generated table
  holds 466 (part e, 9).
- **Which verify tests execute a name:** column `lanes` of `src/core/verify_coverage.tsv` (refusal tests do not count).
- **Whether a test judges an answer:** column `answer` of `src/core/verify_expectations.tsv` (header lines 1-4): a
  test whose answer is `values` or `property` judges a value; `structure` checks only dtype, extents and finiteness;
  `none` checks only the digest. Of 4,087 verify tests, 833 judge values or a property, 3,018 structure only, 189 the
  digest only, 47 a refusal.
- **Verify fault arms:** the 1,998 rows of `tools/identity_lanes/coverage_sabotage.tsv`, their test names resolved
  exactly as the one fault runner resolves them (`tools/ops/native_fault_runner.py:158-211`: `core:<test>` as
  written, an old harness name through `tools/identity_lanes/old_to_core_lanes.tsv`, rows with status EXISTING or
  NEW), plus the 103 rows of `tools/identity_lanes/native_faults.checks` whose driver is
  `capi/tests/verify_lane_faults.mojo`: that driver runs named verify tests and requires each to match its recorded
  reference (`src/capi/tests/verify_lane_faults.mojo:36-43`), so its arms are verify arms listed in the native
  listing. A row of that driver is attributed to the tests its comment block names (79 of 103 rows; part e, 3).
- **Native-check arms:** the other 758 rows of the 14 `tools/identity_lanes/*.checks` listings (`<driver>\t<patch>`
  or `<driver>\t-D MOJOLEARN_<X>=1`; 27 define rows). A native arm is attributed to a public name when the patch's own
  `SABOTAGE` comment names it (the full path, `<module>_<leaf>`, or a leaf of 7 letters or more, as a word); three
  matches read wrong by hand were removed (preprocessing.normalize, special.softplus, one of signal.covariances).
- **Unit:** the unit of the name's own verify test, decoded from the `places` row of
  `python_capi/mojolearn_capi/models/verify_index.rows:4150` (7 characters a test, the first two the unit's index in
  the `tables` list at :4099-4119), else the units of the tests that execute it.
- **Exempt:** `tools/ops/verify_coverage_exempt.tsv` (64 rows; it lists exactly the 64 names no test executes).

## (a) Counts per verdict and per unit, and the audits' numbers corrected

| verdict | estimators | functions | all |
| --- | ---: | ---: | ---: |
| COVERED IN VERIFY (a judging test executes it and a verify arm moves a test that executes it) | 78 | 457 | 535 |
| ARMED, NOT JUDGED (a verify arm moves a test's digest; no test that executes it judges a value) | 313 | 47 | 360 |
| COVERED ONLY BY A NATIVE CHECK (a verify test runs the body; only a native check catches the arm) | 10 | 36 | 46 |
| LANE BUT NO ARM | 60 | 112 | 172 |
| NO LANE | 0 | 0 | 0 |
| EXEMPT (reason on file) | 5 | 59 | 64 |
| total | 466 | 711 | 1,177 |

ARMED, NOT JUDGED is a sixth line the brief's five verdicts do not name: those names have fault coverage in verify
(their arms move a digest, which verify compares with the recorded reference), but no verify test of theirs checks a
value against an independent answer. 42 of the 535 COVERED IN VERIFY rows have their arms only on tests that do not
judge (the row's note says which judged test has no arm).

Per unit (the name's own test's unit; 7 names reached only by tests of two units are counted under the first):

| unit | covered in verify | armed, not judged | native only | lane, no arm | exempt |
| --- | ---: | ---: | ---: | ---: | ---: |
| stats | 121 | 52 | 28 | 13 | |
| metricsfn | 123 | 11 | 3 | 52 | |
| series | 98 | 41 | 12 | 17 | |
| decomposition | 69 | 25 | | 21 | |
| meta | 25 | 15 | | 37 | |
| linear | 21 | 30 | 1 | 6 | |
| cluster | 25 | 30 | | | |
| nnsession | 19 | 38 | | 2 | |
| nnlayer | | 26 | | 4 | |
| nnmodels | | 16 | | | |
| nnscvi | | 1 | | 1 | |
| prepsel | 7 | 25 | | | |
| trees | 11 | 14 | | 2 | |
| prob | 4 | 12 | | 1 | |
| lmtok | 8 | 7 | | 4 | |
| lmcausal | 3 | 8 | 2 | 3 | |
| lmbyte | | 5 | | 3 | |
| kernel | 1 | 4 | | | |
| formats | | | | 6 | |
| no unit (no test) | | | | | 64 |

The audits' earlier numbers, corrected (they matched arms by name; this map matches them through the tests that
execute each name, and counts the verify arms of `capi/tests/verify_lane_faults.mojo`):

- **Capability audit** (`CAPABILITY_AUDIT_2026-12-21.md:236`, "481 of 711" functions without a verify fault arm,
  list `~/mojolearn-evidence/w592/fn_no_arm.txt`): of those 481, 231 are COVERED IN VERIFY and 44 ARMED, NOT
  JUDGED (275 have a verify arm), 36 are covered only by a native check, 59 are exempt, and 111 have a test but no
  arm. Over all 711 functions: 504 have a verify arm, 36 only a native arm, 112 a test and no arm, 59 exempt.
- **SciPy / NumPy audit** (`SCIPY_NUMPY_ALIGNMENT_2026-12-21.md:218`, 115 served names with no fault arm): 52 have a
  verify arm (COVERED IN VERIFY), 11 only a native arm, 6 are exempt, 46 have a test and no arm.
- **PyTorch audit** (`PYTORCH_ALIGNMENT_2026-12-21.md:40`, "no neural-network name has a fault arm in verify"): of the
  107 names whose test is in the units nnlayer, nnsession, nnmodels and nnscvi, 100 have verify arms (19 COVERED IN
  VERIFY, 81 ARMED, NOT JUDGED), from `coverage_sabotage.tsv` rows outside `src/core/sabotage/` (the `covn_*`,
  `nn3d_*`, `p090n_*` arms under `src/autograd/checks/sabotage/`, for example :1922-1923 on AFNO2D); 7 have a test
  and no arm. Five of the 100 have only arms that also name a missing test (part e, 1). What the audit said is true of
  judging: of those 100, 81 have no test that judges a value (`Sequential`, `Conv2d`, `SGD`, `Adam` among them).
- **The arm counts.** `coverage_sabotage.tsv` holds 1,998 arms over 1,911 patches; the 14 listings hold 861 rows over
  809 patches (27 define rows, 103 rows of the verify-test driver); 37 patches are named by both, so 2,683 patch files
  are named. `tools/sabotage_patches_apply_check.py` reported 2,647 applied on 2026-12-21 (part e, 8).

## (b) Arms that test the same fault twice, and which to keep

The rule (AGENTS.md:457-500, "All testing is in verify, at the C interface"; :176-178, "No duplicates"): the arm is
kept where the verify test catches it, and the native listing row that repeats it is removed. The native check program
itself stays (AGENTS.md:495-500: it is moved or deleted only when a verify test truly duplicates its coverage, one
at a time). A verify arm that cannot be read CAUGHT today (it names a missing test, part e, 1) keeps its native row
until its test names are fixed (task T0 below); then the native row goes.

**One patch named by both a verify arm and a native row: 37 patches.**

| patch | native row (remove) | verify arm (keep) | note |
| --- | --- | --- | --- |
| ensemble/sabotage/trees_multi_{sum_drop_last, output0_only, reg_sum_drop_last, oob_output0, et_key_output0, planes_words, etr_sum_drop_last, cw_output0, device_argmax_drop_last}.patch (9) | native_faults.checks:1590, 1593, 1657, 1660, 1663, 1666, 1669, 1672, 1675 | coverage_sabotage.tsv:2054, 2057, 2081, 2083, 2087, 2085, 2086, 2084, 2080 | the trees-multi verify tests |
| randstreams/sabotage/{poisson_ptrs_frac, binomial_flip, beta_log_order, weighted_key_sign}.patch (4) | native_faults.checks:243, 246, 249, 253 | coverage_sabotage.tsv:993, 994, 995, 997 | identity.random-stream-draws.* |
| tokenizer/sabotage/{regex_python_group_end, text_vocab_df, text_strip_tags}.patch, x_prep/sabotage/tfidf_idf.patch, core/sabotage/murmur3_mix.patch (5) | native_faults.checks:2007, 2009, 2011, 2005, 2003 | coverage_sabotage.tsv:2205, 2206, 2207, 2204, 2203 | the text-feature tests |
| neighbors/sabotage/{distance_l2_product_rounded, distance_metric_folds_descending, fk2_haversine_radius}.patch (3) | cluster.checks:5; cluster.checks:19 and decomp.checks:25; native_faults.checks:1319 | coverage_sabotage.tsv:2099, 2103, 2104 | pairwise distances |
| x_cluster/checks/sabotage/e2e_device_fold_reversed.patch | cluster.checks:4 | coverage_sabotage.tsv:230 | |
| decomposition/checks/sabotage/coverage_qr_r_result_cpu.patch | native_faults.checks:516 | coverage_sabotage.tsv:618 | linalg.qr |
| medimg/sabotage/{demons_speed, demons_step_gpu, field_coord, grad, level_shift, metric_corr, smooth_cpu, smooth_gpu, step_translation, voxel_corr}.patch (10) | native_faults.checks:529, 562, 532, 535, 553, 547, 560, 561, 550, 544 | coverage_sabotage.tsv:1663, 1323, 1659, 1660, 1669, 1666, 1673, 1674, 1667, 1662 | keep the native rows until T0: the verify arms' test `fn-medimg-registration` maps through old_to_core_lanes.tsv:577, whose brace form yields 13 names that are no test |
| portfolio/sabotage/{qp_budget_cpu, rp_start_cpu}.patch (2) | native_faults.checks:490, 493 | coverage_sabotage.tsv:1981, 1982 | the same: their map rows yield brace names; keep the native rows until T0 |
| autograd/sabotage/c_unet_concat_source.patch, core/sabotage/coverage_label_encode.patch (2) | native_faults.checks:1515, 1538 (driver capi/tests/verify_lane_faults.mojo) | coverage_sabotage.tsv:2070, 30 | both are verify arms in two tables: keep the coverage_sabotage.tsv row, remove the listing row |

**Two different patches on one line of one body: 5 pairs.**

| body (the hunk's first line) | native arm | verify arm | keep |
| --- | --- | --- | --- |
| x_decomp/host_gemm_cells.mojo:87 | cluster/checks/sabotage/host_gemm_leaf_order.patch (cluster.checks:21, driver cluster/checks/host_gemm_check.mojo) | x_cluster/checks/sabotage/e2e_cluster_cpu_host.patch (coverage_sabotage.tsv:227) | the verify arm |
| hierarchy/host/linkage_host.mojo:128 | hierarchy/checks/sabotage/linkage_host_fold_order.patch (cluster.checks:24) | the same e2e_cluster_cpu_host.patch (coverage_sabotage.tsv:227) | the verify arm |
| glm/impl/matrix/math.mojo:143 | glm/checks/sabotage/seam_545_div_reciprocal.patch (linear.checks:18, glm/checks/ridge_check.mojo) | glm/checks/sabotage/e2e_existing_device.patch (coverage_sabotage.tsv:243) | the verify arm |
| solver/impl/cd.mojo:266 | solver/checks/sabotage/seam_610_quotient_reciprocal.patch (linear.checks:28, solver/checks/cd_check.mojo) | solver/checks/sabotage/e2e_cd_update_coef_device.patch (coverage_sabotage.tsv:285) | the verify arm |
| metrics/host/cluster_entry_host.mojo:238 | metrics/sabotage/c_entropy_last_row.patch (native_faults.checks:1387, verify-test driver) | x_metrics/seams/sabotage/gate_store_cpu.patch (coverage_sabotage.tsv:303) | both are verify arms: keep the coverage_sabotage.tsv row after T0 (it also names a missing test) |

Other pairs that remove the same text from one file were read and are different lines (causal/causal_member.mojo
1043/1062 against 1068; neighbors distance_cells.mojo 205 against 250/315; x_decomp/ops.mojo 136 against 163;
ensemble multi_output_objective.mojo 184 against 450; x_cluster host_ops.mojo 252 and 338 against 134/378/499;
portfolio qp_form.mojo shares only an import line).

**One more duplicate, of form:** the 103 rows of the verify-test driver in `native_faults.checks` (block from :1366)
are verify arms kept in a second table beside `coverage_sabotage.tsv`. "No duplicates" (AGENTS.md:173-175) asks for one
table; the brief's rule asks for testing at the C interface, which `coverage_sabotage.tsv` arms use (the runner calls
`python -m mojolearn_capi verify --lanes`, `native_fault_runner.py:515-517`) and the driver does not (it imports
`core.core_verify.verify_outcomes`, `verify_lane_faults.mojo:18`, after publishing the C entries). Moving the rows
into `coverage_sabotage.tsv` as `core:<test>` arms costs one C library build per arm (48 GiB each, the runner's
`--build-gib`) where the driver rebuilds one program; that is a cost to weigh before moving (part e, 10).

## (c) Closing each gap: an existing arm where one exists, one new arm where none does

Every task below changes only test tables, patches and verify data of one unit; none edits a product source, so
none rebuilds a product library (AGENTS.md:1139-1151): a patch under `src/<family>/sabotage/` is not imported,
`coverage_sabotage.tsv` and the listings are tool tables, and a new judged expectation is verify data
(`src/core/schema/verify_lanes.d/*.json` to the generated `verify_table_<unit>.rows`). Every task appends rows to the
one table `tools/identity_lanes/coverage_sabotage.tsv`: give each task its own block of the table (a comment line
`# ---- <unit> (task Tn)`) so merges do not conflict. Building and running the arms is the release's (AGENTS.md part
1); a round runs only the static apply check.

**T0, first, tables only (unblocks every verify arm).** Rewrite the 111 rows of
`tools/identity_lanes/old_to_core_lanes.tsv` whose `core_lane` cell uses a brace list or a `.suffix` shorthand
(example :577, `identity.fn-medimg-registration.{rigid-pyramid,...}`) into full test names; fix
`coverage_sabotage.tsv:2212` (`core:identity.fn-linear-model-orthogonal-mp-gram` is no test; the test is
`identity.fn-linear-model-orthogonal-mp-gram-two-targets`); give the 62 arms that resolve to no test (the runner's
NO-LANE, `~/mojolearn-evidence/w597/arms_no_lane.txt`) a `core:` test or retire them with a dated reason. Today 570 of
1,998 arms name at least one string that is no test (75 name only such strings), and one such string in the clean run's
selection makes verify refuse the whole selection (part e, 1). Changes no unit.

Then one task per unit, in the order of the gap's size:

| task | unit | list an existing native arm for a verify test (no new test) | new arms (one per body) | duplicate native rows to drop after T0 |
| --- | --- | --- | --- | --- |
| T1 | stats | 28: ecg (6: pan_tompkins_detect, correct_peaks, compare_annotations, calc_rr, calc_mean_hr, hrv_time_domain; native_faults.checks:16-40), survival time-varying (7 functions + CoxTimeVaryingFitter; :50-80, :486), covariance (9: EmpiricalCovariance, ShrunkCovariance, LedoitWolf, OAS and five covariance.* functions; :85-97), ComBat (:44, :47), portfolio CVaR (4; :109-115) | 13 names: bayes.ess / mcse / rhat (one), Autoregressive, Gaussian, Independence (the mixed-model families), HierarchicalNormalModel (list arm coverage-bayes-hier if its patch is on the body), astro.propagate_orbits, causal.trim_propensity, covariance.oas, logistic_conf_int, optimize.solve_qp, pde.heat | portfolio 2 (see b) |
| T2 | metricsfn | 3: manifold.trustworthiness (native_faults.checks:350), special.stdtrit and stats.ttest_confidence_interval (one patch, :421) | stats.<dist> pdf / logpdf / sf / isf / ppf of beta, chi2, f, gamma, norm, t (30 names: one arm per shared body, e.g. one per distribution's density and one per tail body); special.betainccinv, gammainccinv, chdtrc, chdtri, fdtri (the inverse-tail bodies); the 10 preprocessing.* function forms (no new arm: add their tests to the arms of their estimators' bodies, "one body, one arm"); inspection.partial_dependence, permutation_importance; metrics.ranking_report, regression_report; model_selection.scorer_call; PermutationMethod, MonteCarloMethod (add their tests to arm coverage-stats-resample-seed, coverage_sabotage.tsv, if its patch is on the resampling body) | |
| T3 | meta | none | the 15 splitters (StratifiedKFold, GroupKFold, StratifiedGroupKFold: add their own tests to arm coverage-core-hotpath_impl_rows; TimeSeriesSplit to sab2b-arange-cpu; LeavePOut to coverage-core-device_fold_mask; ShuffleSplit to shuffle-train-offset; StratifiedShuffleSplit to coverage-bindings-msel_rows8d_joined_rows; each after reading that its patch is on the splitter's body; new arms for GroupShuffleSplit, LeaveOneOut, LeaveOneGroupOut, LeavePGroupsOut, PredefinedSplit, RepeatedKFold, RepeatedStratifiedKFold, ParameterGrid); the composition estimators (Pipeline, ColumnTransformer, FeatureUnion, ClassifierChain, RegressorChain, OneVsOneClassifier, OutputCodeClassifier, SelfTrainingClassifier, TransformedTargetRegressor, FrozenEstimator, FixedThresholdClassifier, TunedThresholdClassifierCV, HalvingGridSearchCV, HalvingRandomSearchCV), the four conformal.* functions, BatchFeed, Coordinator, Worker, LearningRateTable | |
| T4 | series | 12: signal multitaper and Lomb-Scargle (8 functions; native_faults.checks:160-197), CSP, SPoC, Xdawn, signal.covariances (:149, :153) | special.entr, expit, expm1, i0, log1p, log_expit, logit, ndtri, softplus (the scalar special bodies), signal.dpss, signal.multitaper_jackknife, MVLinearGauss, StochVol, array_astype, array_reduce, medimg.compute_confusion_matrix_metric, numeric_mode | |
| T5 | decomposition | none | the function forms of cluster.* (8), decomposition.* (3), manifold.* (3), neighbors.*_graph (2), MDS, ClassicalMDS, random_projection.johnson_lindenstrauss_min_dim (add its test to arm coverage-decomp-jl_bound_step-cpu), lowbit.BF16Weight, lowbit.Int8Weight: the function forms share their estimators' bodies, so each adds its test to the estimator's arm ("one body, one arm"); new arms only for the lowbit pair | |
| T6 | linear | 1: adapters.medimage.read_image (the HDF5 and image-format patches, native_faults.checks:1350-1353) | MultiTaskElasticNetCV, OrthogonalMatchingPursuitCV, linear_model.orthogonal_mp (shared body with _gram: after T0's fix of :2212 arm w550-a4-omp-tol names their test), GraphIR, importers.onnx.read (add its test to arm coverage-autograd-import_reader) | glm math.mojo:143, solver cd.mojo:266 rows (b) |
| T7 | language units (lmtok, lmcausal, lmbyte) | 2: CausalLMState (native_faults.checks:708), models.plan_for (:669) | DictVectorizer, TfidfTransformer, the two strip_accents functions, ModelPlan, Tokenizer.from_pretrained, models.catalog (add its test to arm coverage-core-verify_package_byte), LanguageModelTrainer.from_checkpoint, from_checkpoint_binary, parameter_registry | |
| T8 | nn units (nnlayer, nnsession, nnscvi) | none | Embedding.from_pretrained, Sequential.from_checkpoint, Sequential.load, exporters.onnx.write, SCVI.load, GradScaler, importers.supported_ops | |
| T9 | formats | none | the six adapters.single_cell / medimage.one_hot helpers | |
| T10 | trees, prob | none | HistGradientBoostingClassifier / Regressor (one body), MinMaxKernel (add its test to arm coverage-gp-fp-minmax-cpu) | |
| T11 | cluster | none | none | e2e_cluster_cpu_host's two lines (b), and the shared-patch rows of (b) in cluster.checks |

The judged-answer gap (ARMED, NOT JUDGED, 360 names; 313 estimators: `LinearRegression`, `Sequential`, `Conv2d`, `SGD`,
`Adam` among them) is not a missing arm: each is a values expectation owed to one verify test per name (a member case
with a pinned reference answer, verify data of the name's unit). It is listed per row in the table and belongs to the
same per-unit tasks if the orchestrator wants judging and arms closed together.

## (d) Define-based arms still compiled into product files, family by family

The inventory is `~/mojolearn-evidence/w591/define_arms_in_product.tsv` (162 product files, 228 distinct defines,
278 family and define pairs); the conversion plan is `~/mojolearn-evidence/w591/DEFINE_ARMS_PLAN.md` (one patch per
arm, lanes A to F). Read against the runner, the 228 defines fall in four kinds:

- **Run by a listing row (4 defines):** `MOJOLEARN_BORDER_TYPES_SABOTAGE` (trees.checks:12, gbdt), `MOJOLEARN_SOFTMAX_SABOTAGE`
  (linear.checks:33, glm), `MOJOLEARN_LOWBIT_CONVERT_SABOTAGE` (int15.checks:56, gemm), `MOJOLEARN_HOST_SABOTAGE`
  (int15.checks:22, :49, :51, :55). The plan says 30 listing rows run a define arm; the listings hold 27 define rows
  over 13 defines, 9 of which live in check files, not product files. `MOJOLEARN_HOST_SABOTAGE` is one name in 59
  product files of 49 families, but its four rows build gemm check programs only, so in the other 48 families the
  branch is never compiled by any runner.
- **Switched on by a patch (122 defines):** a patch under `src/<family>/checks/sabotage/` sets the define's
  `comptime` to True (for example `autograd/checks/sabotage/coverage_batch_source_fit_read_ahead_cpu.patch` sets
  `autograd/batch_source.mojo:126-128`), and that patch is an arm of `coverage_sabotage.tsv`. These arms run today; the
  conversion moves the branch's body into the patch and deletes the branch from the product file.
- **Named only by a check program or a tool (48 defines):** a check's docstring or build line, a pixi task; no listing
  row, so the one runner never runs them.
- **Named nowhere outside the product file (54 defines):** no listing row, no patch, no check: nothing can run them.

| family | files | listing row | set by a patch | check or tool only | nowhere | conversion lane (plan) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| autograd | 35 | 0 | 100 | 19 | 7 (MAMBA2_SABOTAGE_PAIR_DT_B, NN_CBW_SABOTAGE_DROP_PATH, NN_CBW_SABOTAGE_SEED_ONE, NN_CONV3D_SABOTAGE_POOL, NN_CONV_SABOTAGE_SHUFFLE, NN_OPTIM_SABOTAGE_LAMB, NN_OPTIM_SABOTAGE_SCHED) | A |
| gbdt | 14 | 2 | 0 | 2 | 9 (FOREST_HOST, GBDT_BINARY, GBDT_CTR_HOST, GBDT_EVAL, GBDT_ORACLE_POOL, GBDT_PARALLEL, GBDT_RESIDENT, GBDT_YETI, SNAP) | B |
| xtrees | 3 | 1 | 0 | 0 | 2 (2002, MUTEX_SECTION) | B |
| isolation_forest | 3 | 1 | 0 | 1 | 1 (ISOLATION_FOREST_PARALLEL) | B |
| gemm | 7 | 2 | 0 | 0 | 4 (APPLE_GEMM_NT_MMA, GEMM_HOST_ROWS, GRAM_PARALLEL, HOST_GEMM_SIMD) | C |
| x_decomp | 5 | 1 | 0 | 0 | 1 (QR_PARALLEL) | C |
| core | 4 | 1 | 1 | 0 | 2 (HOST_SIMD, HOTPATH) | C |
| solver | 3 | 0 | 0 | 3 | 1 (SOLVER_PARALLEL) | C |
| cholesky | 1 | 0 | 0 | 1 | 0 | C (not named in the plan's list) |
| training | 6 | 1 | 0 | 0 | 3 (BYTE_LM_HOST, BYTE_LM_LOGITS, BYTE_LM_PARALLEL) | D |
| sequence | 4 | 1 | 11 | 0 | 0 | D |
| transformer | 2 | 0 | 0 | 6 | 2 (ATTN_SABOTAGE_AMMA, ATTN_TAIL_GUARD) | D |
| tokenizer | 2 | 0 | 0 | 1 | 2 (TOKENIZER_BATCH, TOKENIZER_HOST) | D |
| holtwinters | 4 | 1 | 9 | 1 | 1 (HW_PREDICT) | D |
| tsa | 1 | 0 | 0 | 0 | 1 (KPSS_DECISION) | D |
| statespace, signal | 1 each | 1 each | 0 | 0 | 0 | D |
| svm | 6 | 1 | 0 | 7 | 1 (SVM_PARALLEL) | E |
| glm | 4 | 2 | 0 | 0 | 2 (GLM_PARALLEL, GRAM_PARALLEL) | E |
| ensemble | 6 | 1 | 0 | 0 | 4 (FOREST_GROVES, FOREST_HOST, FOREST_POOL_PARALLEL, FOREST_ROW_THREADS) | E |
| neighbors | 3 | 1 | 0 | 1 | 1 (NEIGHBORS_PARALLEL) | E |
| x_neighbors | 3 | 1 | 1 | 0 | 0 | E |
| spectral | 3 | 1 | 0 | 5 | 1 (SPECTRAL_PREDICT) | E |
| dbscan | 3 | 1 | 0 | 0 | 2 (DBSCAN_PARALLEL, TRANSDUCTIVE_PREDICT) | E |
| cluster | 2 | 1 | 0 | 0 | 1 (KMEANS_PARALLEL) | E |
| hierarchy | 2 | 1 | 0 | 0 | 1 (HIERARCHY_PARALLEL) | E |
| hdbscan | 1 | 1 | 0 | 0 | 1 (HDBSCAN_PREDICT) | E (not named in the plan's list) |
| umap | 2 | 1 | 0 | 1 | 0 | E |
| x_cluster | 1 | 1 | 0 | 0 | 0 | E |
| mixture | 1 | 0 | 0 | 0 | 1 (GMM_PARALLEL) | F (not named in the plan's list) |
| gaussian_process | 2 | 1 | 0 | 0 | 1 (GP_GRAD) | F |
| resample | 2 | 1 | 0 | 0 | 1 (RESAMPLE_PARALLEL) | F |
| arima | 1 | 1 | 0 | 0 | 2 (ARIMA_EXOG, ARIMA_PREDICT) | F |
| x_linear | 1 | 0 | 0 | 0 | 1 (WITNESS) | F |
| x_prep, x_metrics, x_fft, x_cnn, x_ann, preprocessing, portfolio, pkpd, pmx, pharmadev, astro, medimg, embedding, image, ivf, kde, kernel_methods, mcrisk, metrics, neuralops, nlme, optimize, pde | 1 each | 1 each (HOST_SABOTAGE only) | 0 | 0 | 0 | F (embedding, image, ivf, kde, kernel_methods, mcrisk, metrics, neuralops, nlme, optimize, pde are not named in the plan's list) |

What this adds to the plan: the "listing row" column in every family but gbdt, gemm and glm is `MOJOLEARN_HOST_SABOTAGE`
alone, which no row of that family runs, so for those families each conversion also needs a listing row of its own
(a driver of the family, the patch); the 54 defines named nowhere are arms no runner has ever been able to run, and
each conversion either gives one a driver that must fail or retires it with its reason; the 122 patch-set defines are
already runnable and convert without a new row. Fourteen families of the inventory (cholesky, hdbscan, mixture, embedding, image,
ivf, kde, kernel_methods, mcrisk, metrics, neuralops, nlme, optimize, pde) are in no lane of the plan's table: cholesky
belongs to lane C beside solver, the others to lane F ("the rest").

## (e) What could not be determined by reading

1. **The verify-arm runner, as the tables stand, cannot read any verify arm CAUGHT (read, not run).** The map's brace
   and shorthand cells (111 rows of `old_to_core_lanes.tsv`, example :577) are split on commas by `map_core_names`
   (`native_fault_runner.py:158-170`) into 460 strings that are no verify test (`~/mojolearn-evidence/w597/arm_lanes_missing.txt`).
   The clean run asks verify for every test of every arm at once (`native_fault_runner.py:583-592`), and verify refuses
   a selection that names an unknown test (`src/core/core_verify.mojo:719-729`, `verify_lane_find` :189-197); the
   adapter then writes no document (`python_capi/mojolearn_capi/__main__.py:144`, the call raises), so `clean is None`
   and every arm is unproven. Even with the clean run fixed, an arm naming a missing test reads NOT-SEEN, since the
   missing test's absent digest equals itself (`native_fault_runner.py:535-536`). Whether the release's last fault run
   hit this was not looked up (no run output was read); T0 fixes it in the tables.
2. **Attribution through tests over-counts.** An arm that moves a test is credited to every name that test executes
   (a Pipeline test credits the scaler and the estimator alike). Where a name's only arms come through another name's
   test, the row lists them; whether the patch is on that name's body was not read row by row.
3. **24 of the 103 verify-test driver rows** (native_faults.checks:1414, 1444, 1466, 1693, 1695, 1866-1923) name their
   tests in prose the extraction did not match (for example "identity.history.QNRegressor" under a test list built
   with a prefix); they are counted under no name. `metrics.ranking_report` and `metrics.get_scorer_names` are among
   the names that may be covered by them.
4. **Native arms are attributed by the patch's own words,** not by reading the driver's call graph. A native arm whose
   comment does not name its public function is not credited to any name; a name may therefore be counted LANE BUT NO
   ARM while a native check does catch a fault in its body.
5. **The suggestions "add this test to arm X"** in part (c) and the rows' notes come from the arm's words naming the body;
   each must be confirmed by reading that the patch is on the body the name runs (Gaussian, preprocessing.normalize and
   special.softplus suggestions in the table are probably wrong: their matched arms are autograd and survival bodies).
6. **Judging is read from `verify_expectations.tsv`.** A member case's values joined into a test count there; the C
   replay of the conformance cases (`src/capi/tests/capi_smoke.c`, `function_smoke.c`) also judges answers but is not
   verify and is not counted.
7. **Units of the 64 exempt names** are not known from the verify index (no test). Their schema rows are cited by the
   exempt table's line.
8. **2,683 against 2,647.** 2,683 patch files are named by the tables; the apply check reported 2,647 applied
   (`tools/sabotage_patches_apply_check.py` counts `src/*/sabotage/**/*.patch` and excludes the permanent record). The 36
   between them were not identified (paths outside a `sabotage/` directory, such as `x_metrics/seams/sabotage/` and
   `checks/sabotage/` depths, are the likely ones).
9. **466 estimators, not 467.** `src/core/verify_coverage.tsv` holds 466 estimator rows; which name the brief's 467
   counts beside them (a schema estimator without a C row, or a method row) was not found.
10. **Which form keeps the verify-test driver's 103 arms** (part b): moving them into `coverage_sabotage.tsv` puts every
   verify arm at the C interface in one table but costs one C library build per arm; keeping the driver costs one
   program build per arm but enters verify through a Mojo import. A decision for the orchestrator.

## Coverage on 2026-12-23 (lane w644, queue item 10)

Andrew, 2026-12-23: "do we have verify with light light light fixtures for every exposed api endpoint? and fault
injections?" Read on lane/w644-verify-times (cut from lane/w506 at c04d8a6ed8), nothing compiled or run; scratch files
under `~/mojolearn-evidence/w644/`.

**How it was read.** The public names and the tests that execute each are the generated `src/core/verify_coverage.tsv`
(1,177 rows; `own`, `covered`, `lanes`). A test is ARMED when an arm of `tools/identity_lanes/coverage_sabotage.tsv`
names it, resolved as the runner resolves an arm (`tools/ops/native_fault_runner.py` `map_core_names`, `lane_map_rows`:
`core:<test>` as written, an old lane through the rows of `old_to_core_lanes.tsv` of status EXISTING or NEW, pieces split
on `,` and `;`, the words ESTIMATOR / FUNCTION dropped, prose dropped). Lane w598's rewrite of the map (T0, after the
2026-12-21 read) is why many names counted LANE BUT NO ARM above now resolve: `bayes.rhat`, `bayes.ess`, `bayes.mcse`,
`astro.propagate_orbits`, `causal.trim_propensity`, `optimize.solve_qp` and `pde.heat` among them. A test JUDGES when its
`src/core/verify_expectations.tsv` answer holds `values` or `property` (873 tests). Two things are counted differently
from part (a): the 103 verify-test driver rows of `native_faults.checks` (`capi/tests/verify_lane_faults.mojo`) are not
read as verify arms here, and a native-check arm is not a verify arm (the 2026-12-21 map's native-only attribution is
kept as a column of the remaining list). The caveat of part (e) 2 still holds: an arm that moves a test is credited to
every name that test executes.

**The table, after this lane's changes** (before them: 1,044 / 69 / 64; 530 covered, 367 armed and not judged, 216 with
no verify arm):

| | estimators | functions | all |
| --- | ---: | ---: | ---: |
| names with a verify test of their own (`own` 1) | | | 1,045 |
| names executed only by another name's test (`own` 0, `covered` > 0) | | | 69 |
| exempt, with the reason on file (`tools/ops/verify_coverage_exempt.tsv`) | 5 | 58 | 63 |
| a test that judges an answer and a verify arm (COVERED IN VERIFY) | 83 | 457 | 540 |
| a verify arm, no test of the name judges a value (ARMED, NOT JUDGED) | 321 | 54 | 375 |
| a test and no verify arm | 57 | 142 | 199 |

The 199 are `docs/plans/fault_coverage_remaining_2026-12-23.tsv` (name, kind, unit, own test, tests, and `yes` for the
34 whose body a native-check arm already breaks: those take that patch as a verify arm on their tests, as below; the
other 165 need a new patch on their body, or their test added to an arm whose patch is on the same body).

**The 64 exemptions, re-read.** 63 stay, each for its stated reason: 27 `verification-tool` (the verify itself), 11
`describes-library` (the answer differs by column by design), 8 `process-state`, 3 `fast-only` (verify runs the
`identical` libraries), 4 `helper` (`TensorInfo`, `linalg.require_identical`, `metrics.get_scorer`,
`metrics.check_scoring`: no bits of their own), 5 `covered-by:<test>` (one body under another name's test), and 5
`host-io` (`ops.BatchSource.seal`: SHA-256 of files; `adapters.medimage.write_nifti`, `write_dicom`, `write_mask`: they
write files and answer nothing a test digests; `adapters.h5ad.read_h5ad`: the lane working on formats/h5ad owns it). One
leaves: `adapters.medimage.read_mask` was exempt as "a file parse", but a scaled mask goes through the same float32
scaled read as `read_image` (formats/formats_nifti.mojo `nifti_fill`, the `narrow` branch for int16 data), which is why
`read_image` was given a test by verify-cover2; it now has `identity.cover2.medimage.read-mask`
(`src/core/schema/verify_lanes.d/cover2.json`, the read-image lane's 12 int16 voxels with scl_slope 0.1 and scl_inter 0.3
in a file of its own name) and an arm.

**Arms added** (`coverage_sabotage.tsv`, block `# ---- lane w644`; every patch applies with `git apply --check
--directory=src`; not yet run): nine arms on existing patches, 17 names armed, the existing arms untouched.

| arm | patch | tests | names it arms |
| --- | --- | --- | --- |
| coverage-covariance-lw-delta | covariance/sabotage/lw_delta.patch | LedoitWolf, covariance.ledoit_wolf, covariance.ledoit_wolf_shrinkage | the three |
| coverage-covariance-oas-den | covariance/sabotage/oas_den.patch | OAS, covariance.oas | the two |
| coverage-covariance-shrunk-keep | covariance/sabotage/shrunk_keep.patch | ShrunkCovariance, LedoitWolf, OAS, covariance.shrunk_covariance, .ledoit_wolf, .oas | ShrunkCovariance, covariance.shrunk_covariance |
| coverage-covariance-loglik-term | covariance/sabotage/loglik_term.patch | covariance.log_likelihood | it |
| coverage-covariance-empirical-divisor | covariance/sabotage/empirical_divisor.patch | EmpiricalCovariance, covariance.empirical_covariance | the two |
| coverage-preprocessing-e2e_scaler_host-fn | preprocessing/sabotage/e2e_scaler_host.patch (cpu) | preprocessing.scale, preprocessing.minmax_scale | the two |
| coverage-x_prep-e2e_store_branch-fn | x_prep/seams/sabotage/e2e_store_branch.patch (cpu) | preprocessing.binarize, preprocessing.label_binarize | the two |
| coverage-x_cluster-e2e_cluster_cpu_host-fn | x_cluster/checks/sabotage/e2e_cluster_cpu_host.patch (cpu) | cluster.k_means, cluster.affinity_propagation | the two |
| coverage-medimg-nifti-scl-inter | medimg/sabotage/nifti_scl_inter.patch | identity.cover2.medimage.read-image, .read-mask | adapters.medimage.read_image, read_mask |

The five covariance patches are also native rows of `native_faults.checks` (checks/native_tests/finance_covariance.mojo),
and nifti_scl_inter of checks/native_tests/medimage_formats_check.mojo: by part (b)'s rule each native row is dropped
once its verify arm reads CAUGHT on the first fault run (kept until then, so no proven arm is lost).

**What is left, in this map's task order** (the remaining list's units): T1 stats 21 (ecg 6, survival time-varying 7 and
CoxTimeVaryingFitter, ComBat, portfolio CVaR 4: all native-arm `yes`; `optimize.linear_sum_assignment`,
`logistic_conf_int`), T2 metricsfn 53 (the 30 `stats.<dist>` forms and the inverse-tail special functions want one arm
per shared body; the six other `preprocessing.*` forms want their classes' bodies read: `fill_unit` does not store
through `st`, so `add_dummy_feature` is not on the store arm), T3 meta 33 (splitters and composition), T4 series 35
(signal multitaper and Lomb-Scargle 11 native-arm `yes`; the scalar special bodies), T5 decomposition and cluster 31,
then 26 in the language (10), neural (6), linear (3), trees (2), prob (1) and formats (4) units. Not done here: the 375 ARMED, NOT JUDGED names, each owed a
values expectation worked by hand or pinned from the reference.

**Audit w644a (2026-12-23), the same day.** ONE DEFINITION OF ARMED, in code: `tools/ops/native_fault_runner.py`
`armed_tests` (tests `tools/tests/test_fault_runner_arms.py`): a verify test is armed when (1) an arm of
`coverage_sabotage.tsv` names it (as above), or (2) a `.checks` row on the verify-test driver
`capi/tests/verify_lane_faults.mojo` names it in the comment lines above the row and the driver runs it (the driver
requires each of its tests MATCHED against the recorded reference, so the row's patch is a verify arm of those tests).
(Since 2026-12-28 there is only (1): that driver is deleted and its rows are rows of `coverage_sabotage.tsv`.)
The count above left (2) out: 28 of the 199 were already armed that way (calibration.calibration_curve, the 10
cluster and cluster.hierarchy functions, covariance.fast_mcd, decomposition.fastica, integrate.trapezoid / cumulative_trapezoid
/ simpson, metrics.confusion_matrix_at_thresholds / metric_at_thresholds / consensus_score,
neighbors.sort_graph_by_row_values, optimize.linear_sum_assignment, signal.detrend / convolve / correlate / zpk2tf /
zpk2sos / sos2tf, GradScaler). The audit then armed 61 more (each patch `git apply --check`ed, each fixture read):
31 of the 34 native-arm names on their native rows' patches (37 rows), stats.t.ppf / isf on the same t-quantile patch,
28 `stats.<dist>` forms on two new patches of their one body (`core/special_tails_eval.mojo` `_dist_eval`); and,
outside the list (ARIMA was armed), the three named-exog ARIMA tests (two rows). One new light judged test, `identity.fn-ecg-calc-mean-hr-intervals`
(`verify_lanes.d/fault_arm_fixtures.json`): calc_mean_hr's own test keeps no interval, so no patch could move it.
`identity.arima-exog-named-2d` is now judged equal to `identity.arima-exog` (`same_as`). Three native-arm names stay,
marked `no-move` in the list with the reason (pan_tompkins_detect, correct_peaks, proportional_hazard_test). **The list
now holds 110 names** (`fault_coverage_remaining_2026-12-23.tsv`). The six native rows whose patches the lane's arms
reuse (five covariance, one NIfTI) and the 37 the audit reuses are removed once those arms read CAUGHT on the first
fault run (`OPEN_WORK_0.9.2.md` C7). Lane w644's table numbers above are its own count, before both corrections.

**Lane w654 (2026-12-23), the same day.** Read on lane/w654-fault-arms (cut from lane/w506 at 18b1e7449d), nothing
compiled or run. 78 of the 110 names armed, unit by unit, by rows of `coverage_sabotage.tsv` (blocks `# ---- lane w654`;
each patch `git apply --check --directory=src`ed, each note naming the fixture value that moves): meta 33 (the union's
block offset, the transformed target, the more kinds' vote / code / chain / threshold / forwarded-call bodies, the
pipeline's predict loop, ONE splitter patch on `model_selection/msel_split_spec_run.mojo` `_take` that every splitter's
split passes, the grid's odometer, the halving schedule, the rate table, the batch feed), lmtok 4, trees 2, prob 1,
lmbyte 3, lmcausal 2, linear 3, the nn units 5, series 13 (the float64 special-function element, I0's series, the array
reductions and cast, the multitaper jackknife and DPSS on their native patches), the five inverse-tail special
functions, the six preprocessing function forms (one patch on their admission, `x_prep/prep_fn_entry.mojo`) and
logistic_conf_int. Two new light judged lanes (`verify_lanes.d/fault_arm_fixtures.json`: `identity.halving-grid.two-iterations`,
`identity.halving-random.two-iterations`, n_resources_ [4, 8] worked by hand): the halving searches' own tests run one
iteration (min_resources_ = max_resources_ = 12), which no schedule or survivor fault moves. `numeric_mode` is recorded
as a getter of a compiled constant. Where an existing patch moves only on an exact tie (ecoc_nearest_tie,
threshold_strict) or a parameter the fixture leaves at its default (tfidf_idf under smooth_idf=False), a new patch was
written beside it. **The list now holds 32 names** (decomposition 18, metricsfn 6, stats 3 (the no-move ones), formats 4,
numeric_mode).

**Audit and finish w654b (2026-12-23), the same day.** Read on lane/w654-fault-arms after a merge of lane/w506 (every
w654 patch still `git apply --check`s; none needed a recut), nothing compiled or run. AUDIT (31 of the 78 arms, every unit,
every arm whose one patch covers many names; each patched line read against its tests' fixtures): one arm could never be
caught and is replaced: the two halving light lanes read `attribute:n_resources_`, but n_resources_ is a RESULT attribute
(core/schema/ensemble_search.json `"result": true`), which mojolearn_estimator_attribute refuses, so both lanes were
REFUSED on the clean build and their `expect` was never judged (core/verify_run.mojo `_call_digest` returns the
attribute's digest before any judging). The lanes now digest `predict` (Ridge, alpha [0.1, 1, 10, 100], min_resources 4 on
12 rows, factor 2: n_resources_ [4, 8], re-derived from scikit-learn 1.9.1 `_run_search`) under a new arm,
`core/sabotage/halving_top_k_worst.patch` (`_top_k` keeps the worst survivors: a set disjoint from the clean one, so the
refit alpha and the predictions move); the schedule patch is removed. No verify or member-case form reads a search's
RESULT attribute with a grid, so n_resources_ itself stays unjudged. The runner (`native_fault_runner.py` `arm`) now counts
a lane judged WRONG as caught, and no longer counts a refusal or a WRONG answer the clean build already gave (the halving
lanes would have read CAUGHT on such a refusal). numeric_mode is armed after all: its test judges the text "identical", so
a fault in the answer's dispatch moves it. The other arms read right (the splitter patch: every splitter kind of
`msel_spec_sides` calls `_take`, every fixture split has both sides nonempty; the six preprocessing hunks and the eight
special-function and five inverse-tail hunks each move a value of their test's first case; BatchFeed's last id is 5;
SCVI saves its params `<f4`); ClassifierChain stays armed through identity.meta-more.classifier-chain-cv. Three formats
arms were in coverage_sabotage.tsv twice (a lane/w506 merge): the second copy is removed. THE 32 (block `# ---- lane
w654b`): the function forms' admission (decomposition/forms_entry.mojo, 11 names), MDS's seed and ClassicalMDS's
centring, the lowbit weights' shape, the pseudotime root, the neighbour graphs' include_self, the resampling methods'
count, permutation_importance's mean and partial_dependence's grid, the reports' weights, the single-cell entry and
one_hot, the ECG line bodies (an empty beat slot, the up-moved peaks) and the proportional hazard finish's numerator.
**The list now holds 0 names** (`fault_coverage_remaining_2026-12-23.tsv` keeps the 32 with their arm). None of the arms
has run; the first fault run reads each.

## Judged answers for ARMED, NOT JUDGED names (lane w666, 2026-12-23)

Read on lane/w666-judged-answers (cut from lane/w506 at e879058f04), nothing compiled or run. Order of units: linear,
cluster, decomposition, prepsel, metricsfn; one unit at a time, whole.

**Unit linear: done, 30 of 30, 0 left.** The table's rows say which test judges each name (verdict now COVERED IN VERIFY).

- 2 were already judged by tests added after this map was read (ElasticNet, Lasso: lane w643's `identity.cd-positive.*`
  and `identity.cd-precompute.*`).
- 1 judged on its existing test: MinMaxScaler, `identity.minmax-scaler-clip` (G1.json), an expect of its 36 transformed
  values on the shared fixture, worked by hand.
- 27 judged by one new light test each, `src/core/schema/verify_lanes.d/judged_linear.json` (`identity.judged.*`): the
  shared fixture for LinearRegression and Ridge (closed forms: the fixture's span is [1, g, A, B]), fixtures of 2 to 6
  rows elsewhere, each answer's arithmetic in the test's note. The existing tests of these names fit irregular data
  with iterative solvers or digest only the fitted state, so no hand answer was available on them.
- 0 recorded without a judged answer.
- Arms (`tools/identity_lanes/coverage_sabotage.tsv`): the unit's existing arms mostly move one ulp, inside every float
  tolerance, so two new patches move an answer by 1/128 after the computation (`x_linear/sabotage/w666_xlinear_answer_first.patch`,
  `glm/sabotage/w666_qn_answer_first.patch`); the existing glm center-finish and GPU preprocessing patches already move
  their answers (their own rows now name the judged tests); the SGD family and IsotonicRegression are judged at
  tolerance 0 on exact dyadic answers, so the one-ulp store gates (`coverage-gate-x_linear-store-gpu` / `-cpu`, whose
  rows now name them) catch them.

**Audit w666a (2026-12-23, same branch).** Every one of the 27 answers and the 36 MinMaxScaler values was worked again
in exact fractions from the fixtures and the product's stated objective (the SGD family traced through
x_linear/sgd.mojo `sgd_one`, the one-class step through `oc_hinge` / `ws_decay` with alpha = nu as scikit-learn's
`SGDOneClassSVM.fit`; LinearSVC / LinearSVR through glm/impl/qn: mean loss plus l2 / 2 |w|^2 with l2 = 1 / (C n),
penalty_normalized; BayesianRidge / ARD with scikit-learn 1.9's final update; the GLMs by Newton to a gradient of 1e-6):
no expected value changed. Three notes were wrong in their argument, not their answer: LassoCV's fold alpha_max (8.5 on
the training rows {0, 1, 4, 5}, not "2.5 or less"), ElasticNetCV's claim that alpha 10 zeroes every fold (it keeps 14/37
on that split; 0.001 is still chosen) and RidgeCV's leave-one-out errors (about 8.9 and 2e-6). Every setting is one the
schema admits (`batch_size` 0 at min_code 0, `tol` None on a float|None param, alpha 0 at an inclusive minimum or none).
Arms: the four rows that re-ran an existing patch under a second name were folded into that patch's own row (one build
per patch); the CPU MinMaxScaler arm is now a sign fault in the transform (`w666a-minmax-host-offset-sign`, min_
subtracted; replaces the 1/128 shift `w666_minmax_host_first_word.patch`: the family's define arm reads the next column's
statistics, which on the shared fixture are the same); and `w666a-decision-intercept-dropped` leaves the intercept out
of x_linear `decision_one` (both columns, one body), WRONG on the 12 judged answers whose intercept is not 0.

**Unit cluster (lane w668, 2026-12-23, same branch): done, 25 of 30 judged, 5 recorded with a reason, 0 left.** The
unit is the verify unit `cluster`, which holds the neighbor, graph, ANN, kernel-approximation and semi-supervised names as
well as the clustering ones. The table's rows say which test judges each name.

- 0 judged on an existing test: the existing tests of these names run on the shared fixture or on irregular rows where the
  answer is iterative, tied or random-stream dependent; none could take a hand-worked `expect` as it stands.
- 25 judged by one new light test each, `src/core/schema/verify_lanes.d/judged_cluster.json` (`identity.judged.*`), on 2 to
  6 rows, the arithmetic in each note: NearestNeighbors, KNeighborsRegressor, RadiusNeighborsRegressor, IVFIndex,
  IVFPQIndex, IVFSQIndex, IVFRaBitQIndex and CagraIndex (exact searches: integer squared distances; the quantized indexes
  with one row a list, so every residual is 0 and decodes exactly, because the identical coarse build starts centre c at row
  c), KNNImputer, LocalOutlierFactor, PageRank (exact dyadic answers at tolerance 0), LabelPropagation, LabelSpreading,
  Louvain, Leiden, PhenoGraph (labels whose numbering the product's rule fixes: lowest node, or size then lowest member),
  OPTICS (core distances, ordering, predecessors), SelfOrganizingMap and FlowSOM (a radius-0 batch SOM on two far pairs: the
  label numbering follows the seeded start, every row's distance to its code does not), KernelDensity, AdditiveChi2Sampler,
  OneClassSVM (closed forms within 1e-5), KernelPCA and DiffusionMap (eigenvalues, which have no sign), SpectralEmbedding
  (its sign is the Lanczos start's: the sign-free centre coordinate of a weighted 3-node path, 0).
- 5 recorded "no exact judged answer on a light fixture: digest + arm only", each reason in its table row: PAGA (its
  answers are CSR containers, which the attribute read gives no values of, and fit is its only method), Harmony (soft
  k-means and ridge corrections, ratios of exponentials), PolynomialCountSketch and SkewedChi2Sampler (every output is a
  function of random_state's draws, with no deterministic setting), SVGP (a stochastic variational optimization).
- Arms (`tools/identity_lanes/coverage_sabotage.tsv`, block `# ---- lane w668`): 15 existing rows whose patch moves the
  judged answer on its fixture name the tests in their own lane lists (no second row per patch); where the unit's arms
  move a label or an iterative answer by an ulp only, seven new patches fault the estimator's own arithmetic, each checked
  with `git apply --check --directory=src`: the Louvain / Leiden move gain without k_i,c / m (Louvain, Leiden, PhenoGraph),
  the row argmax taking the smallest column (LabelPropagation, LabelSpreading), KDE's gaussian normalization without its
  0.5, AdditiveChi2Sampler's step without its 2, OPTICS' core distance at rank min_samples + 1, OneClassSVM's alpha start
  halved, KernelPCA's fit means divided by n - 1. Two judged tests have an arm on one column only: IVFIndex (CPU: no GPU arm
  of the family moves a one-device IVF-Flat search) and SpectralEmbedding (GPU: the CPU arms move it by rounding only);
  CagraIndex's GPU arm (coverage-x_ann-abi, out_f32_to) is read as reaching its search output, which the first fault run
  confirms or refutes.

**Audit w668a (2026-12-23, same branch): 27 of 30 judged, 3 recorded with a reason, 0 left.** Every one of the 25 answers
was worked again in exact fractions against the product's code (OPTICS through x_cluster/optics.mojo `kth` with the row
itself counted and optics_init_kernel's -1 predecessors; PageRank through `_pr_rowsum`, `_pr_vectors`, `pr_step_csr` and
`_pr_iterate`'s stop at sum |x' - x| < n tol, its self-loops admitted by cluster/graph_member.mojo `_graph`; Louvain's
coloured moves through `lv_move_item`, whose equal gains keep a node in its own community whatever the colour order,
`_lv_renum`'s rank numbering; PhenoGraph's kNN without the query and `_sr_key`'s size-then-id order; LOF, KNNImputer's
tie mean, the kernel approximation, KDE, OneClassSVM's libsvm start, KernelPCA's centering, the radius-0 batch SOM from
every one of its 16 possible starts, DiffusionMap's T - I order and the CAGRA seeds (t * n) // n_seeds): no expected
value changed, and no fixture is one the product refuses (SpectralEmbedding: 2 eigenpairs of 3 rows, the direct
decomposition; DiffusionMap: ncv 4 of 6; IVF and CAGRA: n_lists, degrees and seeds within the members' rules).
Defects fixed: (1) Harmony and SVGP gained judged tests, their recorded reasons being wrong: with one batch level the
batch coefficient of harmony's ridge solve is exactly 0 on four rows (`identity.judged.harmony`, embedding_ = X at
tolerance 0), and SVGP's fit is the closed-form variational optimum, no optimizer (`identity.judged.svgp`); (2) four
arms whose effect on the judged answer was not worked or not reached are joined by worked ones (block `# ---- audit
w668a`): DiffusionMap's density over q_r + q_c (second eigenvalue 0.8337), SpectralEmbedding on the plain Laplacian
(+-0.2113 at the centre; its CPU twin), CAGRA's search distance from 1 (coverage-x_ann-abi only swaps two graph words on
the CPU column, which a search seeded at every row does not see, so that row no longer names the test), and IVFIndex's
GPU twin is the existing post090-ivf-distance-gpu; Harmony's intercept penalized and SVGP's noise doubled arm the new
tests; (3) the "tamper" marks of the four one-call lanes were redundant (a lane's tamper already moves its first call's
first array) and are gone. PAGA, PolynomialCountSketch and SkewedChi2Sampler keep their reasons, each challenged in its
table row with the exact obstacle (PAGA: core/verify_c.mojo:1074 refuses a CSR container, and the single-cell route's
CSR elements are digested only; the sketch's one draw-free answer is the zero row; SkewedChi2's log(x + c) = 0 still
leaves cos(b)).

**Unit decomposition (lane w674, 2026-12-23, same branch): 24 of 25 judged, 1 recorded with its exact obstacle, 0
left.** The table's rows say which test judges each name. Nothing compiled, generated or run.

- 0 judged on an existing test: the existing tests fit the shared fixture or irregular rows through seeded or iterative
  solvers, and the one exactly workable fixture (identity.safetensors-widen-f16) holds 1024.5, which is no float16 value,
  so its widened value depends on the fixture loader's rounding; it gets no `expect`.
- 24 judged by one new light test each, `src/core/schema/verify_lanes.d/judged_decomposition.json` (`identity.judged.*`),
  on 1 to 5 rows, the arithmetic in each note. Signs: PCA and TruncatedSVD on diagonal covariance / Gram matrices whose
  eigenvectors are the unit vectors, signed by the product's largest-|entry| rule (x_decomp/pca_oracle.mojo
  host_sign_flip, the device's sign_flip_kernel); Isomap's embedding by svd_flip's rule in mani_top_eig. Everything else
  is sign-free or draw-free by construction: Cholesky's solve (jitter 1, exact integers), the PLS family's one-component
  predict (a target in the span of orthogonal centred columns: predict = y), TSNE's two-point KL (P = Q = 0.5 for any
  embedding: 0), NMF from nndsvd on a rank-one matrix (an exact factorization, a fixed point), the random projections' and
  FastICA's full-rank round trips (any draw, any unmixing), FactorAnalysis' EM fixed point in two steps (noise_variance_
  [1, 4]), the dictionary learners' atoms on axis rows with OMP's one-atom round trip, SparseCoder's soft threshold, the
  SparsePCAs' unit components and ridge round trip, MinCovDet's support of a square and a far outlier (location_ and the
  consistency-corrected covariance_), EllipticEnvelope's labels, LDA's one topic (word counts plus the prior), LLE's
  one-neighbour error 3 - sqrt 3, ALS's ranking by confidence (monotone for any start), widen_f16 (exact).
- 1 recorded "no exact judged answer on a light fixture: digest + arm only", its obstacle in its table row:
  manifold.spectral_embedding (a function test states its named output whole, tools/ops/gen_verify_table.py:2754 and
  core/verify_run.mojo:2771, and the embedding has no sign pin, spectral/IDENTICAL_SPECTRAL_CONTRACT.md:89-90; the
  estimator's test judges the sign-free centre coordinate through a leading-values expect, which function tests lack).
  A reference difference found on the way, recorded and not fixed: scikit-learn 1.9 applies
  `_deterministic_vector_sign_flip` to the spectral embedding (sklearn/manifold/_spectral_embedding.py:473); the product
  does not.
- Arms (`tools/identity_lanes/coverage_sabotage.tsv`, block `# ---- lane w674`): the unit's arms move an answer by an ulp
  (the x_decomp add / gemm gates) or touch another route, so eighteen new patches fault the estimator's own arithmetic,
  each checked with `git apply --check --directory=src`, both columns (the host and the device spelling patched together
  where the product has two): PCA's covariance divided by n, TruncatedSVD's singular scale n - 1, the PLS predict's mean
  subtracted, TSNE's KL without q, NMF's nndsvd H by s, the random projection pseudo-inverse without its Gram solve,
  FastICA's inverse mean subtracted, FactorAnalysis' psi share unclipped, OMP's least correlated atom, the soft
  threshold's sign dropped, the SparsePCA ridge doubled, MinCovDet's reweighting factor dropped, EllipticEnvelope's labels
  swapped, LDA's prior doubled, Isomap's kernel -D^2, LLE's error unsquared, ALS's right side without its confidence,
  Cholesky's jitter dropped. Four existing rows now name tests whose answers are exact at tolerance 0: the linalg host /
  door one-ulp stores (cholesky, widen-f16) and the x_decomp gemm gates (sparse-random-projection).

**Audit w674a (2026-12-23, same branch): 25 of 25 judged, 0 recorded with a reason, 0 left.** Every one of the 24
answers was worked again in exact fractions from the product's code: PCA through x_decomp/pca_oracle.mojo
`host_pca_fit` (the centred split-K Gram, times 1 / (n - 1) = 1 / 4 exactly, a diagonal the Jacobi leaves,
`host_sign_flip`, singular values sqrt(lambda (n - 1)) in binary64 rounded once: 2.8284271 and 1.4142136 lie within
6e-8 of the float32 words, inside 1e-6); TruncatedSVD's exact solver through `host_tsvd_fit` / `tsvd_fit_device`
(the TSQR route is `fast` only, x_decomp/qfix.mojo TSVD_QFIX); FactorAnalysis' EM through x_decomp/fa_em.mojo (psi
from ones; Rx of the QR, its squared singular values (9, 4), then (9, 1); step 3's log-likelihood equals step 2's, so
the loop stops before a third update at the default tol 0.01: [1, 4]; the Apple `fast` Gram loop is not an
`identical` route, decomp_owner_dev.mojo `fa_flags`); TSNE's two points (admitted: n >= 2 and perplexity 1 < 2,
x_ann/mani_tsne_run.mojo; one neighbour, the conditional p = v / v = 1 for any beta, P = 0.5, and ts_kl_cell over the
final P and q with no exaggeration in P: 0); NMF (W's half sweep first, x_decomp/nmf.mojo `nmf_cd`); the dictionary
learners (lasso_lars and lasso_cd both run x_decomp/cells.mojo `lasso_row`, which minimizes 1/2 ||x - D^T w||^2 +
alpha ||w||_1 with alpha unscaled: scikit-learn's `alpha / n_features` inside LassoLars' 1 / (2 n_samples) loss is the
same objective, so the codes 15/16 and 8/9, then 3 and 2, are exact for the product; SparseCoder's threshold takes
transform_alpha unscaled, as scikit-learn's); MinCovDet / EllipticEnvelope (x_decomp/chi2.mojo `consistency_factor`
is scikit-learn 1.9's `_consistency_factor`, applied in correct_covariance and reweight_covariance alike); ALS (the
exact solve, use_cg False by default; the GPU rows are `als_block_kernel` through `launch_als_rows`, both device
routes); LLE (the singular value at n - 2 of the descending SVD, squared). No expected value or tolerance changed.
No setting is refused (each lane against its schema row and member admission: TruncatedSVD n_components 2 = d in
[1, d]; LLE n_neighbors 1 < 3 rows; Isomap n_neighbors 2 < 4; TSNE as above; PCA n_components None = 2; the
estimators with a conformance_construct, TSNE, the random projections and SparseCoder, state it whole). Defects
fixed: (1) the scalar attributes kl_divergence_ and reconstruction_error_ now state `"shape": []` (rank 0, the
attribute read's answer for a SCALARS attribute, core/member_schema_run.mojo `schema_attribute_shape`); the form
without a shape was accepted too, the stated rank makes the answer whole. (2) w674-pinv-rows-gram-skipped is re-cut
as w674a-pinv-rows-gram-doubled (the Gram 2 C C^T in kit_pinv_rows): C^T is the right pseudo-inverse whenever C C^T =
1, so the old arm could not move SparseRandomProjection and moved GaussianRandomProjection only by its draw's c^2 -
1; the new one halves every round trip for any draw and also arms FastICA (mixing_ is kit_pinv_rows of its
components). (3) The SparseRandomProjection GPU gate row was traced: the transform is the tiled project_kernel (not
patched by the gate), the lazy pseudo-inverse's Gram and the inverse product are gemm_part_cell (patched), so [0]
moves; the note says so. (4) The obstacle of manifold.spectral_embedding is not one on the direct route (k == n - 1):
the dense eigh signs each eigenvector by its largest-magnitude entry (x_decomp/eigh_ops.mojo; the host twin
eigh_op_sym_host), so `identity.judged.spectral-embedding-fn` judges the whole output [0, 0.8164966, -0.4082483] of
the 3-node star, armed by w668a-se-norm-laplacian-dropped (the function runs the same member fit), and
`identity.judged.spectral-embedding` (unit cluster) now states the same signed embedding. scikit-learn's sign rule
on every route, after the division by sqrt(degree), is a product change on six device routes and the host column:
not confined, its exact task is docs/plans/OPEN_WORK_0.9.2.md part B item 8. Patches: all 18 of lane w674 and the
re-cut apply with `git apply --check --directory=src` (one command each); 17 of lane w674's rows stay as written.

**Unit prepsel (lane w681, 2026-12-23, same branch): done, 24 of 25 judged, 1 recorded with its exact obstacle, 0
left.** The table's rows say which test judges each name. Nothing compiled, generated or run.

- 0 judged on an existing test: the existing tests run twelve irregular rows (the shared m_transform fixture) or a
  fixture through seeded or interpolating steps whose words are not worked; none could take a hand-worked `expect`.
- 24 judged by one new light test each, `src/core/schema/verify_lanes.d/judged_prepsel.json` (`identity.judged.*`), on
  2 to 6 rows, the arithmetic in each note. Closed forms in the product's conventions, read in its code: RobustScaler's
  quartiles on sample points (x_prep/prims.mojo quantile_unit, numpy's linear rule at g = 0), MaxAbsScaler by
  power-of-two maxima, Binarizer's strict x > threshold, Normalizer l2 with a zero row left unchanged,
  PolynomialFeatures in itertools' order with the bias first, QuantileTransformer with n_quantiles = the five distinct
  samples (the transform i / 4), SimpleImputer's mean with the holes as exact zeros, KBinsDiscretizer's uniform edges
  with a value on an edge (side='right'), SplineTransformer's degree-1 hat functions, OrdinalEncoder / OneHotEncoder on
  sorted numeric categories, TargetEncoder's full-data encodings with smooth 2 ((sum + smooth mean) / (count + smooth)),
  Log1pTransformer in base 2, ArcsinhTransformer at x / cofactor = 3/4 (asinh = ln 2 through exact steps),
  TotalCountNormalizer with target_sum 4, ClippedStandardScaler's ddof-1 deviation, RegressOut on a column on the
  covariate's line and one orthogonal to it, HighlyVariableGenes cell_ranger's raw means and dispersions, the label
  transformers' codes (classes sorted by the core's encoder), VarianceThreshold's population variances, SelectKBest's
  f_classif F statistics (dyadic on identity.fs-select-percentile's fixture: [2400, 1.5, 0, 0.375]). PowerTransformer's
  lambda is a golden-section optimum (x_prep/transform.mojo pt_fit_unit), so its test judges the round trip
  inverse_transform(transform(X)) = X, the identity for every lambda, at 1e-4. Tolerance 0 on 19 tests (every word
  dyadic in the product's order); 1e-6 to 1e-4 on the other five, each bound stated in its note.
- 1 recorded "no exact judged answer on a light fixture: digest + arm only", its obstacle in its table row: Scrublet
  (the doublets' parents are draws of the seeded splitmix64 stream, x_prep/scrublet.mojo:69 and :101; the draw-free
  fixture of identical cells leaves every k-NN distance 0 and a one-value histogram for the automatic threshold,
  x_prep/scrublet.mojo:433).
- Arms (`tools/identity_lanes/coverage_sabotage.tsv`): 13 tolerance-0 tests are named on the x_prep store gates
  (coverage-gate-x_prep-store-gpu / -cpu, x_prep/common.mojo `st`): every output word of those tests is stored by `st`
  on both columns (the GPU column's kernels and the host program run the same units), the gate adds one ulp to the
  final word, and each note works the one value whose faulted operands could otherwise cancel (QuantileTransformer's
  0.5 reads 0.5 + 2^-24, SplineTransformer's 1 reads 1 + 2^-23, MaxAbsScaler's -1 never returns to -1, RobustScaler's 0
  reads about -2^-22). The six count-data tests are named on their family's arms (coverage-x_prep-sc-log1p, -asinh,
  -rowtotal-sum, -scale-clip, -seg-var, -resid, GPU and CPU twins), which move each answer by 0.1 % to 100 %. Three new
  patches fault the estimators' own arithmetic, each `git apply --check --directory=src`: w681-pt-inverse-mean-sign
  (PowerTransformer's inverse subtracts the mean: row 0 about -4 for 1), w681-f-classif-dfw-n (f_classif's within-class
  dof n: [3600, 2.25, 0, 0.5625]), w681-label-codes-reversed (core/member_labels.mojo member_labels_codes: LabelEncoder
  [0, 2, 0, 1] for [2, 0, 2, 1], and the binarizers' rows; the x_prep gates do not reach these int32 outputs, which the
  core's door computes on the host for either column).

**Audit w681a (2026-12-23, same branch): 25 of 25 judged, 0 recorded with a reason, 0 left (prepsel: 32 COVERED IN
VERIFY, 0 ARMED, NOT JUDGED).** Every one of the 24 answers was worked again in exact fractions from the product's code
on the path a tiny input takes (RobustScaler through x_prep/prims.mojo quantile_unit at g = 0 and scale_params_unit;
QuantileTransformer's references from x_prep/cpu2_prep.mojo c2_grid_unit, both interps of qt_apply_unit landing on
grid points; Normalizer's correctly rounded roots 2 and 4; PolynomialFeatures' bias-first order; SimpleImputer's mean
over the marked entries, fill_unit's plain copy; KBinsDiscretizer's edges min + i step and `<=` on interior edges,
scikit-learn's searchsorted side='right'; SplineTransformer's knots (-1, 0, 1, 2, 3), _span and _bsplvb at all four
points; the encoders' sorted categories and binary search; TargetEncoder's te_value (sum + smooth mean) / (count +
smooth), scikit-learn's `_fit_encoding_fast`; the count-data units of x_prep/sc_prep.mojo; f_classif through
csb_fold_unit's exact class means and fcb_fin_unit, the 0 of column 2 being 0 / 1, not 0 / 0; VarianceThreshold's
col_stats then var_ptp): no expected value or tolerance changed, and every one of the 19 tolerance-0 literals is the
exact float32 result in the product's order. No setting is refused (TargetEncoder cv=2 / shuffle=False are admitted
and read by fit_transform only; HighlyVariableGenes cell_ranger has no gene minimum, its bins are SP_CR_EDGES
percentiles over any d). Arms: each of the 13 x_prep store-gate tests was traced to a final `st` of a nonzero normal
word that the gate moves (MaxAbsScaler's GPU fit is the direct route, its transform's affine `st` moves -1); none sits
at a tolerance the one-ulp move cannot fail; the six count-data tests reach their arms' units. Defects fixed: (1)
Scrublet's obstacle did not hold: with n_neighbors = 1, two cells and sim_doublet_ratio 0.5, k_adj + 1 = 3 = n + m
(admitted, x_prep/scrublet.mojo:536), every neighbour set is every cell, so the scores are draw-free:
`identity.judged.scrublet` judges doublet_scores_ [2/3, 2/3], doublet_scores_sim_ [2/5], threshold_, detected 1 and
detectable 0, armed by coverage-x_prep-sc-scrublet-score-gpu / -cpu (6/7 and 2/3). (2) w681-label-codes-reversed
faulted core/member_labels.mojo member_labels_codes, every classifier score's lookup as well; re-cut as
w681a-label-transform-codes-reversed in core/member_host_door.mojo:2681-2684 under label_transform and TRANSFORM (the
lookup is these transformers' whole arithmetic; they have none of their own). (3) w681-f-classif-dfw-n's hunk in
x_prep/stats.mojo anova_f is off the identical route (the identical SelectKBest runs fcb_fin_unit on both columns) and
shared with scipy.stats.f_oneway: dropped; the faulted scores are about [3600, 2.25, 0, 0.5625] (0.25 / 6 rounds).
(4) PowerTransformer's 1e-4 is now derived from the lambda the product fits: the objective's valley is at about 0.66
(0.42951, 0.42877, 0.42896 at 0.6, 0.65, 0.7), where the round trip's error is about 6e-6; the inverse-mean fault
reads about -2.3 for 1 (the note said -4, for lambda near 1). Patches: w681-pt-inverse-mean-sign,
w681-f-classif-dfw-n and w681a-label-transform-codes-reversed apply with `git apply --check --directory=src`.

**Unit metricsfn (lane w684, 2026-12-23, same branch): done, 10 of 11 judged, 1 recorded with its exact obstacle, 0
left.** The table's rows say which test judges each name. Nothing compiled, generated or run.

- 0 judged on an existing test: the existing tests are a function form's conformance `verify` (model_selection_cv.json,
  model_selection.json: that form takes no `expect`, tools/ops/gen_function_schema.py:451 VERIFY_FN_KEYS) or another
  lane's file (G4, G5) whose fixtures are irregular; the model-selection ones fit the 8-row Ridge fixture, whose two folds
  score the same -64/3, so no fold fault moves them.
- 10 judged by one new light function test each, `src/core/schema/verify_lanes.d/judged_metricsfn.json`
  (`identity.judged.*`), on 4 to 6 rows, every output stated whole except what no hand can work (a SHA-256 hex text,
  wall-clock seconds), each named in its note. mutual_info_classif: the contingency estimator (x_prep/mutual_info.mojo
  mi_dd_unit) of a column equal to y and one independent of it, [ln 2, 0] at 1e-6. mutual_info_regression: Ross's
  estimator of a discrete column against y = [0, 1, 10, 11] with one neighbour, m = 1 for every row and no tie for the
  noise words to decide: psi(4) - psi(2) = 5/6 at 1e-6. get_scorer_names: the 54 names of msel_scorer_spec.mojo
  `_named_table` in byte order, the first exactly and the whole list as one contained text. split_descriptor: schema,
  n_rows, n_features, n_folds and fold_sizes of three KFold folds of six rows, exact; its five SHA-256 texts stay
  digest-judged. The six cross-validation tools on Ridge(alpha=2) over one feature with spacing 2, every fold fit closed
  form (coef = Sxy / (Sxx + 2)) and scored by R^2, tolerance 1e-4: cross_val_score [-24, 0.4375]; cross_validate the
  same, train_score [0.75, 0.75] and the fold rows; cross_val_predict [-10, -6, 11, 13]; validation_curve at alpha 2
  and 6 (test [[-24, 0.4375], [0.75, -1.328125]]); learning_curve at sizes [2, 3] on six rows (test [[9/14, -2811/224],
  [9/14, 9/14]], train [[0.75, 0.75], [6/7, 6/7]]); permutation_test_score with one-row groups, so every permutation
  within a group is the identity whatever the draws: score and permutation scores -11.78125, pvalue 1.
- 1 recorded "no judged answer through verify's reads: digest + arm only", its obstacle in its row:
  model_selection.check_cv (its one output is a SPLIT state handle; its test digests it as the SHA-256 of the state's
  after-split, core/verify_run.mojo:4868-4889, and runs those after calls with an empty judgement, :4706 `_after_digest`,
  so no expect form reaches the folds).
- Arms (`tools/identity_lanes/coverage_sabotage.tsv`, block `# ---- lane w684`): the unit's arms are the one-ulp store
  gates and the fold-id swaps, which cannot fail an answer at 1e-4 or move a fold's size, so six new patches fault each
  function's own arithmetic, each `git apply --check --directory=src`: mi_dd_unit's joint frequency c / (N - 1) ([0.9241962,
  0]); mi_reduce_unit kind 2's `used` less one per value (clipped to 0); split_descriptor's n_test before n_train
  ([2, 4, 2, 4, 2, 4]); the CV tools' read-back `_scores` (msel_cv_entry.mojo) taking unit i xor 1 (cross_val_score,
  cross_validate, validation_curve, learning_curve: fold scores exchanged); `_place_response` (cross_val_predict's
  placement only) reversing a side's rows ([-6, -10, 13, 11]); msel_pvalue counting > for >= (0.25). The existing
  native patch core/sabotage/c_scorer_names_unsorted.patch is also the verify arm of get_scorer_names (the native row
  stays until this arm reads CAUGHT, part (b)'s rule). Every faulted body is host code the C library runs on every
  column (the prep units run through the host program and the device's generic stage loop, x_prep/device.mojo, whose
  special cases are OP_MI_CD and OP_MI_CC only), so each is one cpu+gpu row.

**Audit w684a (2026-12-23, same branch): 11 of 11 judged, 0 recorded with a reason, 0 left (metricsfn: 134 COVERED IN
VERIFY, 0 ARMED, NOT JUDGED).** Every one of the 10 answers was worked again in exact fractions from the product's code
on the path a tiny CPU input takes: mutual_info_classif through mi_dd_unit (the two cells of 2 give L2 exactly when L4 =
2 L2; the independent column's terms are below eps); mutual_info_regression through _cd_term and mi_reduce_unit kind 2
(m counts the row itself, `_within` strict, and the term is psi(m), as scikit-learn's digamma(m_all) of a KDTree count
that includes the point: psi(4) - psi(2) = 5/6 stands); get_scorer_names' 42 + 12 = 54 names letter by letter in byte
order; split_descriptor's KFold sizes (4, 2) x 3; the six CV tools through Ridge's 'auto' eigen solve (one feature:
Sxy / (Sxx + alpha), alpha unscaled, exact here), KFold's contiguous folds, the carrier's candidate-major tables
(meta_admit_search.mojo:3238 `c * folds + f`), learning_curve's size-major units of the first n training rows (all four
fits redone: the symmetry is real, u0 and u2 both predict 0, 2, 4 on fold 0), and permutation_test_score's one-row
groups (each group's permute stage of one row is the identity; base and permutations run the same search on the same
words). No expected value changed. Defects fixed: (1) mutual_info_regression's tolerance 1e-6 -> 1e-5 (six float32
digammas through the shift to z >= 6, terms near 2.5 whose ulp is 2.4e-7: a correct build could miss 1e-6); (2) the
rank-0 answers state `"shape": []` (split_descriptor's n_rows, n_features and n_folds: a result object's scalars, the
result word n_folds included, are rank-0 RESULT fields, core/function_call.mojo:3787-3804; permutation_test_score's score
and pvalue, field_f64) and the index answers their extents; (3) the 1e-4 of the CV tools is derived in the notes (at most
7e-5 from a few float32 ulps of a coefficient); (4) THE OBSTACLE IS LIFTED: an after call of a function lane may state
its own `expect` (tools/ops/gen_verify_table.py `function_verify_lines`: entries tagged VERIFY_CALL_AFTER - k in
VerifyLane.expect_calls; core/verify_run.mojo `_after_expectations` / `_after_digest`: judged on the after call's kept
fields by `_calls_digest`; core/verify_types.mojo VERIFY_CALL_AFTER; the schema checks in gen_member_schema.py and
gen_function_schema.py VERIFY_FN_AFTER_KEYS; tools/tests/test_gen_verify_expectations.py
test_an_after_call_states_its_own_expect_list), so `identity.judged.check-cv` judges check_cv(3)'s split of six rows,
armed by the new w684a-check-cv-folds-plus-one (_check_cv_op's own fold count); every other state-returning function lane
can now judge its after calls the same way; (5) the scorer-names patch is one arm: its coverage_sabotage.tsv row names
metrics.get_scorer_names too and the duplicate native listing row is removed (part (b)). Form doubts settled: n_folds is a
RESULT field (above); a function test makes a KFold by name and passes it by reference as scorer_call's conformance lane
passes a made make_scorer (model_selection.json:142), and it must: groups with an int cv is refused
(msel_cv_entry.mojo:325-329); cross_validate's fit_time and score_time are measured seconds, named in the note and not
judged. Arms: the seven rows' patches and the new one apply with `git apply --check --directory=src` (one command
each); each faults the function's own arithmetic (`_scores` is called by the five CV tools of msel_cv_entry.mojo only;
`_place_response` only under a CV tool's result buffer; msel_pvalue, mi_dd_unit and mi_reduce_unit kind 2 have no other
product caller; GridSearchCV reads its tables elsewhere). The other lanes of the faulted tools (the 8-row conformance
lanes, G1's and multi_gpu_drivers' cross_val_score) may move under w684-cv-scores-folds-swapped; the row names only the
lanes it is for and none is asserted unmoved.

**The five units' totals after lanes w666, w668, w674, w681, w684 and their audits (2026-12-23), from the table.** The
ARMED, NOT JUDGED names of the five units: linear 30 -> 0, cluster 30 -> 3, decomposition 25 -> 0, prepsel 25 -> 0,
metricsfn 11 -> 0 (audit w684a: check_cv judged): 121 -> 3, the three each recorded with its exact obstacle in its row
(PAGA, PolynomialCountSketch, SkewedChi2Sampler: audit w668a). 118 names judged: 115 by new light tests (judged_linear 27,
judged_cluster 27, judged_decomposition 25, judged_prepsel 25, judged_metricsfn 11), 1 on an existing test (MinMaxScaler)
and 2 by tests of lane w643 (ElasticNet, Lasso). The five units in the table now: linear 49 COVERED IN VERIFY, 1 native
only, 4 lane but no arm; cluster 52 covered, 3 armed and not judged; decomposition 94 covered, 21 lane but no arm;
prepsel 32 covered; metricsfn 134 covered, 3 native only, 52 lane but no arm. The WHOLE MAP (1,177 names; audit w684a
recount: grep of the status field, the 14th of 15 TAB fields, over the 1,177 data rows): 653 COVERED IN VERIFY, 242
ARMED, NOT JUDGED, 46 COVERED ONLY BY A NATIVE CHECK, 172 LANE BUT NO ARM, 64 EXEMPT. The goal of zero ARMED, NOT JUDGED
names outside an exact obstacle is met in the five units only: 239 such names are in the THIRTEEN other units (audit
w684a: lane w684 wrote "eleven" and listed thirteen), which no lane of this campaign has taken (stats 52, series 41,
nnsession 38, nnlayer 25, nnmodels 16, meta 15, trees 14, prob 12, lmcausal 8, lmtok 7, lmbyte 4, kernel 4, nnscvi 1,
and two names shared between nnlayer / nnsession and lmbyte / lmtok: 237 + 2); each is a ready task in
docs/plans/OPEN_WORK_0.9.2.md (part "Judged answers for the thirteen remaining units"). References of the 27 linear, 27
cluster, 25 decomposition, 25 prepsel and 11 metricsfn new tests are owed (recorded at the release;
identity.judged.spectral-embedding's expected values changed, its fixture and digest did not).

**Units trees, kernel and prob (lane w688, 2026-12-23, same branch): done, 30 of 30 judged, 0 left (one with a
partial obstacle in its row).** The table's rows say which test judges each name. Nothing compiled, generated or run.

- 0 judged on an existing test: the existing tests fit the shared or counts fixture through seeded forests, boosting or
  iterative solvers, or digest a from_arrays / from_text predict without an `expect` (identity.cover2.gbdt.from-text's
  note works its answer; that lane is another file's and keeps its form; identity.ccp-alpha.rf-root judges a forest
  pruned to its root, not its splits).
- 30 judged by one new light test each, `verify_lanes.d/judged_trees.json` (14), `judged_kernel.json` (4) and
  `judged_prob.json` (12) (`identity.judged.*`), on 2 to 4 rows, the arithmetic in each note. Trees: every draw removed
  by the fixture (no bootstrap; one feature of two values, so any extra-trees, isolation or embedding threshold makes
  the same partition; a strictly best RF split, gain 100 against 40.33): RandomForestRegressor and ExtraTreesRegressor
  [0.5, 0.5, 10.5, 10.5], their from_arrays of two hand stumps [2.5, 3, 5], RandomTreesEmbedding's one-hot in node
  order, IsolationForest's two rows (path length 1, c(2) = 1, score_samples -0.5), GradientBoostingRegressor's one
  stage (start 5.5, leaves -+5 at rate 0.5: [3, 3, 8, 8]), OrderedRMSE's full-data Newton leaves 3 / 3 and 27 / 3,
  ExperimentalTwoLevelFeatureFreq's one leaf per row (y / 4), GradientBoosting.from_text's stump, DART's one round
  (regressor [3, 3, 8, 8]; classifier at prior 1/2, decision_function [-1, -1, 1, 1]), the two explainers on an
  additive two-feature tree (attributions (8 (x0 - 1/2), 4 (x1 - 1/2)), any permutation, every coalition). Kernel:
  KernelRidge on orthogonal rows (K + I = diag(9, 4): [16, 6, 14] exact), a symmetric linear SVR at the tube's edge
  ([-0.5, 0.5], one SMO step), Nystroem with one basis row drawn from two equal rows ([1, 3, -2]), RBFSampler's two
  draw-free factors sigma_ = 2 and scale_ = 0.5 (its transform's cos(XW + b) is the draws' only: the exact obstacle
  kernel_methods/estimator.mojo:2513 / :2516, gamma = 0 refused at :2495, in its row). Prob: the four discrete naive
  Bayes on two-row classes (counts exact, the smoothed logs within 1e-6; CategoricalNB through predict_joint_log_proba,
  its list attributes being no numeric array the attribute read serves), QDA on one feature with class variances 1 and
  4 (the joint log likelihoods), and the Gaussian process with alpha 1 and optimizer None on two points for its
  default kernel and each of ConstantKernel, WhiteKernel (its dual y / 4), RBF, Matern (nu 0.5), Sum and Product.
  Tolerance 0 on 13 tests (every word dyadic in the product's order); the three naive Bayes judge their counts at 0
  and their logarithms at 1e-6; 1e-6 to 2e-3 on the other 14, each bound in its note (SVR's 2e-3 from the solver's tol
  1e-3, should it not take the one exact step).
- Arms (`tools/identity_lanes/coverage_sabotage.tsv`, blocks `# ---- lane w688`, `(unit kernel)`, `(unit prob)`): 13
  existing rows now name a judged test whose answer their patch moves on its fixture (the forest divisor and sum gates,
  the embedding's leaf numbering and one-hot gates, the GBDT leaf one-ulp pair, the permutation and kernel SHAP bit-32
  rows, the CPU kernel-ridge and SVR query rows, the x_prep store gates on the naive Bayes counts); 16 new patches fault
  the estimators' or kernels' own arithmetic, each `git apply --check --directory=src`, host and device spellings in
  one patch where the product has two: c(2) of the isolation forest, the GBDT predict's bias seed (every route), DART's
  Newton denominator, a CPU twin of the kernel SHAP bit-32 gate, KernelRidge's ridge doubled, SVR's epsilon doubled,
  Nystroem's U / S, the random features' two factors without their 2, the naive Bayes smoothing, QDA's 0.5 log-det,
  GaussianProcessRegressor's alpha doubled at its three fit sites, the GP RBF cell's 0.5, Matern's scale, Sum / Product
  swapped, the white and constant cells doubled.
- The map now (1,177 names, the 14th field): 683 COVERED IN VERIFY, 212 ARMED, NOT JUDGED (209 in the ten remaining
  units, stats 52, series 41, nnsession 38, nnlayer 25, nnmodels 16, meta 15, lmcausal 8, lmtok 7, lmbyte 4, nnscvi 1,
  two shared; and the 3 recorded with their exact obstacles in unit cluster), 46 COVERED ONLY BY A NATIVE CHECK, 172
  LANE BUT NO ARM, 64 EXEMPT. trees: 25 of 27 covered (the two HistGradientBoosting* rows are LANE BUT NO ARM); kernel 5
  of 5; prob 16 of 17 (MinMaxKernel LANE BUT NO ARM). References of the 30 new tests are owed (recorded at the release).

**Audit w688a (2026-12-23, same branch): 30 of 30 judged, 0 left (trees 25 / kernel 5 / prob 16 COVERED IN VERIFY).**
Every one of the 30 answers and every faulted value its note states was worked again in exact fractions from the
product's code on the path a tiny CPU input takes: the forests (rf_oracle's quantile candidates, gains 100 against 121/3,
leaf means 1/2 and 21/2, the vote over _divisor(2); the extra trees' draw_threshold in [min, max) with the max -> min
guard), the isolation forest (if_oracle's x < t split with its empty-side retry at t = max, c(1) = 0, c(2) = 1, so -0.5;
c(2) without its case 2 gamma - 1 = 0.1544 gives -0.0112), the boosting (_sk_learner: mean start 11/2, l2 0, the Newton
leaves -5 and 5 times 1/2; OrderedRMSE's full-data leaves 3/3 and 27/3; DART round 0, whose dart_rescale counts the drop
flags of no earlier tree, so no draw enters: leaves -10/2 and the faulted -10/3, 3.8333333; the classifier's -2 and the
faulted -2/3), the explainers (the tree's gains 64 against 16, f = 8 x0 + 4 x1, phi = (8 (x0 - 1/2), 4 (x1 - 1/2)) for any
coalition weight or permutation, bit 32 of -4's binary64 word 2^-20 relative), KernelRidge (diag(9, 4), dual (2, 2),
[16, 6, 14]; faulted [72/5, 24/5, 12]), Nystroem (1/2, then 1/4), the random features' sqrt(4) and sqrt(1/4), the naive
Bayes logs (ln 3/4, ln 1/4, ln 1/2, the faulted 0, ln 1/3, ln 3/2, ln 6), QDA, and the Gaussian process' two-point solves.
QDA's divisor stands: scikit-learn 1.9's `_solve_svd` takes `scaling = (S**2) / n_samples` (the population variance,
not np.cov's n - 1) and naive_bayes/da.mojo qda_cov_unit divides by CNT[k], the svd refinement of
x_prep/prep_classify_prog_run.mojo cls_qda_fit_program with the same divisor, so the class variances are 1 and 4. SVR's
answer is now derived as the UNIQUE optimum (the primal around (1/2, 0) rises in every direction), its KKT point beta =
(-1/4, 1/4) with both points free on the tube's edge, and the solver's exact first step and zero gap; the 2e-3 is the
stop rule's tol 1e-3 at kernel entries of magnitude 1. No expected value or tolerance of a correct build changed.
Defects fixed: (1) identity.judged.gp-white-kernel used a make with fit_output and expect_attributes, which
tools/ops/gen_member_schema.py `_expect_attributes` refuses (no call, calls or make); re-cut in the proven make + calls +
expect form as Sum(ConstantKernel(1), WhiteKernel(3)) on y = [5, 1]: alpha_ (1, 0), predict [1, 1, 1] at 1e-5, the white
fault 2/3. (2) OrderedRMSE's `permutation` was a calls "keywords" list, a form no lane used; now the fit call's "values"
{"kind": "integers"} as distributed.driver_ordered_rmse passes it (multi_gpu_drivers.json). (3) The two-level
feature-frequency leaf is lr * total / (weight + l2) (gbdt/host/gbdt_oracle_feature_freq.mojo step 5, the device's
two_level_leaf_values_kernel), never rescaled_leaf, so the leaf-ulp gates lane w688 named cannot fail it: removed from
both rows, armed by the new w688a-ff-leaf-l2-dropped ([0, 2, 4, 6]). (4) post090-krr-query-cpu patches
kernel_methods_host_run.mojo kernel_ridge_predict_host_run, called by the native checks only (the C library's CPU predict is
descriptor_host.mojo km_host_v1 operation 1): KernelRidge removed from that row (w688-krr-ridge-doubled arms both
columns). (5) The constant kernel's faulted dual is (11/7, -3/7) and its mean 24/7, not (11/7, 3/7) and 6 (still WRONG).
(6) RandomTreesEmbedding's note claimed a draw dependence of probability 2^-29; there is none: the extra-trees builder
refuses a two-sided candidate only below min_impurity_decrease = 0 (split_not_valid, DEVIATION 216 passes a zero gain) and
marks no regression node pure, so the uniform targets cannot change the trees. Forms proven by existing lanes: the calls
form on a named constructor (identity.cover2.gbdt.from-text's calls on GradientBoosting.from_text; from_arrays states are
ordinary fitted forest states on either column, ensemble/host_forest_admit.mojo), a make fitted on its own fit_arrays with
an expect (identity.trees-shap-path-dependent, G5.json), fit_output with expect_attributes and an int64 y
(judged_cluster.json, judged_prepsel.json). GPU routes traced end to end: the GP kernels (gaussian_process/estimator.mojo's
fit and predict call checks/kernels.mojo gp_kernel_matrix, whose gp_const_kernel, gp_white_kernel -> gp_white_cell,
gp_rbf_kernel -> gp_rbf_cell (prescaled and plain), gp_matern_kernel and gp_combine_kernel the patches fault; the
optimizer's table kernels in gp_optim.mojo run only with an optimizer), the forest predict (from_arrays and fitted states
alike through ensemble/forest_inference.mojo's kernels, every sum forest_add, so the gate moves each answer up), the GBDT
predict (resident oblivious and non-symmetric fills and the per-call fill of doc_parallel_boosting.mojo, all three in the
bias patch). Patches: the 16 of lane w688 and the new one apply with `git apply --check --directory=src`, one command each.
The map's totals, recounted from the 14th TAB field of the 1,177 data rows (rg of each verdict; the four lines of other
widths are the header comments): 683 COVERED IN VERIFY, 212 ARMED, NOT JUDGED (209 in the ten units of OPEN_WORK C.8 plus
the 3 cluster obstacles), 46, 172, 64; unchanged by this audit.

**Unit meta (lane w692, 2026-12-23, same branch): done, 12 of 15 judged, 3 recorded with their exact obstacle, 0 left.**
The table's rows say which test judges each name. Nothing compiled, generated or run.

- 0 judged on an existing test: the existing tests fit the shared fixture through forests, boosting, searches over
  LogisticRegression or LDA, or the conformal classes over the shared rows; none has an answer a hand can work.
- 12 judged by one new light test each, `src/core/schema/verify_lanes.d/judged_meta.json` (`identity.judged.*`; ten
  estimator tests, two function tests), on 1 to 6 rows. Each meta-estimator's parts are exact on their fixture, so the
  wrapper's answer is the composition, worked in the note: VotingRegressor (the mean of LinearRegression and Ridge(5) on a
  line, [1.75, 3.25, 4.75, 6.25]); StackingRegressor (a LinearRegression on a line is the line on every two-row fold, so its
  held-out meta feature is y, and Ridge(20) on it gives 2 + f / 2); BaggingRegressor (no bootstrap, every row and feature:
  `_fit_bag`'s all_rows and all_cols, no draw); AdaBoostRegressor (sample_weight [1, 1, 0, 0]: the weighted draw never picks a
  zero-weight row, so every drawn target is 3 and the first member is perfect, predict [3, 3, 3, 3] at tolerance 0 for y
  [3, 3, 9, 13]); MultiOutputRegressor and MultiOutputClassifier (a line or a strictly best pure split per output);
  RandomizedSearchCV (a two-value list with n_iter 2 is searched whole in a drawn order; the better mean is chosen in
  either order; the refit's predict [35/53, 147/53, 595/53, 707/53]); ParameterSampler (__len__ = min(n_iter, 6) = 6, no
  draw); IterativeImputer (LinearRegression steps, one round, the hole on the observed rows' line: 5); CrossConformalRegressor
  (every fold model is the line: the fold mean [1, 6, 21]); make_scorer (scorer_call of make_scorer('mean_absolute_error',
  greater_is_better=False) on a fitted line: -0.5); resample.resample_indices (three draws from one row: Lemire's bounded
  draw in [0, 1) is 0 for any word). Tolerance 0 on four tests (AdaBoost, the classifier, the sampler, the indices); 1e-5 or
  1e-4 elsewhere (a float32 fit of a line to a few ulps), each bound in its note.
- 3 recorded "no judged answer of its own arithmetic through verify's reads: digest + arm only", the exact obstacle in each
  row: SplitConformalRegressor, SplitConformalClassifier and ConformalizedQuantileRegressor. Each class's answer (the
  interval or the prediction set) is the SECOND field of the one call that has it (conformal/conformal_member.mojo:944-945,
  :1121-1124, :1480-1481), after y_pred, the held estimator's own prediction; an estimator test's expect is {values, atol}
  (tools/ops/gen_member_schema.py lane_expect_oracles) and judges the FIRST numeric field (core/verify_run.mojo:2665
  `_leading_check`); the attribute read of conformity_scores_ is refused on a lane with calls or makes
  (tools/ops/gen_member_schema.py:10571) and the classes have no FIT op (src/core/schema/conformal.json: their fit is op
  PREDICT, query 1); a function test's after calls run on a function's state output only (core/verify_run.mojo:4740) and no
  function returns these states. The task (written in OPEN_WORK C.8): a named expectation for an estimator test's digested
  call, as audit w684a gave a function test's after calls, then the three intervals and sets (and CrossConformalRegressor's
  interval) judged by name.
- Arms (`tools/identity_lanes/coverage_sabotage.tsv`, block `# ---- lane w692`): the unit's existing arms fault the forest
  gates, the R^2 table, the GPU x_metrics stores, the glm centre, the x_prep stores, the CPU stacking scatter and the
  conformal interval words; none moves these compositions' answers beyond their tolerances, so eleven new patches fault each
  meta-estimator's own arithmetic, each `git apply --check --directory=src`: vote_regress_run's divisor plus one (VotingRegressor:
  [1.1666667, ...]), _predict_stack's first meta feature plus one (3 for 2.5), bag_predict_run's regressor divisor plus one
  (2y / 3), the weighted draw reversed in weighted_sample and ws_draw_kernel (AdaBoost: every member within [9, 13], the first
  kept at weight 0), _multi_outputs' columns exchanged (both MultiOutput tests), msel_search_run's best mirrored (the refit of
  alpha 1000), _grid_len's max for the min (10), _member_gather's target from the neighbour column (2 for 5), cw_aggregate_row's
  mean over k + 1 (3y / 4), the scorer spec's sign kept +1 (+0.5), resample_indices' first index plus one ([1, 0, 0]). Every
  faulted body is host code both columns' libraries run, or is patched in its host and device spellings together.
- The map now (1,177 names, the 14th field): 695 COVERED IN VERIFY, 200 ARMED, NOT JUDGED (194 in the nine remaining units of
  OPEN_WORK C.8 and the shared names, plus the 3 cluster and 3 meta obstacles), 46, 172, 64. meta: 37 COVERED IN VERIFY, 3
  ARMED, NOT JUDGED (the obstacles), 37 LANE BUT NO ARM. References of the 12 new tests are owed (recorded at the release).

**Unit lmtok (lane w692, 2026-12-23, same branch): done, 6 of 7 judged and lm_corpus.prepare (shared with lmbyte) judged,
1 recorded with its exact obstacle, 0 left.** Nothing compiled, generated or run.

- 0 judged on an existing test: identity.bpe-tokenizer.from-files and the corpus tests digest their ids only; their
  answers are worked here in new tests on the same vocabularies.
- 6 new light tests, `src/core/schema/verify_lanes.d/judged_lmtok.json`, every answer an exact integer list (tolerance 0),
  worked by hand in the product's one BPE rule (tokenizer/impl/bpe.mojo: the lowest-rank adjacent pair merged first; ranks
  unique, so no tie rule) and the GPT-2 pre-tokens: BpeTokenizer.from_token_bytes (the light vocabulary th 256, he 257:
  'the theme' -> [256, 101, 32, 256, 101, 109, 101]); BpeTokenizer.from_files (identity.bpe-tokenizer.from-files' encoder.json
  and vocab.bpe, the one merge h e: [116, 256, 32, 116, 256, 109, 101]); HashingVectorizer (one column, so no hash value
  matters: the CSR's indptr [0, 1, 1, 2] of 'aa bb', 'c', 'dd ee ff', the token pattern's two-character minimum and the
  duplicate sum); TokenizedCorpus and TokenBatches over lm_corpus.prepare's state (a one-line corpus of 51 tokens worked
  pre-token by pre-token; batches(2, 2).ids(0) = [256, 101, 32, 32, 257, 97], batches(1, 4).ids(1) = [97, 114, 256, 32, 97],
  the gather's lo + (step batch length + b length) % (hi - lo - length - 1)); lm_corpus.tokenizer_for (a TrainedBpeVocabulary
  with a record of its own identity: the answer is a new BpeTokenizer state, judged by an after call's encode, audit w684a's
  after-call form). lm_corpus.prepare, the state the two corpus tests make, is judged by them.
- 1 recorded with its exact obstacle in its row: lm_corpus.require_vocabulary (its one output is the caller's own tokenizer
  handle, src/core/schema/functions/lm_corpus.json:54; read as a state field it would be freed by the after calls,
  core/verify_run.mojo `_after_digest`, a double free of the lane's make; its behaviour is the record check, a refusal
  test's answer).
- Arms (`tools/identity_lanes/coverage_sabotage.tsv`, block `# ---- lane w692 (unit lmtok)`): coverage-tokenizer-file_merges
  now names identity.judged.bpe-from-files; three new patches, each `git apply --check --directory=src`: the merge rule
  inverted at both spellings (tokenizer/impl/bpe.mojo `_merge_append`, tokenizer/gpu/bpe_gpu.mojo `_merge_run`), the hashed
  row's equal columns no longer summed (text_hash_row), every batch row one token later (tokens_gather_rows_into).
- The map now: 702 COVERED IN VERIFY, 193 ARMED, NOT JUDGED (186 in the remaining units and shared names, plus the 3 cluster,
  3 meta and 1 lmtok obstacles), 46, 172, 64. lmtok (with lm_corpus.prepare): 15 COVERED IN VERIFY, 1 ARMED, NOT JUDGED
  (the obstacle), 4 LANE BUT NO ARM. References of the 6 new tests are owed.

**Unit lmbyte (lane w692, 2026-12-23, same branch): done, 4 of 4 judged, 0 left** (lm_corpus.prepare, shared with lmtok,
is judged there). Nothing compiled, generated or run.

- 4 new light tests, `src/core/schema/verify_lanes.d/judged_lmbyte.json`, on LanguageModelConfig's light shape (168
  parameters). No answer depends on training: LanguageModelConfig's parameter_registry starts [0, 32, 36, 52, 60, 68, 84, 88,
  104, 120, 136] (ByteShape.shapes: embed 32, the block's nine tensors 104, lm_head 32; tolerance 0); and the trainer, its
  for_inference form and its for_inference_from_checkpoint form on ALL-ZERO parameters, where every hidden state and logit is
  +0, so each target's cross-entropy is log 8 and the mean is log 8 = 2.0794415 (1e-5), and where every gradient is 0, so
  AdamW's step keeps the parameters 0 (the checkpoint of a trainer after one step holds the 168 zeros). The trainer is judged
  through train_step's loss, the inference forms through evaluate.
- Arms (block `# ---- lane w692 (unit lmbyte)`): the existing CE divisor gates move log 8 by one ulp (2.5e-7, inside 1e-5), so
  two new patches, each `git apply --check --directory=src`: ce_divisor's MEAN divisor count + 1 (the one producer of the host
  and device losses: 4 log 8 / 5 = 1.6635532) and _registry_blocks dropping the first start instead of the total.
- The map now: 706 COVERED IN VERIFY, 189 ARMED, NOT JUDGED (182 in the remaining units and the nnlayer / nnsession shared
  name, plus the 3 cluster, 3 meta and 1 lmtok obstacles), 46, 172, 64. References of the 4 new tests are owed.

**Unit lmcausal (lane w692, 2026-12-23, same branch): done, 6 of 8 judged, 2 recorded with their exact obstacle, 0
left.** Nothing compiled, generated or run.

- 4 new light tests, `src/core/schema/verify_lanes.d/judged_lmcausal.json`, on the tiny llama of the existing causal-LM
  tests in their own directories, every answer exact (tolerance 0). SafetensorsFile and Checkpoint (made by Checkpoint.open,
  which this judges too): reads of the generated q projection and embedding, every value from the generator's rule p3lm3
  (((7 k + 3 t) mod 13 - 6) / 16: 64 and 128 values, a 13-step cycle). CausalLM (made by CausalLM.load) and GenerationStream:
  a tiny llama of ALL-ZERO weights, for which this lane adds the safetensors rule "zero" (tools/ops/gen_verify_table.py
  safetensors_bytes, tools/ops/gen_member_schema.py VERIFY_SAFETENSORS_RULES): every logit is +0, so greedy generation is a
  16-way tie each step, which the product breaks to the lowest id (generation_sampling_f32.mojo greedy_lane_unit and
  greedy_replaces, host and device): generate [1, 2, 3, 0, 0, 0], the stream's read [0, 0, 0].
- 2 recorded with their exact obstacle in their rows: HFConfig and HFConfig.from_json (their answers are JSON or TEXT, no
  numeric field for an estimator test's expect, core/verify_run.mojo:2665; contains' 0 / 1 is a C55 int in the caller's dst
  word, transformer/causal_member.mojo:510-516, the named call's value word, core/verify_c.mojo, not a RESULT field). The
  task: a text expectation for an estimator test.
- Arms (block `# ---- lane w692 (unit lmcausal)`): the F32 reader's first value negated (transformer/safetensors_core.mojo
  st_read_info, both readers) and the greedy tie broken to the higher id (both units, host and device).
- The map now: 712 COVERED IN VERIFY, 183 ARMED, NOT JUDGED (174 in the six remaining units stats, series, nnsession,
  nnlayer, nnmodels, nnscvi and the nnlayer / nnsession shared name, plus the 3 cluster, 3 meta, 1 lmtok and 2 lmcausal
  obstacles), 46, 172, 64. References of the 4 new tests are owed.

**Lane w692's four units in all (meta, lmtok, lmbyte, lmcausal): 34 names plus lm_corpus.prepare; 29 judged by 26 new tests
(judged_meta 12, judged_lmtok 6, judged_lmbyte 4, judged_lmcausal 4), 6 recorded with their exact obstacle
(SplitConformalRegressor, SplitConformalClassifier, ConformalizedQuantileRegressor, lm_corpus.require_vocabulary,
HFConfig, HFConfig.from_json); 18 new fault arms, one existing arm extended (coverage-tokenizer-file_merges); one generator
change (the safetensors rule "zero"). Its audit-and-fix lane is owed.**

**Audit w692a (2026-12-23, same branch): meta 15 of 15, lmcausal 8 of 8, lmbyte 4 of 4, lmtok 6 of 7 (with
lm_corpus.prepare), 1 recorded with its exact obstacle (lm_corpus.require_vocabulary), 0 left.** Nothing compiled,
generated or run. Every one of the 26 answers was worked again in exact fractions from the product's code: RandomizedSearchCV
is draw-free because its candidates are the first n_iter of a PERMUTATION of the grid (model_selection/split_member.mojo:517
split_sampler_order, called by meta_admit_search.mojo:771 `_sampled`), so a two-value list with n_iter 2 is searched whole in
either order, and msel_rank_best (msel_search_stats_run.mojo:108) takes alpha 2's strictly better mean (-11.78125 against
about -15.39: fold 0 at alpha 1000 R^2 -24.59, fold 1 -6.20); the refit's 56/53 slope and the mirrored arm's 7/69 stand.
AdaBoost's zero weights hold on both columns: the host draw (xtrees/ops.mojo weighted_sample) and the device rounds
(ensemble/ensemble_member.mojo:5394 device_rounds -> ensemble/mojolearn_rf_gpu_run.mojo:419 -> mojolearn_rf_run.mojo:1650
weighted_sample_on -> xtrees/ops_device.mojo:472 ws_draw_kernel) take the first i with cdf[i] > u over cdf [1/2, 1, 1, 1]
(exact in binary64 and in the device's soft float64) with u in [0, 1), then step back over zero weights: rows 0 and 1 only,
and the reversed-draw arm is patched in both. The BPE rule (tokenizer/impl/bpe.mojo `_merge_append`: the lowest rank merged,
strict `<`, so equal ranks keep the first) gives the 51 corpus tokens pre-token by pre-token (2 + 5 + 4 + 3 + 6 + 1 + 4 + 3 + 5
+ 3 + 3 + 5 + 5 + 1 + 1), the gather lo + (step batch length + b length) % (hi - lo - length - 1) is
tokenizer/lm_batch_run.mojo:77 with base = step * batch * length, and the train range is the whole file
(lm_corpus_prepare_run.mojo:208). The zero-weight lanes: every hidden state and logit is +0 (embedding 0, RMSNorm 0 * rsqrt(eps)
* 0, zero projections; the byte LM has no final norm, training/byte_lm_host.mojo:820), the loader refuses only non-finite
weights (transformer/causal_lm_construct_impl.mojo:26), greedy ties go to the lowest id in greedy_lane_unit (one lane holds
all 16 ids: SAMPLE_TILE 64), log 8 = 2.0794415 and the divisor arm's 4 log 8 / 5 = 1.6635532. The readers' p3lm3 lists hold
64 and 128 values (5 and 10 cycle starts). No expected value or tolerance of lane w692 changed. Forms proven by reading: a
2-D int64 y in a fit call (identity.trees-multi.dt-proba, G5.json), encoded per output by ensemble/meta_admit.mojo:978;
`{attribute:make:0:identity}` reads the make's own class's TEXT attribute (core/verify_run.mojo:1361 `_attribute_text`), and
TrainedBpeVocabulary has an `identity` attribute (lm_tokenizer.json); no estimator of these files has a conformance_construct,
so the whole-construction rule of an expect lane holds. Defects fixed: (1) THE OBSTACLES LIFTED BY A NAMED ORACLE: an
estimator test's `expect` entry may name a RESULT field of its digested call and state it whole (tools/ops/gen_member_schema.py
lane_expect_oracles, tools/ops/gen_verify_table.py oracle_lines; core/verify_run.mojo `_answer_check` already judged named
entries, so no Mojo changed; tools/tests/test_gen_verify_expectations.py test_a_named_oracle_judges_that_result_field_whole):
identity.judged.split-conformal-regressor (y_pred_intervals [0, 2, 20, 22]: scores [1, 0, 3, 0], rank ceil(2.5) = 3),
identity.judged.split-conformal-classifier (y_pred_set [1, 1, 0, 1]: LAC over 3-NN on three clusters, rank ceil(3.75) = 4,
q = 2/3), identity.judged.conformalized-quantile-regressor (y_pred_intervals [1, 4, 7, 10]: each tail's rank ceil(3.75) = 4),
armed by the existing coverage-conformal-rank and coverage-conformal-cqr (their rows now name them, values worked);
identity.judged.hf-config and identity.judged.hf-config-from-json (get / __getitem__ answer a U8 field of JSON text, '8' and
'1': the leading form skips U8, a named entry reads it), armed by the new w692a-hfconfig-get-whole-document. (2)
HashingVectorizer's CSR is judged by field name (indptr, indices, data), not by an assumed field order. (3) Rule "zero" wrote
a tamper byte on a zero word (a subnormal a flush-to-zero device reads as 0, and a zero model cannot show it):
safetensors_bytes now gives a file of zeros no tamper byte, and the two zero-model calls are marked "tamper"
(tools/tests/test_gen_verify_safetensors_rules.py). The tamper of identity.judged.generation-stream and of the four lmbyte
tests cannot move their answers (a zero model's output does not depend on its input); the verify's tamper check is the C
smoke's one lane (capi/tests/smoke_verify.h), and each of these tests' fault is its patch. (4) The coverage-tokenizer-file_merges
note's spacing. Arms: all 18 patches of lane w692 and the new one apply with `git apply --check --directory=src` (one command
each). The map now (1,177 names, the 14th TAB field of the data rows, by grep of each verdict): 717 COVERED IN VERIFY, 178
ARMED, NOT JUDGED (174 in the six units of OPEN_WORK C.8: stats 52, series 41, nnsession 38, nnlayer 25, nnmodels 16, nnscvi
1, and the nnlayer / nnsession shared name; plus 3 cluster and 1 lmtok obstacles), 46, 172, 64. References of the 5 new
tests are owed.

**Units stats, nnlayer, nnsession and series (lane w699b, 2026-12-22, branch lane/w666-judged-answers; read, nothing
compiled or run).** Unit stats: done, 52 of 52, 0 left (14 by lane w699, 38 here). nnlayer 23 of 25, nnsession 19 of 38,
series 18 of 41.

- INDEPENDENCE. Every expected value comes from the mathematics by hand, a closed form or the reference's documented
  result (lifelines, scikit-survival, SciPy, PyKrige, statsmodels, NONMEM, RDKit, PyTorch, PyTorch Geometric, timm,
  statsforecast), and each test's note says which after the words "Independent answer". The 12 earlier stats tests and the
  26 meta and language-model tests were worked again without the code; the basis of each is in the `source` text of its
  file. None only restated our code; two answers are this library's own numbering and say so (path_fingerprint's columns,
  the token batches' row starts), as does the order of the byte model's registry.
- PRODUCT DEFECT FOUND AND FIXED: the kriging estimators read the list `variogram_parameters` as [partial sill, range,
  nugget]; PyKrige reads [full sill, range, nugget] (core.py `_make_variogram_parameter_list`). geostat/geostat_member.mojo
  `_krige_vparams`; both columns read the same words; the results of a list with a nugget change.
- Forms: a survival or mixed-model fit is judged by `fit_output` or the construct's data with `expect_attributes`; seeded
  methods on inputs where no draw can matter, the bound in the note (barrier and American prices at a vanishing
  volatility, value at risk below the last bit, RandomSurvivalForest with one possible split, BasicBlock on equal images).
- Three names of nnsession and one of series were judged already by tests newer than the map: SGD, Adam and Lion
  (`nn_module_params.json`, which had no arm) and signal.istft.
- Arms: 13 new rows (12 new patches, 1 native patch as a verify arm), every other test on an existing row extended with
  its name. Each new patch applies with `git apply --check --directory=src`; host and device routes named in each row.
- THE COUNT NOW (1,177 names, the 14th TAB field of the data rows): 829 COVERED IN VERIFY, 66 ARMED, NOT JUDGED (series 23,
  nnsession 19, nnmodels 16, cluster 3, nnlayer 2, ParamGroup 1, nnscvi 1, lmtok 1), 46 COVERED ONLY BY A NATIVE CHECK, 172
  LANE BUT NO ARM, 64 EXEMPT; 829 + 66 + 46 + 172 + 64 = 1,177. References of the new tests are owed.

**The last 66 names, the audit of lane w699b, and a recount of LANE BUT NO ARM (lane w699c, 2026-12-22, branch
lane/w666-judged-answers; read, nothing compiled, generated or run).** All 66 names of the count above are judged: 0 left.

- The tests, `verify_lanes.d/`, each value worked by hand from the published definition (its note says which), each with an
  arm that makes it WRONG on the host and on a GPU. `->` names the arm in `tools/identity_lanes/coverage_sabotage.tsv`.
  - series 23 (`judged_series.json`): stl -> w699c-stl-ma-window; var -> w699c-var-design-swapped; garch ->
    w699c-garch-density-half-dropped; exponential-smoothing -> w699c-hw-forecast-phase; auto-arima ->
    w699c-arima-log-2pi-dropped; prophet-constant -> w699c-prophet-scale-dropped; pelt -> coverage-signal-pelt, -gpu;
    kalman-filter -> coverage-statespace-rts; extended-kalman-filter -> coverage-statespace-kf-update;
    unscented-kalman-filter -> coverage-statespace-sigma; particle-filter-linear-gauss (ParticleFilter, LinearGauss) ->
    coverage-seqmc-pf-linear; bearings-only -> coverage-seqmc-pf-wrap; wavelet-packet -> coverage-signal-dwt; real-sht ->
    coverage-fft-real-half; inverse-real-sht -> w699c-sht-inverse-conjugate; real-vector-sht, inverse-real-vector-sht ->
    coverage-fft-vsht-term; image-rescale -> w699c-image-gather-weight; register-affine -> coverage-medimg-metric-ms;
    demons-registration -> coverage-medimg-demons-speed; digest-nan-payload -> w699c-digest-nan-words. medimg.binary_closing
    was renamed ndimage.binary_closing, judged already by identity.fn-ndimage-binary-closing-bool, now ->
    coverage-medimg-erode-border.
  - nnmodels 16 (`judged_nnmodels.json`): arima -> w699c-arima-log-2pi-dropped; theta, auto-theta, optimized-theta,
    dynamic-theta, dynamic-optimized-theta -> w699c-theta-season-shifted; ets -> w699c-ets-level-plus-one; mlp-regressor,
    -classifier -> w699c-mlp-target-doubled; rnn-, gru-, lstm-regressor -> w699c-seq-mse-target-doubled; the three
    classifiers -> w699c-seq-ce-class-mirrored; cnn-classifier -> w699c-program-ce-class-mirrored.
  - nnlayer 2, nnsession 19, ParamGroup, SCVI (`judged_nnrest.json`): the nine Mamba and three transformer tests ->
    w699c-block-residual-gpu on a GPU and the four neural-host-* rows on the host; language-model ->
    w699c-lm-head-loss-divisor; unet -> fa-unet-step-concat-source; param-group -> coverage-autograd-pgseq_group_lr_gpu, _cpu;
    scvi -> w699c-scvi-log-library; generator (Random123's published vector) -> w699c-neural-rng-first-draw;
    rms-norm-backward -> w699c-rms-backward-branch-dropped; gradcheck -> the two p090n_gradcheck_half_step rows;
    user-model, user-objective -> coverage-usermodel-reduce; user-state-space -> vna-seqmc-user-logp; batch-source -> the two
    batch_source_read_ahead rows.
  - cluster 3 (`judged_cluster.json`) and lmtok 1 (`judged_lmtok.json`): paga -> w699c-paga-expected-n;
    polynomial-count-sketch -> w699c-pcs-gamma-not-rooted; skewed-chi2-sampler -> w699c-skewed-weights-pi;
    require-vocabulary -> w699c-vocabulary-check-inverted. The four recorded obstacles are lifted by three forms: a CSR
    attribute judged by its parts, attributes judged on a lane whose calls build the state first, a returned handle that
    is one of the lane's own makes kept for its after calls (core/verify_run.mojo, tools/ops/gen_member_schema.py).
- PRODUCT DEFECT FOUND AND FIXED: Prophet's fit ran the optimizer on a constant history; the reference does not
  (sequence/prophet.mojo and its three device forms). Bits change for constant series only.
- AUDIT OF LANE w699b. The kriging fix is right for every model this library fits: exponential, Gaussian, spherical and
  Matern lists read the full sill first, a dict reads 'sill' as full and 'psill' as partial, the pure nugget's list is its
  nugget; five tests (`identity.judged.ordinary-kriging.*`), arms w699c-kriging-sill-taken-as-partial and
  w699c-kriging-nugget-dropped. PyKrige's linear, power and hole-effect models are refused by name
  (geostat/door_run.mojo:116), so their list orders do not arise. The one-ulp arms of layer-norm, moe-block, sequential and
  embedding (GPU) are replaced by faults far above rounding. The tolerances of mixed-lm and mixed-glm are derived from the
  Nelder-Mead stopping rule (1e-3 and 1e-2 became 1e-5 and 1e-4).
- THE CLASS "LANE BUT NO ARM" WAS STALE. Later lanes (w644, w654) had armed most of its 172 names after this map was read,
  and the table did not say so. Recounted against coverage_sabotage.tsv: 124 are covered now: 77 whose tests judge a value
  and whose arm was there; 13 judged and given an arm here (bayes.rhat, ess, mcse; causal.trim_propensity;
  conformal.split_conformal_set, conformal_folds, cross_conformal_interval, conformalized_quantile_interval;
  medimg.compute_confusion_matrix_metric; johnson_lindenstrauss_min_dim; astro.propagate_orbits; optimize.solve_qp;
  pde.heat); the 14 splitters and ParameterGrid (`judged_split.json`, arm w699c-split-first-test-row-lost beside
  coverage-msel-take-first-row-sides); 9 whose own tests now state their answer (the two neighbour graphs, the two metric
  reports, array_reduce, array_astype, category_codes, intersect_names, long_frame); StochVol, MVLinearGauss,
  FeatureUnion, TransformedTargetRegressor, RegressorChain, OneVsOneClassifier; GradScaler (arm
  w699c-scaler-unscale-skipped), scorer_call, single_cell_plan and name_positions, judged by later tests.
- 44 of the 172 have an arm and NO judged answer: they enter ARMED, NOT JUDGED (none of them is one of the 66). 4 have
  neither: HierarchicalNormalModel, Gaussian, Independence, Autoregressive.
- Hand rows of lanes w695b and w696b: their arms are on lane/w695-verify-fails and lane/w694-smoke-fails, not on this
  branch, and arrive with those merges; every name they arm that has a row here is COVERED IN VERIFY already (RFE, RFECV,
  RandomizedSearchCV, DecisionTreeClassifier, IsolationForest, AgglomerativeClustering) except
  inspection.partial_dependence, which identity.judged.partial-dependence-one-column (arm w696b-lone-int-exact-dropped)
  covers at that merge. adapters.single_cell.run (arm formats-run-item-swapped, judged by
  identity.single-cell-run.neighbors) is a public name newer than this table's 1,177 and has no row.
- THE COUNT NOW (1,177 names, the 14th TAB field of the data rows): 1,019 COVERED IN VERIFY, 44 ARMED, NOT JUDGED, 46
  COVERED ONLY BY A NATIVE CHECK, 4 LANE BUT NO ARM, 64 EXEMPT; 1,019 + 44 + 46 + 4 + 64 = 1,177. References of the new
  tests are owed, and no arm of this lane has been run.

### Lane w699d (2026-12-22): the last 44, the 4 with no arm, the 46 a native check alone held

Every expected value below is worked by hand from the published definition (each test's note or case holds the
arithmetic). Name -> the test that judges it -> the arm that makes it WRONG or REFUSED (rows of
tools/identity_lanes/coverage_sabotage.tsv). "Own test" is the function's own, its answer stated in
capi/tests/function_conformance_*.json.

- decomposition: k_means, dict_learning_online, non_negative_factorization, locally_linear_embedding, smacof: own test ->
  w699d-forms-words; dbscan, ward_tree, linkage_tree, dict_learning: own test -> coverage-decomp-forms-admission-words;
  affinity_propagation: identity.judged.affinity-propagation-fn -> w699d-forms-words; spectral_clustering:
  identity.judged.spectral-clustering-fn -> coverage-decomp-forms-admission-words; diffusion_pseudotime:
  identity.judged.diffusion-pseudotime -> coverage-manifold-dpt-root-next; MDS: identity.judged.mds ->
  w699d-mds-metric-dropped; ClassicalMDS: identity.judged.classical-mds -> coverage-decomp-mds-seed-cmds-scale;
  lowbit.Int8Weight: own test -> coverage-lowbit-weight-shape-swapped.
- meta: ColumnTransformer: identity.column-transformer.passthrough-remainder -> coverage-meta-union-offset-overlap;
  HalvingGridSearchCV, HalvingRandomSearchCV: identity.judged.halving-grid-search-cv, .halving-random-search-cv ->
  coverage-msel-halving-top-k-worst; ClassifierChain: identity.judged.classifier-chain -> coverage-meta-chain-copy-short;
  LearningRateTable: identity.judged.learning-rate-table -> coverage-training-cross-rate-offset; BatchFeed:
  identity.judged.batch-feed -> w699d-batch-feed-copy-short; Coordinator, Worker (GPU only):
  identity.judged.coordinator-and-worker -> w699d-worker-loss-divisor.
- the loaders: LanguageModelTrainer.load, from_checkpoint_binary: identity.judged.language-model-trainer-restored,
  -restored-binary -> coverage-lm-restore-first-moment-lost; Sequential.load of an inference file and of a whole
  training state (from_checkpoint before lane w685): identity.judged.sequential-load, .sequential-load-training-state -> coverage-nn-checkpoint-put-floats-short; SCVI.load: identity.judged.scvi-load ->
  coverage-nn-scvi-load-vector-shifted; Embedding.from_pretrained: identity.cover2.embedding.from-pretrained ->
  w699c-embedding-gather-plus-one-gpu, coverage-nn-embedding-from-pretrained-cpu; importers.onnx.read, GraphIR:
  identity.cover2.onnx-read.import -> w699d-onnx-initializer-halved; exporters.onnx.write:
  identity.onnx-ext.forest.write-load -> coverage-core-onnx-ml-nodes-values-shift.
- metricsfn: PermutationMethod, MonteCarloMethod: identity.judged.permutation-method, .monte-carlo-method ->
  coverage-stats-resample-count-short; permutation_importance: identity.judged.permutation-importance ->
  coverage-inspection-mean-and-grid; partial_dependence: identity.judged.partial-dependence-one-column ->
  w696b-lone-int-exact-dropped; power_transform: own test -> coverage-prep-forms-dispatch.
- the rest: MultiTaskElasticNetCV: identity.judged.multi-task-elastic-net-cv -> coverage-linear-mt-grid-last-task;
  HistGradientBoostingRegressor: identity.judged.hist-gb-regressor -> w688-gbdt-predict-bias-dropped; MinMaxKernel:
  identity.judged.gp-minmax-kernel -> coverage-gp-minmax-last-feature; ModelPlan: identity.judged.model-plan ->
  coverage-lm-checkpoint-names-last-layer; models.catalog: own test -> coverage-lm-catalog-whole-document;
  parameter_registry: own test -> coverage-lm-registry-offset; multitaper_jackknife: own test ->
  coverage-signal-mt-jackknife-mean, -device.
- the 4 with no arm: Gaussian, Independence: identity.judged.gee-gaussian-independence -> coverage-mixed-gee-naive;
  Autoregressive: identity.judged.gee-autoregressive -> coverage-mixed-gee-alpha, -ar1-interior; HierarchicalNormalModel:
  identity.judged.hierarchical-normal-model -> w699d-hier-half-dropped.
- THE CLASS "COVERED ONLY BY A NATIVE CHECK" WAS STALE: lanes w644, w644a and w654b had given all of its 46 names but
  manifold.trustworthiness a verify arm after this map was read.
  - 22 had a stated answer and an arm that moves it: ecg.compare_annotations, calc_rr, calc_mean_hr
    (identity.fn-ecg-calc-mean-hr-intervals), hrv_time_domain; survival.to_long_format, concordance_index_time_varying;
    covariance.empirical_covariance, shrunk_covariance, ledoit_wolf, ledoit_wolf_shrinkage, log_likelihood;
    portfolio.min_cvar, cvar_efficient_return, cvar_efficient_risk, cvar_efficient_frontier; signal.coherence_multitaper,
    covariances, lombscargle, lombscargle_model, lombscargle_false_alarm_probability; special.stdtrit; and
    trustworthiness, whose own test (an embedding equal to the data) no rank fault can move:
    identity.judged.trustworthiness-intruders -> w699d-trust-rank-cpu, -gpu.
  - 24 only compared digests. Own test now states the answer: ecg.pan_tompkins_detect, correct_peaks ->
    coverage-ecg-empty-beats-and-up-peaks; survival.add_covariate_to_timeline -> coverage-survival-tv-timeline-stop,
    -delay-gpu; schoenfeld_residuals -> coverage-survival-tv-schoenfeld-events-gpu, w699d-schoenfeld-events-cpu;
    proportional_hazard_test -> coverage-survival-ph-finish-numerator-word; survival_along_path ->
    coverage-survival-tv-path-increment, -last-gpu; cox_elastic_net_path -> coverage-survival-cox-path-threshold,
    -scale-gpu; signal.csd_array_multitaper -> coverage-signal-mt-csd-real-sign, -cross-csd-device-real;
    tfr_array_multitaper -> coverage-signal-mt-tfr-conv-shift, -cross-tfr-device-decim; psd_array_multitaper ->
    coverage-signal-mt-fixed-power-taper, -mt-power-device-kk; multitaper_ftest -> coverage-signal-mt-ftest-dof,
    -device-kk; models.plan_for -> coverage-lm3-plan-head-dim. The existing test states it:
    stats.ttest_confidence_interval (identity.cover2.stats-ttest-confidence-interval) -> coverage-stats-t-ppf-dof;
    adapters.medimage.read_image (identity.cover2.medimage.read-image) -> coverage-medimg-nifti-scl-inter. A new test:
    EmpiricalCovariance, ShrunkCovariance, LedoitWolf, OAS (identity.judged.empirical-covariance, .shrunk-covariance,
    .ledoit-wolf, .oas) -> the four coverage-covariance-* rows; CoxTimeVaryingFitter (identity.judged.cox-time-varying) ->
    coverage-survival-tv-concordance-half, -sum-gpu; ComBat (identity.judged.combat) -> coverage-combat-delta-ddof,
    -grand-rows-gpu; CSP, SPoC, Xdawn (identity.judged.csp, .spoc, .xdawn) -> coverage-signal-csp-gram-first-sample,
    -device; CausalLMState (identity.judged.causal-lm-state) -> w699d-causal-state-counter.
- KRIGING: PyKrige's linear, power and hole-effect models are served now (geostat/items.mojo, "MODELS WITHOUT A COVARIANCE"),
  so the note of lane w699c above no longer holds; judged by identity.judged.ordinary-kriging.linear-list,
  .linear-dict-local, .power-dict, .power-list-local, .hole-effect-list and identity.judged.variogram-model.power,
  .hole-effect, .linear-fit, .power-fit; arms w699d-unbounded-pair-halved, -power-exponent, -hole-effect-range,
  -linear-fit-free.
- identity.judged.mixed-glm: its tolerances are one stated bound on the score equations (derived by lane w699e from the
  search's own stopping rule), no longer an allowance of steps; identity.judged.mixed-glm-start judges the Laplace likelihood before any search, to 1e-9.
- THE COUNT NOW (1,177 names, the 14th TAB field of the data rows): 1,113 COVERED IN VERIFY, 0 ARMED, NOT JUDGED, 0 COVERED
  ONLY BY A NATIVE CHECK, 0 LANE BUT NO ARM, 0 NO LANE, 64 EXEMPT; 1,113 + 64 = 1,177 (1,019 + 44 + 4 + 46 = 1,113).
  References of the new and changed tests are owed; no arm and no test of this lane has been run.

### Lane w699e (2026-12-22): audit of the tests of lanes w699c and w699d

Read and worked by hand; nothing was compiled or run. Ledger: 46 native-only names, the kriging, diffusion map and mixed
GLM tests, and 35 others across units (~/mojolearn-evidence/w699e/audit.tsv).

- FOUR JUDGED TESTS THEIR ARM COULD NOT MOVE, rewritten: ecg.calc_rr states the intervals; ecg.compare_annotations the two
  ratios (2/3 each); survival.survival_along_path the last time of the baseline (the device arm moved nothing before);
  signal.coherence_multitaper is judged by identity.judged.coherence-multitaper on two different channels (the coherence
  of two equal ones is 1 whatever the CPU arm does).
- KRIGING WITH THE HOLE-EFFECT MODEL in two and three dimensions, whose covariance matrix is not positive definite, is
  solved as PyKrige solves it (the bordered system, LU with row pivoting; global and moving window, every column); it was
  refused. Judged by identity.judged.ordinary-kriging.hole-effect-indefinite, .hole-effect-indefinite-local,
  identity.judged.universal-kriging.hole-effect-indefinite and identity.judged.simple-kriging.hole-effect; arms
  w699e-system-multiplier-dropped and w699d-hole-effect-range.
- DiffusionMap keeps the eigenvalues of largest MAGNITUDE, listed in decreasing order, as Scanpy does (it kept the
  largest). Judged by identity.judged.diffusion-map.largest-magnitude (Lanczos) and .largest-magnitude-direct (dense); arm
  w699e-diffmap-largest-value.
- identity.judged.mixed-glm's bound is derived from the search's stopping rule; identity.judged.variogram-model.power-fit's
  three lags force its three parameters; the one-taper weight of signal.tfr_array_multitaper is derived in its case.
- THE COUNT COLUMNS 5 TO 11 of the 100 rows of lane w699d and of VariogramModel, the four krigings, MixedGLM, DiffusionMap
  and DecisionTreeClassifier are counted again from verify_coverage.tsv, verify_lanes.d, the function cases and
  coverage_sabotage.tsv, each new arm by name; columns 12 and 13 (native arms) did not change. The rows whose verdict the
  lanes w600 to w699c changed keep the counts read at ae17506376: their last column and the sections above name their tests
  and arms.
- THE COUNT NOW (1,177 names, the 14th TAB field of the data rows, read again): 1,113 COVERED IN VERIFY, 64 EXEMPT, no other
  verdict; 1,113 + 64 = 1,177. References of the new and changed tests are owed; no arm and no test has been run.

### Lane w716 (2026-12-22): the names the neural-network branch and its neighbours added

The public list grew after ae17506376: 144 names new, 23 gone (16 of them renamed), 1,177 - 23 + 144 = 1,298. 58 of the new
names were executed by no verify test (56 layer declarations of `mojolearn.nn`, LambdaLR, MultiplicativeLR). Written and
worked by hand; nothing was compiled or run.

- THE 56 DECLARATIONS: one test each, `identity.judged.nn-<name>`, in `verify_lanes.d/judged_nn_declarations_activations.json`
  (24 of them), `_spatial.json` (21) and `_sequence.json` (11): a Sequential made from the declaration, its weights given by
  load_state_dict, forward, the whole `output` stated from PyTorch's definition. Arms: the existing arm rows of each
  layer's body (one patch a column) now name its test; w716-activation-input-negated is new (Sigmoid, Tanh).
- LambdaLR, MultiplicativeLR: `identity.schedule-object.lambda-refused` and `.multiplicative-refused` state the refusal of the
  call in its own words (which name the closed-form schedules), then step the ExponentialLR they point to. Arm
  w716-function-schedule-accepted (the refusal gone).
- EXECUTED BUT NOT JUDGED BY A VALUE, closed too: LazyLinear, Softmax, LazyConv2d, GELU, LSTM, InstanceNorm2d (the same three
  files); CrossEntropyLoss, BCEWithLogitsLoss, NLLLoss, TokenCrossEntropyLoss, KLDivLoss, CTCLoss, DiceLoss, DiceCELoss,
  BCELoss, PoissonNLLLoss, SoftMarginLoss, MultiLabelSoftMarginLoss, HingeEmbeddingLoss, MultiMarginLoss
  (`verify_lanes.d/judged_nn_losses.json`); adapters.h5ad.write_h5ad, adapters.h5ad.read_h5ad and adapters.medimage.read_mask
  (an expected value on their own tests). Arms w716-loss-reduction-dropped, w716-token-loss-doubled, w716-softmax-halved,
  w716-decl-word-dropped.
- JUDGED BUT WITHOUT AN ARM IN THE TABLE, closed too: HuberLoss, SmoothL1Loss (w716-loss-scalar-dropped),
  ReduceLROnPlateau (w716-plateau-factor-ignored), SequentialLR (named in w701-schedule-epoch-skipped), MSELoss and
  L1Loss (named in w716-loss-reduction-dropped).
- A PRODUCT DEFECT these tests met: a Sequential whose only parameters are in a layer other than Linear (a convolution, a
  GRU, an attention, a norm) was refused; it is served now (autograd/model.mojo parse_model, parse_model_v2).
- THE TSV: the 16 renamed names keep their row under the new name (its lane and line columns keep the old spelling); 7 rows of
  removed names are deleted (four of them exempt); adapters.h5ad.read_h5ad and adapters.medimage.read_mask are no longer
  exempt; 128 rows are added at its end.
- THE COUNT NOW (1,298 names, 560 estimators and 738 functions; the 14th TAB field of the data rows): 1,240 COVERED IN VERIFY,
  58 EXEMPT, no other verdict; 1,240 + 58 = 1,298. The name column equals that of `src/core/verify_coverage.tsv`. References
  of the new and changed tests are owed; no arm and no test has been run.
- LANE w716a (2026-12-22), the audit: the 58 answers and the 14 loss answers worked by hand again, none wrong. A Sequential
  without any parameter runs forward, and AdaptiveAvgPool1d in one takes any output size: four tests
  (`identity.judged.nn-adaptive-avg-pool1d-5-to-2` and `-5-to-3`, `identity.sequential-refusals.no-parameters`,
  `identity.sequential-modes.eval-forward-float64`), arms w716a-parameterless-unseen and w716a-eval-ignored. ELEVEN OLDER
  TESTS whose tampered word did not move their answer have data on which it does (conv1d, conv2d, conv3d, the four pools and
  the two adaptive pools of `judged_nnlayer.json`, moe-block, sequential): a first word of 4096 cancelled to a small answer,
  or a first word that is its window's largest. In the TSV, columns 5 and 6 of the added rows are counted again (Linear 57
  tests, 56 judged; Flatten 43 and 40); columns 7 to 11 name one judged test and its own arms, for the reason stated
  above those rows.

### Lane w718 (2026-12-22): the arms and the names of the joined lanes (w705 to w714a)

The seven audited branches joined on 2026-12-22 added 92 arms to `coverage_sabotage.tsv` that no row of the TSV named, and 67
public names. Read, not run.

- THE 67 NAMES: `CompoundKernel` and the eleven summary methods (mean, var, std, median, support, interval, stats, moment,
  entropy, expect, rvs) of the six distributions stats.norm, .t, .chi2, .f, .beta and .gamma. Each has a verify test that states
  an answer worked by hand and an arm that moves it; 67 rows are added at the TSV's end. CompoundKernel's test read the
  attribute `theta` and stated its values in its note only: it states them now, and a verify test that reads an attribute
  judges what it states (`core/verify_run.mojo` `_attribute_digest`).
- THE COUNT NOW (1,365 names, 561 estimators and 804 functions; the 14th TAB field of the data rows): 1,307 COVERED IN VERIFY,
  58 EXEMPT, no other verdict; 1,307 + 58 = 1,365. `src/core/verify_coverage.tsv` holds the 67 names once the generators have
  run. `coverage_sabotage.tsv` holds 2,511 arms; 8 of them reach no verify test (OPEN_WORK C.1). References are owed; no arm
  and no test has been run.
- THE 92 ARMS, each with the public names whose verify test must fail under it (the tests: column 5 of the arm's row in
  `coverage_sabotage.tsv`). The TSV's older rows keep their counts, which do not include these arms.

| arm | public names |
| --- | --- |
| c-seed-none-model-entropy | LSTMRegressor, CNNClassifier, MLPClassifier, Conv2d, Conv1d, BasicBlock, Dropout2d, GCNConv, SAGEConv, MoEBlock, Embedding, nn.init.uniform_, nn.init.sparse_, nn.init.kaiming_uniform_ |
| w705-cd-options-not-loaded | Lasso |
| w705-csgraph-laplacian-csr-order | sparse.csgraph.laplacian |
| w705-ets-stored-stride | ETS |
| w705-kalman-update-first-step | KalmanFilter |
| w705-kmeans-refit-next-seed | KMeans |
| w705-ransac-infinite-stop | RANSACRegressor |
| w705-ridge-cv-one-alpha-unscored | RidgeCV, RidgeClassifierCV |
| w705-ridge-cv-results-alpha | RidgeCV, RidgeClassifierCV |
| w705b-cd-selection-ignored | Lasso, LassoCV |
| w705b-dist-entropy | stats.{norm, t, chi2, f, beta, gamma}.entropy |
| w705b-dist-expect-partial | stats.{norm, t, chi2, f, beta, gamma}.expect |
| w705b-dist-moment-step | stats.{norm, t, chi2, f, beta, gamma}.moment, stats.{chi2, f, beta, gamma}.mean |
| w705b-dist-quantile-words | stats.{norm, t, chi2, f, beta, gamma}.{median, support, interval} |
| w705b-dist-rvs-words | stats.{norm, t, chi2, f, beta, gamma}.rvs |
| w705b-dist-spread | stats.{norm, t}.mean, stats.{norm, t, chi2, f, beta, gamma}.{var, std, stats} |
| w705b-ets-damped-power | ETS |
| w705b-ets-tail-season | ETS |
| w705b-matmul-stack-a-fixed | linalg.matmul |
| w705b-ntt-inverse-root | signal.convolve |
| w705b-ntt-sign-dropped | signal.convolve |
| w706-gb-min-decrease-ignored | GradientBoostingRegressor |
| w706-gpc-warm-start-device | GaussianProcessClassifier |
| w706-gpc-warm-start-host | GaussianProcessClassifier |
| w706-lars-jitter | Lars |
| w706-logcv-average-dropped | LogisticRegressionCV |
| w706-quantile-maxiter-ignored | QuantileRegressor |
| w707-et-mono-check | ExtraTreesRegressor |
| w707-gb-bag-bound | GradientBoostingRegressor |
| w707-gb-ccp-ignored | GradientBoostingRegressor, GradientBoostingClassifier |
| w707-warm-start-from-scratch | GradientBoostingRegressor, GradientBoostingClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier |
| w707a-class-interaction-dropped | HistGradientBoostingClassifier |
| w707a-class-min-leaf-dropped | GradientBoostingClassifier |
| w707a-forest-oob-draws | RandomForestRegressor, RandomForestClassifier, ExtraTreesRegressor |
| w707a-gb-leaf-fraction-total | GradientBoostingRegressor |
| w707a-hgb-class-shrink | HistGradientBoostingClassifier |
| w707a-iforest-tree-start | IsolationForest |
| w707a-kept-class-columns | GradientBoostingClassifier |
| w707a-mono-value-unclipped | DecisionTreeRegressor |
| w707a-oob-in-bag-scored | RandomForestRegressor, ExtraTreesRegressor |
| w707a-path-step-zero | DecisionTreeRegressor, DecisionTreeClassifier |
| w707a-permutation-dropped | inspection.permutation_importance |
| w707a-poisson-log-dropped | DecisionTreeRegressor |
| w707a-recursion-even-shares | inspection.partial_dependence (over a DecisionTreeRegressor, a RandomForestRegressor and the four gradient boosting estimators) |
| w707a-recursion-trees-summed | inspection.partial_dependence (RandomForestRegressor) |
| w707a-shared-leaf-weights-even | inspection.partial_dependence (GradientBoostingClassifier) |
| w707b-class-starts-zero | GradientBoostingClassifier, HistGradientBoostingClassifier |
| w707b-oob-last-class-dropped | GradientBoostingClassifier |
| w707b-poisson-start-zero | HistGradientBoostingRegressor |
| w707b-root-rows-unchecked | GradientBoostingClassifier |
| w707b-undrawn-rows-counted | GradientBoostingRegressor, GradientBoosting |
| w707c-draws-by-weight | GradientBoosting |
| w708-gpc-gradient-mode-held | GaussianProcessClassifier |
| w708-gpc-theta-ignored | GaussianProcessClassifier |
| w708-gpr-prior-one-target | GaussianProcessRegressor |
| w708-logcv-new-layout-order | LogisticRegressionCV |
| w708-ridge-cv-targets-one-line | RidgeCV |
| w708-ridge-cv-targets-swapped | RidgeCV |
| w708-ridge-positive-clipped | Ridge, RidgeClassifier |
| w708a-clone-kernel-kept | GaussianProcessRegressor, GaussianProcessClassifier |
| w708a-gpc-modes-cold | GaussianProcessClassifier |
| w708a-gpr-targets-one-scale | GaussianProcessRegressor |
| w708a-ridge-cv-scoring-ignored | RidgeCV, RidgeClassifierCV |
| w708a-ridge-positive-ignored | Ridge |
| w708b-compound-kernels-reversed | CompoundKernel |
| w708b-one-column-y-as-vector | RidgeCV, Ridge |
| w708b-weighted-hits-all | RidgeClassifierCV |
| w708c-first-class-decision-kept | RidgeClassifierCV |
| w708c-intercept-zero-per-target | Ridge, RidgeClassifier, RidgeClassifierCV |
| w708c-label-one-unset | RidgeClassifierCV, Pipeline, MultiOutputClassifier |
| w708c-loo-first-alpha | RidgeClassifierCV, RidgeCV |
| w708c-scorer-codes-unmapped | RidgeClassifierCV |
| w708c-two-class-loo-constant | RidgeClassifierCV |
| w709-dbscan-rows-unmoved | DBSCAN |
| w709-lobpcg-first-pass | SpectralEmbedding, SpectralClustering |
| w709-metric-params-power | NearestNeighbors |
| w709-metric-space-factor | NearestNeighbors, RadiusNeighborsRegressor, RadiusNeighborsClassifier |
| w709-metric-space-matrix | KNeighborsRegressor, KNeighborsClassifier |
| w709-spectral-signs | SpectralEmbedding, SpectralClustering |
| w709a-dbscan-power | DBSCAN |
| w710-gbdt-seed-none-entropy | GradientBoostingRegressor |
| w710-random-state-none-entropy | KMeans, MiniBatchKMeans, RandomForestClassifier, ExtraTreesRegressor, IsolationForest, SGDClassifier, GaussianRandomProjection, FastICA, RBFSampler, Nystroem, CategoricalHMM |
| w710-rsf-seed-none-entropy | RandomSurvivalForest |
| w710-seed-none-sampler-entropy | KernelDensity, GaussianMixture, BayesianGaussianMixture, RandomStream, Sobol, Halton, stats.bootstrap, stats.norm.rvs, stats.permutation_test, inspection.permutation_importance |
| w710-seed-none-search-entropy | RandomizedSearchCV |
| w710a-default-stream-stands-still | nn.init.uniform_, nn.init.sparse_, nn.init.kaiming_uniform_, Conv2d, Conv1d, BasicBlock, Dropout2d, GCNConv, SAGEConv, MoEBlock, Embedding |
| w711-codes-base-ignored | SingleCellData |
| w711-codes-out-base-ignored | SingleCellData |
| w711-transpose-ignored | SingleCellData |
| w712-described-names-shift | VotingRegressor |
| w714-session-draws-stand-still | Session |
| w714a-load-state-forgets-draws | Session |
