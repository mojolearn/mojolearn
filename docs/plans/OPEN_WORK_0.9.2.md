# Open work for 0.9.2: everything that is waiting, in one place (started 2026-12-22)

Andrew, 2026-12-22: "if there are other things important that you are waiting on doing please add those to a
planning document as well". This is the one list. It is kept current: an item leaves only when it is done (with the
commit) or Andrew retires it (with his words). Each line says where the detail is. Nothing here is a release date:
Andrew says when to release, and the order is depth before expansion ("absolutely would not rush 0.9.2").
The running record of each session is outside the repo (`~/mojolearn-evidence/HANDOFF_*.md`,
`~/mojolearn-evidence/briefs-20261221/FOLLOWUPS.md`); what matters from them is copied here.

## Status on 2026-12-28 (lane w986: every line read against the code at e97b161198)

This block and the "SWEPT" block under each heading are the state; where older text below them disagrees, they win.

- **"Not compiled, not run" is out of date for everything merged before 93047bca7d.** There every library compiled for the host
  (79 of 79), the kernel-holding units for Metal, and round r51 ran on the CPU: 996 of 1,000 checks passed, native 991 of
  994, the C adapter's cases with 33 failing lines. The fixes for those (lanes w978, w979, w980 and audits) are merged and
  not yet run. NOTHING of this wave has run on a GPU.
- **Read again on 2026-12-28 at f8786100f4, sixty-two lanes merged (audit w986a).** Of the 67 rows that stood here 54 are done in the
  sources and three more in part, each with its verify test or its file and line in `~/mojolearn-evidence/w986a/STATE.tsv`. Done
  means written, audited and merged; the wave since 93047bca7d is not compiled. What is open is the table; each row has a brief
  ready to start, `~/mojolearn-evidence/w986a/lanes/<name>.md`. The rows marked new come from a sweep of every refusal text, in the schema
  and in the code: capabilities that the references serve and no table held. What waits for Andrew, with proposed wordings: `WAITS.md` beside it.
- **The rows that lanes w1027 to w1084 closed are out of the table** (read against the sources on 2026-12-28 by lane w1085, with
  one hundred and twenty-four lanes merged): written, audited and merged, not compiled and not run. Their first compile and runs are section A's.

| Open work | Where below | Owner or brief |
|---|---|---|
| a session's y read on the device by the supervised fits that still take it on the host. DONE (lane w1090, audit w1090b; written, not compiled, not run): LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression, LinearSVC, LinearSVR, the naive Bayes kinds, the discriminants, KNeighborsClassifier, KNeighborsRegressor, a Pipeline's end, a merge tree's sparse connectivity, the one-program ridge. DONE BY LANE w1090c (written, not compiled, not run): sample_weight lent as y is (MEMBER_DEVICE_W_FIT; `src/core/dlpack_in.mojo` `own_lend_weights`, admitted on the device in the host admission's words, `src/core/member_handed_y.mojo` `handed_weights`) and read in a slot by LogisticRegression, LinearSVC, LinearSVR, LinearRegression, Ridge and the SGD kinds whose fit takes weights; class weights made into row weights from the device codes by one launch (LogisticRegression, LinearSVC: `src/core/member_class_weight_there.mojo`); LinearRegression and Ridge with a row weight and with several targets (the weighted Ridge block laid out on the device, the weighted preparation's scratch in slots); SGD's target block laid out on the device. DONE BY LANE w1090d and its audit w1090da (written, not compiled, not run): the gradient and histogram boostings and the booster, a class weight and a starting estimator included; DART; the random forests, decision trees and extra trees, a class weight, several numeric targets and criterion='absolute_error' included; the two radius estimators by brute force; QNRegressor; LINEAR_EXT; PLS. DONE BY LANE w1090f (written, not compiled, not run): every x_linear kind (`src/x_linear/xlinear_member.mojo` `_there`, `src/x_linear/fit_words.mojo`), SVC, NuSVC, SVR and NuSVR (`src/svm/kernel_svm_member.mojo` `_fit_svc`, `_fit_svr`: labels, bounds, each pair's rows and each Platt fold's rows and decisions; a nu problem's start `src/svm/impl/nu_start_device.mojo`; audit w1090fa) and KernelRidge (`src/kernel_methods/kernel_ridge_member.mojo` `_fit`, its rows kept in its own resident fit) read y and the sample weights in slots; what those three still bring home: the labels of a stratified splitter OBJECT given to an x_linear cv (`xlinear_member.mojo` `_split_labels`: its plan is drawn on the host, `src/model_selection/msel_split_spec_run.mojo` `msel_spec_sides`; what it needs is `~/mojolearn-evidence/w1090/f_needs_from_e.txt` item 3). STILL ON THE HOST before lanes w1090e and w1090f, each with the line that reads it there and why: (1) the three named Ridge solvers and LinearRegression's several targets, which read host words (`src/glm/linear_member.mojo` `_fit_whole`, `src/glm/ridge_named_run.mojo`); (2) an SGD fit with early_stopping, whose split is drawn on the host from the class codes (`src/x_linear/sgd_member.mojo` `_validation_order`, `src/model_selection/holdout_split.mojo`); (3) X from the slot, y on the host: the x_linear family (`src/x_linear/xlinear_member.mojo:768`: each program uploads y from a host address, and a weighted fit joins y and the weights on the host), the kernel SVMs (`src/svm/kernel_svm_member.mojo:796`: the class-weight table and the solver's float32 labels are made on the host from the codes), boosting with early stopping (`src/gbdt/gbdt_member.mojo` `_fit`: the held-out rows are drawn on the host class by class, `src/model_selection/holdout_split.mojo`, and the learner and a scorer read them from host words), the forests' several LABEL columns (`src/ensemble/forest_member_run.mojo` `_fit_handed`: the device coder codes one column), a DecisionTreeRegressor's several targets (`src/core/member_host_door.mojo` `_y_wide` does not name its family, which reads them), a search's folds (`src/core/member_set_run.mojo:400` `member_slot_drawn` gathers X alone; a fold's codes may miss a class, which a y in a slot may not: `src/core/member_abi.mojo` MEMBER_DEVICE_Y_FIT); (4) X and y on the host: KernelRidge (`src/kernel_methods/kernel_ridge_member.mojo:339`), the booster's FeatureFreq and OrderedRMSE kinds (`src/gbdt/gbdt_member.mojo` `_fit_feature_freq`, `_fit_ordered`: the fit runs on the device the caller asked for, but X is laid out by columns and checked on the host, and the ordered fold plan is made of host rows, `src/gbdt/mojolearn_gbdt_run.mojo` `gbdt_fit_ordered_rmse_run`), RANSACRegressor over a regressor of its own (`src/x_linear/linext_member.mojo` `_ransac_nested`: each trial's rows are gathered on the host, and the consensus rows are part of the saved state, on which a loaded model fits its regressor again), a k-NN or radius estimator searched by a kd or a ball tree (`src/cluster/neighbors_member.mojo` `_search_tree`: the tree is built of host rows); (5) an Apple library's session lent the supervised fits nothing: DONE by lane w1132 for every family and operation (written, not compiled, not run: `src/capi/mojolearn_core_capi.mojo` `_member_reads_inside` asks the state's own bits on every vendor; what still comes home is `~/mojolearn-evidence/w1132/residency.tsv`, verdict HOME). DONE BY LANE w1090e (written, not compiled, not run), which closes of the list above: a search's folds (GridSearchCV, RandomizedSearchCV and the halving searches over one estimator's kinds or Pipelines, split by their int cv: the folds written from the codes in their slot, `src/xtrees/folds_device.mojo`; each fold's targets and each scored side's gathered on the device once, a fold's classes counted and coded there, the scorers' programs reading the slots, `src/model_selection/msel_search_run.mojo` y IN A HAND-OFF SLOT, `src/ensemble/ensemble_member.mojo` `_search_y_there`); (2) SGD's early_stopping (`_holdout_there`: the draw reads no label, the classes are counted and the held-out rows found on the device); a DecisionTreeRegressor's, RidgeCV's and KernelRidge's several targets (`_y_wide`); the x_linear CV kinds under folds or a splitter of the rows alone (`_y_stays`); one rule for the words of a non-finite y (`src/core/member_handed_y.mojo` `handed_y_words`); (5) the Apple clause for a supervised fit (the whole clause is gone since lane w1132). AUDIT w1090g of lane w1090e (written, not compiled, not run): until it no session lent a search its y at all (the C door held back every state admitted again at its fit, the search's admission read the labels at a host address, and the cluster entry its device scoring needs was set for a label-pair scorer alone); now the door asks the search (`src/capi/mojolearn_core_capi.mojo` `_member_reads_inside`), the admission codes a classifier's labels where they lie (`src/model_selection/meta_admit_search.mojo` `_fit_labels_there`), and the search answers from its candidates' masks with no state made to ask (`src/ensemble/ensemble_member.mojo` `_search_y_lent`, `_search_y_stays`, which replace `_search_y_there`); added: scoring None over a regressor (the class's own R^2 beside the targets in their slot), the caller's folds and a splitter of the rows alone; a composition's non-finite targets take the host y's path. STILL ON THE HOST after the audit, each with its line and why: the three named Ridge solvers (`src/glm/ridge_named_run.mojo:196`: they read X itself as host words: the kit's borrowed matrices, the sparse.linalg solve entry's addresses and LF_PREP's host outputs; y comes home beside an X that does); a search given sample weights brings the weights home, once a fit (`src/ensemble/ensemble_member.mojo` `_fit_check` takes host weights; `src/model_selection/msel_search_run.mojo` `side_w` gathers each side's on the host for the fits and the scorers); a classifier search over Pipelines (`meta_admit_search.mojo` `_search_admit`, `leaf_base`: a meta-estimator base's admission hands y's words on to the admissions below it); a search scored by a Pipeline's own SCORE (`_search_y_stays`: that SCORE reads y at a host address); a search with a STRATIFYING splitter object, and the x_linear CV kinds' (`_search_y_lent`; `msel_split_spec_run.mojo` `msel_spec_sides` draws the plan from host codes: a launch that deals the rows of each class is not written); the cross-validation tools, the permutation test and the threshold tuner (their y is a function's array, `src/model_selection/msel_cv_entry.mojo`, and their carrier's folds are the caller's, `ensemble_member.mojo` `unscored`); a search over a frozen classifier, a self-training estimator or below another meta-estimator that places its codes (`_search_y_lent`: those passes read host codes); the forests' several LABEL columns (`src/ensemble/forest_member_run.mojo` `_fit_handed`). LANE w1090h (2026-12-29; written, not compiled, not run) TOOK FROM THAT LIST: Ridge's and RidgeClassifier's solver='svd' and 'sparse_cg' read X, y and the weights in their slots (`src/glm/ridge_named_run.mojo` `ridge_named_there`; 'lsqr', and 'svd' on a table with no device SVD, come home and say so in fit notice 72); a search's sample weights stay in their slot (`_search_w_stays`; a fold's and a side's are gathered there); a search under a stratifying splitter object, and the x_linear CV kinds', read the labels where they lie (`msel_spec_sides` with a slot's word; StratifiedShuffleSplit and StratifiedGroupKFold draw their plan from a per-class row listing that a program brings home: n row numbers, no label); a classifier search over Pipelines, scored by named scorers or by the Pipeline's own score where its last step is one estimator's kind (`_pipe_scores_plain`); a search over a FrozenEstimator whose classes are y's; cross_val_score, cross_validate, cross_val_predict, validation_curve and learning_curve are lent X and y (`src/core/schema/functions/model_selection_cv.json` "device_read"; `msel_cv_entry.mojo` `_carrier_fit_sized`). STILL ON THE HOST after lane w1090h, each with its line and why: the forests' several LABEL columns (`src/ensemble/forest_member_run.mojo` `_fit_handed`, `src/core/member_host_door.mojo` `_y_stays`: untouched; the door must code each column where it lies and the multi-output passes read that slot); permutation_test_score (`msel_cv_entry.mojo` `_permutation_test_score`: its permuted targets are gathered from host words, `msel_search_run_targets`); learning_curve's y over a classifier's int cv or a stratifying splitter, and both arrays of an incremental curve (`_learning_curve`: its folds are drawn before its carrier has a slot); TunedThresholdClassifierCV and FixedThresholdClassifier (untouched); a search whose candidate reads the label -1 as no label, a search told its codes, a frozen classifier that never saw one of y's classes (`_search_y_stays`, `_search_admit`: ONE missing launch, int32 codes mapped through a small table into a slot, and a class count that takes -1). LANE w1090i (2026-12-29; written, not compiled, not run) TOOK THAT LIST: the map launch (`src/x_prep/fit_words_device.mojo` `codes_mapped_device`) and with it the label -1, told codes and a frozen classifier with an unseen class (`src/model_selection/msel_search_run.mojo` `_fold_targets_there`, `src/ensemble/ensemble_member.mojo` `_codes_there`), LabelPropagation and LabelSpreading themselves (`src/cluster/xneighbors_member.mojo` `_lp_fit_bits`); permutation_test_score (each permuted target one row gather of y's slot, `msel_search_run_targets`); learning_curve's and its stratified folds (`src/model_selection/msel_cv_entry.mojo` `_folds_there`), its incremental steps' X for the SGD kinds (`_partial_x_there`); FixedThresholdClassifier's X and y and TunedThresholdClassifierCV's X (`_fit_slot_bit`); several LABEL columns of a tree, a forest or an extra-trees (`src/core/member_handed_y.mojo` `handed_label_columns`), class weights included; Ridge's and RidgeClassifier's solver='lsqr' (`src/spectral/sparse_lent.mojo` `slot_words`). STILL ON THE HOST after lane w1090i, each with its line and why: TunedThresholdClassifierCV's y (`ensemble_member.mojo` `_fit_tuned`: `seam_msel_scorer_value` compares host labels at every candidate threshold; it comes home once); the threshold classifiers over another meta-estimator (`_fit_slot_bit`: that one's admission reads y's words); an incremental curve's y (`src/core/member_host_door.mojo` `_y_stays`: a partial_fit codes each batch on the host against the classes its state holds) and its X for the kinds other than SGD (`_partial_x_there`); the forests' sample weights (`src/ensemble/forest_member_run.mojo` `_class_rows_multi_there` is handed host words: no tree answers MEMBER_DEVICE_W_FIT); 'svd' of `fast` on Apple, whose decomposition table has no device SVD (`src/glm/ridge_named_run.mojo` `ridge_named_there`, fit notice 73). LANE w1108 (2026-12-29; written, not compiled, not run) TOOK FROM THAT LIST: TunedThresholdClassifierCV's y (`ensemble_member.mojo` `_fit_tuned`, `_tuned_folds_there`); a partial_fit's X, y and weights in slots (`src/core/member_abi.mojo` MEMBER_DEVICE_X_STEP, `src/core/member_partial_there.mojo`) for the SGD family, the naive Bayes kinds, MiniBatchKMeans, MLPClassifier and MLPRegressor (whose fits read slots now too), MaxAbsScaler, the scalers, IncrementalPCA, MiniBatchDictionaryLearning, MiniBatchNMF, BernoulliRBM, LatentDirichletAllocation, OneVsRestClassifier, OneVsOneClassifier and the MultiOutput kinds, and with it an incremental curve's y. A session lends a partial_fit its y and weights once `src/autograd/ops_api.mojo` `_member_reads_y` and `_member_reads_w` ask it of a PARTIAL_FIT too (`~/mojolearn-evidence/w1108/for_the_merge.txt` has the edit; the file was another lane's). STILL ON THE HOST after lane w1108: Birch's partial_fit (the tree takes one row after another by its definition: `src/hierarchy/cf_tree.mojo`; it says so in a notice); the recurrent classes' (X has three axes, and a session lends matrices); an MLP's label columns; the threshold classifiers over another meta-estimator | E0 | the forests' sample weights: lane w1107; the recurrent classes' X: `src/autograd/ops_api.mojo` `_member_reads_x` (lane w1106's file) |
| three score functions ('SolarL2', 'LOOL2', 'SatL2') and the other boosting and tree forms the final sweep found refused | B 5 | lane w1089 |
| what the final sweep found refused in the core, and in the neural and forecasting families | B 5, E0 | lanes w1087, w1088 |
| the host and device twins of `x_decomp` (rows C01 to C06 of `~/mojolearn-evidence/w1029/duplicates_status.tsv`) | E0, C7 | `xdecomp-one-body`, after the one compile |

## A. The integration branch must compile and run (in progress)

SWEPT 2026-12-28. 1 DONE (every target builds; r51). 2 DONE but for round r52, which runs what w978 to w980 wrote. 3 the
failure tests DONE (`verify_data_check` passed in r51); the installed package with tampered tables, the run-time cost and
the seal are the release's steps. 4 WAITS for a green run of the exact commit. 5 DONE (lane w976; r51 kept 28.6 of 32 cores
busy). A2 DONE: reuse by key (w755, w968, w976), the second audits (w756 to w762), one compile a wave.

1. Compile tier, round 3 (2026-12-22, at a761838355, with verify's tables as data): host identical ALL 30 libraries
   built; NVIDIA target (sm_80 fast) ALL 29 built; AMD target (gfx942 fast) 28 built, `cluster` crashes the compiler
   (LLVM AMDGPU pass "SI Fix SGPR copies" recursing on FlowSOM's `fs_mst_kernel`, changed 2026-12-20; the same crash
   in round 2). The compile-fix lane restructures the kernel (same tree, same bits) and writes the reproducer and ask
   for Modular as a local file. Then one more compile tier (only `cluster` for gfx942 rebuilds; the rest is stored).
   Tooling to fix: a truncated unit log must always keep the lines around "Stack dump".
2. The full `main` tier. FIRST RUN 2026-12-22 at f3d45a9a58 (round 4): the compile tier is GREEN on all three
   targets (host, NVIDIA target, AMD target; the FlowSOM kernel fix got past the AMD backend crash); native checks
   914 of 958 PASS, 44 FAIL (4 compile errors in check programs; crashes in the ensemble / meta / forest checks,
   neighbors graph, ONNX-ML round trip, label dtype after load, lifetime checks and others); the C adapter's replay
   crashed (signal 4) after 1,813 cases with 70 failed; the verify smoke did not get its turn. Fix rounds until green. Then audit-and-fix lanes
   on everything that ran for the first time (about 50 lanes of work have never run).
3. Evidence still owed for verify's tables as data (`REFERENCE_ALIGNMENT_2026-12-21.md`, the four conditions):
   proven: equivalence of all 4,087 lanes; a fixture edit rebuilds no product library. NOT yet: the failure tests
   (missing, corrupted, incompatible, substituted tables: `verify_data_check` and 7 fault arms), the installed-package
   smoke with tampered tables, the run-time cost (no load at import, fit or predict), the release seal at a freeze.
4. Then: merge the integration branch to main (it has never been green; main still holds 0.9.1).
5. Box tooling doubts to check on the first runs: `stop_fast_units` needs `ps` on the box image; `summary` / `wait`
   end on the job's own end; busy cores of the box against the plan.

### A2. Compile rounds: one integration compile, reuse by key (Andrew, 2026-12-23)

A reviewer's finding Andrew passed on: every local round builds all 30 libraries, one compiler at a time (round 25:
2 h 13 min of compiling, then 11 minutes of tests), and all 29 family libraries had different code digests between
rounds 24 and 25. Andrew: "only you compile ... maybe we do that in an integration lane once everything is merged
... to save on time"; "investigate untangling to help improve compile time and compile separation"; audit-and-fix
lanes after anything refactored, and second audits of what was done today; prune merged worktrees.
- No full round per merge batch. The wave is merged first; then ONE integration compile by the orchestrator.
- Lane w755: why all 29 rebuilt (the shared files, and whether the build is reproducible), `capi_split.py build
  --reuse-from` (a library is reused only on an equal dependency key: source closure bytes, compiler, flags, target,
  mode, embedded tables, tool version; any doubt compiles), `tools/ops/local_round.sh` (the committed round script:
  all 81 test groups always run; built / reused counts and per-stage seconds in every summary), and the untangling
  moves that cut how many libraries a typical change rebuilds, each with its proof and no added call on a hot path.
  Its audit-and-fix lane follows.
- Second audits of 2026-12-23's merged lanes (Opus, after their first audits): unsafe memory lines added by the
  new modules (several lanes reported a net rise), calls inside loops, and data-sized host work, by module group:
  linalg / decomposition (w729, w746), optimize / integrate (w730, w741, w747, w750, w751), stats / special (w731,
  w744, w745), cluster / neighbors / covariance (w734, w735, w738, w748, w749), signal / ndimage / image (w742,
  w752, w753).
- Rounds so far: r24 79 of 81 groups clean; r25 79 of 81 (1 verify line, 17 member lines, fixed by lane w754); r26
  building (bf04d1c0f6).

## B. Alignment defects, in the order Andrew set (in progress: lanes w600, w601, w602)

SWEPT 2026-12-28. 1 S1 to S5, S7 DONE; S6 a, b, c, f DONE (f: b532418e4d, both patches are in `experiments/removed/`); S6 d
WAITS FOR ANDREW (does `save` answer the digest); S6 e, (c) and (e) of w605a DONE (lane w995). 2 N1 to N6 DONE. 3 O, L, I, the
modules and U DONE (`identity.judged.unet`); V1 written: `tools/oracle/gen_torch_training.py` waits for its one run; V2 DONE. 4 T1 to
T14 DONE. 5 DONE but for `subgroup_id` (every other row marked "implement" in `refused_params_2026-12-23.tsv` is served: lanes w987 to
w1012) and for the refusals the table never held, OPEN at the top. 6 DONE but for its three UNCONFIRMED rows. 7 DONE for what the changelog
holds on this date (ten missing rows added to `docs/MIGRATION_0.9.2.md`); each later change adds its row. 8 DONE (b26f97b13d,
lane w709: `embedding_sign_kernel`, after the division, on both columns).

Plans: `PYTORCH_ALIGNMENT_2026-12-21.md`, `SCIPY_NUMPY_ALIGNMENT_2026-12-21.md`, decisions in
`REFERENCE_ALIGNMENT_2026-12-21.md`. Every fix lane gets a separate audit-and-fix lane.

1. PyTorch Sequential chain (Task S): S1 `parameters()` handles (running), S2 cross-entropy (running), S3 schedules
   and positional arguments, S4 declarations (`nn.Sequential(nn.Linear(...))`, option D), S5 initialization, S6
   `compile` renamed `configure`, S7 the Tensor wrapper.
   STATE 2026-12-22: S1 and S2 are written and audited on lane/w600-nn-s1 (d07bb87393; merges after the Session
   lane): the bound optimizer steps the model's own storage in place on the CPU library (no copy, transfer or
   allocation per step), binding is a construction parameter `module=` in every language, optimizer copies are
   refused in the core, one optimizer over several models, per-class cross-entropy weight in `configure`.
   STATE 2026-12-22 (lane w605, lane/w605-device-bound-step; written, NOT yet compiled or run, its audit lane
   next, its first GPU run the release's): THE GPU STEP runs inside the model's own library on its training-session
   device buffers, on every column the same body (sequence/model_live_step.mojo: the compiled fit's op_opt,
   lamb_core, adafactor_update, clip and unscale), with each optimizer's state in one block there
   (sequence/model_live_device.mojo, _host.mojo): a device gradient moves nothing; parameter groups over models in
   every language (`groups=[ParamGroup(...)]`); one model accepted where the list is taken (`module=model`).
   AUDIT 2026-12-22 (lane w605a, same branch): SGD / Adam / AdamW have one element body
   (sequence/opt_torch_body.mojo: op_opt, the standalone oracle and the bound step; bits change for the compiled
   fit's three); a bound trio uses the standalone bias corrections (bound == over arrays); the clip makes no wait of
   its own; the one-state C entries and free lock an optimizer's held models; groups= on Adam / AdamW too. OWED, with
   their reasons ((a), (d) and (f) done by lane w703a; the C program's device gradients (smoke_device_array.h) and the
   GradScaler over a caller's device tensors done by lane w703b; amsgrad and `fast` Adafactor on device tensors,
   combined device gradients, the optimizer's own device copies and the one NaN word of a parameter by lane w703c:
   written, NOT compiled or run): (b) done (array form lane w667, over a model lane w703: every optimizer's
   groups are update ranges; RAdam and Adadelta step a model; joined with the NN branch); (c) and (e) done by lane
   w995: one element body (sequence/opt_torch_body.mojo), one clip (autograd/optim.mojo clip_tensors_norm) and one bias rule
   (`torch_beta_power`) for the fit, the bound step and the array optimizers.
   S6 MODEL STATE, 2026-12-23: written by lane w677, audited and fixed by w677a on lane/w677-nn-state-dict-init
   (state_dict / load_state_dict in PyTorch's keys, order, shapes and words; num_batches_tracked; Sequential record
   version 6 storing each record's module index and count). Its two leftover tasks (a: one save / load pair; b:
   upsample3d into upsample) were done by lane w685 (2026-12-23, same branch; docs/TOMBSTONES.md has both; its
   audit-and-fix lane follows) and are removed from this list. Audit w685a (2026-12-23, same branch) fixed what it
   found (capi/removed_names.mojo, the Mojo adapter's save_bytes, the retired query 24's refusal, the parity_a
   suites' configure objects) and left three items, each to start now:
   d. LanguageModelTrainer's `export_checkpoint_binary(path)` / `from_checkpoint_binary(path)` into `save(path, *,
      format='json')` / `load(path, ...)`. NOT folded by w685a, by reading the bodies: the JSON save answers None
      (training/byte_lm_member.mojo `byte_lm_trainer_export_checkpoint`) and the binary save the file's SHA-256 (a U8
      text RESULT field, `LM_Q_EXPORT_CHECKPOINT_BINARY`), so one `save` changes a public answer (None for both,
      dropping the digest, or the digest for both, which also asks whether Sequential.save answers its digest: it
      computes one, `save_checkpoint_sha256`); AGENTS.md "No duplicates" counts names with different answers as no
      duplicates and lists an interface-changing merge for Andrew first. The decision for Andrew: which answer.
      Then the work, all in one lane: lm_byte.json (save gains keyword-only `format` 'json' / 'binary', one output
      form; export_checkpoint_binary's row removed, query 13 retired; LanguageModelTrainer.from_checkpoint_binary's
      estimator removed: table_order.txt base 463 -> 462), load reads the format from the file's first bytes (one
      small read per load; no parameter) or takes `format=` through byte_lm_schema.mojo `byte_lm_source_hook` into
      NEW word 9 (1 JSON, 2 binary: `_restore_trainer`); capi/removed_names.mojo rows; tombstones with patches (both
      names are on main); every caller: tests/native/parity_a_lm_check_suite.mojo, tests/native/release_byte_lm.mojo,
      core/multi_gpu_evidence.mojo, core/schema/verify_lanes.d/cover2.json (identity.cover2.byte-lm.from-checkpoint-
      binary), tools/ops/verify_coverage_exempt.tsv, docs-site language_models.md and cross_vendor_training.md,
      CHANGELOG and docs/MIGRATION_0.9.2.md.
   c. `global_max_pool` stays beside `adaptive_max_pool`: it is graph pooling over a graph's nodes (one row per
      graph), another answer than adaptive pooling over a spatial axis (PyTorch Geometric's `global_max_pool`, a
      reference with its own name); written in `NO_DUPLICATES_2026-12-20.md` (audit w677a).
2. PyTorch Session chain (Task N): N1 weight layouts, N2 cross-entropy, N3 `backward` accumulates (running); N4
   positional arguments; N5 the eight Session defects (attention weight transposed, no gradient to `h_0` / `c_0`,
   1-D `tensor` as a column, `argmax` / `argmin`, `pad`, `take`, `flatten`, `equal`); N6 the rest.
3. PyTorch others: task O (optimizers: `ConstantLR`, `OneCycleLR` momentum, Adam's argument order,
   `clip_grad_norm_`), task L (layers' positionals, `batch_first` both with PyTorch's default), task I
   (`mojolearn.nn.init`), the `nn`, `nn.functional`, `optim` modules, V1 (training behaviour against pinned PyTorch
   fixtures: loss per step and final weights per optimizer), V2 (verify tests for the 37 Session operations with
   none), U (the UNet verify test).
   Task I written by lane w682, audited and fixed by lane w682a (branch lane/w682-nn-init; merge note
   ~/mojolearn-evidence/w682/merge_note.md): owed are its first generators, compile and runs. Its two items are fixed
   in the sources: C++ lends a required in-place array as the writable mojolearn::InOut (cpp_template.py,
   mojolearn.hpp, language_facts.json), so `clip_grad_norm_` and every `nn.init` function are offered in C++; and
   tools/oracle/gen_generator.py names nn.init's functions in torch's order (the generated
   checks/oracle_fixtures/generator/Generator.oracle's `call` header changes at its next offline regeneration, which
   needs torch: its consumer reads no method name). Lane w682b fixed the writable arrays in every language (merge
   note ~/mojolearn-evidence/w682/merge_note.md; the rule per language in src/capi/tests/stand_in/language_facts.json):
   Rust's `ArrayMut` (a shared slice where the core writes no longer compiles; `ArrayRef::inout` removed), R / MATLAB /
   Lean fresh buffers with the values returned and no `out=`, Python's read-only refusal, and the default `a` judged
   (kaiming-uniform.default-a / .a-none, arm w682b-init-kaiming-default-as-none). Lane w682c did w682b's two tasks:
   THE WRITE-BACK (core/admission_array.mojo `admission_write_back`, core/function_call.mojo, core/member_array_block.mojo:
   an in-place array of any layout is written, a layout-copied one through a private C-order copy written back after
   the call succeeds; R's aperm and MATLAB's permute deleted; verify lanes identity.nn-init.constant.column-major-rank3
   and five more, arm w682c-write-back-last-slice-dropped, member cases member_cases_w682c.json) and the Mojo adapter's
   writable form (function_call_in_place's `mut` list, function_call read-only; WritableMatrix for a method's inout
   arrays); audit w682d: the success-only write-back, the aliasing and overlap refusals, the dirac rank-3 lane, Rust's
   FunctionArray by path, MOJOLEARN_FUNCTION_WRITES_IN_PLACE. Owed for all of task I: the
   generators, the compile and the runs (merge note ~/mojolearn-evidence/w682/merge_note.md).
4. SciPy / NumPy tasks in order: T2 `bootstrap` / `permutation_test` to `stats` (running); T3 `linalg` follows SciPy
   (`qr`, `svd`, singular `solve` raises, empty and stacked input, `expm` size) with the bf16 consolidation (one
   rounding rule: nearest-even keeping subnormals); T1 `minimize` bounds on the one L-BFGS body, options, `linprog`
   NaN check and marginals; T12 ndimage names with bool results; T5 `fft` follows SciPy, `fftshift` keeps dtype;
   T4 `cumsum` / `cumprod` dtypes; T6 signal windows, `gust`, two-sided `istft`, exact integer convolve; T7
   Mojolearn's parameters keyword-only everywhere; T9 float64 ranks, frozen distributions; T11
   `RandomStream(seed=None)` the fixed seed 0; T8 bool input to `special`; T14 `LinAlgError` reaches Python as
   `LinAlgError`; T13 generator and docstrings; T10 fault arms last.
5. scikit-learn: the 12 existing estimators that refuse parameters which change the mathematics (309 refused
   parameters; `CAPABILITY_AUDIT_2026-12-21.md`), before any new estimator.
6. The statsmodels, arch and Hugging Face forms, and LAMB and Lion against their papers, are audited in
   `OTHER_REFERENCES_ALIGNMENT_2026-12-28.tsv` (lane w1045; written, not run). Still open: its three
   UNCONFIRMED rows (`ExponentialSmoothing` and `ARIMA`: cuML's public index has no time-series classes now); the 208 PyTorch
   verify-coverage cells "not determined".
7. For every change: `docs/MIGRATION_0.9.2.md` (renamed, moved, changed default) and each intentional difference
   stated in the public docstring. Both documents are owed whole before the release.
8. SpectralEmbedding sign rule (audit w674a, 2026-12-23). scikit-learn 1.9 applies `_deterministic_vector_sign_flip`
   (sklearn/manifold/_spectral_embedding.py:473; sklearn/utils/extmath.py:1267) to the embedding on every route,
   AFTER the division by sqrt(degree): each column's largest-magnitude entry (the first on a tie) made positive.
   Mojolearn: the direct route (k == n - 1) signs the Laplacian eigenvector BEFORE the division (the dense eigh's
   sign_flip_kernel, x_decomp/eigh_ops.mojo, through DevExec.eigh_into and its host twin eigh_op_sym_host), the same
   answer only when the largest entry keeps its rank after the division; the Lanczos route has no rule on the
   embedding (spectral/IDENTICAL_SPECTRAL_CONTRACT.md, rule (d)). The task: one device pass over the gathered
   embedding (spectral/impl/preprocessing/detail/spectral_embedding.mojo `compute_eigenpairs_keep`, after
   `embedding_gather_kernel`: per column the first index of the largest |value| by a fixed-order reduction, then the
   column times that entry's sign) and its host twin (spectral/host/spectral_oracle.mojo `oracle_embedding_capped`,
   after the division), applied only to SpectralEmbedding fits and manifold.spectral_embedding through one request
   word resolved once per fit (not to SpectralClustering, whose kept prediction state must stay consistent with its
   embedding; not to UMAP's spectral start, which umap-learn does not flip; not to DiffusionMap / DPT), both columns
   in one order, bits change for those two names; then rule (d) of the contract and both docstrings; re-work
   identity.judged.spectral-embedding and identity.judged.spectral-embedding-fn (the same answer on their fixture)
   and add a judged test on the Lanczos route (n > k + 1). Not done by w674a because it is not confined to one body:
   a new device reduction kernel and its host twin on every SpectralEmbedding route (dataset, graph, dense, rbf, knn,
   resident) and a request word through the member, none of which this lane can compile.

## C. Fault coverage and verify (in progress: lane w598)

SWEPT 2026-12-28. 1 DONE. 2, 3, 8 DONE (written;
run on the CPU in r51); judged by method since: 7,365 endpoints, none owed. 4 and 7 WAIT for the first fault run (the release's). 5 DONE (lanes w1084a
to w1084f, w1085). 6 DECIDED (stays). 9 DONE in the sources; the waiting rows of w902 and w904 are merged; the arms have never been
run whole.

Plan: `FAULT_COVERAGE_MAP_2026-12-21.md` (1,365 public names since 2026-12-22; 1,177 when it was made).
1. T0 DONE (lane w598, merged 2026-12-22): every fault arm names only real verify tests (570 named an unknown
   one, now 0; 1,990 of 1,998 reach a test); the apply check fails on an unknown name; the runner refuses before any
   build. The 8 arms that reached no test (2026-12-25, lanes w900, w900a and w908; written, not run):
   - `nn_composed_group_state` cpu / gpu, `stream_fit_val_ahead` cpu / gpu and `scaler_fit_impl`: each has a judged test
     now (lane w900's: `identity.judged.param-groups-state-restored`, `.rnn-stream-validation`, `.median-float16`), named
     in its own row. The five `w900-*` rows that gave the same five patches a second time are removed (lane w1226): one
     row a patch, one build a fault.
   - `sequential_inputs_impl`: DELETED with the code it faulted (lane w908). No public call reached the two-byte store.
   - `native-sequence-release`: the body runs, and no public answer reads whether the pool's slot closed, so no verify
     test can judge it. The native check `src/checks/native_tests/seq_tensor_free_check.mojo` does (lane w921; written, not
     run), and the arm's row is in `tools/identity_lanes/native_faults.checks`.
   - gbdt `host_eval_dim_plane`: its verify test is `identity.w921.gbdt-one-vs-all-eval` (lane w921; written, not run), with
     the arm `w921-eval-planes-reversed` for the GPU kernel.
   Per-arm test choices were made by reading and are proven only when the arms run at the release.
2. (Written since: items 8 and 9.) The 360 names that are ARMED BUT NOT JUDGED (an arm moves the digest, no verify test checks a value; 313
   estimators, among them LinearRegression, Sequential, SGD, Adam): each gets a judged answer. This is reference
   correctness, the verdict that is weakest today.
3. (Written since: items 8 and 9.) 172 names with a lane and no arm; 46 covered only by a native check; per-unit tasks in the map's part (c), each
   changing one unit's verify data and patches (no product rebuild).
4. Duplicates to remove after T0: 37 patches named by both a verify arm and a native row; 5 pairs on the same line.
5. DONE: no library compiles a define-based fault arm; the arms are patches (`DEFINE_ARMS_PLAN_2026-12-21.md`). The defines that
   remain are read by check programs alone.
6. The verify runner stays in the front library; it moves only if measured to cost (baseline: 11,629 lines, 13
   modules, also compiled into the evidence unit).
7. (lane w644 / audit w644a, 2026-12-23) Native rows to REMOVE after the first fault run, each once its verify arm
   reads CAUGHT (kept until then so no proven arm is lost): the five covariance rows (faults-covariance-lw-delta,
   -oas-den, -shrunk-keep, -loglik-term, -empirical-divisor) and faults-core-formats-nifti-scl-inter, whose patches
   the lane-w644 arms reuse, and the native rows of the 37 audit-w644a arms that reuse a native patch (ecg, survival
   time-varying, portfolio CVaR, signal CSP / multitaper / Lomb-Scargle, stats-t-ppf-dof, lm3-plan-head-dim, combat):
   each such arm's note in `tools/identity_lanes/coverage_sabotage.tsv` names its native twin. Then the remaining
   list, `FAULT_COVERAGE_MAP_2026-12-21.md` "Coverage on 2026-12-23": 110 names with a test and no verify arm
   (`fault_coverage_remaining_2026-12-23.tsv`; the one definition of armed is `native_fault_runner.py armed_tests`).
8. JUDGED ANSWERS: every public name has a test that states an answer worked out independently and a fault arm that moves
   it: 1,307 covered and 58 exempt of 1,365 (2026-12-22, lane w718: the 67 names of the joined lanes w705 to w714a,
   CompoundKernel and the distributions' eleven summary methods, and the 92 arms those lanes added, listed name by name;
   1,240 and 58 of 1,298 after lane w716, the neural-network branch; before that branch 1,113 and 64 of 1,177). Written by lanes w666 to w699d and audited, the last ones by lane
   w699e (four tests whose arm could not move them rewritten; hole-effect kriging and DiffusionMap brought to PyKrige's and
   Scanpy's definitions). LEFT: the first run of the new tests and arms, on the CPU and each GPU vendor, and the
   references it records (nothing written by these lanes has been compiled or run). Each later test follows the model files
   `src/core/schema/verify_lanes.d/judged_stats.json` (estimator tests: `expect`, `fit_output` with `expect_attributes`),
   `judged_nnlayer.json` (weights given by set_weights or a named load_state_dict), `judged_nnsession.json` (an optimizer
   over a model) and `judged_series.json` (function tests), new tests in `verify_lanes.d/judged_<unit>.json`, arms in a
   `# ---- lane <id>` block of `tools/identity_lanes/coverage_sabotage.tsv`, one row per patch, `git apply --check
   --directory=src`, the unit's map rows updated. THE STANDARD (Andrew, 2026-12-22; replaces "from the product's code"): every
   expected value is INDEPENDENT of this library: the mathematics by hand, a closed form, an exact method, or the pinned
   reference library's documented result, and the test's note says which; a disagreement is a product defect to fix. No
   name of the map is left; which test and arm each has: `FAULT_COVERAGE_MAP_2026-12-21.md`, the sections of the lanes.
   - (lane w692 and its audit w692a, 2026-12-23: units meta (15 of 15), lmcausal (8 of 8) and lmbyte (4 of 4) DONE; lmtok
     6 of 7 with lm_corpus.prepare. The named estimator oracle (tools/ops/gen_member_schema.py lane_expect_oracles,
     tools/ops/gen_verify_table.py oracle_lines: {"name": a RESULT field, "values": the field whole, "atol"}) is in, and
     every later unit's lane may use it for an answer that is not a call's first numeric field.) Left of them, ready to
     start (lm_corpus.require_vocabulary DONE by lane w699c): CrossConformalRegressor's predict_interval interval (its fold aggregate is judged; the interval can now be judged by
     name in the same form as the split conformal tests); HashingVectorizer's hashed columns other than 0 (a MurmurHash3
     worked by hand).
9. THE COUNT ON 2026-12-25 (lane w900, audited by w900a; written, not compiled, not run). Every public name of
   `src/core/verify_coverage.tsv` was joined to its tests and arms: 5,092 names, 601 estimators and 4,491 functions.
   191 had no arm on a judged test; 172 were closed by w900 and the last 17 by the four arms `w900-expect-orders-swapped`,
   `w900-divergent-answered`, `w900-law-root-dropped` and `w900-nonzero-counted-twice`, whose rows lane w908 appended. The
   other 2 were arms that no test can judge (item 1: `sequential_inputs_impl` and `native-sequence-release`).
   - `tools/identity_lanes/coverage_sabotage.tsv` holds 4,174 arms at lane/w908. Read whole: each has six columns, a side
     of cpu, gpu or cpu+gpu, a patch that is in the tree, and only tests that the verify index or the schema sources
     declare. One row had lost a TAB and never ran (`w732-nu-svr-start-whole`); it is deleted, and
     `tools/sabotage_patches_apply_check.py` now fails on a side that is no column.
   - The table has one keeper, lane w908. A lane writes its rows to `~/mojolearn-evidence/<lane>/sabotage_rows.tsv`; they
     are appended in the commit that brings the lane's patches and tests.
   - WAITING for their lane's merge: w904's 4 rows with its 4 patches (`~/mojolearn-evidence/w904/arms/`), and five
     arms of w902 with their patches (`~/mojolearn-evidence/w908/after_w902/`). Lanes w905 to w913 write theirs now.
   - `TokenizedCorpus` and `TokenBatches` are judged and were not credited in the coverage listing. The half in
     `tools/ops/gen_verify_table.py` is written (lane w908); the line in `tools/ops/gen_member_schema.py` is lane w907's.
   - RUN OWED on the merged branch: `python3 tools/sabotage_patches_apply_check.py`, then the arms themselves.

## C2. The one-time cross-vendor test (Andrew, 2026-12-22)

SWEPT 2026-12-28. 1 DONE (lanes w604, w604a). 2 WAITS: the rehearsal is the orchestrator's; the run needs paid GPU time.

Ad hoc, never part of a release: an NVIDIA GPU and an AMD GPU train one model AT THE SAME TIME (not two NVIDIA, not
one after the other), and the evidence is stored in the repository (`docs/verification/cross-vendor-training.json`).
State on 2026-12-22: the test exists (`tools/ops/cross_vendor_once.sh`, `docs/verification/CROSS_VENDOR_ONCE.md`;
AGENTS.md part 2) but it has NEVER BEEN RUN (no record in the repository) and its model is two small distributed
programs, NOT a transformer. Andrew: "it should be for transformer training".
1. Lane w604 (started): the test's required case trains one causal transformer language model with two workers
   joined to one Coordinator; the compare checks two different vendors, that the roles overlapped in time, and four
   equal digests (both workers, both one-process references); a no-GPU rehearsal mode; then its audit-and-fix lane.
2. The orchestrator runs the rehearsal on the laptop / CPU box, then the real run on the NVIDIA pod and the AMD
   droplet together (needs the AMD-target and NVIDIA-target libraries to build at that commit), and commits the
   passing record. It is run once, on Andrew's request (this is that request), and again only when he asks.

## C3. Evidence for the paper's claims: in the repository, in the release archive, the right kind of test (Andrew, 2026-12-23)

SWEPT 2026-12-28. 1a, 1b, 1c written; WAIT for their rehearsals and one paid GPU rental; `docs/verification/` holds none of the
three records yet. 2 the model lanes run in r51's C adapter; their references are recorded at the release. (i) DECIDED by
Andrew on 2026-12-23 (`.gitattributes` has his words): the measurement boards stay out of the archive. (ii) DONE (`tools/tests/test_evidence_in_archive.py`). (iii) DONE: a row of `docs/RELEASE_CHECKLIST.md`.

Andrew, 2026-12-23: "can we make sure in 0.9.2 we do this properly with tests and the evidence stored directly inside
of mojolearn"; the two experiments below are "AD HOC. THEY SHOULD NOT ... be in verification and part of ci cd. ONE
TIME ... RUN ONLY"; the model imports are cheap and belong in CI; "does any of our evidence not show up in zenodo?".

FOUR TESTS, TWO KINDS:
1. AD HOC, run once on request, never by verify, a release, CI or a box tier; the record committed in the repository
   BEFORE the release commit so the release archive holds it:
   a. BITWISE-IDENTICAL RESULTS ACROSS PROGRAMMING LANGUAGES AND GPU AND CPU VENDORS (the paper's ten-language row,
      dropped from the milestones table for 0.9.1 because no results were recorded anywhere; it returns with 0.9.2).
      To build: one command (like `tools/ops/cross_vendor_once.sh`) that runs the SAME set of cases from every
      language's installed package (Python, C, C++, Rust, Go, Julia, MATLAB, R, Mojo, Lean) on the CPU, an NVIDIA GPU
      and an AMD GPU (and Apple), collects each language's output digests, and requires them all equal; the record
      `docs/verification/cross-language-identity.json` (commit, date, per language and device: versions, digests,
      status); only a passing record is written. WRITTEN (`tools/ops/cross_language_once.sh`, lanes w620 to w701; made
      ready for its first run by lane w843, 2026-12-24: every language on the GPU's own library, the pod's tree at the
      commit, one comparison row per language, column and case group). NOT YET RUN: the orchestrator rehearses it on
      the laptop, then runs it once (`~/mojolearn-evidence/w843/RUNBOOK.md`).
   b. JOINT NVIDIA PLUS AMD TRAINING (the paper's 0.8.15 row): `tools/ops/cross_vendor_once.sh`, now training a
      causal transformer (lanes w604 + w604a, merged); record `docs/verification/cross-vendor-training.json`. NEVER
      RUN YET (made ready by lane w843: `prepare --url` takes the released libraries; the same runbook). Order: rehearsal on the laptop's Apple GPU, then the one real run on an NVIDIA and an AMD machine at
      the same time, the passing record committed. Section C2.
   c. SAVED-MODEL PORTABILITY (the paper's sentence "a program saved on NVIDIA reloads on Apple with the same output
      digest"; row P23 of `docs/verification/paper_evidence.tsv`): a model trained and saved on an NVIDIA GPU is carried
      to the Apple Mac, loaded there, and gives bitwise identical inference; a third digest, the model trained from
      scratch on the Mac, is equal too. Models: ResNet-18 trained here, the pretrained ResNet-18 of the 2026-10-20 run
      (imported from its pinned ONNX file), a logistic regression, the causal transformer of 1b. WRITTEN
      (`tools/ops/model_portability_once.sh` and `.py`, `docs/verification/MODEL_PORTABILITY_ONCE.md`,
      `tools/tests/test_model_portability_once.py`; lane w901, 2026-12-25; audited by w901a, merged into lane/w888); record
      `docs/verification/model-portability.json`. Its tool test RAN on the laptop, 33 passed
      (`~/mojolearn-evidence/w901a/tooltest.log`). The test itself is NOT YET RUN. Order: the CPU rehearsal on the
      laptop, the rehearsal onto the laptop's GPU (`--target apple`; both need the macOS packages of one build), then, on
      the same NVIDIA rental as 1a and 1b, the one save job; the load, the tampered load, the compare and the record on
      the laptop; the passing record committed before the release commit. No Apple machine but the laptop. The record of
      2026-10-20 (the paper's repository, `results/model-portability-2026-10-20/`) stays as dated historical evidence.
2. IN CI AND IN EVERY RELEASE'S VERIFICATION (cheap): MODEL IMPORT (ONNX exported from PyTorch; Hugging Face
   checkpoints and tokenizers): the three packaged pretrained networks (MNIST, MobileNet V3 Small, BERT-Tiny pinned
   to its Hugging Face revision; `python_capi/mojolearn_capi/models/`), the ONNX read / write lanes and the Hugging
   Face tokenizer and causal-LM lanes are verify lanes; their references live in `src/core/verify_references/` and
   their verdict rows in `docs/tests/latest/`. TO CONFIRM AT THE FIRST GREEN RUN: each of these lanes has a recorded
   reference on the CPU column and a fault arm, and runs in the `main` tier (today the `main` tier's verify smoke is
   one unit; the model lanes must be in what CI runs, not only in the release's full verification). The CPU column
   can be recorded as soon as the branch's units pass on the box.

WHAT A RELEASE ARCHIVE (AND SO ZENODO) HOLDS. Zenodo archives the GitHub release's source archive, which leaves out
every path marked `export-ignore` in `.gitattributes`. Measured on 2026-12-23 at lane/w506: 19,955 tracked files,
106 NOT in the archive:
- 56 under `bench/results/` (bench_board 24: the measurement boards; paper_compare 11; opponent-archive 9;
  runpod_leases 4; dataset_store 4; board_best_ever 2; two index files): MEASUREMENT EVIDENCE IS NOT IN ZENODO.
  (`bench/results/release089` and `parallel-next` are kept in.)
- 49 Mamba test fixtures (`src/checks/native_tests/fixtures/mamba/`, 60 MB: fixtures, not evidence).
- 1 `experiments/six_lane_integration/build_coverage.json`.
IN the archive, whole: `docs/tests/latest/` (2,098 files: every test's verdict), `docs/verification/`,
`src/core/verify_references/` (the identity references), `experiments/removed/` (2,592 restore patches),
`docs/measurements/`. Nothing git-ignored is evidence the repository claims (ignored evidence lives in
`~/mojolearn-evidence` and R2 and is not cited as being in the repository).
LANE w621 (2026-12-23): the map is `docs/verification/PAPER_EVIDENCE.md` with `paper_evidence.tsv` (35 rows, its run
list in order); (ii) is `tools/tests/test_evidence_in_archive.py`; the model-import lanes (49) run in the `main` tier's
verify smoke (listed once, as data, in `src/capi/tests/verify_smoke_lanes.txt`; a lane with no reference is REFERENCE
OWED in the smoke's row), each with a fault arm; `/verification/records/* export-ignore` removed. Audit w621a: the
archive test follows `git archive` (a directory's rule), `docs/measurements/` is not an evidence home (Andrew decides
whether it leaves the archive), the run list corrected (`--full-verify`, fault arms at the release). Not yet run.
TO DO: (i) Andrew decides whether the measurement boards under `bench/results/` go into the archive (they were
excluded on 2026-10-08 for a 24 MiB cap of the release legs' tree archive: 21.7 MB today); (ii) a tool test that
FAILS when any file under an evidence home (`docs/verification/`, `docs/tests/latest/`, `src/core/verify_references/`,
`experiments/removed/`, `experiments/tombstones/`, `docs/measurements/`) is git-ignored or export-ignored, so
evidence can never silently fall out of the archive; (iii) the release checklist compares the release's source
archive with the evidence homes before publishing.

## D. Cross-language device interoperability and Python's remaining work (planned, after B)

SWEPT 2026-12-28. L1 to L4 and L7 to L10 DONE in the sources (`adapters.single_cell.run`, the container, the `.h5ad` writer, DLPack
in every language); L6 is section G's. L5's device-run tests are written (`verify_lanes.d/device_run_w1043.json`), not run. The CatBoost status event WAITS for its A/B (section G); its arm is not
written. The w691 slots DONE (`hand_numbers_slots.tsv` holds the V11 entries). D2 DONE (lanes w711, w712 and audits, merged).

`CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md`: GPU buffers in every language through one device execution
interface; AnnData / MuData string and mask work out of Python; MAX and Torch copy and synchronization claims
corrected, then measured; the four framework workflows tested in every language.
Added 2026-12-22: the single-cell workflow is planned AND executed in the core (today Python interprets the plan);
a native AnnData-compatible container (`X`, `obs`, `var`, `obsm`, `varm`, `layers`, `uns`, `obsp`; sparse and dense;
borrowed buffers) with `read_h5ad` and a new native `write_h5ad`, so a complete AnnData workflow runs in Rust, Go,
Julia, MATLAB or C++ without Python; Python keeps its AnnData integration as packaging only. Lane w603 (audit and
fix) started 2026-12-22; optimizer binding in every language is in lane w600a. w603's inventory is
`cross_language_parity_2026-12-22.tsv`; it fixed the boolean mask, the autocorr columns, R's empty optional output and
the overstated texts, and wrote the designs and lanes L2-L10 (files named) into the plan; L3 waits for w600a / w601a
(it edits `nn_session.json` and `session_member.mojo`).
Standing order (Andrew, 2026-12-22): every lane audits AND fixes; no lane only reports. The alignment audits of
2026-12-21 listed defects as tasks; each of those tasks is now a fix lane with its own audit-and-fix lane.
- (lane w687, 2026-12-23; settled by audit lane w687a) THE DEVICE RUN'S END-OF-CALL SYNCHRONIZE: NOT OWED. A device
  run given the caller's stream waits on it with one event (autograd/program_device_execution.mojo) and ends with the
  executor's one sync, which blocks the calling thread until every write of the call is done: the outputs are complete
  when the call returns, so a second event for the caller's stream would order nothing. Beside the sync stands the one
  condition that changes this: removing the sync (a stream-ordered release in DeviceExec) makes the second event
  REQUIRED in the same change. Judged on the GPU by L5's foreign-stream device-run lane.
- (lane w687, 2026-12-23) CATBOOST STATUS EVENT: xtrees/tree_import_device.mojo's hashing batch synchronizes twice
  because an old note said DeviceContext had no create_event (wrong: max 26.7.0 has it). Owed: on CUDA / ROCm, the
  status copy's completion as an event the host waits on (DeviceEvent.synchronize) in place of the first whole-queue
  synchronize; Metal keeps the synchronize (no stream()); a same-box A/B decides it (AGENTS.md part 3).
- (lane w691, 2026-12-23; written for its audit-and-fix lane; the two entries above it, the direct DLPack form in
  functions and the cross-language CPU DLPack element, are DONE in lane w691 and removed: plan
  CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, the L3 amendment's w691 note) WHAT IS LEFT OF THEM, after audit lane
  w691a (which did (1) and (2)): (1) DONE: Python lends too (`mojolearn.dlpack_lend`, `DLPackTensor`, the core's
  mojolearn_dlpack_lend over a host array), its runner runs the CPU DLPack element and its declaration is gone; only
  MATLAB declares it not applicable. (2) DECIDED: mojolearn_function_outputs and mojolearn_function_output_dtypes stay
  as they are in signature (mojolearn_function_call_form's body and the column forward of the sizing,
  core/column_forward.mojo column_call16, reach the other library through the exported outputs symbol; the Triton
  backend and the C runner function_smoke.c call outputs with dense host arrays); output_dtypes now refuses a strided
  / DLPack / device word in words naming call_form (it read such a word's element type as float32, silently), and
  call_form passes its element words to the shared body. (3) RUN OWED at the merge (the orchestrator):
  tools/ops/hand_numbers_slots.tsv records the verify C slot under its V3 names; the code holds V5 (23 entries):
  re-record with tools/ops/check_hand_numbers.py --record-slots HEAD.

## D2. Adapters hold no reusable work (Andrew, 2026-12-22; a release objective of 0.9.2)

Every reusable operation is implemented in Mojo behind the common C interface; an adapter creates and returns its
language's objects, extracts native pointers and handles, manages its language's lifetimes, registers framework
interfaces and translates errors. "We should be able to add another programming language without having to
reimplement any scientific or numerical functionality." At no added copy, allocation, wait or call.

- Lane w711 (Python and R): string offsets by NumPy arithmetic (`adapters/anndata.py`), observation names
  materialized into lists (`adapters/mudata.py`), nested-array flattening and packing with the float16 conversion,
  text labels into lists and buffers, the stream synchronization for writable tensors (`_runtime.py`); R's string
  encoding and separator replacement, the transposition for layout, the one-based to zero-based categorical codes
  and their missing-value conversion (`single_cell.R`). The Python and R copies of the same transformation become
  one core entry with the base, the missing code and the layout as parameters.
- Lane w712 (Julia, MATLAB, Go, Rust, C++, Lean, Mojo's adapter): the same audit on the templates and the
  hand-written runtimes.
- State: briefs written 2026-12-22 (`~/mojolearn-evidence/briefs-20261221/w711-*.md`, `w712-*.md`); each lane keeps
  its table of every adapter line that computes (`~/mojolearn-evidence/w711/adapter_work.tsv`, `w712/`).

## E. New capabilities (after B; depth first)

SWEPT 2026-12-28. Everything called written here is compiled and in r51. DONE since the text: `qr(pivoting=True)` and
`qr_multiply`; expm stacks that stay on the device (`linalg_fn_expm_there`); `SuperLU` objects; `eigsh`'s `M`; the 17 signal names
listed as not served (`signal_extra.json`, `signal_short_time.json`); gausspulse's cutoff; `fit` of t, f and the other laws
refused by w745; every `FILL` marker is answered (the word is left only in the files' own notes). w750 (1), (3), (4), (5) DONE.
DONE by the lanes w990 to w1006: every line of this section the first table named. Refused in words by decision: Python callbacks, clocks (`time_limit`,
`maxtime`), printing, `shgo`'s symmetry.
Every name the capability audit called absent or partly served is served now (`special.round` by lane w1046, written, not run), read
name by name against `src/core/verify_coverage.tsv` and the schema's objects; `sparse.expand_dims` is not offered, because a sparse
matrix here has two dimensions. FOR ANDREW: short-time transforms in double words.

`CAPABILITY_AUDIT_2026-12-21.md`: linalg (general `eig`, Schur, Hessenberg, `lu` P/L/U, null space: written by lane
w729 and its audit w729a, with the generalized problem on QZ, `schur`'s sort and complex form, their verify tests and
fault arms, not compiled, not run; the rest of `scipy.linalg` by lane w746: matrix functions, Sylvester, Lyapunov and
Riccati equations, `qz` / `ordqz`, `ldl`, `rq`, `cossin`, QR updates, banded, Toeplitz and circulant systems, special
matrices, 63 functions in `functions/linalg_matrix.json` and `linalg_structured.json`, with their verify tests and
fault arms, not compiled, not run; audited by lane w746a: the 31 functions of `linalg_structured.json` run on the GPU
(`decomposition/structured_cells.mojo`, one body), `expm_frechet` runs `'SPS'`, `funm` answers `errest`, `cossin` takes
four blocks and has a sign rule. Refused in words: `funm` of a Python function, the pivoted QR of `qr` and
`qr_multiply` (LAPACK geqp3: no body in the library; to write in the kit beside `geqrf`), integer matrices past int64.
Copies of a request's matrices that a GPU call still lays out on the host's cores before or after its device stages.
On the device since audit w758: `ldl`'s triangle, factors and permutation (`ldl_run.mojo`, one upload and one download a
stack), `solve_discrete_lyapunov(method='direct')`'s Kronecker matrix (one gather), `block_diag`'s blocks (uploaded from
where the caller has them); `cossin` reads its four blocks in place. Since lane w778: the parts of a complex Schur form
(`ge_run_device` writes them), the pairs of a complex answer, `linalg.lu`'s L, U and permutation (`x_decomp/lu_rect.mojo`),
the kit's identities (`XD_DEV_EYE`) and the sorted rows of `clarkson_woodruff_transform`. Since lane w801 (not compiled, not run), of real and complex
matrices, by the kit's moves, so that none of these calls has a notice left: the block matrices of `cosm`, `sinm`, `tanm`,
`coshm`, `sinhm`, `tanhm`, `expm_frechet(method='blockEnlarge')`, `expm_cond` and a complex `fractional_matrix_power`; the
Riccati pencils and their scaling; the Lyapunov solver's turned Schur form; `eig_banded`'s full matrix; `cossin`'s whole `u`,
`cs` and `vh`. What is left there is transfers: `linalg_fn_expm_into` and `_eigh` take their matrices from host memory, so a
stack laid out on the device comes down and goes up again (to save it: both taking a kit matrix).
COMPLEX INPUT of `linalg.expm`, `linalg_matrix.json`, `linalg_structured.json` and ndimage's linear filters, `shift` and
`rotate`: written by lane w797 (`decomposition/cplx_cells.mojo`, `cplx_run.mojo`, `cplx_factor_run.mojo`,
`cplx_ldl_run.mojo`, `structured_pairs.mojo`, `image/ndi_pairs.mojo`), audited and completed by lane w801 (a Hermitian
matrix's own solver, `decomposition/cplx_eigh_run.mojo`; the parts, real forms, bands and QR updates laid out by kernels),
NOT COMPILED, NOT RUN; then the other
`minimize` methods, scalar minimization, root finding; `least_squares`, `curve_fit`, `nnls`; distribution functions
and the discrete distributions; `solve_ivp` on the existing RK45 / BDF (written by lanes w741 and w741a with RK23,
DOP853 and Radau, not compiled, not run; LSODA, and `odeint` on it, by lane w787); `solve_bvp` and the
quadrature of functions and samples by lane w751, audited and completed by lane w751a (`functions/integrate_quad.json`,
`special.roots_legendre`, `interpolate.ppoly`) and moved to 64-bit words by lane w763, the programs' values too, and by its
audit w763a the numbers written in a program and qmc_quad's points, so the default tolerances are met (not compiled, not run; `log=True` of tanhsinh and nsum
by lane w829, qmc_quad's by lane w787; still to write there: nquad's `opts` as one dict a variable, which needs a list of dicts in the C value of a function's
parameter); sparse Krylov solvers and `eigsh` / `eigs` /
`svds` (written by lane w740: `functions/sparse_linalg_solvers.json`, one body for both columns in `spectral/krylov.mojo`,
the spectral family's Lanczos and LOBPCG behind `eigsh` and `svds`, and by its audit w740a, which added `cgs`,
`bicg`, `qmr`, `tfqmr`, `lgmres`, `gcrotmk`, `M` as a matrix, `sigma` and `eigs`' `M` on the dense eigensolvers; not
compiled, not run; the direct solves, `inv`, `expm`, `norm`, `onenormest` and a sparse `expm_multiply` by lane w786, and by
its audit w791 SuperLU's drop rules in bounded storage, the sparse `expm`, `norm`'s `ord` 2 and -2 in float64,
`matrix_power`, `is_sptriangular` and `spbandwidth`: `functions/sparse_linalg_direct.json`,
`decomposition/sparse_square_run.mojo`, not compiled, not run; still to write there:
`eigsh` and `eigs` with `sigma` above 46340 rows on that factorization, `splu`'s answer as an object with `solve`);
rank, k-sample, KS, normality and exact tests; scipy.special's elementwise functions (written by lane w744, audited and completed by lane w744a: the gamma family,
combinatorics with int64 `exact=True`, the error functions, the integrals, and J, Y, I and K of any real order in
`core/special_bessel_d64.mojo`, all seven names of K on that one body; not compiled, not run; the float32 K of
`core/special_bessel.mojo` is the general Matern's cell only). The COMPLEX argument of the functions whose real form is
served is written by lane w792 (`core/special_elem_z64.mojo`, `special_bessel_z64.mojo`, `special_hyper_z64.mojo`), not
compiled, not run, but for `elliprj` (lane w790 held the function). Lane w766 wrote the
rest of scipy.special on the same table (98 names: elliptic, orthogonal polynomials and Gauss rules, hypergeometric,
associated Legendre and spherical harmonics, the Bessel derivatives, Hankel, spherical, Airy, Struve functions and zeros,
the distribution names, Box-Cox, `lambertw`, `wrightomega`, `zetac`, `bernoulli`, `euler`; not compiled, not run). Its audit
w766a added 33 (the Kelvin functions, `itj0y0` to `itmodstruve0`, `besselpoly`, `jnjnp_zeros`, `lqn`, `stirling2`,
`mathieu_a`, `mathieu_b`, `mathieu_cem`, `mathieu_sem`, `pro_cv`, `obl_cv`, `pro_ang1`, `obl_ang1`, `pro_rad1`, `obl_rad1`,
`pbdv`, `pbvv`, `pbwa`) and the gradient and Hessian of `sph_harm_y`; not compiled, not run. Lane w792
wrote the other 82 names (`functions/special_more.json`: the modified Mathieu functions, the spheroidal functions of the
second kind and of a given characteristic value, `lqmn`, the ellipsoidal harmonics to degree 1000, the zeros of the Kelvin
functions, `erf` and the Fresnel integrals, the parameter inverses, the noncentral distributions and the rest); not compiled,
not run. Its audit (lane w799; not compiled, not run) added the complex `elliprj`, both sides of the branch cuts, `zeta` to
|Im s| = 10^12 and complex Bessel orders to 10^12. The `orthopoly1d` constructors (`legendre`, `jacobi`, ..) are lane w1242's (`orthopoly/`, 2026-12-31). The second bodies
of the Kolmogorov and Smirnov laws are gone (lane w769). The six GP kernels and
Matern's general nu written by lane w737;
HiGHS-class linear programming (lane w747, written, not compiled, not run: SciPy's `highs-ds` is a dual simplex
method, `highs-ipm` and `interior-point` an interior-point method, `highs` the dual simplex method, each its own
body; w741's one body for three words is withdrawn; `linprog(integrality=...)` runs branch and bound over the dual
simplex body, `optimize/milp_body.mojo`; the interior answer is moved to a vertex by the dual simplex body on the
optimal face. Lane w747a (the audit; written, not compiled, not run): the simplex bases are factored again every m
pivots and on a residual test (`optimize/simplex_body.mojo` `sx_refactor`, one body for the primal method, the dual
method and every branch and bound node; bits change on every column); after the crossover the marginals are the
vertex's; integrality 2 and 3 (semi-continuous, semi-integer) are served; `optimize.milp` is served on the same
body (`Bounds` a pair of arrays, `LinearConstraint` a triple, or a sequence of triples whose rows the core stacks:
lane w747b).
Not written: dual steepest-edge pricing and the bound-flipping ratio test, sparse normal equations, and ONE LARGE
PROBLEM ON MANY DEVICE THREADS (task E3 below). scikit-learn's missing computational
names, all written, not compiled, not run: NuSVC / NuSVR and ExtraTree* by lane w732; GraphicalLasso(CV)
and graphical_lasso by lane w734; Birch and FeatureAgglomeration by lane w735; MiniBatchNMF and PLSSVD by lane w736;
NCA, BallTree / KDTree and the spectral bi- and co-clustering by lane w738 (the trees' GPU build and GPU queries by
lane w748: one body for both columns, `src/cluster/space_tree_cells.mojo`; a GPU request served on the CPU refuses;
written, not compiled, not run; audit w748a, the same day: the tree's words stay on the device from the build on, the
scan route's k nearest is the neighbours' own search and the exact kernel density KernelDensity's own sum, a pair
count walks once for all its radii, and the verify form reads an attribute after a method call of a test with its
own arrays, so `execution_` is judged after a query; still to write there: `NearestNeighbors(algorithm='kd_tree' |
'ball_tree')` routed to this tree in place of its refusal by name, lane w749); image feature extraction by lane w742.
the 20 `datasets.make_*` generators, DummyClassifier / DummyRegressor, KNeighborsTransformer /
RadiusNeighborsTransformer and BernoulliRBM by lane w743 (audit w743a: on the GPU too). (`make_multilabel_classification(return_indicator=False)`
is served since lane w1064.) Refused there in words: a `sparse_format` other
than 'csr', and a function as a ColumnTransformer entry's columns.
scikit-learn's absent names by lane w818 (2026-12-24, written, NOT compiled or run; every name with its place in
`~/mojolearn-evidence/w818/names.tsv`): the numerical functions of `sklearn.utils`, `clone`, `get_config` / `set_config`,
`DistanceMetric`, `make_column_selector` as an object called with the columns' names and dtypes, `export_text`,
`export_graphviz` and the svmlight files. Out of scope with the reason there: drawing objects, Python base classes and
callbacks, helpers for writing Python estimators, bundled and downloaded data.
Each: a parameter or variant of an existing body where one
fits, a judged verify lane, a fault arm, one library unit.
Written by lane w731 (2026-12-23), NOT compiled or run: seven discrete distributions (binom, bernoulli, poisson, geom,
nbinom, hypergeom, randint: pmf, logpmf, cdf, sf, ppf, mean, var, std, stats) and the k-sample, one-sample KS, normality
and exact tests (`functions/stats_tests.json`); audited and completed by lane w731a (weibull_min, every r x c table,
binomtest over arrays, two-sample KS along an axis with NaNs left out). Refused there in words: a MonteCarloMethod of
`anderson` (its null refits the family to every simulated sample) and a callable cdf (nothing calls back).
Written by lane w765 (2026-12-23), NOT compiled or run: 27 summary statistics (`functions/stats_summary.json`), 10
location, scale and slope tests (`stats_pairs.json`), `contingency.expected_freq` and `association`
(`stats_contingency.json`) and 9 frequency, p-value, entropy and distance functions (`stats_shares.json`), all rows of
one kind of the stage table. Audited and continued by lane w765b (2026-12-23), NOT compiled or run, as further rows of
the same kind (none added): page_trend_test, quantile_test's interval, weightedtau, somersd, chatterjeexi, crosstab and
margins (`stats_ranks.json`, `stats_contingency.json`); the goodness-of-fit tests (`stats_goodness.json`); tukey_hsd and
dunnett (`stats_multiple.json`); the binned and empirical statistics (`stats_bins.json`); wasserstein_distance_nd
(`stats_shares.json`, 4,096 pairs of points: linprog's dual simplex body holds the whole dense program, on one thread);
six distributions of vectors and seven of matrices (a file each, `x_prep/stats_vectors.mojo`, `stats_matrices.mojo`);
qmc's scale and three discrepancies (`stats_qmc.json`) and `qmc.LatinHypercube` (`randstream.json` kind 3).
Audited by lane w769 (2026-12-23), NOT compiled or run: the bins' words, Tukey's and Dunnett's quadrature, goodness_of_fit's
scale and invwishart's entropy corrected; the normal integral's tolerances, singular covariances in cdf, 'random-cd' and
'lloyd' (`randstreams/qmc_improve.mojo`; 'lloyd' in 2 to 4 dimensions), qmc_quad over a Latin hypercube, `vonmises_fisher`
(`stats_vectors.mojo`), `qmc.MultivariateNormalQMC`, `qmc.MultinomialQMC` (`randstreams/qmc_laws.mojo`) and `qmc.PoissonDisk`
(`randstreams/qmc_disk.mojo`) written; the transport program runs in the optimizers' library (SEAM_TRANSPORT_LP).
Audited by lane w775 (2026-12-23), NOT compiled or run: 'lloyd' in 2 to 6 dimensions and to 1,048,576 points, qmc_quad and the
two laws over a PoissonDisk and over an engine with an optimization, every pdist metric in geometric_discrepancy.
Written by lane w788 (2026-12-23), NOT compiled or run: `qmc.Sobol` to 21,201 dimensions and 64 bits
(`randstreams/sobol_numbers.mojo`; the packaged table and `randstreams/sobol_file.mojo` are written by
`tools/ops/gen_sobol_table.py`), the default engine of `MultivariateNormalQMC` a Sobol at every dimension. Audited by lane
w789 (2026-12-23), NOT compiled or run: past 37 dimensions a device request's table is expanded and scrambled on the device.
Written by lane w803 (2026-12-23), NOT compiled or run: 56 further continuous laws (`core/contin_laws.mojo`,
`core/law_moments_maps.mojo`; every method, `fit`, `nnlf`, and by name in ks_1samp, kstest and cramervonmises), 11 further
discrete laws (`core/discrete_d64.mojo` rows 7 to 17), skewtest and kurtosistest.
Written by lane w805 (2026-12-23), NOT compiled, generated or run: the distribution objects Normal, Uniform, Binomial, Logistic,
Mixture, make_distribution, truncate, order_statistic, abs, exp, log, rv_histogram, rv_discrete(values=)
(`core/dist_law_*.mojo`), CensoredData in every continuous law's `fit` (`x_prep/stats_censored.mojo`), rv_continuous of a density
that is a saved program (`optimize/density_*.mojo`), Covariance (`x_prep/stats_covariance*.mojo`), FitError and the three
warnings, qmc.QMCEngine. make_distribution takes a frozen
distribution as its argument in Python, R, Julia, MATLAB and C++; in Rust, Go, Lean and Mojo the frozen form answers it (`law`).
Written by lane w808 (2026-12-23), NOT compiled or run: the continuous dpareto_lognorm, gausshyper, genhyperbolic, geninvgauss,
irwinhall, ksone, kstwo, landau, levy_stable, norminvgauss, studentized_range (`core/contin_laws_integral.mojo`), the discrete
nchypergeom_fisher, nchypergeom_wallenius, poisson_binom (`core/discrete_further_d64.mojo`), a fourth shape parameter in both
distribution tables, uniform_direction and bayes_mvs.
Written by lane w810 (2026-12-24), NOT compiled, generated or run: `fit` and `nnlf` of the eleven continuous laws just named (a
sixth word of a parameter row for a fourth shape; levy_stable's start is McCulloch's; irwinhall's `fit` is lane w841's), the
three of them that were missing by name in ks_1samp, kstest and cramervonmises, poisson_binom's batches, studentized_range on a
device by a block's threads together (`core/special_tails_device.mojo` `k_range_team`), matrix_t, normal_inverse_gamma,
random_table, bws_test, spearmanrho, monte_carlo_test, power, quantile, estimated_cdf, mvsdist (the parameters of its three laws),
multiscale_graphcorr (`x_prep/stats_graphcorr.mojo`), gaussian_kde (`x_prep/stats_kde.mojo`), sobol_indices of values, fit
(`x_prep/stats_fit_bounds.mojo`), and `method=` objects in pearsonr, chi2_contingency, ansari, chatterjeexi, anderson and
anderson_ksamp.
Written by lane w841 (2026-12-24), NOT compiled, generated or run: `stats.kstwo` exact at every n (`core/contin_laws_integral.mojo`
`_ks_modes`, `_ks_matrix`), the one body ks_1samp, kstest and ks_2samp now take; `stats.irwinhall.fit`; levy_stable's narrow
transitions to second order.
Written by lane w815 (2026-12-24), the merge of lane w805 with lanes w803 (second half), w808 and w810, NOT compiled, generated
or run: the censored likelihood over every continuous law (`x_prep/stats_censored.mojo`: `law_row`, six parameter words and the
fourth shape, levy_stable's location; `stats_fit_entry.mojo` `searched_row` takes the censored rows); the distribution objects
over the laws of lanes w808 and w810 (a fourth shape parameter is the law's one load word, copied behind a base step's plan:
`core/dist_law_run.mojo` `_with_fourth`; make_distribution takes `shape4` and refuses SciPy's six: vonmises, hypergeom,
levy_stable, nchypergeom_fisher, nchypergeom_wallenius, poisson_binom); gaussian_kde's `inv_cov` and `n` as properties and
integrate_kde of another gaussian_kde (`stats_kde_entry.mojo` operations 14 and 15, the object stands for its kernels);
multiscale_graphcorr's `compute_distance` 'sqeuclidean', 'cityblock' and 'chebyshev' (`stats_graphcorr.mojo` GC_NAMED); and a
repair of lane w810's stats.fit for a law on whole numbers, whose stage had no row in the runners (`x_prep/device.mojo`
`_launch_distribution`, `x_prep/host/program.mojo` `_host_distribution`). `SE_FIRST_WORD` is 763 (lane w833: `ST_BASE` 500, `SM_BASE` 530; 100 SP words free).
Audited by lane w817 (2026-12-24), NOT compiled, generated or run: the 67 continuous and 14 discrete laws and the tests and
estimators of lanes w803, w808 and w810 read against SciPy 1.18.1's source; what was wrong is repaired and has its verify test
and fault arm (`src/core/schema/verify_lanes.d/stats_laws_w817*.json`, arms w817-*). OWED BY THE ORCHESTRATOR before the
generators run: `src/capi/tests/function_conformance_stats_laws_oracle.json` holds the marker `FILL scipy` in the place of each
answer; the expressions that print them are in `~/mojolearn-evidence/w817/oracle.txt`.
Written by lane w831 (2026-12-24), NOT compiled, generated or run: the accuracy grid of the laws and of scipy.special and the
repairs reading the bodies asked for (`src/core/schema/verify_lanes.d/stats_laws_w831.json`, arms w831-*). OWED BY THE
ORCHESTRATOR before the generators run: the answers of `src/capi/tests/function_conformance_w831_laws.json`, `.._laws_discrete.json`
`.._special.json` and `.._interp_signal.json` (tests `interp_signal_w831.json`), marked `FILL mpmath` or `FILL scipy` (`~/mojolearn-evidence/r35-fails/w831-oracle-requests.json` says how
each entry is read).
Written by lane w834 (2026-12-24), NOT compiled, generated or run: the rows lane w831 left as tasks and the drivers it had not
read (`~/mojolearn-evidence/r35-fails/w831-findings.tsv`, every row done; tests `src/core/schema/verify_lanes.d/accuracy_w834.json`,
arms w834-*). OWED BY THE ORCHESTRATOR before the generators run: the answers of `src/capi/tests/function_conformance_w834.json`,
marked `FILL mpmath` or `FILL scipy` (the file's "source" says how they are formed). FOR ANDREW: whether the short-time transforms
and spectra get a double-word path (`~/mojolearn-evidence/w834/short-time-precision.tsv`, a row a function with its cost).
Written by lane w816 (2026-12-24), NOT compiled, generated or run: BootstrapMethod in pearsonr's result (`resample/pearson_ci.mojo`
through the seam 614); sobol_indices of a function, a saved program or 'ishigami' / 'sobol_g', with its result's `bootstrap`
(`optimize/program_points.mojo` through the seams 615 and 616, `x_prep/stats_sensitivity.mojo`); the method of moments of
gausshyper and dpareto_lognorm with all six parameters free; logrank of CensoredData (`x_prep/stats_logrank.mojo`); arrays of
parameters for multinomial, dirichlet_multinomial and multivariate_hypergeom (`x_prep/stats_vectors_many.mojo`; their n is an array
argument now); the corners of irwinhall, ksone and kstwo in the distribution objects (`core/dist_law_cells.mojo` `piece_corner`).
STILL TO WRITE of `scipy.stats`: nothing is listed.
The stage table of the preprocessing and statistics programs (lane w821, 2026-12-24, NOT compiled or run): 464 kinds at most of
the 512 that nine compares tell apart, 48 left (`src/x_prep/stage_split.mojo`, its module note; the count is written by hand
there and held by assertions). A new run of kinds that one body or one table serves is written as a span or as rows of a kind
of many words. The SP range (`x_prep/sc_prep.mojo` SP_BASE 300, SP_N 100) has 100 op words free below ST_BASE since lane w833
moved the statistics' ranges up (ST_BASE 500, SM_BASE 530, SE_FIRST_WORD 763, written by hand and held by assertions).
Written by lane w803 too, NOT compiled or run: the Box-Cox and Yeo-Johnson functions, the probability plots, lmoment,
expectile, obrientransform, sigmaclip, poisson_means_test, logrank, contingency.relative_risk and odds_ratio
(`x_prep/stats_transforms.mojo`, `x_prep/stats_transforms_entry.mojo`).
Written by lane w745 (2026-12-23), NOT compiled or run: 36 further continuous distributions as rows of the two
distribution tables (`core/contin_d64.mojo`, `core/contin_moments.mojo`; schema rows of
`function_templates/stats_continuous.json`), all by name in ks_1samp and kstest. Completed by its audit lane w745a (written, not
compiled or run): one kernel a method family, `expect` of all 42 (x, its square, its logarithm), `fit` of 29 and by the
method of moments of 18, `nnlf` of 42 (`x_prep/stats_fit.mojo`). Refused there in words: `fit` of t, f, genextreme,
genpareto, truncnorm, triang, exponweib, exponpow, gompertz, nct, ncx2, ncf and skewnorm (no closed or one-dimensional
likelihood equation, or no maximum), and a program as `expect`'s func (the core holds no expression evaluator).

Andrew, 2026-12-23 (a priority table he passed on, "should we add this too": yes, all of it, in 0.9.2):
GraphicalLasso / GraphicalLassoCV, Birch, FeatureAgglomeration, MiniBatchNMF, NuSVC / NuSVR and the Gaussian
process kernels first; then NeighborhoodComponentsAnalysis, spectral bi- and co-clustering, ExtraTreeClassifier /
ExtraTreeRegressor, BallTree / KDTree and PLSSVD (PLSSVD is new to this list). Lanes: w732 (ExtraTree, NuSVC /
NuSVR; running), w734 (GraphicalLasso), w735 (Birch, FeatureAgglomeration), w736 (MiniBatchNMF, PLSSVD), w737 (GP
kernels, Matern general nu), w738 (NCA, spectral bi/co-clustering, BallTree / KDTree); SciPy lanes w729 (linalg),
w730 (optimize), w731 (stats tests, discrete distributions). Briefs: `~/mojolearn-evidence/briefs-20261221/`
(`_feature_1223.md` is the common one). Each lane is followed by its audit-and-fix lane.

SciPy order of work (Andrew, 2026-12-23, a reviewer's table he passed on with "proceed as warranted"): pursue
coverage aggressively, in this order: 1 `scipy.linalg`, 2 `scipy.sparse.linalg`, 3 `scipy.optimize`, 4 `scipy.stats`,
5 `scipy.special`, 6 `scipy.integrate`, 7 `scipy.signal` and `scipy.fft`, 8 `scipy.ndimage`. Lower priority: file
formats, utilities, plotting and miscellaneous convenience functions. The value of the same bits is highest for
eigen / Schur, SVD / pseudo-inverse / null space, linear solves, iterative sparse solvers, optimization and
differential equations (rounding changes bases, ranks, stopping iterations and trajectories), then FFT, resampling
tests, distributions and special functions, image filtering and pairwise distances. "The latest work still needs its
release-wide CPU and GPU identity verification. Implementation alone cannot establish that guarantee."
State on 2026-12-23 (written by lanes, NOT yet compiled or run unless a run is named): linalg w729 (in run r25) and
w746 (running); sparse.linalg w740; optimize w730, w741 (linprog methods: w747); stats w731, w745 (running);
special w744 (running); integrate: solve_ivp w741, the quadrature family and solve_bvp w751; signal, fft additions and
ndimage not started. The rest of `scipy.optimize` w750 (root, fsolve, fixed_point, lsq_linear, the global searches, the
older names, line_search, approx_fprime, check_grad, rosen and its derivatives, quadratic_assignment, constraints that
are programs for SLSQP).

Left after lane w750 and its audit w750a, each with its reason:
(1) `root(method='lm')` and `leastsq` run where `least_squares` runs, by its own entry (`optimize/inner_call.mojo`
`least_squares_lm`): the host today, with a notice in a GPU library. When lane w749's branch lands, its entry reports by
itself, so the two `notes.on_host[DEVICE](... LSQ_HOST_WHY)` lines (`optimize/root_fn_entry.mojo` `_root_lm`,
`optimize/legacy_fn_entry.mojo` `leastsq_run`) and `LSQ_HOST_WHY` are DELETED in that merge: left in place, a GPU library
says it twice, and says it wrongly once the solve is on the device.
(2) `factor` other than 100 for `root(method='lm')` and `leastsq`: MINPACK's first region is `factor |D x0|`, and the
number is written into `optimize/lsq_body.mojo` `lsq_lm` (`delta = 100 xnorm`), lane w749's file. It needs a field
`factor` in `LsqSettings`, read there (100 for least_squares), one more float of the least_squares request (5 is free),
and the two refusals in root_fn_entry.mojo and legacy_fn_entry.mojo replaced by that word in `InnerCall`.
(3) done by lane w842 (written, not compiled, not run): `linear_sum_assignment` and quadratic_assignment's 'faq' search
each augmenting path's columns on the library's column (`optimize/lsa_body.mojo` over `core/step_run.mojo`); no notice.
(4) constraints that are programs with `trust-constr`. (shgo's are written by lane w795, `optimize/shgo_fn_run.mojo`, and
its 'simplicial' complex is SciPy's own, `optimize/simplicial_complex.mojo`.) shgo's options `symmetry`, SciPy's
triangulation of a function whose variables may be exchanged (`cyclic_product` and `refine_local_space`, the branches
after their IndexError), is refused in words; `maxtime` is refused because an answer never depends on the clock.
(5) done, lane w787 (written, not compiled, not run): `fmin_cobyla` with COBYLA itself, COBYQA, LSODA under `solve_ivp`
and `odeint`, `least_squares(tr_solver='lsmr')`, `qmc_quad(log=True)`, basinhopping's local searches by minimize's other
methods. Every method word is served. By lane w795 (written, not compiled, not run): `initial_simplex` of Nelder-Mead
and `fmin`; shgo's `options` and `constraints`; dual_annealing's local method (`method`, `tol`, `local_maxiter`, which
are basinhopping's form of SciPy's `minimizer_kwargs`); nquad's settings for each variable (`epsabs`, `epsrel`, `limit`,
`points`, SciPy's `opts` as a list); quad's `wopts`; a banded `Dfun` or `jac` of LSODA in SciPy's packed form.
(6) fminbound, brent, golden and bracket evaluate a function of one number on the CPU, one point after another; in a GPU
library a program that holds an array of data is reported (`optimize/search_request.mojo` `scalar_on_host`).
since lane w759 minimize_scalar, root_scalar, brentq, bisect and newton from one start report it the same way, and
newton from many starts is one device launch, a thread a start (`optimize/open_root_body.mojo`). Left: an evaluator of
one scalar program over its data array in one launch (a sum across the data is what `usermodel/point.mojo` refuses).

scipy.signal and scipy.fft (lane w752, 2026-12-23; written, NOT compiled or run). Written: every fft addition
(`functions/fft_real.json`, `fft_hermitian.json`), the filter designs, forms and partial fractions
(`signal_filters.json`), the responses, `convolve2d`, `correlate2d`, `correlation_lags`, `order_filter`, `medfilt`,
`medfilt2d`, the Savitzky-Golay pair and five waveforms (`signal_samples.json`); and by lane w752b the names w752 had
not reached (`signal_more.json`, `signal_window_functions.json`, `decimate` and `coherence` in `signal.json`).
Narrower than SciPy in what is written: the coefficients of the filter forms (`tf2zpk`, `tf2ss`, `normalize`) are real
(`freqz`, `freqs`, `group_delay`, `residue` take complex ones), the 2-D convolutions and the smoothers take real
arrays, `gausspulse` takes no `t='cutoff'`, `sawtooth`'s width and `square`'s duty are one number (a simulated system's
bound of 64 states and `deconvolve`'s of 65 terms were removed by lane w838),
`decimate` takes no system object as `ftype`, `resample` no function as `window`, `argrelextrema` takes its comparison by
name (lane w762: `max_len_seq` answers int8, as SciPy). On the host for a GPU request, each said in a notice or in its doc:
`find_peaks`' distance rule (one peak after another, a notice) and the closed-form filter designs (a filter's own few
numbers). `firwin2`, `firls`, `remez` and `minimum_phase` (lane w793, `signal/design_cells.mojo`, a float64 transform among
its steps; audited by lane w796, `signal/design_steps.mojo`: one launch for `firls`, three and one wait for an exchange of
`remez`; not compiled), the filters `resample_poly` and `decimate` design for themselves, `check_COLA` and `check_NOLA`
(lane w783, `signal/sampled_run.mojo`; not compiled) are made on the device. Since lanes w778 and w783 the welch family's windows, their scales,
`istft`'s norm and the answers' `f` and `t` are made on the call's column (`signal/window_units.mojo`), every
function with a `window` reads it through one resolver (`signal/window_name.mojo`), which also serves `general_cosine`, `taylor`, `chebwin` and `kaiser_bessel_derived` by name, and `decimate` is one program. Not in either lane's list, in scipy.signal and not served: `iirnotch`, `iirpeak`, `iircomb`, `gammatone`,
`firwin_2d`, `vectorstrength`, `find_peaks_cwt`, `choose_conv_method`, `place_poles`, `dfreqresp`, `dbode`,
`symiirorder1`, `symiirorder2`, `cspline1d`, `qspline1d` and the B-spline names, `ShortTimeFFT`, `whittaker_henderson`.

scipy.interpolate (lane w764, 2026-12-23; written, NOT compiled or run): 39 functions over one entry table,
`mojolearn.interpolate.functions.v1` (`src/interpolate/`, the decomposition unit; `functions/interpolate_functions.json`,
`interpolate_splines.json`, `interpolate_fields.json`): lines, cubic pieces and the calculus of a piecewise polynomial,
B-splines and their fits (the equations by linalg.solve_banded's and solveh_banded's launches), one polynomial, the
grid, the nearest point, radial basis functions. One body for both columns, float64, everything after the checks on the
column asked for. Left, each with what it needs:
(1) (closed by lane w779, written, NOT compiled or run: the classes in all ten language packages, from a schema key
"objects": `gen_function_schema.py` `attach_objects`, `adapter_templates/plan.py` `objects`, and the rows in
`functions/interpolate_objects.json`. The one-call form of interp1d is now `interp1d_values`.)
(2) (closed by lane w779, written, NOT compiled or run: `linear_nd_interpolator` in 2 to 10 dimensions,
`clough_tocher_2d_interpolator` and griddata's 'linear' and 'cubic', over the product's Delaunay graph in the plane and a
linear program a point beyond: `interpolate/triangle_entry.mojo`, `triangle_cells.mojo`, `facet_cells.mojo`.)
(2a) to (2d) (closed by lane w779, written, NOT compiled or run: xi as a tuple of coordinate arrays, schema key "or_array",
`interpolate/admit.mojo` `Asked` and the cell `ic_stack`; the search beyond the plane by boxes of points along a curve,
`facet_cells.mojo` `ic_boxes`; the Delaunay graph on the request's own column, from and to device memory,
`neighbors/spatial_run.mojo` `planar_delaunay_run`, its notice gone; `BarycentricInterpolator`, `KroghInterpolator`,
`UnivariateSpline`, `InterpolatedUnivariateSpline` and `LSQUnivariateSpline` as objects, with `barycentric_weights`,
`barycentric_derivatives` and `krogh_derivatives`. make_interp_spline and its two relatives answer a BSpline in every
language.) (Audit w785, written, NOT compiled or run: the rest of the classes' methods, `add_xi`, `set_yi`, `extend`,
`insert_knot`, `set_smoothing_factor`, `get_residual`, `get_knots`, `get_coeffs`, `tck`, and their constructors
`from_spline`, `from_bernstein_basis`, `from_power_basis`, `from_derivatives`, `basis_element`, `design_matrix`; the
functions behind the three FITPACK classes are named `univariate_spline_fit` and so on.) Served since the
follow-up, likewise not run: `construct_fast` in Python, `set_smoothing_factor` from the held knots (a least-squares spline
warns and stays), `simplex_tolerance` in the plane, and NearestNDInterpolator's `eps`, `p`, `distance_upper_bound` and
`workers`. Refused in words: `simplex_tolerance` above 1 in more than two dimensions (no triangulation is kept there, so a
point outside has no nearest simplex). Not taken: NearestNDInterpolator's `tree_options` (how the tree is built; its
`boxsize`, a periodic box, is not served).
(3) (written by lane w806, not run: `splrep(per=1)` with s above 0 or on given knots, `interpolate/curve_run.mojo`.)
(4) (closed by audit w764: the banded QR, the periodic splines and inserts.)
(5) (written by lanes w804 and w806, not run: `approximate_taylor_polynomial`, `AAA`, `FloaterHormannInterpolator`,
`generate_knots`, `make_splrep`, `make_splprep`, `splprep`, `NdBSpline`, `NdPPoly`, `Rbf`, the bivariate and spherical splines.)
(6) Complex values, which SciPy's PPoly, BSpline, interp1d and interpn take: two real calls serve them today.
(7) On the host for a GPU request, and reported by a notice: the float32 coordinates that the neighbour search takes
(`field_entry.mojo` `_nearest`: the search's own request, `cluster/neighbor_search.mojo` `neighbor_tree_knn_once`, is host
rows, which its device build uploads). It goes when the search takes a device buffer: one more form of
`space_tree_build_device` and `space_tree_knn_device_into`, and the cast is then a cell of this family.
(8) (written by lane w806, not run: `interpn(method='splinef2d')`.)
(9) One verify lane of `src/core/schema/verify_lanes.d/oracle_w809.json`, `identity.oracle.smooth-bivariate.smoothed`,
holds a marker `FILL scipy ..` in the place of its values: the generator refuses the file until the orchestrator has printed
them from SciPy 1.18.1 (the expression and its imports: the end of `~/mojolearn-evidence/w809/oracle.txt`, lane w809).

## E0. Scientific computations compose, with each other and with neural networks (Andrew, 2026-12-25: "lets do it in this release just do everything now"; "we should refactor to put things into the composition format so we do not have code bloat")

SWEPT 2026-12-28. The status board below is of 2026-12-25 and is history: every lane it names (w899, w902, w904 to w913) and the
later ones to w938 are merged, compiled and in r51 on the CPU; no composition has run on a GPU. C0, C1, C3 to C9 DONE in the
sources. C2 DONE but for the hand-offs of the table above. Of w904's tasks: W3, W4, W9 and R1 to R5 DONE, W2 DONE (a fitted
object goes by its saved words); W1, W5, W6, W10 DONE (lanes w998, w1001, w1009); W7 and W8 WAIT for timings. The triangular step
has one rounding at every site.
T9 of `SCIENTIFIC_COMPOSITION.md` WAITS FOR ANDREW.

**The seven requirements (Andrew, 2026-12-25: "What I would insist on now"). Every lane of this programme and every
later change is judged against them; a report says, for each, how the change meets it.**

1. One implementation of each mathematical operation.
2. Standalone functions and composed functions use the same underlying kernels.
3. Ordinary standalone calls incur no additional graph overhead.
4. Intermediate results remain on the device wherever possible.
5. Composition is available through the common C ABI.
6. Every future operation is designed to participate in composition from its introduction.
7. Remove redundant infrastructure as the migration progresses.

**Andrew's directions of the evening of 2026-12-25, in his words.**
- "we should be doing audit and fix subagents after things report back making sure to use care per agents.md eg no
  uncessary calls inside of loops": every lane that reports is followed by its own audit-and-fix lane.
- "we should merge everything into integration branch to compile once before testing to save time": every lane of the
  programme is merged into `lane/w888` first; one compile and one box round follow.
- "are we as appropriate refactoring things to use the compoisition? ... eveverything that can be in composition sohould
  be no?": lane w904 answered it for every public name and every private chaining site; its tasks are in the status
  board below.

In 0.9.2, not after it. One composition format; the ordinary scientific functions take part in it through the
bodies they already have, never through a second implementation. Design and matrix:
`docs/plans/SCIENTIFIC_COMPOSITION.md` (lane w877 writes it and keeps it current).

- **C0 (lane w877; merged; compiled and run in part by round r46, see the status board).** The capability matrix of every
  function family (takes a resident handle or not; where it runs; its width; the host transfers between two chained
  calls today) and the ONE format: a function call is a node of the existing session / captured program
  (`Session.function`, operation codes 310 and 311), with handles in and handles out, served by the shared function
  admission through the library's own C function, so every language reaches it through the C interface. The core
  mechanism and one workflow end to end (filter, FFT, power, peaks, curve fit, statistics), with verify tests
  (`verify_lanes.d/composition_w877.json`), member cases and fault arms. What it left is tasks T1 to T11 of
  `docs/plans/SCIENTIFIC_COMPOSITION.md` part (d). T1, T3 and T6 (lane w878), T7 and T8 (lane w884) and T2's shared
  half with its first family group, fft (lane w880; group 2, special and the distributions, lane w889; groups 3 and 4,
  signal and linalg, lane w890, with what they left in part (d); group 5 by the recipe there) are written and merged.
  Round r46 compiled the lanes up to w882 and w884; what w889 and w890 wrote is not compiled and not run. C1 below is
  its T7 and T8, C2 its T2, C3 its T4 and T5, C4 its T10, C5 its T11. With this mechanism every function
  is a node whatever its arguments are (the node is the single call; sparse, text and list arguments: lane w884), so C1
  is no longer a conversion of each family.
- **C1 (Opus lanes, one per family group, after C0's mechanism is merged).** Every function family moved onto the
  format; what the format made unnecessary is deleted in the same change (per-function array plumbing, duplicate
  admissions, host copies between calls). No added cost on an ordinary single call.
- **C2.** Intermediate results stay on the device between nodes wherever the node's body runs there; a node that
  runs on the CPU says so in the program's record (a GPU request is never silently served on the CPU).
- **C3.** Gradients through function nodes: element-wise special functions and distribution functions by their
  closed derivatives; linear algebra by its adjoints; solvers (roots, minimizers, ODEs, fits) by implicit or
  adjoint rules. A node without a rule refuses `backward` in words that name it.
  **The solvers (T5): written by lane w883, audited by w896 and w896a (2026-12-25; merged, not compiled, not run):**
  `src/optimize/rules_solvers.mojo`, 52 verify tests (26 `identity.w883.*`, 26 `identity.w896.*`) and their
  fault arms; with it the gradients in xdata, t_span and t_eval, RK23 and DOP853, solve_ivp with t_eval (through each
  step's interpolant), the bounds and the constraints' rows, sigma as a covariance matrix, and every form of minimize's
  constraints by one rule (`docs/plans/SCIENTIFIC_COMPOSITION.md` part (d) T5).
  Refused in words there, by decision: a backward through solve_ivp's implicit methods (Radau, BDF, LSODA: the
  solve does not answer what their steps would need), and, with t_eval, an integration with t0 = tf.
- **C4.** A program saved from one language runs from every other (C, C++, Rust, Julia, R, ...): the saved form
  carries function nodes.
- **C5.** Verify: composed-workflow lanes (intermediate and final outputs judged, tamper reaches each node), and
  an audit-and-fix lane after every conversion wave.
- **C6. The clean user-facing syntax (Andrew, 2026-12-25: "The @input representation is cumbersome for everyday
  scientific programming ... we should make user facing syntax cleaner"; lane w885, written and merged; not compiled, not run).** A function node is
  written as the reference writes the call: `spec = s.fft.rfft(x)`, `peaks, props = s.signal.find_peaks(power,
  height=0.5)`, tensors where the reference takes arrays, positional and keyword arguments in the reference's order
  and names, the reference's answer form. The binding from name and arguments to the node is made once, in the
  Mojo core, from the function schema; adapters only pass values, in every language. The `{"@input": i}` record is
  the saved form inside the core, not what a user writes.
- **C7. One body for each piece of mathematics (Andrew, 2026-12-25: "do we need to refactor our scientific
  computations and functions to leverage the composition so we are not implementing things twice? should that go
  into the plan?"; lane w886, audited by w903 and w903a; written and merged, not compiled, not run).** A function node runs the function's existing body, so composition adds no
  second implementation. What is removed is mathematics that exists twice: a Session operation beside a function
  of the same name (fft, rfft, logsumexp, lgamma, digamma, softmax, norms, ...), a private copy of a public
  function's mathematics inside another function or an estimator, a gradient rule beside an existing backward, a
  private builder or reader beside the shared one. Each pair becomes one kernel reached two ways, every column
  together (bits may change); a tuned device kernel that won a measurement stays as the one body; a fold that
  cannot be shown free of cost by reading gets its A/B in section G. Function internals are NOT re-expressed as
  programs of nodes (dispatch on a hot path, no kernel removed). Result: part (e) of
  `docs/plans/SCIENTIFIC_COMPOSITION.md`.
- **C8. Classical machine learning composes too (Andrew, 2026-12-25: "I would explicitly make classical ML
  composition part of the objective too. Someone should ultimately be able to combine filtering, PCA, clustering,
  neural networks, regression and statistical analysis in a single computational workflow"; lane w887; written and merged, not compiled, not run).**
  An estimator's `fit`, `transform`, `predict`, `predict_proba`, `score` and its fitted attributes are nodes of the
  same session and the same saved program as a function node and a tensor operation: tensors in, tensors out, the
  estimator's existing body, through the same C interface from every language, written as the reference writes it
  (`pca = s.PCA(n_components=3).fit(x)`, `z = pca.transform(x)`, `labels = s.KMeans(4).fit_predict(z)`).
  **Differentiability wherever it is mathematically appropriate** (Andrew: "Operations such as decision trees can
  still participate in forward computation without requiring gradients"): a fitted linear map, scaler, PCA
  projection, kernel map, a linear / GLM / SVM decision function, a Gaussian process mean, a mixture's log
  density carry a gradient to their input (and, where the fit is an implicit solution, to the training data by
  the solver rules of C3); trees, forests, boosting, nearest neighbours' votes, clustering labels and any step
  whose answer is piecewise constant run forward and refuse `backward` in words naming the step, before any
  gradient is written (or pass a gradient only where the reference's mathematics defines one).
  State (lane w887; written, not compiled, not run): the matrix of the 602 estimators, the estimator node, the rules of
  187 methods of 124 classes, the gradient through four fits, estimators as answers, tables as X, predictions that read
  a session's tensor on the device, 17 verify tests: part (f) of `docs/plans/SCIENTIFIC_COMPOSITION.md`. Left: the smooth
  maps named there at T-f2 without a rule; fits, and scalers and decompositions called alone, read X on the host (T-f6).
  Lane w899 checked every rule and added more (217 methods of 146 classes on its branch; not merged, its audit is running).
  The core binds the public form `s.PCA(...).fit(x)` (lane w888: X and y by position, tests `identity.w888.*`); lane w897
  generates it in every language from the table of (f.b). Lane w907 works on what that form still refuses.
- **C9. Classical ML is refactored onto the composition parts, with CARE (Andrew, 2026-12-25: "we should refactor
  so that existing classical ml uses the composition parts so we don't have duplicate code and are doing things
  cleanly as possible ... make sure that we don't add unnecessary calls inside loops. use care per agents.md").**
  `Pipeline`, `FeatureUnion`, `ColumnTransformer`, the meta-estimators (grid and randomized search, cross
  validation, calibration, stacking, voting, multi-output, conformal wrappers, transformed targets) and every
  estimator that runs another estimator or a public function inside it reach that inner step through ONE
  composition mechanism (the node's direct native call), and the private chaining code each of them carries is
  deleted in the same change. An estimator's inner mathematics that a public function also has (a scaler's
  moments, PCA's SVD, KDE's log-sum-exp, a GLM's link, a metric) is the function's kernel, called directly. The
  binding rule: a fold is made at the level of whole steps (one step, one call), never inside a row, element,
  tree-node, iteration or batch loop; no added call, lookup, copy, allocation, lock or branch anywhere a loop can
  reach; resolve once at construction, call through the resolved entry, pass buffers by view. Every lane's report
  lists, per converted site, the loop it sits in and what the old code did there; an audit lane checks every wave
  against "No refactor adds cost on a hot path" before the compile; a fold that cannot be shown free of cost by
  reading keeps the old body until an A/B (section G) decides it.
  State (lane w887; written, not compiled, not run): Pipeline is converted (`core/member_chain.mojo`). Lane w892
  (written, not compiled, not run): F1 (unions, targets), F2 (stacking, voting), F3 (one unit's answer) and F4 (causal
  exports) of part (f.d) of `docs/plans/SCIENTIFIC_COMPOSITION.md`, with a verify test and a fault arm each; the folds the
  rule forbids are named there. Left: one rounding pass, which waits for its measurement (section G, lane w892).
- **Status board (2026-12-25, night; lane w908, at `lane/w888` `68fa8b1b3c`).** Three words are used: written, compiled, run.
  The needs files and patches of the lanes merged up to batch 3 stay in `docs/plans/handoff-2026-12-25/`; each later lane's
  are in `~/mojolearn-evidence/<lane>/`; the session handoff is outside git:
  `~/mojolearn-evidence/HANDOFF_2026-12-25_NIGHT_COMPOSITION.md`.
  - COMPILED AND RUN, box round r44 (`20f5441019`, before composition): 974 native checks and the C adapter passed.
  - COMPILED AND RUN IN PART, box round r46 (`03cec10c25`: core, rules r1 to r5, fft residency, sparse and text arguments):
    compiled for every target; native 974 of 974, function cases 13,063 of 13,063, 3 of 9,350 member cases red. The verify
    tests of composition did not run, and nothing of composition has run on a GPU.
  - Box round r45 (the 51 verify fixes, no composition) reached its time limit on a shared host and gave no verdict. The
    fixes are in `lane/w888` and still unrun. No box is rented.
  - WRITTEN AND MERGED into `lane/w888`; not compiled, not run: solver rules (w883), syntax (w885), one body (w886),
    estimator nodes (w887), classical ML folds (w892), residency of special functions and distributions (w889), join
    audit (w888), and the lanes of the night:

    | lane | head | what it wrote |
    |---|---|---|
    | w897 | `2b5daf239c` | the adapters' estimator form, with all of its core patch |
    | w893 | `88ed0d58d9` | audit of the special functions' 262 gradient rows: 92 repaired, 3 added |
    | w894 | `7d6404e258` | audit of the distributions' and statistics' gradient rules |
    | w895 | `6e2c6d3f01` | audit of the gradient rules of linear algebra and filters |
    | w890 | `835c3b34cb` | residency of signal (58 functions) and linalg (21) |
    | w891 | `c8773c64ef` | residency of 170 more functions |
    | w898 | `cf1fa54208` | the merge of those six, and one lending mechanism for three |
    | w896, w896a | `32561bf1b4` | audit of the solver rules, and its audit: 9 of 38 checks were wrong and are fixed, 3 forms are served that were refused; then 3 active-set defects fixed; solve_ivp's exact step lengths kept |
    | w900, w900a | `ce0bcced75` | fault coverage of the older families, and its audit: 33 judged tests, 64 arm rows (section C item 9) |
    | w901, w901a | `134f48b2a4` | the saved-model portability test, and its audit (section C3, 1c). Its tool test ran: 33 passed |
    | w903, w903a | `818f58e49e` | audit of the 28 folds of w886, and its audit: 8 defective, all fixed (two could not compile, found by reading; calls once a row, a value or a coefficient inlined); `chol_inverse64` back to n^3 / 3 products; 14 judged tests |

  - WRITTEN, NOT MERGED; not compiled, not run:

    | lane | head | what it wrote | what its merge needs |
    |---|---|---|---|
    | w899 | `897ca2623a` | audit of the estimator rules: 18 wrong of 221 rows fixed, 30 rules added, 27 tests, then its audit's first repairs | its audit w899a is running on the branch. `~/mojolearn-evidence/w899/needs.txt`: item 1, `member_node.mojo` (w907); item 2, the tests of two arm rows (w908, at the merge); item 3, the counts in part (f) |
    | w902 | `c74075fc2e` | 15 composed-workflow tests, 3 member cases, 51 arm rows, 19 patches: the pairs of node kinds that a test chains go from 36 to 222, some of them indirectly; its audit added 8 tests of direct pairs so far | its audit w902a is running on the branch. Then the five arms of `~/mojolearn-evidence/w908/after_w902/` |
    | w904 | `299d963784` | what is in the composition and what is not, for 4,491 functions, 601 estimators, 246 session operations and 431 inner call sites; the hand-off of a made state, the log of a probability block and four more folds; 5 tests | an audit lane (none is started); its 4 patches with their 4 rows; `~/mojolearn-evidence/w904/needs.txt` items 2 to 4; its part (g) of `SCIENTIFIC_COMPOSITION.md` (`plan_text.md`) |

  - RUNNING NOW, each on files of its own: w905 (the lending mechanism and batch 3's join), w906 (the node core, r46's three
    red cases), w907 (the estimator form), w908 (this plan, the arm table, dead code), and the residency of the functions that
    still download: w910 (signal, linalg, fft), w911 (metrics, spatial, model selection and the scores), w912 (interpolate,
    ndimage, integrate, medimg, pde, astro), w913 (sparse, optimize, cluster and the small families).
    Each is followed by its own audit lane.
  - ONE lending mechanism (requirements 1 and 7): `core/session_queue.mojo` (which queue: every family that reads a lent
    array is listed, no run chooses a context, nothing is lent for a call) and `core/device_lent.mojo` (the view, the
    publishing pass, the call's answers). Deleted: `core/device_fields.mojo`, `ctx_lend` / `ctx_lend_back`, `lent_ctx`,
    `DeviceAnswers`, `XD_DEV_LEND`, `pool_exchange`, the branch of `fft_program_ctx`. Per call site, what it paid and pays:
    `~/mojolearn-evidence/w898/lend.tsv`.
  - Found by the integration and fixed: a law given `scale` as a number had half its slope (the graph folded X into a
    product; `identity.w898.gradient-law-numbers`); a discrete law's `k` was looked for under the name `x`; the long line's
    softmax program had no test (`identity.w898.gradient-softmax-long-line`); two w880 fault arms stood in three rows;
    the published entries kept the V10 slot names with a 34th entry.
  - DELETED by lane w908, on its branch: the two-byte sequence store and the input plan only it served
    (`core/sequential_input_plan.mojo`), `x_cluster/affinity_preference_plan.mojo`, their four native check files and one
    fault arm. No public call reached them.
  - OPEN ITEMS, each with the lane that has it:

    | item | lane |
    |---|---|
    | r46's three red member cases: `find_peaks` as a node answers one element (two cases), and the generated default case of `Session.function` has no input | w906 |
    | `w890_needs.txt` items 1 and 2, NOT APPLIED at `68fa8b1b3c`: a device answer for an output of kind `array`; `finite_text` tested on the device. 23 functions wait for the three items | w906, then the conversions in w910 |
    | `w890_needs.txt` item 3, NOT APPLIED at `68fa8b1b3c`: a rank filter that takes a device address (`order_filter`, `medfilt`, `medfilt2d`) | w912, then w910 |
    | the refusal of a solver call lists the arguments a rule serves (`fn_solver_words`); a gradient that a rule forgets is refused, not answered 0 (`RuleBuild.finish`): w896's needs 1 and 2 | w906 |
    | a user's text that holds "@new" or "@state" is never read as an estimator call | w906 and w907 |
    | what a standalone call pays for the session's queue; a test that sees a slot leave the list; Metal is the column that proves the list | w905 |
    | `s.PCA(3)` by position; `s.GridSearchCV(s.Ridge(), ..)`; a data frame given whole; w899's needs 1 (kernel objects in a rule) and 4 (`kernel_` changed after a rule was bound); the credit of `TokenizedCorpus` in `tools/ops/gen_member_schema.py` | w907 |
    | residency of the 899 functions that still download (84 of signal and linalg, 815 others), and a check that none records "gpu" for a run on the CPU | w910 to w913 |
    | the step of a triangular solve in two roundings, where one body does it in one (bits change): `simplex_body`, `bvp_cells` (w913, with `optimize/`), `hull_tables` (w911), `line_cells` (w910), `stats_covariance` (`src/x_prep/`, a directory no lane was given): `~/mojolearn-evidence/w903a/needs.txt` part A | as named |
    | gradients of `linalg.det` at a singular matrix: written (`function_rules_linalg.mojo`, four tests `identity.w921.gradient-det-*`); the two files of w906 take the lines of `~/mojolearn-evidence/w921/needs.txt` item 1 at the merge | w921 |
    | the native check of a freed tensor, and a verify test of a multi-output GradientBoosting with an eval set (section C item 1): written, not run | w921 |
    | w904's tasks (`~/mojolearn-evidence/w904/tasks.md`): text answers, state answers and in-place functions as nodes; fitted objects as arguments; methods that change a state, marked in the schema; a loaded program as a node; the gradient of a network's node; three folds; five groups of derivative rules. Its ten device-read tasks are the work of w910 to w913 | none yet, but fitted and unfitted estimators as arguments, which touch w907 |

- **What to do next, in order.**
  1. DONE, written: batch 3 and the lanes w896, w900, w901 and w903 are merged into `lane/w888`.
  2. The running lanes report. Each gets its audit-and-fix lane; w904, whose audit is not started, gets one too. The items
     with no lane above get theirs.
  3. Merge into `lane/w888`: w899, w902, w904, w908, then w905 to w907 and w910 to w913 with their needs files and arm rows.
  4. Regenerate, every static check (`LOOP RESULT: PASS`), `tools/sabotage_patches_apply_check.py` and the tool tests, then
     ONE compile: the changed units on the laptop, then the box.
  5. One box round after a green compile: the native checks, the adapters and the full verify tier on the CPU column. A red
     case does not stop the tiers after it (in r46 three red cases of 9,350 kept every verify test of composition from
     running).
     The hand constants of w881, w882, w883, w889, w893 and w894 were checked with mpmath (186 values, none wrong:
     `~/mojolearn-evidence/constants-check-1225/result.tsv`), and w896's exactly; w886 and w887 hold no table of
     mathematical constants. Owed: those of w896a and w899 (`constants.tsv` in each lane's evidence).
  6. GitHub build, NVIDIA and AMD boxes, cross-language evidence, the one verification per vendor (about 7,600 references
     to record; about 1,030 differ from older ones and need reconciling), section G's measurements, release.

### E0p. The graph planner (lane w1122, 2026-12-30; docs/ARCHITECTURE.md "Composition")

What the planner does today, with file and line: `~/mojolearn-evidence/w1122/planner.md` (rows: `planner.tsv`). WRITTEN by
lane w1122, not compiled, not run (branch lane/w1122; tests `identity.w1122.*` in
`src/core/schema/verify_lanes.d/planner_w1122.json`, each counting waits, copies or allocations with the executor's own
counters):
- a program's outputs, a branch's outputs and a loop's final state come home with ONE wait (was one an output);
- an optimized, dynamic or profiled run's inputs lie in the session's kept storage (was one zero-filled buffer an input
  a run);
- ONE wait a call for the arrays a session lends an estimator, after the last is lent (was one an array, and a sparse
  array's before its parts);
- a program's component of another session comes device to device (was a download and an upload a parameter a call);
- what an operation declares to the planner has one home, `src/autograd/op_declared.mojo`, which the graph passes read
  (they named operations by bare numbers); Program.inspect writes each node's family.

WRITTEN by lane w1130, not compiled, not run (tests `identity.w1130.*` in
`src/core/schema/verify_lanes.d/planner_w1130.json`): a program's optimized plan and replay inventory are made once for the
program's life, duplicate elimination is one look-up a node; the values of an optimized, dynamic, profiled or device-array
run are placed by their operations' declared lifetimes (`op_lifetime`), and the fixed-shape run's too with the session's
own edit; a control operation's storage is kept from call to call; a run on the caller's device arrays allocates nothing;
every elementwise map read to commute with a copy of words (6 to 12, 48 to 65 and 70, of one operand) runs before an
expansion, chains of them too. Its audit (w1130a, tests `identity.w1130a.*` in `planner_w1130a.json`, one a kind of reader):
an operation that may write in place holds every value's storage until it has run, and no pass merges, rewrites or hoists a
value across such a write; scatter, the special functions, the transforms, attention, the elementwise losses and an
evaluated batch norm declare their lifetimes; a prepared, device-array or control run checks a class loss's codes itself.

WRITTEN by lanes w1131 and w1133, not compiled, not run (tests `identity.w1131.*` in `planner_w1131.json`, `identity.w1133.*`
in `optimizer_w1133.json`): Sequential.predict, a training step, Program.fit's end and a control VJP read back with one
wait, and a predict fills no buffer it writes whole; a chain's step and an operation's result declare what the chain and the
loop read of them; a random operation's stream is its order among the operations that draw, for a program, a scan's cell, a
checkpointed segment and a Sequential of every dtype (BITS CHANGE, every column alike); a gradient is summed in one stated
order. The three lanes are one branch since lane w1135.

OPEN, each with a brief the next agent task starts from (`~/mojolearn-evidence/w1122/next/<name>.md`: what it changes,
the files, the declared properties it needs, the bits consequence, the test that decides it, what it rebuilds):
- `fuse_linear`: matmul -> add -> activation of a captured program into the one LINEAR node (a new rewrite).
- `constant_fold`: nodes that depend on no input run once (a new rewrite; needs `plan_cache` and an invalidation word).
- `metal_member_lend`: an estimator node on Apple downloads X and y where NVIDIA and AMD lend: the one planning
  decision in `identical` that depends on the vendor (a transfer; no bit moves).
- The graph passes are opt-in (`optimize=True`) and have no row in docs/apple-fast/EXPERIMENTS.md: making them the
  default needs the measurement Andrew asks for (section G when he does). (Changed by lane w1176, next paragraph.)

PHASE 2, WRITTEN by lane w1176 (2026-12-30; Andrew: "general automatic training graph optimization, general automatic
kernel fusion, additional fast-specific graph optimizations: we should be doing all of these things"), not compiled,
not run (branch lane/w1176; the designs `~/mojolearn-evidence/w1176/fusion.md` and `step_graph.md`; tests
`identity.w1176.*` in `src/core/schema/verify_lanes.d/optimizer_w1176.json`):
- a run of elementwise operations of a captured program, each reading the one before it, is ONE launch (operation
  `chain`: maps and add / subtract / multiply / divide, up to six steps; the fused launch writes the unfused operations'
  words: the proof per operation is in fusion.md), in a four-element form on a device and with the true work a word on
  the host; where its one launch does not serve a run's shapes the node runs its recorded steps;
- the graph passes run on a TRAINING STEP, on the part no gradient flows through (every value a gradient may reach is
  held: the forward's words, every gradient's sum and every random stream are the captured program's); the step's
  description is made once per set of trained parameters and kept with the program;
- the default run of a program reads the passes' description where they rewrite (it ran the captured program);
- `fast` alone, each behind a define, default off: structural merges through differentiated values, scale factors folded
  across a rounding.
THE DEFAULT (the orchestrator's decision, 2026-12-30, after Andrew asked whether we were too cautious; each pass's class
with its proof: `~/mojolearn-evidence/w1176/passes.tsv`): what only REMOVES work is on without a timing: a program's
default run and the part of a fit's step no gradient reaches compute a repeated operation once, from a description kept
with the program (`-D MOJOLEARN_GRAPH_DUPLICATES_OFF`, `-D MOJOLEARN_GRAPH_STEP_DESCRIPTION_OFF` end it).
WHAT EXCHANGES OPERATIONS FOR OTHERS IS OPT-IN, DEFAULT OFF, until measured (composed views and reshapes, maps moved
before an expansion, the chain: equal bits make a pass eligible to be the `identical` default, the A/B makes it one): `-D MOJOLEARN_GRAPH_CHAIN_FUSION` (the chain) and `-D MOJOLEARN_GRAPH_DEFAULT_PASSES` (the default run and the
fit's step read the passes' description), both accepted by an `identical` build; rows in docs/apple-fast/EXPERIMENTS.md
("written, A/B owed on NVIDIA"), the A/B's lines in `~/mojolearn-evidence/w1176/needs.txt`, the counts in the native
check src/checks/native_tests/autograd_chain_fusion.mojo (built with or without the defines). Without the defines
`optimize=True` runs phase 1's five passes.
OPEN, each with a brief in `~/mojolearn-evidence/w1176/next/<name>.md` (its files and the one test that decides it):
`chain_backward` (a chain a gradient flows through: the activation after a trained layer), `chain_into_reduction`,
`chain_more_steps`, `chain_per_family` (only if Apple's shader compiler refuses the one kernel), `chain_fma_fast`,
`fuse_linear`, `constant_fold`, `training_memory_plan`,
`sequential_chain`, `audit_tests_after_default`.
WRITTEN by lane w1195, `fast` alone, each a define, default off, A/B owed: the fold's chains in four sums
(MOJOLEARN_NEURAL_FAST_FOLD_WIDE), the staged leaf in the shipped fast set (MOJOLEARN_NEURAL_FAST_FOLD_STAGED), half
precision placed in a captured program (MOJOLEARN_GRAPH_FAST_PRECISION).
WRITTEN by lane w1194 (2026-12-30) and read by the Fable lane w1201, not compiled, not run; each gives the same words in
an `identical` build (proofs in `~/mojolearn-evidence/w1194/backward_reuse.md` and `higher_order.md`; the read:
`~/mojolearn-evidence/w1201/read_w1194.tsv`). One experiment, default off, A/B owed: `-D MOJOLEARN_NEURAL_KEEP_INTERMEDIATE`
(`backward_reuse`: silu, the tanh gelu and mish store the word their backward computed again; the exact gelu's is another
word and is not reused). Two defaults that remove work only, each with an off switch: vjp, jvp and hvp differentiate the
way to the asked tensors alone (`-D MOJOLEARN_GRAPH_ASKED_GRADIENTS_ONLY_OFF`) and a derivative rule's program computes a
repeated value once (`-D MOJOLEARN_GRAPH_RULE_VALUES_ONCE_OFF`). In every build vjp, jvp and hvp now leave the stored gradients as they are: a
backward after one of them added to what the product had written.

## E1b. Block-scaled FP8 and FP4 as storage profiles (Andrew, 2026-12-26: "lets do the easy tier RIGHT NOW in this release")

SWEPT 2026-12-28. DONE in the sources; compiled for the host and Metal, on the CPU in r51. WAITS: the release's GPU columns.

In 0.9.2, in the integration branch before its one compile. Lane w946, then its audit-and-fix lane w946a.

- **What:** tensors packed as small floating elements with one shared power-of-two scale per block, after the public
  Open Compute Project "OCP Microscaling Formats (MX) Specification" (v1.0): MXFP8 (elements E4M3 and E5M2), MXFP4
  (elements E2M1), blocks of 32 elements, an 8-bit power-of-two scale (E8M0) per block. Pack (float32 to the profile)
  and unpack (the profile to float32), on the host column and as device kernels, beside the int8-rows and bf16
  forms that exist (`gemm/host/gemm_lowbit_oracle.mojo`, `x_decomp/lowbit_host_run.mojo`).
- **Contract:** unpack is exact in float32; pack uses ONE stated rounding rule and ONE stated rule for a block's
  scale, both as the specification states them, in integer logic, so the same bits come out on Apple, NVIDIA and
  AMD and on the host column.
- **Not in this item:** computing on tensors held in these profiles (the "medium tier": every place that admits a
  number type) and the hardware's native FP8 / FP4 arithmetic (a `fast`, NVIDIA-only path that waits for Mojo).
  Both stay unstarted until Andrew says.
- **State (lanes w946 and w946a, 2026-12-26; written, not compiled, not run):** `linalg.to_mxfp8(x, element='e4m3', *,
  saturate=True)`, `from_mxfp8(codes, scales, element='e4m3', *, count=None)`, `to_mxfp4(x)` and `from_mxfp4(codes, scales,
  *, count=None)`. `saturate=False` is the overflow method section 5.3.1 requires beside saturation for 8-bit elements;
  5.3.3 requires saturation alone for 4-bit ones, which have no code for the other. One body (`src/gemm/mx_cells.mojo`), its host column (`gemm/host/mx_host.mojo`) and its device kernels (`gemm/mx_device.mojo`),
  operations 3 to 6 of the fp8 table (`mojolearn.fp8.functions.v1`, `gemm/operand_fn_entry.mojo`; lane w954 moved them out of
  the linear algebra's entry and tables), so an edit of a `gemm/mx_*.mojo` file rebuilds unit `operands` alone.
- **The byte language model takes these packed tensors (lane w965, 2026-12-27; written, not compiled, not run).**
  `LanguageModelTrainer.for_inference(parameters, element='e4m3')`: a matrix is two uint8 entries under its name, the codes
  and the scales `to_mxfp8` / `to_mxfp4` answer (Python: the pair itself as the dict's value). The model names the one
  element format its packed tensors hold, so no dtype and no weight object was added. The CPU column decodes into its
  float32 parameters; a GPU column keeps the bytes as given and decodes on the device (`training/byte_lm_packed.mojo`,
  `byte_inference_open_packed`). Both reach the conversion through `training/seam_mx_unpack.mojo`, which unit `operands`
  answers, so the byte-LM unit compiles the formats' words (`gemm/mx_words.mojo`) and no conversion (audit w965a). Both
  numeric modes run this one load. Codes in the wrong 8-bit format cannot be told from the right one: `element` decides.
- **Done when:** the functions are reachable through the C interface and every adapter, verify tests with values
  worked by hand from the specification and fault arms exist, and the round's CPU column and the release's GPU
  columns agree.

## E1c. FP8 computation and FP8 training in `identical` (Andrew, 2026-12-26: "i want to do the fp8 stuff except NOT FOR FAST")

SWEPT 2026-12-28. Phases 1 and 2, every operand format and 'float64' DONE in the sources; compiled for the host and Metal
(the largest kernel 14,671 instructions), on the CPU in r51; w985 widens their tests. WAIT: the release's GPU columns, and the
training experiments when Andrew asks.

In 0.9.2, in the integration branch before its one compile. Phase 1 lane w950 and its audit w950a; phase 2 lane w951
and its audit w951a; the experiments are runs the orchestrator makes after the compile.

- **Andrew's limits, verbatim in substance:** not for `fast`, unless it can be done with Mojo / MAX's own supported
  API; if it cannot, `fast` is not done, or a `fast` call of these functions is the same computation as `identical`.
  Care (no call added inside a loop that the old code did not pay). Untangled (nothing made to compile together or
  verify together that was separate). An audit-and-fix lane after every lane.
- **Phase 1, identical FP8 computation:** ONE numerical definition of each element format, the same on every
  vendor and on the CPU, taken from the public specifications (E4M3 and E5M2 as section E1b's pack and unpack define
  them), never a vendor's hardware encoding (NVIDIA's and AMD's hardware FP8 differ in bias, largest value, negative
  zero and NaN). Matrix multiplication with FP8 operands decoded inside the kernel and accumulated in float32 in the
  existing fixed order, float32 answers. No native FP8 instruction is used.
- **Phase 2, FP8 training for one model family:** forward weights and activations as E4M3 operands, backward
  gradient operands as E5M2, float32 accumulation, float32 master weights, optimizer state, normalization and
  softmax; the scaling rule for operands and gradients stated once. The claim to show: the same training trajectory,
  bit for bit, on Apple, NVIDIA, AMD and the CPU.
- **Not in this item:** native FP8 hardware arithmetic (it would need sm_89 builds, differs by vendor, and is `fast`
  only: it waits for a supported Mojo / MAX API and Andrew's word); FP4 computation; FP8 across the whole training
  surface.
- **Done when:** the functions and the one model family are reachable through the C interface and every adapter,
  verify tests with values worked by hand and fault arms exist, the CPU column is green in the round, and the
  release's GPU columns agree. The training experiments for the paper are run on the published build's rules
  (section G), when Andrew asks.
- **State of phase 1 (lane w950, 2026-12-26; written, not compiled, not run):** `linalg.matmul_fp8(a, b, *, scale_a,
  scale_b, element_a, element_b, transpose_a, transpose_b)`, `to_fp8(x, element='e4m3', *, saturate=True)` and
  `from_fp8(codes, scale=127, element='e4m3')`. An FP8 operand is uint8 codes in E4M3 or E5M2 (section E1b's cells,
  `src/gemm/mx_cells.mojo`) with ONE scale byte for the whole tensor: a transposed operand is then the same codes and the
  same scale read with other strides, and the scale is one word a thread reads once. One body
  (`src/gemm/operand_cells.mojo`: the float32 profile's leaves, steps, flushes and fold, the two loads decoded), its host column
  (`gemm/host/operand_host.mojo`) and its device kernel (`gemm/operand_device.mojo`, one thread a cell). The contract, and the
  native checks' main test on both columns: the product equals `linalg.matmul` of the unpacked operands bit for bit.
  A table and a library unit of its own (`mojolearn.fp8.functions.v1`, `gemm/operand_fn_entry.mojo`,
  `capi/split/unit_operands.mojo`): an edit of an FP8 file rebuilds that unit alone; no file of the float32 product was
  edited. `fast` runs the same computation (no fast-only branch). What phase 2 needs of it:
  `~/mojolearn-evidence/w950/PHASE2_INTERFACE.md`. The device product has the flat plan only (one thread a cell); a
  tiled plan that decodes into a tile's shared memory is a speed question for after the first measurement.
- **State of phase 2 (lane w951, 2026-12-26; written, not compiled, not run):** the family is the multi-layer
  perceptron (`MLPRegressor`, `MLPClassifier`: family 19, the smallest whose forward and backward are dense products,
  already through the C interface and every adapter), with the parameter `operand_format` (`'float32'` default,
  `'fp8'`): a parameter of the existing estimators, no second estimator. THE SCALING RULE is stated once, in
  `src/sequence/operand_mlp_step.mojo`: a layer's input activations and its weights are packed E4M3, the gradient at its
  pre-activation E5M2, each tensor whole with one power-of-two scale (phase 1's `operand_scale_byte` of its largest magnitude,
  `operand_element_code` an element: `fp8_scale` and `fp8_pack_word` until lane w972); a layer's three products (forward, weight gradient with the activations read
  transposed, gradient below with the weights read transposed) are phase 1's product on the codes, then the family's
  own float32 follower; the intercept gradient, the L2 term, the activation derivative, the loss and the optimizer are
  float32; packing is the identity in the backward (straight-through). On a GPU the packs, their scale words and the
  products are enqueued on the fit's own queue with no wait and no host read. How it is wired: the form of a fit's
  layer products is a type parameter of the family's ONE loop (`sequence/mlp_fit.mojo` `MLPStep`: `MLPStepF32` is the
  calls the loop made before, `MLPStepFP8` the FP8 form, which that file does not import); the FP8 model table
  (`sequence/operand_model_entries.mojo` over `operand_model_host_body.mojo` and `operand_model_device_body.mojo`) instantiates the loop with it in a
  library unit of its own (`capi/split/unit_operandsnn.mojo`), and the member (`training/mlp_member.mojo`) calls that
  table through a seam when the state's NEW word 21 says FP8, chosen once a public call. An FP8 edit rebuilds unit
  operandsnn (and unit operands for a phase 1 file) and no float32 unit, and an edit of operandsnn re-records its own
  verify tests only (lane w955: the unit map's `opt_in`, `tools/ops/opt_in_units.py`: the tests that ask for
  operand_format='fp8' are in operandsnn's table, and its seam is no reach of nnmodels). An edit of
  a phase 1 file re-records operands' own tests, the sessions that call its functions alone among them (the map's
  `session_tests`), and no other session test. The language models given packed tensors (a `load_parameters` given a
  tensor as codes and scales) are the tests of unit lmunpack, which holds the block-scaled unpacking of a model's load (its
  `opt_in`, lane w969 and its audit): an edit of the block-scaled formats records them again and no other language-model
  test, and an edit of the language model none of the formats' functions. `fast` runs the same computation. Tests: the native
  check `checks/native_tests/fp8_mlp_check.mojo` (the layer contract and every gradient against
  decode(pack(.)) and the float32 profile's product; a three-epoch fit by hand in both forms; a device executor
  against the host executor), `core/schema/verify_lanes.d/mlp_w951.json` (one answer by hand, two
  fitted-state tests), `capi/tests/member_cases_w951.json`, five fault arms. The integrator's rows
  (the unit map, the layering, the generators) are `~/mojolearn-evidence/w951/needs.txt`. Owed after the compile:
  the training experiments (quality of FP8 against float32 fits), run by the orchestrator when Andrew asks.
- **Every operand format (lane w970, 2026-12-27; Andrew: "why don't we just do ALL of the numerics? bf16 fp16 int8
  etc.... and do it now"). Written, not compiled, not run.** `operand_format` of MLPRegressor and MLPClassifier takes
  'bfloat16', 'float16', 'fp4', 'int8' and 'int15' beside 'float32' and 'fp8': ONE step body
  (`sequence/operand_mlp_step.mojo` `MLPStepOperands[FORMAT]`, the format a compile-time parameter, the 'fp8'
  instance the statements it was), one cell file (`gemm/operand_cells.mojo`: the floating formats through the float32
  profile's fold, the integer formats as exact Int32 / Int64 sums rescaled once), one scale rule a tensor for every
  scaled format, one entry a format in unit operandsnn (the unit map's `opt_in` takes a set of values). No vendor's
  reduced-precision matrix hardware is used by any of them, which is why each is the same bits on every column.
  `linalg.matmul_fp16` and `linalg.matmul_fp4` are the layer's pack and product as functions (unit operands);
  `linalg.matmul_fp64` is the binary64 product over the float64 words (a unit of its own, doubles). 'float64' is NOT
  yet a value of `operand_format`: the fit's loss block, optimizer, followers, softmax and column means are float32
  launches and its parameter, gradient and fitted blocks float32 words; a binary64 fit is all of those again in
  64-bit words (a second family form, not a step form): the lane after the audit builds it from
  `~/mojolearn-evidence/w970/FLOAT64_MLP.md`. Audit w970a: the files, seams and units are named for every format (they
  were `fp8_*`, `fpeight`, `fpeightnn`, `fpsixfour`); one bfloat16 kernel for linalg.matmul_bf16 and the step
  (`gemm/bf16_kernel.mojo`), one float32 fold and one integer sum for linalg's low-bit products and the operand formats
  (`gemm/fold_cell.mojo`, a leaf that knows no reduced format, so the float32 units compile none); a NaN in an integer
  tensor makes its products NaN; int15 goes on past the ends of its profile's power of two; a very large product on
  Apple is launched in slices (`gemm/launch_slices.mojo`). The table for the paper, the per-site CARE list, the
  provenance and the integrator's rows: `~/mojolearn-evidence/w970/` (FORMATS.md, care_sites.tsv, costs.tsv,
  PROVENANCE.md, needs.txt). Tests: `checks/native_tests/operand_formats_check.mojo`, `operand_formats_gpu.mojo`,
  `f64_gemm_check.mojo`; `core/schema/verify_lanes.d/mlp_w970.json` (five judged answers by hand, ten fitted-state
  tests) and `linalg_w970.json`; `capi/tests/member_cases_w970.json`, `function_conformance_w970.json`; twelve
  fault arms. Owed after the compile: the training experiments of each format, when Andrew asks.
- **operand_format='float64', and the formats as one table (lane w972, 2026-12-27). Written, not compiled, not run.**
  'float64' IS a value of `operand_format` now (the sentence above was true until this lane): the forward, the
  backward, the loss, the followers and the optimizer of MLPRegressor and MLPClassifier in IEEE binary64, float64
  masters, the same bits on every column (a layer's product is `linalg.matmul_fp64`'s cell; on Apple the
  software doubles). ONE FLOAT64 PRODUCT RULE (audit w972a): one chain of fused multiply-adds, which a float64
  `Sequential`'s linear layers already were in 0.9.1; matmul_fp64 rounded its products first until then. ONE loop: `sequence/mlp_fit.mojo` gained two
  compile-time words on its step trait (`WIDE`, `WORDS`); the float32 and reduced-format instances compile the
  statements they had. The binary64 bodies are `sequence/mlp_d64_ops.mojo` (one kernel body an operation, host and
  device) and the step `sequence/mlp_f64_step.mojo`; they are in a library unit of their own, **doublesnn**
  (`capi/split/unit_doublesnn.mojo`), so an edit of them rebuilds no float32 and no reduced-format unit. X and y are
  taken as float32 and widened exactly; the start is the float32 fit's Glorot draws widened; `coefs_`, `intercepts_`,
  `loss_curve_`, `loss_`, the regressor's predict and predict_proba / predict_log_proba are float64 (scikit-learn's
  dtype for a float64 fit); a fitted model keeps its width (a change at partial_fit or a carried block is refused in
  words). Refused in words: a layer of 2^30 or more weights. THE FORMATS ARE ONE TABLE: `src/core/operand_formats.mojo`
  (a row a format: spelling, word, unit, forward kind, gradient kind) over `src/core/operand_kinds.mojo` (a row an
  element kind: bits, integer, sum, scale, bound). The member's parse and refusal text, the seam (one entry id a unit,
  the word an argument), the units' entries (`comptime for` over the rows), the cells' predicates and the unit map's
  opt-in values (`tools/ops/opt_in_units.py` `values_of`) read it; the per-format dispatch files, six seam ids and two
  copied lists are gone. An eighth format is one row there, its spelling in `core/schema/mlp.json` and its tests.
  The functions named `fp8_*` that serve every format are `operand_*`. Tests: `checks/native_tests/f64_mlp_check.mojo`
  (by hand, the layer contract against the public binary64 product, host == device, refusals),
  `core/schema/verify_lanes.d/mlp_w972.json` (two judged answers by hand, two fitted-state tests),
  `capi/tests/member_cases_w972.json`, five fault arms. The table for the paper, the per-site CARE list, the
  provenance and the integrator's rows: `~/mojolearn-evidence/w972/`.

## E2. A name runs what it names; where a call ran (lane w749, 2026-12-23; AGENTS.md part 2 of that name)

SWEPT 2026-12-28. DONE since the text: least_squares and curve_fit whole on the device, a covariance sigma included (lane w842,
`optimize/lsq_whole.mojo`); QuantileRegressor's named linear programs (w747b); the list of untested method words is empty
(cc0ace4889); `gesdd` and `gesvd` both documented as one decomposition; the notices are judged by tests of many families.
`knn_graph`'s 12,288 rows is 2 x 16 probes x 384 rows a list, the plan's own constants and no benchmark's shape: it stays. DECIDED:
nnls's active set on the n x n triangle, `'rbc'` in the radius estimators, and the serial walks of
`~/mojolearn-evidence/w842/host-kept.tsv` stay on the CPU, each with its notice or limit. E3 is written (lanes w996, w1006);
OPEN: the lines of the table at the top that name E2.

The inventory is `~/mojolearn-evidence/w749/inventory.tsv` (every method-like parameter and every host body of lanes
w729 to w746 and their neighbours, with its verdict). What that lane fixed is in its commits; what follows is the
work it could not confine, each with its files, its design and its owner. Until an item is done its call refuses
or reports in words: none is silent.

THE ONE WAY A RESULT SAYS WHERE IT RAN: `src/core/host_ran.mojo`. A GPU library that computes a data-sized part on
the CPU adds one notice in the words `mojolearn <name>: <part> ran on the CPU for this GPU request: <why>` (a
function: on its RESULT's notices; a member: the fit notice `MEMBER_NOTICE_HOST_RAN`, code 50, with a part of
`HOST_RAN_PART_*`). A GPU-column case of the C replay reads it (`capi/tests/function_gpu_cases_w749.json`). Every
lane uses these words; none writes its own. Which solver ran: the reference's own field (`message`, `method`), in
the words of `solver_ran_text` where a word left the choice to the library.

- (lane w749b, written, not compiled, not run; owner of what is left: the audit lane of w749b)
  `optimize.least_squares` and `curve_fit` on the device. `LsqProblem` (`src/optimize/lsq_body.mojo`) has a POINT
  form: `usermodel/point.mojo` turns the residual program into a plan one thread evaluates for ONE data point (and
  its n forward-mode derivatives); `optimize/lsq_device.mojo` runs a trial point's cost (one thread a point, then a
  blocked sum of fixed order) and an accepted point's [J | r] (one thread a point) and reduces it by the tree's
  device QR to the (n + 1) x (n + 1) triangle, the only words the trust-region drivers read; `optimize/lsq_point.mojo`
  is the host twin of the same cells (`optimize/lsq_cells.mojo`) for a CPU library. The result's `fun` and `jac`
  come home once. Bits change on both columns (the sums' order, the reduced model). LEFT, each with its notice kept
  and its reason in the notice: (1) a program whose residuals are not one expression a data point (a sum or matrix
  product ACROSS the residuals, a transpose of a per-point value, a value larger than the unknowns that is not one
  word a residual: `usermodel/point.mojo` `um_point_plan`'s refusals) keeps the one-thread evaluator
  (`lsq_body.mojo` `LsqProblem._residuals`); its device form is one thread a Jacobian column
  (`usermodel/eval.mojo` `um_jacobian_column` as a kernel over a device scratch of the plan's S words), not
  written; (2) `curve_fit(sigma=<covariance matrix>)` (`lsq_fn_entry.mojo` `_curve_fit`, WEIGHT_LOWER): the m x m
  Cholesky (`opt_cholesky`) and the forward solves of r and of each Jacobian column (`lsq_body.mojo` `_weigh`,
  `pmx_forward_solve`) need the cholesky family's device factor and triangular solve. Also left: no verify test
  states the whole form's notice PRESENT on a GPU library only (a Session lane's oracle form takes
  `{"name", "absent": true}` since this lane, not a column); a point problem's scratch is `2 T + 3` words a point
  for a plan of T compact words, launched in ranges under `OPT_WS_WORDS`.
- (audit w749a and lane w749b, written, not compiled, not run) `optimize.nnls`: a problem with more rows than
  columns is reduced by one QR factorization of [A | b] on the column's device (`lsq_body.mojo`
  `nnls_reduce`, `nnls_device_reduce`), then the active set works on the n x n triangle. A problem with NO MORE ROWS THAN COLUMNS
  (lane w749b) keeps A on the device, which answers the columns' norms, the dual A^T (b - A x) and each passive
  set's QR (`lsq_body.mojo` `nnls_wide`, `optimize/nnls_device.mojo`, host twins beside the loop); its notice and
  the GPU case that read it (`capi/tests/function_gpu_cases_w749.json`) are gone, and
  `identity.fn-optimize-nnls-leaves` requires `notices` absent. Bits change for these shapes. Left: the active
  set of the reduced n x n triangle (and each passive set's back substitution) is on the CPU: words of the unknowns'
  count, none of the rows'.
- (lane w759, 2026-12-23) what a device request of `scipy.optimize` / `solve_ivp` still does on the CPU, one row a
  function: `~/mojolearn-evidence/w759/where.tsv`. Open there: `optimize.differential_evolution(init=<array>)` maps
  the caller's population into the unit cube on the CPU before its upload (`optimize/global_fn_entry.mojo`
  `_unit_words`, one pass; a unit launch over the uploaded words would do it); the CPU orders `lsq_linear`'s matrix by
  columns and `quadratic_assignment`'s matrices by its nodes before the upload (`optimize/tools_fn_entry.mojo`
  `_by_columns`, `_in_order`, across the host's workers); and `solve_ivp` turns the answer's (time, state) rows into
  SciPy's (n, m) after the download (`optimize/ivp_fn_entry.mojo` `_state_field`, across the host's workers). Each is
  a copy that reads a word once beside a bus transfer of the same words. `quadratic_assignment`'s Sinkhorn scaling
  of `P0='randomized'` is one device thread (`optimize/qap_body.mojo` `fq_random_unit`): a launch a half-sweep, one
  thread a row or column, is the same fold in the same order.
- (lane w749b, written, not compiled, not run; owner of what is left: the audit lane of w749b) the tree words
  `algorithm='kd_tree'` / `'ball_tree'` are served everywhere through ONE entry, `src/cluster/neighbor_search.mojo`:
  the neighbour estimators and `LocalOutlierFactor` (audit w749a), and now `DBSCAN` and `cluster.dbscan` (radius
  lists into `dbscan/impl/given_neighbors.mojo` `dbscan_fit_given`), `HDBSCAN` (k-NN distances into
  `compute_core_dists`' `given_dists`), `OPTICS` and `cluster.compute_optics_graph` (`optics_graph`'s `knn_given`),
  `Isomap` and `LocallyLinearEmbedding` (`IsoPlan` / `LlePlan` `given_idx`, at fit and at transform) and
  `KernelDensity` (the tree's own density sum, `neighbor_tree_density`). The fused brute-force fits are the calls
  they were (one compare a fit). The walk kernels leave a row out of its own neighbours on the device and write
  into caller buffers (`tree_knn_walk[CELL, OTHERS]`, `space_tree_knn_into` / `_device_into`). Left, each a named
  refusal or a stated limit, none a silent substitution (lane w997 and audit w997a, written: `Isomap(radius=..., neighbors_algorithm=<tree>)`
  is served from one radius query, both manifold states keep the tree of their fit, and on a GPU no consumer's
  tree answer comes to host memory): `'rbc'` in the radius estimators; a DBSCAN tree fit
  holds its radius lists as one CSR (2^31 - 1 pairs); DBSCAN / HDBSCAN with a `devices` list under a tree word
  were not read; `KernelDensity` under a tree word with `atol = rtol = 0` runs the estimator's own exact sum (the
  tree module's rule for a zero tolerance) and `score` is always the exact sum; Isomap and
  LocallyLinearEmbedding have no `leaf_size` (scikit-learn's 30). `'auto'` is the brute-force search in every build without
  `-D MOJOLEARN_NEIGHBORS_FAST_AUTO_TREE` (the cost rule of `neighbor_auto_takes_tree`, wired for the neighbour
  estimators and LocalOutlierFactor only, unmeasured: section G).
- (lane w749b: the rows audit w749a left judged from the schema only are read; the list with file:line is
  `~/mojolearn-evidence/w749b/inventory_w749b.tsv`) Settled genuine or refused by their bodies: the linalg drivers,
  LogisticRegression, CalibratedClassifierCV, PowerTransformer, ARIMA / GARCH / VAR, the HMM decoders, conformal,
  the stats rank and test methods, hierarchy linkage, the matrix-function methods. Shared, with the sentence now in
  the doc: `linalg.solve(assume_a='banded')`, Ridge's `solver_` (its 'lbfgs' is block principal pivoting; since audit
  w768a 'svd', 'lsqr' and 'sparse_cg' run their own solvers, and since lane w1289c 'sag' and 'saga' do),
  `knn_graph(method='ivf')` below 12,288 rows with default lists and probes (it runs the exact search), `woe_binning`'s three exact solver names. TSNE's doubt is closed
  (the doc says the repulsion is exact, scikit-learn's angle 0). FIXED: Leiden / PhenoGraph
  'ModularityVertexPartition' ran RBConfiguration's quality under a resolution; it has its own code and refuses a
  resolution other than 1 (`neighbors/neighbors_graph_run.mojo` `xn_leiden_named_quality`). DOUBTS for the
  orchestrator: `linalg.svd`'s DEFAULT word 'gesdd' names LAPACK's divide and conquer and one-sided Jacobi runs
  (only the refusal of 'gesvd' says so: the doc should, or the default word should be this library's own); the
  12,288-row rule of `x_ann/knn_graph_plan.mojo` is a constant of the plan (2 * KG_PROBES * KG_ROWS_PER_LIST), not
  examined against "No dimension targeting"; `stats.<continuous>.fit`'s method words are lane w745's branch
  (`x_prep/stats_fit_entry.mojo` is not on `lane/w749`), not read.
- (owner: the audit lane of w747) `QuantileRegressor(solver='highs')` runs ADMM on the quantile loss
  (`src/core/schema/xlinear.json`, the row's note; `src/x_linear/quantile.mojo`), which reaches the linear
  program's solution to `tol` and not exactly; the doc says so. With w747's dual simplex and interior-point bodies
  the quantile linear program is solved by the method its word names (`'highs'`, `'highs-ds'`, `'highs-ipm'`), or
  the default word becomes this library's own name for what runs and `'highs'` is refused, as `FactorAnalysis`'
  `'randomized'` now is.
- (owner: the audit lane of w748, which owns the cluster_ext family) `SpectralCoclustering` /
  `SpectralBiclustering(svd_method='arpack')` on a GPU library downloads the q x q Gram matrix and uploads it again
  once a fit, because it is made on the linalg stack's device context and the Lanczos runs on the spectral family's
  (`src/cluster/bicluster_lanczos.mojo`, COST). No arithmetic is done on the host, but the matrix crosses the bus
  twice inside one GPU fit: hand the buffer over on the device (one context, or the device hand-off of
  `core/member_device_io.mojo`).
- (audit w743a, written, not compiled, not run; read again by audit w761) the `datasets.make_*` generators and
  `DummyClassifier` / `DummyRegressor` run on the column asked for (`randstreams/datasets_device.mojo`,
  `x_prep/dummy_device.mojo`); the host makes a call's few tables. `HOST_RAN_PART_DUMMY` has no producer left.
- (lane w830, 2026-12-24, written, not compiled, not run; every function's class and count:
  `~/mojolearn-evidence/r35-fails/w830-device-table.tsv`, the tasks with file and line: `w830-findings.tsv` beside it) What
  a GPU request still does on the CPU, said in a notice: the ordering and the elimination tree of `spsolve`, `inv`, a
  sparse `expm` and `norm(ord=-2)`; the rows' levels of `spsolve_triangular` and `splu_solve`; the mean leaf values of
  `partial_dependence`'s 'recursion'; every evaluation of
  a one-number search whose program holds an array of data (task: a device body for one point). String work of the text
  vectorizers stays on the CPU (the texts and the vocabulary are host texts); the matrix' arithmetic is on the device.
  `lobpcg`'s Cholesky factor and products of at most three times the block's rows stay on the CPU; its device eigensolve
  is not timed.
- (audit w761; `~/mojolearn-evidence/w761/where.tsv` has every row) what still passes through host memory inside a GPU
  request of the clustering, neighbours, decomposition and Gaussian process work of 2026-12-23. No arithmetic is done
  on the host in the first three; each is a bus crossing with its design. (1) A TREE'S ANSWER for another stage
  (`cluster/neighbor_search.mojo`): DBSCAN's columns, HDBSCAN's and OPTICS' distances, LocalOutlierFactor's, Isomap's
  and LLE's neighbours come to host words and go up again for the next stages. Design: `space_tree_knn_device_into`
  and `space_tree_radius_device` answer their device buffers (they hold them already) in a move-only struct with the
  context, and each family's given form (`dbscan_fit_given`, `compute_core_dists` `given_dists`, `MRun`'s pool id, the
  LOF plan) takes that buffer in place of an address; the families' process contexts differ, so the hand-off is
  `core/member_device_io.mojo`'s. (2) `FeatureAgglomeration.fit` (`hierarchy/hierarchy_member.mojo` `_features_fit`)
  turns X on the device, downloads it and uploads it for the merge tree: the transpose belongs in the x_cluster
  entry's own `put_addr` (one launch after its upload). (3) A GPU BernoulliRBM fit gathers each contiguous batch into
  a buffer of its own (`x_decomp/rbm_run.mojo` `rbm_train`, one launch a step) because a kit operand is a pool id with
  no offset: an offset word on XD_DEV_GEMM and XD_RBM_PHASE removes it. (4) The binary targets of a one-vs-rest
  GaussianProcessClassifier's FIT are made on the host, n compares a class (`gaussian_process/gp_native_device.mojo`
  near :442, `unnorm.mojo` `gpc_ovr_targets`); its optimizer makes them on the device since audit w761
  (`gpc_optim.mojo` `gpc_target_kernel` over the class codes, uploaded once): the fit's entry takes the same kernel.
- (owner: the orchestrator, one command, then every lane) the served method words that no test passes.
  `python3 tools/ops/check_method_words.py --write-owed` writes `tools/ops/method_words_untested.tsv` once; the merge
  check `mwords` then fails on a new untested word and on a row whose word a test now passes. Each row is a verify
  test owed (a tiny fixture that passes the word and judges an answer), opened by the family's next lane.
  Audit w768a (2026-12-23) wrote a case for every signal, optimize, quadrature, linear algebra, recurrent-optimizer,
  SOM, FlowSOM and SCVI word it could work by hand; run `--write-owed` again to shorten the list. STILL OWED, and what
  each needs: CSP / SPoC `transform_into='csp_space'`, CategoricalHMM, MiniBatchSparsePCA 'cd', NCA 'lda',
  GraphicalLassoCV 'lars', CrossConformalRegressor 'base' / 'minmax', the five Theta models' 'additive',
  power_transform 'box-cox', rank_genes_groups, scorecard_points 'min_max', `trim_propensity` 'crump', TreeExplainer
  'auto', RandomSurvivalForest 'log2', SpectralCoclustering 'random', SGDOneClassSVM 'auto', the 'lobatto' grids (a
  small fixture worked by hand or a reference value); CyclicLR 'exp_range', Embedding `plan`, SAGEConv and mpnn
  'add', TransformerBlock's four `mlp` words, `kaiming_uniform_` 'fan_out', LanguageModelTrainer and Worker schedules
  (a Session, trainer or checkpoint fixture); SCVI 'gene-label' (labelled cells); MCMC `chain_method` (two chains
  against one another); `validation_curve` `error_score`, solve_ivp 'RK45' by name, partial_dependence 'brute',
  FeatureHasher's input types, `lowbit.pack_one`, monte_carlo_integrate 'const', spatial_neighbors 'generic',
  set_numeric_profile, recipe `predict_on`, GradientBoosting `nan_mode='Forbidden'` (one call each); woe_binning's
  and woe_transform's remaining words; the stats words (the statistics lanes); `ecg.calc_rr` `qrs_units='seconds'`
  has no C form (refused by `c_refused`, which the check does not read as a refusal yet).
- (audit w749a, written, not compiled, not run; owner of the rest: each family's next lane) a verify test can now
  state "this notice is present / absent" and "on this column only", once for every family: an expectation entry
  takes `"column": "cpu" | "gpu"` and `"absent"`, and an attribute named `notices` reads the fitted state's notice
  texts (`core/verify_types.mojo` VERIFY_EXPECT_ON_CPU / _ON_GPU, `core/verify_run.mojo` `_entry_here`,
  `tools/ops/gen_verify_table.py`, `gen_member_schema.py`). Used once: `identity.birch.tree` requires Birch's
  host notice on a GPU library and its absence on a CPU one, with the arm `w749a-birch-host-notice-dropped`. Which
  solver ran is read as the estimator's own attribute (`execution_` of the neighbour estimators; a one-iteration
  fit separates the GLMs' solvers). Owed: the same two entries on a verify test of every other producer of
  `MEMBER_NOTICE_HOST_RAN` (Dummy*, when w743's audit adds it). Lane w749b: the verify tests of `least_squares`,
  `curve_fit` and `nnls` require `notices` ABSENT (a Session lane's oracle form takes `{"name", "absent": true}`:
  `tools/ops/gen_member_schema.py` `lane_expect_oracles`, `gen_verify_table.py` `oracle_lines`; both edited, not
  run); since lane w842 no form of them runs on the CPU of a GPU library, so the arm that provoked the notice is gone
  and `w842-whole-residual-gpu` takes its place; and a solver MISREPORTED is armed through the same form
  (`w749b-neighbors-tree-reported-brute`: `execution_` judged after the query). The C function cases
  (`tools/ops/gen_function_schema.py` CASE_EXPECT_KEYS) still take no `absent`.

### E3. One large linear program on many device threads (lane w747a, 2026-12-23; WRITTEN, not compiled, not run)

STATUS (lane w1006, 2026-12-28): the float64 methods are written by lane w996 (`optimize/lp_drive.mojo`), `'pdlp'` and the
portfolios' CVaR programs by lane w1006 (`optimize/pdlp_drive.mojo`), under one cost rule (`optimize/words.mojo`
`opt_lp_spread`). What stays open is the compile, the tests `identity.fn-optimize-lp-*.many-threads` on a GPU of each
vendor, and the measurement of the rule's constants when it is asked for (with it `optimize/lsq_small.mojo`
SMALL_FOLD_WORDS, the rule by which an iteration of `lm` and `trf` is one launch a step: audit w1006a's needs.txt has the
command). The text below is the design as it was asked.
STATUS (lane w1038, 2026-12-29): `'pdlp'` runs PDLP's adaptive step (accept / reject, the two-exponent update; a
rejected step is done again from the kept point) and its step-weighted average; the constant step and its norm bound
are removed (`optimize/lp_body.mojo` `_pd_judge`, `_pd_step`; R1 to R6 there state the paper's rule line by line:
audit w1038a made the first step 1 / max |K_ij|, took the interaction's magnitude and the count of steps tried from
the authors' reference implementation where the paper is silent, and gave the dual step of a large program its thread
a row back). WRITTEN, not compiled, not run. Open: the compile; the tests
`identity.fn-optimize-lp-pdlp.*` (six by hand, one above the cost rule with a rejected step) and the CVaR tests on
every column (`~/mojolearn-evidence/w1038/needs.txt`).

WHAT IS TRUE TODAY. `linprog`'s float64 methods (operations 3, 7, 8, 9 of `optimize/words.mojo`) each run one
PROBLEM whole in one device thread (`optimize/device.mojo` `opt_simplex_kernel`, `opt_dual_simplex_kernel`,
`opt_ipm_kernel`, `opt_milp_kernel`): parallel across a batch of problems, serial inside one. A single large
problem on a GPU therefore uses one thread of it. The function's doc says so in one sentence (not silent); the
float64 words are the integer arithmetic on Apple (no Float64 reaches a Metal kernel: `core/d64_words.mojo`).
THE WORK PER ITERATION (m rows, n columns, dense): dual simplex: the pivot row over the nonbasic columns m n, the
entering column m^2, the B^-1 update m^2, a factorization 2 m^3 every m pivots; interior point: A Theta A' m^2 n / 2,
its Cholesky m^3 / 3, three solves 3 m^2, the products 6 m n; branch and bound: one dual simplex solve a node.
THE DESIGN (identity by fixed order: every sum below is a fold of block partials in ascending block order, the
blocks' own folds ascending, the same on the host column, so the words are the same on every vendor):
1. A COST RULE chooses the form once per call, from sizes only: the one-thread kernels while batch * (m n + m^2)
   words of work an iteration is below what one launch costs (a constant of the launch, to be measured once on the
   L40S with neighbouring shapes, `AGENTS.md` "No dimension targeting"); else the driver below, one problem at a time.
2. THE DRIVER (host loop over iterations only, tagged `# driver-loop`; no value comes home but the stop word, read
   once a batch of queued iterations, as `x_linear/quantile_grid.mojo` does):
   - dual simplex: launch A, one thread a nonbasic column: alpha_j (the fold over the rows) and its ratio; launch B,
     one block: the smallest ratio with the smaller index on a tie (a fixed reduction tree over the blocks, each block's
     candidate the first of its own); launch C, one thread a row: the entering column's entry and the row's update of
     B^-1 and x_B (independent rows); the leaving row by the same two launches over the rows. The factorization every
     m pivots: a right-looking LU with partial pivoting, one launch a column (pivot search by the reduction tree, the
     trailing update one thread a row), in float64 words.
   - interior point: A Theta A' one thread a cell (i, k <= i) with the blocked fold over the columns; the Cholesky by
     a right-looking form in float64 words (one launch a column: the column scaled, the trailing update one thread a
     cell; `pmx/words.mojo` `pmx_cholesky` is the one-thread order it must reproduce word for word, so the blocked
     fold order becomes the order of BOTH); the residuals, Theta, the step ratios and the step one thread a column
     with the fold tree for the maxima and the minimum ratio.
   - branch and bound: the nodes of one depth-first path are a chain; the device form solves each node by the driver
     above. (A breadth of independent subtrees on several threads changes the node order and so the incumbent: not
     taken in `identical`.)
3. THE HOST COLUMN takes the same blocked folds (bits change for every float64 method, all columns together).
FILES: `optimize/device.mojo` (the driver and its kernels), `optimize/dual_simplex_body.mojo`,
`optimize/ipm_body.mojo`, `optimize/simplex_body.mojo` (the cells the kernels and the host call: pricing cell, ratio
cell, row-update cell, the factor's column step), `optimize/host/host.mojo`, `optimize/words.mojo` (the cost word),
`core/schema/verify_lanes.d/optimize_w747*.json` (the same fixtures, plus one above the cost rule), fault arms for
the reduction tree's tie rule. THE TEST THAT DECIDES IT: a verify test above the cost rule whose answer is one of
the hand fixtures embedded in a larger problem, same digest on every column, and the L40S showing every core of the
device busy for a single problem. `QuantileRegressor`'s linear programs (`x_linear/quantile_lp.mojo`) are single
problems and take this driver when it exists.
special w744 (running); integrate: solve_ivp w741, the quadrature family not started; signal, fft additions w752
(running); ndimage w753: filters, Fourier filters, shift, rotate, binary and grey morphology, distance transforms and
the measurements by label written; lane w753a added `find_objects`, `value_indices`, `watershed_ift`, a structure as
`distance_transform_cdt`'s metric, `binary_fill_holes` with any structure, `origin` and `axes`, `label` and
`binary_fill_holes` up to eight dimensions and labels that broadcast. Of ndimage still to write: `affine_transform` above
three dimensions and `zoom`, `map_coordinates`, the spline filters, `shift` and `rotate` above five (each refused in words
that state the limit); `ndimage.label`'s mask and int32
passes on the device for one to three dimensions (`medimg/fn_entry.mojo` `_ndi_label`: two host passes over the elements,
lane w641); `watershed_ift` on the device (its ties are the order of a serial queue: it runs on the CPU and says so in
`core/host_ran.mojo`'s words). medimg's surface distances take their crossings from `image/ndi_distance.mojo`'s exact
body (lane w762).

- (lanes w780, w781 and w842, written, not compiled, not run) What still runs on the CPU of a GPU library, and says so:
  `sparse.csgraph.depth_first_order` and `depth_first_tree` (`x_neighbors/csgraph_more.mojo` `csg_depth_first`),
  `ndimage.watershed_ift`, and the ordering and elimination tree of `sparse.linalg`'s factorizations (the reasons, the
  costs and the device forms: `~/mojolearn-evidence/w842/host-kept.tsv`). The hulls run on the device in any number of
  dimensions: the points' preparation, the facets, the answers' tables and the float64 numbers are on the device
  (`x_neighbors/hull_dev.mojo`, `hull_tables.mojo`), as are `reverse_cuthill_mckee`, `maximum_flow` and
  `min_weight_full_bipartite_matching`. The host makes the hulls' tables of primes (their size is set by the bits of the
  coordinates, not by the number of points) and the matching's admission of its sparse matrix.

## F. Leftovers from finished lanes (small, owned, not to be forgotten)

SWEPT 2026-12-28 (first on 2026-12-27, lane w967). The lanes named below as owners are merged: w961 at 52725514cd, w962 at
dd8b452ac5, w963 at 57d4317289, w964 at 8022ac6149, w965 at 86874a1fd9, w971 to w975 after them; their items are DONE. The lines
"To compile and run" ran in r51; what failed there is fixed by w978 and its audit and runs again in r52. The rewrite of the
pointer forms is DONE (93047bca7d: 64,523 places); 259 refused places are OPEN. The first calls that were slow in r49 take
0.8, 6 and 7 ms in r51: contention, nothing owed. WAIT for a measurement: the two coordinate-descent arms, `linalg.expm`'s
cross-over, the host GEMM's split point. The far-tail floor is DONE (lanes w982, w1002: `core/d64_pairs.mojo`); its item below is removed.

- (OWNER: lane w964) (lane w689, 2026-12-23) `selection='random'` is served for `Lasso`, `ElasticNet`, `LassoCV`, `ElasticNetCV`, the
  four `MultiTask*` forms and `lasso_path` / `enet_path` (item 1 of the lane; items 2 and 3, `early_stopping` /
  `average` of the SGD family and `early_stopping` of the MLPs, are served by lane w698). A random fit takes
  the in-place row form (`cd_update_coef_kernel`, six launches per coordinate on NVIDIA / AMD; the three-launch form
  on Apple). Owed: the A/B of `-D MOJOLEARN_CD_RANDOM_FUSED` (lane w964, written, not compiled, not run; default off):
  the fused / two-step kernels' RANDOM instantiations, which read the coordinate's newest word, one launch per
  coordinate on NVIDIA / AMD and two on Apple, the same bits (row in docs/apple-fast/EXPERIMENTS.md, commands in
  `~/mojolearn-evidence/w964/needs.txt`; native check `cd_routes_device`).

- DONE (0ee8bfecbf, 2026-12-23): the RadiusNeighbors row of experiments/tombstones/removed_patches.tsv. The R2 copy of the
  store is refreshed by one command of the orchestrator's (`~/mojolearn-evidence/w967/needs.txt` part B).
- (NO LANE: a measurement, when Andrew asks) `linalg.expm`'s cross-over between the batched and the wide
  route (gemm/linalg_expm_wide.mojo, threshold order 64 by cost reasoning), orders 32 to 128 on NVIDIA.
- (2026-12-23, audit w643a of lanes w643 / w643b) Lasso / ElasticNet precompute=True in `fast` mode on one NVIDIA / AMD
  device takes the row sweeps, and a given matrix is checked there and not read. Owed: the A/B of
  `-D MOJOLEARN_CD_FAST_GRAM_SWEEPS` (lane w964, written, not compiled, not run; default off): the covariance form of
  solver/impl/cd_fast.mojo on one device for the fits the identical route rule gives the Gram sweeps, a given matrix read
  in place of X'X on one device and on several (row in docs/apple-fast/EXPERIMENTS.md, commands in `~/mojolearn-evidence/w964/needs.txt`).
- (NO LANE: a measurement, when Andrew asks) the A/B of `-D MOJOLEARN_IDN_MOE_ONE_LAUNCH` (lane w1059, written, not compiled,
  not run; default off): an identical mixture-of-experts forward's two products in one launch each for all experts, at 8, 64,
  256 and 1024 experts with few tokens each and with many (row in docs/apple-fast/EXPERIMENTS.md, script
  tools/ops/ab_moe_one_launch.py, commands in `~/mojolearn-evidence/w1059/needs.txt`; native check `moe_one_launch_device`).
- DONE (lanes w745, w803, w808, w961, audit w961a; written, not compiled, not run since w961): the tests that take a law by name.
  `ks_1samp`, `kstest`, `cramervonmises`, `probplot`, `ppcc_max` and `ppcc_plot` take all 109 continuous laws (ST_CONTINUOUS = 6
  counts the first block of codes, not the names); `goodness_of_fit` fits any of them, the data by `stats.<law>.fit`'s own
  estimate and each simulated sample by the same search, with all four statistics (`vonmises` asks for known_loc).

Left open by the wave of 2026-12-26 (lanes w940 to w947; each lane's notes are in `~/mojolearn-evidence/<lane>/`):

- (OWNERS: lane w963 outside `x_prep/`; lane w962 `x_prep/host/stages.mojo`) Host splits that state no work, so a small call is
  still split: the member fits (`core/member_set_run.mojo`, a fit's cost is not known where it is split), the grouped and
  unnamed stages of the preparation programs (`x_prep/host/stages.mojo` `_unit_work` / `_block_work` give 0 for them),
  `survival/cox.mojo`, `combat/combat.mojo` and the others of `w944a/unpriced.txt` (an over-count).
- DONE (lanes w962 and w969; written, not compiled, not run) The sites of `w944a/unpriced.txt` that the
  two lanes' files left out: 75 of `x_prep/`: 39 in
  `prep_member.mojo` (13), `encode_texts.mojo` (5), `iterimp_run.mojo`, `column_subset.mojo` (4 each), `utils_fn_entry.mojo`,
  `scrublet_run.mojo`, `dummy_host.mojo` (3 each), `select_member.mojo`, `prep_x_record.mojo`, `prep_fn_entry.mojo`,
  `code_counts.mojo` (1 each), and 36 under `x_prep/host/` other than `stages.mojo` (files of lane w962, not in its items:
  `scrublet_host.mojo` 20, `scorecard_host.mojo` 11, `sort.mojo` 2, `padjust_host.mojo` 2, `mutual_info.mojo` 1); and 2 of
  `core/special_fn_entry.mojo` (a file of lane w961, not in its items).
- (OWNERS: lane w962 the two `x_prep/` files, lane w963 the others) Weights not verified to a factor of ten, each low if its cell is software float64 (threads on a middle-sized call,
  never a bit): `signal/host/dpss_host.mojo`, `signal/host/design_host.mojo`, `x_fft/fft_plan.mojo`,
  `x_prep/stats_tests_run.mojo`, `x_prep/prep_markers_run.mojo`, `survival/km.mojo`, `survival/logrank.mojo`,
  `survx/aj.mojo`, `core/padjust64.mojo` (sites and weights: the end of `w944a/weights.tsv`).
- (OWNER: lane w963) The host's vectorised GEMM splits from about 0.1 ms of work, because the rule takes 1 ns an operation; whether
  that split point is right is not measured (`x_cnn/host/gemm_host.mojo` `gemm_tasks`).
- (TOOL WRITTEN by lane w967; the orchestrator runs it when the wave has merged: `docs/plans/DEPRECATED_FORMS_REWRITE.md`) 54,595 source
  sites draw the compiler's "positional `__getitem__` is deprecated" warning, and 9,741 the warnings of the other deprecated
  pointer forms (`+` on a pointer 7,870, `UnsafePointer` 992, `bitcast` 535 and ten smaller ones; counted in the logs of one
  Apple build). One pass rewrites them all (audit w967a).
- DONE (lane w943, merged at 039eab8fe4): 0.9.2's Metal libraries are compiled for macOS 15.0. Read in the Metal builds of
  2026-12-27 (`~/mojolearn-evidence/w953/runs/r9/`): every Metal library of the ten units states 15.0.0. (0.9.1's were for macOS 26,
  as its wheel's tag `macosx_26_0` says.)
- For Modular, two local reports, complete but for the runs named in them, not sent (`~/mojolearn-evidence/w967/modular/`): (1) a
  Metal kernel that holds two 64-bit words in a `SIMD[DType.uint64, 2]` indexed at run time is not readable by Apple's
  `air-lld`; our kernels hold two scalars (`src/sequence/README.md`, lane w947); (2) every function a Metal kernel calls is
  emitted `alwaysinline`, `@no_inline` ones too, so a kernel's size multiplies with each shared call (AGENTS.md part 6).
- (NO LANE: the orchestrator reads it in the next round; r50 stopped at one library and timed none) The first calls of `TunedThresholdClassifierCV`, `GridSearchCV.score_scoring` and
  `make_scorer` (323, 332 and 267 ms in r49, twins of the same work about 2 ms). Contention at the start of the serial
  pass is inferred, not measured.
- DONE: `src/x_prep/diag_w953.mojo`, the diagnostic functions of the kernel-size wave, is deleted.
- DONE (lane w969 and its audit; written, not compiled, not run): a composition's nested fits are priced by
  `core/member_fit_work.mojo` from seven words its admission writes (`ensemble/meta_admit.mojo` `_nested_price`). The kinds that
  clone their estimator a class, a pair, a code column or an output say which in the seventh, and the fit, which knows how many
  there are, multiplies (`member_nested_clones`, lane w974).
- To compile and run (lane w965, written 2026-12-27): `import_model` from bytes, which reads a packaged model once for
  its digest and its import; a search over a frozen classifier inside another search or an RFE, which serves a `y` with a
  class that classifier never saw as the search alone does; the byte language model's FP8 and FP4 loading (section E1b).
  Audit w965a: such a search is also served inside a `Pipeline` whose last step alone reads `y`, a
  `MultiOutputClassifier` and a `FixedThresholdClassifier`; the other meta-estimators: lane w971, below.
  The commands: `~/mojolearn-evidence/w965/needs.txt`.
- To compile and run (lane w971, written 2026-12-27): a frozen classifier directly, at the end of a `Pipeline` or below a
  search inside each meta-estimator, where `y` holds other classes than it was fitted on: one comparison per fit
  (`src/ensemble/meta_frozen_admit.mojo`, whose note says what scikit-learn 1.9.1 does for each kind) and that answer, or
  a refusal in words where scikit-learn raises. Audit w971a serves the cases it refused though scikit-learn answers. The
  commands: `~/mojolearn-evidence/w971/needs.txt`. The cases it still refused: lane w973, next.
- To compile and run (lane w973, written 2026-12-27): the label -1 below another meta-estimator, which a
  `SelfTrainingClassifier` or a label propagation at the end of a `Pipeline`, below a search, in a `MultiOutputClassifier`,
  a `ClassifierChain` or a calibration was handed as a class (`src/ensemble/meta_unlabelled.mojo`); a plan for each output
  of a `MultiOutputClassifier` over a meta-estimator over a frozen classifier; a one-output `ClassifierChain` and a
  `CalibratedClassifierCV(ensemble=False)` over a search over one; a hard vote's and a final estimator's label that is no
  code, refused at the predict it decides; and the meta-estimators' passes over the rows as device steps
  (`src/model_selection/msel_rows_device.mojo`, helper table V5). Audit w973a: a plan for each output of a
  `ClassifierChain` over a search or a calibration that reads -1 as no label (`meta_admit_named.mojo` `_chain_planned`),
  and one step for every class, unit or fold table where the lane had one each. The cases it still refused: lane w974, next.
  The commands: `~/mojolearn-evidence/w973/needs.txt`.
- To compile and run (lane w974, written 2026-12-27): every regressor's `score` as one float64 R² body
  (`src/metricsfn/member_score.mojo`); where the label -1 stands told with each fit (`src/core/meta_words.mojo`
  `meta_kept_tell`), which serves a search over a `MultiOutputClassifier` or a chain of calibrations of an estimator that
  reads it as no label, `CalibratedClassifierCV(ensemble=False)` over a search inside a chain or a `MultiOutputClassifier` or
  over a `Pipeline` holding it, and a fold that lacks a labelled class over a search. Six expected answers of lane w973's tests were wrong (a calibration member of two classes of three
  has one score column in scikit-learn and here) and are worked again with three labelled classes. The commands:
  `~/mojolearn-evidence/w974/needs.txt`. Audit w974a: a search that a fold of another search, a
  calibration, a stack or a chain fits without one of the classes is told which it holds (`meta_held_tell`), so a regression
  metric reads the labels' own values and an outer `scoring=None` its own scorer; and the folds' classes are read off the
  labels on the host again, with no launch.
- To compile and run (lane w975, written 2026-12-27): a verify test and a fault arm for each route by which a nested search
  is told its fold's classes (a Voting, a Stacking, a Bagging, a Pipeline, a stack's own fold, a ClassifierChain's fold); and
  a `BaggingClassifier` whose draw lacks a class, which was refused, fitted and answered as scikit-learn does
  (`src/ensemble/ensemble_member.mojo` `_fit_bag`, `_bag_oob`). Refused in words: `oob_score=True` over an estimator that
  holds two or more classes but not all, where scikit-learn raises. The commands: `~/mojolearn-evidence/w975/needs.txt`.

- DONE (lane w961, audit w961a; written, not compiled, not run): the far logarithms of t, f and beta at very large shapes. The
  incomplete beta's continued fraction is DiDonato and Morris' in lambda (core/tails_d64.mojo `_d_beta_fraction`); hand-worked
  tests in `src/core/schema/verify_lanes.d/accuracy_w961.json` and `src/checks/native_tests/beta_far_log.mojo`.
- WATCHED, NOTHING OWED (decided by the orchestrator, 2026-12-27: the budget is one million, AGENTS.md part 6): the 27 kernels of
  700,000 to 1,000,000 inlined instructions in which no routine is reached twice. They are the first to pass the budget when
  code is added to a law, the incomplete beta or an integrand. Sizes predicted by lane w961 (the measured ones of rounds r8 and
  r9, within 2,000; `~/mojolearn-evidence/w961/SIZES-PREDICTED.txt`):
  `launchcensored`: nct 939,178; levy_stable / landau 931,866 and 852,872; genhyperbolic / norminvgauss 797,253 and 758,523;
  studentized_range 767,636; kstwo 758,901. `launchrowsmore`: nct's quantile 931,226 and 926,956, its tails 770,289, 762,844 and
  762,678. `launchlawslast`, the quantiles of genhyperbolic / norminvgauss 854,967, 850,713, 816,253 and 811,983, levy_stable /
  landau 806,650, 802,396 and 702,669, kstwo 782,456 and 778,170, studentized_range 780,548 and 776,278. `launchlawsmore`: the
  quantiles by the beta law's inverse 807,941, 807,679, 803,655 and 803,378.
  Audit w961a adds unit `launchlogs`, a law's tail logarithm without the density and the interval: below the same law's
  `launchcensored` kernel, so its largest, nct's and levy_stable's, are some 830,000 to 940,000 (a bound, not a measurement).
  Lane w969 cut the launch units by group of laws (`src/core/law_*.mojo`): `launchcensored` holds the first 49 laws,
  `launchcensoredmaps` (was `launchlogs`) the maps, `launchcensoredlast` the last 25, each with both censored blocks; the kernels
  are the same ones, in other libraries, and their sizes are to be read in the next Metal build.
- DONE (lane w953 rounds 4 and 5: 476f21bfcd, 286922ef88, d8bc4b5ce3, 5ee07a48b6, merged at 70ea5f2c77): the integral laws'
  kernels are inside the Metal size budget. Unit `launchlawslast` built whole on 2026-12-27: 77 Metal libraries, the largest of
  the 67 kernels linked in that build 854,967 (`~/mojolearn-evidence/w953/runs/r8/`).
- DONE (lane w953 round 4: 16488a3842, fe47d0a498, db056fcb03, merged at 70ea5f2c77): the kernels that hold a quantile of a law on
  whole numbers. The counts' draw went from 14,614,994 to 1,042,282 in round 4; after round 5 the largest kernel linked for
  `launchsums`, the unit that holds it, is 540,009, and no kernel of the ten units is over the budget (the largest of the last
  build 939,178, `runs/r9/`). The 36 between 700,000 and 1,000,000: the line above (lane w961 cut
  eight; 27 are watched; one fell in round r9).

### F1b. Items lanes w1092b, w1092c and w1095 did not write (2026-12-28; items 5 and 6 found by audit w1095a)

1. **Missing values (NaN) in the X of trees and forests.** scikit-learn 1.9.1's rule (`sklearn/ensemble/_forest.py`, RandomForest's
   docstring): "During training, the tree grower learns at each split point whether samples with missing values should go to the left or
   right child, based on the potential gain. ... If no missing values were encountered for a given feature during training, then samples
   with missing values are mapped to whichever child has the most samples." `tree/_splitter.pyx:404-469`: both sides are tried, the
   missing rows alone on one side is a split too, and a feature without missing rows in the node keeps `n_left > n_right`.
   ExtraTrees and `splitter='random'`: the threshold is drawn between the non-missing extremes and the side at random
   (`_splitter.pyx:649`). What it touches here: one bit a node in `SparseTreeNode` and the model file, a missing bin in the
   RandomForest builder's histogram and the two sides in its split search, the ExtraTrees range, score and partition passes, the host
   columns of both, and every reader of a node (predict, apply, decision_path, out-of-bag, SHAP, export, pruning, importances). The
   missing-aware form is an instantiation chosen once a fit, so a fit without NaN keeps its statements and bits.
   **Lane w1101 (2026-12-29), written, not compiled, not run.** DONE: the binned builder (RandomForest*, DecisionTree* with
   `splitter='best'`: every criterion, several outputs, `monotonic_cst`, weights, best-first, pruning, warm start) on the device
   (`kernels/missing_kernels.mojo`, `quantiles_missing.mojo`, `Builder[..., MISSING=True]`) and the host column
   (`host/rf_oracle.mojo` MISSING); one byte a node (`FM_BLOCK_MISSING_LEFT`, the model file's `missing_go_to_left`, estimators_);
   predict, predict_proba, score, apply, decision_path and the out-of-bag pass through a twin model over widened rows
   (`ensemble/forest_missing.mojo`: no walk kernel changed); Bagging, Pipeline and search candidates hand the NaN on. AUDIT w1101a
   (2026-12-29; written, not compiled, not run): every fit stores its sides (by rows) and an import makes them, so every caller of a
   prediction agrees; `monotonic_cst`, several outputs and `criterion='absolute_error'` take a NaN; a Bagging's `estimators_` (read
   and set), a fit over several devices and `*.from_arrays(missing_go_to_left=)` carry the sides; TreeExplainer explains and counts
   rows with a NaN by them (the imported form); `tree_.threshold` reads inf where every number goes left. STILL OPEN:
   (a) **ExtraTrees*, ExtraTree*, `splitter='random'`, RandomTreesEmbedding**: refused in words (`ensemble/missing_side.mojo`
   `FOREST_MISSING_ET`). Needs, in one change with a compile: the range passes answer the non-missing extremes and the missing count
   (`extratrees/.../builder_kernels_impl.mojo` `node_feature_range_kernel`, `_tiled_kernel`), a side drawn a (tree, node, column)
   from the split key (`draw_threshold`), read by the six score kernels, `node_split_kernel`, `partition_multiblock.mojo`,
   `et_loop_kernels.mojo`, `mono_device.mojo` and the host column (`host_builder.mojo`), and the ninth export array.
   (b) **IsolationForest** (scikit-learn: `_iforest.py:643` allow_nan): its own builder and model hold no side
   (`isolation_forest/impl/isolation_tree_builder.mojo` min / max, partition, traversal; the model file; the shards).
   (c) the survival forest: refused in words by its image. (d) KernelExplainer and PermutationExplainer refuse a NaN
   (`xtrees/explain_member.mojo` `_agnostic_values`). (e) a prediction of an X with a NaN walks a second, widened copy of those rows
   (`forest_missing.mojo`); a walk that reads the side byte itself would need a second form of each of the ten walk kernels.
   **Lane w1101b (2026-12-29), written, not compiled, not run.** DONE: (a) the random-threshold builder's missing form
   (`extratrees/.../missing_draw.mojo`, `kernels/et_missing_kernels.mojo`, the score / finalize / partition kernels' and the host
   column's MISSING instantiations; ExtraTrees*, ExtraTree*, `splitter='random'`, RandomTreesEmbedding fit, transform and apply);
   (d) Kernel and Permutation explainers over a tree model take rows with a NaN (asked through the model's member); (e) EVERY walk
   that reads a fitted forest has a MISSING compile-time form over the caller's own rows (the device resident kernels and the
   grove pool, the host groves, the host sequential and strict walks, the auxiliary walk of apply / staged_predict /
   predict_with_leaves / decision_path, the out-of-bag pass after a fit and the poisson node costs): the model crosses as a
   MISSING MODEL (`ensemble/missing_side.mojo`, THE PREDICTION'S COLUMN WORD); the twin column array and the widened rows are
   deleted. STILL OPEN after it:
   (b) **IsolationForest with a NaN**: UNTOUCHED. Its fit refuses a non-finite X by name (`isolation_forest/impl/
   isolation_forest.mojo:312` `check_finite_by_name_host`, `:381` the device form, `:483` / `:521` / `:609` / `:645` the upload
   scans; `iforest_host_impl.mojo:52`, `:194`). What it needs: the builder's block min / max over the non-missing rows and a side
   drawn a (tree, node) (`impl/isolation_tree_builder.mojo:588` `_block_min_max`, `:643` `_block_stable_partition`, `:701`
   `build_tree_iterative_global`, `:889` the kernel; the host oracle `checks/if_oracle.mojo`), a side byte a node in the model
   words and the store's version with its name (`forest_io.mojo:47` `IFForestWords`, `:161` export, `:194` check, `:265` import;
   `forest_io_host.mojo:38`, `:80`; `iforest_entry.mojo:74` IF_ENTRY_ABI, `:145` IF_FOREST_ADDRESSES), the traversals' missing
   form (`impl/isolation_tree_builder.mojo:1099` `traverse_global_tree`, `:1129`, `:1172` the path kernels; the host query,
   `iforest_host_impl.mojo:37`, `:211`), the shards (`multi_gpu.mojo:100`) and the member's refusals
   (`isolation_forest_member.mojo`). scikit-learn's own is an ExtraTreeRegressor with `splitter='random'` on a random target,
   so the rule is (a)'s (`missing_draw.mojo`); the draws are this builder's XORWOW stream, so the side would be one more draw of it.
   (c) the survival forest: done by lane w1101d (below).
   (f) `criterion='absolute_error'` on the ExtraTrees layout with a NaN: refused (`extratrees/absolute_error_host.mojo:74`, `:100`,
   `extratrees/absolute_error_device.mojo:48`: its grower's drawn-threshold search has no missing form).
   (g) tests owed: X in a device slot with a NaN (the lanes' format hands no slot), a search fold and `monotonic_cst` on the
   ExtraTrees layout with a NaN, an out-of-bag score and a poisson fit with a NaN (their answers depend on the bootstrap draws:
   no hand-worked value; an oracle run would give them), and a fault arm for the score pass's side (a fault there leaves every
   hand-worked answer right: the leaves stay pure).
   (h) a MISSING twin still copies the model's arrays once per fitted state that predicts rows with a NaN (`forest_member_run.mojo`
   `_twin`); `forest_auxiliary_host`'s rows without a NaN still run serially (`ensemble/forest_auxiliary_units.mojo`, found, not
   changed: the default path's statements).
   **Lane w1101c (2026-12-29; the continuation of w1101b, which the network cut off), written, not compiled, not run.** DONE:
   (b) IsolationForest takes a NaN: fit, score_samples, decision_function, predict on the device and the host column, the
   shards, the saved words (the side in the two bits above a split's column: `isolation_forest/impl/missing_word.mojo`),
   a warm start's joined forest, `estimators_` (each tree is handed its sides); an infinity is still refused.
   (f) `criterion='absolute_error'` on the ExtraTrees layout takes a NaN (`ensemble/forest_absolute_body.mojo`, MISSING
   VALUES UNDER A DRAWN THRESHOLD; `extratrees/absolute_error_host.mojo`, `absolute_error_device.mojo`).
   (g) the tests: `core/schema/verify_lanes.d/missing_values_w1101c.json` (X as a session tensor: a device slot on a GPU
   column; a search fold and `monotonic_cst` on the ExtraTrees layout; a poisson tree; the out-of-bag pass and the score
   pass's side by lane w1101d's hand-worked expectations) and nine fault arms `w1101c-*`.
   (h) `forest_auxiliary_host`'s rows run across the host's cores for every model (one function, the walk's form a
   compile-time parameter); the MISSING twin's one copy a fitted state stays (it is made once, at the first prediction of
   rows with a NaN, and kept). ExtraTrees and RandomTreesEmbedding `estimators_` items carry their missing sides.
   **Lane w1101d (2026-12-29; the audit of w1101c), written, not compiled, not run.** DONE: (c) the survival forest takes a
   NaN (scikit-survival's documentation states the rule: `src/ensemble/PROVENANCE.md`): fit, predict, both curve queries,
   the out-of-bag pass, the sides of a fit that held a NaN kept and saved.
   (b) IsolationForest: a node whose rejected draw ends it is a leaf, as the reference's. (f) the absolute-error search's
   missing form is a compile-time parameter: a fit without a NaN runs its earlier statements. (g) the digest-only tests
   have hand-worked expectations and fault arms `w1101d-*` (`verify_lanes.d/missing_values_w1101d.json`). Rows
   without a NaN run the statements they ran before the wave. Probes P1 and P2 confirm the rules (`probe_runs2`).
   **Lane w1101e (2026-12-30), written, not compiled, not run.** DONE, as Andrew decided: a NaN given to a model whose fit
   held none goes to the child with more training rows, the references' answer, in every call (RandomSurvivalForest's
   predictions; apply, staged_predict, predict_with_leaves, decision_path; RandomTreesEmbedding's transform and apply; a
   prediction inside a meta-estimator; TreeExplainer), for one read of X a call where no admission or walk made one
   (`ensemble/forest_missing.mojo` WHO FINDS THE NaN). AdaBoost refuses a NaN at predict, as scikit-learn's does.
   Tests `verify_lanes.d/missing_values_w1101e.json`, fault arms `w1101e-*`. Audited by w1101f (not compiled, not run). OPEN, a
   decision: a bootstrapped forest counts a node's draws where scikit-learn counts its distinct rows; the two part on a nearly
   even split alone, and matching costs every bootstrapped fit a pass over its drawn rows (`ensemble/forest_missing.mojo`).
2. **A CSR operand in the quasi-Newton solver** (LogisticRegression, LinearSVC, LinearSVR). WRITTEN by lane w1095 (2026-12-28; not
   compiled, not run): `glm/impl/qn/sparse_x.mojo` and its host twin, the schemas' rule `kernel`, a sparse block between two steps
   of a Pipeline, a sparse X in a search's folds, and TfidfTransformer as a step.
3. **A text vectorizer as a step of a Pipeline.** WRITTEN by audit w1095a (2026-12-29; not compiled, not run): a list of documents is
   a form of a composition's X (`core/member_csr_x.mojo` FORM_DOCUMENTS, laid out by `core/admission_table.mojo`
   `table_documents`), read by CountVectorizer, TfidfVectorizer and HashingVectorizer as the first step of a Pipeline, as the
   entries of a FeatureUnion and inside a search, whose folds name the caller's texts and copy none.
4. **A sparse X in `cross_validate`, `cross_val_score` and the other cross-validation functions.** WRITTEN by audit w1095a
   (2026-12-29; not compiled, not run): `model_selection/msel_cv_entry.mojo` hands the descriptor to its carrier search.
5. **Documents as the X of the six cross-validation functions.** WRITTEN by lane w1108 (2026-12-29; not compiled, not run): X takes a
   list of texts (`core/schema/functions/model_selection_cv.json`), which the folds name by their rows and copy none of
   (`model_selection/msel_cv_entry.mojo` `_Request`, `core/member_csr_x.mojo` `DocumentRows.of_values`).
6. **A sparse block out of a FeatureUnion or a ColumnTransformer into the next step.** WRITTEN by lane w1108 (2026-12-29; not
   compiled, not run): the entries' blocks are one CSR (`ensemble/meta_union_run.mojo` `union_transform_csr`, `ensemble/csr_join.mojo`),
   joined on the device and left there for a next step that reads one there. Audit w1108a (not compiled, not run): a CALLER of a
   union with a float64 block is answered a float64 CSR, joined on the host with each block weighed in its own type; the training
   rows of a union with an entry whose fit_transform is not its transform (a TargetEncoder beside a OneHotEncoder) are one CSR
   too, for a next step (in slots where every entry works there) and for a caller. Nothing of it is left dense.

### The members of a set fitted together on a GPU (lane w1426, 2027-01-03; Andrew's agenda of Jan 1, 5 B)

WRITTEN, not compiled, not run: the operation (`src/core/abi/abi_members.mojo`: MEMBER_OP_FIT with MEMBER_FIT_MEMBERS, a
table of the members' own calls), its caller (`src/core/member_set_run.mojo` `_member_set_together`: every driver that
fits a member set, before the lone fits; a set of one member and a host set are untouched), and Ridge's answer by its
centered-Gram route (`src/glm/linear_member.mojo` `_fit_members`, `src/glm/impl/gram_members.mojo`: a fold's rows, means,
Gram and cross products once, each member's Cholesky side by side, two waits a request). Tests: verify lanes
`identity.w1426.ridge-search-members` and `ridge-search-transfers`, case 16 of the device room suite, three arms.
The design and the proof of "each member's bits are its lone fit's": `~/mojolearn-evidence/w1426/design.md`.

LEFT, each a family's own answer to the same operation (nothing else changes: a family that answers nothing is fitted as
before), in the order of what a search gains:

1. **The scores of a wave in one launch.** The responses of a fold's candidates read the same test rows: the operation's
   twin for PREDICT (a table of calls, answered into the slots the scorers' programs read), then the metric programs over a
   table of (truth, response) pairs. Half of a search's waits are here (`model_selection/msel_search_run.mojo` `_score`).
2. **LogisticRegression and the GLMs**: batched iterations with each member stopping on its own test
   (`glm/impl/qn/newton.mojo`: a Newton step's Hessian solve is `GsSolve`, already cut at its wait by this lane).
3. **KMeans** over members as it runs its own restarts; **the trees and forests** by the launches a forest grows its trees
   in; **KernelRidge and the kernel methods** by the folds of one kernel matrix.
4. **LinearRegression**: its fit is the decomposition table's TSQR; a fold has one member, so what is to gain is the queue
   across folds.
5. **causalx's given nuisance models** (`causalx/crossfit.mojo` `_one_after_another`): one member set an iteration, for
   which `core/nested_start.mojo` must hand out a copy's plan.
6. **MOJOLEARN_MSEL_UNITS_GPU_PARALLEL**: since the device's work lock its workers wait for one another on a device; the
   arm's A/B is still owed by the experiment rules, or its deletion (design.md section 7).

#### Continued by lane w1431 (2027-01-01)

WRITTEN, not compiled, not run, each answering the same operation with each member's bits its lone fit's:

- **Ridge by the weighted entry** (sample weights, one column, a 2-D y, solver='cholesky', positive=True):
  `src/glm/linear_member.mojo` `_fit_members_chol`, `src/x_linear/ridge_members.mojo`, operation 1 of x_linear's Ridge
  entry. A fold's rows, finite test and statistics once; each member's factor and solves behind them; one wait a
  request; positive=True by rounds of every live member's step launch.
- **PoissonRegressor, GammaRegressor, TweedieRegressor** (solver='newton-cholesky', a cold start): batched Newton
  iterations with per-member stopping, one wait a round: `src/x_linear/xlinear_member.mojo` `_fit_members`,
  `src/x_linear/glm_members.mojo`, XL_OP_FIT_MEMBERS. Served by an Apple library too since the second round (a
  guarded unit a round, checked behind the round's wait).
- **A search whose X lies in a slot and whose y is host words** is fitted together too (`src/core/member_set_run.mojo`
  `_together_fit` gathers a draw's host targets once).
- The reads word of the operation is defined in `src/core/abi/abi_reads.mojo`; the twins of the arms that sabotage the
  lone Ridge fit; tests `src/core/schema/verify_lanes.d/members_together_w1431.json` (ten), cases 17 to 21 of the
  device room suite.

WRITTEN IN THE LANE'S SECOND ROUND (2027-01-01), not compiled, not run:

- **LogisticRegression** (solver='lbfgs' or 'liblinear', no l1 part, a cold start): the L-BFGS fits of a wave in
  rounds, one wait a round of every live member's line search candidate, each member stopping on its own test:
  `src/glm/logistic_member.mojo` `_fit_members`, `src/glm/impl/qn/qn_members.mojo`, QN_NATIVE_FIT_MEMBERS. A member is
  made ready by the lone fit's own statements (`_fit` with `gather`), so its request is the lone fit's own.
- **Ridge's named solvers**: a fold group's members over one preparation; 'svd' one factorization a fold, 'sparse_cg'
  one Gram product; the iterative solves one member after another (`src/glm/ridge_named_run.mojo`
  `ridge_named_members_run`, `src/glm/linear_member.mojo` `_fit_members_named`).
- **KernelRidge**: a fold's kernel matrix formed once for the fold's candidates, one factorization an alpha, by the
  provider's own form for one penalty a target (`src/kernel_methods/kernel_ridge_member.mojo` `_fit_members`,
  `src/kernel_methods/estimator.mojo` `kernel_ridge_fit_ptr_into` with `members`).
- Each solving Ridge member of the weighted entry has its own copy of the statistics (no member reads a word another
  writes); the Newton loop's launches are one function each for the lone fit and the request; the lone generalized
  linear fit's unread team scratch is gone.
- Tests: `members_together_w1431_logistic.json` (three), `_named.json` (four), `_kernel.json` (three); case 22 of the
  device room suite.

#### Continued by lane w1443 (2027-01-01)

WRITTEN, not compiled, not run, each member's bits its lone fit's:

- **KMeans** (`src/cluster/kmeans_members.mojo`; `identical` on NVIDIA and AMD): Lloyd's iterations of every live member in
  rounds. **RandomForest and DecisionTree** (`src/ensemble/forest_members.mojo`; the same two) and **ExtraTrees**
  (`src/extratrees/forest_members.mojo`; every vendor): a wave's candidates as more trees of the same launches.
- **LogisticRegression of every solver**: OWL-QN, 'newton-cg', 'newton-cholesky', 'sag', 'saga' beside L-BFGS, in the same
  rounds, a warm start too (`src/glm/impl/qn/qn_members.mojo`, `qn_members_machine.mojo`, `qn_members_newton.mojo`,
  `qn_members_sag.mojo`). Left alone: store_history, a sparse X.
- **Ridge 'sag' and 'saga'**: a thread block a member and target in one request's launches (LF_STEPS_MEMBERS).
- **A wave's own scores** (scoring=None): MEMBER_OP_SCORE of several members (`src/core/abi/abi_members.mojo` THE SCORES),
  asked by the search, answered by Ridge: the candidates over one side predict by one call.
- **A cross-fit's nuisance models** (`src/causalx/crossfit.mojo` `_in_set`; `src/core/nested_start.mojo` THE FITS OF A SET):
  the folds' fits stand at their member calls one inside another, and the family is asked once. `_fit_steps`' statements
  behind its member call are two functions of their own.
- Tests: `members_together_w1443_{kmeans,trees,logistic,scores,crossfit}.json`; cases 25 and 26 of the device room suite.

STOPPED, with the reason found by reading:

- **LinearRegression**: a fold's solve is a singular value decomposition whose body (`src/x_decomp/device.mojo`
  `_svd_rounds`, tuned, shared by every kit) waits for a convergence word every XD_SVD_GROUP sweeps, drains its QR's passes
  and waits again for its NaN test, and whose orthogonalization drains two more. The number of waits is the data's, inside
  one operation, so a queued form of it does not exist without a machine of that body; queued forms of the three small
  operations around it would save about four of more than ten waits and have no other user. Needs: the Jacobi solve of
  several matrices in one grid (the matrices of a fold set have one shape), written and measured as its own kernel.
- **Ridge 'lsqr' and 'sparse_cg' in rounds**: each iteration's dot products wait inside the identity profile's matrix product
  over many rows on NVIDIA (`src/gemm/checks/gemm_identical.mojo`, DEVIATION 2595), so rounds would still wait a member at a
  time. Needs: that product's long sum with a caller's workspace and no wait.

#### Audited and continued by lane w1445 (2027-01-01): written, not compiled, not run

Done: the GLMs', KMeans' and LogisticRegression's own scores of a wave in one request; the causal learners over models of any
class fit in sets (`src/causal/given_models.mojo`); `allow_missing` of SLearner, TLearner and XLearner served.

Open (`~/mojolearn-evidence/w1445/tasks.txt`):

- The trees' own scores (the wait inside `_labels_on` has to be cut out first) and KernelRidge's (a PREDICT of several members).
- LinearSVC, LinearSVR and the QN regressors as members (w1431's T7).
- X of IPWEstimator, DRLearner and the propensity model is not tested for finite values.
- The autodiff engine (Fable): `~/mojolearn-evidence/w1445/for_fable.txt`. First: `Program.grad` refuses a call whose seed is left out
  where the schema fixes that seed.

### Resets in solve_ivp, forward_sensitivity, solve_dae and solve_dde (lanes S5 and S5a, 2027-01-01; WRITTEN, not compiled, not run)

`reset` and `event_times` are served by all four, in float64 by solve_ivp's explicit pairs, with gradients of the first two across the events, of
one state or a batch. What is left, each able to start at once:

1. The adjoint of a batch in one launch set a place, by a time-rescaled augmented program (`optimize/rules_hybrid_ivp.mojo` `hybrid_sweep`).
2. The gradient of `solve_dae` and of `solve_dde` across resets (`dae/pull_body.mojo`, `dde/pull_body.mojo` `_arrival_back`). Fable.
3. A reset program that calls the library: the loop replayed a step at a time, as `optimize/asked_ivp.mojo` does.
4. `event_times` of `solve_ivp` with its rank in the request, read by `hybrid_call.mojo` `resets_of` as the other two read it.
5. The size of the kernels with resets on Metal is not measured; the first compile says it.

### Differential equations in float64 (lanes S10, S10b, S10c and S10e, 2027-01-02; WRITTEN, not compiled, not run)

`dtype='float64'` is served on every column, one body over its word (`pkpd/width_steps.mojo`; on Apple binary64 is the
integer arithmetic of `core/soft_f64.mojo`, the library's one rule), by `integrate.solve_ivp` with every method,
the large-state form (`stiff/`: sparse factorization, GMRES, BiCGStab, CG) among them, its `dense_output` and `OdeSolution`, the six solver classes, `integrate.odeint`, every integrator of `integrate.ode`, `cde.cdeint` and its interpolations, `sde.sdeint` and
`brownian_interval`, the meshes, the assemblies, the forms given as programs and their solve of `fem`, every solver of `pde` (the Fourier pass of `x_fft/` is over the word too) and `pde.method_of_lines`, and
`dde.solve_dde`, `mechanics.solve_hamiltonian`, `dae.solve_dae` and `dae.consistent_initial_conditions`. A `LinearOperator` holds float64 numbers too
(lane S10d: every kind but a multigrid cycle), `fem.assemble_operator`'s among them, and is `linear` or `mass` of a float64 solve. Every stepper reads the one rtol floor (`optimize/stepper_answer.mojo`). The gradient of a float64 call is
refused in words. What is left:

1. The gradient of a 'Radau' step in float64 (`optimize/rules_implicit_ivp.mojo`), with 2.
2. A float64 tensor on the session's tape, then the adjoints. Fable. (`integrate.forward_sensitivity` itself is float64 in every form, its events, resets
   and large states among them, and so are `dae.solve_dae_vjp` and `dae.consistent_initial_conditions_vjp`: lane w1467; written, not compiled, not run.)
3. The float64 kernels' size on Metal is not measured (`tools/ops/metal_isolate.py`); the first compile says it.
4. Written by lane S10e (2027-01-02; not compiled, not run), each with `dtype='float64'`: `optimize.least_squares`, `integrate.multiple_shooting`,
   `linalg.eig` and `linalg.eigvals` (and `integrate.continuation`'s stability), and the dmd family on a matrix kit of binary64 numbers
   (`x_decomp/linalg_ops_kit_run.mojo` `wide`), whose LU, rectangular LU and pivoted order are over the word too (lane S10ea). What they refuse
   in words, because it is one of float32's iterations: the singular values and the eigenvalues of complex snapshots
   (`decomposition/cplx_run.mojo`), and `linalg.eig` and `eigvals` of a pair (`decomposition/qz_run.mojo`). Each is a task written out in
   `~/mojolearn-evidence/S10e/tasks.txt`, able to start at once.
5. Float64 gradients of what item 4 names, which refuses them in words.
6. Float64 gradients (lanes w1456, w1457). Served: float64 tensors of a session and their casts; `integrate.solve_ivp(dtype='float64')` in
   y0, args, t_span and t_eval by the continuous adjoint, by the discrete adjoint of 'RK45', 'RK23' and 'DOP853', and through an event's time
   and state; `fem.assemble_matrix` / `assemble_vector` with dtype='float64'. Lanes w1463 and w1478 (written, not compiled, not run): Radau's
   discrete adjoint; resets and scheduled times; states as the rows of y0; `integrate.forward_sensitivity`'s rule (y, dy, the events, across
   resets); the rules of dde, cde, sde, dae and fem's forms over their float64 `_vjp`; the solver objects (`ode_step`, `ode_dense_evaluate`,
   `ode_solution_evaluate`, the starts); `pde.shallow_water` and `pde.spectral_burgers` by their statements in float64, with the sine, the
   cosine and the hyperbolic tangent of float64 numbers as operations of the statement kit. Left, each a task that can start at once with its
   files in `~/mojolearn-evidence/w1478/tasks.txt`: the large-state form (`integrate.solve_ivp_vjp` has no dtype, `stiff/adjoint.mojo` and its
   cells are float32; a float64 call of it is refused in words); the second derivatives of a finite-element form; the pair, spectral and
   axis-gather adjoints' recorded rules; a sparse constant in a saved program.
7. Float64 gradients of mechanics and pde (lane w1465). Written: `mechanics.solve_hamiltonian_vjp`, `pde.heat_backward`, `advection_backward` and
   `wave_backward` with dtype='float64', and the rules of `solve_hamiltonian`, `heat`, `advection`, `wave`, `spectral_poisson` and `spectral_heat`
   over float64 tensors. Lane w1471, written: the transforms of `fft` and the seven flows of `pde` (`src/flow`) with their `_vjp` and their
   gradients over float64 tensors. Written since (lanes w1463, w1478): a tensor given for a setting of a float64 call
   (`autograd/ops_api.mojo` `_function_bound_wide`); `spectral_burgers` and `shallow_water` (their statements); `spectral_heat`'s gradient in
   the diffusivity (`pde/rules_linear_steps.mojo` `_spectral_rate`).
   The files of each: `~/mojolearn-evidence/w1465/tasks.txt`.

## F2. Untangling for compilation (lane w622, 2026-12-23; AGENTS.md part 5 "Compilation and verification are untangled")

SWEPT 2026-12-28. DONE; nothing of this section is open. The cuts of the seven slow units are lane w981's, the check keys w984's.

Measured at lane/w506 (reach-25, `tools/ops/core_reach.py`). Done by lane w622 (the orchestrator measures it with
`bash tools/ops/untangle_demo.sh`; `tools/tests/test_untangle_demo.py` pins the ceilings):

- The estimator list is compiled into ONE library: `core/member_schema_directory.mojo` (generated) is in the new
  `index` unit only; every other library reads its words once per column (`SEAM_SCHEMA_DIRECTORY`) through one body
  (`core/member_schema_directory_read.mojo`). Audit w622a: an estimator's TABLE INDEX is also in every unit's
  generated rows (`_R<index>`) and inside rows (C56 `constructs`, `out_state_index`, `delivered_by`), so an estimator
  inserted in its family's file still moved every unit holding a later estimator, and meta through every
  `SCHEMA_INDEX_*`. The table order is now append-only (`src/core/schema/table_order.txt`: the base kept in file
  order, every estimator added since appended there; the generator refuses a forgotten line) and only the three
  `SCHEMA_INDEX_*` a door names are written (`gen_member_schema.py` `INDEX_NAMES`). An estimator added: about 21
  libraries or more before, 4 after (the owner, the index unit, the front, evidence for the hash). Removing an
  estimator of the base still moves the indexes after it once.
- A new member family and a new notice code are leaves (`core/member_family_<name>.mojo`,
  `core/member_notice_code_<name>.mojo`); `MEMBER_FAMILY_COUNT` is `core/member_family_count.mojo`, which no unit
  imports. A family number: 29 libraries before, at most 2 after. A notice: 16 before, 9 after (its renderer).
- The schema decoder holds no estimator: its bytes move only with a struct field of `core/member_schema_types.mojo`,
  which every library compiles anyway, so it adds no rebuild of its own (not split).

Done by lane w755 (2026-12-23; written, not compiled, not run; the causes per round and per unit are in
`~/mojolearn-evidence/w755/why_all_rebuilt.md`, by reading):

- Libraries taken from the last round by key (`capi_split.py build --reuse-from`, `tools/ops/unit_reuse.py`,
  `tools/ops/local_round.sh`). Every round leaves `out/unit_files.tsv` (each library's closure, file by file) and
  `out/logs/rebuild-causes.txt` (`CAUSE <file> -> N libraries`): read the next hub to cut from those, not by hand.
- A function's rows are numbered within its own unit's module (`gen_function_schema.py` ROW_NUMBER_WIDTH): the "shared
  stamp" of the item that stood here was the table index in every constant's name. A function added: up to 15 units and
  the front before, its unit, evidence and the front after.
- `core/member_notice_category.mojo` out of the renderer: a notice rebuilds 7 units, 10 before (trees, stats and
  decomposition wanted a category number or a fixed text only).
- `MEMBER_TEXT_OBJECTS` in `core/member_labels_types.mojo`: `core/archive_member_common.mojo` compiled the attribute
  readers and the presented forms into every library that saves a model for this one word; `core/member_schema_run.mojo`
  is in 11 units, 19 before, `core/member_present.mojo` in 10, 19 before.

Done by the audit w755a (2026-12-23; written, not compiled, not run; counts from the reach-25 tables and the import
lines, `tools/tests/test_untangle_demo.py` holds the cuts):

- The reuse key (`tools/ops/unit_reuse.py`, version word v2) also holds the linker's version and environment, the
  LIEF that rewrites a library, the installed toolchain packages and the one unkeyed audit; the round script
  regenerates the sources a build writes, unsets MACOSX_DEPLOYMENT_TARGET as `capi_build.sh` does, and takes from the
  newest round of its own checkout.
- `core/meta_fitted_copy_late.mojo` (with `meta_holds_states`): the trees library left the model file archive, 28 core
  files (`core/member_meta_archive.mojo` and `core/archive_member_entry.mojo` in 7 units with formats, 8 before;
  `core/onnx_ml_import.mojo` likewise). No proof about the order of a copy and a mint was needed: the member already
  copied through the late-bound entry, only its import named the file of the direct walk.
- `core/member_schema_state.mojo` (22 units) is the record's layout and its readers only: the class names behind its
  forget point are `core/member_forget_point.mojo` (a forest class added: `core/forest_class_names.mojo` was in 22 units
  through the record, now in the ones that hold the host door or a forest's file), and what a set_params keeps is in its
  one caller's module, `core/member_host_params.mojo` (22 units per such edit before, 8 after). Its two edits since
  2026-12-21 were one of each kind. Left at 22: a field added, which changes the layout every holder compiles, so no
  split of the file helps; batch field additions, as for `core/member_schema_types.mojo`.

Done by lane w968 and its audit w968a (2026-12-27; written, not compiled, not run). The counts are the libraries an edit
rebuilds, the front included, read from the import lines and the round tables r36 and r37 (`unit_files.tsv`);
`bash tools/ops/untangle_demo.sh` and `tools/ops/core_reach.py` measure them, `tools/tests/test_untangle_demo.py` holds the
import lines. Every moved body is the old one, so no call, lookup, copy or lock is added:

- `core/member_host_door.mojo`: 11 libraries before, 7 after. The construction half is `core/member_host_make.mojo`; the
  tokenizer's, the trees', the statistics' and the formats' libraries no longer compile the fit and the calls. nnrt keeps
  it: the ONNX export reads a model file through `core/archive_member_module.mojo`, which calls a neural module.
- `core/member_state_ops.mojo`, `core/member_meta_archive.mojo` and the notice renderer `core/member_notice_text.mojo`: 8
  before, 5 after (front, evidence, meta, metricsfn, recipe). The mint, the free and the state outputs are
  `core/member_state_mint.mojo`; a load's kept children are `core/meta_children.mojo`. A mint handed no walk publishes it
  through `core/seam_meta_walk.mojo` (the meta unit's HELLO in a split build).
- `core/split_unit_map_families.mojo`: 25 before for a family given to a unit, 13 after, beside the index unit. The
  admission's and the splitters' split forms import a map of the families they ask (`tools/ops/capi_split.py`
  `SPLIT_FAMILY_LEAVES`). The 13 hold the resolver, which routes any family.
- `core/member_schema_types.mojo`: every library before. `core/split_unit.mojo` held it for one function, now
  `core/split_unit_hook.mojo`; `core/fn_entry_kit.mojo` and four readers of a float's text read the leaves. 12 of the 37
  libraries of r37 leave it (the three tails, the three distribution units, laws, linalg, index, statfn, statfit, nbr),
  and so does each unit made since r37 that reads no schema (`tools/ops/core_reach.py` counts them).
- The layer declaration and loss classes are lines of `core/schema/table_order.txt`: an estimator added rebuilds nnlayer no more.
- A comment or docstring edit moves no key of a laptop round (`tools/ops/mojo_code.py`); a file read with any doubt is
  keyed by its raw bytes.

Decided, each with its reason; nothing of this section is open:

- `SCHEMA_HASH` in the evidence library stays (1 library per schema edit): the verify command is protected (AGENTS.md), and
  a check program with no front has no run-time word to compare its table files with, so the cut would lose a check. It
  re-verifies nothing: a verify key leaves the word out under its proof (`tools/ops/capi_split.py` KEY_SCHEMA_MODULE).
- The lists of estimator names and function paths stay in every verify key (a name added runs every group). A run asks the
  estimators' list by more than the names its tests state: by member family and kind, where "none" is an answer that a saved
  file holds (`core/member_meta_archive.mojo` `_class_of`, `core/member_schema_cache.mojo` `schema_kind_ref`), by names
  written in product code, and by its count. No table says which test asks which, so a key of the stated names alone would
  carry a stale verdict. The names in product code are read from it now (`tools/ops/capi_split.py` THE NAMES THE CODE
  CHOOSES); the questions by family and kind would need every entry of the families a group reaches in its key, and the
  count out of the refusals' texts. An edit of Ridge's arithmetic reaches all 58 groups today
  (`docs/ARCHITECTURE_HEALTH.tsv`), so that reach is cut first.
- `core/member_notice_text.mojo` stays whole: each library that renders names every notice, so per-leaf texts take none
  off a new one. Rendering in the front only would cost a call through a slot per notices read, which a search pays per fit.
- `core/member_schema.mojo` and `core/member_schema_run.mojo` stay whole: they hold no per-family reading (one family named in
  the first, three in the second, on a condition each), and every library that holds them makes a state by name
  or reads a fitted one, which runs the reader. Cutting the attribute read out of construction would add an indirect call.
- `core/member_schema_types.mojo` and `core/member_abi.mojo`: a struct field changes the layout every holder compiles, so no
  split of the file helps. A new constant is a leaf module (`docs/build/HOT_GROUPS.md` section 15); fields are added together.
- `core/seam_archive.mojo`, `seam_door_family`, `seam_schema_finish`, `seam_seq_steps`, `seam_capi_results` keep the whole
  family map: each stands only in libraries that hold the resolver, so a map of their own would take none off.
- `core/native_archive_reader.mojo` and `core/soft_f64.mojo` are stable (3 and 2 edits): not routine, nothing to cut.

LEFT BY THE CUT OF THE SEVEN SLOWEST UNITS (lane w981, 2026-12-28; `docs/build/HOT_GROUPS.md` section 17;
`~/mojolearn-evidence/w981/CUTS.md` has the tables):

- DONE by lane w1083 (section 17, THE LEFTOVERS; written, not compiled): the Mamba decode sessions' entry, one admission
  and one model-file module a unit, the spectral assignment's k-means by seam, the dead operations of the sequence model
  table, and the block fixtures out of every library. What stays compiled twice, and why, is in that section.
- `x_prep/prep_member.mojo` (8,765 lines) is read by metricsfn, prepfn, prepsel, statfit and statfn; lane w976 named
  it (SLOW_UNITS.md item 6). Reading only.

GRADIENT RULES LIVE WITH THEIR FAMILIES (lane w1110, 2026-12-30; AGENTS.md "Where a body lives"; docs/ARCHITECTURE.md;
written, not compiled, not run; the count is `~/mojolearn-evidence/w1110/reach.tsv`, the mechanism
`~/mojolearn-evidence/w1106/mechanism.md` THE RULE INTERFACE):

- DONE: the rule interface (`autograd/rule_door.mojo`). The session, the member node, the estimators over estimators and
  the deriver import no family's rules; a rule is asked through one door of the unit that holds it
  (`core/split_unit.mojo` SPLIT_OP_RULE). Linear algebra's rules live with the linalg functions
  (`decomposition/rules_linalg.mojo`, `rules_linalg2.mojo`, `rule_rows_linalg.mojo`; units decomposition and linalgfn),
  the rotations' with spatial.transform (`astro/rules_rotations.mojo`, `rule_rows_rotations.mojo`; unit rotations).
  Every other family's rules were the rows of a unit of their own, `rules`, until they moved (below). The rule kit reaches the tape nowhere (`autograd/rule_op_words.mojo`).
- DONE by lane w1110b (written, not compiled, not run): what every family's rows share is one module
  (`autograd/rule_family.mojo`); fft and signal (`signal/rule_rows_signal.mojo`; units signal, filters), pde
  (`pde/rule_rows_pde.mojo`; stats), the rest of linalg (`decomposition/rules_matrices.mojo`), the distributions
  (`metricsfn/rule_rows_laws.mojo`; tails, tailsmore, tailslast, dists, distsmore, distslast, statfit), the statistics
  (`metricsfn/rule_rows_samples.mojo`; statfn, prepfn), sparse.linalg (`spectral/rule_rows_sparse.mojo`; spectral,
  linalgfn), sparse's constructions (sparsemake), graphs (graphfn), utils.sparsefuncs (prepfn), sums of shards (meta), and
  of the images the windows, the resizes and the warps (`image/rule_rows_image.mojo`; image), special
  (`signal/rule_rows_special.mojo`; special, tails), the great circle arc (`spatial/rule_rows_spatial.mojo`; stats), the
  optimizers (`optimize/rule_rows_optimize.mojo`; optimize, optsearch), solve_ivp and odeint
  (`optimize/rule_rows_ivp.mojo`; optimize), the isotonic fit (`x_linear/rule_rows_linear.mojo`; linear), training's losses
  and backwards (`training/rule_rows_training.mojo`; nnsession), neuralops (image), interpolate's fits and calculus
  (`interpolate/rule_rows_interpolate.mojo`; interpolate), simulated paths and prices (`mcrisk/rule_rows_mcrisk.mojo`; random).
- DONE by lane w1110c (written, not compiled, not run): the maps (`interpolate/rules_maps.mojo`, `image/rules_ndimage.mojo`,
  `astro/rules_astro.mojo`, `signal/rules_integrals.mojo`, `x_prep/rules_extmath.mojo`), the metrics
  (`metricsfn/rules_metrics.mojo`; metricsfn), the distances and pairwise kernels (`spatial/rules_distances.mojo`; stats).
  ONE unit compiles a family's rules where its tables lie in several (`capi/split/front/autograd/rule_rows.mojo` `_beside`):
  statfit for the laws' seven, optimize for optsearch's, signal for filters', special for tails', linalgfn for
  decomposition's linalg, spectral for linalgfn's sparse, statfn for prepfn's order statistics; the unit lists above are the
  units of the TABLES.
- DONE by lane w1110d (written, not compiled, not run): the tables, choices, merges, studies, records and fits, each function's
  rule with its entry table: `x_prep/rules_columns.mojo`, `rules_marker_genes.mojo`, `rules_powers.mojo` (prepfn);
  `metricsfn/rules_scores.mojo`, `rules_calibration.mojo` (metricsfn); `covariance/`, `spatial/rules_points.mojo`,
  `bayes/rules_chains.mojo`, `geostat/rules_field_pairs.mojo` (stats); `hierarchy/` (density); `conformal/`,
  `resample/rules_drawn.mojo` (meta); `decomposition/rules_codes.mojo` (decomposition), `rules_shared_counts.mojo` (graphfn);
  `x_linear/rules_least_squares.mojo`, `rules_paths.mojo` (linear); `mcrisk/rules_tails.mojo` (random);
  `image/rules_patches.mojo` (image); `portfolio/` (optimize); `pharmadev/` (pharma); `survival/`, `ecg/rules_beats.mojo`
  (survival); `tsa/rule_rows_tsa.mojo` (series). `tools/tests/test_rule_units.py` fails when a function with a rule has no unit
  that answers it in the split library.
- DONE by lane w1110e (written, not compiled, not run): THE UNIT `rules` IS GONE, for no rule is left in it. The embeddings and the
  served functions each with its entry table; every class's rule with its family (`autograd/member_family.mojo` is what they
  share: `x_linear/rule_rows_models.mojo` linear, `x_prep/rule_rows_transformers.mojo` prepsel, `kernel_methods/rule_rows_kernels.mojo`
  kernel, `naive_bayes/rule_rows_densities.mojo` prob, `cluster/rule_rows_clusterers.mojo` cluster, `hierarchy/rule_rows_merges.mojo`
  density, `decomposition/rule_rows_components.mojo` decomposition, `sequence/rule_rows_perceptron.mojo` nnmodels,
  `sequence/rule_rows_layers.mojo` nnlayer, `tsa/rule_rows_forecasters.mojo` series, `signal/rule_rows_transforms.mojo` signal,
  `covariance/rule_rows_estimators.mojo` stats, `mcrisk/rule_rows_copulas.mojo` random, `survival/rule_rows_hazards.mojo` survival,
  `ensemble/rule_rows_selectors.mojo` meta, `image/rule_rows_extractors.mojo` image); the front answers a class's unit; what an
  estimator over others is made of is a line of its family (`autograd/member_compose.mojo` THE LINE), and why a class has no rule
  is `ensemble/rule_rows_reasons.mojo` (meta); `preprocessing.power_transform`'s rule is compiled by statfn alone.
  `tools/tests/test_rule_units.py` covers the classes and runs each `find` in place of reading its words.
- OPEN: the forecasters and
  engines lane w1106h left (ExponentialSmoothing's initial states, ProphetForecaster, the pharmacometric and
  mixed-effects sensitivities), each rule in its family.
- COMPILE DEPENDENCY ISOLATION (lane w1371, 2026-12-31; gaps and designs: lane w1352's `gaps.md` and `tasks.txt`; what each
  came to: `~/mojolearn-evidence/w1371/tasks.txt`, runs: its `needs.txt`). Written, not compiled, not run.
  - DONE: the resident store's operations are leaves. `core/transport_abi.mojo` (every library compiles it) is frozen with the
    transport's own operations and `XP_OP_COUNT` at 47; the 33 feature operations are `core/xp_dev_<topic>.mojo`, their count
    `core/xp_dev_count.mojo`, their shapes `x_prep/store_transport_schema.mojo`. A new operation rebuilds the prep unit and its
    callers (`tools/ops/untangle_demo.py` scenario `device_op`, `tools/tests/test_xp_dev_numbers.py`). `core/fn_entry_kit.mojo`
    is frozen by its note and `tools/tests/test_fn_entry_kit_frozen.py`.
  - OPEN, the orchestrator's run: THE SWITCH of lane w1185 (`tools/ops/abi_split_apply.py`, its plan of ten steps) is what makes a
    member flag a word of a topic file and takes the host door out of every unit but the front; it is not applied. Until it is,
    one flag in `core/member_abi.mojo` rebuilds all 123 libraries, and an edit of a leaf that a wrapper of
    `core/member_device_io.mojo` names rebuilds that file's importers.
  - OPEN, needs `core_reach.py`'s tables after the switch: what else puts over 100,000 core lines into meta, mselcv and nnimport
    (one `never` row of `tools/ops/layering.json` per edge the tables name).
  - OPEN, not started: optimize in two ranges. A cut of its operation table alone divides what is instantiated and not the
    closures (the function entry `optimize/optimize_fn_entry.mojo` holds the bodies of qp, linprog, milp and minimize and imports
    the rest), so one solver's edit would rebuild two libraries: the closures are parted first, then the unit.
  - OPEN, not started: the neural libraries' one closure (the three Session member modules import `autograd/ops_api.mojo` and
    `autograd/session_store.mojo` whole); a Fable lane, with the names each part uses read from the tables.
  - NOT MADE, and why: `core/cell_call.mojo` in a host and a device module. Its users instantiate one generic for both columns and
    import the device files themselves, so a split removes nothing from any closure.

### Verification keys: what an edit reverifies (lane w1427, 2027-01-01; written, not run)

The cause, what was cut and what stays are in `tools/ops/untangle_demo.py` (WHAT THE GROUPS' COUNT IS) and
`tools/ops/mojo_words.py`; the lane's reading is `~/mojolearn-evidence/w1427/cause.md`, its designs `tasks.txt` beside it.
  - DONE (written): a module of `comptime` words is in a library's build key and in a verify row's key by the names that
    library's files import from it. A word added to a topic of the member interface rebuilds and reverifies nothing until a
    file reads it (it moved 12 libraries, the front among them, and so all 94 verify groups).
  - DONE (written): the health record says "all" where an edit moves every verify group (by the key alone an edit of any
    family's library does); a family added with a verify table no longer turns the merge check red. An edit of the host door
    or of the resident store is related to every group.
  - STAYS, and why: a group's key holds every library its tests could run in. The front runs every test and its own code
    makes classes of other families by name, and the rule door answers a name from a unit its text chooses, so no reading of
    imports says which group cannot reach a unit. What cuts it is the record of what each unit's process opened
    (`tools/release_changed.py` WHAT THE LANES OPENED), which exists and takes effect from the first recorded column.
  - OPEN, the largest, needs a recorded column to be judged against: the front's two generated tables of the functions
    (`core/function_schema_table.mojo`, the front's form of `core/function_schema_rows.mojo`) by the names a group can ask
    for. Today an added function moves the front, and so every verify test on every device.
  - OPEN, an edit of files the verify command runs: the evidence unit asks the front to run a test in place of compiling the
    verify runner (it is rebuilt by every schema edit and every added function).
  - OPEN, after a recorded column: the reach by what a seam's handler can run, with the check that what a process opened is
    inside its unit's reach.
  - OPEN, needs the compiler's answer on one unit built twice: the same reading by names for a module with functions
    (`core/law_codes.mojo`, `core/law_maps_more.mojo`: an added distribution rebuilds 23 libraries).

## G. Measurements owed (each needs a GPU run Andrew approves; none is decided on reasoning)

- (lane w1421, 2027-01-01) The January wave's owed timings in one table, a row a timing with its two arms and cases:
  `~/mojolearn-evidence/w1421/measure.md` (every row's second arm is in the code since lane w1437). Open work: one
  optimizer launch for tensors allocated apart (the design, corrected by w1437, for a Fable lane:
  `~/mojolearn-evidence/w1421/design_optimizer_pool.md`).
- (added by audit w986a from the lanes' notes, each NVIDIA, both arms on one box) the Program methods' one indirect call and the block
  layers' held pointer against the direct calls before lane w981 (a Mamba decode step's before lane w1083); the constants of the cost rules of `linprog` and of `lm` / `trf`
  (`~/mojolearn-evidence/w996/measure/`, `w1006/measure/`); the constant of `splu`'s ordering rule (`w1003/needs.txt` item 5).
- (added by the sweep of 2026-12-28, from sections D, E0 and F) the CatBoost status event against the first whole-queue
  synchronize (`src/xtrees/tree_import_device.mojo`; arm not written); a device hand-off between a meta-estimator's members, a
  timing per family (arm not written); `MOJOLEARN_CD_RANDOM_FUSED` and `MOJOLEARN_CD_FAST_GRAM_SWEEPS` (both arms in the code);
  `linalg.expm`'s cross-over at orders 32 to 128; the host GEMM's split point.
- (lane w886, 2026-12-25; `docs/plans/SCIENTIFIC_COMPOSITION.md` part (e)) One body or two, where reading cannot show the
  one free of cost. In every row the old bodies are the default today. The arms of the second row and of the last four are in the code; the others
  are written when their A/B is, as an arm default off. Each: NVIDIA and AMD, quality beside the time.
  - `MOJOLEARN_NN_FAST_GELU_NDTR`: gelu and its derivative with Phi as `identical_ndtr` against 0.5 (1 + erf): the
    forward and backward launches at 2^16 to 2^24 values.
  - `MOJOLEARN_AG_FAST_LONG_LINE_VJP` (arm: `src/autograd/function_rules_expr.mojo`): the gradient of `special.softmax`
    and `log_softmax` over one to eight lines of 2^10 to 2^22 values, the row launch against the program of four launches; it
    also places `ROW_LINE_MOST` (4,096, by reading).
  - `MOJOLEARN_CORE_FAST_CLASS_SOFTMAX_LSE`: the float64 class softmaxes of `xtrees/ops.mojo`, the multinomial GLM and
    GBDT against the row fold of `core/lse_line.mojo`: predict_proba at 3, 10 and 100 classes.
  - `MOJOLEARN_GBDT_FAST_SIGMOID_UNIT`: the soft-integer sigmoid of GBDT's and the GLM's device kernels against the
    binary64 unit (`sd_expit_core`): binary predict_proba and a Logloss fit.
  - `MOJOLEARN_PREP_FAST_CENTER_EXPM1` (`fast` only): the power transform's float32 expm1 against the copulas' series:
    PowerTransformer.fit, Yeo-Johnson and Box-Cox.
  - `MOJOLEARN_CHOL_FAST_SMALL_ONE_FOLD`: the ten small float32 Cholesky factors (pharmacometrics, geostatistics, state
    space, sequential Monte Carlo, x_decomp's panels, x_linear, vecar, NLME, spectral) in one fold order, and the two float32
    Jacobi rotations: one fit of each family at its usual dimension and at twice it.
  - `MOJOLEARN_OPTIMIZE_FAST_LU_ONE_BODY`: the L-BFGS middle system's LU (`optimize/min_body.mojo` `_lu_small`, one
    reciprocal a column) as `core/lu_inverse.mojo` `lu_factor` (a division a row): L-BFGS-B at maxcor 10 and 30.
  - `MOJOLEARN_AG_FAST_LSE_ROW_CELL` (arm: `src/sequence/coop.mojo` `coop_row_lse`): the backward of `special.logsumexp` over
    lines of 32 to 4,096 values on a cell of 32 lanes against the one-thread launch the Session's forward makes: 2^4 to
    2^16 lines. Taken, the Session's own forward takes it too.
  - `MOJOLEARN_SURVIVAL_FAST_COX_ONE_SOFTPLUS` (arm: `src/survival/cox.mojo`): the l1 penalty by the shared softplus and
    tanh: CoxPHFitter with a penalizer at 8 and 512 covariates (host arithmetic of either library).
  - `MOJOLEARN_MCRISK_FAST_TAU_B_ONE_BODY` (arm: `src/mcrisk/copula.mojo`): the copulas' tau-b in SciPy's form:
    GaussianCopula.fit_corr_param at 4 and 256 margins.
  - `MOJOLEARN_CORE_FAST_TUKEY_LOG_BETA` (arm: `src/core/law_moments_maps.mojo`): the Tukey lambda law's moments by the
    shared log-beta: stats.tukeylambda.var over 2^10 to 2^20 shapes near -1/2.
  - (lanes w903 and w903a, the audit of these folds, add no row: every fold they found to cost something was repaired
    without one, `~/mojolearn-evidence/w903/costs.tsv` and `w903a/costs.tsv`.)
- (lane w904, 2026-12-25; the lane is not merged) NVIDIA and AMD, quality beside the time:
  - `MOJOLEARN_METRICS_FAST_R2_ONE_PROGRAM`: R^2 has two bodies: the binary64 program (`glm/linear_score_program.mojo` and
    `metrics/metrics_reg_run.mojo` REG_R2) and the float32 one (`metrics/r2_entry_*.mojo`), which r2_score's default call
    and 28 estimators' score take. One program for all: r2_score at 10^3, 10^5 and 10^7 rows, plain and weighted. The
    program is the more exact one, so it wins unless it is slower.
  - `MOJOLEARN_CORE_FAST_LOG_WORDS_WIDE`: predict_log_proba of a float32 block in float32 arithmetic (`log_words32`)
    against through binary64 (`log_words32_wide`), 10^4 to 10^7 words, on the host: one form for every class. The wide form
    keeps the log of a probability below 2^-126 finite.
- (lane w892, 2026-12-25) `src/xtrees/trees_meta_vote_run.mojo` `member_f32_block`: a float64 member's block is
  rounded to float32 by one serial loop. The B arm is `member_convert(wide, MEMBER_F64, cols, words, MEMBER_F32, rows,
  cols, False)`: the same rounding split over the cores, at the price of a call, one small allocation, the dtype tests
  and the task count per member. Time soft `VotingClassifier.predict_proba` and `StackingClassifier.fit` over
  LogisticRegression members (their probabilities are float64), both arms on the same box in the same job, at 2^8,
  2^14 and 2^20 rows, 2 and 32 classes, 3 and 20 members, on data of no board row, with the outputs compared equal. It
  wins only if it is slower on none of them beyond the noise. No bits change.

- (audit w874, 2026-12-25) The accurate log-sum-exp finish (the largest term plus `log1p` of the rest,
  `src/core/lse_line.mojo`) is not yet taken by `KernelDensity`, the tree density and the multinomial GLM loss:
  they call `lse_finish` on the whole sum and do not carry the position of the largest term, so a confident GLM
  row's loss loses its relative digits (`logsumexp([0, -40])` was 0 for 4.2e-18 before the repair). Carrying the
  position costs one compare or select per element in their folds; "no refactor adds cost on a hot path" holds
  it until an A/B on NVIDIA times the fold with and without it on each of the three. Bits change when it lands.

- (audit w749a) `-D MOJOLEARN_NEIGHBORS_FAST_AUTO_TREE`: `algorithm='auto'` taking a KD tree or a ball tree by the
  cost rule of `src/cluster/neighbor_search.mojo` `neighbor_auto_takes_tree` against the brute-force search, the
  B arm and today's `'auto'` (row in docs/apple-fast/EXPERIMENTS.md). Lane w749b: the rule is an integer cost
  comparison of rows, features and leaf size, with no dataset or board shape in it; it is wired for the
  neighbour estimators and `LocalOutlierFactor`. The same A/B decides whether `'auto'` in `DBSCAN`, `HDBSCAN`,
  `OPTICS`, `Isomap`, `LocallyLinearEmbedding` and `KernelDensity` (whose tree words lane w749b wrote) should
  take it too: time each estimator's `algorithm='kd_tree'` against its `'brute'` on the same box in the same job,
  on neighbouring shapes and one non-board dataset, quality (labels, core distances, embedding) beside each time;
  until then `'auto'` stays the fused brute-force fit in all six.
- `PoissonRegressor` / `GammaRegressor` / `TweedieRegressor`: the default Newton-Cholesky
  (`solver='newton-cholesky'`, the route these estimators always ran) against scikit-learn's default word
  `solver='lbfgs'` (genuine since audit w749a: `x_linear/glm_lbfgs*.mojo`), on the same box in the same job,
  coefficients, deviance, iterations and time of both: neighbouring sizes from 2^10 to 2^20 samples with 8, 64 and
  512 features (Newton pays a d x d Cholesky an iteration, L-BFGS more iterations), with and without sample
  weights, on data of no board row (lane w749b, 2026-12-23; the decision it serves is in section H).
- `FactorAnalysis`: the default exact decomposition (`svd_method='lapack'`) against scikit-learn's default word
  `svd_method='randomized'` (genuine since lane w749b: `x_decomp/fa_owner.mojo` `_randomized_loop`, iterated_power
  3), on the same box in the same job, log-likelihood, noise variances and time of both: n_components 2, 8 and 32
  of 64, 256 and 1024 features, 2^10 to 2^18 samples, on data of no board row (the decision it serves is in
  section H).
- `FastICA`: the default whitening (`whiten_solver='eigh'`) against scikit-learn's default word `'svd'` (genuine since
  lane w768), on the same box in the same job, the time of the whitening and of the fit, and the distance of the
  whitened data's covariance from the identity for both: 2^10 to 2^18 samples with 8, 64 and 256 features, and 64
  samples with 256 features, with and without two nearly dependent features, on data of no board row (the decision it
  serves is in section H).
- `fast` softmax / cross-entropy rows: the serial `fast` branches were deleted without an A/B (old vs new, NVIDIA).
- AFT's native fused float64 step (speed unmeasured); the IVF seeding copy kept beside the one k-means++ body.
- The two convolution bodies (keep both until measured).
- `linalg.matmul` of a stack: when the products take one launch together (src/gemm/gemm_stack_device.mojo
  STACK_FLAT_FMAS 2^24, STACK_CHAIN_STEPS 4096; estimates from a launch's cost and the flat cell's rate): one launch
  against one GEMM a product, at m n k of 2^20 to 2^27, k of 2^8 to 2^16 and 2 to 1024 products.
- `signal.convolve` / `correlate` of integers, method='auto': the transform against the direct sum
  (src/signal/ntt_body.mojo NTT_LAUNCH_TERMS 2^20, a butterfly counted as four terms; estimates): both methods at full
  lengths 2^10 to 2^22, second inputs from 2^6 words to the first's length, int32 and int64.
- `KDTree` / `BallTree` on the GPU, walk against scan (lane w748, 2026-12-23; UNMEASURED: the threshold is reasoning).
  `src/cluster/space_tree_cells.mojo` `tree_route_scan` walks the tree when `2 * leaves_read * (rows a leaf + 3 *
  levels) < n` and reads every row otherwise (both routes give the same answer, bit for bit; the rule moves time
  only). The factors 2 (a walk's scattered reads and uneven threads) and 3 (bounds judged per ancestor) are estimates.
  The A/B that decides them, on NVIDIA, both routes forced on the same tree (the rule's one `return` is the switch):
  `query` at k = 1, 10 and 100, d = 2, 3, 8, 16 and 32, n = 10^3 to 10^7 by decades, leaf_size 10, 40 and 160, 10^4
  queries, on uniform rows and on clustered rows (a mixture of 100 Gaussians), euclidean and manhattan; `query_radius`
  with r set for about 10 and about 1000 rows a query; `kernel_density` at rtol 1e-8 and 1e-3. Since audit w748a the
  scan route of `query` IS the neighbours' brute-force search (`NearestNeighbors(algorithm='brute')`'s tiled route,
  through its seam) and the scan route of `kernel_density` IS KernelDensity's sum, so the A/B's scan arm for those
  two is that route itself; `query_radius` and `two_point_correlation` have no brute-force route with their contract
  (the radius search is a ball cover of one radius above zero) and scan with the walk's leaf loop, a thread a query:
  whether a tiled all-pairs count would beat it at small n is the same A/B's question. Also unmeasured: the device
  build's two radix sorts a level against one segmented sort, TREE_SLICE (256 rows a slice in the box and radius
  folds), the host radius walk's first list size (16 keys a query of a task, doubled when a query does not fit) and
  the pair count's one walk for all radii against a walk a radius (the walk reads no more rows and judges each node
  once; the A/B: 1, 8 and 64 radii on the shapes above).
- `KDTree` / `BallTree`, the device words (audit w748a, 2026-12-23; written, not compiled, not run): the tree's words
  stay on the device from the build on (`src/cluster/space_tree_device.mojo`, a registry in the form of
  `src/cluster/resident_centers.mojo`: the build's own buffers under a handle the tree holds; a query uploads its
  own rows only; the member releases the entry on FREE, refit and import, and a query puts it again when the
  calling thread's device plan names another device than the one it was made on). To run: the native
  checks of the family and verify's tree tests on the CPU and on one GPU; a two-device driver's query of one tree
  under each device (the move has no test yet: no verify form binds a test's calls to two devices). The caller's
  sample_weight is uploaded for each exact kernel density call (n words; the estimator's own one-shot route does the
  same).
- `QuantileRegressor`: the default ADMM (`solver='admm'`) against scikit-learn's `solver='highs'` (the linear program
  by the dual simplex method on one device thread), on the same box in the same job, coefficients, pinball loss and
  time of both: neighbouring sizes from 2^7 to 2^11 samples (the linear program holds about 6 n^2 float64 words and
  refuses a fit above 64 Mi of them) with 4 and 64 features, on data of no board row (lane w747b, 2026-12-23; the
  decision it serves is in section H).
- `linalg.schur`, `eig`, `eigvals`, `qz`: the batch of a QR or QZ sweep (audit w758, 2026-12-23; UNMEASURED:
  `src/decomposition/eig_general_cells.mojo` GE_STEPS 8 on the GPU, GE_HOST_STEPS 32 on the host, and
  `schur_order_cells.mojo` SO_SWAPS 16, the swaps of one round of `sort`). They change no word of an answer, only the
  time: every line takes the reflectors in the sweep's order whatever the batch. The A/B that decides them: one matrix
  and a stack of 256, orders 32, 100, 300 and 1000, `schur` (T and Z), `eigvals` (the window alone) and `qz`, with
  GE_STEPS 4, 8, 16 and 32 on NVIDIA, GE_HOST_STEPS 8, 16, 32 and 64 on the CPU machine at its full core count, and
  SO_SWAPS 4, 16 and 32 with half of the eigenvalues wanted. Beside them, on the same matrices: GE_ROUNDS_PER_READ 16
  against 4 and 64 (how many rounds run between two reads of the state words).
- `linalg.schur(sort=...)`: SO_ACCEPT, 32 eps (audit w758; UNMEASURED). This one is NOT a cost choice: it decides which
  exchanges of two close eigenvalues are refused ("Eigenvalues could not be separated for reordering"), the same ones on
  every column because one body applies it. What decides it: on random matrices of orders 10 to 300 and on matrices with
  eigenvalue pairs 1e-2 to 1e-6 apart, the block left below the diagonal by every swap in units of eps times the
  block's largest entry, and the residual |A Z - Z T| of the ordered form, at 10 (LAPACK's), 32 and 100; the smallest
  value that refuses no swap whose residual is at rounding.
- The constants of the optimization bodies that rest on reasoning (lane w759, 2026-12-23). Each changes results the
  same way on every column (one body), so none is an identity question; each A/B compares the answers and iteration
  counts of two values on the CPU column and the time on NVIDIA, on the SciPy test problems and on random problems of
  neighbouring sizes, none of a board row:
  - `optimize/ipm_body.mojo` IPM_FREE_REG (2^-27, the free variables' diagonal): 2^-20, 2^-27, 2^-34 on programs with
    1 to 64 free variables: status, objective against 'highs-ds', iterations. The dependent-row threshold beside it:
    half and double, on programs with duplicated and nearly duplicated rows. IPM_STALLS (10): 5, 10, 20.
  - `optimize/min_methods_body.mojo` STALLS (10), WOLFE_NOISE (2^-22), GRAD_NOISE (2^-20), CURV_EPS (3e-7): half and
    double each, BFGS, CG, Newton-CG and L-BFGS-B at the default tolerances: the final f and gradient norm, nit, nfev.
  - `optimize/roots_body.mojo` ROOT_STILL (10), ROOT_XTOL_MIN and ROOT_FTOL_MIN: half and double, every method of
    `root`: the residual's norm, the status and nfev.
  - `optimize/scalar_body.mojo` SCALAR_XTOL_MIN and `optimize/root_body.mojo` ROOT_RTOL_MIN: half and double: the
    bracket's last width and nfev.
  - `optimize/qap_body.mojo` QAP_NOISE (2^-20) with n QAP_ROUNDING above 16 nodes: against n QAP_ROUNDING alone: the
    objective reached and the exchanges taken, n of 8 to 512.
  - `optimize/trust_constr_body.mojo` BARRIER_FLOOR (1e-7): 1e-6 and 1e-8: optimality, violation, nit.
  - `optimize/slsqp_body.mojo` SQP_PAIR_EPS and SQP_LAM_TOL: a tenth and ten times: status, violation, nit.
  - `pkpd/ode_bodies.mojo` `_rounding_norm` (4 spacings; solve_ivp's implicit methods only): 2, 4 and 8 on stiff
    systems at rtol 1e-3 to the smallest accepted: steps, nlu, the error against a float64 reference.
  - The forms that changed with the same words (a matrix read by rows, or by columns, in simplex, ipm, lsq, trf, qap):
    time only, the lane's head against its base df9895c317, on NVIDIA in one job.
- MAX / Torch device copies and whole-device synchronization (plan D, item 3).
- The verify runner's cost in the front (size, import latency, memory), if it grows.
- Apple CNN rules that replaced timings taken at run time (lane w710, 2026-12-22; `src/x_cnn/device.mojo`
  `_apple_tn_plan` and the BatchNorm block kernels; no `identical` bits depend on them). On an Apple GPU, when Andrew
  asks: `tools/apple_speed_cnn/gemm_plans.mojo`'s forced-plan sweep for the weight gradient with both output sides at
  least 64 (the large tile against the small one on a 10-core M4, whose sweep predates the large tile), with 2 to 7
  columns or 1 to 7 rows, and for the bias gradient's one column (the matrix form against the 16 x 16 scalar tile),
  each also at a neighbouring shape (60 x 300, 70 x 243); and `fast` BatchNorm with fewer than 2048 values per channel
  (the block fold against the element launch).
- `fast` answers that can differ from run to run on one machine (lane w710a, 2026-12-22): eight places add floats in
  the order threads arrive, and none has a fixed order that is provably free. To time first, on Apple: the split
  matrix products of `src/x_decomp/device_fast.mojo` and `src/x_decomp/pca.mojo` with one slice per split, folded in
  order. Second, on NVIDIA: boosting's binary and half-byte histograms with the Int32 flush `identical` compiles
  (`src/checks/kernel_matrix.mojo` `deterministic_flush_for`). The others: the embedding's scatter
  (`src/autograd/kernels/embedding_fast.mojo`), MinCovDet's products (`src/x_decomp/mcd_bmma.mojo`, `mcd_bgemm.mojo`),
  sparse naive Bayes on fractions (`src/x_prep/fastnb_csr.mojo`), DART's leaf sums
  (`src/xtrees/dart_leaf_sum_fast.mojo`) and the pointwise histograms (`src/gbdt/methods/kernel/pointwise_hist2_*`).
- (lane w905a) `MOJOLEARN_CORE_FAST_OWN_QUEUE_UNLENT` (arm: not written; `src/core/session_queue.mojo` WHY NO CHOICE A CALL): an
  ordinary (host array) call of a listed family while a Session on device 0 has kernels queued. Arm A, the listing: its first wait
  drains the session's queue too. Arm B: a second context for calls that lend nothing, chosen per call, with scipy.fft's device tables
  and x_decomp's pool kept per context. On NVIDIA and AMD, median of 20 calls: special.erf, fft.fft, spatial.distance.cdist,
  linalg.qr and StandardScaler.fit at 2^10 and 2^20 values, (1) with no session, (2) with a drained session, (3) directly after a
  Session's matmul chain that runs about 1, 10 and 100 ms on the device; beside each time, the session's own time to its next
  `numpy()`. (1) and (2) must be equal in both arms; (3) says what the wait costs and what the shared device costs anyway.
- (lane w920a, 2026-12-25) `KMeans.transform` on a GPU, when Andrew asks for measurements: the cell by differences (the default,
  `centre_distance`, one pass) against the expanded cell it replaced (f9907411fd: two norm launches, then the dot product), and
  against the tiled launch the other k-means classes use (`sqdist_enqueue` of x_cluster/kpp_device.mojo, then a root pass). The
  whole transform inside the clock, at 10 and 1,000 clusters and 16 and 512 features, NVIDIA and AMD. The first pair does not
  decide the formula (the expansion answers 0 for a distance of 5 at norm 50,000); it says what the accuracy costs. The second
  pair may change the launch: the bits are the same.

## H. Decisions waiting for Andrew

SWEPT 2026-12-28. Settled since, by the code: his membership of the organisation is public; SciPy D11 (HiGHS's dual simplex
method is served) and D9, D10 (bool in `special`, empty `linalg` input: both answered as SciPy); PyTorch D7 and D8 (as torch).
The measurement boards stay out of the release archive (his words, C3). The compression libraries' and the Unicode data's licence texts are in
the packages (audit w986a: `packaging/licenses/`). Taken off this list on 2026-12-28 because they are defects or engineering and
no choice of his, each with a brief: the inner NUL read from an `.h5ad` file (`small-refusals`), `publish_ridge_multi`
(`supervised-device-fits`), the two arm tables (`define-arms`). FIRST, BEFORE THE PACK: what NOTICE and README say of the Modular runtime
libraries, and the full terms as a file in the packages; the proposed wording is in `~/mojolearn-evidence/w986a/WAITS.md`.
Added from the other sections: which answer `LanguageModelTrainer.save` gives (B 1, d); short-time transforms in double words (E); views in
place of address words (`SCIENTIFIC_COMPOSITION.md` T9). Added by the second reading, each from a note that had no line here:

- (lane w935a) A decision tree's threshold: one of the feature's own values (ours) or the middle of two neighbouring values
  (scikit-learn). It changes predictions between two training values: fitted on 0 and 11, the row 1 is class 1 here and class 0 there.
  Taken, it needs one time and one quality measurement first; design in `~/mojolearn-evidence/w935a/needs.txt` item 1.
- (`WHEEL_SIZE_AND_DEVICES_2026-12-20.md` section 8) Keep the native sm_89 libraries (about 43 MB of the NVIDIA wheel)? The native
  archives as one xz stream? Which NVIDIA library is the one verified? Today: kept; no; sm_80's PTX.

The older lines of this section:

- solve_ivp and minimize evaluate programs in float32 (results float32; tolerances floor near 1e-6 relative): keep, or
  move to 64-bit words like the quadrature family (slower on Metal)?
- Julia: how the native library is shipped (section I), and making the organisation membership public.
- Fault arms: an arm counts as caught only if EVERY verify test it names moves; arms that inherit many tests from
  one map row will read "not seen": give each such arm its own test names (the lane's recommendation, the default
  unless Andrew says otherwise) or let any one test moving count.

- PoissonRegressor / GammaRegressor / TweedieRegressor default solver: 'newton-cholesky' (ours: the route and the
  bits these estimators always had, measured) or scikit-learn's default word 'lbfgs' (genuine, unmeasured); lane
  w749a had moved the default to 'lbfgs' on reasoning and lane w749b restored it on 2026-12-23 (an existing
  estimator's default route does not change on reasoning); a same-box A/B of the two decides it (section G).
- FactorAnalysis default svd_method: 'lapack' (ours: the exact decomposition it always ran) or scikit-learn's
  default word 'randomized' (genuine since lane w749b, approximate, drawn from a seed); the orchestrator kept
  'lapack' on 2026-12-23; a same-box A/B of the two decides it (section G).
- FastICA and `decomposition.fastica` default whiten_solver: 'eigh' (ours: the eigenproblem of the cross products every
  fit ran, under scikit-learn's word 'svd' until lane w768) or scikit-learn's default word 'svd' (genuine since lane
  w768: `x_decomp/ica_owner.mojo` `_whiten_svd`, unmeasured); lane w768 kept the route on 2026-12-23 (an existing
  estimator's default route does not change on reasoning); a same-box A/B of the two decides it (section G).
- QuantileRegressor default solver: 'admm' (ours, any size, measured) or scikit-learn's 'highs' (exact LP, one device
  thread, refuses above 64 Mi words); the orchestrator chose 'admm' on 2026-12-23; a same-box A/B of the two on
  neighbouring sizes decides it (section G).
- PyTorch audit part (d) D9: torch's NaN answers where a Session's are finite or refused.
- Defaults that moved to the reference's value and cost something (lane w710a, 2026-12-22): `SpectralClustering`'s
  affinity 'rbf' (a dense n x n matrix; 0.9.1: the 10-neighbour graph); `LogisticRegression`'s max_iter 100 (0.9.1:
  1000; no warning when it stops early, only `retcode_` 3); `GaussianProcessRegressor`'s optimizer (0.9.1: None, a
  caller's own kernel used as given).
- Worktrees kept because they are dirty or unmerged: admit-tree, apple-release, records-091, release-091, src-move.
- A text value holding a NUL byte in the AnnData-compatible container (audit lane w669a, 2026-12-23; refused at the
  read by lane w1046, 2026-12-28). `set` refuses it in words in both forms (a list of str: every adapter refuses it
  where it packs the list, and the core refuses a rank-2 [values, bytes] list whose bytes hold more values; the Arrow
  form: `_arrow_text`), because every TEXT answer of `get` ends a value at its NUL. `read_h5ad` refuses it too, naming
  the element (`formats/hdf5_data.mojo h5_text_bytes`); trailing NULs are padding in both forms of HDF5 string.
  What is left, only if a user needs NULs inside names: carry it: the container already stores Arrow offsets + bytes, so `get` would answer a text part as bytes and
      offsets (Design 2's out form, `mojolearn_result_arrow`) and every language's reader would build its strings
      from the offsets instead of splitting at NULs. Cost: a C call, an offsets allocation (8 (n + 1) bytes) and a
      release per text answer in every language (ten readers changed), and a NUL-free answer pays it too; `set` of a
      list of str would then need the Arrow form or a byte count to carry the NUL as well.

## I. Release-line items carried from 0.9.1

SWEPT 2026-12-28. The formats library: DONE (`src/formats/h5ad_entry.mojo` imports `core.member_state_mint`). Julia, CRAN, the Arm
workflow, the wheel sizes and the freeze WAIT, as each line says.

- JULIA IS NOT REGISTERED (corrected 2026-12-22; an earlier note said done: only the request was posted).
  JuliaRegistries/General pull request 181415 is OPEN and blocked by a reviewer's comment of 2026-12-21 (saved:
  `~/mojolearn-evidence/briefs-20261221/julia-pr-181415-comments.txt`): (1) the published 0.9.1 package SEGFAULTS on
  Apple silicon in its default path (README's first example, KMeans `fit!`, inside the Metal identical cluster
  library; the CPU library works; the reviewer ran Julia 1.13.0 on macOS 27.2.1, aarch64). NOT REPRODUCED here on
  2026-12-22: on this laptop (Apple M4, macOS 26.5.2, Julia 1.13.4), a fresh depot, the published b116775429, the
  default path loads the Metal identical libraries, the README example fits and `Pkg.test` passes
  (`~/mojolearn-evidence/julia-segv-0.9.1/`). So the crash depends on something we do not have: macOS 27 (newer than
  the machine that built 0.9.1), the reviewer's chip, or Julia 1.13.0. NEXT: a GitHub Actions job on the free macOS
  runners (every macOS image offered, Julia 1.10 / 1.13 / latest) that installs the published package and runs the
  README example and `Pkg.test` on the default path and with `MOJOLEARN_LIB_NAME=mojolearn_core`: it is the CI the
  reviewer asks for in (3) and the only way we can see another macOS; if a runner has no usable Metal device the
  selector must fall back to the CPU library in words, never crash (check what the selector does when Metal
  initialization fails: a crash there is our defect whatever the OS); the same question for Python and the other
  languages on macOS 27 (the Python wheel was verified on this laptop's OS only);
  Andrew, 2026-12-22 ("do not dismiss this"): macOS 27 is NOT assumed to be the cause: Julia version, hardware,
  binary compatibility and library initialization remain possible. To do: permanent Julia CI; test the reviewer's
  exact Julia 1.13.0; obtain the reviewer's crash trace (a request on the pull request: drafted locally for Andrew
  to post); test the CPU and the Metal libraries independently; find out whether every language sharing the native
  libraries is affected; (2) binaries must come through Yggdrasil as `Mojolearn_jll`, not our own release assets (the Mojo
  toolchain is not buildable there today): ANDREW DECIDES (pursue Yggdrasil / install by URL or our own registry
  for now / ask the reviewer for an exception); (3) `Pkg.test` on GitHub Actions across Julia versions, with
  coverage; (4) the tag is created after registration (TagBot), not before; (5) ANDREW: make his membership of the
  `mojolearn` GitHub organisation public; a second owner is asked for. Nothing is posted on the pull request without
  Andrew; replies are drafted as local files.
  STATE 2026-12-23: (a) Andrew's membership of the organisation is PUBLIC (done). (b) A GitHub Actions job on branch
  `ci/julia-pkg-test` (`.github/workflows/julia-package.yml`; free runners; actions pinned to full commits as the
  repository requires) installs the published package and runs the README example and `Pkg.test`: macOS 26.7 pass
  (Metal and CPU), Ubuntu pass, macOS 15.8: the DEFAULT (Metal) path FAILS with "Failed to create Metal library ...
  deployment target ... not supported on this OS", the CPU library passes. The crash is not reproduced with Julia
  1.13.0 or 1.13.4 on macOS 26. (c) The reply is POSTED on the pull request (2026-12-23, Andrew: "do what you think
  is best"): results, the macOS 15 defect, a request for the reviewer's crash trace and chip, agreement on CI and tag
  order, and a question on the registry's preferred path for binaries (no exception asked; the pull request stays on
  hold). Text: `~/mojolearn-evidence/julia-segv-0.9.1/COMMENT_posted.md`.
  (d) 2026-12-22: the workflow is carried onto the integration branch (lane w700, two commits of `ci/julia-pkg-test`
  unchanged), so it reaches main with 0.9.2 and can be started by hand for any revision (`rev` input); the default
  revision it installs is the 0.9.1 records commit until the 0.9.2 records exist: set it at the release.
  THE METAL MINIMUM AND THE CPU FALL-BACK (every language on macOS): WRITTEN by lane w704, 2026-12-22, not yet run.
  The minimum is macOS 15.0, stated once (`tools/ops/macos_floor.py` METAL_MINIMUM_MACOS) and read by the build's
  target, the pack, the rows of columns.json and the docs; it is the lower of the two targets the Mojo compiler has.
  The one selector (`adapters/select/mojolearn_select.c` THE METAL RULE), which every language asks, takes the CPU
  library with one message when the macOS is older or the start check fails, on any macOS, and refuses a named Metal
  library in the same words. AUDITED by w704a: the start check loads and builds the set's own kernel and runs one tiny
  kernel whose answer it compares, in a process of its own (a crash or a hang there is a reason in words); each
  language says the message its own way; a program linked with the Metal library asks the same rule where it runs
  (`src/core/column_forward.mojo`) and uses the CPU library beside it; the build refuses a Metal library compiled for
  another macOS than the minimum. To run: `tools/tests/test_select_choice.py`, `tools/tests/test_macos_floor.py`; the
  first Metal unit built with `apple-m1` (the build now checks its target itself); the C++ row of
  `tools/ops/install_checks.sh` on the Mac; then `julia-package.yml` with the 0.9.2 records commit as `rev` (its jobs
  `old-macos` and `metal-refused` test the fall-back on a real Mac). STILL OPEN: the reviewer's crash on macOS 27 is
  not reproduced; the start check sees a Metal that crashes on a first kernel, not a crash in one later kernel.
  WRITTEN by lane w967, 2026-12-27, not run: `Pkg.test` runs `stub_forms.jl` and `stub_forms_typed.jl` when the library it loads
  is the stand-in; `light-checks.yml` job `julia` runs that on every push that changes the package, on Julia 1.10 and the
  newest, with coverage; `julia-package.yml` starts by hand only (light-checks refuses a second workflow that starts by
  itself); the package's own tag after registration and the TagBot workflow to add with the first merged version are in
  docs/release/JULIA.md. LEFT: the runs (`~/mojolearn-evidence/w967/needs.txt` part D), and what is Andrew's (H).
- CRAN waits until after the next release (Andrew).
- (AT THE MERGE TO MAIN) The Arm CPU column workflow (`cpu-column.yml`) is written and on the join; GitHub can start it only once
  main holds it.
- (AT THE RELEASE) Package size: the macOS wheel with the verify models was about 252 MB against a 250 MiB limit; measured again
  on the packed wheels: `python3 tools/ops/release_channels.py sizes --index pypi --dist <dist>`.
- At the freeze: the one cross-vendor verification (NVIDIA once, AMD once, Apple, CPU first), the verify seal, the
  sealed files, then channels.

- (2026-12-23, the orchestrator, after merging lanes w630 / w631) THE FORMATS LIBRARY GREW from 36,856 to 103,363
  compiled lines (+180%) when the SingleCellData container (a member family) and the HDF5 writer joined it: the
  member machinery a family brings is expected, but 66,000 lines is large for a container that does no arithmetic.
  READ 2026-12-27 (lane w967, over the unit's list of files in `~/mojolearn-evidence/w943/reach.tsv`; 118,333 lines now): ONE import
  brings the machinery the container does not need, `src/formats/h5ad_entry.mojo:43`
  (`core.member_state_ops.member_state_output_mint`): with it come the host door, the model archive, the host parameters, the
  ONNX import and the neighbours', kernel methods' and signal's schema hooks behind them. No other file of `formats/` and
  neither file of the unit's own (`capi/split/unit_formats.mojo`, `formats/member_route_rows_scd.mojo`) names one of those.
  OWNER: lane w968 (section F2, the line of `core/member_state_ops.mojo`: the mint in a module of its own); then the
  import above names that module, and `core_reach.py --budget write` records the smaller row. (Found by reading the import
  lines; the run in `~/mojolearn-evidence/w967/needs.txt` part D measures what is left.)

## Andrew's directions of 2026-12-31 (afternoon): what 0.9.2 still takes in, and what waits until after it

Andrew: "there are several things i want to finish up. we started adding some algos.... i'd liek to finish doing that.
they should have verify and fault injection exposed to other languages etc. we are working on composition and doing it
in an extensible way. i would like to continue that. we are doing optimization and auto differentiation and iwant to
continue with that. ... making mojolearn friendly to ai agents ... i want to continue with that. ... there are a lot of
things i want to still add to and include in 0.9.2 BEFORE renaming". Then: "ok please do everything. do what you think
is best. use up to 2 fable subagents at a time. ... I want to see if we can get the max code out of this release. so
maybe have a lane investigate that. ... if we can do things in parallel i think we should."

| Item | Lane | State |
|---|---|---|
| The regen101 list (generator problem, fault patch, merge checks, agent tool tests) | w1226 (Opus) | started 2026-12-31 |
| Optimizer: every switch judged (default on where it is obviously right: AGENTS.md part 5 "Fable judges the optimizer's switches"); `Program.fit(checkpoint_every=)` ADDED (the same word the PDE solvers and `Session.scan` use); constant fold across calls; the Sequential chain in training | w1223 (Fable) | started 2026-12-31 |
| Optimizer track E: solver gradients as nodes of the one step record (item 7 of the ten) | w1224 (Fable) | started 2026-12-31 |
| MAX in this release: what of Modular's MAX our source imports and our packages carry, what each would take to remove, and the removals that are confined | w1225 (Opus) | started 2026-12-31 |
| Parameter gradients still taken as numbers: `astro` (`mu`, `j2`, drag) | w1227 (Opus) | started 2026-12-31 |
| Parameter gradients still taken as numbers: `signal.whittaker_henderson` `lamb`, `signal.freqs` / `freqs_zpk` `worN`, `ndimage` Gaussian `sigma` | w1228 (Opus) | started 2026-12-31 |
| The new families (operators, SDE, multigrid, DAE, DDE, PDE gradients): every public name has a verify test, a fault arm, every language, the member interface and the optimizer's declared properties; method coverage 7 owed, 4 with no test | w1229 (Opus) | started 2026-12-31 |
| Template refactor ("a new language is five things") | after w1226 merges | owed |
| Finite elements | w1234 (Fable) | WRITTEN 2026-12-31, not compiled, not run: `src/fem`, unit `fem`, fourteen functions of `mojolearn.fem` (docs/families/fem.md); decided by the generators, the compile, the tests `identity.w1234.*`, `identity.w1234a.*` and `fem_check`; audited and fixed by lane w1234a (not compiled, not run) |

### More capabilities for 0.9.2 (Andrew, 2026-12-31 evening: "lets add these too ... add those with verify and fault injection and composition optimiers math and graphical etc everything we do for the others ... and lets continue with everything")

His first table (what is missing):

| Priority | Missing capability | Why it matters | Lane | State |
|---|---|---|---|---|
| Very high | Finite element methods | Engineering, structural mechanics and physical simulation | w1234 (Fable) | WRITTEN 2026-12-31 by lane w1234, not compiled, not run (`src/fem`, docs/families/fem.md; the hold of 2026-12-30 was lifted by this table) |
| High | scipy.linalg.interpolative | Low-rank approximation, matrix compression and rank estimation | w1236 | WRITTEN 2026-12-31, not compiled, not run (`src/interpolative`, unit `interpolative`): all nine functions, real, complex and of a LinearOperator |
| High | scipy.optimize.elementwise | Massively parallel independent root finding and minimization | w1235 | WRITTEN, not compiled, not run (`src/optimize/elementwise_*.mojo`, the unit `elementwise`; docs/families/optimize.md) |
| High | scipy.stats.sampling | Advanced random variate generation | w1237 | WRITTEN 2026-12-31 (not compiled, not run): `src/sampling`, its own unit; docs/families/sampling.md |
| High | Expanded native sparse matrix types | Better composition and sparse workflows | w1238 | started 2026-12-31 |
| Medium | scipy.odr | Regression with measurement errors in both variables | w1239 | WRITTEN, not compiled, not run (`src/odr`, docs/families/odr.md) |
| High | Expanded native sparse matrix types | Better composition and sparse workflows | w1238 | WRITTEN 2026-12-31, not generated, not compiled, not run (`src/sparse`, its own unit `sparsearrays`): the 14 classes and their functions; dia and bsr matrices as linear operators. Audited by w1238a (not compiled, not run): every operation reads and answers on the device in a session, comparisons, argmax, argmin, nonzero, asformat and the functions of each number are served, SciPy's return forms. Owed runs: `~/mojolearn-evidence/w1238/needs.txt` and `w1238a/needs.txt` |
| Medium | scipy.differentiate | Numerical differentiation complementary to our autodiff | w1240 | WRITTEN by lane w1240 (2026-12-31; not compiled, not run): `src/differentiate`, docs/families/differentiate.md. A program that holds a library function's node (`Session.function`) is served since lane w1256, but by `difference_vjp` |
| Medium | Remaining orthogonal polynomial constructors | Scientific approximation and numerical analysis | w1242 | written 2026-12-31, not compiled, not run (the earlier refusal "by decision" of the `orthopoly1d` objects is lifted by this table): the fifteen constructors and `poly1d` as one value (`src/orthopoly/`, its own unit), numpy's arithmetic on it with gradients, `derivative=` of four `eval_*` functions and the gradients in alpha, beta, p and q; its audit (w1242a, not compiled, not run): the weight function, p[k], ==, p(q), divisions of rows, and the gradients of the roots, of `polydiv` and of p(q) |
| Medium | scipy.stats.mstats | Statistics with masked and missing observations | w1241 | WRITTEN 2026-12-31, not compiled, not run (`src/x_prep/stats_masked*.mojo`, `src/metricsfn/rules_mstats.mojo`; docs/families/mstats.md), audited by w1241a: 74 functions, 57 with a derivative rule; the languages' own masked forms are in the generators |
| Lower | File formats, constants, datasets and plotting helpers | Compatibility and convenience | w1243 | WRITTEN 2026-12-31, not generated, not compiled, not run: `scipy.constants` whole (`src/constants`, unit `constants`), `scipy.io`'s Matrix Market, wav, arff, Harwell-Boeing, .mat level 5 and netCDF classic files (`src/formats/io_*.mojo`, unit `fileio`), the plot_2d layouts and the decision grid (`src/plots`, unit `plots`). The `make_*` generators and the displays' curves were there. Refused, each with its reason, in `docs/families/fileio.md`, `plots.md` and `~/mojolearn-evidence/w1243/names.tsv`. `tools/ops/gen_constants.py` runs before the other generators. AUDITED by w1243a (2026-12-31, not generated, not compiled, not run): the constants come from NIST's own listing, kept in `src/constants/data`, and from no SciPy; `arff.savearff`, ARFF dates and tables, `.mat` versions 4 and 7.3, complex sparse matrices; the decision grid on the device; the rules of the four plot functions. Owed runs: `~/mojolearn-evidence/w1243a/needs.txt` |

His second table (why each matters for machine learning and for composition); the first six rows are written and merged
(see "Scientific computing capabilities to implement"), the rest are the lanes above:

| Capability | ML applications | Composition value |
|---|---|---|
| Linear operators | Gaussian processes, large-scale ML, kernel methods | Very high |
| Algebraic multigrid | Graph neural networks, physics-informed ML, large systems | Very high |
| Stochastic differential equations | Diffusion models, financial ML, generative AI | Very high |
| Differential-algebraic equations | Robotics, industrial systems, digital twins | High |
| Delay differential equations | Time series, biological systems, forecasting | High |
| PDE gradients | Physics-informed neural networks, inverse problems | Very high |
| Finite elements | Engineering AI, simulation-based learning | Very high |
| Elementwise optimization | Batched calibration, independent optimization problems | Very high |
| Interpolative linear algebra | Model compression, dimensionality reduction, low-rank approximation | Very high |
| Advanced sampling | Bayesian ML, probabilistic models, Monte Carlo | High |
| Sparse matrix types | Graph ML, recommender systems, text processing | Very high |
| Orthogonal distance regression | Scientific ML with measurement uncertainty | Medium |
| Numerical differentiation | Gradient validation and functions without autodiff | Medium |
| Masked statistics | Missing data and preprocessing | High |

Each carries what "What every one of them carries" lists: verify tests and fault arms for every public name, composable
(functions as saved programs; the operation a Session can record; on the device), automatic differentiation where the
mathematics gives a rule, usable by the mathematical optimizers (as an objective, a constraint or a solve inside one),
the graph optimizer's declared properties, every language through the schema, names that follow the reference,
deterministic defaults, its own directory and unit, and an audit-and-fix lane after it.

### The four capabilities across EVERY algorithm, measured (Andrew, 2026-12-31: "we should support as broad a set as we can for composition autodiff and math and graph optimization ... be thorough ... maybe we should even have test scripts to see what algos we may be missing")

Measured 2026-12-31 from the catalog generated for the first time (`~/mojolearn-evidence/catalog-count-1231/`; 601
estimators, 4,348 functions): composable 98% of estimators and 96% of functions; differentiable 39% (237) and 15% (686);
a test that counts no host copy 28% and 4%. Lowest gradient coverage: `stats` 149 of 2,721, `special` 16 of 323,
`metrics` 13 of 100, `optimize` 13 of 71, `spatial` 7 of 45, `signal` 71 of 201, `sparse` 30 of 87; `nn` reads 14 of 121,
which is either a misreading by the count or missing registrations: the tooling lane finds out which.

THE ANSWER (lane w1244, by reading; the first report decides the numbers): a misreading, of `nn` and of the whole table. (1) One
family's refusal text asks its own `find` (`src/resample/rules_drawn.mojo`), which the reader could not run, and the reader joins every
family's text: so the arguments that the rules of 4,324 functions serve were lost, and only what a verify test reads was counted. By their
registrations 3,374 of the 4,348 functions have a rule (`stats` lacks 268, `special` 69, `metrics` 47, `optimize` 18, `spatial` 20,
`signal` 126, `sparse` 26). (2) Of a class only an input named X was read: a layer's x, a copula's points and a rule through the fit
were not. (3) A layer or a loss that is declared alone (`nn.Linear`, `nn.MSELoss`) has the rule of the Sequential that holds it. No
registration of `nn` is missing: 105 of its 121 have a gradient; the others initialize a tensor, take token ids, or hold settings.
(4) Every public function is one operation code to the graph optimizer; `op_declared.mojo` declares a function's call by its own words
(`op_function_lifetime`), and a method's call, which takes its object's state, not.

THE AUDIT (w1244a): 174 operations that the table of reasons excused have a derivative and are owed now, each with what it is
(`src/core/schema/gradient_reasons.tsv`: the trees' and the nearest rows' answers in y and in distances, the scores in `sample_weight`,
the optimizers' steps); a function that is itself a derivative (`_vjp`, `_backward`) is counted apart, `second`, in every family alike.

| Step | What | Lane | State |
|---|---|---|---|
| 1 | Catalog facets `optimizer_declared`, `program_capturable` (can be the objective, constraint or right-hand side of a mathematical optimizer or solver, and a node of a training step) and `gradient_reason` (why there is no gradient; `tools/ops/capability_facts.py`, `src/core/schema/gradient_reasons.tsv`) | w1244 | WRITTEN; not run |
| 2 | The coverage report from the catalog, per domain, written into the repo and overwritten each run (`tools/ops/capability_coverage.py`) | w1244 | WRITTEN; not run |
| 3 | A merge check: an operation with no gradient and no reason from the fixed list fails (`capability`; so do a rule that names no argument, a rule's number held by two families and a family whose words can not be read) | w1244, w1244a | RUN once (regen102); the audit's changes not run |
| 4 | The missing-gradient list sorted: no derivative exists (its reason) / the rule is not written (the work list) | Opus lanes by domain | after w1244 |
| 5 | The rules, widest first where one rule serves many names (the distributions' pdf / cdf / logpdf / sf / ppf in the value and the shape parameters; then special, metrics, signal, spatial, sparse) | Opus lanes by domain | after 4 |
| 6 | The optimizer's declared properties for every operation that has a gradient | Fable | after 5 |
| 7 | GPU residency, every operation in one of four classes (`resident`, `host_stated`, `inapplicable`, `missing`), each from a verify test, the schema row or the doc; a new operation that is `missing` fails the check (`tools/ops/residency_baseline.tsv`, which only shrinks). `twice_differentiable` beside `differentiable`: whether the rule itself has a rule | w1274 | WRITTEN; not run |
| 8 | The residency tests, generated from the default-settings cases (`tools/ops/gen_residency_tests.py`: the call, the call again, the call between two device operations, the backward), a file a domain, one fault patch with a row a domain; six composed workflows by hand (`residency_w1274_workflows.json`) | w1274 | WRITTEN; `image` by hand, the other domains by the generator's first run |
| 9 | What the schema already says comes home (`~/mojolearn-evidence/w1274/crossing_suspects.tsv`; exact after the first run: `gen_residency_tests.py --why`): `fem.dirichlet_bc`'s matrix first, then the tests and fits of `stats`, `least_squares` and `curve_fit`'s starts, a root's learned `args` | fix lanes by family | after 8 |

### The wave of 2026-01-01: finish SciPy, and twelve capabilities beyond it (Andrew: "lets implement all of these now too ... do it now have everything in there now ... do all of this eeverything in 0.9.2 ... use more lanes as warranted")

The reviewer's list he approved. SciPy (94.1% of the reference inventory's names matched; 94 unmatched, 35 of them legacy FFTPACK):

| Remaining SciPy functionality | Decision | Lane |
|---|---|---|
| Sparse matrix utilities and type detection | Finish | w1287 (WRITTEN; not compiled, not run) |
| Statistical resampling interfaces | Finish | w1287 (WRITTEN; not compiled, not run) |
| Missing numerical methods with genuine utility | Finish | w1288 |
| Remaining useful scientific file formats | Finish | w1288 |
| Missing parameters and limitations of existing algorithms | High priority | w1289: LogisticRegression and LogisticRegressionCV (newton-cg, newton-cholesky, liblinear's dual) written, not compiled; Ridge's two rows and the trees, clustering, neighbors, UMAP, preprocessing, forecasting and CSP rows are OPEN for a continuation lane (the list: `~/mojolearn-evidence/w1289/refused.tsv`, the order: `resume.txt` beside it) |
| Legacy FFTPACK compatibility | Low priority | w1288 (last) |
| Missing numerical methods with genuine utility | None is left by name in `integrate`, `interpolate`, `linalg`, `optimize`, `signal`, `special`, `spatial`, `ndimage`, `fft` (two readings, w1286 and w1288); their open words and parameters are w1289's | w1288 |
| Remaining useful scientific file formats | Written, not compiled, not run: `readsav`, `FortranFile`, `fortran_write`, `matfile_version`, `varmats_from_mat`, MATLAB's older objects, `maskandscale`, four of SciPy's error classes. What is refused and why: `docs/families/fileio.md` | w1288 |
| Missing parameters and limitations of existing algorithms | High priority | w1289 |
| Legacy FFTPACK compatibility | Written, not compiled, not run: 33 of 35 names (`fftpack`, `fftpack.convolve`; rules 22520 to 22523). Not served: `init_convolution_kernel` calls a function of the caller's, `destroy_convolve_cache` frees SciPy's own tables | w1288 |
| BLAS / LAPACK backend selection; backend configuration and worker controls; deprecated interfaces and demonstration datasets | Skip | the inventory says why (w1286) |
| SciPy's exception and warning classes | Written, not compiled, not run: each class that a served function raises, under SciPy's name in its module. `linalg.LinAlgWarning` (solve and inv, for every assume_a by the factor's estimate) and `cluster.hierarchy.ClusterWarning` are given since w1332. `constants.ConstantWarning` is recorded as not raised (w1479): a name the 2022 CODATA set lacks is refused, and no older value is answered | w1305 |
| Resampling on the device | The named statistics of `stats.bootstrap` and `stats.permutation_test` read lent samples where they lie (w1280b), a saved program's too (w1324); BCa's gradient with a program, and of a program captured over other lengths, WRITTEN (w1332), not compiled, not run | w1332 |
| A permanent inventory accounting for every missing function and the reason we do not support it | Do: `tools/ops/reference_inventory.py` over `docs/reference/scipy_names.tsv` and `scipy_reasons.tsv`, merge check `refinv`; WRITTEN, not run | w1286 |

Beyond SciPy:

| Priority | Capability | Reference | Lane |
|---|---|---|---|
| Very high | Automatic vectorization (vmap) | JAX | w1301 (Fable): WRITTEN, not compiled, not run: `Program.vmap`, `vmap_report`, `grad`, `jacrev`, `jacfwd`, `hessian`, `jvp`, `vjp` (src/autograd/program_vmap.mojo, program_derive.mojo, program_transforms.mojo); w1301b: a mapped solve_ivp / minimize / root is one call (the schema fact `batched`), the derivative programs serve linear, softmax, the activations and the losses (per-example gradients), `argnums` lists; w1301c: a convolution, a pool and the class loss are folded into their own batch axis, a backward through a mapped root / minimize / solve_ivp (continuous adjoint) is served (optimize/rules_solvers.mojo `solver_problems`), the replay of a program over many units (usermodel/replay.mojo `over_units`; vi's density and prior at the particles); what remains and the runs owed: ~/mojolearn-evidence/w1301/resume.txt and needs.txt |
| Very high | Bayesian optimization | BoTorch | w1290 (written on lane/w1290: `bayesopt`, unit bayesopt; not compiled, not run) |
| Very high | Optimal transport and Sinkhorn algorithms | POT | w1291: WRITTEN 2026-12-31 (`src/ot`, unit `ot`, docs/families/ot.md), audited and extended by w1317 the same day, not generated, not compiled, not run. Refused in words: an exact plan's gradient in its cost (it has none between two jumps), the gradient of an iteration that did not end, `dense=False`, `isLazy`, a Python function as a metric, loss or regularizer, `method='sinkhorn_reg_scaling'` of the unbalanced functions |
| Very high | Sparse identification of nonlinear dynamics (SINDy) | PySINDy | w1292: WRITTEN 2026-12-31, not generated, not compiled, not run (`src/sindy`, unit `sindy`, docs/families/sindy.md). Not offered: `WeakPDELibrary`, `MIOSR` (needs a mixed-integer quadratic solve), inequality constraints |
| Very high | Optimal transport and Sinkhorn algorithms | POT | w1291: WRITTEN 2026-12-31 (`src/ot`, unit `ot`, docs/families/ot.md), not generated, not compiled, not run; its audit-and-fix lane next. Refused in words: an exact plan's gradient in its cost (it has none between two jumps), `dense=False`, `armijo`, `isLazy`, a Python function as a metric, loss or regularizer, `method='sinkhorn_reg_scaling'` and `'sinkhorn_translation_invariant'` of the unbalanced functions, `'sinkhorn_stabilized'` of the barycenter |
| Very high | Sparse identification of nonlinear dynamics (SINDy) | PySINDy | w1292: WRITTEN 2026-12-31, not generated, not compiled, not run (`src/sindy`, unit `sindy`, docs/families/sindy.md). Audited and fixed by w1315 (gradients of every optimizer and of controls, `SINDyDerivative`'s spline; not compiled, not run); `MIOSR`, `SINDyDerivative(kind='trend_filtered')` and `WeakPDELibrary` by w1332 (not compiled, not run). Not offered, with the reasons in docs/families/sindy.md: inequality constraints, `TrappingSR3` |
| Very high | Dynamic mode decomposition (DMD) | PyDMD | w1293 |
| High | Global sensitivity analysis | SALib | w1294, audit w1307 (written, not compiled) |
| Extremely high | Optimal experimental design: D-, A- and E-optimal choice of times and sensors with exchanges, the next measurement after others, the expected information gain, gradients in observation times (the agenda of 2027-01-01, section 3E) | Fedorov 1972; Foster and others 2020 | S4, audited by S4a (written, not compiled, not run: `sensitivity.design`, src/sensitivity/design.mojo) |
| Extremely high | Practical identifiability: profile likelihood, Fisher information, rank, correlations, confidence regions, a report (the agenda of 2027-01-01, section 3A) | Raue and others 2009 | S1, audit S1a (written, not compiled); structural identifiability: its design is S1's tasks.txt |
| High | Differentiable convex optimization layers | CVXPYlayers | w1295 |
| High | Model predictive control and differentiable control | control libraries | w1296 WRITTEN, audited and completed by w1314 (margin, minreal, gradients in bounds and of the cost), not compiled, not run (`src/control`, docs/families/control.md) |
| High | Polynomial chaos expansion | Chaospy | w1297 |
| High | Model predictive control and differentiable control | control libraries | w1296 |
| High | Polynomial chaos expansion | Chaospy | w1297 (written on lane/w1297: `pce`, unit pce; audit w1316: Leja's rule, an order a variable and the gradients in the distributions' parameters written; w1332: the gradients in the expansion and the joint law; not compiled, not run) |
| High | Variational inference | NumPyro, Pyro | w1298 |
| High | Neural controlled differential equations | torchcde | w1299: WRITTEN 2026-12-31, not compiled, not run (`src/cde`, unit `cde`, docs/families/cde.md); audited w1311 (continuous adjoint, the gradient of a fit, `cdeint(X, ..)` on a path object), written, not compiled, not run; decided by the generators, the compile, the tests `identity.w1299.*` and `identity.w1311.*`, `cde_check` and the recipe `classify_spirals` |
| High | Variational inference | NumPyro, Pyro | w1298: WRITTEN, not compiled, not run (`src/vi`, `mojolearn.infer`, docs/families/vi.md); the derivative of the steps themselves (svi_run, svi_update) is written too (audit w1313: infer.svi_run_vjp) |
| High | Advanced manifold optimization | Pymanopt | w1300: WRITTEN (`mojolearn.manifoldopt`, docs/families/manifoldopt.md), not compiled, not run; its audit-and-fix lane next |
| - | Higher-order automatic differentiation, wider | - | with vmap (Fable): w1301, w1301b, w1301c WRITTEN, not compiled, not run: the recorded backward of the import family (every elementwise kind, pow of two tensors, minimum, maximum, prelu, expand, pad, cumsum), of lgamma and digamma, and of the rank-N family (`src/autograd/higher_import.mojo`, `higher_rankn.mojo`: permute, the rank-N pairs, sums and max, the batched product, concat, narrow, flip, embedding, conv2d, the pools); left, refused in words: a convolution or a pool over a volume, batch norm, the layers above code 130 that have no recorded form, a third derivative through digamma (`~/mojolearn-evidence/w1301/second_order.tsv`); decided by the compile and the tests `identity.w1301.second-order-*` |

"Every addition should follow our existing requirements for composition, autodiff where mathematically defined, graph
optimization, GPU residency, multilanguage support, verification and fault injection." Each lane is followed by its
audit-and-fix lane.

### Low-precision formats: INT4 and MXFP8 / MXFP4 computation (Andrew, 2026-01-01 evening: "lets also do this ... lets do easy, medium and medium hard things when subagents free up")

Starts only when the lanes in flight have finished down to under ten ("i want only 10 subagents at a time but don't interrupt anything").
"make sure we reuse existing archietrcute abstraction etc. and don't reduplicate things"; every lane, in flight and new, gets an audit-and-fix lane.

| Addition | Difficulty | Decision |
|---|---|---|
| INT4 packing and unpacking | Low | Do it |
| INT4 matrix multiplication | Low to medium | Do it |
| INT4 MLP training | Medium | Do it |
| MXFP8 matrix multiplication | Medium | Do it |
| MXFP4 matrix multiplication | Medium | Do it |
| MXFP8 MLP training | Medium | Do it |
| MXFP4 MLP training | Medium to high | Do it |

The reviewer's direction he passed on: complete the portable `identical` numerical formats independently of native hardware support
(FP64, FP32, BF16, FP16, FP8 E4M3 / E5M2, FP4 E2M1, MXFP8, MXFP4, INT15, INT8, INT4); hardware-native acceleration separately, in
`fast`, where supported and measured. Record the numerical accuracy, the model quality and the memory consumption of every format:
"Bitwise identity demonstrates reproducibility. Users will also want to know how much accuracy they're sacrificing and what they're
gaining in return."

Lanes (briefs written when slots free; the first reads what exists and the others build on its record):
1. the inventory of the formats we have (where each format's pack / unpack, matmul and training step live, the shared abstraction they
   use) + INT4 packing and unpacking + INT4 matmul, in that abstraction;
2. MXFP8 and MXFP4 block-scaled pack / unpack and matmul;
3. INT4 MLP training; 4. MXFP8 and MXFP4 MLP training;
5. the per-format record: accuracy, model quality, memory, as a generated report;
then an audit-and-fix lane for each.

### The directions of 2026-01-02 night (Andrew: "lets keep going on improving things and imporoving things ... work thru the night")

His words: "after we do things we should launch audit and fix subagents as follow up for things we missed. when we do things we should
exercise CARE per agents.md eg make sure we don't have uncessary calls inside of loops. maybe we should have a global or maybe split
across different areas global CARE lanes to find uncessary calls inside of loops that we remove without degrading quality. also we
should make sure we support all the approrpiate paraemters for supported named operations. we should continue to abstract things as
warranted." And, earlier the same night: "we will do all the verificatio nstuff later... just go go go implement everythign we have in
flight" (no GPU rentals now; AMD still not authorized).

The reviewer's lists he passed on with "we should do these things":

What to invest in next ("Several of these mechanisms already exist. I'd investigate their remaining gaps before introducing another
implementation."):
- Extremely high: verification dependency isolation (cheaper future releases); shared-fit reuse across verification tests (avoid
  repeated training); fixture cost estimator corrections (identify genuine expenses); further compilation dependency isolation (faster
  development cycles); automatic gradient derivation (less handwritten mathematics and testing); composition and graph optimization
  (benefits thousands of existing operations).
- High: AI-agent discoverability and diagnostics; GPU memory planning and buffer reuse; higher-order differentiation.
- Selective: additional algorithm families.

Mathematical capabilities to look for gaps in ("You've already started or implemented portions of most of these. Completing their
integration is particularly valuable."): differentiable optimization layers; implicit differentiation; Hessian-vector products; sparse
Jacobians and coloring; matrix-free linear operators; differentiable ODEs and sensitivities; uncertainty propagation; automatic
mixed-precision planning; robust optimization; differentiable simulation.

For AI agents, before the release wherever missing: machine-readable operation discovery; machine-readable parameter constraints and
accepted shapes; a composition validator that identifies incompatible operations before execution; a graph explanation showing
computation, memory, transfers and precision; structured errors that suggest valid alternatives; automatic differentiation capability
discovery by argument; an optimizer selection assistant based on the mathematical properties of a problem; executable examples
connecting multiple algorithm families.

Lanes (each followed by its audit-and-fix lane; at most ten subagents, two Fable, Fable only for the hard ones):
- CARE lanes, split by area: unnecessary calls, lookups, copies, allocations, waits and launches inside loops, removed with no change
  of quality (the same answers; bits may change only across every column together).
- The verification and compilation cost gaps (isolation, shared-fit reuse, the fixture cost estimator).
- The AI-agent surface.
- The mathematical capabilities' gaps; automatic gradient derivation and graph optimization's gaps; GPU memory planning.
- Parameter coverage (running: four lanes) is "all the appropriate parameters for supported named operations".


### More algorithm families (Andrew, 2026-01-02 night: "please add these algos ... add them verify fault injection optimizer grahpical and mathematical eg do what we do for everything else should be extensible should leverage infra we already have. use care per agents.md")

The reviewer's table ("estimated opportunities, subject to a detailed duplication audit"), in the reviewer's order of preference:
1. Multi-objective optimization (NSGA-II, NSGA-III, MOEA/D, hypervolume, EHVI): "optimize accuracy, latency, memory, cost and competing physical objectives together". Lane w1360 (written on lane/w1360: `moo`, unit moo, and four hypervolume acquisitions in `bayesopt`; not compiled, not run), audited by lane w1394 (lane/w1394, which holds lane/w1360: MOEA/D one direction after another as published, SPEA2 and R-NSGA-II, pending points and sequential searches of qEHVI, a mapped replay; not compiled, not run).
2. Time-series machine learning (DTW, Soft-DTW, ROCKET, MiniROCKET, shapelets, matrix profiles): "complements your existing forecasting, signal processing and state-space models". Lane w1361 (written, not compiled, not run: `mojolearn.tsml`, docs/families/tsml.md), audited by lane w1393 (the seven owed rules, the barycenter in its weights, normalize=False, chains, snippets, the six estimators as members: written, not compiled, not run). Open there: the estimators read X and keep their fit in host memory (no slot of the device hand-off, no fitted copy on the device); recorded gradients of the estimators' methods beside TimeSeriesKMeans.transform (the functions have them); a box timing of the tile sizes (tsml/words.mojo TILE, MP_ROWS).
3. Tensor decomposition (CP, Tucker, tensor trains, HOSVD, nonnegative tensor factorization). Lane w1362: `mojolearn.tensor` written (src/tensordec, unit tensordec), not compiled, not run. Audited by lane w1391 (`parafac2`, the line search, the gradients of `non_negative_tucker`, `tensor_ring` and `symmetric_parafac_power_iteration` added). The gradient of `parafac2` is written (lane w1419, rules_tensordec.mojo `_slices`; not compiled, not run). Open: the linalg kit's axis order waits once a call (src/x_decomp/resident_lent.mojo `dev_permute_run`), N - 1 times an MTTKRP.
4. Advanced causal inference (causal forests, synthetic controls, instrumental variables, difference-in-differences): "extends your existing causal estimators into decision-making". Lane w1363: written in `mojolearn.causal` (src/causalx, unit causalx; docs/families/causal.md); audited and completed by lane w1397 (every fold's linear model from one factorization, the forest's trees in the forest builder's one fit, several treatments, every gradient, the search for V, the placebo in time, covariates in `att_gt`). Not generated, not compiled, not run. Open: `effect_interval` as a method of the object `SparseLinearDML`, whose own `alpha` is the lasso's (the schema's objects cannot rename a method's argument; the function takes the fit's params and cov).
2. Time-series machine learning (DTW, Soft-DTW, ROCKET, MiniROCKET, shapelets, matrix profiles): "complements your existing forecasting, signal processing and state-space models". Lane w1361 (written, not compiled, not run: `mojolearn.tsml`, docs/families/tsml.md), audited by lane w1393 (the seven owed rules, the barycenter in its weights, normalize=False, chains, snippets, the six estimators as members: written, not compiled, not run). Lane w1403 (written, not compiled, not run): the six estimators read X and y where they lie, keep their fit in slots on the device and leave their answers there; their methods carry their functions' gradients, through the fit too. A/B OWED on NVIDIA, both by changing the one number in tsml/words.mojo: TILE 16 against 8 and 32 (cdist_dtw, cdist_soft_dtw and cdist_gak of 256 series of 24, 100 and 700 times, and their gradients); MP_ROWS 64 against 32 and 256 (stump of 20,000 and 100,000 numbers, windows of 16, 100 and 1000).
3. Tensor decomposition (CP, Tucker, tensor trains, HOSVD, nonnegative tensor factorization). Lane w1362: `mojolearn.tensor` written (src/tensordec, unit tensordec), not compiled, not run. Audited by lane w1391 (`parafac2`, the line search, the gradients of `non_negative_tucker`, `tensor_ring` and `symmetric_parafac_power_iteration` added). The gradient of `parafac2` is written (lane w1419, rules_tensordec.mojo `_slices`; not compiled, not run). Open: the linalg kit's axis order waits once a call (src/x_decomp/resident_lent.mojo `dev_permute_run`), N - 1 times an MTTKRP.
4. Advanced causal inference (causal forests, synthetic controls, instrumental variables, difference-in-differences): "extends your existing causal estimators into decision-making". Lane w1363.
5. Contextual bandits (Thompson sampling, LinUCB, EXP3, UCB1): "particularly useful for AI agents making repeated decisions". Lane w1364 and its audit w1392: written (`mojolearn.bandits`, docs/families/bandits.md), not generated, not compiled, not run.
6. Reinforcement learning (Q-learning, PPO, SAC, TD3, DQN, policy iteration): "combines your control, simulation, neural network and autodiff capabilities". Lane w1365.
7. Recommendation systems (ALS, BPR, factorization machines, implicit feedback). Lanes w1366 and w1405: `mojolearn.recsys` written (src/recsys, unit recsys: 45 functions, 10 classes, the gradient rules 23240 to 23251), not compiled, not run. One alternating least squares (lane w1413, written, not compiled, not run): `mojolearn.AlternatingLeastSquares` and `recsys.als_fit` solve their rows by the estimator's body (x_decomp/als_cells.mojo), the weights of a stored number a parameter of it. Lane w1422 (2027-01-01): the estimator fits sparse matrices and feedback='explicit', written, not compiled, not run. Lane w1436 added its `similar_users`, `recalculate_user`, `recalculate_item` and `explain`, written, not compiled, not run.
6. Reinforcement learning (Q-learning, PPO, SAC, TD3, DQN, policy iteration): "combines your control, simulation, neural network and autodiff capabilities". Lane w1365: written (`mojolearn.rl`, docs/families/rl.md), not generated, not compiled, not run. Lane w1407 (its audit, 2027-01-01): environments whose programs call functions of the library, n-step targets, Dyna-Q, a prioritized replay, REINFORCE, schedules and five of the eight owed gradients written, not compiled, not run. Lane w1422 (2027-01-01): DQN's `n_steps`, PPO's `clip_range_vf` and `target_kl`, SAC's `action_noise`, and the gradient of `observe` for A2C and PPO through their updates (rl/update_back.mojo), written, not compiled, not run. Open: with the draws held, the gradient of `learn`, `train` and `learn_table` is defined through every optimizer step; they are refused in words.
7. Recommendation systems (ALS, BPR, factorization machines, implicit feedback). Lane w1366.
8. Advanced Bayesian inference (slice sampling, elliptical slice sampling, MALA, SGLD). Lane w1367: written as kernels of the one
   `MCMC` driver, with Gibbs, SGHMC, parallel tempering and a tuned random walk; not compiled, not run.
9. Streaming machine learning (adaptive forests, drift detection, online estimators). Lane w1368: `mojolearn.streaming` written (src/streaming, unit streaming, docs/families/streaming.md), not generated, not compiled, not run. Its audit, lane w1406, added the regressors of the adaptive tree and the adaptive forest, CluStream and DenStream (their micro-clusters; `KMeans` and `DBSCAN` group them), and the gradients of `quantile_update` and `test_then_learn_values`. Lane w1422 (2027-01-01): `macro_clusters`, `time_gap`, `n_samples_init`, and the gradient of `test_then_learn_values` for the adaptive tree and the adaptive forest, written, not compiled, not run. Open: the gradient of `learn_many` in the record it answers (src/core/schema/gradient_reasons.tsv says what it is). That of `micro_clusters`' weights and radii in a model made with `time_gap` or `n_samples_init` is `streaming.micro_clusters_vjp` (lane w1436, written, not compiled, not run), which the rule in rules_streaming.mojo calls once lane w1432 has made that change.
   Options left by lane w1422 in the nine families, written by lane w1436 (not generated, not compiled, not run): `tensor.parafac(sparsity=)`, `non_negative_parafac_hals`' `nn_modes`, `sparsity_coefficients` and `exact`, `parafac2(nn_modes=)`, the words of `svd` everywhere, `bandits.arm_probabilities` of a LinTS with arm features and the gradient of the other Thompson samplers' probabilities. Open: the gradient of a LinTS' probabilities with arm features (`arm_probabilities_vjp` refuses it in words), and the gradients of `parafac(sparsity=)` and of `nn_modes` as a list, whose rules are lane w1432's.
The reviewer's note: the library ALREADY has Hamiltonian Monte Carlo and NUTS, Bayesian optimization, optimal transport, neural controlled differential equations, differentiable convex optimization, polynomial chaos, SINDy and DMD, manifold optimization, model predictive control, wavelets and change-point detection, variational inference, sensitivity analysis: so every lane STARTS with a duplication audit and builds on what exists.
Each lane is followed by its audit-and-fix lane. At most ten subagents at a time.

### Automatic gradient derivation and the optimizer's gaps (lane w1376, 2026-12-31; written, not compiled, not run)

What was found (the whole reading: `~/mojolearn-evidence/w1376/exists.md`): the derived route is the ordinary one already
(a rule states its function's own formula and `rule_pull` writes the backward: 407 statements in 230 modules); no public
function's body is a recorded composition (every forward is a kernel); no operation is owed a rule; the hand forms that
remain are reasoned (the tables of partial derivatives in the forms that keep their digits, adjoints that are one call of
a library kernel, implicit solves). What was written: the generated gradient checks (`tools/ops/gen_gradient_checks.py`:
`identity.gradient.<path>`, one check a function with a rule, by `differentiate.check_gradient`); the count of the forms
(`rule_derived`, `rule_table`, `rule_written` of the capability report, read from the families' own `stated`); constant
folding across a function node (`fold_nodes_stamped`, under the merge's word); `sparse.linalg.expm_multiply` declared
repeatable. What waits, each a task:

| item | what it takes |
| --- | --- |
| The generated gradient checks, first run | `~/mojolearn-evidence/w1376/needs.txt` steps 2 and 4: a check that decides nothing at its case's numbers is a row of `tools/ops/gradient_checks_listed.tsv`; one that disagrees is a wrong rule and a task |
| The generated gradient checks, second order: WHAT THE READING FOUND (lane w1376, third pass) | NOT WRITTEN, and neither way of the row below exists as it was thought. (a) The replay door REFUSES a pull or a product of a derived form (`src/usermodel/replay.mojo`, THE DERIVED FORMS: "REFUSED in words: a pull or a product of 'dot' or of the adjoint forms"), and 'dot' answers one word, not the gradient: a UserObjective of a gradient form cannot be handed to `check_gradient`. (b) NOTHING IN THE ENGINE DIFFERENTIATES A LIBRARY FUNCTION'S GRADIENT IN THE FUNCTION'S INPUTS: the one place a rule is recorded (`src/autograd/program_slots_push.mojo` `_rule_recorded`) runs its backward program "over the saved tensors (constants)", so what is served is J v, the pull differentiated in its SEED (that is all `twice_differentiable` says); a Hessian through a call is two gradient asks apart (`src/optimize/difference_body.mojo`). So a pull node in `Program.grad`'s answer would have no rule of its own, and a check of "the gradient's gradient" would have nothing exact to set beside the difference. THE TWO TASKS, each with its files: (1) THE CHECK THAT IS WITHIN REACH, J v by the double pull beside the numerical J v, for the 125 functions `rule_readers.twice_arguments` names: the asking protocol gains a push (an EV kind in `src/optimize/points_asked_cells.mojo`, served in `src/optimize/asked_run.mojo` by `ProgramReplay.push_slots`, which exists), `src/differentiate/exact_body.mojo` a `dq_column_ask` / `dq_column_take` beside `dq_row_ask` / `dq_row_take`, `check_gradient` a `mode` ('reverse', 'forward') in `src/core/schema/functions/differentiate.json` and `src/differentiate/admit.mojo`; then `tools/ops/gen_gradient_checks.py` writes `identity.gradient.second.<path>` with mode 'forward' (its `checked_value` takes the mode; the tool test a case). A call that asks no gradient pays nothing: the push is asked by the check alone. (2) A TRUE SECOND DERIVATIVE THROUGH A CALL: `_rule_recorded` binds a saved tensor that IS the node's input or its answer to that tensor of the graph, not to a constant copy (`src/autograd/nn_cbw.mojo`'s record says which saved value is which), so the recorded backward moves with the inputs; then `Session.hvp` and `create_graph` admit a custom node whose rule is recorded so, and `src/autograd/program_derive.mojo` can write a call's pull as a node bound at run time. Its check is then `check_gradient` of a gradient's program |
| Second order, lane w1401 (2026-12-31; WRITTEN, not compiled, not run: `~/mojolearn-evidence/w1401/`) | BOTH TASKS OF THE ROW ABOVE, AND WHAT IS LEFT OF THEM. (1) `differentiate.check_gradient(mode='forward')`: the Jacobian by columns, a forward sweep a variable for a program the point evaluator runs (`src/differentiate/exact_body.mojo` `dq_column`) and the replay's products J e_j for one that calls the library (`src/optimize/points_asked_run.mojo` `_pushed`; the asking pass is `dq_row_ask`, no new EV kind was needed); `tools/ops/gen_gradient_checks.py` writes `identity.gradient.second.<path>` for the functions `twice_arguments` names. (2) A TRUE SECOND DERIVATIVE: `src/autograd/pull_recorded.mojo` (the recorded pull, moved out of `program_slots_push.mojo`, with a compile-time word BOUND: a rule's saved tensors are the node's own answer or its inputs, `_saved_of_graph`); `src/autograd/program_slots_second.mojo` and `ProgramReplay.second_slots` (H v on lent slots); `src/autograd/session_second.mojo` (Session.hvp through a function node); the asking protocol's ASK_SECOND (`src/usermodel/asked_vector.mojo`, the tape's word AT_SECOND) and DIFF_ASKED (`src/optimize/difference_body.mojo`), by which dogleg, trust-exact, trust-ncg, trust-krylov and trust-constr take the exact Hessian's products of an objective that calls the library, with a fall back on two gradients where the replay refuses one. REFUSED BY NAME: a rule that reads a further output of its call; a function inside a rule without a rule in an argument that moves (`ot.plan_vjp`, so the entropic Gromov-Wasserstein rules, the one user of `implicit_fixed_point`). Tests: `src/core/schema/verify_lanes.d/second_w1401.json` (six, by hand, each second derivative beside a difference of gradients). LEFT, each a task of `~/mojolearn-evidence/w1401/tasks.txt`: `Program.grad` of a library call (a pull node in the language of derived programs: its save words, its replay, its own adjoint); `backward(create_graph=True)` and `vjp(create_graph=True)` through a function node (the publication of the leaves' recorded gradients of `src/autograd/higher.mojo` shared with the recorded pull). AUDIT w1408 (2026-01-01; written, not compiled, not run: `~/mojolearn-evidence/w1408/`): a fall back follows the one refusal that says a rule has no second derivative, by its word (`src/autograd/no_second.mojo`), in the trust-region rounds, least squares by columns and Krylov's products; `hessp` beside an objective that calls the library is answered by its own program in the row of the ask; hand values of the mixed partial, of a rule that solves the implicit function theorem's system, and the refusal of one that reads what a fit holds (`second_w1408.json`). STILL REFUSED BY NAME, each a rule to state: the fits whose rule reads fitted attributes (`KernelRidge.predict` and its like), until the attribute's own rule is given to the recorded pull |
| Second order, lane w1418 (2027-01-01, Andrew's agenda slot 5; WRITTEN, not compiled, not run: `~/mojolearn-evidence/w1418/`) | `Program.grad` OF A LIBRARY CALL AND `create_graph` THROUGH A FUNCTION NODE ARE WRITTEN. (1) A derived program of a program that calls the library holds ONE new operation, the pull of a program taken when it runs (`src/autograd/program_pull.mojo`, code 127; `src/autograd/program_derive.mojo` `_grad_by_pull` and its three siblings; `src/autograd/ops_api.mojo` `_pull_node`): closed under grad, jvp, the second-order form and vmap. (2) `Session.backward(create_graph=True)` / `vjp(create_graph=True)` through a custom node: `ops_api.mojo` `backward_recorded_rules` over the shared tail of `src/autograd/higher.mojo`. (3) A rule's kept value that its forward program computed (another output, a fitted attribute) is made again as recorded nodes (`_saved_replayed`). LEFT, each in `~/mojolearn-evidence/w1418/tasks.txt`: the rules of fitted ATTRIBUTES (none is registered: a rule that reads one is refused by the attribute's name); one pull node that answers several inputs and the value (a form that asks both replays the program once more); a map of a pull over its cotangent in one replay (the Jacobians and the Hessian write it once a unit); what a run decides is in `needs.txt`. |
| (the row as first written) | `Program.grad` serves no library call because a call's rule is built when its node is bound to tensors (`src/autograd/program_derive.mojo`, WHAT BLOCKS EACH REMAINING REFUSAL: the rule's builder needs the call's named values, the shapes of its arrays and of its answer, and an extent of the call, and a captured program keeps the shapes of its outputs alone). Two ways, to be chosen by reading `src/usermodel/replay.mojo` THE DERIVED FORMS and `src/autograd/program_slots_push.mojo` WHAT IS SERVED first: (a) a UserObjective made of the GRADIENT FORM of a saved program ([form, path], which the solvers' rules already ask for) handed to `differentiate.check_gradient`: its values are the rule's pulls, its reverse sweep the double pull; nothing new in the engine if the exact rows admit a derived form; (b) a node of the gradient's program that is the call's pull at run time, bound as a recording session binds it. Then the generator writes `identity.gradient.second.<path>` from `rule_readers.twice_arguments` (125 functions) |
| The generated gradient checks, of the classes | WRITTEN (third pass; not run): a saved program holds its estimators (`src/autograd/program_save.mojo`), so a class is made and fitted inside the program; `tools/ops/gen_gradient_checks.py` `class_checks`: a check each of a class's ruled methods of METHODS (the method's X) and of its fitted attributes and rules through the fit (what it was fitted on). The first run decides which of them the replay admits. As first written: A method's rule (445 estimators) needs the fitted object as a node of the saved program: `tools/ops/gen_residency_tests.py` `fitted` gives the construction, the fit and the method at the default case. To read first: whether a UserObjective's lowering and the replay admit a node that takes a state ("@state", "@new"), which `src/optimize/points_asked_plan.mojo` decides; if it does not, the check of a method is a recording session's backward beside `differentiate.jacobian` of a program that holds the method alone on a state made outside it |
| Gradients owed in streaming and tensor decomposition (lane w1414, 2027-01-01) | NOT WRITTEN, each an `owed` row of `src/core/schema/gradient_reasons.tsv`: `tensor.parafac2` (the stationary point of the squared error over the factors, the projections held as the polar factors of the slices times them), `streaming.CluStream` and `streaming.DenStream` (centres, radii and squared distances in the rows, with the micro-cluster each row joins held). The same of the functions behind them: `streaming.learn_many`'s record in the rows, `cluster_many`'s and `micro_clusters`' centres and squared distances. Each needs a rule, a hand value and a difference check |
| A written rule made a derived one | per rule, after its generated check passes, and only where the statement launches no more than the hand rule (a statement computes the function's inner values again): the list is the report's `rule_written` |
| The implicit function theorem, one piece | WRITTEN (not compiled, not run): `src/autograd/function_rule_implicit.mojo` (the system by the deriver, its scale, the one solve, the test whether float32 can solve it, the two guards, the repetition of a fixed point's adjoint); the series kit's, the member kit's, the kernel machines', the mixed models', the linear fits' and optimal transport's copies are removed and call it. The Gaussian process' two `_solve` helpers call it too since the third pass. No caller, by its nature: the host's side (`src/optimize/implicit_rule.mojo`: Float64 on the host by a Cholesky factor of a few numbers, no program of session operations; its note says so). The atoms of a fitted dictionary have their rule (`DictionaryLearning.components_`, `identity.w1376.gradient-of-fitted-atoms`) |
| The topics of a fitted LatentDirichletAllocation | WRITTEN (third pass; not compiled, not run): `src/decomposition/rules_topics.mojo` (`LatentDirichletAllocation.components_`, learning_method='batch', at most 64 unknowns; refused in words where the passes did not settle, which a default fit of max_iter 10 mostly has not); `identity.w1376.gradient-of-fitted-topics` (one topic, by hand), arm `w1376-topics-rows-held`. Owed: a value for several topics (none by hand: the generated check of the class sets the rule beside a difference where a fit has settled; a case with max_iter in the hundreds is to be added to the default cases for it). As first written: The fixed point is joint in the topics and every row's weights: lambda_kw = eta + b_kw sum_d e_dk x_dw / (e_d . b_w), gamma_dk = alpha + e_dk sum_w x_dw b_kw / (e_d . b_w), b = exp(digamma(lambda) - digamma(its row's sum)), e the same of gamma. `src/decomposition/rules_placed.mojo` `_topics` states the rows' block (gamma in X at held topics); the topics' block and the two cross blocks are to be stated the same way (one Newton step at the answer), the system solved by `implicit_solve`, its guard that a step moves no topic by more than the fit's own tolerance. Read the fit first (which attribute holds lambda, the scaling by total_samples, the default max_iter: a fit that stops at its cap is refused, which is most default fits) |
| Facts not declared | the schema files of functions without a `declares` of their own are the laws' (their rows come from a template), files, draws, and functions that take a program or an object, which the stamp bars whatever the row says. Read and declared: `sparse.linalg.expm_multiply`. Not read: `sparse_linalg_solvers.json`, `sparse_linalg_block.json`, `optimize_scalar.json`, `optimize_root.json`, `integrate_solvers.json` |
| The fold of a call, end to end | WRITTEN: `identity.w1376.fit-with-a-call-of-a-held-weight` (the weights and the run by hand, in every build). It has no fault arm of its own: a fault in the fold moves nothing in a build without the merge's word, and the arm table names no build define; the decision's arm is the native one (`autograd/sabotage/w1376_fold_call_unproved.patch`). Owed with the merge's flip: the count of the function's calls in a build with `-D MOJOLEARN_GRAPH_FUNCTION_MERGE=1` (1 where the default build counts 2) |
| The series of `sparse.linalg.expm_multiply` | WRITTEN: nothing is read home inside the series (`src/decomposition/sparse_work_run.mojo` `expm_action`); the count of terms a step is chosen before the series from the norm already found (`_series_terms`: the old test on the terms' bounds), so the work does not grow past what the norm needs; bits change with the count. The timing owed, with its two arms and what a call pays by the code: `~/mojolearn-evidence/w1376/owed_ab.txt`. Two launches a term (the product, the sum), not one: a linear operator's product is its own launch; one cell that multiplies and adds would serve a matrix alone |

### AFTER 0.9.2, and only then: isoml.org, the rename and the repository move

Andrew, 2026-12-31: "we eventually BUT NOT IMMEDIATELY want to migrate to isoml.org and rename and move repo but i want
to do that AFTER 0.9.2 AFTER AFTER AFTER." Nothing of it is done before 0.9.2 is released: no name, domain, package,
import, repository or documentation change. The lookups another session made on 2026-12-31 (DNS, mail, site, package
names) are in `~/mojolearn-evidence/isoml-*`, `iso-first.*`, `pypi-lookup.*` and `publisher-lookup.*`; they changed
nothing in this repository.

## After 0.9.2 (Andrew, 2026-12-30: "add this to our plan and any leftovers to our plan maybe for post release")

Collected by lane w1158 from the records of lanes w1100 to w1154. None is needed for the release to be right. Where a row says an
array crosses, the call works today and the crossing is counted in the session's report, unless the row says "refused". Rows are only added.

### Arrays that still pass through host memory (`~/mojolearn-evidence/w1151/still_host.tsv`, every row of it)

| Family, method | What crosses today | What the device form needs |
|---|---|---|
| CausalML learners (propensity, meta-learners, doubly robust), fit | WRITTEN by lane w1178, not compiled, not run: X, y and the weights are read in their slots (`src/causal/fit_there.mojo`); the treatment is numbers of the call. an IPWEstimator's classifier of any class too, where it reads a slot. WRITTEN by audit w1197, not compiled, not run: a DRLearner or meta-learner given models of any class, and a DRLearner's own `model_final` or featurizer, are fitted and asked in slots and keep their rows there (`src/causal/given_models.mojo`, `final_model.mojo`), a search or a stack among them. A given model that does not read its rows, targets or weights in a slot brings them home once, counted | those models' own fits in slots |
| Copula models, fit and predict | WRITTEN by lane w1178, not compiled, not run: the points are read in their slot, `cdf`, `pdf` and `logpdf` answer in one; `rvs` answers a host array (it takes no array) | `rvs` drawn into a slot, if a later step is to read it |
| Spherical transforms, transform and inverse | WRITTEN by lane w1178, not compiled, not run: both stay on the device (`src/x_fft/device/fft_device.mojo` `sht_run_device`) | nothing |
| CSP, SPoC, Xdawn, fit and transform | WRITTEN by lane w1178, not compiled, not run: epochs, labels and features stay on the device (`src/signal/csp_member.mojo`) | nothing |
| ComBat, CoxTimeVaryingFitter, fit and transform | WRITTEN by lane w1178, not compiled, not run: the tables are read in their slots, the answers left there (`src/combat/combat_there.mojo`, `src/survival/cox_tv_there.mojo`) | nothing |
| VariogramModel, fit | WRITTEN by lane w1178, not compiled, not run: lags, values and weights are read in their slots (`src/geostat/geostat_member.mojo`) | nothing |
| Kriging classes, fit | WRITTEN by lane w1178, not compiled, not run: the state's points, values and factor are slots of its own, read by its later calls. WRITTEN by audit w1197, not compiled, not run: a masked grid's answer is laid out there | nothing |
| Pelt, WaveletPacket, fit | WRITTEN by lane w1178, not compiled, not run: the signal and the tree's levels are slots of the state's own (`src/signal/signal_member.mojo`). An int32 signal is made float64 there (audit w1197) | nothing |
| Splitter classes, split(X, y) called alone | WRITTEN by lane w1177, not compiled, not run: X is its row count, y is read in its slot; the row numbers are the answer. StratifiedShuffleSplit of several label columns brings y home once, counted: it stratifies by the text of each row | nothing |
| TreeExplainer, KernelExplainer, PermutationExplainer, shap_values and shap_interaction_values | WRITTEN by lane w1184, not compiled, not run: X and y are read in slots, the values stay there. A Kernel or Permutation explanation of a model that reads no rows from a slot, or leaves no answer in one (KNeighborsClassifier of several outputs, RadiusNeighborsRegressor), brings the rows home once a call | those models' own predictions in slots |
| Conformal wrappers, conformalize, fit_conformalize, a cross conformal fit's residuals | WRITTEN by lane w1184, not compiled, not run: X, y, the predictions, the intervals and the sets stay on the device; the scores and folds come home as the fitted state. A held model that leaves no prediction in a slot brings that answer home once | that model's own prediction in a slot |
| Bagging, fit with sample weights | WRITTEN by lane w1177, not compiled, not run: the rows are drawn on the device, on every column together (bits change) | nothing |
| AdaBoost, fit | WRITTEN by lane w1177, not compiled, not run: the rounds run in slots; over a base that leaves no prediction there, or reads its weights on the host, too (lane w1196): that one array of a round crosses, counted, by that base's own rule | nothing |
| AdaBoost, predict, predict_proba, decision_function and the staged ones (found by lane w1196; not in that file) | the answer is made in host words and goes up at the next operation that reads it: one crossing a call | the vote, median and softmax programs of `src/xtrees/ops_device*.mojo` over slot words || RFECV, SequentialFeatureSelector, fit | WRITTEN by lane w1177, not compiled, not run: folds, fits and scores read the slots. An estimator whose own admission reads y's words (a meta-estimator other than a Pipeline) brings y home once | that admission over a slot |
| ClassifierChain with chain_method predict_log_proba over a member with float64 probabilities, predict and fit with cv | WRITTEN by lane w1184, not compiled, not run: the logarithm is taken of a slot of float64 words | nothing |
| IterativeImputer over a search or another library's estimator, fit and transform | WRITTEN by lane w1184, not compiled, not run, over a search and every other meta-estimator whose fit reads slots. Another library's estimator reads host arrays, once a step | nothing planned for another library's estimator |
| cross_val_score and its family, several targets | WRITTEN by lane w1177, not compiled, not run: gathers, fits and metrics stay on the device; a halving search over several targets too (lane w1196: its first rows are counted from the classes the fit was handed) | nothing |
| cross_val_predict | WRITTEN by lane w1177, not compiled, not run: each fold's response is placed in a slot (bits change for predict_log_proba) | nothing |
| A score by D^2 or a scorer other than accuracy and R^2 | WRITTEN by lane w1177, not compiled, not run: every scorer's program reads y, the weights and the answer in slots. Below a Pipeline whose last block is a host one, and of a classifier fitted on several label columns, too (lane w1196). Home once: a scorer of the other numeric_mode, whose library's store is not the one that holds the slot; a composed accuracy of a fit whose labels are more than two numbers, which scikit-learn refuses unless y and the predictions happen to hold two | nothing planned |
| Any estimator given a vector X, or an X of three axes it has no form for, fit | DONE by lane w1183 (written, not compiled, not run): X of any rank is lent, laid out in its method's form or refused in the words a host X is refused in, and nothing comes home (`src/capi/mojolearn_core_capi.mojo` `_strided_in`) | nothing |
| GaussianProcessRegressor, several targets or before a fit, predict(return_cov=True) and sample_y | WRITTEN by lane w1180, not compiled, not run: the answers of three axes stay in slots | nothing |
| Recurrent networks, predict and predict_proba | DONE since by lane w1152: X is read in its slot and the answer stays there | nothing |
| Recurrent classifiers with one label a step, partial_fit | DONE since by lane w1152: the batch's labels are coded in their slot | nothing |
| Recurrent networks, h_0, c_0 and lengths given as tensors (lane w1152's audit; not in that file) | DONE by lane w1183 (written, not compiled, not run), for fits, predictions, hidden_sequence, step and score: a keyword array in the slot form (`src/core/member_keyword_slot.mojo`), which any family joins by a row of `member_keyword_lent` | nothing |
| Sequential on several devices, fit | DONE by lane w1183 (written, not compiled, not run): X and y are copied device to device to the first device, which feeds the others as in any planned fit | nothing |
| Sequential with a CTC loss, fit | DONE by lane w1183 (written, not compiled, not run): y and target_lengths are read, checked and packed where they lie | nothing |
| Sequential's `lengths`, and the tensors of a recurrent network's or a Sequential's validation_data (found by lane w1183) | WRITTEN by lane w1198, not compiled, not run: the networks read each in its slot (`src/sequence/`). They stay on the device once the shared rows of `~/mojolearn-evidence/w1198/for_the_merge.txt` (H1 to H5) are in | those rows; float64 ones come home as a float64 X does |
| KernelDensity by a tree, fit | WRITTEN by lane w1179, not compiled, not run: the tree's totals are made on the device | nothing |
| LocalOutlierFactor, kneighbors and kneighbors_graph | WRITTEN by lane w1179, not compiled, not run: both answers, and the graph's three arrays, in slots; NearestNeighbors' graph too | nothing |
| HDBSCAN with metric_params, fit | the first row's d numbers come home once a fit: the map's centre, by its definition | nothing planned |
| Birch, fit and partial_fit | X comes home once a fit: each row enters the tree the rows before it made | a batched insertion, with another tree as its answer |
| AffinityPropagation with equal similarities, fit_predict | WRITTEN by lane w1179, not compiled, not run: the labels are made on the device | nothing |
| UMAP with densMAP, a supplied graph or one row; categorical y with fractions, fit and fit_transform | WRITTEN by lane w1179, not compiled, not run: the embedding stays there and a fraction is coded there; a supplied graph is numbers of the call | nothing |
| GradientBoosting with scikit-learn's early stopping, fit | WRITTEN by lane w1179, not compiled, not run: both parts of X, y and the weights are gathered in slots | nothing |
| RANSACRegressor over an estimator of the caller's, fit | WRITTEN by lane w1179, not compiled, not run: each trial's rows are gathered on the device. A regressor that reads no slot (another library's, a CPU one) brings X and y home once | nothing |
| TargetEncoder, fit | WRITTEN by lane w1179, not compiled, not run: y is read in its slot, by a stratifying splitter too | nothing |
| RegressOut, fit and transform | WRITTEN by lane w1179, not compiled, not run: rows, covariates and residuals in slots | nothing |
| Croston, GARCH, Prophet, fit and predict | WRITTEN by lane w1180, not compiled, not run: series and times are read in slots, the answers left there; Prophet's holidays, cap and floor are numbers of the call | nothing |
| Theta, ETS, forecast(y, h) with level= or fitted= | WRITTEN by lane w1180, not compiled, not run: the held answers are left in slots | nothing |
| ExponentialSmoothing, forecast(h) | WRITTEN by lane w1180, not compiled, not run: the query's answer in a slot | nothing |
| AutoARIMA, fit and predict | WRITTEN by lane w1180, not compiled, not run: the candidates run as a set over the series in its slot. `endog` given to the CONSTRUCTOR as a tensor comes home once, at the construction and never in a search, a fit or a prediction: a constructor's value is a parameter, which get_params, set_params, clone and the saved state answer as host numbers. Lane w1198: the chosen models are fitted beside each other too (`src/arima/impl/fit_set.mojo`) | nothing |
| Kalman filters, filter and smooth | WRITTEN by lane w1180, not compiled, not run: the answers stay in the slots the state left them in; one filter's log-likelihood is a number, read on the host | nothing |
| SGDOneClassSVM, EllipticEnvelope, predict and fit_predict | the labels go up once a call | the sign's int32 words written into the slot, as OneClassSVM's |
| Pipeline, fit_predict | WRITTEN by lane w1196, not compiled, not run: the last step's fit writes its labels in the caller's slot | nothing |
| Pipeline, FeatureUnion, ColumnTransformer holding a step whose fit has an output of its own, fit_transform | WRITTEN by lane w1196, not compiled, not run: the composition's fit makes the slot | nothing |
| RandomTreesEmbedding, fit_transform and transform | X comes home once a call; the answer is a CSR matrix | the leaves of rows in a slot; a session tensor is dense |
| IsotonicRegression, fit_transform | X comes home, the answer goes up, once a call | the interpolation over a slot |
| VotingClassifier, VotingRegressor, StackingClassifier, StackingRegressor, fit_transform and transform | WRITTEN by lane w1196, not compiled, not run: the members' answers and the meta features stay in slots, and a Pipeline's next step reads them there. voting='soft' with flatten_transform=False, an answer of three axes, is host words | the matrices one under another in a slot |
| KNeighborsTransformer, RadiusNeighborsTransformer, fit and fit_transform | X comes home once a call; the answer is a CSR matrix | the fitted rows kept by a device copy |
| IterativeImputer(sample_posterior=True) over an estimator of its own, fit and transform | refused | a random stream for each missing entry; the drawn values change on every column together |
| OrderedRMSE, fit | WRITTEN by lane w1179, not compiled, not run: no longer refused; the permutation is numbers of the call | nothing |
| ExperimentalTwoLevelFeatureFreq, fit | WRITTEN by lane w1179, not compiled, not run: no longer refused | nothing |
| GradientBoosting(loss_function='PairLogit'), fit | WRITTEN by lane w1179, not compiled, not run: no longer refused; group_id and given pairs are numbers of the call | nothing |
| NonlinearMixedEffects, fit, X (ID and TIME) | WRITTEN by lane w1180, not compiled, not run: no longer refused; the records are admitted, sorted and grouped on the device, y too. AMT to COV given as tensors: WRITTEN by lane w1198, not compiled, not run: read in their slots (`src/nlme/fit_entry.mojo`); by reading, such a fit is refused until the shared rows H1 and H6 of `~/mojolearn-evidence/w1198/for_the_merge.txt` are in | those rows |
| RandomSurvivalForest, fit, y | WRITTEN by lane w1179, not compiled, not run: no longer refused; the times are sorted and coded on the device | nothing |
| Kalman filters given a vector of observations, filter | refused on every machine: the shape, not the device | nothing planned |

### Larger work that lanes named and did not do

| Work | Named by | What it needs |
|---|---|---|
| A Gaussian process kernel of two PairwiseKernels of different metrics chooses the metric by a run-time code inside the kernel | w1121, w1121a | one launch a pairwise node that writes its three words, read by the hessian kernel; a test of such a kernel and its arm; five arms cut again (`~/mojolearn-evidence/w1121/needs.txt` A5) |
| Fuse matmul, add and activation of a captured program into one node | w1122 | a new rewrite and a GPU run to judge it (`~/mojolearn-evidence/w1122/next/fuse_linear.md`) |
| Run the nodes of a captured program that depend on no input once | w1122 | a new rewrite and a word that invalidates what it kept (`next/constant_fold.md`) |
| Lists of names per unit: a name added to the estimators' or functions' list runs every verify group again | w1113a | the family digits of each group's reach in its key, the list moved to the index unit; first cut the reach that makes Ridge's edit run all 58 groups (`~/mojolearn-evidence/w1113/next.md`) |
| Gradients through Sequential.sliding_window_inference, through predict with lengths, a graph or dtype='float16', and of float16 and float64 Sequential models | w1106i | a derivative exists; the rules and their tests are not written |
| An estimator over estimators runs its members twice when a gradient is asked | w1106a | the first run's answers kept for the rule (`src/autograd/member_compose.mojo` `_members`) |
| The integer-result codes in a leaf of their own, so that an edit of `src/autograd/op_declared.mojo` does not rebuild every unit with a session | w1135 | OPR_*, `op_result_ints` and their codes moved; three importers and one arm |
| The GIL-free mark on entry references: set by the tree members, no longer needed by any image | w1136a | the mark, its removal and its callers deleted together, after reading each caller |
| A bootstrapped forest counts draws where scikit-learn counts distinct rows when a NaN meets a split that saw none | w1101 | Andrew's decision; matching costs every bootstrapped fit a pass over its drawn rows |

## Scientific computing capabilities to implement (Andrew, 2026-12-30)

Andrew: "lets add implementing these to the plan ... we should have them in verify fault injections they should be
implemented as things that can be composed if warranted and they should have this same auto diff auto optimize stuff
if possible too and ideally abstracted as appropriate. add that to plan and start now if appropriate and warranted."

| Capability | Where we are | Priority | What is built |
|---|---|---|---|
| Matrix-free linear operators | WRITTEN by lane w1188 (2026-12-30; not compiled, not run): `LinearOperator`, `aslinearoperator`, every solver's operator arguments, gradients in b and args; before it limited public support | high | a public LinearOperator (matvec, rmatvec, matmat, adjoint, sums, products, powers, scaled, block) accepted by every iterative solver and eigensolver we have (cg, gmres, bicgstab, minres, lsqr, lsmr, lobpcg, eigsh, svds, expm_multiply), the operator given as a matrix, a sparse matrix or a saved Program |
| General stochastic differential equation solvers | WRITTEN by lane w1189, not compiled, not run (`src/sde`, docs/families/sde.md); before it: specific financial SDEs only (Euler-Maruyama, Milstein) | high | one solver family over a user's drift and diffusion given as saved Programs: Euler-Maruyama, Milstein, stochastic Runge-Kutta, strong and weak schemes, Ito and Stratonovich, scalar / diagonal / general noise, Brownian paths by the random streams (same draws on every vendor); the financial SDEs become cases of it |
| Algebraic multigrid | WRITTEN by lane w1204 (2026-12-31; not compiled, not run): `ruge_stuben_solver`, `smoothed_aggregation_solver`, `multigrid_solve` (`src/multigrid`), a cycle as a LinearOperator, the gradient in b and A's stored values, `eigen_solver='amg'` of the spectral estimators; before it extensive sparse solvers, no general AMG | medium | Ruge-Stuben and smoothed aggregation setup, V / W / F cycles, as a solver and as a preconditioner (a LinearOperator) for the Krylov solvers |
| Differential-algebraic equations | WRITTEN by lane w1202, not compiled, not run (`src/dae`, docs/families/dae.md); before it: no general solver interface | medium | a DAE solver interface (semi-explicit index 1 and fully implicit F(t, y, y') = 0; BDF and Radau), consistent initial conditions, events |
| Delay differential equations | WRITTEN by lane w1203, not compiled, not run (`src/dde`, docs/families/dde.md); before it: no general solver interface | medium | a DDE solver (constant and state-dependent delays, history function as a Program, discontinuity tracking) |
| General finite-element methods | several PDE solvers, no general framework | NOT NOW (Andrew, 2026-12-30: "maybe don't do this ... too hard?"; held: a general framework is a product of its own: meshes, element families, assembly, boundary conditions; matrix-free operators and algebraic multigrid, which it would need, come first) | meshes, reference elements, quadrature, assembly of bilinear and linear forms into sparse matrices, boundary conditions; the existing PDE solvers become cases of it where they fit |

What every one of them carries (the same standard as the rest of the library):

- **Verify tests and fault arms** for every public name: hand-worked values or values from a public reference, the same
  bits on the host column and every vendor in `identical`, a fault arm that its test catches.
- **Composable where it is warranted:** the user's functions are saved `mojolearn.ops` Programs (as `integrate` and
  `optimize` take them today); the solver itself is an operation a Session can record, so a solve can sit inside a
  composed program and stay on the device.
- **Automatic differentiation:** a rule for the solution in its parameters and initial state where the mathematics gives
  one (the adjoint or forward sensitivity of an ODE-like solve; the implicit-function rule of a linear solve through a
  LinearOperator), in the family's own unit through the rule interface.
- **The optimizer's declared properties** (`src/autograd/op_declared.mojo`) for each new operation, so the planner, the
  memory plan and fusion treat them as they treat the rest.
- **Abstracted as appropriate:** one stepper interface shared by ODE, SDE, DAE and DDE where the steps really are the
  same (step control, dense output, events, the function-as-a-Program plumbing); one LinearOperator used by AMG, the
  Krylov solvers and the finite-element assembly; no second copy of something `integrate` or the sparse solvers hold.
- **Names follow the references** (SciPy where it has the interface: `LinearOperator`, `solve_ivp`'s keywords; the common
  public names where it does not), defaults deterministic.
- Each family in its own directory and its own unit; each writing lane followed by its audit-and-fix lane.

Order: the two marked high first (matrix-free operators before AMG, which uses it; the shared stepper before DAE and
DDE). Finite elements are held.

### Gradients in a PDE solver's physical parameters (Andrew, 2026-12-30: "i think we should do this too ... add to plan")

The heat equation solver has a differentiation rule for the initial temperature field; its diffusivity is a numerical
setting outside that rule, and it is the parameter someone would want to learn. To build: for every solver of `src/pde`
(and the other solvers that take a physical coefficient as a setting: wave speed, advection velocity, reaction rate,
a source term, boundary values), the coefficient may be a tensor that requires a gradient, and the rule gives the
solution's gradient in it (the adjoint of the linear solve or of the time stepping, the same adjoint machinery as the
rule in the initial field), a scalar coefficient and a field of coefficients alike. With verify tests (the gradient
against a hand-worked case and against a difference of the solve), fault arms, the solve composable in a Session, and
the optimizer's declared properties. Priority: high (the machinery is mostly there).

Written by lane w1187 (2026-12-30; not compiled, not run): the diffusivity, velocity, speed and boundary value of `heat`,
`advection` and `wave`, a coefficient FIELD of each (new argument `coefficient`), `spectral_heat`'s diffusivity,
`spectral_burgers`' viscosity, `shallow_water`'s `grav`, and `neuralops.deeponet`'s bias (docs/families/pde.md). The physical
settings that the rules of OTHER families still take as numbers, each a row of work of its own:

| Function | Setting | What the rule needs |
|---|---|---|
| `astro.propagate_orbits`, `kepler_propagate`, `kepler_to_state` and its inverse | `mu`, `j2`, the drag's numbers | WRITTEN by lane w1227 (2026-12-31; not compiled, not run), with `r_eq` and `ballistic_trajectory`'s `g` and drag: each one number or one a body, read where it lies; DECIDED BY the tests `identity.w1227.*` and `astro_check` (docs/families/astro.md) |

Written by lane w1228 (2026-12-31; not compiled, not run): `signal.whittaker_henderson`'s `lamb`, `signal.freqs` and
`freqs_zpk`'s `worN` (and the gain `k`), `sigma` of `ndimage`'s four Gaussian filters (docs/families/signal.md "Gradients in a
setting"). Its audit w1228a added `ndimage.fourier_gaussian`'s `sigma`.

### The order, and when finite elements are decided (Andrew, 2026-12-30: "add to plan the order and to do it when those other things are in place")

1. Gradients in the grid-based PDE solvers' physical parameters.
2. Matrix-free linear operators (every iterative solver and eigensolver takes one).
3. Algebraic multigrid (a solver, and a preconditioner as a LinearOperator).
4. The shared stepper, then general SDE solvers, then DAE and DDE.
5. THEN finite elements: once 1 to 3 exist it is assembly plus meshes on top of machinery we have (operators, multigrid,
   gradients through a linear solve), not a from-scratch framework. It is built then. A specific user or use case that
   needs unstructured geometry moves it earlier.

## The optimizer and automatic differentiation in composition: the ten items (Andrew, 2026-12-30)

Andrew: "we are also doing all of this ... right? and added into our plan if not underway already? ... please do what is best."

| # | Item | Priority | State on 2026-12-30 | Lane track |
|---|---|---|---|---|
| 1 | Fusion through differentiable chains, including backward | very high | WRITTEN, not compiled, not run (lanes w1176, w1199; audited by w1218). Forward: behind `-D MOJOLEARN_GRAPH_CHAIN_FUSION` (the passes form chains) with `-D MOJOLEARN_GRAPH_DEFAULT_PASSES` (the default run and a fit's step read them). Backward of a chain a gradient flows through: behind `-D MOJOLEARN_GRAPH_CHAIN_BACKWARD` (needs the chain's define; refused at compile time without it). The import family's pairs as steps: `-D MOJOLEARN_GRAPH_CHAIN_PAIRS`. A Sequential's group of elementwise layers in predict: `-D MOJOLEARN_MODEL_CHAIN_FUSION` (lane w1218); its TRAINING forward is written too (lane w1223: a group a gradient flows through is recorded as the chain's node on the model's tape, for version-2 descriptions, whose backward is handed ModelRules; a version-1 description keeps one launch a layer on a gradient's way; the groups are read from a step record of the model's layers). JUDGED 2026-12-31 (Fable, lane w1223): the default run and a fit's step read the passes BY DEFAULT now (`MOJOLEARN_GRAPH_DEFAULT_PASSES_OFF` ends it); THE CHAINS STAY OFF FOR ONE DOUBT, Apple's shader compiler on kernels that choose among the families' formulas by a run-time word in a loop; the contraction residue is closed by reading (shipped `identical` bodies already feed a pinned, flushed product straight into an add) and no A/B is owed. DECIDED BY: tools/ops/metal_isolate.py over the chain kernels built with the defines and autograd_chain_fusion, autograd_chain_backward, autograd_chain_pairs, sequential_chain_group on the Apple GPU (~/mojolearn-evidence/w1223/needs.txt line 1); when it passes each define becomes the default by its one line. WAITING ON A MACHINE: the per-class chain kernel form (only if a Metal build of a chain kernel does not finish: ~/mojolearn-evidence/w1199/next/chain_per_class.md) and chains longer than six steps (after the A/B of MOJOLEARN_GRAPH_CHAIN_FUSION: next/chain_longer.md) | A |
| 2 | Training memory planning and buffer reuse | very high | WRITTEN, not compiled, not run (lanes w1200, w1200b; audited by w1218): ONE STEP RECORD (src/autograd/program_step_record.mojo; made by program_optimize.mojo `step_record`, once per description and trained set) and the memory plan of a fit's step: a forward value no backward reads hands its slot back after its last reader, and a gradient buffer is taken by the backward and handed back after its node's own backward. THE DEFAULT since 2026-12-31 by judgment (Fable, lane w1223; `-D MOJOLEARN_GRAPH_STEP_PLACEMENT_OFF` ends it; no A/B owed): it moves no word and no launch; the proof's two unread rows were read, and the rank-N pair's backward now binds only the buffers its kind reads (it bound a sum's operands, which the plan hands back). DECIDED BY: autograd_step_placement in the default build and with the off switch (slots by hand), and every fit's native check in the default build (weights must not move). A Sequential's GROUPS are read from a step record of its layers (lane w1223, src/autograd/model.mojo `_model_step_record`); its storage is not planned from it (a layer says nothing of what it keeps: the record is not provable, by its own word) | B |
| 3 | Reuse forward values during backward | high | WRITTEN, not compiled, not run (lane w1194, track C; read by w1201; its tie to the step record by w1200b and w1218). IN EVERY BUILD: relu's backward reads its RESULT (lane w1009), and the tanh gelu's and silu's input gradients are ONE body written in the forward's own word (checks/numerics.mojo `identical_gelu_tanh_vjp_from`, `identical_silu_vjp_from`; src/autograd/import_ops.mojo). BEHIND `-D MOJOLEARN_NEURAL_KEEP_INTERMEDIATE` (src/autograd/kept_ops.mojo): silu, the tanh gelu and mish STORE that word in a recorded forward and the backward reads it; the step record decides it a value (`StepRecord.word_kept`), and a checkpointed segment's first pass stores none (`Tape.forward_only`). JUDGED OFF 2026-12-31 for one doubt (Fable, lane w1223): one more stored word a value against one transcendental an element is a device's memory bandwidth against its arithmetic. DECIDED BY: kept_activations and kept_word_checkpoint with and without the define, then the run of ~/mojolearn-evidence/w1223/needs.txt line 2 | C |
| 4 | Matrix multiplication + bias + activation fusion | high | WRITTEN, not compiled, not run (lane w1200b; audited by w1218), THE DEFAULT since 2026-12-31 by judgment (Fable, lane w1223; `-D MOJOLEARN_GRAPH_FUSE_LINEAR_OFF` ends it; no A/B owed: three launches for one of the kernel every Sequential layer runs, the same words), CUT TO WHAT IS PROVED: the product the add's first operand, a (1, N) bias parameter, an input the description fixes as a matrix (not a program input), off every gradient's way. Not written: a layer that reads a program input (the rank-N routes read against LINEAR's matrix view) and a layer on a gradient's way (bits change). DECIDED BY: autograd_fuse_linear in the default build (the words equal the eager session's) | B |
| 5 | Fuse elementwise operations into reductions | high | WRITTEN, not compiled, not run (lane w1199; audited by w1218), behind `-D MOJOLEARN_GRAPH_CHAIN_FOLD` (needs the chain's define; refused at compile time without it): a chain that ends in a sum or a mean is the fold's own launches where no gradient flows; on a gradient's way the chain's launch runs and the tape reduces it. JUDGED 2026-12-31 (Fable, lane w1223): off with the chains, for the chains' one doubt (the Apple shader); no A/B owed. DECIDED BY: autograd_chain_fold and autograd_chain_fusion (step cases 1 and 3: 2 and 3 operations) built with the defines, on the Apple GPU first | A |
| 6 | Constant folding with correct invalidation | high | THE PART THAT NEEDS NO INVALIDATION IS WRITTEN, not compiled, not run (lane w1200b; audited by w1218), behind `-D MOJOLEARN_GRAPH_CONSTANT_FOLD`: the constants of ONE FIT (nothing survives the fit). Tests for every writer inside a fit: the update, the schedule, declared state, an in-place write by the program. NOT WRITTEN: the fold of a program's default run ACROSS CALLS. It needs a proof that every writer of a parameter's words is known (the update of every fit, Session.step, load_weights / set_params, a loaded state, a session edit, an in-place write, a device move), a bump at each and a test per way; lane w1218 found no one place every write passes and wrote no code without that proof (the sites read and the two designs that would be right: ~/mojolearn-evidence/w1218/next/fold_across_calls.md). LANE w1223, 2026-12-31: the fit's fold is THE DEFAULT by judgment (`-D MOJOLEARN_GRAPH_CONSTANT_FOLD_OFF` ends it; no A/B owed). ACROSS PUBLIC CALLS: read through, and no one place every parameter write passes exists without a cost on the unoptimized path: the session has none, the doors are eight pointer constructions and three owners that hold a session by value, and the executor's entries are one place only for a word bumped at EVERY launch of every caller (written beside the fold: src/autograd/program_fold.mojo THE FOLD ACROSS RUNS). The widest part that is provable is BUILT: the constants of one while_loop's call, for its body and its condition (src/autograd/program_control.mojo `_loop_fold`), with the fit's replay instance; nothing survives the call. DECIDED BY: autograd_constant_fold in the default build and with the off switch; identity.w1223.loop-constant-kept | B |
| 7 | Optimize composed scientific solver gradients | high | WRITTEN, not compiled, not run (lane w1224): ONE treatment, `src/autograd/solver_node.mojo`: a solve inside a step is a node of the step record, and what its backward keeps of its states and makes again is one statement (the families' rows, the one stride rule, which is the fit's own count rule, the kept and remade counts and their peak) that pde's and sde's backward are sized by and the planner reads in one place (`solver_node_of`; the record's three lists and their fill are for_the_merge parts A and B). `sde.sdeint` / `sdeint_vjp` take `checkpoint_every` (every k-th state of a path kept, the rest made again on the same Brownian path; every state by default). The asked gradient decides the work, ON by default with `-D MOJOLEARN_GRAPH_SOLVER_ASKED_OFF`: pde's backward keeps no state where no coefficient's gradient is asked (`u0_only`), and the continuous adjoint carries [y, a] alone where args' gradient is not asked (bits change for that gradient). Not gated, by reading: sde's, dae's and dde's backward add args' part in the reverse sweep the state's part needs (k additions a stage, no state kept for it). Owed: the schema rows of the two parameters (for_the_merge parts C and D), the runs of `~/mojolearn-evidence/w1224/needs.txt` | E |
| 8 | Additional fast-mode arithmetic transformations | medium-high | two fast-only passes written (lane w1176), BOTH `fast`'s DEFAULT since 2026-12-31 by judgment (Fable, lane w1223: the merge through differentiated values and the scale of a scale; `MOJOLEARN_GRAPH_FAST_TRAIN_MERGE_OFF`, `MOJOLEARN_GRAPH_FAST_SCALE_FOLD_OFF`); the half-precision products (`MOJOLEARN_GRAPH_FAST_PRECISION`, lane w1195) judged OFF for one doubt, quality; the FMA in a chain OFF with the chains (the Apple shader); wider folds, mixed precision: track D's row to state. TRACK A'S PART (lane w1199; audited by w1218): FMA in a chain is WRITTEN, not compiled, not run, `fast` only, in the marked fast-only module src/autograd/chain_ops_fast.mojo behind `-D MOJOLEARN_GRAPH_FAST_FMA_CHAIN` (refused in an `identical` build); DECIDED BY autograd_chain_fma_fast in a `fast` build, then its A/B | A (FMA), D |
| 9 | Activation checkpointing and selective recomputation | medium-high | WRITTEN, not compiled, not run (lane w1200b; the checkpoint door's part applied by lane w1218), behind `-D MOJOLEARN_GRAPH_STEP_CHECKPOINT`: rows of a fit's step chosen from the step record by a count rule become checkpoint nodes whose shapes are the run's, recomputed in the backward; a step with a random operation and a chain node are left alone. LANE w1223, 2026-12-31 (Andrew said yes to the caller's stride): the mechanism is COMPILED BY DEFAULT (`-D MOJOLEARN_GRAPH_STEP_CHECKPOINT_OFF` takes it out) and runs ONLY for a fit that asks: `Program.fit(recompute_every=)` (None: every activation kept; 0: the count rule; k: the caller's stride; a stride of the run's length or more, and 1: no segment), with its schema row (every language's adapter is generated from it), verify lanes by hand (src/core/schema/verify_lanes.d/optimizer_w1223.json) and three fault arms. THE WORD IS `recompute_every`, NOT `checkpoint_every`: Program.fit already has `checkpoint_every`, the period of its training checkpoint file (lane dist-train), so the word Andrew approved is taken on this method; his to rename (~/mojolearn-evidence/w1223/for_andrew.txt). No fit recomputes anything unasked: it is an exchange of time for storage. DECIDED BY: autograd_step_checkpoint (segments and weights by hand, the caller's stride too) and the lanes identity.w1223.fit-* | B |
| 10 | Broader higher-order differentiation optimization | medium | WRITTEN, not compiled, not run (lane w1194, track C; read by w1201), BOTH THE DEFAULT (each removes work only): Session.vjp, .jvp and .hvp run no backward into a value that depends on no tensor they are asked about, and leave the stored gradients as they found them (src/autograd/asked_gradients.mojo; `-D MOJOLEARN_GRAPH_ASKED_GRADIENTS_ONLY_OFF` ends the first); the backward and the guard program of a function's or an estimator's derivative rule compute a value stated twice once (src/autograd/rule_duplicates.mojo; `-D MOJOLEARN_GRAPH_RULE_VALUES_ONCE_OFF`). Both confirmed by lane w1223's judgment. NOT WRITTEN: a recorded backward (create_graph) of a chain's node (a chain is recorded for a fit's first-order backward alone; any other chain on a gradient's way runs its steps). DECIDED BY: the native check asked_gradients and the lanes of src/core/schema/verify_lanes.d/asked_gradients_w1194.json | C |

Tracks are serial inside (their items edit the same files) and parallel across: A = the chain kernels
(src/autograd/import_ops.mojo, fold files); B = the planner (src/autograd/program_optimize.mojo and the memory plan);
C = the rules' forward / backward value reuse and higher order; D = fast-only folds and precision; E = the solver
gradients, after the stepper lane. Every pass is a switch, off until its A/B on NVIDIA (AGENTS.md "Experiments"); a
pass that proves the same operations in the same order is ELIGIBLE to become the `identical` default by that A/B; a
pass that reorders arithmetic is `fast` only. Each writing lane is followed by its audit-and-fix lane.
SINCE 2026-12-31 (Andrew: "FABLE SHOULD JUDGE ... let fable agent decide where appropritate to just TURN ON the ...
optimizer"; AGENTS.md part 5): a Fable lane judges each switch, and the rows above carry lane w1223's judgment: a pass
that removes work or performs the same operations in the same order is the default with a `_OFF` define and no A/B
owed; one stays off only with the doubt a machine must decide and its run. The record, define by define:
`~/mojolearn-evidence/w1223/judged.tsv`; the rows: docs/apple-fast/EXPERIMENTS.md (lane/w1223).
THE THIRD READING (Fable, lane w1251, 2026-12-31; where a row above says otherwise, this is the current state; written,
not compiled, not run; the record: `~/mojolearn-evidence/w1251/judged.tsv`, the rows: docs/apple-fast/EXPERIMENTS.md):
- Rows 1 and 5, THE CHAINS ARE THE DEFAULT: the pass, its backward, its reduction and the import family's pairs, each
  ended by its `_OFF` define (`MOJOLEARN_GRAPH_CHAIN_FUSION_OFF`, `_CHAIN_BACKWARD_OFF`, `_CHAIN_FOLD_OFF`,
  `_CHAIN_PAIRS_OFF`); in `fast` the fused multiply-add too. The Apple doubt is the chain's KERNELS', one compile-time
  word of the target (src/autograd/chain_rule.mojo `CHAIN_KERNEL`): every target but an Apple GPU build's holds them;
  a build without them runs every chain's recorded steps, the same words, so the one compile decides only whether each
  target's compiler takes the kernels (`-D MOJOLEARN_GRAPH_CHAIN_KERNEL_OFF=1` leaves them out of a target without an
  edit). Owed: the Apple run of the kernels (needs.txt line 3). A Sequential's group stays off, for Care, not for Apple.
- Row 2, A TRAINING STEP THAT HOLDS A CALL OF A PUBLIC FUNCTION IS PLANNED (it kept every value before); a call is on a
  gradient's way only where an operand of it is; a call's value is handed back after its last reader (`OPL_LENDS`);
  two equal calls of a pure function are one call, by the stamp the front gives of each function
  (src/autograd/program_calls.mojo). Not built, judged: a call's value handed back where a gradient flows through it
  (the fact is known only when the node is bound, inside the step).
- Row 10: `MOJOLEARN_GRAPH_RULE_VALUES_ONCE_OFF`'s pass read through by a third judge and kept on; one hole closed (two
  equal values on the two sides of a call that writes in place).
- A gradient asked later on a kept graph gets its numbers or is refused in words (the trace:
  `~/mojolearn-evidence/w1251/doors.md`; the lane identity.w1251.asked-later-on-a-kept-graph); the scalar backward
  answers a root recorded without gradient storage where it refused one.

### The optimizer sees the whole training computation (Andrew's reviewer, 2026-12-30 night; Andrew: "please consider ... and update plans")

Priority among the ten items, as the reviewer orders them: training memory planning and buffer reuse (critical);
activation checkpointing and recomputation (critical for scientific ML); differentiable chain fusion (critical);
avoiding unnecessary gradient computation (very high); reusing forward calculations during backward (very high);
efficient differentiation through numerical solvers (very high); matrix multiplication and activation fusion (very
high); fusion into reductions (high); constant folding (high); higher-order derivative optimization (high for
scientific ML). All ten are pursued.

The architectural point: the optimizer considers the entire training computation together,

    forward graph -> loss function -> backward graph -> optimizer update

so that one analysis determines which intermediate values are retained, which are recomputed, which calculations are
unnecessary, which operations can share memory, which can be fused, and which transformations preserve the identity
contract. What that means for the work:

- ONE STEP RECORD. The planner's unit of analysis is the whole step: one description holding the forward, loss,
  backward and update nodes with their value lifetimes. Every pass (the memory plan, checkpointing, chain fusion's
  held values, forward-value reuse, gradients only toward what is asked, constant folding) reads its
  retain / recompute / unnecessary / shared / fused decisions from that one record; no pass derives its own. The
  planner track (B) defines the record; the other tracks point at it.
- The record is made once per (program, trained set, step shape) and kept; nothing is planned per step.
- A solver inside the step (an ODE, SDE or PDE solve, a linear solve through an operator) is a node of the same
  record: its adjoint's checkpoints are the same retain-or-recompute decision as an activation's (item 7 joins
  items 2 and 9, it is not a separate mechanism).
- Identity: a decision that only removes or reuses the same operations in the same order keeps the bits and is on by
  default; one that exchanges operations is a switch until measured; one that changes arithmetic is `fast` only.

## Helping AI agents use Mojolearn (Andrew, 2026-12-31: "add capability to help ai agents use mojolearn ... implement in an extensible and abstracted way ... re use things where possible ... still untangled for compiles ... easy to add new things")

The objective (also in docs/ARCHITECTURE.md): every supported public operation is discoverable, describable,
composable where appropriate, diagnosable and verifiable through machine-readable interfaces.

Why now: the manifest (`src/capi/mojolearn_api.json`) is 17 MB for 4,574 functions and 602 estimators; an agent
should not read it to solve one problem. The published 0.9.1 has 559 functions and 443 estimators and BOTH carry
the version string 0.9.1, so an agent cannot tell what is installed.

Rules of the design (each lane's brief carries them):
- ONE source. The catalog is GENERATED from what already exists (the schemas under `src/core/schema/`, the
  manifest, the derivative rule registrations, the device residency records, the verify table, the docstrings).
  No second hand-kept API list. A fact that is missing is added to its source, never to the catalog.
- Data, not compiled code. The catalog is data files shipped beside the library (a small index and one shard per
  domain). No product unit's build key reads them; a schema change rebuilds no unit because of the catalog.
- Through the core. Search and describe are core functions in one small unit (`catalog`), reached through the C
  interface like every other function, so every language adapter and the command line get them from the generator.
- Facets are a table. A facet (device, mode, differentiable, composable, ...) is one row naming its source and its
  bit; adding one is a row and a reader, nothing else changes.

| Item | What | Lane | State |
|---|---|---|---|
| A, B | Catalog data + facets (generator); installed version, schema hash, counts; a development build's version string says so | w1210 | WRITTEN, audited and joined (w1222); not compiled, not run |
| A, B | Core unit `catalog`: `catalog.search`, `catalog.describe`, `catalog.installed`, `catalog.example`; command line `mojolearn search / describe / example / installed` (`--json`, filters) | w1211 | WRITTEN, audited and joined (w1222); not compiled, not run |
| C | Stable error identifiers beside the human text (invalid argument, unsupported operation, no device form, no gradient, not converged, out of memory, no verification evidence), with the fields an agent needs | w1212 | WRITTEN, audited and joined (w1222); not compiled, not run |
| D | `Program.validate(device=, mode=, training=)`: valid or not, gradients asked that have no rule, operations that cross to the host, eligible fusions, guarantees, unverified parts; peak memory when the step record lands | w1213 | WRITTEN, audited and joined (w1222); not compiled, not run |
| - | Python type stubs (`.pyi`, `py.typed`) from the adapter generator | w1214 | WRITTEN, audited and joined (w1222); not compiled, not run |
| E, F | Executable recipes (50 to 100, each small, run by the CPU round, found by `mojolearn example`); the agent skill (`skills/mojolearn/SKILL.md` + references); `llms.txt`; agent documentation in Markdown | w1215 | WRITTEN, audited and joined (w1222); not compiled, not run |
| - | The reviewer's eight capabilities, where one was missing: ranges, ranks, agreeing axes and derivatives by argument in `describe`; facets of what an operation takes and answers; `catalog.validate` (a composition described as JSON); `catalog.solvers` (an optimizer by the problem's properties, from `src/core/schema/solver_methods.tsv`); `Program.inspect(explain=True)`; `given`, `nearest`, `instead` of an error; four recipes that join families | w1353 | WRITTEN; not compiled, not run; audited and fixed by w1378 |
| - | Audit and fix of w1353: shapes and ranges the admission code decides, held to its words (`call_facts.tsv`); a session's own operations, object methods and fitted columns in `catalog.validate`; the gradient that ends without a refusal; `most` of `catalog.solvers` arithmetic alone; `unverified` of `Program.validate` (always unknown before); nine verify tests and nine fault arms; eight recipes | w1378 | WRITTEN; not compiled, not run; what a run needs is in `~/mojolearn-evidence/w1378/needs.txt` |

Each lane is followed by its audit-and-fix lane. Recipes are written by lanes and RUN by the orchestrator on the
CPU box; a recipe that has not run is not shipped.

### Language-neutral: one discovery and development interface for every language (Andrew, 2026-12-31, same day)

One source of truth (the core schemas and the generator's language-neutral call plans,
`tools/ops/adapter_templates/plan.py`) feeds three things: the language bindings, the documentation, and agent
discovery. Adding an algorithm makes it discoverable in every language that supports it; adding a language gives
it the discovery that exists.

| Item | What | Lane | State |
|---|---|---|---|
| Shared + per-language description | Each catalog entry holds the shared facts once (semantics, defaults, shapes, differentiable arguments, devices, modes, composition, verification). Each language's RENDERER in the adapter generator writes that language's view (import, constructor and call spelling, native types, return and error conventions, ownership / lifetime, install command, limitations) as data: `catalog/languages/<language>/<domain>.jsonl` | w1217 | WRITTEN, audited and joined (w1222); not compiled, not run |
| `describe --language`, `example --language` | The catalog unit picks the language's view; no language knowledge in the core | w1211 | WRITTEN, audited and joined (w1222); not compiled, not run |
| One command line, native | `mojolearn` as a native executable over the C interface, shipped with every language's package, needing no Python; the Python `python -m mojolearn` prints the same lines | w1216 | WRITTEN, audited and joined (w1222); not compiled, not run |
| One skill, every language | `skills/mojolearn/SKILL.md` + references; `languages/<language>.md` GENERATED from the same views, so a new language gets its page | w1215 (hand pages), w1217 (generated pages) | WRITTEN, audited and joined (w1222); not compiled, not run |
| Portability, machine-queryable | Which transitions of a saved model, program and training checkpoint are supported (language to language, device to device, vendor to vendor, version to version), as catalog data and `catalog.portability`, so an agent knows before trying | w1217 (data), w1211 (function) | WRITTEN, audited and joined (w1222); not compiled, not run |
| A new language is five things | A small native runtime; a language description; a syntax renderer; a package description; adapter tests. Everything else generated. What the nine templates repeated (the 20 pieces w1217 listed) is in one place each: `plan.py`, `names.py`, `forms_expect.py`, `cross_language.py`, `unread.py`; docs/plans/ADAPTER_GENERATOR.md "Adding a language" has the five things and the fields of a language description | w1230 | WRITTEN; not run (the generator's `--check` and the template tests decide it) |

Independence kept (each lane's brief carries it): adding a language touches its runtime, renderer, package and
tests; changing one language's syntax rebuilds that language's generation and tests only; agent documentation
touches documentation checks; discovery touches discovery checks; an algorithm touches its own unit. Agent tooling
reads generated metadata and the existing C interface; it adds no numerical path and no mandatory dependency to the
core.

## State of the reopened scope (2026-12-31 02:34 EST; integration branch local head b76233cf5b, NOT pushed, NOT compiled)

Everything below is "written, audited by reading, merged into the one batch" unless it says otherwise. Nothing in
the batch has been compiled or run; the last compiled and fully green commit is 50f1aabacc (CPU, 1,016 of 1,016).
Update, 2026-12-31 03:09 EST: every lane of the wave is merged; no subagent is running; Andrew: NO NEW SUBAGENTS until he says.
The running handoff is `~/mojolearn-evidence/HANDOFF_2026-12-31.md` (handoffs are not kept in the repo:
docs/handoffs/README.md); its full text is also the body of the commit that added this sentence
(`git show -s --format=%b ':/Record the December 31 Mojolearn integration handoff'`).

| Area | State | What decides it next |
|---|---|---|
| Regression sweep (waits, uploads, serial loops, work estimates) + three audits | merged | the one compile, CPU run |
| Device forms for what crossed the host (six groups + three audits) | merged; 19 rows still cross (listed in "After 0.9.2") | CPU run, NVIDIA device column |
| GPU first-run repairs (stale checks) | merged | NVIDIA: the four repaired checks first |
| PDE physical-parameter gradients | merged; schema word slip fixed (w1220) | compile, verify |
| Shared stepper + SDE | merged | compile, verify |
| Matrix-free linear operators | merged | compile, verify |
| Algebraic multigrid (+ `eigen_solver='amg'` served) | merged; a coarsest level's P and R are now empty matrices, not absent | compile, verify |
| DAE | merged; start gradient exact | compile, verify; Metal size of two kernels |
| DDE | merged | compile, verify; Metal size of the solve kernel |
| Finite elements | NOT NOW (held until the above run) | Andrew |
| Optimizer phase 2 + track C (higher-order) + track D (fast folds, half precision) | merged; work-removing passes default on | compile; A/Bs on NVIDIA |
| Optimizer track A (chain backward, chain into a fold, pairs, fast FMA chain) | merged; all behind defines | A/Bs on NVIDIA |
| Optimizer track B (the one step record; memory plan forward + gradient buffers; kept word; checkpoint segments; linear fusion; constant fold within a fit) | merged; all behind defines | A/Bs on NVIDIA |
| Tracks A + B read together (Fable w1218) | merged: two composition defects fixed, one step record, pass order stated; Sequential chain for predict behind a define; constant fold across calls NOT BUILT (brief written) | A/Bs; then track E (solver gradients) |
| Exports, not imports | files and tool merged; tool's check says "it can be applied"; SWITCH NOT APPLIED | applied after the fix wave is green |
| Agent-facing: catalog generator + core unit `catalog` | merged | real catalog never generated: sizes unmeasured |
| Agent-facing: stable error identifiers | merged; every language exposes them | generator run is the first check of the marks |
| Agent-facing: `Program.validate` | merged; one table the refusals and validate both read | compile, verify |
| Agent-facing: Python type stubs | merged; variadic defect fixed at its cause | generators, mypy / pyright on the box |
| Agent-facing: native command line | merged; Linux runtime-library need unestablished (the pack refuses if a library is missing) | CPU box; Andrew's release check if it refuses |
| Agent-facing: language views, language pages, portability | merged; R `nn_*` constructors fixed | regenerate R; R install check on the box |
| Agent-facing: 55 recipes (105 with other languages), skill, llms.txt, agent pages | merged; "written, not run" | recipes/run_all.py on the CPU box |
| Template refactor ("a new language is five things") | owed; brief = the duplication list (20 pieces) | starts when the fix wave leaves the templates |
| Integration job on the batch | regen99: 74 schema refusals, 50 tests refused; fix wave w1220, w1221, w1222 merged; regen101 (2026-12-31 03:09 EST): generators PASS (rule zero 0, verify table written, adapters generated); still red: one command-line / default-case problem, one fault patch, merge checks schema / vcover / versions / health / fastonly, agent tool tests 189 pass 4 fail 37 error | the list in the handoff; then regen102 |

Order from here: fix wave merged -> integration job until green -> real catalog and views built and measured ->
exports switch applied -> integration job -> push -> ONE compile on the CPU box (main + fast pass; the sm_89
identical library built there; recipes; R install check; type checkers) -> NVIDIA device column -> one fix wave.

Waiting on Andrew: (`Program.fit(checkpoint_every=)`: answered 2026-12-31, added by lane w1223); an AMD bug-finding pass
(needs his word to rent); whether a coarsest multigrid level's P and R should be empty (as now) or absent.

## Jan 1, 2027: Andrew's agenda after all nine families were in (kept verbatim; the lanes of each slot: w1415 to w1423)

## Paste 1: capability status

| Capability | Status | Remaining work |
|---|---|---|
| Parameter completeness | Excellent progress | 573 uncovered parameters and some refusal-only coverage |
| Composition | Strong | 5,517 of 5,661 operations declared composable |
| Saved programs | Strong | 5,421 operations declared capturable |
| First-order autodiff | Strong | 4,621 declared differentiable, plus 50 rules with unnamed arguments in the last report |
| Higher-order autodiff | Partial | 218 explicitly marked twice differentiable |
| Graph optimization | Strong | 4,953 operations declared to the optimizer |
| GPU residency | Partial | 341 operations missing residency classification in the last report |
| AI-agent usability | Strong | Incomplete machine-readable shape information |

## Paste 2

### 5. What did we specifically fail to finish?

#### A. Higher-order automatic differentiation

This is probably the most important mathematical gap.

- Program.grad through library calls.
- create_graph through function nodes.
- Second derivatives involving fitted estimator attributes.
- Some combinations of user-supplied Hessian-vector products and library-calling programs.
- Tensor decomposition gradients, particularly PARAFAC2.
- Gradients through streaming clustering quantities.

You have made substantial progress on Hessian-vector products and exact second-order solver calculations. The remaining work is making those capabilities consistently composable.

#### B. GPU residency

There are several weaknesses beyond the headline counts.

- Approximately 130 host-setting cases lack counted transfer evidence.
- Around 79 suspect automatically generated conformance cases were identified for investigation.
- Bayesian optimization still has gaps in backward residency testing.
- Some user-supplied causal models execute sequentially across folds.
- Several expensive solver and matrix operations retain synchronization points.

The latest capability report records zero operations qualified on the current NVIDIA, AMD or Apple builds. That accurately reflects the outstanding execution evidence.

#### C. AI-agent experience

The underlying infrastructure is now much better. I'd complete the remaining gaps.

- Machine-readable output shapes for convolutions, pooling, normalization, attention and indexing.
- Shape and constraint coverage across all families.
- Validation that actually catches incorrect cross-family compositions.
- An independent usability exercise where an agent builds programs using only the catalog.

#### D. Some advertised algorithms still have limitations

| Feature | Remaining limitation |
|---|---|
| DQN | Multi-step configuration above one refused |
| PPO | clip_range_vf and target_kl refused |
| SAC | action_noise refused |
| Streaming clustering | Micro-clusters require separate final grouping |
| Robust optimization | Scenario and gradient dimensionality limits |
| Uncertainty propagation | Polynomial chaos needs better scaling in high dimensions |
| Conformal prediction | residual_normalized remains refused |
| Neural networks | Some recently added options support only float32 |
| SciPy compatibility | ConstantWarning: settled by w1479, recorded as not raised (docs/reference/scipy_reasons.tsv) |

These are worth completing selectively. Some limitations, such as refusing a pathwise derivative through a sampled discrete action, are mathematically justified.

#### E. Performance engineering

Several planned improvements remain.

- One optimizer launch for tensors allocated separately.
- Batched LU for stacked condition estimation.
- Reusing sparse elimination plans.
- Further separation of large neural and optimization compilation units.
- Measuring the new ALS implementation at small factor counts.
- Measuring the effects of removed waits, copies and allocations.

The CARE campaign has accomplished a lot. Its performance benefits are still predictions until measured.

### 6. Current integration blockers

The latest completed integration job remains red.

| Finding | Status |
|---|---|
| Streaming test with incorrect array length | Fix committed separately |
| Recommender pointer-lifetime findings | Fix committed separately |
| RL error propagation declaration | Fix committed separately |
| Three failed compilation units | Fix committed separately |
| One failing fault patch | Fix committed separately |
| 23 untested option words | Outstanding at last integration |
| Capability metadata and residency findings | Partially repaired on fix branch |
| Dependency health report | Needs successful regeneration and review |
| SciPy ConstantWarning | Settled by w1479: recorded as not raised |

I checked the two current repair branches. Their only overlapping source file is src/rl/asked.mojo, and their versions of that file agree.

The integration branch remains 1,359 commits ahead of its remote-tracking branch. Getting it safely pushed through the normal checks is increasingly important.

### 7. What I recommend next

I would continue development, with a different allocation of effort now that all nine families exist.

#### Next ten agent slots

| Slot | Assignment |
|---|---|
| 1 | Integration repairs, generation and compilation |
| 2 | Remaining 573 parameters, including refusal-only and ineffective tests |
| 3 | GPU residency round three |
| 4 | Audit generated conformance cases and invalid fixtures |
| 5 | Complete Program.grad and create_graph through library calls |
| 6 | Higher-order differentiation and remaining mathematical capabilities |
| 7 | Complete AI-agent shape and constraint metadata |

## Paste 3 (the table's end; the row for slot 8 was not in what he pasted)

| 9 | Complete worthwhile options in the nine new families |
| 10 | Independent regression audit of the integrated changes |

Every substantial implementation should retain the audit-and-fix follow-up you've established.

Meanwhile, run the complete optimized host and GPU-target compilation as soon as integration permits. Continue deferring expensive formal identity verification until you're ready.

## The orchestrator's reading (its own, not Andrew's words)

- Slot 8 is missing from the paste. Section E (performance engineering) has no slot in the table, so slot 8 is taken to be it. If Andrew meant something else, that lane's scope changes.
- "Run the complete optimized host and GPU-target compilation as soon as integration permits": the CPU box compiles the NVIDIA (sm_80) and AMD (gfx942) TARGET libraries; that is a compile, no GPU is rented and nothing is verified. Read as his go-ahead for that compile, as before.
- Lane numbers given: slot 2 w1415, slot 3 w1416, slot 4 w1417, slot 5 FABLE w1418, slot 6 FABLE w1419, slot 7 w1420, slot 8 w1421, slot 9 w1422, slot 10 w1423. Slot 1 is the orchestrator with the red-list and compile-fix lanes.

## G. The scientific machine learning agenda (Andrew, Jan 1 2027: "i want to do all of these things. lets add THIS FULL THING TO OUR PLAN"): his pastes verbatim, then the lanes

# Andrew, Jan 1 2027 (afternoon): the scientific machine learning agenda. HIS PASTES VERBATIM, then his words.

His words: "i want to do all of these things. lets add THIS FULL THING TO OUR PLAN FOR FUTURE. exact text maybe? and lets start on it? no more than 10 lanes at a time tho. we already have a lot implemented so please make sure not to do things reudndantly. after we do things we should call an audit and fix subagent to double check things and remember to use care per agents.md eg make sure we don't have uncessary calls inside of loops. please proceed run thru the night. remember to consolidate everything into one integration branch before compiling and only you compile run tests summon gpu or cpu externally. please prune worktrees as warranted to save on space after htey have been merged in. maybe prune some worktrees now. use no more than 1 fable lanes at a time THEY SHOULD BE USED JUDICIUOLOSY and it is ok to have 0 or 1 fable subagents instead of the fully amount. run thru the night. don't stop anything that is in flight. if we have more than 1 fable subagent right now going... leave it. please coninue"

## 1. What we already have

I would avoid assigning more agents to implement these from scratch.

| Capability | Current implementation |
|---|---|
| Differentiable ODE solvers | RK45, RK23, DOP853, Radau, BDF, LSODA |
| Stochastic differential equations | SDE integration and differentiation |
| Differential-algebraic equations | Index-1 DAE solvers |
| Delay differential equations | DDE integration and gradients |
| Neural controlled differential equations | CDE integration, fitting and differentiation |
| Physics-informed neural networks | Higher-order autograd and PINN recipe |
| Neural operators | DeepONet, Fourier spectral convolutions, AFNO |
| PDE solvers | Heat, wave, advection, shallow water, Burgers, Poisson |
| Finite elements | Meshes, assembly, elasticity, differentiable operators |
| Equation discovery | SINDy, PDE-SINDy, weak formulations |
| Reduced-order modeling | DMD and numerous variants |
| Sensitivity analysis | Forward sensitivities, adjoints, global sensitivity |
| Uncertainty propagation | Polynomial chaos, sampling, differentiation |
| Scientific optimization | Sparse Jacobians, mathematical optimization, implicit differentiation |
| Control | LQR, MPC, iLQR |
| State estimation | Kalman, extended Kalman, unscented Kalman, particle filters |
| Bayesian inference | HMC, NUTS, MALA, variational inference |

These are implemented capabilities at varying levels of maturity. Much of the newest work still needs execution and verification.

## 2. Important SciML capabilities genuinely missing

These are the additions I didn't find implemented as general capabilities or assigned to the current development lanes.

| Priority | Missing capability | Value | Difficulty |
|---|---|---|---|
| 1 | Parameter identifiability analysis | Extremely high | Medium–high |
| 2 | Multiple shooting | Extremely high | Medium |
| 3 | Differentiable hybrid dynamical systems | Extremely high | High |
| 4 | Ensemble Kalman inversion and filtering | Extremely high | Medium |
| 5 | Optimal experimental design | Extremely high | Medium |
| 6 | General method-of-lines PDE discretization | Extremely high | High |
| 7 | Universal differential equation training interface | Very high | Medium |
| 8 | Hamiltonian and Lagrangian neural networks | Very high | Medium |
| 9 | General symplectic integrators | Very high | Medium |
| 10 | General reaction-network modeling | Very high | Medium–high |
| 11 | Physics-informed neural operator training | Very high | Medium |
| 12 | Higher-index DAE reduction | High | Very high |
| 13 | Bifurcation and continuation analysis | High | High |
| 14 | Data assimilation with 3D-Var and 4D-Var | High | Medium–high |
| 15 | Operator inference and POD-Galerkin | High | Medium |
| 16 | Adaptive mesh refinement driven by error estimates | High | High |
| 17 | Stochastic jump-process simulation | High | Medium |
| 18 | Full float64 differential-equation execution | Extremely high | High |

## 3. My favorite additions for Mojolearn

### A. Parameter identifiability

You can already fit parameters to differential equations. The next question is whether the available observations can actually determine those parameters.

Imagine fitting two physical parameters and obtaining an excellent fit. Thousands of combinations of those parameters might produce essentially the same observations.

I'd add:

- Profile likelihood
- Sensitivity matrix rank analysis
- Fisher information matrices
- Parameter correlation diagnostics
- Practical identifiability
- Confidence regions
- Structural identifiability, eventually

This would reuse your mathematical optimizers, linear algebra, SVD, autodiff and sensitivity analysis.

It could also make Mojolearn much more useful to AI agents by allowing them to detect when a mathematical model cannot reliably be calibrated.

References: SciML practical identifiability and structural identifiability.

### B. Multiple shooting

This is probably my favorite immediate algorithm addition.

When learning a dynamical system over a long trajectory, a small initial prediction error can grow until gradients become extremely difficult to use.

Multiple shooting divides the trajectory into segments.

Observations    ●────●────●────●────●────●────●

Segment 1       ├─────────┤
Segment 2                 ├─────────┤
Segment 3                           ├─────────┤

Optimization    Fit observations + enforce continuity

The segments can be evaluated in parallel.

You already have most of the necessary machinery:

- ODE solvers
- Batched programs
- Autodiff
- Nonlinear least squares
- Constrained optimization
- GPU execution

This complements neural ODEs, parameter estimation, system identification and optimal control.

Reference: DiffEqFlux multiple shooting.

### C. Differentiable hybrid dynamical systems

Mojolearn already detects ODE events and differentiates event times. That's an excellent starting point.

What appears missing is a general mechanism to change the system state at an event and continue integrating, with the correct derivative across that change.

Examples include:

- A bouncing ball hitting the ground.
- An electrical circuit switching modes.
- A thermostat turning on.
- A controller changing operating regimes.
- A mechanical system making contact.

Add:

- State-reset programs
- Scheduled events
- Conditional mode changes
- Differentiation through resets
- Saltation matrices
- Explicit handling of simultaneous and grazing events

These should use saved Mojo programs to preserve your native execution architecture.

References: SciML event handling and hybrid differential equation training.

### D. Ensemble Kalman methods

You already have several conventional Kalman filters. I couldn't find the ensemble family.

I'd add:

- Ensemble Kalman Filter (EnKF)
- Ensemble Transform Kalman Filter (ETKF)
- Ensemble Kalman Inversion (EKI)
- Ensemble Kalman Smoother
- Localization and covariance inflation

These are attractive for Mojolearn because they naturally involve evaluating many simulations in parallel.

EKI also provides a way to estimate model parameters when derivatives are unavailable or prohibitively expensive.

Reference: Ensemble Kalman Inversion.

### E. Optimal experimental design

This combines several of your strongest existing areas.

Suppose someone has a mathematical model and can afford only ten measurements. Which ten measurements would provide the most information about the unknown parameters?

I'd implement:

- D-optimal design
- A-optimal design
- E-optimal design
- Bayesian experimental design
- Optimal observation-time selection
- Sensor placement
- Sequential experimental design

This combines sensitivities, uncertainty quantification, Bayesian optimization and multi-objective optimization.

It's particularly compelling for autonomous AI scientists and engineering agents.

## 4. Improve the existing scientific ML capabilities

Some opportunities involve completing abstractions around existing algorithms.

| Existing capability | What I'd add |
|---|---|
| PINN primitives | PINN estimator, collocation sampling, adaptive residual refinement, boundary-condition losses |
| DeepONet | Trainable operator estimator and composed training workflows |
| Fourier neural operators | Complete FNO1D, FNO2D and FNO3D models |
| Neural differential equations | Universal differential equation interface combining physical and learned terms |
| PDE solvers | Composable differential operators and automated method-of-lines discretization |
| Finite elements | Error estimation, adaptive refinement and nonlinear variational problems |
| Kalman filters | User-program transition and observation models |
| SINDy | Discovered equation → differentiable simulation → parameter refinement |
| DMD | Proper orthogonal decomposition and operator inference |
| Bayesian inference | Direct calibration workflows around scientific simulators |

For the PDE work, MethodOfLines.jl provides a useful reference. For physics-constrained learning, see Hamiltonian neural networks.

## 5. One particularly important weakness — numerical precision

I would give this considerable attention.

Your current solve_ivp schema explicitly states that solution values are float32 and relative tolerance is floored at approximately 1.2e-5. The DAE, DDE and SDE interfaces I inspected also specify float32.

You have extensive numerical format support elsewhere, but scientific computing benefits enormously from end-to-end float64 execution.

I'd investigate:

- Float64 saved-program evaluation
- Float64 ODE, DAE, DDE and SDE states
- Float64 sensitivities and adjoints
- Float64 PDE and FEM computation
- Float64 Jacobians through composed models
- Precision-aware tolerance selection

The three-vendor identity requirement makes this a substantial undertaking. I'd start by identifying exactly where precision is lost and which existing float64 infrastructure can be reused.

## 6. What I would launch next in parallel

Assuming the current assignments continue, I would queue these as slots become available.

| Lane | Assignment |
|---|---|
| 1 | Practical identifiability, profile likelihood and Fisher information |
| 2 | Multiple shooting and parallel trajectory fitting |
| 3 | Ensemble Kalman methods |
| 4 | Optimal experimental design |
| 5 | Hybrid systems, event resets and their gradients |
| 6 | Hamiltonian neural networks and symplectic integration |
| 7 | PINN, FNO and DeepONet training abstractions (WRITTEN by lanes S7 and S7a, 2027-01-01: `nn.FNO`, `neuralops.PINN`, `neuralops.DeepONet`, `neuralops.PINO`; not compiled, not run; open: the gradient of `neuralops.network_fit` and `pino_fit` in what they are fitted from) |
| 8 | Universal differential equation training |
| 9 | General method-of-lines discretization |
| 10 | Float64 scientific execution audit and implementation plan |

I would require each to use the existing composition, graph optimization, differentiation, verification, fault-injection, residency and catalog infrastructure. Each should establish what is already available before introducing a new abstraction.

# The orchestrator's reading (not Andrew's words)
- All of sections 2 to 6 is wanted, in this release where it can be done (his earlier "no leftovers ... everything we can in this release"); the ten lanes of section 6 first, as slots free; the rest of the section 2 table (reaction networks, physics-informed neural operator training, higher-index DAE reduction, bifurcation and continuation, 3D-Var / 4D-Var, operator inference and POD-Galerkin, adaptive mesh refinement, stochastic jump processes) and the rest of section 4's table (FEM error estimation and nonlinear problems, Kalman filters with user programs, SINDy -> simulation -> refinement, calibration workflows) follow as lanes S11 onward.
- Each lane FIRST establishes what exists (a written inventory with file paths) and builds on it; each gets an audit-and-fix lane; CARE in every brief.
- Fable: at most ONE at a time from now, judiciously; the two in flight (w1431, w1439) are left to finish.

# Andrew, Jan 1 2027 (later): "please also consider" + the paste below, VERBATIM, + "and update your plans as warranted please continue"

### What remains worth adding

| Addition | Difficulty | Priority |
|---|---|---|
| Arbitrary variational forms | High | Extremely high |
| Nonlinear residual assembly | Medium–high | Extremely high |
| Automatic Jacobians of assembled residuals | Medium–high | Extremely high |
| Mixed finite-element spaces | High | Very high |
| Local adaptive mesh refinement | High | Very high |
| A posteriori error estimation | Medium | Very high |
| Higher-order Lagrange elements | Medium | High |
| Curved geometry | Medium–high | High |
| Discontinuous Galerkin methods | High | High |
| Surface meshes | Medium–high | High |
| Mesh import/export | Medium | High |
| Gradients through matrix-free assembly | Medium–high | Very high |

One especially important finding is that your current coefficient programs evaluate a scalar function of spatial position and parameters. Extending them to accept the solution, its gradient, and test-function quantities would unlock much more general nonlinear physics.

That is part of what makes FEniCS's Unified Form Language useful.

I would absolutely pursue this.

## 3. Symbolic mathematical modeling

I previously grouped this with building something like a complete symbolic algebra system. That's too broad a comparison.

There are two distinct ambitions here.

| Capability | Worth pursuing? |
|---|---|
| General computer algebra comparable to Mathematica | Low priority |
| Symbolic equation modeling comparable to ModelingToolkit | Extremely high priority |

You already have many of the components needed for the latter.

| Existing infrastructure | Relevance |
|---|---|
| Captured mathematical programs | Expression representation |
| Program serialization | Reusable mathematical models |
| Graph optimization | Expression simplification |
| Constant folding | Compile-time evaluation |
| Common-subexpression elimination | Repeated computation removal |
| Program.grad | Derivative programs |
| JVP and VJP | Matrix-free differentiation |
| Sparse Jacobian coloring | Efficient derivative evaluation |
| Bipartite matching | Equation-variable structural analysis |
| Connected components | Independent subsystem detection |
| DAE solvers | Implicit equation execution |
| Nonlinear root solvers | Algebraic constraints |

I confirmed that src/autograd/program_derive.mojo already constructs derivatives as additional nodes in the same mathematical program representation.

That's a particularly valuable foundation.

### What I would add

- Named mathematical variables and parameters.
- Equation declarations.
- Differential operators.
- Algebraic constraints.
- Equation dependency analysis.
- Automatic determination of equation sparsity.
- Equation substitution and elimination.
- Structural simplification.
- Physical units and dimensional consistency.
- Reusable components with input and output connections.
- Compilation of equation systems into existing solver programs.

An illustrative future interface could look like:

system = EquationSystem()

x = system.state("position")
v = system.state("velocity")

m = system.parameter("mass")
k = system.parameter("stiffness")
c = system.parameter("damping")

system.equations(
    D(x) == v,
    m * D(v) == -k * x - c * v,
)

model = system.compile()

The implementation should lower these declarations into your existing native program infrastructure.

This would be exceptionally useful for AI agents. An agent could generate a mathematical model, validate its dimensions, identify missing constraints, simulate it, calibrate it and optimize its design.

See ModelingToolkit's structural transformations.

## 4. Computational fluid dynamics

You're closer here than I thought, too.

### What already exists

- Finite-difference methods
- Finite-volume shallow-water simulation
- Rusanov fluxes
- CFL-adaptive stepping
- Advection
- Spectral Poisson solvers
- Spectral heat solvers
- Spectral Burgers equations
- FFTs
- Sparse linear solvers
- Multigrid
- Differentiable PDE execution
- Fourier neural operators
- DeepONet

That is a meaningful foundation for differentiable CFD.

### What I'd implement next

| Algorithm | Difficulty | Reuse potential |
|---|---|---|
| 2D incompressible Navier–Stokes, periodic spectral | Medium | Extremely high |
| Reaction-diffusion systems | Low–medium | Extremely high |
| Advection-diffusion systems | Low–medium | Extremely high |
| Darcy flow | Medium | Extremely high |
| Vorticity-streamfunction formulation | Medium | Extremely high |
| Pressure projection methods | Medium–high | High |
| 3D incompressible Navier–Stokes | High | High |
| Compressible Euler equations | High | High |
| Flux limiters and reconstruction | Medium–high | High |
| Lattice Boltzmann methods | Medium–high | Moderate |
| Shallow-water extensions | Medium | Extremely high |
| Learned closure models | Medium–high | High |

I'd start with periodic 2D incompressible Navier–Stokes. The existing spectral Poisson, FFT, dealiasing and Burgers machinery is particularly relevant to the pseudospectral vorticity formulation.

It also gives you a natural scientific ML demonstration:

1. Simulate fluid dynamics.
2. Generate training data.
3. Train a Fourier neural operator.
4. Predict future fluid states.
5. Estimate viscosity from observations.
6. Differentiate the resulting loss.

That would make a compelling demonstration of Mojolearn's breadth.

Full industrial CFD with arbitrary geometries, turbulence models, wall treatments and production-quality meshing is considerably further away.

## 5. Multiphysics simulation

(S16: WRITTEN 2027-01-01, not generated, not compiled, not run: `src/coupling`, unit `coupling`, docs/families/coupling.md; recipes `coupled_thermoelastic_bar`, `split_reaction_diffusion` and `split_advection_diffusion`.)

This is largely an opportunity to extend composition.

You already have several physical systems capable of exchanging numerical fields.

| Coupled system | Existing components |
|---|---|
| Thermoelasticity | Heat + elasticity |
| Reaction-diffusion | Differential equations + diffusion |
| Advection-diffusion | Advection + heat |
| Porous-media transport | Sparse operators + diffusion |
| Fluid-structure interaction | Fluid solvers + elasticity |
| Electromechanical systems | DAE + control + dynamics |
| Coupled learned physics | Neural networks + physical solvers |
| Uncertain physical systems | Polynomial chaos + physical solvers |

The missing shared infrastructure includes:

- Field exchange between solvers.
- Interpolation between different meshes.
- Coupled boundary conditions.
- Explicit and implicit coupling.
- Different time-step rates.
- Convergence criteria and acceleration.
- Differentiation through coupled systems.

You already have interpolation, Anderson acceleration, nonlinear root finding and implicit differentiation, which should help.

The established preCICE coupling architecture is a useful reference for the distinction between explicit and iterative implicit coupling.

I would start with thermoelasticity and reaction-diffusion. Those would establish whether your composition infrastructure is sufficient and reveal the missing abstractions.

## 6. Higher-index DAEs

This is probably the most mathematically challenging of the five, but a worthwhile extension.

You currently support:

- General implicit equations F(t,y,ẏ)=0.
- Singular mass matrices.
- Consistent initial conditions.
- BDF and Radau integration.
- Gradients through initialization and integration.
- Event handling.
- Saved-program evaluation.

What you need next is the ability to transform suitable higher-index systems into forms your existing solver can handle.

I'd consider:

1. Structural index analysis.
2. Equation-variable incidence graphs.
3. Pantelides index reduction.
4. Dummy derivatives.
5. Constraint projection.
6. Constraint stabilization.
7. Consistent initialization after reduction.

ModelingToolkit's index reduction follows this general direction.

I would build this alongside the symbolic equation system, since they share much of their required infrastructure.

## 7. A more important weakness I discovered

While examining the implementation, I found something I would prioritize alongside these additions.

Your stiff differential-equation solvers still allocate dense quadratic workspaces.

The current implementation in src/pkpd/ode_bodies.mojo specifies approximately:

| Solver | Quadratic workspace |
|---|---:|
| BDF | 3n² float32 values |
| Radau | 10n² float32 values |
| DAE consistent initialization | 4n² float32 values, plus other workspace |

That has substantial consequences.

| State variables | BDF quadratic storage | Radau quadratic storage |
|---:|---:|---:|
| 1,000 | 12 MB | 40 MB |
| 10,000 | 1.2 GB | 4 GB |
| 100,000 | 120 GB | 400 GB |
| 1,000,000 | 12 TB | 40 TB |

These are theoretical storage requirements for the quadratic terms alone, calculated from the source.

Your existing jac_sparsity implementation accelerates Jacobian evaluation through column grouping. I confirmed that the result still occupies a dense matrix.

Your FEM heat example also converts its sparse matrix to a dense matrix before passing it to the stiff integrator.

This is a significant limitation for large-scale SciML.

### What I would add immediately

- Sparse BDF and Radau linear systems.
- Jacobian-free Newton–Krylov integration.
- Matrix-free implicit integration using JVPs.
- Preconditioned iterative Newton steps.
- Reusable sparsity patterns and factorizations.
- Sparse mass-matrix support.
- Split implicit-explicit integration (IMEX).
- Exponential integrators.
- General method-of-lines integration.

You already have the Krylov methods, linear operators, multigrid and autodiff that these require.

This is precisely the type of optimization described in SciML's large stiff equation guidance.

This may be the highest-impact scientific computing investment available to you right now.

## 8. Revisiting the previous 18 recommendations

After looking more carefully, I'd classify them as follows.

| Capability | Incremental difficulty given existing code | Recommendation |
|---|---|---|
| Practical identifiability | Medium | Do |
| Multiple shooting | Medium | Do |
| Differentiable hybrid systems | Medium–high | Do |
| Ensemble Kalman methods | Medium | Do |
| Optimal experimental design | Medium | Do |
| Method of lines | Medium–high | S9: WRITTEN 2027-01-01, not generated, not compiled, not run (`src/mol`, unit `mol`, docs/families/mol.md) |
| Universal differential equations | Low–medium | Do |
| Hamiltonian neural networks | Medium | Do |
| Lagrangian neural networks | Medium–high | Do |
| Symplectic integration | Medium | Do |
| Reaction networks | Medium–high | Do |
| Physics-informed neural operators | Medium | Do |
| Higher-index DAE reduction | High | S14, audited and completed by S14a (a projection at every step: `reset_steps`): WRITTEN 2027-01-01, not generated, not compiled, not run (`src/equations/orders.mojo`, `reduction.mojo`, `src/optimize/hybrid_body.mojo` AT EVERY STEP, docs/families/equations.md) |
| Bifurcation and continuation | Medium–high | S18, audited and completed by S18a: WRITTEN 2027-01-01, not generated, not compiled, not run (`src/continuation`, unit `continuation`, docs/families/continuation.md) |
| Variational data assimilation | Medium–high | Do |
| Operator inference and POD | Medium | Do |
| Adaptive mesh refinement | High | Do incrementally |
| Stochastic jump processes | Medium | Do |
| End-to-end float64 scientific execution | High | Prioritize |

The difficulty assessments are engineering judgments based on the existing implementation, without measured development-time estimates.

# The orchestrator's reading of the second paste (not Andrew's words)
S11's state (2027-01-01; written, not generated, not compiled, not run): `docs/families/stiff.md` has the seven items of its brief; the runs owed are in `~/mojolearn-evidence/S11/needs.txt`. Its audit S11a (written, not generated, not compiled, not run) repaired it and wrote its three extensions: `forward_sensitivity` of a batch of large states, the gradient of `forward_sensitivity`'s large form, and gradients in the stored numbers of `linear` and `mass`. Owed: the runs in `~/mojolearn-evidence/S11a/needs.txt`, the A/B in `measure.md` and the one edit of `src/autograd/solver_node.mojo` in `tasks.txt` beside it.

Lanes beyond S1..S10, queued as slots free (each with its audit): S11 SPARSE AND MATRIX-FREE STIFF INTEGRATION (section 7: "may be the highest-impact scientific computing investment": launched FIRST, with S1 and S2); S12 finite elements: variational forms, nonlinear residual assembly and its Jacobians, coefficient programs taking u / grad u / test quantities, a posteriori error estimation, higher-order elements, then mixed spaces, refinement, DG, surfaces, curved geometry, mesh import / export, matrix-free gradients; S13 the symbolic equation system (named variables, equations, structural simplification, units, components, compile to solver programs); S14 higher-index DAEs (Pantelides, dummy derivatives, projection, stabilization) on S13's incidence graphs; S15 CFD: periodic 2-D incompressible Navier-Stokes (pseudospectral vorticity) first, reaction-diffusion, advection-diffusion, Darcy, projection methods, then the rest of the table and the six-step demonstration; S16 multiphysics coupling (field exchange, mesh-to-mesh interpolation, explicit / implicit coupling, subcycling, differentiation through coupling; thermoelasticity and reaction-diffusion first); S17 reaction networks + stochastic jump processes; S18 bifurcation and continuation; S19 3D-Var / 4D-Var; S20 operator inference and POD-Galerkin.

# Andrew, Jan 1 2027 (evening): "thoughts on [the paste below]? good ideas? bad ideas? please do what you think is best... when time comes.... i know we are capped on subagents which is fine". VERBATIM:

## 10. Keeping verification affordable

I share your concern about the cost of verification. I'd build a shared mathematical verification framework around these additions.

| Verification technique | Applicable to |
|---|---|
| Manufactured solutions | PDE, FEM, CFD |
| Conservation of mass and momentum | Fluid dynamics, transport |
| Energy conservation or dissipation | Mechanics, diffusion |
| Mesh and time-step convergence | Numerical solvers |
| Adjoint dot-product identities | Differentiable simulations |
| Taylor remainder tests | Automatic differentiation |
| Sparse versus dense equivalence | Scientific linear algebra |
| Limiting-case equivalence | Coupled systems |
| Constraint residuals | DAE, mechanical simulation |
| Analytical parameter recovery | Inverse problems |

These can share fixtures and generators while retaining independent expected answers, meaningful fault injection and cross-vendor identity checks.

# The orchestrator's decision (not Andrew's words): ADOPTED. Lane S21 (brief S21.md), when a slot frees after S11 and S10: the shared property-test generators. Cautions it carries: these are TOLERANCE tests beside the bit hash, each bound DERIVED (rounding or truncation argument), never tuned; convergence by two sizes only, small; every property test has a fault arm it is shown to catch (a conservation check passes on a solver that does nothing; a Taylor test passes when both sides share a wrong derivative).

# State of the lanes (not Andrew's words)

- S12, written on lane/S12, audited and repaired on lane/S12a, not generated, not compiled, not run: `mojolearn.fem`'s weak forms given as programs (`assemble_residual`, `assemble_jacobian`, `residual_jvp`, `residual_vjp`, `solve`, `solve_vjp`), degree 3, mixed and discontinuous spaces, curves, surfaces and curved cells, `estimate_error`, `mark_cells`, `refine(marked=)`, `evaluate`, `evaluate_vjp`, `read_mesh`, `write_mesh` (docs/families/fem.md). Owed: the generators, the compile and the runs of `~/mojolearn-evidence/S12a/needs.txt`; the second derivatives of a form (the values of `assemble_jacobian`, `residual_jvp` in everything but v), by the mode lane w1484 added for the estimate of `estimate_error`, `PV_BACK_ALONG` of `src/fem/form_program.mojo` (`~/mojolearn-evidence/w1484/for_the_fable_lane.txt`).
- S13, written on lane/S13, audited and repaired on lane/S13a, not compiled, not run: `integrate.EquationSystem` and `EquationModel` with the functions `integrate.equation_system` and `system_*` (`src/equations/`, unit equations; docs/families/equations.md). Lane S14's index reduction takes its graph from `equations/structure.mojo` (`Structure.held`, `system_structure`'s `occurrence`) and its refusal's place in `_compile`. Owed: the generators, the compile and the runs of `~/mojolearn-evidence/S13a/needs.txt`. The gaps of the optimizer's passes no longer stand in its way: the program has no constant matrix and its numbers are folded before it is written (`~/mojolearn-evidence/S13a/tasks.txt`).
- S3, written on lane/S3, not compiled, not run: `statespace.ensemble_kalman_filter`, `ensemble_kalman_smoother`, `ensemble_kalman_inversion`, `gaspari_cohn`, the two `_vjp` functions and `EnsembleKalmanFilter` (`src/assimilation/`, unit assimilation), and `transition_functions` / `observation_functions` of `ExtendedKalmanFilter` and `UnscentedKalmanFilter`. Owed: the generators, the compile and the runs of `~/mojolearn-evidence/S3/needs.txt`.
- S19, written on lane/S19, audited and repaired on lane/S19a, not compiled, not run: `statespace.three_d_var`, `four_d_var`, `four_d_var_vjp` and `four_d_var_cost` (`src/assimilation/variational_*.mojo`, unit assimilation). Owed: the generators, the compile and the runs of `~/mojolearn-evidence/S19a/needs.txt`.
- S6, written on lane/S6, not compiled, not run: `mechanics.solve_hamiltonian`, `HamiltonianNN`, `LagrangianNN`, their functions and gradients (`src/mechanics/`, unit mechanics), and the leapfrog the samplers share with them (`src/core/split_flow.mojo`). Audited and repaired on lane/S6a (an argument that multiplies both parts of an energy had a wrong gradient; `tol` and `max_iter`, `mass`; the orbits' leapfrog on the shared leaf). Owed: the generators, the compile and the runs of `~/mojolearn-evidence/S6a/needs.txt`; the planner's row of `~/mojolearn-evidence/S6a/tasks.txt` (a Fable lane's).
- S11 and S11a (reviewer's section 7, sparse and matrix-free stiff integration), merged, first compile check passed (unit stiff, laptop, host, `-O0`, compile only), not run: sparse LU, Krylov and matrix-free Newton steps for `solve_ivp`'s stiff methods, ARK (implicit-explicit), exponential methods, sparse mass (`docs/families/stiff.md`); `pde.method_of_lines` (unit mol, `docs/families/mol.md`). Owed: the runs of `~/mojolearn-evidence/S11a/needs.txt` and the A/B of `S11a/measure.md`.
- S14 and S14a (section 6, higher-index DAEs), merged, unit equations passed the compile check after one repair, not run: `index_reduction` on `EquationSystem`'s occurrence graph: Pantelides' orders (`src/equations/orders.mojo`), `dummy_derivatives`, `projection`, `stabilization` (Baumgarte), and the consistent start after reduction (`docs/families/equations.md`). Owed: `~/mojolearn-evidence/S14a/needs.txt`.
- S15 and S15a (section 4, fluids), merged, unit flow passed the compile check, not run: `pde.navier_stokes_2d` and `_3d` (periodic, pseudospectral), `navier_stokes_walls` (projection), `reaction_diffusion`, `darcy`, `finite_volume` (conservation laws with limiters), `lattice_boltzmann`, each with its `_vjp`; `shallow_water` extended (`docs/families/flow.md`). Owed: `~/mojolearn-evidence/S15a/needs.txt`; the six-step demonstration (simulate, train a Fourier neural operator, estimate viscosity) needs a run.
- S16 and S16a (section 5, multiphysics), merged, unit coupling passed the compile check, not run: `coupling.solve_coupled` (explicit and implicit schemes, `aitken` and `IQN-ILS` acceleration, windows of different step rates, exchange between meshes), `coupled_program` (the monolithic form), gradients through the coupled answer; recipes `coupled_thermoelastic_bar`, `split_reaction_diffusion`, `split_advection_diffusion` (`docs/families/coupling.md`). Owed: `~/mojolearn-evidence/S16a/needs.txt`.
- S17 / S17a (reaction networks and jump processes: `mojolearn.kinetics`), S18 / S18a (continuation and bifurcation), S20 / S20a (operator inference and POD), S1 to S10d (identifiability, multiple shooting, hybrid systems, design, universal equations, neural operators, float64): merged; their owed runs are each lane's `needs.txt`.
- Compile state (2027-01-02 00:30, integration head 81f6d14570, local, not pushed): the wave's first compile check (laptop, host, `-O0`, compile only; nothing imported or run) has passed 87 of the 92 units checked, of about 131; units linear, kernel, explain, nnsession and linalgfn have errors with lanes w1448, w1458 and w1459. Nothing of this section has been run.
- CRITICAL (Andrew's reviewer, 2027-01-02: "Fix compilation reporting so memory terminations cannot appear successful"): lane w1462 (brief `~/mojolearn-evidence/briefs-20261228pm/w1462.md`), written when it returns, then its audit. It happened in this wave's own check: units meta and nnimport were ended by the laptop's memory watcher (`tools/compile_slot.sh`, exit status 143, no library) and the check's summary counted error lines, found none and recorded both as clean. The rule: a compile is successful only with exit status 0 AND its artifact present and newer than the compile's start; every other end has a named kind and makes the round exit non-zero. Until the lane lands, a unit's result is read from its `rc=` line, never from the summary. meta and nnimport are NOT compiled; they go to the CPU box.
- COMPREHENSIVE FLOAT64 DIFFERENTIATION (Andrew, 2027-01-02: the row "Comprehensive FP64 differentiation: Partial" is to be closed). The bar: every function that computes in float64 gives its gradient in float64 or refuses in words naming what is missing; none answers a float64 call with float32 digits. Served so far (lanes w1456, w1457; written, not compiled, not run): `solve_ivp`'s continuous adjoint in y0, args, `t_span` and `t_eval`; the discrete adjoints of RK45, RK23 and DOP853; an event's time and state; `fem.assemble_matrix` / `assemble_vector`. What stopped the rest, and its lanes (shared note `~/mojolearn-evidence/briefs-20261228pm/_f64grad_0102.md`): the rule kit's forward programs, the statement kit and the events' kept log are float32 (lane w1463, Fable: then Radau's discrete adjoint, resets and scheduled times, the large-state form, second derivatives of a finite-element form); each family's backward kernel has no dtype (w1464: dde, cde, sde; w1465: mechanics, linear pde, steppers; w1466: fem's form backward functions; w1467: `forward_sensitivity` itself and `solve_dae`'s backward). Audit of what is written: w1457a.
- ARBITRARY USER-WRITTEN MOJO KERNEL DIFFERENTIATION (Andrew's table, 2027-01-02: "Missing"). The orchestrator's reading, not Andrew's decision: differentiating arbitrary Mojo source needs the compiler (AGENTS.md "Wait for Mojo and Modular": the ask is recorded here: differentiation of a Mojo function by the compiler); what we can build ourselves is (1) a user's Mojo kernel registered WITH its JVP or VJP as a differentiable node of a program, like a library function, (2) `differentiate.check_gradient` over it, so a wrong hand-written derivative is caught; open: whether a program holding a user's kernel carries the same-bits contract (only if the kernel passes the cross-vendor check). NOT STARTED: waits for Andrew's word on the scope, and for the Fable lane's files (src/usermodel, src/autograd).

### Physical modeling investments (Andrew, 2027-01-02: "i think we should add this as part of plan maybe?"; his table verbatim, then the orchestrator's reading)

| Investment | Priority | Distance from existing work |
|---|---|---|
| Unified physical parameter estimation by name | Extremely high | Close |
| Automatic parameter identifiability diagnostics | Extremely high | Close |
| User-defined material and constitutive laws | Extremely high | Close to moderate |
| Automatic native derivatives of local physics formulas | Extremely high | Close to moderate |
| Physical conservation and dimensional diagnostics | Extremely high | Close |
| Full FP64 scientific differentiation | Extremely high | In flight |
| Differentiable adaptive mesh refinement | High | Moderate to substantial |
| Optimal experimental design for physical models | High | Moderate |
| Learning missing physics under conservation constraints | High | Moderate |

The orchestrator's reading (not Andrew's words; everything named is written and merged, none of it run):
- Estimation by name: the pieces exist apart (`integrate.EquationSystem` names states and parameters; `integrate.multiple_shooting`, `optimize.least_squares`, `statespace.four_d_var` estimate by position). Missing: one call that fits a compiled model's parameters by their names with bounds, fixed values and units. Lane w1468: WRITTEN 2027-01-02, not generated, not compiled, not run: `EquationModel.fit`, `identifiability`, `design` and `to_program(free=, fixed=, observed=)` (`src/equations/named.mojo`, `estimate.mojo`; docs/families/equations.md "By name"). Audited (w1468a): a fit by either estimator has its gradient, and multiple shooting reads observations on a GPU where they lie.
- Identifiability: `sensitivity.identifiability`, `profile_likelihood`, `fisher_information` exist (lanes S1, S1a). Missing: run by name on a compiled model, and as an automatic report after a fit. Lane w1468 (same files).
- Constitutive laws and derivatives of local formulas: `fem`'s weak forms are programs of u, grad u and the test function, with `assemble_jacobian` derived from the program (lanes S12, S12a); second derivatives are in lane w1463. Missing: a named law (stress from strain, flux from gradient) declared once and used by fem, mechanics and coupling. After w1463.
- Conservation and dimensional diagnostics: dimensions of an equation are checked (`src/equations/units.mojo`). Lane w1469, written, not compiled: `EquationSystem.dimensions`, `conserve`, `conserved`, `compile(conserved=True)` and `integrate.invariant_drift` for every solver's answer (docs/families/invariants.md).
- Float64 differentiation: lanes w1463 to w1467.
- Differentiable refinement (CORRECTED 2027-01-02: the earlier line here said the gradient through a marked refinement did not exist; that was the orchestrator's unchecked reading and it was wrong). Two capabilities: (1) the geometry of an already selected refinement, marked or uniform: the gradient goes through the new vertices by the edges that were cut (`src/fem/refine.mojo`, `refine_cells.mojo`; the generated Taylor test `identity.property.taylor.fem-refined-points`, arm `s12-middle-rule-whole`): EXISTS; (2) the decision of which cells are refined: a discrete choice, a separate mathematical problem. Andrew, 2027-01-02: "finish differentiable adaptive refinement": lane w1484 (inventory first; complete (1) on every cell type and width with marked refinement stated in tests; for (2): the gradient with the marking held, the gradient of the error estimate, and a reported margin to the next change of the marking). Lane w1484, written, not compiled, not run: all of it (`fem.estimate_error_vjp`, `fem.points_vjp`, `mark_cells(return_margin=)`, docs/families/fem.md "Gradients through an adaptive computation"); the runs of `~/mojolearn-evidence/w1484/needs.txt`. A smoothed or randomized marking is another method and Andrew's to choose (`~/mojolearn-evidence/w1484/for_andrew.txt`).
- Experimental design: `sensitivity.design.optimality`, `select`, `expected_information_gain` exist (lanes S4, S4a), by position. By name on a compiled model: lane w1468's follow-up.
- Missing physics under conservation: `integrate.universal_equation` / `universal_fit`, `mechanics.HamiltonianNN` and `LagrangianNN` exist. A learned term constrained to conserve a stated quantity (for example a flux form, a skew-symmetric form) does not. After w1469.

### Algorithms as composable programs (data), before the release (Andrew, 2027-01-02)

Andrew: "now i want to do this refactor to do things as data... should reduce our verification surface a lot right? we won't need to verify things composed as data RIGHT? ... i want to do more before the release do what is good prerelease because verification is costly."

The orchestrator's reading (not Andrew's words):
- What inheriting identity needs: the primitives a program uses are verified on every vendor; every pass that rewrites a program preserves bits or changes them identically on every vendor; a test that composes primitives at random to a stated depth compares digests across columns and can fail. Then a function that is a program needs no per-vendor identity run of its own. It still needs a correctness test that the program is the right mathematics, on one column (the CPU).
- Order: (1) lane w1470, the inventory: `docs/plans/PROGRAMS_AS_DATA.md` (primitives, passes, what is already data, hand kernels with and without a recorded win, the conversion order, what verification becomes); (2) the random-composition test in verify and the schema mark from which the generator derives "identity inherited"; (3) conversion lanes, one per family, disjoint files, families with no recorded win first ("When a removal needs a measurement", narrowed the same day: they move on reasoning); (4) kernels with a recorded win stay as operations a program calls.
- Not yet true and not assumed: that the evaluator's speed equals the hand kernels' for the converted families (none has been run), and that every pass is bit-preserving (section 2 of the inventory decides).
- DECIDED (Andrew, 2027-01-02, after the inventory): "we should add to plan that we should do this for everything we can ... please proceed maybe even make a rule in agents.md". The rule is AGENTS.md "Algorithms are composable programs wherever they can be". The inventory (`docs/plans/PROGRAMS_AS_DATA.md`, lane w1470, merged) says what can convert today: seven groups, at most 2,004 of 30,803 verify tests (6.5 %), 3,423 (11.1 %) with the later distributions; everything else needs primitives the evaluator lacks, so "everything we can" is a standing direction that grows with the primitive set, not one wave. Lanes, in the inventory's order: lane 0 (w1474: the runner that lets a library function's body be a stored program, the seven missing primitives, ONE compiled evaluator where 24 families compile their own copy); the composition tests and the mark (w1473); then 1 windows and temperature, 4 quaternions and frames, 5 elementary special functions, 6 option prices; then 2 and 3 the distributions (their fits and draws must run the programs before a Mojo body goes); later the 40 distributions over special functions. Open: the evaluator's speed against the kernels it replaces is unmeasured; seconds of verify by family are to be recorded at this wave's first verify run.

### Parking the scientific breadth: WITHDRAWN the same night (Andrew, 2027-01-02). Nothing is parked; what follows is the record of the discussion

Andrew: "is anything in our plan that maybe is scope creep we should not be doing? things that replicate julia too much ..."; then: "maybe we should park all of it ... and not include? ... if we don't want it and it is creep it is creep no? it wasn't that hard to add and could be added back later ... let whatever we have doing this work now finish up and park"; then: "and also stop calling more subagents in this direction".
- In force now: NO NEW LANE in these areas; the lanes running finish. Not started and not to be started: user-defined constitutive laws, differentiable marked refinement, learned physics under conservation, user-kernel differentiation, further float64 or feature passes over the candidates below.
- The orchestrator's proposal (awaiting Andrew's yes or edits; removing a capability from a release is his decision): park BY EXCLUSION (source stays; the family leaves the unit map, the tables, the docs and the verify table: not compiled, not exposed, not verified) with branch `park/sciml-breadth` at the full state. Candidates: equation systems / components / units / index reduction (and the by-name estimation and conservation diagnostics that sit on them); continuation; the coupling framework; the reaction-network front end; fluids beyond the 2-D periodic solver and reaction-diffusion; finite-element breadth (discontinuous, mixed, surfaces, curved, mesh files, marked refinement). Staying: sparse stiff solvers, method of lines, adjoints, sensitivities, float64, multiple shooting, hybrid systems, universal equations, ensemble Kalman and 4D-Var, operator inference, neural operators, Hamiltonian networks, fem forms and assembly, programs as data.
- Lane w1476 (reads only): `docs/plans/PARKING_MAP.md`: what each candidate owns, what kept code imports from it, the order, what is saved. Then, on Andrew's word on the list: one exclusion lane and its audit, before the optimized compile.

- WITHDRAWN (Andrew, 2027-01-02, later): "maybe we should just keep everything we have written... and go forward with [algorithms as data] .... do that and whatever else we have in the plan? since we wrote it... and verify everything... still do the verify... especially if composable and we only need to verify pieces no? maybe that is best?" So: NOTHING IS PARKED OR EXCLUDED; every family written stays in the release; "no new lane in this direction" is lifted, and the items of "Physical modeling investments" that were not started (a named constitutive law, the gradient through a marked refinement, a learned term under a conservation constraint, a user's kernel with its derivative) are open work again, after the wave compiles. The candidates measured about 19,000 to 29,000 lines of 3.45 million (under 1 %). `docs/plans/PARKING_MAP.md` (lane w1476), if it lands, is a reference on what depends on what, not a plan.
- VERIFICATION FOR 0.9.2 (the orchestrator's reading of "verify everything ... still do the verify"): this release verifies EVERY function on every column, those marked `"composed"` included; that run is the evidence that a composed function's digest matches on every vendor as the mark predicts. Recording a marked function's vendor columns as inherited without running them starts only after that evidence exists and Andrew says so.

### Jan 2, 2027 (morning): Andrew's direction on residency, data and verification, and the lanes

Andrew: "make sure we have gpu residency that is very important. make sure we implement as much refactor as much as we can as data and then maybe drop the verification for those algos if bitwise identity is inherited... we should only check for components i think and not end to end if we don't have to. do we check for bitwise identity with our autodiff mathetmcial graphical optimization. is there a way to check that in its generalizable form? then we can check that once and only once no? and maybe ship that in our verify suite? ... i want to be comprehensive in the release tho."
- GPU residency: lane w1486 (every row of `~/mojolearn-evidence/w1151/still_host.tsv`, which this section un-defers from "After 0.9.2", and lane w1452's leftovers) and lane w1487 (everything this wave added). The bar: a call given device arrays moves no array data through host memory.
- The general identity check: lane w1485: every primitive, every rewrite pattern and every derivative rule enumerated by generator, one test each, a coverage check that fails when a rule has no test; the induction written in `docs/plans/COMPOSED_IDENTITY.md`; shipped in verify; keyed so it reruns only when those files change. It also lists the derivative rules that call a hand kernel (they cannot inherit).
- Verification: AGENTS.md "Algorithms are composable programs wherever they can be" now says: components first on each vendor, then marked functions are inherited there; any component failure on a vendor and nothing is inherited there. (This replaces the earlier same-day sentence "for 0.9.2 every function is verified on every column".)
- As data: conversion lanes w1480 (windows: 19 converted, 12 change bits, 6 stay kernels), w1481 (quaternions and frames), w1482 (elementary special functions), w1483 (option prices: 7 converted, bits kept); then the two ranges of distributions. The machine-learning and neural-network kernels are LEFT AS THEY ARE until the paper's peer review passes (Andrew, same morning: "maybe just leave it for now until we pass peer review"): the paper's evidence is their per-algorithm identity.
- Structural identifiability (Andrew's table, verbatim in `~/mojolearn-evidence/briefs-20261228pm/_identifiability_0102.md`): lane w1489 (scaling symmetries, identifiable combinations, redundant parameters, automatic reparameterization, multiple experiments, recommended measurements) and lane w1490 (symbolic local identifiability for supported ODEs; global identifiability for supported rational systems).
- Differentiable adaptive refinement: lane w1484 (see the corrected line above).
