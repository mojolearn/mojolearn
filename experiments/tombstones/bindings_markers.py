# experiments/tombstones/bindings_markers.py -- NEVER RUN: comments only.
# The inline tombstone markers of bindings/ (the old Python package bindings/mojolearn/ and its Python doors
# bindings/*.mojo, with their build scripts), deleted by lane old-python-core round 3 (2026-12-08). Inline
# tombstones are a permanent record (AGENTS.md "Deleting an experiment"), so every marker block (the TOMBSTONE
# line and the comment lines continuing it, as tools/tests/test_tombstones_preserved.py reads them) is kept here
# verbatim, under the path it lived in.
# bindings/ deleted by lane old-python-core in the commit whose parent is 216b2387dc ("old-python-core r3 DEL: delete
# bindings/"); code recoverable at 216b2387dc (git show 216b2387dc:<path>).

# ---- from bindings/_mojolearn.mojo
# TOMBSTONE: the base binding transpose_f32 / cast_colmajor_f64_to_f32 exports deleted 2026-11-23 on lane/sab-host-missed-cls (no product caller); code recoverable at 4519097d38.
# TOMBSTONE: the base binding nonzero_f64_count / nonzero_f64_fill by-name exports deleted 2026-11-23 on lane/sab-host-missed-cls (no product
# caller: SpectralClustering takes the typed spectral_preparation_native_api_v1); code recoverable at 4519097d38.
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: LABELS_NATIVE_API_V1_V2 registrations deleted 2026-11-12 by round2-fixes-2; code recoverable at 8c8e62f56b. Restore: git apply experiments/removed/LABELS_NATIVE_API_V1_V2.patch
# TOMBSTONE: encode_labels_* exports (their Mojo bodies stay live), lr_schedule_exact_block, next_combination_i64 (dead native entries: no live caller) deleted 2026-10-26 by e9a91ed29; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_core.patch
        # lane/python-hotpath (2026-09-17, DEVIATIONS 3100-3104): the helpers of
        # bindings/hotpath_helpers.mojo that stand in for per-row Python.
        # The base helper table (core/base_entry_table.mojo) serves check_indices_i64,
# TOMBSTONE: encode_labels_* exports (their Mojo bodies stay live), lr_schedule_exact_block, next_combination_i64 (dead native entries: no live caller) deleted 2026-10-26 by e9a91ed29; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_core.patch
# TOMBSTONE: adam_hyper_f64 (dead native entry: no live caller) deleted 2026-10-26 by ce303e2d1; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/adam_hyper_f64.patch
# TOMBSTONE: strat_fold_assign_i32 export (dead export: no caller since lane vdf-scope-split moved the splitters to the stored-code MH_STRAT_FOLD_ASSIGN_RES) deleted 2026-11-24 by lane vdf2-native; code recoverable at 2da8727c02.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/dead_export_strat_fold_assign_i32.patch; record in docs/TOMBSTONES.md.
        # bincount2_i32 (StratifiedGroupKFold's former group x class table) deleted 2026-11-24 by lane vdf-tail-b:
        # no caller since lane vdf-scope-split2 (MH_GROUP_CLASS_COUNTS_RES of the model-selection helper table).
# TOMBSTONE: lr_schedule_exact, lr_schedule_at (and bindings/lr_table_helpers_door.mojo) (dead native entries: their last callers were deleted tools) deleted 2026-11-25 by 83e95962da; code recoverable at 83e95962da^.
# TOMBSTONE: encode_labels_* exports (their Mojo bodies stay live), lr_schedule_exact_block, next_combination_i64 (dead native entries: no live caller) deleted 2026-10-26 by e9a91ed29; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_core.patch
# TOMBSTONE: lr_schedule_fill (dead native entry: no live caller) deleted 2026-10-26 by a98f13f57; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/lr_schedule_fill.patch
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch

# ---- from bindings/_mojolearn_arima.mojo
# TOMBSTONE: MOJOLEARN_ARIMA_FAST_K3_DF_PROBE (never measured, deleted) deleted 2026-11-09 by eff59d1b88; code
# recoverable at f59d913b0b (the `_arima_k3_df_probe` export). Same commit: MOJOLEARN_ARIMA_FAST_PRODUCT_DF_TAIL and its
# `arima_product_df_count` reach counter.
# Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_K3_DF_PROBE.patch
# TOMBSTONE: MOJOLEARN_ARIMA_FAST_GROUPS_CONCURRENT / _D_CONCURRENT (DROPPED-slower) deleted 2026-10-09 on
# lane/owed-deletions-D1 (arima_d_concurrent_enabled, arima_order_search_multi); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_GROUPS_CONCURRENT.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_ARIMA_FAST_CSS_SEARCH (DROPPED-quality) and MOJOLEARN_ARIMA_FAST_STEPWISE (DROPPED-slower) deleted
# 2026-10-09 on lane/owed-deletions-D1 (arima_order_search_css / arima_order_search_stepwise); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_CSS_SEARCH.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: dead Python exports arima_fit, arima_ic_from_loglike, arima_order_batch_enabled, arima_order_search, arima_order_caps, arima_order_search_device, arima_search_reuse_enabled, arima_order_search_fit, arima_fast_search_mode, arima_ndiffs_kpss, arima_predict, arima_forecast, arima_resident_prepare, arima_resident_release, arima_predict_resident, arima_forecast_resident (no product caller: the ARIMA and AutoARIMA owners reach these kernels through the published ARIMA operations table, core/arima_entry_table.mojo; lane dw-forecast-tail) deleted 2026-11-21; code recoverable at d8f4bf534c.
        # Restore: git apply experiments/removed/dead_entries_arima_calls.patch
        # The ARIMA operations table of this image (core/arima_entry_table.mojo):
        # an estimator's route resolves it once.

# ---- from bindings/_mojolearn_arima_host.mojo
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF, MOJOLEARN_IDN_ARIMA_EVAL_WS_OFF, MOJOLEARN_IDN_ARIMA_LLONLY_OFF, MOJOLEARN_IDN_ARIMA_ORDER_BATCH_OFF, MOJOLEARN_ARIMA_ORDER_BATCH_OFF (owned here) and MOJOLEARN_IDN_ARIMA_ORDER_DEVICE_OFF, MOJOLEARN_IDN_ARIMA_IC_DEVICE_OFF (non-owner sites) old-path terms deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at 6d8c0423cf.
# Restore: git apply experiments/removed/<DEFINE>.patch (owned) or experiments/removed/<DEFINE>.expdel2-37-series.patch (non-owner); record in docs/TOMBSTONES.md.
# TOMBSTONE: dead Python exports arima_order_caps, arima_fit, arima_predict, arima_forecast (no product caller: the ARIMA and AutoARIMA owners reach these kernels through the published ARIMA operations table, core/arima_entry_table.mojo; lane dw-forecast-tail) deleted 2026-11-21; code recoverable at d8f4bf534c.
        # Restore: git apply experiments/removed/dead_entries_arima_calls.patch
        # The ARIMA operations table of this image (core/arima_entry_table.mojo).

# ---- from bindings/_mojolearn_byte_lm.mojo
# TOMBSTONE: byte_lm_context_keeper_active, byte_lm_attention_estash_gate (dead native entries: diagnostic read-backs, no package or gate reader) deleted 2026-10-26 by 9d5242f68; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_byte_lm.patch
# TOMBSTONE: byte_lm_run (dead native entry: v1 default-shape ABI, only caller tools/byte_lm_config_binding_check.py, deleted with it) deleted 2026-11-18 by lane/fx-dead-small; code recoverable at 7c1aad6561.
# Restore: git apply experiments/removed/byte_lm_run.patch
# TOMBSTONE: byte_lm_parallel_open, byte_lm_parallel_open_pooled, byte_lm_parallel_close, byte_lm_parallel_rollback, byte_lm_parallel_shard_gradient, byte_lm_parallel_apply_gradient, byte_lm_parallel_reduction_pool_available, byte_lm_parallel_fold_reset, byte_lm_parallel_shard_gradient_fold, byte_lm_parallel_fold_add (dead native entries: no caller; the parallel trainer runs through parallel_shard_call) deleted 2026-11-08 by f41ec913f2; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_entries_byte_lm_parallel.patch
# TOMBSTONE: byte_lm_launch_probe (dead native entry: tool-only launch-cost probe; byte_lm_session_launch_probe with it) deleted 2026-10-26 by be2f9a1be; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/byte_lm_launch_probe.patch
# The private byte-LM schedule descriptor table (session value, operations,
# C entry) is RUN code in training/byte_lm_door_run.mojo; the door keeps
# its capsule, factory and handle exports below.
# TOMBSTONE: byte_lm_run (dead native entry: v1 default-shape ABI, only caller tools/byte_lm_config_binding_check.py, deleted with it) deleted 2026-11-18 by lane/fx-dead-small; code recoverable at 7c1aad6561.
# TOMBSTONE: byte_lm_launch_probe (dead native entry: tool-only launch-cost probe, deleted with tools/byte_lm_launch_probe.py and its byte_lm_session_launch_probe partner) deleted 2026-10-26 by be2f9a1be; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/byte_lm_launch_probe.patch
# TOMBSTONE: byte_lm_context_keeper_active, byte_lm_attention_estash_gate (dead native entries: diagnostic read-backs, no package or gate reader) deleted 2026-10-26 by 9d5242f68; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_byte_lm.patch
        # DEVIATION 2514: the device-owned session entries.
# TOMBSTONE: byte_lm_attention_arm (dead native entries: their last callers were deleted tools) deleted 2026-11-25 by 83e95962da; code recoverable at 83e95962da^.
# TOMBSTONE: byte_lm_context_keeper_active, byte_lm_attention_estash_gate (dead native entries: diagnostic read-backs, no package or gate reader) deleted 2026-10-26 by 9d5242f68; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_byte_lm.patch
        # DEVIATION 2648: the step glue arm read-back (arm, trial).
# TOMBSTONE: byte_lm_parallel_open, _open_pooled, _close, _rollback, _shard_gradient, _apply_gradient, _reduction_pool_available, _fold_reset, _shard_gradient_fold, _fold_add (dead native entries: no caller) deleted 2026-11-08 by f41ec913f2; code recoverable at 41ffcec665.
        # Restore: git apply experiments/removed/dead_entries_byte_lm_parallel.patch

# ---- from bindings/_mojolearn_chem.mojo
# TOMBSTONE: the by-name `chem_run` export (made unnecessary: the door calls operation 0 of this image's typed table
# `chem_native_api_v1`, chem/native_entry.mojo, the same body) deleted 2026-12-04 by lane typed-core-L8 wave 4g; code
# recoverable at 4e95d4772a.
# Restore: git show 4e95d4772a:bindings/_mojolearn_chem.mojo

# ---- from bindings/_mojolearn_chem_host.mojo
# TOMBSTONE: the host image's by-name `chem_run` export (no reader: the door runs chem/run.mojo in-image with the GIL
# released, bindings/chem_door.mojo `_run`) deleted 2026-12-04 by lane typed-core-L8 wave 4g; code recoverable at
# 4e95d4772a.
# Restore: git show 4e95d4772a:bindings/_mojolearn_chem_host.mojo

# ---- from bindings/_mojolearn_core_host.mojo
# TOMBSTONE: `state_file_sha256` (lane feat-reproduce, 2026-11-20: the SHA-256 of a saved model file, the
# fitted-state hash of `estimator.receipt` / `python -m mojolearn reproduce`) deleted 2026-11-21 by lane digest with the
# receipt and reproduce feature (Andrew: a user fits and compares `model.digest_`, bindings/fitted_digest_door.mojo).
# Code recoverable at d1f505845c.
# TOMBSTONE: the core host transpose_f32 / cast_colmajor_f64_to_f32 exports deleted 2026-11-23 on lane/sab-host-missed-cls (no product caller); code recoverable at 4519097d38.
# TOMBSTONE: the core host nonzero_f64_count / nonzero_f64_fill by-name exports deleted 2026-11-23 on lane/sab-host-missed-cls (no product
# caller: SpectralClustering takes the typed spectral_preparation_native_api_v1); code recoverable at 4519097d38.
# TOMBSTONE: LABELS_NATIVE_API_V1_V2 (DELETED: no reader; the label doors admit labels_native_api_v3 only) deleted 2026-11-12 by round2-fixes-2; code recoverable at 8c8e62f56b.
# Restore: git apply experiments/removed/LABELS_NATIVE_API_V1_V2.patch
# TOMBSTONE: LABELS_NATIVE_API_V1_V2 registrations deleted 2026-11-12 by round2-fixes-2; code recoverable at 8c8e62f56b. Restore: git apply experiments/removed/LABELS_NATIVE_API_V1_V2.patch
# TOMBSTONE: encode_labels_* exports (their Mojo bodies stay live), lr_schedule_exact_block, next_combination_i64 (dead native entries: no live caller) deleted 2026-10-26 by e9a91ed29; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_core.patch
        # lane migrate-shared-labels: the shared argument-and-label entry
# TOMBSTONE: encode_labels_* exports (their Mojo bodies stay live), lr_schedule_exact_block, next_combination_i64 (dead native entries: no live caller) deleted 2026-10-26 by e9a91ed29; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_core.patch
# TOMBSTONE: adam_hyper_f64 (dead native entry: no live caller) deleted 2026-10-26 by ce303e2d1; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/adam_hyper_f64.patch
# TOMBSTONE: strat_fold_assign_i32 export (dead export: no caller since lane vdf-scope-split moved the splitters to the stored-code MH_STRAT_FOLD_ASSIGN_RES) deleted 2026-11-24 by lane vdf2-native; code recoverable at 2da8727c02.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/dead_export_strat_fold_assign_i32.patch; record in docs/TOMBSTONES.md.
        # bincount2_i32 (StratifiedGroupKFold's former group x class table) deleted 2026-11-24 by lane vdf-tail-b:
        # no caller since lane vdf-scope-split2 (MH_GROUP_CLASS_COUNTS_RES of the model-selection helper table).
# TOMBSTONE: lr_schedule_exact, lr_schedule_at (and bindings/lr_table_helpers_door.mojo) (dead native entries: their last callers were deleted tools) deleted 2026-11-25 by 83e95962da; code recoverable at 83e95962da^.
# TOMBSTONE: encode_labels_* exports (their Mojo bodies stay live), lr_schedule_exact_block, next_combination_i64 (dead native entries: no live caller) deleted 2026-10-26 by e9a91ed29; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_core.patch
# TOMBSTONE: lr_schedule_fill (dead native entry: no live caller) deleted 2026-10-26 by a98f13f57; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/lr_schedule_fill.patch

# ---- from bindings/_mojolearn_embedding.mojo
# TOMBSTONE: MOJOLEARN_IDN_EMB_SCAN_DEFERRED (DROPPED-slower) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
# Tried: the default-on deferred dY non-finite scan of the resident embedding backward (EMB_SCAN_DEFERRED, lane neural-io-2: scan and partials queued ahead of the fold, read after the one final wait). Its _OFF arm, the eager scans kept here, WON: embedding NV 2.70 -> 2.28 ms (0.84x) / AMD 2.09 -> 1.94 ms (0.92x) with _OFF (nv2 v1056 -> v1059, amd a1156 -> a1159), digest 2753e61a unchanged. The eager scans are the only path; both defines are refused.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_EMB_SCAN_DEFERRED.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: embedding_resident (dead native entry: a compiled-constant probe nothing reads; EMB_RESIDENT stays) deleted 2026-10-26 by 9aba8da70; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_embedding.patch
# TOMBSTONE: MOJOLEARN_IDN_EMB_SCAN_DEFERRED (DROPPED-slower) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
# Tried: _scan_enqueue, _refuse_scanned and _backward_dev_deferred (the deferred dY scan).
# Restore: git apply experiments/removed/MOJOLEARN_IDN_EMB_SCAN_DEFERRED.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: embedding_resident (dead native entry: a compiled-constant probe nothing reads; EMB_RESIDENT stays) deleted 2026-10-26 by 9aba8da70; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_embedding.patch
        # lane gap-neural-io: resident tensors and the device-I/O entries

# ---- from bindings/_mojolearn_estimators.mojo
# TOMBSTONE: MOJOLEARN_SCOPED_GEMM_AUDIT (never measured, deleted) deleted 2026-11-09 by 0a1dfdf971; code recoverable at
# f59d913b0b (its witnesses scoped_gemm_flags, scoped_gemm_count, scoped_gemm_metadata, and the MOJOLEARN_SOFTMAX_G2_AUDIT
# witnesses softmax_g2_state / _count / _last / _reset with bindings/softmax_g2_observe.mojo).
# Restore: git apply experiments/removed/MOJOLEARN_SCOPED_GEMM_AUDIT.patch
# TOMBSTONE: MOJOLEARN_PCA_FAST_COMPENSATED_COV (never measured, deleted) deleted 2026-11-09 by e4e58162e9; code
# recoverable at f59d913b0b (its reach counter export pca_compensated_cov_count).
# Restore: git apply experiments/removed/MOJOLEARN_PCA_FAST_COMPENSATED_COV.patch
# TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_estimators.patch
# TOMBSTONE: MOJOLEARN_OLS_FAST_DEVICE_CENTER (DROPPED-semantics) deleted 2026-10-03 by dd83da010; code recoverable at dd83da010^.
# Restore: git apply experiments/removed/MOJOLEARN_OLS_FAST_DEVICE_CENTER.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C02_LINEAR_PAIR (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at d61f68e1ea.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C02_LINEAR_PAIR.expdel2-01-base.patch
# TOMBSTONE: MOJOLEARN_CLASSICAL_LINEAR_GRAM_SOLVE_OFF (old path; the Gram solve is the recorded winner, EXP:2015) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 501c279651.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_LINEAR_GRAM_SOLVE_OFF.expdel2-01-base.patch
# TOMBSTONE: MOJOLEARN_RIDGE_RESIDENT_OFF (old path of the FAST Apple resident Ridge fit, EXP:247 KEPT; NVIDIA/AMD never owed: FAST is Apple only) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 76bf633f92.
# Restore: git apply experiments/removed/MOJOLEARN_RIDGE_RESIDENT_OFF.expdel2-01-base.patch
# TOMBSTONE: ridge_fit_multi / ridge_predict_multi Python exports (no live caller: MultiOutputRegressor's
# one-program ridge reaches glm/linear_multi_device.mojo through the ridge multi table) deleted
# 2026-11-11 by lane calltable-base-helpers; code recoverable at 17b0a91b04.
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_estimators.patch
        # Lane binding-split-2 (2026-11-28): dbscan_fit, dbscan_fit_core, dbscan_core_arrays, the four
        # labeled_reference entries, the five kde entries, kde_native_api_v1, dbscan_native_api_v1 and the
        # DBSCAN and AgglomerativeClustering member publications moved with their bodies to
# TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_estimators.patch
        # Lane binding-split-2 (2026-11-28): pca_fit, pca_fit_full, pca_transform, pca_whiten_transform,
        # pca_whiten_inverse_transform, tsvd_fit, tsvd_transform, tsvd_explained, tsvd_fit_explained,
        # inverse_transform, the _TsvdResidentLease type and its four resident entries, pca_fit_owned,
# TOMBSTONE: dead Python exports linear_gram_fit, linear_gram_solve_default, lm_classical_stats, lm_col_sums_pair, lm_intercept, lm_ols_prep, ols_fit_resident, ols_normal_eq_default, ols_predict_wide, ridge_fit_resident (no caller: the linear owner reaches these routes through the published native entry table, core/linear_entry_table.mojo; their last retention, the classical connection cells, went with lane pilot-ridge-device) deleted 2026-11-20 by lane pilot-ridge-device; code recoverable at 7051aa1897.
        # Restore: git apply experiments/removed/dead_entries_estimators_linear_cells.patch
# TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_estimators.patch
# TOMBSTONE: ridge_fit_multi / ridge_predict_multi registrations deleted 2026-11-11 by lane
        # calltable-base-helpers (see above); code recoverable at 17b0a91b04.
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch

# ---- from bindings/_mojolearn_estimators_host.mojo
# TOMBSTONE: MOJOLEARN_CLASSICAL_C02_LINEAR_PAIR (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at d61f68e1ea.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C02_LINEAR_PAIR.expdel2-01-base.patch
# TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_estimators.patch
# TOMBSTONE: MOJOLEARN_CLASSICAL_LINEAR_GRAM_SOLVE_OFF (old path; the Gram solve is the recorded winner, EXP:2015) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 501c279651.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_LINEAR_GRAM_SOLVE_OFF.expdel2-01-base.patch
# TOMBSTONE: dead Python exports linear_gram_fit, linear_gram_solve_default, lm_classical_stats, lm_col_sums_pair, lm_intercept, lm_ols_prep, ols_predict_wide (no caller: the linear owner reaches these routes through the published native entry table, core/linear_entry_table.mojo; their last retention, the classical connection cells, went with lane pilot-ridge-device) deleted 2026-11-20 by lane pilot-ridge-device; code recoverable at 7051aa1897.
        # Restore: git apply experiments/removed/dead_entries_estimators_linear_cells.patch
# TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_estimators.patch
# TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_estimators.patch

# ---- from bindings/_mojolearn_forecast_host.mojo
# TOMBSTONE: hdbscan_host_predict_sabotage and the host tsa_vendor aliases (dead native entries: the host loader reads <prefix>_sabotage / <prefix>_vendor) deleted 2026-10-26 by 2013bdd1e; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_host_aliases.patch
# TOMBSTONE: dead Python exports arima_predict, arima_forecast (no product caller: the ARIMA and AutoARIMA owners reach these kernels through the published ARIMA operations table, core/arima_entry_table.mojo; lane dw-forecast-tail) deleted 2026-11-21; code recoverable at d8f4bf534c.
        # Restore: git apply experiments/removed/dead_entries_arima_calls.patch
# TOMBSTONE: hdbscan_host_predict_sabotage and the host tsa_vendor aliases (dead native entries: the host loader reads <prefix>_sabotage / <prefix>_vendor) deleted 2026-10-26 by 2013bdd1e; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_host_aliases.patch
# TOMBSTONE: dead Python exports holtwinters_forecast, holtwinters_predict (no product caller: the ExponentialSmoothing owner reaches these kernels through the published Holt-Winters operations table, core/tsa_entry_table.mojo; lane dw-forecast-tail) deleted 2026-11-21; code recoverable at 8e1fedd052.
        # Restore: git apply experiments/removed/dead_entries_tsa_hw_calls.patch
        # The KPSS stationarity test (lane/expose-inference-surface,
        # 2026-09-16). It trains no model, so it belongs on the shipped side;
        # the `_mojolearn_tsa` route reaches it here when the reference
# TOMBSTONE: dead Python exports kpss_test, select_d (no product caller: the stationarity functions and AutoARIMA's search reach these kernels through the published tsa operations table, core/tsa_entry_table.mojo TSA_OP_KPSS_TEST / TSA_OP_SELECT_D; lane dw-forecast-tail) deleted 2026-11-21; code recoverable at 038b12431e.
        # Restore: git apply experiments/removed/dead_entries_tsa_kpss_calls.patch
        # The Holt-Winters operations table of this inference image
        # (core/tsa_entry_table.mojo, family TSA_TABLE_FORECAST): the explicit
        # host class's route resolves it once per estimator.

# ---- from bindings/_mojolearn_forest_host.mojo
# TOMBSTONE: forest_host_gbdt_sigmoid (dead native entry: no live caller; ensemble.py calls forest_host_gbdt_sigmoid_pair) deleted 2026-10-26 by 65616e765; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/forest_host_gbdt_sigmoid.patch
# TOMBSTONE: forest_host_gbdt_sigmoid (dead native entry: no live caller) deleted 2026-10-26 by 65616e765; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/forest_host_gbdt_sigmoid.patch

# ---- from bindings/_mojolearn_gbdt.mojo
# TOMBSTONE: gbdt_sigmoid_pair, gbdt_predict, gbdt_predict_multi, gbdt_resident_predict, gbdt_resident_binary_classes (Python entries of this image: no caller left, the GBDT door calls the typed operations XG_BINARY, XG_SIGMOID_PAIR, XG_PREDICT, XG_PREDICT_MULTI, XG_RESIDENT_PREDICT of this image's native entry; kernels unchanged) deleted 2026-11-21 by lane/dw-trees-boost; code recoverable at 5544c66aae.
# Restore: git apply experiments/removed/dead_entries_gbdt_predict_calls.patch
# TOMBSTONE: gbdt_sigmoid (dead native entry: no live caller; every tier's link runs gbdt_sigmoid_pair) deleted 2026-10-26 by 7c1201602; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/gbdt_sigmoid.patch
# TOMBSTONE: MOJOLEARN_GBDT_QUANT_DEVICE (EXP:1303 NEUTRAL; prerequisite of a never-run Apple FAST card) deleted 2026-11-15 by lane/expdel2-38-trees; code recoverable at 52922acecb.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_QUANT_DEVICE.expdel2-38-trees.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: gbdt_fit_ordered_rmse, gbdt_fit_two_level_feature_freq (Python entries of this image: no caller left, the GBDT door calls the typed operations XG_ORDERED_FIT, XG_FEATURE_FREQ_FIT of this image's native entry; fits unchanged) deleted 2026-11-21 by lane/dw-trees-boost; code recoverable at 9c65b76827.
# Restore: git apply experiments/removed/dead_entries_gbdt_text_fit_calls.patch
# TOMBSTONE: gbdt_parallel_available, pointwise_parallel_available (dead native entries: constant probes no driver reads) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: gbdt_sigmoid (dead native entry: no live caller) deleted 2026-10-26 by 7c1201602; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/gbdt_sigmoid.patch
        # DEVIATION 2980: the device-resident parsed model (predict is the
        # typed XG_RESIDENT_PREDICT; release stays a Python entry because
        # the lifetime owner `TreesResident` holds a Python callable)
# TOMBSTONE: gbdt_parallel_available, pointwise_parallel_available (dead native entries: constant probes no driver reads) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_trees.patch

# ---- from bindings/_mojolearn_gbdt_host.mojo
# TOMBSTONE: gbdt_predict, gbdt_predict_multi, gbdt_sigmoid_pair, gbdt_binary_probabilities, gbdt_binary_classes (Python entries of this image: no caller left, the GBDT door calls the typed operations XG_PREDICT, XG_PREDICT_MULTI, XG_SIGMOID_PAIR, XG_BINARY of this image's native entry; host walks unchanged) deleted 2026-11-21 by lane/dw-trees-boost; code recoverable at 5544c66aae.
# Restore: git apply experiments/removed/dead_entries_gbdt_predict_calls.patch
# TOMBSTONE: gbdt_fit_ordered_rmse, gbdt_fit_two_level_feature_freq (Python entries of this image: no caller left, the GBDT door calls the typed operations XG_ORDERED_FIT, XG_FEATURE_FREQ_FIT of this image's native entry; host fits unchanged) deleted 2026-11-21 by lane/dw-trees-boost; code recoverable at 9c65b76827.
# Restore: git apply experiments/removed/dead_entries_gbdt_text_fit_calls.patch
# TOMBSTONE: gbdt_sigmoid (dead native entry: no live caller) deleted 2026-10-26 by 7c1201602; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/gbdt_sigmoid.patch
# TOMBSTONE: gbdt_sigmoid (dead native entry: no live caller) deleted 2026-10-26 by 7c1201602; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/gbdt_sigmoid.patch

# ---- from bindings/_mojolearn_geostat.mojo
# TOMBSTONE: the by-name `x_geostat_run` export (made unnecessary: the door calls operation 0 of this image's typed
# table `x_geostat_native_api_v1`, geostat/native_entry.mojo, the same body) deleted 2026-12-04 by lane typed-core-L8
# wave 4g; code recoverable at 178e7c24d6.
# Restore: git show 178e7c24d6:bindings/_mojolearn_geostat.mojo

# ---- from bindings/_mojolearn_geostat_host.mojo
# TOMBSTONE: the host image's by-name `x_geostat_run` export (no reader: the door runs geostat/run.mojo `run_host`
# in-image with the GIL released, bindings/geostat_door.mojo `_run`; the GPU image is the one `_gpu_image` connects)
# deleted 2026-12-04 by lane typed-core-L8 wave 4g; code recoverable at 178e7c24d6.
# Restore: git show 178e7c24d6:bindings/_mojolearn_geostat_host.mojo

# ---- from bindings/_mojolearn_gp.mojo
# TOMBSTONE: MOJOLEARN_LU_FAST_SHARED_SUB (never measured, deleted) deleted 2026-11-09 by 0a1dfdf971; code recoverable at
# f59d913b0b (its reach counter gp_shared_sub_count, with MOJOLEARN_CHOL_FAST_SHARED_SUB).
# Restore: git apply experiments/removed/MOJOLEARN_SCOPED_GEMM_AUDIT.patch
# Restored 2026-11-09 by lane r1-restore-measured-winners: the reach counter alone, for MOJOLEARN_CHOL_FAST_SHARED_SUB
# (cholesky/checks/fast_trsm.mojo); the LU define stays deleted.
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: the by-name Cholesky entries `cholesky_profile_jitter` / `cholesky_factor` / `cholesky_solve` (made unnecessary: the door calls GP_CHOL_* of the GP table, gaussian_process/gp_native_device.mojo) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 59c9326b88.
# Restore: git show 59c9326b88:bindings/_mojolearn_gp.mojo
# TOMBSTONE: MOJOLEARN_IDN_GPC_OVR_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 5ebe54b4f8.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GPC_OVR_OFF.expdel2-01-base.patch
# ===========================================================================
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: gp_log64 (dead native entry: no live caller) deleted 2026-10-26 by c8e73e3a4; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/gp_log64.patch
# TOMBSTONE: gp_resident_lease, gpc_predict_all_resident (dead Python-visible entries: the GP doors call the native functions directly) deleted 2026-11-25 by 03da17c7ba; code recoverable at 03da17c7ba^.
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
        # The owner identity needs the finalized type object (Mojo 1.2 creates
        # it in finalize(); see bindings/native_owner_registry.mojo).

# ---- from bindings/_mojolearn_gp_host.mojo
# TOMBSTONE: the by-name Cholesky entries `cholesky_profile_jitter` / `cholesky_factor` / `cholesky_solve` (made unnecessary: the door calls GP_CHOL_* of the GP table, gaussian_process/gp_native_host.mojo) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 59c9326b88.
# Restore: git show 59c9326b88:bindings/_mojolearn_gp_host.mojo
# TOMBSTONE: gp_log64 (dead native entry: no live caller) deleted 2026-10-26 by c8e73e3a4; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/gp_log64.patch

# ---- from bindings/_mojolearn_hdbscan.mojo
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch

# ---- from bindings/_mojolearn_hdbscan_host.mojo
# TOMBSTONE: hdbscan_host_predict_sabotage and the host tsa_vendor aliases (dead native entries: the host loader reads <prefix>_sabotage / <prefix>_vendor) deleted 2026-10-26 by 2013bdd1e; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_host_aliases.patch
# TOMBSTONE: hdbscan_host_predict_sabotage and the host tsa_vendor aliases (dead native entries: the host loader reads <prefix>_sabotage / <prefix>_vendor) deleted 2026-10-26 by 2013bdd1e; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_host_aliases.patch

# ---- from bindings/_mojolearn_iforest.mojo
# TOMBSTONE: iforest_run (the Python-argument binding; both IsolationForest doors and the host doors now call the native iforest entry, core/iforest_entry.mojo) deleted 2026-11-21 by lane/ma-pub-trees; code recoverable at b7d83c52a9.
# TOMBSTONE: iforest_forest_export, iforest_forest_run (the Python-argument bindings; save, pickle and a loaded model's scores now call IF_OP_EXPORT / IF_OP_FOREST_RUN of the native iforest entry, core/iforest_entry.mojo) deleted 2026-11-21 by lane/ma-pub-trees round 4; code recoverable at 0b76d181f1.

# ---- from bindings/_mojolearn_iforest_host.mojo
# TOMBSTONE: iforest_run (the Python-argument binding; the IsolationForest doors now call the native iforest entry, core/iforest_entry.mojo) deleted 2026-11-21 by lane/ma-pub-trees; code recoverable at b7d83c52a9.
# TOMBSTONE: iforest_forest_export, iforest_forest_run (the Python-argument bindings; save, pickle and a loaded model's CPU scores now call IF_OP_EXPORT / IF_OP_FOREST_RUN of the native iforest entry, core/iforest_entry.mojo) deleted 2026-11-21 by lane/ma-pub-trees round 4; code recoverable at 0b76d181f1.

# ---- from bindings/_mojolearn_ivf.mojo
# TOMBSTONE: ivf_flat_build_and_search (dead native entry: the retired one-call door; IVFIndex fits and searches through ivf_flat_build / ivf_flat_search) deleted 2026-10-26 by e760c256b; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_ivf.patch
# TOMBSTONE: ivf_flat_index_search (Python export of the resident IVF-Flat search; its body is operation
# IVF_OP_INDEX_SEARCH of the IVF-Flat operations table, core/ivf_entry_table.mojo, and its three callers, the
# IVFIndex search door, the shard worker and the query route capture, call that table) deleted 2026-11-21 by lane
# dw-neighbors; no caller left (tools/native_caller_audit.py); code recoverable at b647d4eee1.
# TOMBSTONE: MOJOLEARN_IVF_FAST_BALANCED_TASKS (never measured, deleted) deleted 2026-11-09 by 0c3399062b; code
        # recoverable at f59d913b0b (with its MOJOLEARN_IVF_FAST_BALANCED_AUDIT export ivf_fast_balanced_hits).
        # Restore: git apply experiments/removed/MOJOLEARN_IVF_FAST_BALANCED_TASKS.patch
# TOMBSTONE: ivf_flat_build_and_search (dead native entry: the retired one-call door; IVFIndex fits and searches through ivf_flat_build / ivf_flat_search) deleted 2026-10-26 by e760c256b; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_ivf.patch

# ---- from bindings/_mojolearn_ivf_host.mojo
# TOMBSTONE: ivf_flat_build_and_search (dead native entry: the retired one-call door; IVFIndex fits and searches through ivf_flat_build / ivf_flat_search) deleted 2026-10-26 by e760c256b; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_ivf.patch
# TOMBSTONE: ivf_flat_build_and_search (dead native entry: the retired one-call door; IVFIndex fits and searches through ivf_flat_build / ivf_flat_search) deleted 2026-10-26 by e760c256b; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_ivf.patch

# ---- from bindings/_mojolearn_kernel_methods.mojo
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: MOJOLEARN_IDN_KRR_PTR_IN_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-19-kernel; code recoverable at 25dea25b3b.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_KRR_PTR_IN_OFF.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/_mojolearn_linalg.mojo
# TOMBSTONE: the by-name `eigh` export (no reader: linalg.eigh runs through the x_decomp kit) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 1fc2ef7b1f.
# Restore: git show 1fc2ef7b1f:bindings/_mojolearn_linalg.mojo

# ---- from bindings/_mojolearn_linalg_host.mojo
# TOMBSTONE: the by-name Cholesky entries `cholesky_profile_jitter` / `cholesky_factor` / `cholesky_solve` (made unnecessary: the door calls LIN_OP_CHOL_* of the linalg table, gemm/host/linalg_dispatch.mojo) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 59c9326b88.
# Restore: git show 59c9326b88:bindings/_mojolearn_linalg_host.mojo
# TOMBSTONE: the by-name `eigh` export (no reader: linalg.eigh runs through the x_decomp kit) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 1fc2ef7b1f.
# Restore: git show 1fc2ef7b1f:bindings/_mojolearn_linalg_host.mojo

# ---- from bindings/_mojolearn_mamba.mojo
# TOMBSTONE: MOJOLEARN_IDN_M1_SCAN=1 (NN34 affine_prefix: profile/state/branches in this file; LOSER avg 2.30x mamba1-forward) deleted 2026-10-11 by 291629888; code recoverable at 291629888^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M1_SCAN_1.patch
# TOMBSTONE: MOJOLEARN_AUTOGRAD_MAMBA3_OFF (the hand Mamba-3 prefill backward walk; superseded by the tape) deleted 2026-10-19 by bc0a9a24e; code recoverable at ba37327dc^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_MAMBA3_OFF.patch
# TOMBSTONE: MOJOLEARN_AUTOGRAD_MAMBA_OFF (hand Mamba-1/2 prefill backward glue, superseded by the tape) deleted 2026-10-19 by 47582a7fb; code recoverable at 47582a7fb^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_MAMBA_OFF.patch
# TOMBSTONE: mamba2_workspace_api_v1 (the Mamba-2 public-step workspace descriptor) (moved onto the block step op, lane x5-mamba-on-executor) deleted 2026-11-09 by 08332f3665; code recoverable at 25e5650c14.
# Restore: git apply experiments/removed/X5_MAMBA_PER_CALL_BODIES.patch
# TOMBSTONE: mamba1_session_info, mamba1_forward_fresh, mamba2_forward_fresh (dead native entries: no live caller) deleted 2026-10-26 by 391118b63; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_mamba.patch
# TOMBSTONE: MOJOLEARN_NN40_OWNED_WEIGHTS (leftover: the Python entries mamba3_owned_weights_enabled, mamba3_prefill_session_install_weights, mamba3_prefill_session_backward_owned) deleted 2026-11-25 by lane/owned-weights-deletion; code recoverable at 097a876282.
# TOMBSTONE: mamba1_session_info, mamba1_forward_fresh, mamba2_forward_fresh (dead native entries: no live caller) deleted 2026-10-26 by 391118b63; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_mamba.patch
# TOMBSTONE: MOJOLEARN_MAMBA3_LEGACY_FRESH_PREFILL (old path: no fresh-prefill entries; no A/B recorded for it) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 7d80876e08.
        # Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_LEGACY_FRESH_PREFILL.patch

# ---- from bindings/_mojolearn_mamba_host.mojo
# TOMBSTONE: MOJOLEARN_IDN_M1_SCAN=1 (NN34 affine_prefix: profile/state/branches in this file; LOSER avg 2.30x mamba1-forward) deleted 2026-10-11 by 291629888; code recoverable at 291629888^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M1_SCAN_1.patch
# TOMBSTONE: MOJOLEARN_NN40_OWNED_WEIGHTS (leftover: mamba3_owned_weights_enabled and the owned B-arm entries mamba3_prefill_session_install_weights / mamba3_prefill_session_backward_owned) deleted 2026-11-25 by lane/owned-weights-deletion; code recoverable at 097a876282.

# ---- from bindings/_mojolearn_metrics.mojo
# TOMBSTONE: the by-name `entropy` export (made unnecessary: the door calls CLUSTER_OP_ENTROPY of the cluster table, metrics/cluster_entry_device.mojo) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 718b093a26.
# Restore: git show 718b093a26:bindings/_mojolearn_metrics.mojo
# TOMBSTONE: the by-name `mean_squared_error` / `mean_absolute_error` / `root_mean_squared_error` exports (made unnecessary: the regression door calls MR_MSE / MR_MAE / MR_RMSE of the typed table core/metrics_entry_table.mojo, the same bodies) deleted 2026-12-04 by lane typed-core-L8 wave 4g; code recoverable at 3dba47ffce.
# Restore: git show 3dba47ffce:bindings/_mojolearn_metrics.mojo
# TOMBSTONE: the by-name `roc_auc_score` / `precision_recall_curve` exports (made unnecessary: the ranking door calls CLUSTER_OP_ROC_AUC / CLUSTER_OP_PR_CURVE of the label table) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 1a58f2b4b4.
# Restore: git show 1a58f2b4b4:bindings/_mojolearn_metrics.mojo
# TOMBSTONE: the by-name `confusion_matrix` / `precision_recall_fscore` exports (made unnecessary: the classification
# door calls CLUSTER_OP_CONFUSION / CLUSTER_OP_PRF of the cluster table, whose device bodies
# metrics/cluster_entry_device.mojo `metrics_confusion_device_run` / `metrics_prf_device_run` are these exports'
# bodies moved unchanged) deleted 2026-12-04 by lane FW-MS wave 6; code recoverable at e8c4873f16.
# Restore: git show e8c4873f16:bindings/_mojolearn_metrics.mojo
# TOMBSTONE: the by-name `kl_divergence` export (made unnecessary: the door calls CLUSTER_OP_KL_DIVERGENCE of the cluster table, metrics/cluster_entry_device.mojo) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 718b093a26.
# Restore: git show 718b093a26:bindings/_mojolearn_metrics.mojo
# TOMBSTONE: the by-name `silhouette` export (no caller: silhouette_score / silhouette_samples run the cluster
# table's two-phase CLUSTER_OP_LOAD / ON_LOADED / FREE, bindings/mcls_cluster_door.mojo `_silhouette`; rg of the
# whole repo found no reader) and its body `metrics_silhouette_device_run` deleted 2026-12-05 by lane R2-FUN;
# code recoverable at 884a71c668.
# Restore: git show 884a71c668:bindings/_mojolearn_metrics.mojo
# TOMBSTONE: the by-name `trustworthiness` export (made unnecessary: the door calls CLUSTER_OP_TRUSTWORTHINESS of the cluster table, metrics/cluster_entry_device.mojo) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 718b093a26.
# Restore: git show 718b093a26:bindings/_mojolearn_metrics.mojo
# TOMBSTONE: the by-name spectral exports (spectral_fit_predict_dataset/_graph/_dataset_state/_graph_state, spectral_fit_predict_dense,
# spectral_predict, spectral_predict_prepare/_resident/_release, spectral_embedding_dataset/_graph, spectral_embedding_dense) and their state writer deleted 2026-11-23 on
# lane/sab-host-missed-cls: no caller (SpectralClustering and SpectralEmbedding run spectral_native_api_v1; the
# bridge captured these names and nothing read them). Code recoverable at 4519097d38.
# TOMBSTONE: metrics_store_v1 export (dead export: no caller since the members resolve the store in process, core/metrics_store_ref.mojo) deleted 2026-11-24 by lane vdf2-native; code recoverable at 2da8727c02.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/dead_export_metrics_store_v1.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: metrics_store_v1 export (dead export: no caller since the members resolve the store in process, core/metrics_store_ref.mojo) deleted 2026-11-24 by lane vdf2-native; code recoverable at 2da8727c02.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/dead_export_metrics_store_v1.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch

# ---- from bindings/_mojolearn_metrics_host.mojo
# TOMBSTONE: the by-name `entropy` export (made unnecessary: the door calls CLUSTER_OP_ENTROPY of the cluster table, metrics/host/cluster_entry_host.mojo) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 718b093a26.
# Restore: git show 718b093a26:bindings/_mojolearn_metrics_host.mojo
# TOMBSTONE: the by-name `silhouette` export (no caller: silhouette_score / silhouette_samples run the cluster
# table's two-phase CLUSTER_OP_LOAD / ON_LOADED / FREE, bindings/mcls_cluster_door.mojo `_silhouette`; rg of the
# whole repo found no reader) and its body `metrics_silhouette_host_run` deleted 2026-12-05 by lane R2-FUN;
# code recoverable at 884a71c668.
# Restore: git show 884a71c668:bindings/_mojolearn_metrics_host.mojo
# TOMBSTONE: the by-name spectral exports (spectral_fit_predict_dataset/_graph/_dataset_state/_graph_state,
# spectral_predict, spectral_embedding_dataset/_graph) and their state writer deleted 2026-11-23 on
# lane/sab-host-missed-cls: no caller (SpectralClustering and SpectralEmbedding run spectral_native_api_v1; the
# bridge captured these names and nothing read them). Code recoverable at 4519097d38.
# TOMBSTONE: the by-name `mean_squared_error` / `mean_absolute_error` / `root_mean_squared_error` exports (made unnecessary: the regression door calls MR_MSE / MR_MAE / MR_RMSE of the typed table core/metrics_entry_table.mojo, the same bodies) deleted 2026-12-04 by lane typed-core-L8 wave 4g; code recoverable at 3dba47ffce.
# Restore: git show 3dba47ffce:bindings/_mojolearn_metrics_host.mojo
# TOMBSTONE: the by-name `roc_auc_score` / `precision_recall_curve` exports (made unnecessary: the ranking door calls CLUSTER_OP_ROC_AUC / CLUSTER_OP_PR_CURVE of the label table) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 1a58f2b4b4.
# Restore: git show 1a58f2b4b4:bindings/_mojolearn_metrics_host.mojo
# TOMBSTONE: the by-name `confusion_matrix` / `precision_recall_fscore` exports (made unnecessary: the classification
# door calls CLUSTER_OP_CONFUSION / CLUSTER_OP_PRF of the cluster table, whose host bodies
# metrics/host/cluster_entry_host.mojo `metrics_confusion_host_run` / `metrics_prf_host_run` are these exports'
# bodies moved unchanged) deleted 2026-12-04 by lane FW-MS wave 6; code recoverable at e8c4873f16.
# Restore: git show e8c4873f16:bindings/_mojolearn_metrics_host.mojo
# TOMBSTONE: the by-name `kl_divergence` export (made unnecessary: the door calls CLUSTER_OP_KL_DIVERGENCE of the cluster table, metrics/host/cluster_entry_host.mojo) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 718b093a26.
# Restore: git show 718b093a26:bindings/_mojolearn_metrics_host.mojo
# TOMBSTONE: the by-name `trustworthiness` export (made unnecessary: the door calls CLUSTER_OP_TRUSTWORTHINESS of the cluster table, metrics/host/cluster_entry_host.mojo) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 718b093a26.
# Restore: git show 718b093a26:bindings/_mojolearn_metrics_host.mojo

# ---- from bindings/_mojolearn_mixture.mojo
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: `_rebuild_model` and the Python `gmm_sample` entry (`gmm_sample_binding`, its registration below)
# deleted by lane typed-core-L4 wave 5b: GaussianMixture.sample runs the typed transport's MIXTURE_NATIVE_SAMPLE
# (mixture/gmm_native_device.mojo `GmmNativeDeviceBackend.sample`: the same `rebuild_model_run` model and
# `_gmm_sample_run`) through the mixture member; nothing calls the Python entry (whole-repo rg). Recoverable at
# the parent of the commit that removed them.
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: the GaussianMixture Python entries gmm_fit, gmm_fit_predict, gmm_score_samples, gmm_predict_proba, gmm_predict and gmm_score_bic_aic (dead: the mixture door calls mixture_native_api_v1 and no Python, tool or verify code calls them) deleted 2026-11-11 by 04229c83d5; code recoverable at 04229c83d5^.
        # Restore: git apply experiments/removed/dead_entries_gmm_python.patch

# ---- from bindings/_mojolearn_mixture_host.mojo
# TOMBSTONE: the GaussianMixture Python entries gmm_fit, gmm_score_samples, gmm_predict_proba, gmm_predict and gmm_score_bic_aic (dead: the mixture door calls mixture_native_api_v1) deleted 2026-11-11 by 04229c83d5; code recoverable at 04229c83d5^.
        # Restore: git apply experiments/removed/dead_entries_gmm_python.patch
# TOMBSTONE: the Python `gmm_sample` entry (bindings/mixture_host_scoring_pack.mojo) deleted by lane
        # typed-core-L4 wave 5b: sample is the typed transport's MIXTURE_NATIVE_SAMPLE (the same body), run by the
        # mixture member. Recoverable at the parent of the commit that removed it.

# ---- from bindings/_mojolearn_mixture_infer_host.mojo
# TOMBSTONE: the GaussianMixture Python scoring entries gmm_score_samples, gmm_predict_proba, gmm_predict and gmm_score_bic_aic (dead: the mixture door scores through mixture_native_api_v1, registered below) deleted 2026-11-11 by 04229c83d5; code recoverable at 04229c83d5^.
        # Restore: git apply experiments/removed/dead_entries_gmm_python.patch
# TOMBSTONE: the Python `gmm_sample` entry (bindings/mixture_host_scoring_pack.mojo) deleted by lane
        # typed-core-L4 wave 5b: a saved model samples through the typed transport's MIXTURE_NATIVE_SAMPLE (the same
        # body, mixture/host/gmm_native_host_score.mojo), run by the mixture member published below. Recoverable at
        # the parent of the commit that removed it.

# ---- from bindings/_mojolearn_neural_host.mojo
# TOMBSTONE: MOJOLEARN_IDN_M1_SCAN=1 (NN34 affine_prefix: profile/state/branches in this file; LOSER avg 2.30x mamba1-forward) deleted 2026-10-11 by 291629888; code recoverable at 291629888^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_M1_SCAN_1.patch
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (`mlp_forward_logits`, MLPInference's 8-16-3 logits; its body training/mojolearn_neural_host_run.mojo
# `mlp_forward_logits_run`.)
# TOMBSTONE: mamba1_session_info, mamba1_forward_fresh, mamba2_forward_fresh (dead native entries: no live caller) deleted 2026-10-26 by 391118b63; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_mamba.patch
# TOMBSTONE: mamba1_session_info, mamba1_forward_fresh, mamba2_forward_fresh (dead native entries: no live caller) deleted 2026-10-26 by 391118b63; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_mamba.patch
# TOMBSTONE: mamba1_session_info, mamba1_forward_fresh, mamba2_forward_fresh (dead native entries: no live caller) deleted 2026-10-26 by 391118b63; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_mamba.patch

# ---- from bindings/_mojolearn_preprocessing.mojo
# TOMBSTONE: MOJOLEARN_X_PREP_FAST_FIT_TRANSFORM_FUSED (unmeasured opt-in arm, EXP:1597 OPEN: the FAST + Apple standard_fit_transform_direct export) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 7fbbccf216.
# Restore: git apply experiments/removed/MOJOLEARN_X_PREP_FAST_FIT_TRANSFORM_FUSED.expdel2-01-base.patch
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_X_PREP_FAST_FIT_TRANSFORM_FUSED: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch

# ---- from bindings/_mojolearn_resample.mojo
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: MOJOLEARN_RESAMPLE_FAST_IDX_DIRECT_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-02-decomposition-series; code recoverable at 080e0e6f72.
# Restore: git apply experiments/removed/MOJOLEARN_RESAMPLE_FAST_IDX_DIRECT_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: resample_gpu_gather_enabled, resample_gather_gpu, resample_permutation_gather_gpu,
# resample_gather_narrow_bytes, resample_gather_narrow (Python-list entries of the FAST + Apple row gather and its
# dead narrow stub) deleted 2026-11-25 by lane gd-rf-resample: the row gather is operation 8 of the typed table on
# every GPU image (resample/resample_native.mojo). Recoverable at the parent of that commit on
# lane/gd-resident-functions.
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch

# ---- from bindings/_mojolearn_resample_host.mojo
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch

# ---- from bindings/_mojolearn_rf.mojo
# TOMBSTONE: rf_data_session_open / rf_data_session_close / rf_regressor_fit_session_rows_export / rf_classifier_fit_weighted_session_export / rf_ada_open / rf_classifier_fit_ada_round_export / rf_regressor_fit_ada_round_export (the Python entries of the data session and the AdaBoost rounds: superseded by the forest entry's typed XF_SESSION_OPEN / XF_SESSION_CLOSE / XF_FIT_SESSION / XF_ADA_OPEN / XF_FIT_ADA_ROUND, no caller left) deleted 2026-11-21 by lane dw-trees-boost; code recoverable at cc2c81eb61.
# Restore: git apply experiments/removed/dead_entries_rf_session_ada_calls.patch
# `_rf_session_open_native` moved to ensemble/mojolearn_rf_gpu_run.mojo (lane CAPI-DEVICES).
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: TREES_LEGACY_PYTHON_ENTRIES (DELETED: no caller; the door fits through the forest entry table) deleted 2026-11-12 by round2-fixes-2; code recoverable at 8c8e62f56b.
        # Restore: git apply experiments/removed/TREES_LEGACY_PYTHON_ENTRIES.patch
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch

# ---- from bindings/_mojolearn_rf_host.mojo
# TOMBSTONE: the legacy-arm rf/et fits and rf_regressor_fit_session_export (dead native entries: reached only by the deleted MOJOLEARN_FOREST_EXPORT=legacy arm / no caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: rf_data_session_open / rf_data_session_close / rf_regressor_fit_session_rows_export / rf_classifier_fit_weighted_session_export (the Python entries of the data session: superseded by the forest entry's typed XF_SESSION_OPEN / XF_SESSION_CLOSE / XF_FIT_SESSION, no caller left) deleted 2026-11-21 by lane dw-trees-boost; code recoverable at cc2c81eb61.
# Restore: git apply experiments/removed/dead_entries_rf_session_ada_calls.patch
# The data session bodies (XF_SESSION_OPEN / XF_SESSION_CLOSE / XF_FIT_SESSION) moved to
# ensemble/mojolearn_rf_host_run.mojo on 2026-11-23 (lane mf-ada2): with the registry's own lock
# they need no GIL, so the image serves them itself.
# TOMBSTONE: rf_regressor_fit_dart_binding (the unregistered Python form of XF_FIT_DART: no caller) deleted 2026-11-22 by lane bm-trees; code recoverable at 49f2b12e24. The DART member fit body moved to core/mojolearn_rf_host_run.mojo `rf_host_fit_dart`.
# TOMBSTONE: the legacy-arm rf/et fits and rf_regressor_fit_session_export (dead native entries: reached only by the deleted MOJOLEARN_FOREST_EXPORT=legacy arm / no caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf/et fits and rf_regressor_fit_session_export (dead native entries: reached only by the deleted MOJOLEARN_FOREST_EXPORT=legacy arm / no caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: TREES_LEGACY_PYTHON_ENTRIES (DELETED: no caller; the door fits through the forest entry table) deleted 2026-11-12 by round2-fixes-2; code recoverable at 8c8e62f56b.
        # Restore: git apply experiments/removed/TREES_LEGACY_PYTHON_ENTRIES.patch
# TOMBSTONE: the legacy-arm rf/et fits and rf_regressor_fit_session_export (dead native entries: reached only by the deleted MOJOLEARN_FOREST_EXPORT=legacy arm / no caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf/et fits and rf_regressor_fit_session_export (dead native entries: reached only by the deleted MOJOLEARN_FOREST_EXPORT=legacy arm / no caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf/et fits and rf_regressor_fit_session_export (dead native entries: reached only by the deleted MOJOLEARN_FOREST_EXPORT=legacy arm / no caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf/et fits and rf_regressor_fit_session_export (dead native entries: reached only by the deleted MOJOLEARN_FOREST_EXPORT=legacy arm / no caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
        # box-run-2-dart-host: the DART member fit on the host DART session

# ---- from bindings/_mojolearn_runtime_cluster_host.mojo
# TOMBSTONE: register_kmeans_resident_owner (`_KMeansResidentOwner`) deleted 2026-12-04 by lane
# typed-core-L4: nothing constructs it (KMeans' public door is the member adapter); code recoverable at f2ed0dbf1e.
# TOMBSTONE: register_KDEResidentOwner (`_KDEResidentOwner`) and its native owner-type registration
# (`register_native_owner_type[KDEResidentOwner](published, kde_resident_owner_pins)`) deleted by lane
# typed-core-L4 wave 5b: nothing constructs it (KernelDensity's resident fit is its held member state's).
# Recoverable at 3c4d28cae2.
# TOMBSTONE: register_DBSCANReferenceOwner deleted by lane typed-core-L4 wave 4c (nothing constructs it:
# the density member state owns DBSCAN's resident core rows). Recoverable at 1d40b36423.
# TOMBSTONE: register_DBSCANHolder (and its owner-type registration) deleted by lane typed-core-L4 wave 4d
# (the model's `_resident_holder` is gone). Recoverable at 5315fd0a8f.
# TOMBSTONE: register_AggloReferenceOwner and register_AggloHolder (and their owner-type registrations)
# deleted by lane typed-core-L4 wave 4d (the hierarchy member state owns the reference rows). Recoverable at
# 5f585a7657.

# ---- from bindings/_mojolearn_runtime_manifold_host.mojo
# TOMBSTONE: _ManifoldDevice (the Python-holding pool buffer type) deleted 2026-11-12 by lane entangled-mkit; code recoverable at e561a66d6b.

# ---- from bindings/_mojolearn_runtime_neural_host.mojo
# TOMBSTONE: SAMBA (removed by Andrew's direction, 2026-12-01: its blocks are public layer kinds of Sequential; not maintained as a model) deleted 2026-12-01 by bfa2349717; code recoverable at bfa2349717^.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA.patch
        # (the entries samba_config_call and samba_native_call and the Samba program handle type)

# ---- from bindings/_mojolearn_runtime_parallel_host.mojo
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (`small_mlp_call` and `small_mlp_finalize`, SmallMLPTrainer's and MLPInference's native owner,
# bindings/small_mlp_native_door.mojo).
# TOMBSTONE: SAMBA (removed by Andrew's direction, 2026-12-01: its blocks are public layer kinds of Sequential; not maintained as a model) deleted 2026-12-01 by bfa2349717; code recoverable at bfa2349717^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA.patch
# (ParallelNeuralTrainer, whose only arm was SambaStack: its native owner
# _ParallelNeuralOwner, bindings/parallel_neural_native_door.mojo and the entry
# parallel_neural_call.)

# ---- from bindings/_mojolearn_score.mojo
# TOMBSTONE: this binding's `accuracy_score`, `accuracy_score_weighted`, `r2_score`, `r2_score_weighted` entries
# (bindings/score_entries_pack.mojo, called by name with boxed addresses and a params list) deleted 2026-12-05 by
# lane SCR (wave 6): their callers (labels_r2, trees_r2, gbdt_adapter_score) call the R^2 table's MR_R2 /
# MR_R2_WEIGHTED / MR_ACCURACY / MR_ACCURACY_WEIGHTED (the same functions); the metrics binding keeps its own
# registrations of the same entries. Code recoverable at 94deea5fee.
# TOMBSTONE: `metric_slots` (`score_metric_slots_binding`, `_score_words`: the device-input R^2 called by name
# with Python lists) deleted 2026-12-04 by lane SC (wave 6): its one caller (bindings/mcls_cluster_door.mojo `_r2`)
# calls the R^2 table's MR_R2_SLOTS / MR_R2_WEIGHTED_SLOTS (metrics/r2_entry_device.mojo, the same `r2_slot_run`
# body); code recoverable at 4ea5aa659c.

# ---- from bindings/_mojolearn_score_host.mojo
# TOMBSTONE: this binding's `accuracy_score`, `accuracy_score_weighted`, `r2_score`, `r2_score_weighted` entries
# (bindings/score_entries_host_pack.mojo, called by name with boxed addresses and a params list) deleted 2026-12-05
# by lane SCR (wave 6): their callers (labels_r2, trees_r2, gbdt_adapter_score) call the CPU R^2 table's MR_R2 /
# MR_R2_WEIGHTED / MR_ACCURACY / MR_ACCURACY_WEIGHTED (metrics/host/r2_entry_host.mojo, the same functions); the
# metrics host binding keeps its own registrations of the same entries. Code recoverable at 94deea5fee.

# ---- from bindings/_mojolearn_solver.mojo
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch

# ---- from bindings/_mojolearn_svm.mojo
# TOMBSTONE: the element-by-element host List copy of X (read_f32) before svr_fit_host removed 2026-11-09 by lane a8a-device-x-fit-svm-gp-krr: one device copy from x_addr; recoverable at 0ce88411d3 (docs/TOMBSTONES.md).
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: the *_parallel_available multi-GPU capability probes (dead native entries: constant 1, no driver or package code looks them up) deleted 2026-10-26 by b3cad1ef6; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_parallel_probes.patch
# TOMBSTONE: svc_portable_math (dead native entry: only the one-off py-consolidation check tools/py_consolidated/svc_equal.py called it) deleted 2026-10-26 by f6700e77c; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_svm.patch
# TOMBSTONE: iforest_resident (dead native entries: their last callers were deleted tools) deleted 2026-11-25 by 83e95962da; code recoverable at 83e95962da^.
        # iforest_resident_release, iforest_device_scan, iforest_device_finite_scan and
        # the iforest and IsolationForest member entries moved with their bodies to
        # bindings/_mojolearn_iforest.mojo (lane binding-split-1, 2026-11-28).
# TOMBSTONE: svm_resident_lease (dead native entry: no caller since the typed member calls replaced it) deleted 2026-12-05 by lane PREFIX; code recoverable at 19d9f68e68.
# TOMBSTONE: svr_predict_resident (dead native entry: no caller since the typed member calls replaced it) deleted 2026-12-05 by lane PREFIX; code recoverable at 19d9f68e68.
        # The family's member entry (core/member_abi.mojo): SVC and SVR run
        # as members of a meta-estimator through it. A build with no GPU
        # vendor ("none") publishes nothing.

# ---- from bindings/_mojolearn_svm_host.mojo
# TOMBSTONE: svc_portable_math (dead native entry: only the one-off py-consolidation check tools/py_consolidated/svc_equal.py called it) deleted 2026-10-26 by f6700e77c; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_svm.patch
# TOMBSTONE: iforest_resident (dead native entries: their last callers were deleted tools) deleted 2026-11-25 by 83e95962da; code recoverable at 83e95962da^.
        # iforest_resident_release and the iforest and IsolationForest member entries
        # moved with their bodies to bindings/_mojolearn_iforest_host.mojo (lane
        # binding-split-1, 2026-11-28).

# ---- from bindings/_mojolearn_tokenizer_host.mojo
# TOMBSTONE: bpe_decode, causal_lm_admit, neural_prefill_call, optimizer_finalize exports (dead native entries: no live caller of the export) deleted 2026-10-26 by 5206fc31b; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_tokenizer_host.patch
# TOMBSTONE: vocab_encode_public, vocab_decode_public, vocab_pretrained_public, vocab_pretokenize_public, vocab_pattern_name (dead native entries: no caller; Tokenizer runs tokenizer_public_call) deleted 2026-11-08 by 00a4418230; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_entries_tokenizer_vocab_public.patch
# TOMBSTONE: vocab_encode_public, vocab_decode_public, vocab_pretrained_public, vocab_pretokenize_public, vocab_pattern_name (operations 3, 4, 5, 6, 8; dead native entries) deleted 2026-11-08 by 00a4418230; code recoverable at 41ffcec665.
        # Restore: git apply experiments/removed/dead_entries_tokenizer_vocab_public.patch
# TOMBSTONE: bpe_decode, causal_lm_admit, neural_prefill_call, optimizer_finalize exports (dead native entries: no live caller of the export) deleted 2026-10-26 by 5206fc31b; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_tokenizer_host.patch
# TOMBSTONE: bpe_decode, causal_lm_admit, neural_prefill_call, optimizer_finalize exports (dead native entries: no live caller of the export) deleted 2026-10-26 by 5206fc31b; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_tokenizer_host.patch
# TOMBSTONE: vocab_encode_public, vocab_decode_public, vocab_pretrained_public, vocab_pretokenize_public, vocab_pattern_name (dead native entries: no caller) deleted 2026-11-08 by 00a4418230; code recoverable at 41ffcec665.
        # Restore: git apply experiments/removed/dead_entries_tokenizer_vocab_public.patch
# TOMBSTONE: bpe_decode, causal_lm_admit, neural_prefill_call, optimizer_finalize exports (dead native entries: no live caller of the export) deleted 2026-10-26 by 5206fc31b; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_tokenizer_host.patch
# TOMBSTONE: bpe_decode, causal_lm_admit, neural_prefill_call, optimizer_finalize exports (dead native entries: no live caller of the export) deleted 2026-10-26 by 5206fc31b; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_tokenizer_host.patch

# ---- from bindings/_mojolearn_training.mojo
# TOMBSTONE: SAMBA_RESIDENT_ENTRIES (the training binding's optimizer_resident_open/close/download/upload/step/step_io and optimizer_maximize_dev entries: no caller after SambaStack left; the typed bodies stay for the optimizer door and the resident dispatch) deleted 2026-12-01 by lane/p090n-sambafix; code recoverable at ff77a6d90c.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA_LEFTOVERS.patch
# (bindings/optimizer_public_pyapi_{pack,unpack}.mojo, deleted whole; the pack's clip_grad_norm tombstone is kept verbatim at this file's module registration)
# TOMBSTONE: MOJOLEARN_AFN_SAMBA_FUSE (record read: EXP:2363 DELETED, superseded) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 3b87ca11bd.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_SAMBA_FUSE.expdel2-01-base.patch
# TOMBSTONE: MOJOLEARN_AFN_SAMBA_FUSE (restored 2026-11-15, never measured) deleted again 2026-12-03 by lane/purge-neural with training/samba_afn.mojo; code recoverable at c5085ac112.
# TOMBSTONE: SAMBA (removed by Andrew's direction, 2026-12-01: its blocks are public layer kinds of Sequential; not maintained as a model) deleted 2026-12-01 by bfa2349717; code recoverable at bfa2349717^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA.patch
# (the fused Samba stack entries samba_afn_tail_train / samba_afn_embedding_backward_tied,
# providers/python/training_samba_afn_pyapi_*, training/training_samba_afn_run.mojo; the
# `samba_resident_enabled` entry; the Samba stack program table publication.)
# TOMBSTONE: clip_grad_norm, clip_pool_fault_available, optimizer_resident_copy_dev exports (dead native entries: no live caller; clip_grad_norm_ runs optimizer_door_clip) deleted 2026-10-26 by c76141c5c; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_training.patch
# TOMBSTONE: the by-name `linear_forward_dev` / `linear_backward_dev` / `rms_norm_forward_dev` / `rms_norm_backward_dev`
# / `embedding_forward_dev` / `embedding_backward_dev` / `chunked_lm_head_dev` entries (made unnecessary: the device
# doors call OPT_NATIVE_LINEAR_*_DEV / RMS_NORM_*_DEV / EMBEDDING_*_DEV / CHUNKED_LM_HEAD_DEV of optimizer_native_api_v1,
# training/optimizer_native_extra_gpu.mojo, the same bodies) deleted 2026-12-04 by lane typed-core-L8 wave 4g; code
# recoverable at 3dba47ffce.
# TOMBSTONE: the by-name `clip_dev` / `accumulate_dev` / `mlp_sessions_dev` entries (made unnecessary: the device
# doors call OPT_NATIVE_CLIP_DEV / ACCUMULATE_DEV / MLP_SESSIONS_DEV of optimizer_native_api_v1,
# training/optimizer_native_extra_gpu.mojo) deleted 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at
# e3e2b97f13.
# Restore: git show e3e2b97f13:bindings/_mojolearn_training.mojo
# TOMBSTONE: the by-name `ce_loss_dev` entry (made unnecessary: cross_entropy on device logits calls
# OPT_NATIVE_CE_LOSS_DEV of optimizer_native_api_v1, training/optimizer_native_extra_gpu.mojo) deleted 2026-12-04 by
# lane typed-core-L8 wave 4f; code recoverable at 555c170c81.
# Restore: git show 555c170c81:bindings/_mojolearn_training.mojo
# TOMBSTONE: the small-MLP primitives mlp_bias_activation, mlp_relu_backward, mlp_sum_rows (training/mlp_ops.mojo _mlp_kernel and its *_host functions; on the CPU column training/host/mlp_oracle.mojo host_mlp_relu_backward / host_mlp_sum_rows and core/mojolearn_training_host_impl.mojo *_host_into) and the mlp_sessions / mlp_sessions_rows entries (MOJOLEARN_NN64_SESSION_PACK) deleted 2026-11-09 by lane/m2-neural-leftovers; code recoverable at 0ce88411d3. Their callers (ParallelNeuralTrainer's shard gradient, SmallMLPTrainer's inference sessions) run the trainer's captured program (autograd/small_mlp_program.mojo).
# Restore: git apply experiments/removed/M2_SMALL_MLP_PRIMITIVES.patch
# TOMBSTONE: mlp_train_step, the mlp_resident_* session and small_mlp_api_v1 entries (MOJOLEARN_AFN_MLP_RESIDENT / _MULTISTEP / _FUSED_STEP / _ALL, merged-unmeasured; superseded by SmallMLPTrainer's captured program, autograd/small_mlp_program.mojo, plan row X2) deleted 2026-11-09 by lane/x2-small-mlp-on-executor; code recoverable at f59d913b0b.
# Restore: git apply experiments/removed/MOJOLEARN_X2_SMALL_MLP_HAND_ROUTES.patch
# TOMBSTONE: the by-name `mlp_sessions` / `mlp_sessions_rows` / `residual_dropout` / `residual_dropout_backward`
# entries (unread: the doors call OPT_NATIVE_MLP_SESSIONS / RESIDUAL_DROPOUT / RESIDUAL_DROPOUT_BACKWARD of
# optimizer_native_api_v1 since lane dw-autograd-seq; the bridge still retained them) deleted 2026-12-04 by lane
# typed-core-L8 wave 4f; code recoverable at e3e2b97f13.
# Restore: git show e3e2b97f13:bindings/_mojolearn_training.mojo
# TOMBSTONE: SAMBA_HEAD_LOSS (training.samba_head_loss and its entries: no caller after SambaStack left) deleted 2026-12-01 by lane/p090n-sambafix; code recoverable at ff77a6d90c.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA_LEFTOVERS.patch
# TOMBSTONE: SAMBA_THREE_TIER_FORWARD samba_resident_forward_binding (the resident forward entry; SambaStack.forward runs SambaStackProgram) deleted 2026-11-09 by lane/x6-samba-on-executor; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/SAMBA_THREE_TIER_FORWARD.patch
# TOMBSTONE: SAMBA_THREE_TIER_FORWARD (DELETED: the resident forward
# samba_resident_forward, the provider forward and the decode residency
# SambaDecodeResident, superseded by SambaStackProgram, lane x6) deleted
# 2026-11-09 by lane/x6-samba-on-executor; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/SAMBA_THREE_TIER_FORWARD.patch
# TOMBSTONE: MOJOLEARN_IDN_CHUNKED_LM_HEAD_V2 (record read: superseded by the measured resident Samba step, IDN_SAMBA_RESIDENT_STEP PROMOTED) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 86fbae4d17.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CHUNKED_LM_HEAD_V2.expdel2-01-base.patch
# TOMBSTONE: MOJOLEARN_IDN_ATTN_SOFTMAX=2 (slower) deleted 2026-10-10 by c1bf9d832; code recoverable at ca25d9321.
# TOMBSTONE: MOJOLEARN_IDN_CE_TOKEN_FOLD=2 (noise) deleted 2026-10-10 by 3034789a2; code recoverable at ca25d9321.
# TOMBSTONE: clip_parallel_available, optimizer_parallel_available, training_chunked_lm_head_enabled, training_experiment_profile, neural_arithmetic_profile exports (dead native entries: no caller since the Samba removal (bfa2349717) and the SmallMLPTrainer removal (e8d019abd5)) deleted 2026-12-02 by lane/prebuild-lints; code recoverable at 86b0e92c8e.
# The two markers above sat inside training_experiment_profile_binding (kept, permanent record).
# TOMBSTONE: clip_grad_norm, clip_pool_fault_available, optimizer_resident_copy_dev exports (dead native entries: no live caller; clip_grad_norm_ runs optimizer_door_clip) deleted 2026-10-26 by c76141c5c; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_training.patch
# TOMBSTONE: residual_dropout_dev, residual_dropout_backward_dev exports (dead native entries: the door calls OPT_NATIVE_RESIDUAL_DROPOUT_DEV / _BACKWARD_DEV of optimizer_native_api_v1, training/optimizer_native_extra_gpu.mojo) deleted 2026-11-21 by lane/dw-autograd-seq; code recoverable at 6184091ce8.
            # Restore: git show 6184091ce8:bindings/residual_dropout_boundary_pack.mojo (the two `_dev_binding` functions) and bindings/residual_dropout_boundary_unpack.mojo.
# TOMBSTONE: clip_grad_norm, clip_pool_fault_available, optimizer_resident_copy_dev exports (dead native entries: no live caller; clip_grad_norm_ runs optimizer_door_clip) deleted 2026-10-26 by c76141c5c; code recoverable at a88745022.
            # Restore: git apply experiments/removed/dead_entries_training.patch
# TOMBSTONE: clip_grad_norm, clip_pool_fault_available, optimizer_resident_copy_dev exports (dead native entries: no live caller; clip_grad_norm_ runs optimizer_door_clip) deleted 2026-10-26 by c76141c5c; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_training.patch
# TOMBSTONE: mlp_train_step, the mlp_resident_* session and small_mlp_api_v1 entries (MOJOLEARN_AFN_MLP_RESIDENT / _MULTISTEP / _FUSED_STEP / _ALL, merged-unmeasured; superseded by SmallMLPTrainer's captured program, autograd/small_mlp_program.mojo, plan row X2) deleted 2026-11-09 by lane/x2-small-mlp-on-executor; code recoverable at f59d913b0b.
        # Restore: git apply experiments/removed/MOJOLEARN_X2_SMALL_MLP_HAND_ROUTES.patch

# ---- from bindings/_mojolearn_training_host.mojo
# TOMBSTONE: the small-MLP primitives mlp_bias_activation, mlp_relu_backward, mlp_sum_rows (training/mlp_ops.mojo _mlp_kernel and its *_host functions; on the CPU column training/host/mlp_oracle.mojo host_mlp_relu_backward / host_mlp_sum_rows and core/mojolearn_training_host_impl.mojo *_host_into) and the mlp_sessions / mlp_sessions_rows entries (MOJOLEARN_NN64_SESSION_PACK) deleted 2026-11-09 by lane/m2-neural-leftovers; code recoverable at 0ce88411d3. Their callers (ParallelNeuralTrainer's shard gradient, SmallMLPTrainer's inference sessions) run the trainer's captured program (autograd/small_mlp_program.mojo).
# Restore: git apply experiments/removed/M2_SMALL_MLP_PRIMITIVES.patch
# Restored 2026-11-09 (integration lane i2-integrate-seven): the mlp_sessions / mlp_sessions_rows entries and training/neural_session_mlp_host.mojo, the default sessions route again (the packed program forward is the A/B arm MOJOLEARN_MLP_SESSIONS_PACKED). The primitives stay deleted.
# TOMBSTONE: clip_grad_norm, clip_pool_fault_available, optimizer_resident_copy_dev exports (dead native entries: no live caller; clip_grad_norm_ runs optimizer_door_clip) deleted 2026-10-26 by c76141c5c; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_training.patch
# TOMBSTONE: the by-name `mlp_sessions` / `mlp_sessions_rows` / `residual_dropout` / `residual_dropout_backward`
# entries (unread: the doors call OPT_NATIVE_MLP_SESSIONS / RESIDUAL_DROPOUT / RESIDUAL_DROPOUT_BACKWARD of
# optimizer_native_api_v1 since lane dw-autograd-seq; the bridge still retained them) deleted 2026-12-04 by lane
# typed-core-L8 wave 4f; code recoverable at e3e2b97f13.
# Restore: git show e3e2b97f13:bindings/_mojolearn_training_host.mojo
# TOMBSTONE: MOJOLEARN_IDN_CHUNKED_LM_HEAD_V2 (NI34 chunked LM head opt-in arm; superseded by the measured IDN_SAMBA_RESIDENT_STEP) deleted 2026-11-15 by lane/expdel2-25-neural; code recoverable at 0bbe4a511b.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CHUNKED_LM_HEAD_V2.expdel2-25-neural.patch.
# TOMBSTONE: MOJOLEARN_IDN_ATTN_SOFTMAX=2 (slower) deleted 2026-10-10 by c1bf9d832; code recoverable at ca25d9321.
# TOMBSTONE: MOJOLEARN_IDN_CE_TOKEN_FOLD=2 (noise) deleted 2026-10-10 by 3034789a2; code recoverable at ca25d9321.
# TOMBSTONE: optimizer_resident_download, optimizer_resident_upload, training_chunked_lm_head_enabled, training_experiment_profile, neural_arithmetic_profile exports (dead native entries: no caller since the Samba removal (bfa2349717, 74e8849951) and the SmallMLPTrainer removal (e8d019abd5)) deleted 2026-12-02 by lane/prebuild-lints; code recoverable at 86b0e92c8e.
# The two markers above sat inside training_experiment_profile_binding (kept, permanent record).
# TOMBSTONE: clip_grad_norm, clip_pool_fault_available, optimizer_resident_copy_dev exports (dead native entries: no live caller; clip_grad_norm_ runs optimizer_door_clip) deleted 2026-10-26 by c76141c5c; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_training.patch

# ---- from bindings/_mojolearn_transformer.mojo
# TOMBSTONE: MOJOLEARN_AUTOGRAD_TRANSFORMER(_OFF) (PROMOTED, hand arm deleted) deleted 2026-10-19 by dd4194a23; code recoverable at dd4194a23^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_TRANSFORMER.patch
# TOMBSTONE: MOJOLEARN_AFN_ATTN_ARENA (removed: dead; no caller built TransformerWorkspace after lanes x45c and x6) with TransformerWorkspace and _workspace_key deleted 2026-11-09 by lane/m2-neural-leftovers; code recoverable at 0ce88411d3.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_ATTN_ARENA.patch
# TOMBSTONE: MOJOLEARN_IDN_ATTN_SOFTMAX=2 (slower) deleted 2026-10-10 by c1bf9d832; code recoverable at ca25d9321.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ATTN_SOFTMAX-arm2.patch
# TOMBSTONE: transformer_attention_profile, transformer_session_info, transformer_decode_session_info and the backward timing entries (dead native entries: no live caller) deleted 2026-10-26 by 79853ceba; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_transformer.patch
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
# Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
# (the standalone tape entries `transformer_forward_tape_enabled`,
# `transformer_forward_tape`, `transformer_backward_tape`, `transformer_close_tape`.)
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
# Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
# (`transformer_tape_create_native_v1`, `transformer_tape_handle_native_v1`.)
# TOMBSTONE: MOJOLEARN_TRANSFORMER_FRESH_PREFILL / MOJOLEARN_TRANSFORMER_LEGACY_FRESH_PREFILL (the device per-call transformer_forward_fresh entry, SUPERSEDED by the session's transformer_session_forward_fresh, reached only under MOJOLEARN_TRANSFORMER_SESSION_FRESH=0 or MOJOLEARN_TRANSFORMER_LEGACY_SETUP=1) deleted 2026-11-09 by lane x4-transformer-on-executor; code recoverable at f59d913b0b.
# Restore: git apply experiments/removed/MOJOLEARN_TRANSFORMER_FRESH_PREFILL.patch
# restored 2026-11-09 by lane r1-restore-measured-winners: the per-call entry and its two defines are live again
# with their pre-x4 export rule (NVIDIA IDENTICAL; both defines, the NVIDIA opt-out
# -D MOJOLEARN_TRANSFORMER_LEGACY_FRESH_PREFILL and the opt-in elsewhere -D MOJOLEARN_TRANSFORMER_FRESH_PREFILL, were deleted 2026-11-15); the block session prefill stays the default route elsewhere.
# TOMBSTONE: causal_lm_resident_read_v1 / causal_lm_resident_sampling_v1 capability entries (REFACTORED: reads run as the decode program, causal_lm_program_read_v1) deleted 2026-11-09 by lane/x45c-causal-generate-program-decode; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/CAUSAL_GENERATE_RESIDENT_READS.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
# Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
# (`transformer_session_discard_tape`, `transformer_session_invalidate_tape`.)
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
# Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
# (`transformer_session_forward_tape`, `transformer_session_backward_tape`.)
# TOMBSTONE: transformer_attention_profile, transformer_session_info, transformer_decode_session_info and the backward timing entries (dead native entries: no live caller) deleted 2026-10-26 by 79853ceba; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_transformer.patch
# TOMBSTONE: transformer_attention_profile, transformer_session_info, transformer_decode_session_info and the backward timing entries (dead native entries: no live caller) deleted 2026-10-26 by 79853ceba; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_transformer.patch
# TOMBSTONE: MOJOLEARN_TRANSFORMER_FRESH_PREFILL (unmeasured opt-in arm: the per-call fresh prefill off NVIDIA) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 191ceb5942.
        # Restore: git apply experiments/removed/MOJOLEARN_TRANSFORMER_FRESH_PREFILL.expdel2-01-base.patch
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_FRESH_PREFILL (old path: no per-call fresh prefill on NVIDIA; superseded) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 3f08712c53.
        # Restore: git apply experiments/removed/MOJOLEARN_TRANSFORMER_LEGACY_FRESH_PREFILL.patch
# TOMBSTONE: transformer_attention_profile, transformer_session_info, transformer_decode_session_info and the backward timing entries (dead native entries: no live caller) deleted 2026-10-26 by 79853ceba; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_transformer.patch
        # DEVIATION 2940: the resident decode session.
# TOMBSTONE: transformer_decode_session_step/decode/forward/export_state/load_state/close exports (no live caller after
        # ab-prep deleted MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR in 2166607c04) deleted 2026-11-23 by nn-integrate; code
        # recoverable at 2166607c04. The native dispatch keeps _session_*_run (transformer/native_decode_dispatch.mojo).
# TOMBSTONE: transformer_attention_profile, transformer_session_info, transformer_decode_session_info and the backward timing entries (dead native entries: no live caller) deleted 2026-10-26 by 79853ceba; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_transformer.patch
        # lane/py-lm: the resident CausalLM decode session.
        # Lane x45c: CausalLM.generate as one Program.decode (the decode program).
        # The CausalLM handle owner (core/causal_session_handles.mojo): one Python

# ---- from bindings/_mojolearn_transformer_host.mojo
# TOMBSTONE: MOJOLEARN_IDN_ATTN_SOFTMAX=2 (slower) deleted 2026-10-10 by c1bf9d832; code recoverable at ca25d9321.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ATTN_SOFTMAX-arm2.patch
# TOMBSTONE: transformer_attention_profile, transformer_session_info, transformer_decode_session_info and the backward timing entries (dead native entries: no live caller) deleted 2026-10-26 by 79853ceba; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_transformer.patch
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
# Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
# (`transformer_session_discard_tape`, `transformer_session_invalidate_tape`,
# `transformer_session_forward_tape`, `transformer_session_backward_tape`.)
# TOMBSTONE: transformer_attention_profile, transformer_session_info, transformer_decode_session_info and the backward timing entries (dead native entries: no live caller) deleted 2026-10-26 by 79853ceba; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_transformer.patch

# ---- from bindings/_mojolearn_trees.mojo
# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: MOJOLEARN_ET_SCALAR_STAGE_COMPARE (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 337c096a5b.
    # Restore: git apply experiments/removed/MOJOLEARN_ET_SCALAR_STAGE_COMPARE.patch
# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: TREES_LEGACY_PYTHON_ENTRIES (DELETED: no caller; the door fits through the forest entry table) deleted 2026-11-12 by round2-fixes-2; code recoverable at 8c8e62f56b.
        # Restore: git apply experiments/removed/TREES_LEGACY_PYTHON_ENTRIES.patch
# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: et_predict (dead native entry: no caller since the typed member calls replaced it) deleted 2026-12-05 by lane PREFIX; code recoverable at 19d9f68e68.
# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm et fits, et_predict_gpu_parallel, trees_shap_pair_count, the forest comparison arms and probes (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch

# ---- from bindings/_mojolearn_trees_host.mojo
# TOMBSTONE: the legacy-arm rf/et fits and rf_regressor_fit_session_export (dead native entries: reached only by the deleted MOJOLEARN_FOREST_EXPORT=legacy arm / no caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: TREES_LEGACY_PYTHON_ENTRIES (DELETED: no caller; the door fits through the forest entry table) deleted 2026-11-12 by round2-fixes-2; code recoverable at 8c8e62f56b.
        # Restore: git apply experiments/removed/TREES_LEGACY_PYTHON_ENTRIES.patch
# TOMBSTONE: the legacy-arm rf/et fits and rf_regressor_fit_session_export (dead native entries: reached only by the deleted MOJOLEARN_FOREST_EXPORT=legacy arm / no caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf/et fits and rf_regressor_fit_session_export (dead native entries: reached only by the deleted MOJOLEARN_FOREST_EXPORT=legacy arm / no caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: the legacy-arm rf/et fits and rf_regressor_fit_session_export (dead native entries: reached only by the deleted MOJOLEARN_FOREST_EXPORT=legacy arm / no caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: et_predict and its et_predict_native (dead native entry: no caller since the typed member calls replaced it) deleted 2026-12-05 by lane PREFIX; code recoverable at 19d9f68e68.

# ---- from bindings/_mojolearn_tsa.mojo
# TOMBSTONE: dead Python exports holtwinters_fit, holtwinters_forecast, holtwinters_predict (no product caller: the ExponentialSmoothing owner reaches these kernels through the published Holt-Winters operations table, core/tsa_entry_table.mojo; lane dw-forecast-tail) deleted 2026-11-21; code recoverable at 8e1fedd052.
        # Restore: git apply experiments/removed/dead_entries_tsa_hw_calls.patch
        # The in-sample prediction runs on the device (one thread per cell);
        # the host bindings keep bindings/holtwinters_host_predict.mojo.
# TOMBSTONE: dead Python exports holtwinters_resident_prepare, holtwinters_resident_release, holtwinters_query_resident (no caller: the ExponentialSmoothing owner reaches the resident operations through the published Holt-Winters operations table, core/tsa_entry_table.mojo; lane dw-forecast-tail) deleted 2026-11-20; code recoverable at 3b1a75cca0.
        # Restore: git apply experiments/removed/dead_entries_tsa_hw_resident.patch
# TOMBSTONE: dead Python exports kpss_test, select_d (no product caller: the stationarity functions and AutoARIMA's search reach these kernels through the published tsa operations table, core/tsa_entry_table.mojo TSA_OP_KPSS_TEST / TSA_OP_SELECT_D; lane dw-forecast-tail) deleted 2026-11-21; code recoverable at 038b12431e.
        # Restore: git apply experiments/removed/dead_entries_tsa_kpss_calls.patch
        # The Holt-Winters operations table (core/tsa_entry_table.mojo): the
        # ExponentialSmoothing owner resolves it once per estimator and calls
        # through it; published once the module is ready.

# ---- from bindings/_mojolearn_tsa_host.mojo
# TOMBSTONE: hdbscan_host_predict_sabotage and the host tsa_vendor aliases (dead native entries: the host loader reads <prefix>_sabotage / <prefix>_vendor) deleted 2026-10-26 by 2013bdd1e; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_host_aliases.patch
# TOMBSTONE: hdbscan_host_predict_sabotage and the host tsa_vendor aliases (dead native entries: the host loader reads <prefix>_sabotage / <prefix>_vendor) deleted 2026-10-26 by 2013bdd1e; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_host_aliases.patch
# TOMBSTONE: dead Python exports holtwinters_fit, holtwinters_forecast, holtwinters_predict (no product caller: the ExponentialSmoothing owner reaches these kernels through the published Holt-Winters operations table, core/tsa_entry_table.mojo; lane dw-forecast-tail) deleted 2026-11-21; code recoverable at 8e1fedd052.
        # Restore: git apply experiments/removed/dead_entries_tsa_hw_calls.patch
# TOMBSTONE: dead Python exports kpss_test, select_d (no product caller: the stationarity functions and AutoARIMA's search reach these kernels through the published tsa operations table, core/tsa_entry_table.mojo TSA_OP_KPSS_TEST / TSA_OP_SELECT_D; lane dw-forecast-tail) deleted 2026-11-21; code recoverable at 038b12431e.
        # Restore: git apply experiments/removed/dead_entries_tsa_kpss_calls.patch
        # The Holt-Winters operations table (core/tsa_entry_table.mojo): the
        # ExponentialSmoothing owner resolves it once per estimator and calls
        # through it; published once the module is ready.

# ---- from bindings/_mojolearn_x_ann.mojo
# TOMBSTONE: MOJOLEARN_IVF_REFINE_TEAM (DROPPED-noise) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: ivf refine with one threadgroup per query and the dataset uploaded from the caller's array (refine_team_kernel, refine_device_team); ivf-refine taxi 1,208.3 -> 1,201.8 ms (-0.5%, noise).
# Restore: git apply experiments/removed/MOJOLEARN_IVF_REFINE_TEAM.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_ANN3_DIRECT_OUT (unmeasured opt-in arm: codes written by the device into the caller's array) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 418bb3c6c3.
    # Restore: git apply experiments/removed/MOJOLEARN_ANN3_DIRECT_OUT.expdel2-01-base.patch
    # RESTORED 2026-11-15 by lane/restore-apple-fast-classical: Apple fast is paused, not abandoned (Andrew); opt-in, default off, Apple fast only.
    # p3-neighbors-cluster: the addresses are Python items, so they are read
    # here with the GIL held; the released body touches no PythonObject.
# TOMBSTONE: MOJOLEARN_ANN3_DIRECT_OUT (unmeasured opt-in arm: codes written by the device into the caller's array) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 418bb3c6c3.
    # Restore: git apply experiments/removed/MOJOLEARN_ANN3_DIRECT_OUT.expdel2-01-base.patch
    # RESTORED 2026-11-15 by lane/restore-apple-fast-classical: Apple fast is paused, not abandoned (Andrew); opt-in, default off, Apple fast only.
    # (2026-11-20, lane fx-ann-fit-nocopy: the arm's read moved into x_ann/ivf_pq_device.mojo `ivf_sq_build_device_ptr`.)
# TOMBSTONE: x_ann_py2mojo (dead native entry: a constant A/B probe nothing reads) deleted 2026-10-26 by f9b52032a; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_ann.patch
# TOMBSTONE: x_ann_knn_graph (dead native entry: no caller since the typed member calls replaced it) deleted 2026-12-05 by lane PREFIX; code recoverable at 19d9f68e68.
# TOMBSTONE: x_ann_py2mojo (dead native entry: a constant A/B probe nothing reads) deleted 2026-10-26 by f9b52032a; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_ann.patch
# TOMBSTONE: MOJOLEARN_IVF_PQ_RESIDENT_FIT_OFF (old path; one-vendor promotion, grid fg-ivf.json A7: the other vendor's A/B is owed) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at 699d5e93a1.
            # Restore: git apply experiments/removed/MOJOLEARN_IVF_PQ_RESIDENT_FIT_OFF.expdel2-01-base.patch

# ---- from bindings/_mojolearn_x_ann_host.mojo
# TOMBSTONE: `_query_status` (the host refine export's two-span finite status scan; its one caller) deleted
# 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at 58cce46b3a. The same scan runs in
# x_ann/ops_entry_host.mojo `ann_refine_host_run`.
# TOMBSTONE: x_ann_py2mojo (dead native entry: a constant A/B probe nothing reads) deleted 2026-10-26 by f9b52032a; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_ann.patch
# TOMBSTONE: x_ann_knn_graph (dead native entry: no caller since the typed member calls replaced it) deleted 2026-12-05 by lane PREFIX; code recoverable at 19d9f68e68.
# TOMBSTONE: x_ann_py2mojo (dead native entry: a constant A/B probe nothing reads) deleted 2026-10-26 by f9b52032a; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_ann.patch

# ---- from bindings/_mojolearn_x_bayes.mojo
# TOMBSTONE: the by-name `x_bayes_run` and `x_bayes_diag` exports (made unnecessary: the doors call operations 0 and 1
# of this image's typed table `x_bayes_native_api_v1`, bayes/native_entry.mojo, the same bodies) deleted 2026-12-04 by
# lane typed-core-L8 wave 5; code recoverable at 7c3a48b88f.
# Restore: git show 7c3a48b88f:bindings/_mojolearn_x_bayes.mojo

# ---- from bindings/_mojolearn_x_bayes_host.mojo
# TOMBSTONE: the host image's by-name `x_bayes_run` export (no reader: the door runs bayes/run.mojo `run_host`
# in-image with the GIL released, bindings/bayes_mcmc_door.mojo `bayes_run`; the GPU image's name it mirrored is its
# typed table `x_bayes_native_api_v1` now) deleted 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at
# 7c3a48b88f.
# Restore: git show 7c3a48b88f:bindings/_mojolearn_x_bayes_host.mojo

# ---- from bindings/_mojolearn_x_causal.mojo
# TOMBSTONE: the by-name `x_causal_run` export (made unnecessary: the doors call operation 0 of this image's typed
# table `x_causal_native_api_v1`, causal/native_entry.mojo, the same body) deleted 2026-12-04 by lane typed-core-L8
# wave 4f; code recoverable at 8eac0d111d.
# Restore: git show 8eac0d111d:bindings/_mojolearn_x_causal.mojo

# ---- from bindings/_mojolearn_x_cluster.mojo
# TOMBSTONE: x_cluster_py2mojo (dead native entry: a constant A/B probe nothing reads) deleted 2026-10-26 by 15b81c461; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_cluster.patch
# TOMBSTONE: x_cluster_py2mojo (dead native entry: a constant A/B probe nothing reads) deleted 2026-10-26 by 15b81c461; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_cluster.patch

# ---- from bindings/_mojolearn_x_cluster_host.mojo
# TOMBSTONE: x_cluster_py2mojo (dead native entry: a constant A/B probe nothing reads) deleted 2026-10-26 by 15b81c461; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_cluster.patch
# TOMBSTONE: x_cluster_py2mojo (dead native entry: a constant A/B probe nothing reads) deleted 2026-10-26 by 15b81c461; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_cluster.patch

# ---- from bindings/_mojolearn_x_cnn.mojo
# TOMBSTONE: MOJOLEARN_NN14_BOUNDED_IM2COL (opt-in arm, default off; record EXP:1943 read) deleted 2026-11-15 by lane/expdel2-25-neural; code recoverable at 9418a556ae.
# Restore: git apply experiments/removed/MOJOLEARN_NN14_BOUNDED_IM2COL.expdel2-25-neural.patch.
# TOMBSTONE: MOJOLEARN_AUTOGRAD_CNN_OFF (removed: tape is the only backward) deleted 2026-10-19 by ddd4fa509; code recoverable at ddd4fa509^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_CNN_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: autograd/rules_cnn.mojo and the device epoch imports (lane x8-cnn-on-executor) deleted 2026-11-09; code recoverable at f59d913b0b.
# Restore: git apply experiments/removed/X8_CNN_HAND_EPOCH.patch
# Restored 2026-11-09 by lane/r1-restore-measured-winners as ops cnn_conv_block / cnn_linear: rules_cnn.mojo's block and head
# VJPs (the same conv_block_backward_into / linear_backward_into calls) are autograd/rules_step_ops.mojo's
# CNN_CONV_BLOCK_TAG / CNN_LINEAR_TAG (autograd/cnn_block_op.mojo); the device epoch stays deleted.
# TOMBSTONE: x_cnn_conv_block_forward / _backward (non-resident) and the host x_cnn_numeric_mode alias (dead native entries: every caller uses the _r entries / x_cnn_host_numeric_mode) deleted 2026-10-26 by 352103272; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_cnn.patch
# TOMBSTONE: x_cnn_res_gather (the GPU entry; unused: no caller since lane x8, only python/mojolearn/tests/test_x_cnn_repeat.py) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/XCNN_RES_GATHER.patch
# TOMBSTONE: x_cnn_res_argmax (CNNClassifier.predict's device argmax; the classifier predicts on the x_sequence program executor since lane x8) deleted 2026-11-09 by lane/x8b-cnn-resident-predict; code recoverable at 7c9d9d5575.
# Restore: git apply experiments/removed/X8B_XCNN_RES_ARGMAX.patch
# TOMBSTONE: MOJOLEARN_IDN_CNN_BN_FUSE (DROPPED-noise) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
# Tried: x_cnn_batchnorm_forward_fused_m / x_cnn_batchnorm_backward_relu_m bindings.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CNN_BN_FUSE.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: x_cnn_fit_epoch_r / x_cnn_fit_epoch_d / x_cnn_fit_d / x_cnn_predict_r / x_cnn_epoch_rows / x_cnn_adam_hyper_d (CNNClassifier's hand epoch and resident predict; the classifier is a captured program on the executor, sequence/cnn_classifier_program.mojo) deleted 2026-11-09 by lane/x8-cnn-on-executor; code recoverable at f59d913b0b.
# Restore: git apply experiments/removed/X8_CNN_HAND_EPOCH.patch
# TOMBSTONE: x_cnn_conv_block_forward / _backward (non-resident) and the host x_cnn_numeric_mode alias (dead native entries: every caller uses the _r entries / x_cnn_host_numeric_mode) deleted 2026-10-26 by 352103272; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_cnn.patch
# TOMBSTONE: x_cnn_res_argmax deleted 2026-11-09 by lane/x8b-cnn-resident-predict; code recoverable at 7c9d9d5575.
# TOMBSTONE: MOJOLEARN_IDN_CNN_BN_FUSE (DROPPED-noise) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
        # Tried: the two fused BatchNorm module functions.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_CNN_BN_FUSE.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/_mojolearn_x_cnn_host.mojo
# TOMBSTONE: MOJOLEARN_NN14_BOUNDED_IM2COL (opt-in arm, default off; record EXP:1943 read) deleted 2026-11-15 by lane/expdel2-25-neural; code recoverable at 9418a556ae.
# Restore: git apply experiments/removed/MOJOLEARN_NN14_BOUNDED_IM2COL.expdel2-25-neural.patch.
# TOMBSTONE: the host fit-epoch helpers (epoch_rows_fill, adam_rows, widen_f32_into, widen_f32_list_into, sgd_hyper_rows, fit_epoch_r_into) deleted 2026-11-09 by lane/x8-cnn-on-executor; code recoverable at f59d913b0b.
# Restore: git apply experiments/removed/X8_CNN_HAND_EPOCH.patch
# TOMBSTONE: x_cnn_conv_block_forward / _backward (non-resident) and the host x_cnn_numeric_mode alias (dead native entries: every caller uses the _r entries / x_cnn_host_numeric_mode) deleted 2026-10-26 by 352103272; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_cnn.patch
# TOMBSTONE: x_cnn_res_argmax (CNNClassifier.predict's device argmax; the classifier predicts on the x_sequence program executor since lane x8) deleted 2026-11-09 by lane/x8b-cnn-resident-predict; code recoverable at 7c9d9d5575.
# Restore: git apply experiments/removed/X8B_XCNN_RES_ARGMAX.patch
# TOMBSTONE: x_cnn_res_gather (the CPU entry; unused: no caller since lane x8, only python/mojolearn/tests/test_x_cnn_repeat.py) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/XCNN_RES_GATHER.patch
# TOMBSTONE: x_cnn_conv_block_forward / _backward (non-resident) and the host x_cnn_numeric_mode alias (dead native entries: every caller uses the _r entries / x_cnn_host_numeric_mode) deleted 2026-10-26 by 352103272; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_cnn.patch
# TOMBSTONE: x_cnn_conv_block_forward / _backward (non-resident) and the host x_cnn_numeric_mode alias (dead native entries: every caller uses the _r entries / x_cnn_host_numeric_mode) deleted 2026-10-26 by 352103272; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_cnn.patch
# TOMBSTONE: x_cnn_res_argmax deleted 2026-11-09 by lane/x8b-cnn-resident-predict; code recoverable at 7c9d9d5575.

# ---- from bindings/_mojolearn_x_conformal.mojo
# TOMBSTONE: the by-name `x_conformal_run` export (made unnecessary: the doors call operation 0 of this image's typed
# table `x_conformal_native_api_v1`, conformal/native_entry.mojo, the same body) deleted 2026-12-04 by lane
# typed-core-L8 wave 5; code recoverable at 7c3a48b88f.
# Restore: git show 7c3a48b88f:bindings/_mojolearn_x_conformal.mojo

# ---- from bindings/_mojolearn_x_conformal_host.mojo
# TOMBSTONE: the host image's by-name `x_conformal_run` export (no reader: the door runs conformal/run.mojo
# `run_host` in-image with the GIL released, bindings/conformal_column_door.mojo `conf_run`; the GPU image's name it
# mirrored is its typed table `x_conformal_native_api_v1` now) deleted 2026-12-04 by lane typed-core-L8 wave 5; code
# recoverable at 7c3a48b88f.
# Restore: git show 7c3a48b88f:bindings/_mojolearn_x_conformal_host.mojo

# ---- from bindings/_mojolearn_x_decomp.mojo
# TOMBSTONE: MOJOLEARN_LU_FAST_SHARED_SUB (never measured, deleted) deleted 2026-11-09 by 0a1dfdf971; code recoverable at
# f59d913b0b (its reach counter x_decomp_shared_sub_count, with MOJOLEARN_CHOL_FAST_SHARED_SUB).
# Restore: git apply experiments/removed/MOJOLEARN_SCOPED_GEMM_AUDIT.patch
# TOMBSTONE: MOJOLEARN_MCD_FAST_ACTIVE_COMPACT (never measured, deleted) deleted 2026-11-09 by 45d8034353; code recoverable
# at f59d913b0b (the F06 reach counters mcd_experiment_count and mcd_fast_batch_count).
# Restore: git apply experiments/removed/MOJOLEARN_MCD_FAST_ACTIVE_COMPACT.patch
# TOMBSTONE: MOJOLEARN_MCD_FAST_G1_GRAM (its witnesses mcd_g1_gram_on, mcd_g1_gram_count, mcd_g1_gram_last) deleted 2026-11-08 by a2159de2cb; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/MOJOLEARN_MCD_FAST_G1_GRAM.patch
# TOMBSTONE: MOJOLEARN_MCD_ORDERED_COV (x_decomp_mcd_cov_reach, x_decomp_mcd_cov_probe, x_decomp_dev_mcd_cov) deleted 2026-11-08 by 65b756872d; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/MOJOLEARN_MCD_ORDERED_COV.patch
# TOMBSTONE: MOJOLEARN_LLE_FAST_DEV_LU (the w4 alias of `dev_lu_aux_py`; "x_decomp_dev_lu_aux" is now only the
# IDN_LU_RESIDENT entry) deleted 2026-11-08 by ed9ba6e7a1; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/MOJOLEARN_LLE_FAST_DEV_LU.patch
# TOMBSTONE: MOJOLEARN_TSVD_FAST_CHOLQR3 (DROPPED-slower) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: TSVD_QFIX's R from shifted CholeskyQR3 on the matrix unit (x_decomp/tsvd_fast.mojo) instead of the Householder TSQR; tsvd istella +19.9% (verdicts batch 6).
# Restore: git apply experiments/removed/MOJOLEARN_TSVD_FAST_CHOLQR3.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_MCD_FAST_G1_GRAM (mcd_g1_gram_on, mcd_g1_gram_count, mcd_g1_gram_last) deleted 2026-11-08 by a2159de2cb; code recoverable at 41ffcec665.
        # Restore: git apply experiments/removed/MOJOLEARN_MCD_FAST_G1_GRAM.patch
# TOMBSTONE: the manifold kit's named x_decomp entries (graph_*, dev_graph_*, barycenter_rows, lle_apply, lle_local, lle_iterate, lle_*_ordered, mds_fit, lanczos, dev_lanczos, eigh_tridiag, dev_eigh_tridiag, trisolve, dev_trisolve, dsum_sq, dev_dsum_sq, order_f, dev_order_f; now x_decomp table operations, x_decomp/descriptor_mani_schema.mojo) deleted 2026-11-12 by lane entangled-mkit; code recoverable at e561a66d6b.
        # Restore: git apply experiments/removed/x_decomp_mani_named_entries.patch
# TOMBSTONE: x_decomp_knn_select (device copy) (dead native entry: no live caller; the host twin stays) deleted 2026-10-26 by 01f30742f; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/x_decomp_knn_select.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: MOJOLEARN_IDN_OLS_R_TRISOLVE (loser: noise, ols taxi/istella avg ~0.98x, bits changed) deleted 2026-10-11 by c14beeda5; code recoverable at c14beeda5^.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_OLS_R_TRISOLVE.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
        # MinCovDet's fast_mcd and online LDA on the resident kit
        # (x_decomp/kit_device.mojo)
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
        # lane cpu2-l8-decomp: exact select reductions and the small stable order (x_decomp/select_*.mojo)
# TOMBSTONE: x_decomp_dev_upload_finite (lane a8c duplicate of op XD_DEV_UPLOAD_FINITE) folded into the op 2026-11-09 at integration; never reached main (lane/a8c-device-x-linear-prep-rfe@2141a3451b).
# TOMBSTONE: MOJOLEARN_MCD_ORDERED_COV (x_decomp_mcd_cov_reach, x_decomp_mcd_cov_probe, x_decomp_dev_mcd_cov) deleted 2026-11-08 by 65b756872d; code recoverable at 41ffcec665.
        # Restore: git apply experiments/removed/MOJOLEARN_MCD_ORDERED_COV.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: MOJOLEARN_RSVD_FAST_DIRECT_IN and MOJOLEARN_IDN_RSVD_DIRECT_IN (KEPT defaults, superseded: randomized_svd is one driver that reads M in place; their x_decomp_w4_flags entry had no other bit) deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
        # Restore: experiments/removed/A3_ADMISSION_HELPERS.patch.
        # lane/apple-fast-q-linalg (x_decomp/qfix.mojo): FAST quality repairs
        # (bits TSVD_QFIX 2, LU_QFIX 4, QOLD defines restore; bit 1 SVD_QFIX deleted)
# TOMBSTONE: MOJOLEARN_LLE_FAST_DEV_LU (its x_decomp_dev_lu_aux registration) deleted 2026-11-08 by ed9ba6e7a1; code recoverable at 41ffcec665.
        # Restore: git apply experiments/removed/MOJOLEARN_LLE_FAST_DEV_LU.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
        # Isomap / LLE graph builds (x_decomp/graph_device.mojo, lane hr2-graph-embed)
        # lane/apple-fast-gap-cls2: the random projections' FAST Apple fit
        # switches (x_decomp/resident.mojo GRP_CLS2_*; DEVSCAN FAST + Apple default)
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch

# ---- from bindings/_mojolearn_x_decomp_host.mojo
# TOMBSTONE: the manifold kit's named x_decomp entries (graph_*, dev_graph_*, barycenter_rows, lle_apply, lle_local, lle_iterate, lle_*_ordered, mds_fit, lanczos, dev_lanczos, eigh_tridiag, dev_eigh_tridiag, trisolve, dev_trisolve, dsum_sq, dev_dsum_sq, order_f, dev_order_f; now x_decomp table operations, x_decomp/descriptor_mani_schema.mojo) deleted 2026-11-12 by lane entangled-mkit; code recoverable at e561a66d6b.
        # Restore: git apply experiments/removed/x_decomp_mani_named_entries.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: MOJOLEARN_IDN_OLS_R_TRISOLVE (loser: noise, ols taxi/istella avg ~0.98x, bits changed) deleted 2026-10-11 by c14beeda5; code recoverable at c14beeda5^.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_OLS_R_TRISOLVE.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_decomp.patch

# ---- from bindings/_mojolearn_x_linear.mojo
# TOMBSTONE: x_linear_glm_ydom, x_linear_cls1_flags (dead native entries: constant / switch-word probes nothing reads) deleted 2026-10-26 by 44fc3b5bb; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_linear.patch
# TOMBSTONE: x_linear_glm_ydom, x_linear_cls1_flags (dead native entries: constant / switch-word probes nothing reads) deleted 2026-10-26 by 44fc3b5bb; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_linear.patch
# TOMBSTONE: x_linear_glm_ydom, x_linear_cls1_flags (dead native entries: constant / switch-word probes nothing reads) deleted 2026-10-26 by 44fc3b5bb; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_linear.patch

# ---- from bindings/_mojolearn_x_linear_host.mojo
# TOMBSTONE: x_linear_glm_ydom, x_linear_cls1_flags (dead native entries: constant / switch-word probes nothing reads) deleted 2026-10-26 by 44fc3b5bb; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_linear.patch
# TOMBSTONE: x_linear_glm_ydom, x_linear_cls1_flags (dead native entries: constant / switch-word probes nothing reads) deleted 2026-10-26 by 44fc3b5bb; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_linear.patch

# ---- from bindings/_mojolearn_x_metrics.mojo
# TOMBSTONE: x_metrics_dev_put/_free/_live/_take_rows, x_metrics_py2mojo_core, x_metrics_idn_fam2 (dead native entries: no public call reaches them) deleted 2026-10-26 by c209716bf; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_metrics.patch
# Lane vdf-xm-wire (2026-11-24): this image has no store of its own; it reads the ONE resident store, the
# x_prep image's (x_prep/store_slot.mojo), on that store's context (x_metrics/device.mojo `metrics_ctx`).
# TOMBSTONE: x_metrics_dev_put/_free/_live/_take_rows, x_metrics_py2mojo_core, x_metrics_idn_fam2 (dead native entries: no public call reaches them) deleted 2026-10-26 by c209716bf; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_metrics.patch
# TOMBSTONE: x_metrics_dev_put/_free/_live/_take_rows, x_metrics_py2mojo_core, x_metrics_idn_fam2 (dead native entries: no public call reaches them) deleted 2026-10-26 by c209716bf; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_metrics.patch

# ---- from bindings/_mojolearn_x_metrics_host.mojo
# TOMBSTONE: x_metrics_dev_put/_free/_live/_take_rows, x_metrics_py2mojo_core, x_metrics_idn_fam2 (dead native entries: no public call reaches them) deleted 2026-10-26 by c209716bf; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_metrics.patch
# TOMBSTONE: x_metrics_dev_put/_free/_live/_take_rows, x_metrics_py2mojo_core, x_metrics_idn_fam2 (dead native entries: no public call reaches them) deleted 2026-10-26 by c209716bf; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_metrics.patch

# ---- from bindings/_mojolearn_x_neighbors.mojo
# TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm, owner expdel2-05-base; non-owner sites) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at f379abdf05.
# Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-10-cluster.patch; record in docs/TOMBSTONES.md.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Hand-maintained (its generator was deleted 2026-12-03); bindings/_mojolearn_x_neighbors_host.mojo is the
# TOMBSTONE: MOJOLEARN_IDN_XN_SKETCH_CTR_OFF (old path, no A/B row; owner expdel2-15-cluster; non-owner sites) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at 847cbd32c1.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_XN_SKETCH_CTR_OFF.expdel2-10-cluster.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: xn_eigh, xn_knn_graph, x_neighbors_py2mojo_off (dead native entries: no live caller; KernelPCA and LabelPropagation run their own owners) deleted 2026-10-26 by 00d4488cf; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_neighbors.patch
# TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm, owner expdel2-05-base; non-owner sites) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at f379abdf05.
    # Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-10-cluster.patch; record in docs/TOMBSTONES.md.
    # The arm is gone: the flag reads 0, as the default did. Its readers
    # (bindings/mojolearn/_expansion_neighbors.py, bindings/neighbors_semi_native_door.mojo) are other lanes' files.
# TOMBSTONE: xn_eigh, xn_knn_graph, x_neighbors_py2mojo_off (dead native entries: no live caller; KernelPCA and LabelPropagation run their own owners) deleted 2026-10-26 by 00d4488cf; code recoverable at a88745022.
    # Restore: git apply experiments/removed/dead_entries_x_neighbors.patch
# TOMBSTONE: xn_eigh, xn_knn_graph, x_neighbors_py2mojo_off (dead native entries: no live caller; KernelPCA and LabelPropagation run their own owners) deleted 2026-10-26 by 00d4488cf; code recoverable at a88745022.
    # Restore: git apply experiments/removed/dead_entries_x_neighbors.patch
# TOMBSTONE: xn_eigh, xn_knn_graph, x_neighbors_py2mojo_off (dead native entries: no live caller; KernelPCA and LabelPropagation run their own owners) deleted 2026-10-26 by 00d4488cf; code recoverable at a88745022.
    # Restore: git apply experiments/removed/dead_entries_x_neighbors.patch
# TOMBSTONE: x_neighbors_purity_flags (dead native entry: no reader of the PURITY_3/PURITY_6 switch word) deleted 2026-10-26 by 1d3757533; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/x_neighbors_purity_flags.patch
# TOMBSTONE: MOJOLEARN_IDN_XN_UNIT_DEV_OFF (old path, no A/B row) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at 7107e38be7.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_XN_UNIT_DEV_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_XN_SKETCH_CTR_OFF (old path, no A/B row; owner expdel2-15-cluster; non-owner sites) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at 847cbd32c1.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_XN_SKETCH_CTR_OFF.expdel2-10-cluster.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/_mojolearn_x_neighbors_host.mojo
# TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm, owner expdel2-05-base; non-owner sites) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at f379abdf05.
# Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-10-cluster.patch; record in docs/TOMBSTONES.md.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Hand-maintained (its generator was deleted 2026-12-03); bindings/_mojolearn_x_neighbors.mojo is the GPU
# TOMBSTONE: MOJOLEARN_IDN_XN_SKETCH_CTR_OFF (old path, no A/B row; owner expdel2-15-cluster; non-owner sites) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at 847cbd32c1.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_XN_SKETCH_CTR_OFF.expdel2-10-cluster.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: xn_eigh, xn_knn_graph, x_neighbors_py2mojo_off (dead native entries: no live caller; KernelPCA and LabelPropagation run their own owners) deleted 2026-10-26 by 00d4488cf; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_neighbors.patch
# TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm, owner expdel2-05-base; non-owner sites) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at f379abdf05.
    # Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-10-cluster.patch; record in docs/TOMBSTONES.md.
    # The arm is gone: the flag reads 0, as the default did. Its readers
    # (bindings/mojolearn/_expansion_neighbors.py, bindings/neighbors_semi_native_door.mojo) are other lanes' files.
# TOMBSTONE: xn_eigh, xn_knn_graph, x_neighbors_py2mojo_off (dead native entries: no live caller; KernelPCA and LabelPropagation run their own owners) deleted 2026-10-26 by 00d4488cf; code recoverable at a88745022.
    # Restore: git apply experiments/removed/dead_entries_x_neighbors.patch
# TOMBSTONE: xn_eigh, xn_knn_graph, x_neighbors_py2mojo_off (dead native entries: no live caller; KernelPCA and LabelPropagation run their own owners) deleted 2026-10-26 by 00d4488cf; code recoverable at a88745022.
    # Restore: git apply experiments/removed/dead_entries_x_neighbors.patch
# TOMBSTONE: xn_eigh, xn_knn_graph, x_neighbors_py2mojo_off (dead native entries: no live caller; KernelPCA and LabelPropagation run their own owners) deleted 2026-10-26 by 00d4488cf; code recoverable at a88745022.
    # Restore: git apply experiments/removed/dead_entries_x_neighbors.patch
# TOMBSTONE: x_neighbors_purity_flags (dead native entry: no reader of the PURITY_3/PURITY_6 switch word) deleted 2026-10-26 by 1d3757533; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/x_neighbors_purity_flags.patch
# TOMBSTONE: MOJOLEARN_IDN_XN_UNIT_DEV_OFF (old path, no A/B row) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at 7107e38be7.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_XN_UNIT_DEV_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_XN_SKETCH_CTR_OFF (old path, no A/B row; owner expdel2-15-cluster; non-owner sites) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at 847cbd32c1.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_XN_SKETCH_CTR_OFF.expdel2-10-cluster.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/_mojolearn_x_prep.mojo
# TOMBSTONE: x_prep_calib_folds, x_prep_maxabs_pool, x_prep_py2mojo (dead native entries: constant / reach probes nothing reads) deleted 2026-10-26 by bb4259d55; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_prep.patch
# TOMBSTONE: MOJOLEARN_X_PREP_FAST_UNIQUE_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at c370817612.
# Restore: git apply experiments/removed/MOJOLEARN_X_PREP_FAST_UNIQUE_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_SPLINE_FAST_FUSED_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at a9826a67a5.
# Restore: git apply experiments/removed/MOJOLEARN_SPLINE_FAST_FUSED_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C08_ORDINAL_FT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 46115a2bb3.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C08_ORDINAL_FT.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C08_ONEHOT_FT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 59c24bdf40.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C08_ONEHOT_FT.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C56_LDA_INPUT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 859362ebd3.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C56_LDA_INPUT.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C04_LDA (opt-in arm, EXP:1532 DROPPED-serial) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 93b7a49f96.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C04_LDA.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_GRAM_ROWTILE (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at ba54f83c9b.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_GRAM_ROWTILE.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_LAB_UNIQUE_HIST, MOJOLEARN_IDN_LAB_CODES_DIRECT, MOJOLEARN_IDN_LAB_ONE_ENTRY (losers: label-encoder 2.1-2.6x, label-binarizer istella 1.15-1.39x slower, NV + AMD) deleted 2026-10-11 by de9ce7b39; code recoverable at de9ce7b39^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LAB_UNIQUE_HIST_CODES_DIRECT_ONE_ENTRY.patch
# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_prep.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
# TOMBSTONE: lane fg-knn-nb G3 `x_prep_run_ranges_host` (MOJOLEARN_XPREP_NO_SLOT_HOP) deleted 2026-10-09
        # (lane postmerge-act-2): slower on the average, gaussian-nb istella NV 1.25x / AMD 1.00x, taxi 1.02x / 1.03x
        # (nv n0630, amd a1090), accuracy SAME, same digests; code recoverable at main 5c137b55e.
# TOMBSTONE: lane fg-knn-nb G5 `x_prep_device_codes` probe (MOJOLEARN_XPREP_DEVICE_CODES) deleted 2026-10-09
        # (lane postmerge-act-2): SLOWER, gaussian-nb istella NV 1.29x / AMD 1.12x, taxi 1.70x / 1.35x (nv n0631, amd a1091),
        # accuracy SAME, same digests; code recoverable at main 5c137b55e.
# TOMBSTONE: x_prep_calib_folds, x_prep_maxabs_pool, x_prep_py2mojo (dead native entries: constant / reach probes nothing reads) deleted 2026-10-26 by bb4259d55; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_prep.patch
# TOMBSTONE: x_prep_calib_folds, x_prep_maxabs_pool, x_prep_py2mojo (dead native entries: constant / reach probes nothing reads) deleted 2026-10-26 by bb4259d55; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_prep.patch

# ---- from bindings/_mojolearn_x_prep_host.mojo
# TOMBSTONE: x_prep_calib_folds, x_prep_maxabs_pool, x_prep_py2mojo (dead native entries: constant / reach probes nothing reads) deleted 2026-10-26 by bb4259d55; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_prep.patch
# TOMBSTONE: MOJOLEARN_CLASSICAL_C08_ORDINAL_FT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 46115a2bb3.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C08_ORDINAL_FT.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C08_ONEHOT_FT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 59c24bdf40.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C08_ONEHOT_FT.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C56_LDA_INPUT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 859362ebd3.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C56_LDA_INPUT.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CLASSICAL_C04_LDA (opt-in arm, EXP:1532 DROPPED-serial) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 93b7a49f96.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C04_LDA.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_GRAM_ROWTILE (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at ba54f83c9b.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_GRAM_ROWTILE.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_LAB_UNIQUE_HIST, MOJOLEARN_IDN_LAB_CODES_DIRECT, MOJOLEARN_IDN_LAB_ONE_ENTRY (losers: label-encoder 2.1-2.6x, label-binarizer istella 1.15-1.39x slower, NV + AMD) deleted 2026-10-11 by de9ce7b39; code recoverable at de9ce7b39^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LAB_UNIQUE_HIST_CODES_DIRECT_ONE_ENTRY.patch
# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_prep_host.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
# TOMBSTONE: x_prep_calib_folds, x_prep_maxabs_pool, x_prep_py2mojo (dead native entries: constant / reach probes nothing reads) deleted 2026-10-26 by bb4259d55; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_prep.patch
        # lane idn-int-prep: the host column runs the same programs as the
        # IDENTICAL device binding (x_prep/label_fast.mojo, x_prep/blocked.mojo)

# ---- from bindings/_mojolearn_x_seqmc.mojo
# TOMBSTONE: the by-name `x_seqmc_run` export (made unnecessary: the door calls operation 0 of this image's typed
# table `x_seqmc_native_api_v1`, seqmc/native_entry.mojo, the same body) deleted 2026-12-04 by lane typed-core-L8
# wave 5; code recoverable at c5e9cee502.
# Restore: git show c5e9cee502:bindings/_mojolearn_x_seqmc.mojo

# ---- from bindings/_mojolearn_x_seqmc_host.mojo
# TOMBSTONE: the host image's by-name `x_seqmc_run` export (no reader: the door runs seqmc/run.mojo `run_host`
# in-image with the GIL released, bindings/seqmc_unpack.mojo `seq_run`; the GPU image's name it mirrored is its typed
# table `x_seqmc_native_api_v1` now) deleted 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at c5e9cee502.
# Restore: git show c5e9cee502:bindings/_mojolearn_x_seqmc_host.mojo

# ---- from bindings/_mojolearn_x_sequence.mojo
# TOMBSTONE: sched_exp_block (MOJOLEARN_SCHED_FAST_TABLE) (dead native entry: no Python reader since the schedules went native; MOJOLEARN_SCHED_FAST_TABLE went with it) deleted 2026-10-26 by 9552c0ecb; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/sched_exp_block.patch
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (`sequence/small_mlp_entry_device.mojo`, the SmallMLPTrainer program's publication in the neural entry table).
# TOMBSTONE: MOJOLEARN_SEQ_MOE_DEVICE_IO_OFF (old path, A/B owed and never run) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 193542c352.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_MOE_DEVICE_IO_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_sequence.patch
# TOMBSTONE: sched_exp_block (dead native entry: no Python reader since the schedules went native; MOJOLEARN_SCHED_FAST_TABLE went with it) deleted 2026-10-26 by 9552c0ecb; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/sched_exp_block.patch
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
        # the operation session (autograd/ops_api.mojo)
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
        # the resident optimizer state (sequence/opt_resident.mojo)

# ---- from bindings/_mojolearn_x_sequence_host.mojo
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (`sequence/small_mlp_entry_host.mojo`, the SmallMLPTrainer program's publication in the neural entry table).
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_sequence.patch
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
        # the operation session (autograd/ops_api.mojo)
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch

# ---- from bindings/_mojolearn_x_survival.mojo
# TOMBSTONE: the by-name `x_survival_run` export (made unnecessary: the doors call operation 0 of this image's typed
# table `x_survival_native_api_v1`, survival/native_entry.mojo, the same body) deleted 2026-12-04 by lane typed-core-L8
# wave 4g; code recoverable at 6e26059c6a.
# Restore: git show 6e26059c6a:bindings/_mojolearn_x_survival.mojo

# ---- from bindings/_mojolearn_x_survival_host.mojo
# TOMBSTONE: the host image's by-name `x_survival_run` export (no reader: the door runs survival/run.mojo `run_host`
# in-image with the GIL released, bindings/survival_unpack.mojo `surv_run`) deleted 2026-12-04 by lane typed-core-L8
# wave 4g; code recoverable at 6e26059c6a.
# Restore: git show 6e26059c6a:bindings/_mojolearn_x_survival_host.mojo

# ---- from bindings/_mojolearn_x_survx.mojo
# TOMBSTONE: the by-name `x_survx_run` export (made unnecessary: the doors call operation 0 of this image's typed
# table `x_survx_native_api_v1`, survx/native_entry.mojo, the same body) deleted 2026-12-04 by lane typed-core-L8
# wave 5; code recoverable at d65148101f.
# Restore: git show d65148101f:bindings/_mojolearn_x_survx.mojo

# ---- from bindings/_mojolearn_x_survx_host.mojo
# TOMBSTONE: the host image's by-name `x_survx_run` export (no reader: the doors run the host column in-image with
# the GIL released, bindings/survx_run_door.mojo; the GPU image's name it mirrored is its typed table
# `x_survx_native_api_v1` now) and the host request runners behind it (survx/reads.mojo `survx_run_host`, survx/aj.mojo
# `aj_fit_run_host` / `aj_publish`, survx/finegray.mojo `fg_expand_run_host`) deleted 2026-12-04 by lane typed-core-L8
# wave 5; code recoverable at b3f99d47dd.

# ---- from bindings/_mojolearn_x_trees.mojo
# TOMBSTONE: x_trees_dart_idn (dead native entry: a capability probe nothing reads; the DART owner probes x_trees_dart_open) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch

# ---- from bindings/_mojolearn_x_trees_host.mojo
# TOMBSTONE: x_trees_dart_idn (dead native entry: a capability probe nothing reads; the DART owner probes x_trees_dart_open) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_trees.patch

# ---- from bindings/admitted_input_unpack.mojo
# TOMBSTONE: labels_empty / labels_vector / trees_empty (bindings/classical_labels_door.mojo) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
    # Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
# TOMBSTONE: door_rows_host (bindings/device_rows_door.mojo, the DeviceRows
    # materialize: device gather, download, host scan, kernel re-upload) deleted
    # 2026-11-08 by lane a5-admit-core-followup; code recoverable at f7d10d2b09.
    # Restore: experiments/removed/A5_DOOR_ROWS_HOST.patch.

# ---- from bindings/agglo_native_boundary_door.mojo
# TOMBSTONE: AggloBindings, `agglo_solver_run` / `agglo_cluster_run` / `agglo_zero_rows_run`,
# AggloReferenceOwner, AggloHolder (the model's `_resident_holder`), their pins functions,
# `agglo_holder*`, `agglo_release`, `agglo_fresh_holder`, `_agglo_prepare`, `agglo_reference_owner`,
# `agglo_mint` and `agglo_reference_labels` deleted by lane typed-core-L4 wave 4d: AgglomerativeClustering's
# fit and predict are an adapter over the hierarchy member, whose state owns the reference rows and their

# ---- from bindings/arena_prog_native_door.mojo
# TOMBSTONE: `prep_run_words` and the native-stage-word arm of this runner (the classifier owner's
    # path) deleted 2026-11-12 by lane entangled-programs: the classifier program runs typed
    # (core/prep_classify_prog_run.mojo `cls_prog_execute`); code recoverable at e561a66d6b.
# TOMBSTONE: MOJOLEARN_XPREP_FAST_OUT_OFF (NOISE: B kept large outputs as host words on a binding with an output region; A/B abn9 NVIDIA L40S, 48 cells 0.91-1.13 arm/base, median 1.00) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_OUT_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
# TOMBSTONE: MOJOLEARN_XPREP_FAST_DIRECT_OFF (B arm loses: host-arena staging of large inputs; A/B abn9 NVIDIA L40S, 48 cells 0.96-17.38 arm/base, median 1.75, 34 slower) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_DIRECT_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: lane fg-knn-nb G3 (MOJOLEARN_XPREP_NO_SLOT_HOP, x_prep_run_ranges_host host spans) deleted 2026-10-09
                    # (lane postmerge-act-2): slower on the average, gaussian-nb istella NV 1.25x / AMD 1.00x, taxi 1.02x / 1.03x
                    # (nv n0668->n0630, amd a1066->a1090), accuracy SAME, same digests; code recoverable at main 5c137b55e.
# TOMBSTONE: `_metrics_run`, `_metrics_run_fields`, `_metrics_download` and `_metrics_execute` (the Python-record
# metric runner and the Python `x_metrics_run*` entry calls; no caller since the "x_metrics_run" door arm was
# deleted by lane pyout-metrics-cnn) deleted 2026-11-12 by lane entangled-programs; the native plan run is the
# typed `metrics_plan_execute` (core/arena_prog_run.mojo); code recoverable at e561a66d6b.
# TOMBSTONE: `_metrics_run_plan` (the runner over the selected mode's x_metrics image; its last caller, the
# accuracy door bindings/classical_labels_door.mojo `_accuracy_run`, moved to the typed entry
# core/metrics_cls_entry.mojo METRICS_CLS_ACCURACY in a3baf8327b) deleted 2026-12-04 by audit ASC (wave 6); its
# body was `metrics_run_plan_entries(plan, inputs, metric_route_entries(mode, context), context)`; code
# recoverable at adb68c8299.
# TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
# TOMBSTONE: the "x_metrics_run" arm (Python `_expansion_metrics._Prog` programs; every x_metrics program
        # is now built and run natively through `_metrics_run_plan`/`_metrics_run`, and x_metrics connects no
        # Python program class) deleted 2026-11-11 by lane pyout-metrics-cnn; code recoverable at 6f82d0255d.

# ---- from bindings/autograd_model_checkpoint_pyapi_pack.mojo
# TOMBSTONE: the ops_* per-op session doors and lamb_step_py (dead native entries: reached only through their deleted exports) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_sequence.patch

# ---- from bindings/autograd_ops_frontend_pyapi_door.mojo
# TOMBSTONE: MOJOLEARN_SESSION_CALL_DESCRIPTOR (unmeasured B arm: every Session call through the descriptor; EXP:2395 RESTORED the direct typed call as default) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at 8fe6eaaa01.
# Restore: git apply experiments/removed/MOJOLEARN_SESSION_CALL_DESCRIPTOR.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_SESSION_CALL_DESCRIPTOR (B arm loses: every same-image Session call through the descriptor, zero-filled read-back arrays; A/B abn9 NVIDIA L40S, ops-session-step 2.63 -> 2.93 ms 1.11, program-run 1.00 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
# Restore: git apply experiments/removed/MOJOLEARN_SESSION_CALL_DESCRIPTOR.fx-verdicts7.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_SESSION_CALL_DESCRIPTOR (unmeasured B arm: every Session call through the descriptor; EXP:2395 RESTORED the direct typed call as default) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at 8fe6eaaa01.
        # Restore: git apply experiments/removed/MOJOLEARN_SESSION_CALL_DESCRIPTOR.patch; record in docs/TOMBSTONES.md.
        # RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_SESSION_CALL_DESCRIPTOR (B arm loses: every same-image Session call through the descriptor, zero-filled read-back arrays; A/B abn9 NVIDIA L40S, ops-session-step 2.63 -> 2.93 ms 1.11, program-run 1.00 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
        # Restore: git apply experiments/removed/MOJOLEARN_SESSION_CALL_DESCRIPTOR.fx-verdicts7.patch; record in docs/TOMBSTONES.md.
        # Lane fix-executor-session-rows (2026-11-13): the download writes
        # every element (rows x cols floats of this tensor), so the result
        # is made over UNINITIALIZED storage with its address in hand, as

# ---- from bindings/autograd_program_public_request_pyapi_pack.mojo
# TOMBSTONE: MOJOLEARN_PROGRAM_RUN_ENTRY (unmeasured B arm: the former program_execute_run chain; EXP:2394 RESTORED the run_program route as default) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at a435c824c4.
# Restore: git apply experiments/removed/MOJOLEARN_PROGRAM_RUN_ENTRY.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# Hot-path audit 2026-11-13 (BLOCK pack:47): the exact-type checks below
# compare against type objects the caller already holds (`tuple_type` is the
# TOMBSTONE: MOJOLEARN_PROGRAM_RUN_ENTRY (B arm loses: every fixed-shape Program.run on program_execute_run; A/B abn9 NVIDIA L40S, program-run 0.551 -> 0.603 ms, 1.10 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_PROGRAM_RUN_ENTRY.fx-verdicts7.patch; record in docs/TOMBSTONES.md.
    # Lane fix-program-run-per-call (2026-11-14): a run the full checks
    # below already admitted for this Program and Session, with neither
    # owner's dictionary nor class changed since, goes straight to the
# TOMBSTONE: MOJOLEARN_PROGRAM_RUN_ENTRY (B arm loses: every fixed-shape Program.run on program_execute_run; A/B abn9 NVIDIA L40S, program-run 0.551 -> 0.603 ms, 1.10 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_PROGRAM_RUN_ENTRY.fx-verdicts7.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/autograd_program_pyapi_door.mojo
# TOMBSTONE: MOJOLEARN_PROGRAM_RUN_ENTRY (unmeasured B arm: the former program_execute_run chain; EXP:2394 RESTORED the run_program route as default) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at a435c824c4.
# Restore: git apply experiments/removed/MOJOLEARN_PROGRAM_RUN_ENTRY.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_PROGRAM_RUN_ENTRY (B arm loses: every fixed-shape Program.run on program_execute_run; A/B abn9 NVIDIA L40S, program-run 0.551 -> 0.603 ms, 1.10 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
# Restore: git apply experiments/removed/MOJOLEARN_PROGRAM_RUN_ENTRY.fx-verdicts7.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_PROGRAM_RUN_ENTRY (unmeasured B arm: the former program_execute_run chain; EXP:2394 RESTORED the run_program route as default) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at a435c824c4.
    # Restore: git apply experiments/removed/MOJOLEARN_PROGRAM_RUN_ENTRY.patch; record in docs/TOMBSTONES.md.
    # RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_PROGRAM_RUN_ENTRY (B arm loses: every fixed-shape Program.run on program_execute_run; A/B abn9 NVIDIA L40S, program-run 0.551 -> 0.603 ms, 1.10 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_PROGRAM_RUN_ENTRY.fx-verdicts7.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: the ops_* per-op session doors and lamb_step_py (dead native entries: reached only through their deleted exports) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_sequence.patch

# ---- from bindings/autograd_pyapi_door.mojo
# TOMBSTONE: the ops_* per-op session doors and lamb_step_py (dead native entries: reached only through their deleted exports) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_sequence.patch

# ---- from bindings/autograd_session_public_request_pyapi_pack.mojo
# TOMBSTONE: MOJOLEARN_SESSION_CALL_DESCRIPTOR (unmeasured B arm: every Session call through the descriptor; EXP:2395 RESTORED the direct typed call as default) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at 8fe6eaaa01.
# Restore: git apply experiments/removed/MOJOLEARN_SESSION_CALL_DESCRIPTOR.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_SESSION_CALL_DESCRIPTOR (B arm loses: every same-image Session call through the descriptor, zero-filled read-back arrays; A/B abn9 NVIDIA L40S, ops-session-step 2.63 -> 2.93 ms 1.11, program-run 1.00 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
# Restore: git apply experiments/removed/MOJOLEARN_SESSION_CALL_DESCRIPTOR.fx-verdicts7.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_SESSION_CALL_DESCRIPTOR (B arm loses: every same-image Session call through the descriptor, zero-filled read-back arrays; A/B abn9 NVIDIA L40S, ops-session-step 2.63 -> 2.93 ms 1.11, program-run 1.00 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_SESSION_CALL_DESCRIPTOR.fx-verdicts7.patch; record in docs/TOMBSTONES.md.
    # The same admission `session_public_native_v1` applies on entry:
    # the scope words name this registry image and this executor kind.

# ---- from bindings/byte_lm_host_compat_pyapi_door.mojo
# TOMBSTONE: byte_lm_run (dead native entry: v1 default-shape ABI, only caller tools/byte_lm_config_binding_check.py, deleted with it) deleted 2026-11-18 by lane/fx-dead-small; code recoverable at 7c1aad6561.
# Restore: git apply experiments/removed/byte_lm_run.patch
# TOMBSTONE: byte_lm_run (dead native entry: v1 default-shape ABI, only caller tools/byte_lm_config_binding_check.py, deleted with it) deleted 2026-11-18 by lane/fx-dead-small; code recoverable at 7c1aad6561.

# ---- from bindings/byte_lm_host_trainer_native_door.mojo
# TOMBSTONE: LanguageModelHostTrainer (construct, from_state, train_step, loss, m, v, gradient,
        # completed_steps) deleted 2026-11-22 by lane neural-consolidate: the same composed host step
        # (training/byte_lm_host_execution.mojo byte_host_train_native) is LanguageModelTrainer(device="cpu"),
        # bit for bit; code recoverable at the lane's parent commit.

# ---- from bindings/byte_lm_trainer_native_door.mojo
# TOMBSTONE: the binding's `while k < n_steps` step driver (the opening step, 'full' results and the stateless route one call each, the rest through operation 12) deleted 2026-11-09 by lane x7-byte-lm-on-executor; code recoverable at the deletion commit's parent.
# Restore: git apply experiments/removed/BYTE_LM_HAND_STEP.patch
# TOMBSTONE: MOJOLEARN_BYTE_LM_LOGITS_ZERO_FILL (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_BYTE_LM_LOGITS_ZERO_FILL.ab-prep.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_BYTE_LM_FAST_LOGITS_HUGEPAGE (LOSS, A/B round 2 NVIDIA L40S: lm-forward 21.96 -> 25.73 ms, 1.17) deleted 2026-11-19 by lane/fx-verdicts4; code recoverable at 8f3f639b13.
        # Restore: git apply experiments/removed/MOJOLEARN_BYTE_LM_FAST_LOGITS_HUGEPAGE.patch; record in docs/TOMBSTONES.md.
        # The store's memoryview is one C-API call (PyMemoryView_FromObject
        # through the CPython table, as `classical_wrap_admitted_layout`
        # makes `_mv`), its "f" cast the `memoryview.cast` descriptor with
# TOMBSTONE: MOJOLEARN_BYTE_LM_LOGITS_ZERO_FILL (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_BYTE_LM_LOGITS_ZERO_FILL.ab-prep.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_BYTE_LM_FAST_LOGITS_HUGEPAGE (LOSS: a fresh resident logits store advised for transparent huge
# pages before the download first-touches it; A/B round 2, NVIDIA L40S, wheel 0c68d6cd27, job
# nvc-ab-20261119T154232Z-0642a5, base and arm in one job, digests and quality equal: lm-forward 21.96 -> 25.73 ms
# (1.17; the row's three bases in the job 21.35-21.96), lm-train-step 1.00, transformer-forward 0.99; fresh-store
# driver shapes 32 MiB 13.73 -> 14.31, 64 MiB 28.23 -> 29.03, 2.3 MiB 4.77 -> 4.44) deleted 2026-11-19 by
# TOMBSTONE: MOJOLEARN_BYTE_LM_LOGITS_ZERO_FILL (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_BYTE_LM_LOGITS_ZERO_FILL.ab-prep.patch; record in docs/TOMBSTONES.md.
    # pinned once at connect (hot-path audit NOTE door:1437)
# TOMBSTONE: MOJOLEARN_BYTE_LM_LOGITS_ZERO_FILL (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_BYTE_LM_LOGITS_ZERO_FILL.ab-prep.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/causal_checkpoint_door.mojo
# TOMBSTONE: MOJOLEARN_CHECKPOINT_FAST_F16_WIDEN_HOST (unmeasured opt-in plumbing arm: no board row reaches it) deleted 2026-11-24 by lane/ab-outcome-3 (o3-nseq); code recoverable at f61bec9e57.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CHECKPOINT_FAST_F16_WIDEN_HOST.ab-outcome-3.patch
    # (B widened a C-ordered source on the host with core/causal_checkpoint_impl.mojo checkpoint_widen_halves, which
    # stays: the safetensors reader's widening above uses it.)

# ---- from bindings/causal_lm_public_door.mojo
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF (old path no faster: NV L40S 2 cells, median 1.00) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at 1e8aa88da1.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF.ab-outcome-2.patch
#   -D MOJOLEARN_EXPERIMENT_GENERATION_ROUTE_TRACE  route witness print (was =1)
# TOMBSTONE: MOJOLEARN_IDN_LM_RESIDENT_GENERATE (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 29fe2d5748.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LM_RESIDENT_GENERATE.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_MAMBA12_FORWARD_COPIES_OLD (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 2e9d66525c.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_MAMBA12_FORWARD_COPIES_OLD.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
    # RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_IDN_MAMBA12_FORWARD_COPIES_OLD (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-mamba; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_MAMBA12_FORWARD_COPIES_OLD.ab-prep.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_MAMBA12_FORWARD_DOOR_OLD (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at f1c5239d24.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MAMBA12_FORWARD_DOOR_OLD.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_IDN_MAMBA12_FORWARD_DOOR_OLD (removed without measurement: plumbing, rule 2026-11-22; the four-hop neural door -> causal_layer_run_fields -> _causal_layer_run_bound -> table chain to the same table call) deleted 2026-11-23 by lane/ab-prep-mamba; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_MAMBA12_FORWARD_DOOR_OLD.ab-prep.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
            # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: the Mamba-2 public-step workspace (MAMBA2_WORKSPACE_STEP route) (moved onto the block step op, lane x5-mamba-on-executor) deleted 2026-11-09 by 08332f3665; code recoverable at 25e5650c14.
        # Restore: git apply experiments/removed/X5_MAMBA_PER_CALL_BODIES.patch
        # The Mamba image's state entry through the CausalLM entry table:
        # one route for every tier and profile (the provider-capsule and
        # Python-entry arms ran this same mamba_state operation; both
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
            # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF (old path no faster: NV L40S 2 cells, median 1.00) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at 1e8aa88da1.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF.ab-outcome-2.patch
# TOMBSTONE: MOJOLEARN_GENERATION_NATIVE_ENGINE_OFF (old path no faster: NV L40S 2 cells, median 1.00) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at 070015d016.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GENERATION_NATIVE_ENGINE_OFF.ab-outcome-2.patch
# TOMBSTONE: MOJOLEARN_NEURAL_NATIVE_DISPATCH_OFF (removed without measurement: plumbing, rule 2026-11-22; the by-name CPython entry calls ran the same compiled entries with the same words) deleted 2026-11-23 by lane/ab-prep-neural; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NEURAL_NATIVE_DISPATCH_OFF.patch; record in docs/TOMBSTONES.md.
    # The model half is typed (`causal_engine_candidate`: a local fp32 model
    # of a known kind with its providers admitted; before, seven reads of the
    # model record and its entry registry per public forward).
# TOMBSTONE: transformer_resident_lm_read / transformer_resident_lm_sampling_read (REFACTORED: CausalLM reads run as the decode program, transformer/causal_lm_program.mojo) deleted 2026-11-09 by lane/x45c-causal-generate-program-decode; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/CAUSAL_GENERATE_RESIDENT_READS.patch; record in docs/TOMBSTONES.md.
# (Moved here from providers/python/transformer_resident_pyapi.mojo, deleted
# by lane causal-lm-sessions-native when its provider arms became session-table calls.)
# TOMBSTONE: MOJOLEARN_EXPERIMENT_RESIDENT_SAMPLING_FP32 (the fp32 compensated sampling stream; B arm owed, no A/B
    # recorded in four weeks) deleted 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_EXPERIMENT_RESIDENT_SAMPLING_FP32.purge-neural.patch
# TOMBSTONE: MOJOLEARN_EXPERIMENT_GENERATION_ROUTE_LEGACY (LOSER: NV L40S 2 cells, median 2.29, mojolearn-162m generate 887 -> 2978 ms (3.36)) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_EXPERIMENT_GENERATION_ROUTE_LEGACY.ab-outcome-2.patch
# TOMBSTONE: the resident greedy shortcut of generate (REFACTORED: generate reads the decode program like every stream) deleted 2026-11-09 by lane/x45c-causal-generate-program-decode; code recoverable at 5b5490960d.
    # Restore: git apply experiments/removed/CAUSAL_GENERATE_RESIDENT_READS.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/cfb_agglo_door.mojo
# TOMBSTONE: `_agglo_legacy`, `_fit_copy`, `_agglo_x` and `_agglo_fit` (the door's own fit: fresh output
# arrays, the solver / x_cluster / zero-row provider calls, the `_fit_X` copy, the resident mint) deleted by
# lane typed-core-L4 wave 4d: the public fit is an adapter over the hierarchy member
# (bindings/member_hierarchy_boundary_door.mojo `agglo_public_fit`; same kernels and requests, run by
# hierarchy/hierarchy_member.mojo `_fit_solver` / `_fit_tree`). Restore: code recoverable at 5f585a7657.

# ---- from bindings/cfb_spectral_admit_unpack.mojo
# TOMBSTONE: the family_view + float64 widen + serial cfb_f64_to_i32 cast (core/cfb_impl.mojo) deleted 2026-11-09 by lane a6-device-x-family-classical; code recoverable at f59d913b0b.
    # Restore: experiments/removed/A6_FAMILY_VIEW.patch. The multi-dtype
    # admission (bindings/admitted_input_unpack.mojo admit_typed) casts once in parallel.
# TOMBSTONE: P1_SPECTRAL_TOCOO (removed: the caller's own tocoo() / toarray() inside spectral fit and predict) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_SPECTRAL_TOCOO.patch.
# P1 (audit A #4): _tocoo removed. It looked up and called the caller's
# own `tocoo()` (SciPy's Python conversion, or any object's method) inside
# fit. A sparse input is now an exact SciPy container read natively from its
# TOMBSTONE: cfb_spectral.mojo second host scans after admission (four sites) deleted 2026-11-09 by lane a8d-device-x-decomp-manifold; code recoverable at 0ce88411d3.
    # Restore: experiments/removed/A8D_DECOMP_MANIFOLD_HOST_FINITE.patch.
    # Lane a8d: the finiteness refusal is the admission's own (tested in the
    # cast pass, or one parallel scan of a borrowed X, or in a fold's
    # gather), not a second scan after it; the same sentence.

# ---- from bindings/cfb_spectral_door.mojo
# TOMBSTONE: `spectral_assignment_run`, `spectral_assignment_pack` (the inlined assignment UNPACK/PACK) and
# `cfb_borrow_copy` deleted by lane typed-core-L4 wave 5: SpectralClustering's fit is an adapter over the Spectral
# member (bindings/member_spectral_boundary_door.mojo `spectral_public_fit`), which runs the assignment
# entry on its route and keeps `_fit_X` by the same rule (MEMBER_REFS_LENT). Recoverable at d8227f9461.
# TOMBSTONE: `_dense_coo`, `_dense_coo_span` (the float32 COO count / fill of a built affinity) and `_rbf_affinity`
# (the x_decomp RBF cells into a public or native affinity) deleted by lane typed-core-L4 wave 5b: their one live
# caller was `_se_execute` (`_dense_coo` had none); the member's `_se_coo` and `_rbf_affinity`
# (spectral/spectral_member.mojo) run the same preparation and x_decomp requests. Whole-repo rg: no other
# caller. Recoverable at the parent of the commit that removed them.
# TOMBSTONE: `_sc_fit`, `_sc_resident`, `_sc_predict` (SpectralClustering's own fit, resident lease and Nystrom
# predict) deleted by lane typed-core-L4 wave 5: the class is an adapter over the Spectral member
# (bindings/member_spectral_boundary_door.mojo `spectral_public_fit` / `spectral_public_predict`: the same
# fit, assignment, preparation, x_decomp and predict entries with the same requests; the held member state keeps
# its own resident prediction state). Recoverable at d8227f9461.
# TOMBSTONE: `_se_fit`, `_se_execute` and `_se_scope_slot` (SpectralEmbedding's fit and the function form's
# shared body, the dataset route's resident-store slot) deleted by lane typed-core-L4 wave 5b: the class's fit and
# `spectral_embedding` are adapters over the Spectral member, kind 1 (bindings/member_spectral_boundary_door.mojo
# `se_public_fit`, `se_public_function`, `_se_store_slot`; spectral/spectral_member.mojo `_fit_se_rows`: the same
# fit entry's EMBED requests, the same preparation and x_decomp entries, the same refusals). Recoverable at the
# TOMBSTONE: `_se_device_affinity` (the fused 'rbf' / 'precomputed_nearest_neighbors' route on an image with
# SPECTRAL_CAP_AFFINITY, lane vdf-misc3) deleted by lane typed-core-L4 wave 5b: the member's fused route
# (spectral/spectral_member.mojo `_fit_se_rows`, the same SPECTRAL_RBF / SPECTRAL_KNN requests, declining where
# this declined; no affinity download for the function form) carries it. Recoverable at the parent of the commit
# that removed it.

# ---- from bindings/classical_arrays_door.mojo
# TOMBSTONE: classical_host_f32 (superseded by the one admission path) deleted 2026-11-08 by lane consol-a0-admission; code recoverable at ef4bce3a7e.
# Restore: experiments/removed/A0_ADMISSION_HELPERS.patch. Its body is
# bindings/admitted_input_unpack.mojo `admit_x(source, ndim, name, context, ...)`, same signature.
# TOMBSTONE: classical_host_weights (zero callers) deleted 2026-11-08 by lane consol-a0-admission; code recoverable at ef4bce3a7e.
# Restore: experiments/removed/A0_ADMISSION_HELPERS.patch. sample_weight is admitted by
# bindings/admitted_input_unpack.mojo `admit_weights`.
# TOMBSTONE: classical_host_weights (orphan function: no caller) deleted 2026-11-08 by 7b2e1d1d83; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_entries_orphan_functions.patch

# ---- from bindings/classical_labels_door.mojo
# TOMBSTONE: labels_helper / labels_call (the base binding's `_buffer._native` callables in the `labels_helpers` context table, one PyObject_CallObject per step) deleted 2026-11-09 by lane s1-shared-state-hardening-and-selector; code recoverable at 91863cfb35^ (244c15e707).
# Restore: experiments/removed/S1_LABELS_PY_CALL_SELECTOR.patch.
#
# Native numerical route/ownership lives in labels_descriptor_boundary.
# TOMBSTONE: labels_empty / labels_vector / LabelsView / labels_view / labels_check_rank / labels_shape_repr / _view_of_array / _view_of_buffer / _any_contiguous_address / LabelsMatrix / labels_f32 / labels_f32_view / labels_forest_layout / labels_all_finite / labels_check_sample_weight / labels_prepare_weights (the second admission path, and its trees_* aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
# labels_itemsize (a second copy of admitted_width) deleted 2026-11-12 by lane admitted-x-view:
# bindings/admitted_input_run.mojo admitted_width is the one Array item width.
# TOMBSTONE: labels_cast / trees_cast py_call into the base binding's cast_elements deleted 2026-11-08 by lane a1-admit-trees-labels; code recoverable at f7d10d2b09.
    # Restore: experiments/removed/A1_ADMIT_TREES_LABELS.patch.
# TOMBSTONE: labels_decode_labels per-row Python append loop (removed: one native list fill) deleted 2026-11-09 by lane p2-labels-lists-arrays; code recoverable at e68654a757.
    # Restore: git apply experiments/removed/P2_LABELS_LISTS_ARRAYS.patch
    # Classes the gathers cannot carry (str / bool / object, or ints outside
    # int64): ONE presized list filled in C from the int64 code words
    # (p3_decode_list). Lane p2-labels-lists-arrays: the per-row Python
# TOMBSTONE: the accuracy program's build, run and result read in this door (`_accuracy_run` over
# `_metrics_run_plan` / `metrics_run_plan_entries` with a Python program context, and `_accuracy_codes`' arena
# reads) deleted 2026-12-04 by lane SC (wave 6): the typed entry core/metrics_cls_entry.mojo METRICS_CLS_ACCURACY
# runs the same plan (still built in `_accuracy_codes`) on the same route with the same inputs and slots; code
# recoverable at 4ea5aa659c.
# TOMBSTONE: labels_encode_labels (a second name of the one label encoder) deleted 2026-11-08 by lane a2-admit-family; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A2_FAMILY_ADMISSION_HELPERS.patch. Its body is
# classical_encode_labels above.

# ---- from bindings/classical_native_pack.mojo
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.
# TOMBSTONE: `classical_entries` (the per-call entry-family selection: the mode String, the bindings and
# verdict dictionary reads, the vendor and tier questions; replaced by the estimator's route owner, resolved once,
# bindings/linear_route_boundary_door.mojo `linear_route_call`) deleted 2026-11-20 by lane
# pilot-ridge-device; code recoverable at bc0418b70a.

# ---- from bindings/cluster_centroid_fit_boundary_door.mojo
# TOMBSTONE: CentroidPackedResult (the MeanShift/AffinityPropagation door's array.array result copies) deleted by lane
# typed-core-L4 wave 4e: both classes publish views of their x_cluster member state; recoverable at its parent commit.

# ---- from bindings/cluster_fit_public_native_pack.mojo
# TOMBSTONE: meanshift_fit (the door's own fit: meanshift_fit_stage, meanshift_fit_call, the packed copies) deleted
# by lane typed-core-L4 wave 4e; code recoverable at its parent commit.
# TOMBSTONE: bisect_fit (the door's own fit: bisect_fit_stage, bisect_fit_call, the packed copies) deleted
# by lane typed-core-L4 wave 4e; code recoverable at its parent commit.
# TOMBSTONE: affinity_fit (the door's own fit: affinity_fit_stage, affinity_fit_call, the packed copies) deleted by
# lane typed-core-L4 wave 4e; code recoverable at its parent commit.
# TOMBSTONE: minibatch_fit and minibatch_partial_fit (the door's own fit and step: minibatch_fit_stage /
# minibatch_fit_call, minibatch_partial_stage / minibatch_partial_call, the VariantsPackedResult copies, the per-call
# connection of partial_fit, fit_transform's second admission of X) deleted by lane typed-core-L4 wave 4f; code
# recoverable at its parent commit.

# ---- from bindings/cluster_fit_public_native_unpack.mojo
# TOMBSTONE: MeanShiftFit, meanshift_fit_stage, meanshift_fit_call (the MeanShift door's fit UNPACK and typed call)
# deleted by lane typed-core-L4 wave 4e: bindings/member_xcluster_public_door.mojo `meanshift_public_fit`
# reads in this order and fits through the x_cluster member; recoverable at its parent commit.
# TOMBSTONE: BisectFit, bisect_fit_stage, bisect_fit_call (the BisectingKMeans door's fit UNPACK and typed call) deleted by
# lane typed-core-L4 wave 4e: providers.python.member_xcluster_public_door.mojo `bisect_public_fit` reads in this
# order and fits through the x_cluster member; recoverable at its parent commit.
# TOMBSTONE: AffinityFit, affinity_fit_stage, affinity_fit_call (the AffinityPropagation door's fit UNPACK and typed
# call) deleted by lane typed-core-L4 wave 4e: bindings/member_xcluster_public_door.mojo
# `affinity_public_fit` reads in this order and fits through the x_cluster member; recoverable at its parent commit.
# TOMBSTONE: MiniBatchFit, minibatch_fit_stage, minibatch_fit_call, MiniBatchPartial, minibatch_partial_stage,
# minibatch_partial_call (the MiniBatchKMeans door's fit and partial_fit UNPACK and typed calls) deleted by lane
# typed-core-L4 wave 4f: bindings/member_xcluster_public_door.mojo `minibatch_public_fit` and
# `minibatch_public_partial_fit` read in this order and run through the x_cluster member (kind 0); recoverable at its
# parent commit.

# ---- from bindings/cluster_native_door.mojo
# TOMBSTONE: `_agglo_predict` (the x_cluster leaf `family_xc_agglo_predict`) moved by lane typed-core-L4
# wave 4d to bindings/member_hierarchy_boundary_door.mojo `agglo_xc_predict` (its refusals unchanged,
# then the held member state's non-resident query). Recoverable at 5f585a7657.

# ---- from bindings/cluster_public_native_pack.mojo
# TOMBSTONE: _centers_query, centers_query_stage, centers_resident, centers_resident_call,
        # centers_query_call (the door's per-call centers reads, connection, resident-table lookup and result copy)
        # deleted by lane typed-core-L4 wave 4f; recoverable at its parent commit.
# TOMBSTONE: bisect_query_stage / bisect_query_call (the per-call tree reads and copies) deleted.

# ---- from bindings/cluster_public_native_unpack.mojo
# TOMBSTONE: CentersQuery, centers_query_stage, centers_resident, centers_resident_call, centers_query_call (the
# `_CentersMixin` door's per-call centers reads, connection, resident-table lookup and typed query) deleted by lane
# typed-core-L4 wave 4f: bindings/member_xcluster_public_door.mojo `bisect_public_query` (the held
# x_cluster member state, its resident centers minted once per state); recoverable at its parent commit.
# TOMBSTONE: BisectQuery, bisect_query_stage, bisect_query_call (BisectingKMeans predict's per-call tree reads and
# typed call) deleted by lane typed-core-L4 wave 4e: providers.python.member_xcluster_public_door.mojo
# `bisect_public_query` (the held x_cluster member state); recoverable at its parent commit.

# ---- from bindings/dbscan_native_boundary_pack.mojo
# TOMBSTONE: `dbscan_fresh_holder` deleted by lane typed-core-L4 wave 4d (the `_resident_holder` is gone).
# Restore: code recoverable at 5315fd0a8f.
# TOMBSTONE: `dbscan_mint` and `dbscan_reference_labels` (the per-model
# resident reference owner's mint and query) deleted by lane typed-core-L4
# wave 4c: DBSCAN predict is RUN by the density member state
# (bindings/member_density_boundary_door.mojo `dbscan_public_predict`).
# Restore: code recoverable at 1d40b36423 (git show 1d40b36423:bindings/dbscan_native_boundary_pack.mojo).

# ---- from bindings/dbscan_native_boundary_unpack.mojo
# TOMBSTONE: DBSCANHolder, `dbscan_holder_pins`, `dbscan_holder_empty`, `dbscan_holder_admit` and
# `dbscan_release` (the model's `_resident_holder`, always empty since wave 4c) deleted by lane typed-core-L4
# wave 4d: the density member state owns the core rows and their resident copy.
# Restore: code recoverable at 5315fd0a8f (git show 5315fd0a8f:bindings/dbscan_native_boundary_unpack.mojo).
# TOMBSTONE: DBSCANReferenceOwner (the per-model resident core rows), its pins
# function, `dbscan_run_fit` / `dbscan_run_count` / `dbscan_run_gather`,
# `_dbscan_prepare` and `dbscan_reference_owner` deleted by lane typed-core-L4
# wave 4c (DBSCAN is an adapter over the density member, whose state owns the
# core rows and their resident copy: dbscan/density_member.mojo).

# ---- from bindings/dbscan_public_native_pack.mojo
# TOMBSTONE: `_dbscan_fit` and `_dbscan_predict` (the door's own UNPACK -> RUN
# -> PACK and its per-model resident core rows) deleted by lane typed-core-L4
# wave 4c; the member state runs the same requests and owns the resident rows.
# Restore: code recoverable at 1d40b36423 (git show 1d40b36423:bindings/dbscan_public_native_pack.mojo).

# ---- from bindings/decomp_inputs_unpack.mojo
# TOMBSTONE: decomp_copied (a second classical_view / memoryview of X to rediscover the input_copied_ flag the admission already knows) deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch. The flag is decomp_input_copied below.

# ---- from bindings/decomp_kit_native_door.mojo
# TOMBSTONE: DecompKit's elementwise and move code copies (XD_ADD .. XD_SELECT, XD_TAKE_ROWS ..
# XD_I32_MAX) moved with the kit to core/decomp_kit_run.mojo (DK_*) by lane entangled-decompkit, 2026-11-12.
# TOMBSTONE: DecompMatrix and the Python-holding DecompKit (its entries dict, output context,
# one Python Array per matrix, input owners and query model) deleted 2026-11-12 by lane
# entangled-decompkit; the typed DKit (core/decomp_kit_run.mojo) is the kit, the door
# half (DecompDoor, decomp_kit_unpack, decomp_door_*, decomp_kit_publish) is below. Code
# recoverable at 2999c0855c (git show 2999c0855c:bindings/decomp_kit_native.mojo).

# ---- from bindings/device_rows_door.mojo
# TOMBSTONE: door_rows_host and door_x (the DeviceRows materialize for host-address
# kernels: device gather, download, host finite scan, kernel re-upload; REGRESSIONS
# R13) deleted 2026-11-08 by lane a5-admit-core-followup; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A5_DOOR_ROWS_HOST.patch. admit_x / admit_rows_host
# (bindings/admitted_input_unpack.mojo) read a DeviceRows without the round trip.

# ---- from bindings/estimator_binding_pyapi_door.mojo
# TOMBSTONE: MOJOLEARN_CLASSICAL_NATIVE_DISPATCH (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CLASSICAL_NATIVE_DISPATCH.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/family_common_unpack.mojo
# TOMBSTONE: family_view (the rank / emptiness refusals on a view before a second admission) deleted 2026-11-09 by lane a6-device-x-family-classical; code recoverable at f59d913b0b.
# Restore: experiments/removed/A6_FAMILY_VIEW.patch. Its callers read
# admit_family / admit_family_input (+ admit_family_cast) or admit_typed, which
# refuse with the same wording on the one metadata capture.
# TOMBSTONE: family_f32, family_cast_f32, family_input_snapshot, family_snapshot_f32, family_f32_snapshot, family_as_f32, family_as_f32_dense, family_cast_view, family_cast_view_f64, family_owned, family_owned_snapshot, family_sample_weight, family_sample_weight_snapshot, _family_weight_scalar, _family_weight_buffer (family admission helpers, moved onto the one admission path) deleted 2026-11-08 by lane a2-admit-family; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A2_FAMILY_ADMISSION_HELPERS.patch. They are
# admit_family / admit_family_meta / admit_family_f64 / admit_family_owned /
# admit_family_weights in bindings/admitted_family.mojo.

# ---- from bindings/forest_fit_boundary_unpack.mojo
# TOMBSTONE: forest_params_py (a params list alone as native views: the session, AdaBoost and data-session Python entries of the rf images) / forest_fit_request_py (the forest door's request from its Python params list) deleted 2026-11-21 by lane dw-trees-boost: no caller (the entries are typed forest operations; every door builds `ForestFitArgs` from `ForestConfig`); code recoverable at cc2c81eb61.
# Restore: git apply experiments/removed/dead_entries_rf_session_ada_calls.patch

# ---- from bindings/forest_inference_binding_door.mojo
# TOMBSTONE: the legacy-arm rf fits, rf_regressor_fit_session_export, the forest comparison arms and probes, rf_*_gpu_parallel, rf_fused_bootstrap_gather (dead native entries: no live caller) deleted 2026-10-26 by f515bbcb9; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_trees.patch
# TOMBSTONE: MOJOLEARN_FOREST_SEPARATE_NODES (opt-in arm, EXP:1504 DROP) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at cee5698695.
# Restore: git apply experiments/removed/MOJOLEARN_FOREST_SEPARATE_NODES.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TREES_T38_FUSED_LABELS (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 6819bded14.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_T38_FUSED_LABELS.expdel2-02-base.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/framework_metadata_pyapi_pack.mojo
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1: `_framework_series`
# and the "series" operation read the Torch minor series for the C++ registration's ABI check, the only caller;
# code recoverable at 1c4c1c3b4b.
# Restore: git apply experiments/removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md).
# TOMBSTONE: mojolearn_train (removed API: the MAX operations mojolearn_train / mojolearn_train_resume) deleted
# 2026-11-30 by lane torch-op-retire-1: the shipped-adapter metadata operations directory, path, manifest,
# parameters and custom_extensions (and FRAMEWORK_MANIFEST_LIMIT) served only bindings/mojolearn/adapters/_shipped.py
# for the MAX adapter; code recoverable at 7cdd03cf00.
# Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).

# ---- from bindings/gp_normalization_boundary_unpack.mojo
# TOMBSTONE: MOJOLEARN_SCALER_DIRECT (unmeasured run-time arm; the direct route is the only route) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 3599ba38a4.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SCALER_DIRECT.patch

# ---- from bindings/gp_score_boundary_door.mojo
# TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch

# ---- from bindings/gp_score_labels_boundary_door.mojo
# TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
    # RUN: the typed entry (core/metrics_cls_entry.mojo METRICS_CLS_ACCURACY_COPY) runs the program built
    # above (address word 5) with `run(entry, True)`'s words (ranges and output ranges asked); it was run here
    # (lane SC, wave 6).

# ---- from bindings/hotpath_device_door.mojo
# TOMBSTONE: MOJOLEARN_IDN_HPDEV_INIT_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 2136ab3bb0.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_HPDEV_INIT_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_HPDEV_NORMAL_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 31aef6de0f.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_HPDEV_NORMAL_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: strat_fold_assign_i32 export (dead export: no caller since lane vdf-scope-split moved the splitters to the stored-code MH_STRAT_FOLD_ASSIGN_RES) deleted 2026-11-24 by lane vdf2-native; code recoverable at 2da8727c02.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/dead_export_strat_fold_assign_i32.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/hotpath_helpers_door.mojo
# TOMBSTONE: encode_labels_* exports (their Mojo bodies stay live), lr_schedule_exact_block, next_combination_i64 (dead native entries: no live caller) deleted 2026-10-26 by e9a91ed29; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_core.patch
# TOMBSTONE: adam_hyper_f64 (dead native entry: no live caller) deleted 2026-10-26 by ce303e2d1; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/adam_hyper_f64.patch
# TOMBSTONE: strat_fold_assign_i32 export (dead export: no caller since lane vdf-scope-split moved the splitters to the stored-code MH_STRAT_FOLD_ASSIGN_RES) deleted 2026-11-24 by lane vdf2-native; code recoverable at 2da8727c02.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/dead_export_strat_fold_assign_i32.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/ivf_host_search_door.mojo
# TOMBSTONE: ivf_flat_index_search (Python export of the resident IVF-Flat search; its body is operation
# IVF_OP_INDEX_SEARCH of the IVF-Flat operations table, core/ivf_entry_table.mojo, and its three callers, the
# IVFIndex search door, the shard worker and the query route capture, call that table) deleted 2026-11-21 by lane
# dw-neighbors; no caller left (tools/native_caller_audit.py); code recoverable at b647d4eee1.

# ---- from bindings/kde_native_boundary_pack.mojo
# TOMBSTONE: `kde_owner_prepare` (the public door's resident fit owner `_resident`, minted at a query) deleted by
# lane typed-core-L4 wave 5: KernelDensity's resident fit is its held member state's (dbscan/density_member.mojo
# `_kde_scores_rows`, the same prepare request). Whole-repo rg: no caller left. Recoverable at the parent of the
# commit that removed it.

# ---- from bindings/kde_native_boundary_unpack.mojo
# TOMBSTONE: `KDEResidentOwner` (KernelDensity's `_resident` field owner: the resident fit handle with its image
# and source pins) and `kde_resident_owner_pins` (its native registry inspector) deleted by lane typed-core-L4
# wave 5b: nothing constructs it since wave 5 (c42eafa207: the resident fit is the held density member state's,
# dbscan/density_member.mojo `_kde_scores_rows`); its registration in bindings/_mojolearn_runtime_cluster_host.mojo
# went with it. Whole-repo rg: no other reference. Recoverable at 3c4d28cae2.
# TOMBSTONE: `kde_run_query`, `kde_run_resident` (the public door's host and resident score runs) deleted by lane
# typed-core-L4 wave 5: KernelDensity's queries run in the density member (dbscan/density_member.mojo
# `_kde_scores_rows`, the same query and resident-query requests). Whole-repo rg: no caller left. Recoverable at
# the parent of the commit that removed them.

# ---- from bindings/kde_public_native_pack.mojo
# TOMBSTONE: _any_contiguous_address use (the labels admission copy's buffer address read) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
# TOMBSTONE: `_kde_fit`, `_kde_scores`, `_kde_handle`, `KDEResidentLookup` (KernelDensity's own fit, its scores
# over the per-model resident fit owner `_resident`, and that owner's lookup) deleted by lane typed-core-L4 wave
# 5: the public methods are adapters over the density member (bindings/member_density_boundary_door.mojo
# `kde_public_fit` / `kde_public_scores`: the same snapshot `_x` / `_w`, the same prepare / query / resident-query
# requests; the held member state keeps its own resident fit). Recoverable at the parent of the commit that
# TOMBSTONE: the immutable-image second copy of a converted X
# (`elif immutable: x = _kde_copy(x, context)`) deleted 2026-11-21 by lane
# ma-pub-cluster; code recoverable at b8b6a8edda. A converted X (cast,
# strided export, list, sparse) is already a fresh buffer nobody else
# holds; frozen below it is the one owned snapshot the fitted state needs

# ---- from bindings/kde_public_native_unpack.mojo
# TOMBSTONE: _any_contiguous_address use (the labels admission copy's buffer address read) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.

# ---- from bindings/kmeans_descriptor_boundary_door.mojo
# TOMBSTONE: kmeans_run_fit / kmeans_run_query / kmeans_run_score (the old public door's GIL-released
# driver calls) deleted 2026-12-04 by lane typed-core-L4: the member runs the same driver calls
# (core/kmeans_member.mojo); code recoverable at f2ed0dbf1e.

# ---- from bindings/kmeans_native_pack.mojo
# TOMBSTONE: the door's own KMeans fit / query / score implementation
# (`_kmeans_fit`, `_kmeans_query`, `_kmeans_inference`, `_kmeans_held`,
# `_kmeans_resident`: its requests, label/center allocation and resident
# center owner) deleted 2026-12-04 by lane typed-core-L4 (same kernels, same
# outputs through the member); code recoverable at f2ed0dbf1e.

# ---- from bindings/kmeans_native_unpack.mojo
# TOMBSTONE: _kmeans_release / _kmeans_centers_ready (the old door's resident holder release and
# its in-place centers test) deleted 2026-12-04 by lane typed-core-L4 (the member adapter,
# bindings/member_kmeans_boundary_door.mojo); code recoverable at f2ed0dbf1e.
# TOMBSTONE: _kmeans_nonfinite / _kmeans_f32 (KMeans' own "X contains a NaN or an infinity; ... refused by name" wording and its host scan of X) deleted 2026-11-09 by lane a7d-device-x-decomp-cluster; code recoverable at 5b5490960d.
# Restore: experiments/removed/A7D_KMEANS_HOST_FINITE.patch. The kernel entry
# returns X's finite status word over its own upload; the refusal is the one
# admission wording (admitted_finite_refuse, "Input X contains NaN or infinity (KMeans).").
# TOMBSTONE: P1_KMEANS_CALLABLE_INIT (removed: the user's callable init plus numpy.asarray / RandomState called inside KMeans.fit) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_KMEANS_CALLABLE_INIT.patch.
# P1 (audit A #2, audit B #3): _kmeans_callable_init removed; it imported
# NumPy, built numpy.random.RandomState and called the user's init(X, k,
# random_state=...) inside fit. A callable init is now refused before it is

# ---- from bindings/kmeans_variants_boundary_door.mojo
# TOMBSTONE: variants_pack_f32, variants_pack_i32 and VariantsPackedResult (the KMeans-variants doors' `array.array`
# result copies) deleted by lane typed-core-L4 wave 4f: every variants class publishes member views; recoverable at
# its parent commit.

# ---- from bindings/kpca_native_door.mojo
# TOMBSTONE: MOJOLEARN_XN_OLD_ITEMS (unmeasured old-path arm; the tiled / resident / fused forms are the only forms) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 3758b6481a.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XN_OLD_ITEMS.patch

# ---- from bindings/linalg_decomp_native_pack.mojo
# TOMBSTONE: randomized_svd's per-step DecompKit sequence (`_rsvd_direct_input`, `_rsvd_core`, `_flip_u` in the process-default kit; about 40 py_calls into x_decomp per call) and `_same_mode` deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch. Now one driver,
# x_decomp/randomized_svd_owner.mojo (`x_decomp_randomized_svd`).

# ---- from bindings/linalg_decomp_native_unpack.mojo
# TOMBSTONE: randomized_svd's per-step DecompKit sequence (`_rsvd_direct_input`, `_rsvd_core`, `_flip_u` in the process-default kit; about 40 py_calls into x_decomp per call) and `_same_mode` deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch. Now one driver,
# x_decomp/randomized_svd_owner.mojo (`x_decomp_randomized_svd`).

# ---- from bindings/linalg_ops_buffers_unpack.mojo
# TOMBSTONE: LinAdmission, LinBuf, LinBufferPin, register_lin_buffer_pin,
# lin_admitted_c, lin_borrow_array, lin_convert, lin_typed, lin_admitted_output,
# lin_admit_exporter, lin_new, lin_array, lin_width, lin_tuple (moved onto the one
# admission path, bindings/admitted_input_unpack.mojo) and lin_view, lin_c_order (no
# caller) deleted 2026-11-09 by lane a6-device-x-family-classical; code

# ---- from bindings/linalg_ops_decomp_door.mojo
# TOMBSTONE: MOJOLEARN_QR_FAST_DEV (DROPPED-slower) deleted 2026-10-09 on lane/owed-deletions-D1 (the FAST kit's
    # grid-fold geqrf / orgqr ahead of the TSQR); code recoverable at b639a2bd2.
    # Restore: git apply experiments/removed/MOJOLEARN_QR_FAST_DEV.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_SVD_FAST_CHOLQR (DROPPED-slower) deleted 2026-10-09 on lane/owed-deletions-D1 (the FAST kit's
    # CholeskyQR2 whole-matrix route ahead of the TSQR); code recoverable at b639a2bd2.
    # Restore: git apply experiments/removed/MOJOLEARN_SVD_FAST_CHOLQR.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_SVD_QFIX (DROPPED-slower) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
                # Tried: the 2^-40 cut + Householder U_R branch here (qfix bit 1).
                # Restore: git apply experiments/removed/MOJOLEARN_SVD_QFIX.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/linear_route_boundary_door.mojo
# TOMBSTONE: `LinearRouteOwner` (its pins, registration, slot `linear_route_v1`, `linear_device_unpack`,
# `linear_route_clear`) deleted 2026-11-20 by lane dw-core: one owner for every family
# (`DeviceRouteOwner`). Code recoverable at 3a99eaa0dc.

# ---- from bindings/linux/build_sets.sh
# TOMBSTONE: mojolearn_train (removed API: the MAX operations and the framework adapter build, packaging/adapters/)
# deleted 2026-11-30 by lane torch-op-retire-1: no <set>/_adapters/, no second trainer compile per set, no
# MOJOLEARN_RELEASE_ADAPTERS switch; code recoverable at 7cdd03cf00.
# Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).

# ---- from bindings/linux/pack_wheel.py
# TOMBSTONE: mojolearn_train (removed API: the MAX operations; the framework adapters <set>/_adapters/, their
# manifest check, --require-adapters and MOJOLEARN_RELEASE_ADAPTERS) deleted 2026-11-30 by lane torch-op-retire-1;
# code recoverable at 7cdd03cf00. Restore: git apply experiments/removed/max_ops_mojolearn_train.patch.

# ---- from bindings/linux/stage_libs.py
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1: the Torch
# registration mojolearn_torch.so, its RUNPATH into installed Torch and its DT_NEEDED rule
# (adapter_torch_errors, FRAMEWORK_PREFIXES) went with it; code recoverable at 1c4c1c3b4b.
# Restore: git apply experiments/removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md).
# TOMBSTONE: mojolearn_train (removed API: the MAX operations) deleted 2026-11-30 by lane torch-op-retire-1: the
# framework adapters' <set>/_adapters/ (libmojolearn_adapter.so, its RUNPATH, closure and records) went with it; a
# set that still holds that directory is refused. Code recoverable at 7cdd03cf00.
# Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).

# ---- from bindings/logistic_descriptor_boundary_door.mojo
# TOMBSTONE: `logistic_compiled_mode`, `logistic_multiclass_available`, `logistic_run_fit` and `logistic_run_link`
# (the by-entries forms LogisticRegression's door called per public operation: each admitted the provider and
# scanned the connection list again; the estimator's route owner resolves the connection once and calls its
# driver, bindings/logistic_route_boundary_door.mojo; `logistic_run_link` had no caller) deleted
# 2026-11-20 by lane dev2-logistic-device; code recoverable at 5c252f1573. `logistic_run_query` and
# TOMBSTONE: `logistic_run_fold_fit` / `logistic_run_fold_query` (the door's own RUN of the resident DeviceRows
# fold: connect the fold factory, call `QnFoldDriver.fit` / `.query` with the GIL released, return the two status
# words) deleted 2026-12-04 by lane typed-core-L1 (wave 4b): the same driver calls, requests and refusals are the
# logistic member's RESIDENT FOLD (glm/logistic_member.mojo `_resident`), handed the entry below in
# `route.second`; code recoverable at the parent of that commit.

# ---- from bindings/logistic_native_door.mojo
# TOMBSTONE: the per-call entry selection of this door (`_mode`, `_mode_value`, `_table`, `_host_mode`,
# `_host_mode_value`, `_entries`, `_entries_value`: per public call the numeric-mode word build and its
# normalisation, the `lr_bindings` / `lr_x_trees` reads by mode word, the explicit-host-class question, the
# provider admission and connection scan, the compiled-tier compare; replaced by the estimator's route owner,
# resolved once, bindings/logistic_route_boundary_door.mojo `logistic_route_resolve`) deleted 2026-11-20 by
# TOMBSTONE: A8C_LOGISTIC_QUERY_HOST_SCAN (removed: superseded by the entries' device test of their upload) deleted 2026-11-09 by fb8823ee0a; code recoverable at fb8823ee0a^.
# Restore: git apply experiments/removed/A8C_LOGISTIC_QUERY_HOST_SCAN.patch

# ---- from bindings/macos/build_release_wheel.sh
# TOMBSTONE: mojolearn_train (removed API: the MAX operations) deleted 2026-11-30 by lane torch-op-retire-1: the
# framework adapters (packaging/adapters/build.sh into bindings/mojolearn/_adapters/, MOJOLEARN_RELEASE_ADAPTERS)
# went with them; a stale directory is removed so it never ships. Code recoverable at 7cdd03cf00.
# Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).

# ---- from bindings/mamba_public_native_door.mojo
# TOMBSTONE: MOJOLEARN_NN40_OWNED_WEIGHTS (leftover: Mamba3Block.install_owned_weights, export_owned_weights, release_owned_weights and the owned snapshot in pickling; ops 15/17) deleted 2026-11-25 by lane/owned-weights-deletion; code recoverable at 097a876282.

# ---- from bindings/mani_decomp_native_door.mojo
# TOMBSTONE: the host assembly of T (a j x j host matrix of the batch's
        # alphas and betas) and its dense `k.eigh` deleted 2026-11-09 by lane
        # n9-decomp-eigh-families; code recoverable at the lane's base
        # origin/integ/pre-0867-w2 (f59d913b0b). Restore: git apply experiments/removed/N9_RESIDENT_EIGH.patch
# TOMBSTONE: MOJOLEARN_LLE_FAST_DEV_LU (the w4 bit 1 device-LU arm) deleted 2026-11-08 by ed9ba6e7a1; code recoverable at 41ffcec665.
    # Restore: git apply experiments/removed/MOJOLEARN_LLE_FAST_DEV_LU.patch

# ---- from bindings/mani_kit_door.mojo
# TOMBSTONE: the Python-holding MKit (struct MKit: b/raw/ctx/table/handles/
# optional/one_host/one_dev PythonObject fields; `fn(name)` + `family_call`
# per primitive; mk_* helpers over PythonObject matrices) deleted 2026-11-12
# by lane entangled-mkit; code recoverable at the lane's base e561a66d6b.
# Kept inline tombstones of the Python-holding MKit (permanent record):
# TOMBSTONE: x_decomp_w4_flags probe (DecompKit.w4_flags) deleted with its entry by 292b1af4e0; no caller left.
# TOMBSTONE: mani_kit.mojo from_snapshot host scan (host_all_finite_f32 before the resident upload) deleted 2026-11-09 by lane a8d-device-x-decomp-manifold; code recoverable at 0ce88411d3.
        # Restore: experiments/removed/A8D_DECOMP_MANIFOLD_HOST_FINITE.patch.
# TOMBSTONE: MOJOLEARN_LLE_FAST_DEV_LU (kit method lu_dev_aux, its only caller gone) deleted 2026-11-08 by ed9ba6e7a1;
    # code recoverable at 41ffcec665.
    # Restore: git apply experiments/removed/MOJOLEARN_LLE_FAST_DEV_LU.patch

# ---- from bindings/mani_tsne_native_unpack.mojo
# TOMBSTONE: mani_tsne_native.mojo door host scan of X (host_all_finite_f32) deleted 2026-11-09 by lane a8d-device-x-decomp-manifold; code recoverable at 0ce88411d3.
    # Restore: experiments/removed/A8D_DECOMP_MANIFOLD_HOST_FINITE.patch.

# ---- from bindings/manifold_storage_native_unpack.mojo
# TOMBSTONE: ManifoldDevice (the Python-holding pooled device buffer: binding,
# release, identifier, alloc/upload/download/move entries) and the words-holder
# role of ManifoldMatrix (store/device/kept_store/kept_device PythonObject
# fields, words_new/words_count/words_address, matrix_* / device_* accessors)
# deleted 2026-11-12 by lane entangled-mkit; code recoverable at the lane's

# ---- from bindings/maxabs_native_door.mojo
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.

# ---- from bindings/mcls_classify_door.mojo
# TOMBSTONE: _caller_words (the per-call address compare of log_loss's y_proba, on every route; lane
# vdf-xm-wire) deleted 2026-11-24 by lane vdf-xm-wire2: the runner compares inside resident() only
# (bindings/arena_prog_native_door.mojo `metric_reads_source`); code recoverable at 82e076645c.

# ---- from bindings/mcls_cluster_door.mojo
# TOMBSTONE: `_params` (the boxed scalar list of the by-name entries; no reader after the regression default route
# moved to the typed table) deleted 2026-12-04 by lane typed-core-L8 wave 4g; code recoverable at 3dba47ffce.
# TOMBSTONE: mcls_cluster_operation(operation: String, ...) (the named "family_mcls_r2" form, for the k-NN and radius
# regressors' score) deleted 2026-12-02 by lane untangle-bridges: its two callers take `mcls_score_r2`; recoverable at 395011ca9a.

# ---- from bindings/mcls_common_unpack.mojo
# TOMBSTONE: `McProg` (a metric program holding its caller buffers and a
# per-program Python opcode snapshot), `mc_run`, the `mc_arena_*` reads and
# copies, `mc_f64_words`, `mc_f64_array` (unused), `mc_group` and
# `mc_counts` deleted 2026-11-12 by lane metric-programs-2: the door program
# is bindings/metrics_program_door.mojo `MetricDoorProg` (typed plan + pins),

# ---- from bindings/member_decomposition_boundary_door.mojo
# TOMBSTONE: pca_input_snapshot (PCA's own X admission: a zero-filled cast destination and its own cast/scan call; its refusals were admit_x's wording with est PCA) deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch. PCA reads
# bindings/decomp_inputs.mojo decomp_admit (admit_x_unrecorded).
# (Moved here verbatim from providers/python/pca_input_pyapi_unpack.mojo, deleted by lane typed-core-L5 wave 4e with
# its `pca_state_snapshot`, recoverable at 73fa5f3076: the member re-tests the whitened state, MEMBER_STATE_UNTESTED.)

# ---- from bindings/member_density_boundary_door.mojo
# TOMBSTONE: the always-empty `_resident_holder` (DBSCANHolder) deleted by lane typed-core-L4 wave 4d:
    # the held member state owns the resident core rows. Recoverable at 5315fd0a8f.

# ---- from bindings/member_ensemble_boundary_door.mojo
# TOMBSTONE: the K named flags (lane mf-split4b, read only by `_bag_class_rows`'s absent-label refusal) deleted
    # 2026-11-24 by lane/w3f3-h with it; code recoverable at a5b8bf2008.

# ---- from bindings/member_isolation_forest_boundary_door.mojo
# TOMBSTONE: iforest fit zero-filled trees_empty copy destination deleted 2026-11-08 by lane a1-admit-trees-labels; code recoverable at f7d10d2b09.
    # Restore: experiments/removed/A1_ADMIT_TREES_LABELS.patch.
    # Lane restore-iforest-kde (2026-11-13, history audit row 3): on a
    # binary that keeps the forest resident (`iforest_resident` 1) the fit
    # borrows a float32 C-order X again, as 0.8.55 did

# ---- from bindings/member_kernel_svm_boundary_door.mojo
# TOMBSTONE: MOJOLEARN_CLASSICAL_NATIVE_DISPATCH (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.

# ---- from bindings/member_naive_bayes_boundary_door.mojo
# TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
# TOMBSTONE: MOJOLEARN_XPREP_BLOCKED (unmeasured run-time arm; the blocked folds are the only route where the image has them) deleted 2026-12-02 by lane/owed-deletions; code recoverable at f40496d988.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XPREP_BLOCKED.patch
    # CategoricalNB's min_categories (the door's `_cat_fit_programs` reads it per fit): None, one integer for
    # every feature, or a list whose length its fit checks.
# TOMBSTONE: MOJOLEARN_XPREP_BLOCKED (unmeasured run-time arm; the blocked folds are the only route where the image has them) deleted 2026-12-02 by lane/owed-deletions; code recoverable at f40496d988.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XPREP_BLOCKED.patch

# ---- from bindings/member_prep_boundary_door.mojo
# TOMBSTONE: MOJOLEARN_XPREP_BLOCKED (unmeasured run-time arm; the blocked folds are the only route where the image has them) deleted 2026-12-02 by lane/owed-deletions; code recoverable at f40496d988.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XPREP_BLOCKED.patch
# TOMBSTONE: MOJOLEARN_XPREP_BLOCKED (unmeasured run-time arm; the blocked folds are the only route where the image has them) deleted 2026-12-02 by lane/owed-deletions; code recoverable at f40496d988.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XPREP_BLOCKED.patch

# ---- from bindings/member_prep_route_unpack.mojo
# TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch

# ---- from bindings/member_set_door.mojo
# TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_MEMBER_SET_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
# TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
# TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.

# ---- from bindings/member_spectral_boundary_door.mojo
# TOMBSTONE: `cres_forget(model, CRES_SPECTRAL)` (the old door's resident lease table) deleted by lane
    # typed-core-L4 wave 5: the table has no spectral entry any more (the held member state keeps its own
    # resident prediction state). Recoverable at d8227f9461.

# ---- from bindings/member_xdecomp_boundary_door.mojo
# TOMBSTONE: NMF admission host scan of a borrowed X deleted 2026-11-09 by lane a8d-device-x-decomp-manifold; code recoverable at 0ce88411d3.
    # Restore: experiments/removed/A8D_DECOMP_MANIFOLD_HOST_FINITE.patch.

# ---- from bindings/metrics_device_door.mojo
# TOMBSTONE: `metric_device_inputs` (the UNPACK refusal of a DeviceRows input with an explicit device="cpu",
# lane vdf-metrics c2399bfaad) deleted 2026-11-24 by lane vdf-xm-transport: the parent decision on addendum 3
# item 4 reads a DeviceRows with device="cpu" from its HOST base, as the estimators do
# (bindings/pca_fit_native_door.mojo:93-99); refused are only inputs that live on a device alone.
# Code recoverable at c2399bfaad.

# ---- from bindings/metrics_exp_cls_door.mojo
# TOMBSTONE: the door's program builders (`MxSums`, `_sums`, `_wsum_sf64`, `_cm_stage`, `_prf_result`,
# `_support_array`, the report's total stage and the kappa / likelihood-ratio program calls) and its runs
# (`metric_door_run`) deleted 2026-12-04 by lane typed-core-L8 (wave 4b): the entry core/metrics_cls_entry.mojo
# builds and runs the same programs (core/mcls_classify_run.mojo `cls_request_run`: `mc_sums_stages`,
# `mc_epi_stage`, `mc_mcc_words`, `mc_count_tail`, `kappa_stages`, `clr_stages`, the same stage words);

# ---- from bindings/metrics_exp_cluster_door.mojo
# TOMBSTONE: `_CL_*` and `_cluster_score_run`'s program and its `metric_door_run` deleted 2026-12-04 by lane
# typed-core-L8 (wave 4c): core/metrics_exp_common_run.mojo `cluster_score_stages`, run by the entry
# core/metrics_cluster_entry.mojo; code recoverable at 354426d66b.
# TOMBSTONE: `_Cont` and `_contingency` (the door's contingency program and its `metric_door_run`) deleted
# 2026-12-04 by lane typed-core-L8 (wave 4b): the entry core/metrics_cluster_entry.mojo builds and runs the same
# `contingency_stages` program (core/metrics_exp_common_run.mojo `cluster_request_run`); code recoverable at
# the lane's merge base f2ed0dbf1e.

# ---- from bindings/metrics_exp_common_unpack.mojo
# TOMBSTONE: `MxProg` (a metric program holding its caller buffers and a
# per-program Python opcode snapshot), `MxArena`, `mx_run`, `mx_f64_scores`
# (unused) and `mx_zeros_i32` deleted 2026-11-12 by lane metric-programs-2:
# the door program is bindings/metrics_program_door.mojo `MetricDoorProg`
# (typed plan + pins), the arena reads are `MetricArenaOwner`'s, the PACK is

# ---- from bindings/metrics_exp_curve_door.mojo
# TOMBSTONE: _CO_EMPTY, _CO_ZERO_CLASS, _RANK_CURVE_SCORE (and the unused _RANK_AVERAGE, _ROW_TOPK) deleted
# 2026-12-04 by lane typed-core-L8 wave 4d; now CV_CO_* / CV_RANK_CURVE_SCORE in core/metrics_exp_curve_run.mojo.
# TOMBSTONE: _curve_out's door-built program (bin_curve / curve_out on MetricDoorProg, metric_door_run,
# metric_arena_array copies) deleted 2026-12-04 by lane typed-core-L8 wave 4d; code recoverable at 3845062d17.
# Now core/metrics_exp_curve_run.mojo `curve_sized_run` on core/metrics_curve_entry.mojo (CV_ROC, CV_DET).
# TOMBSTONE: `_f64_word_list`, `_fold_ap` and the `metric_door_run` / `metric_plan_run` sites of auc,
# average_precision_score and top_k_accuracy_score (6 sites) deleted 2026-12-04 by lane typed-core-L8 (wave 4c):
# the entry core/metrics_curve_entry.mojo builds and runs the same programs (core/metrics_exp_curve_run.mojo
# `curve_request_run`); code recoverable at 354426d66b.
# TOMBSTONE: _ranking_report's door-built program (two bin_curve / curve_fold / rank_epi / curve_out on
# MetricDoorProg, metric_door_run, metric_arena_array copies) deleted 2026-12-04 by lane typed-core-L8 wave 4d;
# code recoverable at 3845062d17. Now core/metrics_exp_curve_run.mojo `curve_sized_run` (CV_REPORT).

# ---- from bindings/metrics_exp_rank_door.mojo
# TOMBSTONE: the Python-holding `_Proba` fields beside its shape, `_row_fold`, `_row_mean_stage`,
# `_proba_check` and the stage half of `_put_proba` / `_dcg_table` moved to the typed
# core/metrics_exp_rank_run.mojo 2026-11-12 by lane metric-programs-2; code recoverable at 4f5a5ae6d8.
# TOMBSTONE: `_row_mean`, `_dcg_table`'s table stage and every `metric_door_run` of this door (9 sites) deleted
# 2026-12-04 by lane typed-core-L8 (wave 4c): the entry core/metrics_rank_entry.mojo builds and runs the same
# programs (core/metrics_exp_rank_run.mojo `rank_request_run`); code recoverable at 354426d66b.

# ---- from bindings/metrics_reg_door.mojo
# TOMBSTONE: `_Prog` (the third copy of the metric program builder, with a per-program Python opcode
# snapshot), the Python-holding `_Reg`, `_reg_run` and the `_arena_*` readers deleted 2026-11-12 by lane
# metric-programs-2: one door program (bindings/metrics_program_door.mojo `MetricDoorProg`), a typed `_Reg`
# (core/metrics_reg_run.mojo) and the typed reads on `MetricArenaOwner`; code recoverable at 4f5a5ae6d8.
# TOMBSTONE: the door's own program assembly and run (`_mean_error`, `_median_absolute_error`, `_max_error`,
# `_explained_variance`, `_tweedie`, `_d2_pinball`, `_r2_options`, `_regression_report`'s stages, `_reg_result`)
# deleted 2026-12-04 by lane typed-core-L8: the entry core/metrics_reg_entry.mojo runs the same builders
# (`reg_metric_request_run`, `reg_report_run`); code recoverable at the lane's merge base.

# ---- from bindings/minmax_native_door.mojo
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.
# TOMBSTONE: `_fit_fill` moved to core/scaler_core.mojo `scaler_minmax_fit_core` (lane
# scaler-typed-core, 2026-11-12); the NaN fill runs once there for the door and the shard worker.

# ---- from bindings/mixture_public_native_pack.mojo
# TOMBSTONE: _pack_f, _pack_i, _state, _by_type (the owned-Array copies of the BGMM entry's result blocks and the
# warm-state concatenation) deleted by lane typed-core-L4 wave 4h: both mixture classes publish views of the
# x_cluster member's blocks (bindings/member_xcluster_public_door.mojo); recoverable at its parent commit.
# TOMBSTONE: _gmm_default_fit (the default fit's five owned output Arrays and its `gmm_fit` call) deleted by lane
# typed-core-L4 wave 4h: bindings/member_xcluster_public_door.mojo `gmm_default_public_fit` (the mixture
# member, kind 0, the five arrays views of its blocks); recoverable at its parent commit.
# TOMBSTONE: _gmm_ext_fit (the option-parity fit's ENTRY_BGMM call, its owned-Array copies of every entry block, the
# `_ext` score-words and warm-state copies) deleted by lane typed-core-L4 wave 4h:
# bindings/member_xcluster_public_door.mojo `gmm_ext_public_fit` (the x_cluster member, kind 5 in plain mode,
# views of its blocks); recoverable at its parent commit.
# TOMBSTONE: _gmm_ext_labels (the option-parity queries' owned-Array copies of the score entry's blocks) deleted by
# lane typed-core-L4 wave 4h: bindings/member_xcluster_public_door.mojo `gmm_ext_public_query` (the member
# writes the one result into the returned array); recoverable at its parent commit.
# TOMBSTONE: _gmm_default_infer (the default queries' output Arrays over `_gmm_score_call` and the operand record)
# deleted by lane typed-core-L4 wave 4h: bindings/member_xcluster_public_door.mojo `gmm_default_public_query`
# (the held member state); recoverable at its parent commit.
# TOMBSTONE: _bgmm_entry_fit (ENTRY_BGMM for one unpacked fit) deleted by lane typed-core-L4 wave 4h: the member's
# lent fit (`_mixture_lent_fit`); recoverable at its parent commit.
# TOMBSTONE: _bgmm_fit (BayesianGaussianMixture's ENTRY_BGMM fit and its owned-Array copies of every entry block,
# the warm-state `_state` and the `_score_words` copy) deleted by lane typed-core-L4 wave 4g:
# bindings/member_xcluster_public_door.mojo `bgmm_public_fit` (the x_cluster member, kind 5, views of its
# blocks); recoverable at its parent commit.

# ---- from bindings/mixture_public_native_unpack.mojo
# TOMBSTONE: _bgmm_fit_call, _bgmm_score_span (ENTRY_BGMM and ENTRY_BGMM_SCORE on the typed transport, the
# descriptor looked up per call) deleted by lane typed-core-L4 wave 4h: both mixture classes run them in the
# x_cluster member over the held route (bindings/member_xcluster_public_door.mojo); recoverable at its
# parent commit.
# TOMBSTONE: _gmm_score_run (one scoring entry, the descriptor looked up per query) deleted by lane typed-core-L4 wave
# 4h: the mixture member runs the scoring entries over the held route; recoverable at its parent commit.
# TOMBSTONE: _gmm_score_call (the default queries' fitted reads, per-query casts and the per-model operand record
# `_GMM_OPERANDS_SLOT`) deleted by lane typed-core-L4 wave 4h: bindings/member_xcluster_public_door.mojo
# `_gmm_default_run` (the view hold over the mixture member's state); recoverable at its parent commit.
# TOMBSTONE: _gmm_ext_score (the option-parity queries' reads and ENTRY_BGMM_SCORE over `_ext`'s score words)
# deleted by lane typed-core-L4 wave 4h: bindings/member_xcluster_public_door.mojo `_gmm_ext_run` (the held
# x_cluster member state's score words); recoverable at its parent commit.
# TOMBSTONE: _bgmm_score (BayesianGaussianMixture's per-query reads and ENTRY_BGMM_SCORE call over `_score_words`)
# deleted by lane typed-core-L4 wave 4g: bindings/member_xcluster_public_door.mojo `bgmm_public_query` (the
# held x_cluster member state's score words); recoverable at its parent commit.

# ---- from bindings/mojolearn/_buffer.py
# TOMBSTONE: _buffer.flat_bytes (no product caller; tests read Array.tobytes) deleted 2026-11-14 by lane
# py-admission; code recoverable at 1fac46234f.
# TOMBSTONE: _buffer._materialize, _materialize_buffer, materialize_f32_lists, _same_dtype_store, _NATURAL,
# _object_buffer, _has_buffer, _convert, _native_to_f32, _RawAllocation, _raw_store_type, _output_store, _as_typed,
# as_f32_c, as_f32_dense_c, as_f32_colmajor, as_i32_c, as_i64_c, as_u16_c, as_i8_c, as_f64_c and _iter_format (the
# Python buffer conversion layer; its last product caller, RegressorScoreMixin.score, became the native
# family_mcls_regressor_score; every door admits natively through bindings/admitted_family_door.mojo) deleted
# TOMBSTONE: _buffer.as_f32_forest_layout (no caller; bindings/trees_public_inputs_door.mojo owns the
# forest layout) deleted 2026-11-14 by lane py-admission; code recoverable at 1fac46234f.
# TOMBSTONE: _buffer.shape_of (no product caller; the doors read shapes natively, the oracle copy is
# tests/_legacy_neighbors_knn.py) deleted 2026-11-15 by lane py-buffer; code recoverable at 8579360a2e.
# TOMBSTONE: _buffer.hotpath_enabled (always True, no caller) deleted 2026-11-15 by lane py-buffer;
# code recoverable at 8579360a2e.

# ---- from bindings/mojolearn/_byte_lm_host.py
# TOMBSTONE: LanguageModelHostTrainer deleted 2026-11-22 by lane neural-consolidate: one CPU training
# step is LanguageModelTrainer(device="cpu") (the same composed host step, byte_host_train_native, bit for
# bit: ~/mojolearn-evidence/briefs-20261122/neural-consolidate-work/same_kernels_before_e282.json); code
# recoverable at the lane's parent commit.

# ---- from bindings/mojolearn/_byte_lm_impl.py
# TOMBSTONE: MOJOLEARN_BYTE_LM_LOGITS_ZERO_FILL (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_BYTE_LM_LOGITS_ZERO_FILL.ab-prep.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/mojolearn/_cnn_classifier.py
# TOMBSTONE: _PREDICT_ROWS, _LEGACY_STEP and _EPOCH_ENTRY (MOJOLEARN_XCNN_PY_STEPS), the measurement arms of the deleted hand CNN epoch, deleted 2026-11-09 by lane/x8-cnn-on-executor; code recoverable at f59d913b0b.
# Restore: git apply experiments/removed/X8_CNN_HAND_EPOCH.patch

# ---- from bindings/mojolearn/_cnn_common.py
# TOMBSTONE: MOJOLEARN_IDN_CNN_BN_FUSE (DROPPED-noise) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
# Tried: _F_BN_FUSE = 64, the fused BatchNorm flag bit.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CNN_BN_FUSE.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: the Python layer glue `_mixed`, `_idn`, `_idn2`, `_dev_of`, `_device_io_off`, `_size`,
# `_pin_weights`, `_pinned`, `_resident`, `_out_new`, `_auto_pin`, `_is_t`, `_on_dev`, `_host`,
# `Conv2d._res_w/_backward_res/_padded_shape/_out_shape/_group/_res_ok`, `CNNClassifier._build`,
# `BatchNorm2d._res_bn/_backward_res/_backward_dev` and `BasicBlock._conv_back_dev/_backward_chain`
# (dead copies of bindings/xcnn_conv_native_door.mojo, xcnn_bn_native.mojo and xcnn_classifier_native.mojo;

# ---- from bindings/mojolearn/_cnn_graph.py
# TOMBSTONE: the Python _backward_dev body (a dead copy of the native resident backward, 0 callers; removed)
    # deleted 2026-11-09 by lane/x9-moe-gcn-rules; code recoverable at origin/integ/pre-0867-w2 f59d913b0b.
    # Restore: git apply experiments/removed/XCNN_GRAPH_HAND_BACKWARD.patch
# TOMBSTONE: the Python _backward_dev body (a dead copy of the native resident backward, 0 callers; removed)
    # deleted 2026-11-09 by lane/x9-moe-gcn-rules; code recoverable at origin/integ/pre-0867-w2 f59d913b0b.
    # Restore: git apply experiments/removed/XCNN_GRAPH_HAND_BACKWARD.patch

# ---- from bindings/mojolearn/_cnn_layers.py
# TOMBSTONE: MOJOLEARN_IDN_CNN_BN_FUSE (DROPPED-noise) deleted 2026-10-10 by lane/postmerge-act-6; code recoverable at 9f83ea479.
    # Tried: BatchNorm2d._forward_dev_fused / _backward_dev_relu (the fused entries' glue).
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CNN_BN_FUSE.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/mojolearn/_decomp_linalg.py
# TOMBSTONE: _orthonormal_cols (helper of the deleted _rsvd_core) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch
# TOMBSTONE: _flip_u (orphan helper: the native linalg door flips the signs) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch
# TOMBSTONE: _rsvd_core (dead Python power-iteration loop: randomized_svd routes to the native linalg door) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch

# ---- from bindings/mojolearn/_decomp_manifold.py
# TOMBSTONE: _lanczos_batch, _lanczos_top (dead Python Lanczos driver: the top-eigenpair route runs in bindings/mani_decomp_native_door.mojo and x_decomp/kpca_owner.mojo) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch

# ---- from bindings/mojolearn/_decomp_owner.py
# TOMBSTONE: _seed_of (helper of the deleted _rsvd_core) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch

# ---- from bindings/mojolearn/_expansion_decomp.py
# TOMBSTONE: the Python decomp kit (`_M`, `_Kit`, the host buffer pool, `_vstack`/`_hstack`,
# `_dev_gather`, `_host_kit`, `_OP`, `_f32`, `_is_sparse`, `_mode`, `_norm`, `_tsqr_lstsq_core`)
# deleted 2026-11-11 by lane pyout-decomp-linalg: no product caller remained (every public
# operation is one call into its native owner; the native twins are bindings/decomp_kit_native_door.mojo,
# mani_kit.mojo and linalg_ops_kit.mojo). Code recoverable at 6f82d0255d.
# TOMBSTONE: _randomized_decompose (dead Python randomized PCA / TruncatedSVD arm: the owners in x_decomp/pca_randomized.mojo and x_decomp/tsvd_owner.mojo run it) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch

# ---- from bindings/mojolearn/_expansion_metrics.py
# TOMBSTONE: `_OPS` (the x_metrics op name -> id dict, handed to every native metric program as a Python
# context table and snapshotted per program) deleted 2026-11-12 by lane metric-programs-2: the codes are
# the typed table core/metrics_program_plan.mojo `metric_opcode`; code recoverable at 4f5a5ae6d8.
# TOMBSTONE: `_binding` (the Python numeric_mode string check and binding load; no product caller: every
# function below is one native call and its mode is resolved and refused natively,
# bindings/classical_labels_door.mojo `_metrics_mode`) and the unused Python copies of the x_metrics kind
# tables `_CM_*`, `_WSUM_BLOCK`, `_NORM_MODES`, `_KAPPA_W`, `_ROW`, `_CF_OUT`, `_CF_CHUNK`, `_CO_*`, `_RANK_*`,
# `_ROC_ONE_CLASS`, `_OVO_WORDS`, `_ROWS_MSG` (their owners are bindings/metrics_exp_cls_door.mojo and
# TOMBSTONE: P1_DEAD_PY_CURVE_DRIVERS (removed: the unreachable Python curve/metric drivers _FoldCurve, _curves, _fold_curves, _curve_out, _ovr, roc_auc_options, ... and the other unreferenced work functions of _expansion_metrics, _expansion_decomp, _expansion_prep, preprocessing, linear_model, _linalg_impl, _expansion_neighbors, _labels; their native owners are bindings/metrics_exp_curve.mojo and bindings/mcls_ranking.mojo) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_DEAD_PY_CURVE_DRIVERS.patch.

# ---- from bindings/mojolearn/_host_prep.py
# TOMBSTONE: `_HostScaler._binding(mode)` (the Python IDENTICAL-only refusal and binding
    # selection; no caller: the host scalers run through their native owners) deleted 2026-11-14
    # by lane py-classical-linalg; code recoverable at 9140ed9c6c.

# ---- from bindings/mojolearn/_labels.py
# TOMBSTONE: _labels.flat_view / _CTYPES / _FORMAT_OF_DTYPE (a ctypes memoryview over an Array's
# storage; no product caller since the label scans moved native) deleted 2026-11-15 by lane py-buffer;
# code recoverable at 8579360a2e.
# TOMBSTONE: _labels._plain_labels / _classes_and_codes / _sorted_plain_classes /
# _kind_of_type / _first_true / _check_label_kinds (the Python ORDER RULE walk)
# deleted 2026-11-09 by lane p2-labels-lists-arrays: `sorted_classes` is one
# native call (bindings/classical_labels_door.mojo `_sorted_classes`); the oracle
# copies live in tests/test_hotpath_native.py.
# TOMBSTONE: _labels.str_labels (its one product caller, unique_inverse, is native) deleted
# 2026-11-14 by lane py-admission; the oracle copy is tests/_former_prep_labels.py.
# TOMBSTONE: _labels.label_kind / classes_from_member / threshold_codes (no product caller:
# bindings/classical_labels_door.mojo labels_label_kind, the forest archive reader and
# bindings/svc_common_door.mojo own them) deleted 2026-11-14 by lane py-admission; code
# recoverable at 1fac46234f; the test oracles' copy of label_kind is tests/_former_prep_labels.py.
# TOMBSTONE: _labels._decode_list_native / _decode_labels_native (the Python
# decode seams; every decode is one native call now) deleted 2026-11-09 by lane
# p2-labels-lists-arrays; the frozen copies the legacy test oracle reads live in
# tests/_legacy_host_inference.py.

# ---- from bindings/mojolearn/_linalg_impl.py
# TOMBSTONE: MOJOLEARN_QR_FAST_DEV / MOJOLEARN_SVD_FAST_CHOLQR deleted 2026-10-09 on lane/owed-deletions-D1 took their
# only caller-facing helper, `_fast_apple_kit`; code recoverable at b639a2bd2.
# TOMBSTONE: MOJOLEARN_TSVD_FAST_CHOLQR3 (DROPPED-slower) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: _tsvd_cholqr_r (the binding's x_decomp_tsvd_cholqr_r, None when absent).
# Restore: git apply experiments/removed/MOJOLEARN_TSVD_FAST_CHOLQR3.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_SVD_QFIX (DROPPED-slower) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: _SVD_QFIX_NULL_RTOL = 2^-40, the TSQR route's U_R null cut.
# Restore: git apply experiments/removed/MOJOLEARN_SVD_QFIX.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: `_svd_tall` (the Python tall SVD on the decomp kit, lstsq's and
# LinearRegression's TSQR solve) and its `_svd_stage_timer` deleted 2026-11-11 by
# lane pyout-decomp-linalg: no caller remained; the native twin is
# bindings/decomp_kit_native_door.mojo `svd_tall` (lstsq) and bindings/linalg_ops_decomp_door.mojo.
# Code recoverable at 6f82d0255d.

# ---- from bindings/mojolearn/_mamba_impl.py
# TOMBSTONE: _take (dead code: no caller; the native constructor takes the weight dict) deleted 2026-11-09 by 78dffe4a08; code recoverable at 78dffe4a08^.
# Restore: git show 78dffe4a08^:python/mojolearn/_mamba_impl.py (the commit also moved the retained block drivers to tests/_mamba_block_reference.py)

# ---- from bindings/mojolearn/_metrics_common.py
# TOMBSTONE: the Python program builders `_Prog`, `_Reg`, `_group`, `_counts`, `_scan_flag`, `_proba`,
# `_targets`, `_pos_label`, `fold_rows`, `_fold_rows_run`, `_r2_sums_of` and their helpers (dead copies of the
# native owners above; lane pyout-metrics-cnn) deleted 2026-11-11; code recoverable at 6f82d0255d.
# TOMBSTONE: family_metrics_real, family_mexp_integral (dead context entries: no native owner read them) deleted 2026-11-09 by cb99d1b18c; code recoverable at cb99d1b18c^.
# Restore: git apply experiments/removed/dead_code_p5_20261109.patch
# The score binding's connection in the shared context (its device and CPU
# images by mode, `family_binding_connections`), at import: the image that
# publishes the native R^2 table (core/metrics_entry_table.mojo) the x_linear

# ---- from bindings/mojolearn/_metrics_impl.py
# TOMBSTONE: the Python label and weight preparation `_vector_shape`, `_is_float64`, `_as_i32_1d`,
# `_sample_weight_f32`, `_prepare_cluster_labels`, `_NATIVE_MIN_LABELS`, `_native_union_codes` (no product
# caller: every public metric is one native call, and their native owners are bindings/mcls_common_unpack.mojo
# `_as_i32_1d` / `_sample_weight_f32`, bindings/mcls_cluster_door.mojo `_prepare_cluster_labels`,
# bindings/metrics_reg_door.mojo and bindings/metrics_exp_common_unpack.mojo `_weights`) deleted 2026-11-15 by
# TOMBSTONE: the Python classification label preparation `_classification_labels`, `_EncodedLabels`,
# `_classification_encoded`, `_native_classification_labels`, `_label_set`, `_label_map`, `_classification_pair`
# (no product caller; native owners bindings/mcls_common_unpack.mojo, bindings/metrics_exp_common_unpack.mojo,
# bindings/classical_labels_door.mojo, bindings/mcls_classify_door.mojo) deleted 2026-11-15 by lane py-metrics;
# code recoverable at fcc934a37c.
# TOMBSTONE: `_selected_labels`, `_encode_classification` (no product caller; native owners
# bindings/mcls_common_unpack.mojo and bindings/metrics_exp_common_unpack.mojo `_selected_labels`) deleted
# 2026-11-15 by lane py-metrics; code recoverable at fcc934a37c.

# ---- from bindings/mojolearn/_metrics_regression.py
# TOMBSTONE: `_TERM` (the reg_term name -> kind dict, a Python context table) deleted 2026-11-12 by lane
# metric-programs-2: core/metrics_program_plan.mojo `metric_term`; code recoverable at 4f5a5ae6d8.

# ---- from bindings/mojolearn/_mode.py
# TOMBSTONE: `_result_fields` (the result structure walk of `digest`) moved unchanged to
# bindings/fitted_digest_door.mojo `_digest_result_fields` (lane typed-core-L8 wave 5b); recoverable at 5429c86434.

# ---- from bindings/mojolearn/_native_classical_bridge.py
# TOMBSTONE: the retained Python-callable CPU cells (`ols_predict`, `ols_fit`, `ridge_fit`, the `lm_*` helpers,
    # `py2mojo_rows` and ten optional ones; no reader: the owner calls the published native table through the
    # connection owner below) deleted 2026-11-20 by lane pilot-ridge-device; code recoverable at bc0418b70a.
# TOMBSTONE: the retained Python-callable cells of the estimators binding (`ridge_fit`, `ols_fit`,
            # `ols_predict`, the `lm_*` helpers, `py2mojo_rows` and ten optional ones; no reader: fit, predict and
            # score call the published native table through the connection owner, resolved once per estimator)
            # deleted 2026-11-20 by lane pilot-ridge-device; code recoverable at bc0418b70a.

# ---- from bindings/mojolearn/_native_loaded_modules.py
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (the `_struct` connection: only SmallMLPTrainer's item reader, bindings/small_mlp_items_door.mojo, read it.)

# ---- from bindings/mojolearn/_native_optimizer_bridge.py
# TOMBSTONE: MOJOLEARN_SEQ_DEVICE_IO_OFF (env; removed: plumbing, the same kernels on host arrays vs resident tensors, rule 2026-11-22) deleted 2026-11-23 by lane/ab-owners; code recoverable at d125cb97c7.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SEQ_DEVICE_IO_OFF.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/mojolearn/_native_parallel_shard.py
# TOMBSTONE: PLAN_BINDINGS (dead code: the tuple of every binding exporting device_plan_* that the retired
# verify --par placement witness read; no reader since a417309926) deleted 2026-12-02 by lane untangle-bridges-2;
# code recoverable at its parent commit.

# ---- from bindings/mojolearn/_neighbors_common.py
# TOMBSTONE: _expansion_neighbors._dense / _f32 (no caller; the neighbors doors admit X natively)
# deleted 2026-11-15 by lane py-buffer; code recoverable at 8579360a2e.
# TOMBSTONE: _neighbors_common._accuracy (dead code: no caller; the neighbors classifiers score natively, and its
# import of _expansion_metrics charged the metrics family to every neighbors lane) deleted 2026-12-02 by lane
# untangle-bridges-2; code recoverable at its parent commit.
# TOMBSTONE: _expansion_neighbors._f32_1d / _i32 (no caller) deleted 2026-11-15 by lane
# py-buffer; code recoverable at 8579360a2e.
# TOMBSTONE: MOJOLEARN_XN_OLD_ITEMS (unmeasured old-path arm: the one-item forms the tiled, resident and fused
# operations replaced) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 3758b6481a.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XN_OLD_ITEMS.patch
# The A/B arms above as the LocalOutlierFactor / NearestCentroid / KNNImputer
# owner reads them (bindings/neighbors_local_native_door.mojo): the import-time values.
# TOMBSTONE: MOJOLEARN_XN_FAST_TILED_RBF (DROPPED-noise) deleted 2026-10-03 by f103d7381; code recoverable at f103d7381^.
# Restore: git apply experiments/removed/MOJOLEARN_XN_FAST_TILED_RBF.patch; record in docs/TOMBSTONES.md.
# LabelPropagation / LabelSpreading's kNN-graph loop is one resident op
# (`lp_iterate_knn`) on every binary.
# TOMBSTONE: x_neighbors_lp_fast_resident (dead export: always 1) deleted 2026-11-09 by lane/n3b-sgd-on-program-fit; code recoverable at 5b5490960d.
# Restore: git apply -3 experiments/removed/N3B_SGD_HOST_EPOCH_LOOPS.patch
# TOMBSTONE: _take_rows / _take_cols (no caller) deleted 2026-11-15 by lane py-buffer;
    # code recoverable at 8579360a2e.

# ---- from bindings/mojolearn/_prep_common.py
# TOMBSTONE: MOJOLEARN_IDN_LAB_UNIQUE_HIST, MOJOLEARN_IDN_LAB_CODES_DIRECT, MOJOLEARN_IDN_LAB_ONE_ENTRY (losers: label-encoder 2.1-2.6x, label-binarizer istella 1.15-1.39x slower, NV + AMD) deleted 2026-10-11 by de9ce7b39; code recoverable at de9ce7b39^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_LAB_UNIQUE_HIST_CODES_DIRECT_ONE_ENTRY.patch
    # lane apple-fast-q-clf (x_prep/proba64.mojo, in the py2mojo range): staged only when the
    # binding exports x_prep_proba64 (FAST)
# TOMBSTONE: MOJOLEARN_PT_SPEC (DROP: +10% vs COLBATCH) deleted 2026-10-09 on lane/owed-deletions-D2: flag bit 2 and
# _PT_FAST_SPEC; code recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_PT_SPEC.patch
# TOMBSTONE: MOJOLEARN_X_PREP_FAST_NONEG (DROPPED-noise) deleted 2026-10-03 by 10a9ab8eb; code recoverable at 10a9ab8eb^.
# Restore: git apply experiments/removed/MOJOLEARN_X_PREP_FAST_NONEG.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/mojolearn/_runtime_fallbacks.py
# TOMBSTONE: array-length-metadata (removed: len(Array) enters no Python frame) deleted 2026-11-09 by lane p2-labels-lists-arrays; code recoverable at e68654a757.
# Restore: git apply experiments/removed/P2_LABELS_LISTS_ARRAYS.patch

# ---- from bindings/mojolearn/_sk_validate.py
# TOMBSTONE: _sk_validate._is_sparse / _format_kind / _scalar_kind (describe's Python
# probes) deleted 2026-11-15 by lane py-buffer: bindings/labels_admission_unpack.mojo
# admission_describe reads them natively; code recoverable at 8579360a2e.
# TOMBSTONE: _sk_validate._all_finite / _finite_array / _integral_array (the value scans) deleted
# 2026-11-14 by lane py-admission: bindings/labels_admission_unpack.mojo admission_check_x_op /
# admission_check_y_op scan X and y natively; code recoverable at 1fac46234f.
# TOMBSTONE: _sk_validate.whole_float_labels (no product caller: bindings/neighbors_knn_native_door.mojo
# owns it) deleted 2026-11-14 by lane py-admission; the oracle copy is tests/_legacy_neighbors_knn.py.
# TOMBSTONE: _sk_validate._scans_x deleted 2026-11-15 by lane py-buffer: the scan sets are
# folded into the per-class words of `_x_words`; code recoverable at 8579360a2e.
# TOMBSTONE: _sk_validate._check_lengths deleted 2026-11-14 by lane py-admission: the
# lengths refusal is admission_check_y_op's (bindings/labels_admission_unpack.mojo), called
# by _check_y with the rows of X; code recoverable at 1fac46234f.

# ---- from bindings/mojolearn/_training_impl.py
# TOMBSTONE: lr_schedule_fill (dead native entry: no live caller) deleted 2026-10-26 by a98f13f57; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/lr_schedule_fill.patch
# TOMBSTONE: _training_impl._c32 (no product caller: the public ops admit their float32 inputs
# natively) deleted 2026-11-15 by lane py-buffer; code recoverable at 8579360a2e.
# TOMBSTONE: SAMBA_HEAD_LOSS (training.samba_head_loss and its entries: no caller after SambaStack left) deleted 2026-12-01 by lane/p090n-sambafix; code recoverable at ff77a6d90c.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA_LEFTOVERS.patch

# ---- from bindings/mojolearn/_transformer_impl.py
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
# Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
# (`TransformerForwardTape`, the opaque single-use forward ticket.)
# TOMBSTONE: TransformerBlock._call_impl (with _call, _call_fresh, _call_fresh_session, _call_int15; dead: no caller, forward/step run the native neural_block door) deleted 2026-11-09 by lane x4-transformer-on-executor; code recoverable at f59d913b0b.
    # Restore: git apply experiments/removed/TRANSFORMER_BLOCK_PY_CALL_PATHS.patch
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
    # Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
    # (`TransformerBlock.forward_with_tape` / `backward_from_tape`; `backward` is the
    # training path.)

# ---- from bindings/mojolearn/_trees_common.py
# TOMBSTONE: MOJOLEARN_TE_ADA_SESSION_OFF / MOJOLEARN_IDN_ADA_SESSION_OFF (bits 2 and 128, escapes from the AdaBoost
# data session) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ADA_SESSION_OFF.patch
# TOMBSTONE: MOJOLEARN_KSHAP_FAST_OVERLAP (DROPPED-noise: kernel-shap istella neutral, verdicts batch 6) deleted 2026-10-09
# on lane/owed-deletions-D1 (next chunk's synthetic rows + download overlapped with the model); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_KSHAP_FAST_OVERLAP.patch; record in docs/TOMBSTONES.md.
#   MOJOLEARN_PSHAP_DELTA (FAST Apple default; _OFF rollback): the
#     PermutationExplainer model runs only on the synthetic rows that differ
# TOMBSTONE: MOJOLEARN_PSHAP_FAST_OVERLAP (DROPPED-slower: permutation-shap taxi +26.6%, verdicts batch 6) deleted 2026-10-09
# on lane/owed-deletions-D1 (next chunk's delta rows + download overlapped with the model); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_PSHAP_FAST_OVERLAP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: _indices / _gather / _gather_codes / _gather_vec / _acc_cols / _acc / _scale (no
    # caller: bindings/trees_public_boost_door.mojo owns the bagging and boosting gathers) deleted
    # 2026-11-15 by lane py-buffer; code recoverable at 8579360a2e.

# ---- from bindings/mojolearn/_tsa_impl.py
# TOMBSTONE: _series_major (Python admission helper, zero callers: the TSA doors admit y natively in bindings/tsa_public_native_door.mojo) deleted 2026-11-08 by lane a4-admit-sequence-tsa-neural; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A4_ADMISSION_HELPERS.patch.

# ---- from bindings/mojolearn/_x_sequence_device.py
# TOMBSTONE: MOJOLEARN_SEQ_DEVICE_IO_OFF (env; removed: plumbing, the same kernels on host arrays vs resident tensors, rule 2026-11-22) deleted 2026-11-23 by lane/ab-owners; code recoverable at d125cb97c7.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SEQ_DEVICE_IO_OFF.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/mojolearn/_x_sequence_norm.py
# TOMBSTONE: MOJOLEARN_LN_CLASS_DEVICE_IO_OFF (env; removed: decided A/B, post-merge 2026-10-10 NV 0.96 / AMD 1.03, neutral = noise = loser) deleted 2026-11-23 by lane/ab-prep-neural; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_LN_CLASS_DEVICE_IO_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_LN_KEEP_STATS_OFF (env; removed: decided A/B, post-merge 2026-10-10 NV 0.95 / AMD 1.07, neutral = loser) deleted 2026-11-23 by lane/ab-prep-neural; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_LN_KEEP_STATS_OFF.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/mojolearn/adapters/__init__.py
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1; mojolearn.adapters.torch
# is now an ImportError naming the replacement; code recoverable at 1c4c1c3b4b.
# Restore: git apply experiments/removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md).
# TOMBSTONE: mojolearn_train (removed API: the MAX operations) deleted 2026-11-30 by lane torch-op-retire-1;
# mojolearn.adapters.max is now an ImportError naming the replacement; code recoverable at 7cdd03cf00.
# Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).

# ---- from bindings/mojolearn/adapters/max.py
# TOMBSTONE: mojolearn_train (removed API: the MAX operations mojolearn_train / mojolearn_train_resume, the package
# mojolearn_ops.mojoc, the C ABI library libmojolearn_adapter.so and this module's custom_extensions /
# native_library_path / parameters) deleted 2026-11-30 by lane torch-op-retire-1 (Andrew, 2026-11-30); code
# recoverable at 7cdd03cf00.
# Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md
# TOMBSTONE: torch.ops.mojolearn.operation, the MAX ops mojolearn_matmul / mojolearn_relu / mojolearn_operation0..3 and the
# native mojolearn_adapter_operation* entries over run_operation (removed API: whole-model only) deleted 2026-10-24 by
# 761a927d6 and the commits after it on lane/adapters-whole-model-20261024; code recoverable at 761a927d6^ (= b022e2ea5).
# Restore: no patch (removed API, not an experiment define); check the files out of b022e2ea5 (docs/TOMBSTONES.md,
# "Framework adapter per-operation surfaces").

# ---- from bindings/mojolearn/adapters/torch.py
# TOMBSTONE: torch.ops.mojolearn.train (removed API: the registered PyTorch operator, its C++ registration
# mojolearn_torch.so and this module's ops / library_path / native_library_path) deleted 2026-11-30 by lane
# torch-op-retire-1 (Andrew, 2026-11-30); code recoverable at 1c4c1c3b4b.
# Restore: git apply experiments/removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md
# "torch.ops.mojolearn.train").

# ---- from bindings/mojolearn/host_surface.py
# TOMBSTONE: MOJOLEARN_BYTE_LM_PROGRAM_STEP (decided B arm, L40S ba08dac006 lm-train-step bytes B 1.36x slower) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
            # Restore: git apply experiments/removed/MOJOLEARN_BYTE_LM_PROGRAM_STEP.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch

# ---- from bindings/mojolearn/linalg_fast.py
# TOMBSTONE: matmul_fused, has_fused and EPILOGUES (the fused-epilogue GEMM face) deleted 2026-11-15 by
# lane/expdel2-tooling: the AFN epilogue arm (MOJOLEARN_AFN_GEMM_EPILOGUE) was deleted the same day, so no binding
# exports gemm_fused and matmul_fused always raised.
# RESTORED 2026-11-15 (lane/restore-apple-fast-neural): the face of the restored Apple fast opt-in arm
# MOJOLEARN_AFN_GEMM_EPILOGUE (default off; it raises NotImplementedError unless the binding exports gemm_fused).

# ---- from bindings/mojolearn/linear_model.py
# TOMBSTONE: linear_model `_shape_of` re-export, `_flatten`, `_INT_FORMATS`, `_buffer_format`, `_is_integer_labels`
# and `_dtype_name` (no product caller: neighbors.py imported them unused since lane py-neighbors; their last caller,
# the frozen oracle tests/_legacy_neighbors_knn.py, carries its own copies) deleted 2026-11-15 by lane py-dedupe;
# code recoverable at 6906a59111.
# TOMBSTONE: `_r2_sums` (the Python `_Reg` / `_r2_sums_of` R^2 program; no product caller, its native owners
# are core/linear_score_program.mojo and bindings/svc_common_door.mojo `svc_r2_sums`) deleted 2026-11-11 by lane
# pyout-metrics-cnn; code recoverable at 6f82d0255d.
# TOMBSTONE: linear_model `_round_f32`, `_labels_1d`, `_accuracy_host`, `_col_sums`, `_means`,
# `_weight_total`, `_column_means`, `_vector_mean`, `_dims`, `_helper_output` and `_center` (no product
# caller: the OLS/Ridge fit, its centering and sample-weight total are glm/p3_linear_impl.mojo and
# bindings/x_linear_native_door.mojo; the score's shape refusal and match count are
# bindings/svc_common_door.mojo and bindings/logistic_native_door.mojo) deleted 2026-11-14 by lane
# TOMBSTONE: linear_model._check_sample_weight and the module _sample_weight (no product caller:
# every door admits sample_weight natively, bindings/admitted_input_unpack.mojo admit_weights)
# deleted 2026-11-14 by lane py-admission; the frozen oracle is tests/_legacy_sample_weight.py.
# TOMBSTONE: MOJOLEARN_OLS_FAST_DEVICE_CENTER (DROPPED-semantics) deleted 2026-10-03 by dd83da010; code recoverable at dd83da010^.
# Restore: git apply experiments/removed/MOJOLEARN_OLS_FAST_DEVICE_CENTER.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: `_ols_tsqr_centered` (the Python OLS one-entry TSQR solve on the decomp
# kit) deleted 2026-11-11 by lane pyout-decomp-linalg: it had no caller (the native
# linear owner, bindings/x_linear_native_door.mojo, runs the fit). Code recoverable at 6f82d0255d.

# ---- from bindings/mojolearn/model_selection.py
# TOMBSTONE: _prepare_folds (dead Python fold validation: cross_val_score runs family_msel_cross_val_score, bindings/msel_cv_door.mojo) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch
# TOMBSTONE: _cv_fast_defines, family_msel_fast_defines, family_msel_native, family_msel_xm (dead code: no native owner read the three context entries, and _cv_fast_defines fed only family_msel_fast_defines) deleted 2026-11-09 by cb99d1b18c; code recoverable at cb99d1b18c^.
# Restore: git apply experiments/removed/dead_code_p5_20261109.patch
# TOMBSTONE: _cv_fast_on, _native_default_cv, _CV_TRUST_FOLDS_BIT (helpers of the deleted _prepare_folds; bindings/msel_cv_door.mojo msel_fast_on / msel_native_default_cv run them) deleted 2026-11-08 by bddde2ea2e; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_python_loops.patch
# TOMBSTONE: _fit_score_fold (dead code: no caller; bindings/msel_cv_door.mojo fits and scores each fold natively) deleted 2026-11-09 by cb99d1b18c; code recoverable at cb99d1b18c^.
# Restore: git apply experiments/removed/dead_code_p5_20261109.patch
# TOMBSTONE: _proba_column1 (dead code: no caller; the native scorer reads column 1 itself) deleted 2026-11-09 by cb99d1b18c; code recoverable at cb99d1b18c^.
# Restore: git apply experiments/removed/dead_code_p5_20261109.patch

# ---- from bindings/mojolearn/models/causal_lm.py
# TOMBSTONE: CausalLM._make_blocks, _ids, _check_positions (dead code: no caller; the native
    # owner builds blocks and admits ids and positions) deleted 2026-11-09 by 57b86ba5ac; code
    # recoverable at 57b86ba5ac^.
    # Restore: git apply experiments/removed/dead_code_p5_20261109.patch

# ---- from bindings/mojolearn/neural_inference.py
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (`MLPInference`, the forward-only 8-16-3 MLP on the CPU, and its connection `_connect_mlp_inference`.)
# TOMBSTONE: TransformerBlockInference, Mamba1BlockInference, Mamba2BlockInference,
# Mamba3BlockInference and their base _RecurrentBlockInference (subclasses of the GPU block
# classes that forced the CPU route and refused backward; same kernels and bits as
# Block(device="cpu")) deleted 2026-11-22 by lane neural-consolidate-2; code recoverable at
# 3b21e609f3. Use TransformerBlock(..., device="cpu") and the Mamba blocks likewise.
# TOMBSTONE: SAMBA (removed by Andrew's direction, 2026-12-01: its blocks are public layer kinds of Sequential; not maintained as a model) deleted 2026-12-01 by bfa2349717; code recoverable at bfa2349717^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA.patch
# (`SambaInference`, the forward-only `SambaStack` language model on the CPU.)

# ---- from bindings/mojolearn/neural_network.py
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (`SmallMLPTrainer`, the fixed 8-16-3 trainer; `Sequential().linear(16).relu().linear(3)` serves its use.)

# ---- from bindings/mojolearn/parallel_training.py
# TOMBSTONE: SAMBA (removed by Andrew's direction, 2026-12-01: its blocks are public layer kinds of Sequential; not maintained as a model) deleted 2026-12-01 by bfa2349717; code recoverable at bfa2349717^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA.patch
# (`ParallelNeuralTrainer`, ordered multi-GPU gradients for SambaStack, its only remaining arm, with
# `_parallel_neural.py`, `_parallel_neural_admission.py` and `_native_parallel_neural_worker.py`.)

# ---- from bindings/mojolearn/tests/_former_prep_labels.py
# TOMBSTONE: MOJOLEARN_IDN_LAB_UNIQUE_HIST, MOJOLEARN_IDN_LAB_CODES_DIRECT, MOJOLEARN_IDN_LAB_ONE_ENTRY (losers: label-encoder 2.1-2.6x, label-binarizer istella 1.15-1.39x slower, NV + AMD) deleted 2026-10-11 by de9ce7b39; code recoverable at de9ce7b39^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LAB_UNIQUE_HIST_CODES_DIRECT_ONE_ENTRY.patch

# ---- from bindings/mojolearn/tests/_legacy_neighbors_graph.py
# TOMBSTONE: MOJOLEARN_CC_FAST_OFF (removed) deleted 2026-10-08 by 2851a6627; code recoverable at 2851a6627^.
        # Restore: git apply experiments/removed/MOJOLEARN_CC_FAST_OFF.patch; record in docs/TOMBSTONES.md.
        # lane gap-graph (2026-10-08, plan gaps-2026-10-08 (git history) 5.3): the
        # GPU binding on every vendor and tier runs the batched rounds and
        # compacts the labels itself in order of first appearance

# ---- from bindings/mojolearn/tests/_legacy_neighbors_loc.py
# TOMBSTONE: MOJOLEARN_NC_SPLIT_OPS (LOSER: NV L40S 4 cells, median 5.76, nearest-centroid fit istella 59.45 -> 625 ms, taxi 16.58 -> 290 ms) deleted 2026-11-24 by lane/ab-outcome-3 (o3-trees); code recoverable at a0324a1c4c.
            # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NC_SPLIT_OPS.ab-outcome-3.patch
# TOMBSTONE: MOJOLEARN_NC_FAST_CLS1_PREDICT (DROPPED-noise) deleted 2026-10-03 by 9decae29f; code recoverable at 9decae29f^.
            # Restore: git apply experiments/removed/MOJOLEARN_NC_FAST_CLS1_PREDICT.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/mojolearn/tests/test_byte_lm_host_native_provider.py
# TOMBSTONE: test_host_native_provider_reuse_and_transactional_outputs and
# test_host_public_constructor_restore_and_consumed_metadata (LanguageModelHostTrainer)
# deleted 2026-11-22 by lane neural-consolidate with the class: CPU training is
# LanguageModelTrainer(device="cpu"), whose step is the same composed host step.

# ---- from bindings/mojolearn/tests/test_byte_lm_step_routes.py
# TOMBSTONE: MOJOLEARN_BYTE_LM_PROGRAM_STEP (decided B arm, L40S ba08dac006 lm-train-step bytes B 1.36x slower) deleted 2026-11-17 by lane/fb12-loser-arms; code recoverable at 2203db7094.
# Restore: git apply experiments/removed/MOJOLEARN_BYTE_LM_PROGRAM_STEP.fb12-loser-arms.patch; record in docs/TOMBSTONES.md.
# (test_both_routes_give_the_same_loss_words and route_words compared the hand and program builds.)

# ---- from bindings/mojolearn/tests/test_generation_engine_admission.py
# TOMBSTONE: MOJOLEARN_GENERATION_NATIVE_ENGINE_OFF (old path no faster: NV L40S 2 cells, median 1.00) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at 070015d016.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GENERATION_NATIVE_ENGINE_OFF.ab-outcome-2.patch
# On a GPU the resident forward takes this fixture, so the engine admission is
# checked on the CPU install.
# TOMBSTONE: MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF (old path no faster: NV L40S 2 cells, median 1.00) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at 1e8aa88da1.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF.ab-outcome-2.patch

# ---- from bindings/mojolearn/tests/test_generation_metadata_snapshot.py
# TOMBSTONE: MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF (old path no faster: NV L40S 2 cells, median 1.00) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at 1e8aa88da1.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF.ab-outcome-2.patch

# ---- from bindings/mojolearn/tests/test_generation_route_controls.py
# TOMBSTONE: MOJOLEARN_EXPERIMENT_GENERATION_ROUTE_LEGACY (LOSER: NV L40S 2 cells, median 2.29, mojolearn-162m generate 3.36x slower) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_EXPERIMENT_GENERATION_ROUTE_LEGACY.ab-outcome-2.patch
# Its two legacy-only cases (the explicit legacy route's upload policy, and the
# explicit legacy reuse failure) went with it; the checkpoint case runs on
# every FP32 + REUSE wheel and the weight read-only case on every wheel.

# ---- from bindings/mojolearn/tests/test_host_iforest_native.py
# TOMBSTONE: test_iforest_fixed_numerical_entry_refuses_python_callback (a Python callback put in place of the `iforest_run` entry) deleted 2026-11-21 by lane/ma-pub-trees: the doors call the native iforest entry (core/iforest_entry.mojo), there is no Python entry left to replace; recoverable at b7d83c52a9.

# ---- from bindings/mojolearn/tests/test_hotpath_native.py
# TOMBSTONE: test_big_list_input, _awkward_buffers, test_buffer_input_matches and
# test_a_strided_float32_view_takes_the_helper (they ran the deleted `_buffer.as_*_c` converters; the
# "buffers" group went with them) deleted 2026-11-15 by lane py-tail-2; code recoverable at 1a9d8c01bd.

# ---- from bindings/mojolearn/tests/test_list_input_float32.py
# TOMBSTONE: the `_buffer.materialize_f32_lists` / `as_f32_c` tests (they tested the deleted Python
# conversion layer) deleted 2026-11-15 by lane py-tail-2; code recoverable at 1a9d8c01bd.

# ---- from bindings/mojolearn/tests/test_native_convert.py
# TOMBSTONE: the `_buffer.as_f32_c` / `as_f32_colmajor` conversion and native-store tests (they tested the
# deleted Python conversion layer) deleted 2026-11-15 by lane py-tail-2; code recoverable at 1a9d8c01bd.

# ---- from bindings/mojolearn/tests/test_native_nonzero.py
# TOMBSTONE: test_direct_binding_refusals (it called the nonzero_f64_count / nonzero_f64_fill by-name exports,
# deleted 2026-11-23 on lane/sab-host-missed-cls; the native refusals stay in checks/native_tests/nonzero_scan.mojo)
# deleted with them; code recoverable at 4519097d38.

# ---- from bindings/mojolearn/tests/test_neural_surface_consistency.py
# TOMBSTONE: test_host_trainer_optimizer_defaults_match_the_gpu_trainer deleted 2026-11-22 by lane
# neural-consolidate: LanguageModelHostTrainer is gone; CPU training is the GPU trainer's own class
# (device="cpu"), so there is one set of defaults.

# ---- from bindings/mojolearn/tests/test_numpy_free_core.py
# TOMBSTONE: test_f64_to_f32_matches_numpy_bit_for_bit, test_int_to_f32_matches_numpy,
# test_colmajor_matches_asfortranarray, test_c_order_from_any_layout_matches_ascontiguousarray (they tested
# the deleted `_buffer.as_*_c` converters; casts are native, checks/native_tests/core_convert.mojo) deleted
# 2026-11-15 by lane py-tail-2; code recoverable at 1a9d8c01bd.

# ---- from bindings/mojolearn/tests/test_resident_generation_contract.py
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF (old path no faster: NV L40S 2 cells, median 1.00) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at 1e8aa88da1.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF.ab-outcome-2.patch

# ---- from bindings/mojolearn/tests/test_resident_profile_contract.py
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF (old path no faster: NV L40S 2 cells, median 1.00) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at 1e8aa88da1.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF.ab-outcome-2.patch

# ---- from bindings/mojolearn/tests/test_resident_sampling_policy.py
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF (old path no faster: NV L40S 2 cells, median 1.00) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at 1e8aa88da1.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CAUSAL_LM_RESIDENT_FORWARD_OFF.ab-outcome-2.patch
# TOMBSTONE: MOJOLEARN_GENERATION_NATIVE_ENGINE_OFF (old path no faster: NV L40S 2 cells, median 1.00) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at 070015d016.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GENERATION_NATIVE_ENGINE_OFF.ab-outcome-2.patch

# ---- from bindings/mojolearn/tests/test_transformer_public_boundary.py
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
# Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
# (the forward_with_tape / backward_from_tape lifecycle, ticket and hook tests.)
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
# Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
# (the budget-aware tape retention and replay test.)

# ---- from bindings/msel_common_door.mojo
# TOMBSTONE: msel_native / msel_entry (by-name helper reads of `family_msel_entries`; no caller left) deleted
# 2026-12-04 by lane typed-core-L8 wave 4f; code recoverable at 2925888889.
# TOMBSTONE: `msel_signed32` (the door's wrapper of `msel_split_signed32` for permutation_test_score's per-group
# draw stages) deleted 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at d8227f9461 (its one caller moved
# into core/msel_search_run.mojo `_target_rows`, which calls `msel_split_signed32`).
# TOMBSTONE: `permutation_rows` (one door program of permute + rows64 stages, read back as int64 row Arrays)
    # deleted 2026-12-04 by lane FW-MS wave 6, no caller left (whole-repo rg: comments only; its callers moved to
    # core/msel_split_plan_run.mojo `msel_draw_rows` and core/msel_search_run.mojo `_target_rows` in wave 5);
    # code recoverable at e8c4873f16.
# TOMBSTONE: `msel_resident_op` (each `_Resident` lifecycle operation as a Python call of the rows door's C function
# with the Python `_Resident` instance, an operation string and an argument tuple; the door then read the
# instance's owner slot per operation) deleted 2026-12-05 by audit AMS, wave 6: the model-selection doors hold the
# resident state's view (`MselResident`) and call the resident door's typed lifecycle
# (bindings/arena_resident_native_door.mojo `arena_resident_open` / `arena_resident_take` /
# TOMBSTONE: `msel_take_any` (a list / tuple taken by index, else one device gather out of a `_Resident` used once)
# deleted 2026-12-04 by lane FW-MS wave 6, no caller left (whole-repo rg: one comment, bindings/msel_split_door.mojo);
# code recoverable at e8c4873f16.

# ---- from bindings/msel_cv_door.mojo
# TOMBSTONE: MOJOLEARN_CV_FAST_SLICE (plumbing folded into the typed search RUN, rule 2026-11-22) deleted 2026-11-23 by lane/mf-msel5b; code recoverable at 6f0a3de6ed.
# Restore: git apply experiments/removed/MOJOLEARN_CV_FAST_SLICE.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: `msel_fit` (the estimator's own Python `fit` called by the parallel cross_val_score worker, per fold)
# deleted 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at d8227f9461. The worker's folds are the search
# kind's typed RUN (bindings/parallel_cv_native_door.mojo `_fold_rows`).
# TOMBSTONE: `msel_cv_folds_admitted` (permutation_test_score's per-permutation fold split over the X, y and groups
# it materialized once) deleted 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at d8227f9461. Its one
# caller's permutations redraw their folds in the search RUN (core/msel_search_run.mojo THE TARGETS, the splitter's
# `MselSplitSpec`).
# TOMBSTONE: MOJOLEARN_MSEL_FAST_LC_TEST_REUSE_OFF (decided: winner promoted, A/B round 3) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_MSEL_FAST_LC_TEST_REUSE_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_MSEL_MEMBER_UNITS_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_MSEL_MEMBER_UNITS_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_MSEL_UNITS_SERIAL (retired: redundant) deleted 2026-11-09 by integ-w6 (integ/pre-0867-w3); code recoverable at lane/p3-msel-parallel-and-process-pool@9d7f5a2af9.
# Restore: none (never reached main); the run-time rule native_unit_device_workers
# (bindings/native_unit_threads.mojo) runs GPU units one at a time, which is this
# switch's form on NVIDIA, AMD and Apple; the CPU is never timed.
# TOMBSTONE: MOJOLEARN_MSEL_MEMBER_UNITS_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.

# ---- from bindings/msel_search_door.mojo
# TOMBSTONE: MOJOLEARN_MSEL_MEMBER_UNITS_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    # THE RESIDENT FOLD ROWS (lane mf-search5): where the old units handed a
    # device member DeviceRows (the member's own
    # device, the search's own `device`, no candidate naming a `device`),
    # the search's own resident scope is opened around the member fit, as
# TOMBSTONE: MOJOLEARN_MSEL_MEMBER_UNITS_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
# TOMBSTONE: `_group_sizes` / `_group_index` (permutation_test_score's per-permutation group draw: one door program
# and one int64 row Array per permutation, then a resident gather of y) and `_group_order`'s int64 rows, inverse and
# Python list of group sizes deleted 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at d8227f9461. The
# same draws run on demand in the search RUN (core/msel_search_run.mojo `_target_rows`).
# TOMBSTONE: `_permutation_definition` (permutation_test_score's per-permutation Python list route: y rebuilt by
# `map(getattr(y, "__getitem__"), perm)` / `__setitem__` per permutation and group) deleted 2026-12-04 by lane
# typed-core-L8 wave 4g; code recoverable at 2917af4989. Its y now enters the native route once (`_definition_base`).

# ---- from bindings/native_array_storage_door.mojo
# TOMBSTONE: native_scratch_advise_huge (the madvise(MADV_HUGEPAGE) helper; its two callers were the arms MOJOLEARN_BYTE_LM_FAST_LOGITS_HUGEPAGE, LOSS in A/B round 2, and MOJOLEARN_XPREP_FAST_ARENA_HUGEPAGE, NOISE in A/B round 3) deleted 2026-11-20 by lane/fx-verdicts5; code recoverable at e25e35dab8.
# Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_ARENA_HUGEPAGE.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/native_unit_threads_unpack.mojo
# TOMBSTONE: MOJOLEARN_MSEL_UNITS_GPU_PARALLEL (opt-in arm, crashes on Metal, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 853bb6d0ee.
# Restore: git apply experiments/removed/MOJOLEARN_MSEL_UNITS_GPU_PARALLEL.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/restore-apple-fast-classical: Apple fast is paused, not abandoned (Andrew); opt-in, default off, Apple fast only.

# ---- from bindings/neighbors_ann_native_door.mojo
# TOMBSTONE: ann_candidates_i32 / _ann_item (core/neighbors_ann_impl.mojo, a two-pass serial byte walk, merged into admit_ids) deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch.
# TOMBSTONE: `_ann_entry` (the by-name read of the `x_ann_refine` / `x_ann_knn_graph` exports, its two callers)
# deleted 2026-12-04 by lane typed-core-L8 wave 5; code recoverable at 58cce46b3a. refine and knn_graph call the
# ANN operations table (ANN_OP_REFINE, ANN_OP_KNN_GRAPH).

# ---- from bindings/neighbors_graph_native_door.mojo
# TOMBSTONE: P1_NEIGHBORS_GRAPH_TOCSR (removed: the caller's own tocsr(), SciPy Python code, inside the native graph call) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
        # Restore: experiments/removed/P1_NEIGHBORS_GRAPH_TOCSR.patch.
        # i2 correction: CSC / COO duplicates are summed as `tocsr()` summed
        # them, and BSR / DIA / DOK / LIL (or a CSR / CSC / COO whose stored
        # buffers are not well formed) are converted natively, not refused:
# TOMBSTONE: `_unit_admit` and `_pagerank_fit` (PageRank's own fit) deleted by lane typed-core-L4 wave 5b: PageRank
# is an adapter over the XNEIGHBORS member, kind 11 (bindings/xneighbors_public_door.mojo section
# "PageRank": the same `pagerank_fit_run` request, the reads and refusals in this door's order). Whole-repo rg: no
# other caller. Recoverable at the parent of the commit that removed them.
# TOMBSTONE: `_louvain_fit` (Louvain's own fit) deleted by lane typed-core-L4 wave 5b: Louvain is an adapter over the
# XNEIGHBORS member, kind 12 (bindings/xneighbors_public_door.mojo section "Louvain": the same
# `louvain_fit_run` / `size_relabel_run` requests, the reads and refusals in this door's order). Whole-repo rg: no
# other caller. Recoverable at the parent of the commit that removed it.
# TOMBSTONE: `_leiden_fit` (Leiden's own fit) deleted by lane typed-core-L4 wave 5b: Leiden is an adapter over the
# XNEIGHBORS member, kind 13 (bindings/xneighbors_public_door.mojo section "Leiden": the same `leiden_fit_run`
# / `size_relabel_run` requests, the reads and refusals in this door's order). Whole-repo rg: no other caller.
# Recoverable at the parent of the commit that removed it.
# TOMBSTONE: `_group_csr_matrix` and `_paga_fit` (PAGA's own fit and its PACK copies) deleted by lane typed-core-L4
# wave 5b: PAGA is an adapter over the XNEIGHBORS member, kind 14 (bindings/xneighbors_public_door.mojo section
# "PAGA": the same `paga_run` request, the reads and refusals in this door's order; the CSR records now read views of
# the state's `paga_group_csr` lists instead of copies). Whole-repo rg: no other caller. Recoverable at the parent of
# the commit that removed them.
# TOMBSTONE: `_phenograph_fit` and `_phenograph_public` (PhenoGraph's own fit and its lifecycle) deleted by lane
# typed-core-L4 wave 5b: PhenoGraph is an adapter over the XNEIGHBORS member, kind 15
# (bindings/xneighbors_public_door.mojo section "PhenoGraph": the same `phenograph_run` request, the reads,
# refusals and lifecycle in this door's order; graph_'s arrays are views of the state, no longer copies). Whole-repo
# rg: no other caller. Recoverable at the parent of the commit that removed them.
# TOMBSTONE: `_svgp_fit`, `_svgp_query`, `_svgp_predict`, `_svgp_predict_y`, `_svgp_predict_f`, `_svgp_score`
# (SVGP's own fit and queries) deleted by lane typed-core-L4 wave 5b: SVGP is an adapter over the XNEIGHBORS member,
# kind 10 (bindings/xneighbors_public_door.mojo section "SVGP": the same `svgp_fit_run` / `svgp_query_run`
# requests, the reads and refusals in this door's order). `_svgp_gamma` and `_float_of` stay (the adapter and the
# meta boundary read them). Whole-repo rg: no other caller. Recoverable at the parent of the commit that removed

# ---- from bindings/neighbors_knn_native_door.mojo
# TOMBSTONE: MOJOLEARN_IDN_KNN_I32_LABEL_RANGE_OLD (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.

# ---- from bindings/neighbors_local_native_door.mojo
# TOMBSTONE: NearestCentroid's own door (`_NcFitOperands`, `_nc_fit_unpack`, `_nc_fit`, `_NcQueryOperands`,
# `_nc_query_unpack`, `_nc_predict_values`, `_nc_predict`, `_nc_scored_unpack`, `_nc_decision`,
# `_nc_probabilities`, `_nc_predict_proba`, `_nc_predict_log_proba`, `_nc_score`) deleted by lane typed-core-L4
# wave 5: the class is an adapter over the XNEIGHBORS member, kind 0 (bindings/xneighbors_public_door.mojo
# section "NearestCentroid": the same neighbors/nearest_centroid_run.mojo kernels, same requests). `_class_array`
# TOMBSTONE: `_neighbors_local_operation`, `neighbors_local_operation` (the local family's dispatch) deleted by
# lane typed-core-L4 wave 5: every `family_xn_loc_*` operation (LocalOutlierFactor, KNNImputer, NearestCentroid)
# is routed to bindings/xneighbors_public_door.mojo `xn_local_public_operation` (the same lifecycle).
# Recoverable at d8227f9461.

# ---- from bindings/neighbors_semi_native_door.mojo
# TOMBSTONE: P1_SEMI_SEED_RANDOMSTATE (removed: numpy's global RandomState / caller RandomState .randint drawn through Python) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
    # Restore: experiments/removed/P1_SEMI_SEED_RANDOMSTATE.patch.
# TOMBSTONE: `_achi2_fit` / `_achi2_transform` (the AdditiveChi2Sampler public
# fit, transform and fit_transform) deleted 2026-12-04 by lane typed-core-L4
# (wave 4b): the public methods are an adapter over the XNEIGHBORS member
# (bindings/xneighbors_public_door.mojo; RUN core/xneighbors_member.mojo
# `_ac_fit`, `_ac_transform`: the same requests and kernels). Plain deletion,
# TOMBSTONE: `_schi2_fit` / `_schi2_transform` (the SkewedChi2Sampler public fit,
# transform and fit_transform) deleted 2026-12-04 by lane typed-core-L4 (wave 4b):
# adapters over the XNEIGHBORS member (bindings/xneighbors_public_door.mojo;
# RUN core/xneighbors_member.mojo `_sc_fit`, `_sc_transform`: the same requests and
# kernels). Plain deletion, no define; recoverable at e0300d75fe.
# TOMBSTONE: `_lp_fit`, `_lp_query`, `_lp_proba`, `_lp_predict` (LabelPropagation / LabelSpreading's public fit,
# predict_proba, predict and score) and this door's dispatch `_neighbors_semi_operation_route` /
# `neighbors_semi_operation` deleted by lane typed-core-L4 wave 5: the public methods are adapters over the
# XNEIGHBORS member, kinds 7 / 8 (bindings/xneighbors_public_door.mojo, section "LabelPropagation /
# LabelSpreading"; RUN core/xneighbors_member.mojo `_lp_fit`, `_lp_predict`, `_lp_proba`: the same
# TOMBSTONE: label-propagation compact-graph binding loop (REFACTORED: lp_iterate_knn on every vendor and tier) deleted 2026-11-09 by lane/n4-mds-labelprop-nmf-loops; code recoverable at f59d913b0b.
# Restore: git apply -3 experiments/removed/N4_MDS_LABELPROP_NMF_HOST_LOOPS.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/neural_block_admission_door.mojo
# TOMBSTONE: neural_block_f32, neural_block_f32_owned and neural_block_f32_input (admission helpers, merged into admit_block_f32) deleted 2026-11-08 by lane a4-admit-sequence-tsa-neural; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A4_ADMISSION_HELPERS.patch.
# (BLOCK_READ / BLOCK_OPERATION / BLOCK_RETAINED are defined after the imports.)

# ---- from bindings/neural_block_public_door.mojo
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TRANSFORMER_SESSION_FRESH_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_SESSION_FRESH_OFF.patch; record in docs/TOMBSTONES.md.
# -D MOJOLEARN_MAMBA3_LEGACY_SETUP (was =1) lost A/B ab3 (NVIDIA L40S, wheel
# d652a4b0a1, 2026-11-18, job nvc-ab-20261118T182558Z-cb6e02, digests equal):
# arm/base 1.007 geomean over 5 mamba3/samba cells (0.97-1.07), noise.
# TOMBSTONE: MOJOLEARN_MAMBA3_LEGACY_SETUP (LOSER: Mamba3 per-call setup without prefill sessions, arm/base geomean 1.007 over 5 cells, noise, NV L40S ab3 2026-11-18) deleted 2026-11-18 by lane/fx-verdicts2; code recoverable at 85c36e324f.
# Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_NEURAL_TABLE_ROUTE_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 0ace134aa9.
# Restore: git apply experiments/removed/MOJOLEARN_NEURAL_TABLE_ROUTE_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: the Mamba-2 public-step workspace owner (Mamba2PublicWorkspace, mamba2_workspace_api_v1) (moved onto the block step op, lane x5-mamba-on-executor) deleted 2026-11-09 by 08332f3665; code recoverable at 25e5650c14.
    # Restore: git apply experiments/removed/X5_MAMBA_PER_CALL_BODIES.patch
    # Every Mamba step and forward reaches the cached block program through
    # the one native Mamba descriptor (mamba/native_state_dispatch.mojo).
    # The call is UNPACK / RUN / PACK inside `_causal_layer_run_bound`
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP / MOJOLEARN_TRANSFORMER_SESSION_FRESH (runtime switches, SUPERSEDED by the block session) deleted 2026-11-09 by lane x4-transformer-on-executor; code recoverable at f59d913b0b.
    # Restore: git apply experiments/removed/MOJOLEARN_TRANSFORMER_FRESH_PREFILL.patch
    # restored 2026-11-09 by lane r1-restore-measured-winners (the switches came back with the fresh prefill arm;
    # default unchanged: the block's session).
    # The forward image's table entry (core/neural_entry_table.mojo), resolved
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TRANSFORMER_SESSION_FRESH_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
            # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_SESSION_FRESH_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_MAMBA12_FORWARD_DOOR_OLD (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at f1c5239d24.
                # Restore: git apply experiments/removed/MOJOLEARN_IDN_MAMBA12_FORWARD_DOOR_OLD.expdel2-02-base.patch; record in docs/TOMBSTONES.md.
                # RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_IDN_MAMBA12_FORWARD_DOOR_OLD (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-mamba; code recoverable at 4d76a9e16e.
                # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_MAMBA12_FORWARD_DOOR_OLD.ab-prep.patch; record in docs/TOMBSTONES.md.
                # lane fix-mamba-forward-doors: one direct call with the
                # plan's prepared layer and held Mamba entry
# TOMBSTONE: MOJOLEARN_NN40_OWNED_WEIGHTS (leftover: neural_mamba3_restore, the owned-snapshot reinstall after unpickling, op 15) deleted 2026-11-25 by lane/owned-weights-deletion; code recoverable at 097a876282.
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
            # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
                # Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
                # (the session tape's invalidation before a per-call backward.)
                # Ephemeral backward (op 5): the former transformer_backward entry.
# TOMBSTONE: MOJOLEARN_NN40_OWNED_WEIGHTS (leftover: the owned-snapshot backward, op 9) deleted 2026-11-25 by lane/owned-weights-deletion; code recoverable at 097a876282.
# TOMBSTONE: operation 7 (`neural_block_inference_backward`, the refusal of the removed
        # `*BlockInference` classes' backward) deleted 2026-11-22 by lane neural-consolidate-2;
        # code recoverable at 3b21e609f3.

# ---- from bindings/neural_descriptor_pyapi_door.mojo
# TOMBSTONE: MOJOLEARN_NEURAL_NATIVE_DISPATCH_OFF (removed without measurement: plumbing, rule 2026-11-22; the by-name CPython entry calls ran the same compiled entries with the same words) deleted 2026-11-23 by lane/ab-prep-neural; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NEURAL_NATIVE_DISPATCH_OFF.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/neural_labels_native_pack.mojo
# TOMBSTONE: _numeric's own capture (sequential_input + AdmittedBorrowedBuffer of the materialized array; superseded by
# the one admission, bindings/admitted_input_unpack.mojo admit_view) deleted 2026-11-09 by lane/m1-followups-misc; code
# recoverable at 5b5490960d.
# Restore: git apply experiments/removed/NEURAL_LABELS_OWN_ADMISSION.patch

# ---- from bindings/neural_prefill_native_door.mojo
# TOMBSTONE: MOJOLEARN_TRANSFORMER_LEGACY_SETUP (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TRANSFORMER_SESSION_FRESH_OFF (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_SESSION_FRESH_OFF.patch; record in docs/TOMBSTONES.md.
# -D MOJOLEARN_MAMBA3_LEGACY_SETUP (was =1) lost A/B ab3 (NVIDIA L40S, wheel
# d652a4b0a1, 2026-11-18, job nvc-ab-20261118T182558Z-cb6e02, digests equal):
# arm/base 1.007 geomean over 5 mamba3/samba cells (0.97-1.07), noise.
# TOMBSTONE: MOJOLEARN_MAMBA3_LEGACY_SETUP (LOSER: Mamba3 per-call setup without prefill sessions, arm/base geomean 1.007 over 5 cells, noise, NV L40S ab3 2026-11-18) deleted 2026-11-18 by lane/fx-verdicts2; code recoverable at 85c36e324f.
# Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_LEGACY_SETUP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
    # Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
    # (the transformer forward tape: a TransformerBlock prefill keeps no tape.)
    # The Mamba-3 prefill session answers (session forward present, reports
    # optional) are the training image's capability bits now, one table call
# TOMBSTONE: MOJOLEARN_MAMBA3_FORWARD_ZERO_FILL (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 54f0ca8d71.
# Restore: git apply experiments/removed/MOJOLEARN_MAMBA3_FORWARD_ZERO_FILL.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_MAMBA3_FORWARD_ZERO_FILL (removed without measurement: plumbing, rule 2026-11-22; zero-filled Mamba-3 outputs that every native route overwrites whole) deleted 2026-11-23 by lane/ab-prep-mamba; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_MAMBA3_FORWARD_ZERO_FILL.ab-prep.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_NN40_OWNED_WEIGHTS (leftover: the owned-snapshot restore and owned forward, op 8) deleted 2026-11-25 by lane/owned-weights-deletion; code recoverable at 097a876282.
    # The session image's capability bits (one table call), replacing the
    # former hasattr probes of `mamba3_prefill_session_forward` and the
    # `mamba3_prefill_session_reports_optional` Python entry.
# TOMBSTONE: MOJOLEARN_IDN_MAMBA3_FORWARD_DOOR_OLD (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-mamba; code recoverable at 4d76a9e16e.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_MAMBA3_FORWARD_DOOR_OLD.ab-prep.patch; record in docs/TOMBSTONES.md.
        # lane fix-mamba-forward-doors: the block's open session answers
        # its image's caps (read once when it opened); a table call only
        # before the first session
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
        # Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
        # (`transformer_forward_tape`: a TransformerBlock prefill keeps no
        # tape; its backward is `TransformerBlock.backward` on the step op.)
# TOMBSTONE: bpe_decode, causal_lm_admit, neural_prefill_call, optimizer_finalize exports (dead native entries: no live caller of the export) deleted 2026-10-26 by 5206fc31b; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_tokenizer_host.patch

# ---- from bindings/optimizer_device_native_door.mojo
# TOMBSTONE: `device_publish` (one RUN-allocated handle published under a DeviceHandleLease; lane typed-core-L11
# FW-OPT) replaced 2026-12-05 by `DeviceOutputLeases.publish` (bindings/optimizer_device_array_door.mojo), which
# every RUN-allocating door now uses (lane typed-core-L11 FW-OPT2); code recoverable at f282675a91.

# ---- from bindings/optimizer_public_door.mojo
# TOMBSTONE: MOJOLEARN_OPT_LAZY_MOMENTS_OFF (old path: eager host moments here) deleted 2026-11-24 by lane/ab2-nseq (ab-outcome-2); code recoverable at ba83d4655f.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_OPT_LAZY_MOMENTS_OFF.ab-outcome-2.patch

# ---- from bindings/parallel_causal_native_door.mojo
# TOMBSTONE: operation "make_blocks" (dead code: its one caller, ParallelCausalLM._make_blocks, had no
    # caller) deleted 2026-11-09 by 57b86ba5ac; code recoverable at 57b86ba5ac^.
    # Restore: git apply experiments/removed/dead_code_p5_20261109.patch

# ---- from bindings/parallel_keys_unpack.mojo
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (codes 1..5 and 7: snapshot, validate, from_state, publish, gradient, apply; its two unread keys mlp_slot and
# checked_of left the table at V4, lane p090n-sambafix.)
# TOMBSTONE: SAMBA_PARALLEL_NEURAL_KEYS (the `neural` dispatcher codes PARALLEL_NEURAL_OPN_* and their table ops_neural: unread since ParallelNeuralTrainer left) deleted 2026-12-01 by lane/p090n-sambafix; code recoverable at ff77a6d90c.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA_LEFTOVERS.patch

# ---- from bindings/parallel_mlp_native_door.mojo
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (the SmallMLPTrainer state and gradient operations of the parallel owners: mlp_validate_state,
# mlp_snapshot, mlp_publish, mlp_from_state, mlp_batch, mlp_targets, mlp_gradients_open / _close / _on /
# _from_state / _from_checked, mlp_apply_from_state, the operations snapshot, validate, from_state,

# ---- from bindings/pca_exact_unpack.mojo
# TOMBSTONE: pca_exact_fit, pca_input, pca_keep_fit, pca_prefix, pca_solver_checks and PCADimensions (the pre-owner PCA exact door; zero callers since bindings/pca_fit_native_door.mojo owns fit) deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch.

# ---- from bindings/pca_model_pyapi_pack.mojo
# TOMBSTONE: pca_query_fields (orphan function: no caller; the owners call _pca_query_fields_from) deleted 2026-11-08 by 7b2e1d1d83; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_entries_orphan_functions.patch

# ---- from bindings/pls_boundary_unpack.mojo
# TOMBSTONE: decomp_input_snapshot (providers/python/decomp_input_pyapi.mojo, PLS's own cast-and-scan copy) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
    # Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
# TOMBSTONE: A8C_PLS_PUBLIC_X_HOST_SCAN (removed: superseded by the kit upload's device test) deleted 2026-11-09 by 197546da0d; code recoverable at 197546da0d^.
        # Restore: git apply experiments/removed/A8C_PLS_PUBLIC_X_HOST_SCAN.patch
        # Lane a8c-device-x-linear-prep-rfe: with `defer` (the operation's
        # kit tests its upload, DKit.defers_finite) a borrowed X takes
        # no host pass here; `deferred` tells the caller to add it through

# ---- from bindings/prep_classify_common_door.mojo
# TOMBSTONE: MOJOLEARN_XPREP_BLOCKED (unmeasured run-time arm; the blocked folds are the only route where the image has them) deleted 2026-12-02 by lane/owed-deletions; code recoverable at f40496d988.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XPREP_BLOCKED.patch

# ---- from bindings/prep_classify_native_door.mojo
# TOMBSTONE: the per-class Python `est.fit` loop (QDA/LDA
# covariance_estimator objects) deleted 2026-10-24 by lane
# fix-round2-host-20261024 (no Python in the runtime); code recoverable at
# 809a28acb. Restore: none; no compiled covariance-estimator API exists.
# (Its refusal guard `_estimator_covs` went with the door's discriminant fits, below: the refusal is

# ---- from bindings/prep_classify_prog_door.mojo
# TOMBSTONE: MOJOLEARN_XPREP_FAST_DIRECT_OFF (B arm loses: host-arena staging of large inputs; A/B abn9 NVIDIA L40S, 48 cells 0.96-17.38 arm/base, median 1.75, 34 slower) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
        # Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_DIRECT_OFF.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/prep_encode_native_door.mojo
# TOMBSTONE: MOJOLEARN_XPREP_FAST_OUT_OFF (NOISE: B kept large outputs as host words on a binding with an output region; A/B abn9 NVIDIA L40S, 48 cells 0.91-1.13 arm/base, median 1.00) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
        # Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_OUT_OFF.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/prep_encoder_public_door.mojo
# TOMBSTONE: P1_ONEHOT_WARN_IN_NATIVE (removed: warnings.warn through Python inside the native transform; filters and any showwarning hook ran in the operation) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
            # Restore: experiments/removed/P1_ONEHOT_WARN_IN_NATIVE.patch.
            # Delivered by the native warning path (bindings/classical_warnings
            # .mojo: the filters read natively, only the standard display
            # hooks admitted, a custom showwarning refused), attributed to the

# ---- from bindings/prep_iterimp_native_door.mojo
# TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
# TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.

# ---- from bindings/prep_labels_native_door.mojo
# TOMBSTONE: MOJOLEARN_PREP_FAST_TAKE_VIEW_ALL (NOISE: views from 16384 words, 12 cells median 1.00, 0.92..1.04; A/B nvc-ab-20261124T095727Z-92fd9f NVIDIA L40S) deleted 2026-11-24 by lane/ab-outcome-2; code recoverable at ba83d4655f.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_PREP_FAST_TAKE_VIEW_ALL.ab-outcome-2.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_XPREP_R3_OFF=view (label owner door; LOSER: the copy 1.24-1.67x slower on 6 of 8 binarizer cells, NV L40S 2026-11-18) deleted 2026-11-18 by lane/fx-verdicts; code recoverable at 0c65d61fed.
    # Restore: git apply experiments/removed/MOJOLEARN_XPREP_R3_OFF-view-labels.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: prep_labels _multilabel_buffer py_call into the base binding's transpose_f32 (the F-order y arm) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.

# ---- from bindings/prep_metadata_pyapi_unpack.mojo
# TOMBSTONE: prep_check_info, prep_scalar_dtype (orphan functions: no caller) deleted 2026-11-08 by 7b2e1d1d83; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_entries_orphan_functions.patch

# ---- from bindings/prep_select_native_door.mojo
# TOMBSTONE: _gather_cls (one gather program per round plus one for the final fit, each putting X) deleted
# 2026-11-09 by d6f2d5ed09 (lane w1-readmission-rfe); code recoverable at d6f2d5ed09^.
# Restore: git apply experiments/removed/W1_RFE_GATHER_PROGRAM_PER_ROUND.patch
# REMOVED (lane mf-rfe7, 2026-11-23): `_fit_clone` (RFE's `_clone(estimator).fit(x, y)` through the plan's
# compiled fit door), the door half of `_rfe_rounds` (one ClsProg program per elimination round over the

# ---- from bindings/py2mojo_cluster_est_pack.mojo
# TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_estimators.patch

# ---- from bindings/py2mojo_cluster_est_unpack.mojo
# TOMBSTONE: estimators_py2mojo_cluster, pca_rank_finish, pca_fast_pool_on (dead native entries: constant probes nothing reads; pca_rank_finish runs inside the PCA owners) deleted 2026-10-26 by 65f812332; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_estimators.patch

# ---- from bindings/py_cpython_table.mojo
# TOMBSTONE: PyObject_CallOneArg (its only table user, the ManifoldDevice
# release, deleted 2026-11-12 by lane entangled-mkit; code recoverable at e561a66d6b).
# PyObject *PyNumber_Long(PyObject *o)  (new)

# ---- from bindings/qn_boundary_unpack.mojo
# TOMBSTONE: `_qn_key` (the per-call entry selection: the mode String with its strip and lower, the
# `qn_bindings` read by a new str, the `native_key` tuple reads, the vendor String and its compares, and
# RUN's table slot read by that key at every fit and predict) deleted 2026-11-20 by lane dw-classical;
# the estimator's route owner holds the resolved entry (`qn_route`). Code recoverable at 08d3e8ce3b.

# ---- from bindings/resample_rows_pyapi_door.mojo
# TOMBSTONE: P1_RESAMPLE_OBJECT_GETITEM (removed: one ndarray __getitem__/__setitem__ per row x element for object and structured arrays) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
            # Restore: experiments/removed/P1_RESAMPLE_OBJECT_GETITEM.patch.
            # Object, structured-object and StringDType rows (lane
            # i3-move-data-loops, 2026-11-09): one exact C ndarray.take over a
            # native index array copies every row, NumPy's own C transfer

# ---- from bindings/robust_native_pack.mojo
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.

# ---- from bindings/robust_native_unpack.mojo
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.

# ---- from bindings/samba_inference_native_door.mojo
# TOMBSTONE: MOJOLEARN_NN40_OWNED_WEIGHTS (leftover: the owned carried-state call, op 16 on the block's session) deleted 2026-11-25 by lane/owned-weights-deletion; code recoverable at 097a876282.

# ---- from bindings/scaler_door_unpack.mojo
# TOMBSTONE: MOJOLEARN_SCALER_DIRECT (unmeasured run-time arm; the direct route is the only route) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 3599ba38a4.
            # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SCALER_DIRECT.patch

# ---- from bindings/scaler_lifecycle_native_door.mojo
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.
# TOMBSTONE: MOJOLEARN_SCALER_DIRECT (unmeasured run-time arm; the direct route is the only route) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 3599ba38a4.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SCALER_DIRECT.patch
# TOMBSTONE: `_nan_fill` moved to core/scaler_core.mojo `scaler_nan_fill` (lane scaler-typed-core,
# 2026-11-12); one copy for both scalers and the shard worker.

# ---- from bindings/sequence_device_native_pack.mojo
# TOMBSTONE: MOJOLEARN_SEQ_DEVICE_IO_OFF (env; removed: plumbing, the same kernels on host arrays vs resident tensors, rule 2026-11-22) deleted 2026-11-23 by lane/ab-owners; code recoverable at d125cb97c7.
            # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SEQ_DEVICE_IO_OFF.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/sequence_layers_native_door.mojo
# TOMBSTONE: MOJOLEARN_LN_CLASS_DEVICE_IO_OFF (env; removed: decided A/B, post-merge 2026-10-10 NV 0.96 / AMD 1.03, noise = loser) deleted 2026-11-23 by lane/ab-prep-neural; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_LN_CLASS_DEVICE_IO_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_SEQ_DEVICE_IO_OFF (env; removed: plumbing, the same kernels on host arrays vs resident tensors, rule 2026-11-22) deleted 2026-11-23 by lane/ab-owners; code recoverable at d125cb97c7.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SEQ_DEVICE_IO_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_LN_KEEP_STATS_OFF (env; removed: decided A/B, post-merge 2026-10-10 NV 0.95 / AMD 1.07, neutral = loser) deleted 2026-11-23 by lane/ab-prep-neural; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_LN_KEEP_STATS_OFF.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/sequence_moe_native_door.mojo
# TOMBSTONE: MOJOLEARN_SEQ_DEVICE_IO_OFF (env; removed: plumbing, the same kernels on host arrays vs resident tensors, rule 2026-11-22) deleted 2026-11-23 by lane/ab-owners; code recoverable at d125cb97c7.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_SEQ_DEVICE_IO_OFF.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/sequence_optimizer_native_door.mojo
# TOMBSTONE: MOJOLEARN_OPTIMIZER_RESIDENT_OFF (LOSER: per-call optimizer step, arm/base geomean 1.129 over 5 cells, samba-train-step 1.97, NV L40S ab3 2026-11-18) deleted 2026-11-18 by lane/fx-verdicts2; code recoverable at 85c36e324f.
# Restore: git apply experiments/removed/MOJOLEARN_OPTIMIZER_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/sequence_pyapi_door.mojo
# TOMBSTONE: the ops_* per-op session doors and lamb_step_py (dead native entries: reached only through their deleted exports) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_sequence.patch

# ---- from bindings/spectral_native_boundary_unpack.mojo
# TOMBSTONE: `SpectralPredictionPins`, `SpectralStatePins`, `spectral_fit_run`, `spectral_query_run` deleted by lane
# typed-core-L4 wave 5: their one caller, SpectralClustering's old fit / predict door, is an adapter over the
# Spectral member now (bindings/member_spectral_boundary_door.mojo). Recoverable at d8227f9461.

# ---- from bindings/svc_common_unpack.mojo
# TOMBSTONE: `svc_binding` (`_backend.binding(name, mode)` called from the door: a Python call that selected the
# PROCESS set; no caller was left) deleted 2026-11-21 by lane dw-classical. Bindings come from the estimator's
# binding route (bindings/estimator_binding_pyapi_door.mojo). Code recoverable at ea4e2e9a45.
# TOMBSTONE: svc_f32, svc_snapshot (the SVM family's copy of the family admission) deleted 2026-11-08 by lane a2-admit-family; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A2_FAMILY_ADMISSION_HELPERS.patch. Doors call
# admit_family / admit_family_meta (bindings/admitted_family.mojo); the
# `input_copied_` flag is admit_family_copied.
# TOMBSTONE: svc_encode_1d (the SVM's second label encoder) deleted 2026-11-08 by lane a2-admit-family; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A2_FAMILY_ADMISSION_HELPERS.patch. Its callers
# test the 1-D shape (svc_shape_of) and call classical_encode_labels, which
# now carries the no-label-helpers branch it had.

# ---- from bindings/svc_kernel_native_door.mojo
# TOMBSTONE: MOJOLEARN_CLASSICAL_NATIVE_DISPATCH (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
# TOMBSTONE: MOJOLEARN_CLASSICAL_NATIVE_DISPATCH (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    # predict has one result for every caller (Andrew, 2026-11-22, lane
    # predict-dtype): the kernel's float32 regression values (or the decoded
    # labels) as a NumPy view, with no caller test and no float64 widening
    # pass into a second buffer. The other public results keep the caller test.

# ---- from bindings/svc_kernel_provider_unpack.mojo
# TOMBSTONE: MOJOLEARN_CLASSICAL_NATIVE_DISPATCH (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CLASSICAL_NATIVE_DISPATCH.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/svc_ocsvm_boundary_pack.mojo
# TOMBSTONE: `OcFitOutputs`, `oc_fit_outputs`, `oc_fit_pack` (the deleted door's fit PACK, last caller
# bindings/svc_ocsvm_native_door.mojo, deleted by 4c7a07f5dd) deleted by lane typed-core-L4 wave 5: the fit
# publishes views of the member state (`_oc_pack_views`, same fields, same order). Recoverable at d8227f9461.

# ---- from bindings/svc_ocsvm_boundary_unpack.mojo
# TOMBSTONE: MOJOLEARN_XN_OLD_ITEMS (unmeasured old-path arm; the tiled / resident / fused forms are the only forms) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 3758b6481a.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XN_OLD_ITEMS.patch

# ---- from bindings/svc_score_boundary_door.mojo
# TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch

# ---- from bindings/svm_host_svc_proba_pyapi_door.mojo
# TOMBSTONE: svc_portable_math (dead native entry: only the one-off py-consolidation check tools/py_consolidated/svc_equal.py called it) deleted 2026-10-26 by f6700e77c; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_svm.patch

# ---- from bindings/svm_impl_svc_epilogue_pyapi_door.mojo
# TOMBSTONE: svc_portable_math (dead native entry: only the one-off py-consolidation check tools/py_consolidated/svc_equal.py called it) deleted 2026-10-26 by f6700e77c; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_svm.patch

# ---- from bindings/svm_mixture_native_door.mojo
# TOMBSTONE: `_gmm_sample` (GaussianMixture.sample's own door: the fitted fields read by address into the
# binding's Python `gmm_sample` entry) and its `family_svm_gmm_sample` operation deleted by lane typed-core-L4
# wave 5b: the public `family_mix_gmm_public_sample` (bindings/mixture_public_native_pack.mojo, its one caller)
# runs the adapter over the default fit's held mixture member state
# (bindings/member_xcluster_public_door.mojo `gmm_default_public_sample`: the same reads and refusals in

# ---- from bindings/tokenizer_public_native_door.mojo
# TOMBSTONE: tokenizer_vocab_pretokenize (orphan wrapper of the deleted vocab_pretokenize_public) deleted 2026-11-08 by 00a4418230; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_entries_tokenizer_vocab_public.patch

# ---- from bindings/training_buffer_pyapi_door.mojo
# TOMBSTONE: training_f32_cast_owned (admission helper, merged into the one path) deleted 2026-11-08 by lane a4-admit-sequence-tsa-neural; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A4_ADMISSION_HELPERS.patch. It is
# `admit_nd_owned_f32` (bindings/admitted_sequence.mojo): the same cast and
# refusal, the finite test riding in the parallel cast.

# ---- from bindings/training_extra_native_door.mojo
# TOMBSTONE: MOJOLEARN_MLP_SESSIONS_PACKED (opt-in arm, RUN OWED, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 1c0608ab17.
        # Restore: git apply experiments/removed/MOJOLEARN_MLP_SESSIONS_PACKED.patch; record in docs/TOMBSTONES.md.
        # DEFAULT (restored 2026-11-09 by integration lane i2-integrate-seven
        # from 0ce88411d3): one native call into the training binding's
        # `mlp_sessions`, one forward per session (training/neural_session_mlp

# ---- from bindings/training_layers_device_unpack.mojo
# TOMBSTONE: `_dev_entry` (the by-name `*_dev` layer entry read, its compiled-type check; made unnecessary: the doors
# call OPT_NATIVE_*_DEV of the optimizer table, training/optimizer_native_extra_gpu.mojo) deleted 2026-12-04 by lane
# typed-core-L8 wave 4g; code recoverable at 3dba47ffce.

# ---- from bindings/transformer_decode_pyapi_door.mojo
# TOMBSTONE: MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR.ab-prep.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_ADMISSION (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_ADMISSION.ab-prep.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR.ab-prep.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: TransformerDecodeHandle.native_handle (the public decode session's descriptor-provider arm under MOJOLEARN_NEURAL_NATIVE_DISPATCH, SUPERSEDED by the step-op session) deleted 2026-11-09 by lane x4-transformer-on-executor; code recoverable at f59d913b0b.
        # Restore: git apply experiments/removed/TRANSFORMER_DECODE_PROVIDER_ARM.patch
        # One device open: a float32 session runs on the attention step op
        # (`_session_open_run`); fixed15_v1 keeps its planes (`_session_open_run_int15`).
# TOMBSTONE: MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR.ab-prep.patch; record in docs/TOMBSTONES.md.
        # A registry decode session of this binding's image (the CausalLM
        # layer sessions' registry), the same two opens. A failed open
        # closes the handle when `handle` is destroyed (its __deinit__).
# TOMBSTONE: MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_ADMISSION and MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_ADMISSION.ab-prep.patch (and the _DOOR one); record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR.ab-prep.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: _transformer_decode_host_tokens (the door's per-token loop of host step calls, SUPERSEDED by transformer_decode_steps) deleted 2026-11-09 by lane x4-transformer-on-executor; code recoverable at f59d913b0b.
            # Restore: git apply experiments/removed/TRANSFORMER_DECODE_HOST_TOKEN_LOOP.patch
# TOMBSTONE: MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR.ab-prep.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-transformer; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TRANSFORMER_DECODE_PER_TOKEN_DOOR.ab-prep.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/transformer_public_native_door.mojo
# TOMBSTONE: MOJOLEARN_LLAMA_FAST_KV_STRIDE_CAP (NOISE, A/B round 1 NVIDIA L40S, job nvc-ab-20261119T125554Z-6f7afc: causal-lm-generate 0.90 from one pair with 3-8 percent drift, causal-lm-generate-smollm2 1.00, transformer-decode 0.98, samba-decode 1.02) _KV_STRIDE_CAP (keys() / values() copying each stride-max_tokens row's used slots) deleted 2026-11-19 by lane/fx-arm-cleanup; code recoverable at a7c89e7558.
# Restore: git apply experiments/removed/MOJOLEARN_LLAMA_FAST_KV_STRIDE_CAP.patch
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
# Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
# (`TransformerPublicTapeOwner`, the public `TransformerForwardTape` ticket owner.)
# TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
# Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
# (`forward_with_tape`, `backward_from_tape` and the ticket's init/close: their
# entry-record admission, compiled-mode cache, provider, handle and publish helpers.)

# ---- from bindings/trees_agnostic_native_door.mojo
# TOMBSTONE: trees_view / trees_vector uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
# TOMBSTONE: MOJOLEARN_KSHAP_FAST_DEVICE_MODEL (never measured, deleted) deleted 2026-11-09 by e2adeea367; code
# recoverable at f59d913b0b. Same commit: its twin MOJOLEARN_PSHAP_FAST_DEVICE_MODEL (bits 1024 / 2048).
# Restore: git apply experiments/removed/MOJOLEARN_KSHAP_FAST_DEVICE_MODEL.patch
# TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
# TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.

# ---- from bindings/trees_explainer_native_door.mojo
# TOMBSTONE: trees_view / trees_check_rank / trees_empty / trees_vector uses (the trees admission aliases; the serial strided element copy of _snapshot) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.

# ---- from bindings/trees_gbdt_adapter_lifecycle_door.mojo
# TOMBSTONE: trees_view / trees_check_rank / trees_f32_view uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.

# ---- from bindings/trees_meta_validate_unpack.mojo
# TOMBSTONE: _refuse_jobs (n_jobs refused: "the members / columns / classes fit one after another") deleted
    # 2026-11-21 by lane ma-callers round 2: published members fit in parallel, so n_jobs is the worker bound.
    # Restore: git revert of that commit (no experiment define; a refusal, not an arm).

# ---- from bindings/trees_public_auxiliary_door.mojo
# TOMBSTONE: trees_f32 / trees_view / trees_empty uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.

# ---- from bindings/trees_public_boost_door.mojo
# TOMBSTONE: TreesView / _view_of_array / trees_f32 / trees_all_finite / trees_check_sample_weight / trees_vector / trees_empty uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
# TOMBSTONE: _indices (one member's draw through the x_trees glue, serial in the admission loop) deleted 2026-11-24
# by lane/w3f3-h: a wave's draws run on the host cores (core/bag_draws.mojo `bag_draw_units`, the same
# `sample_indices` law); code recoverable at a5b8bf2008.
# TOMBSTONE: _gather_view / _gather_codes_view / _gather_vec_view (TreesView forms of the gathers) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
# TOMBSTONE: MOJOLEARN_TE_ADA_SESSION_OFF / MOJOLEARN_IDN_ADA_SESSION_OFF and the MOJOLEARN_FOREST_SESSION run-time
# choice (escapes from the AdaBoost data session: off sent a GPU tree member back to the per-round host path) deleted
# 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ADA_SESSION_OFF.patch
# TOMBSTONE: A8C_BOOST_HOST_FINITE_SCAN (removed: superseded by the session open's device test) deleted 2026-11-09 by aef0ae764d; code recoverable at aef0ae764d^.
    # Restore: git apply experiments/removed/A8C_BOOST_HOST_FINITE_SCAN.patch
    # (the host scan of X before the open, an O(n d) pass the session's own
    # device scan repeats; `x_finite` went with it. A binary without a
    # session entry leaves each member fit to test X, its forest door.)
# TOMBSTONE: MOJOLEARN_TREES_FAST_HR2_BAGGING_MEMBERS (B arm loses: the per-member fit loop for a bag the forest fit admits; A/B abn9 NVIDIA L40S, 8 cells 3.84-13.71 arm/base, 0 faster) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_TREES_FAST_HR2_BAGGING_MEMBERS.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: _ada_door_rounds (the per-round member fit doors, Python Array
# steps and door predicts of the oob_score=True RandomForest base) and the
# helpers only it used (_w32, _f64_word, _scale; trees_stage_rounds in
# bindings/trees_staged_input_door.mojo) deleted 2026-11-23 by lane
# mf-oob3. Not an experiment arm: git revert of that commit restores them.
# TOMBSTONE: _ada_open / _ada_member_round / _ada_member_round_r2 / _member_fit_weighted /
# _member_fit_session_rows (the per-round Python requests, Python Array stores and member-door predicts of the
# DecisionTree* rounds) deleted 2026-11-23 by lane mf-ada: `ada_fit_run` runs those rounds on typed values. Not an
# experiment arm: git revert of that commit restores them.
# TOMBSTONE: MOJOLEARN_TREES_FAST_ADABOOST_REENCODE (NOISE: B re-encoded the labels per member; A/B abn9 NVIDIA L40S, 4 cells 0.98-1.04 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
            # Restore: git apply experiments/removed/MOJOLEARN_TREES_FAST_ADABOOST_REENCODE.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/trees_public_forest_door.mojo
# TOMBSTONE: trees_f32 / trees_forest_layout / trees_all_finite / trees_check_sample_weight / trees_view / trees_vector / trees_empty uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
# TOMBSTONE: forest_check_fit_device (Extra Trees' fit-time `device must be
# 'gpu'` test) deleted 2026-11-20 by lane dw-trees: the estimator's device is
# admitted where it is given: the constructor and `set_params`
# (bindings/trees_route_boundary_door.mojo `trees_device_admit`).
# TOMBSTONE: forest_fit_request / _launch (the typed request built from a member's Python fields per fit, and
# the launch through a binding object, for the boost door's AdaBoost member rounds, their last callers) deleted
# 2026-11-23 by lane mf-ada: xtrees/trees_ada_fit_run.mojo builds every round's request from the ForestConfig
# the door reads once per fit. Not an experiment arm: git revert of that commit restores them.
# TOMBSTONE: forest_export (the export of a fit a Python entry returned as a descriptor) / _rf_params / _max_features_fraction (the 16-slot Python list of an RF fit and its fraction read; the boost door's session and AdaBoost member fits were their last callers and now build the typed request, `forest_fit_request`, and call XF_FIT_SESSION / XF_FIT_ADA_ROUND) deleted 2026-11-21 by lane dw-trees-boost; code recoverable at cc2c81eb61.
# Restore: git apply experiments/removed/dead_entries_rf_session_ada_calls.patch
# TOMBSTONE: _et_params (the 22-slot Python list of an Extra Trees fit, built
# and read back per fit) deleted 2026-11-21 by lane dw-trees. (`_rf_params`
# followed it the same day, lane dw-trees-boost: tombstone above `_dt_tier_bins`.)
# TOMBSTONE: _rf_slots / _et_slots / _et_bootstrap_rows / _check_regression_target /
# _device_scan (the per-fit reads of the `_cfg` dictionary, each scalar boxed
# as a Python object, and the Python comparisons of the target check) deleted
# 2026-11-21 by lane dw-trees: `forest_config` reads the configuration once
# into `ForestConfig` and core/forest_config_run.mojo builds the request
# TOMBSTONE: `_state`, `_snapshot`, `_resident`, `forest_handle_done` (the explainers' kept resident snapshot in
# the tree resident table, a second upload beside the member's predict snapshot) deleted 2026-12-04 by wave 5 audit
# A3b; the explainers' gate asks the member (bindings/member_tree_boundary_door.mojo `tree_public_snapshot`);
# code recoverable at 7a10351b2d.

# ---- from bindings/trees_public_gbdt_door.mojo
# TOMBSTONE: trees_f32 / trees_forest_layout / trees_all_finite / TreesMatrix / trees_view / trees_check_rank / trees_vector / trees_empty uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.

# ---- from bindings/trees_public_gbdt_fit_door.mojo
# TOMBSTONE: TreesView / trees_view / trees_check_rank / trees_f32 / trees_f32_view / trees_forest_layout / trees_all_finite / trees_check_sample_weight / trees_vector uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.

# ---- from bindings/trees_public_iforest_door.mojo
# TOMBSTONE: trees_f32 / trees_all_finite / TreesMatrix / trees_vector / trees_empty uses and _copied (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
# TOMBSTONE: MOJOLEARN_IDN_IF_FIT_OWN_X (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 0a98ac1ae9.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_IF_FIT_OWN_X.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_IDN_IF_FIT_OWN_X (LOSER: the fit owning a parallel copy of a borrowed float32 X, fit istella 197 -> 267 ms (1.36), taxi 149 -> 171 (1.15), infer 1.00-1.02; NV L40S ab4 2026-11-18, job nvc-ab-20261118T201200Z-d21ba0) deleted 2026-11-19 by lane/fx-old-arms-triage; code recoverable at a7c89e7558.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_IF_FIT_OWN_X.fx-old-arms-triage.patch; record in docs/TOMBSTONES.md.
# Lane forests-regression (2026-11-14): `fit` is ONE `iforest_run` (the
# 0.8.55 and ba08dac006 structure: a fresh forest scored on one row, kept
# resident under its token), and `save()` / pickle read the forest out when
# TOMBSTONE: MOJOLEARN_IDN_IF_FIT_EXPORT (opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at cfce0d30ce.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_IF_FIT_EXPORT.patch; record in docs/TOMBSTONES.md.
# Lane restore-iforest-kde (history audit row 4): `want` + 3 asks a binary
# whose typed entry caps (if_entry_caps) carry the float64-scores bit
# (bindings/_mojolearn_iforest.mojo `_IF_WIDE_ROUTE`; the svm binding's until lane binding-split-1).
# TOMBSTONE: _params (the sixteen Python-list slots of the Python binding `iforest_forest_export`; the export now takes the typed request, IF_OP_EXPORT of core/iforest_entry.mojo) deleted 2026-11-21 by lane/ma-pub-trees round 4; code recoverable at 0b76d181f1.

# ---- from bindings/trees_public_inputs_door.mojo
# TOMBSTONE: trees_public_inputs array helpers copy (duplicate of classical_labels) deleted 2026-11-08 by lane consol-a0-admission; code recoverable at ef4bce3a7e.
# Restore: experiments/removed/A0_ADMISSION_HELPERS.patch.
# TOMBSTONE: trees_empty / trees_vector / TreesView / trees_view / trees_check_rank / trees_shape_repr / TreesMatrix / trees_f32 / trees_f32_view / trees_forest_layout / trees_all_finite / trees_check_sample_weight / trees_prepare_weights aliases, and the trees label encoder copy (_native_labels, _label_list, _flatten_labels, _flatten_into, _label_kind, _sorted_classes, _numeric_label_view, _list_labels) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
# Re-exported: bindings/trees_public_boost_common_door.mojo imports `trees_itemsize` from this module (`trees_block_copy`).

# ---- from bindings/trees_public_meta_door.mojo
# TOMBSTONE: TreesView / _view_of_array / trees_view / trees_check_rank / trees_f32 / trees_check_sample_weight / trees_all_finite / trees_vector / trees_empty uses and _place_view (the trees admission aliases; internal Arrays are read as themselves) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
# TOMBSTONE: MOJOLEARN_CALIB_FAST_HOST_FOLDS (NOISE: NV L40S 4 cells, median 1.00, 0.97..1.04) deleted 2026-11-24 by lane/ab-outcome-3 (o3-trees); code recoverable at c23cb55fda.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CALIB_FAST_HOST_FOLDS.ab-outcome-3.patch
# TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
# TOMBSTONE: MOJOLEARN_MEMBER_SET_OFF (plumbing) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.

# ---- from bindings/trees_public_mixin_score_pack.mojo
# TOMBSTONE: trees_f32 / trees_all_finite / trees_vector uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.

# ---- from bindings/trees_public_mixin_score_unpack.mojo
# TOMBSTONE: trees_f32 / trees_all_finite / trees_vector uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.

# ---- from bindings/trees_public_score_door.mojo
# TOMBSTONE: trees_f32 / trees_all_finite / TreesView / TreesMatrix / trees_vector / _view_of_array / _view_of_buffer uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.

# ---- from bindings/trees_staged_input_door.mojo
# TOMBSTONE: trees_stage_rounds (the door rounds' staging after their first member's fit) deleted 2026-11-23 by
# lane mf-oob3: its one caller, the AdaBoost door rounds `_ada_door_rounds`, is gone (every tree base fits through
# the member rounds, which stage with `trees_stage_native`). Not an experiment arm: git revert restores it.

# ---- from bindings/tsa_admission_door.mojo
# TOMBSTONE: tsa_buffer (the TSA owners' own admission: classical_view, a by-hand repack of ctypes-backed Arrays,
# arena _prepare, a second pinned view; superseded by bindings/admitted_input_unpack.mojo admit_view, the one admission)
# deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/TSA_BUFFER_ADMISSION.patch

# ---- from bindings/tsa_arima_route_unpack.mojo
# TOMBSTONE: `arima_resident_new` (the `tsa_arima_resident_v1` record's lifetime owner) deleted by lane typed-core-L7
# wave 5 with bindings/tsa_arima_resident_pack.mojo and _unpack.mojo: ARIMA's and AutoARIMA's predicts hold the
# ARIMA member state (bindings/tsa_arima_held_door.mojo), whose FREE releases the resident copy. Recoverable at
# bc608bea74.

# ---- from bindings/tsvd_native_door.mojo
# TOMBSTONE: _tsvd_scan (the parallel host scan of a deferred X before the TSQR and randomized drivers) deleted 2026-11-09 by lane a8d-device-x-decomp-manifold; code recoverable at 0ce88411d3.
# Both drivers now return X's finite status word over their own upload
# (x_decomp/tsvd_owner.mojo `finite_word`), as the Gram entries do.

# ---- from bindings/x_decomp_api_pyapi_pack.mojo
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: MOJOLEARN_QR_FAST_DEV (DROPPED-slower) deleted 2026-10-09 on lane/owed-deletions-D1; code
# recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_QR_FAST_DEV.patch.
# TOMBSTONE: MOJOLEARN_SVD_FAST_CHOLQR (DROPPED-slower) deleted 2026-10-09 on lane/owed-deletions-D1; code
# recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_SVD_FAST_CHOLQR.patch.

# ---- from bindings/x_decomp_resident_pyapi_pack.mojo
# TOMBSTONE: dev_upload_finite_py (named entry x_decomp_dev_upload_finite, lane a8c-device-x-linear-prep-rfe@2141a3451b)
# folded 2026-11-09 at integration (integ/pre-0867-w5) into the kernel-call op XD_DEV_UPLOAD_FINITE (lane a8d), the
# same body (x_decomp/resident.mojo dev_upload_finite_run); it never reached main, so no patch: recoverable at
# lane/a8c-device-x-linear-prep-rfe@2141a3451b.
# TOMBSTONE: MOJOLEARN_MCD_ORDERED_COV (its door dev_mcd_cov_py) deleted 2026-11-08 by 65b756872d; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/MOJOLEARN_MCD_ORDERED_COV.patch
# TOMBSTONE: the dead x_decomp exports (registrations only where the body stays live in the decomp owners; see docs/TOMBSTONES.md) deleted 2026-10-26 by 25b5daca2; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_decomp.patch
# TOMBSTONE: MOJOLEARN_MCD_ORDERED_COV (its test seam door mcd_cov_probe_py) deleted 2026-11-08 by 65b756872d; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/MOJOLEARN_MCD_ORDERED_COV.patch

# ---- from bindings/x_decomp_s_linalg_fast_pyapi_pack.mojo
# TOMBSTONE: MOJOLEARN_RSVD_FAST_DEVSCAN (its door dev_upload_scan_py, x_decomp_dev_upload_scan) deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch.
# Restored 2026-11-09 by lane r1-restore-measured-winners as behaviour, not as this entry: the define is back and its
# device test runs inside randomized_svd's one call through resident.mojo dev_upload_finite_run (the one upload-finite body).

# ---- from bindings/x_decomp_w4_fast_pyapi.mojo
# TOMBSTONE: MOJOLEARN_RSVD_FAST_DIRECT_IN / MOJOLEARN_IDN_RSVD_DIRECT_IN (their flag door w4_flags_py, x_decomp_w4_flags) deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch.
# TOMBSTONE: MOJOLEARN_LLE_FAST_DEV_LU (its door dev_lu_aux_py) deleted 2026-11-08 by ed9ba6e7a1; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/MOJOLEARN_LLE_FAST_DEV_LU.patch

# ---- from bindings/x_linear_sgd_unpack.mojo
# TOMBSTONE: MOJOLEARN_SGD_BATCH_SUM (env override, the B arm of MOJOLEARN_SGD_AUTO_STEPS_256_OFF, whose old path was
    # deleted 2026-11-15 by lane/expdel2-21-linear) deleted 2026-11-18 by lane/fx-env-dead; code recoverable at 0c65d61fed.
    # Restore: git apply experiments/removed/MOJOLEARN_SGD_BATCH_SUM.patch

# ---- from bindings/x_neighbors_descriptor_pyapi_door.mojo
# TOMBSTONE: MOJOLEARN_CLASSICAL_NATIVE_DISPATCH (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CLASSICAL_NATIVE_DISPATCH.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/x_neighbors_dev_pyapi_door.mojo
# TOMBSTONE: x_neighbors_lp_fast_resident (dead export: always 1, the resident kNN-graph loop is the only path) deleted 2026-11-09 by lane/n3b-sgd-on-program-fit; code recoverable at 5b5490960d.
# Restore: git apply -3 experiments/removed/N3B_SGD_HOST_EPOCH_LOOPS.patch

# ---- from bindings/x_neighbors_host_pyapi_door.mojo
# TOMBSTONE: x_neighbors_lp_fast_resident (dead export: always 1, the resident kNN-graph loop is the only path) deleted 2026-11-09 by lane/n3b-sgd-on-program-fit; code recoverable at 5b5490960d.
# Restore: git apply -3 experiments/removed/N3B_SGD_HOST_EPOCH_LOOPS.patch

# ---- from bindings/x_prep_native_owner_door.mojo
# TOMBSTONE: the x_metrics Python-entry arms of `_store_put`/`_store_free` (unreachable; lane
# pyout-metrics-cnn) deleted 2026-11-11; code recoverable at 6f82d0255d.
# TOMBSTONE: MOJOLEARN_XPREP_FAST_ARENA_HUGEPAGE (NOISE, A/B round 3 NVIDIA L40S, wheel 28a780604c, job 2 of the round (ab3b), one run per arm, digests equal: 20 cells 0.952-1.092, geomean 1.012; normalizer istella fit 1.091, infer 1.092) deleted 2026-11-20 by lane/fx-verdicts5; code recoverable at e25e35dab8.
# Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_ARENA_HUGEPAGE.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
# TOMBSTONE: MOJOLEARN_ARENA_RANGES (unmeasured run-time arm; the ranges runner is the only route where the image has it) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 91975fa5b4.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARENA_RANGES.patch
# TOMBSTONE: MOJOLEARN_XPREP_FAST_DIRECT_OFF (B arm loses: host-arena staging of large inputs; A/B abn9 NVIDIA L40S, 48 cells 0.96-17.38 arm/base, median 1.75, 34 slower) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
    # Restore: git apply experiments/removed/MOJOLEARN_XPREP_FAST_DIRECT_OFF.patch; record in docs/TOMBSTONES.md.

# ---- from bindings/xcnn_graph_native_door.mojo
# TOMBSTONE: the hand chain of GCNConv's resident backward (x_cnn_gemm_m bias, x_cnn_spmm_m, x_cnn_gemm_m dW, x_cnn_gemm_m dX:
# four entry crossings, removed: superseded by the tape) deleted 2026-11-09 by lane/x9-moe-gcn-rules; code recoverable at origin/integ/pre-0867-w2 f59d913b0b.
# Restore: git apply experiments/removed/XCNN_GRAPH_HAND_BACKWARD.patch
# TOMBSTONE: the host-form hand chain of GCNConv's backward (x_cnn_gemm bias, x_cnn_spmm transposed, x_cnn_gemm dW,
# x_cnn_gemm dX: four entry crossings, removed: superseded by the tape) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/XCNN_GRAPH_HOST_HAND_BACKWARD.patch
# TOMBSTONE: the hand chain of SAGEConv's resident backward (x_cnn_graph_op_m normalisation, x_cnn_linear_backward_m,
# x_cnn_spmm_m mean scale, x_cnn_spmm_m / x_cnn_graph_op_m aggregate, x_cnn_gemm_m x2 + x_cnn_map2_m root, x_cnn_res_download:
# up to nine entry crossings, removed: superseded by the tape) deleted 2026-11-09 by lane/x9-moe-gcn-rules; code recoverable at origin/integ/pre-0867-w2 f59d913b0b.
# Restore: git apply experiments/removed/XCNN_GRAPH_HAND_BACKWARD.patch
# TOMBSTONE: the host-form hand chain of SAGEConv's backward (x_cnn_graph_op normalisation, x_cnn_linear_backward,
# x_cnn_spmm mean scale, x_cnn_spmm / x_cnn_graph_op aggregate, the projection's x_cnn_relu_backward +
# x_cnn_linear_backward, x_cnn_gemm x2 + x_cnn_add root: up to ten entry crossings, removed: superseded by the tape)
# deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/XCNN_GRAPH_HOST_HAND_BACKWARD.patch

# ---- from bindings/xcnn_native_pack.mojo
# TOMBSTONE: MOJOLEARN_XCNN_FAST_TYPED_DOOR (NOISE, A/B round 1 NVIDIA L40S, wheel 0c68d6cd27, job nvc-ab-20261119T125554Z-6f7afc, one run per arm, digests equal on 12 cells, 0.92-1.08, ten cells within 1 %) deleted 2026-11-19 by lane/fx-verdicts3; code recoverable at f96f23b7fb.
# Restore: git apply experiments/removed/MOJOLEARN_XCNN_FAST_TYPED_DOOR.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_XCNN_FAST_TYPED_DOOR (NOISE) typed-table answer ahead of the door deleted 2026-11-19 by lane/fx-verdicts3; code recoverable at f96f23b7fb.
        # Restore: git apply experiments/removed/MOJOLEARN_XCNN_FAST_TYPED_DOOR.patch

# ---- from bindings/xneighbors_public_door.mojo
# TOMBSTONE: `_ACHI2_HOLD_MARKER` (the local one view word, 1) deleted by lane typed-core-L4 wave 5: the
# AdditiveChi2Sampler hold is the shared no-array form (`member_held_scalars*`, the same word
# MEMBER_HELD_NO_ARRAY = 1, so a record kept before reads the same). Recoverable at d8227f9461.

# ---- from bindings/xseq_native_common_door.mojo
# TOMBSTONE: `xseq_key` and `xseq_mode` (the forecaster doors' per-call glue selection: the mode word
# built and answered, the `xseq_native_keys` read by that word, two Int conversions and the sequence
# table's slot read and admission, at every forecaster fit and forecast; and the mode word re-resolved
# for each stored-forecast key) deleted 2026-11-21 by lane dw-neural-b; the estimator's route owner
# holds the glue entry and the stored-forecast word (`xseq_route`: `route.glue`, `route.word`). Code
# TOMBSTONE: `xseq_entries` and `xseq_output_provider` (the per-call entry selection of the recurrent
# and MLP doors: the mode word built and compared, the `xseq_bindings` read by that word, the key tuple
# read and converted, at every fit, predict and score, and the default-mode read of each output helper)
# deleted 2026-11-21 by lane dw-neural-b; the estimator's route owner holds the resolved entries
# (`xseq_route`). Code recoverable at 5d94a5ad5d.
# TOMBSTONE: xseq_f32 (admission helper, merged into the one path) deleted 2026-11-08 by lane a4-admit-sequence-tsa-neural; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A4_ADMISSION_HELPERS.patch. It is
# `admit_nd_f32` (bindings/admitted_sequence.mojo): the same borrow rule and
# cast bits, one parallel cast into uninitialised storage.

# ---- from bindings/xseq_score_native_door.mojo
# TOMBSTONE: the per-score metrics image selection of `_metrics_key` (the mode read, its strip and
# lower, the two mode answers, the `xseq_metrics` read by that word) deleted 2026-11-21 by lane
# dw-neural-b; the estimator's route holds the metrics record of its device (`xseq_route`). Code
# recoverable at 5d94a5ad5d.

# ---- from bindings/xtrees_api_pyapi_door.mojo
# TOMBSTONE: MOJOLEARN_TREES_T44_METADATA_CACHE (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at adde5aacdd.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_T44_METADATA_CACHE.expdel2-08-base.patch; record in docs/TOMBSTONES.md.
# The arm's remaining stubs (`_TREE_SHAP_CACHE = False`, `x_trees_tree_shap_cache_enabled`, the always-refusing
# `tree_shap_cache_create_args` and the host binding's `x_trees_tree_shap_cache_create`) deleted by wave 6 lane L3e
# with TreeExplainer's by-name reads (their only reader); recoverable at this commit's parent.
# TOMBSTONE: `apply_binding` (the export `x_trees_apply`, an unpack into xtrees/glue_runs.mojo::apply_run) deleted
# 2026-12-05 by lane SCR (wave 6): its last by-name caller, RandomTreesEmbedding.apply
# (bindings/trees_public_auxiliary_door.mojo `embedding_apply`), calls XT_APPLY of the glue table (the same run).
# Code recoverable at 9462c53a3a.
# TOMBSTONE: x_trees_gradients and x_trees_leaf_newton (uncalled bindings: no Python, native-table or test
# caller) deleted 2026-11-23 by lane/verify-gaps with their only bodies (xtrees/ops.mojo gradients and
# leaf_newton, xtrees/ops_device_boost.mojo gradients_device); code recoverable at aecad68fb8.
# TOMBSTONE: MOJOLEARN_IDN_TREE_SHAPE_NATIVE_OFF (unmeasured old path: the Python tree walk) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at 3f0e029eb4.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_TREE_SHAPE_NATIVE_OFF.patch; record in docs/TOMBSTONES.md.
# `tree_shape_binding` (`x_trees_tree_shape`, the by-name export DecisionTree's get_depth / get_n_leaves called)
# deleted by wave 6 lane L3e: the walk (xtrees/ops.mojo `tree_shape`) runs in the forest member's
# FM_QUERY_TREE_SHAPE (core/forest_member_run.mojo); recoverable at this commit's parent.
# TOMBSTONE: MOJOLEARN_TE_NATIVE_SPLITS_OFF (old path of the FAST Apple default, EXP:124 KEPT ed49f2b11; promoted on Apple M3 only, FAST is Apple only so no NVIDIA/AMD A/B is owed) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at 6037d8cab6.
# Restore: git apply experiments/removed/MOJOLEARN_TE_NATIVE_SPLITS_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_TE_ADA_SESSION_OFF (escape from the AdaBoost data session) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ADA_SESSION_OFF.patch
# TOMBSTONE: MOJOLEARN_TE_ADA_SESSION_SHARE_OFF (old path of the FAST Apple default, EXP:123 KEPT ed49f2b11; promoted on Apple M3 only, FAST is Apple only so no NVIDIA/AMD A/B is owed) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at 1eebdbdc8f.
# Restore: git apply experiments/removed/MOJOLEARN_TE_ADA_SESSION_SHARE_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ADA_SESSION_OFF (`_XT_IDN_ADA_SESSION`, bit 128: the IDENTICAL escape from the AdaBoost data
# session; the session moved no bit) deleted 2026-11-09 by lane/m1-followups-misc; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ADA_SESSION_OFF.patch
# TOMBSTONE: MOJOLEARN_KSHAP_FAST_DEVICE_MODEL (never measured, deleted) deleted 2026-11-09 by e2adeea367; code
# recoverable at f59d913b0b. Same commit: its twin MOJOLEARN_PSHAP_FAST_DEVICE_MODEL (bits 1024 / 2048, always 0 now); the
# model-route exports below compile under bit 64 alone.
# Restore: git apply experiments/removed/MOJOLEARN_KSHAP_FAST_DEVICE_MODEL.patch
# TOMBSTONE: MOJOLEARN_KSHAP_FAST_OVERLAP (DROPPED-noise: kernel-shap istella neutral, verdicts batch 6) deleted 2026-10-09
# on lane/owed-deletions-D1 (next chunk's synthetic rows + download overlapped with the model); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_KSHAP_FAST_OVERLAP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_PSHAP_FAST_OVERLAP (DROPPED-slower: permutation-shap taxi +26.6%, verdicts batch 6) deleted 2026-10-09
# on lane/owed-deletions-D1 (next chunk's delta rows + download overlapped with the model); code recoverable at b639a2bd2.
# Restore: git apply experiments/removed/MOJOLEARN_PSHAP_FAST_OVERLAP.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, umbrella) deleted 2026-11-15 by lane/expdel2-37-series; this read folded by lane/expdel2-sweep.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-sweep.patch; record in docs/TOMBSTONES.md.
