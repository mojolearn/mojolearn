# experiments/tombstones/deleted_files_markers.py -- NEVER RUN: comments only.
# Inline tombstone markers that lived in files DELETED WHOLE (outside bindings/, whose markers are in
# experiments/tombstones/bindings_markers.py) and that no file of the tree kept word for word. Inline tombstones are a
# permanent record (AGENTS.md "Deleting an experiment"), so every such marker block (the TOMBSTONE line and the comment
# lines continuing it, as tools/tests/test_tombstones_preserved.py reads them) is kept here verbatim, under the path it
# lived in and the commit that deleted the file; the file is recoverable at that commit's parent
# (git show <commit>^:<path>). Collected by lane leftovers-tools (2026-12-09) from every whole-file deletion since
# 2026-11-20; indexed in docs/TOMBSTONES.md ("INLINE MARKERS OF FILES DELETED WHOLE").

# ---- from tools/identical_wave_eigh_block_refusal.mojo (deleted whole by 187ffa0f77; recoverable at 187ffa0f77^)
    # TOMBSTONE: MOJOLEARN_IDN_EIGH_BLOCK_ON (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 2d8c673dc0.
    # TOMBSTONE: MOJOLEARN_IDN_EIGH_BLOCK_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at d5f1bc4291.

# ---- from tools/identical_wave_eigh_centered_pivot.mojo (deleted whole by 187ffa0f77; recoverable at 187ffa0f77^)
    # TOMBSTONE: MOJOLEARN_IDN_EIGH_BLOCK_ON (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at 2d8c673dc0.
    # TOMBSTONE: MOJOLEARN_IDN_EIGH_BLOCK_OFF (unmeasured old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-16-decomposition; code recoverable at d5f1bc4291.

# ---- from tools/identical_wave_quality.py (deleted whole by 187ffa0f77; recoverable at 187ffa0f77^)
# TOMBSTONE: the cnn_controls gate (x_cnn_epoch_rows permutation and x_cnn_adam_hyper_d
# against a float64 NumPy reference) deleted 2026-11-09 by lane/x8b-cnn-resident-predict: both
# entries went with the CNNClassifier hand epoch (lane/x8-cnn-on-executor; the classifier's order
# is Program.fit's OP_MLP_PERM, its Adam the session optimizer's OP_OPT); code recoverable at

# ---- from tools/test_release_arm_reuse.py (deleted whole by 592e95d9bb; recoverable at 592e95d9bb^)
    # TOMBSTONE: MOJOLEARN_DBSCAN_FAST_BRUTE_EDGE_FREE_OFF (decided) deleted 2026-11-23 by lane/ab-prep-classical; the
    # test that its owed arm resolves went with it (code recoverable at 4d76a9e16e).

# ---- from training/samba_afn.mojo (deleted whole by 61d3b37e88; recoverable at 61d3b37e88^)
# TOMBSTONE: MOJOLEARN_AFN_SAMBA_FUSE (record read: EXP:2363 DELETED, superseded), MOJOLEARN_AFN_SAMBA_ARENA, MOJOLEARN_AFN_SAMBA_DEVICE_ADMIT, MOJOLEARN_AFN_SAMBA_EMB_ATOMIC, MOJOLEARN_AFN_SAMBA_HEAD_GEMM (MERGED-UNMEASURED opt-in arms, EXP:653-657) deleted 2026-11-15 by lane/expdel2-32-neural; code recoverable at f6652fc1ac.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_SAMBA_FUSE.patch (one patch: the arms, the arena, the device admission, the atomic embedding scatter, the head GEMMs and the standalone op bodies).
# RESTORED 2026-11-15 (lane/restore-apple-fast-neural): opt-in arm back, default off, Apple fast only (Andrew: a paused programme's arms are kept).
# TOMBSTONE: MOJOLEARN_AFN_SAMBA_ALL and MOJOLEARN_AFN_EPI_ALL (umbrella reads, owner another lane) deleted here 2026-11-15 by lane/expdel2-32-neural; code recoverable at f6652fc1ac.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_SAMBA_ALL.expdel2-32-neural.patch
# RESTORED 2026-11-15 (lane/restore-apple-fast-neural): opt-in arm back, default off, Apple fast only (Andrew: a paused programme's arms are kept).
# TOMBSTONE: SAMBA_THREE_TIER_FORWARD afn_norm_head_forward_host (the AFN_SAMBA_FUSE fused forward tail; SambaStack.forward runs SambaStackProgram on every device build) deleted 2026-11-09 by lane/x6-samba-on-executor; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/SAMBA_THREE_TIER_FORWARD.patch

# ---- from transformer/experiments/norm_fixed_lanes.mojo (deleted whole by 6f893e5318; recoverable at 6f893e5318^)
# TOMBSTONE: MOJOLEARN_IDN_NORM_FIXED_LANES (opt-in fixed 32-lane norm fold, EXP:2246 pending, never measured; the one-thread row chain stays) deleted 2026-11-15 by lane/expdel2-32-neural; code recoverable at c48e5cad76.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_NORM_FIXED_LANES.patch
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old-path umbrella term; owner another lane) deleted 2026-11-15 by lane/expdel2-32-neural; code recoverable at c48e5cad76.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-32-neural.patch
# (Sweep 2026-11-15: IDN_NORM_FIXED_LANES = False and the cell helpers nfl_cell, nfl_cell_total, nfl_cell_dot removed with
# every reader's dead arm in transformer/impl/llama/modeling_llama.mojo and autograd/kernels/transformer.mojo.)
# RESTORED 2026-11-15 by lane/restore-run-arms-neural: RUN #6 of plan DELETED_ARMS_WORTH_RUNNING_2026-11-15 (git history)

# ---- from transformer/impl/llama/afn_apple_fast.mojo (deleted whole by 7380e038f4; recoverable at 7380e038f4^)
# TOMBSTONE: MOJOLEARN_AFN_ATTN_ALL, MOJOLEARN_AFN_ATTN_NORM_SG, MOJOLEARN_AFN_ATTN_ROPE_CACHE, MOJOLEARN_AFN_ATTN_GQA_TILE, MOJOLEARN_AFN_ATTN_FLASH, MOJOLEARN_AFN_ATTN_FUSE_PRE, MOJOLEARN_AFN_ATTN_FUSE_MLP (DELETE-ARM: neural MERGED-UNMEASURED opt-in, never measured; FLASH/GQA_TILE M3 component B/A mixed/regressing, kept OFF) deleted 2026-11-15 by lane/expdel2-33-neural; code recoverable at c3d1c7865f.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_ATTN_ALL.patch (one patch per define, same code)
# RESTORED 2026-11-15 (lane/restore-apple-fast-neural): opt-in arm back, default off, Apple fast only (Andrew: a paused programme's arms are kept).
# TOMBSTONE: MOJOLEARN_AFN_ATTN_AUDIT, MOJOLEARN_AFN_FLASH_HD_GENERIC_OFF, MOJOLEARN_AFN26_ATTN_NORM_TPB128, MOJOLEARN_AFN26_ATTN_NORM_TPB512, MOJOLEARN_AFN26_ATTN_FLASH_BK16, MOJOLEARN_AFN26_ATTN_FLASH_TQ16, MOJOLEARN_AFN26_ATTN_PROJ_KB16, MOJOLEARN_AFN26_ATTN_PROJ_BM32 (DELETE-ARM / DELETE-OLD-PATH: no A/B recorded) deleted 2026-11-15 by lane/expdel2-33-neural; code recoverable at c3d1c7865f.
# Restore: git apply experiments/removed/<DEFINE>.patch
# RESTORED 2026-11-15 (lane/restore-apple-fast-neural): opt-in arm back, default off, Apple fast only (Andrew: a paused programme's arms are kept).

# ---- from x_cnn/afn_direct.mojo (deleted whole by 7380e038f4; recoverable at 7380e038f4^)
# TOMBSTONE: MOJOLEARN_AFN_CNN_DIRECT (DELETE-ARM: neural MERGED-UNMEASURED opt-in, never measured) deleted 2026-11-15 by lane/expdel2-33-neural; code recoverable at c3d1c7865f.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_CNN_DIRECT.patch
# RESTORED 2026-11-15 (lane/restore-apple-fast-neural): opt-in arm back, default off, Apple fast only (Andrew: a paused programme's arms are kept).
# TOMBSTONE: MOJOLEARN_AFN26_CNN_ROWS32, MOJOLEARN_AFN26_CNN_CHANNELS16, MOJOLEARN_AFN26_CNN_K16, MOJOLEARN_AFN26_CNN_COLS_ONCE (DELETE-ARM: no A/B recorded) deleted 2026-11-15 by lane/expdel2-33-neural with the tiled kernel; code recoverable at c3d1c7865f.
# Restore: git apply experiments/removed/MOJOLEARN_AFN26_CNN_ROWS32.patch (one patch per define, same code)
# RESTORED 2026-11-15 (lane/restore-apple-fast-neural): opt-in arm back, default off, Apple fast only (Andrew: a paused programme's arms are kept).
# E01: not tested in this campaign; existing implicit-convolution A/B arm.

# ---- from x_neighbors/gen.py (deleted whole by 78448484d4; recoverable at 78448484d4^)
    # TOMBSTONE: the per-cell `ls_laplacian` op and `ls_laplacian_item` (degrees refolded per cell; no product
    # caller: LabelSpreading runs col_degree + ls_laplacian_deg) deleted 2026-12-02 by lane/dead-ops; recoverable at 784e476c5c.
    # TOMBSTONE: the dense pagerank_step and cc_step ops (check-only: graph_check was their one caller; the
    # product runs graph_par.pr_step_csr and iter_device/iter_host.op_cc_iterate, which the check now holds)
    # deleted 2026-11-23 by lane/verify-gaps; recoverable at aecad68fb8.

# ---- from experiments/performance_ideas/I22/time.mojo (deleted whole by 7aa3c526ef; recoverable at 7aa3c526ef^)
            # TOMBSTONE: MOJOLEARN_IDN_TSQR_REUSE (component screening win only, never a full-operation A/B) deleted 2026-11-15 by lane/expdel2-07-base; code recoverable at c336036020.
            # Restore: git apply experiments/removed/MOJOLEARN_IDN_TSQR_REUSE.patch

# ---- from tools/py_consolidated/job.sh (deleted whole by 92469c48be; recoverable at 92469c48be^)
  # TOMBSTONE: tools/py_misc/cnn_epoch.py (the hand CNN epoch's before/after arms) deleted 2026-11-09 by lane/x8-cnn-on-executor; recoverable at f59d913b0b.

# ---- from transformer/impl/llama/attn_fold_v2.mojo (deleted whole by beeccb3919; recoverable at beeccb3919^)
# TOMBSTONE: MOJOLEARN_IDN_ATTN_FOLD_V2 (DELETE-ARM: no A/B recorded for the opt-in arm) deleted 2026-11-15 by lane/expdel2-33-neural; code recoverable at c3d1c7865f.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ATTN_FOLD_V2.patch
# RESTORED 2026-11-15 by lane/restore-run-arms-neural: RUN #3 of plan DELETED_ARMS_WORTH_RUNNING_2026-11-15 (git history)
# (transformer-forward, lm-forward, lm-train-step; NVIDIA L40S A/B owed). Restored from the reverse of the deletion
# commits b76ae8bbc3, a5a10b1930 and the sweep a803ea45ba, not from the patch (the patch also carries the Apple FAST

# ---- from gemm/int_slices.mojo (deleted whole by dfd3619c83; recoverable at dfd3619c83^)
# TOMBSTONE: MOJOLEARN_IDN_GEMM_INT_SLICES (research profile fp32.v2-int dispatch hook; EXP:2263 pending, never measured) deleted 2026-11-15 by lane/expdel2-25-neural; code recoverable at 41a649b03c.

# ---- from checks/native_tests/registry.mojo (deleted whole by e8b64832c7; recoverable at e8b64832c7^)
# TOMBSTONE: MOJOLEARN_DECOMP_FAST_MATRIX_UNITS, MOJOLEARN_NEIGHBORS_FAST_MATRIX_UNITS (NOISE, A/B abf2) deleted 2026-11-20 by
# lane/fx-verdicts6 with their check family_matrix_units; code recoverable at 06d1e8ff34.
# Restore: git apply experiments/removed/MOJOLEARN_DECOMP_FAST_MATRIX_UNITS.patch (the check is in that patch)

# ---- from packaging/adapters/build.sh (deleted whole by e8df44d213; recoverable at e8df44d213^)
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1: the C++20
# compile of the Torch registration (mojolearn_torch.so) against the fetched, pinned Torch wheel (fetch_torch.py;
# 6.2 GB on the hip leg) went with it; code recoverable at 1c4c1c3b4b.

# ---- from python/mojolearn/adapters/_shipped.py (deleted whole by e8df44d213; recoverable at e8df44d213^)
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1; the "torch" role
# (mojolearn_torch.so) and series() went with it; code recoverable at 1c4c1c3b4b.

# ---- from mamba/impl/modules/afn_proj_gemm.mojo (deleted whole by fd53a5c0be; recoverable at fd53a5c0be^)
# TOMBSTONE: MOJOLEARN_AFN_EPI_ALL (neural MERGED-UNMEASURED FAST+Apple opt-in arm: the w2-epi bundle) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 1d8bc94f90.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_EPI_ALL.patch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA_PROJ_EPILOGUE (neural MERGED-UNMEASURED FAST+Apple opt-in arm: Mamba-1/2/3 in_proj/out_proj on the FAST matrix-unit gemm with the residual folded in) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at f98dbab5bb.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA_PROJ_EPILOGUE.patch
# RESTORED 2026-11-15 (lane/restore-apple-fast-neural): opt-in arm back, default off, Apple fast only (Andrew: a paused programme's arms are kept).
# TOMBSTONE: MOJOLEARN_AFN_MAMBA_PROJ_SPLITK (neural MERGED-UNMEASURED FAST+Apple opt-in arm: the out_proj split-k policy) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 590e7e3230.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA_PROJ_SPLITK.patch
# RESTORED 2026-11-15 (lane/restore-apple-fast-neural): opt-in arm back, default off, Apple fast only (Andrew: a paused programme's arms are kept).

# ---- from autograd/rules_samba.mojo (deleted whole by ff77a6d90c; recoverable at ff77a6d90c^)
# TOMBSTONE: MOJOLEARN_AUTOGRAD_SAMBA_OFF (DELETED: the tape is the only Samba train-step backward) deleted 2026-10-19 by 70ce81192; code recoverable at 70ce81192^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_SAMBA_OFF.patch
# (the AUTOGRAD_SAMBA switch; MOJOLEARN_AUTOGRAD_SAMBA and MOJOLEARN_AUTOGRAD_SAMBA_OFF are refused in core/six_lane_experiment_guards.mojo)

# ---- from providers/python/samba_execution_pyapi_door.mojo (deleted whole by ff77a6d90c; recoverable at ff77a6d90c^)
                    # TOMBSTONE: MOJOLEARN_NN40_OWNED_WEIGHTS (leftover: the owned-snapshot ops 8/9/15/16 of a Samba Mamba-3 layer) deleted 2026-11-25 by lane/owned-weights-deletion; code recoverable at 097a876282.
    # TOMBSTONE: SAMBA_THREE_TIER_FORWARD AdmittedSambaExecution.forward (the provider forward; SambaStack.forward runs SambaStackProgram) deleted 2026-11-09 by lane/x6-samba-on-executor; code recoverable at 5b5490960d.
    # Restore: git apply experiments/removed/SAMBA_THREE_TIER_FORWARD.patch
# TOMBSTONE: SAMBA_THREE_TIER_FORWARD samba_provider_forward (the provider tier of samba_forward) deleted 2026-11-09 by lane/x6-samba-on-executor; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/SAMBA_THREE_TIER_FORWARD.patch

# ---- from providers/python/samba_resident_pyapi_door.mojo (deleted whole by ff77a6d90c; recoverable at ff77a6d90c^)
# TOMBSTONE: SAMBA_THREE_TIER_FORWARD samba_resident_native_forward (descriptor op 16 forward) deleted 2026-11-09 by lane/x6-samba-on-executor; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/SAMBA_THREE_TIER_FORWARD.patch
# RESTORED 2026-11-13 (lane restore-samba-resident-forward) from
# `git show 5b5490960d:providers/python/samba_resident_pyapi.mojo`, on today's
# session owner (op 12, adopted as a descriptor resource; the address read

# ---- from providers/python/training_samba_afn_pyapi_unpack.mojo (deleted whole by ff77a6d90c; recoverable at ff77a6d90c^)
# TOMBSTONE: SAMBA_THREE_TIER_FORWARD samba_afn_norm_head_forward_binding deleted 2026-11-09 by lane/x6-samba-on-executor; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/SAMBA_THREE_TIER_FORWARD.patch

# ---- from training/native_samba_execution.mojo (deleted whole by ff77a6d90c; recoverable at ff77a6d90c^)
        # TOMBSTONE: MOJOLEARN_NN40_OWNED_WEIGHTS (leftover: the owned-snapshot install before a layer's first forward, and the owned backward) deleted 2026-11-25 by lane/owned-weights-deletion; code recoverable at 097a876282.
    # TOMBSTONE: SAMBA_THREE_TIER_FORWARD NativeSambaModel.forward (the provider forward) deleted 2026-11-09 by lane/x6-samba-on-executor; code recoverable at 5b5490960d.
    # Restore: git apply experiments/removed/SAMBA_THREE_TIER_FORWARD.patch

# ---- from training/samba_resident.mojo (deleted whole by ff77a6d90c; recoverable at ff77a6d90c^)
# TOMBSTONE: MOJOLEARN_SAMBA_FAST_STEP_SCRATCH_HELD (SAMBA_STEP_SCRATCH_HELD: the resident session held one backward arena and one forward-state arena per Mamba-3 layer; NOISE, A/B round 2 NVIDIA L40S, wheel 0c68d6cd27, job
# nvc-ab-20261119T154232Z-0642a5, base and arm in one job, digests and quality equal: samba-train-step 48.73 -> 48.57
# ms, 1.00; lm-train-step 1.00; samba-forward 1.02; driver steps 41.60 -> 42.69, 56.33 -> 56.24, 22.38 -> 20.96)
# deleted 2026-11-19 by lane/fx-verdicts4; code recoverable at 8f3f639b13. This file's text is the pre-arm text again.
    # TOMBSTONE: MOJOLEARN_NN58_ACCUMULATE_STATUS (opt-in tree status kernel, no A/B recorded) deleted 2026-11-15 by lane/expdel2-32-neural; code recoverable at e4e5ad1f37.
    # Restore: git apply experiments/removed/MOJOLEARN_NN58_ACCUMULATE_STATUS.patch
# TOMBSTONE: MOJOLEARN_AUTOGRAD_SAMBA_OFF (DELETED: the tape is the only Samba train-step backward) deleted 2026-10-19 by 70ce81192; code recoverable at 70ce81192^.
# Restore: git apply experiments/removed/MOJOLEARN_AUTOGRAD_SAMBA_OFF.patch
# (_backward_blocks: the hand walk's per-block VJP loop and its 9 + 1 copies per block; the tape's
# Mamba-3 stage and transformer rules launch the same block backwards, autograd/rules_samba.mojo.)
# TOMBSTONE: SAMBA_THREE_TIER_FORWARD samba_resident_forward (the resident stateless forward; SambaStack.forward runs SambaStackProgram, training/samba_program.mojo) deleted 2026-11-09 by lane/x6-samba-on-executor; code recoverable at 5b5490960d.
# Restore: git apply experiments/removed/SAMBA_THREE_TIER_FORWARD.patch
# RESTORED 2026-11-13 (lane restore-samba-resident-forward) from
# `git show 5b5490960d:training/samba_resident.mojo`, body unchanged: lane x6
# deleted it on reasoning, never A/B'd (AGENTS.md "A measured winner is never

# ---- from tools/test_native_metadata_snapshot.py (deleted whole by agent task w220 on lane/w220-python-delete; recoverable at e92db45fb2)
# TOMBSTONE: test_admission_reads_shape_and_strides_once (classical_labels _view_of_array / _view_of_buffer) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear: the helpers are gone (bindings/admitted_input_unpack.mojo admit_c_view reads the exporter's view once).

# ---- the operation name table of the old Python doors (src/core/native_operation_codes.mojo, its names
# (src/core/operation_names_*.mojo), src/core/classical_door_routes.mojo and src/cluster/cluster_door_run.mojo): deleted
# whole by lane w1087 on 2026-12-28, imported by nothing since the doors' tree went; recoverable at 8bb515eafe

# ---- from src/core/native_operation_codes.mojo
# TOMBSTONE: FR_PRE_ESTIMATORS (1: the per-call `estimator_arguments(model, "_mojolearn_estimators", ...)` step of
# every `family_svc_linear_*` / `family_svm_linear_*` call, a binding-route read and a new args tuple per call)
# deleted 2026-11-21 by lane ma-pub-linear: LinearSVC / LinearSVR hold their driver on their device route
# (bindings/linear_svc_boundary_unpack.mojo `linear_svc_route`). Word 1 stays unused.

#                 the archive readers `host_archive_*`). TOMBSTONE (lane untangle-loads-2, 2026-12-02): the glue
#                 family "host" (OP_DOOR_TREES and OP_DOOR_COMPOSITION) is retired: the host saved-model block left the
#                 tree door for the composition door, so its set was "composition"'s, and the tree door it added put
#                 `_mojolearn_runtime_trees_host` into the host model of every family. The tree twins (`host_tree_*`,
#                 bindings/mojolearn/_forest_host.py) connect "trees" themselves. Code recoverable at 55f7b25ed1.

# ---- from src/core/operation_names_svm.mojo
# TOMBSTONE: `family_svm_gmm_sample` (code 2) deleted by lane typed-core-L4 wave 5b: its one caller, the public
# `family_mix_gmm_public_sample`, runs the mixture member adapter directly (bindings/svm_mixture_native_door.mojo
# tombstone). Code 2 stays unused. Recoverable at the parent of the commit that removed it.

# ---- from src/cluster/cluster_door_run.mojo
# TOMBSTONE: XC_RES_PREDICT / XC_RES_SCORE / XC_RES_TRANSFORM (here), cluster_query_kind, cluster_query_request and
# cluster_resident_bytes (the `_CentersMixin` door's query kind, request and resident-table size) deleted by lane
# typed-core-L4 wave 4f: the x_cluster member builds VariantsQueryRequest itself and keeps its resident centers per
# state (x_cluster/resident.mojo keeps its own XC_RES_*); recoverable at its parent commit.

# TOMBSTONE: cluster_bisect_request (the BisectingKMeans door's tree-descent request) deleted by lane typed-core-L4
# wave 4e: the x_cluster member builds BisectPredictRequest itself; recoverable at its parent commit.

# ---- from tools/identical_wave_cnn_sgd_compare.py (deleted whole by agent task w220 on lane/w220-python-delete; recoverable at e92db45fb2)
    # TOMBSTONE: the cnn-primitives suite deleted 2026-11-09 by lane/x8b-cnn-resident-predict (its entries went
    # with the CNNClassifier hand epoch); code recoverable at 7c9d9d5575.
