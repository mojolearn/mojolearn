# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""lane/apple-fast-sym-feat (2026-10-03): the A/B switches of the symmetric
feature set outside histograms and leaf estimation (quantization, index
build, predict). Every switch but `GBDT_QUANT_DEVICE` is compiled
ONLY under `GLOBAL_NUMERIC_MODE == NUMERIC_FAST and has_apple_gpu_accelerator()`
and is OFF by default; `GBDT_QUANT_DEVICE` is the DEFAULT on every GPU image
(promoted on the L40S A/B; `-D MOJOLEARN_GBDT_QUANT_DEVICE_OFF` keeps the
staged path; its note below). One module so `train.mojo`, `gls_borders_device.mojo`,
`doc_parallel_boosting.mojo` and `resident_model.mojo`
read the same flags without importing each other. Every other switch here is
deleted (2026-11-15; the Apple fast prerequisites again 2026-12-03, lane purge-trees)."""
from std.sys.compile import is_defined
# TOMBSTONE: MOJOLEARN_SYM_FEAT_ALL (NEUTRAL: rab4-symfeat istella -1.3%, taxi -0.1%) deleted 2026-11-15 by
# lane/expdel-05-trees; code recoverable at 54b6a264fc.
# Restore: git apply experiments/removed/MOJOLEARN_SYM_FEAT_ALL.patch

#: `-D MOJOLEARN_GBDT_INDEX_PACK_DEVICE`: the compressed index is written by
#: ONE `pack_cindex_words_kernel` launch over every float feature (grid: row
#: blocks x index words, the word's borders staged in threadgroup memory,
#: the word assembled in a register and stored once) instead of one
#: `binarize_float_feature_kernel` launch per feature. Needs the float
#: columns resident on the device, so it implies `GBDT_QUANT_DEVICE`.
#: recovery 2026-10-04 (lane/apple-fast-rec-sym): source
#: lane/apple-fast-sym-feat@bca0e3a48; never built (compile owed at the
#: source), never timed. Fixed: the pack kernel compares by `exact_f32_gt`,
#: as main's binarize kernel (subnormal borders on Metal).
# TOMBSTONE: MOJOLEARN_GBDT_INDEX_PACK_DEVICE (DELETE-EXPERIMENT, EXP:170 NEUTRAL; prerequisite of a never-run Apple FAST card, rule g) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at b763f5cf63.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_INDEX_PACK_DEVICE.patch; record in docs/TOMBSTONES.md.
#: `-D MOJOLEARN_GBDT_QUANT_DEVICE`: the float columns go host to device
#: ONCE, into one resident column-major matrix, before the border build;
#: `device_float_borders` reads its chunks from it instead of uploading the
#: columns itself, and `_build_cindex_from_columns` binarizes from it with
#: one border-slab upload instead of a pinned memcpy, two uploads and a
#: ring drain per feature. A row-major caller (`gbdt_fit_rowmajor`, the
#: C-order array `GradientBoosting.fit` would otherwise transpose on the
#: host) uploads its rows as handed over and the matrix is transposed on the
#: device (`transpose_rows_to_columns_kernel`). Same border kernels, same
#: binarize arithmetic, same words.
#: recovery 2026-10-04 (lane/apple-fast-rec-sym): source
#: lane/apple-fast-sym-feat@bca0e3a48; never built (compile owed at the
#: source), never timed. Fixed: the pack kernel compares by `exact_f32_gt`
#: (as INDEX_PACK_DEVICE).
# TOMBSTONE: MOJOLEARN_GBDT_QUANT_DEVICE (DELETE-EXPERIMENT, EXP:1303 NEUTRAL; prerequisite of a never-run Apple FAST card, rule g) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 408e1ba726.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_QUANT_DEVICE.patch; record in docs/TOMBSTONES.md.
# OPT-IN AGAIN 2026-11-24 (lane w3-integrate-9, AGENTS.md "A measured winner is
# never deleted on reasoning": a default changes only on an A/B). Lane
# vdf-scope-trees4 had promoted the device quantizer to the default on every
# GPU image with no timing (EXP:1303 was NEUTRAL on Apple fast only). The
# default is back to round 7's: off on every image, the staged per-chunk path.
# `-D MOJOLEARN_GBDT_QUANT_DEVICE` opts in on any GPU image (no longer Apple
# fast only, so the owed NVIDIA L40S A/B can time it): the float columns
# resident once, and the image answers XG_CAP_FIT_SLOT_X so a model-selection
# fold's X reaches the fit as THE FOLD X WORD (core/fold_x_device.mojo); off,
# the member fit takes the host fold gather (gbdt/gbdt_member.mojo). Same
# border kernels and binarize arithmetic either way. A/B OWED on the L40S:
# docs/apple-fast/EXPERIMENTS.md row MOJOLEARN_GBDT_QUANT_DEVICE (pending).
# Kept by lane purge-trees (2026-12-03): re-opened 2026-11-24 for its owed L40S
# A/B, under four weeks; GBDT_INDEX_PACK_DEVICE no longer implies it (deleted).
# PROMOTED 2026-12-15 on the NVIDIA L40S A/B (tools/ops/ab_gbdt_quant_device_job.sh
# and ab_gbdt_quant_device.py; source main bfe054a002 with the A/B tooling; one host,
# 32cf01adaae2/GPU-158b644d-db42-17da-d3d8-bb443492030c, AMD EPYC 7702, 28 cores
# allocated; jobs nvc1-0001 = tag nvc-w100-gbdt-ab-20261215T022804Z-e5c607 (the
# build of both arms; the table's taxi, taxireg and taxicat rows are nvc1-0003's),
# nvc1-0002 = tag nvc-w100-gbdt-ab-20261215T034117Z-7ad301
# (covtype2 and the three synthetic sets; its istella rows superseded), nvc1-0003 = tag
# nvc-w100-gbdt-ab-20261215T035116Z-b0d57f (taxi, taxireg, taxicat, istella);
# record ~/mojolearn-evidence/job-gbdt-ab-main3/final/SUMMARY.md, ab_table.tsv,
# ab_verdict.json, job/box.txt). NVIDIA L40S alone decides while AGENTS.md part 8
# stands, AMD not measured. The device quantizer is the DEFAULT on every GPU image
# (sm_80, sm_89, gfx942, Metal; identical and fast), so a model-selection fold
# reaches the fit as the fold X word and a C-order X is transposed on the device:
# no host gather, no host transpose and no hand-off read-back inside a GPU fit
# (AGENTS.md part 2, "The GPU path"). The A/B: A = quantizer on, B = the staged
# path, timed B1, A, B2 per dataset, each its own process, one scored call after
# one excluded warm-up (ratio A / mean(B1, B2), noise floor |B2 - B1| / mean):
#   14 cases, none incomplete; geometric mean ratio 0.8751, mean noise floor 0.1529:
#   NOISE overall
#   FASTER: istella gb_plain 0.819 (noise 0.031), synth-2500000x20 gb_plain 0.726
#   (noise 0.008), taxicat gb_cat_cv 0.985 (noise 0.001)
#   SLOWER (flagged): covtype2 gbc_plain (GradientBoostingClassifier, plain fit)
#   1.098 (noise 0.033), taxicat gb_cat (cat_features, plain fit) 1.010 (noise 0.007)
#   NOISE: istella gb_cv 0.756 (noise 0.329), taxi gb_cv 0.831 (0.255), taxi
#   gb_plain 0.817 (0.285), taxi gb_resident 0.806 (0.299), taxi gbc_grid 0.830
#   (0.246), taxicat gb_cat_cv_res 0.979 (0.022), taxireg gbr_cv 0.927 (0.310),
#   synth-1000000x48 0.843 (0.197), synth-600000x200 0.903 (0.116)
#   (OrderedRMSE is not timed: its fit never reads this switch)
# Limits: this host was noisy (|B2 - B1| above 0.19 on istella gb_cv, taxi, taxireg
# and synth-1000000x48), so most cases are NOISE, not FASTER; two cases are slower.
# Earlier jobs on another, quiet L40S host (2026-12-14, source ede62425a7;
# plain cases only, the cross-validation cases did not execute then): taxi gb_plain
# 0.955 (noise 0.007), taxi gb_resident 0.977 (0.009), istella gb_plain 0.918
# (0.005), synth-2500000x20 0.959 (0.015), synth-600000x200 0.920 (0.024), all
# FASTER; covtype2 1.056 (noise 0.189).
# Decision (the tool's): PROMOTE, arm A at least as fast (within the noise floor,
# same bits); the GPU-path rule decides the tie: arm B does host work inside a GPU
# fit (gbdt/gbdt_member.mojo `_fold_op` gathers each fold's rows on the host,
# `_handoff_op` reads a device hand-off X back to the host first).
# Identity: the model and prediction hashes of A equal B's on every case where
# both are hashed (the same border kernels, the same binarize arithmetic, the same
# index words): no bit changes on any column; the CPU image (GbdtHostNativeImage)
# never reads this switch. Quality equal on all 14 cases.
# docs/apple-fast/EXPERIMENTS.md rows MOJOLEARN_GBDT_QUANT_DEVICE and _OFF.
# `-D MOJOLEARN_GBDT_QUANT_DEVICE_OFF` keeps the staged per-chunk path (the old
# default): kept, not deleted ("A measured winner is never deleted on reasoning",
# and two cases measured slower); the former opt-in word
# `MOJOLEARN_GBDT_QUANT_DEVICE` is refused (core/experiment_guards_trees.mojo).
comptime GBDT_QUANT_DEVICE = not is_defined["MOJOLEARN_GBDT_QUANT_DEVICE_OFF"]()
# TOMBSTONE: MOJOLEARN_GBDT_EVAL_SKIP_EMPTY (NEUTRAL) deleted 2026-11-15 by lane/expdel-05-trees; code recoverable at
# 8815b00d75.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_EVAL_SKIP_EMPTY.patch
# TOMBSTONE: MOJOLEARN_GBDT_EVAL_FUSED (NEUTRAL: rab7-gbdtevalfused istella -0.3%) deleted 2026-11-15 by
# lane/expdel-05-trees; code recoverable at 70801eb24c.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_EVAL_FUSED.patch
#: `-D MOJOLEARN_GBDT_PREDICT_PACKED`: the resident predict quantizes with
#: ONE `pack_cindex_words_kernel` launch (not one per feature) and applies
#: the whole ensemble with ONE `compute_bins_and_add_all_kernel` launch (not
#: one per tree), the trees in order, the same float32 adds.
#: recovery 2026-10-04 (lane/apple-fast-rec-sym): source
#: lane/apple-fast-sym-feat@bca0e3a48; never built (compile owed at the
#: source), never timed.
# TOMBSTONE: MOJOLEARN_GBDT_PREDICT_PACKED (DELETE-EXPERIMENT, EXP:171 NEUTRAL; prerequisite of a never-run Apple FAST card, rule g) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at da9c45fa84.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_PREDICT_PACKED.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_GBDT_BOOT_DEVICE (NEUTRAL: rab7-gbdtbootdevice istella -0.2%; its device seed fill is every
# tier's default since cpu2-l6-bindings, so the switch read nothing) deleted 2026-11-15 by lane/expdel-05-trees; code
# recoverable at 2f51f8b97d.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_BOOT_DEVICE.patch
