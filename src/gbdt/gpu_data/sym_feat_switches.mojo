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
# PROMOTED <DATE> on the NVIDIA L40S A/B (lane w100-gbdt-ab; job
# tools/ops/ab_gbdt_quant_device_job.sh, tag <TAG>, jobs <JOB IDS>, host <HOST ID>,
# source <SHA>; NVIDIA L40S alone decides while AGENTS.md part 8 stands, AMD not
# measured): the device quantizer is the DEFAULT on every GPU image (sm_80, sm_89,
# gfx942, Metal; identical and fast), so a model-selection fold reaches the fit
# as the fold X word and a C-order X is transposed on the device: no host gather,
# no host transpose and no hand-off read-back inside a GPU fit (AGENTS.md part 2,
# "The GPU path"). The A/B, A = quantizer on, B = the staged path, timed B1, A, B2
# in one job (ratio A / mean(B1, B2), noise floor |B2 - B1| / mean(B1, B2)):
#   geometric mean <GEOMEAN> over <N> cases, mean noise floor <NOISE>: <VERDICT>
#   (the lean schedule; with GBDT_AB_GRID=full, SUMMARY.md's "The record" line)
#   taxi: plain <R>, resident <R>, cross_validate <R>, GridSearchCV (classifier) <R>
#   taxireg: regressor cross_validate <R>
#   taxicat (cat_features): plain <R>, cross_validate <R>, resident cv <R>
#   istella: plain <R>, cross_validate <R>
#   non-board: covtype2 classifier <R>; synthetic 2,500,000 x 20 <R>,
#   600,000 x 200 <R>, 1,000,000 x 48 <R>
#   slower cases (flagged): <NONE OR LIST>
#   (OrderedRMSE is not timed: its fit never reads this switch)
# Identity: the model and prediction hashes of A equal B's on every case (the same
# border kernels, the same binarize arithmetic, the same index words): no bit
# changes on any column. Quality equal (the same model). SUMMARY.md of the job,
# docs/apple-fast/EXPERIMENTS.md rows MOJOLEARN_GBDT_QUANT_DEVICE and _OFF.
# `-D MOJOLEARN_GBDT_QUANT_DEVICE_OFF` keeps the staged per-chunk path (the old
# default) until its deletion with the four tombstone parts; the former opt-in
# word `MOJOLEARN_GBDT_QUANT_DEVICE` is read no more.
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
