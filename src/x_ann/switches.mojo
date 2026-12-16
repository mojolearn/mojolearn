# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The ann family's trial switches (lane ann-apple3, 2026-09-28).

A change that has not been measured yet sits behind an OPT-IN define and is
off in a default build. When its A/B shows a gain with equal digests (or,
for a FAST change that moves bits, a paired quality check that matches or
beats the before arm), its line here flips to `not is_defined[..._OFF]`: on
by default, and `-D <name>_OFF` reverts it. The state of every switch is
the line below that names it.

Build an arm with `MOJOLEARN_MOJO_BUILD_FLAGS="-D <name>"` (every
bindings/build_*.sh passes it to `mojo build`); tools/ann_apple2_ab.sh takes
`<commit>+<name>[+<name>...]` as an arm."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

#: IVF build host passes: list layout by memcpy and without the permuted
#: vectors for the x_ann indexes, lists moved instead of copied, downloads
#: and output copies by memcpy, the quantizer scale in one row pass, the
#: data check without an exit first, Apple uploads from the caller's list.
#: Host code, no arithmetic changed.
#: ON since job 2 (m3ultra-b 1790627848135): every digest equal in both
#: tiers; FAST fits IVF-Flat 0.58 -> 0.49 s, IVF-SQ 0.61 -> 0.52, IVF-RaBitQ
#: 0.53 -> 0.46, IVF-PQ 1.78 -> 1.73. The OFF define was deleted
#: (cpu-gpu-cleanup c-ann, 2026-10-02): no switch.
comptime ANN3_HOST_PASSES = True

#: Index preparation: the IVF-Flat prepare moves the admitted arrays and
#: copies the host layout only when a per-query search needs it; a resident
#: IVF-PQ / SQ / RaBitQ index gathers its codes into list order once.
#: No arithmetic changed.
#: ON since job 2 (m3ultra-b 1790627848135): every digest equal in both
#: tiers; FAST second search IVF-PQ 0.0198 -> 0.0170 s, IVF-SQ 0.0199 ->
#: 0.0155, refine 0.0315 -> 0.0295; IVF-Flat first search 0.047 -> 0.042.
# TOMBSTONE: MOJOLEARN_ANN3_PREPARE_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at c089be9c4a.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_PREPARE_OFF.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime ANN3_PREPARE removed; always True, nothing read it.)

#: FAST on Apple: the IVF-PQ subspace codebooks are seeded by this family's
#: host k-means++ (x_ann/kpp_seed.mojo) and handed to cluster/'s k-means as
#: INIT_ARRAY, instead of its scalable k-means|| seeding. Moves FAST bits:
#: paired recall check.
# TOMBSTONE: MOJOLEARN_ANN3_PQ_SEED (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at fa411f5da5.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_PQ_SEED.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_ANN3_PQ_SEED: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# (Sweep 2026-11-15: comptime ANN3_PQ_SEED removed; its PQ_FAST_SEED reader folded.)

#: FAST on Apple: the same for the IVF coarse quantizer (all four IVF
#: indexes). Moves FAST bits: paired recall check. ON by default (consumer
#: IVF_FAST_SEED gates it on FAST + Apple) since M3 A/B
#: fastonly2-5-ivf-pq-istella-m3 (with IVF_FAST_SEED_DEVICE): ivf-pq istella
#: 5976 -> 5253 ms (-12.1%), recall_at_10 .5995 -> .6071.
# TOMBSTONE: MOJOLEARN_ANN3_COARSE_SEED_OFF (old path, no A/B recorded for the old path) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at d8754520a2.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_COARSE_SEED_OFF.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime ANN3_COARSE_SEED removed; always True, nothing read it.)

#: FAST on Apple: rows per threadgroup of the t-SNE repulsion (128 in a
#: default build). At 10,000 rows 128 makes 79 threadgroups, and the M3 Ultra
#: is only 1.6 times the M4 there (4.3 times at CAGRA's 391 threadgroups).
#: The per-row statements and their order do not depend on it: no bit moves.
# TOMBSTONE: MOJOLEARN_ANN3_TSNE_RB32 (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 0c729eaf23.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_TSNE_RB32.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_ANN3_TSNE_RB32: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# TOMBSTONE: MOJOLEARN_ANN3_TSNE_RB64 (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at e114af5d32.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_TSNE_RB64.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_ANN3_TSNE_RB64: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch

#: The IVF-PQ (non-resident) and IVF-SQ builds bring their code arrays
#: (n x pq_dim and n x dim int32) into the caller's arrays through the pooled
#: pinned stages (`download_i32_into`); the opt-in raw pageable copy is gone.
# TOMBSTONE: MOJOLEARN_ANN3_DIRECT_OUT (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 09d08d6e01.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_DIRECT_OUT.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime ANN3_DIRECT_OUT removed; its two readers in x_ann/ivf_pq_device.mojo folded.)
# (2026-11-23: the restore above had re-added the comptime and both readers; they are gone again, now for good.)
# TOMBSTONE: MOJOLEARN_ANN3_DIRECT_OUT (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ANN3_DIRECT_OUT.ab-prep.patch; record in docs/TOMBSTONES.md.

#: The coarse quantizer's FAST training sample is gathered row by row with
#: memcpy into a list made by length (one append per float otherwise).
#: Plain copies: no bit moves.
# TOMBSTONE: MOJOLEARN_ANN3_TRAINSET_COPY (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 8d1d604991.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_TRAINSET_COPY.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_ANN3_TRAINSET_COPY: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# (Sweep 2026-11-15: comptime ANN3_TRAINSET_COPY removed; always False, nothing read it.)

#: The IVF-PQ / IVF-SQ residual launch and the IVF-SQ encode launch run one
#: thread per ROW, each walking its row's cells in order, instead of one
#: thread per cell (28 M threads at 1M x 28). Each cell is the same statement
#: on the same words: no bit moves.
# TOMBSTONE: MOJOLEARN_ANN3_ROW_THREADS (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 74902fa9a1.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_ROW_THREADS.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_ANN3_ROW_THREADS: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# (Sweep 2026-11-15: comptime ANN3_ROW_THREADS removed; its two readers in x_ann/ivf_pq_device.mojo folded, residual_rows_kernel and sq_encode_rows_kernel deleted.)

#: FAST on Apple: the IVF scan's top-k (k <= 16) is one launch per chunk of
#: queries: each thread keeps its partial top-k in registers, the threadgroup
#: joins the 128 partial lists in threadgroup memory and thread 0 writes the
#: result (nine launches per chunk otherwise: the partial lists in device
#: memory, seven pair joins, the merge). (distance, row id) is a total order,
#: so the k least are the same entries: expected to move no bit.
# TOMBSTONE: MOJOLEARN_ANN3_SCAN_SELECT (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 5f0cf5941a.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_SCAN_SELECT.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_ANN3_SCAN_SELECT: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# (Sweep 2026-11-15: comptime ANN3_SCAN_SELECT removed; always False, nothing read it.)


#: FAST on Apple, t-SNE: the step launch runs one thread per ROW, which
#: forms each neighbor's q once for both coordinates (one thread per
#: coordinate otherwise, each forming q again). The same statements per
#: coordinate; FAST pins no contraction, so the digest decides whether a bit
#: moved.
# TOMBSTONE: MOJOLEARN_ANN3_TSNE_STEP_ROWS (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at bf400e5cfd.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_TSNE_STEP_ROWS.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_ANN3_TSNE_STEP_ROWS: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch

#: FAST on Apple: the CAGRA search runs one threadgroup of 32 threads per
#: query (one thread per query otherwise, 16 threadgroups for 1000 queries):
#: the threads form a parent's neighbor distances side by side, thread 0
#: keeps the cell's walk (the itopk list in threadgroup memory, the same
#: insertions in the same order). Expected to move no bit.
# TOMBSTONE: MOJOLEARN_ANN3_CAGRA_TEAM (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 6e4834bbfa.
# Restore: git apply experiments/removed/MOJOLEARN_ANN3_CAGRA_TEAM.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_ANN3_CAGRA_TEAM: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch
# (Sweep 2026-11-15: comptime ANN3_CAGRA_TEAM removed; always False, nothing read it.)


#: lane fg-ivf (plan flagship-gaps-2026-10-09, read_ivf.md idea A1), DEFAULT ON
#: outside FAST since lane postmerge-act-1 (2026-10-09; `-D MOJOLEARN_IDN_PQ_DEVICE_CODEBOOKS_OFF`
#: restores the per-subspace fits; the old on-define is refused by
#: core/six_lane_experiment_guards.mojo). Post-merge A/B, one run per arm,
#: default (nv n0608 / amd a1067) -> this path (nv n0632 / amd a1092), ivf-pq ms:
#: taxi NV 273.1 -> 159.2, AMD 143,778 -> 195.3; istella NV 1,535.5 -> 1,018.3,
#: AMD timeout -> 853.8. recall@10 UP: istella 0.555 -> 0.749, taxi 0.968 ->
#: 0.981 (cuVS 0.791 / 0.977). Digests NV == AMD (istella 925740284b, taxi
#: d6bed412ed). Was:
#: the IVF-PQ codebooks in IDENTICAL (every non-FAST mode) from the batched
#: device Lloyd loop `x_ann/pq_kmeans_device.mojo::pq_codebooks_device`
#: (Apple FAST's default since lane/apple-fast-ann), on NVIDIA, AMD and
#: Apple alike, with the host twin `x_ann/host/ivf_pq_host.mojo::
#: _codebooks_host_batched` doing the same sums in the same order.
#: Cost: the old path runs one cluster/ k-means fit per subspace (pq_dim of
#: them, each with k-means|| seeding, ~150 launches and ~16 syncs), so it
#: scales as pq_dim x (launches + syncs); the batched loop is 3 launches per
#: Lloyd iteration for every subspace at once and one sync at the end. The
#: per-subspace fit shape (k = 2^pq_bits codes, d = pq_len, every row) is the
#: one that runs 500-1,300x slower on the MI325X than on the L40S (the AMD
#: anomaly in read_ivf.md section 1), so this removes that stage outright.
#: Bits: CHANGE on every column together (strided seeds instead of
#: k-means++, a fixed (256-row block, then block order) fold, no tolerance
#: exit: pq_kmeans_n_iters Lloyd steps). The fold is pinned for the switch:
#: every partial add flushed (`ftz`), the centroid by `identical_div`.
#: Paired recall gate against cuVS required (the Apple A/B kept recall:
#: docs/apple-fast/EXPERIMENTS.md, IVFPQ_FAST_DEVICE_CODEBOOKS).
#: `pq_len <= PQK_LEN_MAX` and `n_codes <= PQK_CODES_MAX` take it; wider
#: subspaces keep the per-subspace fits on every column.
# TOMBSTONE: MOJOLEARN_IDN_PQ_DEVICE_CODEBOOKS_OFF (old path; EXP:1775 PROMOTED the batched codebooks, NV+AMD) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at fc8c24af4e.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_PQ_DEVICE_CODEBOOKS_OFF.patch; record in docs/TOMBSTONES.md.
comptime IDN_PQ_DEVICE_CODEBOOKS = GLOBAL_NUMERIC_MODE != NUMERIC_FAST

#: lane hdb-ivf D8(a) (IDENTICAL, DEFAULT OFF, 2026-10-11),
#: -D MOJOLEARN_IDN_PQ_TRAINSET_STRIDED: the batched PQ codebook loop
#: (IDN_PQ_DEVICE_CODEBOOKS) trains on at most IDN_PQ_TRAIN_ROWS_PER_CODE
#: rows per code, the loop's own stride sample (sample s = row (s n) //
#: n_train), instead of every residual row. Cost reasoning, not a shape rule:
#: k-means with K codes needs O(K) points per code to place them (FAISS's
#: max_points_per_centroid = 256, cuVS's PQ default, and the FAST arm's
#: PQ_FAST_ROWS_PER_CODE); beyond that the Lloyd iterations cost n x pq_dim
#: x n_codes x pq_len per pass for no placement gain. Every row is still
#: encoded. Expected: ivf-refine / ivf-pq istella build NV 2186 -> ~1600 ms
#: (the PQ phase trains on ~1/4 of the rows). Bits change on every column
#: together: the device loop and its host twin `_codebooks_host_batched`
#: read the same n_train (x_ann/ivf_pq_device.mojo, x_ann/host/ivf_pq_host.mojo).
#: Quality gate: recall at the board's k must hold (FAST precedent).
#: PROMOTED to the IDENTICAL default 2026-10-11 (lane/w2-decide-algos, same-box A/B on main c8ef6c66d,
#: one run per arm, NV L40S / AMD MI325X, digests NV==AMD): ivf-pq istella 0.458 (NV 0.456, AMD 0.460),
#: ivf-refine 0.463 (NV 0.465, AMD 0.461); BITS CHANGE (NV==AMD, host twin follows), recall_at_10
#: 0.8021 -> 0.8088 (ivf-pq), 0.9946 -> 0.9960 (ivf-refine); runs v0131/a1713 vs A v0128/a1710. -D
#: MOJOLEARN_IDN_PQ_TRAINSET_STRIDED_OFF restored the old path.
# TOMBSTONE: MOJOLEARN_IDN_PQ_TRAINSET_STRIDED_OFF (old path; EXP:2065 KEEP, promoted 2026-10-11 NV+AMD) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at 532b33e7ba.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_PQ_TRAINSET_STRIDED_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-14-cluster (non-owner; owner expdel2-37-series); code recoverable at 5648a4a2e2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-14-cluster.patch; record in docs/TOMBSTONES.md.
comptime IDN_PQ_TRAINSET_STRIDED = GLOBAL_NUMERIC_MODE != NUMERIC_FAST
comptime IDN_PQ_TRAIN_ROWS_PER_CODE = 256

#: lane fg-ivf (read_ivf.md idea A3), DEFAULT ON outside FAST
#: (`-D MOJOLEARN_IVF_PQ_ONE_UPLOAD_OFF` restores the old path): IVF-PQ's
#: coarse step is IVF-Flat's RESIDENT build (`ivf_flat_build_resident_host`
#: with `keep_rows`), which hands back the rows it uploaded and the final
#: assignment on the device, so `ivf_pq_build_device` no longer uploads the
#: n x dim rows a second time nor round-trips the n labels through a host
#: list; where the IVF build reads the caller's buffer
#: (`IVF_BUILD_FROM_POINTER`, IDENTICAL) the binding skips the n x dim
#: numpy -> List copy too. Cost removed: one n x dim x 4 B host copy, one
#: n x dim x 4 B H2D and one n x 4 B D2H + H2D. A pure waste removal: the
#: same build statements on the same rows, so no bit moves (the centres
#: and labels are the build's own words).
# TOMBSTONE: MOJOLEARN_IVF_PQ_ONE_UPLOAD_OFF (old path; default by lane fg-ivf without a recorded A/B; NVIDIA and AMD A/B owed) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at c9b99081f9.
# Restore: git apply experiments/removed/MOJOLEARN_IVF_PQ_ONE_UPLOAD_OFF.patch; record in docs/TOMBSTONES.md.
comptime IVF_PQ_ONE_UPLOAD = GLOBAL_NUMERIC_MODE != NUMERIC_FAST

#: lane fg-ivf (read_ivf.md idea A7), DEFAULT ON outside FAST
#: (`-D MOJOLEARN_IVF_PQ_RESIDENT_FIT_OFF` unregisters the entry, so
#: `IVFPQIndex.fit` takes the old build and the first search prepares the
#: handle as before): `x_ann_ivf_pq_build_resident` keeps the fitted index
#: on the device (centres, codebooks and the n x pq_dim codes the build
#: already holds there) as an `x_ann/resident.mojo` handle, so fit no longer
#: downloads the n x pq_dim x 4 B codes and the first search no longer
#: uploads them again and gathers them into list order. `codes_` is
#: exported on first read (`x_ann_index_export_codes`, outside fit and
#: search). No bit moves: the handle holds the words prepare would upload.
# TOMBSTONE: MOJOLEARN_IVF_PQ_RESIDENT_FIT_OFF (old path; default by lane fg-ivf without a recorded A/B; NVIDIA and AMD A/B owed) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at eeb08a9c40.
# Restore: git apply experiments/removed/MOJOLEARN_IVF_PQ_RESIDENT_FIT_OFF.patch; record in docs/TOMBSTONES.md.
comptime IVF_PQ_RESIDENT_FIT = GLOBAL_NUMERIC_MODE != NUMERIC_FAST
