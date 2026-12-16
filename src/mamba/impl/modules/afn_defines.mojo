# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Mamba device-column switches (the IDENTICAL arena, the no-wait allocations, the device refusal, the conv
cell and SSD tiles).

The Apple `fast` opt-in arms that lived here (MOJOLEARN_AFN_MAMBA_ALL, AFN_MAMBA1_CHUNKSCAN, AFN_MAMBA1_FUSE_IN,
AFN_MAMBA2_SSD_MMA, AFN_MAMBA3_SISO_FUSED, AFN_MAMBA_ARENA, AFN_MAMBA_DEVICE_REFUSAL and the AFN26_MAMBA_* geometry
arms) were deleted on 2026-12-03 (lane/purge-neural, docs/TOMBSTONES.md): never measured in four weeks.
"""
from std.sys.compile import is_defined
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from checks.kernel_matrix import TARGET_COLUMN, lib_smem_page_fits_for

# TOMBSTONE: MOJOLEARN_AFN_MAMBA_ALL (neural MERGED-UNMEASURED FAST+Apple opt-in arm: the bundle of the afn-mamba arms, all deleted) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 28dd22a784.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA_ALL.patch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA1_CHUNKSCAN (neural MERGED-UNMEASURED FAST+Apple opt-in arm: chunked parallel Mamba-1 scan; M3 F10 B/A 0.89-1.07 mixed, stayed OFF) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 0c4cc7e8d7.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA1_CHUNKSCAN.patch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA1_FUSE_IN (neural MERGED-UNMEASURED FAST+Apple opt-in arm: fused conv1d+SiLU input; M3 F10 B/A 0.83-1.49 mixed, stayed OFF) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 1560ac92d7.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA1_FUSE_IN.patch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA2_SSD_MMA (neural MERGED-UNMEASURED FAST+Apple opt-in arm: simdgroup 8x8 SSD tiles; M3 F10 B/A 0.83-2.29 mixed, stayed OFF) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at d72c181c19.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA2_SSD_MMA.patch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA3_SISO_FUSED (neural MERGED-UNMEASURED FAST+Apple opt-in arm: four fused Mamba-3 launches; M3 F10 B/A 0.68-1.01, stayed OFF) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at e4d76c4d0d.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA3_SISO_FUSED.patch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA_ARENA (neural MERGED-UNMEASURED FAST+Apple opt-in arm: the FAST+Apple opt-in to the arena; the IDENTICAL arena default stays) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 96e566ce8d.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA_ARENA.patch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA_DEVICE_REFUSAL (neural MERGED-UNMEASURED FAST+Apple opt-in arm: the device refusal is already mandatory on every device column) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 6e1e884501.
# Restore: git apply experiments/removed/MOJOLEARN_AFN_MAMBA_DEVICE_REFUSAL.patch
# TOMBSTONE: MOJOLEARN_AFN_MAMBA_ALL, MOJOLEARN_AFN_MAMBA1_CHUNKSCAN, MOJOLEARN_AFN_MAMBA1_FUSE_IN, MOJOLEARN_AFN_MAMBA2_SSD_MMA, MOJOLEARN_AFN_MAMBA3_SISO_FUSED, MOJOLEARN_AFN_MAMBA_ARENA, MOJOLEARN_AFN_MAMBA_DEVICE_REFUSAL, MOJOLEARN_AFN26_MAMBA_REFUSAL_VEC4, MOJOLEARN_AFN26_MAMBA1_CHUNKS16, MOJOLEARN_AFN26_MAMBA1_CHUNKS64, MOJOLEARN_AFN26_MAMBA2_SSD_K16, MOJOLEARN_AFN26_MAMBA3_THREADS64, MOJOLEARN_AFN26_MAMBA3_THREADS256, MOJOLEARN_AFN26_MAMBA_REFUSAL_THREADS128, MOJOLEARN_AFN26_MAMBA_REFUSAL_GRID4 (DELETE-ARM: restored Apple fast opt-in, never measured in four weeks) deleted again 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFN_MAMBA_ALL.purge-neural.patch

#: lane fam-lm (2026-10-04), IDENTICAL on a device column (NVIDIA, AMD and
#: Apple alike; never the host column). Both switches are plumbing: the
#: kernels, their launch geometry and every fold are main's, so no bit moves.
#:
#: IDN_MAMBA_ARENA (default ON; restores main): the arena form below under
#: IDENTICAL. A Mamba-1/2/3 block call's weights, state, stages and x are
#: views of ONE allocation filled once, the caller's arrays are copied in
#: with no per-buffer wait, the per-stage waits are kept only on a traced
#: run, and the call waits once at its end. Main paid one allocation, one
#: fill and one wait per buffer (about fifty per forward) plus a wait per
#: stage.
#:
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (the IDENTICAL old-path umbrella; resident defaults kept, EXP:2438) deleted 2026-11-15 by lane/expdel2-27-neural (non-owner); code recoverable at b7c5be55f1.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-27-neural.patch
from autograd.neural_fast_nvamd import NF_MAMBA_DEVICE  # lane fast-2-neural: the NVIDIA/AMD `fast` set takes this route too
comptime _IDN_MAMBA_DEVICE = (
    (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL or NF_MAMBA_DEVICE)
    and not is_defined["MOJOLEARN_COLUMN_CPU"]()
)
#: IDN_MAMBA_ALLOC_NOWAIT (default ON): `mamba_zeros` and
#: `mamba_scratch` return without waiting for their fill. The buffer is
#: returned to its owner and the fill is ahead of every reader on the same
#: in-order context, so the wait ordered nothing; it was one host round trip
#: per stage, state and scratch buffer on every path the arena does not
#: serve (the prefill sessions, the Mamba-2 and Mamba-3 backward: about
#: forty to sixty waits per call). The poison build's guarded fill keeps its
#: wait.
# TOMBSTONE: MOJOLEARN_IDN_MAMBA_ALLOC_NOWAIT_OFF (old path beside the default; no A/B recorded in four weeks; plumbing, no bit moves) deleted 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_MAMBA_ALLOC_NOWAIT_OFF.purge-neural.patch
comptime IDN_MAMBA_ALLOC_NOWAIT = _IDN_MAMBA_DEVICE
#: lane/fam2-lm (2026-10-04) IDN_MAMBA3_REPORTS_ON_REQUEST (default ON): the Mamba-3 prefill
#: session forward downloads a report (h_last, k_last, v_last, theta_last)
#: only where the caller passed an address for it. A stack forward (Samba)
#: reads none of them, and h_last alone is B * H * 64 * 128 floats per layer
#: per call. The device computes the same stages either way; y is unchanged.
# TOMBSTONE: MOJOLEARN_IDN_MAMBA3_REPORTS_ON_REQUEST_OFF (old path beside the default; no A/B recorded in four weeks; plumbing, y unchanged) deleted 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_MAMBA3_REPORTS_ON_REQUEST_OFF.purge-neural.patch
comptime IDN_MAMBA3_REPORTS_ON_REQUEST = _IDN_MAMBA_DEVICE
#: lane/fam2-lm (2026-10-04) IDN_M3_SESSION_STAGE_REUSE (default ON): a Mamba-3 prefill session forward at the (B, L,
#: d_model) of the stages it retained refills those 43 buffers with zeros
#: instead of freeing them and allocating 43 new ones. The forward starts
#: from the same zeros, so no bit moves.
# TOMBSTONE: MOJOLEARN_IDN_M3_SESSION_STAGE_REUSE_OFF (old path beside the default; no A/B recorded in four weeks; plumbing, no bit moves) deleted 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_M3_SESSION_STAGE_REUSE_OFF.purge-neural.patch
comptime IDN_M3_SESSION_STAGE_REUSE = _IDN_MAMBA_DEVICE
# TOMBSTONE: MOJOLEARN_IDN_MAMBA_ARENA_OFF (unmeasured old path beside the IDENTICAL arena default) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at e437e599e6.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MAMBA_ARENA_OFF.patch
comptime IDN_MAMBA_ARENA = _IDN_MAMBA_DEVICE
# TOMBSTONE: MOJOLEARN_IDN_MAMBA_DEVICE_REFUSAL_OFF (dead switch: it changed no route since cpu3-seq made the device refusal
# mandatory on every device column) deleted 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
#: lane nr-mamba (2026-10-04, roadmap B2) IDN_MAMBA_CONV_CELL (default ON): the Mamba-1 and Mamba-2 causal depthwise conv + SiLU
#: launch one thread per (batch, position, channel) instead of one thread per
#: (batch, channel) walking the sequence. Every output cell is the same
#: bias-seeded four-tap fma chain over the same inputs (no recurrence), so no
#: bit moves; the host column keeps the walking kernel (same cells, same bits).
# I09 sourcecbcc8dcd3303 (2026-10-06) scoped WINNER on both vendors:
# cell/walking ratios MI325X0.813/0.810 and L40S0.788/0.775 at B1,length512/1025,
# d_model64. This times the complete Mamba block forward plus output download,
# not only convolution. Both device columns admit the distinct cell kernel.
# One same-process warmup/score; accepted identity evidence reused, not rerun.
# Preserve established default ON; representative fixtures add no new
# full-workload promotion. Evidence: overnight-ab-20261006/{amd,nvidia}
# normalized measurement receipts, I09.
# TOMBSTONE: MOJOLEARN_IDN_MAMBA_CONV_CELL_OFF (old path beside the default; decided A/B I09: the cell kernel won on both vendors, L40S 0.788/0.775, MI325X 0.813/0.810) deleted 2026-12-03 by lane/purge-neural; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_MAMBA_CONV_CELL_OFF.purge-neural.patch
comptime IDN_MAMBA_CONV_CELL = _IDN_MAMBA_DEVICE
#: lane nr-mamba (2026-10-04, roadmap B1) IDN_M2_SSD_TILES (default ON where
#: the 20,480-byte shared page fits the column): the Mamba-2 SSD Y_diag (S13/S14) and C_state (S16) cells and the
#: backward's ydiag/xd reverse as threadgroup tiles. M = G o L is formed once
#: per (row, column) and B * decay once per (row, n) in shared memory instead
#: of once per output column p; X_d / d_y rows are staged once per tile. Every
#: output keeps its chain: the same leaves (two of 128 at Q = 256), the same
#: ascending order, the structural j > i fma(+0) steps kept (dropping them
#: could turn a -0 leaf into +0), so no bit moves. The host column keeps the
#: cell kernels (it has no shared memory).
comptime IDN_M2_SSD_TILES = (
    _IDN_MAMBA_DEVICE
    # I08 current experiment: NEVER RUN — PENDING MEASUREMENT; existing defaults preserved.
    # TOMBSTONE: MOJOLEARN_IDN_M2_SSD_TILES_OFF (unmeasured old path beside the SSD tile default) deleted 2026-11-15 by lane/expdel2-27-neural; code recoverable at 9bc4a91aba.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_M2_SSD_TILES_OFF.patch
    and lib_smem_page_fits_for[TARGET_COLUMN, 20480]()
)

#: cpu3-seq (2026-10-04): the device refusal is THE refusal on every device
#: column, IDENTICAL and FAST, NVIDIA, AMD and Apple (owner's rule: no CPU
#: data work in a GPU route). The download-and-walk form
#: (`_refuse_nonfinite_named_host`) is reached only by a host-column build
#: (`MOJOLEARN_COLUMN_CPU`). The names, their order and the messages are unchanged.
comptime MAMBA_DEVICE_REFUSAL = not is_defined["MOJOLEARN_COLUMN_CPU"]()
