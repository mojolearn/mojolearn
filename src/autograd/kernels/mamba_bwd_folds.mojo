# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Mamba-2 / Mamba-3 backward row folds as lanes then a fixed tree (lane
mamba-folds, 2026-10-28; idea 14 of the 2026-10-28 neural report, roadmap
B6's remaining serial folds).

`-D MOJOLEARN_IDN_MAMBA_BWD_FOLDS=1`, IDENTICAL only, default OFF. A BITS
CHANGE across versions, the same on every column (NVIDIA, AMD, Apple, and the
host column, which compiles this same source).

WHAT WAS SERIAL. The RMSNorm backwards of the Mamba-2 gated norm
(`mamba2_gnorm_backward_kernel`, width d_inner; it also serves the Mamba-2
block norm at width d_model) and of the Mamba-3 block norm
(`mamba3_block_norm_backward_kernel`, width d_model) run ONE thread per token
row: the row dot `sum_j (dy_j * w_j) * x_j` is one serial chain over the
width, and the per-cell outputs are a second serial walk over the same width.
At B * L rows that is B * L threads, each 2 * width steps deep.

THE FOLD (v2 when the define is on). The row dot is MAMBA_RMS_LANES = 32
strided lane chains -- lane k folds j = k, k + 32, k + 64, ... ascending from
+0.0, `acc = ftz(fma(ftz(ftz(dy_j) * ftz(w_j)), ftz(x_j), acc))` (each term
spelled exactly as the v1 chain spells it) -- then the fixed pairwise tree over
the 32 lane partials in lane order (`mamba_rms_tree`, five levels, each add
flushed). That is the forward S1 fold (`mamba/checks/mamba_rms_fold.mojo`,
roadmap B11, shipped default) applied to the backward's row dot, so forward
and backward fold their rows the same way. The lane count is a profile
constant, never the vendor's warp width and never a shape rule: the bits are
a function of the row alone. The per-cell outputs then run one thread per
cell with the v1 per-cell arithmetic (only the dot they read changes).

WHAT MOVES. The row dot, so `d_x` (d_gate) of the norm and everything
upstream of it. The weight-product rows are per cell and keep their bits
(they do not read the dot), so the norm weight gradients only move through
upstream changes in later steps.

Generator-friendly: plain cell kernels, no shared memory, no atomics, no float
crossing a thread except through the global partials a later launch reads.
"""
from max.gpu import block_dim, block_idx, thread_idx
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (umbrella old-path switch) term deleted 2026-11-15 by lane/expdel2-23-neural (non-owner, owner expdel2-37-series); code recoverable at 62f98b1ca0.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-23-neural.patch; record in docs/TOMBSTONES.md.

from checks.numerics import (
    ftz,
    identical_mul,
    identical_mul_add,
)
from mamba.checks.mamba_rms_fold import MAMBA_RMS_LANES, mamba_rms_tree


# TOMBSTONE: MOJOLEARN_IDN_MAMBA_BWD_FOLDS (unmeasured opt-in arm, EXP:2271 PENDING) deleted 2026-11-15 by lane/expdel2-23-neural; code recoverable at 52ec70d943.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MAMBA_BWD_FOLDS.patch; record in docs/TOMBSTONES.md.
# IDN_MAMBA_BWD_FOLDS stays False and the kernels below stay for
# autograd/kernels/mamba2.mojo (another lane's file); they go with its branch
# after the wave.
comptime IDN_MAMBA_BWD_FOLDS = False

#: Threads per block. Execution plan only (no float crosses a thread inside a
#: launch), so it moves no bit.
comptime MAMBA_BWD_FOLD_TPB = 128


def mamba_bwd_fold_dot_offset(m: Int) -> Int:
    return m * MAMBA_RMS_LANES

