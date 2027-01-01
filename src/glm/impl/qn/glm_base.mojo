# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`linearFwd`, `linearBwd`, `GLMDims`, `GLMBase::getLossAndDZ`/`loss_grad`,
`GLMWithData`: the objective the L-BFGS solver calls.

Reference: `cuml/cpp/src/glm/qn/glm_base.cuh` (cuML `00094f7`). Dense
row-major `X`, no sample weights (`add_sample_weights` and the weighted arm
of `getLossAndDZ` are refused by name in `qn.mojo`). `C == 1` is the path
below, kernel for kernel; `C > 1` (the softmax objective) dispatches on
`dims.C` to the kernels `glm_softmax.mojo` carries (DEVIATION 706), and
`getLossAndDZ` / `gradNorm` dispatch on the loss id to `glm_logistic.mojo`,
`glm_linear.mojo`, `glm_svm.mojo`, `glm_softmax.mojo`.

LOGISTIC-BITS AUDIT (2026-08-23, the QN-losses resume). This file is
shared with the CERTIFIED binary-logistic path (leg 11, 144aa5b), so every
line this lane changed is one of exactly two kinds, marked at each site:
(i) UNREACHED by `QN_LOSS_LOGISTIC` -- behind `dims.C > 1` (logistic is
`C == 1` always) or behind a non-logistic loss id; (ii) VALUE-IDENTICAL at
`C == 1` -- `C * D == D`, `C * n_rows == n_rows`, and two always-false
`if`s before the unchanged `nrm_max` return. Gate: logistic_check both
modes, hashes equal before vs after (README, "QN losses").

THE THREE STEPS OF ONE OBJECTIVE EVALUATION, `loss_grad` (`glm_base.cuh:
174-187`), and what each runs on here:

    linearFwd    Z = W X^T + b        `core/gemm.mojo::gemv_n` (the vendor
                                      gemv under FAST, the pinned one-thread-
                                      per-row product under IDENTICAL, row
                                      28), then `+ b` as its own seam.
                                      Theirs is `Z <- b` then a cuBLAS gemm
                                      with `beta = 1`; the value is
                                      `(w . x_i) + b` either way.
    getLossAndDZ loss = sum lz * 1/N, `glm_logistic.mojo`'s fused map, then
                 Z = dlz(y, Z)        `sum_terms` below: ONE block, pinned
                                      fold, where theirs is `mapThenSumReduce`
                                      -- a float atomic across blocks
                                      (DEVIATION 547)
    linearBwd    G[:D] = (1/N) X^T dZ  `core/column_stats.mojo::xty_kernel`
                        (+ G if beta=1) (row 29's pinned fold), then cuBLAS's
                                      `alpha * AB + beta * C` epilogue as one
                                      kernel: `ftz(alpha * s) + g`, two
                                      roundings, no contraction
                 G[D]  = mean(dZ)     `raft::stats::mean<true>(Gbias, dZ, 1,
                                      N, false)` = `sum * (1/N)` -- a MULTIPLY
                                      by the ratio, not a division (`raft/
                                      stats/detail/mean.cuh:36`), which is why
                                      `core/column_stats.mojo::column_mean_
                                      kernel` (`s / n`) is not reused for it

The scalars `1.0 / X.m` (`glm_base.cuh:92`) and `1.0 / y.len` (`:154`) are
DOUBLE divisions narrowed to `T`: `Float32(1.0 / Float64(n))`, copied.

`GLMWithData::operator()` (`:216-226`) reads the device scalar back and
returns a HOST Float32; with the regularizer the host adds `loss + reg`
(`glm_regularizer.cuh:84-86`). That host float is what the line search and
the convergence test branch on, and every operand of it is pinned above.
"""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from core.column_stats import STATS_TPB, xty_kernel
from gemm.gemm import gemm_nt, gemv_n
# TOMBSTONE: MOJOLEARN_SOFTMAX_FAST_G2_NARROW (never measured, deleted) deleted 2026-11-09 by 0a1dfdf971; code
# recoverable at f59d913b0b (softmax_gemm_nt through scoped_kernel[32, 32], with MOJOLEARN_SOFTMAX_G2_AUDIT and
# MOJOLEARN_LEGACY_NARROW_SOFTMAX_G2). Restore: git apply experiments/removed/MOJOLEARN_SCOPED_GEMM_AUDIT.patch
from core.pinned_reduce import pinned_block_max, pinned_block_sum
from core.strided_walk import (
    APPLE_IDENTICAL_STEP_UNROLL,
    APPLE_FAST_STEP_UNROLL,
    NV_AMD_IDENTICAL_STEPS,
    strided_ftz_sum,
    strided_mul_add,
)
from core.xtdz_coalesced import (
    xtdz_coalesced,
    xtdz_coalesced_applies,
    xtdz_coalesced_workspace_floats,
    XTDZ_CO_BLOCK_TARGET,
    XTDZ_CO_MAX_CELLS,
)
from glm.impl.qn.glm_linear import (
    abs_loss_dz_kernel,
    nrm1_kernel,
    squared_loss_dz_kernel,
)
from glm.impl.qn.glm_logistic import logistic_loss_dz_kernel
from glm.impl.qn.loss_words import qn_row_loss, qn_row_lz  # the one-target losses, both columns'
from core.block_barrier import team_barrier
from max.gpu.sync import barrier
# TOMBSTONE: MOJOLEARN_QN_FAST_GRID_SUMS (DROPPED-noise) deleted 2026-10-03 by 5f1e86fd0; code recoverable at 5f1e86fd0^.
# Restore: git apply experiments/removed/MOJOLEARN_QN_FAST_GRID_SUMS.patch; record in docs/TOMBSTONES.md.
from core.device_plan import DevicePlan
from glm.impl.qn.multi_gpu import GradientColumnShard, glm_device_plan, gradient_columns
# `fast_xtdz_applies`, `fast_xtdz_into` and `fast_xtdz_workspace_floats` (glm/impl/qn/fast_xtdz.mojo, fast-only) are
# NOT imported at module scope: each import is function-local, inside a `comptime if QN_FAST_XTDZ` branch (directly
# where the branch is a function's own, through `_fast_xtdz_applies_arm` / `_fast_xtdz_into_arm` where it is nested).
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.classical_fast_nvamd import CF_QN_BLOCKS, CF_QN_LSVR, CF_QN_XTDZ

# TOMBSTONE: MOJOLEARN_QN_FAST_XTDZ_OFF (old path; EXP:1930 record read, the default is the kept path) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at 83e86f6d61.
# Restore: git apply experiments/removed/MOJOLEARN_QN_FAST_XTDZ_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-classical (2026-12-02): `or CF_QN_XTDZ` opens it (and QN_FAST_COALESCED) on the NVIDIA and AMD fast
# set by default (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime QN_FAST_XTDZ = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU
) or CF_QN_XTDZ
"""FAST on Apple: the gradient's `X^T dZ` through `fast_xtdz` (rows split
across blocks, X read once) instead of one block per output cell walking
every row at a stride of D floats."""

# TOMBSTONE: MOJOLEARN_QN_FAST_COALESCED_OFF (DROPPED-slower) deleted 2026-10-09 by lane/owed-deletions-D3; code recoverable at b639a2bd2.
# Tried: the rollback to fast_xtdz for the qn gradient's X^T dZ; logreg istella 3,889 -> 4,996 ms (+28.5%) with coalescing off.
# Restore: git apply experiments/removed/MOJOLEARN_QN_FAST_COALESCED_OFF.patch; record in docs/TOMBSTONES.md.
comptime QN_FAST_COALESCED = QN_FAST_XTDZ
"""FAST on Apple (lane/linear-apple2): where `xtdz_coalesced` fits (D * C <=
1024 cells) the gradient's `X^T dZ` takes it instead of `fast_xtdz`: the
chains and fold of `xty_kernel` / `xtdz_multi_kernel` (what FAST computes on
every other column) under FAST arithmetic, read row-coalesced. fast_xtdz
put D * C threads of 256 to work on 16-row tiles with two barriers each.
FAST's words change (to xty_kernel's order). The _OFF rollback was deleted
2026-10-09 (+28.5% slower on logreg istella); -D MOJOLEARN_QN_FAST_XTDZ_OFF
still turns both off."""


def qn_coalesced_applies(d: Int, c: Int) -> Bool:
    """`xtdz_coalesced` serves this gradient: IDENTICAL on Apple (its own
    rule), IDENTICAL on NVIDIA and AMD (NV_AMD_IDENTICAL_STEPS), or FAST on
    Apple under QN_FAST_COALESCED."""
    if xtdz_coalesced_applies(d, c):
        return True
    # NVIDIA / AMD IDENTICAL (lane/gap-linear-nv): the same chains and fold,
    # row-coalesced; xty_kernel / xtdz_multi_kernel read X a column at a
    # stride of D floats, one block per cell. Pass 1 runs `cells` threads per
    # block, each holding 2 * STRIDED_UNROLL loads in registers, so the
    # block is capped at 256 cells here (1024 threads would not get the
    # registers); wider gradients keep the one-block-per-cell kernels.
    comptime if NV_AMD_IDENTICAL_STEPS:
        return d >= 1 and c >= 1 and d * c <= XTDZ_CO_BLOCK_TARGET
    comptime if QN_FAST_COALESCED:
        return d >= 1 and c >= 1 and d * c <= XTDZ_CO_MAX_CELLS
    return False
from glm.impl.qn.glm_regularizer import tikhonov_reg_grad_kernel
from glm.impl.qn.glm_softmax import (
    add_bias_multi_kernel,
    crammer_loss_dz_kernel,
    softmax_loss_dz_kernel,
    transpose_w_kernel,
    xtdz_multi_kernel,
)
from glm.impl.qn.glm_svm import (
    svc_l1_loss_dz_kernel,
    svc_l2_loss_dz_kernel,
    svr_l1_loss_dz_kernel,
    svr_l2_loss_dz_kernel,
)
from glm.impl.qn.simple_mat.dense import (
    VEC_ELEM_TPB,
    _read_scalar,
    dot_self_kernel,
    nrm_max_kernel,
    read_scalars,
)
from glm.impl.linear_model.qn import (
    QN_LOSS_ABS,
    QN_LOSS_CRAMMER_SINGER,
    QN_LOSS_LOGISTIC,
    QN_LOSS_SOFTMAX,
    QN_LOSS_SQUARED,
    QN_LOSS_SVC_L1,
    QN_LOSS_SVC_L2,
    QN_LOSS_SVR_L1,
    QN_LOSS_SVR_L2,
    QNLossWords,
    qn_bias_ratio,
    qn_loss_words,
)
from checks.numerics import ftz, identical_mul_add
from checks.rtf_seam import rtf_mul_add
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from glm.impl.qn.qn_tiled_rule import qn_tiled_multi_shape, qntm_chunk_cells, qntm_ws_floats
# lane ne2-i-j (N453): the tile-order kernels live in their own module so the
# GLM column shards (glm/impl/qn/multi_gpu.mojo) launch the same ones.
from glm.impl.qn.qn_tiled_multi import qntm_partial_kernel, qntm_fold_kernel, qntm_tiled_into
from glm.impl.qn.sparse_x import QnSparseX


@fieldwise_init
struct GLMDims(ImplicitlyCopyable, Copyable, Movable):
    """`GLMDims` (`glm_base.cuh:96-104`): `dims = D + fit_intercept`,
    `n_param = dims * C`. And the intercept's penalty
    (glm/impl/linear_model/qn.mojo THE PENALIZED INTERCEPT): `n_weights` the
    leading entries of `W` the penalty covers (`C * D`, or all `n_param`),
    `bias_scale` the value the bias word is the weight of (1 for a plain
    intercept, 0 without one: the kernels' test)."""

    var fit_intercept: Bool
    var C: Int
    var D: Int
    var dims: Int
    var n_param: Int
    var n_weights: Int
    var bias_scale: Float32

    @staticmethod
    def make(C: Int, D: Int, fit_intercept: Bool, intercept_scaling: Float32 = 0.0) -> Self:
        var dims = D + (1 if fit_intercept else 0)
        if fit_intercept and intercept_scaling > Float32(0.0):
            return Self(fit_intercept, C, D, dims, dims * C, dims * C, intercept_scaling)
        return Self(fit_intercept, C, D, dims, dims * C, C * D, Float32(1.0) if fit_intercept else Float32(0.0))

    def bias_ratio(self, n_rows: Int) -> Float32:
        """The bias gradient's factor of the dZ sum (`qn_bias_ratio`), or -1 without an intercept: the folds' test."""
        return qn_bias_ratio(n_rows, self.bias_scale) if self.fit_intercept else Float32(-1.0)

    def bias_penalized(self) -> Bool:
        """The penalty covers the bias words."""
        return self.n_weights > self.C * self.D


def add_bias_kernel(
    z: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    bias_index: Int32,
    n_in: Int32,
    bias_scale: Float32,
):
    """`linearFwd`'s `+ b`: `Z <- b` then `Z <- W X^T + Z` (`glm_base.cuh:
    50-57`); here the product is already in `z` and the bias, the LAST
    entry of `W` (`col_ref(W, bias, D)`), is added as the seam it is, times
    `bias_scale` in the same rounding (1, a plain intercept: the exact `+ b`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        var b = w.unsafe_load(Int(bias_index))
        z.unsafe_store(i, ftz(identical_mul_add(bias_scale, b, z.unsafe_load(i))))


def gemm_epilogue_kernel(
    g: MutPointer[Float32, MutAnyOrigin],
    prod: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    alpha: Float32,
    beta_is_one: Int32,
):
    """cuBLAS's `C = alpha * AB + beta * C` for `beta in {0, 1}`, applied to
    the pinned `X^T dZ`: `alpha * s` rounded, then `+ C` rounded. Two
    roundings in that order, no contraction."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < Int(n_in):
        var s = ftz(alpha * prod.unsafe_load(j))
        if beta_is_one != 0:
            g.unsafe_store(j, ftz(s + g.unsafe_load(j)))
        else:
            g.unsafe_store(j, s)


def sum_terms_kernel(
    out_v: MutPointer[Float32, MutAnyOrigin],
    terms: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """The SUM half of `mapThenSumReduce`, as ONE block of `STATS_TPB`
    strided partials and `pinned_block_sum` -- DEVIATION 547's replacement
    for the float atomic across blocks (`raft/linalg/detail/map_then_reduce
    .cuh:33-38`). Launch `grid = 1, block = STATS_TPB`. This is the loss
    VALUE, the number the Armijo test and the convergence test compare."""
    var n = Int(n_in)
    var tid = Int(thread_idx.x)
    var acc = Float32(0.0)
    comptime if APPLE_IDENTICAL_STEP_UNROLL or APPLE_FAST_STEP_UNROLL or NV_AMD_IDENTICAL_STEPS:
        acc = strided_ftz_sum[STATS_TPB](terms, 1, 0, n, tid, acc)
    else:
        var i = tid
        while i < n:
            acc = ftz(acc + terms.unsafe_load(i))
            i += STATS_TPB
    var s0 = ftz(pinned_block_sum[STATS_TPB](acc))
    if tid == 0:
        out_v.unsafe_store(0, s0)


def mean_kernel(
    out_v: MutPointer[Float32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`raft::stats::mean<rowMajor=true>(mu, data, D=1, N, sample=false)`
    for the bias gradient: `sum * ratio`, `ratio = 1 / N` (`mean.cuh:36-48`).
    One block, pinned fold, writes `out_v[0]`."""
    var n = Int(n_in)
    var tid = Int(thread_idx.x)
    var acc = Float32(0.0)
    comptime if APPLE_IDENTICAL_STEP_UNROLL or APPLE_FAST_STEP_UNROLL or NV_AMD_IDENTICAL_STEPS:
        acc = strided_ftz_sum[STATS_TPB](v, 1, 0, n, tid, acc)
    else:
        var i = tid
        while i < n:
            acc = ftz(acc + v.unsafe_load(i))
            i += STATS_TPB
    var s0 = ftz(pinned_block_sum[STATS_TPB](acc))
    if tid == 0:
        var ratio = Float32(1.0) / Float32(n)
        out_v.unsafe_store(0, ftz(s0 * ratio))


# ---------------------------------------------------------------------------
# lane/linear-apple3 (`QN_FAST_BLOCKS`, FAST default, see below): FAST on
# Apple, one class: the whole objective evaluation in TWO launches.
#
# An evaluation was nine launches: the gemv, the bias, the loss map, the
# loss sum (ONE block striding over every row), the X^T dZ chains and their
# fold, the epilogue, the bias mean (ONE block again). Here block k of
# n / QNB_ROWS owns rows [k * QNB_ROWS, ...): its threads compute the rows'
# z, loss term and dZ, then (a device-memory barrier) one thread per output
# folds the block's rows: the D cells of X^T dZ, the sum of dZ, the sum of
# the loss terms. A second launch of one block sums each output's block
# partials (32 at a time, then the groups) and applies the epilogue, the
# bias mean and the loss store. The per-row expressions are the loss
# kernels'; the grouping of every sum differs, so FAST words change.
# ---------------------------------------------------------------------------

# Default on (FAST + Apple) since the M3 A/B (istella n=1: logreg 3,893 ->
# 3,612 ms, svc 773 -> 733, svr 913 -> 219, quality same). The `_OFF`
# rollback was deleted 2026-11-15 (docs/TOMBSTONES.md); the nine-launch
# evaluation stays the path of every other build. The old
# `-D MOJOLEARN_QN_FAST_BLOCKS` name is harmless.
# TOMBSTONE: MOJOLEARN_QN_FAST_BLOCKS_OFF (old path, superseded by the measured FAST+Apple default) deleted 2026-11-15 by lane/expdel-03-linear; code recoverable at 1385d5e6ff.
# Restore: git apply experiments/removed/MOJOLEARN_QN_FAST_BLOCKS_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-classical (2026-12-02): `or CF_QN_BLOCKS` opens it on the NVIDIA and AMD fast set by default
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
# `_qnb_barrier` is `barrier()` off Apple, which orders the block's device-memory writes there.
comptime QN_FAST_BLOCKS = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_QN_BLOCKS
comptime QNB_ROWS = 1024
comptime QNB_TPB = 256


def qn_blocks_applies(d: Int, c: Int) -> Bool:
    comptime if QN_FAST_BLOCKS:
        return c == 1 and d >= 1 and d + 2 <= QNB_TPB
    return False


def qn_block_eval_kernel(
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    z: MutPointer[Float32, MutAnyOrigin],
    loss_terms: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    loss_in: Int32,
    bias_scale: Float32,
    normalization: Float32,
    loss_words: QNLossWords,
):
    var n = Int(n_in)
    var d = Int(d_in)
    var loss = Int(loss_in)
    var tid = Int(thread_idx.x)
    var blk = Int(block_idx.x)
    var r0 = blk * QNB_ROWS
    var r1 = r0 + QNB_ROWS
    if r1 > n:
        r1 = n
    var bias = Float32(0.0)
    if bias_scale != Float32(0.0):
        bias = bias_scale * w.unsafe_load(d)
    var i = r0 + tid
    while i < r1:
        var zi = Float32(0.0)
        for j in range(d):
            zi += x.unsafe_load(i * d + j) * w.unsafe_load(j)
        zi += bias
        var yi = y.unsafe_load(i)
        var lt = Float32(0.0)
        var dz = Float32(0.0)
        qn_row_loss(loss, yi, zi, loss_words, lt, dz)
        loss_terms.unsafe_store(i, lt * normalization)
        z.unsafe_store(i, dz)
        i += QNB_TPB
    team_barrier()
    var cells = d + 2
    if tid < cells:
        var acc = Float32(0.0)
        if tid < d:
            for q in range(r0, r1):
                acc += z.unsafe_load(q) * x.unsafe_load(q * d + tid)
        elif tid == d:
            for q in range(r0, r1):
                acc += z.unsafe_load(q)
        else:
            for q in range(r0, r1):
                acc += loss_terms.unsafe_load(q)
        part.unsafe_store(blk * cells + tid, acc)


def qn_block_fold_kernel(
    g: MutPointer[Float32, MutAnyOrigin],
    slots: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    nb_in: Int32,
    d_in: Int32,
    alpha: Float32,
    beta_is_one: Int32,
    bias_ratio: Float32,
):
    """One block: thread c sums output c over the blocks; c < D takes the
    epilogue (`alpha * s`, `+ G` when the regularizer's gradient is already
    there), c == D the bias mean (`s * bias_ratio`, with the same `+ G`:
    0 there without a penalty on the bias), c == D + 1 the loss value into
    slots[0]."""
    var nb = Int(nb_in)
    var d = Int(d_in)
    var c = Int(thread_idx.x)
    var cells = d + 2
    if c >= cells:
        return
    var s = Float32(0.0)
    var k = 0
    while k < nb:
        var e = k + 32
        if e > nb:
            e = nb
        var grp = Float32(0.0)
        for kk in range(k, e):
            grp += part.unsafe_load(kk * cells + c)
        s += grp
        k = e
    if c < d:
        var v = alpha * s
        if beta_is_one != 0:
            g.unsafe_store(c, v + g.unsafe_load(c))
        else:
            g.unsafe_store(c, v)
    elif c == d:
        if bias_ratio >= Float32(0.0):
            var v = s * bias_ratio
            g.unsafe_store(d, v + g.unsafe_load(d) if beta_is_one != 0 else v)
    else:
        slots.unsafe_store(0, s)


# ---------------------------------------------------------------------------
# QN_TILED (lane/gap-linear-nv, 2026-10-02): the IDENTICAL `C == 1` objective's
# sums in a parallel order, on every GPU and in the host column.
#
# The loss sum, the bias mean and every cell of `X^T dZ` were ONE block of
# STATS_TPB lanes each, lane t folding rows t, t + 256, ... over all N rows:
# 256 serial chains per output, one block for the loss and the bias. Here
# the rows are cut into tiles of QNT_ROWS; pass 1 runs one chain per (tile,
# output), rows ascending from 0.0 (`identical_mul_add(x[r, j], dz[r], acc)`
# for a gradient cell, `ftz(acc + v[r])` for the dZ and loss sums), so
# ceil(N / QNT_ROWS) * (D + 2) chains run at once with X read once, row-
# coalesced; pass 2 folds each output's tile partials as the old kernels
# folded rows: lane t takes tiles t, t + 256, ... (`ftz(acc + p)`), then the
# pinned halving tree. The epilogues (cuBLAS's alpha/beta, the bias
# `sum * (1 / N)`, the loss store) are unchanged. The words differ from the
# 256-chain order and are the same on NVIDIA, AMD, Apple and the host column
# (`glm/host/qn_oracle.mojo::host_qnt_*`).
# ---------------------------------------------------------------------------

# TOMBSTONE: MOJOLEARN_QN_TILED_OFF (old path; EXP:2203 record read, the default is the kept path) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at da95043b31.
# Restore: git apply experiments/removed/MOJOLEARN_QN_TILED_OFF.patch; record in docs/TOMBSTONES.md.
comptime QN_TILED = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
comptime QNT_ROWS = 256
comptime QNT_TPB = 256

# ---------------------------------------------------------------------------
# lane/apple-fast-linsvr (2026-10-03): FAST on Apple, the C == 1 objective.
# FAST + Apple; IDENTICAL compiles main's code unchanged
# (docs/apple-fast/notes/linsvr.md@d1c4050591). Quality identical in every arm.
#
#   QN_FAST_SLIM     DEFAULT. memset g + Tikhonov + the gradient norm (+ the
#                    OWL-QN l1 term) as ONE launch after the fold
#                    (`qn_slim_epilogue_kernel`). A/Bs: M3 linearsvr taxi
#                    -17.4%, M2 linsvr-slim-istella-x -4.5%.
#                    `-D MOJOLEARN_LSVR_EVAL_SLIM_OFF` reverts.
#   QN_FAST_LS_BATCH DEFAULT. The fused pass (QN_FAST_FUSED: forward, loss,
#                    dZ and the gradient partials in registers,
#                    `qnf_partial_kernel`, then one fold; C == 1,
#                    d <= QNF_MAX_D) also sums the loss of the next
#                    QNF_LS_K - 1 backtracking candidates
#                    (`qn_linesearch.mojo ls_backtrack_batched`). A/Bs: M3
#                    linearsvr taxi 116.7 -> 79.4 ms (-32%), r2 / rmse
#                    identical; M2 linsvr-lsbatch-taxi-x -38.8%.
#                    `-D MOJOLEARN_LSVR_LINESEARCH_BATCH_OFF` reverts.
#   QN_LSVR_ALL      DEFAULT at every width since 2026-10-04 (the old
#                    n_features <= 32 bound is deleted;
#                    dconv keeps the fused register bound QNF_MAX_D); on top
#                    of the two above: QN_FAST_TILED (the tiled objective,
#                    FAST arithmetic) and QN_FAST_DCONV (the line search's
#                    decision and the convergence test on the device,
#                    `qn_dconv.mojo`; the host reads one state block every
#                    QN_DCONV_POLL iterations). A/Bs (-D MOJOLEARN_LSVR_ALL):
#                    M3 linearsvr taxi (d ~ 11) 117.2 -> 27.0 ms (-77%), r2 /
#                    rmse identical; M3 linearsvr istella (d ~ 220) +6.2%
#                    slower, so wider data keeps LS_BATCH + SLIM
#                    (`qn_tiled_applies` and `dconv_applies` test d; the same
#                    pattern as SGD_FAST_PS_SIMD's SPS_MAX_D). M2
#                    linsvr-all-taxi-x 292.2 -> 58.6 ms.
#
# Dropped (code on lane/apple-fast-linsvr @ c649076a4; docs/apple-fast/
# EXPERIMENTS.md): FASTPATH_FIX alone (M3 istella +1.5%), FUSED_GRAD alone
# (M3 taxi -1.9%, noise; kept only under LS_BATCH), DEVICE_CONVERGE alone,
# DUAL_CD (unjudged).
# ---------------------------------------------------------------------------

# lane fast-classical (2026-12-02): `or CF_QN_LSVR` opens the whole set below (SLIM, LS_BATCH, FUSED, TILED,
# DCONV) on the NVIDIA and AMD fast set by default (fast default by
# reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo). The name stays; it reads "the Apple-measured FAST objective".
comptime QN_FAST_APPLE = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_QN_LSVR
# TOMBSTONE: MOJOLEARN_LSVR_EVAL_SLIM_OFF (old path; EXP:285 promoted on Apple only; NVIDIA/AMD A/B owed (FAST is Apple only)) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at e9b815205e.
# Restore: git apply experiments/removed/MOJOLEARN_LSVR_EVAL_SLIM_OFF.patch; record in docs/TOMBSTONES.md.
comptime QN_FAST_SLIM = QN_FAST_APPLE
# TOMBSTONE: MOJOLEARN_LSVR_LINESEARCH_BATCH_OFF (old path; EXP:288 promoted on Apple only; NVIDIA/AMD A/B owed (FAST is Apple only)) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at 07f25ee298.
# Restore: git apply experiments/removed/MOJOLEARN_LSVR_LINESEARCH_BATCH_OFF.patch; record in docs/TOMBSTONES.md.
comptime QN_FAST_LS_BATCH = QN_FAST_APPLE
comptime QN_FAST_FUSED = QN_FAST_LS_BATCH
# TOMBSTONE: MOJOLEARN_LSVR_ALL_OFF (old path; EXP:283 record read, the default is the kept path) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at ff4bf11f19.
# Restore: git apply experiments/removed/MOJOLEARN_LSVR_ALL_OFF.patch; record in docs/TOMBSTONES.md.
comptime QN_LSVR_ALL = QN_FAST_SLIM and QN_FAST_LS_BATCH
comptime QN_FAST_TILED = QN_LSVR_ALL
#: lane/apple-fast-linsvr: device-side line-search decision + convergence
#: test, one host read per QN_DCONV_POLL iterations (`qn_dconv.mojo`)
comptime QN_FAST_DCONV = QN_LSVR_ALL
#: QN_LSVR_ALL's old n_features <= 32 bound was removed as benchmark-tuned on
#: 2026-10-04: the tiled objective serves every d. The device line search
#: (dconv) keeps only the fused pass's register bound QNF_MAX_D.
# TOMBSTONE: MOJOLEARN_LEGACY_NARROW_QN_ALL (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear (QN_ALL_LEGACY_WIDTH and its two reads); code recoverable at e1833e6a98.
# Restore: git apply experiments/removed/MOJOLEARN_LEGACY_NARROW_QN_ALL.patch; record in docs/TOMBSTONES.md.
#: the fused pass: threads per block, rows per thread, the register bound on d
comptime QNF_TPB = 256
comptime QNF_RPT = 16
comptime QNF_MAX_D = 32
#: line-search candidates one fused pass sums: the point itself and the next
#: QNF_LS_K - 1 backtracking steps
comptime QNF_LS_K = 4
#: `slots` words: 0 loss, 1 reg, 2 gnorm, 3 l1 term, 4.. the batch candidates
comptime QNF_SLOTS = 4 + QNF_LS_K - 1


def qn_tiled_applies(d: Int, c: Int) -> Bool:
    comptime if QN_TILED:
        return c == 1
    comptime if QN_FAST_TILED:
        return c == 1
    return False



def qn_fused_applies(d: Int, c: Int) -> Bool:
    comptime if QN_FAST_FUSED:
        return c == 1 and d >= 1 and d <= QNF_MAX_D
    return False


def qnf_blocks(n: Int) -> Int:
    return (n + QNF_TPB * QNF_RPT - 1) // (QNF_TPB * QNF_RPT)


def qnf_tiles(n: Int) -> Int:
    """One tile per thread: QNF_RPT rows, row-interleaved inside the block."""
    return qnf_blocks(n) * QNF_TPB


def qnf_workspace_floats(n: Int, d: Int) -> Int:
    return qnf_tiles(n) * (d + 1 + QNF_LS_K)


@always_inline
def _dc_skip(gate: MutPointer[Float32, MutAnyOrigin], need_word: Int32) -> Bool:
    """QN_FAST_DCONV's gate (`qn_dconv.mojo` state block): word 0 != 0 is a
    stopped or handed-off device solver, so every later launch of the batch
    is a no-op and the iterate stays frozen; `need_word >= 0` also skips
    while that word is 0 (the materialize pass runs only when the device
    line search picked a candidate past the first)."""
    if gate.unsafe_load(0) != Float32(0.0):
        return True
    if Int(need_word) >= 0 and gate.unsafe_load(Int(need_word)) == Float32(0.0):
        return True
    return False


@always_inline
def _qnf_partial_body[DMAX: Int, K: Int](
    part: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    xp: MutPointer[Float32, MutAnyOrigin],
    drt: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    loss_in: Int32,
    bias_scale: Float32,
    normalization: Float32,
    loss_words: QNLossWords,
    step0: Float32,
    ls_dec: Float32,
    tiles_in: Int32,
):
    """QN_FAST_FUSED: one pass over X. Block b owns rows [b * QNF_TPB *
    QNF_RPT, ...); thread t takes rows t, t + QNF_TPB, ... of them (a SIMD
    group reads consecutive rows, every cache line it touches is consumed
    across the d loads). Per row the d features sit in registers: z = x . w
    + b, the loss term and dZ (`qn_row_loss`), then the d gradient cells,
    the dZ sum and the loss sum accumulate in registers; nothing per row is
    written back. Tile `b * QNF_TPB + t` stores its partials at `part[o *
    tiles + tile]`: o < d the gradient cell, o == d the dZ sum, o == d + 1
    the loss sum (already times `normalization`). K > 1 (QN_FAST_LS_BATCH):
    the same registers also give `z_c = x . xp + b_p + step_c (x . drt +
    b_d)` for the next K - 1 backtracking steps `step_c = step0 * ls_dec^c`
    and their loss sums go to outputs d + 1 + c. `d <= DMAX`."""
    var n = Int(n_in)
    var d = Int(d_in)
    var loss = Int(loss_in)
    var tiles = Int(tiles_in)
    var tid = Int(thread_idx.x)
    var blk = Int(block_idx.x)
    var tile = blk * QNF_TPB + tid
    var bias = Float32(0.0)
    var bias_p = Float32(0.0)
    var bias_d = Float32(0.0)
    if bias_scale != Float32(0.0):
        bias = bias_scale * w.unsafe_load(d)
        comptime if K > 1:
            bias_p = bias_scale * xp.unsafe_load(d)
            bias_d = bias_scale * drt.unsafe_load(d)
    var wr = Array[Float32, DMAX](fill=Float32(0.0))
    var pr = Array[Float32, DMAX](fill=Float32(0.0))
    var dr = Array[Float32, DMAX](fill=Float32(0.0))
    var acc = Array[Float32, DMAX](fill=Float32(0.0))
    comptime for j in range(DMAX):
        if j < d:
            wr[j] = w.unsafe_load(j)
            comptime if K > 1:
                pr[j] = xp.unsafe_load(j)
                dr[j] = drt.unsafe_load(j)
    var steps = Array[Float32, K](fill=Float32(0.0))
    comptime if K > 1:
        var st = step0
        comptime for c in range(K):
            steps[c] = st
            st = st * ls_dec
    var acc_c = Array[Float32, K](fill=Float32(0.0))
    var acc_dz = Float32(0.0)
    var acc_lt = Float32(0.0)
    var r = blk * (QNF_TPB * QNF_RPT) + tid
    for _ in range(QNF_RPT):
        if r < n:
            var xr = Array[Float32, DMAX](fill=Float32(0.0))
            var zi = bias
            comptime for j in range(DMAX):
                if j < d:
                    xr[j] = x.unsafe_load(r * d + j)
                    zi = xr[j] * wr[j] + zi
            var yi = y.unsafe_load(r)
            var lt = Float32(0.0)
            var dz = Float32(0.0)
            qn_row_loss(loss, yi, zi, loss_words, lt, dz)
            acc_lt = lt * normalization + acc_lt
            acc_dz += dz
            comptime for j in range(DMAX):
                if j < d:
                    acc[j] = xr[j] * dz + acc[j]
            comptime if K > 1:
                var zp = bias_p
                var zd = bias_d
                comptime for j in range(DMAX):
                    if j < d:
                        zp = xr[j] * pr[j] + zp
                        zd = xr[j] * dr[j] + zd
                comptime for c in range(1, K):
                    var zc = zd * steps[c] + zp
                    acc_c[c] = qn_row_lz(loss, yi, zc, loss_words) * normalization + acc_c[c]
        r += QNF_TPB
    comptime for j in range(DMAX):
        if j < d:
            part.unsafe_store(j * tiles + tile, acc[j])
    part.unsafe_store(d * tiles + tile, acc_dz)
    part.unsafe_store((d + 1) * tiles + tile, acc_lt)
    comptime if K > 1:
        comptime for c in range(1, K):
            part.unsafe_store((d + 1 + c) * tiles + tile, acc_c[c])


def qnf_partial_kernel[DMAX: Int, K: Int](
    part: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    xp: MutPointer[Float32, MutAnyOrigin],
    drt: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    loss_in: Int32,
    bias_scale: Float32,
    normalization: Float32,
    loss_words: QNLossWords,
    step0: Float32,
    ls_dec: Float32,
    tiles_in: Int32,
):
    """The kernel entry of `_qnf_partial_body` (its docstring says what it computes)."""
    _qnf_partial_body[DMAX, K](
        part, x, y, w, xp, drt, n_in, d_in, loss_in, bias_scale,
        normalization, loss_words, step0, ls_dec, tiles_in,
    )


def qnf_partial_gated_kernel[DMAX: Int, K: Int](
    gate: MutPointer[Float32, MutAnyOrigin],
    need_word: Int32,
    part: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    xp: MutPointer[Float32, MutAnyOrigin],
    drt: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    loss_in: Int32,
    bias_scale: Float32,
    normalization: Float32,
    loss_words: QNLossWords,
    step0: Float32,
    ls_dec: Float32,
    tiles_in: Int32,
):
    """QN_FAST_DCONV: `qnf_partial_kernel`, a no-op when the device solver state `gate`
    says stop (word 0 != 0) or, `need_word >= 0`, when `gate[need_word]`
    is 0 (`_dc_skip`). The test is uniform across the grid."""
    if _dc_skip(gate, need_word):
        return
    _qnf_partial_body[DMAX, K](
        part, x, y, w, xp, drt, n_in, d_in, loss_in, bias_scale,
        normalization, loss_words, step0, ls_dec, tiles_in,
    )


@always_inline
def _qnf_fold_body(
    g: MutPointer[Float32, MutAnyOrigin],
    slots: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    xp: MutPointer[Float32, MutAnyOrigin],
    drt: MutPointer[Float32, MutAnyOrigin],
    n_weights_in: Int32,
    d_in: Int32,
    tiles_in: Int32,
    alpha: Float32,
    beta_is_one: Int32,
    bias_ratio: Float32,
    l2: Float32,
    step0: Float32,
    ls_dec: Float32,
):
    """QN_FAST_FUSED's fold: `qnt_fold_kernel` (block o folds output o's
    tile partials, lane t taking tiles t, t + STATS_TPB, ...; the gradient
    epilogue, the bias mean, the loss into slots[0]) plus, for o > D + 1,
    batch candidate c = o - D - 1: its loss sum plus its Tikhonov value
    `0.5 * l2 * ||xp + step_c drt||^2` over the `n_weights` penalized words
    (D, or D + 1 with a penalized bias) into `slots[4 + c - 1]`, so the host
    reads the candidate's objective ready to compare."""
    var D = Int(d_in)
    var tiles = Int(tiles_in)
    var o = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var acc = strided_ftz_sum[STATS_TPB](part, 1, o * tiles, tiles, tid, Float32(0.0))
    var s0 = ftz(pinned_block_sum[STATS_TPB](acc))
    if tid == 0:
        if o < D:
            var sc = ftz(alpha * s0)
            if beta_is_one != 0:
                g.unsafe_store(o, ftz(sc + g.unsafe_load(o)))
            else:
                g.unsafe_store(o, sc)
        elif o == D:
            if bias_ratio >= Float32(0.0):
                var v = ftz(s0 * bias_ratio)
                g.unsafe_store(D, ftz(v + g.unsafe_load(D)) if beta_is_one != 0 else v)
        elif o == D + 1:
            slots.unsafe_store(0, s0)
        else:
            var c = o - D - 1
            var st = step0
            for _ in range(c):
                st = st * ls_dec
            var reg = Float32(0.0)
            if l2 != Float32(0.0):
                var half_l2 = ftz(Float32(0.5) * l2)
                for j in range(Int(n_weights_in)):
                    var wj = drt.unsafe_load(j) * st + xp.unsafe_load(j)
                    reg = ftz(reg + ftz(ftz(half_l2 * wj) * wj))
            slots.unsafe_store(4 + c - 1, ftz(s0 + reg))


def qnf_fold_kernel(
    g: MutPointer[Float32, MutAnyOrigin],
    slots: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    xp: MutPointer[Float32, MutAnyOrigin],
    drt: MutPointer[Float32, MutAnyOrigin],
    n_weights_in: Int32,
    d_in: Int32,
    tiles_in: Int32,
    alpha: Float32,
    beta_is_one: Int32,
    bias_ratio: Float32,
    l2: Float32,
    step0: Float32,
    ls_dec: Float32,
):
    """The kernel entry of `_qnf_fold_body` (its docstring says what it computes)."""
    _qnf_fold_body(
        g, slots, part, xp, drt, n_weights_in, d_in, tiles_in, alpha, beta_is_one,
        bias_ratio, l2, step0, ls_dec,
    )


def qnf_fold_gated_kernel(
    gate: MutPointer[Float32, MutAnyOrigin],
    need_word: Int32,
    g: MutPointer[Float32, MutAnyOrigin],
    slots: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    xp: MutPointer[Float32, MutAnyOrigin],
    drt: MutPointer[Float32, MutAnyOrigin],
    n_weights_in: Int32,
    d_in: Int32,
    tiles_in: Int32,
    alpha: Float32,
    beta_is_one: Int32,
    bias_ratio: Float32,
    l2: Float32,
    step0: Float32,
    ls_dec: Float32,
):
    """QN_FAST_DCONV: `qnf_fold_kernel`, a no-op when the device solver state `gate`
    says stop (word 0 != 0) or, `need_word >= 0`, when `gate[need_word]`
    is 0 (`_dc_skip`). The test is uniform across the grid."""
    if _dc_skip(gate, need_word):
        return
    _qnf_fold_body(
        g, slots, part, xp, drt, n_weights_in, d_in, tiles_in, alpha, beta_is_one,
        bias_ratio, l2, step0, ls_dec,
    )


@always_inline
def _qn_slim_epilogue_body(
    slots: MutPointer[Float32, MutAnyOrigin],
    g: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    n_weights_in: Int32,
    n_param_in: Int32,
    l2: Float32,
    gnorm_kind: Int32,
    pen_len_in: Int32,
):
    """QN_FAST_SLIM: one block of STATS_TPB after the fold wrote the loss
    gradient into g (set_zero). Thread j adds the Tikhonov gradient `l2 *
    w[j]` to g[j] over the C * D weights and folds the value `0.5 * l2 *
    w_j^2` into slots[1]; then the gradient norm of the updated g (kind 1:
    sum g^2, 2: sum |g|, 0: max |g|, `_gnorm_kind`) into slots[2]; then,
    pen_len > 0, `nrm1(w[0:pen_len])` into slots[3]. Replaces the memset,
    `tikhonov_reg_grad_kernel`, the norm kernel and `nrm1_kernel`: four
    one-block launches. Index j belongs to thread j mod STATS_TPB in both
    walks, so every g word is read by the thread that wrote it and no
    device fence is needed; the folds cross threads through threadgroup
    memory."""
    var nw = Int(n_weights_in)
    var np = Int(n_param_in)
    var pl = Int(pen_len_in)
    var tid = Int(thread_idx.x)
    var reg = Float32(0.0)
    if l2 != Float32(0.0):
        var half_l2 = ftz(Float32(0.5) * l2)
        var j = tid
        while j < nw:
            var wj = w.unsafe_load(j)
            g.unsafe_store(j, ftz(g.unsafe_load(j) + ftz(l2 * wj)))
            reg = ftz(reg + ftz(ftz(half_l2 * wj) * wj))
            j += STATS_TPB
    var reg_s = ftz(pinned_block_sum[STATS_TPB](reg))
    var acc = Float32(0.0)
    var i = tid
    while i < np:
        var gi = g.unsafe_load(i)
        if gnorm_kind == 1:
            acc = gi * gi + acc
        elif gnorm_kind == 2:
            acc = ftz(acc + abs(gi))
        else:
            var a = abs(gi)
            if a > acc:
                acc = a
        i += STATS_TPB
    var norm = Float32(0.0)
    if gnorm_kind == 0:
        norm = pinned_block_max[STATS_TPB](acc)
    else:
        norm = ftz(pinned_block_sum[STATS_TPB](acc))
    var pen = Float32(0.0)
    if pl > 0:
        var p = Float32(0.0)
        var k = tid
        while k < pl:
            p = ftz(p + abs(w.unsafe_load(k)))
            k += STATS_TPB
        pen = ftz(pinned_block_sum[STATS_TPB](p))
    if tid == 0:
        slots.unsafe_store(1, reg_s)
        slots.unsafe_store(2, norm)
        if pl > 0:
            slots.unsafe_store(3, pen)


def qn_slim_epilogue_kernel(
    slots: MutPointer[Float32, MutAnyOrigin],
    g: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    n_weights_in: Int32,
    n_param_in: Int32,
    l2: Float32,
    gnorm_kind: Int32,
    pen_len_in: Int32,
):
    """The kernel entry of `_qn_slim_epilogue_body` (its docstring says what it computes)."""
    _qn_slim_epilogue_body(
        slots, g, w, n_weights_in, n_param_in, l2, gnorm_kind, pen_len_in,
    )


def qn_slim_epilogue_gated_kernel(
    gate: MutPointer[Float32, MutAnyOrigin],
    need_word: Int32,
    slots: MutPointer[Float32, MutAnyOrigin],
    g: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    n_weights_in: Int32,
    n_param_in: Int32,
    l2: Float32,
    gnorm_kind: Int32,
    pen_len_in: Int32,
):
    """QN_FAST_DCONV: `qn_slim_epilogue_kernel`, a no-op when the device solver state `gate`
    says stop (word 0 != 0) or, `need_word >= 0`, when `gate[need_word]`
    is 0 (`_dc_skip`). The test is uniform across the grid."""
    if _dc_skip(gate, need_word):
        return
    _qn_slim_epilogue_body(
        slots, g, w, n_weights_in, n_param_in, l2, gnorm_kind, pen_len_in,
    )


# lane fam2-linear (2026-10-04): QN_IDN_SLIM, the IDENTICAL `C == 1`
# evaluation's small launches as one. After the tile fold wrote the loss
# gradient (set_zero), one block adds the Tikhonov gradient and folds its
# value, then reduces the gradient norm (and OWL-QN's l1 term): it replaces
# the memset, `tikhonov_reg_grad_kernel`, the norm kernel and `nrm1_kernel`.
# NO BIT MOVES: `g[j] = ftz(sc + ftz(l2 * w_j))` is the sum the beta = 1
# fold formed (an addition, commuted); the regularizer value, `dot_self` /
# `nrm1` / `nrm_max` and the l1 term are those kernels' chains and folds.
# TOMBSTONE: MOJOLEARN_QN_IDN_SLIM_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear; the MOJOLEARN_IDN_ALL_OFF term goes with it here; code recoverable at cf050feb2f.
# Restore: git apply experiments/removed/MOJOLEARN_QN_IDN_SLIM_OFF.patch; record in docs/TOMBSTONES.md.
comptime QN_IDN_SLIM = QN_TILED


@always_inline
def _qn_idn_epilogue_body(
    slots: MutPointer[Float32, MutAnyOrigin],
    g: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    n_weights_in: Int32,
    n_param_in: Int32,
    l2: Float32,
    gnorm_kind: Int32,
    pen_len_in: Int32,
):
    """QN_IDN_SLIM, one block of STATS_TPB: `tikhonov_reg_grad_kernel`'s
    gradient added to g and its value into slots[1] (l2 != 0), then the
    norm of the updated g into slots[2] (kind 1 `dot_self_kernel`, 2
    `nrm1_kernel`, 0 `nrm_max_kernel`, each character for character), then,
    pen_len > 0, `nrm1_kernel(w[0:pen_len])` into slots[3]. Index j belongs
    to thread j mod STATS_TPB in every walk, so each g word is read by the
    thread that wrote it."""
    var nw = Int(n_weights_in)
    var np = Int(n_param_in)
    var pl = Int(pen_len_in)
    var tid = Int(thread_idx.x)
    var reg = Float32(0.0)
    if l2 != Float32(0.0):
        var half_l2 = ftz(Float32(0.5) * l2)
        var j = tid
        while j < nw:
            var wj = w.unsafe_load(j)
            g.unsafe_store(j, ftz(g.unsafe_load(j) + ftz(l2 * wj)))
            var t = ftz(half_l2 * wj)
            reg = ftz(reg + ftz(t * wj))
            j += STATS_TPB
    var reg_s = ftz(pinned_block_sum[STATS_TPB](reg))
    var acc = Float32(0.0)
    var i = tid
    while i < np:
        var gi = g.unsafe_load(i)
        if gnorm_kind == 1:
            acc = identical_mul_add(gi, gi, acc)
        elif gnorm_kind == 2:
            acc = ftz(acc + abs(gi))
        else:
            var a = abs(gi)
            if a > acc:
                acc = a
        i += STATS_TPB
    var norm = Float32(0.0)
    if gnorm_kind == 0:
        norm = pinned_block_max[STATS_TPB](acc)
    else:
        norm = ftz(pinned_block_sum[STATS_TPB](acc))
    var pen = Float32(0.0)
    if pl > 0:
        var p = Float32(0.0)
        var k = tid
        while k < pl:
            p = ftz(p + abs(w.unsafe_load(k)))
            k += STATS_TPB
        pen = ftz(pinned_block_sum[STATS_TPB](p))
    if tid == 0:
        if l2 != Float32(0.0):
            slots.unsafe_store(1, reg_s)
        slots.unsafe_store(2, norm)
        if pl > 0:
            slots.unsafe_store(3, pen)


def qn_idn_epilogue_kernel(
    slots: MutPointer[Float32, MutAnyOrigin],
    g: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    n_weights_in: Int32,
    n_param_in: Int32,
    l2: Float32,
    gnorm_kind: Int32,
    pen_len_in: Int32,
):
    """The kernel entry of `_qn_idn_epilogue_body`."""
    _qn_idn_epilogue_body(
        slots, g, w, n_weights_in, n_param_in, l2, gnorm_kind, pen_len_in,
    )


def qnt_tiles(n: Int) -> Int:
    return (n + QNT_ROWS - 1) // QNT_ROWS


def qnt_workspace_floats(n: Int, d: Int) -> Int:
    return qnt_tiles(n) * (d + 2)


def qnt_partial_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    dz: MutPointer[Float32, MutAnyOrigin],
    terms: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    tiles_in: Int32,
):
    """Pass 1: thread `(k, o)`, `o` fastest, `o < D` the `X^T dZ` cell `o`,
    `o == D` the dZ sum, `o == D + 1` the loss-term sum, over tile `k`'s rows
    ascending. Stores `part[o * tiles + k]`."""
    var n = Int(n_in)
    var D = Int(d_in)
    var tiles = Int(tiles_in)
    var gid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var k = gid // (D + 2)
    var o = gid - k * (D + 2)
    if k >= tiles:
        return
    var r0 = k * QNT_ROWS
    var r1 = min(n, r0 + QNT_ROWS)
    var acc = Float32(0.0)
    if o < D:
        acc = strided_mul_add[1](x, D, o, dz, 1, 0, r1, r0)
    elif o == D:
        acc = strided_ftz_sum[1](dz, 1, 0, r1, r0, Float32(0.0))
    else:
        acc = strided_ftz_sum[1](terms, 1, 0, r1, r0, Float32(0.0))
    part.unsafe_store(o * tiles + k, acc)


def qnt_fold_kernel(
    g: MutPointer[Float32, MutAnyOrigin],
    slots: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    d_in: Int32,
    tiles_in: Int32,
    alpha: Float32,
    beta_is_one: Int32,
    bias_ratio: Float32,
):
    """Pass 2: block `o`, STATS_TPB lanes, the pinned fold of output `o`'s
    tile partials, then its epilogue: `g[o] = ftz(alpha * s)` (`+ g[o]`,
    rounded, when `beta_is_one`) for a gradient cell, `g[D] = ftz(s *
    bias_ratio)` (the same `+ g[D]`) for the bias (`bias_ratio` below 0: no
    intercept), `slots[0] = s` for the loss."""
    var D = Int(d_in)
    var tiles = Int(tiles_in)
    var o = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var acc = strided_ftz_sum[STATS_TPB](part, 1, o * tiles, tiles, tid, Float32(0.0))
    var s0 = ftz(pinned_block_sum[STATS_TPB](acc))
    if tid == 0:
        if o < D:
            var sc = ftz(alpha * s0)
            if beta_is_one != 0:
                g.unsafe_store(o, ftz(sc + g.unsafe_load(o)))
            else:
                g.unsafe_store(o, sc)
        elif o == D:
            if bias_ratio >= Float32(0.0):
                var v = ftz(s0 * bias_ratio)
                g.unsafe_store(D, ftz(v + g.unsafe_load(D)) if beta_is_one != 0 else v)
        else:
            slots.unsafe_store(0, s0)


# ---------------------------------------------------------------------------
# lane fam2-linear (2026-10-04): QN_IDN_FUSED, the IDENTICAL `C == 1`
# evaluation's row work as ONE launch. QN_TILED ran four launches over the
# rows: the gemv forward, the bias add, the loss map, then `qnt_partial_kernel`
# (X read from memory twice, z and the loss terms written and re-read). Here
# block k owns tile k's QNT_ROWS rows: phase 1, thread t runs row t's forward
# chain (`pinned_gemv_n_kernel`'s spelling, its loads staged through shared
# memory on NVIDIA / AMD exactly as `pinned_gemv_n_tiled_kernel` stages them),
# the bias seam and the loss map, leaving dZ and the loss term in shared
# memory (and in `z` / `loss_terms`, as before); phase 2, thread o runs
# output o's chain over the tile's rows (`qnt_partial_kernel`'s chains,
# outputs o, o + 256, ... when D + 2 > 256), X now cache-resident.
# `qnt_fold_kernel` follows unchanged. NO BIT MOVES: every chain is the one
# the four launches ran, so the host column is untouched.
# ---------------------------------------------------------------------------

# TOMBSTONE: MOJOLEARN_QN_IDN_FUSED_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear; the MOJOLEARN_IDN_ALL_OFF term goes with it here; code recoverable at 42a2855cbe.
# Restore: git apply experiments/removed/MOJOLEARN_QN_IDN_FUSED_OFF.patch; record in docs/TOMBSTONES.md.
comptime QN_IDN_FUSED = QN_TILED
# Tried 2026-10-08 (MOJOLEARN_QN_IDN_DCONV, run ge123e6f9): IDENTICAL device step-1 Armijo + convergence loop, host polls a state block;
# NV/AMD logreg istella 1.046/1.053, taxi 1.028/1.066; linearsvc istella 1.008/1.038, taxi 0.946/0.983;
# linearsvr istella 1.045/1.025, taxi 1.058/1.075; quality same -> neutral/slower, deleted. Code recoverable at main ad7ed2370; row in docs/apple-fast/EXPERIMENTS.md.
#: the staged column window (`core/gemm.mojo` GEMV_TILE_K / GEMV_TILE_STRIDE)
comptime QNIF_K = 32
comptime QNIF_STRIDE = QNIF_K + 1


@always_inline
def _qn_idn_fused_body(
    part: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    z: MutPointer[Float32, MutAnyOrigin],
    loss_terms: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    tiles_in: Int32,
    loss_in: Int32,
    bias_scale: Float32,
    normalization: Float32,
    loss_words: QNLossWords,
):
    """Block k, QNT_ROWS threads: tile k's forward, loss map and tile
    partials (see QN_IDN_FUSED). Stores `z[r] = dZ`, `loss_terms[r]` and
    `part[o * tiles + k]`, o < D the `X^T dZ` cell, D the dZ sum, D + 1 the
    loss-term sum. Launch `grid = tiles, block = QNT_ROWS`."""
    var n = Int(n_in)
    var D = Int(d_in)
    var tiles = Int(tiles_in)
    var tid = Int(thread_idx.x)
    var k = Int(block_idx.x)
    var r0 = k * QNT_ROWS
    var rows = min(QNT_ROWS, n - r0)
    var dzs = stack_allocation[
        QNT_ROWS, Scalar[DType.float32], address_space=AddressSpace.SHARED
    ]()
    var lts = stack_allocation[
        QNT_ROWS, Scalar[DType.float32], address_space=AddressSpace.SHARED
    ]()
    # phase 1: the forward chain of row r0 + tid
    var acc = Float32(0.0)
    comptime if NV_AMD_IDENTICAL_STEPS:
        var xs = stack_allocation[
            QNT_ROWS * QNIF_STRIDE,
            Scalar[DType.float32],
            address_space=AddressSpace.SHARED,
        ]()
        var ws = stack_allocation[
            QNIF_K, Scalar[DType.float32], address_space=AddressSpace.SHARED
        ]()
        var p0 = 0
        while p0 < D:
            var kt = min(QNIF_K, D - p0)
            var t = tid
            var total = rows * kt
            while t < total:
                var r = t // kt
                var c = t - r * kt
                xs[unsafe_offset=r * QNIF_STRIDE + c] = ftz(x.unsafe_load((r0 + r) * D + p0 + c))
                t += QNT_ROWS
            if tid < kt:
                ws[unsafe_offset=tid] = ftz(w.unsafe_load(p0 + tid))
            barrier()
            if tid < rows:
                for pp in range(kt):
                    acc = rtf_mul_add(xs[unsafe_offset=tid * QNIF_STRIDE + pp], ws[unsafe_offset=pp], acc)
            barrier()
            p0 += QNIF_K
    else:
        if tid < rows:
            for p in range(D):
                acc = rtf_mul_add(
                    ftz(x.unsafe_load((r0 + tid) * D + p)), ftz(w.unsafe_load(p)), acc
                )
    if tid < rows:
        var zi = ftz(Float32(0.0) + ftz(acc))
        if bias_scale != Float32(0.0):
            zi = ftz(identical_mul_add(bias_scale, w.unsafe_load(D), zi))  # `add_bias_kernel`'s seam
        var yi = y.unsafe_load(r0 + tid)
        var lt = Float32(0.0)
        var dzi = Float32(0.0)
        qn_row_loss(Int(loss_in), yi, zi, loss_words, lt, dzi)
        lt = ftz(lt * normalization)
        dzs[unsafe_offset=tid] = dzi
        lts[unsafe_offset=tid] = lt
        z.unsafe_store(r0 + tid, dzi)
        loss_terms.unsafe_store(r0 + tid, lt)
    barrier()
    # phase 2: output o's chain over the tile's rows, ascending from 0.0
    var o = tid
    while o < D + 2:
        var a = Float32(0.0)
        if o < D:
            for rr in range(rows):
                a = identical_mul_add(x.unsafe_load((r0 + rr) * D + o), dzs[unsafe_offset=rr], a)
        elif o == D:
            for rr in range(rows):
                a = ftz(a + dzs[unsafe_offset=rr])
        else:
            for rr in range(rows):
                a = ftz(a + lts[unsafe_offset=rr])
        part.unsafe_store(o * tiles + k, a)
        o += QNT_ROWS


#: lane idn-regress (2026-10-05): QN_IDN_FUSED on Apple, several tiles a
#: block. `qn_idn_fused_kernel` is one tile (QNT_ROWS rows) a block, and its
#: phase 2 runs D + 2 output chains: at narrow D (taxi, D = 11) 13 of 256
#: threads work while the block holds its slot, and M3 LinearSVC /
#: LogisticRegression fits slowed 1.2-1.3x after the fusion (idn5 board).
#: Block b here owns QNI_G consecutive tiles: phase 1 forms each of their
#: rows' forward chain, loss map, dZ and loss term (a thread takes rows tid,
#: tid + QNT_ROWS, ...), phase 2 runs the (tile, output) chains, a thread
#: per pair. Every chain is the one `qn_idn_fused_kernel` runs (row r's
#: forward over p ascending, output o's over the tile's rows ascending from
#: 0.0): the same words. Apple only (NVIDIA / AMD keep their measured shape);
#: QNI_G is picked so QNI_G * (D + 2) <= QNT_ROWS.
# TOMBSTONE: MOJOLEARN_QN_IDN_FUSED_MULTI_OFF (old path: one tile a block at every D on Apple, no A/B recorded) deleted 2026-12-30 by lane/w1140; code recoverable at 817c7d385c.
# Restore: git apply experiments/removed/MOJOLEARN_QN_IDN_FUSED_MULTI_OFF.patch; record in docs/TOMBSTONES.md.
comptime QN_IDN_FUSED_MULTI = TARGET_HAS_APPLE_GPU


def qn_idn_fused_multi_kernel[G: Int](
    part: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    z: MutPointer[Float32, MutAnyOrigin],
    loss_terms: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    tiles_in: Int32,
    loss_in: Int32,
    bias_scale: Float32,
    normalization: Float32,
    loss_words: QNLossWords,
):
    """`qn_idn_fused_kernel` over G tiles a block (QN_IDN_FUSED_MULTI).
    Launch `grid = ceil(tiles / G), block = QNT_ROWS`."""
    var n = Int(n_in)
    var D = Int(d_in)
    var tiles = Int(tiles_in)
    var tid = Int(thread_idx.x)
    var k0 = Int(block_idx.x) * G
    var b0 = k0 * QNT_ROWS
    var brows = max(0, min(G * QNT_ROWS, n - b0))
    var dzs = stack_allocation[
        G * QNT_ROWS, Scalar[DType.float32], address_space=AddressSpace.SHARED
    ]()
    var lts = stack_allocation[
        G * QNT_ROWS, Scalar[DType.float32], address_space=AddressSpace.SHARED
    ]()
    # phase 1: the forward chain of each of the block's rows
    var lr = tid
    while lr < brows:
        var r = b0 + lr
        var acc = Float32(0.0)
        for p in range(D):
            acc = rtf_mul_add(
                ftz(x.unsafe_load(r * D + p)), ftz(w.unsafe_load(p)), acc
            )
        var zi = ftz(Float32(0.0) + ftz(acc))
        if bias_scale != Float32(0.0):
            zi = ftz(identical_mul_add(bias_scale, w.unsafe_load(D), zi))  # `add_bias_kernel`'s seam
        var yi = y.unsafe_load(r)
        var lt = Float32(0.0)
        var dzi = Float32(0.0)
        qn_row_loss(Int(loss_in), yi, zi, loss_words, lt, dzi)
        lt = ftz(lt * normalization)
        dzs[unsafe_offset=lr] = dzi
        lts[unsafe_offset=lr] = lt
        z.unsafe_store(r, dzi)
        loss_terms.unsafe_store(r, lt)
        lr += QNT_ROWS
    barrier()
    # phase 2: (tile, output) chains over the tile's rows, ascending from 0.0
    var q = tid
    while q < G * (D + 2):
        var gt = q // (D + 2)
        var o = q - gt * (D + 2)
        var k = k0 + gt
        if k < tiles:
            var r0 = k * QNT_ROWS
            var rows = min(QNT_ROWS, n - r0)
            var s0 = gt * QNT_ROWS
            var a = Float32(0.0)
            if o < D:
                for rr in range(rows):
                    a = identical_mul_add(x.unsafe_load((r0 + rr) * D + o), dzs[unsafe_offset=s0 + rr], a)
            elif o == D:
                for rr in range(rows):
                    a = ftz(a + dzs[unsafe_offset=s0 + rr])
            else:
                for rr in range(rows):
                    a = ftz(a + lts[unsafe_offset=s0 + rr])
            part.unsafe_store(o * tiles + k, a)
        q += QNT_ROWS


def qn_idn_fused_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    z: MutPointer[Float32, MutAnyOrigin],
    loss_terms: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    d_in: Int32,
    tiles_in: Int32,
    loss_in: Int32,
    bias_scale: Float32,
    normalization: Float32,
    loss_words: QNLossWords,
):
    """The kernel entry of `_qn_idn_fused_body` (QN_IDN_FUSED). Launch
    `grid = tiles, block = QNT_ROWS`."""
    _qn_idn_fused_body(
        part, x, y, w, z, loss_terms, n_in, d_in, tiles_in, loss_in,
        bias_scale, normalization, loss_words,
    )


# Tried 2026-10-08 (MOJOLEARN_QN_IDN_DCONV, run ge123e6f9): IDENTICAL device step-1 Armijo + convergence loop, host polls a state block;
# NV/AMD logreg istella 1.046/1.053, taxi 1.028/1.066; linearsvc istella 1.008/1.038, taxi 0.946/0.983;
# linearsvr istella 1.045/1.025, taxi 1.058/1.075; quality same -> neutral/slower, deleted. Code recoverable at main ad7ed2370; row in docs/apple-fast/EXPERIMENTS.md.
# lane/apple-fast-purity2 (2026-10-03): the loss sum and the bias mean that
# still ran as ONE block of STATS_TPB lanes over all n rows (`sum_terms_kernel`
# / `mean_kernel`: softmax `C > 1` in IDENTICAL, `C == 1` in FAST off Apple
# or with QN_TILED off) now run in QN_TILED's tile order: pass 1 one chain
# per QNT_ROWS-row tile (`ftz(acc + v[r])`, rows ascending from 0.0), pass 2
# the pinned fold of the tile partials (lane t takes tiles t, t + 256, ...,
# then the halving tree), the mean `ftz(s0 * (1 / n))`. The host column
# (`glm/host/qn_oracle.mojo::host_qnt_sum`) folds the same tiles, so the
# softmax loss word changes on every vendor and the host together.

def qn_tile_sum_partial_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    tiles_in: Int32,
    rows_in: Int32,
):
    """Pass 1: thread k sums tile k's rows (`rows_in` of them) ascending
    into part[k]."""
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if k >= Int(tiles_in):
        return
    var r0 = k * Int(rows_in)
    var r1 = min(Int(n_in), r0 + Int(rows_in))
    part.unsafe_store(k, strided_ftz_sum[1](v, 1, 0, r1, r0, Float32(0.0)))


def qn_tile_sum_fold_kernel[ADD: Bool](
    out_v: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    tiles_in: Int32,
    ratio: Float32,
):
    """Pass 2: the pinned fold of the tile partials times `ratio` (rounded;
    1 for a plain sum, exact) into out_v[0], or with ADD added to it."""
    var tid = Int(thread_idx.x)
    var acc = strided_ftz_sum[STATS_TPB](part, 1, 0, Int(tiles_in), tid, Float32(0.0))
    var s0 = ftz(pinned_block_sum[STATS_TPB](acc))
    if tid == 0:
        comptime if ADD:
            out_v.unsafe_store(0, ftz(ftz(s0 * ratio) + out_v.unsafe_load(0)))
        else:
            out_v.unsafe_store(0, ftz(s0 * ratio))


def qn_tile_sum(
    ctx: DeviceContext,
    out_v: MutPointer[Float32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    mut ws: DeviceBuffer[DType.float32],
    n: Int,
    ratio: Float32,
    add: Bool,
) raises:
    """out_v[0] = sum(v[0:n]) * ratio in the tile order (`add`: added to
    out_v[0], the penalty's gradient of a penalized bias); partials in
    ws[0, qnt_tiles(n)), which the caller sizes."""
    # TOMBSTONE: MOJOLEARN_PURITY2_2_OFF (old path, no A/B recorded; EXP:721 OPEN) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at eb10315ddd.
    # Restore: git apply experiments/removed/MOJOLEARN_PURITY2_2_OFF.patch; record in docs/TOMBSTONES.md.
    var tiles = qnt_tiles(n)
    var rows = QNT_ROWS
    ctx.enqueue_function[qn_tile_sum_partial_kernel](
        ws.unsafe_ptr(), v, Int32(n), Int32(tiles), Int32(rows),
        grid_dim=((tiles + QNT_TPB - 1) // QNT_TPB, 1, 1),
        block_dim=(QNT_TPB, 1, 1),
    )
    if add:
        ctx.enqueue_function[qn_tile_sum_fold_kernel[True]](
            out_v, ws.unsafe_ptr(), Int32(tiles), ratio,
            grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
        )
        return
    ctx.enqueue_function[qn_tile_sum_fold_kernel[False]](
        out_v, ws.unsafe_ptr(), Int32(tiles), ratio,
        grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
    )


def qn_tile_sum_classes_partial_kernel(
    part: MutPointer[Float32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    c_in: Int32,
    tiles_in: Int32,
):
    """`qn_tile_sum_classes`' pass 1: thread (c, k), k fastest, sums class
    c's column `v[c + C * r]` over tile k's rows ascending from 0.0 into
    part[c * tiles + k] (`qn_tile_sum_partial_kernel` per class)."""
    var gid = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var tiles = Int(tiles_in)
    var C = Int(c_in)
    var c = gid // tiles
    var k = gid - c * tiles
    if c >= C:
        return
    var r0 = k * QNT_ROWS
    var r1 = min(Int(n_in), r0 + QNT_ROWS)
    part.unsafe_store(gid, strided_ftz_sum[1](v, C, c, r1, r0, Float32(0.0)))


def qn_tile_sum_classes_fold_kernel[ADD: Bool](
    out_v: MutPointer[Float32, MutAnyOrigin],
    part: MutPointer[Float32, MutAnyOrigin],
    tiles_in: Int32,
    ratio: Float32,
):
    """Pass 2, block c: `qn_tile_sum_fold_kernel`'s fold of class c's tile
    partials, `out_v[c] = ftz(s0 * ratio)`, or with ADD added to it."""
    var c = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var tiles = Int(tiles_in)
    var acc = strided_ftz_sum[STATS_TPB](part, 1, c * tiles, tiles, tid, Float32(0.0))
    var s0 = ftz(pinned_block_sum[STATS_TPB](acc))
    if tid == 0:
        comptime if ADD:
            out_v.unsafe_store(c, ftz(ftz(s0 * ratio) + out_v.unsafe_load(c)))
        else:
            out_v.unsafe_store(c, ftz(s0 * ratio))


def qn_tile_sum_classes(
    ctx: DeviceContext,
    out_v: MutPointer[Float32, MutAnyOrigin],
    v: MutPointer[Float32, MutAnyOrigin],
    mut ws: DeviceBuffer[DType.float32],
    n: Int,
    C: Int,
    ratio: Float32,
    add: Bool,
) raises:
    """`out_v[c]` = the sum times `ratio` (1 / n: the mean) of class c's
    column of the row-major `n x C` `v` (`add`: added to `out_v[c]`), in
    `qn_tile_sum`'s tile order per class: C x qnt_tiles(n) tile
    chains in one launch, then one block per class over its tile partials
    (lane cgr5-owed2; it replaced `mean_rows_multi_kernel`, one block per
    class walking all n rows). `ws` holds C * qnt_tiles(n) floats. The host
    column is `glm/host/qn_oracle.mojo::host_qnt_sum_strided`."""
    var tiles = qnt_tiles(n)
    var cells = C * tiles
    ctx.enqueue_function[qn_tile_sum_classes_partial_kernel](
        ws.unsafe_ptr(), v, Int32(n), Int32(C), Int32(tiles),
        grid_dim=((cells + QNT_TPB - 1) // QNT_TPB, 1, 1),
        block_dim=(QNT_TPB, 1, 1),
    )
    if add:
        ctx.enqueue_function[qn_tile_sum_classes_fold_kernel[True]](
            out_v, ws.unsafe_ptr(), Int32(tiles), ratio,
            grid_dim=(C, 1, 1), block_dim=(STATS_TPB, 1, 1),
        )
        return
    ctx.enqueue_function[qn_tile_sum_classes_fold_kernel[False]](
        out_v, ws.unsafe_ptr(), Int32(tiles), ratio,
        grid_dim=(C, 1, 1), block_dim=(STATS_TPB, 1, 1),
    )


# lane fam2-linear (2026-10-04): QN_TILED for `C > 1` (multinomial logistic).
# `xtdz_multi_kernel` ran one block per output cell `(c, j)`, 256 lanes each
# walking all N rows at a stride of D floats: X read C * D times. Here the
# rows are cut into QNT_ROWS tiles as at `C == 1`: pass 1 one chain per
# (tile, cell), rows ascending from 0.0 (`identical_mul_add(x[r, j],
# dz[c + C r], acc)`), cells fastest so neighbouring threads read
# neighbouring words; pass 2 folds each cell's tile partials as
# `qnt_fold_kernel` does. The words differ from the 256-chain order and are
# the same on NVIDIA, AMD, Apple and the host column
# (`glm/host/qn_oracle.mojo`, `qn_tiled_multi_shape` in both).
comptime QN_TILED_MULTI = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL


def qn_tiled_multi_applies(n_rows: Int, d: Int, c: Int) -> Bool:
    comptime if QN_TILED_MULTI:
        return qn_tiled_multi_shape(n_rows, d, c)
    return False


# `qntm_partial_kernel`, `qntm_fold_kernel` and `qntm_tiled_into` moved to
# glm/impl/qn/qn_tiled_multi.mojo unchanged (lane ne2-i-j, N453).


@always_inline
def _fast_xtdz_applies_arm(d: Int, c: Int) -> Bool:
    """`fast_xtdz_applies` with the same arguments, named only inside the fast branch: the import is
    function-local so that no identical build reads glm/impl/qn/fast_xtdz.mojo. Called only under
    QN_FAST_XTDZ (`linear_bwd`, the C > 1 arm)."""
    comptime if QN_FAST_XTDZ:
        from glm.impl.qn.fast_xtdz import fast_xtdz_applies
        return fast_xtdz_applies(d, c)
    else:
        return False


@always_inline
def _fast_xtdz_into_arm(
    ctx: DeviceContext,
    mut out_v: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut dz: DeviceBuffer[DType.float32],
    mut partial: DeviceBuffer[DType.float32],
    n_rows: Int,
    d: Int,
    c: Int,
) raises:
    """`fast_xtdz_into` with the same arguments, named only inside the fast branch (see
    `_fast_xtdz_applies_arm`). Nothing is compiled here without QN_FAST_XTDZ."""
    comptime if QN_FAST_XTDZ:
        from glm.impl.qn.fast_xtdz import fast_xtdz_into
        fast_xtdz_into(ctx, out_v, x, dz, partial, n_rows, d, c)


def qn_grad_tiles_needed(d: Int, c: Int) -> Bool:
    """True when `linear_bwd` can reach `qntm_tiled_into` for this shape:
    every IDENTICAL gradient, and every FAST one that no FAST Apple form
    (`fast_xtdz`, the row-coalesced `xtdz_coalesced`) serves. Sizes the
    workspace."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        return True
    if qn_coalesced_applies(d, c):
        return False
    comptime if QN_FAST_XTDZ:
        from glm.impl.qn.fast_xtdz import fast_xtdz_applies
        if fast_xtdz_applies(d, c):
            return False
    return True


def linear_fwd(
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut w: DeviceBuffer[DType.float32],
    mut w_weights: DeviceBuffer[DType.float32],
    n_rows: Int,
    dims: GLMDims,
) raises:
    """`linearFwd(handle, Z, X, W)`, `glm_base.cuh:39-61`.

    `C = 1`: `w_weights` is the `col_slice(W, weights, 0, D)` view -- the
    first `D` entries of `w` -- materialized as its own buffer because the
    vendor gemv takes a whole buffer as its vector operand. A D-float copy.

    `C > 1` (DEVIATION 706, `glm_softmax.mojo`): `w_weights` is the
    ROW-major `C x D` copy of the column-major weight block, the product is
    `gemm_nt` (`z[i*C + c]` IS their column-major `z[c + C*i]`), and the
    bias column is added per class."""
    var d = dims.D
    # AUDIT (i): the whole branch is unreached at C == 1; the C == 1 body
    # below is the certified spelling, character for character.
    if dims.C > 1:
        var cd = dims.C * d
        ctx.enqueue_function[transpose_w_kernel](
            w_weights.unsafe_ptr(), w.unsafe_ptr(), Int32(dims.C), Int32(d),
            grid_dim=((cd + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB, 1, 1),
            block_dim=(VEC_ELEM_TPB, 1, 1),
        )
        gemm_nt(ctx, z, x, w_weights, n_rows, dims.C, d)
        if dims.fit_intercept:
            var cn = dims.C * n_rows
            ctx.enqueue_function[add_bias_multi_kernel](
                z.unsafe_ptr(), w.unsafe_ptr(), Int32(dims.C), Int32(d),
                Int32(n_rows), dims.bias_scale,
                grid_dim=((cn + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB, 1, 1),
                block_dim=(VEC_ELEM_TPB, 1, 1),
            )
        return
    # lane/linear-apple: the gemv reads the first `d` words of `w` in place
    # (the D-float copy into `w_weights` was one more command per
    # evaluation; the words read are the same).
    var w_head = w.create_sub_buffer[DType.float32](0, d)
    gemv_n(ctx, z, x, w_head, n_rows, d)
    if dims.fit_intercept:
        ctx.enqueue_function[add_bias_kernel](
            z.unsafe_ptr(), w.unsafe_ptr(), Int32(d), Int32(n_rows), dims.bias_scale,
            grid_dim=((n_rows + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB, 1, 1),
            block_dim=(VEC_ELEM_TPB, 1, 1),
        )
    _ = w_head^


def linear_bwd(
    dplan: DevicePlan,
    ctx: DeviceContext,
    mut g: DeviceBuffer[DType.float32],
    mut x: DeviceBuffer[DType.float32],
    mut dz: DeviceBuffer[DType.float32],
    mut xtdz: DeviceBuffer[DType.float32],
    mut xtdz_ws: DeviceBuffer[DType.float32],
    n_rows: Int,
    dims: GLMDims,
    set_zero: Bool,
    mut shards: List[GradientColumnShard],
) raises:
    """`linearBwd(handle, G, X, dZ, setZero)`, `glm_base.cuh:63-94`; `shards`
    the objective's column shards (`gradient_columns`). The
    `C > 1` arm (DEVIATION 706) is the same three steps with the class
    stride: `X^T dZ` in the tile order (`qntm_tiled_into`), the same
    cuBLAS epilogue over `C*D` cells, `qn_tile_sum_classes` for the bias."""
    var d = dims.D
    # `alpha = 1.0 / X.m`: a double narrowed to T. `beta = setZero ? 0 : 1`.
    var alpha = Float32(1.0 / Float64(n_rows))
    # lane fam2-linear: the tiled `C > 1` gradient is decided first (one
    # rule with the host column), so no other route computes these cells
    var tiled_multi = qn_tiled_multi_applies(n_rows, d, dims.C)
    # lane ne2-i-j (N453): the column shards run the same tile order
    # (`gradient_columns`), so a plan of several devices takes them at every
    # C; they used to be skipped whenever the tile order applied, which ran
    # every multinomial fit with `devices=` on one device. One device: False,
    # and the routes below run as before.
    var distributed = gradient_columns(dplan, ctx, xtdz, x, dz, n_rows, d, dims.C, shards)
    # AUDIT (i): unreached at C == 1; the C == 1 body below is certified.
    if dims.C > 1:
        var cd = dims.C * d
        var fast_done = False
        if tiled_multi and not distributed:
            qntm_tiled_into(ctx, xtdz, x, dz, xtdz_ws, n_rows, d, dims.C)
            fast_done = True
        comptime if QN_FAST_XTDZ:
            if not distributed and not fast_done and _fast_xtdz_applies_arm(d, dims.C) and not qn_coalesced_applies(d, dims.C):
                _fast_xtdz_into_arm(ctx, xtdz, x, dz, xtdz_ws, n_rows, d, dims.C)
                fast_done = True
        # FAST on Apple: the row-coalesced chains (`core/xtdz_coalesced.mojo`);
        # IDENTICAL took the tile order above.
        if not distributed and not fast_done and qn_coalesced_applies(d, dims.C):
            xtdz_coalesced(ctx, xtdz, x, dz, xtdz_ws, n_rows, d, dims.C)
            fast_done = True
        if not distributed and not fast_done:
            # lane debt-block-per-n: the tile order, not one block per cell
            # walking all n rows (`xtdz_multi_kernel`)
            qntm_tiled_into(ctx, xtdz, x, dz, xtdz_ws, n_rows, d, dims.C)
        ctx.enqueue_function[gemm_epilogue_kernel](
            g.unsafe_ptr(), xtdz.unsafe_ptr(), Int32(cd), alpha,
            Int32(0) if set_zero else Int32(1),
            grid_dim=((cd + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB, 1, 1),
            block_dim=(VEC_ELEM_TPB, 1, 1),
        )
        if dims.fit_intercept:
            # per class in the tile order (`qn_tile_sum_classes`), not one
            # block per class over n
            qn_tile_sum_classes(
                ctx, (g.unsafe_ptr().unsafe_offset(cd)).unsafe_origin_cast[MutAnyOrigin](),
                dz.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), xtdz_ws,
                n_rows, dims.C, dims.bias_ratio(n_rows), not set_zero and dims.bias_penalized(),
            )
        return
    var fast_done1 = False
    # lane debt-block-per-n (2026-10-21): IDENTICAL's C == 1 gradient here
    # (reached only with QN_TILED off) is the tile order on every vendor, the
    # host column's `host_qnt_xty`; the STATS_TPB-chain forms
    # (`xtdz_coalesced`, `xty_kernel`) are FAST's or gone.
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        if not distributed:
            qntm_tiled_into(ctx, xtdz, x, dz, xtdz_ws, n_rows, d, 1)
            fast_done1 = True
    comptime if QN_FAST_XTDZ:
        from glm.impl.qn.fast_xtdz import fast_xtdz_applies, fast_xtdz_into
        if not distributed and not fast_done1 and fast_xtdz_applies(d, 1) and not qn_coalesced_applies(d, 1):
            fast_xtdz_into(ctx, xtdz, x, dz, xtdz_ws, n_rows, d, 1)
            fast_done1 = True
    if not distributed and not fast_done1 and qn_coalesced_applies(d, 1):
        xtdz_coalesced(ctx, xtdz, x, dz, xtdz_ws, n_rows, d, 1)
        fast_done1 = True
    if not distributed and not fast_done1:
        qntm_tiled_into(ctx, xtdz, x, dz, xtdz_ws, n_rows, d, 1)
    ctx.enqueue_function[gemm_epilogue_kernel](
        g.unsafe_ptr(), xtdz.unsafe_ptr(), Int32(d), alpha,
        Int32(0) if set_zero else Int32(1),
        grid_dim=((d + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB, 1, 1),
        block_dim=(VEC_ELEM_TPB, 1, 1),
    )
    if dims.fit_intercept:
        # `raft::stats::mean<true>(Gbias.data, dZ.data, dZ.m, dZ.n, false)`
        # -- the bias gradient is ASSIGNED, not accumulated, in both arms,
        # unless the penalty left its own gradient there (a penalized bias).
        qn_tile_sum(
            ctx, (g.unsafe_ptr().unsafe_offset(d)).unsafe_origin_cast[MutAnyOrigin](),
            dz.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), xtdz_ws,
            n_rows, dims.bias_ratio(n_rows), not set_zero and dims.bias_penalized(),
        )


def linear_fwd_sparse(
    ctx: DeviceContext,
    mut z: DeviceBuffer[DType.float32],
    mut x: QnSparseX,
    mut w: DeviceBuffer[DType.float32],
    dims: GLMDims,
) raises:
    """`linear_fwd` of a sparse X: the row products (glm/impl/qn/sparse_x.mojo, which reads `W` in its own layout at every
    `C`), then the bias by the dense forward's kernels."""
    x.forward(ctx, z, w, dims.C)
    if not dims.fit_intercept:
        return
    var cells = dims.C * x.rows
    if dims.C > 1:
        ctx.enqueue_function[add_bias_multi_kernel](
            z.unsafe_ptr(), w.unsafe_ptr(), Int32(dims.C), Int32(dims.D), Int32(x.rows), dims.bias_scale,
            grid_dim=((cells + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB, 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
        )
        return
    ctx.enqueue_function[add_bias_kernel](
        z.unsafe_ptr(), w.unsafe_ptr(), Int32(dims.D), Int32(x.rows), dims.bias_scale,
        grid_dim=((cells + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB, 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
    )


def linear_bwd_sparse(
    ctx: DeviceContext,
    mut g: DeviceBuffer[DType.float32],
    mut x: QnSparseX,
    mut dz: DeviceBuffer[DType.float32],
    mut xtdz: DeviceBuffer[DType.float32],
    mut ws: DeviceBuffer[DType.float32],
    dims: GLMDims,
    set_zero: Bool,
) raises:
    """`linear_bwd` of a sparse X: `X^T dZ` over its CSC, then the dense backward's epilogue and bias mean. X is not
    centered (its zeros would fill), as scikit-learn's solvers do not center a sparse X."""
    var n = x.rows
    var cd = dims.C * dims.D
    x.gradient(ctx, xtdz, dz, ws, dims.C)
    ctx.enqueue_function[gemm_epilogue_kernel](
        g.unsafe_ptr(), xtdz.unsafe_ptr(), Int32(cd), Float32(1.0 / Float64(n)),
        Int32(0) if set_zero else Int32(1),
        grid_dim=((cd + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB, 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
    )
    if not dims.fit_intercept:
        return
    var bias_add = not set_zero and dims.bias_penalized()
    var bias_at = (g.unsafe_ptr().unsafe_offset(cd)).unsafe_origin_cast[MutAnyOrigin]()
    var terms = dz.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if dims.C > 1:
        qn_tile_sum_classes(ctx, bias_at, terms, ws, n, dims.C, dims.bias_ratio(n), bias_add)
    else:
        qn_tile_sum(ctx, bias_at, terms, ws, n, dims.bias_ratio(n), bias_add)


def qn_row_weight_kernel(
    loss_terms: MutPointer[Float32, MutAnyOrigin],
    z: MutPointer[Float32, MutAnyOrigin],
    sw: MutPointer[Float32, MutAnyOrigin],
    n_classes_in: Int32,
    n_in: Int32,
):
    """The weighted arm of `GLMBase::getLossAndDZ` (`glm_base.cuh`): row
    i's loss term and every class's dZ multiplied by its sample weight,
    after the unweighted map wrote them. One thread per row, one rounding
    per product (a plain multiply, no contraction), so every vendor and the
    host column (`glm/host/qn_oracle.mojo::HostGLM`) store the same bits.
    The normalization stays `1/N` (not cuML's `1/sum(w)`): with the penalty
    also divided by N the minimizer is scikit-learn's
    `sum_i w_i l_i + penalty` (lane sk-kernels)."""
    var n = Int(n_in)
    var C = Int(n_classes_in)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= n:
        return
    var wi = sw.unsafe_load(i)
    loss_terms.unsafe_store(i, ftz(loss_terms.unsafe_load(i) * wi))
    for c in range(C):
        z.unsafe_store(c + C * i, ftz(z.unsafe_load(c + C * i) * wi))


struct GLMWithData[SP: Bool = False](Movable):
    """`GLMWithData<T, Objective>` (`glm_base.cuh:200-240`), with the
    objective's two shapes -- the loss alone, or `RegularizedGLM<Loss,
    Tikhonov>` -- selected by `l2 == 0` exactly as `qn_fit` selects them
    (`qn.cuh:61-86`), and the loss itself selected by `loss` (their
    template argument) in `get_loss_and_dz` / `grad_norm`. Owns the `Z`
    scratch their `qn_fit_x` allocates (`qn.cuh:117-118`, `n_targets x N`)
    and this implementation's extra per-row / per-cell scratch. `svr_eps` is the
    SVR losses' `sensitivity`; `loss_words` holds it and the smoothing width `qn_fit` sets for the hinge and the
    epsilon-insensitive loss (glm/impl/linear_model/qn.mojo).

    `SP`: X is the sparse operand `sparse` (glm/impl/qn/sparse_x.mojo) and `x` one unread float. The objective's two
    products are then `linear_fwd_sparse` and `linear_bwd_sparse`; every fused form, which reads rows of a dense X, is
    compiled out, and the losses, the weights, the penalty and the norms are the dense objective's kernels. One choice a
    fit, made by the type: the dense objective has the statements it had."""

    var dims: GLMDims
    var n_rows: Int
    var loss: Int
    var l2: Float32
    var loss_words: QNLossWords
    var x: DeviceBuffer[DType.float32]
    var y: DeviceBuffer[DType.float32]
    var z: DeviceBuffer[DType.float32]
    var loss_terms: DeviceBuffer[DType.float32]
    var xtdz: DeviceBuffer[DType.float32]
    var xtdz_ws: DeviceBuffer[DType.float32]
    var w_weights: DeviceBuffer[DType.float32]
    var scalar: DeviceBuffer[DType.float32]
    #: per-row sample weights (lane sk-kernels); one unread float until
    #: `set_sample_weight` installs `n_rows` of them and sets `weighted`
    var sw: DeviceBuffer[DType.float32]
    var weighted: Bool
    var n_evals: Int
    # Diagnostic physical pricing count; logical n_evals retains line-search semantics.
    var speculative_evals: Int
    # lane/linear-apple: `evaluate` enqueues every scalar it and its caller
    # need into `slots` (0 loss, 1 regularizer, 2 the raw gradient norm,
    # 3 the OWL-QN l1 norm of w) and brings them home behind ONE
    # synchronize into `stage`.
    var slots: DeviceBuffer[DType.float32]
    #: words 1, 2 and 3 of `slots`, viewed once a fit (an evaluation made the three views again)
    var slot_reg: DeviceBuffer[DType.float32]
    var slot_norm: DeviceBuffer[DType.float32]
    var slot_pen: DeviceBuffer[DType.float32]
    var stage: HostBuffer[DType.float32]
    #: the address of the gradient whose norm `stage[2]` holds, 0 for none
    var gnorm_at: Int
    var gnorm_raw: Float32
    var last_pen: Float32
    # The GLM device plan, read once where the fit builds its objective and
    # passed to `linear_bwd` (plan MULTI_GPU_ENCAPSULATION_20261103 (git history)).
    var dplan: DevicePlan
    #: X's columns on the plan's devices, made by the first gradient of a plan of several (empty for one device)
    var column_shards: List[GradientColumnShard]
    #: the sparse X of an `SP` objective (None in a dense one)
    var sparse: Optional[QnSparseX]

    def __init__(
        out self,
        ctx: DeviceContext,
        var x: DeviceBuffer[DType.float32],
        var y: DeviceBuffer[DType.float32],
        n_rows: Int,
        dims: GLMDims,
        loss: Int,
        l2: Float32,
        svr_eps: Float32 = Float32(0.0),
        var sparse: Optional[QnSparseX] = None,
    ) raises:
        """Reads the GLM device plan once and runs the planned constructor."""
        self = Self(glm_device_plan(), ctx, x^, y^, n_rows, dims, loss, l2, svr_eps, sparse^)

    def __init__(
        out self,
        dplan: DevicePlan,
        ctx: DeviceContext,
        var x: DeviceBuffer[DType.float32],
        var y: DeviceBuffer[DType.float32],
        n_rows: Int,
        dims: GLMDims,
        loss: Int,
        l2: Float32,
        svr_eps: Float32 = Float32(0.0),
        var sparse: Optional[QnSparseX] = None,
        settle: Bool = True,
    ) raises:
        """`settle` False (lane w1431: the objectives of several members, glm/impl/qn/qn_members.mojo, made one behind
        another and waited for once): the wait that ends this constructor is the caller's. One compare a fit."""
        self.sparse = sparse^
        self.dplan = dplan.copy()
        self.column_shards = List[GradientColumnShard]()
        self.dims = dims
        self.n_rows = n_rows
        self.loss = loss
        self.l2 = l2
        self.loss_words = qn_loss_words(svr_eps)
        self.x = x^
        self.y = y^
        # `Z` is `n_targets x N` (`qn.cuh:117`); one loss term per row
        # whatever `C` is; `C x D` for the weight-block scratch. AUDIT (ii):
        # at C == 1 every size equals the certified allocation exactly.
        self.z = ctx.enqueue_create_buffer[DType.float32](dims.C * n_rows)
        self.loss_terms = ctx.enqueue_create_buffer[DType.float32](n_rows)
        self.xtdz = ctx.enqueue_create_buffer[DType.float32](dims.C * dims.D)
        var ws_floats = (
            xtdz_coalesced_workspace_floats(dims.D, dims.C)
            if qn_coalesced_applies(dims.D, dims.C) else 1
        )
        # lane/linear-apple: FAST on Apple's fast_xtdz partials live here
        # too, so an evaluation allocates nothing.
        comptime if QN_FAST_XTDZ:
            from glm.impl.qn.fast_xtdz import fast_xtdz_applies, fast_xtdz_workspace_floats
            if fast_xtdz_applies(dims.D, dims.C):
                ws_floats = max(ws_floats, fast_xtdz_workspace_floats(n_rows, dims.D, dims.C))
        comptime if QN_FAST_BLOCKS:
            if qn_blocks_applies(dims.D, dims.C):
                ws_floats = max(ws_floats, ((n_rows + QNB_ROWS - 1) // QNB_ROWS) * (dims.D + 2))
        if qn_tiled_applies(dims.D, dims.C):
            ws_floats = max(ws_floats, qnt_workspace_floats(n_rows, dims.D))
        # qn_tile_sum's partials (the loss sum and the bias mean)
        ws_floats = max(ws_floats, qnt_tiles(n_rows))
        # qn_tile_sum_classes' partials (the C > 1 bias mean)
        ws_floats = max(ws_floats, dims.C * qnt_tiles(n_rows))
        # the tiled gradient's tile partials (`qntm_tiled_into`: the C > 1
        # tile order, and every gradient no FAST Apple form serves)
        if qn_tiled_multi_applies(n_rows, dims.D, dims.C) or qn_grad_tiles_needed(dims.D, dims.C):
            ws_floats = max(ws_floats, qntm_ws_floats(n_rows, dims.C * dims.D))
        comptime if QN_FAST_FUSED:
            # lane/apple-fast-linsvr: the fused pass's tile partials live here
            if qn_fused_applies(dims.D, dims.C):
                ws_floats = max(ws_floats, qnf_workspace_floats(n_rows, dims.D))
        var head_floats = dims.C * dims.D
        comptime if Self.SP:
            # no dense form runs: the block partials of `X^T dZ` and the row sums' tiles, never a tile a feature
            ws_floats = max(self.sparse.value().work_floats(dims.C), dims.C * qnt_tiles(n_rows))
            head_floats = 1
        self.xtdz_ws = ctx.enqueue_create_buffer[DType.float32](ws_floats)
        self.w_weights = ctx.enqueue_create_buffer[DType.float32](head_floats)
        self.scalar = ctx.enqueue_create_buffer[DType.float32](1)
        self.sw = ctx.enqueue_create_buffer[DType.float32](1)
        self.weighted = False
        self.n_evals = 0
        self.speculative_evals = 0
        var n_slots = 4
        comptime if QN_FAST_LS_BATCH:
            n_slots = QNF_SLOTS  # words 4.. carry the batch candidates' objectives
        var slots = ctx.enqueue_create_buffer[DType.float32](n_slots)
        self.slot_reg = slots.create_sub_buffer[DType.float32](1, 1)
        self.slot_norm = slots.create_sub_buffer[DType.float32](2, 1)
        self.slot_pen = slots.create_sub_buffer[DType.float32](3, 1)
        self.slots = slots^
        self.stage = ctx.enqueue_create_host_buffer[DType.float32](n_slots)
        self.gnorm_at = 0
        self.gnorm_raw = Float32(0.0)
        self.last_pen = Float32(0.0)
        if settle:
            ctx.synchronize()

    def set_sample_weight(mut self, var sw: DeviceBuffer[DType.float32]) raises:
        """Install `n_rows` per-row sample weights (lane sk-kernels). Every
        evaluation then takes the unfused objective (the map, the weight
        multiply `qn_row_weight_kernel`, the backward); the fused, blocked
        and batched passes compute dZ in registers and never see it."""
        if len(sw) < self.n_rows:
            raise Error(
                "qn: sample_weight holds " + String(len(sw)) + " floats, needs n_rows = "
                + String(self.n_rows)
            )
        self.sw = sw^
        self.weighted = True

    def get_loss_and_dz(mut self, ctx: DeviceContext) raises -> Float32:
        """The loss into `scalar`, read back (one synchronize)."""
        self.enqueue_loss_and_dz(ctx, self.scalar.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        return _read_scalar(ctx, self.scalar)

    def enqueue_loss_and_dz(
        mut self,
        ctx: DeviceContext,
        out_v: MutPointer[Float32, MutAnyOrigin],
        with_sum: Bool = True,
    ) raises:
        """`GLMBase::getLossAndDZ`, the unweighted arm (`glm_base.cuh:
        152-165`): `loss = sum lz(y, Z) * normalization`, `Z = dlz(y, Z)`;
        for `Softmax` its own `getLossAndDZ` (`glm_softmax.cuh:172-178`,
        `launchLogsoftmax`), whose per-row `(lse - eta_y) / N` lands in the
        same `loss_terms` and the same pinned fold (DEVIATION 705)."""
        var n = self.n_rows
        var normalization = Float32(1.0 / Float64(n))
        # AUDIT: `grid` serves the seven new arms; the logistic arm keeps
        # its certified inline spelling (same value) and takes the first
        # branch, so every elif below is (i) unreached on the logistic path.
        var grid = (n + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB
        if self.loss == QN_LOSS_LOGISTIC:
            ctx.enqueue_function[logistic_loss_dz_kernel](
                self.loss_terms.unsafe_ptr(), self.z.unsafe_ptr(),
                self.y.unsafe_ptr(), Int32(n), normalization,
                grid_dim=((n + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB, 1, 1),
                block_dim=(VEC_ELEM_TPB, 1, 1),
            )
        elif self.loss == QN_LOSS_SOFTMAX:
            ctx.enqueue_function[softmax_loss_dz_kernel](
                self.loss_terms.unsafe_ptr(), self.z.unsafe_ptr(),
                self.y.unsafe_ptr(), Int32(self.dims.C), Int32(n),
                grid_dim=(grid, 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
            )
        elif self.loss == QN_LOSS_CRAMMER_SINGER:
            ctx.enqueue_function[crammer_loss_dz_kernel](
                self.loss_terms.unsafe_ptr(), self.z.unsafe_ptr(),
                self.y.unsafe_ptr(), Int32(self.dims.C), Int32(n), self.loss_words,
                grid_dim=(grid, 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
            )
        elif self.loss == QN_LOSS_SQUARED:
            ctx.enqueue_function[squared_loss_dz_kernel](
                self.loss_terms.unsafe_ptr(), self.z.unsafe_ptr(),
                self.y.unsafe_ptr(), Int32(n), normalization,
                grid_dim=(grid, 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
            )
        elif self.loss == QN_LOSS_ABS:
            ctx.enqueue_function[abs_loss_dz_kernel](
                self.loss_terms.unsafe_ptr(), self.z.unsafe_ptr(),
                self.y.unsafe_ptr(), Int32(n), normalization,
                grid_dim=(grid, 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
            )
        elif self.loss == QN_LOSS_SVC_L1:
            ctx.enqueue_function[svc_l1_loss_dz_kernel](
                self.loss_terms.unsafe_ptr(), self.z.unsafe_ptr(),
                self.y.unsafe_ptr(), Int32(n), normalization, self.loss_words,
                grid_dim=(grid, 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
            )
        elif self.loss == QN_LOSS_SVC_L2:
            ctx.enqueue_function[svc_l2_loss_dz_kernel](
                self.loss_terms.unsafe_ptr(), self.z.unsafe_ptr(),
                self.y.unsafe_ptr(), Int32(n), normalization,
                grid_dim=(grid, 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
            )
        elif self.loss == QN_LOSS_SVR_L1:
            ctx.enqueue_function[svr_l1_loss_dz_kernel](
                self.loss_terms.unsafe_ptr(), self.z.unsafe_ptr(),
                self.y.unsafe_ptr(), Int32(n), normalization, self.loss_words,
                grid_dim=(grid, 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
            )
        elif self.loss == QN_LOSS_SVR_L2:
            ctx.enqueue_function[svr_l2_loss_dz_kernel](
                self.loss_terms.unsafe_ptr(), self.z.unsafe_ptr(),
                self.y.unsafe_ptr(), Int32(n), normalization, self.loss_words[0],
                grid_dim=(grid, 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
            )
        else:
            raise Error(
                "QN solver: unknown loss function type (id = " + String(self.loss)
                + "); the ids are 0 to 8"
            )
        if self.weighted:
            # the weighted arm (`glm_base.cuh`, `add_sample_weights`): the
            # row's term and dZ times its weight; unweighted fits never launch it
            ctx.enqueue_function[qn_row_weight_kernel](
                self.loss_terms.unsafe_ptr(), self.z.unsafe_ptr(),
                self.sw.unsafe_ptr(), Int32(self.dims.C), Int32(n),
                grid_dim=(grid, 1, 1), block_dim=(VEC_ELEM_TPB, 1, 1),
            )
        if not with_sum:
            return  # the tiled objective folds the terms itself
        qn_tile_sum(
            ctx, out_v,
            self.loss_terms.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            self.xtdz_ws, n, Float32(1.0), False,
        )

    def loss_grad(
        mut self,
        ctx: DeviceContext,
        mut w: DeviceBuffer[DType.float32],
        mut g: DeviceBuffer[DType.float32],
        init_grad_zero: Bool,
    ) raises -> Float32:
        """`GLMBase::loss_grad` (`glm_base.cuh:174-187`): forward, loss,
        backward. Returns the loss value the device scalar held."""
        self._forward(ctx, w)
        var loss_host = self.get_loss_and_dz(ctx)
        self._backward(ctx, g, init_grad_zero)
        return loss_host

    @always_inline
    def _forward(mut self, ctx: DeviceContext, mut w: DeviceBuffer[DType.float32]) raises:
        """`linear_fwd`, or a sparse X's (`SP`), into `z`."""
        comptime if Self.SP:
            linear_fwd_sparse(ctx, self.z, self.sparse.value(), w, self.dims)
        else:
            linear_fwd(ctx, self.z, self.x, w, self.w_weights, self.n_rows, self.dims)

    @always_inline
    def _backward(mut self, ctx: DeviceContext, mut g: DeviceBuffer[DType.float32], set_zero: Bool) raises:
        """`linear_bwd`, or a sparse X's (`SP`), from `z`."""
        comptime if Self.SP:
            linear_bwd_sparse(ctx, g, self.sparse.value(), self.z, self.xtdz, self.xtdz_ws, self.dims, set_zero)
        else:
            linear_bwd(self.dplan, ctx, g, self.x, self.z, self.xtdz, self.xtdz_ws, self.n_rows, self.dims, set_zero,
                       self.column_shards)

    def evaluate(
        mut self,
        ctx: DeviceContext,
        mut w: DeviceBuffer[DType.float32],
        mut g: DeviceBuffer[DType.float32],
    ) raises -> Float32:
        """`GLMWithData::operator()(wFlat, gradFlat, dev_scalar, stream)`:
        the objective value at `w`, `g` overwritten with its gradient."""
        self.enqueue_objective(ctx, w, g, 0, True)
        return self.objective_home(ctx, Int(g.unsafe_ptr()), 0)

    def enqueue_objective(
        mut self,
        ctx: DeviceContext,
        mut w: DeviceBuffer[DType.float32],
        mut g: DeviceBuffer[DType.float32],
        pen_len: Int,
        sized: Bool,
    ) raises:
        """`evaluate`'s launches, and when `pen_len > 0` also
        `nrm1(w[0:pen_len])` (OWL-QN's `f_wrap` term,
        `qn_linesearch.owlqn_objective`), ENQUEUED; `objective_home` reads
        them. `sized` False: the caller queues another vector's norm
        (`enqueue_grad_size`) after this, so `g`'s is not launched on its
        own.

        `l2 == 0`: `LogisticLoss::loss_grad` with `initGradZero = true`.
        `l2 != 0`: `RegularizedGLM::loss_grad` (`glm_regularizer.cuh:
        68-88`): `G.fill(0)`, `reg_grad` into G and the scalar, the loss
        with `initGradZero = false`, and `loss_host + reg_host` on the
        host.

        lane/linear-apple (2026-09-28): the launches are the ones the
        host-driven sequence made, in the same order on one context; the
        regularizer, the loss, the raw gradient norm (`grad_norm`'s
        reduction of the `g` this call leaves) and the l1 term go to four
        words of `slots` and come home behind ONE synchronize, where there
        were two (three with `grad_norm`, four under OWL-QN). The host
        arithmetic on them is unchanged."""
        # TOMBSTONE: MOJOLEARN_IDN_QN_EXACT_TRIALS (opt-in arm, no A/B recorded; I12 loser) deleted 2026-11-15 by lane/expdel2-20-linear, with the MOJOLEARN_CLASSICAL_C17_LS_TRIALS reads here (non-owner, owner expdel2-06-base); code recoverable at fb9523bf09.
        # Restore: git apply experiments/removed/MOJOLEARN_IDN_QN_EXACT_TRIALS.patch (and MOJOLEARN_CLASSICAL_C17_LS_TRIALS.expdel2-20-linear.patch); record in docs/TOMBSTONES.md.
        # (Sweep 2026-11-15: the `drain` parameter (always True: no caller passed it) and its refusal and deferred-return branches removed.)
        self.n_evals += 1
        self.gnorm_at = 0
        # weighted fits (lane sk-kernels) take the unfused objective: the
        # blocked and fused passes form dZ in registers
        var blocks = qn_blocks_applies(self.dims.D, self.dims.C) and not self.weighted
        var tiled = qn_tiled_applies(self.dims.D, self.dims.C)
        var fused = qn_fused_applies(self.dims.D, self.dims.C) and not self.weighted
        comptime if Self.SP:
            blocks = False
            tiled = False
            fused = False
        # lane/apple-fast-linsvr: QN_FAST_SLIM leaves the Tikhonov half, the
        # norm and the l1 term to qn_slim_epilogue_kernel after the fold
        var slim = False
        comptime if QN_FAST_SLIM:
            slim = self.dims.C == 1 and self.dims.n_param <= STATS_TPB
        # lane fam2-linear: IDENTICAL's own one-launch epilogue (same bits)
        comptime if QN_IDN_SLIM:
            slim = tiled
            comptime if Self.SP:
                slim = self.dims.C == 1  # (the epilogue reads the gradient and the weights, never X)
        if self.l2 == Float32(0.0) or slim:
            if blocks:
                self.enqueue_blocks(ctx, w, g, True)
            elif fused:
                comptime if QN_FAST_FUSED:
                    self.enqueue_fused_plain(ctx, w, g, True)
            elif tiled:
                self.enqueue_tiled(ctx, w, g, True)
            else:
                self._forward(ctx, w)
                self.enqueue_loss_and_dz(ctx, self.slots.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
                self._backward(ctx, g, True)
        else:
            ctx.enqueue_memset(g, Float32(0.0))
            # `G[:, 0:n_param - has_bias]`: the first `C*D` entries of the
            # column-major `W` are the weight block, the bias column is last
            # (covered too when it is penalized: `GLMDims.n_weights`).
            ctx.enqueue_function[tikhonov_reg_grad_kernel](
                self.slot_reg.unsafe_ptr(), g.unsafe_ptr(), w.unsafe_ptr(),
                Int32(self.dims.n_weights), self.l2,
                grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
            )
            if blocks:
                self.enqueue_blocks(ctx, w, g, False)
            elif fused:
                comptime if QN_FAST_FUSED:
                    self.enqueue_fused_plain(ctx, w, g, False)
            elif tiled:
                self.enqueue_tiled(ctx, w, g, False)
            else:
                self._forward(ctx, w)
                self.enqueue_loss_and_dz(ctx, self.slots.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
                self._backward(ctx, g, False)
        # `grad_norm`'s reduction of this `g`, speculatively
        var np = self.dims.n_param
        comptime if QN_FAST_SLIM:
            if slim:
                self.enqueue_slim_epilogue(ctx, w, g, pen_len)
        comptime if QN_IDN_SLIM:
            if slim:
                ctx.enqueue_function[qn_idn_epilogue_kernel](  # small-launch(n: parameter count n_param): the coefficient vector, never rows
                    self.slots.unsafe_ptr(), g.unsafe_ptr(), w.unsafe_ptr(),
                    Int32(self.dims.n_weights), Int32(np),
                    self.l2, Int32(self._gnorm_kind()), Int32(pen_len),
                    grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
                )
        if not slim:
            if sized:
                self.enqueue_grad_size(ctx, g)
            if pen_len > 0:
                ctx.enqueue_function[nrm1_kernel](
                    self.slot_pen.unsafe_ptr(), w.unsafe_ptr(), Int32(pen_len),
                    grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
                )

    def objective_home(mut self, ctx: DeviceContext, sized_at: Int, pen_len: Int) raises -> Float32:
        """The value of the objective `enqueue_objective` queued, its l1 norm
        in `last_pen`. `sized_at`: the address of the vector whose norm word
        2 of `slots` holds, which `grad_norm` then returns. ONE wait."""
        # every word of `slots` (four, and a batched build's candidates): the whole buffer, no view of it
        read_scalars(ctx, self.slots, self.stage, len(self.slots))
        return self.objective_collected(sized_at, pen_len)

    @always_inline
    def objective_queued(mut self, ctx: DeviceContext) raises:
        """`objective_home`'s copy of `slots` to the host, ENQUEUED with no wait (lane w1431: the fits of several members,
        glm/impl/qn/qn_members.mojo, enqueue one a member, wait once and call `objective_collected` of each)."""
        ctx.enqueue_copy(dst_ptr=self.stage.unsafe_ptr(), src_buf=self.slots)

    @always_inline
    def objective_collected(mut self, sized_at: Int, pen_len: Int) -> Float32:
        """`objective_home`'s host statements on the words its wait brought home (`objective_home` is `read_scalars` and
        this, inlined: the statements it had)."""
        var loss_host = self.stage.unsafe_ptr().unsafe_load(0)
        self.gnorm_raw = self.stage.unsafe_ptr().unsafe_load(2)
        self.gnorm_at = sized_at
        if pen_len > 0:
            self.last_pen = self.stage.unsafe_ptr().unsafe_load(3)
        if self.l2 == Float32(0.0):
            return loss_host
        var reg_host = self.stage.unsafe_ptr().unsafe_load(1)
        return ftz(loss_host + reg_host)

    def enqueue_slim_epilogue(
        mut self,
        ctx: DeviceContext,
        mut w: DeviceBuffer[DType.float32],
        mut g: DeviceBuffer[DType.float32],
        pen_len: Int,
    ) raises:
        """QN_FAST_SLIM: `qn_slim_epilogue_kernel` (Tikhonov gradient and
        value, the gradient norm, the l1 term) as one launch into slots
        1..3."""
        comptime if not QN_FAST_SLIM:
            raise Error("qn: enqueue_slim_epilogue is compiled under FAST + Apple (QN_FAST_SLIM) only")
        else:
            ctx.enqueue_function[qn_slim_epilogue_kernel](
                self.slots.unsafe_ptr(), g.unsafe_ptr(), w.unsafe_ptr(),
                Int32(self.dims.n_weights), Int32(self.dims.n_param),
                self.l2, Int32(self._gnorm_kind()), Int32(pen_len),
                grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
            )

    def enqueue_fused_plain(
        mut self,
        ctx: DeviceContext,
        mut w: DeviceBuffer[DType.float32],
        mut g: DeviceBuffer[DType.float32],
        set_zero: Bool,
    ) raises:
        """QN_FAST_FUSED without batch candidates: `enqueue_fused` with
        K = 1 (the xp / drt operands are unread; two owned buffers stand
        in)."""
        comptime if not QN_FAST_FUSED:
            raise Error("qn: enqueue_fused_plain is compiled under FAST + Apple (QN_FAST_FUSED) only")
        else:
            self.enqueue_fused(
                ctx, w, g, set_zero,
                self.w_weights.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                self.scalar.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                Float32(0.0), Float32(0.0), False,
            )

    def enqueue_fused(
        mut self,
        ctx: DeviceContext,
        mut w: DeviceBuffer[DType.float32],
        mut g: DeviceBuffer[DType.float32],
        set_zero: Bool,
        xp_p: MutPointer[Float32, MutAnyOrigin],
        drt_p: MutPointer[Float32, MutAnyOrigin],
        step0: Float32,
        ls_dec: Float32,
        batch: Bool,
    ) raises:
        """QN_FAST_FUSED (`C == 1`, `d <= QNF_MAX_D`): `qnf_partial_kernel`
        (one pass over X: forward, loss, dZ, gradient partials per 16-row
        tile) and `qnf_fold_kernel` (the tiles' fold, the gradient epilogue,
        the bias mean, the loss into slots[0]; `batch`: the QNF_LS_K - 1
        candidate objectives into slots[4..])."""
        comptime if not QN_FAST_FUSED:
            raise Error("qn: enqueue_fused is compiled under FAST + Apple (QN_FAST_FUSED) only")
        else:
            var n = self.n_rows
            var d = self.dims.D
            var tiles = qnf_tiles(n)
            var nb = qnf_blocks(n)
            var scale = self.dims.bias_scale
            var normalization = Float32(1.0 / Float64(n))
            var outputs = d + 2
            var launched = False
            comptime if QN_FAST_LS_BATCH:
                if batch:
                    outputs = d + 1 + QNF_LS_K
                    launched = True
                    if d <= 16:
                        ctx.enqueue_function[qnf_partial_kernel[16, QNF_LS_K]](
                            self.xtdz_ws.unsafe_ptr(), self.x.unsafe_ptr(), self.y.unsafe_ptr(),
                            w.unsafe_ptr(), xp_p, drt_p,
                            Int32(n), Int32(d), Int32(self.loss), scale, normalization,
                            self.loss_words, step0, ls_dec, Int32(tiles),
                            grid_dim=(nb, 1, 1), block_dim=(QNF_TPB, 1, 1),
                        )
                    else:
                        ctx.enqueue_function[qnf_partial_kernel[QNF_MAX_D, QNF_LS_K]](
                            self.xtdz_ws.unsafe_ptr(), self.x.unsafe_ptr(), self.y.unsafe_ptr(),
                            w.unsafe_ptr(), xp_p, drt_p,
                            Int32(n), Int32(d), Int32(self.loss), scale, normalization,
                            self.loss_words, step0, ls_dec, Int32(tiles),
                            grid_dim=(nb, 1, 1), block_dim=(QNF_TPB, 1, 1),
                        )
            if not launched:
                if d <= 16:
                    ctx.enqueue_function[qnf_partial_kernel[16, 1]](
                        self.xtdz_ws.unsafe_ptr(), self.x.unsafe_ptr(), self.y.unsafe_ptr(),
                        w.unsafe_ptr(), xp_p, drt_p,
                        Int32(n), Int32(d), Int32(self.loss), scale, normalization,
                        self.loss_words, step0, ls_dec, Int32(tiles),
                        grid_dim=(nb, 1, 1), block_dim=(QNF_TPB, 1, 1),
                    )
                else:
                    ctx.enqueue_function[qnf_partial_kernel[QNF_MAX_D, 1]](
                        self.xtdz_ws.unsafe_ptr(), self.x.unsafe_ptr(), self.y.unsafe_ptr(),
                        w.unsafe_ptr(), xp_p, drt_p,
                        Int32(n), Int32(d), Int32(self.loss), scale, normalization,
                        self.loss_words, step0, ls_dec, Int32(tiles),
                        grid_dim=(nb, 1, 1), block_dim=(QNF_TPB, 1, 1),
                    )
            ctx.enqueue_function[qnf_fold_kernel](
                g.unsafe_ptr(), self.slots.unsafe_ptr(), self.xtdz_ws.unsafe_ptr(),
                xp_p, drt_p,
                Int32(self.dims.n_weights), Int32(d), Int32(tiles), Float32(1.0 / Float64(n)),
                Int32(0) if set_zero else Int32(1), self.dims.bias_ratio(n), self.l2, step0, ls_dec,
                grid_dim=(outputs, 1, 1), block_dim=(STATS_TPB, 1, 1),
            )

    def ls_batch_applies(self) -> Bool:
        """QN_FAST_LS_BATCH serves this objective: the fused pass holds it."""
        comptime if QN_FAST_LS_BATCH and not Self.SP:
            return qn_fused_applies(self.dims.D, self.dims.C) and not self.weighted
        return False

    def batch_fx(self, c: Int) -> Float32:
        """The objective (loss + Tikhonov value) of batch candidate `c`
        (1 <= c < QNF_LS_K) the last `evaluate_batch` brought home."""
        return self.stage.unsafe_ptr().unsafe_load(4 + c - 1)

    def evaluate_batch(
        mut self,
        ctx: DeviceContext,
        mut w: DeviceBuffer[DType.float32],
        mut g: DeviceBuffer[DType.float32],
        mut xp: DeviceBuffer[DType.float32],
        mut drt: DeviceBuffer[DType.float32],
        step0: Float32,
        ls_dec: Float32,
    ) raises -> Float32:
        """QN_FAST_LS_BATCH: `evaluate` at `w = xp + step0 drt` (the value
        returned, `g` its gradient, the norm speculated as `evaluate`
        does) with the objectives of the next QNF_LS_K - 1 backtracking
        candidates `xp + step0 ls_dec^c drt` summed by the same pass and
        read home behind the same synchronize (`batch_fx`). No l1 term
        (OWL-QN keeps its own search)."""
        comptime if not QN_FAST_LS_BATCH:
            raise Error("qn: evaluate_batch is compiled under FAST + Apple (QN_FAST_LS_BATCH) only")
        else:
            self.n_evals += 1
            self.gnorm_at = 0
            var slim = False
            comptime if QN_FAST_SLIM:
                slim = self.dims.n_param <= STATS_TPB
            var set_zero = self.l2 == Float32(0.0) or slim
            if not set_zero:
                ctx.enqueue_memset(g, Float32(0.0))
                ctx.enqueue_function[tikhonov_reg_grad_kernel](
                    self.slot_reg.unsafe_ptr(), g.unsafe_ptr(), w.unsafe_ptr(),
                    Int32(self.dims.n_weights), self.l2,
                    grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
                )
            self.enqueue_fused(
                ctx, w, g, set_zero,
                xp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                drt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                step0, ls_dec, True,
            )
            comptime if QN_FAST_SLIM:
                if slim:
                    self.enqueue_slim_epilogue(ctx, w, g, 0)
            if not slim:
                self.enqueue_grad_size(ctx, g)
            read_scalars(ctx, self.slots, self.stage, QNF_SLOTS)
            var loss_host = self.stage.unsafe_ptr().unsafe_load(0)
            self.gnorm_raw = self.stage.unsafe_ptr().unsafe_load(2)
            self.gnorm_at = Int(g.unsafe_ptr())
            if self.l2 == Float32(0.0):
                return loss_host
            var reg_host = self.stage.unsafe_ptr().unsafe_load(1)
            return ftz(loss_host + reg_host)

    def dconv_applies(self) -> Bool:
        """QN_FAST_DCONV serves this objective: the fused pass with batch
        candidates and the slim epilogue both hold it."""
        comptime if QN_FAST_DCONV and not Self.SP:
            return (
                qn_fused_applies(self.dims.D, self.dims.C)
                and not self.weighted
                and self.dims.n_param <= STATS_TPB
            )
        return False

    def enqueue_dconv_eval(
        mut self,
        ctx: DeviceContext,
        mut w: DeviceBuffer[DType.float32],
        mut g: DeviceBuffer[DType.float32],
        mut xp: DeviceBuffer[DType.float32],
        mut drt: DeviceBuffer[DType.float32],
        gate: MutPointer[Float32, MutAnyOrigin],
        need_word: Int,
        ls_dec: Float32,
        batch: Bool,
    ) raises:
        """QN_FAST_DCONV: `evaluate_batch`'s launches (batch: the objective
        and gradient at `w`, the QNF_LS_K - 1 next candidates' objectives
        from `xp`, `drt` at step 1) or `evaluate`'s fused + slim launches
        (not batch: the materialize pass), every one gated on the device
        solver state `gate` (`_dc_skip`), with NO synchronize: slots 0..2
        (and 4.. under batch) stay on the device for `qn_dconv.mojo`'s
        kernels. Never counted in `n_evals` (nothing on this path reads it)."""
        comptime if not QN_FAST_DCONV:
            raise Error("qn: enqueue_dconv_eval is compiled under FAST + Apple (QN_FAST_DCONV) only")
        else:
            var n = self.n_rows
            var d = self.dims.D
            var tiles = qnf_tiles(n)
            var nb = qnf_blocks(n)
            var scale = self.dims.bias_scale
            var normalization = Float32(1.0 / Float64(n))
            var nw = Int32(need_word)
            var step0 = Float32(1.0)
            var xp_p = xp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var drt_p = drt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var outputs = d + 2
            if batch:
                outputs = d + 1 + QNF_LS_K
                if d <= 16:
                    ctx.enqueue_function[qnf_partial_gated_kernel[16, QNF_LS_K]](
                        gate, nw, self.xtdz_ws.unsafe_ptr(), self.x.unsafe_ptr(),
                        self.y.unsafe_ptr(), w.unsafe_ptr(), xp_p, drt_p,
                        Int32(n), Int32(d), Int32(self.loss), scale, normalization,
                        self.loss_words, step0, ls_dec, Int32(tiles),
                        grid_dim=(nb, 1, 1), block_dim=(QNF_TPB, 1, 1),
                    )
                else:
                    ctx.enqueue_function[qnf_partial_gated_kernel[QNF_MAX_D, QNF_LS_K]](
                        gate, nw, self.xtdz_ws.unsafe_ptr(), self.x.unsafe_ptr(),
                        self.y.unsafe_ptr(), w.unsafe_ptr(), xp_p, drt_p,
                        Int32(n), Int32(d), Int32(self.loss), scale, normalization,
                        self.loss_words, step0, ls_dec, Int32(tiles),
                        grid_dim=(nb, 1, 1), block_dim=(QNF_TPB, 1, 1),
                    )
            else:
                if d <= 16:
                    ctx.enqueue_function[qnf_partial_gated_kernel[16, 1]](
                        gate, nw, self.xtdz_ws.unsafe_ptr(), self.x.unsafe_ptr(),
                        self.y.unsafe_ptr(), w.unsafe_ptr(), xp_p, drt_p,
                        Int32(n), Int32(d), Int32(self.loss), scale, normalization,
                        self.loss_words, step0, ls_dec, Int32(tiles),
                        grid_dim=(nb, 1, 1), block_dim=(QNF_TPB, 1, 1),
                    )
                else:
                    ctx.enqueue_function[qnf_partial_gated_kernel[QNF_MAX_D, 1]](
                        gate, nw, self.xtdz_ws.unsafe_ptr(), self.x.unsafe_ptr(),
                        self.y.unsafe_ptr(), w.unsafe_ptr(), xp_p, drt_p,
                        Int32(n), Int32(d), Int32(self.loss), scale, normalization,
                        self.loss_words, step0, ls_dec, Int32(tiles),
                        grid_dim=(nb, 1, 1), block_dim=(QNF_TPB, 1, 1),
                    )
            # set_zero (beta 0): the slim epilogue adds the Tikhonov half
            ctx.enqueue_function[qnf_fold_gated_kernel](
                gate, nw, g.unsafe_ptr(), self.slots.unsafe_ptr(),
                self.xtdz_ws.unsafe_ptr(), xp_p, drt_p,
                Int32(self.dims.n_weights), Int32(d), Int32(tiles), Float32(1.0 / Float64(n)),
                Int32(0), self.dims.bias_ratio(n), self.l2, step0, ls_dec,
                grid_dim=(outputs, 1, 1), block_dim=(STATS_TPB, 1, 1),
            )
            ctx.enqueue_function[qn_slim_epilogue_gated_kernel](
                gate, nw, self.slots.unsafe_ptr(), g.unsafe_ptr(), w.unsafe_ptr(),
                Int32(self.dims.n_weights), Int32(self.dims.n_param),
                self.l2, Int32(self._gnorm_kind()), Int32(0),
                grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
            )

    # Tried 2026-10-08 (MOJOLEARN_QN_IDN_DCONV, run ge123e6f9): IDENTICAL device step-1 Armijo + convergence loop, host polls a state block;
    # NV/AMD logreg istella 1.046/1.053, taxi 1.028/1.066; linearsvc istella 1.008/1.038, taxi 0.946/0.983;
    # linearsvr istella 1.045/1.025, taxi 1.058/1.075; quality same -> neutral/slower, deleted. Code recoverable at main ad7ed2370; row in docs/apple-fast/EXPERIMENTS.md.
    def _fused_multi[G: Int](
        mut self, ctx: DeviceContext, mut w: DeviceBuffer[DType.float32], n: Int, d: Int, tiles: Int
    ) raises:
        """`qn_idn_fused_multi_kernel[G]`'s launch (QN_IDN_FUSED_MULTI)."""
        ctx.enqueue_function[qn_idn_fused_multi_kernel[G]](
            self.xtdz_ws.unsafe_ptr(), self.x.unsafe_ptr(), self.y.unsafe_ptr(),
            w.unsafe_ptr(), self.z.unsafe_ptr(), self.loss_terms.unsafe_ptr(),
            Int32(n), Int32(d), Int32(tiles), Int32(self.loss), self.dims.bias_scale,
            Float32(1.0 / Float64(n)), self.loss_words,
            grid_dim=((tiles + G - 1) // G, 1, 1), block_dim=(QNT_ROWS, 1, 1),
        )

    def enqueue_tiled(
        mut self,
        ctx: DeviceContext,
        mut w: DeviceBuffer[DType.float32],
        mut g: DeviceBuffer[DType.float32],
        set_zero: Bool,
    ) raises:
        """QN_TILED (`C == 1`, IDENTICAL, every GPU): the forward, the loss
        map, then `qnt_partial_kernel` (every row tile's chain of every
        output) and `qnt_fold_kernel` (the tiles' fold, the gradient
        epilogue, the bias mean and the loss into slots[0]). The host column
        walks the same tiles (`glm/host/qn_oracle.mojo`)."""
        var n = self.n_rows
        var d = self.dims.D
        var tiles = qnt_tiles(n)
        var cells = tiles * (d + 2)
        # lane ne2-i-j (N453): a plan of several devices shards the gradient
        # columns (IDENTICAL only; FAST keeps its one-device objective). One
        # device never enters.
        comptime if QN_TILED:
            if not self.dplan.single():
                self._enqueue_tiled_columns(ctx, w, g, set_zero)
                return
        comptime if QN_IDN_FUSED:
            if not self.weighted:
                # lane fam2-linear: the forward, the loss map and the tile
                # partials as one launch (same chains, same bits)
                var launched = False
                comptime if QN_IDN_FUSED_MULTI:
                    # QNI_G tiles a block, QNI_G * (d + 2) <= QNT_ROWS
                    var per = QNT_ROWS // (d + 2)
                    if per >= 8:
                        self._fused_multi[8](ctx, w, n, d, tiles)
                        launched = True
                    elif per >= 4:
                        self._fused_multi[4](ctx, w, n, d, tiles)
                        launched = True
                    elif per >= 2:
                        self._fused_multi[2](ctx, w, n, d, tiles)
                        launched = True
                if not launched:
                    ctx.enqueue_function[qn_idn_fused_kernel](
                        self.xtdz_ws.unsafe_ptr(), self.x.unsafe_ptr(), self.y.unsafe_ptr(),
                        w.unsafe_ptr(), self.z.unsafe_ptr(), self.loss_terms.unsafe_ptr(),
                        Int32(n), Int32(d), Int32(tiles), Int32(self.loss), self.dims.bias_scale,
                        Float32(1.0 / Float64(n)), self.loss_words,
                        grid_dim=(tiles, 1, 1), block_dim=(QNT_ROWS, 1, 1),
                    )
                ctx.enqueue_function[qnt_fold_kernel](
                    g.unsafe_ptr(), self.slots.unsafe_ptr(), self.xtdz_ws.unsafe_ptr(),
                    Int32(d), Int32(tiles), Float32(1.0 / Float64(n)),
                    Int32(0) if set_zero else Int32(1), self.dims.bias_ratio(n),
                    grid_dim=(d + 2, 1, 1), block_dim=(STATS_TPB, 1, 1),
                )
                return
        linear_fwd(ctx, self.z, self.x, w, self.w_weights, n, self.dims)
        self.enqueue_loss_and_dz(
            ctx, self.slots.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False
        )
        ctx.enqueue_function[qnt_partial_kernel](
            self.xtdz_ws.unsafe_ptr(), self.x.unsafe_ptr(), self.z.unsafe_ptr(),
            self.loss_terms.unsafe_ptr(), Int32(n), Int32(d), Int32(tiles),
            grid_dim=((cells + QNT_TPB - 1) // QNT_TPB, 1, 1),
            block_dim=(QNT_TPB, 1, 1),
        )
        ctx.enqueue_function[qnt_fold_kernel](
            g.unsafe_ptr(), self.slots.unsafe_ptr(), self.xtdz_ws.unsafe_ptr(),
            Int32(d), Int32(tiles), Float32(1.0 / Float64(n)),
            Int32(0) if set_zero else Int32(1), self.dims.bias_ratio(n),
            grid_dim=(d + 2, 1, 1), block_dim=(STATS_TPB, 1, 1),
        )

    def _enqueue_tiled_columns(
        mut self,
        ctx: DeviceContext,
        mut w: DeviceBuffer[DType.float32],
        mut g: DeviceBuffer[DType.float32],
        set_zero: Bool,
    ) raises:
        """`enqueue_tiled` over a plan of several devices (lane ne2-i-j,
        plan row N453): the same words in `g` and `slots[0]`.

        The root runs the four-launch forward and loss map (the chains
        QN_IDN_FUSED keeps), so `z` holds dZ and `loss_terms` the row terms.
        The `D` gradient cells go to the column shards (`gradient_columns`:
        `qntm_tiled_into` at C == 1, `qnt_partial_kernel`'s chain for an
        output `o < D` and `qnt_fold_kernel`'s fold), then
        `gemm_epilogue_kernel` applies `qnt_fold_kernel`'s epilogue
        (`ftz(alpha * s)`, `+ g` rounded when `set_zero` is False) with the
        same `alpha`. The two row sums stay on the root: `qnt_partial_kernel`
        and `qnt_fold_kernel` with `d_in = 0` run exactly their outputs `D`
        (the dZ sum: the bias mean into `g[D]`) and `D + 1` (the loss into
        `slots[0]`), with `g` offset by `D`; neither chain reads X or `D`."""
        var n = self.n_rows
        var d = self.dims.D
        var tiles = qnt_tiles(n)
        var alpha = Float32(1.0 / Float64(n))
        linear_fwd(ctx, self.z, self.x, w, self.w_weights, n, self.dims)
        self.enqueue_loss_and_dz(
            ctx, self.slots.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False
        )
        # synchronous: the shards read the dZ the loss map just wrote
        _ = gradient_columns(self.dplan, ctx, self.xtdz, self.x, self.z, n, d, 1, self.column_shards)
        var sums = tiles * 2
        ctx.enqueue_function[qnt_partial_kernel](
            self.xtdz_ws.unsafe_ptr(), self.x.unsafe_ptr(), self.z.unsafe_ptr(),
            self.loss_terms.unsafe_ptr(), Int32(n), Int32(0), Int32(tiles),
            grid_dim=((sums + QNT_TPB - 1) // QNT_TPB, 1, 1),
            block_dim=(QNT_TPB, 1, 1),
        )
        ctx.enqueue_function[qnt_fold_kernel](
            (g.unsafe_ptr().unsafe_offset(d)).unsafe_origin_cast[MutAnyOrigin](),
            self.slots.unsafe_ptr(), self.xtdz_ws.unsafe_ptr(),
            Int32(0), Int32(tiles), alpha,
            Int32(0) if set_zero else Int32(1), self.dims.bias_ratio(n),
            grid_dim=(2, 1, 1), block_dim=(STATS_TPB, 1, 1),
        )
        ctx.enqueue_function[gemm_epilogue_kernel](
            g.unsafe_ptr(), self.xtdz.unsafe_ptr(), Int32(d), alpha,
            Int32(0) if set_zero else Int32(1),
            grid_dim=((d + VEC_ELEM_TPB - 1) // VEC_ELEM_TPB, 1, 1),
            block_dim=(VEC_ELEM_TPB, 1, 1),
        )

    def enqueue_blocks(
        mut self,
        ctx: DeviceContext,
        mut w: DeviceBuffer[DType.float32],
        mut g: DeviceBuffer[DType.float32],
        set_zero: Bool,
    ) raises:
        """QN_FAST_BLOCKS: the forward, the loss and the backward of one
        evaluation as `qn_block_eval_kernel` and `qn_block_fold_kernel`
        (the loss into slots[0], the gradient into `g`)."""
        var n = self.n_rows
        var d = self.dims.D
        var nb = (n + QNB_ROWS - 1) // QNB_ROWS
        var ratio = Float32(1.0 / Float64(n))
        ctx.enqueue_function[qn_block_eval_kernel](
            self.x.unsafe_ptr(), self.y.unsafe_ptr(), w.unsafe_ptr(),
            self.z.unsafe_ptr(), self.loss_terms.unsafe_ptr(),
            self.xtdz_ws.unsafe_ptr(),
            Int32(n), Int32(d), Int32(self.loss), self.dims.bias_scale, ratio, self.loss_words,
            grid_dim=(nb, 1, 1), block_dim=(QNB_TPB, 1, 1),
        )
        ctx.enqueue_function[qn_block_fold_kernel](
            g.unsafe_ptr(), self.slots.unsafe_ptr(), self.xtdz_ws.unsafe_ptr(),
            Int32(nb), Int32(d), ratio,
            Int32(0) if set_zero else Int32(1), self.dims.bias_ratio(n),
            grid_dim=(1, 1, 1), block_dim=(QNB_TPB, 1, 1),
        )

    def _gnorm_kind(self) -> Int:
        """1: `squaredNorm * 0.5`; 2: `nrm1`; 0: `nrmMax` (see `grad_norm`)."""
        if (
            self.loss == QN_LOSS_SQUARED
            or self.loss == QN_LOSS_SVC_L2
            or self.loss == QN_LOSS_SVR_L2
        ):
            return 1
        if (
            self.loss == QN_LOSS_ABS
            or self.loss == QN_LOSS_SVC_L1
            or self.loss == QN_LOSS_SVR_L1
        ):
            return 2
        return 0

    def enqueue_grad_size(mut self, ctx: DeviceContext, mut g: DeviceBuffer[DType.float32]) raises:
        """The loss's reduction of `g` (`_gnorm_kind`) into word 2 of `slots`, ENQUEUED."""
        var kind = self._gnorm_kind()
        var np = Int32(self.dims.n_param)
        if kind == 1:
            ctx.enqueue_function[dot_self_kernel](  # small-launch(n: parameter count n_param): the coefficient vector, never rows
                self.slot_norm.unsafe_ptr(), g.unsafe_ptr(), np,
                grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
            )
        elif kind == 2:
            ctx.enqueue_function[nrm1_kernel](  # small-launch(n: parameter count n_param): the coefficient vector, never rows
                self.slot_norm.unsafe_ptr(), g.unsafe_ptr(), np,
                grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[nrm_max_kernel](  # small-launch(n: parameter count n_param): the coefficient vector, never rows
                self.slot_norm.unsafe_ptr(), g.unsafe_ptr(), np,
                grid_dim=(1, 1, 1), block_dim=(STATS_TPB, 1, 1),
            )

    def grad_norm(
        mut self, ctx: DeviceContext, mut g: DeviceBuffer[DType.float32]
    ) raises -> Float32:
        """`GLMWithData::gradNorm` -> the loss's `gradNorm`: `nrmMax` for
        `LogisticLoss` and `Softmax`; `squaredNorm * 0.5` for `SquaredLoss`,
        `SVCL2Loss`, `SVRL2Loss`; `nrm1` for `AbsLoss`, `SVCL1Loss`,
        `SVRL1Loss` (`glm_linear.cuh`, `glm_svm.cuh`, `glm_softmax.cuh`).
        The `* 0.5` is a host `T * double` narrowed back: exact.

        lane/linear-apple: when `g` is the gradient the last `evaluate`
        left (nothing writes it between that call and this one in either
        solver), its reduction already came home with the loss; the host
        `* 0.5` is applied to it here exactly as below. So did the l1
        solver's pseudo-gradient's (`owlqn_objective`). Any other `g` is
        reduced into the same word and read through the same `stage`: no
        buffer a call."""
        if self.gnorm_at == 0 or self.gnorm_at != Int(g.unsafe_ptr()):
            self.enqueue_grad_size(ctx, g)
            read_scalars(ctx, self.slots, self.stage, len(self.slots))
            self.gnorm_raw = self.stage.unsafe_ptr().unsafe_load(2)
        self.gnorm_at = 0
        if self._gnorm_kind() == 1:
            return self.gnorm_raw * Float32(0.5)
        return self.gnorm_raw
