# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""lane/apple-fast-gap-cls1 (2026-10-03): FAST + Apple build-time candidates
for the M3 FAST board rows where we trailed the best opponent
(bayesian-ridge, ard, ridge-clf taxi). Every switch is the FAST + Apple
default since the M3 A/B (n=1, quality identical: bayesian-ridge taxi
102 -> 15.3 ms with all three BAYES switches, ard taxi 14.4 -> 8.3 ms with
all three ARD switches, ridge-clf taxi 120 -> 19.0 ms with CODES), and
compiles to nothing on IDENTICAL. Notes:
docs/apple-fast/notes/gap-cls1.md@d1c4050591.

  * MOJOLEARN_BAYES_FAST_CLS1_STATS: BayesianRidge's means, Gram and X'y
    from the shared grid Gram (x_linear/fast_gram.mojo) in place of the
    one-block moments tile and `bayes_xty_kernel` (one thread a column over
    every row).
  * MOJOLEARN_BAYES_FAST_CLS1_PARTS / MOJOLEARN_ARD_FAST_CLS1_PARTS: the
    FOLD_BLOCK row-block partials (target sum, target variance, the
    iteration's squared residuals) a whole block per row block (strided
    loads, a shared-memory tree) in place of ONE thread walking 4,096 rows.
  * MOJOLEARN_BAYES_FAST_CLS1_BATCH: the guarded BayesianRidge iterations
    queued C1_BATCH at a time: the row pass and the step read the
    stop / trust words on the device, one witness check and one state read
    per batch instead of two synchronizations per iteration.
  * MOJOLEARN_ARD_FAST_CLS1_BATCH: ARD's iterations already no-op after the
    stop word; the witness check (a synchronize) now runs once per AG_BATCH
    iterations instead of every iteration.
  * MOJOLEARN_ARD_FAST_CLS1_STATS: ARD's moments of [X | y] from the shared
    grid Gram instead of the one-block moments tile.
  * MOJOLEARN_RIDGE_FAST_CLS1_CODES: RidgeClassifier hands the int32 class
    codes; the +-1 targets are built on the device (`c1_codes_targets_kernel`)
    instead of two Python list passes over every row.

FAST promises quality, not bits: the block trees are pairwise sums.
"""
from core.classical_fast_nvamd import CF_C1_FAST_APPLE
from max.gpu import block_idx, thread_idx
from std.memory import stack_allocation
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from x_decomp.ops import FP, IP, ld, st, ldi, i2f, c1_code_targets_row
from x_linear.tops import fold_parts, fold_blocks, FOLD_BLOCK
from x_linear.witness import witness_end

# lane fast-2-classical (2026-12-02): `or CF_C1_FAST_APPLE` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime C1_FAST_APPLE = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_C1_FAST_APPLE

# TOMBSTONE: MOJOLEARN_BAYES_FAST_CLS1_STATS_OFF (old path of a decided A/B, EXP:269 KEPT 9decae29f: bayesian-ridge taxi 99 -> 21.6 ms) deleted 2026-12-30 by lane/w1140; code recoverable at 817c7d385c.
# Restore: git apply experiments/removed/MOJOLEARN_BAYES_FAST_CLS1_STATS_OFF.patch; record in docs/TOMBSTONES.md.
comptime BAYES_CLS1_STATS = C1_FAST_APPLE
# TOMBSTONE: MOJOLEARN_BAYES_FAST_CLS1_PARTS_OFF (old path, superseded by the measured FAST+Apple default) deleted 2026-11-15 by lane/expdel-03-linear; code recoverable at 3cadf0f84b.
# Restore: git apply experiments/removed/MOJOLEARN_BAYES_FAST_CLS1_PARTS_OFF.patch; record in docs/TOMBSTONES.md.
comptime BAYES_CLS1_PARTS = C1_FAST_APPLE
# TOMBSTONE: MOJOLEARN_BAYES_FAST_CLS1_BATCH_OFF (old path, superseded by the measured FAST+Apple default) deleted 2026-11-15 by lane/expdel-03-linear; code recoverable at 9a688a11e2.
# Restore: git apply experiments/removed/MOJOLEARN_BAYES_FAST_CLS1_BATCH_OFF.patch; record in docs/TOMBSTONES.md.
comptime BAYES_CLS1_BATCH = C1_FAST_APPLE
# TOMBSTONE: MOJOLEARN_ARD_FAST_CLS1_STATS_OFF (old path of a decided A/B, EXP:265 KEPT 9decae29f: ard taxi 19.4 -> 13.6 ms) deleted 2026-12-30 by lane/w1140; code recoverable at 817c7d385c.
# Restore: git apply experiments/removed/MOJOLEARN_ARD_FAST_CLS1_STATS_OFF.patch; record in docs/TOMBSTONES.md.
comptime ARD_CLS1_STATS = C1_FAST_APPLE
# TOMBSTONE: MOJOLEARN_ARD_FAST_CLS1_PARTS_OFF (old path, superseded by the measured FAST+Apple default) deleted 2026-11-15 by lane/expdel-03-linear; code recoverable at a656258c20.
# Restore: git apply experiments/removed/MOJOLEARN_ARD_FAST_CLS1_PARTS_OFF.patch; record in docs/TOMBSTONES.md.
comptime ARD_CLS1_PARTS = C1_FAST_APPLE
# TOMBSTONE: MOJOLEARN_ARD_FAST_CLS1_BATCH_OFF (old path, superseded by the measured FAST+Apple default) deleted 2026-11-15 by lane/expdel-03-linear; code recoverable at d30f8b724f.
# Restore: git apply experiments/removed/MOJOLEARN_ARD_FAST_CLS1_BATCH_OFF.patch; record in docs/TOMBSTONES.md.
comptime ARD_CLS1_BATCH = C1_FAST_APPLE
# TOMBSTONE: MOJOLEARN_RIDGE_FAST_CLS1_CODES_OFF (old path, superseded by the measured FAST+Apple default) deleted 2026-11-15 by lane/expdel-03-linear; code recoverable at cb5f47564f.
# Restore: git apply experiments/removed/MOJOLEARN_RIDGE_FAST_CLS1_CODES_OFF.patch; record in docs/TOMBSTONES.md.
comptime RIDGE_CLS1_CODES = C1_FAST_APPLE

comptime C1_TPB = 256
comptime C1_LOG_TPB = 8
comptime C1_BATCH = 8
"""BayesianRidge iterations queued per witness check (BAYES_CLS1_BATCH)."""
comptime C1_BAYES_STATE = 16
"""State words the batched BayesianRidge loop reads (8: the iteration count)."""


# TOMBSTONE: x_linear_glm_ydom, x_linear_cls1_flags (dead native entries: constant / switch-word probes nothing reads) deleted 2026-10-26 by 44fc3b5bb; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_linear.patch


@always_inline
def _block_sum(v: Float32) -> Float32:
    """The block's sum of v (every thread calls it; C1_TPB threads)."""
    var sh = stack_allocation[C1_TPB, Scalar[DType.float32], address_space=AddressSpace.SHARED]()
    var tid = Int(thread_idx.x)
    sh[unsafe_offset=tid] = v
    barrier()
    comptime for lv in range(C1_LOG_TPB):
        comptime h = C1_TPB >> (lv + 1)
        if tid < h:
            sh[unsafe_offset=tid] = sh[unsafe_offset=tid] + sh[unsafe_offset=tid + h]
        barrier()
    var r = sh[unsafe_offset=0]
    barrier()
    return r


@always_inline
def _gate(state: FP, done_w: Int32, need_w: Int32, need_nz: Int32) -> Bool:
    """done_w < 0: always live; else live while state[done_w] == 0 and
    (state[need_w] != 0) == (need_nz != 0)."""
    if Int(done_w) < 0:
        return True
    if ld(state, Int(done_w)) != Float32(0):
        return False
    return (ld(state, Int(need_w)) != Float32(0)) == (need_nz != 0)


def c1_sq_parts_kernel(rows: FP, n: Int32, state: FP, done_w: Int32, need_w: Int32, need_nz: Int32,
                       parts: FP, wf: IP, woff: Int32, nonce: Int32):
    """Block b: sum of rows[i]^2 over row block b (FOLD_BLOCK rows), gated."""
    var nn = Int(n)
    var b = Int(block_idx.x)
    if b < fold_blocks(nn) and _gate(state, done_w, need_w, need_nz):
        var lo = b * FOLD_BLOCK
        var cnt = min(FOLD_BLOCK, nn - lo)
        var acc = Float32(0)
        var i = Int(thread_idx.x)
        while i < cnt:
            var r = ld(rows, lo + i)
            acc += r * r
            i += C1_TPB
        var s = _block_sum(acc)
        if Int(thread_idx.x) == 0:
            st(parts, b, s)
    witness_end(wf, woff, nonce)


def c1_sum_parts_kernel(y: FP, n: Int32, parts: FP, state: FP, wsum_w: Int32, wf: IP, woff: Int32, nonce: Int32):
    """Block b: sum of y over row block b; block 0 thread 0 also writes n
    into state[wsum_w] when wsum_w >= 0."""
    var nn = Int(n)
    var b = Int(block_idx.x)
    if b < fold_blocks(nn):
        var lo = b * FOLD_BLOCK
        var cnt = min(FOLD_BLOCK, nn - lo)
        var acc = Float32(0)
        var i = Int(thread_idx.x)
        while i < cnt:
            acc += ld(y, lo + i)
            i += C1_TPB
        var s = _block_sum(acc)
        if Int(thread_idx.x) == 0:
            st(parts, b, s)
            if b == 0 and Int(wsum_w) >= 0:
                st(state, Int(wsum_w), i2f(nn))
    witness_end(wf, woff, nonce)


def c1_dev_parts_kernel(y: FP, n: Int32, yparts: FP, vparts: FP, wf: IP, woff: Int32, nonce: Int32):
    """Block b: sum of (y_i - m)^2 over row block b, m the mean from yparts."""
    var nn = Int(n)
    var nb = fold_blocks(nn)
    var b = Int(block_idx.x)
    if b < nb:
        var m = fold_parts(yparts, 0, nb) / i2f(nn)
        var lo = b * FOLD_BLOCK
        var cnt = min(FOLD_BLOCK, nn - lo)
        var acc = Float32(0)
        var i = Int(thread_idx.x)
        while i < cnt:
            var r = ld(y, lo + i) - m
            acc += r * r
            i += C1_TPB
        var s = _block_sum(acc)
        if Int(thread_idx.x) == 0:
            st(vparts, b, s)
    witness_end(wf, woff, nonce)


def c1_codes_targets_kernel(codes: IP, n: Int32, t_n: Int32, dst: FP):
    """Row i: the +-1 targets of class code codes[i] (int32): T == 1, +1 for code 1; else +1 in column code."""
    var i = Int(block_idx.x) * C1_TPB + Int(thread_idx.x)
    var tn = Int(t_n)
    if i < Int(n):
        c1_code_targets_row(codes, i, tn, dst)
# TOMBSTONE: MOJOLEARN_RIDGE_FAST_CLS1_PREDICT (DROPPED-noise) deleted 2026-10-03 by 9decae29f; code recoverable at 9decae29f^.
# Restore: git apply experiments/removed/MOJOLEARN_RIDGE_FAST_CLS1_PREDICT.patch; record in docs/TOMBSTONES.md.
