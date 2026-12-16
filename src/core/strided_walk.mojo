# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The strided per-thread walk of the pinned one-block folds, with its loads
issued ahead (lane apple-identical-steps, 2026-09-26).

WHAT. Every pinned fold of the `sum_terms_kernel` / `mean_kernel` /
`xty_kernel` family gives thread `tid` the elements `tid, tid + TPB,
tid + 2 TPB, ...` and folds them into ONE accumulator in ascending order,
then hands the per-thread partials to `pinned_block_sum`. That chain is the
contract: it fixes every rounding. What it does not fix is WHEN the loads
are issued. Written as `while i < n: acc = f(acc, v[i]); i += TPB`, the
Metal compiler issues one load, waits for it, folds, and only then issues
the next, so a 256-thread block keeps ~8 cache lines in flight and a 4M-row
fold runs at ~2 GB/s (measured on the M4: `sum_terms` over 4,000,000 floats
8.26 ms, `xty` 4,000,000 x 11 10.96 ms).

HOW. `UNROLL` loads are read into registers first, then folded into the
accumulator one after another, in the same order, with the same function,
as the plain loop would. The loads carry no dependence on the accumulator,
so they can all be in flight at once; the fold is the same chain of
roundings. The tail (`n` not a multiple of `UNROLL * TPB` past `tid`) is the
plain loop. So the bits are the bits of the plain loop on every input, by
construction, and the identity hashes in `bench/apple_identical_steps_main
.mojo` are the evidence.

WHERE. Apple, IDENTICAL only, like every other Apple-scheduling choice: the
NVIDIA, AMD and CPU columns compile the unchanged loop.
"""

from core.accelerator_target import TARGET_HAS_AMD_GPU, TARGET_HAS_APPLE_GPU, TARGET_HAS_NVIDIA_GPU

from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_FAST,
    NUMERIC_IDENTICAL,
    ftz,
    identical_mul_add,
)


#: EVERY GPU since lane/gap-classical-nv (2026-10-02), the name kept for
#: its call sites: NVIDIA and AMD ran `xty_kernel` (one block per column, a
#: SIMD group reading one column at a stride of D floats, X re-read once per
#: column: LinearSVC's gradient, Ridge's U^T b, lstsq) and the one-load-at-a-
#: time single-block loss sums. Only which thread runs a chain and when its
#: loads issue move; the adds and the fold are the same, so no bit moves.
# TOMBSTONE: MOJOLEARN_APPLE_STEP_UNROLL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 853900db5b.
# Restore: git apply experiments/removed/MOJOLEARN_APPLE_STEP_UNROLL_OFF.patch; record in docs/TOMBSTONES.md.
comptime APPLE_IDENTICAL_STEP_UNROLL = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL

#: FAST on Apple (lane/linear-apple2): the same unrolled walks. A walk's
#: adds are the plain loop's, in its order (only the loads move ahead), so
#: FAST's words do not move either. Only the call sites that name it opt in
#: (glm/impl/qn's loss sums and bias means).
# TOMBSTONE: MOJOLEARN_APPLE_FAST_STEP_UNROLL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at c34327db85.
# Restore: git apply experiments/removed/MOJOLEARN_APPLE_FAST_STEP_UNROLL_OFF.patch; record in docs/TOMBSTONES.md.
comptime APPLE_FAST_STEP_UNROLL = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU

#: IDENTICAL on NVIDIA and AMD (lane/gap-linear-nv, 2026-10-02): the same
#: unrolled walks, the row-coalesced `X^T dZ` (`core/xtdz_coalesced.mojo`)
#: in the QN objective, and the shared-memory-staged one-thread-per-row
#: `gemv_n` (`core/gemm.mojo::pinned_gemv_n_tiled_kernel`). Every one keeps
#: its chain and fold, so the words are main's; only the loads move. The
#: host column compiles none of it, so the device-vs-host ID check compares
#: the new kernels against the old ones.
# TOMBSTONE: MOJOLEARN_NV_AMD_STEPS_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at d1fe4369a6.
# Restore: git apply experiments/removed/MOJOLEARN_NV_AMD_STEPS_OFF.patch; record in docs/TOMBSTONES.md.
comptime NV_AMD_IDENTICAL_STEPS = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    and (TARGET_HAS_NVIDIA_GPU or TARGET_HAS_AMD_GPU)
)

comptime STRIDED_UNROLL = 32


@always_inline
def strided_ftz_sum[
    stride: Int
](
    v: MutPointer[Float32, MutAnyOrigin],
    row: Int,
    off: Int,
    n: Int,
    start: Int,
    acc_in: Float32,
) -> Float32:
    """`acc = ftz(acc + v[i * row + off])` for `i = start, start + stride,
    ... < n`."""
    comptime U = STRIDED_UNROLL
    var acc = acc_in
    var i = start
    while i + (U - 1) * stride < n:
        var t = Array[Float32, U](fill=Float32(0.0))
        comptime for u in range(U):
            t[u] = v.unsafe_load((i + u * stride) * row + off)
        comptime for u in range(U):
            acc = ftz(acc + t[u])
        i += U * stride
    while i < n:
        acc = ftz(acc + v.unsafe_load(i * row + off))
        i += stride
    return acc


@always_inline
def strided_mul_add[
    stride: Int
](
    x: MutPointer[Float32, MutAnyOrigin],
    x_row: Int,
    x_off: Int,
    y: MutPointer[Float32, MutAnyOrigin],
    y_row: Int,
    y_off: Int,
    n: Int,
    start: Int,
) -> Float32:
    """`acc = identical_mul_add(x[r * x_row + x_off], y[r * y_row + y_off],
    acc)` for `r = start, start + stride, ... < n`, from `acc = 0.0`."""
    comptime U = STRIDED_UNROLL
    var acc = Float32(0.0)
    var r = start
    while r + (U - 1) * stride < n:
        var a = Array[Float32, U](fill=Float32(0.0))
        var b = Array[Float32, U](fill=Float32(0.0))
        comptime for u in range(U):
            a[u] = x.unsafe_load((r + u * stride) * x_row + x_off)
            b[u] = y.unsafe_load((r + u * stride) * y_row + y_off)
        comptime for u in range(U):
            acc = identical_mul_add(a[u], b[u], acc)
        r += U * stride
    while r < n:
        acc = identical_mul_add(
            x.unsafe_load(r * x_row + x_off), y.unsafe_load(r * y_row + y_off), acc
        )
        r += stride
    return acc
