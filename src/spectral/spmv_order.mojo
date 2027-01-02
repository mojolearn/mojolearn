# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Lanczos matvec's fold order (lane fam2-cluster, 2026-10-04).

Row `r` of `u = A x` folds in SPMV_LANES fixed lanes and one fixed tree:
lane `l` takes the row's entries `lo + l, lo + l + SPMV_LANES, ...` (the
canonical ascending-column order, strided), `acc = ftz(fma(val, x[col],
acc))` from `+0.0`; the lane sums then combine pairwise, `part[l] =
ftz(part[l] + part[l + w])` for `w = SPMV_LANES / 2, ..., 1`, and `part[0]`
is the row. The order is a function of the row's entries alone (no launch
shape, no warp width), so the device (`spmv_kernels.mojo::id_spmv_lanes_kernel`,
one thread a lane) and the host column (`spmv_row` below)
write the same words on every vendor. The chain it replaces was one thread
walking the whole row (thousands of terms on a kNN graph at k = n / 10).
The device and the host column both read this constant.
"""

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_mul_add
from core.d64_words import dadd, dfma

comptime SPMV_LANES = 32

# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-13-cluster (non-owner; owner expdel2-37-series); code recoverable at c089be9c4a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-13-cluster.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_SPMV_LANES_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at 4f4208e8d5.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_SPMV_LANES_OFF.patch; record in docs/TOMBSTONES.md.
comptime IDN_SPMV_LANES = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL


# THE WORD W of a row (lane S10d): float32, or a binary64 in 64 bits (core/d64_words.mojo), whose sums have the same order.


@always_inline
def spmv_term[W: DType](v: Scalar[W], x: Scalar[W], acc: Scalar[W]) -> Scalar[W]:
    """One entry of a row's chain: a fused multiply-add, flushed in float32."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dfma(rebind[UInt64](v), rebind[UInt64](x), rebind[UInt64](acc)))
    else:
        return rebind[Scalar[W]](ftz(identical_mul_add(rebind[Float32](v), rebind[Float32](x), rebind[Float32](acc))))


@always_inline
def spmv_join[W: DType](a: Scalar[W], b: Scalar[W]) -> Scalar[W]:
    """Two lanes' sums in one."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dadd(rebind[UInt64](a), rebind[UInt64](b)))
    else:
        return rebind[Scalar[W]](ftz(rebind[Float32](a) + rebind[Float32](b)))


@always_inline
def spmv_row[W: DType, //](offsets: MutPointer[Int32, MutAnyOrigin], cols: MutPointer[Int32, MutAnyOrigin],
                           vals: MutPointer[Scalar[W], MutAnyOrigin], x: MutPointer[Scalar[W], MutAnyOrigin], r: Int) -> Scalar[W]:
    """One row of A x by one thread, in the device kernels' order (spectral/spmv_kernels.mojo): the strided lanes and their
    pairwise tree, or in `fast` the ascending chain. The host column's row (moved from spectral/host/lobpcg_host.mojo, lane
    w1188)."""
    var lo = Int(offsets[unsafe_offset=r])
    var hi = Int(offsets[unsafe_offset=r + 1])
    comptime if IDN_SPMV_LANES:
        var part = SIMD[W, SPMV_LANES](0)
        for l in range(SPMV_LANES):  # the lanes (fixed count)
            var acc = Scalar[W](0)
            var j = lo + l
            while j < hi:  # native data loop (one lane of the row's entries)
                acc = spmv_term[W](vals[unsafe_offset=j], x[unsafe_offset=Int(cols[unsafe_offset=j])], acc)
                j += SPMV_LANES
            part[l] = acc
        var w = SPMV_LANES // 2
        while w >= 1:  # the fixed pairwise tree
            for l in range(w):
                part[l] = spmv_join[W](part[l], part[l + w])
            w = w // 2
        return part[0]
    else:
        var acc = Scalar[W](0)
        for j in range(lo, hi):  # native data loop (the row's entries)
            acc = spmv_term[W](vals[unsafe_offset=j], x[unsafe_offset=Int(cols[unsafe_offset=j])], acc)
        return acc


#: lane fix-c1-cluster (2026-10-04, audit B10): the Laplacian's degree fold
#: (`laplacian.mojo::degree_kernel`, DEVIATION 776) in the same lanes and
#: tree as the matvec: row `r`'s lane `l` sums the entries `lo + l, lo + l +
#: SPMV_LANES, ...` ascending, `acc = ftz(acc + val)` from `+0.0`, then
#: `part[l] = ftz(part[l] + part[l + w])` for `w = SPMV_LANES / 2, ..., 1`.
#: It replaces one thread walking the whole row. BITS: a weighted
#: precomputed graph's degrees move (the kNN graph's 0.5 / 1 values sum the
#: same in any order); the device (`degree_lanes_kernel`) and the host column
#: (`spectral_oracle.mojo::host_laplacian`) both read this constant.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-13-cluster (non-owner; owner expdel2-37-series); code recoverable at c089be9c4a.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-13-cluster.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_LAP_DEGREE_LANES_OFF (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-13-cluster; code recoverable at 1cc466b0db.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_LAP_DEGREE_LANES_OFF.patch; record in docs/TOMBSTONES.md.
comptime IDN_LAP_DEGREE_LANES = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL


@always_inline
def degree_strided_sum[dt: DType, SKIP: Bool = False](
    vals: MutPointer[Scalar[dt], MutAnyOrigin], start: Int, hi: Int, step: Int, skip: Int = -1
) -> Scalar[dt]:
    """The Laplacian degree's flushed sum from `+0.0` over vals[start], vals[start + step], ... below `hi`: the whole
    row's ascending chain at step 1 (spectral/impl/sparse/linalg/detail/laplacian.mojo `degree_kernel`), one lane's
    strided part at step SPMV_LANES (its lanes kernel). One body for those kernels and the host column
    (spectral/host/spectral_oracle.mojo); float32 flushes every add, float64 (host only) does not. `SKIP` (lane
    w530-t7 audit; a compile-time choice, so the other callers' loop is unchanged): vals[skip] reads as zero, the
    diagonal of a dense column left out of its degree (scikit-learn's and SciPy's `fill_diagonal(m, 0)`).
    """
    var acc = Scalar[dt](0)
    var j = start
    while j < hi:  # one row's (or one lane's) entries
        var x = vals.unsafe_load(j)
        comptime if SKIP:
            if j == skip:
                x = Scalar[dt](0)
        comptime if dt == DType.float32:
            # lane w530-t7: the operand flushed too (Metal flushes a subnormal operand of an add; the CPU and the
            # other GPUs do not), so a subnormal weight reads the same on every column
            acc = rebind[Scalar[dt]](ftz(rebind[Float32](acc) + ftz(rebind[Float32](x))))
        else:
            acc = acc + x
        j += step
    return acc
