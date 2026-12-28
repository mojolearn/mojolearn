# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Write one feature's bins into the packed compressed index.

Reference: `WriteCompressedIndexImpl`,
`catboost/cuda/gpu_data/kernel/binarize.cu` (CatBoost `54a8143a`).

**This is the kernel that creates the read-density advantage.** Everything
downstream reads `cindex[feature.Offset + row]` and extracts its feature by
shift and mask, so one 4-byte load serves 32 binary features, 8 half-byte
features or 4 one-byte features. Without this the packing is arithmetic in
`grid_policy` that nothing acts on.

The reference kernel:

    cindex += feature.Offset;
    ui32 i = blockIdx.x * blockDim.x + threadIdx.x;
    while (i < docCount) {
        const ui32 bin = (((ui32)bins[i]) & feature.Mask) << feature.Shift;
        cindex[i] = cindex[i] | bin;
        i += blockDim.x * gridDim.x;
    }

Note the OR, not a store. Features sharing a `UInt32` are written one at a
time by separate launches, each contributing its own bit field, so the
destination must already be ZERO before the first feature of a group writes.
That is a precondition on the caller and it is easy to get wrong: a reused
buffer that is not cleared produces bins that are the OR of two datasets,
silently, with no bounds error to catch it.

**Their multi-feature variant uses `atomicOr`** (`binarize.cu:93`) when
several features are written concurrently into the same word. Metal HAS
integer atomics, so unlike the float `atomicAdd` in the histogram flush, that
one implements directly if we ever need it. Recorded because it is the one place
CatBoost's atomics are portable to us and it would be easy to assume
otherwise.
"""

from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from std.memory import stack_allocation
from gbdt.exact_compare import exact_f32_gt  # one body: the fit, predict and importance quantizers
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier


#: `binarize.cu:26`.
comptime WRITE_BLOCK_SIZE = 256


def write_compressed_index_kernel(
    feature_offset: Int32,
    feature_mask: UInt32,
    feature_shift: UInt32,
    bins: MutPointer[UInt8, MutAnyOrigin],
    doc_count: Int32,
    cindex: MutPointer[UInt32, MutAnyOrigin],
):
    """`WriteCompressedIndexImpl`, copied.

    One feature, every row, OR-ed into the word this feature shares with its
    group. `feature_offset` is in UInt32 units and selects the group's column
    of the compressed index.

    DEVIATION: their `TCFeature` is a struct passed by value; Mojo kernel
    parameters are scalars and pointers, so the three fields it reads are
    passed separately. Same values, same arithmetic.
    """
    var n = Int(doc_count)
    var base = Int(feature_offset)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(block_dim.x) * Int(grid_dim.x)
    while i < n:
        var bin = (UInt32(bins.unsafe_load(i)) & feature_mask) << feature_shift
        cindex.unsafe_store(base + i, cindex.unsafe_load(base + i) | bin)
        i += stride


#: `BinarizeFloatFeature`'s launch shape (`binarize.cu:245-246`).
# G05: a 512-thread group stages the same at-most-256 borders while
# halving group occupancy pressure. Eight rows/lane and comparisons stay.
# Uncompiled/unverified/unmeasured; A/B uses the same quantization route.
# TOMBSTONE: MOJOLEARN_AFT_G05 (DELETE-EXPERIMENT, never-run Apple FAST programme card, rule g) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at a2d4deb701.
# Restore: git apply experiments/removed/MOJOLEARN_AFT_G05.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_AFCL_T03 (DELETE-EXPERIMENT, never-run Apple FAST classical card, rule g; non-owner) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 10b9a4c50c.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_T03.expdel2-42-trees.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_AFT_G05 (never-run Apple FAST programme card; restored 2026-11-15 as a paused programme, `fast` active again) deleted again 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFT_G05.purge-trees.patch
# TOMBSTONE: MOJOLEARN_AFCL_T03 (never-run Apple FAST programme card; restored 2026-11-15 as a paused programme, `fast` active again) deleted again 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFCL_T03.purge-trees.patch
comptime BINARIZE_BLOCK_SIZE = 1024
comptime BINARIZE_DOCS_PER_THREAD = 8


def binarize_float_feature_kernel(
    feature_offset: Int32,
    feature_mask: UInt32,
    feature_shift: UInt32,
    values: MutPointer[Float32, MutAnyOrigin],
    doc_count: Int32,
    borders: MutPointer[Float32, MutAnyOrigin],
    dst: MutPointer[UInt32, MutAnyOrigin],
):
    """`BinarizeFloatFeatureImpl<false, 1024, 8>`, copied (`binarize.cu:37`).

    Raw float values -> this feature's bin, OR-ed into the packed
    compressed index, which is the quantization CatBoost's own predict
    performs internally on raw input. The BORDERS BUFFER LAYOUT IS THEIRS:
    `borders[0]` holds the border COUNT as a float, `borders[1..count]`
    hold the border values, sorted ascending. The bin is the count of
    borders the value EXCEEDS (`featureValues[j] > borderValue`,
    `binarize.cu:77`), which is exactly `numpy.searchsorted(side='left')`
    -- the rule `tools/interleaved_prep.py` binned with, so a CPU-binned
    fixture and this kernel agree bin for bin.

    The `<false>` (non-atomic) arm: features are written one launch at a
    time, as `write_compressed_index_kernel` writes them, so the plain
    read-OR-store cannot race. Their `<true>` arm exists for concurrent
    features and Metal's integer `atomicOr` could carry it if ever needed.
    The `gatherIndex` argument of theirs is null on this path and is not
    carried. DEVIATION (same as `write_compressed_index_kernel`): their
    by-value `TCFeature` arrives as three scalar parameters.
    """
    var n = Int(doc_count)
    var base = Int(feature_offset)
    var tid = Int(thread_idx.x)
    var i = Int(block_idx.x) * BINARIZE_BLOCK_SIZE * BINARIZE_DOCS_PER_THREAD + tid

    # `__shared__ float sharedBorders[256]`: slot 0 broadcasts the count,
    # then the borders themselves replace it, exactly their two-step load.
    var shared_borders = stack_allocation[
        256,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    shared_borders[unsafe_offset=0] = borders.unsafe_load(0)
    barrier()
    var borders_count = Int(shared_borders[unsafe_offset=0])
    barrier()
    if tid < borders_count:
        shared_borders[unsafe_offset=tid] = borders.unsafe_load(tid + 1)
    barrier()

    var index = Array[UInt32, BINARIZE_DOCS_PER_THREAD](fill=0)
    var feature_values = Array[Float32, BINARIZE_DOCS_PER_THREAD](
        fill=Float32(0.0)
    )

    comptime for j in range(BINARIZE_DOCS_PER_THREAD):
        var idx = i + j * BINARIZE_BLOCK_SIZE
        if idx < n:
            feature_values[j] = values.unsafe_load(idx)

    for border in range(borders_count):
        var border_value = shared_borders[unsafe_offset=border]

        comptime for j in range(BINARIZE_DOCS_PER_THREAD):
            # bit-pattern compare, not the float `>`: see `exact_f32_gt`
            if exact_f32_gt(feature_values[j], border_value):
                index[j] += 1

    comptime for j in range(BINARIZE_DOCS_PER_THREAD):
        var idx = i + j * BINARIZE_BLOCK_SIZE
        if idx < n:
            var bin = dst.unsafe_load(base + idx)
            bin |= (index[j] & feature_mask) << feature_shift
            dst.unsafe_store(base + idx, bin)


# ---------------------------------------------------------------------------
# lane/apple-fast-sym-feat (2026-10-03): the kernel referenced ONLY under
# `GBDT_QUANT_DEVICE` (`gbdt/train.mojo`), the default of every GPU image in
# every mode since the L40S A/B of 2026-12-15 (not instantiated by an
# image built with -D MOJOLEARN_GBDT_QUANT_DEVICE_OFF).
# ---------------------------------------------------------------------------

# TOMBSTONE: MOJOLEARN_AFT_G06 (never-run Apple FAST programme card; restored 2026-11-15 as a paused programme, `fast` active again) deleted again 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_AFT_G06.purge-trees.patch
# TOMBSTONE: MOJOLEARN_GBDT_INDEX_PACK_DEVICE (EXP:170 NEUTRAL; pack_cindex_words_kernel and PACK_* went with it; restored 2026-11-15 as a paused programme, `fast` active again) deleted again 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GBDT_INDEX_PACK_DEVICE.purge-trees.patch


#: `transpose_rows_to_columns_kernel`: 32 x 32 tiles, 32 x 8 threads.
comptime TR_TILE = 32
comptime TR_ROWS_PER_PASS = 8
comptime TR_MAX_GRID_Y = 4096


def transpose_rows_to_columns_kernel(
    dst: MutPointer[Float32, MutAnyOrigin],
    src: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    n_cols_in: Int32,
):
    """Row-major `src[row * n_cols + col]` to column-major `dst[col * n_rows
    + row]`, tiled through threadgroup memory so both sides are coalesced.
    Moves bits, computes nothing. `block_idx.x` is the column tile, the row
    tiles grid-stride over `block_idx.y` (the grid's y is capped at
    `TR_MAX_GRID_Y`)."""
    var n_rows = Int(n_rows_in)
    var n_cols = Int(n_cols_in)
    var tile = stack_allocation[
        TR_TILE * (TR_TILE + 1),
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var tx = Int(thread_idx.x)
    var ty = Int(thread_idx.y)
    var c0 = Int(block_idx.x) * TR_TILE
    var n_row_tiles = (n_rows + TR_TILE - 1) // TR_TILE
    var rt = Int(block_idx.y)
    while rt < n_row_tiles:
        var r0 = rt * TR_TILE

        comptime for k in range(TR_TILE // TR_ROWS_PER_PASS):
            var lr = ty + k * TR_ROWS_PER_PASS
            var r = r0 + lr
            var c = c0 + tx
            if r < n_rows and c < n_cols:
                tile[unsafe_offset=lr * (TR_TILE + 1) + tx] = src.unsafe_load(r * n_cols + c)
        barrier()

        comptime for k in range(TR_TILE // TR_ROWS_PER_PASS):
            var lc = ty + k * TR_ROWS_PER_PASS
            var c = c0 + lc
            var r = r0 + tx
            if r < n_rows and c < n_cols:
                dst.unsafe_store(c * n_rows + r, tile[unsafe_offset=tx * (TR_TILE + 1) + lc])
        barrier()
        rt += Int(grid_dim.y)
