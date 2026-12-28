# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Quantized gradient pairs + one shared histogram per block (DEV 1911/1912).

================= DEVIATION BLOCK (whole file) =================
NO CATBOOST COUNTERPART. This family is the recons' borrowed design, not a
implementation of `hist_one_byte.cu`:

* **DEV 1911 -- fixed-point gradient pairs, packed one word per row.**
  XGBoost converts every float `(grad, hess)` to fixed-point integers ONCE
  per round with a scale derived from the round's magnitudes
  (`GradientQuantiser::ToFixedPoint`, `quantiser.cuh:21-31`;
  `CreateRoundingFactor`, `histogram.cu:90-115` -- recon_xgboost_gpu.md a),
  and LightGBM packs the discretized pair into ONE word per row so the hist
  kernel loads it in one instruction (`cuda_histogram_constructor.cu:291-294`
  -- recon_lightgbm_cuda.md b2). `quantize_pair_kernel` applies the same idea
  on this implementation's planes: both stat planes of a row become two Int32 through
  the SAME `hist2_quantize(stat, fixed_scale, hist2_dither(position))` the
  shared-Int32 arms already apply inline -- same scale (`choose_scale`'s
  bound, the round's magnitude contract), same dithered-floor rounding
  (this implementation's measured stand-in for XGBoost's rounding constant: plain
  truncation and round-to-nearest both failed, `hist2_quantize`'s docstring
  carries the numbers), same positions, same draws -- packed into one
  UInt64 via SIMD bitcast (lane 0 = stat plane 0 / weight-hess, lane 1 =
  stat plane 1 / gradient: their grad-high/hess-low halves). The pack is a
  LOAD format only: accumulation is per-stat Int32, so there is no
  cross-half carry hazard and none of LightGBM's width-laddering overflow
  machinery is needed (XGBoost's separate-words accumulation, exactly).
  NO shifts touch the pack/unpack -- SIMD bitcast both ways -- so the
  int-widening sign-extension trap cannot apply.

  Because the addends are bit-for-bit the values the fused 8-bit /
  shared-Int32 arms compute inline, and integer addition is associative,
  the per-cell totals this family flushes are BIT-IDENTICAL to that arm's
  for the same rows -- which is the gate the maintainer can hold it to.

  XGBoost quantizes once per ROUND; this implementation re-permutes the stat planes
  at every split, so the quantize pass runs per LEVEL over exactly the
  rows being built (grid y = the non-zero compute leaves). One extra
  8 B/row write + read per level, in exchange for every feature-group
  pass over the rows loading 8 aligned bytes instead of two float planes
  plus a quantize per replica. DEVIATION 1902 (stop permuting stats) is
  what would make it per-round.

* **DEV 1912 -- ONE shared histogram per block, integer atomics, one
  global flush.** CatBoost's warp-private float slices cost 32 floats of
  shared memory PER THREAD (128 B/thread, `hist_2_one_byte_base.mojo`
  header); XGBoost keeps ONE histogram copy per thread block in shared
  memory, every thread accumulating with integer atomics, flushed to
  global memory once per block (`histogram.cu:118-233`,
  `AtomicAdd64As32` at `histogram.cuh:24-37` -- recon a / borrow 2). The
  cost becomes bytes PER BIN, amortized over the whole block. The
  threadgroup adds here are Int32 `Atomic.fetch_add` -- the one
  shared-memory atomic EVERY column has (Metal has no threadgroup float
  atomics but full integer ones, `column_has_threadgroup_int_atomics`),
  which is why the quantized integer histogram is the portable form of
  the shared-copy design. The global flush lands in a per-leaf Int32
  accumulator (`q_acc`); XGBoost flushes with native 64-bit global
  atomics, which Metal does not have, so the flush is per-stat 32-bit --
  the same two-words-per-pair shape their own shared-memory half uses.
  `qh_write_hist_kernel` dequantizes accumulator -> flat float histogram
  with the IDENTICAL expression `Float32(Int(q)) / fixed_scale` the
  standing bridge uses (`write_reduces_from_fixed_kernel`), and zeroes
  the cell it read, so the accumulator self-cleans and downstream --
  scan, subtract, score -- is untouched: dequantize-on-flush.

* **DEV 1913 -- the feature group fills the COLUMN's shared budget.**
  `QH_GROUP_FEATURES` comes off the kernel matrix
  (`quantized_hist_group_features_for`): 16 on Apple/32 KB, 24 on
  NVIDIA/48 KB, 32 on AMD/64 KB -- never XGBoost's 227 KB opt-in number.

* **DEV 1914 -- grid floors.** `QH_MIN_ITEMS_PER_BLOCK = 8192` is
  XGBoost's `kMinItemsPerBlock` (`histogram.cu:405-419`): a partition's
  active row-replicas are `ceil(rows / 8192)`, so a small leaf never
  launches full-device work (idle replicas return before touching shared
  memory). `QH_MIN_TOTAL_BLOCKS = 160` is LightGBM's `min_grid_dim_y_`
  (`cuda_histogram_constructor.hpp:152`): the HOST-side launch geometry
  never drops below it, so late small-leaf levels stay device-filling
  instead of launch-bound. Both live in the launcher's `qh_replicas`;
  the in-kernel trim is this file's `active_block_count`.

MODE: this family is reachable ONLY through `greedy_quantized_hist_for`,
which is comptime False under IDENTICAL -- the IDENTICAL column never
launches anything in this file and its schedule is byte-for-byte the
pre-round one.

LANE-AGNOSTIC BY CONSTRUCTION: Int32 atomics, block barriers, uniform trip
counts, no lane-indexed slices -- 32-lane and 64-lane columns compile this
file unchanged. This used to read "contrast DEVIATIONS 1906/1910", and the
contrast is gone (2026-09-01, DEVIATION 1947): the CatBoost families are
lane-agnostic too once their striping constant is read as the LOGICAL
`replication_lanes_for` rather than the hardware width. What still separates
them is the SYNC, not the layout -- this file needs none finer than a block
barrier, theirs takes CatBoost's write-turns and therefore pays a threadgroup
barrier per turn off 32-wide hardware (`sub_byte_lane_sync_for`).

TWO-STAT BY CONSTRUCTION: the packed word holds exactly two planes. The
launcher refuses other shapes to the standing arms (multi-stat keeps the
PASS route, the same split `launch_histograms_for_blocks` already makes
for the fused 8-bit arm).
=================================================================

Shared layout: `cell = (feature_in_group << 9) + (bin << 1) + stat` --
`[feature][bin][stat]`, 512 Int32 cells per feature, so one feature's two
stat columns for one bin are adjacent (LightGBM's interleaved-pair layout,
`cuda_histogram_constructor.cu:31-67`).

OVERFLOW GUARD, stated once: `fixed_scale` satisfies
`checks/fixed_point.choose_scale`'s bound -- the FULL-plane sum of
magnitudes maps under 2^30 - 1 with the dither's +1/row allowance exact --
and every cell here (shared: one block's rows; global: one leaf's rows) is
a partial sum over a SUBSET of all rows, so no Int32 cell can wrap at any
depth. The same contract every shared-Int32 arm in this package rides on.
"""

from std.atomic import Atomic, Ordering
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
# Mojo 1.2.0 removed max.gpu.intrinsics.ldg. Every former ldg(ptr) is now
# ptr.unsafe_load[..., invariant=True](), the same invariant (non-coherent) load ldg emitted.
from std.memory import bitcast, stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier

from gbdt.methods.greedy_subsets_searcher.hist2_quantize_body import hist2_dither, hist2_quantize
from checks.kernel_matrix import (
    TARGET_COLUMN,
    quantized_hist_group_features_for,
)
from checks.numerics import ftz

comptime QH_BLOCK = 512
comptime QH_BINS = 256
comptime QH_STATS = 2
#: DEV 1913: features per block from the COLUMN's shared budget
#: (`quantized_hist_group_features_for` -- 16/24/32, never 227 KB).
# TOMBSTONE: MOJOLEARN_AFCL_T02 (DELETE-EXPERIMENT, never-run Apple FAST programme card, rule g; non-owner fold to False) deleted 2026-11-15 by lane/expdel2-43-trees; code recoverable at 7b43f615be.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_T02.expdel2-43-trees.patch; record in docs/TOMBSTONES.md.
comptime QH_GROUP_FEATURES = quantized_hist_group_features_for[TARGET_COLUMN]()
#: whole compressed-index words per group; the row guarantees 4 | G.
comptime QH_GROUP_WORDS = QH_GROUP_FEATURES // 4
#: Int32 cells of the ONE per-block shared histogram.
comptime QH_SMEM = QH_GROUP_FEATURES * QH_BINS * QH_STATS
#: DEV 1914: XGBoost `kMinItemsPerBlock` (`histogram.cu:405-419`).
# TOMBSTONE: MOJOLEARN_AFCL_T01 (DELETE-EXPERIMENT, never-run Apple FAST programme card, rule g; non-owner fold to False) deleted 2026-11-15 by lane/expdel2-43-trees; code recoverable at f04baade37.
# Restore: git apply experiments/removed/MOJOLEARN_AFCL_T01.expdel2-43-trees.patch; record in docs/TOMBSTONES.md.
comptime QH_MIN_ITEMS_PER_BLOCK = 8192
#: DEV 1914: LightGBM `min_grid_dim_y_ = 160`
#: (`cuda_histogram_constructor.hpp:152`); read by the launcher.
comptime QH_MIN_TOTAL_BLOCKS = 160


def quantize_pair_kernel[ridx_stats: Bool = False](
    stats: MutPointer[Float32, MutAnyOrigin],
    stat_line_size_in: Int32,
    part_offset: MutPointer[UInt32, MutAnyOrigin],
    part_size: MutPointer[UInt32, MutAnyOrigin],
    part_ids: MutPointer[UInt32, MutAnyOrigin],
    indices: MutPointer[UInt32, MutAnyOrigin],
    q_stats: MutPointer[UInt64, MutAnyOrigin],
    fixed_scale_ptr: MutPointer[Float32, MutAnyOrigin],
):
    """DEV 1911: both stat planes of a row -> one packed UInt64, once per
    level, over exactly the partitions being built (grid y = the compute
    id list; positions across partitions are disjoint, so no write races).

    The addends are the SAME `hist2_quantize(stat, scale, dither(pos))`
    values the in-kernel quantizers produce -- position-keyed dither, one
    draw per row shared by both planes, exactly as every hist kernel in
    this package draws it -- so downstream integer totals cannot differ
    from the inline arms'. Pack/unpack is SIMD bitcast, no shifts: lane 0
    = plane 0 (weight/hess), lane 1 = plane 1 (gradient)."""
    var fixed_scale = fixed_scale_ptr.unsafe_load(0)
    var stat_line_size = Int(stat_line_size_in)
    var part_id = Int(part_ids.unsafe_load(Int(block_idx.y)))
    var p_offset = Int(part_offset.unsafe_load(part_id))
    var p_size = Int(part_size.unsafe_load(part_id))

    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < p_size:
        var pos = p_offset + i
        var u = hist2_dither(pos)
        var src = pos

        comptime if ridx_stats:
            # DEVIATION 1902 x 1911: the stat plane is stationary, so the
            # VALUE is gathered through the row id at this position while
            # the dither stays keyed on the storage position -- the same
            # (value(ridx[pos]), dither(pos)) pairing the inline ridx_stats
            # hist arms produce, so `q_stats[pos]` holds bit-for-bit the
            # pair the permuted plane would have held here and the
            # positional load in `qh_hist_gather_kernel` stays correct
            # unchanged.
            src = Int((indices.unsafe_offset(pos)).unsafe_load[invariant=True]())
        var q1 = hist2_quantize((stats.unsafe_offset(src)).unsafe_load[invariant=True](), fixed_scale, u)
        var q2 = hist2_quantize(
            (stats.unsafe_offset(stat_line_size + src)).unsafe_load[invariant=True](), fixed_scale, u
        )
        var pair = SIMD[DType.int32, 2](q1, q2)
        q_stats.unsafe_store(pos, bitcast[DType.uint64, 1](pair)[0])
        i += stride


@always_inline
def qh_add_row(
    pair: SIMD[DType.int32, 2],
    words: Int,
    row: Int,
    bins_line_size: Int,
    bins_p: MutPointer[UInt32, MutAnyOrigin],
    tid: Int,
    smem: Pointer[
        Scalar[DType.int32],
        address_space = AddressSpace.SHARED,
        origin=MutUntrackedOrigin,
    ],
):
    """One row into the block's ONE shared histogram: `words` cindex words
    (4 one-byte features each), two Int32 threadgroup atomics per feature.
    The `(tid + i) & 3` byte rotation decorrelates which feature's cells a
    warp hits together (the fused 8-bit arm's own trick). A bin past a
    narrow feature's fold count (the skip mark) lands in a cell the flush
    never reads -- `bin < folds` bounds every flush, the ladder's own drop.
    """
    for w in range(words):
        var ci = (bins_p.unsafe_offset(w * bins_line_size + row)).unsafe_load[invariant=True]()
        comptime for i in range(4):
            var j = (tid + i) & 3
            var bin = Int((ci >> UInt32(24 - 8 * j)) & UInt32(255))
            var cell = (((w << 2) + j) << 9) + (bin << 1)
            # DEVIATION 1898: the reference's atomicAdd is relaxed; the
            # non-Apple Mojo default is seq_cst.
            _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                smem.unsafe_offset(cell), pair[0]
            )
            _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                smem.unsafe_offset(cell + 1), pair[1]
            )


@always_inline
def qh_flush(
    tid: Int,
    active_block_count: Int,
    feature_folds: MutPointer[UInt32, MutAnyOrigin],
    feature_fold_offset: MutPointer[UInt32, MutAnyOrigin],
    feature_offset: Int,
    f_count: Int,
    hist_block_offset: Int,
    hist_cell_count: Int,
    q_acc: MutPointer[Int32, MutAnyOrigin],
    smem: Pointer[
        Scalar[DType.int32],
        address_space = AddressSpace.SHARED,
        origin=MutUntrackedOrigin,
    ],
):
    """DEV 1912's ONE global flush per block: every nonzero shared cell
    goes to the leaf's Int32 accumulator -- atomically when the partition
    is covered by several row-replicas, a plain store when this block is
    the only writer of its (leaf, group) cells (the fused 8-bit arm's own
    dispatch). `q_acc` is dense-leaf-major: `(blockIdx.y * 2 + stat) *
    hist_cell_count + cell`, the bridge's exact read layout."""
    barrier()
    var span = f_count * QH_BINS * QH_STATS
    var idx = tid
    while idx < span:
        var q = smem[unsafe_offset=idx]
        if q != Int32(0):
            var f_local = idx >> 9
            var bin = (idx >> 1) & (QH_BINS - 1)
            var stat = idx & 1
            var fid = feature_offset + f_local
            if bin < Int(feature_folds.unsafe_load(fid)):
                var cell = (
                    hist_block_offset
                    + Int(feature_fold_offset.unsafe_load(fid))
                    + bin
                )
                var dst = (
                    Int(block_idx.y) * QH_STATS + stat
                ) * hist_cell_count + cell
                if active_block_count > 1:
                    # DEVIATION 1898: relaxed, as at every atomic here.
                    _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                        q_acc.unsafe_offset(dst), q
                    )
                else:
                    # sole writer of these cells this level, and the
                    # bridge zeroed them on its last read
                    q_acc.unsafe_store(dst, q)
        idx += QH_BLOCK


def qh_hist_kernel(
    feature_folds: MutPointer[UInt32, MutAnyOrigin],
    feature_fold_offset: MutPointer[UInt32, MutAnyOrigin],
    f_count_in32: Int32,
    bins: MutPointer[UInt32, MutAnyOrigin],
    bins_line_size_in: Int32,
    cindex_base_in: Int32,
    q_stats: MutPointer[UInt64, MutAnyOrigin],
    part_offset: MutPointer[UInt32, MutAnyOrigin],
    part_size: MutPointer[UInt32, MutAnyOrigin],
    part_ids: MutPointer[UInt32, MutAnyOrigin],
    q_acc: MutPointer[Int32, MutAnyOrigin],
    hist_block_offset_in: Int32,
    hist_cell_count_in: Int32,
):
    """Direct loads (depth 0: the row index is the identity, as every
    depth-0 kernel in this package assumes). Grid x = feature groups times
    row-replicas, y = the compute leaves; one shared histogram per block,
    one flush."""
    var tid = Int(thread_idx.x)
    var f_count_in = Int(f_count_in32)
    var bins_line_size = Int(bins_line_size_in)

    var part_id = Int(part_ids.unsafe_load(Int(block_idx.y)))
    var p_offset = Int(part_offset.unsafe_load(part_id))
    var p_size = Int(part_size.unsafe_load(part_id))

    var feature_blocks = (
        f_count_in + QH_GROUP_FEATURES - 1
    ) // QH_GROUP_FEATURES
    var max_blocks_per_part = Int(grid_dim.x) // feature_blocks
    var group_id = Int(block_idx.x) // max_blocks_per_part
    var local_block_idx = Int(block_idx.x) % max_blocks_per_part
    var feature_offset = group_id * QH_GROUP_FEATURES
    var f_count = min(f_count_in - feature_offset, QH_GROUP_FEATURES)
    var words = (f_count + 3) // 4
    var bins_p = bins.unsafe_offset(Int(cindex_base_in)).unsafe_offset(bins_line_size * (
        group_id * QH_GROUP_WORDS
    ))

    # DEV 1914: XGBoost's min-work trim -- a small partition activates
    # ceil(rows / kMinItemsPerBlock) replicas, the rest return here.
    var active_block_count = (
        p_size + QH_MIN_ITEMS_PER_BLOCK - 1
    ) // QH_MIN_ITEMS_PER_BLOCK
    if active_block_count > max_blocks_per_part:
        active_block_count = max_blocks_per_part
    if active_block_count < 1:
        active_block_count = 1
    if local_block_idx >= active_block_count:
        return

    var smem = stack_allocation[
        QH_SMEM,
        Scalar[DType.int32],
        address_space = AddressSpace.SHARED,
    ]()
    var z = tid
    while z < QH_SMEM:
        smem[unsafe_offset=z] = Int32(0)
        z += QH_BLOCK
    barrier()

    var pos = p_offset + local_block_idx * QH_BLOCK + tid
    var stride = active_block_count * QH_BLOCK
    var pend = p_offset + p_size
    while pos < pend:
        var pair = bitcast[DType.int32, 2]((q_stats.unsafe_offset(pos)).unsafe_load[invariant=True]())
        qh_add_row(pair, words, pos, bins_line_size, bins_p, tid, smem)
        pos += stride

    qh_flush(
        tid, active_block_count, feature_folds, feature_fold_offset,
        feature_offset, f_count, Int(hist_block_offset_in),
        Int(hist_cell_count_in), q_acc, smem,
    )


def qh_hist_gather_kernel(
    feature_folds: MutPointer[UInt32, MutAnyOrigin],
    feature_fold_offset: MutPointer[UInt32, MutAnyOrigin],
    f_count_in32: Int32,
    cindex: MutPointer[UInt32, MutAnyOrigin],
    bins_line_size_in: Int32,
    cindex_base_in: Int32,
    indices: MutPointer[UInt32, MutAnyOrigin],
    q_stats: MutPointer[UInt64, MutAnyOrigin],
    part_offset: MutPointer[UInt32, MutAnyOrigin],
    part_size: MutPointer[UInt32, MutAnyOrigin],
    part_ids: MutPointer[UInt32, MutAnyOrigin],
    q_acc: MutPointer[Int32, MutAnyOrigin],
    hist_block_offset_in: Int32,
    hist_cell_count_in: Int32,
):
    """Indexed loads (below the root): bins through `indices`, the packed
    pairs contiguous at the storage position -- the same conventions as
    every gather kernel in this package. Gradients never move for this
    kernel's sake: the 4-byte row index is the only indirection (XGBoost's
    own gather, `histogram.cu:186, 212`)."""
    var tid = Int(thread_idx.x)
    var f_count_in = Int(f_count_in32)
    var bins_line_size = Int(bins_line_size_in)

    var part_id = Int(part_ids.unsafe_load(Int(block_idx.y)))
    var p_offset = Int(part_offset.unsafe_load(part_id))
    var p_size = Int(part_size.unsafe_load(part_id))

    var feature_blocks = (
        f_count_in + QH_GROUP_FEATURES - 1
    ) // QH_GROUP_FEATURES
    var max_blocks_per_part = Int(grid_dim.x) // feature_blocks
    var group_id = Int(block_idx.x) // max_blocks_per_part
    var local_block_idx = Int(block_idx.x) % max_blocks_per_part
    var feature_offset = group_id * QH_GROUP_FEATURES
    var f_count = min(f_count_in - feature_offset, QH_GROUP_FEATURES)
    var words = (f_count + 3) // 4
    var bins_p = cindex.unsafe_offset(Int(cindex_base_in)).unsafe_offset(bins_line_size * (
        group_id * QH_GROUP_WORDS
    ))

    var active_block_count = (
        p_size + QH_MIN_ITEMS_PER_BLOCK - 1
    ) // QH_MIN_ITEMS_PER_BLOCK
    if active_block_count > max_blocks_per_part:
        active_block_count = max_blocks_per_part
    if active_block_count < 1:
        active_block_count = 1
    if local_block_idx >= active_block_count:
        return

    var smem = stack_allocation[
        QH_SMEM,
        Scalar[DType.int32],
        address_space = AddressSpace.SHARED,
    ]()
    var z = tid
    while z < QH_SMEM:
        smem[unsafe_offset=z] = Int32(0)
        z += QH_BLOCK
    barrier()

    var pos = p_offset + local_block_idx * QH_BLOCK + tid
    var stride = active_block_count * QH_BLOCK
    var pend = p_offset + p_size
    while pos < pend:
        var row = Int((indices.unsafe_offset(pos)).unsafe_load[invariant=True]())
        var pair = bitcast[DType.int32, 2]((q_stats.unsafe_offset(pos)).unsafe_load[invariant=True]())
        qh_add_row(pair, words, row, bins_line_size, bins_p, tid, smem)
        pos += stride

    qh_flush(
        tid, active_block_count, feature_folds, feature_fold_offset,
        feature_offset, f_count, Int(hist_block_offset_in),
        Int(hist_cell_count_in), q_acc, smem,
    )


def qh_write_hist_kernel(
    hist_ids: MutPointer[UInt32, MutAnyOrigin],
    q_acc: MutPointer[Int32, MutAnyOrigin],
    fixed_scale_ptr: MutPointer[Float32, MutAnyOrigin],
    hist_cell_count_in: Int32,
    dst_histogram: MutPointer[Float32, MutAnyOrigin],
):
    """Dequantize-on-flush: accumulator -> flat float histogram, the SAME
    conversion expression as `write_reduces_from_fixed_kernel`
    (`Float32(Int(q)) / fixed_scale`, ftz'd at the store -- IDENTITY_PATHS
    ROW 10's seam discipline), and the accumulator cell zeroed where it was
    nonzero so the next level inherits nothing. Downstream -- scan,
    subtract, score, split -- reads the flat histogram exactly as before;
    nothing after this kernel knows the build was quantized.

    Grid: x over cells, y over the COMPUTE id list (dense, the build's
    `blockIdx.y`), z over the two stats. Every cell of the built leaves is
    stored (zero included): the flat slot must equal the build's output,
    exactly as the standing bridge leaves it."""
    var fixed_scale = fixed_scale_ptr.unsafe_load(0)
    var hist_cell_count = Int(hist_cell_count_in)
    var cell = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if cell < hist_cell_count:
        var dense = Int(block_idx.y)
        var stat = Int(block_idx.z)
        var stat_count = Int(grid_dim.z)
        var dst_id = Int(hist_ids.unsafe_load(dense))
        var src = (dense * stat_count + stat) * hist_cell_count + cell
        var q = q_acc.unsafe_load(src)
        var val = Float32(0.0)
        if q != Int32(0):
            val = ftz(Float32(Int(q)) / fixed_scale)
            q_acc.unsafe_store(src, Int32(0))
        var dst = (
            dst_id * hist_cell_count * stat_count
            + stat * hist_cell_count
            + cell
        )
        dst_histogram.unsafe_store(dst, val)


# ---- QH_MODE_SKIP (FAST, Apple; default)
# Lane apple-fast-dwgap. A low-cardinality feature sends most of a block's
# rows to ONE bin, so every lane's two threadgroup atomics land on the same
# two cells and serialize (taxi: store_fwd, mta_tax, airport_fee,
# congestion, tolls, ratecode, extra, passengers each have a dominant bin).
# LightGBM's most-frequent-bin trick, in the integer domain: per feature one
# SKIP bin takes no per-row atomic; the block keeps its own row total of
# both quantized stats in registers, and after the row loop the skip cell
# is set to `total - sum(every other cell of that feature)`. Every row hits
# exactly one of the feature's 256 cells, and the cells hold Int32 sums of
# the SAME addends, so the skip cell ends with exactly the sum the per-row
# atomics would have left there: integer addition is associative, so the
# flushed accumulator, the dequantized histogram and the tree are the same
# bits as the arm without the define, whatever bin is chosen. The choice
# only decides how much contention goes away: `qh_mode_bins_kernel` takes
# each feature's heaviest stat-0 bin of the ROOT histogram after depth 0,
# and depth 0 of the next tree uses the previous tree's table (256 = no
# skip, the table's initial state; a bin byte never reaches 256).
# No extra shared memory: the skip cell itself is the fix-up accumulator
# (no row ever touched it), so the 32 KB page is unchanged.


@always_inline
def qh_add_row_skip(
    pair: SIMD[DType.int32, 2],
    words: Int,
    row: Int,
    bins_line_size: Int,
    bins_p: MutPointer[UInt32, MutAnyOrigin],
    rot_skip: SIMD[DType.int32, QH_GROUP_FEATURES],
    smem: Pointer[
        Scalar[DType.int32],
        address_space = AddressSpace.SHARED,
        origin=MutUntrackedOrigin,
    ],
    tid: Int,
):
    """`qh_add_row` with the skip test: `rot_skip[4w + i]` is the skip bin
    of the feature this thread's byte rotation visits at `(w, i)`, staged
    per thread so the index stays comptime (registers, no local array)."""
    comptime for w in range(QH_GROUP_WORDS):
        if w < words:
            var ci = (bins_p.unsafe_offset(w * bins_line_size + row)).unsafe_load[invariant=True]()
            comptime for i in range(4):
                var j = (tid + i) & 3
                var bin = Int((ci >> UInt32(24 - 8 * j)) & UInt32(255))
                if bin != Int(rot_skip[w * 4 + i]):
                    var cell = (((w << 2) + j) << 9) + (bin << 1)
                    _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                        smem.unsafe_offset(cell), pair[0]
                    )
                    _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                        smem.unsafe_offset(cell + 1), pair[1]
                    )


def qh_hist_skip_kernel[gather: Bool](
    feature_folds: MutPointer[UInt32, MutAnyOrigin],
    feature_fold_offset: MutPointer[UInt32, MutAnyOrigin],
    f_count_in32: Int32,
    cindex: MutPointer[UInt32, MutAnyOrigin],
    bins_line_size_in: Int32,
    cindex_base_in: Int32,
    indices: MutPointer[UInt32, MutAnyOrigin],
    q_stats: MutPointer[UInt64, MutAnyOrigin],
    part_offset: MutPointer[UInt32, MutAnyOrigin],
    part_size: MutPointer[UInt32, MutAnyOrigin],
    part_ids: MutPointer[UInt32, MutAnyOrigin],
    q_acc: MutPointer[Int32, MutAnyOrigin],
    hist_block_offset_in: Int32,
    hist_cell_count_in: Int32,
    skip_bins: MutPointer[UInt32, MutAnyOrigin],
):
    """QH_MODE_SKIP's build: `qh_hist_kernel` (gather False, depth 0) or
    `qh_hist_gather_kernel` (gather True) with the skip test and the
    skip-cell fix-up before the unchanged flush. `skip_bins` is this
    policy block's slice of the table (block-local feature index)."""
    var tid = Int(thread_idx.x)
    var f_count_in = Int(f_count_in32)
    var bins_line_size = Int(bins_line_size_in)

    var part_id = Int(part_ids.unsafe_load(Int(block_idx.y)))
    var p_offset = Int(part_offset.unsafe_load(part_id))
    var p_size = Int(part_size.unsafe_load(part_id))

    var feature_blocks = (
        f_count_in + QH_GROUP_FEATURES - 1
    ) // QH_GROUP_FEATURES
    var max_blocks_per_part = Int(grid_dim.x) // feature_blocks
    var group_id = Int(block_idx.x) // max_blocks_per_part
    var local_block_idx = Int(block_idx.x) % max_blocks_per_part
    var feature_offset = group_id * QH_GROUP_FEATURES
    var f_count = min(f_count_in - feature_offset, QH_GROUP_FEATURES)
    var words = (f_count + 3) // 4
    var bins_p = cindex.unsafe_offset(Int(cindex_base_in)).unsafe_offset(bins_line_size * (
        group_id * QH_GROUP_WORDS
    ))

    var active_block_count = (
        p_size + QH_MIN_ITEMS_PER_BLOCK - 1
    ) // QH_MIN_ITEMS_PER_BLOCK
    if active_block_count > max_blocks_per_part:
        active_block_count = max_blocks_per_part
    if active_block_count < 1:
        active_block_count = 1
    if local_block_idx >= active_block_count:
        return

    # this thread's rotated skip bins (256 = none, also for the padding
    # features of a partial group)
    var rot_skip = SIMD[DType.int32, QH_GROUP_FEATURES](256)
    comptime for w in range(QH_GROUP_WORDS):
        comptime for i in range(4):
            var f_local = (w << 2) + ((tid + i) & 3)
            if f_local < f_count:
                rot_skip[w * 4 + i] = Int32(
                    Int(skip_bins.unsafe_load(feature_offset + f_local))
                )

    var smem = stack_allocation[
        QH_SMEM,
        Scalar[DType.int32],
        address_space = AddressSpace.SHARED,
    ]()
    var z = tid
    while z < QH_SMEM:
        smem[unsafe_offset=z] = Int32(0)
        z += QH_BLOCK
    barrier()

    var tot = SIMD[DType.int32, 2](0)
    var pos = p_offset + local_block_idx * QH_BLOCK + tid
    var stride = active_block_count * QH_BLOCK
    var pend = p_offset + p_size
    while pos < pend:
        var row = pos
        comptime if gather:
            row = Int((indices.unsafe_offset(pos)).unsafe_load[invariant=True]())
        var pair = bitcast[DType.int32, 2]((q_stats.unsafe_offset(pos)).unsafe_load[invariant=True]())
        tot += pair
        qh_add_row_skip(
            pair, words, row, bins_line_size, bins_p, rot_skip, smem, tid
        )
        pos += stride
    barrier()

    # fix-up 1: minus every non-skip cell of (feature, stat), 16 bins per
    # thread, into the skip cell (which no row touched). Reads only
    # non-skip cells; writes only skip cells.
    var piece = tid
    var n_pieces = f_count * QH_STATS * 16
    while piece < n_pieces:
        var pair_id = piece >> 4
        var sub = piece & 15
        var f_local = pair_id >> 1
        var stat = pair_id & 1
        var s = Int(skip_bins.unsafe_load(feature_offset + f_local))
        if s < QH_BINS:
            var part = Int32(0)
            for k in range(16):
                var b = (sub << 4) + k
                if b != s:
                    part += smem[unsafe_offset=(f_local << 9) + (b << 1) + stat]
            _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                smem.unsafe_offset((f_local << 9) + (s << 1) + stat), -part
            )
        piece += QH_BLOCK
    # fix-up 2: plus this thread's row total, rotated so the lanes spread
    # over the skip cells
    for k in range(f_count):
        var f_local = (tid + k) % f_count
        var s = Int(skip_bins.unsafe_load(feature_offset + f_local))
        if s < QH_BINS:
            var cell = (f_local << 9) + (s << 1)
            _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                smem.unsafe_offset(cell), tot[0]
            )
            _ = Atomic.fetch_add[ordering = Ordering.RELAXED](
                smem.unsafe_offset(cell + 1), tot[1]
            )

    qh_flush(
        tid, active_block_count, feature_folds, feature_fold_offset,
        feature_offset, f_count, Int(hist_block_offset_in),
        Int(hist_cell_count_in), q_acc, smem,
    )


comptime QH_MODE_BLOCK = 256


def qh_mode_bins_kernel(
    feature_folds: MutPointer[UInt32, MutAnyOrigin],
    feature_fold_offset: MutPointer[UInt32, MutAnyOrigin],
    hist_ids: MutPointer[UInt32, MutAnyOrigin],
    histogram: MutPointer[Float32, MutAnyOrigin],
    hist_block_offset_in: Int32,
    hist_cell_count_in: Int32,
    skip_bins: MutPointer[UInt32, MutAnyOrigin],
):
    """QH_MODE_SKIP's table: one block per feature of a policy block (grid
    x), one thread per bin; the feature's heaviest stat-0 bin of the root's
    flat histogram (`hist_ids[0]`, depth 0), ties to the lower bin, 256 when
    no bin is positive. Any value is exact for the build; this only picks
    the most contended cell."""
    var tid = Int(thread_idx.x)
    var fid = Int(block_idx.x)
    var hist_cell_count = Int(hist_cell_count_in)
    var folds = Int(feature_folds.unsafe_load(fid))
    var root = Int(hist_ids.unsafe_load(0))
    var vals = stack_allocation[
        QH_MODE_BLOCK,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var bins = stack_allocation[
        QH_MODE_BLOCK,
        Scalar[DType.int32],
        address_space = AddressSpace.SHARED,
    ]()
    var v = Float32(0.0)
    if tid < folds:
        v = histogram.unsafe_load(
            root * hist_cell_count * QH_STATS
            + Int(hist_block_offset_in)
            + Int(feature_fold_offset.unsafe_load(fid))
            + tid
        )
    vals[unsafe_offset=tid] = v
    bins[unsafe_offset=tid] = Int32(tid)
    barrier()
    var half = QH_MODE_BLOCK // 2
    while half > 0:
        if tid < half:
            var ov = vals[unsafe_offset=tid + half]
            var ob = bins[unsafe_offset=tid + half]
            var mv = vals[unsafe_offset=tid]
            var mb = bins[unsafe_offset=tid]
            if ov > mv or (ov == mv and ob < mb):
                vals[unsafe_offset=tid] = ov
                bins[unsafe_offset=tid] = ob
        barrier()
        half //= 2
    if tid == 0:
        var best = Int(bins[unsafe_offset=0])
        if not (vals[unsafe_offset=0] > Float32(0.0)):
            best = QH_BINS
        skip_bins.unsafe_store(fid, UInt32(best))
