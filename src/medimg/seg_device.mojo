# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The segmentation metrics on the device (lane nf-medimg, 2026-12-01): the launches of the table's operations 1
(overlap counts) and 2 (surface distances) (medimg/plan.mojo); every element's, line's and lane's arithmetic is a
body of medimg/body.mojo, the same body the host column (medimg/host/seg_host.mojo) calls; the per-volume finish is
medimg/finish.mojo's, for both columns.

ONE UPLOAD of the two masks per call, then every voxel-sized step on the device, every volume of the batch and
every channel at once:
  overlap   one block per (volume, chunk): the lanes' counts, the block's integer tree; one thread per volume folds
            its chunks (integers: exact in any order)
  surface   one thread per voxel of both sides for the edges and the distance transform's sites; one thread per line
            for each axis of the distance transform (serial along a line by nature, every line of every volume at
            once); one thread per voxel for the sampled distances; one block per (side volume, chunk) for the
            count, the fixed-tree sum and the largest word; for a percentile, two stable LSD radix sorts
            (core/stable_radix_sort.mojo: by the distance word, then by the side volume); one launch for the end: a
            thread per side volume folds its chunks in chunk order and takes its largest word or its percentile, and
            the first of a volume's two threads finishes the distance (medimg/finish.mojo). One download.
THE HOST, per call: the driver loop over the (at most three) axes of the distance transform and the one refusal word. No
host loop over voxels or volumes.
A mask lent on the device is read where it lies and the metric stays there (`there`, image/resample_device.mojo; lane w912).

Module state: none of its own (`MI_CTX_SLOT` is the image family's slot).
"""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation

from core.device_lent import answer_words
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.session_queue import IMAGE_CTX_SLOT
from core.transfer import transfer_download_list
from core.stable_radix_sort import (
    stable_radix_sort_pairs_u32, stable_radix_counts_len, stable_radix_bsum_len, key_bits_for,
)
from core.transfer import TRANSFER_TIER_IDENTICAL
from image.ndi_distance import NDI_CHESSBOARD, NDI_EUCLIDEAN, NDI_TAXICAB
from image.resample_device import img_stays, img_there, img_up
from medimg.body import (
    MiF32Ptr, MiI32Ptr, MiU8Ptr, MiU32Ptr, MiI64Ptr, MI_TPB, MI_CHUNK, MI_KEY_NONE, mi_bits, mi_word,
    mi_axis_line, mi_distance_in, mi_binary, mi_volume, mi_chunks, mi_label_lane, mi_overlap_lane, mi_raw_lane, mi_edge, mi_line_base,
    mi_surface_lane, mi_tree_add, mi_fold_f32, OM_ONE, OM_PRED, OM_RAW, OM_TRUE,
)
from medimg.plan import (
    OW_B, OW_C, OW_C0, OW_N, OC_WORDS, SW_B, SW_C, SW_C0, SW_RANK, SW_DIMS, SW_KIND, SW_DIRECTED, SW_METRIC, SW_SYMMETRIC,
    SF_PERCENTILE, MI_KIND_HAUSDORFF, MiSquares, mi_check_dims, KW_ROWS, KW_CODE, OW_FINISH, OW_MAPS, OW_PRED_C, OW_TRUE_C,
)
from medimg.finish import (
    mi_dice_raw, mi_finish_words, mi_percentile_rank, mi_lerp, mi_rates_row, mi_overlap_finish_row, mi_surface_finish,
    MI_FIN_COUNTS, MI_FIN_DICE, MI_FIN_NONE,
)

#: The image family's ONE process-lifetime DeviceContext, the session's queue (core/session_queue.mojo; lane w912: medimg had
#: a slot of its own, so its pyramids, its mapped voxels and every lent mask crossed host memory between two contexts).
comptime MI_CTX_SLOT = IMAGE_CTX_SLOT
comptime _MI_POOL = "MojolearnMedimgTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnMedimgTransferStagesFastV1"


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), MI_TPB)


# ---------------------------------------------------------------------------------------------------- overlap kernels


def mi_overlap_part_kernel[LABELS: Bool, PRED_MAP: Bool, TRUE_MAP: Bool](
    yp: MiF32Ptr, yt: MiF32Ptr, part: MiI32Ptr, n_in: Int32, k_in: Int32, cs_in: Int32, c_in: Int32, c0_in: Int32,
    pred_c_in: Int32, true_c_in: Int32):
    """Block (g, k): the counts of chunk k of volume g, the lanes' words folded in the shared tree; part[4 (g K + k)
    ..] = tp, fp, fn, bad. LABELS: a side is a label map (PRED_MAP, TRUE_MAP: which), or the two have other channel counts."""
    comptime assert MI_TPB * 16 <= 32768, "mi_overlap_part_kernel: shared pages exceed 32 KiB"
    var s_tp = stack_allocation[MI_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var s_fp = stack_allocation[MI_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var s_fn = stack_allocation[MI_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var s_bad = stack_allocation[MI_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var kk = Int(k_in)
    var n = Int(n_in)
    var g = Int(block_idx.x) // kk
    var k = Int(block_idx.x) % kk
    var base = mi_volume(g, Int(cs_in), Int(c_in), Int(c0_in)) * n
    var start = k * MI_CHUNK
    var stop = min(n, start + MI_CHUNK)
    var tp = Int32(0)
    var fp = Int32(0)
    var fneg = Int32(0)
    var bad = Int32(0)
    comptime if LABELS:
        var cs = Int(cs_in)
        mi_label_lane[PRED_MAP, TRUE_MAP](yp, yt, Int(pred_c_in), Int(true_c_in), g // cs, Int(c0_in) + g % cs, n, start, stop, t,
                                          tp, fp, fneg, bad)
    else:
        mi_overlap_lane(yp, yt, base, start, stop, t, tp, fp, fneg, bad)
    s_tp[unsafe_offset=t] = tp
    s_fp[unsafe_offset=t] = fp
    s_fn[unsafe_offset=t] = fneg
    s_bad[unsafe_offset=t] = bad
    barrier()
    var w = MI_TPB // 2
    while w >= 1:
        if t < w:
            s_tp[unsafe_offset=t] = s_tp[unsafe_offset=t] + s_tp[unsafe_offset=t + w]
            s_fp[unsafe_offset=t] = s_fp[unsafe_offset=t] + s_fp[unsafe_offset=t + w]
            s_fn[unsafe_offset=t] = s_fn[unsafe_offset=t] + s_fn[unsafe_offset=t + w]
            s_bad[unsafe_offset=t] = s_bad[unsafe_offset=t] + s_bad[unsafe_offset=t + w]
        barrier()
        w = w // 2
    if t == 0:
        var at = 4 * (g * kk + k)
        part[unsafe_offset=at] = s_tp[unsafe_offset=0]
        part[unsafe_offset=at + 1] = s_fp[unsafe_offset=0]
        part[unsafe_offset=at + 2] = s_fn[unsafe_offset=0]
        part[unsafe_offset=at + 3] = s_bad[unsafe_offset=0]


def mi_overlap_fold_kernel(part: MiI32Ptr, counts: MiI64Ptr, n_in: Int32, k_in: Int32, groups_in: Int32):
    """One thread per volume g: its chunk counts summed (integers, exact); counts[4 g ..] = tp, fp, tn, fn and
    counts[4 G + g] = the volume's count of words that are not 0 or 1."""
    var g = _gid()
    var ng = Int(groups_in)
    if g >= ng:
        return
    var kk = Int(k_in)
    var tp = Int64(0)
    var fp = Int64(0)
    var fneg = Int64(0)
    var bad = Int64(0)
    for k in range(kk):  # small-loop(the chunks of one volume)
        var at = 4 * (g * kk + k)
        tp += Int64(part[unsafe_offset=at])
        fp += Int64(part[unsafe_offset=at + 1])
        fneg += Int64(part[unsafe_offset=at + 2])
        bad += Int64(part[unsafe_offset=at + 3])
    counts[unsafe_offset=4 * g] = tp
    counts[unsafe_offset=4 * g + 1] = fp
    counts[unsafe_offset=4 * g + 2] = Int64(Int(n_in)) - tp - fp - fneg
    counts[unsafe_offset=4 * g + 3] = fneg
    counts[unsafe_offset=4 * ng + g] = bad


def mi_raw_part_kernel[PRED_MAP: Bool, TRUE_MAP: Bool](
    yp: MiF32Ptr, yt: MiF32Ptr, sums: MiF32Ptr, held: MiI32Ptr, n_in: Int32, k_in: Int32, cs_in: Int32, c0_in: Int32,
    pred_c_in: Int32, true_c_in: Int32):
    """Block (g, k): chunk k of volume g by MONAI's reading of any word (medimg/body.mojo `mi_raw_lane`), the lanes folded in the
    fixed tree: the truth's sum at sums[2 g K + k], its sum under the prediction K words behind, the prediction's count in
    held[g K + k]."""
    comptime assert MI_TPB * 12 <= 32768, "mi_raw_part_kernel: shared pages exceed 32 KiB"
    var s_truth = stack_allocation[MI_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var s_both = stack_allocation[MI_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var s_count = stack_allocation[MI_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var kk = Int(k_in)
    var n = Int(n_in)
    var cs = Int(cs_in)
    var g = Int(block_idx.x) // kk
    var k = Int(block_idx.x) % kk
    var start = k * MI_CHUNK
    var truth = Float32(0)
    var both = Float32(0)
    var count = Int32(0)
    mi_raw_lane[PRED_MAP, TRUE_MAP](yp, yt, Int(pred_c_in), Int(true_c_in), g // cs, Int(c0_in) + g % cs, n, start,
                                    min(n, start + MI_CHUNK), t, truth, both, count)
    s_truth[unsafe_offset=t] = truth
    s_both[unsafe_offset=t] = both
    s_count[unsafe_offset=t] = count
    barrier()
    var w = MI_TPB // 2
    while w >= 1:
        if t < w:
            s_truth[unsafe_offset=t] = mi_tree_add(s_truth[unsafe_offset=t], s_truth[unsafe_offset=t + w])
            s_both[unsafe_offset=t] = mi_tree_add(s_both[unsafe_offset=t], s_both[unsafe_offset=t + w])
            s_count[unsafe_offset=t] = s_count[unsafe_offset=t] + s_count[unsafe_offset=t + w]
        barrier()
        w = w // 2
    if t == 0:
        sums[unsafe_offset=2 * g * kk + k] = s_truth[unsafe_offset=0]
        sums[unsafe_offset=(2 * g + 1) * kk + k] = s_both[unsafe_offset=0]
        held[unsafe_offset=g * kk + k] = s_count[unsafe_offset=0]


def mi_raw_finish_kernel(sums: MiF32Ptr, held: MiI32Ptr, dst: MiF32Ptr, k_in: Int32, groups_in: Int32, ignore_empty: Int32):
    """One thread per volume: its chunks folded in chunk order and its Dice (medimg/finish.mojo `mi_dice_raw`)."""
    var g = _gid()
    if g >= Int(groups_in):
        return
    var kk = Int(k_in)
    var count = Int64(0)
    for k in range(kk):  # small-loop(the chunks of one volume)
        count += Int64(held[unsafe_offset=g * kk + k])
    dst[unsafe_offset=g] = mi_dice_raw(mi_fold_f32(sums, 2 * g * kk, kk), mi_fold_f32(sums, (2 * g + 1) * kk, kk), count,
                                       ignore_empty != 0)


# ---------------------------------------------------------------------------------------------------- surface kernels


def mi_edges_kernel(yp: MiF32Ptr, yt: MiF32Ptr, edges: MiU8Ptr, bad: MiI32Ptr, gn_in: Int32, n_in: Int32,
                    cs_in: Int32, c_in: Int32, c0_in: Int32, rank_in: Int32, d0_in: Int32, d1_in: Int32,
                    d2_in: Int32):
    """Element t of both sides (side 0 the prediction, side 1 the label): edges[t] = 1 for an edge voxel
    (medimg/body.mojo `mi_edge`); bad[0] = 1 when a word is not 0 or 1 (every writer stores the same word)."""
    var t = _gid()
    var gn = Int(gn_in)
    if t >= 2 * gn:
        return
    var n = Int(n_in)
    var side = t // gn
    var rem = t % gn
    var g = rem // n
    var i = rem % n
    var base = mi_volume(g, Int(cs_in), Int(c_in), Int(c0_in)) * n
    # Each side reads through its own pointer expression (if/else): a conditional expression between two device
    # pointers reads zeros on Metal (trap sub-lane E, 2026-12-01).
    var edge = False
    if side == 0:
        if mi_binary(yp[unsafe_offset=base + i]) < 0:
            bad[unsafe_offset=0] = Int32(1)
        edge = mi_edge(yp, base, i, Int(rank_in), Int(d0_in), Int(d1_in), Int(d2_in))
    else:
        if mi_binary(yt[unsafe_offset=base + i]) < 0:
            bad[unsafe_offset=0] = Int32(1)
        edge = mi_edge(yt, base, i, Int(rank_in), Int(d0_in), Int(d1_in), Int(d2_in))
    edges[unsafe_offset=t] = UInt8(1) if edge else UInt8(0)


def mi_edt_init_kernel[T: DType](edges: MiU8Ptr, f: MutPointer[Scalar[T], MutAnyOrigin], gn_in: Int32):
    """The distance transform's sites of side s are the OTHER side's edges: f[t] = 0 there, -1 elsewhere."""
    var t = _gid()
    var gn = Int(gn_in)
    if t >= 2 * gn:
        return
    var side = t // gn
    var other = (1 - side) * gn + t % gn
    f[unsafe_offset=t] = Scalar[T](0) if edges[unsafe_offset=other] != 0 else Scalar[T](-1)


def mi_edt_axis_kernel[T: DType, METRIC: Int](
    src: MutPointer[Scalar[T], MutAnyOrigin], dst: MutPointer[Scalar[T], MutAnyOrigin], v: MiI32Ptr, z: MiI32Ptr, lines_in: Int32,
    n_in: Int32, stride_in: Int32, weight: Int64):
    """One line per thread along one axis (medimg/body.mojo `mi_axis_line`), its scratch at v[l n ..] and z[l n ..]."""
    var l = _gid()
    if l >= Int(lines_in):
        return
    var n = Int(n_in)
    var stride = Int(stride_in)
    mi_axis_line[T, METRIC](src, dst, v.unsafe_offset(l * n), z.unsafe_offset(l * n), mi_line_base(l, stride, n), stride, n, Int(weight))


def mi_sample_kernel[T: DType, METRIC: Int](
    d2: MutPointer[Scalar[T], MutAnyOrigin], edges: MiU8Ptr, dist: MiF32Ptr, keys: MiU32Ptr, vals: MiU32Ptr, root: Float32,
    m_in: Int32, n_in: Int32, want_keys: Int32):
    """dist[t] = the distance at a sampled voxel (side s samples at its own edges), 0 elsewhere; with `want_keys`
    the sort pairs (the distance word or MI_KEY_NONE, the side volume)."""
    var t = _gid()
    if t >= Int(m_in):
        return
    var sampled = edges[unsafe_offset=t] != 0
    var d = mi_distance_in[METRIC](Int(d2[unsafe_offset=t]), root) if sampled else Float32(0)
    dist[unsafe_offset=t] = d
    if Int(want_keys) != 0:
        keys[unsafe_offset=t] = mi_bits(d) if sampled else MI_KEY_NONE
        vals[unsafe_offset=t] = UInt32(t // Int(n_in))


def mi_surface_part_kernel(dist: MiF32Ptr, edges: MiU8Ptr, pcnt: MiI32Ptr, psum: MiF32Ptr, pmax: MiU32Ptr,
                           n_in: Int32, k_in: Int32):
    """Block (q, k) of a side volume q's chunk k: the lanes' count, sum and largest word, then the fixed lane tree
    (medimg/body.mojo module docstring) for the sum."""
    comptime assert MI_TPB * 12 <= 32768, "mi_surface_part_kernel: shared pages exceed 32 KiB"
    var s_cnt = stack_allocation[MI_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var s_sum = stack_allocation[MI_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var s_max = stack_allocation[MI_TPB, Scalar[DType.uint32], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var kk = Int(k_in)
    var n = Int(n_in)
    var q = Int(block_idx.x) // kk
    var k = Int(block_idx.x) % kk
    var start = k * MI_CHUNK
    var stop = min(n, start + MI_CHUNK)
    var cnt = Int32(0)
    var s = Float32(0)
    var mx = UInt32(0)
    mi_surface_lane(dist, edges, q * n, start, stop, t, cnt, s, mx)
    s_cnt[unsafe_offset=t] = cnt
    s_sum[unsafe_offset=t] = s
    s_max[unsafe_offset=t] = mx
    barrier()
    var w = MI_TPB // 2
    while w >= 1:
        if t < w:
            s_cnt[unsafe_offset=t] = s_cnt[unsafe_offset=t] + s_cnt[unsafe_offset=t + w]
            s_sum[unsafe_offset=t] = mi_tree_add(s_sum[unsafe_offset=t], s_sum[unsafe_offset=t + w])
            if s_max[unsafe_offset=t + w] > s_max[unsafe_offset=t]:
                s_max[unsafe_offset=t] = s_max[unsafe_offset=t + w]
        barrier()
        w = w // 2
    if t == 0:
        var at = q * kk + k
        pcnt[unsafe_offset=at] = s_cnt[unsafe_offset=0]
        psum[unsafe_offset=at] = s_sum[unsafe_offset=0]
        pmax[unsafe_offset=at] = s_max[unsafe_offset=0]


def mi_surface_finish_kernel(pcnt: MiI32Ptr, psum: MiF32Ptr, pmax: MiU32Ptr, keys: MiU32Ptr, dst: MiF32Ptr, k_in: Int32,
                             groups_in: Int32, n_in: Int32, want_pct: Int32, q32: Float32, hausdorff: Int32, flag: Int32):
    """Threads 2 i and 2 i + 1 of a block hold the two sides of one volume g, side volumes g and G + g. Each folds its chunk
    words in chunk order (medimg/body.mojo `mi_fold_f32`) and takes its side's distance, the largest word or (`want_pct`) the
    percentile of its sorted words, which stand from keys[q n] on (medimg/finish.mojo `mi_percentile_rank`, `mi_lerp`: the
    host column's); then the first of the two finishes the volume (medimg/finish.mojo `mi_surface_finish`)."""
    comptime assert MI_TPB * 12 <= 32768 and MI_TPB % 2 == 0, "mi_surface_finish_kernel: shared pages exceed 32 KiB"
    var s_cnt = stack_allocation[MI_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var s_sum = stack_allocation[MI_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var s_value = stack_allocation[MI_TPB, Scalar[DType.float32], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var groups = Int(groups_in)
    var g = Int(block_idx.x) * (MI_TPB // 2) + t // 2
    if g < groups:
        var q = g + (t % 2) * groups
        var kk = Int(k_in)
        var cnt = Int32(0)  # (a volume holds fewer than 2^31 elements: the entry's bound)
        var mx = UInt32(0)
        for k in range(kk):  # small-loop(the chunks of one volume)
            cnt += pcnt[unsafe_offset=q * kk + k]
            if pmax[unsafe_offset=q * kk + k] > mx:
                mx = pmax[unsafe_offset=q * kk + k]
        s_cnt[unsafe_offset=t] = cnt
        s_sum[unsafe_offset=t] = mi_fold_f32(psum, q * kk, kk)
        if Int(want_pct) == 0 or cnt <= Int32(0):
            s_value[unsafe_offset=t] = mi_word(mx)
        else:
            var lo = 0
            var hi = 0
            var w = Float32(0)
            mi_percentile_rank(Int(cnt), q32, lo, hi, w)
            var at = q * Int(n_in)
            s_value[unsafe_offset=t] = mi_lerp(mi_word(keys[unsafe_offset=at + lo]), mi_word(keys[unsafe_offset=at + hi]), w)
    barrier()
    if t % 2 == 0 and g < groups:
        dst[unsafe_offset=g] = mi_surface_finish(Int(hausdorff) != 0, Int(flag) != 0, Int64(s_cnt[unsafe_offset=t]), Int64(s_cnt[unsafe_offset=t + 1]), s_sum[unsafe_offset=t],
                                   s_sum[unsafe_offset=t + 1], s_value[unsafe_offset=t], s_value[unsafe_offset=t + 1])


# ---------------------------------------------------------------------------------------------------- helpers


def mi_land_f32(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, address: Int, stays: Bool) raises:
    """The first n words of `buf` into the caller's array at `address` (one copy, one wait), or, `stays`, the device memory
    the answer lives in (image/resample_device.mojo `img_stays`; lane w912)."""
    if n <= 0:
        return
    if stays:
        img_stays[DType.float32](ctx, buf, address, n, MEMBER_F32)
        return
    var view = buf.create_sub_buffer[DType.float32](0, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), src_buf=view)
    ctx.synchronize()
    _ = view^


def _store[D: DType](words: List[Int64], count: Int, addr: Int):
    """The counts as numbers of dtype D (float32: `mi_overlap_finish_row`'s cast of MI_FIN_COUNTS)."""
    var dst = MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=addr)
    for i in range(count):  # small-loop(per-volume result words of one call)
        dst[unsafe_offset=i] = words[i].cast[D]()


def mi_overlap_finish_kernel(counts: MiI64Ptr, dst: MiF32Ptr, groups_in: Int32, code_in: Int32):
    """One volume per thread: its metric from its counts (medimg/finish.mojo `mi_overlap_finish_row`)."""
    var g = _gid()
    if g >= Int(groups_in):
        return
    mi_overlap_finish_row(g, Int(code_in), counts, dst)


def mi_rates_kernel(src: MiF32Ptr, dst: MiF32Ptr, rows_in: Int32, code_in: Int32):
    """One row of the count table per thread (medimg/finish.mojo `mi_rates_row`, the host task's body)."""
    var r = _gid()
    if r >= Int(rows_in):
        return
    mi_rates_row(r, Int(code_in), src, dst)


# ---------------------------------------------------------------------------------------------------- operations


def _overlap_parts[LABELS: Bool, PRED_MAP: Bool, TRUE_MAP: Bool](
    ctx: DeviceContext, mut yp: DeviceBuffer[DType.float32], mut yt: DeviceBuffer[DType.float32],
    mut part: DeviceBuffer[DType.int32], groups: Int, n: Int, kk: Int, cs: Int, c: Int, c0: Int, pred_c: Int, true_c: Int) raises:
    """The launch of `mi_overlap_part_kernel` over every chunk of the `groups` volumes, queued."""
    ctx.enqueue_function[mi_overlap_part_kernel[LABELS, PRED_MAP, TRUE_MAP]](
        yp.unsafe_ptr(), yt.unsafe_ptr(), part.unsafe_ptr(), Int32(n), Int32(kk), Int32(cs), Int32(c), Int32(c0), Int32(pred_c),
        Int32(true_c), grid_dim=(groups * kk, 1, 1), block_dim=(MI_TPB, 1, 1))


def _raw_parts[PRED_MAP: Bool, TRUE_MAP: Bool](
    ctx: DeviceContext, mut yp: DeviceBuffer[DType.float32], mut yt: DeviceBuffer[DType.float32],
    mut sums: DeviceBuffer[DType.float32], mut held: DeviceBuffer[DType.int32], groups: Int, n: Int, kk: Int, cs: Int, c0: Int,
    pred_c: Int, true_c: Int) raises:
    """The launch of `mi_raw_part_kernel` over every chunk of the `groups` volumes, queued."""
    ctx.enqueue_function[mi_raw_part_kernel[PRED_MAP, TRUE_MAP]](
        yp.unsafe_ptr(), yt.unsafe_ptr(), sums.unsafe_ptr(), held.unsafe_ptr(), Int32(n), Int32(kk), Int32(cs), Int32(c0),
        Int32(pred_c), Int32(true_c), grid_dim=(groups * kk, 1, 1), block_dim=(MI_TPB, 1, 1))


def medimg_overlap_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 1: the confusion counts of every volume (medimg/plan.mojo)."""
    var c = p[OW_C]
    var c0 = p[OW_C0]
    var n = p[OW_N]
    var cs = c - c0
    var groups = p[OW_B] * cs
    var maps = p[OW_MAPS] if len(p) > OW_MAPS else 0
    var pred_c = p[OW_PRED_C] if len(p) > OW_MAPS else c
    var true_c = p[OW_TRUE_C] if len(p) > OW_MAPS else c
    var one = maps & OM_ONE != 0
    var kk = mi_chunks(n)
    var ctx = process_ctx[MI_CTX_SLOT]()
    var yp = img_up(ctx, a[0], p[OW_B] * pred_c * n, img_there(there, 0))
    var yt = img_up(ctx, a[1], p[OW_B] * true_c * n, img_there(there, 1))
    var part = ctx.enqueue_create_buffer[DType.int32](4 * groups * kk)
    var counts = ctx.enqueue_create_buffer[DType.int64](5 * groups)
    # which sides are label maps, and so which kernel, is the call's: chosen here, never by a voxel
    var pred_map = maps & OM_PRED != 0
    var true_map = maps & OM_TRUE != 0
    if one or not (pred_map or true_map or pred_c != c or true_c != c):
        _overlap_parts[False, False, False](ctx, yp, yt, part, groups, n, kk, cs, 1 if one else c, 0 if one else c0, 0, 0)
    elif pred_map and true_map:
        _overlap_parts[True, True, True](ctx, yp, yt, part, groups, n, kk, cs, c, c0, pred_c, true_c)
    elif pred_map:
        _overlap_parts[True, True, False](ctx, yp, yt, part, groups, n, kk, cs, c, c0, pred_c, true_c)
    elif true_map:
        _overlap_parts[True, False, True](ctx, yp, yt, part, groups, n, kk, cs, c, c0, pred_c, true_c)
    else:
        _overlap_parts[True, False, False](ctx, yp, yt, part, groups, n, kk, cs, c, c0, pred_c, true_c)
    ctx.enqueue_function[mi_overlap_fold_kernel](
        part.unsafe_ptr(), counts.unsafe_ptr(), Int32(n), Int32(kk), Int32(groups),
        grid_dim=(_grid(groups), 1, 1), block_dim=(MI_TPB, 1, 1))
    # the per-volume finish (Dice / IoU / volume similarity) on the device, from the counts it already holds
    # (lane cov-nf-d, 2026-12-01: was a door loop after the download)
    var code = p[OW_FINISH]
    var stays = img_there(there, 3)
    var made = groups * mi_finish_words(code)
    # the counts alone, asked in host memory, are the words that come home for the refusal below, cast there: no launch
    var home = code == MI_FIN_NONE or (code == MI_FIN_COUNTS and not stays)
    var metric = answer_words[DType.float32](ctx, a[3], 1 if home else made, stays and not home)
    if not home:
        ctx.enqueue_function[mi_overlap_finish_kernel](
            counts.unsafe_ptr(), metric.unsafe_ptr(), Int32(groups), Int32(code),
            grid_dim=(_grid(groups), 1, 1), block_dim=(MI_TPB, 1, 1))
    var words = transfer_download_list[DType.int64](ctx, counts, 5 * groups)
    _ = part^  # read by the fold above; drained by the download
    var raw = False
    for g in range(groups):  # small-loop(per-volume refusal words)
        if words[OC_WORDS * groups + g] != 0:
            if maps & OM_RAW == 0:
                raise Error("ValueError: medimg: y_pred and y must be binarized (every value 0 or 1)")
            raw = True
    if raw:  # (compute_dice alone, whose finish is one float32 a volume: `metric` is written anew)
        var sums = ctx.enqueue_create_buffer[DType.float32](2 * groups * kk)
        var held = ctx.enqueue_create_buffer[DType.int32](groups * kk)
        if pred_map and true_map:
            _raw_parts[True, True](ctx, yp, yt, sums, held, groups, n, kk, cs, c0, pred_c, true_c)
        elif pred_map:
            _raw_parts[True, False](ctx, yp, yt, sums, held, groups, n, kk, cs, c0, pred_c, true_c)
        elif true_map:
            _raw_parts[False, True](ctx, yp, yt, sums, held, groups, n, kk, cs, c0, pred_c, true_c)
        else:
            _raw_parts[False, False](ctx, yp, yt, sums, held, groups, n, kk, cs, c0, pred_c, true_c)
        ctx.enqueue_function[mi_raw_finish_kernel](
            sums.unsafe_ptr(), held.unsafe_ptr(), metric.unsafe_ptr(), Int32(kk), Int32(groups),
            Int32(1 if code == MI_FIN_DICE else 0), grid_dim=(_grid(groups), 1, 1), block_dim=(MI_TPB, 1, 1))
        ctx.synchronize()
        _ = sums^
        _ = held^
    _ = yp^
    _ = yt^
    _store[DType.int64](words, OC_WORDS * groups, a[2])
    if not home:
        mi_land_f32(ctx, metric, made, a[3], stays)
    elif code == MI_FIN_COUNTS:
        _store[DType.float32](words, OC_WORDS * groups, a[3])
    _ = metric^


def medimg_surface_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 2: the Hausdorff or average surface distance of every volume (medimg/plan.mojo), the squared distances
    in the words that hold them. A taxicab or chessboard distance is at most the lengths' sum: int32 words."""
    mi_check_dims(p[SW_RANK], p[SW_DIMS], p[SW_DIMS + 1], p[SW_DIMS + 2])
    var dims: List[Int] = [p[SW_DIMS], p[SW_DIMS + 1], p[SW_DIMS + 2]]
    var squares = MiSquares(f, dims)
    var metric = p[SW_METRIC] if len(p) > SW_METRIC else NDI_EUCLIDEAN
    if metric == NDI_TAXICAB:
        _surface[DType.int32, NDI_TAXICAB](a, p, f, dims, squares, there)
    elif metric == NDI_CHESSBOARD:
        _surface[DType.int32, NDI_CHESSBOARD](a, p, f, dims, squares, there)
    elif squares.wide:
        _surface[DType.int64, NDI_EUCLIDEAN](a, p, f, dims, squares, there)
    else:
        _surface[DType.int32, NDI_EUCLIDEAN](a, p, f, dims, squares, there)


def _surface[T: DType, METRIC: Int](a: List[Int], p: List[Int], f: List[Float64], dims: List[Int], squares: MiSquares,
                                    there: Int) raises:
    var c = p[SW_C]
    var c0 = p[SW_C0]
    var rank = p[SW_RANK]
    var d0 = dims[0]
    var d1 = dims[1]
    var d2 = dims[2]
    var n = d0 * d1 * d2
    var cs = c - c0
    var groups = p[SW_B] * cs
    var parts = 2 * groups
    var gn = groups * n
    var m = 2 * gn
    var total = p[SW_B] * c * n
    var kind = p[SW_KIND]
    var directed = p[SW_DIRECTED] != 0
    var symmetric = p[SW_SYMMETRIC] != 0
    var pct = f[SF_PERCENTILE]
    var want_pct = kind == MI_KIND_HAUSDORFF and pct >= 0.0
    var ctx = process_ctx[MI_CTX_SLOT]()
    var yp = img_up(ctx, a[0], total, img_there(there, 0))
    var yt = img_up(ctx, a[1], total, img_there(there, 1))
    var edges = ctx.enqueue_create_buffer[DType.uint8](m)
    var bad = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(bad, Int32(0))
    ctx.enqueue_function[mi_edges_kernel](
        yp.unsafe_ptr(), yt.unsafe_ptr(), edges.unsafe_ptr(), bad.unsafe_ptr(), Int32(gn), Int32(n), Int32(cs),
        Int32(c), Int32(c0), Int32(rank), Int32(d0), Int32(d1), Int32(d2),
        grid_dim=(_grid(m), 1, 1), block_dim=(MI_TPB, 1, 1))
    var flag = transfer_download_list[DType.int32](ctx, bad, 1)
    _ = yp^  # read by the edges above; drained by the download
    _ = yt^
    if flag[0] != 0:
        raise Error("ValueError: medimg: y_pred and y must be binarized (every value 0 or 1)")
    # the squared distance transform, axis by axis (ascending), f -> g -> f ...
    var fa = ctx.enqueue_create_buffer[T](m)
    var fb = ctx.enqueue_create_buffer[T](m)
    var v = ctx.enqueue_create_buffer[DType.int32](m)
    var z = ctx.enqueue_create_buffer[DType.int32](m)
    ctx.enqueue_function[mi_edt_init_kernel[T]](
        edges.unsafe_ptr(), fa.unsafe_ptr(), Int32(gn), grid_dim=(_grid(m), 1, 1), block_dim=(MI_TPB, 1, 1))
    var in_b = False
    var strides = List[Int](length=3, fill=1)
    strides[0] = d1 * d2
    strides[1] = d2
    for ax in range(3):  # driver-loop: over the spatial axes (at most MI_MAX_RANK)
        var na = dims[ax]
        if na <= 1:
            continue
        var lines = m // na
        var w = Int64(squares.weights[ax])
        if in_b:
            ctx.enqueue_function[mi_edt_axis_kernel[T, METRIC]](
                fb.unsafe_ptr(), fa.unsafe_ptr(), v.unsafe_ptr(), z.unsafe_ptr(), Int32(lines), Int32(na),
                Int32(strides[ax]), w, grid_dim=(_grid(lines), 1, 1), block_dim=(MI_TPB, 1, 1))
        else:
            ctx.enqueue_function[mi_edt_axis_kernel[T, METRIC]](
                fa.unsafe_ptr(), fb.unsafe_ptr(), v.unsafe_ptr(), z.unsafe_ptr(), Int32(lines), Int32(na),
                Int32(strides[ax]), w, grid_dim=(_grid(lines), 1, 1), block_dim=(MI_TPB, 1, 1))
        in_b = not in_b
    var dist = ctx.enqueue_create_buffer[DType.float32](m)
    var keys = ctx.enqueue_create_buffer[DType.uint32](m if want_pct else 1)
    var vals = ctx.enqueue_create_buffer[DType.uint32](m if want_pct else 1)
    if in_b:  # if/else, not a conditional pointer expression (reads zeros on Metal; trap sub-lane E, 2026-12-01)
        ctx.enqueue_function[mi_sample_kernel[T, METRIC]](
            fb.unsafe_ptr(), edges.unsafe_ptr(), dist.unsafe_ptr(), keys.unsafe_ptr(),
            vals.unsafe_ptr(), squares.root, Int32(m), Int32(n), Int32(1 if want_pct else 0),
            grid_dim=(_grid(m), 1, 1), block_dim=(MI_TPB, 1, 1))
    else:
        ctx.enqueue_function[mi_sample_kernel[T, METRIC]](
            fa.unsafe_ptr(), edges.unsafe_ptr(), dist.unsafe_ptr(), keys.unsafe_ptr(),
            vals.unsafe_ptr(), squares.root, Int32(m), Int32(n), Int32(1 if want_pct else 0),
            grid_dim=(_grid(m), 1, 1), block_dim=(MI_TPB, 1, 1))
    var kk = mi_chunks(n)
    var pcnt = ctx.enqueue_create_buffer[DType.int32](parts * kk)
    var psum = ctx.enqueue_create_buffer[DType.float32](parts * kk)
    var pmax = ctx.enqueue_create_buffer[DType.uint32](parts * kk)
    ctx.enqueue_function[mi_surface_part_kernel](
        dist.unsafe_ptr(), edges.unsafe_ptr(), pcnt.unsafe_ptr(), psum.unsafe_ptr(), pmax.unsafe_ptr(), Int32(n),
        Int32(kk), grid_dim=(parts * kk, 1, 1), block_dim=(MI_TPB, 1, 1))
    var sorts = List[DeviceBuffer[DType.uint32]]()  # the sorts' scratch, named after the run's one wait
    var tallies = List[DeviceBuffer[DType.int32]]()
    if want_pct:
        var tk = ctx.enqueue_create_buffer[DType.uint32](m)
        var tv = ctx.enqueue_create_buffer[DType.uint32](m)
        var rc = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_counts_len(m), 1))
        var rb = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_bsum_len(m), 1))
        # by the distance word, then stably by the side volume: each side volume's words ascending in its own
        # n slots (q n .. q n + n), the unsampled MI_KEY_NONE last
        stable_radix_sort_pairs_u32(ctx, m, 32, keys, vals, tk, tv, rc, rb)
        stable_radix_sort_pairs_u32(ctx, m, max(key_bits_for(parts - 1), 1), vals, keys, tv, tk, rc, rb)
        sorts.append(tk^)
        sorts.append(tv^)
        tallies.append(rc^)
        tallies.append(rb^)
    var hausdorff = kind == MI_KIND_HAUSDORFF
    var stays = img_there(there, 2)
    var made = answer_words[DType.float32](ctx, a[2], groups, stays)
    ctx.enqueue_function[mi_surface_finish_kernel](
        pcnt.unsafe_ptr(), psum.unsafe_ptr(), pmax.unsafe_ptr(), keys.unsafe_ptr(), made.unsafe_ptr(), Int32(kk),
        Int32(groups), Int32(n), Int32(1 if want_pct else 0), Float32(pct / 100.0), Int32(1 if hausdorff else 0),
        Int32(1 if (directed if hausdorff else symmetric) else 0), grid_dim=(_grid(parts), 1, 1),
        block_dim=(MI_TPB, 1, 1))
    mi_land_f32(ctx, made, groups, a[2], stays)
    _ = made^  # written and read by the launches above; drained
    _ = sorts^
    _ = tallies^
    _ = keys^
    _ = vals^
    _ = dist^
    _ = fa^
    _ = fb^
    _ = v^
    _ = z^
    _ = edges^
    _ = pcnt^
    _ = psum^
    _ = pmax^


def medimg_rates_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 14: compute_confusion_matrix_metric, one row of [tp, fp, tn, fn] per thread (lane cov-nf-d,
    2026-12-01). The many-rows form of the batch's (volume, channel) table; one row is one thread."""
    var rows = p[KW_ROWS]
    if rows <= 0:
        return
    var ctx = process_ctx[MI_CTX_SLOT]()
    var src = img_up(ctx, a[0], 4 * rows, img_there(there, 0))
    var stays = img_there(there, 1)
    var y_out = answer_words[DType.float32](ctx, a[1], rows, stays)
    ctx.enqueue_function[mi_rates_kernel](
        src.unsafe_ptr(), y_out.unsafe_ptr(), Int32(rows), Int32(p[KW_CODE]),
        grid_dim=(_grid(rows), 1, 1), block_dim=(MI_TPB, 1, 1))
    mi_land_f32(ctx, y_out, rows, a[1], stays)
    _ = y_out^
    _ = src^  # read by the kernel above; drained by the copy
