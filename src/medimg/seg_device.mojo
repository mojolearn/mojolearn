# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The segmentation metrics on the device (lane nf-medimg, 2026-12-01): the launches of the table's operations 1
(overlap counts) and 2 (surface distances) (medimg/plan.mojo); every element's, line's and lane's arithmetic is a
body of medimg/body.mojo, the same body the host column (medimg/host/seg_host.mojo) calls; the per-volume finish is
medimg/finish.mojo on the host, for both columns.

ONE UPLOAD of the two masks per call, then every voxel-sized step on the device, every volume of the batch and
every channel at once:
  overlap   one block per (volume, chunk): the lanes' counts, the block's integer tree; one thread per volume folds
            its chunks (integers: exact in any order)
  surface   one thread per voxel of both sides for the edges and the distance transform's sites; one thread per line
            for each axis of the distance transform (serial along a line by nature, every line of every volume at
            once); one thread per voxel for the sampled distances; one block per (side volume, chunk) for the
            count, the fixed-tree sum and the largest word; one thread per side volume folds its chunks in chunk
            order; for a percentile, two stable LSD radix sorts (core/stable_radix_sort.mojo: by the distance word,
            then by the side volume) and one gather of two words per side volume.
THE HOST, per call: the driver loop over the (at most three) axes of the distance transform; the per-volume finish
(medimg/finish.mojo) on the downloaded per-volume words; for a percentile, the two ranks per volume. No host loop
over voxels.

Module state: the binding's DeviceContext slot (`MI_CTX_SLOT`, one per tier).
"""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr, transfer_download_list, transfer_download_f32_list
from core.hostptr import f32_ptr
from core.stable_radix_sort import (
    stable_radix_sort_pairs_u32, stable_radix_counts_len, stable_radix_bsum_len, key_bits_for,
)
from core.transfer import TRANSFER_TIER_IDENTICAL
from image.ndi_distance import ndi_envelope_line
from medimg.body import (
    MiF32Ptr, MiI32Ptr, MiU8Ptr, MiU32Ptr, MiI64Ptr, MI_TPB, MI_CHUNK, MI_KEY_NONE, mi_bits, mi_word,
    mi_distance, mi_binary, mi_volume, mi_chunks, mi_overlap_lane, mi_edge, mi_line_base,
    mi_surface_lane, mi_tree_add, mi_fold_f32,
)
from medimg.plan import (
    OW_B, OW_C, OW_C0, OW_N, OC_WORDS, SW_B, SW_C, SW_C0, SW_RANK, SW_DIMS, SW_KIND, SW_DIRECTED, SW_SYMMETRIC,
    SF_PERCENTILE, MI_KIND_HAUSDORFF, MiSquares, mi_check_dims, KW_ROWS, KW_CODE, OW_FINISH,
)
from medimg.finish import (
    mi_percentile_rank, mi_lerp, mi_side_value, mi_hausdorff_finish, mi_average_finish, mi_rates_row,
    mi_overlap_finish_row, MI_FIN_NONE,
)

#: This binding's ONE process-lifetime DeviceContext (core/neural_context.mojo).
comptime MI_CTX_SLOT = ("MojolearnMedimgContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                        else "MojolearnMedimgContextFastV1")
comptime _MI_POOL = "MojolearnMedimgTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnMedimgTransferStagesFastV1"


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), MI_TPB)


# ---------------------------------------------------------------------------------------------------- overlap kernels


def mi_overlap_part_kernel(yp: MiF32Ptr, yt: MiF32Ptr, part: MiI32Ptr, n_in: Int32, k_in: Int32, cs_in: Int32,
                           c_in: Int32, c0_in: Int32):
    """Block (g, k): the counts of chunk k of volume g, the lanes' words folded in the shared tree; part[4 (g K + k)
    ..] = tp, fp, fn, bad."""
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
    mi_overlap_lane(yp, yt, base, start, stop, t, tp, fp, fneg, bad)
    s_tp[t] = tp
    s_fp[t] = fp
    s_fn[t] = fneg
    s_bad[t] = bad
    barrier()
    var w = MI_TPB // 2
    while w >= 1:
        if t < w:
            s_tp[t] = s_tp[t] + s_tp[t + w]
            s_fp[t] = s_fp[t] + s_fp[t + w]
            s_fn[t] = s_fn[t] + s_fn[t + w]
            s_bad[t] = s_bad[t] + s_bad[t + w]
        barrier()
        w = w // 2
    if t == 0:
        var at = 4 * (g * kk + k)
        part[at] = s_tp[0]
        part[at + 1] = s_fp[0]
        part[at + 2] = s_fn[0]
        part[at + 3] = s_bad[0]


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
        tp += Int64(part[at])
        fp += Int64(part[at + 1])
        fneg += Int64(part[at + 2])
        bad += Int64(part[at + 3])
    counts[4 * g] = tp
    counts[4 * g + 1] = fp
    counts[4 * g + 2] = Int64(Int(n_in)) - tp - fp - fneg
    counts[4 * g + 3] = fneg
    counts[4 * ng + g] = bad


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
        if mi_binary(yp[base + i]) < 0:
            bad[0] = Int32(1)
        edge = mi_edge(yp, base, i, Int(rank_in), Int(d0_in), Int(d1_in), Int(d2_in))
    else:
        if mi_binary(yt[base + i]) < 0:
            bad[0] = Int32(1)
        edge = mi_edge(yt, base, i, Int(rank_in), Int(d0_in), Int(d1_in), Int(d2_in))
    edges[t] = UInt8(1) if edge else UInt8(0)


def mi_edt_init_kernel[T: DType](edges: MiU8Ptr, f: MutPointer[Scalar[T], MutAnyOrigin], gn_in: Int32):
    """The distance transform's sites of side s are the OTHER side's edges: f[t] = 0 there, -1 elsewhere."""
    var t = _gid()
    var gn = Int(gn_in)
    if t >= 2 * gn:
        return
    var side = t // gn
    var other = (1 - side) * gn + t % gn
    f[t] = Scalar[T](0) if edges[other] != 0 else Scalar[T](-1)


def mi_edt_axis_kernel[T: DType](src: MutPointer[Scalar[T], MutAnyOrigin], dst: MutPointer[Scalar[T], MutAnyOrigin],
                                 v: MiI32Ptr, z: MiI32Ptr, lines_in: Int32, n_in: Int32, stride_in: Int32,
                                 weight: Int64):
    """One line per thread along one axis (image/ndi_distance.mojo `ndi_envelope_line`), its scratch at v[l n ..] and
    z[l n ..]; no nearest site is carried, so the two pointers for it are not read."""
    var l = _gid()
    if l >= Int(lines_in):
        return
    var n = Int(n_in)
    var stride = Int(stride_in)
    ndi_envelope_line[T, False, False](src, dst, v, v, v + l * n, z + l * n, mi_line_base(l, stride, n), stride, n,
                                       Int(weight))


def mi_sample_kernel[T: DType](d2: MutPointer[Scalar[T], MutAnyOrigin], edges: MiU8Ptr, dist: MiF32Ptr, keys: MiU32Ptr,
                               vals: MiU32Ptr, root: Float32, m_in: Int32, n_in: Int32, want_keys: Int32):
    """dist[t] = the distance at a sampled voxel (side s samples at its own edges), 0 elsewhere; with `want_keys`
    the sort pairs (the distance word or MI_KEY_NONE, the side volume)."""
    var t = _gid()
    if t >= Int(m_in):
        return
    var sampled = edges[t] != 0
    var d = mi_distance(Int(d2[t]), root) if sampled else Float32(0)
    dist[t] = d
    if Int(want_keys) != 0:
        keys[t] = mi_bits(d) if sampled else MI_KEY_NONE
        vals[t] = UInt32(t // Int(n_in))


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
    s_cnt[t] = cnt
    s_sum[t] = s
    s_max[t] = mx
    barrier()
    var w = MI_TPB // 2
    while w >= 1:
        if t < w:
            s_cnt[t] = s_cnt[t] + s_cnt[t + w]
            s_sum[t] = mi_tree_add(s_sum[t], s_sum[t + w])
            if s_max[t + w] > s_max[t]:
                s_max[t] = s_max[t + w]
        barrier()
        w = w // 2
    if t == 0:
        var at = q * kk + k
        pcnt[at] = s_cnt[0]
        psum[at] = s_sum[0]
        pmax[at] = s_max[0]


def mi_surface_fold_kernel(pcnt: MiI32Ptr, psum: MiF32Ptr, pmax: MiU32Ptr, ocnt: MiI64Ptr, osum: MiF32Ptr,
                           omax: MiU32Ptr, k_in: Int32, parts_in: Int32):
    """One thread per side volume: its chunk words folded in chunk order (medimg/body.mojo `mi_fold_f32`)."""
    var q = _gid()
    if q >= Int(parts_in):
        return
    var kk = Int(k_in)
    var cnt = Int64(0)
    var mx = UInt32(0)
    for k in range(kk):  # small-loop(the chunks of one volume)
        cnt += Int64(pcnt[q * kk + k])
        if pmax[q * kk + k] > mx:
            mx = pmax[q * kk + k]
    ocnt[q] = cnt
    osum[q] = mi_fold_f32(psum, q * kk, kk)
    omax[q] = mx


def mi_take_kernel(keys: MiU32Ptr, idx: MiI32Ptr, dst: MiU32Ptr, m_in: Int32):
    var j = _gid()
    if j >= Int(m_in):
        return
    dst[j] = keys[Int(idx[j])]


# ---------------------------------------------------------------------------------------------------- helpers


def _up_i32(ctx: DeviceContext, words: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var n = len(words)
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), n, max(n, 1))


def _store_i64(words: List[Int64], count: Int, addr: Int):
    var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr)
    for i in range(count):  # small-loop(per-volume result words of one call)
        dst[i] = words[i]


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


def medimg_overlap_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 1: the confusion counts of every volume (medimg/plan.mojo)."""
    var c = p[OW_C]
    var c0 = p[OW_C0]
    var n = p[OW_N]
    var cs = c - c0
    var groups = p[OW_B] * cs
    var total = p[OW_B] * c * n
    var kk = mi_chunks(n)
    var ctx = process_ctx[MI_CTX_SLOT]()
    var yp = transfer_upload_ptr[DType.float32](ctx, f32_ptr(a[0]), total, total)
    var yt = transfer_upload_ptr[DType.float32](ctx, f32_ptr(a[1]), total, total)
    var part = ctx.enqueue_create_buffer[DType.int32](4 * groups * kk)
    var counts = ctx.enqueue_create_buffer[DType.int64](5 * groups)
    ctx.enqueue_function[mi_overlap_part_kernel](
        yp.unsafe_ptr(), yt.unsafe_ptr(), part.unsafe_ptr(), Int32(n), Int32(kk), Int32(cs), Int32(c), Int32(c0),
        grid_dim=(groups * kk, 1, 1), block_dim=(MI_TPB, 1, 1))
    ctx.enqueue_function[mi_overlap_fold_kernel](
        part.unsafe_ptr(), counts.unsafe_ptr(), Int32(n), Int32(kk), Int32(groups),
        grid_dim=(_grid(groups), 1, 1), block_dim=(MI_TPB, 1, 1))
    # the per-volume finish (Dice / IoU / volume similarity) on the device, from the counts it already holds
    # (lane cov-nf-d, 2026-12-01: was a door loop after the download)
    var code = p[OW_FINISH]
    var metric = ctx.enqueue_create_buffer[DType.float32](max(groups, 1))
    if code != MI_FIN_NONE:
        ctx.enqueue_function[mi_overlap_finish_kernel](
            counts.unsafe_ptr(), metric.unsafe_ptr(), Int32(groups), Int32(code),
            grid_dim=(_grid(groups), 1, 1), block_dim=(MI_TPB, 1, 1))
    var words = transfer_download_list[DType.int64](ctx, counts, 5 * groups)
    var values = List[Float32]()
    if code != MI_FIN_NONE:
        values = transfer_download_f32_list[_MI_POOL](ctx, metric, groups)
    _ = part^  # read by the fold above; drained by the download
    _ = metric^
    _ = yp^
    _ = yt^
    for g in range(groups):  # small-loop(per-volume refusal words)
        if words[OC_WORDS * groups + g] != 0:
            raise Error("ValueError: medimg: y_pred and y must be binarized (every value 0 or 1)")
    _store_i64(words, OC_WORDS * groups, a[2])
    if code != MI_FIN_NONE:
        var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[3])
        for g in range(groups):  # small-loop(per-volume result words of one call)
            dst[g] = values[g]


def medimg_surface_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 2: the Hausdorff or average surface distance of every volume (medimg/plan.mojo), the squared distances
    in the words that hold them."""
    mi_check_dims(p[SW_RANK], p[SW_DIMS], p[SW_DIMS + 1], p[SW_DIMS + 2])
    var dims: List[Int] = [p[SW_DIMS], p[SW_DIMS + 1], p[SW_DIMS + 2]]
    var squares = MiSquares(f, dims)
    if squares.wide:
        _surface[DType.int64](a, p, f, dims, squares)
    else:
        _surface[DType.int32](a, p, f, dims, squares)


def _surface[T: DType](a: List[Int], p: List[Int], f: List[Float64], dims: List[Int], squares: MiSquares) raises:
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
    var yp = transfer_upload_ptr[DType.float32](ctx, f32_ptr(a[0]), total, total)
    var yt = transfer_upload_ptr[DType.float32](ctx, f32_ptr(a[1]), total, total)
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
            ctx.enqueue_function[mi_edt_axis_kernel[T]](
                fb.unsafe_ptr(), fa.unsafe_ptr(), v.unsafe_ptr(), z.unsafe_ptr(), Int32(lines), Int32(na),
                Int32(strides[ax]), w, grid_dim=(_grid(lines), 1, 1), block_dim=(MI_TPB, 1, 1))
        else:
            ctx.enqueue_function[mi_edt_axis_kernel[T]](
                fa.unsafe_ptr(), fb.unsafe_ptr(), v.unsafe_ptr(), z.unsafe_ptr(), Int32(lines), Int32(na),
                Int32(strides[ax]), w, grid_dim=(_grid(lines), 1, 1), block_dim=(MI_TPB, 1, 1))
        in_b = not in_b
    var dist = ctx.enqueue_create_buffer[DType.float32](m)
    var keys = ctx.enqueue_create_buffer[DType.uint32](m if want_pct else 1)
    var vals = ctx.enqueue_create_buffer[DType.uint32](m if want_pct else 1)
    if in_b:  # if/else, not a conditional pointer expression (reads zeros on Metal; trap sub-lane E, 2026-12-01)
        ctx.enqueue_function[mi_sample_kernel[T]](
            fb.unsafe_ptr(), edges.unsafe_ptr(), dist.unsafe_ptr(), keys.unsafe_ptr(),
            vals.unsafe_ptr(), squares.root, Int32(m), Int32(n), Int32(1 if want_pct else 0),
            grid_dim=(_grid(m), 1, 1), block_dim=(MI_TPB, 1, 1))
    else:
        ctx.enqueue_function[mi_sample_kernel[T]](
            fa.unsafe_ptr(), edges.unsafe_ptr(), dist.unsafe_ptr(), keys.unsafe_ptr(),
            vals.unsafe_ptr(), squares.root, Int32(m), Int32(n), Int32(1 if want_pct else 0),
            grid_dim=(_grid(m), 1, 1), block_dim=(MI_TPB, 1, 1))
    var kk = mi_chunks(n)
    var pcnt = ctx.enqueue_create_buffer[DType.int32](parts * kk)
    var psum = ctx.enqueue_create_buffer[DType.float32](parts * kk)
    var pmax = ctx.enqueue_create_buffer[DType.uint32](parts * kk)
    var ocnt = ctx.enqueue_create_buffer[DType.int64](parts)
    var osum = ctx.enqueue_create_buffer[DType.float32](parts)
    var omax = ctx.enqueue_create_buffer[DType.uint32](parts)
    ctx.enqueue_function[mi_surface_part_kernel](
        dist.unsafe_ptr(), edges.unsafe_ptr(), pcnt.unsafe_ptr(), psum.unsafe_ptr(), pmax.unsafe_ptr(), Int32(n),
        Int32(kk), grid_dim=(parts * kk, 1, 1), block_dim=(MI_TPB, 1, 1))
    ctx.enqueue_function[mi_surface_fold_kernel](
        pcnt.unsafe_ptr(), psum.unsafe_ptr(), pmax.unsafe_ptr(), ocnt.unsafe_ptr(), osum.unsafe_ptr(),
        omax.unsafe_ptr(), Int32(kk), Int32(parts), grid_dim=(_grid(parts), 1, 1), block_dim=(MI_TPB, 1, 1))
    var cnt = transfer_download_list[DType.int64](ctx, ocnt, parts)
    var sums = transfer_download_f32_list[_MI_POOL](ctx, osum, parts)
    var maxes = transfer_download_list[DType.uint32](ctx, omax, parts)
    _ = fa^  # read by the transform and the sample above; drained by the downloads
    _ = fb^
    _ = v^
    _ = z^
    _ = edges^
    _ = pcnt^
    _ = psum^
    _ = pmax^
    # each side volume's distance: the largest word, or the percentile of its sorted words
    var value = List[Float32](length=parts, fill=Float32(0))
    for q in range(parts):  # small-loop(side volumes)
        value[q] = mi_word(maxes[q])
    if want_pct and m > 0:
        var tk = ctx.enqueue_create_buffer[DType.uint32](m)
        var tv = ctx.enqueue_create_buffer[DType.uint32](m)
        var rc = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_counts_len(m), 1))
        var rb = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_bsum_len(m), 1))
        # by the distance word, then stably by the side volume: each side volume's words ascending in its own
        # n slots (q n .. q n + n), the unsampled MI_KEY_NONE last
        stable_radix_sort_pairs_u32(ctx, m, 32, keys, vals, tk, tv, rc, rb)
        stable_radix_sort_pairs_u32(ctx, m, max(key_bits_for(parts - 1), 1), vals, keys, tv, tk, rc, rb)
        var q32 = Float32(pct / 100.0)
        var idx = List[Int32](length=2 * parts, fill=Int32(0))
        var wts = List[Float32](length=parts, fill=Float32(0))
        for q in range(parts):  # small-loop(side volumes)
            var lo = 0
            var hi = 0
            var wq = Float32(0)
            if cnt[q] > 0:
                mi_percentile_rank(Int(cnt[q]), q32, lo, hi, wq)
            idx[2 * q] = Int32(q * n + lo)
            idx[2 * q + 1] = Int32(q * n + hi)
            wts[q] = wq
        var ib = _up_i32(ctx, idx)
        var got = ctx.enqueue_create_buffer[DType.uint32](2 * parts)
        ctx.enqueue_function[mi_take_kernel](
            keys.unsafe_ptr(), ib.unsafe_ptr(), got.unsafe_ptr(), Int32(2 * parts),
            grid_dim=(_grid(2 * parts), 1, 1), block_dim=(MI_TPB, 1, 1))
        var words = transfer_download_list[DType.uint32](ctx, got, 2 * parts)
        _ = tk^  # the sorts' scratch; drained by the download
        _ = tv^
        _ = rc^
        _ = rb^
        _ = ib^
        for q in range(parts):  # small-loop(side volumes)
            value[q] = mi_lerp(mi_word(words[2 * q]), mi_word(words[2 * q + 1]), wts[q])
    _ = keys^
    _ = vals^
    _ = dist^
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[2])
    for g in range(groups):  # small-loop(per-volume finish)
        var g1 = groups + g
        if kind == MI_KIND_HAUSDORFF:
            var v0 = mi_side_value(cnt[g], cnt[g1], value[g])
            var v1 = mi_side_value(cnt[g1], cnt[g], value[g1])
            dst[g] = mi_hausdorff_finish(v0, v1, directed)
        else:
            dst[g] = mi_average_finish(cnt[g], cnt[g1], sums[g], sums[g1], symmetric)


def medimg_rates_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 14: compute_confusion_matrix_metric, one row of [tp, fp, tn, fn] per thread (lane cov-nf-d,
    2026-12-01). The many-rows form of the batch's (volume, channel) table; one row is one thread."""
    var rows = p[KW_ROWS]
    if rows <= 0:
        return
    var ctx = process_ctx[MI_CTX_SLOT]()
    var src = transfer_upload_ptr[DType.float32](ctx, f32_ptr(a[0]), 4 * rows, 4 * rows)
    var y_out = ctx.enqueue_create_buffer[DType.float32](rows)
    ctx.enqueue_function[mi_rates_kernel](
        src.unsafe_ptr(), y_out.unsafe_ptr(), Int32(rows), Int32(p[KW_CODE]),
        grid_dim=(_grid(rows), 1, 1), block_dim=(MI_TPB, 1, 1))
    var view = y_out.create_sub_buffer[DType.float32](0, rows)
    ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[1]), src_buf=view)
    ctx.synchronize()
    _ = view^
    _ = y_out^
    _ = src^  # read by the kernel above; drained by the copy
