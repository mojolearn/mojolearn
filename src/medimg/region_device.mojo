# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Connected regions and binary morphology on the device (lane nf-medimg, 2026-12-01): the launches of the table's
operations 3 to 8 (medimg/plan.mojo); every voxel's arithmetic is a body of medimg/region_body.mojo, the same body
the host column (medimg/host/region_host.mojo) calls.

ONE UPLOAD of the image per call, then every voxel-sized step on the device:
  propagation   one thread per voxel per step (min-label with one pointer jump, Jacobi between two buffers); the
                host reads ONE word per step (whether the step changed a label) and stops at the first step that
                changed none: a driver loop over steps, its decision on an integer
  numbering     one thread per voxel for the root flags; the exclusive scan of core/fast_radix_sort.mojo's
                segment kernels, level by level (at most three levels below 2^31 voxels); one thread per voxel for
                the final labels
  sizes         one thread per voxel adds one to its region's count (integer atomics: exact in any order)
  largest       per pick, one block per chunk for the best (size, label) word, one thread folds the chunks (the
                pick count is the caller's `num_components`: a driver loop over picks)
  morphology    one thread per voxel per iteration (a driver loop over iterations, or over steps until none
                changes a word)
Module state: the binding's DeviceContext slot (medimg/seg_device.mojo `MI_CTX_SLOT`).
"""
from std.atomic import Atomic
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation

from core.device_lent import answer_words
from core.member_dtypes import MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr, transfer_download_list
from core.fast_radix_sort import FRS_SCAN_TPB, frs_scan_blocks, _frs_scan_seg_kernel, _frs_scan_add_kernel
from image.resample_device import img_stays, img_there, img_up
from medimg.body import MiF32Ptr, MiI32Ptr, MiU8Ptr, MiI64Ptr, MI_TPB, MI_CHUNK, mi_chunks
from medimg.region_body import (
    MI_LAB_NONE, MI_LAB_BORDER, mi_on_border, mi_label_ok, mi_prop_point, mi_erode_point, mi_dilate_point,
    mi_region_key, mi_key_label, mi_key_size,
)
from medimg.plan import (
    RW_RANK, RW_DIMS, RW_NOFF, RW_OFFS, RW_BACKGROUND_SET, LF_BACKGROUND, RW_NUM_COMPONENTS, RW_KIND,
    RW_ITERATIONS, RW_BORDER, BW_N, BW_K, MI_MORPH_ERODE, MI_MORPH_DILATE, MI_MORPH_OPEN, MI_MORPH_CLOSE,
    mi_check_dims,
    MedimgRegion, MI_LABEL_FEATURES,
)
from medimg.seg_device import MI_CTX_SLOT

comptime MiU64Ptr = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), MI_TPB)


# ---------------------------------------------------------------------------------------------------- kernels


def mi_label_init_kernel(img: MiF32Ptr, lab: MiI32Ptr, bad: MiI32Ptr, n_in: Int32, background: Float32,
                         has_bg: Int32):
    """skimage label's start: every voxel its own label, the background none; bad[0] = 1 for a word that is not an
    exact integer label."""
    var t = _gid()
    if t >= Int(n_in):
        return
    var v = img[unsafe_offset=t]
    if not mi_label_ok(v):
        bad[unsafe_offset=0] = Int32(1)
    lab[unsafe_offset=t] = MI_LAB_NONE if (Int(has_bg) != 0 and v == background) else Int32(t)


def mi_fg_init_kernel(img: MiF32Ptr, lab: MiI32Ptr, n_in: Int32):
    """A binary image's start: every foreground voxel (a word other than 0) its own label."""
    var t = _gid()
    if t >= Int(n_in):
        return
    lab[unsafe_offset=t] = Int32(t) if img[unsafe_offset=t] != Float32(0) else MI_LAB_NONE


def mi_hole_init_kernel(img: MiF32Ptr, lab: MiI32Ptr, n_in: Int32, rank_in: Int32, d0_in: Int32, d1_in: Int32,
                        d2_in: Int32):
    """binary_fill_holes' start: the background takes part, its border voxels already at MI_LAB_BORDER."""
    var t = _gid()
    if t >= Int(n_in):
        return
    if img[unsafe_offset=t] != Float32(0):
        lab[unsafe_offset=t] = MI_LAB_NONE
    elif mi_on_border(t, Int(rank_in), Int(d0_in), Int(d1_in), Int(d2_in)):
        lab[unsafe_offset=t] = MI_LAB_BORDER
    else:
        lab[unsafe_offset=t] = Int32(t)


def mi_prop_kernel(img: MiF32Ptr, src: MiI32Ptr, dst: MiI32Ptr, offs: MiI32Ptr, n_off_in: Int32, same_in: Int32,
                   n_in: Int32, d0_in: Int32, d1_in: Int32, d2_in: Int32, changed: MiI32Ptr):
    var t = _gid()
    if t >= Int(n_in):
        return
    var m = mi_prop_point(img, src, t, offs, Int(n_off_in), Int(same_in) != 0, Int(d0_in), Int(d1_in), Int(d2_in))
    dst[unsafe_offset=t] = m
    if m != src[unsafe_offset=t]:
        changed[unsafe_offset=0] = Int32(1)


def mi_root_kernel(lab: MiI32Ptr, flags: MiI32Ptr, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    flags[unsafe_offset=t] = Int32(1) if lab[unsafe_offset=t] == Int32(t) else Int32(0)


def mi_count_kernel(lab: MiI32Ptr, scan: MiI32Ptr, count: MiI32Ptr, n_in: Int32):
    """count[0] = the region count: the exclusive scan's last word plus the last voxel's root flag."""
    if _gid() != 0:
        return
    var last = Int(n_in) - 1
    count[unsafe_offset=0] = scan[unsafe_offset=last] + (Int32(1) if lab[unsafe_offset=last] == Int32(last) else Int32(0))


def mi_relabel_kernel[T: DType](lab: MiI32Ptr, scan: MiI32Ptr, dst: MutPointer[Scalar[T], MutAnyOrigin], n_in: Int32):
    """The final label: 1 + the rank of the region's smallest index among the regions' (raster order)."""
    var t = _gid()
    if t >= Int(n_in):
        return
    var m = lab[unsafe_offset=t]
    dst[unsafe_offset=t] = Scalar[T](0) if m == MI_LAB_NONE else Scalar[T](Int(scan[unsafe_offset=Int(m)]) + 1)


def mi_label_max_part_kernel(lab: MiF32Ptr, part: MiI32Ptr, n_in: Int32):
    """Block k: the largest label word of chunk k as an integer, -1 for a word that is not a non-negative exact
    integer label (the refusal) ... both folded in the shared tree; part[2 k] = max, part[2 k + 1] = bad."""
    var s_max = stack_allocation[MI_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var s_bad = stack_allocation[MI_TPB, Scalar[DType.int32], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var k = Int(block_idx.x)
    var n = Int(n_in)
    var start = k * MI_CHUNK
    var stop = min(n, start + MI_CHUNK)
    var mx = Int32(0)
    var bad = Int32(0)
    var j = start + t
    while j < stop:  # small-loop(MI_LANE_STEPS elements of one lane)
        var v = lab[unsafe_offset=j]
        if not mi_label_ok(v) or v < Float32(0):
            bad = Int32(1)
        elif Int32(Int(v)) > mx:
            mx = Int32(Int(v))
        j += MI_TPB
    s_max[unsafe_offset=t] = mx
    s_bad[unsafe_offset=t] = bad
    barrier()
    var w = MI_TPB // 2
    while w >= 1:
        if t < w:
            if s_max[unsafe_offset=t + w] > s_max[unsafe_offset=t]:
                s_max[unsafe_offset=t] = s_max[unsafe_offset=t + w]
            s_bad[unsafe_offset=t] = s_bad[unsafe_offset=t] + s_bad[unsafe_offset=t + w]
        barrier()
        w = w // 2
    if t == 0:
        part[unsafe_offset=2 * k] = s_max[unsafe_offset=0]
        part[unsafe_offset=2 * k + 1] = s_bad[unsafe_offset=0]


def mi_label_max_fold_kernel(part: MiI32Ptr, y_out: MiI32Ptr, k_in: Int32):
    if _gid() != 0:
        return
    var mx = Int32(0)
    var bad = Int32(0)
    for k in range(Int(k_in)):  # small-loop(the chunks of the label image)
        if part[unsafe_offset=2 * k] > mx:
            mx = part[unsafe_offset=2 * k]
        bad += part[unsafe_offset=2 * k + 1]
    y_out[unsafe_offset=0] = mx
    y_out[unsafe_offset=1] = bad


def mi_bincount_kernel(lab: MiF32Ptr, sizes: MiI32Ptr, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    _ = Atomic.fetch_add(sizes.unsafe_offset(Int(lab[unsafe_offset=t])), Int32(1))


def mi_region_size_kernel(lab: MiI32Ptr, sizes: MiI32Ptr, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    var m = lab[unsafe_offset=t]
    if m != MI_LAB_NONE:
        _ = Atomic.fetch_add(sizes.unsafe_offset(Int(m)), Int32(1))


def mi_widen_kernel(src: MiI32Ptr, dst: MiI64Ptr, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    dst[unsafe_offset=t] = Int64(Int(src[unsafe_offset=t]))


def mi_pick_part_kernel(lab: MiI32Ptr, sizes: MiI32Ptr, keep: MiU8Ptr, part: MiU64Ptr, n_in: Int32):
    """Block k: the best (size, label) word (medimg/region_body.mojo `mi_region_key`) among the regions whose root
    lies in chunk k and that are not kept yet; 0 when none."""
    var s_key = stack_allocation[MI_TPB, Scalar[DType.uint64], address_space = AddressSpace.SHARED]()
    var t = Int(thread_idx.x)
    var k = Int(block_idx.x)
    var n = Int(n_in)
    var start = k * MI_CHUNK
    var stop = min(n, start + MI_CHUNK)
    var best = UInt64(0)
    var j = start + t
    while j < stop:  # small-loop(MI_LANE_STEPS elements of one lane)
        if lab[unsafe_offset=j] == Int32(j) and keep[unsafe_offset=j] == UInt8(0):
            var key = mi_region_key(sizes[unsafe_offset=j], j)
            if key > best:
                best = key
        j += MI_TPB
    s_key[unsafe_offset=t] = best
    barrier()
    var w = MI_TPB // 2
    while w >= 1:
        if t < w and s_key[unsafe_offset=t + w] > s_key[unsafe_offset=t]:
            s_key[unsafe_offset=t] = s_key[unsafe_offset=t + w]
        barrier()
        w = w // 2
    if t == 0:
        part[unsafe_offset=k] = s_key[unsafe_offset=0]


def mi_pick_fold_kernel(part: MiU64Ptr, keep: MiU8Ptr, k_in: Int32):
    """The best word of every chunk; its region is kept (nothing when no region is left)."""
    if _gid() != 0:
        return
    var best = UInt64(0)
    for k in range(Int(k_in)):  # small-loop(the chunks of the image)
        if part[unsafe_offset=k] > best:
            best = part[unsafe_offset=k]
    if mi_key_size(best) > 0:
        keep[unsafe_offset=mi_key_label(best)] = UInt8(1)


def mi_keep_mask_kernel(lab: MiI32Ptr, keep: MiU8Ptr, dst: MiU8Ptr, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    var m = lab[unsafe_offset=t]
    dst[unsafe_offset=t] = UInt8(0) if m == MI_LAB_NONE else keep[unsafe_offset=Int(m)]


def mi_fill_mask_kernel(img: MiF32Ptr, lab: MiI32Ptr, dst: MiU8Ptr, n_in: Int32):
    """binary_fill_holes' answer: the foreground and every background voxel not joined to the border."""
    var t = _gid()
    if t >= Int(n_in):
        return
    dst[unsafe_offset=t] = UInt8(1) if (img[unsafe_offset=t] != Float32(0) or lab[unsafe_offset=t] != MI_LAB_BORDER) else UInt8(0)


def mi_binarize_kernel(img: MiF32Ptr, dst: MiU8Ptr, n_in: Int32):
    var t = _gid()
    if t >= Int(n_in):
        return
    dst[unsafe_offset=t] = UInt8(1) if img[unsafe_offset=t] != Float32(0) else UInt8(0)


def mi_morph_kernel(src: MiU8Ptr, dst: MiU8Ptr, offs: MiI32Ptr, n_off_in: Int32, border_in: Int32,
                    dilate_in: Int32, n_in: Int32, d0_in: Int32, d1_in: Int32, d2_in: Int32, changed: MiI32Ptr):
    var t = _gid()
    if t >= Int(n_in):
        return
    var border = UInt8(1) if Int(border_in) != 0 else UInt8(0)
    var v: UInt8
    if Int(dilate_in) != 0:
        v = mi_dilate_point(src, t, offs, Int(n_off_in), border, Int(d0_in), Int(d1_in), Int(d2_in))
    else:
        v = mi_erode_point(src, t, offs, Int(n_off_in), border, Int(d0_in), Int(d1_in), Int(d2_in))
    dst[unsafe_offset=t] = v
    if v != src[unsafe_offset=t]:
        changed[unsafe_offset=0] = Int32(1)


# ---------------------------------------------------------------------------------------------------- drivers


# The region words of one call: the one struct medimg/plan.mojo `MedimgRegion` (lane dedup-core, 2026-12-10; this
# copy's `__init__` was byte-identical to the CPU column's; it gains only the unused `offs_addr`).
comptime _Region = MedimgRegion


def _up_i32(ctx: DeviceContext, words: List[Int32]) raises -> DeviceBuffer[DType.int32]:
    var n = len(words)
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())), n, max(n, 1))


def _propagate(ctx: DeviceContext, img: MiF32Ptr, mut la: DeviceBuffer[DType.int32],
               mut lb: DeviceBuffer[DType.int32], offs: MiI32Ptr, r: _Region, same: Bool) raises -> Bool:
    """Steps from `la` until one changes no label; returns whether the result is in `lb`."""
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    var in_b = False
    while True:  # driver-loop: over propagation steps, until a step changes no label (one word read per step)
        ctx.enqueue_memset(flag, Int32(0))
        if in_b:
            ctx.enqueue_function[mi_prop_kernel](
                img, lb.unsafe_ptr(), la.unsafe_ptr(), offs, Int32(r.n_off), Int32(1 if same else 0), Int32(r.n),
                Int32(r.d0), Int32(r.d1), Int32(r.d2), flag.unsafe_ptr(),
                grid_dim=(_grid(r.n), 1, 1), block_dim=(MI_TPB, 1, 1))
        else:
            ctx.enqueue_function[mi_prop_kernel](
                img, la.unsafe_ptr(), lb.unsafe_ptr(), offs, Int32(r.n_off), Int32(1 if same else 0), Int32(r.n),
                Int32(r.d0), Int32(r.d1), Int32(r.d2), flag.unsafe_ptr(),
                grid_dim=(_grid(r.n), 1, 1), block_dim=(MI_TPB, 1, 1))
        in_b = not in_b
        var changed = transfer_download_list[DType.int32](ctx, flag, 1)
        if changed[0] == 0:
            break
    _ = flag^
    return in_b


def _exclusive_scan(ctx: DeviceContext, mut buf: DeviceBuffer[DType.int32], m: Int) raises:
    """Exclusive scan of buf[0:m] in place: core/fast_radix_sort.mojo's segment scan level by level (segments of
    FRS_SCAN_TPB * 4 words; three levels cover every m below 2^31), then the totals added back. Integer adds:
    exact in any grouping."""
    var nb1 = frs_scan_blocks(m)
    var b1 = ctx.enqueue_create_buffer[DType.int32](max(nb1, 1))
    ctx.enqueue_function[_frs_scan_seg_kernel](buf.unsafe_ptr(), Int32(m), b1.unsafe_ptr(), grid_dim=nb1,
                                               block_dim=FRS_SCAN_TPB)
    if nb1 > 1:
        var nb2 = frs_scan_blocks(nb1)
        var b2 = ctx.enqueue_create_buffer[DType.int32](max(nb2, 1))
        ctx.enqueue_function[_frs_scan_seg_kernel](b1.unsafe_ptr(), Int32(nb1), b2.unsafe_ptr(), grid_dim=nb2,
                                                   block_dim=FRS_SCAN_TPB)
        if nb2 > 1:
            var b3 = ctx.enqueue_create_buffer[DType.int32](1)
            ctx.enqueue_function[_frs_scan_seg_kernel](b2.unsafe_ptr(), Int32(nb2), b3.unsafe_ptr(), grid_dim=1,
                                                       block_dim=FRS_SCAN_TPB)
            ctx.enqueue_function[_frs_scan_add_kernel](b2.unsafe_ptr(), Int32(nb2), b3.unsafe_ptr(),
                                                       grid_dim=ceildiv(nb2, FRS_SCAN_TPB), block_dim=FRS_SCAN_TPB)
            ctx.synchronize()
            _ = b3^
        ctx.enqueue_function[_frs_scan_add_kernel](b1.unsafe_ptr(), Int32(nb1), b2.unsafe_ptr(),
                                                   grid_dim=ceildiv(nb1, FRS_SCAN_TPB), block_dim=FRS_SCAN_TPB)
        ctx.enqueue_function[_frs_scan_add_kernel](buf.unsafe_ptr(), Int32(m), b1.unsafe_ptr(),
                                                   grid_dim=ceildiv(m, FRS_SCAN_TPB), block_dim=FRS_SCAN_TPB)
        ctx.synchronize()
        _ = b2^
    ctx.synchronize()
    _ = b1^


def _store[D: DType](ctx: DeviceContext, buf: DeviceBuffer[D], n: Int, addr: Int, dtype: Int, stays: Bool) raises:
    """The first n words of `buf` straight into the caller's array at `addr` (one copy, one wait), or, `stays`, the device
    memory the answer lives in (image/resample_device.mojo `img_stays`; lane w912). `dtype`: their MEMBER dtype."""
    if n <= 0:
        return
    if stays:
        img_stays[D](ctx, buf, addr, n, dtype)
        return
    var view = buf.create_sub_buffer[D](0, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[Scalar[D], MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


# ---------------------------------------------------------------------------------------------------- operations


def medimg_label_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises -> Int:
    """Operation 3: skimage label (int64 labels), or, for the word MI_LABEL_FEATURES, scipy.ndimage's (int32 labels of the
    connected elements that are not 0); returns the region count."""
    if p[RW_BACKGROUND_SET] == MI_LABEL_FEATURES:
        return _label[DType.int32](a, p, f, there, MEMBER_I32)
    return _label[DType.int64](a, p, f, there, MEMBER_I64)


def _label[T: DType](a: List[Int], p: List[Int], f: List[Float64], there: Int, dtype: Int) raises -> Int:
    comptime FEATURES = T == DType.int32
    var r = _Region(p)
    var n = r.n
    var ctx = process_ctx[MI_CTX_SLOT]()
    var img = img_up(ctx, a[0], n, img_there(there, 0))
    var offs = _up_i32(ctx, r.offs)
    var la = ctx.enqueue_create_buffer[DType.int32](n)
    var lb = ctx.enqueue_create_buffer[DType.int32](n)
    comptime if FEATURES:
        ctx.enqueue_function[mi_fg_init_kernel](
            img.unsafe_ptr(), la.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    else:
        var bad = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(bad, Int32(0))
        ctx.enqueue_function[mi_label_init_kernel](
            img.unsafe_ptr(), la.unsafe_ptr(), bad.unsafe_ptr(), Int32(n), Float32(f[LF_BACKGROUND]),
            Int32(p[RW_BACKGROUND_SET]), grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
        var flag = transfer_download_list[DType.int32](ctx, bad, 1)
        if flag[0] != 0:
            raise Error("ValueError: medimg.label: label_image must hold integers below 2**24 in magnitude")
    var in_b = _propagate(ctx, img.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), la, lb,
                      offs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), r, not FEATURES)
    # The label buffer is chosen by if/else, each launch with its own pointer expression: a conditional expression
    # between two device pointers reads zeros on Metal (trap sub-lane E, 2026-12-01).
    var scan = ctx.enqueue_create_buffer[DType.int32](n)
    if in_b:
        ctx.enqueue_function[mi_root_kernel](lb.unsafe_ptr(), scan.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
                                             block_dim=(MI_TPB, 1, 1))
    else:
        ctx.enqueue_function[mi_root_kernel](la.unsafe_ptr(), scan.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
                                             block_dim=(MI_TPB, 1, 1))
    _exclusive_scan(ctx, scan, n)
    var count = ctx.enqueue_create_buffer[DType.int32](1)
    if in_b:
        ctx.enqueue_function[mi_count_kernel](lb.unsafe_ptr(), scan.unsafe_ptr(), count.unsafe_ptr(), Int32(n),
                                              grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
    else:
        ctx.enqueue_function[mi_count_kernel](la.unsafe_ptr(), scan.unsafe_ptr(), count.unsafe_ptr(), Int32(n),
                                              grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
    var stays = img_there(there, 1)
    var y_out = answer_words[T](ctx, a[1], n, stays)
    if in_b:
        ctx.enqueue_function[mi_relabel_kernel[T]](lb.unsafe_ptr(), scan.unsafe_ptr(), y_out.unsafe_ptr(), Int32(n),
                                                   grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    else:
        ctx.enqueue_function[mi_relabel_kernel[T]](la.unsafe_ptr(), scan.unsafe_ptr(), y_out.unsafe_ptr(), Int32(n),
                                                   grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    var regions = transfer_download_list[DType.int32](ctx, count, 1)
    _store[T](ctx, y_out, n, a[1], dtype, stays)
    _ = img^  # read by every step above; drained by the downloads
    _ = offs^
    _ = la^
    _ = lb^
    _ = scan^
    return Int(regions[0])


def medimg_label_max_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises -> Int:
    """Operation 4: the largest label of a label image (refusing a negative or non-integral word)."""
    var n = p[BW_N]
    var kk = mi_chunks(n)
    var ctx = process_ctx[MI_CTX_SLOT]()
    var lab = img_up(ctx, a[0], n, img_there(there, 0))
    var part = ctx.enqueue_create_buffer[DType.int32](2 * kk)
    var y_out = ctx.enqueue_create_buffer[DType.int32](2)
    ctx.enqueue_function[mi_label_max_part_kernel](lab.unsafe_ptr(), part.unsafe_ptr(), Int32(n), grid_dim=(kk, 1, 1),
                                                   block_dim=(MI_TPB, 1, 1))
    ctx.enqueue_function[mi_label_max_fold_kernel](part.unsafe_ptr(), y_out.unsafe_ptr(), Int32(kk), grid_dim=(1, 1, 1),
                                                   block_dim=(1, 1, 1))
    var words = transfer_download_list[DType.int32](ctx, y_out, 2)
    _ = lab^  # read by the part above; drained by the download
    _ = part^
    if words[1] != 0:
        raise Error("ValueError: medimg.region_sizes: labels must be non-negative integers below 2**24")
    return Int(words[0])


def medimg_bincount_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 5: the voxel count of every label 0 .. K - 1 (the door sized K from operation 4)."""
    var n = p[BW_N]
    var k = p[BW_K]
    var ctx = process_ctx[MI_CTX_SLOT]()
    var lab = img_up(ctx, a[0], n, img_there(there, 0))
    var stays = img_there(there, 1)
    var sizes = ctx.enqueue_create_buffer[DType.int32](k)
    ctx.enqueue_memset(sizes, Int32(0))
    ctx.enqueue_function[mi_bincount_kernel](lab.unsafe_ptr(), sizes.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
                                             block_dim=(MI_TPB, 1, 1))
    var wide = answer_words[DType.int64](ctx, a[1], k, stays)
    ctx.enqueue_function[mi_widen_kernel](sizes.unsafe_ptr(), wide.unsafe_ptr(), Int32(k), grid_dim=(_grid(k), 1, 1),
                                          block_dim=(MI_TPB, 1, 1))
    _store[DType.int64](ctx, wide, k, a[1], MEMBER_I64, stays)
    _ = lab^  # read by the count above; drained by the download
    _ = sizes^


def medimg_largest_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 6: MONAI get_largest_connected_component_mask."""
    var r = _Region(p)
    var n = r.n
    var picks = p[RW_NUM_COMPONENTS]
    var ctx = process_ctx[MI_CTX_SLOT]()
    var img = img_up(ctx, a[0], n, img_there(there, 0))
    var offs = _up_i32(ctx, r.offs)
    var la = ctx.enqueue_create_buffer[DType.int32](n)
    var lb = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[mi_fg_init_kernel](img.unsafe_ptr(), la.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
                                            block_dim=(MI_TPB, 1, 1))
    var in_b = _propagate(ctx, img.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), la, lb,
                      offs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), r, False)
    # The label buffer is chosen by if/else, each launch with its own pointer expression: a conditional expression
    # between two device pointers reads zeros on Metal (trap sub-lane E, 2026-12-01).
    var sizes = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_memset(sizes, Int32(0))
    if in_b:
        ctx.enqueue_function[mi_region_size_kernel](lb.unsafe_ptr(), sizes.unsafe_ptr(), Int32(n),
                                                    grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    else:
        ctx.enqueue_function[mi_region_size_kernel](la.unsafe_ptr(), sizes.unsafe_ptr(), Int32(n),
                                                    grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    var keep = ctx.enqueue_create_buffer[DType.uint8](n)
    ctx.enqueue_memset(keep, UInt8(0))
    var kk = mi_chunks(n)
    var part = ctx.enqueue_create_buffer[DType.uint64](kk)
    for _ in range(picks):  # driver-loop: over the regions asked for (num_components)
        if in_b:
            ctx.enqueue_function[mi_pick_part_kernel](lb.unsafe_ptr(), sizes.unsafe_ptr(), keep.unsafe_ptr(),
                                                      part.unsafe_ptr(), Int32(n), grid_dim=(kk, 1, 1),
                                                      block_dim=(MI_TPB, 1, 1))
        else:
            ctx.enqueue_function[mi_pick_part_kernel](la.unsafe_ptr(), sizes.unsafe_ptr(), keep.unsafe_ptr(),
                                                      part.unsafe_ptr(), Int32(n), grid_dim=(kk, 1, 1),
                                                      block_dim=(MI_TPB, 1, 1))
        ctx.enqueue_function[mi_pick_fold_kernel](part.unsafe_ptr(), keep.unsafe_ptr(), Int32(kk),
                                                  grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
    var stays = img_there(there, 1)
    var mask = answer_words[DType.uint8](ctx, a[1], n, stays)
    if in_b:
        ctx.enqueue_function[mi_keep_mask_kernel](lb.unsafe_ptr(), keep.unsafe_ptr(), mask.unsafe_ptr(), Int32(n),
                                                  grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    else:
        ctx.enqueue_function[mi_keep_mask_kernel](la.unsafe_ptr(), keep.unsafe_ptr(), mask.unsafe_ptr(), Int32(n),
                                                  grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    _store[DType.uint8](ctx, mask, n, a[1], MEMBER_U8, stays)
    _ = img^  # read by every step above; drained by the download
    _ = offs^
    _ = la^
    _ = lb^
    _ = sizes^
    _ = keep^
    _ = part^


def medimg_fill_holes_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 7: scipy binary_fill_holes."""
    var r = _Region(p)
    var n = r.n
    var ctx = process_ctx[MI_CTX_SLOT]()
    var img = img_up(ctx, a[0], n, img_there(there, 0))
    var offs = _up_i32(ctx, r.offs)
    var la = ctx.enqueue_create_buffer[DType.int32](n)
    var lb = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[mi_hole_init_kernel](img.unsafe_ptr(), la.unsafe_ptr(), Int32(n), Int32(r.rank), Int32(r.d0),
                                              Int32(r.d1), Int32(r.d2), grid_dim=(_grid(n), 1, 1),
                                              block_dim=(MI_TPB, 1, 1))
    var in_b = _propagate(ctx, img.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), la, lb,
                      offs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), r, False)
    # The label buffer is chosen by if/else, each launch with its own pointer expression: a conditional expression
    # between two device pointers reads zeros on Metal (trap sub-lane E, 2026-12-01).
    var stays = img_there(there, 1)
    var mask = answer_words[DType.uint8](ctx, a[1], n, stays)
    if in_b:
        ctx.enqueue_function[mi_fill_mask_kernel](img.unsafe_ptr(), lb.unsafe_ptr(), mask.unsafe_ptr(), Int32(n),
                                                  grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    else:
        ctx.enqueue_function[mi_fill_mask_kernel](img.unsafe_ptr(), la.unsafe_ptr(), mask.unsafe_ptr(), Int32(n),
                                                  grid_dim=(_grid(n), 1, 1), block_dim=(MI_TPB, 1, 1))
    _store[DType.uint8](ctx, mask, n, a[1], MEMBER_U8, stays)
    _ = img^  # read by every step above; drained by the download
    _ = offs^
    _ = la^
    _ = lb^


def _morph_pass(ctx: DeviceContext, mut ua: DeviceBuffer[DType.uint8], mut ub: DeviceBuffer[DType.uint8],
                in_b: Bool, offs: MiI32Ptr, r: _Region, border: Int, dilate: Bool, iterations: Int) raises -> Bool:
    """`iterations` erosions or dilations (or, for iterations < 1, until one changes nothing) from the buffer
    `in_b` names; returns where the result is."""
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    var cur = in_b
    var done = 0
    while True:  # driver-loop: over the iterations (a parameter), or over steps until one changes no word
        ctx.enqueue_memset(flag, Int32(0))
        if cur:
            ctx.enqueue_function[mi_morph_kernel](
                ub.unsafe_ptr(), ua.unsafe_ptr(), offs, Int32(r.n_off), Int32(border), Int32(1 if dilate else 0),
                Int32(r.n), Int32(r.d0), Int32(r.d1), Int32(r.d2), flag.unsafe_ptr(),
                grid_dim=(_grid(r.n), 1, 1), block_dim=(MI_TPB, 1, 1))
        else:
            ctx.enqueue_function[mi_morph_kernel](
                ua.unsafe_ptr(), ub.unsafe_ptr(), offs, Int32(r.n_off), Int32(border), Int32(1 if dilate else 0),
                Int32(r.n), Int32(r.d0), Int32(r.d1), Int32(r.d2), flag.unsafe_ptr(),
                grid_dim=(_grid(r.n), 1, 1), block_dim=(MI_TPB, 1, 1))
        cur = not cur
        done += 1
        if iterations >= 1:
            if done >= iterations:
                break
        else:
            var changed = transfer_download_list[DType.int32](ctx, flag, 1)
            if changed[0] == 0:
                break
    ctx.synchronize()
    _ = flag^
    return cur


def medimg_morph_device(a: List[Int], p: List[Int], f: List[Float64], there: Int = 0) raises:
    """Operation 8: scipy binary_erosion, binary_dilation, binary_opening, binary_closing."""
    var r = _Region(p)
    var n = r.n
    var kind = p[RW_KIND]
    var iterations = p[RW_ITERATIONS]
    var border = p[RW_BORDER]
    var ctx = process_ctx[MI_CTX_SLOT]()
    var img = img_up(ctx, a[0], n, img_there(there, 0))
    var offs = _up_i32(ctx, r.offs)
    var ua = ctx.enqueue_create_buffer[DType.uint8](n)
    var ub = ctx.enqueue_create_buffer[DType.uint8](n)
    ctx.enqueue_function[mi_binarize_kernel](img.unsafe_ptr(), ua.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
                                             block_dim=(MI_TPB, 1, 1))
    var in_b = False
    if kind == MI_MORPH_ERODE or kind == MI_MORPH_OPEN:
        in_b = _morph_pass(ctx, ua, ub, in_b, offs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), r, border,
                           False, iterations)
    if kind == MI_MORPH_DILATE or kind == MI_MORPH_OPEN or kind == MI_MORPH_CLOSE:
        in_b = _morph_pass(ctx, ua, ub, in_b, offs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), r, border,
                           True, iterations)
    if kind == MI_MORPH_CLOSE:
        in_b = _morph_pass(ctx, ua, ub, in_b, offs.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), r, border,
                           False, iterations)
    if in_b:
        _store[DType.uint8](ctx, ub, n, a[1], MEMBER_U8, img_there(there, 1))
    else:
        _store[DType.uint8](ctx, ua, n, a[1], MEMBER_U8, img_there(there, 1))
    _ = img^  # read by the binarize above; drained by the download
    _ = offs^
    _ = ua^
    _ = ub^
