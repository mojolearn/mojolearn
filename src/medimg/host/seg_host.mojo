# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The segmentation metrics on the host column (lane nf-medimg, 2026-12-01). HOST ONLY: no DeviceContext, no
kernel. Every operation is medimg/seg_device.mojo's, step for step: the same bodies (medimg/body.mojo) per element,
line and lane, the same chunk and lane-tree order for every float sum, the same finish (medimg/finish.mojo), so the
CPU column's words are the device's.

Independent units split across the host pool (core/host_parallel.mojo `host_parallelize`, the task count from
`host_predict_task_count_work`): contiguous ranges of voxels for the edges, the transform's sites and the samples;
ranges of lines for each axis of the transform; ranges of (volume, chunk) units for the reductions, each unit
reproducing the device block's MI_TPB lanes and its tree exactly; ranges of side volumes for the folds and the
percentile's sort. The task count decides WHICH THREAD computes a word, never what it computes.
"""
from std.math import ceildiv

from core.host_parallel import host_parallelize
from medimg.host.host_words import (
    mi_f32 as _f, mi_i32 as _i, mi_i64 as _l, mi_tasks as _tasks, mi_u8 as _b, mi_u32 as _u,
)
from image.ndi_distance import NDI_CHESSBOARD, NDI_EUCLIDEAN, NDI_TAXICAB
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
    mi_dice_raw, mi_percentile_rank, mi_lerp, mi_rates_row, mi_overlap_finish_row, mi_surface_finish, MI_FIN_DICE, MI_FIN_NONE,
)


# ---------------------------------------------------------------------------------------------------- overlap


def medimg_overlap_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 1 on the host column."""
    var c = p[OW_C]
    var c0 = p[OW_C0]
    if len(p) <= OW_MAPS:
        _ = _overlap_host[False, False, False](a, p, c, c0, 0, c, c)
        return
    var maps = p[OW_MAPS]
    var pred_c = p[OW_PRED_C]
    var true_c = p[OW_TRUE_C]
    var pred_map = maps & OM_PRED != 0
    var true_map = maps & OM_TRUE != 0
    var binary: Bool
    if maps & OM_ONE != 0:
        binary = _overlap_host[False, False, False](a, p, 1, 0, maps, 1, 1)
    elif pred_map and true_map:
        binary = _overlap_host[True, True, True](a, p, c, c0, maps, pred_c, true_c)
    elif pred_map:
        binary = _overlap_host[True, True, False](a, p, c, c0, maps, pred_c, true_c)
    elif true_map:
        binary = _overlap_host[True, False, True](a, p, c, c0, maps, pred_c, true_c)
    elif pred_c != c or true_c != c:
        binary = _overlap_host[True, False, False](a, p, c, c0, maps, pred_c, true_c)
    else:
        binary = _overlap_host[False, False, False](a, p, c, c0, maps, c, c)
    if binary:
        return
    if pred_map and true_map:
        _raw_dice_host[True, True](a, p, pred_c, true_c)
    elif pred_map:
        _raw_dice_host[True, False](a, p, pred_c, true_c)
    elif true_map:
        _raw_dice_host[False, True](a, p, pred_c, true_c)
    else:
        _raw_dice_host[False, False](a, p, pred_c, true_c)


def _raw_dice_host[PRED_MAP: Bool, TRUE_MAP: Bool](a: List[Int], p: List[Int], pred_c: Int, true_c: Int):
    """compute_dice by MONAI's reading of any word (medimg/body.mojo `mi_raw_lane`), run where a one-hot word was neither 0 nor 1:
    the device blocks' lanes, their tree, the chunk folds and the finish."""
    var c0 = p[OW_C0]
    var n = p[OW_N]
    var cs = p[OW_C] - c0
    var groups = p[OW_B] * cs
    var kk = mi_chunks(n)
    var yp = a[0]
    var yt = a[1]
    var dst = a[3]
    var ignore_empty = p[OW_FINISH] == MI_FIN_DICE
    var sums = List[Float32](length=2 * groups * kk, fill=Float32(0))
    var held = List[Int32](length=groups * kk, fill=Int32(0))
    var units = groups * kk
    var sp = Int(sums.unsafe_ptr())
    var hp = Int(held.unsafe_ptr())
    var tasks = _tasks(units, MI_CHUNK)
    var chunk = ceildiv(max(units, 1), tasks)

    def task(u0: Int) {imm yp, imm yt, imm sp, imm hp, imm units, imm chunk, imm kk, imm n, imm cs, imm c0, imm pred_c, imm true_c}:
        var lane_truth = List[Float32](length=MI_TPB, fill=Float32(0))
        var lane_both = List[Float32](length=MI_TPB, fill=Float32(0))
        for u in range(u0 * chunk, min(units, (u0 + 1) * chunk)):  # native data loop (one task's chunks)
            var g = u // kk
            var k = u % kk
            var start = k * MI_CHUNK
            var stop = min(n, start + MI_CHUNK)
            var count = Int32(0)
            for t in range(MI_TPB):  # small-loop(the MI_TPB lanes of one chunk)
                var truth = Float32(0)
                var both = Float32(0)
                mi_raw_lane[PRED_MAP, TRUE_MAP](_f(yp), _f(yt), pred_c, true_c, g // cs, c0 + g % cs, n, start, stop, t, truth, both,
                                                count)
                lane_truth[t] = truth
                lane_both[t] = both
            var w = MI_TPB // 2
            while w >= 1:  # small-loop(the lane tree's eight levels)
                for t in range(w):  # small-loop(one tree level)
                    lane_truth[t] = mi_tree_add(lane_truth[t], lane_truth[t + w])
                    lane_both[t] = mi_tree_add(lane_both[t], lane_both[t + w])
                w = w // 2
            _f(sp)[unsafe_offset=2 * g * kk + k] = lane_truth[0]
            _f(sp)[unsafe_offset=(2 * g + 1) * kk + k] = lane_both[0]
            _i(hp)[unsafe_offset=u] = count

    host_parallelize(task, tasks)
    for g in range(groups):  # small-loop(per-volume fold of the chunk words)
        var count = Int64(0)
        for k in range(kk):  # small-loop(the chunks of one volume)
            count += Int64(held[g * kk + k])
        _f(dst)[unsafe_offset=g] = mi_dice_raw(mi_fold_f32(_f(sp), 2 * g * kk, kk), mi_fold_f32(_f(sp), (2 * g + 1) * kk, kk),
                                               count, ignore_empty)
    _ = len(sums)  # read through its address above
    _ = len(held)


def _overlap_host[LABELS: Bool, PRED_MAP: Bool, TRUE_MAP: Bool](a: List[Int], p: List[Int], c: Int, c0: Int, maps: Int,
                                                                pred_c: Int, true_c: Int) raises -> Bool:
    """Per (volume, chunk) unit the lanes' counts (integers: exact in any order), then per volume the chunk counts in chunk
    order. LABELS: a side is a label map (PRED_MAP, TRUE_MAP: which), or the two have other channel counts. False, with nothing
    finished, where a one-hot word is neither 0 nor 1 and `maps` (OW_MAPS) allows it (OM_RAW)."""
    var n = p[OW_N]
    var cs = c - c0
    var groups = p[OW_B] * cs
    var kk = mi_chunks(n)
    var units = groups * kk
    var part = List[Int32](length=4 * units, fill=Int32(0))
    var pp = Int(part.unsafe_ptr())
    var yp = a[0]
    var yt = a[1]
    var tasks = _tasks(units, MI_CHUNK)
    var chunk = ceildiv(max(units, 1), tasks)

    def task(u0: Int) {imm pp, imm yp, imm yt, imm units, imm chunk, imm kk, imm n, imm cs, imm c, imm c0, imm pred_c, imm true_c}:
        var dst = _i(pp)
        for u in range(u0 * chunk, min(units, (u0 + 1) * chunk)):  # native data loop (one task's chunks)
            var g = u // kk
            var k = u % kk
            var base = mi_volume(g, cs, c, c0) * n
            var start = k * MI_CHUNK
            var stop = min(n, start + MI_CHUNK)
            var tp = Int32(0)
            var fp = Int32(0)
            var fneg = Int32(0)
            var bad = Int32(0)
            for t in range(MI_TPB):  # small-loop(the MI_TPB lanes of one chunk)
                var ltp = Int32(0)
                var lfp = Int32(0)
                var lfn = Int32(0)
                var lbad = Int32(0)
                comptime if LABELS:
                    mi_label_lane[PRED_MAP, TRUE_MAP](_f(yp), _f(yt), pred_c, true_c, g // cs, c0 + g % cs, n, start, stop, t,
                                                      ltp, lfp, lfn, lbad)
                else:
                    mi_overlap_lane(_f(yp), _f(yt), base, start, stop, t, ltp, lfp, lfn, lbad)
                tp += ltp
                fp += lfp
                fneg += lfn
                bad += lbad
            dst[unsafe_offset=4 * u] = tp
            dst[unsafe_offset=4 * u + 1] = fp
            dst[unsafe_offset=4 * u + 2] = fneg
            dst[unsafe_offset=4 * u + 3] = bad

    host_parallelize(task, tasks)
    var y_out = _l(a[2])
    for g in range(groups):  # small-loop(per-volume fold of the chunk counts)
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
        if bad != 0:
            if maps & OM_RAW != 0:
                return False
            raise Error("ValueError: medimg: y_pred and y must be binarized (every value 0 or 1)")
        y_out[unsafe_offset=OC_WORDS * g] = tp
        y_out[unsafe_offset=OC_WORDS * g + 1] = fp
        y_out[unsafe_offset=OC_WORDS * g + 2] = Int64(n) - tp - fp - fneg
        y_out[unsafe_offset=OC_WORDS * g + 3] = fneg
    # the per-volume finish (the device finish kernel's body; lane cov-nf-d, 2026-12-01)
    var code = p[OW_FINISH]
    if code != MI_FIN_NONE:
        for g in range(groups):  # small-loop(per-volume finish of the counts)
            mi_overlap_finish_row(g, code, y_out, _f(a[3]))
    return True


# ---------------------------------------------------------------------------------------------------- surface


def _radix_u32(src: MiU32Ptr, tmp: MiU32Ptr, n: Int):
    """Ascending LSD radix sort of n words in place (four 8-bit passes, ending in `src`): the unique ascending
    order, so any sort gives these words."""
    var counts = List[Int](length=256, fill=0)
    var a = src
    var b = tmp
    for pass_ in range(4):  # small-loop(four 8-bit digits)
        var shift = UInt32(8 * pass_)
        for d in range(256):  # small-loop(256 bins)
            counts[d] = 0
        for i in range(n):  # native data loop (one side volume's sampled words)
            counts[Int((a[unsafe_offset=i] >> shift) & UInt32(255))] += 1
        var run = 0
        for d in range(256):  # small-loop(256 bins)
            var c = counts[d]
            counts[d] = run
            run += c
        for i in range(n):  # native data loop (one side volume's sampled words)
            var d = Int((a[unsafe_offset=i] >> shift) & UInt32(255))
            b[unsafe_offset=counts[d]] = a[unsafe_offset=i]
            counts[d] += 1
        var t = a
        a = b
        b = t


def medimg_surface_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 2 on the host column (medimg/seg_device.mojo `medimg_surface_device`, step for step)."""
    mi_check_dims(p[SW_RANK], p[SW_DIMS], p[SW_DIMS + 1], p[SW_DIMS + 2])
    var dims: List[Int] = [p[SW_DIMS], p[SW_DIMS + 1], p[SW_DIMS + 2]]
    var squares = MiSquares(f, dims)
    var metric = p[SW_METRIC] if len(p) > SW_METRIC else NDI_EUCLIDEAN
    if metric == NDI_TAXICAB:
        _surface[DType.int32, NDI_TAXICAB](a, p, f, dims, squares)
    elif metric == NDI_CHESSBOARD:
        _surface[DType.int32, NDI_CHESSBOARD](a, p, f, dims, squares)
    elif squares.wide:
        _surface[DType.int64, NDI_EUCLIDEAN](a, p, f, dims, squares)
    else:
        _surface[DType.int32, NDI_EUCLIDEAN](a, p, f, dims, squares)


def _surface[T: DType, METRIC: Int](a: List[Int], p: List[Int], f: List[Float64], dims: List[Int],
                                    squares: MiSquares) raises:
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
    var kind = p[SW_KIND]
    var directed = p[SW_DIRECTED] != 0
    var symmetric = p[SW_SYMMETRIC] != 0
    var pct = f[SF_PERCENTILE]
    var want_pct = kind == MI_KIND_HAUSDORFF and pct >= 0.0
    var yp = a[0]
    var yt = a[1]
    # the edges of both sides and the refusal of a word that is not 0 or 1
    var edges = List[UInt8](length=max(m, 1), fill=UInt8(0))
    var ep = Int(edges.unsafe_ptr())
    var tasks = _tasks(m, 8)
    var chunk = ceildiv(max(m, 1), tasks)
    var bad = List[Int32](length=tasks, fill=Int32(0))
    var bp = Int(bad.unsafe_ptr())

    def edge_task(u: Int) {imm ep, imm bp, imm yp, imm yt, imm m, imm chunk, imm gn, imm n, imm cs, imm c, imm c0,
                           imm rank, imm d0, imm d1, imm d2}:
        var e = _b(ep)
        var flag = _i(bp)
        for t in range(u * chunk, min(m, (u + 1) * chunk)):  # native data loop (one task's voxels)
            var side = t // gn
            var rem = t % gn
            var g = rem // n
            var i = rem % n
            var base = mi_volume(g, cs, c, c0) * n
            var src = _f(yp) if side == 0 else _f(yt)
            if mi_binary(src[unsafe_offset=base + i]) < 0:
                flag[unsafe_offset=u] = Int32(1)
            e[unsafe_offset=t] = UInt8(1) if mi_edge(src, base, i, rank, d0, d1, d2) else UInt8(0)

    host_parallelize(edge_task, tasks)
    for u in range(tasks):  # small-loop(one refusal word per task)
        if bad[u] != 0:
            raise Error("ValueError: medimg: y_pred and y must be binarized (every value 0 or 1)")
    # the squared distance transform, axis by axis (ascending)
    # every word is written before it is read: the sites below, a line's scratch and its answer by the line itself
    var fa = List[Scalar[T]](unsafe_uninit_length=max(m, 1))
    var fb = List[Scalar[T]](unsafe_uninit_length=max(m, 1))
    var vv = List[Int32](unsafe_uninit_length=max(m, 1))
    var zz = List[Int32](unsafe_uninit_length=max(m, 1))
    var fap: MutPointer[Scalar[T], MutAnyOrigin] = fa.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var fbp: MutPointer[Scalar[T], MutAnyOrigin] = fb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var vp: MiI32Ptr = vv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var zp: MiI32Ptr = zz.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def init_task(u: Int) {imm ep, imm fap, imm m, imm chunk, imm gn}:
        var e = _b(ep)
        for t in range(u * chunk, min(m, (u + 1) * chunk)):  # native data loop (one task's voxels)
            var side = t // gn
            var other = (1 - side) * gn + t % gn
            fap[unsafe_offset=t] = Scalar[T](0) if e[unsafe_offset=other] != 0 else Scalar[T](-1)

    host_parallelize(init_task, tasks)
    var in_b = False
    var strides = List[Int](length=3, fill=1)
    strides[0] = d1 * d2
    strides[1] = d2
    for ax in range(3):  # driver-loop: over the spatial axes (at most MI_MAX_RANK)
        var na = dims[ax]
        if na <= 1:
            continue
        var lines = m // na
        var w = squares.weights[ax]
        var stride = strides[ax]
        var src = fbp if in_b else fap
        var dst = fap if in_b else fbp
        var ltasks = _tasks(lines, 4 * na)
        var lchunk = ceildiv(max(lines, 1), ltasks)

        def line_task(u: Int) {imm src, imm dst, imm vp, imm zp, imm lines, imm lchunk, imm na, imm stride, imm w}:
            for l in range(u * lchunk, min(lines, (u + 1) * lchunk)):  # native data loop (one task's lines)
                mi_axis_line[T, METRIC](src, dst, vp.unsafe_offset(l * na), zp.unsafe_offset(l * na), mi_line_base(l, stride, na),
                                        stride, na, w)

        host_parallelize(line_task, ltasks)
        in_b = not in_b
    # the sampled distances, and the sort words of a percentile
    var dist = List[Float32](length=max(m, 1), fill=Float32(0))
    var dp = Int(dist.unsafe_ptr())
    var sq = fbp if in_b else fap
    var root = squares.root

    def sample_task(u: Int) {imm sq, imm root, imm ep, imm dp, imm m, imm chunk}:
        var e = _b(ep)
        var d = _f(dp)
        for t in range(u * chunk, min(m, (u + 1) * chunk)):  # native data loop (one task's voxels)
            d[unsafe_offset=t] = mi_distance_in[METRIC](Int(sq[unsafe_offset=t]), root) if e[unsafe_offset=t] != 0 else Float32(0)

    host_parallelize(sample_task, tasks)
    # per (side volume, chunk) unit: the device block's lanes and its tree
    var kk = mi_chunks(n)
    var units = parts * kk
    var pcnt = List[Int32](length=max(units, 1), fill=Int32(0))
    var psum = List[Float32](length=max(units, 1), fill=Float32(0))
    var pmax = List[UInt32](length=max(units, 1), fill=UInt32(0))
    var pcp = Int(pcnt.unsafe_ptr())
    var psp = Int(psum.unsafe_ptr())
    var pmp = Int(pmax.unsafe_ptr())
    var utasks = _tasks(units, MI_CHUNK)
    var uchunk = ceildiv(max(units, 1), utasks)

    def part_task(u0: Int) {imm dp, imm ep, imm pcp, imm psp, imm pmp, imm units, imm uchunk, imm kk, imm n}:
        var lane_sum = List[Float32](length=MI_TPB, fill=Float32(0))
        var ocnt = _i(pcp)
        var osum = _f(psp)
        var omax = _u(pmp)
        for u in range(u0 * uchunk, min(units, (u0 + 1) * uchunk)):  # native data loop (one task's chunks)
            var q = u // kk
            var k = u % kk
            var start = k * MI_CHUNK
            var stop = min(n, start + MI_CHUNK)
            var cnt = Int32(0)
            var mx = UInt32(0)
            for t in range(MI_TPB):  # small-loop(the MI_TPB lanes of one chunk)
                var lc = Int32(0)
                var ls = Float32(0)
                var lm = UInt32(0)
                mi_surface_lane(_f(dp), _b(ep), q * n, start, stop, t, lc, ls, lm)
                cnt += lc
                lane_sum[t] = ls
                if lm > mx:
                    mx = lm
            var w = MI_TPB // 2
            while w >= 1:  # small-loop(the lane tree's eight levels)
                for t in range(w):  # small-loop(one tree level)
                    lane_sum[t] = mi_tree_add(lane_sum[t], lane_sum[t + w])
                w = w // 2
            ocnt[unsafe_offset=u] = cnt
            osum[unsafe_offset=u] = lane_sum[0]
            omax[unsafe_offset=u] = mx

    host_parallelize(part_task, utasks)
    var cnt = List[Int64](length=max(parts, 1), fill=Int64(0))
    var sums = List[Float32](length=max(parts, 1), fill=Float32(0))
    var value = List[Float32](length=max(parts, 1), fill=Float32(0))
    for q in range(parts):  # small-loop(per side volume fold of the chunk words)
        var total = Int64(0)
        var mx = UInt32(0)
        for k in range(kk):  # small-loop(the chunks of one volume)
            total += Int64(pcnt[q * kk + k])
            if pmax[q * kk + k] > mx:
                mx = pmax[q * kk + k]
        cnt[q] = total
        sums[q] = mi_fold_f32(_f(psp), q * kk, kk)
        value[q] = mi_word(mx)
    if want_pct:
        var q32 = Float32(pct / 100.0)
        var vlp = Int(value.unsafe_ptr())
        var cp = Int(cnt.unsafe_ptr())
        var qtasks = _tasks(parts, n)
        var qchunk = ceildiv(max(parts, 1), qtasks)

        def pct_task(u: Int) {imm dp, imm ep, imm vlp, imm cp, imm parts, imm qchunk, imm n, imm q32}:
            var keys = List[UInt32](length=max(n, 1), fill=UInt32(0))
            var tmp = List[UInt32](length=max(n, 1), fill=UInt32(0))
            var vals = _f(vlp)
            var counts = _l(cp)
            for q in range(u * qchunk, min(parts, (u + 1) * qchunk)):  # native data loop (one task's side volumes)
                var total = Int(counts[unsafe_offset=q])
                if total <= 0:
                    continue
                var e = _b(ep)
                var d = _f(dp)
                var at = 0
                for i in range(n):  # native data loop (one side volume's voxels)
                    if e[unsafe_offset=q * n + i] != 0:
                        keys[at] = mi_bits(d[unsafe_offset=q * n + i])
                        at += 1
                var kp = MiU32Ptr(unsafe_from_address=Int(keys.unsafe_ptr()))
                _radix_u32(kp, MiU32Ptr(unsafe_from_address=Int(tmp.unsafe_ptr())), total)
                var lo = 0
                var hi = 0
                var wq = Float32(0)
                mi_percentile_rank(total, q32, lo, hi, wq)
                vals[unsafe_offset=q] = mi_lerp(mi_word(keys[lo]), mi_word(keys[hi]), wq)

        host_parallelize(pct_task, qtasks)
    var y_out = _f(a[2])
    var hausdorff = kind == MI_KIND_HAUSDORFF
    var flag = directed if hausdorff else symmetric
    for g in range(groups):  # small-loop(per-volume finish)
        var g1 = groups + g
        y_out[unsafe_offset=g] = mi_surface_finish(hausdorff, flag, cnt[g], cnt[g1], sums[g], sums[g1], value[g], value[g1])
    _ = len(edges)
    _ = len(fa)
    _ = len(fb)
    _ = len(vv)
    _ = len(zz)
    _ = len(dist)
    _ = len(pcnt)
    _ = len(psum)
    _ = len(pmax)
    _ = len(bad)


def medimg_rates_host(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 14 on the host column: the rows split across the host pool, each row by `mi_rates_row` (the device
    kernel's body; lane cov-nf-d, 2026-12-01)."""
    var rows = p[KW_ROWS]
    if rows <= 0:
        return
    var code = p[KW_CODE]
    var src = a[0]
    var dst = a[1]
    var tasks = _tasks(rows, 32)
    var chunk = ceildiv(rows, tasks)

    def task(u: Int) {imm src, imm dst, imm rows, imm chunk, imm code}:
        for r in range(u * chunk, min(rows, (u + 1) * chunk)):  # native data loop (one task's rows)
            mi_rates_row(r, code, _f(src), _f(dst))

    host_parallelize(task, tasks)
