# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The segmentation metrics of the medimg family (lane nf-medimg, 2026-12-01) through the table
"mojolearn.medimg.v1" of this binary's column (medimg/host/native.mojo on the CPU build; on the GPU build
medimg/native.mojo, whose words are compared with the host table's bit for bit). The standalone wrapper is
medimg/checks/seg_check.mojo (`main`).

ORACLES (derived here, no external library):
    one site on a line: the transform is w (x - q)^2 (whole numbers)
    a 2-D transform against the brute-force minimum over every site of w0 di^2 + w1 dj^2 (integer weights:
        every word exact, so the two must agree bit for bit)
    the overlap counts of two known masks; Dice 2 tp / (2 tp + fp + fn) of those counts
    two 6 x 6 squares, one shifted 3 along the last axis: Hausdorff distance exactly 3 (and 1.5 with spacing 0.5
        on that axis); the directed distance the same; the 50th percentile of the directed distances, the
        brute-force sorted surface distances' middle word
    the average surface distance of the same squares against the brute-force mean (float32 tolerance)
    torch.quantile's ranks and lerp on small exact cases: n = 6, q = 0.25 is rank 1.25, lerp(1, 3, 0.25) = 1.5
"""
from std.math import sqrt
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from image.ndi_distance import ndi_envelope_line
from medimg.body import MiI32Ptr, mi_inf
from medimg.plan import MI_OP_OVERLAP, MI_OP_SURFACE, MI_KIND_HAUSDORFF, MI_KIND_AVERAGE, MiSquares
from medimg.finish import mi_dice, mi_percentile_rank, mi_lerp, MI_FIN_NONE
from medimg.host.native import medimg_native_operation as host_operation
from medimg.native import medimg_native_operation as device_operation


def _run_f32(op: Int, x: List[Float32], y: List[Float32], n_out: Int, ints: List[Int],
             floats: List[Float64]) raises -> List[Float32]:
    """One table operation writing float32 words on this binary's column; on the GPU build the host table's words
    must be the device's."""
    var y_out = List[Float32](length=n_out, fill=Float32(-7))
    var a: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(y_out.unsafe_ptr())]
    comptime if CPU_COLUMN_BUILD:
        _ = host_operation(op, a, ints, floats)
        return y_out^
    else:
        _ = device_operation(op, a, ints, floats)
        var host = List[Float32](length=n_out, fill=Float32(-9))
        var b: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(host.unsafe_ptr())]
        _ = host_operation(op, b, ints, floats)
        assert_same_words[DType.float32](y_out, host, "medimg op " + String(op) + ": device vs host column")
        return y_out^


def _run_i64(op: Int, x: List[Float32], y: List[Float32], n_out: Int, ints: List[Int]) raises -> List[Int64]:
    var y_out = List[Int64](length=n_out, fill=Int64(-7))
    var a: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(y_out.unsafe_ptr())]
    if op == MI_OP_OVERLAP:
        # the overlap operation's fourth address is the finish metric's output (lane cov-nf-d); with MI_FIN_NONE
        # the door passes the counts' address there too (bindings/medimg_door.mojo _mi_overlap)
        a.append(Int(y_out.unsafe_ptr()))
    comptime if CPU_COLUMN_BUILD:
        _ = host_operation(op, a, ints, List[Float64]())
        return y_out^
    else:
        _ = device_operation(op, a, ints, List[Float64]())
        var host = List[Int64](length=n_out, fill=Int64(-9))
        var b: List[Int] = [Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), Int(host.unsafe_ptr())]
        if op == MI_OP_OVERLAP:
            b.append(Int(host.unsafe_ptr()))
        _ = host_operation(op, b, ints, List[Float64]())
        assert_same_words[DType.int64](y_out, host, "medimg op " + String(op) + ": device vs host column")
        return y_out^


def _square(h: Int, w: Int, r0: Int, r1: Int, c0: Int, c1: Int) -> List[Float32]:
    """A (1, 2, h, w) one-hot pair of channels: channel 1 the rectangle [r0, r1) x [c0, c1), channel 0 the rest."""
    var y_out = List[Float32](length=2 * h * w, fill=Float32(0))
    for i in range(h):
        for j in range(w):
            var inside = i >= r0 and i < r1 and j >= c0 and j < c1
            y_out[h * w + i * w + j] = Float32(1) if inside else Float32(0)
            y_out[i * w + j] = Float32(0) if inside else Float32(1)
    return y_out^


def _surface_ints(kind: Int, directed: Bool, h: Int, w: Int) -> List[Int]:
    # B, C, c0 (no background), rank 2, padded lengths (1, h, w), kind, directed, symmetric
    var ints: List[Int] = [1, 2, 1, 2, 1, h, w, kind, 1 if directed else 0, 0]
    return ints^


def _edge_cells(m: List[Float32], h: Int, w: Int, at: Int) -> List[Int]:
    """The edge cells (i * w + j) of the h x w mask at m[at ..]: foreground with a face neighbour outside or 0."""
    var y_out = List[Int]()
    for i in range(h):
        for j in range(w):
            if m[at + i * w + j] != Float32(1):
                continue
            var edge = i == 0 or i == h - 1 or j == 0 or j == w - 1
            if not edge:
                edge = (m[at + (i - 1) * w + j] != Float32(1) or m[at + (i + 1) * w + j] != Float32(1)
                        or m[at + i * w + j - 1] != Float32(1) or m[at + i * w + j + 1] != Float32(1))
            if edge:
                y_out.append(i * w + j)
    return y_out^


def _brute_directed(src: List[Int], dst: List[Int], w: Int, s0: Float64, s1: Float64) -> List[Float64]:
    var y_out = List[Float64]()
    for a in range(len(src)):
        var best = Float64(1e300)
        for b in range(len(dst)):
            var di = Float64(src[a] // w - dst[b] // w) * s0
            var dj = Float64(src[a] % w - dst[b] % w) * s1
            var d = sqrt(di * di + dj * dj)
            if d < best:
                best = d
        y_out.append(best)
    return y_out^


def test_edt_one_site() raises:
    var n = 7
    var src = List[Int32](length=n, fill=Int32(-1))
    src[2] = Int32(0)
    var dst = List[Int32](length=n, fill=Int32(-1))
    var v = List[Int32](length=n, fill=Int32(0))
    var z = List[Int32](length=n, fill=Int32(0))
    var vp = MiI32Ptr(unsafe_from_address=Int(v.unsafe_ptr()))
    ndi_envelope_line[DType.int32, False, False](
        MiI32Ptr(unsafe_from_address=Int(src.unsafe_ptr())), MiI32Ptr(unsafe_from_address=Int(dst.unsafe_ptr())),
        vp, vp, vp, MiI32Ptr(unsafe_from_address=Int(z.unsafe_ptr())), 0, 1, n, 2)
    _ = src^
    _ = v^
    _ = z^
    for x in range(n):
        require(dst[x] == Int32(2 * (x - 2) * (x - 2)), "one site: dst[" + String(x) + "] = " + String(dst[x]))


def test_whole_number_squares() raises:
    """`MiSquares`: a distance is root sqrt(sum of weights[a] k_a^2)."""
    var dims: List[Int] = [1, 5, 9]
    var one: List[Float64] = [1.0, 0.7, 0.7, -1.0]  # one spacing on the real axes: it is the root
    var s = MiSquares(one, dims)
    require(s.weights[1] == 1 and s.weights[2] == 1 and s.root == Float32(0.7) and not s.wide, "one spacing")
    var exact: List[Float64] = [1.0, 0.5, 1.5, -1.0]  # 0.5^2 (k^2 + 9 l^2)
    s = MiSquares(exact, dims)
    require(s.weights[1] == 1 and s.weights[2] == 9 and s.root == Float32(0.5) and not s.wide, "spacings 0.5 and 1.5")
    var mixed: List[Float64] = [1.0, 0.7, 3.0, -1.0]
    s = MiSquares(mixed, dims)
    var root = Float64(s.root)
    require(s.wide and abs(root * sqrt(Float64(s.weights[1])) - 0.7) < 1e-14
            and abs(root * sqrt(Float64(s.weights[2])) - 3.0) < 1e-14, "spacings 0.7 and 3")


def test_edt_2d_brute_force() raises:
    var h = 9
    var w = 11
    var sites: List[Int] = [3, 25, 26, 60, 98]
    var f = List[Int32](length=h * w, fill=Int32(-1))
    for k in range(len(sites)):
        f[sites[k]] = Int32(0)
    var g = List[Int32](length=h * w, fill=Int32(0))
    var e = List[Int32](length=h * w, fill=Int32(0))
    var v = List[Int32](length=h * w, fill=Int32(0))
    var z = List[Int32](length=h * w, fill=Int32(0))
    var fp = MiI32Ptr(unsafe_from_address=Int(f.unsafe_ptr()))
    var gp = MiI32Ptr(unsafe_from_address=Int(g.unsafe_ptr()))
    var ep = MiI32Ptr(unsafe_from_address=Int(e.unsafe_ptr()))
    var vp = MiI32Ptr(unsafe_from_address=Int(v.unsafe_ptr()))
    var zp = MiI32Ptr(unsafe_from_address=Int(z.unsafe_ptr()))
    # axis 0 (length h, stride w, weight 1), then axis 1 (length w, stride 1, weight 4)
    for line in range(w):
        ndi_envelope_line[DType.int32, False, False](fp, gp, vp, vp, vp + line * h, zp + line * h, line, w, h)
    for line in range(h):
        ndi_envelope_line[DType.int32, False, False](gp, ep, vp, vp, vp + line * w, zp + line * w, line * w, 1, w, 4)
    # fp, gp, vp and zp are the addresses of f, g, v and z: keep them alive past both passes
    _ = f^
    _ = g^
    _ = v^
    _ = z^
    for t in range(h * w):
        var best = 1 << 30
        for k in range(len(sites)):
            var di = t // w - sites[k] // w
            var dj = t % w - sites[k] % w
            best = min(best, di * di + 4 * dj * dj)
        require(e[t] == Int32(best), "2-D transform at " + String(t) + ": " + String(e[t]) + " vs " + String(best))


def test_overlap_counts_and_dice() raises:
    var y = _square(6, 6, 1, 4, 1, 4)
    var p = _square(6, 6, 2, 5, 1, 4)
    var ints: List[Int] = [1, 2, 0, 36, MI_FIN_NONE]  # OW_B, OW_C, OW_C0, OW_N, OW_FINISH
    var c = _run_i64(MI_OP_OVERLAP, p, y, 8, ints)
    # channel 1: tp = 2 x 3, fp = 3, fn = 3, tn = 36 - 12
    require(c[4] == 6 and c[5] == 3 and c[6] == 24 and c[7] == 3, "channel 1 counts")
    require(c[0] == 24 and c[1] == 3 and c[2] == 6 and c[3] == 3, "channel 0 counts")
    require(mi_dice(c[4], c[5], c[7], True) == Float32(12.0) / Float32(18.0), "dice of the counts")


def test_hausdorff_shifted_squares() raises:
    var y = _square(12, 12, 3, 9, 2, 8)
    var p = _square(12, 12, 3, 9, 5, 11)
    var sp: List[Float64] = [1.0, 1.0, 1.0, -1.0]
    var hd = _run_f32(MI_OP_SURFACE, p, y, 1, _surface_ints(MI_KIND_HAUSDORFF, False, 12, 12), sp)
    require(hd[0] == Float32(3), "Hausdorff of squares shifted by 3: " + String(hd[0]))
    var sp2: List[Float64] = [1.0, 1.0, 0.5, -1.0]
    hd = _run_f32(MI_OP_SURFACE, p, y, 1, _surface_ints(MI_KIND_HAUSDORFF, True, 12, 12), sp2)
    require(hd[0] == Float32(1.5), "directed Hausdorff with spacing 0.5: " + String(hd[0]))
    # the 50th percentile of the directed distances: n words, rank 0.5 (n - 1)
    var pe = _edge_cells(p, 12, 12, 144)
    var ye = _edge_cells(y, 12, 12, 144)
    var d = _brute_directed(pe, ye, 12, 1.0, 1.0)
    var sp3: List[Float64] = [1.0, 1.0, 1.0, 50.0]
    var med = _run_f32(MI_OP_SURFACE, p, y, 1, _surface_ints(MI_KIND_HAUSDORFF, True, 12, 12), sp3)
    var below = 0
    var above = 0
    for k in range(len(d)):
        if Float32(d[k]) < med[0]:
            below += 1
        elif Float32(d[k]) > med[0]:
            above += 1
    require(below <= len(d) // 2 and above <= len(d) // 2, "median of the directed distances")


def test_average_surface_distance() raises:
    var y = _square(10, 10, 2, 7, 2, 7)
    var p = _square(10, 10, 3, 8, 2, 7)
    var sp: List[Float64] = [1.0, 1.0, 1.0, -1.0]
    var asd = _run_f32(MI_OP_SURFACE, p, y, 1, _surface_ints(MI_KIND_AVERAGE, False, 10, 10), sp)
    var d = _brute_directed(_edge_cells(p, 10, 10, 100), _edge_cells(y, 10, 10, 100), 10, 1.0, 1.0)
    var total = Float64(0)
    for k in range(len(d)):
        total += d[k]
    var want = total / Float64(len(d))
    require(abs(Float64(asd[0]) - want) <= 1e-6 * max(1.0, want), "average surface distance " + String(asd[0])
            + " vs " + String(want))


def test_quantile_rule() raises:
    var lo = 0
    var hi = 0
    var w = Float32(0)
    mi_percentile_rank(6, Float32(0.25), lo, hi, w)
    require(lo == 1 and hi == 2 and w == Float32(0.25), "rank of q 0.25 over 6 words")
    require(mi_lerp(Float32(1), Float32(3), w) == Float32(1.5), "lerp below one half")
    require(mi_lerp(Float32(1), Float32(3), Float32(0.75)) == Float32(2.5), "lerp from one half")
    mi_percentile_rank(5, Float32(0.5), lo, hi, w)
    require(lo == 2 and hi == 2 and w == Float32(0), "an exact rank takes one word")
    require(mi_lerp(mi_inf(), mi_inf(), Float32(0.3)) == mi_inf(), "infinite words stay infinite")


def run_checks() raises:
    test_edt_one_site()
    test_edt_2d_brute_force()
    test_whole_number_squares()
    test_overlap_counts_and_dice()
    test_hausdorff_shifted_squares()
    test_average_surface_distance()
    test_quantile_rule()
