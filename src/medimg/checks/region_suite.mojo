# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Connected regions and binary morphology of the medimg family (lane nf-medimg, 2026-12-01) through the table
"mojolearn.medimg.v1" of this binary's column (the host table on the CPU build; on the GPU build the device table,
compared with the host table's words). The standalone wrapper is medimg/checks/region_check.mojo (`main`).

ORACLES (worked here, no external library):
    a 3 x 4 image labelled with connectivity 1: four regions numbered in raster order of their first voxel; with
        full connectivity the diagonal voxel joins the first region (three regions)
    region sizes of known labels: the per-label voxel counts
    two squares of 9 and 6 voxels: the largest is the 9; both with num_components 2
    a 6 x 6 ring with a 2 x 2 hole: filled, the 4 x 4 block; opened to the border, unchanged
    erosion and dilation with the cross against the definition evaluated voxel by voxel in the test; erosion is
        inside the image, the image inside its dilation
"""
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from medimg.plan import MI_OP_LABEL, MI_OP_LABEL_MAX, MI_OP_BINCOUNT, MI_OP_LARGEST, MI_OP_FILL_HOLES, MI_OP_MORPH
from medimg.plan import MI_MORPH_ERODE, MI_MORPH_DILATE
from medimg.region_body import MI_MAX_OFFSETS
from medimg.host.native import medimg_native_operation as host_operation
from medimg.native import medimg_native_operation as device_operation


@always_inline
def _code(o0: Int, o1: Int, o2: Int) -> Int:
    return (o0 + 1) * 9 + (o1 + 1) * 3 + (o2 + 1)


def _words2(h: Int, w: Int, connectivity: Int, center: Bool) -> List[Int]:
    """The region words of an h x w image with the 2-D neighbourhood of `connectivity` (and the centre)."""
    var ints: List[Int] = [2, 1, h, w]
    var codes = List[Int]()
    for o1 in range(-1, 2):
        for o2 in range(-1, 2):
            var nz = (1 if o1 != 0 else 0) + (1 if o2 != 0 else 0)
            if (nz >= 1 and nz <= connectivity) or (nz == 0 and center):
                codes.append(_code(0, o1, o2))
    ints.append(len(codes))
    for k in range(MI_MAX_OFFSETS):
        ints.append(codes[k] if k < len(codes) else 13)
    return ints^


def _run(op: Int, x: List[Float32], n_out: Int, ints: List[Int], floats: List[Float64], mut result: Int) raises -> List[UInt8]:
    """A table operation writing uint8 words (or, for op 3, Int64 labels viewed as 8 raw each)."""
    var y_out = List[UInt8](length=n_out, fill=UInt8(7))
    var a: List[Int] = [Int(x.unsafe_ptr()), Int(y_out.unsafe_ptr())]
    comptime if CPU_COLUMN_BUILD:
        result = host_operation(op, a, ints, floats)
        return y_out^
    else:
        result = device_operation(op, a, ints, floats)
        var host = List[UInt8](length=n_out, fill=UInt8(9))
        var b: List[Int] = [Int(x.unsafe_ptr()), Int(host.unsafe_ptr())]
        var host_result = host_operation(op, b, ints, floats)
        require(host_result == result, "medimg op " + String(op) + ": device and host results differ")
        assert_same_words[DType.uint8](y_out, host, "medimg op " + String(op) + ": device vs host column")
        return y_out^


def _labels_of(raw: List[UInt8], n: Int) -> List[Int]:
    var p = raw.unsafe_ptr().unsafe_bitcast[Int64]()
    var y_out = List[Int]()
    for i in range(n):
        y_out.append(Int(p[i]))
    return y_out^


def test_label_numbering() raises:
    var img: List[Float32] = [1, 1, 0, 2, 0, 1, 0, 2, 3, 0, 1, 0]
    var count = 0
    var w = _words2(3, 4, 1, False)
    w.append(1)
    var raw = _run(MI_OP_LABEL, img, 8 * 12, w, [0.0], count)
    var lab = _labels_of(raw, 12)
    var want: List[Int] = [1, 1, 0, 2, 0, 1, 0, 2, 3, 0, 4, 0]
    require(count == 4, "connectivity 1: four regions, got " + String(count))
    for i in range(12):
        require(lab[i] == want[i], "connectivity 1 label at " + String(i))
    var w2 = _words2(3, 4, 2, False)
    w2.append(1)
    raw = _run(MI_OP_LABEL, img, 8 * 12, w2, [0.0], count)
    lab = _labels_of(raw, 12)
    require(count == 3 and lab[10] == 1, "full connectivity joins the diagonal voxel to region 1")


def test_region_sizes() raises:
    var lab: List[Float32] = [0, 1, 1, 2, 2, 2, 0, 0, 4]
    var one: List[Int] = [Int(lab.unsafe_ptr())]
    var top = host_operation(MI_OP_LABEL_MAX, one, [9], List[Float64]())
    comptime if not CPU_COLUMN_BUILD:
        require(device_operation(MI_OP_LABEL_MAX, one, [9], List[Float64]()) == top, "label max: device vs host")
    require(top == 4, "largest label 4")
    var unused = 0
    var raw = _run(MI_OP_BINCOUNT, lab, 8 * 5, [9, 5], List[Float64](), unused)
    var sizes = _labels_of(raw, 5)
    var want: List[Int] = [3, 2, 3, 0, 1]
    for k in range(5):
        require(sizes[k] == want[k], "size of label " + String(k))


def _square_pair() -> List[Float32]:
    var seg = List[Float32](length=100, fill=Float32(0))
    for i in range(1, 4):
        for j in range(1, 4):
            seg[i * 10 + j] = Float32(1)
    for i in range(6, 8):
        for j in range(6, 9):
            seg[i * 10 + j] = Float32(1)
    return seg^


def test_largest() raises:
    var seg = _square_pair()
    var unused = 0
    var w = _words2(10, 10, 2, False)
    w.append(1)
    var m = _run(MI_OP_LARGEST, seg, 100, w, List[Float64](), unused)
    var total = 0
    for i in range(100):
        total += Int(m[i])
    require(total == 9 and m[22] == UInt8(1), "the 9-voxel square is the largest")
    var w2 = _words2(10, 10, 2, False)
    w2.append(2)
    m = _run(MI_OP_LARGEST, seg, 100, w2, List[Float64](), unused)
    total = 0
    for i in range(100):
        total += Int(m[i])
    require(total == 15, "both squares with num_components 2")


def test_fill_holes() raises:
    var ring = List[Float32](length=36, fill=Float32(0))
    for i in range(1, 5):
        for j in range(1, 5):
            ring[i * 6 + j] = Float32(1)
    for i in range(2, 4):
        for j in range(2, 4):
            ring[i * 6 + j] = Float32(0)
    var unused = 0
    var f = _run(MI_OP_FILL_HOLES, ring, 36, _words2(6, 6, 1, True), List[Float64](), unused)
    for i in range(6):
        for j in range(6):
            var inside = i >= 1 and i < 5 and j >= 1 and j < 5
            require(f[i * 6 + j] == (UInt8(1) if inside else UInt8(0)), "filled ring at " + String(i * 6 + j))
    ring[2 * 6 + 1] = Float32(0)
    ring[2 * 6 + 0] = Float32(0)
    f = _run(MI_OP_FILL_HOLES, ring, 36, _words2(6, 6, 1, True), List[Float64](), unused)
    for t in range(36):
        require(f[t] == (UInt8(1) if ring[t] != Float32(0) else UInt8(0)), "an opened ring is unchanged")


def test_erosion_dilation() raises:
    var h = 7
    var w = 8
    var a = List[Float32](length=h * w, fill=Float32(0))
    for t in range(h * w):
        a[t] = Float32(1) if (t * 7919) % 10 >= 4 else Float32(0)
    var unused = 0
    var we = _words2(h, w, 1, True)
    we.append(MI_MORPH_ERODE)
    we.append(1)
    we.append(0)
    var e = _run(MI_OP_MORPH, a, h * w, we, List[Float64](), unused)
    var wd = _words2(h, w, 1, True)
    wd.append(MI_MORPH_DILATE)
    wd.append(1)
    wd.append(0)
    var d = _run(MI_OP_MORPH, a, h * w, wd, List[Float64](), unused)
    for i in range(h):
        for j in range(w):
            var t = i * w + j
            var all_on = a[t] != Float32(0)
            var any_on = a[t] != Float32(0)
            for k in range(4):
                var di = 1 if k == 0 else (-1 if k == 1 else 0)
                var dj = 1 if k == 2 else (-1 if k == 3 else 0)
                var ii = i + di
                var jj = j + dj
                var v = False
                if ii >= 0 and ii < h and jj >= 0 and jj < w:
                    v = a[ii * w + jj] != Float32(0)
                all_on = all_on and v
                any_on = any_on or v
            require(e[t] == (UInt8(1) if all_on else UInt8(0)), "erosion at " + String(t))
            require(d[t] == (UInt8(1) if any_on else UInt8(0)), "dilation at " + String(t))
            require(e[t] <= (UInt8(1) if a[t] != Float32(0) else UInt8(0)), "erosion inside the image")


def run_checks() raises:
    test_label_numbering()
    test_region_sizes()
    test_largest()
    test_fill_holes()
    test_erosion_dilation()
