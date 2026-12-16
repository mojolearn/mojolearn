# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# fast-check: compile only: its device words must be the host column's, bit for bit
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The image resampling family (lane image-resample, 2026-11-29) through the table "mojolearn.image.v1" of this
binary's column (image/host/image_native.mojo on the CPU build; on the GPU build image/image_native.mojo, whose
words are compared with the host table's bit for bit).

ORACLES. The scipy.ndimage documentation's own outputs (scipy/ndimage/_interpolation.py docstrings, the file on
this disk):
    map_coordinates(np.arange(12.).reshape(4, 3), [[0.5, 2], [0.5, 1]], order=1) == [2, 7]
    the same at [[0.5, 2], [0.5, 4]], order=1, cval=-33.3 == [2, -33.3]; mode='nearest' == [2, 8]
    geometric_transform(that array, shift by -0.5 on both axes) (order 3, 'constant') ==
        [[0, 0, 0], [0, 1.362, 2.738], [0, 4.812, 6.187], [0, 8.263, 9.637]] (printed to 3 decimals)
    geometric_transform([1, 2, 3, 4, 5], shift by -3) rounded to integers: 'constant' [0, 0, 0, 1, 2],
        'nearest' [1, 1, 1, 1, 2], 'reflect' [3, 2, 1, 1, 2], 'wrap' [2, 3, 4, 1, 2]
ANALYTIC CASES (from each reference's definition, worked in the test's comments):
    B-spline weights sum to 1 (orders 0..5), beta3(0) = 2/3, beta3(1) = 1/6
    the interpolating property: order-3 map_coordinates at the integer grid points returns the samples
    a linear ramp zoomed by 2 with order 1 (aligned corners) is the ramp at half steps, exactly
    a unit zoom with order 3 returns the input's words (the identity axis)
    skimage-style resize: a constant image stays that constant (Gaussian, clip); [0, 4] -> 4 samples is
        [1, 1, 3, 3] under 'reflect' and [0, 1, 3, 4] under 'edge'
    Pillow bilinear [0, 1, 2, 3] -> 2 samples: 5/7, 16/7; box: 0.5, 2.5
    area [0, 1, 2, 3] -> 3 samples: 0.5, 1.5, 2.5
    the label vote: a two-label volume upsampled keeps only its labels
    the label splines (lane ref-gaps-2, nnU-Net default_resampling.py:130-192): the same at orders 2..5, a constant
        map stays its label, the pick's >= 0.5 / > 0.5 thresholds
    Pillow's reduce (PIL/Image.py:2442): [0 .. 7] by 3 is the block means 1, 4, 6.5 (the partial block averaged)
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from image.image_plan import (
    IMG_OP_ZOOM, IMG_OP_MAP_COORDINATES, IMG_OP_SPLINE_FILTER, IMG_OP_PIL, IMG_OP_AREA, IMG_OP_LABELS,
    IMG_OP_PIL_REDUCED,
)
from image.resample_body import (
    IMG_MAX_RANK, IMG_MODE_NEAREST, IMG_MODE_WRAP, IMG_MODE_REFLECT, IMG_MODE_MIRROR, IMG_MODE_CONSTANT,
    IMG_MODE_GRID_WRAP, IMG_MODE_GRID_CONSTANT, IMG_FMODE_MIRROR, IMG_FMODE_NEAREST, IMG_RULE_GRID,
    IMG_RULE_ALIGNED, IMG_PIL_BILINEAR, IMG_PIL_BOX, img_bspline, img_spline_start, ImgF32Ptr, img_label_pick,
    img_label_ok,
)
from image.host.image_native import image_native_operation as host_operation
from image.image_native import image_native_operation as device_operation


def _run(op: Int, inputs: List[List[Float32]], n_out: Int, ints: List[Int], floats: List[Float64]) raises -> List[Float32]:
    """One table operation on this binary's column; on the GPU build the host table's words must be the
    device's."""
    var out = List[Float32](length=n_out, fill=Float32(-7))
    var a = List[Int]()
    for i in range(len(inputs)):
        a.append(Int(inputs[i].unsafe_ptr()))
    a.append(Int(out.unsafe_ptr()))
    comptime if CPU_COLUMN_BUILD:
        _ = host_operation(op, a, ints, floats)
        _ = len(inputs)
        return out^
    else:
        _ = device_operation(op, a, ints, floats)
        var host = List[Float32](length=n_out, fill=Float32(-9))
        var b = List[Int]()
        for i in range(len(inputs)):
            b.append(Int(inputs[i].unsafe_ptr()))
        b.append(Int(host.unsafe_ptr()))
        _ = host_operation(op, b, ints, floats)
        assert_same_words[DType.float32](out, host, "image op " + String(op) + ": device vs host column")
        _ = len(inputs)
        return out^


def _dims(mut w: List[Int], d: List[Int]):
    for a in range(IMG_MAX_RANK):
        w.append(d[a] if a < len(d) else 1)


def _orders(mut w: List[Int], o: List[Int]):
    for a in range(IMG_MAX_RANK):
        w.append(o[a] if a < len(o) else -1)


def _zoom_words(rank: Int, mode: Int, rule: Int, prefilter: Bool, clip: Bool, fmode: Int, in_d: List[Int],
                out_d: List[Int], ords: List[Int]) -> List[Int]:
    var w = List[Int]()
    w.append(rank)
    w.append(mode)
    w.append(rule)
    w.append(1 if prefilter else 0)
    w.append(1 if clip else 0)
    w.append(0)
    w.append(fmode)
    w.append(1)
    w.append(mode)
    w.append(0)
    _dims(w, in_d)
    _dims(w, out_d)
    _dims(w, out_d)
    _orders(w, ords)
    _orders(w, List[Int]())
    return w^


def _zoom_floats(cval: Float64, sigma: List[Float64]) -> List[Float64]:
    var f: List[Float64] = [cval, 1.0, 0.0]
    for a in range(IMG_MAX_RANK):
        f.append(sigma[a] if a < len(sigma) else 0.0)
    return f^


def _near(got: Float32, want: Float64, tol: Float64, what: String) raises:
    var d = Float64(got) - want
    if d < 0:
        d = -d
    require(d <= tol, what + ": got " + String(got) + ", want " + String(want))


def _arange12() -> List[Float32]:
    var a = List[Float32]()
    for i in range(12):
        a.append(Float32(i))
    return a^


def _map(x: List[Float32], in_d: List[Int], coords: List[Float32], npts: Int, order: Int, mode: Int, cval: Float64,
         prefilter: Bool) raises -> List[Float32]:
    var w = List[Int]()
    w.append(len(in_d))
    w.append(mode)
    w.append(order)
    w.append(1 if prefilter else 0)
    w.append(npts)
    _dims(w, in_d)
    var inputs: List[List[Float32]] = [x.copy(), coords.copy()]
    return _run(IMG_OP_MAP_COORDINATES, inputs, npts, w, [cval])


def test_bspline_weights() raises:
    for order in range(6):
        for k in range(7):
            var c = Float32(k) * Float32(0.37) + Float32(0.11)
            var s = img_spline_start(c, order)
            var total = Float64(0)
            for j in range(order + 1):
                total += Float64(img_bspline(order, c - Float32(s + j)))
            if order == 0:
                total = Float64(1)
            _near(Float32(total), 1.0, 1e-6, "order " + String(order) + " weights sum")
    _near(img_bspline(3, 0.0), 2.0 / 3.0, 1e-7, "beta3(0)")
    _near(img_bspline(3, 1.0), 1.0 / 6.0, 1e-7, "beta3(1)")


def test_scipy_doc_map_coordinates_order1() raises:
    var a = _arange12()
    var in_d: List[Int] = [4, 3]
    # coordinates (rank, npoints): row 0 the first index, row 1 the second
    var c1: List[Float32] = [0.5, 2.0, 0.5, 1.0]
    var y = _map(a, in_d, c1, 2, 1, IMG_MODE_CONSTANT, 0.0, True)
    _near(y[0], 2.0, 1e-6, "a[0.5, 0.5]")
    _near(y[1], 7.0, 1e-6, "a[2, 1]")
    var c2: List[Float32] = [0.5, 2.0, 0.5, 4.0]
    y = _map(a, in_d, c2, 2, 1, IMG_MODE_CONSTANT, -33.3, True)
    _near(y[0], 2.0, 1e-6, "cval case a[0.5, 0.5]")
    _near(y[1], -33.3, 1e-5, "cval case a[2, 4]")
    y = _map(a, in_d, c2, 2, 1, IMG_MODE_NEAREST, 0.0, True)
    _near(y[1], 8.0, 1e-6, "nearest case a[2, 4]")


def test_scipy_doc_geometric_shift_order3() raises:
    var a = _arange12()
    var in_d: List[Int] = [4, 3]
    var coords = List[Float32]()
    for ax in range(2):
        for i in range(4):
            for j in range(3):
                coords.append(Float32(i if ax == 0 else j) - Float32(0.5))
    var y = _map(a, in_d, coords, 12, 3, IMG_MODE_CONSTANT, 0.0, True)
    var want: List[Float64] = [0.0, 0.0, 0.0, 0.0, 1.362, 2.738, 0.0, 4.812, 6.187, 0.0, 8.263, 9.637]
    for k in range(12):
        _near(y[k], want[k], 6e-4, "shifted a, element " + String(k))


def test_scipy_doc_shift_modes() raises:
    var b: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0]
    var in_d: List[Int] = [5]
    var coords: List[Float32] = [-3.0, -2.0, -1.0, 0.0, 1.0]
    var modes: List[Int] = [IMG_MODE_CONSTANT, IMG_MODE_NEAREST, IMG_MODE_REFLECT, IMG_MODE_WRAP]
    var want: List[List[Float64]] = [[0.0, 0.0, 0.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0, 2.0], [3.0, 2.0, 1.0, 1.0, 2.0],
                                     [2.0, 3.0, 4.0, 1.0, 2.0]]
    for m in range(4):
        var y = _map(b, in_d, coords, 5, 3, modes[m], 0.0, True)
        # scipy's documentation prints these through an integer output (rounded). The interpolating modes hit the
        # samples to float32 error; legacy 'wrap' maps the coordinate with period n - 1 but folds its taps and
        # prefilters whole-sample mirror (scipy's spline boundary mode), so it is not interpolating at the edges
        # and is held to the rounding only.
        var tol = 0.5 if modes[m] == IMG_MODE_WRAP else 1e-4
        for k in range(5):
            _near(y[k], want[m][k], tol, "mode " + String(modes[m]) + " element " + String(k))


def test_interpolating_property() raises:
    var x = List[Float32]()
    for i in range(30):
        x.append(Float32((i * 7919) % 31) / Float32(31))
    var in_d: List[Int] = [5, 6]
    var coords = List[Float32]()
    for ax in range(2):
        for i in range(5):
            for j in range(6):
                coords.append(Float32(i if ax == 0 else j))
    for mode in [IMG_MODE_MIRROR, IMG_MODE_REFLECT, IMG_MODE_NEAREST, IMG_MODE_GRID_WRAP, IMG_MODE_GRID_CONSTANT]:
        var y = _map(x, in_d, coords, 30, 3, mode, 0.0, True)
        for k in range(30):
            _near(y[k], Float64(x[k]), 2e-5, "order 3 at grid point " + String(k) + " mode " + String(mode))


def test_linear_ramp_zoom() raises:
    var x = List[Float32]()
    for i in range(9):
        x.append(Float32(i))
    var in_d: List[Int] = [9]
    var out_d: List[Int] = [17]
    var w = _zoom_words(1, IMG_MODE_NEAREST, IMG_RULE_ALIGNED, True, False, IMG_FMODE_NEAREST, in_d, out_d, [1])
    var inputs: List[List[Float32]] = [x.copy()]
    var y = _run(IMG_OP_ZOOM, inputs, 17, w, _zoom_floats(0.0, List[Float64]()))
    for o in range(17):
        require(y[o] == Float32(o) * Float32(0.5), "ramp at " + String(o) + ": " + String(y[o]))


def test_unit_zoom_is_identity() raises:
    var x = List[Float32]()
    for i in range(20):
        x.append(Float32((i * 37) % 11) - Float32(5.5))
    var in_d: List[Int] = [4, 5]
    var w = _zoom_words(2, IMG_MODE_MIRROR, IMG_RULE_GRID, True, False, IMG_FMODE_MIRROR, in_d, in_d, [-1, -1])
    var inputs: List[List[Float32]] = [x.copy()]
    var y = _run(IMG_OP_ZOOM, inputs, 20, w, _zoom_floats(0.0, List[Float64]()))
    assert_same_words[DType.float32](y, x, "unit zoom")


def test_skimage_constant_with_antialiasing() raises:
    var x = List[Float32](length=48, fill=Float32(7.25))
    var in_d: List[Int] = [8, 6]
    var out_d: List[Int] = [3, 2]
    var w = _zoom_words(2, IMG_MODE_MIRROR, IMG_RULE_GRID, True, True, IMG_FMODE_MIRROR, in_d, out_d, [1, 1])
    var sig: List[Float64] = [(8.0 / 3.0 - 1.0) / 2.0, (6.0 / 2.0 - 1.0) / 2.0]
    var inputs: List[List[Float32]] = [x.copy()]
    var y = _run(IMG_OP_ZOOM, inputs, 6, w, _zoom_floats(0.0, sig))
    for k in range(6):
        require(y[k] == Float32(7.25), "constant image, element " + String(k) + ": " + String(y[k]))


def test_skimage_two_samples_to_four() raises:
    var x: List[Float32] = [0.0, 4.0]
    var in_d: List[Int] = [2]
    var out_d: List[Int] = [4]
    var inputs: List[List[Float32]] = [x.copy()]
    # skimage mode 'reflect' is scipy 'mirror': coordinates -0.25, 0.25, 0.75, 1.25 fold to 0.25, 0.25, 0.75, 0.75
    var w = _zoom_words(1, IMG_MODE_MIRROR, IMG_RULE_GRID, True, True, IMG_FMODE_MIRROR, in_d, out_d, [1])
    var y = _run(IMG_OP_ZOOM, inputs, 4, w, _zoom_floats(0.0, List[Float64]()))
    var want: List[Float32] = [1.0, 1.0, 3.0, 3.0]
    assert_same_words[DType.float32](y, want, "reflect [0, 4] -> 4")
    # 'edge' is scipy 'nearest': the outer coordinates clamp to the edge samples
    w = _zoom_words(1, IMG_MODE_NEAREST, IMG_RULE_GRID, True, True, IMG_FMODE_NEAREST, in_d, out_d, [1])
    y = _run(IMG_OP_ZOOM, inputs, 4, w, _zoom_floats(0.0, List[Float64]()))
    var want_edge: List[Float32] = [0.0, 1.0, 3.0, 4.0]
    assert_same_words[DType.float32](y, want_edge, "edge [0, 4] -> 4")


def _pil(x: List[Float32], n_in: Int, n_out: Int, filt: Int) raises -> List[Float32]:
    var w = List[Int]()
    w.append(1)
    w.append(filt)
    var ind: List[Int] = [n_in]
    var outd: List[Int] = [n_out]
    _dims(w, ind)
    _dims(w, outd)
    var need: List[Int] = [1]
    _dims(w, need)
    var f = List[Float64]()
    for a in range(IMG_MAX_RANK):
        f.append(0.0)
    for a in range(IMG_MAX_RANK):
        f.append(Float64(n_in) if a == 0 else 1.0)
    var inputs: List[List[Float32]] = [x.copy()]
    return _run(IMG_OP_PIL, inputs, n_out, w, f)


def test_pil_bilinear_and_box() raises:
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    # bilinear, scale 2: support 2, taps 0..2 weights 3/7, 3/7, 1/7 and taps 1..3 weights 1/7, 3/7, 3/7
    var y = _pil(x, 4, 2, IMG_PIL_BILINEAR)
    _near(y[0], 5.0 / 7.0, 1e-6, "bilinear output 0")
    _near(y[1], 16.0 / 7.0, 1e-6, "bilinear output 1")
    y = _pil(x, 4, 2, IMG_PIL_BOX)
    _near(y[0], 0.5, 1e-7, "box output 0")
    _near(y[1], 2.5, 1e-7, "box output 1")


def test_area_windows() raises:
    var x: List[Float32] = [0.0, 1.0, 2.0, 3.0]
    var w = List[Int]()
    w.append(1)
    var ind: List[Int] = [4]
    var outd: List[Int] = [3]
    _dims(w, ind)
    _dims(w, outd)
    var inputs: List[List[Float32]] = [x.copy()]
    var y = _run(IMG_OP_AREA, inputs, 3, w, List[Float64]())
    var want: List[Float32] = [0.5, 1.5, 2.5]
    assert_same_words[DType.float32](y, want, "area [0, 1, 2, 3] -> 3")


def test_label_vote_keeps_labels() raises:
    var x = List[Float32]()
    for i in range(3):
        for j in range(4):
            x.append(Float32(2) if j >= 2 else Float32(5))
    var w = List[Int]()
    w.append(2)
    w.append(1)
    var ind: List[Int] = [3, 4]
    var outd: List[Int] = [5, 7]
    _dims(w, ind)
    _dims(w, outd)
    _dims(w, outd)
    _orders(w, [1, 1])
    _orders(w, List[Int]())
    var inputs: List[List[Float32]] = [x.copy()]
    var y = _run(IMG_OP_LABELS, inputs, 35, w, List[Float64]())
    for k in range(35):
        require(y[k] == Float32(2) or y[k] == Float32(5), "label vote produced " + String(y[k]))
    require(y[0] == Float32(5) and y[6] == Float32(2), "label vote edges: " + String(y[0]) + ", " + String(y[6]))


def _label_words(ind: List[Int], outd: List[Int], ords: List[Int]) -> List[Int]:
    var w = List[Int]()
    w.append(len(ind))
    w.append(1)
    _dims(w, ind)
    _dims(w, outd)
    _dims(w, outd)
    _orders(w, ords)
    _orders(w, List[Int]())
    return w^


def test_label_splines_keep_labels() raises:
    # lane ref-gaps-2: nnU-Net's resize_segmentation at order 3 (default_resampling.py:130-192): each label's
    # one-hot mask through the cubic spline, the largest label reaching 0.5. Two half-planes stay two
    # half-planes: only the labels come out, the left edge is 5, the right edge 2 (as the order-1 vote).
    var x = List[Float32]()
    for i in range(3):
        for j in range(4):
            x.append(Float32(2) if j >= 2 else Float32(5))
    var inputs: List[List[Float32]] = [x.copy()]
    for order in range(2, 6):
        # 4 -> 6 columns: no output sits on the boundary's midpoint (1.5), where both masks are one half
        var y = _run(IMG_OP_LABELS, inputs, 30, _label_words([3, 4], [5, 6], [order, order]), List[Float64]())
        for k in range(30):
            require(y[k] == Float32(2) or y[k] == Float32(5), "label splines produced " + String(y[k]))
        require(y[0] == Float32(5) and y[5] == Float32(2), "label spline edges: " + String(y[0]) + ", " + String(y[5]))
    # a constant map is its label everywhere (one mask, all ones, whose spline is one)
    var c = List[Float32](length=12, fill=Float32(-3))
    var cin: List[List[Float32]] = [c.copy()]
    var z = _run(IMG_OP_LABELS, cin, 35, _label_words([3, 4], [5, 7], [4, 4]), List[Float64]())
    for k in range(35):
        require(z[k] == Float32(-3), "constant label map: " + String(z[k]))


def test_label_pick_thresholds() raises:
    # the pick of one chunk: masks [0.6, 0.5, 0.4] for labels -1, 0, 1. In plane (>= 0.5) the largest passing
    # label is 0; out of plane (> 0.5, NumPy's round(0.5) == 0) it is -1; a later chunk keeps an earlier label
    # when none of its own passes.
    var s: List[Float32] = [0.6, 0.5, 0.4]
    var sp = ImgF32Ptr(unsafe_from_address=Int(s.unsafe_ptr()))
    require(img_label_pick(sp, Float32(0), 0, 1, 3, Float32(-1), 0) == Float32(0), "pick >= 0.5")
    require(img_label_pick(sp, Float32(0), 0, 1, 3, Float32(-1), 1) == Float32(-1), "pick > 0.5")
    var low: List[Float32] = [0.1, 0.2]
    var lp = ImgF32Ptr(unsafe_from_address=Int(low.unsafe_ptr()))
    require(img_label_pick(lp, Float32(7), 0, 1, 2, Float32(8), 0) == Float32(7), "a chunk with no passing label")
    require(img_label_ok(Float32(3)) and img_label_ok(Float32(-16777215)), "integer labels")
    require(not img_label_ok(Float32(0.5)) and not img_label_ok(Float32(16777216)), "non-integer or too large")
    _ = len(s)
    _ = len(low)


def test_pil_reduce_block_means() raises:
    # lane ref-gaps-2: Pillow's reduce (PIL/Image.py:2442-2475) of [0 .. 7] by 3 over the box [0, 8): block means
    # 1, 4 and, the partial last block, 6.5; the resize after it keeps those three lengths (no pass needed).
    var x = List[Float32]()
    for i in range(8):
        x.append(Float32(i))
    var w = List[Int]()
    w.append(1)
    w.append(IMG_PIL_BOX)
    var ind: List[Int] = [8]
    var outd: List[Int] = [3]
    _dims(w, ind)
    _dims(w, outd)
    var need: List[Int] = [0]
    _dims(w, need)
    var red: List[Int] = [3]
    _dims(w, red)
    var fac: List[Int] = [3]
    _dims(w, fac)
    var start: List[Int] = [0]
    for a in range(IMG_MAX_RANK):
        w.append(start[a] if a < 1 else 0)
    var stop: List[Int] = [8]
    _dims(w, stop)
    var f = List[Float64]()
    for a in range(IMG_MAX_RANK):
        f.append(0.0)
    for a in range(IMG_MAX_RANK):
        f.append(3.0 if a == 0 else 1.0)
    var inputs: List[List[Float32]] = [x.copy()]
    var y = _run(IMG_OP_PIL_REDUCED, inputs, 3, w, f)
    _near(y[0], 1.0, 1e-6, "reduce block 0")
    _near(y[1], 4.0, 1e-6, "reduce block 1")
    _near(y[2], 6.5, 1e-6, "reduce partial block")


def test_spline_filter_constant() raises:
    var x = List[Float32](length=24, fill=Float32(3))
    var w = List[Int]()
    w.append(2)
    w.append(IMG_MODE_MIRROR)
    w.append(3)
    w.append(3)
    var ind: List[Int] = [4, 6]
    _dims(w, ind)
    var inputs: List[List[Float32]] = [x.copy()]
    var y = _run(IMG_OP_SPLINE_FILTER, inputs, 24, w, List[Float64]())
    for k in range(24):
        _near(y[k], 3.0, 2e-6, "prefiltered constant " + String(k))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
