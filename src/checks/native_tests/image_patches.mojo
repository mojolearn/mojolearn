# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Image patches and pixel graphs (lane w742, 2026-12-23): both columns against scikit-learn's own definitions
(sklearn/feature_extraction/image.py) written out as plain loops here: a patch copied word by word from its place, an
image filled patch by patch in place and divided by the overlap, a graph built from the edge lists into a dense matrix.
The drawn places are worked out from Philox itself. The verify tests (core/schema/verify_lanes.d/image_features.json)
hold small answers worked by hand; these reach the shapes they do not: three axes of different lengths, a scattered
mask, several images, later counters, a seed whose high word is not 0."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from core.philox import philox4x32_10
from image.host.patches_host import grid_graph_host, patches_extract_host, patches_reconstruct_host
from image.patches_body import PatchPlan, grid_row_start
from image.patches_device import grid_graph_device, patches_extract_device, patches_reconstruct_device
from image.patches_result import GridPlan, graph_result


def _ramp(n: Int) -> List[Float32]:
    """Distinct values with both signs, exact in float32."""
    var x = List[Float32]()
    for i in range(n):
        x.append(Float32((i * 37) % 101) * Float32(0.25) - Float32(11))
    return x^


def _same(got: List[Float32], want: List[Float32], what: String) raises:
    require(len(got) == len(want), what + ": the lengths differ")
    for i in range(len(want)):
        require(got[i] == want[i], what + ": word " + String(i) + " is " + String(got[i]) + ", want "
                + String(want[i]))


def _extract(x: List[Float32], p: PatchPlan) raises -> List[Float32]:
    var y = List[Float32](length=p.patches() * p.patch_words(), fill=Float32(-99))
    comptime if CPU_COLUMN_BUILD:
        patches_extract_host(Int(x.unsafe_ptr()), p, Int(y.unsafe_ptr()))
    else:
        patches_extract_device(Int(x.unsafe_ptr()), p, Int(y.unsafe_ptr()))
    _ = len(x)
    return y^


def _copied(x: List[Float32], p: PatchPlan, m: Int, i: Int, j: Int, mut want: List[Float32]):
    for a in range(p.ph):
        for b in range(p.pw):
            for ch in range(p.c):
                want.append(x[((m * p.h + i + a) * p.w + j + b) * p.c + ch])


def test_every_patch() raises:
    var p = PatchPlan(3, 5, 7, 2, 2, 3, 20, False, UInt64(0))
    var x = _ramp(p.words_in())
    var want = List[Float32]()
    for m in range(3):
        for i in range(4):
            for j in range(5):
                _copied(x, p, m, i, j, want)
    _same(_extract(x, p), want, "every patch")


def test_drawn_patches() raises:
    var seed = (UInt64(3) << 32) | UInt64(41)
    var p = PatchPlan(2, 9, 6, 1, 3, 2, 17, True, seed)
    var x = _ramp(p.words_in())
    var want = List[Float32]()
    for m in range(2):
        for k in range(17):
            var words = philox4x32_10(SIMD[DType.uint32, 4](UInt32(k), UInt32(m), 0, 0),
                                      SIMD[DType.uint32, 2](41, 3))
            # floor(n u), u the 64-bit fraction: 7 rows and 5 columns are small enough for the high word to decide,
            # unless the low word carries, which no draw here does (checked)
            var rows = UInt64(words[1]) * 7
            var cols = UInt64(words[3]) * 5
            require((rows & 0xFFFFFFFF) < 0xFFFFFFF0 and (cols & 0xFFFFFFFF) < 0xFFFFFFF0, "a draw on a boundary")
            _copied(x, p, m, Int(rows >> 32), Int(cols >> 32), want)
    _same(_extract(x, p), want, "drawn patches")


def test_reconstruction() raises:
    var h = 5
    var w = 6
    var c = 2
    var ph = 4
    var pw = 3
    var down = h - ph + 1
    var across = w - pw + 1
    var patches = _ramp(down * across * ph * pw * c)
    var want = List[Float32](length=h * w * c, fill=Float32(0))
    var covered = List[Int](length=h * w, fill=0)
    for i in range(down):
        for j in range(across):
            for a in range(ph):
                for b in range(pw):
                    covered[(i + a) * w + j + b] += 1
                    for ch in range(c):
                        want[((i + a) * w + j + b) * c + ch] += patches[
                            ((((i * across + j) * ph + a) * pw) + b) * c + ch]
    for t in range(h * w * c):
        want[t] = want[t] / Float32(covered[t // c])
    var got = List[Float32](length=h * w * c, fill=Float32(-99))
    comptime if CPU_COLUMN_BUILD:
        patches_reconstruct_host(Int(patches.unsafe_ptr()), down * across, h, w, c, ph, pw, Int(got.unsafe_ptr()))
    else:
        patches_reconstruct_device(Int(patches.unsafe_ptr()), down * across, h, w, c, ph, pw, Int(got.unsafe_ptr()))
    _ = len(patches)
    _same(got, want, "reconstruction")


def _dense(nx: Int, ny: Int, nz: Int, img: List[Float32], mask: List[Float32], mut side: Int) -> List[Float32]:
    """scikit-learn's `_make_edges_3d` and `_mask_edges_weights` as a dense matrix (no image: ones)."""
    var whole = nx * ny * nz
    var number = List[Int](length=whole, fill=-1)
    side = 0
    for v in range(whole):
        if len(mask) == 0 or mask[v] != 0:
            number[v] = side
            side += 1
    var graph = List[Float32](length=side * side, fill=Float32(0))
    var steps: List[Int] = [ny * nz, nz, 1]
    for v in range(whole):
        if number[v] < 0:
            continue
        graph[number[v] * side + number[v]] = img[v] if len(img) > 0 else Float32(1)
        var inside: List[Bool] = [v // (ny * nz) < nx - 1, (v // nz) % ny < ny - 1, v % nz < nz - 1]
        for axis in range(3):
            if not inside[axis] or number[v + steps[axis]] < 0:
                continue
            var u = v + steps[axis]
            var weight = Float32(1)
            if len(img) > 0:
                weight = img[v] - img[u] if img[v] > img[u] else img[u] - img[v]
            graph[number[v] * side + number[u]] = weight
            graph[number[u] * side + number[v]] = weight
    return graph^


def _graph_case(nx: Int, ny: Int, nz: Int, weighted: Bool, masked: Bool, what: String) raises:
    var whole = nx * ny * nz
    var img = _ramp(whole) if weighted else List[Float32]()
    var mask = List[Float32]()
    if masked:
        for v in range(whole):
            mask.append(Float32(0) if (v * 5) % 7 == 3 else Float32(2))
    var side = 0
    var want = _dense(nx, ny, nz, img, mask, side)
    for form in range(2):
        var plan = GridPlan(nx, ny, nz, Int(img.unsafe_ptr()) if weighted else 0,
                            Int(mask.unsafe_ptr()) if masked else 0, form == 1)
        var result = graph_result(plan.dense)
        comptime if CPU_COLUMN_BUILD:
            grid_graph_host(plan, result)
        else:
            grid_graph_device(plan, result)
        var got = List[Float32](length=side * side, fill=Float32(0))
        if form == 1:
            var cells = MutPointer[Float32, MutUntrackedOrigin](
                unsafe_from_address=Int(result.fields[0].data.unsafe_ptr()))
            for t in range(side * side):
                got[t] = cells[t]
        else:
            var indptr = MutPointer[Int64, MutUntrackedOrigin](
                unsafe_from_address=Int(result.fields[0].data.unsafe_ptr()))
            var indices = MutPointer[Int32, MutUntrackedOrigin](
                unsafe_from_address=Int(result.fields[1].data.unsafe_ptr()))
            var data = MutPointer[Float32, MutUntrackedOrigin](
                unsafe_from_address=Int(result.fields[2].data.unsafe_ptr()))
            require(result.fields[0].rows == side + 1 and Int(indptr[0]) == 0, what + ": the offsets")
            require(Int(indptr[side]) == result.fields[1].rows, what + ": the last offset")
            for r in range(side):
                var last = -1
                for e in range(Int(indptr[r]), Int(indptr[r + 1])):
                    var col = Int(indices[e])
                    require(col > last and col < side, what + ": the columns of row " + String(r) + " do not ascend")
                    last = col
                    got[r * side + col] = data[e]
        _same(got, want, what + (" dense" if form == 1 else " csr"))
        _ = len(result.fields)
    _ = len(img)
    _ = len(mask)


def test_graphs() raises:
    _graph_case(3, 4, 5, True, False, "a 3 x 4 x 5 image")
    _graph_case(3, 4, 5, True, True, "a masked 3 x 4 x 5 image")
    _graph_case(4, 3, 1, False, False, "a 4 x 3 grid")
    _graph_case(1, 6, 2, False, True, "a masked 1 x 6 x 2 grid")
    _graph_case(5, 1, 1, True, False, "a column of five pixels")


def test_row_starts() raises:
    """The closed form against the count it stands for."""
    var lengths: List[Int] = [1, 2, 3, 5]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                var nx = lengths[a]
                var ny = lengths[b]
                var nz = lengths[c]
                var before = 0
                for v in range(nx * ny * nz):
                    require(grid_row_start(v, nx, ny, nz) == before, "row start of pixel " + String(v))
                    var x = v // (ny * nz)
                    var y = (v // nz) % ny
                    var z = v % nz
                    before += 1 + Int(x > 0) + Int(x < nx - 1) + Int(y > 0) + Int(y < ny - 1) + Int(z > 0) + Int(
                        z < nz - 1)
                require(grid_row_start(nx * ny * nz, nx, ny, nz) == before, "the whole graph's entries")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
