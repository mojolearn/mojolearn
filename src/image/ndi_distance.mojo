# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTANCE TRANSFORMS' ARITHMETIC (lane w753, 2026-12-23): scipy.ndimage's distance_transform_edt, _cdt and _bf, one
line of one axis at a time, written once for the kernel (image/ndi_distance_device.mojo) and the host loop
(image/host/ndi_distance_host.mojo).

The distance of an element to the nearest 0 of the array separates over the axes in each of the three metrics, so one
pass an axis over whole lines gives it, whatever the shape: with g the answer of the axes done so far (0 at a 0, +inf
elsewhere at the start),
  euclidean    dst[x] = min over q of (sampling (x - q))^2 + g[q], the lower envelope of parabolas (medimg/body.mojo
               `mi_edt_line_from`, the surface distances' own); the root is taken at the end
  taxicab      dst[x] = min over q of |x - q| + g[q]: the nearest site from the left and from the right
  chessboard   dst[x] = min over q of max(|x - q|, g[q]): outwards from x until the step alone is no better
A line is serial, the lines are independent: one thread or task a line. The three scipy functions name the algorithm
that computes a metric (feature transform, chamfer, brute force), not another answer: the metric defines it, so the
chamfer and the brute-force functions run these passes too. The words are float32 and hold whole numbers exactly to
2^24. Of several nearest zeros the one reported is the one these passes meet first (scipy leaves the choice open)."""
from image.resample_body import ImgF32Ptr, ImgI32Ptr
from medimg.body import mi_edt_line_from, mi_inf, mi_is_inf, mi_sqrt

comptime NDI_EUCLIDEAN = 0
comptime NDI_TAXICAB = 1
comptime NDI_CHESSBOARD = 2


struct NdiDistance(Movable):
    """One call: the array, the metric, the squared sampling of each axis, and what is asked."""
    var dims: List[Int]
    var strides: List[Int]
    var n: Int
    var metric: Int
    var weights: List[Float32]
    var sites: Bool  # the nearest zeros' positions are asked
    var distances: Int  # the address of the distances (float32 for the Euclidean metric, else int32), 0: not asked
    var indices: Int  # the address of the positions (rank x the array, int32), 0: not asked

    def __init__(out self, dims: List[Int], metric: Int, var weights: List[Float32], distances: Int, indices: Int):
        self.dims = dims.copy()
        self.strides = List[Int](length=len(dims), fill=1)
        var n = 1
        for a in range(len(dims) - 1, -1, -1):  # small-loop(the array's axes)
            self.strides[a] = n
            n *= dims[a]
        self.n = n
        self.metric = metric
        self.weights = weights^
        self.sites = indices != 0
        self.distances = distances
        self.indices = indices


@always_inline
def ndi_distance_line[METRIC: Int, FROM: Bool](src: ImgF32Ptr, dst: ImgF32Ptr, near: ImgI32Ptr, nearest: ImgI32Ptr,
                                               v: ImgI32Ptr, z: ImgF32Ptr, base: Int, stride: Int, n: Int, w: Float32):
    """One line. `near` / `nearest` (FROM): the flat index of each word's nearest zero before and after, -1 for none;
    `v` (n words) and, for the Euclidean metric, `z` (n + 1) are the line's own scratch."""
    comptime if METRIC == NDI_EUCLIDEAN:
        mi_edt_line_from[FROM](src, dst, near, nearest, v, z, base, stride, n, w)
    elif METRIC == NDI_TAXICAB:
        var q = -1
        for x in range(n):  # native data loop (the nearest site at or before each element of one line)
            var here = src[base + x * stride]
            if not mi_is_inf(here) and (q < 0 or here <= src[base + q * stride] + Float32(x - q)):
                q = x
            v[x] = Int32(q)
        q = -1
        for x in range(n - 1, -1, -1):  # native data loop (the nearest site after it, then the nearer of the two)
            var here = src[base + x * stride]
            if not mi_is_inf(here) and (q < 0 or here <= src[base + q * stride] + Float32(q - x)):
                q = x
            var left = Int(v[x])
            var best = mi_inf()
            var site = -1
            if left >= 0:
                best = src[base + left * stride] + Float32(x - left)
                site = left
            if q >= 0 and src[base + q * stride] + Float32(q - x) < best:
                best = src[base + q * stride] + Float32(q - x)
                site = q
            dst[base + x * stride] = best
            comptime if FROM:
                nearest[base + x * stride] = near[base + site * stride] if site >= 0 else Int32(-1)
    else:
        for x in range(n):  # native data loop (the elements of one line)
            var best = src[base + x * stride]
            var site = x
            for r in range(1, n):  # native data loop (outwards from x)
                if Float32(r) >= best:
                    break
                if x - r >= 0:
                    var c = max(src[base + (x - r) * stride], Float32(r))
                    if c < best:
                        best = c
                        site = x - r
                if x + r < n:
                    var c = max(src[base + (x + r) * stride], Float32(r))
                    if c < best:
                        best = c
                        site = x + r
            dst[base + x * stride] = best
            comptime if FROM:
                nearest[base + x * stride] = near[base + site * stride]


@always_inline
def ndi_distance_root(d: Float32) -> Float32:
    """The Euclidean distance of a squared one; +inf stays."""
    return mi_sqrt(d)


@always_inline
def ndi_distance_count(d: Float32) -> Int32:
    """A taxicab or chessboard distance as an integer, -1 where the array holds no 0 (scipy's word)."""
    return Int32(-1) if mi_is_inf(d) else Int32(Int(d))


@always_inline
def ndi_distance_index(site: Int32, stride: Int, d: Int) -> Int32:
    """The position on one axis of the element numbered `site`, -1 for none."""
    return Int32(-1) if site < 0 else Int32((Int(site) // stride) % d)
