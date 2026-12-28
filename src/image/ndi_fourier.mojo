# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FOURIER FILTERS' ARITHMETIC (lane w753, 2026-12-23): scipy.ndimage's fourier_gaussian, fourier_uniform,
fourier_ellipsoid and fourier_shift, each element of a transform times the filter's own transform at its frequency,
written once for the kernel (image/ndi_device.mojo) and the host loop (image/host/ndi_host.mojo).

The frequency of index i on an axis of length d is i below (d + 1) // 2 and i - d from there on; on the axis of a real
transform (n given) it is i itself, the length being n. With s_a = sigma, size or shift over that length (one float64
quotient per axis, formed once per call) and x_a = frequency s_a:
  gaussian    exp(-2 pi^2 sum x_a^2)
  uniform     the product of sin(pi x_a) / (pi x_a)
  ellipsoid   with r = pi sqrt(sum x_a^2): sin(r) / r in one dimension, 2 J_1(r) / r in two, 3 (sin r - r cos r) / r^3 in
              three
  shift       cos - i sin of 2 pi sum x_a
The factor is computed in binary64 words (core/d64_words.mojo, the same words on every device; the angles by
sin(pi x), exact at whole and half numbers), rounded once to float32, and the element multiplied in float32."""
from std.memory import bitcast

from core.d64_math import dcospi, dsinpi
from core.d64_words import (
    D64, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, deq, dexp, dfrom_int, dlt, dmul, dneg, dsqrt, dsub, dto_f32, dw,
)
from core.special_bessel_d64 import sx_jv
from image.resample_body import ImgF32Ptr, ImgI32Ptr, img_add, img_mul, img_sub

comptime NdiU64Ptr = MutPointer[UInt64, MutAnyOrigin]

comptime NDI_FOURIER_GAUSSIAN = 0
comptime NDI_FOURIER_UNIFORM = 1  # an ellipsoid of one dimension too
comptime NDI_FOURIER_DISC = 2
comptime NDI_FOURIER_BALL = 3
comptime NDI_FOURIER_SHIFT = 4

comptime _PI = bitcast[DType.uint64](Float64(3.141592653589793))
comptime _GAUSS = bitcast[DType.uint64](Float64(-19.739208802178716))  # -2 pi^2
comptime _NEAR = bitcast[DType.uint64](Float64(0.01))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
comptime _280 = bitcast[DType.uint64](Float64(280.0))


struct NdiFourier(Movable):
    """One call: the array's lengths, steps and which axis is a real transform's (words: `rank` of each), the quotients
    of the axes, the elements, and whether an element is complex (interleaved pairs)."""
    var rank: Int
    var words: List[Int32]
    var steps: List[UInt64]
    var n: Int
    var pairs: Bool

    def __init__(out self, dims: List[Int], values: List[Float64], axis: Int, length: Int, pairs: Bool):
        """`length`: the real transform's length along `axis`, or below 0 for a complex transform."""
        self.rank = len(dims)
        self.words = List[Int32](length=3 * len(dims), fill=Int32(0))
        self.steps = List[UInt64](length=len(dims), fill=UInt64(0))
        self.pairs = pairs
        var n = 1
        for a in range(len(dims) - 1, -1, -1):  # small-loop(the array's axes)
            var real = a == axis and length >= 0
            self.words[a] = Int32(dims[a])
            self.words[self.rank + a] = Int32(n)
            self.words[2 * self.rank + a] = Int32(1 if real else 0)
            self.steps[a] = dw(values[a] / Float64(length if real else max(dims[a], 1)))
            n *= dims[a]
        self.n = n


@always_inline
def _spherical(r: D64) -> D64:
    """3 (sin q - q cos q) / q^3 at q = pi r: its series below r = 0.01, where the difference cancels (the first term
    left out is q^6 / 15120, 7e-14)."""
    var q = dmul(_PI, r)
    var q2 = dmul(q, q)
    if dlt(r, _NEAR):
        return dadd(dsub(D64_ONE, ddiv(q2, _TEN)), ddiv(dmul(q2, q2), _280))
    return ddiv(dmul(_THREE, dsub(dsinpi(r), dmul(q, dcospi(r)))), dmul(q2, q))


@always_inline
def ndi_fourier_point[KIND: Int](src: ImgF32Ptr, dst: ImgF32Ptr, g: ImgI32Ptr, steps: NdiU64Ptr, rank: Int,
                                 pairs: Bool, t: Int):
    """Element `t` of the filtered transform (SHIFT writes a pair whatever the input)."""
    var held = D64_ONE if KIND == NDI_FOURIER_UNIFORM else D64_ZERO
    for a in range(rank):  # small-loop(rank <= 8)
        var d = Int(g[unsafe_offset=a])
        var i = (t // Int(g[unsafe_offset=rank + a])) % d
        if g[unsafe_offset=2 * rank + a] == 0 and i >= (d + 1) // 2:
            i -= d
        if i == 0:
            continue
        var x = dmul(dfrom_int(i), steps[unsafe_offset=a])
        comptime if KIND == NDI_FOURIER_UNIFORM:
            if not deq(x, D64_ZERO):
                held = dmul(held, ddiv(dsinpi(x), dmul(_PI, x)))
        elif KIND == NDI_FOURIER_SHIFT:
            held = dadd(held, x)
        else:
            held = dadd(held, dmul(x, x))
    comptime if KIND == NDI_FOURIER_SHIFT:
        var turn = dmul(D64_TWO, held)
        var c = dto_f32(dcospi(turn))
        var s = dto_f32(dneg(dsinpi(turn)))
        if pairs:
            var re = src[unsafe_offset=2 * t]
            var im = src[unsafe_offset=2 * t + 1]
            dst[unsafe_offset=2 * t] = img_sub(img_mul(re, c), img_mul(im, s))
            dst[unsafe_offset=2 * t + 1] = img_add(img_mul(re, s), img_mul(im, c))
        else:
            dst[unsafe_offset=2 * t] = img_mul(src[unsafe_offset=t], c)
            dst[unsafe_offset=2 * t + 1] = img_mul(src[unsafe_offset=t], s)
    else:
        var factor = held
        comptime if KIND == NDI_FOURIER_GAUSSIAN:
            factor = dexp(dmul(_GAUSS, held))
        elif KIND == NDI_FOURIER_DISC:
            factor = D64_ONE
            if not deq(held, D64_ZERO):
                var q = dmul(_PI, dsqrt(held))
                factor = ddiv(dmul(D64_TWO, sx_jv(D64_ONE, q)), q)
        elif KIND == NDI_FOURIER_BALL:
            factor = D64_ONE
            if not deq(held, D64_ZERO):
                factor = _spherical(dsqrt(held))
        var f = dto_f32(factor)
        if pairs:
            dst[unsafe_offset=2 * t] = img_mul(src[unsafe_offset=2 * t], f)
            dst[unsafe_offset=2 * t + 1] = img_mul(src[unsafe_offset=2 * t + 1], f)
        else:
            dst[unsafe_offset=t] = img_mul(src[unsafe_offset=t], f)
