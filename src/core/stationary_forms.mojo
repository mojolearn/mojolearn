# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MATERN 5/2 COVARIANCE AND ITS SLOPE, one body at two precisions: float32 lanes for the Gaussian process estimators
(gaussian_process/gp_stationary_cells.mojo, whose bits and order of operations these are) and float64 words for Bayesian optimization
(bayesopt/kernel.mojo). With s = sqrt(5) times the distance in length scales and e = exp(-s):

    value   (1 + s + s s / 3) e
    slope   (5 dd / 3) (1 + s) e, the derivative in the logarithm of a length scale, dd its variable's squared scaled difference

T is the word: DType.float32, `w` lanes of it (one in a kernel, by the pinned operations and `ftz`; more in the host column's registers, by
their lane twins), or DType.uint64, one float64 as its 64-bit word (core/d64_words.mojo). Every choice is made at compile time. A leaf of
the floor because the two families that read it stand in different layers. No state."""
from checks.numerics import ftz, identical_div, identical_mul
from core.d64_words import D64_ONE, dadd, ddiv, dfrom_f32, dmul
from core.host_simd_identical import ftz_v


@always_inline
def _word[T: DType, w: Int](x: Float32) -> SIMD[T, w]:
    """A small whole number, exact in both."""
    comptime if T == DType.uint64:
        return SIMD[T, w](dfrom_f32(x).cast[T]())
    else:
        return SIMD[T, w](x.cast[T]())


@always_inline
def _flushed[T: DType, w: Int](x: SIMD[T, w]) -> SIMD[T, w]:
    comptime if T == DType.uint64:
        return x
    elif w == 1:
        return SIMD[T, w](ftz(x[0].cast[DType.float32]()).cast[T]())
    else:
        return ftz_v[w](x.cast[DType.float32]()).cast[T]()


@always_inline
def _times[T: DType, w: Int](a: SIMD[T, w], b: SIMD[T, w]) -> SIMD[T, w]:
    comptime if T == DType.uint64:
        return SIMD[T, w](dmul(a[0].cast[DType.uint64](), b[0].cast[DType.uint64]()).cast[T]())
    elif w == 1:
        return _flushed[T, w](SIMD[T, w](identical_mul(a[0].cast[DType.float32](), b[0].cast[DType.float32]()).cast[T]()))
    else:
        return _flushed[T, w](a * b)


@always_inline
def _over[T: DType, w: Int](a: SIMD[T, w], b: SIMD[T, w]) -> SIMD[T, w]:
    comptime if T == DType.uint64:
        return SIMD[T, w](ddiv(a[0].cast[DType.uint64](), b[0].cast[DType.uint64]()).cast[T]())
    elif w == 1:
        return _flushed[T, w](SIMD[T, w](identical_div(a[0].cast[DType.float32](), b[0].cast[DType.float32]()).cast[T]()))
    else:
        return _flushed[T, w](a / b)


@always_inline
def _plus[T: DType, w: Int](a: SIMD[T, w], b: SIMD[T, w]) -> SIMD[T, w]:
    comptime if T == DType.uint64:
        return SIMD[T, w](dadd(a[0].cast[DType.uint64](), b[0].cast[DType.uint64]()).cast[T]())
    else:
        return _flushed[T, w](a + b)


@always_inline
def matern52_value[T: DType, w: Int](s: SIMD[T, w], e: SIMD[T, w]) -> SIMD[T, w]:
    """The covariance (module note). `s s / 3` is a divide, one rounding, as scikit-learn's."""
    var third = _over[T, w](_times[T, w](s, s), _word[T, w](3.0))
    return _times[T, w](_plus[T, w](_plus[T, w](_word[T, w](1.0), s), third), e)


@always_inline
def matern52_slope[T: DType, w: Int](dd: SIMD[T, w], s: SIMD[T, w], e: SIMD[T, w]) -> SIMD[T, w]:
    """Its derivative in the logarithm of the length scale whose squared scaled difference is dd; with dd = 1 the factor of dd."""
    var a = _over[T, w](_times[T, w](_word[T, w](5.0), dd), _word[T, w](3.0))
    return _times[T, w](_times[T, w](a, _plus[T, w](_word[T, w](1.0), s)), e)
