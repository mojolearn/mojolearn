# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATIONARY KERNELS' FORMULAS, one body at two precisions: float32 lanes for the pairwise kernels and the support vector machines
(kernel_methods/kernel_cells.mojo `exp_kernel_cell`) and the Gaussian process estimators (gaussian_process/gp_stationary_cells.mojo, whose
bits and order of operations these are), and float64 words for Bayesian optimization (bayesopt/kernel.mojo).

  exp(rate d)  the RBF (d the squared distance), the Laplacian (d the L1 distance), chi2 (d its sum): rate is -gamma, or -1/2 of a
               squared distance in length scales

THE MATERN 5/2 COVARIANCE AND ITS SLOPE. With s = sqrt(5) times the distance in length scales and e = exp(-s):

    value   (1 + s + s s / 3) e
    slope   (5 dd / 3) (1 + s) e, the derivative in the logarithm of a length scale, dd its variable's squared scaled difference

T is the word: DType.float32, `w` lanes of it (one in a kernel, by the pinned operations and `ftz`; more in the host column's registers, by
their lane twins), or DType.uint64, one float64 as its 64-bit word (core/d64_words.mojo). Every choice is made at compile time. A leaf of
the floor because the families that read it stand in different layers. No state."""
from checks.numerics import ftz, identical_div, identical_exp, identical_mul
from core.d64_words import D64_ONE, dadd, ddiv, dexp, dfrom_f32, dmul
from core.host_simd_identical import expf_v, ftz_v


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
def exp_form[T: DType, w: Int, PINNED: Bool = True](rate: SIMD[T, w], d: SIMD[T, w]) -> SIMD[T, w]:
    """exp(rate d) (module note): one product and one exponential, each flushed; `d` is a flushed word at every caller, and `rate`
    is taken as it is held. PINNED False (one float32 lane): the plain product, which feeds the flush alone, so it is the same
    word; the support vector machines' kernel rows keep their instruction sequence with it."""
    comptime if T == DType.uint64:
        return SIMD[T, w](dexp(dmul(rate[0].cast[DType.uint64](), d[0].cast[DType.uint64]())).cast[T]())
    elif w == 1:
        var a = rate[0].cast[DType.float32]()
        var b = d[0].cast[DType.float32]()
        comptime if PINNED:
            return SIMD[T, w](ftz(identical_exp(ftz(identical_mul(a, b)))).cast[T]())
        else:
            return SIMD[T, w](ftz(identical_exp(ftz(a * b))).cast[T]())
    else:
        return ftz_v[w](expf_v[w](ftz_v[w](rate.cast[DType.float32]() * d.cast[DType.float32]()))).cast[T]()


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
