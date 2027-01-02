# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TANGENT, THE TWO ARCS AND exp(x) - 1 OVER THE ELEMENT WORD (core/width_words.mojo; lane w1474, 2027-01-02): one body a function for the saved
programs' evaluator (usermodel/elementary.mojo) and, in float64, for the numbers of a sparse matrix (sparse/array_elementary.mojo, whose
statements these are). log(1 + x) is width_words.mojo `ulog1p`.

  DType.uint64    the cells the library has: core/atan_d64.mojo, core/special_d64.mojo `sd_expm1`, core/special_elem_d64.mojo `sx_sincos`
  DType.float32   arctan and arcsin by the Cephes library's float polynomials (`as_atan`, moved here unchanged from astro/math.mojo, which
                  imports it back; core/haversine_cell.mojo `as_asin`); the tangent the sine over the cosine; exp(x) - 1 by W. Kahan's
                  (u - 1) x / log(u), u = exp(x)

EDGES are NumPy's: arcsin is a NaN outside [-1, 1]; exp(x) - 1 is -1 at minus infinity and infinite where exp is. No product is fused with a sum
but where a body says so by name, so a host compiler has nothing to choose. Inlined functions of values: no launch, no allocation, no state."""
from checks.numerics import ftz, identical_cos, identical_div, identical_exp, identical_log, identical_mul, identical_sin
from core.atan_d64 import datan2_words
from core.d64_words import D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dgt, disnan, dmul, dsqrt, dsub
from core.haversine_cell import AS_PIO2, as_asin
from core.pinned_scalar import pk_a, pk_abs, pk_fma, pk_m, pk_q, pk_s
from core.special_d64 import sd_expm1
from core.special_elem_d64 import sx_sincos
from core.width_words import unan, unum, upos_inf

comptime _PIO4 = Float32(0.78539816339744830962)


@always_inline
def as_atan(x_in: Float32) -> Float32:
    """atan(x): Cephes `atanf` (single/atanf.c): the three ranges split at tan(3 pi / 8) and tan(pi / 8), then the
    degree-4 polynomial in x^2. RULE: the range tests are strict `>` on the absolute value, as Cephes."""
    if x_in != x_in:
        return x_in
    var x = pk_abs(x_in)
    var y = Float32(0)
    if x > Float32(2.414213562373095):
        y = AS_PIO2
        x = -pk_q(Float32(1.0), x)
    elif x > Float32(0.4142135623730950):
        y = _PIO4
        x = pk_q(pk_s(x, Float32(1.0)), pk_a(x, Float32(1.0)))
    var z = pk_m(x, x)
    var p = pk_fma(Float32(8.05374449538e-2), z, Float32(-1.38776856032e-1))
    p = pk_fma(p, z, Float32(1.99777106478e-1))
    p = pk_fma(p, z, Float32(-3.33329491539e-1))
    y = pk_a(y, pk_fma(pk_m(p, z), x, x))
    return -y if x_in < Float32(0) else y


@always_inline
def uatan[W: DType](x: Scalar[W]) -> Scalar[W]:
    """The angle whose tangent is x."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](datan2_words(rebind[UInt64](x), D64_ONE))
    else:
        return rebind[Scalar[W]](as_atan(rebind[Float32](x)))


@always_inline
def uasin[W: DType](x: Scalar[W]) -> Scalar[W]:
    """The angle whose sine is x; in float64 the angle of the point (sqrt((1 - x) (1 + x)), x)."""
    comptime if W == DType.uint64:
        var v = rebind[UInt64](x)
        if disnan(v) or dgt(dabs(v), D64_ONE):
            return rebind[Scalar[W]](D64_NAN)
        return rebind[Scalar[W]](datan2_words(v, dsqrt(dmul(dsub(D64_ONE, v), dadd(D64_ONE, v)))))
    else:
        var v = rebind[Float32](x)
        if not (v >= Float32(-1.0) and v <= Float32(1.0)):
            return unan[W]()
        return rebind[Scalar[W]](as_asin(v))


@always_inline
def utan[W: DType](x: Scalar[W]) -> Scalar[W]:
    """sin x over cos x."""
    comptime if W == DType.uint64:
        var v = rebind[UInt64](x)
        if deq(v, D64_ZERO):
            return x
        var both = sx_sincos(v)
        return rebind[Scalar[W]](ddiv(both[0], both[1]))
    else:
        var v = ftz(rebind[Float32](x))
        return rebind[Scalar[W]](ftz(identical_div(ftz(identical_sin(v)), ftz(identical_cos(v)))))


@always_inline
def uexpm1[W: DType](x: Scalar[W]) -> Scalar[W]:
    """exp(x) - 1, with x's own digits where x is small."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](sd_expm1(rebind[UInt64](x)))
    else:
        var v = ftz(rebind[Float32](x))
        var u = ftz(identical_exp(v))
        if u == Float32(1.0):
            return rebind[Scalar[W]](v)
        if u == upos_inf[DType.float32]():
            return upos_inf[W]()
        var less = ftz(u - Float32(1.0))
        if less == Float32(-1.0):
            return unum[W, -1.0]()
        return rebind[Scalar[W]](ftz(identical_mul(less, ftz(identical_div(v, ftz(identical_log(u)))))))
