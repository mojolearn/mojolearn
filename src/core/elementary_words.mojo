# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FIVE FUNCTIONS OF ONE NUMBER OVER THE ELEMENT WORD (core/width_words.mojo; lane w1474, 2027-01-02): log(1 + x), exp(x) - 1, arctan, arcsin and
tan, with their first and second derivatives, one body each for the saved programs' evaluator (usermodel/elementary.mojo), a Session's own
kernel of them (autograd/special_ops.mojo) and, the values in float64, the numbers of a sparse matrix (sparse/array_elementary.mojo).

  DType.uint64    the cells the library has: core/special_d64.mojo `sd_log1p`, `sd_expm1`, core/atan_d64.mojo, core/special_elem_d64.mojo `sx_sincos`
  DType.float32   the bodies the library's float32 kernels have for the same functions: `identical_log1p` (checks/numerics.mojo), `special_expm1`
                  (core/special_scalar.mojo), Cephes' single-precision arctan (`as_atan`, moved here from astro/math.mojo, which imports it
                  back) and arcsin (core/haversine_cell.mojo `as_asin`), and the sine over the cosine, which was optimize/min_methods_body.mojo's

THE DOMAIN OF arcsin IS NumPy's: a NaN outside [-1, 1], in both words. `as_asin` alone brings its argument into [-1, 1] first, and is called so where a
rounding may put a sine just past 1 (the haversine, the angles between subspaces): a formula of that kind written as a program says the
clamp itself (`minimum`, `maximum`).

THE ERROR OF THE FLOAT32 FORMS, counted from their operations and not measured, in units of the last place of the answer: exp(x) - 1 at most 3
(half each for u - 1, the quotient and the product, about one for the logarithm) and, where |x| is large, the exponential's own error, which cancels
where it is small (that is Kahan's point); tan at
most 4 for |x| < 8192, the domain of the sine's reduction. A zero keeps its sign in all five, and a float32 below the normal ones is the zero of
its sign.

No product is fused with a sum but where a body says so by name, so a host compiler has nothing to choose. Inlined functions of values: no launch,
no allocation, no state."""
from std.memory import bitcast
from checks.numerics import ftz, identical_cos, identical_div, identical_sin, identical_sqrt
from core.atan_d64 import datan2_words
from core.d64_words import D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dgt, disnan, dmul, dsqrt, dsub
from core.haversine_cell import AS_PIO2, as_asin
from core.pinned_scalar import pk_a, pk_abs, pk_fma, pk_m, pk_q, pk_s
from core.special_d64 import sd_expm1
from core.special_elem_d64 import sx_sincos
from core.special_scalar import special_expm1
from core.width_words import uflush, ulog1p, uminus, unan, uneg, unum, uover, uplus, utimes

comptime _PIO4 = Float32(0.78539816339744830962)

#: the five, in the order every table of them has: this file's kinds, the evaluator's operations (usermodel/words.mojo UO_LOG1P on) and a program
#: record's codes, EW_CODE + kind (usermodel/elementary.mojo OPS_*, autograd/program.mojo)
comptime EW_LOG1P = 0
comptime EW_EXPM1 = 1
comptime EW_ARCTAN = 2
comptime EW_ARCSIN = 3
comptime EW_TAN = 4
comptime EW_COUNT = 5
comptime EW_CODE = 320


@always_inline
def elementary_code(code: Int) -> Bool:
    """Whether a program record's code is one of the five."""
    return code >= EW_CODE and code < EW_CODE + EW_COUNT


@always_inline
def as_atan(x_in: Float32) -> Float32:
    """atan(x): Cephes `atanf` (single/atanf.c): the three ranges split at tan(3 pi / 8) and tan(pi / 8), then the
    degree-4 polynomial in x^2. RULES: the range tests are strict `>` on the absolute value, as Cephes; the sign is the input's
    sign bit, so that -0.0 answers -0.0 and no column reads the sign of a number below the normal ones by a comparison."""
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
    return bitcast[DType.float32]((bitcast[DType.uint32](y) & UInt32(0x7FFFFFFF)) | (bitcast[DType.uint32](x_in) & UInt32(0x80000000)))


@always_inline
def uatan[W: DType](x: Scalar[W]) -> Scalar[W]:
    """The angle whose tangent is x."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](datan2_words(rebind[UInt64](x), D64_ONE))
    else:
        return rebind[Scalar[W]](as_atan(ftz(rebind[Float32](x))))


@always_inline
def uasin[W: DType](x: Scalar[W]) -> Scalar[W]:
    """The angle whose sine is x; in float64 the angle of the point (sqrt((1 - x) (1 + x)), x)."""
    comptime if W == DType.uint64:
        var v = rebind[UInt64](x)
        if disnan(v) or dgt(dabs(v), D64_ONE):
            return rebind[Scalar[W]](D64_NAN)
        return rebind[Scalar[W]](datan2_words(v, dsqrt(dmul(dsub(D64_ONE, v), dadd(D64_ONE, v)))))
    else:
        var v = ftz(rebind[Float32](x))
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
    """exp(x) - 1, with x's own digits where x is small; -1 at minus infinity, and infinite where exp is."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](sd_expm1(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](special_expm1(ftz(rebind[Float32](x))))


@always_inline
def uelementary[W: DType](kind: Int, x: Scalar[W]) -> Scalar[W]:
    """Function `kind` (EW_*) at x."""
    if kind == EW_LOG1P:
        return ulog1p(x)
    if kind == EW_EXPM1:
        return uexpm1(x)
    if kind == EW_ARCTAN:
        return uatan(x)
    if kind == EW_ARCSIN:
        return uasin(x)
    return utan(x)


@always_inline
def elementary_of_value(kind: Int) -> Bool:
    """Whether the slope of function `kind` is made from the function's value alone (expm1, tan), and so not from its argument."""
    return kind == EW_EXPM1 or kind == EW_TAN


@always_inline
def _root[W: DType](x: Scalar[W]) -> Scalar[W]:
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dsqrt(rebind[UInt64](x)))
    else:
        return rebind[Scalar[W]](ftz(identical_sqrt(rebind[Float32](x))))


@always_inline
def uelementary_slope[W: DType](kind: Int, x_in: Scalar[W], y_in: Scalar[W]) -> Scalar[W]:
    """dy / dx of function `kind` at x, y its value there: 1 / (1 + x); y + 1; 1 / (1 + x x); 1 / sqrt((1 - x) (1 + x)); 1 + y y."""
    var one = unum[W, 1.0]()
    var x = uflush(x_in)
    var y = uflush(y_in)
    if kind == EW_EXPM1:
        return uplus(y, one)
    if kind == EW_TAN:
        return uplus(one, utimes(y, y))
    if kind == EW_LOG1P:
        return uover(one, uplus(one, x))
    if kind == EW_ARCTAN:
        return uover(one, uplus(one, utimes(x, x)))
    return uover(one, _root(utimes(uminus(one, x), uplus(one, x))))


@always_inline
def uelementary_curve[W: DType](kind: Int, x_in: Scalar[W], y_in: Scalar[W]) -> Scalar[W]:
    """d2y / dx2, by the slope s: -s s; s; -2 x s s; x s (s s); 2 y s."""
    var x = uflush(x_in)
    var y = uflush(y_in)
    var s = uelementary_slope(kind, x, y)
    if kind == EW_EXPM1:
        return s
    if kind == EW_TAN:
        return utimes(utimes(unum[W, 2.0](), y), s)
    var square = utimes(s, s)
    if kind == EW_LOG1P:
        return uneg(square)
    if kind == EW_ARCTAN:
        return utimes(utimes(unum[W, -2.0](), x), square)
    return utimes(x, utimes(s, square))
