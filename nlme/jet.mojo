# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Second-order forward derivatives over the structural parameters (lane nlme-1).

A `Jet` is a value with its gradient and Hessian with respect to the (at most
five) structural parameters of a catalogue model (CL, V, KA, Q, V2): the
closed-form PK solutions (nlme/pk.mojo) are written once over jets, so every
prediction comes with its exact first and second derivatives. Nothing is
differenced. The subject body (nlme/subject.mojo) chains these to the etas,
the log THETAs and the covariate THETAs.

`S` (comptime) selects whether the Hessian is carried: the inner eta search
needs first derivatives only, the objective's final pass needs both. Lanes of
the gradient past the model's parameter count stay exactly zero.

Every operation is the family's pinned float32 arithmetic (nlme/arith.mojo),
in a fixed order, so a jet has the same bits on every vendor and on the host.
"""
from nlme.arith import ml, ad, sb, dv, ex, sq
from nlme.layout import MK, hix


@fieldwise_init
struct Jet(ImplicitlyCopyable, Movable):
    var v: Float32
    var d: SIMD[DType.float32, 8]
    var h: SIMD[DType.float32, 16]


@always_inline
def jconst(c: Float32) -> Jet:
    return Jet(c, SIMD[DType.float32, 8](0.0), SIMD[DType.float32, 16](0.0))


@always_inline
def jvar(c: Float32, i: Int) -> Jet:
    var r = jconst(c)
    r.d[i] = Float32(1.0)
    return r


@always_inline
def jadd[S: Bool](a: Jet, b: Jet) -> Jet:
    var r = jconst(ad(a.v, b.v))
    comptime for i in range(MK):
        r.d[i] = ad(a.d[i], b.d[i])
    comptime if S:
        comptime for i in range(MK):
            comptime for j in range(i, MK):
                r.h[hix(i, j)] = ad(a.h[hix(i, j)], b.h[hix(i, j)])
    return r


@always_inline
def jsub[S: Bool](a: Jet, b: Jet) -> Jet:
    var r = jconst(sb(a.v, b.v))
    comptime for i in range(MK):
        r.d[i] = sb(a.d[i], b.d[i])
    comptime if S:
        comptime for i in range(MK):
            comptime for j in range(i, MK):
                r.h[hix(i, j)] = sb(a.h[hix(i, j)], b.h[hix(i, j)])
    return r


@always_inline
def jaddc(a: Jet, c: Float32) -> Jet:
    var r = a
    r.v = ad(a.v, c)
    return r


@always_inline
def jscale[S: Bool](a: Jet, c: Float32) -> Jet:
    """c * a for a constant c."""
    var r = jconst(ml(c, a.v))
    comptime for i in range(MK):
        r.d[i] = ml(c, a.d[i])
    comptime if S:
        comptime for i in range(MK):
            comptime for j in range(i, MK):
                r.h[hix(i, j)] = ml(c, a.h[hix(i, j)])
    return r


@always_inline
def jmul[S: Bool](a: Jet, b: Jet) -> Jet:
    """a * b: d = a.v b.d + a.d b.v; h = a.v b.h + a.h b.v + a.d_i b.d_j + a.d_j b.d_i."""
    var r = jconst(ml(a.v, b.v))
    comptime for i in range(MK):
        r.d[i] = ad(ml(a.v, b.d[i]), ml(a.d[i], b.v))
    comptime if S:
        comptime for i in range(MK):
            comptime for j in range(i, MK):
                var k = hix(i, j)
                var t = ad(ml(a.v, b.h[k]), ml(a.h[k], b.v))
                t = ad(t, ml(a.d[i], b.d[j]))
                r.h[k] = ad(t, ml(a.d[j], b.d[i]))
    return r


@always_inline
def jchain[S: Bool](a: Jet, f0: Float32, f1: Float32, f2: Float32) -> Jet:
    """phi(a) for a scalar function with phi(a.v) = f0, phi' = f1, phi'' = f2:
    d = f1 a.d; h = f2 a.d_i a.d_j + f1 a.h."""
    var r = jconst(f0)
    comptime for i in range(MK):
        r.d[i] = ml(f1, a.d[i])
    comptime if S:
        comptime for i in range(MK):
            comptime for j in range(i, MK):
                var k = hix(i, j)
                r.h[k] = ad(ml(f2, ml(a.d[i], a.d[j])), ml(f1, a.h[k]))
    return r


@always_inline
def jexp[S: Bool](a: Jet) -> Jet:
    var e = ex(a.v)
    return jchain[S](a, e, e, e)


@always_inline
def jrecip[S: Bool](a: Jet) -> Jet:
    """1 / a: phi' = -1/a^2, phi'' = 2/a^3."""
    var inv = dv(Float32(1.0), a.v)
    var inv2 = ml(inv, inv)
    return jchain[S](a, inv, -inv2, ml(Float32(2.0), ml(inv2, inv)))


@always_inline
def jdiv[S: Bool](a: Jet, b: Jet) -> Jet:
    return jmul[S](a, jrecip[S](b))


@always_inline
def jsqrt[S: Bool](a: Jet) -> Jet:
    """sqrt(a): phi' = 1/(2 s), phi'' = -1/(4 s^3)."""
    var s = sq(a.v)
    var f1 = dv(Float32(0.5), s)
    var f2 = -dv(ml(f1, f1), s)
    return jchain[S](a, s, f1, f2)
