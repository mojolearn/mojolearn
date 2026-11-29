# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Forward derivatives over the structural parameters (lanes nlme-1, nlme-2).

A `JetN[T]` is a value with its gradient and Hessian with respect to the (at
most five) structural parameters of a catalogue model (CL, V, KA, Q, V2), and
for `T = T3` also its third derivatives (the 35 packed i <= j <= k entries,
nlme/layout.mojo `h3ix`): the closed-form PK solutions (nlme/pk.mojo) are
written once over jets, so every prediction comes with its exact first, second
and (Laplace's outer gradient only) third derivatives. Nothing is differenced.
The subject body (nlme/subject.mojo) chains these to the etas, the log THETAs
and the covariate THETAs.

`Jet = JetN[1]` is the second-order jet every pass of FO, FOCE and FOCEI uses:
its one-lane `t` is never written or read (each third-order line sits under
`comptime if T > 1`), so those passes compute exactly what they computed
before the third order existed. `S` (comptime) selects whether the Hessian is
carried: the inner eta search needs first derivatives only. The third order
needs the Hessian (`T > 1` implies `S`). Lanes past the model's parameter
count stay exactly zero.

Every operation is the family's pinned float32 arithmetic (nlme/arith.mojo),
in a fixed order, so a jet has the same bits on every vendor and on the host.
"""
from nlme.arith import ml, ad, sb, dv, ex, sq
from nlme.layout import MK, MT, T3, hix, h3ix


@fieldwise_init
struct JetN[T: Int](ImplicitlyCopyable, Movable):
    var v: Float32
    var d: SIMD[DType.float32, 8]
    var h: SIMD[DType.float32, 16]
    var t: SIMD[DType.float32, Self.T]


comptime Jet = JetN[1]
comptime Jet3 = JetN[T3]


@always_inline
def jconst[T: Int = 1](c: Float32) -> JetN[T]:
    return JetN[T](c, SIMD[DType.float32, 8](0.0), SIMD[DType.float32, 16](0.0), SIMD[DType.float32, T](0.0))


@always_inline
def jvar[T: Int = 1](c: Float32, i: Int) -> JetN[T]:
    var r = jconst[T](c)
    r.d[i] = Float32(1.0)
    return r


@always_inline
def jadd[T: Int, //, S: Bool](a: JetN[T], b: JetN[T]) -> JetN[T]:
    var r = jconst[T](ad(a.v, b.v))
    comptime for i in range(MK):
        r.d[i] = ad(a.d[i], b.d[i])
    comptime if S:
        comptime for i in range(MK):
            comptime for j in range(i, MK):
                r.h[hix(i, j)] = ad(a.h[hix(i, j)], b.h[hix(i, j)])
    comptime if S and T > 1:
        comptime for n in range(MT):
            r.t[n] = ad(a.t[n], b.t[n])
    return r


@always_inline
def jsub[T: Int, //, S: Bool](a: JetN[T], b: JetN[T]) -> JetN[T]:
    var r = jconst[T](sb(a.v, b.v))
    comptime for i in range(MK):
        r.d[i] = sb(a.d[i], b.d[i])
    comptime if S:
        comptime for i in range(MK):
            comptime for j in range(i, MK):
                r.h[hix(i, j)] = sb(a.h[hix(i, j)], b.h[hix(i, j)])
    comptime if S and T > 1:
        comptime for n in range(MT):
            r.t[n] = sb(a.t[n], b.t[n])
    return r


@always_inline
def jaddc[T: Int, //](a: JetN[T], c: Float32) -> JetN[T]:
    var r = a
    r.v = ad(a.v, c)
    return r


@always_inline
def jscale[T: Int, //, S: Bool](a: JetN[T], c: Float32) -> JetN[T]:
    """c * a for a constant c."""
    var r = jconst[T](ml(c, a.v))
    comptime for i in range(MK):
        r.d[i] = ml(c, a.d[i])
    comptime if S:
        comptime for i in range(MK):
            comptime for j in range(i, MK):
                r.h[hix(i, j)] = ml(c, a.h[hix(i, j)])
    comptime if S and T > 1:
        comptime for n in range(MT):
            r.t[n] = ml(c, a.t[n])
    return r


@always_inline
def jmul[T: Int, //, S: Bool](a: JetN[T], b: JetN[T]) -> JetN[T]:
    """a * b: d = a.v b.d + a.d b.v; h = a.v b.h + a.h b.v + a.d_i b.d_j + a.d_j b.d_i;
    t_ijk = a.v b_ijk + a_ijk b.v + a_i b_jk + a_j b_ik + a_k b_ij + a_ij b_k + a_ik b_j + a_jk b_i."""
    var r = jconst[T](ml(a.v, b.v))
    comptime for i in range(MK):
        r.d[i] = ad(ml(a.v, b.d[i]), ml(a.d[i], b.v))
    comptime if S:
        comptime for i in range(MK):
            comptime for j in range(i, MK):
                var k = hix(i, j)
                var t = ad(ml(a.v, b.h[k]), ml(a.h[k], b.v))
                t = ad(t, ml(a.d[i], b.d[j]))
                r.h[k] = ad(t, ml(a.d[j], b.d[i]))
    comptime if S and T > 1:
        comptime for i in range(MK):
            comptime for j in range(i, MK):
                comptime for k in range(j, MK):
                    var n = h3ix(i, j, k)
                    var x = ad(ml(a.v, b.t[n]), ml(a.t[n], b.v))
                    x = ad(x, ml(a.d[i], b.h[hix(j, k)]))
                    x = ad(x, ml(a.d[j], b.h[hix(i, k)]))
                    x = ad(x, ml(a.d[k], b.h[hix(i, j)]))
                    x = ad(x, ml(a.h[hix(i, j)], b.d[k]))
                    x = ad(x, ml(a.h[hix(i, k)], b.d[j]))
                    r.t[n] = ad(x, ml(a.h[hix(j, k)], b.d[i]))
    return r


@always_inline
def jchain[T: Int, //, S: Bool](a: JetN[T], f0: Float32, f1: Float32, f2: Float32, f3: Float32) -> JetN[T]:
    """phi(a) for a scalar function with phi(a.v) = f0, phi' = f1, phi'' = f2,
    phi''' = f3 (read only for a third-order jet):
    d = f1 a.d; h = f2 a.d_i a.d_j + f1 a.h;
    t_ijk = f3 a_i a_j a_k + f2 (a_ij a_k + a_ik a_j + a_jk a_i) + f1 a_ijk."""
    var r = jconst[T](f0)
    comptime for i in range(MK):
        r.d[i] = ml(f1, a.d[i])
    comptime if S:
        comptime for i in range(MK):
            comptime for j in range(i, MK):
                var k = hix(i, j)
                r.h[k] = ad(ml(f2, ml(a.d[i], a.d[j])), ml(f1, a.h[k]))
    comptime if S and T > 1:
        comptime for i in range(MK):
            comptime for j in range(i, MK):
                comptime for k in range(j, MK):
                    var n = h3ix(i, j, k)
                    var x = ml(f3, ml(ml(a.d[i], a.d[j]), a.d[k]))
                    var y = ml(a.h[hix(i, j)], a.d[k])
                    y = ad(y, ml(a.h[hix(i, k)], a.d[j]))
                    y = ad(y, ml(a.h[hix(j, k)], a.d[i]))
                    x = ad(x, ml(f2, y))
                    r.t[n] = ad(x, ml(f1, a.t[n]))
    return r


@always_inline
def jexp[T: Int, //, S: Bool](a: JetN[T]) -> JetN[T]:
    var e = ex(a.v)
    return jchain[S](a, e, e, e, e)


@always_inline
def jrecip[T: Int, //, S: Bool](a: JetN[T]) -> JetN[T]:
    """1 / a: phi' = -1/a^2, phi'' = 2/a^3, phi''' = -6/a^4."""
    var inv = dv(Float32(1.0), a.v)
    var inv2 = ml(inv, inv)
    var f3 = Float32(0.0)
    comptime if S and T > 1:
        f3 = ml(Float32(-6.0), ml(inv2, inv2))
    return jchain[S](a, inv, -inv2, ml(Float32(2.0), ml(inv2, inv)), f3)


@always_inline
def jdiv[T: Int, //, S: Bool](a: JetN[T], b: JetN[T]) -> JetN[T]:
    return jmul[S](a, jrecip[S](b))


@always_inline
def jsqrt[T: Int, //, S: Bool](a: JetN[T]) -> JetN[T]:
    """sqrt(a): phi' = 1/(2 s), phi'' = -1/(4 s^3), phi''' = 3/(8 s^5) = -3 phi'' phi' / s."""
    var s = sq(a.v)
    var f1 = dv(Float32(0.5), s)
    var f2 = -dv(ml(f1, f1), s)
    var f3 = Float32(0.0)
    comptime if S and T > 1:
        f3 = ml(Float32(-3.0), dv(ml(f2, f1), s))
    return jchain[S](a, s, f1, f2, f3)
