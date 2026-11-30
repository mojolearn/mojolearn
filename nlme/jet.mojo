# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Forward derivatives over the structural parameters (lanes nlme-1, nlme-2, pmx-gaps-1).

A `JetN[K, T]` is a value with its gradient and Hessian with respect to the (at
most K) structural parameters of a catalogue model, and for a third-order
width T (`T3` at K = MK, `T3K3` at K = MK3) also its third derivatives (the
packed i <= j <= k entries, nlme/layout.mojo `h3ixk`): the closed-form PK
solutions (nlme/pk.mojo) are written once over jets, so every prediction comes
with its exact first, second and (Laplace's outer gradient only) third
derivatives. Nothing is differenced. The subject body (nlme/subject.mojo)
chains these to the etas, the log THETAs and the covariate THETAs.

THE WIDTH K (lane pmx-gaps-1) is a compile-time setting per structural model
(nlme/layout.mojo `model_width`): K = MK = 5 for the one- and two-compartment
models, K = MK3 = 7 for the three-compartment models. Every operation unrolls
over its K lanes only (`comptime for i in range(K)`), and the Hessian is held
in `HW` lanes (16 at K = 5, 32 at K = 7), so a K = 5 jet holds and computes
exactly what it did before the width existed.

`Jet = JetN[MK, 1]` is the second-order jet every pass of FO, FOCE and FOCEI
uses at width MK: its one-lane `t` is never written or read (each third-order
line sits under `comptime if T > 1`). `S` (comptime) selects whether the
Hessian is carried: the inner eta search needs first derivatives only. The
third order needs the Hessian (`T > 1` implies `S`). Lanes past the model's
parameter count stay exactly zero.

Every operation is the family's pinned float32 arithmetic (nlme/arith.mojo),
in a fixed order, so a jet has the same bits on every vendor and on the host.
"""
# THIRD ORDER IS CALLED, NOT INLINED (lane nlme-light-2, 2026-11-30). A third-order jet operation (`S and T > 1`:
# Laplace's trace pass only) unrolls K(K+1)(K+2)/6 lanes, ~1,600 to ~2,100 scalar operations for jmul / jchain at
# K = 7, 8; inlined at every one of its ~670 sites per Laplace unit (K = 8) it made the four Laplace compile units run past
# the runner's 50-minute step (build-20261129/nlme-light-1-compile). So at third order each of jadd, jsub, jscale,
# jmul and jchain is ONE plain-def instantiation per (K, T, S) (`_j*_called`), called with its operands and its
# result in the caller's storage (a JetN is a memory-only struct: `read` arguments and the result travel by
# address); the arithmetic stays the one `@always_inline` body (`_j*_body`), so every other order (FO, FOCE,
# FOCEI, SAEM, predict, simulate, the Laplace objective's first- and second-order passes) inlines exactly the code
# it inlined before (the `comptime if` folds away). Same bits: the ops are pinned (identical_mul is never fused,
# ftz after every add), and no IEEE-exact fold exists across the call that inlining could have taken (0 + x and
# 0 * x are not foldable without fast-math flags), so a called body returns the inlined body's words. Owed: the
# Laplace timing on the L40S (docs/apple-fast/EXPERIMENTS.md, row NLME third-order called jets).
from nlme.arith import ml, ad, sb, dv, ex, sq
from nlme.layout import MK, T3, hixk, h3ixk


@fieldwise_init
struct JetN[K: Int, T: Int](ImplicitlyCopyable, Movable):
    #: Hessian lanes: the K (K + 1) / 2 packed entries, rounded up to a power of two.
    # (lane pmx-gaps-2: 64 at the extended width 8, whose 36 entries do not fit 32; 5 and 7 unchanged)
    comptime HW = 16 if Self.K <= 5 else (32 if Self.K <= 7 else 64)
    var v: Float32
    var d: SIMD[DType.float32, 8]
    var h: SIMD[DType.float32, Self.HW]
    var t: SIMD[DType.float32, Self.T]


comptime Jet = JetN[MK, 1]
comptime Jet3 = JetN[MK, T3]


@always_inline
def jconst[K: Int, T: Int](c: Float32) -> JetN[K, T]:
    return JetN[K, T](c, SIMD[DType.float32, 8](0.0), SIMD[DType.float32, JetN[K, T].HW](0.0),
                      SIMD[DType.float32, T](0.0))


@always_inline
def jvar[K: Int, T: Int](c: Float32, i: Int) -> JetN[K, T]:
    var r = jconst[K, T](c)
    r.d[i] = Float32(1.0)
    return r


@always_inline
def jadd[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    comptime if S and T > 1:
        var dst = jconst[K, T](Float32(0.0))
        _jadd_called[S](a, b, dst)
        dst.v = ad(a.v, b.v)   # the value word never crosses the call (RULE beside `_jadd_called`)
        return dst
    else:
        return _jadd_body[S](a, b)


# RULE (lane nlme-bits-1, 2026-11-30): a `@no_inline` function never returns a struct by value; it writes its result
# through a `mut dst` (or `y_out`; never `out`) parameter in the caller's storage, and its inline wrapper declares that
# storage, calls, and returns it (an inlined by-value return is safe). AND a JetN's value word `v` (a Float32 before
# 28 bytes of padding) never crosses the call: the operands' values go in as Float32 scalars where the callee needs
# them (`_jmul_called`), and the wrapper sets `dst.v` itself after the call, with the inline body's own expression.
# Round 2 (job nvc-measure-20261130T152846Z-7416ec): the `mut dst` form alone (V3b) and every third-order `_j*_called`
# lost v's low byte as V3 did (the N tests of that check say per field whether d, h, t cross exactly).
# Round 1, NVIDIA L40S (job nvc-measure-20261130T151858Z-06478d, checks/native_tests/jet_return_device_check.mojo):
# a `@no_inline` method
# returning JetN[MK, 1] by value came back with the low byte of its Float32 value word replaced by the truncated value
# (V3: 702 of 705 words, 701 with low byte == trunc(value); host 0x3f7fbe7f, device 0x3f7fbe00), while the same body
# inlined (V1, V2, and V4: `mut dst` from a plain def) was exact. Reproducer and the ask for Modular:
# ~/mojolearn-evidence/briefs-20261130/nlme-bits-1-work/MODULAR_ASK.md.
@no_inline
def _jadd_called[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T], mut dst: JetN[K, T]):
    """Third order: `jadd`'s one called instantiation per (K, T, S) (module note)."""
    dst = _jadd_body[S](a, b)


@always_inline
def _jadd_body[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    comptime NT = (K * (K + 1) * (K + 2)) // 6
    var r = jconst[K, T](ad(a.v, b.v))
    comptime for i in range(K):
        r.d[i] = ad(a.d[i], b.d[i])
    comptime if S:
        comptime for i in range(K):
            comptime for j in range(i, K):
                r.h[hixk[K](i, j)] = ad(a.h[hixk[K](i, j)], b.h[hixk[K](i, j)])
    comptime if S and T > 1:
        comptime for n in range(NT):
            r.t[n] = ad(a.t[n], b.t[n])
    return r


@always_inline
def jsub[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    comptime if S and T > 1:
        var dst = jconst[K, T](Float32(0.0))
        _jsub_called[S](a, b, dst)
        dst.v = sb(a.v, b.v)   # the value word never crosses the call (RULE beside `_jadd_called`)
        return dst
    else:
        return _jsub_body[S](a, b)


@no_inline
def _jsub_called[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T], mut dst: JetN[K, T]):
    """Third order: `jsub`'s one called instantiation per (K, T, S) (module note)."""
    dst = _jsub_body[S](a, b)


@always_inline
def _jsub_body[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    comptime NT = (K * (K + 1) * (K + 2)) // 6
    var r = jconst[K, T](sb(a.v, b.v))
    comptime for i in range(K):
        r.d[i] = sb(a.d[i], b.d[i])
    comptime if S:
        comptime for i in range(K):
            comptime for j in range(i, K):
                r.h[hixk[K](i, j)] = sb(a.h[hixk[K](i, j)], b.h[hixk[K](i, j)])
    comptime if S and T > 1:
        comptime for n in range(NT):
            r.t[n] = sb(a.t[n], b.t[n])
    return r


@always_inline
def jaddc[K: Int, T: Int, //](a: JetN[K, T], c: Float32) -> JetN[K, T]:
    var r = a
    r.v = ad(a.v, c)
    return r


@always_inline
def jscale[K: Int, T: Int, //, S: Bool](a: JetN[K, T], c: Float32) -> JetN[K, T]:
    """c * a for a constant c."""
    comptime if S and T > 1:
        var dst = jconst[K, T](Float32(0.0))
        _jscale_called[S](a, c, dst)
        dst.v = ml(c, a.v)   # the value word never crosses the call (RULE beside `_jadd_called`)
        return dst
    else:
        return _jscale_body[S](a, c)


@no_inline
def _jscale_called[K: Int, T: Int, //, S: Bool](a: JetN[K, T], c: Float32, mut dst: JetN[K, T]):
    """Third order: `jscale`'s one called instantiation per (K, T, S) (module note)."""
    dst = _jscale_body[S](a, c)


@always_inline
def _jscale_body[K: Int, T: Int, //, S: Bool](a: JetN[K, T], c: Float32) -> JetN[K, T]:
    comptime NT = (K * (K + 1) * (K + 2)) // 6
    var r = jconst[K, T](ml(c, a.v))
    comptime for i in range(K):
        r.d[i] = ml(c, a.d[i])
    comptime if S:
        comptime for i in range(K):
            comptime for j in range(i, K):
                r.h[hixk[K](i, j)] = ml(c, a.h[hixk[K](i, j)])
    comptime if S and T > 1:
        comptime for n in range(NT):
            r.t[n] = ml(c, a.t[n])
    return r


@always_inline
def jmul[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    """a * b: d = a.v b.d + a.d b.v; h = a.v b.h + a.h b.v + a.d_i b.d_j + a.d_j b.d_i;
    t_ijk = a.v b_ijk + a_ijk b.v + a_i b_jk + a_j b_ik + a_k b_ij + a_ij b_k + a_ik b_j + a_jk b_i."""
    comptime if S and T > 1:
        var dst = jconst[K, T](Float32(0.0))
        _jmul_called[S](a, b, a.v, b.v, dst)
        dst.v = ml(a.v, b.v)   # the value word never crosses the call (RULE beside `_jadd_called`)
        return dst
    else:
        return _jmul_body[S](a, b, a.v, b.v)


@no_inline
def _jmul_called[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T], av: Float32, bv: Float32,
                                              mut dst: JetN[K, T]):
    """Third order: `jmul`'s one called instantiation per (K, T, S) (module note)."""
    # the operands' value words arrive as the scalars av, bv (RULE beside `_jadd_called`); dst.v is set by `jmul`
    dst = _jmul_body[S](a, b, av, bv)


@always_inline
def _jmul_body[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T], av: Float32, bv: Float32) -> JetN[K, T]:
    """a * b with the operands' value words given as av, bv (`a.v`, `b.v` inline; scalars across `_jmul_called`)."""
    var r = jconst[K, T](ml(av, bv))
    comptime for i in range(K):
        r.d[i] = ad(ml(av, b.d[i]), ml(a.d[i], bv))
    comptime if S:
        comptime for i in range(K):
            comptime for j in range(i, K):
                var k = hixk[K](i, j)
                var t = ad(ml(av, b.h[k]), ml(a.h[k], bv))
                t = ad(t, ml(a.d[i], b.d[j]))
                r.h[k] = ad(t, ml(a.d[j], b.d[i]))
    comptime if S and T > 1:
        comptime for i in range(K):
            comptime for j in range(i, K):
                comptime for k in range(j, K):
                    var n = h3ixk[K](i, j, k)
                    var x = ad(ml(av, b.t[n]), ml(a.t[n], bv))
                    x = ad(x, ml(a.d[i], b.h[hixk[K](j, k)]))
                    x = ad(x, ml(a.d[j], b.h[hixk[K](i, k)]))
                    x = ad(x, ml(a.d[k], b.h[hixk[K](i, j)]))
                    x = ad(x, ml(a.h[hixk[K](i, j)], b.d[k]))
                    x = ad(x, ml(a.h[hixk[K](i, k)], b.d[j]))
                    r.t[n] = ad(x, ml(a.h[hixk[K](j, k)], b.d[i]))
    return r


@always_inline
def jchain[K: Int, T: Int, //, S: Bool](a: JetN[K, T], f0: Float32, f1: Float32, f2: Float32,
                                        f3: Float32) -> JetN[K, T]:
    """phi(a) for a scalar function with phi(a.v) = f0, phi' = f1, phi'' = f2,
    phi''' = f3 (read only for a third-order jet):
    d = f1 a.d; h = f2 a.d_i a.d_j + f1 a.h;
    t_ijk = f3 a_i a_j a_k + f2 (a_ij a_k + a_ik a_j + a_jk a_i) + f1 a_ijk."""
    comptime if S and T > 1:
        var dst = jconst[K, T](Float32(0.0))
        _jchain_called[S](a, f0, f1, f2, f3, dst)
        dst.v = f0   # the value word never crosses the call (RULE beside `_jadd_called`)
        return dst
    else:
        return _jchain_body[S](a, f0, f1, f2, f3)


@no_inline
def _jchain_called[K: Int, T: Int, //, S: Bool](a: JetN[K, T], f0: Float32, f1: Float32, f2: Float32,
                                                f3: Float32, mut dst: JetN[K, T]):
    """Third order: `jchain`'s one called instantiation per (K, T, S) (module note)."""
    dst = _jchain_body[S](a, f0, f1, f2, f3)


@always_inline
def _jchain_body[K: Int, T: Int, //, S: Bool](a: JetN[K, T], f0: Float32, f1: Float32, f2: Float32,
                                              f3: Float32) -> JetN[K, T]:
    var r = jconst[K, T](f0)
    comptime for i in range(K):
        r.d[i] = ml(f1, a.d[i])
    comptime if S:
        comptime for i in range(K):
            comptime for j in range(i, K):
                var k = hixk[K](i, j)
                r.h[k] = ad(ml(f2, ml(a.d[i], a.d[j])), ml(f1, a.h[k]))
    comptime if S and T > 1:
        comptime for i in range(K):
            comptime for j in range(i, K):
                comptime for k in range(j, K):
                    var n = h3ixk[K](i, j, k)
                    var x = ml(f3, ml(ml(a.d[i], a.d[j]), a.d[k]))
                    var y = ml(a.h[hixk[K](i, j)], a.d[k])
                    y = ad(y, ml(a.h[hixk[K](i, k)], a.d[j]))
                    y = ad(y, ml(a.h[hixk[K](j, k)], a.d[i]))
                    x = ad(x, ml(f2, y))
                    r.t[n] = ad(x, ml(f1, a.t[n]))
    return r


@always_inline
def jexp[K: Int, T: Int, //, S: Bool](a: JetN[K, T]) -> JetN[K, T]:
    var e = ex(a.v)
    return jchain[S](a, e, e, e, e)


@always_inline
def jrecip[K: Int, T: Int, //, S: Bool](a: JetN[K, T]) -> JetN[K, T]:
    """1 / a: phi' = -1/a^2, phi'' = 2/a^3, phi''' = -6/a^4."""
    var inv = dv(Float32(1.0), a.v)
    var inv2 = ml(inv, inv)
    var f3 = Float32(0.0)
    comptime if S and T > 1:
        f3 = ml(Float32(-6.0), ml(inv2, inv2))
    return jchain[S](a, inv, -inv2, ml(Float32(2.0), ml(inv2, inv)), f3)


@always_inline
def jdiv[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    return jmul[S](a, jrecip[S](b))


@always_inline
def jsqrt[K: Int, T: Int, //, S: Bool](a: JetN[K, T]) -> JetN[K, T]:
    """sqrt(a): phi' = 1/(2 s), phi'' = -1/(4 s^3), phi''' = 3/(8 s^5) = -3 phi'' phi' / s."""
    var s = sq(a.v)
    var f1 = dv(Float32(0.5), s)
    var f2 = -dv(ml(f1, f1), s)
    var f3 = Float32(0.0)
    comptime if S and T > 1:
        f3 = ml(Float32(-3.0), dv(ml(f2, f1), s))
    return jchain[S](a, s, f1, f2, f3)
