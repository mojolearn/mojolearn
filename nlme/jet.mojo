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
from std.sys.info import size_of
from nlme.arith import ml, ad, sb, dv, ex, sq
from nlme.layout import MK, T3, hixk, h3ixk


# NO IMPLICIT PADDING (lane nlme-bits-1, 2026-11-30; nlme-bits-1-work/layout.md has the offset table). A JetN crosses
# `@no_inline` calls through memory (the third-order `_j*_called` bodies, nlme/pk.mojo `_pk_modes_called`), and on
# the NVIDIA device an implicitly padded jet lost bits there (the old layout: `v` at 0, then 28 bytes of padding before
# `d`; checks/native_tests/jet_return_device_check.mojo V3 / V3b / N5, jobs nvc-measure-20261130T151858Z-06478d,
# -152846Z-7416ec, -154712Z-dc4855), while every layout without that padding crossed exactly (N1 - N4). So the fields
# run from the widest alignment down and every byte belongs to a field: `t` (TT lanes: T, or HW at T = 1, where `t` is
# never written or read), `h`, a pad `z1`, `d`, the value `v` with seven Float32 pads, a pad `z2`. TT, Z1 and Z2 are
# chosen per (HW, T) so each field starts at a multiple of its alignment and the size is a multiple of the struct's
# alignment (4 TT); `jconst` asserts it at compile time for every (K, T) instantiated (`jet_layout_exact`
# for the check). The sizes equal the old ones except at (HW 16, T 1): 256 bytes, was 192. Pads are written
# 0.0 by `jconst` and never read.
@fieldwise_init
struct JetN[K: Int, T: Int](ImplicitlyCopyable, Movable):
    #: Hessian lanes: the K (K + 1) / 2 packed entries, rounded up to a power of two.
    # (lane pmx-gaps-2: 64 at the extended width 8, whose 36 entries do not fit 32; 5 and 7 unchanged)
    comptime HW = 16 if Self.K <= 5 else (32 if Self.K <= 7 else 64)
    #: lanes of `t`: the third-order entries, or HW at first and second order (unused, it carries the alignment)
    comptime TT = Self.T if Self.T > 1 else Self.HW
    #: pad lanes after `h` and at the tail (layout.md: (16,1) 8/8, (16,64) 16/16, (32,1) 8/8, (32,128) 16/64,
    #: (64,1) 16/32, (64,128) 16/32)
    comptime Z1 = 8 if (Self.T == 1 and Self.HW <= 32) else 16
    comptime Z2 = ((8 if Self.HW <= 32 else 32) if Self.T == 1
                   else (16 if Self.HW == 16 else (64 if Self.HW == 32 else 32)))
    var t: SIMD[DType.float32, Self.TT]
    var h: SIMD[DType.float32, Self.HW]
    var z1: SIMD[DType.float32, Self.Z1]
    var d: SIMD[DType.float32, 8]
    var v: Float32
    var p1: Float32
    var p2: Float32
    var p3: Float32
    var p4: Float32
    var p5: Float32
    var p6: Float32
    var p7: Float32
    #: the jet's Float32 words (its size / 4: no padding) and the word index of `v`
    comptime WORDS = Self.TT + Self.HW + Self.Z1 + 8 + 8 + Self.Z2
    comptime OV = Self.TT + Self.HW + Self.Z1 + 8
    var z2: SIMD[DType.float32, Self.Z2]


def jet_layout_exact[K: Int, T: Int]() -> Bool:
    """True when JetN[K, T] has no implicit padding: its size is the sum of its fields' sizes (the native check
    `jet_return_device_check` calls it for every width and order the family instantiates)."""
    comptime J = JetN[K, T]
    comptime fields = 4 * (J.TT + J.HW + J.Z1 + 8 + 8 + J.Z2)
    return size_of[J]() == fields


comptime Jet = JetN[MK, 1]
comptime Jet3 = JetN[MK, T3]


@always_inline
def jconst[K: Int, T: Int](c: Float32) -> JetN[K, T]:
    comptime J = JetN[K, T]
    # every width the family instantiates is laid out with no implicit padding (the NO IMPLICIT PADDING note above)
    comptime assert size_of[J]() == 4 * (J.TT + J.HW + J.Z1 + 8 + 8 + J.Z2), "JetN has implicit padding at this width"
    var z = Float32(0.0)
    return J(SIMD[DType.float32, J.TT](0.0), SIMD[DType.float32, J.HW](0.0), SIMD[DType.float32, J.Z1](0.0),
             SIMD[DType.float32, 8](0.0), c, z, z, z, z, z, z, z, SIMD[DType.float32, J.Z2](0.0))


@always_inline
def jvar[K: Int, T: Int](c: Float32, i: Int) -> JetN[K, T]:
    var r = jconst[K, T](c)
    r.d[i] = Float32(1.0)
    return r


#: a pointer to a jet's Float32 words (the per-thread scratch form of nlme/pk.mojo `SubjectDose.record`)
comptime JetWords = MutPointer[Float32, MutAnyOrigin]


@always_inline
def jet_store_words[K: Int, T: Int](j: JetN[K, T], p: JetWords):
    """The jet's words in layout order (t, h, z1, d, v, pads, z2) at p; the pads are not written (never read)."""
    comptime J = JetN[K, T]
    comptime assert size_of[J]() == 4 * J.WORDS, "JetN words != its size"
    for k in range(J.TT):
        p[k] = j.t[k]
    for k in range(J.HW):
        p[J.TT + k] = j.h[k]
    for k in range(8):
        p[J.OV - 8 + k] = j.d[k]
    p[J.OV] = j.v


@always_inline
def jet_words_of[K: Int, T: Int](ref j: JetN[K, T]) -> JetWords:
    """The address of a jet's own words (no copy): a JetN is exactly `WORDS` Float32 words in layout order."""
    comptime assert size_of[JetN[K, T]]() == 4 * JetN[K, T].WORDS, "JetN words != its size"
    return UnsafePointer(to=j).unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().bitcast[Float32]()


@always_inline
def jet_load_words[K: Int, T: Int](p: JetWords) -> JetN[K, T]:
    """The jet whose words `jet_store_words` wrote at p (pads zero)."""
    comptime J = JetN[K, T]
    var j = jconst[K, T](p[J.OV])
    for k in range(J.TT):
        j.t[k] = p[k]
    for k in range(J.HW):
        j.h[k] = p[J.TT + k]
    for k in range(8):
        j.d[k] = p[J.OV - 8 + k]
    return j


comptime _OP_JADD = 0
comptime _OP_JSUB = 1
comptime _OP_JSCALE = 2
comptime _OP_JMUL = 3
comptime _OP_JCHAIN = 4


@always_inline
def _third[K: Int, T: Int, S: Bool, OP: Int](a: JetN[K, T], b: JetN[K, T], c0: Float32, c1: Float32, c2: Float32,
                                             c3: Float32) -> JetN[K, T]:
    """Third order (lane nlme-bits-1): ONE called body that reads the operands' words and writes the result's words
    through raw word pointers INTO THE JETS' OWN STORAGE (no struct field is accessed through a reference across the
    call: the RULE beside `_jadd_called`; a JetN is exactly its words, no padding). No scratch: the only local is the
    result (an earlier form copied the words through three Arrays per call site and the Laplace kernel's frame ran
    the device out of memory, job nvc-measure-20261130T164711Z-e7eb80)."""
    var r = jconst[K, T](Float32(0.0))
    var pa = jet_words_of[K, T](a)
    var pb = jet_words_of[K, T](b)
    var pr = jet_words_of[K, T](r)
    comptime if OP == _OP_JADD:
        _jadd_called[K, T, S](pa, pb, pr)
    comptime if OP == _OP_JSUB:
        _jsub_called[K, T, S](pa, pb, pr)
    comptime if OP == _OP_JSCALE:
        _jscale_called[K, T, S](pa, c0, pr)
    comptime if OP == _OP_JMUL:
        _jmul_called[K, T, S](pa, pb, pr)
    comptime if OP == _OP_JCHAIN:
        _jchain_called[K, T, S](pa, c0, c1, c2, c3, pr)
    # r was written through pr by the call: named here, after it (AGENTS.md part 6)
    return r


@always_inline
def jadd[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    comptime if S and T > 1:
        return _third[K, T, S, _OP_JADD](a, b, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    else:
        return _jadd_body[S](a, b)


# RULE (lane nlme-bits-1, 2026-11-30, measured): in an NVIDIA kernel a `@no_inline` function must not access struct
# fields through a reference parameter (operands or result). It takes scalars and raw Float32 word pointers
# (`JetWords`), loads its operands into LOCAL jets (`jet_load_words`), runs the one inline body and stores the result
# words (`jet_store_words`); its inline wrapper (`_third`) moves the operands' words to and from caller-side scratch.
# Measured on the L40S: with the operands built exactly, every third-order op run INLINE was exact while the same
# body CALLED with JetN reference parameters returned ~63 % of its words with the low byte replaced by trunc(value)
# (checks/native_tests/jet_return_device_check.mojo test_t3c_*, job nvc-measure-20261130T164157Z-f398b5: jadd host
# 0x421d7ae1, device 0x421d7a27); a callee taking flat Float32 word buffers (N6, job
# nvc-measure-20261130T154712Z-dc4855) and a pure copy of a JetN (test_real_jet_*) were exact. The jets also carry no
# implicit padding (the layout note above). Reproducer and the ask: nlme-bits-1-work/MODULAR_ASK.md (not sent).
@no_inline
def _jadd_called[K: Int, T: Int, S: Bool](pa: JetWords, pb: JetWords, pr: JetWords):
    """Third order: `jadd`'s one called instantiation per (K, T, S) (module note)."""
    jet_store_words[K, T](_jadd_body[S](jet_load_words[K, T](pa), jet_load_words[K, T](pb)), pr)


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
        return _third[K, T, S, _OP_JSUB](a, b, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    else:
        return _jsub_body[S](a, b)


@no_inline
def _jsub_called[K: Int, T: Int, S: Bool](pa: JetWords, pb: JetWords, pr: JetWords):
    """Third order: `jsub`'s one called instantiation per (K, T, S) (module note)."""
    jet_store_words[K, T](_jsub_body[S](jet_load_words[K, T](pa), jet_load_words[K, T](pb)), pr)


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
        return _third[K, T, S, _OP_JSCALE](a, a, c, Float32(0.0), Float32(0.0), Float32(0.0))
    else:
        return _jscale_body[S](a, c)


@no_inline
def _jscale_called[K: Int, T: Int, S: Bool](pa: JetWords, c: Float32, pr: JetWords):
    """Third order: `jscale`'s one called instantiation per (K, T, S) (module note)."""
    jet_store_words[K, T](_jscale_body[S](jet_load_words[K, T](pa), c), pr)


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
        return _third[K, T, S, _OP_JMUL](a, b, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    else:
        return _jmul_body[S](a, b)


@no_inline
def _jmul_called[K: Int, T: Int, S: Bool](pa: JetWords, pb: JetWords, pr: JetWords):
    """Third order: `jmul`'s one called instantiation per (K, T, S) (module note)."""
    jet_store_words[K, T](_jmul_body[S](jet_load_words[K, T](pa), jet_load_words[K, T](pb)), pr)


@always_inline
def _jmul_body[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    var r = jconst[K, T](ml(a.v, b.v))
    comptime for i in range(K):
        r.d[i] = ad(ml(a.v, b.d[i]), ml(a.d[i], b.v))
    comptime if S:
        comptime for i in range(K):
            comptime for j in range(i, K):
                var k = hixk[K](i, j)
                var t = ad(ml(a.v, b.h[k]), ml(a.h[k], b.v))
                t = ad(t, ml(a.d[i], b.d[j]))
                r.h[k] = ad(t, ml(a.d[j], b.d[i]))
    comptime if S and T > 1:
        comptime for i in range(K):
            comptime for j in range(i, K):
                comptime for k in range(j, K):
                    var n = h3ixk[K](i, j, k)
                    var x = ad(ml(a.v, b.t[n]), ml(a.t[n], b.v))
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
        return _third[K, T, S, _OP_JCHAIN](a, a, f0, f1, f2, f3)
    else:
        return _jchain_body[S](a, f0, f1, f2, f3)


@no_inline
def _jchain_called[K: Int, T: Int, S: Bool](pa: JetWords, f0: Float32, f1: Float32, f2: Float32, f3: Float32,
                                             pr: JetWords):
    """Third order: `jchain`'s one called instantiation per (K, T, S) (module note)."""
    jet_store_words[K, T](_jchain_body[S](jet_load_words[K, T](pa), f0, f1, f2, f3), pr)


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
