# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DIRECTIONAL DERIVATIVE NUMBERS (lane laplace-scratch-1): eight float32 words whatever the model's
width, so the code that runs a compartment model over them has ONE size for every structural width and every order.

A `HD[A]` is a value with a few DIRECTIONAL derivatives, the directions chosen by the caller per pass:

    A = 1   the gradient algebra: word 0 the value, words 1 .. 7 seven independent first derivatives
            (the eta gradient of the inner search: word 1 + a is d / d eta_a).
    A = 2   two directions s, t (hyper-dual): words (1, s, t, st): value, D_s, D_t and the exact mixed second
            directional derivative D_s D_t (no differencing, no cancellation).
    A = 3   three directions s, t, u: word m holds the mixed derivative along the directions whose bits are set in m
            (bit 0 s, bit 1 t, bit 2 u): word 7 is the exact third directional derivative D_s D_t D_u.

    A = 0   the value alone (word 0): simulation, the SAEM chains (lane nlme-passes-1).
    A = 4   one direction s and three directions t1, t2, t3 with every mixed s t_i but no t_i t_j (lane
            nlme-passes-1): words (1, s, t1, s t1, t2, s t2, t3, s t3). A product is 21 multiplications; one pass
            carries D_s, D_ti and the exact D_s D_ti of three t at once (FO, FOCE, FOCEI: nlme/passes.mojo).

A direction may repeat (s = t = w gives D_w^2 in word 3). A product at A = 3 is 27 pinned multiplications, at A = 2
nine, at A = 1 thirteen; none depends on the number of structural parameters. Every operation is the family's
pinned float32 arithmetic (nlme/arith.mojo) in a fixed order: the same bits on every vendor and on the host.
"""
from nlme.arith import ml, ad, sb, dv, ex, lg, sq

comptime HW = 8
comptime Words = SIMD[DType.float32, 8]
comptime HPtr = MutPointer[Float32, MutAnyOrigin]


# THE THREAD'S WORDS (moved here from the deleted nlme/jet.mojo): the two pointers of one thread's workspace, the
# dosing engine's words and the number words (nlme/pk.mojo `HdLayout`). Its pointer fields are untracked-origin
# pointers (a struct field cannot expose AnyOrigin), handed out as any-origin words by `ew()` / `jw()`; no other nlme
# struct holds a workspace pointer (they keep Int word offsets and read through their NlmeArena).
comptime ArenaWords = MutPointer[Float32, MutUntrackedOrigin]


struct NlmeArena(TrivialRegisterPassable):
    var ew_p: ArenaWords
    var jw_p: ArenaWords

    @always_inline
    def __init__(out self, ew: HPtr, jw: HPtr):
        self.ew_p = ew.unsafe_origin_cast[MutUntrackedOrigin]()
        self.jw_p = jw.unsafe_origin_cast[MutUntrackedOrigin]()

    @always_inline
    def ew(self) -> HPtr:
        """The engine words of this thread (contiguous)."""
        return self.ew_p.unsafe_origin_cast[MutAnyOrigin]()

    @always_inline
    def jw(self) -> HPtr:
        """The number words of this thread (contiguous)."""
        return self.jw_p.unsafe_origin_cast[MutAnyOrigin]()


@fieldwise_init
struct HD[A: Int](ImplicitlyCopyable, Movable):
    var w: Words
    #: live words: 8 for the gradient algebra (value + 7 lanes) and three directions, 4 for two directions
    comptime N = 1 if Self.A == 0 else (4 if Self.A == 2 else 8)


@always_inline
def hconst[A: Int](c: Float32) -> HD[A]:
    var r = HD[A](Words(0.0))
    r.w[0] = c
    return r


@always_inline
def hload[A: Int](p: HPtr) -> HD[A]:
    return HD[A](p.unsafe_load[width=8, alignment=4](0))


@always_inline
def hstore[A: Int](x: HD[A], p: HPtr):
    p.unsafe_store[width=8, alignment=4](0, x.w)


@always_inline
def hadd[A: Int, //](a: HD[A], b: HD[A]) -> HD[A]:
    var r = HD[A](Words(0.0))
    comptime for i in range(HD[A].N):
        r.w[i] = ad(a.w[i], b.w[i])
    return r


@always_inline
def hsub[A: Int, //](a: HD[A], b: HD[A]) -> HD[A]:
    var r = HD[A](Words(0.0))
    comptime for i in range(HD[A].N):
        r.w[i] = sb(a.w[i], b.w[i])
    return r


@always_inline
def hscale[A: Int, //](a: HD[A], c: Float32) -> HD[A]:
    var r = HD[A](Words(0.0))
    comptime for i in range(HD[A].N):
        r.w[i] = ml(c, a.w[i])
    return r


@always_inline
def haddc[A: Int, //](a: HD[A], c: Float32) -> HD[A]:
    var r = a
    r.w[0] = ad(a.w[0], c)
    return r


@always_inline
def hmul[A: Int, //](a: HD[A], b: HD[A]) -> HD[A]:
    """a b. Gradient algebra: word i = a0 b_i + a_i b0. Directions: word m = sum over the subsets `sub` of m, in
    ascending order, of a[sub] b[m - sub]."""
    var r = HD[A](Words(0.0))
    comptime if A == 0:
        r.w[0] = ml(a.w[0], b.w[0])
    elif A == 1:
        r.w[0] = ml(a.w[0], b.w[0])
        comptime for i in range(1, 8):
            r.w[i] = ad(ml(a.w[0], b.w[i]), ml(a.w[i], b.w[0]))
    elif A == 4:
        r.w[0] = ml(a.w[0], b.w[0])
        r.w[1] = ad(ml(a.w[0], b.w[1]), ml(a.w[1], b.w[0]))
        comptime for i in range(1, 4):
            r.w[2 * i] = ad(ml(a.w[0], b.w[2 * i]), ml(a.w[2 * i], b.w[0]))
            var acc = ml(a.w[0], b.w[2 * i + 1])
            acc = ad(acc, ml(a.w[1], b.w[2 * i]))
            acc = ad(acc, ml(a.w[2 * i], b.w[1]))
            r.w[2 * i + 1] = ad(acc, ml(a.w[2 * i + 1], b.w[0]))
    else:
        comptime for m in range(HD[A].N):
            var acc = ml(a.w[0], b.w[m])
            comptime for sub in range(1, m + 1):
                comptime if (sub & m) == sub:
                    acc = ad(acc, ml(a.w[sub], b.w[m ^ sub]))
            r.w[m] = acc
    return r


@always_inline
def hchain[A: Int, //](a: HD[A], f0: Float32, f1: Float32, f2: Float32, f3: Float32) -> HD[A]:
    """phi(a) for a scalar function with phi(a0) = f0, phi' = f1, phi'' = f2, phi''' = f3 (f2 read from two
    directions on, f3 at three)."""
    var r = HD[A](Words(0.0))
    r.w[0] = f0
    comptime if A == 0:
        pass
    elif A == 1:
        comptime for i in range(1, 8):
            r.w[i] = ml(f1, a.w[i])
    elif A == 4:
        r.w[1] = ml(f1, a.w[1])
        comptime for i in range(1, 4):
            r.w[2 * i] = ml(f1, a.w[2 * i])
            r.w[2 * i + 1] = ad(ml(f1, a.w[2 * i + 1]), ml(f2, ml(a.w[1], a.w[2 * i])))
    else:
        r.w[1] = ml(f1, a.w[1])
        r.w[2] = ml(f1, a.w[2])
        r.w[3] = ad(ml(f1, a.w[3]), ml(f2, ml(a.w[1], a.w[2])))
        comptime if A == 3:
            r.w[4] = ml(f1, a.w[4])
            r.w[5] = ad(ml(f1, a.w[5]), ml(f2, ml(a.w[1], a.w[4])))
            r.w[6] = ad(ml(f1, a.w[6]), ml(f2, ml(a.w[2], a.w[4])))
            var y = ml(a.w[1], a.w[6])
            y = ad(y, ml(a.w[2], a.w[5]))
            y = ad(y, ml(a.w[4], a.w[3]))
            var x = ml(f3, ml(ml(a.w[1], a.w[2]), a.w[4]))
            x = ad(x, ml(f2, y))
            r.w[7] = ad(x, ml(f1, a.w[7]))
    return r


@always_inline
def hexp[A: Int, //](a: HD[A]) -> HD[A]:
    var e = ex(a.w[0])
    return hchain(a, e, e, e, e)


@always_inline
def hrecip[A: Int, //](a: HD[A]) -> HD[A]:
    """1 / a: phi' = -1/a^2, phi'' = 2/a^3, phi''' = -6/a^4."""
    var inv = dv(Float32(1.0), a.w[0])
    var inv2 = ml(inv, inv)
    return hchain(a, inv, -inv2, ml(Float32(2.0), ml(inv2, inv)), ml(Float32(-6.0), ml(inv2, inv2)))


@always_inline
def hdiv[A: Int, //](a: HD[A], b: HD[A]) -> HD[A]:
    return hmul(a, hrecip(b))


@always_inline
def hsqrt[A: Int, //](a: HD[A]) -> HD[A]:
    """sqrt(a): phi' = 1/(2 s), phi'' = -1/(4 s^3), phi''' = 3/(8 s^5) = -3 phi'' phi' / s."""
    var s = sq(a.w[0])
    var f1 = dv(Float32(0.5), s)
    var f2 = -dv(ml(f1, f1), s)
    return hchain(a, s, f1, f2, ml(Float32(-3.0), dv(ml(f2, f1), s)))


@always_inline
def hlog[A: Int, //](a: HD[A]) -> HD[A]:
    """log(a): phi' = 1/a, phi'' = -1/a^2, phi''' = 2/a^3."""
    var inv = dv(Float32(1.0), a.w[0])
    var inv2 = ml(inv, inv)
    return hchain(a, lg(a.w[0]), inv, -inv2, ml(Float32(2.0), ml(inv2, inv)))
