# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The model-agnostic explainers on the host, for the CPU-only binding and
the CPU verification column (lane cgr2-metrics-shap, 2026-10-03):
xtrees/agnostic.mojo's units in xtrees/agnostic_device.mojo's stage order,
each stage's units in ascending t, so the words are the GPU columns'
words. GPU installs never run this file."""
from xtrees.agnostic import (
    F32P, I32P, U64P, I64P, kshap_mask_unit, kshap_synth_unit, bg_mean_unit, logit_unit, kshap_gram_unit,
    kshap_rhs_unit, kshap_pivot_unit, kshap_elim_unit, kshap_back_unit, fx_unit, pshap_perm_unit,
    pshap_synth_unit, pshap_marginal_unit,
)
from xtrees.agnostic_l1 import (
    KL1_NONE, KL1_FEATURES, kl1_words, kl1_ints, kl1_sample_unit, kl1_gram_unit, kl1_rhs_unit, kl1_output_unit,
    kl1_scale_unit, kl1_center_unit, kl1_select_unit, kl1_solve_unit,
)
from std.memory import bitcast


@always_inline
def _i32(mut v: List[Int32]) -> I32P:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _u64(mut v: List[UInt64]) -> U64P:
    return v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


struct _Masks(Movable):
    var masks: List[Int32]
    var w: List[UInt64]
    var perm: List[Int32]

    def __init__(out self, size_off: Int, size_w: Int, cdf: Int, R: Int, d: Int, m: Int, nfixed: Int, nfull: Int,
                 npaired: Int, L: Int, seed: Int, row0: Int, wrand: UInt64):
        self.masks = List[Int32](length=max(R * m * d, 1), fill=0)
        self.perm = List[Int32](length=max(R * m * d, 1), fill=0)
        self.w = List[UInt64](length=max(R * m, 1), fill=0)
        var so = I64P(unsafe_from_address=size_off)
        var sw = U64P(unsafe_from_address=size_w)
        var cd = U64P(unsafe_from_address=cdf)
        var pm = _i32(self.perm)
        var mk = _i32(self.masks)
        var wp = _u64(self.w)
        for t in range(R * m):
            kshap_mask_unit(t, d, m, nfixed, nfull, npaired, L, seed, row0, so, sw, cd, wrand, pm, mk, wp)


def kshap_synth(x: Int, bg: Int, size_off: Int, size_w: Int, cdf: Int, syn: Int, R: Int, nb: Int, d: Int, m: Int,
                nfixed: Int, nfull: Int, npaired: Int, L: Int, seed: Int, row0: Int, wrand: UInt64) raises:
    var total = R * m * nb * d
    if total <= 0:
        return
    var mk = _Masks(size_off, size_w, cdf, R, d, m, nfixed, nfull, npaired, L, seed, row0, wrand)
    var xp = F32P(unsafe_from_address=x)
    var bp = F32P(unsafe_from_address=bg)
    var sp = F32P(unsafe_from_address=syn)
    var mp = _i32(mk.masks)
    for t in range(total):
        kshap_synth_unit(t, nb, d, m, xp, bp, mp, sp)
    _ = len(mk.masks)


def _kselect(mut mk: _Masks, ey: U64P, fx: U64P, nul: U64P, phi: Int, R: Int, d: Int, k: Int, m: Int, mode: Int,
             limit: Int, word: UInt64):
    """xtrees/agnostic_device.mojo `_kselect_core` on the host: its units in ascending order, one unit's scratch used
    by every (row, output) in turn."""
    var cells = R * d * d
    var units = R * k
    var centred = mode != KL1_FEATURES
    var aug = List[UInt64](length=max(4 * R * m, 1), fill=0)
    var G = List[UInt64](length=cells, fill=0)
    var P = List[UInt64](length=cells, fill=0)
    var xy = List[UInt64](length=units * d, fill=0)
    var q = List[UInt64](length=units * d, fill=0)
    var tot = List[UInt64](length=2 * units, fill=0)
    var mu = List[UInt64](length=R * d, fill=0)
    var sd = List[UInt64](length=R * d, fill=0)
    var H = List[UInt64](length=cells if centred else 1, fill=0)
    var mp = _i32(mk.masks)
    var wp = _u64(mk.w)
    var ap = _u64(aug)
    var gp = _u64(G)
    var pp = _u64(P)
    var xp = _u64(xy)
    var qp = _u64(q)
    var tp = _u64(tot)
    var up = _u64(mu)
    var sp = _u64(sd)
    var hp = gp
    for t in range(R * m):
        kl1_sample_unit(t, d, mp, wp, ap)
    for t in range(cells):
        kl1_gram_unit(t, d, m, mp, wp, ap, gp, pp)
    for t in range(units * d):
        kl1_rhs_unit(t, d, m, k, mp, wp, ap, ey, fx, nul, xp, qp)
    if centred:
        for t in range(units):
            kl1_output_unit(t, m, k, ap, ey, fx, nul, tp)
        for t in range(R * d):
            kl1_scale_unit(t, d, m, mode, mp, ap, gp, up, sp)
        hp = _u64(H)
        for t in range(cells):
            kl1_center_unit(t, d, m, gp, up, sp, hp)
    var work = List[UInt64](length=kl1_words(d, mode), fill=0)
    var ints = List[Int32](length=kl1_ints(d, mode), fill=0)
    var sel = List[Int32](length=d, fill=0)
    var wk = _u64(work)
    var iw = _i32(ints)
    var lp = _i32(sel)
    var php = U64P(unsafe_from_address=phi)
    for t in range(units):
        var row = t // k
        var j = t - row * k
        kl1_select_unit(d, m, k, mode, limit, word, hp.unsafe_offset(row * d * d), xp.unsafe_offset(row * d * k + j),
                        up.unsafe_offset(row * d), sp.unsafe_offset(row * d), tp.unsafe_offset(2 * t), wk, iw, lp)
        kl1_solve_unit(t, d, k, pp, qp, fx, nul, lp, wk, iw, php)
    _ = len(aug)
    _ = len(G)
    _ = len(P)
    _ = len(xy)
    _ = len(q)
    _ = len(tot)
    _ = len(mu)
    _ = len(sd)
    _ = len(H)
    _ = len(work)
    _ = len(ints)
    _ = len(sel)
    _ = len(mk.masks)
    _ = len(mk.w)


def kshap_solve(yout: Int, fx: Int, fnull: Int, size_off: Int, size_w: Int, cdf: Int, phi: Int, R: Int, nb: Int,
                d: Int, k: Int, m: Int, nfixed: Int, nfull: Int, npaired: Int, L: Int, seed: Int, row0: Int,
                wrand: UInt64, link: Bool, l1_mode: Int = 0, l1_limit: Int = 0, l1_word: Int = 0) raises:
    """l1_mode (xtrees/agnostic_l1.mojo KL1_*), l1_limit, l1_word: the feature selection before the regression."""
    if R <= 0:
        return
    var mk = _Masks(size_off, size_w, cdf, R, d, m, nfixed, nfull, npaired, L, seed, row0, wrand)
    var ey = List[UInt64](length=max(R * m * k, 1), fill=0)
    var eyp = _u64(ey)
    var op = F32P(unsafe_from_address=yout)
    for t in range(R * m * k):
        bg_mean_unit(t, nb, k, op, eyp)
    if link:
        for t in range(R * m * k):
            logit_unit(t, eyp)
    var f64 = List[UInt64](length=max(R * k, 1), fill=0)
    var fxp = _u64(f64)
    var fx32 = F32P(unsafe_from_address=fx)
    for t in range(R * k):
        fx_unit(t, fx32, fxp)
    if link:
        for t in range(R * k):
            logit_unit(t, fxp)
    var nul = U64P(unsafe_from_address=fnull)
    if l1_mode != KL1_NONE and d > 1:
        _kselect(mk, eyp, fxp, nul, phi, R, d, k, m, l1_mode, l1_limit, bitcast[DType.uint64](Int64(l1_word)))
        _ = len(ey)
        _ = len(f64)
        return
    var q = d - 1
    var A = List[UInt64](length=max(R * q * q, 1), fill=0)
    var B = List[UInt64](length=max(R * q * k, 1), fill=0)
    var p0 = List[Int32](length=max(R * q, 1), fill=0)
    var p1 = List[Int32](length=max(R * q, 1), fill=0)
    var sol = List[UInt64](length=max(R * k * q, 1), fill=0)
    var Ap = _u64(A)
    var Bp = _u64(B)
    var mp = _i32(mk.masks)
    var wp = _u64(mk.w)
    if q > 0:
        for t in range(R * q * q):
            kshap_gram_unit(t, d, m, mp, wp, Ap, _i32(p0))
        for t in range(R * q * k):
            kshap_rhs_unit(t, d, m, k, mp, wp, eyp, fxp, nul, Bp)
    var in0 = True
    for col in range(q):
        var pin = _i32(p0) if in0 else _i32(p1)
        var pout = _i32(p1) if in0 else _i32(p0)
        for t in range(R):
            kshap_pivot_unit(t, q, col, Ap, pin, pout)
        var nr = q - 1 - col
        for t in range(R * nr * (nr + k)):
            kshap_elim_unit(t, q, k, col, Ap, Bp, pout)
        in0 = not in0
    var pfin = _i32(p0) if in0 else _i32(p1)
    var php = U64P(unsafe_from_address=phi)
    for t in range(R * k):
        kshap_back_unit(t, d, k, Ap, Bp, pfin, fxp, nul, _u64(sol), php)
    _ = len(mk.masks)
    _ = len(ey)
    _ = len(f64)
    _ = len(A)
    _ = len(B)
    _ = len(p0)
    _ = len(p1)
    _ = len(sol)


def pshap_synth(x: Int, bg: Int, syn: Int, R: Int, nb: Int, d: Int, np: Int, seed: Int, row0: Int) raises:
    var total = R * np * (2 * d + 1) * nb * d
    if total <= 0:
        return
    var perm = List[Int32](length=R * np * d, fill=0)
    var inv = List[Int32](length=R * np * d, fill=0)
    for t in range(R * np):
        pshap_perm_unit(t, d, np, seed, row0, _i32(perm), _i32(inv))
    var xp = F32P(unsafe_from_address=x)
    var bp = F32P(unsafe_from_address=bg)
    var sp = F32P(unsafe_from_address=syn)
    var ip = _i32(inv)
    for t in range(total):
        pshap_synth_unit(t, nb, d, np, xp, bp, ip, sp)
    _ = len(perm)
    _ = len(inv)


def pshap_values(yout: Int, phi: Int, R: Int, nb: Int, d: Int, k: Int, np: Int, seed: Int, row0: Int) raises:
    var mm = np * (2 * d + 1)
    if R * d * k <= 0 or mm <= 0:
        return
    var perm = List[Int32](length=R * np * d, fill=0)
    var inv = List[Int32](length=R * np * d, fill=0)
    for t in range(R * np):
        pshap_perm_unit(t, d, np, seed, row0, _i32(perm), _i32(inv))
    var ey = List[UInt64](length=R * mm * k, fill=0)
    var op = F32P(unsafe_from_address=yout)
    for t in range(R * mm * k):
        bg_mean_unit(t, nb, k, op, _u64(ey))
    var php = U64P(unsafe_from_address=phi)
    for t in range(R * d * k):
        pshap_marginal_unit(t, d, k, np, _i32(inv), _u64(ey), php)
    _ = len(perm)
    _ = len(inv)
    _ = len(ey)


def bg_mean(y: Int, res: Int, m: Int, nb: Int, k: Int) raises:
    var yp = F32P(unsafe_from_address=y)
    var rp = U64P(unsafe_from_address=res)
    for t in range(m * k):
        bg_mean_unit(t, nb, k, yp, rp)
