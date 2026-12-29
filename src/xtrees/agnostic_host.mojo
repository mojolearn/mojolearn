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
    KL1_NONE, KL1_FEATURES, KL1_CRITERION, kl1_words, kl1_ints, kl1_turns, kl1_runs, kl1_sample_unit, kl1_gram_unit,
    kl1_rhs_unit, kl1_output_unit, kl1_scale_unit, kl1_center_unit, kl1_copy_cell, kl1_sweep_cell, kl1_pivot_unit,
    kl1_begin_unit, kl1_start_unit, kl1_lead_unit, kl1_product_unit, kl1_step_unit, kl1_keep_unit, kl1_reduce_cell,
    kl1_answer_unit,
)
from core.host_lanes import host_row_tasks
from core.host_parallel import host_parallelize
from core.soft_f64 import sf64_sub
from std.memory import bitcast
from xtrees.tree_import_host import _tasks_over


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


def _least_squares(M: Int, w: U64P, iw: I32P):
    """xtrees/agnostic_device.mojo `_l1_least_squares` of one block."""
    for f in range(M):
        kl1_pivot_unit(f, M, w, iw)
        for cell in range(M * M):
            kl1_sweep_cell(cell, M, w, iw)


def kselect_one(M: Int, m: Int, k: Int, mode: Int, limit: Int, word: UInt64, H: U64P, xy: U64P, mu: U64P, sd: U64P,
                tot: U64P, P: U64P, y: U64P, total: UInt64, w: U64P, iw: I32P, phi: U64P):
    """One (row, output) of `_kselect`: the feature selection and the regression on what it keeps (xtrees/agnostic_l1.mojo),
    the units of the device's launches in their order. H, mu, sd and P are the row's; xy, y and phi hold feature f at
    f * k; w and iw the block (`kl1_words`, `kl1_ints`)."""
    kl1_begin_unit(M, m, k, mode, xy, mu, sd, tot, w, iw)
    if mode == KL1_CRITERION:
        for cell in range(M * M):
            kl1_copy_cell(cell, H, w)
        _least_squares(M, w, iw)
    kl1_start_unit(M, m, mode, w, iw)
    for cell in range(M * M):
        kl1_copy_cell(cell, H, w)
    for _ in range(kl1_turns(mode, limit)):
        kl1_lead_unit(M, m, mode, limit, word, w, iw)
        if not kl1_runs(M, iw):
            break
        for cell in range(M * M):
            kl1_sweep_cell(cell, M, w, iw)
        for f in range(M):
            kl1_product_unit(f, M, w, iw)
        kl1_step_unit(M, mode, w, iw)
    kl1_keep_unit(M, k, mode, P, y, total, w, iw)
    for cell in range(M * M):
        kl1_reduce_cell(cell, M, P, w, iw)
    _least_squares(M, w, iw)
    kl1_answer_unit(M, k, total, w, iw, phi)


def _kselect(mut mk: _Masks, ey: U64P, fx: U64P, nul: U64P, phi: Int, R: Int, d: Int, k: Int, m: Int, mode: Int,
             limit: Int, word: UInt64):
    """xtrees/agnostic_device.mojo `_kselect_core` on the host: its stages in order, each stage's units (independent)
    split over the host's cores, as the (row, output) pairs' paths are, one block a task. A chunk that runs inside the
    explainer's own workers runs them on its thread."""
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
    def _sample(t: Int) {imm d, imm mp, imm wp, imm ap}:
        kl1_sample_unit(t, d, mp, wp, ap)
    _tasks_over(_sample, R * m, 32 * d)
    def _gram(t: Int) {imm d, imm m, imm mp, imm wp, imm ap, imm gp, imm pp}:
        kl1_gram_unit(t, d, m, mp, wp, ap, gp, pp)
    _tasks_over(_gram, cells, 32 * m)
    def _rhs(t: Int) {imm d, imm m, imm k, imm mp, imm wp, imm ap, imm ey, imm fx, imm nul, imm xp, imm qp}:
        kl1_rhs_unit(t, d, m, k, mp, wp, ap, ey, fx, nul, xp, qp)
    _tasks_over(_rhs, units * d, 64 * m)
    if centred:
        def _output(t: Int) {imm m, imm k, imm ap, imm ey, imm fx, imm nul, imm tp}:
            kl1_output_unit(t, m, k, ap, ey, fx, nul, tp)
        _tasks_over(_output, units, 64 * m)
        def _scale(t: Int) {imm d, imm m, imm mode, imm mp, imm ap, imm gp, imm up, imm sp}:
            kl1_scale_unit(t, d, m, mode, mp, ap, gp, up, sp)
        _tasks_over(_scale, R * d, 32 * m)
        hp = _u64(H)
        var cp = hp
        def _center(t: Int) {imm d, imm m, imm gp, imm up, imm sp, imm cp}:
            kl1_center_unit(t, d, m, gp, up, sp, cp)
        _tasks_over(_center, cells, 64)
    var php = U64P(unsafe_from_address=phi)
    # the (row, output) pairs in contiguous ranges, a task's pairs over one block of its own
    var tasks = max(1, host_row_tasks(units, 128 * d * d * d))
    var chunk = (units + tasks - 1) // tasks
    def _pairs(task: Int) {imm chunk, imm units, imm d, imm m, imm k, imm mode, imm limit, imm word, imm hp, imm xp,
                           imm up, imm sp, imm tp, imm pp, imm qp, imm fx, imm nul, imm php}:
        var work = List[UInt64](length=kl1_words(d), fill=0)
        var ints = List[Int32](length=kl1_ints(d), fill=0)
        var wk = _u64(work)
        var iw = _i32(ints)
        for t in range(task * chunk, min(units, (task + 1) * chunk)):
            var row = t // k
            var j = t - row * k
            var at = row * d * k + j
            kselect_one(d, m, k, mode, limit, word, hp.unsafe_offset(row * d * d), xp.unsafe_offset(at),
                        up.unsafe_offset(row * d), sp.unsafe_offset(row * d), tp.unsafe_offset(2 * t),
                        pp.unsafe_offset(row * d * d), qp.unsafe_offset(at),
                        sf64_sub(fx[unsafe_offset=t], nul[unsafe_offset=j]), wk, iw, php.unsafe_offset(at))
        _ = len(work)
        _ = len(ints)
    host_parallelize(_pairs, tasks)
    _ = len(aug)
    _ = len(G)
    _ = len(P)
    _ = len(xy)
    _ = len(q)
    _ = len(tot)
    _ = len(mu)
    _ = len(sd)
    _ = len(H)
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
