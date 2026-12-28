# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The change-point methods (lane nf-signal, 2026-12-01; on the GPU since lane cov-nf-a, 2026-12-01, the GPU-gap
round): PELT (ruptures' `Pelt`, cost "l2") and Bayesian online change-point detection (Adams and MacKay 2007; the
`bayesian_changepoint_detection` package's `online_changepoint_detection` with a constant hazard and the Student-t
observation model).

ONE BODY PER METHOD, ONE SERIES PER UNIT. `pelt_body` and `bocpd_body` are the whole method for one series, over
float64 WORDS (core/d64_words.mojo: the native double on the host, soft binary64 in a kernel, the same IEEE words;
core/d64_math.mojo for log Gamma), with every array a slice of a workspace the caller sizes (no allocation inside).
The host column (`pelt_run`, `bocpd_run`, signal/host/sig_host.mojo) calls them on host lists; the device
(signal/device/sig_device.mojo `sig_pelt_kernel`, `sig_bocpd_kernel`) runs one series per thread over device
workspaces. Each series' recursion is sequential by nature (PELT's admissible set, the run-length posterior), so the
GPU form is the batch of series; the public calls pass one series. The words are the float64 code's: host bits are
unchanged (every operation is the same IEEE operation in the same order).

PINNED DECISIONS (hazard rows):
  * PELT argmin: candidates are scanned in admissible order (the order ruptures appends them); the best is replaced
    only by a STRICTLY smaller total, so a tie keeps the EARLIEST candidate (Python's min over the list does the
    same). Pruning keeps t when its total <= best + pen (ruptures' test).
  * PELT segment cost: sum over the dimensions of (S2_e - S2_t) - (S1_e - S1_t)^2 / (e - t) with prefix sums S1, S2
    accumulated in ascending order.
  * BOCPD MAP run length: argmax of a posterior column, TIE -> the shortest run length.
  * lgamma: Stirling's series (Bernoulli coefficients, exact rationals) at x >= 15 after the upward shift.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dw, dv, dadd, dsub, dmul, ddiv, dexp, dlog, dlt, dle, dgt, dfrom_int,
)
from core.d64_math import D64_PI, dlgamma

comptime DP = MutPointer[UInt64, MutAnyOrigin]
comptime IP = MutPointer[Int64, MutAnyOrigin]

#: PELT's refusal word (the count slot of the output): no segmentation satisfies min_size and jump
comptime PELT_NO_SEGMENTATION = -1


def lgamma64(x_in: Float64) -> Float64:
    """log Gamma(x) for x > 0 on the host (core/d64_math.mojo `dlgamma`, the kernels' body)."""
    return dv(dlgamma(dw(x_in)))


# ================================================================ PELT


@always_inline
def pelt_int_words(n: Int) -> Int:
    """Int64 workspace words of one series: known, back, admissible, candidates (n + 2 each)."""
    return 4 * (n + 2)


@always_inline
def pelt_d64_words(n: Int, d: Int) -> Int:
    """Float64 workspace words of one series: S1 and S2 ((n + 1) d each), the totals (n + 1), the values (n + 2)."""
    return 2 * (n + 1) * d + (n + 1) + (n + 2)


@always_inline
def _l2_cost(s1: DP, s2: DP, d: Int, t: Int, e: Int) -> D64:
    var c = D64_ZERO
    var len_f = dfrom_int(e - t)
    for j in range(d):  # small-loop(the dimensions, ascending)
        var a = dsub(s1[unsafe_offset=e * d + j], s1[unsafe_offset=t * d + j])
        c = dadd(c, dsub(dsub(s2[unsafe_offset=e * d + j], s2[unsafe_offset=t * d + j]), ddiv(dmul(a, a), len_f)))
    return c


@always_inline
def pelt_body(x: DP, n: Int, d: Int, min_size: Int, jump: Int, pen: D64, dst: IP, iw: IP, fw: DP):
    """ruptures' Pelt(model="l2", min_size, jump).fit(x).predict(pen) over one (n, d) float64 series: writes
    [count, breakpoints (ascending, the last n)] as Int64 words at `dst` (n + 1 words), or count
    PELT_NO_SEGMENTATION. `iw` (pelt_int_words) and `fw` (pelt_d64_words) are this series' workspace."""
    var known = iw
    var back = iw.unsafe_offset(n + 2)
    var adm = iw.unsafe_offset(2 * (n + 2))
    var cand = iw.unsafe_offset(3 * (n + 2))
    var s1 = fw
    var s2 = fw.unsafe_offset((n + 1) * d)
    var total = fw.unsafe_offset(2 * (n + 1) * d)
    var vals = fw.unsafe_offset(2 * (n + 1) * d).unsafe_offset(n + 1)
    for j in range(d):  # small-loop(the dimensions)
        s1[unsafe_offset=j] = D64_ZERO
        s2[unsafe_offset=j] = D64_ZERO
    for i in range(n):  # the prefix sums, ascending (sequential by nature)
        for j in range(d):  # small-loop(the dimensions)
            var v = x[unsafe_offset=i * d + j]
            s1[unsafe_offset=(i + 1) * d + j] = dadd(s1[unsafe_offset=i * d + j], v)
            s2[unsafe_offset=(i + 1) * d + j] = dadd(s2[unsafe_offset=i * d + j], dmul(v, v))
    for i in range(n + 1):  # the per-end words start empty
        total[unsafe_offset=i] = D64_ZERO
        known[unsafe_offset=i] = Int64(0)
        back[unsafe_offset=i] = Int64(0)
    known[unsafe_offset=0] = Int64(1)
    var na = 0
    # the candidate ends: multiples of jump that are >= min_size, then n (ruptures' `ind`)
    var k = 0
    var last = False
    while not last:  # the recursion over the ends (sequential by nature)
        var bkp: Int
        if k < n:
            if k < min_size:
                k += jump
                continue
            bkp = k
            k += jump
        else:
            bkp = n
            last = True
        adm[unsafe_offset=na] = Int64(((bkp - min_size) // jump) * jump)
        na += 1
        var best = -1
        var best_v = D64_ZERO
        var nc = 0
        for ai in range(na):  # the admissible starts, in order
            var t = Int(adm[unsafe_offset=ai])
            if t < 0 or t > bkp - min_size or known[unsafe_offset=t] == Int64(0):
                continue
            var v = dadd(total[unsafe_offset=t], dadd(_l2_cost(s1, s2, d, t, bkp), pen))
            cand[unsafe_offset=nc] = Int64(t)
            vals[unsafe_offset=nc] = v
            nc += 1
            if best < 0 or dlt(v, best_v):  # STRICTLY smaller: a tie keeps the earliest candidate
                best = t
                best_v = v
        if best < 0:
            continue
        total[unsafe_offset=bkp] = best_v
        known[unsafe_offset=bkp] = Int64(1)
        back[unsafe_offset=bkp] = Int64(best)
        na = 0
        var limit = dadd(best_v, pen)
        for ci in range(nc):  # the pruning, in order
            if dle(vals[unsafe_offset=ci], limit):
                adm[unsafe_offset=na] = cand[unsafe_offset=ci]
                na += 1
    if known[unsafe_offset=n] == Int64(0):
        dst[unsafe_offset=0] = Int64(PELT_NO_SEGMENTATION)
        return
    var count = 0
    var at = n
    while at > 0:  # back along the optimal partition: its length
        count += 1
        at = Int(back[unsafe_offset=at])
    dst[unsafe_offset=0] = Int64(count)
    at = n
    var i = count
    while i > 0:  # the breakpoints, written ascending
        dst[unsafe_offset=i] = Int64(at)
        at = Int(back[unsafe_offset=at])
        i -= 1


def pelt_run(x_addr: Int, n: Int, d: Int, min_size: Int, jump: Int, pen: Float64, out_addr: Int) raises:
    """PELT on the host column: `pelt_body` over host workspaces (the device runs the same body per thread)."""
    var iw = List[Int64](length=pelt_int_words(n), fill=Int64(0))
    var fw = List[UInt64](length=pelt_d64_words(n, d), fill=UInt64(0))
    var x = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=x_addr).unsafe_origin_cast[MutAnyOrigin]()
    var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=out_addr).unsafe_origin_cast[MutAnyOrigin]()
    var ip = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(iw.unsafe_ptr()))
    var fp = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(fw.unsafe_ptr()))
    pelt_body(x, n, d, min_size, jump, dw(pen), dst, ip.unsafe_origin_cast[MutAnyOrigin](),
              fp.unsafe_origin_cast[MutAnyOrigin]())
    _ = len(iw)
    _ = len(fw)
    pelt_check(out_addr)


def pelt_check(out_addr: Int) raises:
    """The refusal of a series with no segmentation (the count word), for either column."""
    var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=out_addr)
    if dst[unsafe_offset=0] == Int64(PELT_NO_SEGMENTATION):
        raise Error("ValueError: mojolearn.signal.Pelt: no segmentation satisfies min_size and jump")


# ================================================================ BOCPD


@always_inline
def bocpd_d64_words(n: Int) -> Int:
    """Float64 workspace words of one series: D (n + 1), the predictive (n + 1), two sets of the four Normal-Gamma
    parameter rows (8 (n + 1))."""
    return 10 * (n + 1)


@always_inline
def bocpd_body(x: DP, n: Int, lam: D64, alpha: D64, beta: D64, kappa: D64, mu: D64, rr: DP, maxes: IP, fw: DP):
    """online_changepoint_detection(data, constant_hazard(lam), StudentT(alpha, beta, kappa, mu)) for one series:
    the run-length posterior R ((n + 1) x (n + 1), R[r, t] at r (n + 1) + t) and maxes[t] = argmax_r R[r, t] for
    t < n (maxes[n] is 0, as the reference leaves it). Every sum over run lengths ascending; each column normalized
    by its sum. `fw` (bocpd_d64_words) is this series' workspace."""
    var big = n + 1
    var dd = fw
    var pred = fw.unsafe_offset(big)
    var mus = fw.unsafe_offset(2 * big)
    var kappas = fw.unsafe_offset(3 * big)
    var alphas = fw.unsafe_offset(4 * big)
    var betas = fw.unsafe_offset(5 * big)
    var nm = fw.unsafe_offset(6 * big)
    var nk = fw.unsafe_offset(7 * big)
    var na = fw.unsafe_offset(8 * big)
    var nb = fw.unsafe_offset(9 * big)
    for i in range(big * big):  # the matrix starts at zero (R[0, 0] = 1 below)
        rr[unsafe_offset=i] = D64_ZERO
    rr[unsafe_offset=0] = D64_ONE
    var h = ddiv(D64_ONE, lam)
    var one_h = dsub(D64_ONE, h)
    # D_r = lgamma(alpha_r + 1/2) - lgamma(alpha_r), alpha_r = alpha + r / 2
    for r in range(big):  # the run lengths
        var ar = dadd(alpha, dmul(D64_HALF, dfrom_int(r)))
        dd[unsafe_offset=r] = dsub(dlgamma(dadd(ar, D64_HALF)), dlgamma(ar))
    mus[unsafe_offset=0] = mu
    kappas[unsafe_offset=0] = kappa
    alphas[unsafe_offset=0] = alpha
    betas[unsafe_offset=0] = beta
    for t in range(n):  # the recursion over the samples (sequential by nature)
        var xv = x[unsafe_offset=t]
        for r in range(t + 1):  # the predictive of every run length
            var nu = dmul(D64_TWO, alphas[unsafe_offset=r])
            var s2 = ddiv(dmul(betas[unsafe_offset=r], dadd(kappas[unsafe_offset=r], D64_ONE)), dmul(alphas[unsafe_offset=r], kappas[unsafe_offset=r]))
            var z = dsub(xv, mus[unsafe_offset=r])
            var q = ddiv(dmul(z, z), dmul(nu, s2))
            var lp = dsub(dsub(dd[unsafe_offset=r], dmul(D64_HALF, dlog(dmul(dmul(nu, D64_PI), s2)))),
                          dmul(dadd(alphas[unsafe_offset=r], D64_HALF), dlog(dadd(D64_ONE, q))))
            pred[unsafe_offset=r] = dexp(lp)
        var cp = D64_ZERO
        for r in range(t + 1):  # growth and change point, run lengths ascending
            var w = dmul(rr[unsafe_offset=r * big + t], pred[unsafe_offset=r])
            rr[unsafe_offset=(r + 1) * big + t + 1] = dmul(w, one_h)
            cp = dadd(cp, dmul(w, h))
        rr[unsafe_offset=t + 1] = cp
        var s = D64_ZERO
        for r in range(t + 2):  # the column's sum, ascending
            s = dadd(s, rr[unsafe_offset=r * big + t + 1])
        for r in range(t + 2):  # normalized
            rr[unsafe_offset=r * big + t + 1] = ddiv(rr[unsafe_offset=r * big + t + 1], s)
        var best = 0
        var bv = rr[unsafe_offset=t]
        for r in range(1, big):  # argmax of column t, TIE -> the shortest run length
            var v = rr[unsafe_offset=r * big + t]
            if dgt(v, bv):
                bv = v
                best = r
        maxes[unsafe_offset=t] = Int64(best)
        # the Normal-Gamma update: index 0 the prior, index r + 1 from run length r
        nm[unsafe_offset=0] = mu
        nk[unsafe_offset=0] = kappa
        na[unsafe_offset=0] = alpha
        nb[unsafe_offset=0] = beta
        for r in range(t + 1):  # the run lengths
            var k1 = dadd(kappas[unsafe_offset=r], D64_ONE)
            nm[unsafe_offset=r + 1] = ddiv(dadd(dmul(kappas[unsafe_offset=r], mus[unsafe_offset=r]), xv), k1)
            nk[unsafe_offset=r + 1] = k1
            na[unsafe_offset=r + 1] = dadd(alphas[unsafe_offset=r], D64_HALF)
            var dz = dsub(xv, mus[unsafe_offset=r])
            nb[unsafe_offset=r + 1] = dadd(betas[unsafe_offset=r], ddiv(dmul(kappas[unsafe_offset=r], dmul(dz, dz)), dmul(D64_TWO, k1)))
        for r in range(t + 2):  # the new rows become the current ones
            mus[unsafe_offset=r] = nm[unsafe_offset=r]
            kappas[unsafe_offset=r] = nk[unsafe_offset=r]
            alphas[unsafe_offset=r] = na[unsafe_offset=r]
            betas[unsafe_offset=r] = nb[unsafe_offset=r]
    maxes[unsafe_offset=n] = Int64(0)


def bocpd_run(x_addr: Int, n: Int, lam: Float64, alpha: Float64, beta: Float64, kappa: Float64, mu: Float64,
              r_addr: Int, maxes_addr: Int) raises:
    """BOCPD on the host column: `bocpd_body` over a host workspace (the device runs the same body per thread)."""
    var fw = List[UInt64](length=bocpd_d64_words(n), fill=UInt64(0))
    var x = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=x_addr).unsafe_origin_cast[MutAnyOrigin]()
    var rr = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=r_addr).unsafe_origin_cast[MutAnyOrigin]()
    var mx = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=maxes_addr).unsafe_origin_cast[MutAnyOrigin]()
    var fp = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(fw.unsafe_ptr()))
    bocpd_body(x, n, dw(lam), dw(alpha), dw(beta), dw(kappa), dw(mu), rr, mx, fp.unsafe_origin_cast[MutAnyOrigin]())
    _ = len(fw)
