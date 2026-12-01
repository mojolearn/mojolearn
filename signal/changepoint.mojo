# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The change-point methods that are sequential by nature (lane nf-signal, 2026-12-01): PELT (ruptures' `Pelt`, cost
"l2") and Bayesian online change-point detection (Adams and MacKay 2007; the `bayesian_changepoint_detection`
package's `online_changepoint_detection` with a constant hazard and the Student-t observation model). Host code,
float64 (signal/sig_math.mojo pinned arithmetic), CPU only by design: each step needs the previous one's decision
(PELT's admissible set, the run-length posterior), so there is no batched form to put on a GPU; both bindings run
this on the host column (the plan's "Where it runs today: CPU").

PINNED DECISIONS (hazard rows):
  * PELT argmin: candidates are scanned in admissible order (the order ruptures appends them); the best is replaced
    only by a STRICTLY smaller total, so a tie keeps the EARLIEST candidate (Python's min over the list does the
    same). Pruning keeps t when its total <= best + pen (ruptures' test).
  * PELT segment cost: sum over the dimensions of (S2_e - S2_t) - (S1_e - S1_t)^2 / (e - t) with prefix sums S1, S2
    accumulated in ascending order.
  * BOCPD MAP run length: argmax of a posterior column, TIE -> the shortest run length.
  * lgamma: Stirling's series (Bernoulli coefficients, exact rationals) at x >= 15 after the upward shift.
"""
from core.hostptr import f64_ptr
from signal.sig_math import m64, exp64, log64, sqrt64, PI64


def lgamma64(x_in: Float64) -> Float64:
    """log Gamma(x) for x > 0: shifted up to x >= 15 (the product of the shifts, pinned, divided out in log space),
    then Stirling's series through 1 / (156 x^13)."""
    var x = x_in
    var prod = Float64(1)
    while x < Float64(15):  # driver-loop: at most 15 shifts
        prod = m64(prod, x)
        x = x + Float64(1)
    var r = Float64(1) / x
    var r2 = m64(r, r)
    var series = Float64(1) / 156.0
    series = m64(series, r2) + (-691.0 / 360360.0)
    series = m64(series, r2) + (1.0 / 1188.0)
    series = m64(series, r2) + (-1.0 / 1680.0)
    series = m64(series, r2) + (1.0 / 1260.0)
    series = m64(series, r2) + (-1.0 / 360.0)
    series = m64(series, r2) + (1.0 / 12.0)
    series = m64(series, r)
    var half_log_2pi = m64(Float64(0.5), log64(m64(Float64(2), PI64)))
    return ((m64(x - Float64(0.5), log64(x)) - x) + half_log_2pi + series) - log64(prod)


def _l2_cost(s1: List[Float64], s2: List[Float64], d: Int, t: Int, e: Int) -> Float64:
    var c = Float64(0)
    var len_f = Float64(e - t)
    for j in range(d):  # driver-loop: over the dimensions, ascending
        var a = s1[e * d + j] - s1[t * d + j]
        c = c + ((s2[e * d + j] - s2[t * d + j]) - m64(a, a) / len_f)
    return c


def pelt_run(x_addr: Int, n: Int, d: Int, min_size: Int, jump: Int, pen: Float64, out_addr: Int) raises:
    """ruptures' Pelt(model="l2", min_size, jump).fit(x).predict(pen) over an (n, d) float64 signal: writes
    [count, breakpoints (ascending, the last n)] as Int64 words at `out_addr` (n + 1 words)."""
    var x = f64_ptr(x_addr)
    var s1 = List[Float64](length=(n + 1) * d, fill=Float64(0))
    var s2 = List[Float64](length=(n + 1) * d, fill=Float64(0))
    for i in range(n):  # the prefix sums, ascending (sequential by nature)
        for j in range(d):
            var v = x.unsafe_load(i * d + j)
            s1[(i + 1) * d + j] = s1[i * d + j] + v
            s2[(i + 1) * d + j] = s2[i * d + j] + m64(v, v)
    # the candidate ends: multiples of jump that are >= min_size, then n (ruptures' `ind`)
    var ends = List[Int]()
    var k = 0
    while k < n:  # driver-loop: over the multiples of jump
        if k >= min_size:
            ends.append(k)
        k += jump
    ends.append(n)
    var total = List[Float64](length=n + 1, fill=Float64(0))
    var known = List[Bool](length=n + 1, fill=False)
    var back = List[Int](length=n + 1, fill=0)
    known[0] = True
    var admissible = List[Int]()
    for bi in range(len(ends)):  # the recursion over the ends (sequential by nature)
        var bkp = ends[bi]
        admissible.append(((bkp - min_size) // jump) * jump)
        var best = -1
        var best_v = Float64(0)
        var vals = List[Float64]()
        var cands = List[Int]()
        for ai in range(len(admissible)):  # driver-loop: over the admissible starts, in order
            var t = admissible[ai]
            if t < 0 or t > bkp - min_size or not known[t]:
                continue
            var v = total[t] + (_l2_cost(s1, s2, d, t, bkp) + pen)
            cands.append(t)
            vals.append(v)
            if best < 0 or v < best_v:  # STRICTLY smaller: a tie keeps the earliest candidate
                best = t
                best_v = v
        if best < 0:
            continue
        total[bkp] = best_v
        known[bkp] = True
        back[bkp] = best
        var kept = List[Int]()
        for ci in range(len(cands)):  # driver-loop: the pruning, in order
            if vals[ci] <= best_v + pen:
                kept.append(cands[ci])
        admissible = kept^
    if not known[n]:
        raise Error("ValueError: mojolearn.signal.Pelt: no segmentation satisfies min_size and jump")
    var rev = List[Int]()
    var at = n
    while at > 0:  # driver-loop: back along the optimal partition
        rev.append(at)
        at = back[at]
    var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=out_addr)
    out.unsafe_store(0, Int64(len(rev)))
    for i in range(len(rev)):  # driver-loop: over the breakpoints, ascending
        out.unsafe_store(i + 1, Int64(rev[len(rev) - 1 - i]))


def bocpd_run(x_addr: Int, n: Int, lam: Float64, alpha: Float64, beta: Float64, kappa: Float64, mu: Float64,
              r_addr: Int, maxes_addr: Int) raises:
    """online_changepoint_detection(data, constant_hazard(lam), StudentT(alpha, beta, kappa, mu)): the run-length
    posterior R ((n + 1) x (n + 1), R[r, t] at r (n + 1) + t) and maxes[t] = argmax_r R[r, t] for t < n (maxes[n] is
    0, as the reference leaves it). Every sum over run lengths ascending; each column normalized by its sum."""
    var x = f64_ptr(x_addr)
    var big = n + 1
    var rr = f64_ptr(r_addr)
    for i in range(big * big):  # the matrix starts at zero (R[0, 0] = 1 below)
        rr.unsafe_store(i, Float64(0))
    rr.unsafe_store(0, Float64(1))
    var maxes = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=maxes_addr)
    var h = Float64(1) / lam
    var one_h = Float64(1) - h
    # D_r = lgamma(alpha_r + 1/2) - lgamma(alpha_r), alpha_r = alpha + r / 2
    var dd = List[Float64]()
    for r in range(big):  # driver-loop: over the run lengths
        var ar = alpha + m64(Float64(0.5), Float64(r))
        dd.append(lgamma64(ar + Float64(0.5)) - lgamma64(ar))
    var mus = List[Float64]()
    var kappas = List[Float64]()
    var alphas = List[Float64]()
    var betas = List[Float64]()
    mus.append(mu)
    kappas.append(kappa)
    alphas.append(alpha)
    betas.append(beta)
    var pred = List[Float64](length=big, fill=Float64(0))
    for t in range(n):  # the recursion over the samples (sequential by nature)
        var xv = x.unsafe_load(t)
        for r in range(t + 1):  # the predictive of every run length
            var nu = m64(Float64(2), alphas[r])
            var s2 = m64(betas[r], kappas[r] + Float64(1)) / m64(alphas[r], kappas[r])
            var z = xv - mus[r]
            var q = m64(z, z) / m64(nu, s2)
            var lp = (dd[r] - m64(Float64(0.5), log64(m64(m64(nu, PI64), s2)))) - m64(alphas[r] + Float64(0.5),
                                                                                       log64(Float64(1) + q))
            pred[r] = exp64(lp)
        var cp = Float64(0)
        for r in range(t + 1):  # growth and change point, run lengths ascending
            var w = m64(rr.unsafe_load(r * big + t), pred[r])
            rr.unsafe_store((r + 1) * big + t + 1, m64(w, one_h))
            cp = cp + m64(w, h)
        rr.unsafe_store(t + 1, cp)
        var s = Float64(0)
        for r in range(t + 2):  # the column's sum, ascending
            s = s + rr.unsafe_load(r * big + t + 1)
        for r in range(t + 2):  # normalized
            rr.unsafe_store(r * big + t + 1, rr.unsafe_load(r * big + t + 1) / s)
        var best = 0
        var bv = rr.unsafe_load(t)
        for r in range(1, big):  # argmax of column t, TIE -> the shortest run length
            var v = rr.unsafe_load(r * big + t)
            if v > bv:
                bv = v
                best = r
        maxes.unsafe_store(t, Int64(best))
        # the Normal-Gamma update: index 0 the prior, index r + 1 from run length r
        var nm = List[Float64]()
        var nk = List[Float64]()
        var na = List[Float64]()
        var nb = List[Float64]()
        nm.append(mu)
        nk.append(kappa)
        na.append(alpha)
        nb.append(beta)
        for r in range(t + 1):  # driver-loop: over the run lengths
            var k1 = kappas[r] + Float64(1)
            nm.append((m64(kappas[r], mus[r]) + xv) / k1)
            nk.append(k1)
            na.append(alphas[r] + Float64(0.5))
            var dz = xv - mus[r]
            nb.append(betas[r] + m64(kappas[r], m64(dz, dz)) / m64(Float64(2), k1))
        mus = nm^
        kappas = nk^
        alphas = na^
        betas = nb^
    maxes.unsafe_store(n, Int64(0))
