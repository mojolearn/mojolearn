# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`multipletests` on one set of m sorted float64 p-values (lane api-gaps-tab, 2026-11-29): the corrected values
AND the reject decisions exactly as statsmodels 0.15.0 `stats/multitest.py` computes them (read from the source;
line numbers below). Only `multipletests` calls it (bindings/stats_tests_native_door.mojo); rank_genes_groups and
`false_discovery_control` keep core/padjust64.mojo `padjust_set` (whose corrected values this file reuses through
`padjust_sorted_step`, so the shared methods give the same words in every caller).

Sorted positions l = 0 .. m - 1, k = m - l, p = p_(l):
  bonferroni   reject p <= alpha / m                                        (:203-205)
  sidak        reject p <= 1 - (1 - alpha)^(1 / m)                          (:207-209)
  holm-sidak   step-down: first p > 1 - (1 - alpha)^(1 / k) stops; the ones before are rejected (:211-230)
  holm         step-down on p > alpha / k                                   (:233-244)
  simes-hochberg  step-up: the last p <= alpha / k and every one before it rejected; corrected = running minimum
               from the top of k p, clipped to 1                            (:248-256)
  hommel       a = p; for mm = m .. 2: c = min_{j=1..mm} mm p_(m-mm+j-1) / j; a_l = max(a_l, c) on the last mm
               positions, max(a_l, min(mm p_l, c)) on the others; reject a <= alpha (:259-267). Computed as all c in
               one parallel pass over mm, then every position's max in one parallel pass over l (max and min are exact,
               so the words are the loop's).
  fdr_bh, fdr_by  step-up on p <= ((l + 1) / m [/ cm]) alpha (fdrcorrection :416-426)
  fdr_tsbh, fdr_tsbky  the two-stage procedure of fdrcorrection_twostage (:682-751): BH at alpha' (alpha / (1 + alpha)
               for bky), then up to `maxiter` stages at alpha' m / (m - r) while the rejection count r grows; the
               corrected values are BH's times (m - r) / m (times 1 + alpha for bky; times 1 + alpha alone when the first
               stage rejects none or all), clipped to 1; the rejections are the last stage's.
  fdr_gbs      q_l = (m + 1 - i) / i p / (1 - p), i = l + 1: running maximum from the bottom, then running minimum from
               the top; reject corrected <= alpha (:290-303)
Every corrected value above 1 is 1 (:312-313). A tied run of p-values gets one decision and one value under every
method (each rule is monotone in p along a run), so the caller maps an input to its run's last sorted position.
The step passes are prefix decisions over one set (serial by nature, O(m)); hommel is O(m^2) work split across the
host cores. No module state.
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from checks.numerics import identical_pow64
from core.padjust64 import ADJ_BONFERRONI, ADJ_SIDAK, ADJ_HOLM, ADJ_HOLM_SIDAK, ADJ_BH, ADJ_BY, padjust_sorted_step

comptime MT_SIMES_HOCHBERG = 6
comptime MT_HOMMEL = 7
comptime MT_FDR_TSBH = 8
comptime MT_FDR_TSBKY = 9
comptime MT_FDR_GBS = 10

comptime F64P = MutPointer[Float64, MutUntrackedOrigin]


struct MultitestSorted(Movable):
    """The corrected values and the reject flags (0 / 1) at each sorted position."""
    var corrected: List[Float64]
    var reject: List[UInt8]

    def __init__(out self, m: Int):
        self.corrected = List[Float64](length=m, fill=0.0)
        self.reject = List[UInt8](length=m, fill=UInt8(0))


def _step_up(srt: List[Float64], alpha: Float64, cm: Float64, mut reject: List[UInt8]) -> Int:
    """fdrcorrection's rule (:423-426): the last p_(l) <= ecdffactor_l alpha, ecdffactor = (l + 1) / m [/ cm], and
    every position before it rejected. Returns the rejection count."""
    var m = len(srt)
    var fm = Float64(m)
    var last = -1
    for l in range(m):  # serial by nature: the step-up's last passing position (one set)
        var e = Float64(l + 1) / fm
        if cm != 1.0:
            e = e / cm
        if srt[l] <= e * alpha:
            last = l
    for l in range(m):  # small-loop(the set's positions: the decisions)
        reject[l] = UInt8(1) if l <= last else UInt8(0)
    return last + 1


def _clip(mut q: List[Float64]):
    for l in range(len(q)):  # small-loop(the set's positions: statsmodels :312-313)
        if q[l] > 1.0:
            q[l] = 1.0


def multitest_sorted(srt: List[Float64], method: Int, alpha: Float64, maxiter: Int, cm: Float64,
                     sidak_level: Float64, bonf_level: Float64) raises -> MultitestSorted:
    """statsmodels' `multipletests` on the ascending p-values `srt` (module docstring). `cm`: BY's sum of 1 / i;
    `sidak_level`, `bonf_level`: the corrected alphas the caller returns; `maxiter`: the two-stage methods' limit
    (statsmodels' -1 already resolved to m by the caller)."""
    var m = len(srt)
    var out = MultitestSorted(m)
    if m == 0:
        return out^
    var fm = Float64(m)
    if method <= ADJ_BY:
        out.corrected = padjust_sorted_step(srt, method, cm)
        if method == ADJ_BONFERRONI or method == ADJ_SIDAK:
            var level = bonf_level if method == ADJ_BONFERRONI else sidak_level
            for l in range(m):  # small-loop(the set's positions)
                out.reject[l] = UInt8(1) if srt[l] <= level else UInt8(0)
        elif method == ADJ_HOLM or method == ADJ_HOLM_SIDAK:
            var stop = m
            for l in range(m):  # serial by nature: the step-down's first non-rejection (one set)
                var k = Float64(m - l)
                # final-tab: the portable pow (one word on every host), not the platform libm's `**`
                var level = alpha / k if method == ADJ_HOLM else 1.0 - identical_pow64(1.0 - alpha, 1.0 / k)
                if srt[l] > level:
                    stop = l
                    break
            for l in range(m):  # small-loop(the set's positions: the decisions)
                out.reject[l] = UInt8(1) if l < stop else UInt8(0)
        else:
            _ = _step_up(srt, alpha, cm, out.reject)
        return out^
    if method == MT_SIMES_HOCHBERG:
        var last = -1
        for l in range(m):  # serial by nature: the step-up's last passing position (one set)
            if srt[l] <= alpha / Float64(m - l):
                last = l
        var running = 0.0
        var l = m - 1
        while l >= 0:  # serial by nature: the running minimum from the top (one set)
            var v = Float64(m - l) * srt[l]
            running = v if (l == m - 1 or v < running) else running
            out.corrected[l] = running
            out.reject[l] = UInt8(1) if l <= last else UInt8(0)
            l -= 1
        _clip(out.corrected)
        return out^
    if method == MT_HOMMEL:
        # c[mm] for mm = 2 .. m (index mm), each a minimum over its mm terms: one task unit per mm
        var cim = List[Float64](length=m + 1, fill=0.0)
        var cp = F64P(unsafe_from_address=Int(cim.unsafe_ptr()))
        var sp = F64P(unsafe_from_address=Int(srt.unsafe_ptr()))
        var units = max(1, host_predict_task_count_work(m - 1, m * m))
        var chunk = host_predict_chunk(m - 1, units) if m > 1 else 1

        def mins(unit: Int) {imm cp, imm sp, imm m, imm chunk}:
            for u in range(unit * chunk, min((unit + 1) * chunk, m - 1)):  # this task's mm = u + 2
                var mm = u + 2
                var fmm = Float64(mm)
                var best = (fmm * sp[m - mm]) / 1.0
                for j in range(2, mm + 1):  # the mm terms, j = 1 .. mm
                    var v = (fmm * sp[m - mm + j - 1]) / Float64(j)
                    if v < best:
                        best = v
                cp[mm] = best

        if m > 1:
            host_parallelize(mins, units)
        var ap = F64P(unsafe_from_address=Int(out.corrected.unsafe_ptr()))
        var p_units = max(1, host_predict_task_count_work(m, m * m))
        var p_chunk = host_predict_chunk(m, p_units)

        def fold(unit: Int) {imm cp, imm sp, imm ap, imm m, imm p_chunk}:
            for l in range(unit * p_chunk, min((unit + 1) * p_chunk, m)):  # this task's positions
                var a = sp[l]
                for mm in range(2, m + 1):  # the stages mm = m .. 2 (max is exact: any order gives the same word)
                    var c = cp[mm]
                    if l >= m - mm:
                        if c > a:
                            a = c
                    else:
                        var v = Float64(mm) * sp[l]
                        var t = v if v < c else c
                        if t > a:
                            a = t
                ap[l] = a

        host_parallelize(fold, p_units)
        for l in range(m):  # small-loop(the set's positions: the decisions, before the clip as :267)
            out.reject[l] = UInt8(1) if out.corrected[l] <= alpha else UInt8(0)
        _clip(out.corrected)
        _ = len(cim)
        return out^
    if method == MT_FDR_GBS:
        var raw = List[Float64](length=m, fill=0.0)
        var running = 0.0
        for l in range(m):  # serial by nature: the running maximum from the bottom (one set)
            var i = Float64(l + 1)
            var q = (fm + 1.0 - i) / i * srt[l] / (1.0 - srt[l])
            running = q if (l == 0 or q > running) else running
            raw[l] = running
        var low = 0.0
        var l = m - 1
        while l >= 0:  # serial by nature: the running minimum from the top (one set)
            low = raw[l] if (l == m - 1 or raw[l] < low) else low
            out.corrected[l] = low
            out.reject[l] = UInt8(1) if low <= alpha else UInt8(0)
            l -= 1
        _clip(out.corrected)
        return out^
    # the two-stage FDR methods (fdrcorrection_twostage :682-751): BH's corrected values do not depend on alpha
    var bky = method == MT_FDR_TSBKY
    var fact = 1.0 + alpha if bky else 1.0
    var alpha_prime = alpha / fact if bky else alpha
    var q = padjust_sorted_step(srt, ADJ_BH, 1.0)
    var r1 = _step_up(srt, alpha_prime, 1.0, out.reject)
    if r1 == 0 or r1 == m:
        for l in range(m):  # small-loop(the set's positions)
            q[l] = q[l] * fact
    else:
        var ri_old = r1
        var ri = r1
        var ntests0 = fm
        var it = 0
        while it < maxiter:  # driver-loop: over the procedure's stages (at most maxiter)
            ntests0 = fm - Float64(ri_old)
            var alpha_star = alpha_prime * fm / ntests0
            ri = _step_up(srt, alpha_star, 1.0, out.reject)
            if it >= maxiter - 1 or ri == ri_old:
                break
            if ri < ri_old:
                raise Error("RuntimeError:  oops - should not be here")
            ri_old = ri
            it += 1
        var shrink = ntests0 * 1.0 / fm
        for l in range(m):  # small-loop(the set's positions)
            q[l] = q[l] * shrink
            if bky:
                q[l] = q[l] * (1.0 + alpha)
    _clip(q)
    out.corrected = q^
    return out^
