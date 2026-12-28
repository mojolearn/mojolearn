# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ComBat's arithmetic (lane NEW-BIOMED, 2026-12-06), written ONCE over binary64 words (core/d64_words.mojo: the
double unit on the host, NVIDIA and AMD, the software double on Apple) and called by the host column
(combat/combat.mojo, one cell per task item) and the device column (combat/combat_device.mojo, one cell per thread):
AGENTS.md "One body per operation". Every fold has one fixed order (ascending row, column or feature), every product
is `dmul` (never fused) but the small solves' (`solve_body`: always fused), so both columns write the same words.

THE MODEL (neuroCombat, Fortin et al. 2017/2018; Johnson, Li and Rabinovic 2007), samples as rows here (neuroCombat
keeps features as rows): Y (n x d features), the design D (n x q: the b batch indicators, then the categorical
covariates' indicators with each first level dropped, then the continuous covariates; with a reference batch the
reference batch's column is all ones), the batch code of each row and the rows grouped by batch (`order`, `bounds`).

  B = (D'D)^-1 D'Y                                            (`gram_body`, `cross_body`, `solve_body`)
  grand_f = B[ref, f], else sum_j (n_j / n) B[j, f]           (`grand_body`)
  var_f = sum_{rows i} (Y_if - (D B)_if)^2 (1 / n_rows)         (`varpool_body`; the reference batch's rows only
                                                                 with a reference batch)
  mod_if = sum_{k >= b} D_ik B_kf                             (`modmean_body`)
  S_if = ((Y_if - grand_f) - mod_if) / sqrt(var_f)            (`standardize_body`)
  gamma_hat = (Db'Db)^-1 Db'S  (Db the batch columns)         (gram / cross / solve over the first b columns)
  delta_hat_jf = the variance (ddof 1) of S_if over batch j   (`delta_body`; 1 with mean_only; an exact 0 becomes 1,
                                                                 neuroCombat's `convert_zeroes`)
  gamma_bar_j, t2_j = the mean and variance (ddof 1) of gamma_hat_j over the features; a_j, b_j the inverse-gamma
  prior of delta_hat_j: m, s2 its mean and variance, a = (2 s2 + m^2) / s2, b = (m s2 + m^3) / s2   (`prior_body`)
  PARAMETRIC (`eb_step_body`, `eb_change_body`): from g = gamma_hat, d = delta_hat, until the batch's change
      max(|g' - g| / g, |d' - d| / d) over the features is at most 1e-4 (neuroCombat's `it_sol`, its signed
      denominator and NaN rule kept):
      g' = (t2 n_j gamma_hat + d g_bar) / (t2 n_j + d),   d' = (sum_i (S_i - g')^2 / 2 + b) / (n_j / 2 + a - 1)
      mean_only: g = (t2 gamma_hat + g_bar) / (t2 + 1), d = 1 (`eb_mean_only_body`)
  NON-PARAMETRIC (`nonparam_body`, neuroCombat's `int_eprior`): for feature f of batch j, over every other feature
      k: L_k = (2 pi d_k)^(-n_j / 2) exp(-sum_i (S_if - g_k)^2 / (2 d_k)); gamma* = sum g_k L_k / sum L_k, delta* the
      same with d_k. Here in logarithms with the largest term factored out (the ratio is unchanged by a common factor):
      neuroCombat's direct form underflows to 0 / 0 for many samples (n_j / 2 powers), which gives NaN there.
  ADJUST (`adjust_body`): out_if = (((S_if - sum_{c < b} D_ic gamma*_cf) / sqrt(delta*_{j(i) f})) sqrt(var_f)
      + grand_f) + mod_if; a reference-batch row keeps its own Y. Written as float32.

No launch, allocation or Python here: every body inlines into its host task and its kernel.
"""
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog, dlt, dle, dgt,
    deq, dneg, dabs, disnan, dfrom_int, dfrom_f32, dcanon,
)
from core.soft_f64 import sf64_to_f32
from cholesky.chol_cell import chol_backward_d64, chol_forward_d64

comptime DP = MutPointer[UInt64, MutAnyOrigin]
comptime IP = MutPointer[Int32, MutAnyOrigin]
comptime FP = MutPointer[Float32, MutAnyOrigin]
#: neuroCombat's `it_sol` convergence threshold
comptime COMBAT_CONV_WORD = UInt64(0x3F1A36E2EB1C432D)   # 1e-4


@always_inline
def f32_word_body(i: Int, src: FP, dst: DP):
    """Element i of a float32 table as its exact binary64 word."""
    dst[i] = dfrom_f32(src[i])


@always_inline
def gram_body(cell: Int, design: DP, n: Int, q: Int, cols: Int, gram: DP):
    """gram[k, l] = sum_i D[i, k] D[i, l], rows ascending, over the first `cols` of the q design columns."""
    var k = cell // cols
    var l = cell - k * cols
    var s = D64_ZERO
    for i in range(n):  # rows, ascending
        s = dadd(s, dmul(design[unsafe_offset=i * q + k], design[unsafe_offset=i * q + l]))
    gram[unsafe_offset=k * cols + l] = s


@always_inline
def cross_body(cell: Int, design: DP, y: DP, n: Int, q: Int, cols: Int, d: Int, dst: DP):
    """dst[k, f] = sum_i D[i, k] Y[i, f], rows ascending (k < cols of the q design columns)."""
    var k = cell // d
    var f = cell - k * d
    var s = D64_ZERO
    for i in range(n):  # rows, ascending
        s = dadd(s, dmul(design[unsafe_offset=i * q + k], y[unsafe_offset=i * d + f]))
    dst[unsafe_offset=k * d + f] = s


@always_inline
def solve_body(f: Int, lower: DP, rhs: DP, m: Int, d: Int, dst: DP):
    """Column f of (L L^T)^-1 rhs (rhs m x d, L the m x m lower Cholesky factor): forward, then back substitution,
    each sum ascending, every step in one rounding (cholesky/chol_cell.mojo, whose factor `lower` is); written into
    dst[:, f]."""
    chol_forward_d64(lower, 0, m, rhs, f, d, dst, f, d)
    chol_backward_d64(lower, 0, m, dst, f, d, f, d)


@always_inline
def grand_body(f: Int, b_hat: DP, d: Int, b: Int, counts: DP, n: Int, has_ref: Bool, ref_i: Int, grand: DP):
    """The grand mean of feature f: the reference batch's coefficient, else sum_j (n_j / n) B[j, f]."""
    if has_ref:
        grand[unsafe_offset=f] = b_hat[unsafe_offset=ref_i * d + f]
        return
    var s = D64_ZERO
    var nn = dfrom_int(n)
    for j in range(b):  # batches, ascending
        s = dadd(s, dmul(ddiv(counts[unsafe_offset=j], nn), b_hat[unsafe_offset=j * d + f]))
    grand[unsafe_offset=f] = s


@always_inline
def varpool_body(f: Int, design: DP, y: DP, b_hat: DP, q: Int, d: Int, rows: IP, count: Int, var_out: DP):
    """The pooled residual variance of feature f over `count` rows (`rows`, ascending): sum (r^2 (1 / count))."""
    var inv = ddiv(D64_ONE, dfrom_int(count))
    var s = D64_ZERO
    for t in range(count):  # the rows, ascending
        var i = Int(rows[unsafe_offset=t])
        var fit = D64_ZERO
        for k in range(q):  # design columns, ascending
            fit = dadd(fit, dmul(design[unsafe_offset=i * q + k], b_hat[unsafe_offset=k * d + f]))
        var r = dsub(y[unsafe_offset=i * d + f], fit)
        s = dadd(s, dmul(dmul(r, r), inv))
    var_out[unsafe_offset=f] = s


@always_inline
def modmean_body(cell: Int, design: DP, b_hat: DP, q: Int, d: Int, b: Int, mod_out: DP):
    """mod[i, f] = sum_{k >= b} D[i, k] B[k, f] (the covariates' part of the fitted mean), ascending."""
    var i = cell // d
    var f = cell - i * d
    var s = D64_ZERO
    for k in range(b, q):  # covariate columns, ascending
        s = dadd(s, dmul(design[unsafe_offset=i * q + k], b_hat[unsafe_offset=k * d + f]))
    mod_out[unsafe_offset=cell] = s


@always_inline
def standardize_body(cell: Int, y: DP, grand: DP, mod_in: DP, var_in: DP, d: Int, s_out: DP):
    var f = cell % d
    s_out[unsafe_offset=cell] = ddiv(dsub(dsub(y[unsafe_offset=cell], grand[unsafe_offset=f]), mod_in[unsafe_offset=cell]), dsqrt(var_in[unsafe_offset=f]))


@always_inline
def delta_body(cell: Int, s: DP, order: IP, bounds: IP, d: Int, delta: DP):
    """The variance (ddof 1) of feature f over batch j's rows (cell = j d + f): the mean, then the squares. A variance
    of exactly 0 (the feature constant within the batch) becomes 1: neuroCombat's `convert_zeroes` on delta_hat,
    applied before the priors (`fit_LS_model_and_find_priors`), so the adjustment never divides by sqrt(0)."""
    var j = cell // d
    var f = cell - j * d
    var lo = Int(bounds[unsafe_offset=j])
    var hi = Int(bounds[unsafe_offset=j + 1])
    var count = hi - lo
    var m = D64_ZERO
    for t in range(lo, hi):  # the batch's rows, ascending
        m = dadd(m, s[unsafe_offset=Int(order[unsafe_offset=t]) * d + f])
    m = ddiv(m, dfrom_int(count))
    var ss = D64_ZERO
    for t in range(lo, hi):  # the batch's rows, ascending
        var e = dsub(s[unsafe_offset=Int(order[unsafe_offset=t]) * d + f], m)
        ss = dadd(ss, dmul(e, e))
    var v = ddiv(ss, dfrom_int(count - 1))
    delta[unsafe_offset=cell] = D64_ONE if deq(v, D64_ZERO) else v


@always_inline
def _mean_var(v: DP, at: Int, count: Int) -> Tuple[D64, D64]:
    """The mean and the variance (ddof 1) of v[at .. at + count), ascending folds."""
    var m = D64_ZERO
    for i in range(count):  # the values, ascending
        m = dadd(m, v[unsafe_offset=at + i])
    m = ddiv(m, dfrom_int(count))
    var ss = D64_ZERO
    for i in range(count):  # the values, ascending
        var e = dsub(v[unsafe_offset=at + i], m)
        ss = dadd(ss, dmul(e, e))
    return (m, ddiv(ss, dfrom_int(count - 1)))


@always_inline
def prior_body(j: Int, gamma_hat: DP, delta_hat: DP, d: Int, mean_only: Bool, gamma_bar: DP, t2: DP, a_prior: DP,
               b_prior: DP):
    """Batch j's priors: gamma_bar, t2 (the features' mean and variance of gamma_hat), and the inverse-gamma a, b of
    delta_hat (0 with mean_only, which has none)."""
    var g = _mean_var(gamma_hat, j * d, d)
    gamma_bar[unsafe_offset=j] = g[0]
    t2[unsafe_offset=j] = g[1]
    if mean_only:
        a_prior[unsafe_offset=j] = D64_ZERO
        b_prior[unsafe_offset=j] = D64_ZERO
        return
    var dv = _mean_var(delta_hat, j * d, d)
    var m = dv[0]
    var s2 = dv[1]
    var mm = dmul(m, m)
    a_prior[unsafe_offset=j] = ddiv(dadd(dmul(D64_TWO, s2), mm), s2)
    b_prior[unsafe_offset=j] = ddiv(dadd(dmul(m, s2), dmul(mm, m)), s2)


@always_inline
def eb_step_body(cell: Int, s: DP, order: IP, bounds: IP, d: Int, gamma_hat: DP, gamma_bar: DP, t2: DP,
                 a_prior: DP, b_prior: DP, d_old: DP, g_new: DP, d_new: DP, active: IP):
    """One `it_sol` step of feature f of batch j (cell = j d + f), when the batch is still iterating."""
    var j = cell // d
    if active[unsafe_offset=j] == 0:
        return
    var f = cell - j * d
    var lo = Int(bounds[unsafe_offset=j])
    var hi = Int(bounds[unsafe_offset=j + 1])
    var nj = dfrom_int(hi - lo)
    var tn = dmul(t2[unsafe_offset=j], nj)
    var dold = d_old[unsafe_offset=cell]
    var g = ddiv(dadd(dmul(tn, gamma_hat[unsafe_offset=cell]), dmul(dold, gamma_bar[unsafe_offset=j])), dadd(tn, dold))
    var sum2 = D64_ZERO
    for t in range(lo, hi):  # the batch's rows, ascending
        var e = dsub(s[unsafe_offset=Int(order[unsafe_offset=t]) * d + f], g)
        sum2 = dadd(sum2, dmul(e, e))
    g_new[unsafe_offset=cell] = g
    d_new[unsafe_offset=cell] = ddiv(dadd(dmul(D64_HALF, sum2), b_prior[unsafe_offset=j]),
                       dsub(dadd(ddiv(nj, D64_TWO), a_prior[unsafe_offset=j]), D64_ONE))


@always_inline
def _ratio_max(old: DP, new: DP, at: Int, d: Int) -> D64:
    """numpy's (abs(new - old) / old).max(): the signed ratio (a negative old gives a negative ratio), NaN when any
    ratio is NaN."""
    var best = D64_ZERO
    var first = True
    for f in range(d):  # the batch's features, ascending
        var r = ddiv(dabs(dsub(new[unsafe_offset=at + f], old[unsafe_offset=at + f])), old[unsafe_offset=at + f])
        if disnan(r):
            return D64_NAN
        if first or dgt(r, best):
            best = r
            first = False
    return best


@always_inline
def eb_change_body(j: Int, g_old: DP, g_new: DP, d_old: DP, d_new: DP, d: Int, active: IP, count: IP):
    """Batch j's change after a step (Python's max(g_change, d_change): the first when it is NaN or not exceeded);
    the batch stops when the change is not above 1e-4 (a NaN change stops it, as neuroCombat's `while change > conv`).
    Then the new values become the old ones."""
    if active[unsafe_offset=j] == 0:
        return
    var gc = _ratio_max(g_old, g_new, j * d, d)
    var dc = _ratio_max(d_old, d_new, j * d, d)
    var change = dc if (not disnan(gc) and dgt(dc, gc)) else gc
    for f in range(d):  # the batch's features: the new values become the old ones
        g_old[unsafe_offset=j * d + f] = g_new[unsafe_offset=j * d + f]
        d_old[unsafe_offset=j * d + f] = d_new[unsafe_offset=j * d + f]
    count[unsafe_offset=j] = count[unsafe_offset=j] + 1
    if not dgt(change, COMBAT_CONV_WORD):
        active[unsafe_offset=j] = 0


@always_inline
def eb_mean_only_body(cell: Int, d: Int, gamma_hat: DP, gamma_bar: DP, t2: DP, g_out: DP, d_out: DP):
    """mean_only's posterior mean (postmean with n = 1 and d = 1) and delta = 1."""
    var j = cell // d
    var tn = dmul(t2[unsafe_offset=j], D64_ONE)
    g_out[unsafe_offset=cell] = ddiv(dadd(dmul(tn, gamma_hat[unsafe_offset=cell]), dmul(D64_ONE, gamma_bar[unsafe_offset=j])), dadd(tn, D64_ONE))
    d_out[unsafe_offset=cell] = D64_ONE


@always_inline
def nonparam_body(cell: Int, s: DP, order: IP, bounds: IP, d: Int, gamma_hat: DP, delta_hat: DP, two_pi: D64,
                  g_out: DP, d_out: DP):
    """`int_eprior` for feature f of batch j (cell = j d + f), in logarithms (module note)."""
    var j = cell // d
    var f = cell - j * d
    var lo = Int(bounds[unsafe_offset=j])
    var hi = Int(bounds[unsafe_offset=j + 1])
    var half_n = ddiv(dfrom_int(hi - lo), D64_TWO)
    var top = D64_ZERO
    var have = False
    for k in range(d):  # the other features: the largest log-likelihood
        if k == f:
            continue
        var lk = _log_lh(s, order, lo, hi, d, f, gamma_hat[unsafe_offset=j * d + k], delta_hat[unsafe_offset=j * d + k], half_n, two_pi)
        if not have or dgt(lk, top):
            top = lk
            have = True
    var num_g = D64_ZERO
    var num_d = D64_ZERO
    var den = D64_ZERO
    for k in range(d):  # the other features, ascending: the weighted sums
        if k == f:
            continue
        var gk = gamma_hat[unsafe_offset=j * d + k]
        var dk = delta_hat[unsafe_offset=j * d + k]
        var w = dexp(dsub(_log_lh(s, order, lo, hi, d, f, gk, dk, half_n, two_pi), top))
        num_g = dadd(num_g, dmul(gk, w))
        num_d = dadd(num_d, dmul(dk, w))
        den = dadd(den, w)
    g_out[unsafe_offset=cell] = dcanon(ddiv(num_g, den))
    d_out[unsafe_offset=cell] = dcanon(ddiv(num_d, den))


@always_inline
def _log_lh(s: DP, order: IP, lo: Int, hi: Int, d: Int, f: Int, g: D64, dk: D64, half_n: D64, two_pi: D64) -> D64:
    """log L_k = -(n / 2) log(2 pi d_k) - sum_i (S_if - g_k)^2 / (2 d_k)."""
    var sum2 = D64_ZERO
    for t in range(lo, hi):  # the batch's rows, ascending
        var e = dsub(s[unsafe_offset=Int(order[unsafe_offset=t]) * d + f], g)
        sum2 = dadd(sum2, dmul(e, e))
    return dsub(dneg(dmul(half_n, dlog(dmul(two_pi, dk)))), ddiv(sum2, dmul(D64_TWO, dk)))


@always_inline
def adjust_body(cell: Int, s: DP, design: DP, q: Int, b: Int, d: Int, gamma_star: DP, delta_star: DP, var_in: DP,
                grand: DP, mod_in: DP, code: IP, has_ref: Bool, ref_i: Int, y: DP, dst: FP):
    """Row i, feature f of the harmonized data (cell = i d + f), as float32."""
    var i = cell // d
    var f = cell - i * d
    var j = Int(code[unsafe_offset=i])
    if has_ref and j == ref_i:
        dst[unsafe_offset=cell] = sf64_to_f32(y[unsafe_offset=cell])
        return
    var gt = D64_ZERO
    for c in range(b):  # the batch columns of the row's design, ascending
        gt = dadd(gt, dmul(design[unsafe_offset=i * q + c], gamma_star[unsafe_offset=c * d + f]))
    var v = ddiv(dsub(s[unsafe_offset=cell], gt), dsqrt(delta_star[unsafe_offset=j * d + f]))
    v = dadd(dadd(dmul(v, dsqrt(var_in[unsafe_offset=f])), grand[unsafe_offset=f]), mod_in[unsafe_offset=cell])
    dst[unsafe_offset=cell] = sf64_to_f32(v)
