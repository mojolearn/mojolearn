# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Non-compartmental analysis of one subject (lane nf-pharmadev, 2026-12-01): PKNCA's single-dose parameters from one
concentration-time profile. ONE body: the device kernel (pharmadev/kernels.mojo, one thread per subject) and the host
column (pharmadev/pharmadev_host_run.mojo, contiguous subject ranges over the host cores) both call `pd_nca_subject`,
so the two columns write the same words by construction. Float32 data path; every product, quotient and
transcendental through the IDENTICAL seams (pkpd/bodies.mojo, the pharmacometrics family's spelling of
checks/numerics.mojo); no Float64 (Metal).

THE PINNED DECISIONS (the family's rows of the paper's hazards table):
- Missing samples: a NaN concentration is skipped (PKNCA `conc.na = "drop"`). A negative or infinite concentration,
  a non-finite time or times that do not increase strictly are refused (status words, raised by name).
- Cmax / Tmax: the largest concentration; on a tie the FIRST time (`first_tmax`, PKNCA's `first.tmax = TRUE`), or the
  last when the caller asks: the comparison is `>` (first) or `>=` (last) on the stored words.
- Tlast / Clast: the last sample whose concentration is > 0.
- AUC and AUMC from the first sample to Tlast: one term per interval of consecutive samples, then ONE SUM in a fixed
  pairwise (binary tree) order over the interval index (`pd_tree_sum`: neighbours at distance 1, 2, 4, ... added
  in place), the same on every column. The interval rule (`auc_method`):
    linear           linear trapezoid;
    lin up/log down  log trapezoid iff c2 < c1 and c2 > 0, else linear;
    lin-log          log trapezoid iff t1 >= tmax, c1 > 0, c2 > 0 and c1 != c2, else linear.
  Log interval: lr = log(c1 / c2); AUC = dt (c1 - c2) / lr; AUMC = dt (t1 c1 - t2 c2) / lr + dt^2 (c1 - c2) / lr^2.
  Linear interval: AUC = dt (c1 + c2) / 2; AUMC = dt (t1 c1 + t2 c2) / 2.
- Terminal slope (PKNCA's half-life selection): the candidates are the samples with concentration > 0 after Tmax
  (from Tmax on with `allow_tmax_in_half_life`); for every point count n from `min_hl_points` to all candidates, the
  LAST n candidates are fitted by least squares of log(c) on t (two passes: means, then centred sums, each folded
  from the last sample backwards). The fit is eligible when lambda_z = -slope > 0. Selection: best = the largest
  adjusted R^2 among eligible fits; the chosen fit is the one with the MOST points among the eligible fits whose
  adjusted R^2 >= best - adj_r_squared_factor (compared on the stored words). No eligible fit: lambda_z and every
  quantity extrapolated with it is NaN and lambda_z_n_points is 0.
- Extrapolation: AUCinf = AUClast + Clast / lambda_z (obs: Clast observed; pred: Clast predicted by the fit);
  AUCpext = 100 (1 - AUClast / AUCinf); AUMCinf = AUMClast + Clast Tlast / lambda_z + Clast / lambda_z^2; MRT =
  AUMCinf / AUCinf (minus duration / 2 for an intravascular infusion); CL = dose / AUCinf_obs (CL / F for the
  extravascular route); Vz = CL / lambda_z; Vss = CL MRT (intravascular only, else NaN). An absent dose gives NaN.

The workspace of a subject is two spans of its own rows (the AUC and AUMC interval terms, `ws[r0 + ..]` and
`ws[R + r0 + ..]`), so subjects never share a word.
"""
from std.memory import bitcast
from pkpd.bodies import FPtr, IPtr, pk_a, pk_s, pk_m, pk_q, pk_fma, pk_exp, pk_log, pk_finite, PK_LN2
from pharmadev.codes import (
    PD_AUC_LINEAR, PD_AUC_LINUP_LOGDOWN, PD_AUC_LINLOG, PD_ROUTE_INTRAVASCULAR, PD_NCA_CMAX, PD_NCA_TMAX,
    PD_NCA_TLAST, PD_NCA_CLAST_OBS, PD_NCA_AUCLAST, PD_NCA_AUMCLAST, PD_NCA_LAMBDA_Z, PD_NCA_R_SQUARED,
    PD_NCA_ADJ_R_SQUARED, PD_NCA_LAMBDA_Z_INTERCEPT, PD_NCA_LAMBDA_Z_TIME_FIRST, PD_NCA_SPAN_RATIO,
    PD_NCA_HALF_LIFE, PD_NCA_CLAST_PRED, PD_NCA_AUCINF_OBS, PD_NCA_AUCINF_PRED, PD_NCA_AUCPEXT_OBS,
    PD_NCA_AUCPEXT_PRED, PD_NCA_AUMCINF_OBS, PD_NCA_AUMCINF_PRED, PD_NCA_MRT_OBS, PD_NCA_CL_OBS, PD_NCA_VZ_OBS,
    PD_NCA_VSS_OBS, PD_NCA_WORDS, PD_NCA_INTS, PD_OK, PD_ERR_TIME, PD_ERR_CONC,
)


@always_inline
def pd_nan() -> Float32:
    """The one quiet NaN word the family writes for an undefined quantity."""
    return bitcast[DType.float32](UInt32(0x7FC00000))


@always_inline
def pd_is_nan(x: Float32) -> Bool:
    return x != x


@always_inline
def pd_tree_sum(ws: FPtr, b: Int, count: Int) -> Float32:
    """The sum of ws[b .. b + count) in the fixed pairwise order: at distance 1, 2, 4, ... each word i (a multiple of
    twice the distance) takes in word i + distance. Overwrites the span. 0 for an empty span."""
    if count <= 0:
        return Float32(0)
    var step = 1
    while step < count:  # the tree's levels
        var i = 0
        while i + step < count:  # the pairs of one level, ascending
            ws[unsafe_offset=b + i] = pk_a(ws[unsafe_offset=b + i], ws[unsafe_offset=b + i + step])
            i += 2 * step
        step *= 2
    return ws[unsafe_offset=b]


@fieldwise_init
struct PdLzFit(Copyable, Movable):
    """One terminal-slope fit: lambda_z, the log-scale intercept, R^2, adjusted R^2, the first point's time."""
    var lz: Float32
    var intercept: Float32
    var r2: Float32
    var adj: Float32
    var t_first: Float32


@always_inline
def _candidate(c: Float32, t: Float32, tmax: Float32, allow_tmax: Bool) -> Bool:
    """A sample of the terminal phase: a positive concentration after Tmax (from Tmax on when allowed)."""
    if not (c > Float32(0)):
        return False
    if allow_tmax:
        return t >= tmax
    return t > tmax


def pd_lz_fit(t: FPtr, c: FPtr, r0: Int, r1: Int, tmax: Float32, allow_tmax: Bool, n: Int) -> PdLzFit:
    """Least squares of log(c) on t over the LAST n candidates of rows [r0, r1), folded from the last row backwards
    (the same order in both passes and on every column)."""
    var st = Float32(0)
    var sy = Float32(0)
    var got = 0
    var r = r1 - 1
    var t_first = Float32(0)
    while r >= r0 and got < n:  # pass 1: the sums, last candidate first
        var cr = c[unsafe_offset=r]
        if not pd_is_nan(cr) and _candidate(cr, t[unsafe_offset=r], tmax, allow_tmax):
            st = pk_a(st, t[unsafe_offset=r])
            sy = pk_a(sy, pk_log(cr))
            t_first = t[unsafe_offset=r]
            got += 1
        r -= 1
    var nf = Float32(n)
    var xbar = pk_q(st, nf)
    var ybar = pk_q(sy, nf)
    var sxx = Float32(0)
    var sxy = Float32(0)
    var syy = Float32(0)
    got = 0
    r = r1 - 1
    while r >= r0 and got < n:  # pass 2: the centred sums, the same order
        var cr = c[unsafe_offset=r]
        if not pd_is_nan(cr) and _candidate(cr, t[unsafe_offset=r], tmax, allow_tmax):
            var dx = pk_s(t[unsafe_offset=r], xbar)
            var dy = pk_s(pk_log(cr), ybar)
            sxx = pk_fma(dx, dx, sxx)
            sxy = pk_fma(dx, dy, sxy)
            syy = pk_fma(dy, dy, syy)
            got += 1
        r -= 1
    if not (sxx > Float32(0)):
        return PdLzFit(pd_nan(), pd_nan(), pd_nan(), pd_nan(), t_first)
    var slope = pk_q(sxy, sxx)
    var intercept = pk_s(ybar, pk_m(slope, xbar))
    var r2: Float32
    if syy > Float32(0):
        r2 = pk_q(pk_m(sxy, sxy), pk_m(sxx, syy))
    else:
        r2 = Float32(1.0)  # every point on a horizontal line: slope 0, never eligible (lambda_z > 0 fails)
    # adjusted R^2 = 1 - (1 - R^2) (n - 1) / (n - 2)
    var adj = pk_s(Float32(1.0), pk_q(pk_m(pk_s(Float32(1.0), r2), Float32(n - 1)), Float32(n - 2)))
    return PdLzFit(-slope, intercept, r2, adj, t_first)


@always_inline
def _eligible(f: PdLzFit) -> Bool:
    return f.lz > Float32(0) and pk_finite(f.lz) and not pd_is_nan(f.adj)


@always_inline
def _put(dst: FPtr, s: Int, subjects: Int, w: Int, v: Float32):
    dst[unsafe_offset=w * subjects + s] = v


def pd_nca_subject(auc_method: Int, route: Int, min_points: Int, allow_tmax: Bool, first_tmax: Bool,
                   adj_factor: Float32, t: FPtr, c: FPtr, r0: Int, r1: Int, rows: Int, dose: Float32,
                   duration: Float32, ws: FPtr, dst: FPtr, ist: IPtr, s: Int, subjects: Int):
    """Subject s, rows [r0, r1): its PD_NCA_WORDS outputs into dst[w * subjects + s], its status and
    lambda_z_n_points into ist[s * PD_NCA_INTS ..] (on a refused row: the status and the row). The options are
    scalars (no struct read through a reference: the NVIDIA rule of AGENTS.md part 6)."""
    var nan = pd_nan()
    for w in range(PD_NCA_WORDS):  # every output undefined until computed
        _put(dst, s, subjects, w, nan)
    ist[unsafe_offset=s * PD_NCA_INTS] = Int32(PD_OK)
    ist[unsafe_offset=s * PD_NCA_INTS + 1] = Int32(0)
    # ---- the rows: finite strictly increasing times; concentrations NaN (missing) or finite and >= 0
    for r in range(r0, r1):
        var tr = t[unsafe_offset=r]
        if not pk_finite(tr) or (r > r0 and not (tr > t[unsafe_offset=r - 1])):  # pk_finite is False for NaN too
            ist[unsafe_offset=s * PD_NCA_INTS] = Int32(PD_ERR_TIME)
            ist[unsafe_offset=s * PD_NCA_INTS + 1] = Int32(r)
            return
        var cr = c[unsafe_offset=r]
        if not pd_is_nan(cr) and (cr < Float32(0) or not pk_finite(cr)):
            ist[unsafe_offset=s * PD_NCA_INTS] = Int32(PD_ERR_CONC)
            ist[unsafe_offset=s * PD_NCA_INTS + 1] = Int32(r)
            return
    # ---- Cmax, Tmax (the tie rule: first or last time of the largest word), Tlast, Clast
    var cmax = nan
    var tmax = nan
    var tlast = nan
    var clast = Float32(0)
    var r_last = -1
    var any_sample = False
    for r in range(r0, r1):
        var cr = c[unsafe_offset=r]
        if pd_is_nan(cr):
            continue
        if not any_sample:
            cmax = cr
            tmax = t[unsafe_offset=r]
            any_sample = True
        else:
            var better = cr > cmax       # first_tmax: a tie keeps the earlier time
            if not first_tmax:
                better = cr >= cmax      # otherwise a tie moves Tmax to the later time
            if better:
                cmax = cr
                tmax = t[unsafe_offset=r]
        if cr > Float32(0):
            tlast = t[unsafe_offset=r]
            clast = cr
            r_last = r
    if not any_sample:
        return  # no sample: every parameter NaN
    _put(dst, s, subjects, PD_NCA_CMAX, cmax)
    _put(dst, s, subjects, PD_NCA_TMAX, tmax)
    _put(dst, s, subjects, PD_NCA_TLAST, tlast)
    _put(dst, s, subjects, PD_NCA_CLAST_OBS, clast)
    # ---- AUC and AUMC to Tlast: one term per interval, then the tree sum
    var k = 0
    var prev = -1
    if r_last >= 0:
        for r in range(r0, r_last + 1):
            var c2 = c[unsafe_offset=r]
            if pd_is_nan(c2):
                continue
            if prev >= 0:
                var c1 = c[unsafe_offset=prev]
                var t1 = t[unsafe_offset=prev]
                var t2 = t[unsafe_offset=r]
                var dt = pk_s(t2, t1)
                var use_log = False
                if auc_method == PD_AUC_LINUP_LOGDOWN:
                    use_log = c2 < c1 and c2 > Float32(0)
                elif auc_method == PD_AUC_LINLOG:
                    use_log = t1 >= tmax and c1 > Float32(0) and c2 > Float32(0) and c1 != c2
                var auc: Float32
                var aumc: Float32
                if use_log:
                    var lr = pk_log(pk_q(c1, c2))
                    auc = pk_q(pk_m(dt, pk_s(c1, c2)), lr)
                    var first = pk_q(pk_m(dt, pk_s(pk_m(t1, c1), pk_m(t2, c2))), lr)
                    aumc = pk_a(first, pk_q(pk_m(pk_m(dt, dt), pk_s(c1, c2)), pk_m(lr, lr)))
                else:
                    auc = pk_m(pk_m(dt, pk_a(c1, c2)), Float32(0.5))
                    aumc = pk_m(pk_m(dt, pk_fma(t1, c1, pk_m(t2, c2))), Float32(0.5))
                ws[unsafe_offset=r0 + k] = auc
                ws[unsafe_offset=rows + r0 + k] = aumc
                k += 1
            prev = r
    var auclast = pd_tree_sum(ws, r0, k)
    var aumclast = pd_tree_sum(ws, rows + r0, k)
    _put(dst, s, subjects, PD_NCA_AUCLAST, auclast)
    _put(dst, s, subjects, PD_NCA_AUMCLAST, aumclast)
    # ---- the terminal slope: every point count, the pinned selection
    var ncand = 0
    for r in range(r0, r1):
        var cr = c[unsafe_offset=r]
        if not pd_is_nan(cr) and _candidate(cr, t[unsafe_offset=r], tmax, allow_tmax):
            ncand += 1
    var lo = min_points if min_points > 2 else 3
    var best = nan
    for n in range(lo, ncand + 1):  # pass A: the best adjusted R^2 among eligible fits
        var f = pd_lz_fit(t, c, r0, r1, tmax, allow_tmax, n)
        if _eligible(f) and (pd_is_nan(best) or f.adj > best):
            best = f.adj
    if pd_is_nan(best):
        return  # no eligible fit: the extrapolated quantities stay NaN, lambda_z_n_points 0
    var chosen = 0
    var cut = pk_s(best, adj_factor)
    for n in range(lo, ncand + 1):  # pass B: the most points within the factor of the best (the last that passes)
        var f = pd_lz_fit(t, c, r0, r1, tmax, allow_tmax, n)
        if _eligible(f) and f.adj >= cut:
            chosen = n
    var fit = pd_lz_fit(t, c, r0, r1, tmax, allow_tmax, chosen)
    var lz = fit.lz
    var half = pk_q(PK_LN2, lz)
    var clast_pred = pk_exp(pk_s(fit.intercept, pk_m(lz, tlast)))
    var aucinf_obs = pk_a(auclast, pk_q(clast, lz))
    var aucinf_pred = pk_a(auclast, pk_q(clast_pred, lz))
    var lz2 = pk_m(lz, lz)
    var aumcinf_obs = pk_a(pk_a(aumclast, pk_q(pk_m(clast, tlast), lz)), pk_q(clast, lz2))
    var aumcinf_pred = pk_a(pk_a(aumclast, pk_q(pk_m(clast_pred, tlast), lz)), pk_q(clast_pred, lz2))
    var mrt = pk_q(aumcinf_obs, aucinf_obs)
    if route == PD_ROUTE_INTRAVASCULAR and duration > Float32(0):
        mrt = pk_s(mrt, pk_m(duration, Float32(0.5)))
    var cl = pk_q(dose, aucinf_obs)   # NaN when the dose is absent (NaN)
    _put(dst, s, subjects, PD_NCA_LAMBDA_Z, lz)
    _put(dst, s, subjects, PD_NCA_R_SQUARED, fit.r2)
    _put(dst, s, subjects, PD_NCA_ADJ_R_SQUARED, fit.adj)
    _put(dst, s, subjects, PD_NCA_LAMBDA_Z_INTERCEPT, fit.intercept)
    _put(dst, s, subjects, PD_NCA_LAMBDA_Z_TIME_FIRST, fit.t_first)
    _put(dst, s, subjects, PD_NCA_SPAN_RATIO, pk_q(pk_s(tlast, fit.t_first), half))
    _put(dst, s, subjects, PD_NCA_HALF_LIFE, half)
    _put(dst, s, subjects, PD_NCA_CLAST_PRED, clast_pred)
    _put(dst, s, subjects, PD_NCA_AUCINF_OBS, aucinf_obs)
    _put(dst, s, subjects, PD_NCA_AUCINF_PRED, aucinf_pred)
    _put(dst, s, subjects, PD_NCA_AUCPEXT_OBS,
         pk_m(Float32(100.0), pk_s(Float32(1.0), pk_q(auclast, aucinf_obs))))
    _put(dst, s, subjects, PD_NCA_AUCPEXT_PRED,
         pk_m(Float32(100.0), pk_s(Float32(1.0), pk_q(auclast, aucinf_pred))))
    _put(dst, s, subjects, PD_NCA_AUMCINF_OBS, aumcinf_obs)
    _put(dst, s, subjects, PD_NCA_AUMCINF_PRED, aumcinf_pred)
    _put(dst, s, subjects, PD_NCA_MRT_OBS, mrt)
    _put(dst, s, subjects, PD_NCA_CL_OBS, cl)
    _put(dst, s, subjects, PD_NCA_VZ_OBS, pk_q(cl, lz))
    if route == PD_ROUTE_INTRAVASCULAR:
        _put(dst, s, subjects, PD_NCA_VSS_OBS, pk_m(cl, mrt))
    ist[unsafe_offset=s * PD_NCA_INTS + 1] = Int32(chosen)
