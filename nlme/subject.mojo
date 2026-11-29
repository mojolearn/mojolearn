# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE SUBJECT'S CONTRIBUTION TO THE OBJECTIVE (lane nlme-1): the body every
device thread and every host task runs for its subject. Written once
(AGENTS.md "One body per operation"); `nlme/device_backend.mojo` launches it
one thread per subject, `nlme/host_backend.mojo` runs it one task per subject
across the host's cores.

NOTATION. For subject i with observations j, prediction f_j(eta), residual
r_j = y_j - f_j and residual variance V_j:

    l(eta) = sum_j (r_j^2 / V_j + log V_j) + eta' OMEGA^-1 eta

FOCEI (interaction): V_j = V(f_j(eta)); eta-hat minimises l;
    OFV_i = l(eta-hat) + log|OMEGA| + log|M|,
    M = OMEGA^-1 + sum_j (g_j g_j' / V_j + (dV_j/deta)(dV_j/deta)' / (2 V_j^2)),
    g_j = df_j / deta (the first-order approximation of half the Hessian of l).
FOCE: as FOCEI with V_j frozen at the population prediction f_j(0) (no
    eta-epsilon interaction); M = OMEGA^-1 + sum_j g_j g_j' / V_j. This is the
    linearised marginal -2 log likelihood log|C_i| + e' C_i^-1 e of the model
    linearised at eta-hat (C_i = G OMEGA G' + diag V), by the matrix
    determinant lemma.
FO: the model linearised at eta = 0: OFV_i = log|C_i| + r' C_i^-1 r with
    r = y - f(0), computed in q x q form: sum log V + log|OMEGA| + log|M0| +
    min_eta [sum (r - G eta)^2 / V + eta' OMEGA^-1 eta].
(The constant n log 2 pi is left out, as NONMEM's OFV leaves it out.)

GRADIENTS ARE EXACT. Predictions are second-order jets over the structural
parameters (nlme/pk.mojo), chained to the outer parameters z (log THETA,
covariate THETA) and the etas. The outer gradient of FOCE / FOCEI follows
eta-hat by the implicit function theorem: dOFV/dp = D_p - v' d(dl/deta)/dp,
v = H^-1 (dl/deta + dlog|M|/deta), H the exact Hessian of l at eta-hat (its
factor falls back to 2M when H is not positive definite there). FO needs no
implicit term (its eta minimiser is the exact minimiser of the quadratic).

PASSES. The final evaluation keeps each observation's derivatives in the
per-record scratch (nlme/layout.mojo W_*), so the trace and implicit terms are
two more passes over that scratch, not over the doses.

ACCURACY (float32 on every column). Sums over a subject's observations run in
record order; the sum over subjects is the fixed pairwise tree of
nlme/reduce.mojo. The inner search stops on a step below `inner_tol`.
"""
from nlme.arith import ml, ad, sb, dv, ex, lg, sq, sqr, is_finite32, nan32
from nlme.jet import Jet, jconst, jadd
from nlme.pk import Modes, pk_modes, pk_dose
from nlme.layout import (
    MK, MQ, MZ, MZF, hix, model_is_oral, METHOD_FO, METHOD_FOCE, METHOD_FOCEI,
    ERROR_ADDITIVE, ERROR_PROPORTIONAL, ETA_EXPONENTIAL, ETA_ADDITIVE, ETA_PROPORTIONAL,
    RF_TIME, RF_DV, RF_AMT, RF_RATE, RF_II, RF_STRIDE, RI_EVID, RI_CMT, RI_SS, RI_ADDL, RI_RESET, RI_STRIDE,
    EVID_OBS, EVID_DOSE, EVID_RESET_DOSE, WS_STRIDE, W_F, W_F0, W_FZ, W_FEZ, W_F0Z,
    OUT_STRIDE, DG_PRED, DG_IPRED, DG_IWRES, DG_CWRES, DG_STRIDE,
)
from nlme.small_linalg import Mat5, Vec8, mat5_zero, chol5, chol_logdet, chol_solve, chol_inverse, matvec5, dot5, quad5
from nlme.spec import Spec, SubjectParams, subject_params, NF, NI

comptime ZBuf = InlineArray[Float32, MK * MZ]


@fieldwise_init
struct Indiv(Copyable, Movable):
    """Individual structural parameters at an eta: values, dP_k/dz (row k,
    MZ columns: the outer prediction parameters then the etas) and the
    mixed second derivative d2P_k / d eta_{e_k} dz (row k)."""
    var pv: Vec8
    var dp: ZBuf
    var d2p: ZBuf
    var ok: Bool


@always_inline
def individual(s: Spec, par: SubjectParams, eta: Vec8) -> Indiv:
    var ind = Indiv(Vec8(0.0), ZBuf(fill=Float32(0.0)), ZBuf(fill=Float32(0.0)), par.ok)
    for k in range(s.k):
        var e = Int(s.eta_of[k])
        var kind = Int(s.eta_kind[k])
        var tv = par.tv[k]
        var p = tv
        if e >= 0 and kind == ETA_EXPONENTIAL:
            p = ex(ad(par.logtv[k], eta[e]))
            for z in range(s.zf):
                var dl = par.dlogtv[k * MZF + z]
                ind.dp[k * MZ + z] = ml(p, dl)
                ind.d2p[k * MZ + z] = ml(p, dl)
            ind.dp[k * MZ + s.zf + e] = p
            ind.d2p[k * MZ + s.zf + e] = p
        elif e >= 0 and kind == ETA_PROPORTIONAL:
            p = ml(tv, ad(Float32(1.0), eta[e]))
            for z in range(s.zf):
                var dl = par.dlogtv[k * MZF + z]
                ind.dp[k * MZ + z] = ml(p, dl)
                ind.d2p[k * MZ + z] = ml(tv, dl)
            ind.dp[k * MZ + s.zf + e] = tv
        else:
            # no eta, or an additive eta (P = TV + eta: d2P / deta dz = 0)
            if e >= 0:
                p = ad(tv, eta[e])
                ind.dp[k * MZ + s.zf + e] = Float32(1.0)
            for z in range(s.zf):
                ind.dp[k * MZ + z] = ml(tv, par.dlogtv[k * MZF + z])
        if not (p > Float32(0.0)) or not is_finite32(p):
            ind.ok = False
        ind.pv[k] = p
    return ind^


@always_inline
def obs_jet[S: Bool](s: Spec, mc: Modes, md: Modes, rf: NF, ri: NI, r: Int) -> Jet:
    """The central concentration at record r (sorted index): every dose
    record from the last reset up to r, in record order, with its additional
    doses (ADDL, every II) that fall at or before r's time."""
    var t = rf[r * RF_STRIDE + RF_TIME]
    var f = jconst(Float32(0.0))
    var start = Int(ri[r * RI_STRIDE + RI_RESET])
    for d in range(start, r):
        var ev = Int(ri[d * RI_STRIDE + RI_EVID])
        if ev != EVID_DOSE and ev != EVID_RESET_DOSE:
            continue
        var td = rf[d * RF_STRIDE + RF_TIME]
        var amt = rf[d * RF_STRIDE + RF_AMT]
        var rate = rf[d * RF_STRIDE + RF_RATE]
        var ii = rf[d * RF_STRIDE + RF_II]
        var ss = ri[d * RI_STRIDE + RI_SS] != Int32(0)
        var addl = Int(ri[d * RI_STRIDE + RI_ADDL])
        var depot = ri[d * RI_STRIDE + RI_CMT] != Int32(0)
        if depot:
            f = jadd[S](f, pk_dose[S](md, amt, rate, sb(t, td), ss, ii))
        else:
            f = jadd[S](f, pk_dose[S](mc, amt, rate, sb(t, td), ss, ii))
        for a in range(1, addl + 1):
            var ta = ad(td, ml(Float32(a), ii))
            if ta > t:
                break
            if depot:
                f = jadd[S](f, pk_dose[S](md, amt, rate, sb(t, ta), False, ii))
            else:
                f = jadd[S](f, pk_dose[S](mc, amt, rate, sb(t, ta), False, ii))
    return f


@always_inline
def _is_obs(ri: NI, r: Int) -> Bool:
    return Int(ri[r * RI_STRIDE + RI_EVID]) == EVID_OBS


@always_inline
def _modes_c[S: Bool](s: Spec, ind: Indiv) -> Modes:
    return pk_modes[S](s.model, False, ind.pv)


@always_inline
def _modes_d[S: Bool](s: Spec, ind: Indiv) -> Modes:
    # an IV model has no depot: its depot modes are never read (CMT is admitted central)
    if model_is_oral(s.model):
        return pk_modes[S](s.model, True, ind.pv)
    return pk_modes[S](s.model, False, ind.pv)


@always_inline
def eta_grad(s: Spec, ind: Indiv, f: Jet) -> Vec8:
    """g = df/deta from the jet's structural gradient."""
    var g = Vec8(0.0)
    for a in range(s.q):
        var acc = Float32(0.0)
        for k in range(s.k):
            acc = ad(acc, ml(f.d[k], ind.dp[k * MZ + s.zf + a]))
        g[a] = acc
    return g


@always_inline
def resid_var(s: Spec, par: SubjectParams, f: Float32) -> Float32:
    """V(f) = sd_add^2 + sd_prop^2 f^2 (a term is zero when its model has none)."""
    return ad(sqr(par.sd_add), ml(sqr(par.sd_prop), sqr(f)))


@always_inline
def _vf(par: SubjectParams, f: Float32) -> Float32:
    """dV/df = 2 sd_prop^2 f."""
    return ml(Float32(2.0), ml(sqr(par.sd_prop), f))


@always_inline
def _sig_vs(s: Spec, par: SubjectParams, f: Float32, which: Int) -> Float32:
    """dV / d log sd for the sigma parameter `which` (phi order)."""
    var prop = (s.error == ERROR_PROPORTIONAL) or (s.error != ERROR_ADDITIVE and which == 1)
    if prop:
        return ml(Float32(2.0), ml(sqr(par.sd_prop), sqr(f)))
    return ml(Float32(2.0), sqr(par.sd_add))


@always_inline
def _sig_vfs(s: Spec, par: SubjectParams, f: Float32, which: Int) -> Float32:
    """d(dV/df) / d log sd: 4 sd_prop^2 f for the proportional sd, 0 otherwise."""
    var prop = (s.error == ERROR_PROPORTIONAL) or (s.error != ERROR_ADDITIVE and which == 1)
    if prop:
        return ml(Float32(4.0), ml(sqr(par.sd_prop), f))
    return Float32(0.0)


@fieldwise_init
struct Inner(Copyable, Movable):
    var l: Float32
    var g: Vec8
    var m: Mat5
    var ok: Bool


@always_inline
def inner_eval(s: Spec, par: SubjectParams, eta: Vec8, rf: NF, ri: NI, r0: Int, r1: Int,
               scratch: NF, interaction: Bool) -> Inner:
    """l(eta), dl/deta and M at eta, from first-order jets. `interaction`:
    V at f(eta) (FOCEI); else V at the stored f(0) (FOCE)."""
    var res = Inner(Float32(0.0), Vec8(0.0), mat5_zero(), True)
    var ind = individual(s, par, eta)
    if not ind.ok:
        res.ok = False
        res.l = nan32()
        return res^
    var mc = _modes_c[False](s, ind)
    var md = _modes_d[False](s, ind)
    for r in range(r0, r1):
        if not _is_obs(ri, r):
            continue
        var fj = obs_jet[False](s, mc, md, rf, ri, r)
        var f = fj.v
        var g = eta_grad(s, ind, fj)
        var y = rf[r * RF_STRIDE + RF_DV]
        var rr = sb(y, f)
        var a: Float32
        var w: Float32
        var lj: Float32
        if interaction:
            var v = resid_var(s, par, f)
            var iv = dv(Float32(1.0), v)
            var vf = _vf(par, f)
            var r2iv = ml(sqr(rr), iv)
            lj = ad(r2iv, lg(v))
            a = ad(ml(Float32(-2.0), ml(rr, iv)), ml(sb(iv, ml(r2iv, iv)), vf))
            w = ad(iv, ml(Float32(0.5), ml(sqr(vf), sqr(iv))))
        else:
            var v0 = scratch[r * WS_STRIDE + W_F0]
            var iv = dv(Float32(1.0), resid_var(s, par, v0))
            lj = ad(ml(sqr(rr), iv), lg(resid_var(s, par, v0)))
            a = ml(Float32(-2.0), ml(rr, iv))
            w = iv
        res.l = ad(res.l, lj)
        for i in range(s.q):
            res.g[i] = ad(res.g[i], ml(a, g[i]))
            for j in range(s.q):
                res.m[i * MQ + j] = ad(res.m[i * MQ + j], ml(w, ml(g[i], g[j])))
    var le = matvec5(par.lam, s.q, eta)
    res.l = ad(res.l, dot5(eta, le, s.q))
    for i in range(s.q):
        res.g[i] = ad(res.g[i], ml(Float32(2.0), le[i]))
        for j in range(s.q):
            res.m[i * MQ + j] = ad(res.m[i * MQ + j], par.lam[i * MQ + j])
    if not is_finite32(res.l):
        res.ok = False
    return res^


@always_inline
def inner_search(s: Spec, par: SubjectParams, eta0: Vec8, rf: NF, ri: NI, r0: Int, r1: Int,
                 scratch: NF, interaction: Bool) -> Vec8:
    """eta-hat: Newton steps on l with the Hessian 2 M, each backtracked
    (Armijo, c = 1e-4) until l decreases; at most `maxinner` steps, stopping
    when the largest step component is below `inner_tol`. A start that is
    not finite starts at eta = 0."""
    var eta = eta0
    for a in range(s.q):
        if not is_finite32(eta[a]):
            eta = Vec8(0.0)
            break
    var cur = inner_eval(s, par, eta, rf, ri, r0, r1, scratch, interaction)
    if not cur.ok:
        eta = Vec8(0.0)
        cur = inner_eval(s, par, eta, rf, ri, r0, r1, scratch, interaction)
        if not cur.ok:
            return eta
    for _ in range(s.maxinner):  # driver-loop: over one subject's inner Newton steps
        var lm = cur.m.copy()
        if not chol5(lm, s.q):
            break
        var step = chol_solve(lm, s.q, cur.g)
        var biggest = Float32(0.0)
        for a in range(s.q):
            step[a] = ml(Float32(-0.5), step[a])
            biggest = max(biggest, abs(step[a]))
        var slope = dot5(cur.g, step, s.q)
        var t = Float32(1.0)
        var accepted = False
        for _ in range(30):  # driver-loop: over one step's backtracking halvings
            var trial = Vec8(0.0)
            for a in range(s.q):
                trial[a] = ad(eta[a], ml(t, step[a]))
            var nxt = inner_eval(s, par, trial, rf, ri, r0, r1, scratch, interaction)
            if nxt.ok and nxt.l <= ad(cur.l, ml(Float32(1.0e-4), ml(t, slope))):
                eta = trial
                cur = nxt^
                accepted = True
                break
            t = ml(t, Float32(0.5))
        if not accepted or biggest < s.inner_tol:
            break
    return eta


@always_inline
def _f0_pass(s: Spec, par: SubjectParams, rf: NF, ri: NI, r0: Int, r1: Int, scratch: NF) -> Bool:
    """FOCE: the population prediction f(0) and df(0)/dz of every observation
    into the scratch (W_F0, W_F0Z): the residual variance's argument."""
    var ind = individual(s, par, Vec8(0.0))
    if not ind.ok:
        return False
    var mc = _modes_c[False](s, ind)
    var md = _modes_d[False](s, ind)
    for r in range(r0, r1):
        if not _is_obs(ri, r):
            continue
        var fj = obs_jet[False](s, mc, md, rf, ri, r)
        scratch[r * WS_STRIDE + W_F0] = fj.v
        for z in range(s.zf):
            var acc = Float32(0.0)
            for k in range(s.k):
                acc = ad(acc, ml(fj.d[k], ind.dp[k * MZ + z]))
            scratch[r * WS_STRIDE + W_F0Z + z] = acc
    return True


@always_inline
def _store_projection(s: Spec, ind: Indiv, fj: Jet, scratch: NF, r: Int):
    """df/dz (all MZ columns) and d2f / deta_a dz (rows a < q) of one
    observation into its scratch: the jet's structural derivatives chained
    through dP/dz and d2P/deta dz."""
    var nz = s.zf + s.q
    var base = r * WS_STRIDE
    scratch[base + W_F] = fj.v
    for z in range(nz):
        var acc = Float32(0.0)
        for k in range(s.k):
            acc = ad(acc, ml(fj.d[k], ind.dp[k * MZ + z]))
        scratch[base + W_FZ + z] = acc
    for a in range(s.q):
        # c_l = sum_k f_kl dP_k/deta_a
        var cvec = Vec8(0.0)
        for l in range(s.k):
            var acc = Float32(0.0)
            for k in range(s.k):
                acc = ad(acc, ml(fj.h[hix(k, l)], ind.dp[k * MZ + s.zf + a]))
            cvec[l] = acc
        for z in range(nz):
            var acc = Float32(0.0)
            for l in range(s.k):
                acc = ad(acc, ml(cvec[l], ind.dp[l * MZ + z]))
            for k in range(s.k):
                if Int(s.eta_of[k]) == a:
                    acc = ad(acc, ml(fj.d[k], ind.d2p[k * MZ + z]))
            scratch[base + W_FEZ + a * MZ + z] = acc


@fieldwise_init
struct ObsTerms(ImplicitlyCopyable, Movable):
    """One observation's scalar pieces at eta-hat (see the module note):
    l_j, a = dl_j/df, b = d2l_j/df2, w (its weight in M), wf = dw/df (0 without
    interaction), and the FOCE coefficients of dV0/dz (cl, ca, cw)."""
    var lj: Float32
    var a: Float32
    var b: Float32
    var w: Float32
    var wf: Float32
    var cl: Float32
    var ca: Float32
    var cw: Float32
    var rr: Float32
    var iv: Float32
    var vf: Float32
    var fv: Float32


@always_inline
def obs_terms(s: Spec, par: SubjectParams, f: Float32, f0: Float32, y: Float32, interaction: Bool) -> ObsTerms:
    var rr = sb(y, f)
    if interaction:
        var v = resid_var(s, par, f)
        var iv = dv(Float32(1.0), v)
        var vf = _vf(par, f)
        var vff = ml(Float32(2.0), sqr(par.sd_prop))
        var iv2 = sqr(iv)
        var iv3 = ml(iv2, iv)
        var r2 = sqr(rr)
        var lj = ad(ml(r2, iv), lg(v))
        var a = ad(ml(Float32(-2.0), ml(rr, iv)), ml(sb(iv, ml(r2, iv2)), vf))
        # b = 2/V + 4 r Vf/V^2 - r^2 Vff/V^2 + 2 r^2 Vf^2/V^3 + Vff/V - Vf^2/V^2
        var b = ml(Float32(2.0), iv)
        b = ad(b, ml(Float32(4.0), ml(rr, ml(vf, iv2))))
        b = sb(b, ml(r2, ml(vff, iv2)))
        b = ad(b, ml(Float32(2.0), ml(r2, ml(sqr(vf), iv3))))
        b = ad(b, ml(vff, iv))
        b = sb(b, ml(sqr(vf), iv2))
        var w = ad(iv, ml(Float32(0.5), ml(sqr(vf), iv2)))
        # wf = -Vf/V^2 + Vf Vff/V^2 - Vf^3/V^3
        var wf = ad(ml(-vf, iv2), ml(ml(vf, vff), iv2))
        wf = sb(wf, ml(ml(sqr(vf), vf), iv3))
        return ObsTerms(lj, a, b, w, wf, Float32(0.0), Float32(0.0), Float32(0.0), rr, iv, vf, f)
    var v0 = resid_var(s, par, f0)
    var iv = dv(Float32(1.0), v0)
    var iv2 = sqr(iv)
    var r2 = sqr(rr)
    var lj = ad(ml(r2, iv), lg(v0))
    return ObsTerms(lj, ml(Float32(-2.0), ml(rr, iv)), ml(Float32(2.0), iv), iv, Float32(0.0),
                    sb(iv, ml(r2, iv2)), ml(Float32(2.0), ml(rr, iv2)), -iv2, rr, iv, _vf(par, f0), f0)


@always_inline
def _sig_terms(s: Spec, par: SubjectParams, t: ObsTerms, which: Int, interaction: Bool) -> SIMD[DType.float32, 4]:
    """(dl_j/ds, da/ds, dw/ds) for sigma parameter `which`; V at t.fv (f under
    interaction, f0 otherwise)."""
    var vs = _sig_vs(s, par, t.fv, which)
    var iv2 = sqr(t.iv)
    var r2 = sqr(t.rr)
    var out = SIMD[DType.float32, 4](0.0)
    out[0] = ml(sb(t.iv, ml(r2, iv2)), vs)
    if interaction:
        var vfs = _sig_vfs(s, par, t.fv, which)
        var iv3 = ml(iv2, t.iv)
        # da/ds = 2 r Vs/V^2 - r^2 Vfs/V^2 + 2 r^2 Vf Vs/V^3 + Vfs/V - Vf Vs/V^2
        var x = ml(Float32(2.0), ml(t.rr, ml(vs, iv2)))
        x = sb(x, ml(r2, ml(vfs, iv2)))
        x = ad(x, ml(Float32(2.0), ml(r2, ml(ml(t.vf, vs), iv3))))
        x = ad(x, ml(vfs, t.iv))
        x = sb(x, ml(ml(t.vf, vs), iv2))
        out[1] = x
        # dw/ds = -Vs/V^2 + Vf Vfs/V^2 - Vf^2 Vs/V^3
        var y = ml(-vs, iv2)
        y = ad(y, ml(ml(t.vf, vfs), iv2))
        y = sb(y, ml(ml(sqr(t.vf), vs), iv3))
        out[2] = y
    else:
        out[1] = ml(Float32(2.0), ml(t.rr, ml(iv2, vs)))
        out[2] = ml(-iv2, vs)
    return out


@always_inline
def _omega_entry(s: Spec, par: SubjectParams, p: Int) -> SIMD[DType.int32, 4]:
    """(row, column) of OMEGA parameter p in L, and 1 when it is a diagonal
    (log) entry."""
    var out = SIMD[DType.int32, 4](0)
    if p < s.q:
        out[0] = Int32(p)
        out[1] = Int32(p)
        out[2] = Int32(1)
        return out
    var idx = s.q
    for a in range(1, s.q):
        for b in range(a):
            if idx == p:
                out[0] = Int32(a)
                out[1] = Int32(b)
                return out
            idx += 1
    return out


@always_inline
def _omega_grads(s: Spec, par: SubjectParams, eta: Vec8, minv: Mat5, v: Vec8, implicit: Bool,
                 out: NF):
    """dOFV/dp for every OMEGA parameter p, with E = dL/dp (one entry e at
    (i, j)) and Lam = OMEGA^-1, w = Lam eta, N = Lam M^-1 Lam:
      eta' dLam eta = -2 e w_i (L'w)_j
      tr(M^-1 dLam) = -2 e (N L)_ij
      d log|OMEGA|  = 2 (diagonal entries)
      implicit      = v' (2 dLam eta) = -2 e [(L'w)_j (Lam v)_i + w_i (L' Lam v)_j]"""
    var lam = par.lam.copy()
    var l = par.lchol.copy()
    var w = matvec5(lam, s.q, eta)
    var ltw = Vec8(0.0)
    for j in range(s.q):
        var acc = Float32(0.0)
        for kk in range(s.q):
            acc = ad(acc, ml(l[kk * MQ + j], w[kk]))
        ltw[j] = acc
    # N = Lam M^-1 Lam, NL = N L
    var t1 = mat5_zero()
    for i in range(s.q):
        for j in range(s.q):
            var acc = Float32(0.0)
            for kk in range(s.q):
                acc = ad(acc, ml(lam[i * MQ + kk], minv[kk * MQ + j]))
            t1[i * MQ + j] = acc
    var nm = mat5_zero()
    for i in range(s.q):
        for j in range(s.q):
            var acc = Float32(0.0)
            for kk in range(s.q):
                acc = ad(acc, ml(t1[i * MQ + kk], lam[kk * MQ + j]))
            nm[i * MQ + j] = acc
    var lv = matvec5(lam, s.q, v)
    var ltlv = Vec8(0.0)
    for j in range(s.q):
        var acc = Float32(0.0)
        for kk in range(s.q):
            acc = ad(acc, ml(l[kk * MQ + j], lv[kk]))
        ltlv[j] = acc
    var base = 1 + s.k + s.c
    for p in range(s.nom):
        var ent = _omega_entry(s, par, p)
        var i = Int(ent[0])
        var j = Int(ent[1])
        var e = l[i * MQ + i] if ent[2] != Int32(0) else Float32(1.0)
        var nl = Float32(0.0)
        for kk in range(s.q):
            nl = ad(nl, ml(nm[i * MQ + kk], l[kk * MQ + j]))
        var g = ml(Float32(-2.0), ml(e, ml(w[i], ltw[j])))
        g = sb(g, ml(Float32(2.0), ml(e, nl)))
        if ent[2] != Int32(0):
            g = ad(g, Float32(2.0))
        if implicit:
            var im = ad(ml(ltw[j], lv[i]), ml(w[i], ltlv[j]))
            g = ad(g, ml(Float32(2.0), ml(e, im)))
        out[base + p] = g


def nlme_subject_objective(s: Spec, phi: NF, rf: NF, ri: NI, r0: Int, r1: Int, cov: NF, scratch: NF,
                           eta_in: NF, eta_out: NF, out: NF, want_grad: Bool):
    """OFV_i into out[0] and dOFV_i/dphi into out[1 .. 1 + P) (when
    `want_grad`), eta-hat into eta_out[0 .. q). A subject whose parameters or
    objective are not finite writes NaN: the outer line search rejects the
    point."""
    var par = subject_params(s, phi, cov)
    for p in range(OUT_STRIDE):
        out[p] = Float32(0.0)
    if not par.ok:
        out[0] = nan32()
        return
    if s.method == METHOD_FO:
        _subject_fo(s, par, rf, ri, r0, r1, scratch, eta_out, out, want_grad)
        return
    var interaction = s.method == METHOD_FOCEI
    if not interaction:
        if not _f0_pass(s, par, rf, ri, r0, r1, scratch):
            out[0] = nan32()
            return
    var eta0 = Vec8(0.0)
    for a in range(s.q):
        eta0[a] = eta_in[a]
    var eta = inner_search(s, par, eta0, rf, ri, r0, r1, scratch, interaction)
    for a in range(s.q):
        eta_out[a] = eta[a]
    # ---- final pass at eta-hat: second-order jets, scratch, l, dl/deta, M, H, direct z / sigma terms
    var ind = individual(s, par, eta)
    if not ind.ok:
        out[0] = nan32()
        return
    var mc = _modes_c[True](s, ind)
    var md = _modes_d[True](s, ind)
    var l = Float32(0.0)
    var le = Vec8(0.0)
    var m = mat5_zero()
    var h = mat5_zero()
    var dz = InlineArray[Float32, MZF](fill=Float32(0.0))
    var ds = SIMD[DType.float32, 2](0.0)
    for r in range(r0, r1):
        if not _is_obs(ri, r):
            continue
        var fj = obs_jet[True](s, mc, md, rf, ri, r)
        _store_projection(s, ind, fj, scratch, r)
        var base = r * WS_STRIDE
        var f0 = scratch[base + W_F0] if not interaction else fj.v
        var t = obs_terms(s, par, fj.v, f0, rf[r * RF_STRIDE + RF_DV], interaction)
        l = ad(l, t.lj)
        for i in range(s.q):
            var gi = scratch[base + W_FZ + s.zf + i]
            le[i] = ad(le[i], ml(t.a, gi))
            for j in range(s.q):
                var gj = scratch[base + W_FZ + s.zf + j]
                m[i * MQ + j] = ad(m[i * MQ + j], ml(t.w, ml(gi, gj)))
                var hij = ad(ml(t.b, ml(gi, gj)), ml(t.a, scratch[base + W_FEZ + i * MZ + s.zf + j]))
                h[i * MQ + j] = ad(h[i * MQ + j], hij)
        if want_grad:
            for z in range(s.zf):
                var lz = ml(t.a, scratch[base + W_FZ + z])
                if not interaction:
                    var v0z = ml(t.vf, scratch[base + W_F0Z + z])
                    lz = ad(lz, ml(t.cl, v0z))
                dz[z] = ad(dz[z], lz)
            for sgi in range(s.nsig):
                var st = _sig_terms(s, par, t, sgi, interaction)
                ds[sgi] = ad(ds[sgi], st[0])
    var lam_eta = matvec5(par.lam, s.q, eta)
    l = ad(l, dot5(eta, lam_eta, s.q))
    for i in range(s.q):
        le[i] = ad(le[i], ml(Float32(2.0), lam_eta[i]))
        for j in range(s.q):
            m[i * MQ + j] = ad(m[i * MQ + j], par.lam[i * MQ + j])
            h[i * MQ + j] = ad(h[i * MQ + j], ml(Float32(2.0), par.lam[i * MQ + j]))
    var lm = m.copy()
    if not chol5(lm, s.q):
        out[0] = nan32()
        return
    out[0] = ad(ad(l, par.logdet_om), chol_logdet(lm, s.q))
    if not want_grad:
        return
    var minv = chol_inverse(lm, s.q)
    # ---- pass B: the trace terms (log|M|'s derivatives) over the scratch
    var u = Vec8(0.0)
    var tz = InlineArray[Float32, MZF](fill=Float32(0.0))
    var ts = SIMD[DType.float32, 2](0.0)
    for r in range(r0, r1):
        if not _is_obs(ri, r):
            continue
        var base = r * WS_STRIDE
        var f = scratch[base + W_F]
        var f0 = scratch[base + W_F0] if not interaction else f
        var t = obs_terms(s, par, f, f0, rf[r * RF_STRIDE + RF_DV], interaction)
        var g = Vec8(0.0)
        for a in range(s.q):
            g[a] = scratch[base + W_FZ + s.zf + a]
        var mg = matvec5(minv, s.q, g)
        var gmg = dot5(g, mg, s.q)
        for c in range(s.q):
            var acc = ml(t.wf, ml(g[c], gmg))
            var cross = Float32(0.0)
            for a in range(s.q):
                cross = ad(cross, ml(mg[a], scratch[base + W_FEZ + a * MZ + s.zf + c]))
            acc = ad(acc, ml(Float32(2.0), ml(t.w, cross)))
            u[c] = ad(u[c], acc)
        for z in range(s.zf):
            var wz = ml(t.wf, scratch[base + W_FZ + z])
            if not interaction:
                wz = ad(wz, ml(t.cw, ml(t.vf, scratch[base + W_F0Z + z])))
            var cross = Float32(0.0)
            for a in range(s.q):
                cross = ad(cross, ml(mg[a], scratch[base + W_FEZ + a * MZ + z]))
            tz[z] = ad(tz[z], ad(ml(wz, gmg), ml(Float32(2.0), ml(t.w, cross))))
        for sgi in range(s.nsig):
            var st = _sig_terms(s, par, t, sgi, interaction)
            ts[sgi] = ad(ts[sgi], ml(st[2], gmg))
    # ---- v = H^-1 (dl/deta + dlog|M|/deta); H falls back to 2M when not positive definite
    var rhs = Vec8(0.0)
    for a in range(s.q):
        rhs[a] = ad(le[a], u[a])
    var hl = h.copy()
    var v: Vec8
    if chol5(hl, s.q):
        v = chol_solve(hl, s.q, rhs)
    else:
        v = chol_solve(lm, s.q, rhs)
        for a in range(s.q):
            v[a] = ml(Float32(0.5), v[a])
    # ---- pass C: the implicit terms v' d(dl/deta)/dp
    var iz = InlineArray[Float32, MZF](fill=Float32(0.0))
    var isg = SIMD[DType.float32, 2](0.0)
    for r in range(r0, r1):
        if not _is_obs(ri, r):
            continue
        var base = r * WS_STRIDE
        var f = scratch[base + W_F]
        var f0 = scratch[base + W_F0] if not interaction else f
        var t = obs_terms(s, par, f, f0, rf[r * RF_STRIDE + RF_DV], interaction)
        var vg = Float32(0.0)
        for a in range(s.q):
            vg = ad(vg, ml(v[a], scratch[base + W_FZ + s.zf + a]))
        for z in range(s.zf):
            var az = ml(t.b, scratch[base + W_FZ + z])
            if not interaction:
                az = ad(az, ml(t.ca, ml(t.vf, scratch[base + W_F0Z + z])))
            var cross = Float32(0.0)
            for a in range(s.q):
                cross = ad(cross, ml(v[a], scratch[base + W_FEZ + a * MZ + z]))
            iz[z] = ad(iz[z], ad(ml(az, vg), ml(t.a, cross)))
        for sgi in range(s.nsig):
            var st = _sig_terms(s, par, t, sgi, interaction)
            isg[sgi] = ad(isg[sgi], ml(st[1], vg))
    for z in range(s.zf):
        out[1 + z] = sb(ad(dz[z], tz[z]), iz[z])
    _omega_grads(s, par, eta, minv, v, True, out)
    var sbase = 1 + s.k + s.c + s.nom
    for sgi in range(s.nsig):
        out[sbase + sgi] = sb(ad(ds[sgi], ts[sgi]), isg[sgi])


def _subject_fo(s: Spec, par: SubjectParams, rf: NF, ri: NI, r0: Int, r1: Int, scratch: NF,
                eta_out: NF, out: NF, want_grad: Bool):
    """FO: the model linearised at eta = 0 (module note)."""
    for a in range(s.q):
        eta_out[a] = Float32(0.0)
    var ind = individual(s, par, Vec8(0.0))
    if not ind.ok:
        out[0] = nan32()
        return
    var mc = _modes_c[True](s, ind)
    var md = _modes_d[True](s, ind)
    var m0 = mat5_zero()
    var bv = Vec8(0.0)
    var slv = Float32(0.0)
    for r in range(r0, r1):
        if not _is_obs(ri, r):
            continue
        var fj = obs_jet[True](s, mc, md, rf, ri, r)
        _store_projection(s, ind, fj, scratch, r)
        var base = r * WS_STRIDE
        var v0 = resid_var(s, par, fj.v)
        var iv = dv(Float32(1.0), v0)
        var rr = sb(rf[r * RF_STRIDE + RF_DV], fj.v)
        slv = ad(slv, lg(v0))
        for i in range(s.q):
            var gi = scratch[base + W_FZ + s.zf + i]
            bv[i] = ad(bv[i], ml(gi, ml(rr, iv)))
            for j in range(s.q):
                m0[i * MQ + j] = ad(m0[i * MQ + j], ml(iv, ml(gi, scratch[base + W_FZ + s.zf + j])))
    for i in range(s.q):
        for j in range(s.q):
            m0[i * MQ + j] = ad(m0[i * MQ + j], par.lam[i * MQ + j])
    var lm = m0.copy()
    if not chol5(lm, s.q):
        out[0] = nan32()
        return
    var es = chol_solve(lm, s.q, bv)       # eta* = M0^-1 b
    var minv = chol_inverse(lm, s.q)
    var qv = quad5(par.lam, s.q, es)
    var dz = InlineArray[Float32, MZF](fill=Float32(0.0))
    var ds = SIMD[DType.float32, 2](0.0)
    for r in range(r0, r1):
        if not _is_obs(ri, r):
            continue
        var base = r * WS_STRIDE
        var f = scratch[base + W_F]
        var v0 = resid_var(s, par, f)
        var iv = dv(Float32(1.0), v0)
        var iv2 = sqr(iv)
        var vf = _vf(par, f)
        var g = Vec8(0.0)
        for a in range(s.q):
            g[a] = scratch[base + W_FZ + s.zf + a]
        var e = sb(sb(rf[r * RF_STRIDE + RF_DV], f), dot5(g, es, s.q))
        var e2 = sqr(e)
        qv = ad(qv, ml(e2, iv))
        if not want_grad:
            continue
        var mg = matvec5(minv, s.q, g)
        var gmg = dot5(g, mg, s.q)
        for z in range(s.zf):
            var fz = scratch[base + W_FZ + z]
            var gz = Float32(0.0)
            var cross = Float32(0.0)
            for a in range(s.q):
                var feza = scratch[base + W_FEZ + a * MZ + z]
                gz = ad(gz, ml(es[a], feza))
                cross = ad(cross, ml(mg[a], feza))
            var dfz = ad(fz, gz)
            var v0z = ml(vf, fz)
            # -2 e (df/dz + eta*' dg/dz) / V0 - e^2 V0z / V0^2 + V0z / V0 - V0z gMg / V0^2 + 2 g'M^-1 dg/dz / V0
            var x = ml(Float32(-2.0), ml(e, ml(dfz, iv)))
            x = sb(x, ml(e2, ml(v0z, iv2)))
            x = ad(x, ml(v0z, iv))
            x = sb(x, ml(v0z, ml(gmg, iv2)))
            x = ad(x, ml(Float32(2.0), ml(cross, iv)))
            dz[z] = ad(dz[z], x)
        for sgi in range(s.nsig):
            var vs = _sig_vs(s, par, f, sgi)
            var x = sb(ml(vs, iv), ml(e2, ml(vs, iv2)))
            x = sb(x, ml(vs, ml(gmg, iv2)))
            ds[sgi] = ad(ds[sgi], x)
    out[0] = ad(ad(ad(slv, qv), par.logdet_om), chol_logdet(lm, s.q))
    if not want_grad:
        return
    for z in range(s.zf):
        out[1 + z] = dz[z]
    _omega_grads(s, par, es, minv, Vec8(0.0), False, out)
    var sbase = 1 + s.k + s.c + s.nom
    for sgi in range(s.nsig):
        out[sbase + sgi] = ds[sgi]
