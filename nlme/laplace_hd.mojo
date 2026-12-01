# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LAPLACE BY DIRECTIONAL PASSES (lane laplace-scratch-1; the arm -D MOJOLEARN_NLME_FAST_LAPLACE_PASSES). The same objective as
nlme/subject.mojo `nlme_subject_objective[LAPLACE=True]`:

    OFV_i = l(eta-hat) + log|OMEGA| + log|H/2|,   H = the exact Hessian of l in eta at eta-hat,

and its exact outer gradient, computed with NO jet over the structural parameters. Every derivative is a directional
derivative carried by an eight-word number (nlme/hd.mojo), and the work is five small
stages with their state in buffers:

  1 SEARCH (one thread per subject, gradient algebra): eta-hat by the family's inner search (Newton steps on the
    Gauss-Newton matrix, Armijo backtracking), one evaluation site.
  2 PAIR PASSES (one thread per subject and eta pair a <= b, two directions e_a, e_b): the subject's data term
    l_d = sum_j (r_j^2 / V_j + log V_j) as a number; its words are l_d, dl_d/deta_a, dl_d/deta_b and the exact
    d2 l_d / deta_a deta_b.
  3 MID (per subject): H, its Cholesky factor, the OFV. H/2 = L L' goes to the carry words.
  4 TRACE PASSES (one thread per subject, column c of W = L^-T and u: three directions w_c, w_c, u; u a structural
    parameter P_k or a log residual sd): since (H/2)^-1 = sum_c w_c w_c',
        d log|H/2| / dx = tr(H^-1 dH/dx) = 1/2 sum_c D_{w_c}^2 (dl_d/dx),
    and the pass's words hold dl_d/dP_k (word 4), D_w dl_d/dP_k (word 5) and D_w^2 dl_d/dP_k (word 7).
  5 FINAL (per subject): the chain from P_k to the outer parameters (closed forms of P_k = TV_k exp(eta) and its
    kinds), the implicit term through eta-hat, OMEGA's terms (nlme/subject.mojo `_omega_grads`, unchanged).

No pass depends on the number of structural parameters except through its COUNT of passes (q (q + 1) / 2 and
q (k + nsig), run-time numbers), so one kernel per stage serves every width. Each body below is written once and
run by the device kernels and by the host (nlme/laplace_hd_columns.mojo).
"""
from nlme.arith import ml, ad, sb, dv, ex, is_finite32, nan32, CSum, cadd, lg
from nlme.jet import NlmeArena
from nlme.layout import (
    MQ, MC, MKX, ERROR_ADDITIVE, ERROR_PROPORTIONAL, ERROR_COMBINED1, ETA_EXPONENTIAL, ETA_PROPORTIONAL,
    RF_DV, RF_STRIDE, OUT_STRIDE, OUT_LO, SP_EXT,
)
from nlme.small_linalg import (
    Mat5, Vec8, mat5_zero, chol5, chol_logdet, chol_solve, chol_inverse, lower_inverse, matvec5, dot5,
)
from nlme.spec import Spec, SubjectParams, subject_params, spec_read, NF, NI
from nlme.subject import Inner, resid_var, _vf, _is_obs, _omega_grads
from nlme.hd import HD, HW, HPtr, hconst, hload, hstore, hadd, hsub, hscale, haddc, hmul, hexp, hrecip, hlog
from nlme.pk_hd import HdDose, HdLayout

#: every body reads the spec at the widest width (the spec words are the same at every width)
comptime KS = MKX
# THE PASS COUNTS are the fit's own (read from the spec, the same for every subject): q (q + 1) / 2 pair passes and
# q (k + nsig) trace passes a subject, so the launches, the result words and the device workspace are sized by the
# model in front of them, not by the widest one.
#: carry words per subject: H/2 (25), dl/deta (5), ok (1), spare
comptime CW = 32
comptime C_LE = MQ * MQ
comptime C_OK = MQ * MQ + MQ
#: columns of the chain tables: the outer prediction parameters then the etas
comptime ZWX = KS + MC + MQ


@always_inline
def lap_np2(q: Int) -> Int:
    """Pair passes a subject: the eta pairs a <= b."""
    return (q * (q + 1)) // 2


@always_inline
def lap_np3(q: Int, k: Int, nsig: Int) -> Int:
    """Trace passes a subject: a column of W times a third direction (a structural parameter or a log sd)."""
    return q * (k + nsig)


@always_inline
def lap_spec(sp: NI, fs: NF) -> Spec[KS]:
    var s = spec_read[KS](sp, fs)
    if sp[SP_EXT] == Int32(0):
        s.alag_k = -1
        s.f_k = -1
    return s


@always_inline
def lap_seed[A: Int](s: Spec[KS], par: SubjectParams[KS], eta: Vec8, d1: Vec8, d2: Vec8, uk: Int, sd: HPtr) -> Bool:
    """The structural parameters at eta as numbers of this pass, into the seed words: P_k(eta + s d1 + t d2), plus
    u on parameter `uk` (three directions); the gradient algebra carries d / d eta_a in word 1 + a."""
    var ok = True
    for k in range(s.k):
        var e = Int(s.eta_of[k])
        var kind = Int(s.eta_kind[k])
        var x = hconst[A](par.tv[k])
        if e >= 0:
            var he = hconst[A](eta[e])
            comptime if A == 1:
                he.w[1 + e] = Float32(1.0)
            else:
                he.w[1] = d1[e]
                he.w[2] = d2[e]
            if kind == ETA_EXPONENTIAL:
                x = hexp(haddc(he, par.logtv[k]))
            elif kind == ETA_PROPORTIONAL:
                x = hscale(haddc(he, Float32(1.0)), par.tv[k])
            else:
                x = haddc(he, par.tv[k])
        comptime if A == 3:
            if uk == k:
                x.w[4] = Float32(1.0)
        if not (x.w[0] > Float32(0.0)) or not is_finite32(x.w[0]):
            ok = False
        hstore(x, sd + k * HW)
    return ok


@always_inline
def lap_resid[A: Int](s: Spec[KS], par: SubjectParams[KS], f: HD[A], y: Float32, uk: Int) -> HD[A]:
    """One observation's l_j = r^2 / V(f) + log V(f) as a number (V at f(eta): interaction); at three directions u
    may be a log residual sd (uk = k + its phi order)."""
    var sda = hconst[A](par.sd_add)
    var sdp = hconst[A](par.sd_prop)
    comptime if A == 3:
        if uk >= s.k:
            var prop = (s.error == ERROR_PROPORTIONAL) or (s.error != ERROR_ADDITIVE and uk - s.k == 1)
            if prop:
                sdp.w[4] = par.sd_prop
            else:
                sda.w[4] = par.sd_add
    var v: HD[A]
    if s.error == ERROR_COMBINED1:
        var t = hadd(sda, hmul(sdp, f))
        v = hmul(t, t)
    else:
        v = hadd(hmul(sda, sda), hmul(hmul(sdp, sdp), hmul(f, f)))
    var rr = hsub(hconst[A](y), f)
    return hadd(hmul(hmul(rr, rr), hrecip(v)), hlog(v))


@always_inline
def lap_inner_eval(s: Spec[KS], par: SubjectParams[KS], eta: Vec8, rf: NF, ri: NI, r0: Int, r1: Int,
                   ar: NlmeArena) -> Inner:
    """l(eta), dl/deta and the Gauss-Newton matrix M at eta (nlme/subject.mojo `_inner_eval_called` with
    interaction), from one pass of the gradient algebra."""
    var res = Inner(Vec8(0.0), mat5_zero(), Float32(0.0), True)
    if not lap_seed[1](s, par, eta, Vec8(0.0), Vec8(0.0), -1, ar.jw() + HdLayout.SEED):
        res.ok = False
        res.l = nan32()
        return res^
    var dose = HdDose[1](s.model, ar, rf, ri, r0, r1, s.alag_k, s.f_k)
    var fj = hconst[1](Float32(0.0))
    for r in range(r0, r1):
        var obs = _is_obs(ri, r)
        dose.record(rf, ri, r, obs, fj)
        if not obs:
            continue
        var f = fj.w[0]
        var rr = sb(rf[r * RF_STRIDE + RF_DV], f)
        var v = resid_var(s, par, f)
        var iv = dv(Float32(1.0), v)
        var vf = _vf(s, par, f)
        var r2iv = ml(ml(rr, rr), iv)
        res.l = ad(res.l, ad(r2iv, lg(v)))
        var a = ad(ml(Float32(-2.0), ml(rr, iv)), ml(sb(iv, ml(r2iv, iv)), vf))
        var w = ad(iv, ml(Float32(0.5), ml(ml(vf, vf), ml(iv, iv))))
        for i in range(s.q):
            res.g[i] = ad(res.g[i], ml(a, fj.w[1 + i]))
            for j in range(s.q):
                res.m[i * MQ + j] = ad(res.m[i * MQ + j], ml(w, ml(fj.w[1 + i], fj.w[1 + j])))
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
def lap_search(s: Spec[KS], par: SubjectParams[KS], eta0: Vec8, rf: NF, ri: NI, r0: Int, r1: Int,
               ar: NlmeArena) -> Vec8:
    """eta-hat: nlme/subject.mojo `inner_search`'s rule (Newton steps on 2 M, each backtracked until l decreases,
    at most `maxinner` steps, a start that is not finite or not evaluable restarts at 0), written as ONE loop
    around ONE evaluation site so the dosing pass is compiled once."""
    var eta = eta0
    for a in range(s.q):
        if not is_finite32(eta[a]):
            eta = Vec8(0.0)
            break
    var trial = eta
    var mode = 0          # 0: the start, 1: the restart at 0, 2: a line-search trial
    var cur = Inner(Vec8(0.0), mat5_zero(), Float32(0.0), True)
    var step = Vec8(0.0)
    var slope = Float32(0.0)
    var biggest = Float32(0.0)
    var t = Float32(1.0)
    var steps = 0
    var halvings = 0
    while True:  # driver-loop: over one subject's inner evaluations (bounded: 2 + maxinner x 30)
        var nxt = lap_inner_eval(s, par, trial, rf, ri, r0, r1, ar)
        if mode == 0:
            if not nxt.ok:
                trial = Vec8(0.0)
                mode = 1
                continue
            eta = trial
            cur = nxt^
        elif mode == 1:
            eta = Vec8(0.0)
            if not nxt.ok:
                break
            cur = nxt^
        else:
            if nxt.ok and nxt.l <= ad(cur.l, ml(Float32(1.0e-4), ml(t, slope))):
                eta = trial
                cur = nxt^
                steps += 1
                if biggest < s.inner_tol:
                    break
            else:
                t = ml(t, Float32(0.5))
                halvings += 1
                if halvings == 30:
                    break
                for a in range(s.q):
                    trial[a] = ad(eta[a], ml(t, step[a]))
                continue
        # a new Newton step from `cur`
        if steps >= s.maxinner:
            break
        var lm = cur.m.copy()
        if not chol5(lm, s.q):
            break
        step = chol_solve(lm, s.q, cur.g)
        biggest = Float32(0.0)
        for a in range(s.q):
            step[a] = ml(Float32(-0.5), step[a])
            biggest = max(biggest, abs(step[a]))
        slope = dot5(cur.g, step, s.q)
        t = Float32(1.0)
        halvings = 0
        trial = Vec8(0.0)
        for a in range(s.q):
            trial[a] = ad(eta[a], step[a])
        mode = 2
    return eta


@always_inline
def lap_pass[A: Int](s: Spec[KS], par: SubjectParams[KS], eta: Vec8, d1: Vec8, d2: Vec8, uk: Int, rf: NF, ri: NI,
                     r0: Int, r1: Int, ar: NlmeArena) -> HD[A]:
    """The subject's data term l_d as a number along this pass's directions (the observations summed in record
    order; word 0 a compensated sum, its low part in word 4 at two directions). NaN in word 0 when the parameters
    are not valid."""
    var acc = hconst[A](Float32(0.0))
    if not lap_seed[A](s, par, eta, d1, d2, uk, ar.jw() + HdLayout.SEED):
        acc.w[0] = nan32()
        return acc
    var dose = HdDose[A](s.model, ar, rf, ri, r0, r1, s.alag_k, s.f_k)
    var fj = hconst[A](Float32(0.0))
    var c = CSum(Float32(0.0), Float32(0.0))
    for r in range(r0, r1):
        var obs = _is_obs(ri, r)
        dose.record(rf, ri, r, obs, fj)
        if not obs:
            continue
        var lj = lap_resid(s, par, fj, rf[r * RF_STRIDE + RF_DV], uk)
        acc = hadd(acc, lj)
        c = cadd(c, lj.w[0])
    acc.w[0] = c.hi
    comptime if A == 2:
        acc.w[4] = c.lo
    return acc


@always_inline
def _eta_at(eta: NF, t: Int, q: Int) -> Vec8:
    var e = Vec8(0.0)
    for a in range(q):
        e[a] = eta[t * MQ + a]
    return e


# ------------------------------------------------------------------------------------------------ the five stages

@always_inline
def lap_stage_search(sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta_in: NF, eta_out: NF,
                     t: Int, ar: NlmeArena):
    var s = lap_spec(sp, fs)
    var par = subject_params(s, phi, cov + t * ncov)
    var eta = Vec8(0.0)
    if par.ok:
        eta = lap_search(s, par, _eta_at(eta_in, t, s.q), rf, ri, Int(off[t]), Int(off[t + 1]), ar)
    for a in range(MQ):
        eta_out[t * MQ + a] = eta[a]


@always_inline
def lap_stage_pair(sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta: NF, r2: NF, g: Int,
                   ar: NlmeArena):
    """Unit g = t np2 + p: pair pass p of subject t (pairs a <= b in row order) into r2[8 g ..]."""
    var s = lap_spec(sp, fs)
    var np2 = lap_np2(s.q)
    if np2 == 0:
        return
    var t = g // np2
    var p = g % np2
    var a = 0
    var b = 0
    var idx = 0
    for i in range(s.q):
        for j in range(i, s.q):
            if idx == p:
                a = i
                b = j
            idx += 1
    var par = subject_params(s, phi, cov + t * ncov)
    var res = hconst[2](nan32())
    if par.ok:
        var d1 = Vec8(0.0)
        var d2 = Vec8(0.0)
        d1[a] = Float32(1.0)
        d2[b] = Float32(1.0)
        res = lap_pass[2](s, par, _eta_at(eta, t, s.q), d1, d2, -1, rf, ri, Int(off[t]), Int(off[t + 1]), ar)
    hstore(res, r2 + g * HW)


@always_inline
def lap_stage_mid(sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int, eta_p: NF, r2: NF, carry: NF, y_out: NF, t: Int):
    """H, the OFV and the carry words of subject t from its pair passes."""
    var s = lap_spec(sp, fs)
    var par = subject_params(s, phi, cov + t * ncov)
    var y = y_out + t * OUT_STRIDE
    var cw = carry + t * CW
    for p in range(OUT_STRIDE):
        y[p] = Float32(0.0)
    for p in range(CW):
        cw[p] = Float32(0.0)
    var base = r2 + t * lap_np2(s.q) * HW
    if not par.ok or not is_finite32(base[0]):
        y[0] = nan32()
        return
    var eta = _eta_at(eta_p, t, s.q)
    var lam_eta = matvec5(par.lam, s.q, eta)
    var l = cadd(CSum(base[0], base[4]), dot5(eta, lam_eta, s.q))
    var lm = mat5_zero()
    var idx = 0
    for i in range(s.q):
        for j in range(i, s.q):
            var w = base + idx * HW
            if i == j:
                cw[C_LE + i] = ad(w[1], ml(Float32(2.0), lam_eta[i]))
            # H/2 = (d2 l_d + 2 Lam) / 2
            var hij = ml(Float32(0.5), ad(w[3], ml(Float32(2.0), par.lam[i * MQ + j])))
            lm[i * MQ + j] = hij
            lm[j * MQ + i] = hij
            idx += 1
    for i in range(MQ * MQ):
        cw[i] = lm[i]
    if not chol5(lm, s.q):
        y[0] = nan32()
        return
    var tot = cadd(cadd(l, par.logdet_om), chol_logdet(lm, s.q))
    y[0] = tot.hi
    y[OUT_LO] = tot.lo
    cw[C_OK] = Float32(1.0)


@always_inline
def _carry_chol(cw: NF, q: Int) -> Mat5:
    """The Cholesky factor of the carried H/2 (factored again by each later stage: the carry holds the matrix)."""
    var lm = mat5_zero()
    for i in range(MQ * MQ):
        lm[i] = cw[i]
    _ = chol5(lm, q)
    return lm^


@always_inline
def lap_stage_trace(sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta: NF, carry: NF,
                    r3: NF, g: Int, ar: NlmeArena):
    """Unit g = t np3 + c nu + u: the trace pass of subject t along (w_c, w_c, u), w_c row c of L^-1, into
    r3[8 g ..]."""
    var s = lap_spec(sp, fs)
    var nu = s.k + s.nsig
    var np3 = s.q * nu
    if np3 == 0:
        return
    var t = g // np3
    var c = (g % np3) // nu
    var uk = g % nu
    var cw = carry + t * CW
    if cw[C_OK] == Float32(0.0):
        return
    var par = subject_params(s, phi, cov + t * ncov)
    var linv = lower_inverse(_carry_chol(cw, s.q), s.q)
    var w = Vec8(0.0)
    for a in range(s.q):
        w[a] = linv[c * MQ + a]
    var res = lap_pass[3](s, par, _eta_at(eta, t, s.q), w, w, uk, rf, ri, Int(off[t]), Int(off[t + 1]), ar)
    hstore(res, r3 + g * HW)


@always_inline
def lap_stage_final(sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int, eta_p: NF, carry: NF, r3: NF, y_out: NF, t: Int):
    """dOFV_i / dphi of subject t into y_out[1 ..] from its trace passes (module note, stage 5)."""
    var s = lap_spec(sp, fs)
    var cw = carry + t * CW
    if cw[C_OK] == Float32(0.0):
        return
    comptime ZF = KS + MC
    var par = subject_params(s, phi, cov + t * ncov)
    var y = y_out + t * OUT_STRIDE
    var eta = _eta_at(eta_p, t, s.q)
    var lm = _carry_chol(cw, s.q)
    var linv = lower_inverse(lm, s.q)
    var minv = chol_inverse(lm, s.q)
    var nu = s.k + s.nsig
    var base = r3 + t * s.q * nu * HW
    var nz = s.zf + s.q
    var dz = Array[Float32, ZWX](fill=Float32(0.0))
    var tz = Array[Float32, ZWX](fill=Float32(0.0))
    var bm = Array[Float32, ZWX * MQ](fill=Float32(0.0))
    for m in range(nz):
        var dzm = Float32(0.0)
        var tzm = Float32(0.0)
        for k in range(s.k):
            var e = Int(s.eta_of[k])
            var kind = Int(s.eta_kind[k])
            var tv = par.tv[k]
            # dP_k/dx_m and its directional derivatives along w (w_e: w's entry at P_k's own eta)
            var pkm = Float32(0.0)
            var dwc = Float32(0.0)    # D_w P_k,m = dwc w_e
            var dw2 = Float32(0.0)    # D_w^2 P_k,m = dw2 w_e^2
            if e >= 0 and kind == ETA_EXPONENTIAL:
                var pv = ex_p(par, eta, k, e)
                if m < s.zf:
                    pkm = ml(pv, par.dlogtv[k * ZF + m])
                elif m - s.zf == e:
                    pkm = pv
                dwc = pkm
                dw2 = pkm
            elif e >= 0 and kind == ETA_PROPORTIONAL:
                if m < s.zf:
                    dwc = ml(tv, par.dlogtv[k * ZF + m])
                    pkm = ml(ad(eta[e], Float32(1.0)), dwc)
                elif m - s.zf == e:
                    pkm = tv
            else:
                if m < s.zf:
                    pkm = ml(tv, par.dlogtv[k * ZF + m])
                elif e >= 0 and m - s.zf == e:
                    pkm = Float32(1.0)
            var a0 = base[k * HW + 4]
            dzm = ad(dzm, ml(a0, pkm))
            for c in range(s.q):
                var we = linv[c * MQ + e] if e >= 0 else Float32(0.0)
                var r = base + (c * nu + k) * HW
                var dw = ml(dwc, we)
                var x = ad(ml(r[7], pkm), ml(Float32(2.0), ml(r[5], dw)))
                x = ad(x, ml(a0, ml(dw2, ml(we, we))))
                tzm = ad(tzm, x)
                bm[m * MQ + c] = ad(bm[m * MQ + c], ad(ml(r[5], pkm), ml(a0, dw)))
        dz[m] = dzm
        tz[m] = ml(Float32(0.5), tzm)
    # v = H^-1 (dl/deta + d log|H/2| / deta) = (H/2)^-1 rhs / 2; v = sum_c alpha_c w_c with alpha = L' v
    var rhs = Vec8(0.0)
    for a in range(s.q):
        rhs[a] = ad(cw[C_LE + a], tz[s.zf + a])
    var v = chol_solve(lm, s.q, rhs)
    for a in range(s.q):
        v[a] = ml(Float32(0.5), v[a])
    var alpha = Vec8(0.0)
    for c in range(s.q):
        var acc = Float32(0.0)
        for a in range(s.q):
            acc = ad(acc, ml(lm[a * MQ + c], v[a]))
        alpha[c] = acc
    for z in range(s.zf):
        var iz = Float32(0.0)
        for c in range(s.q):
            iz = ad(iz, ml(alpha[c], bm[z * MQ + c]))
        y[1 + z] = sb(ad(dz[z], tz[z]), iz)
    _omega_grads(s, par, eta, minv, v, True, y)
    var sbase = 1 + s.k + s.c + s.nom
    for sg in range(s.nsig):
        var uk = s.k + sg
        var ts = Float32(0.0)
        var isg = Float32(0.0)
        for c in range(s.q):
            var r = base + (c * nu + uk) * HW
            ts = ad(ts, r[7])
            isg = ad(isg, ml(alpha[c], r[5]))
        y[sbase + sg] = sb(ad(base[uk * HW + 4], ml(Float32(0.5), ts)), isg)


@always_inline
def ex_p(par: SubjectParams[KS], eta: Vec8, k: Int, e: Int) -> Float32:
    """P_k = exp(log TV_k + eta_e), the value `lap_seed` gives it."""
    return ex(ad(eta[e], par.logtv[k]))
