# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LAPLACE BY DIRECTIONAL PASSES (lanes laplace-scratch-1, laplace-scratch-2; the product's Laplace). The same objective as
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
from nlme.arith import ml, ad, sb, dv, ex, is_finite32, nan32, CSum, cadd, lg, over32, is_over32
from nlme.layout import (
    MQ, MC, MKX, ERROR_ADDITIVE, ERROR_PROPORTIONAL, ERROR_COMBINED1, ETA_EXPONENTIAL, ETA_PROPORTIONAL,
    RF_DV, RF_STRIDE, OUT_STRIDE, OUT_LO, SP_EXT,
)
from nlme.layout import DG_STRIDE, DG_DATA_SUM  # lane w1120c: the data stage's words (`lap_stage_data`)
from nlme.small_linalg import (
    Mat5, Vec8, mat5_zero, chol5, chol_logdet, chol_solve, chol_inverse, lower_inverse, matvec5, dot5,
)
from nlme.spec import Spec, SubjectParams, subject_params, spec_read, NF, NI
from nlme.subject import _is_obs, _omega_grads
from nlme.hd import NlmeArena, HD, HW, HPtr, hconst, hload, hstore, hadd, hsub, hscale, haddc, hmul, hexp, hrecip, hlog
from nlme.pk import HdDose, HdLayout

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
def lap_spec[X: Bool](sp: NI, fs: NF) -> Spec[KS]:
    """The spec at the passes' width; `X` as nlme/passes.mojo `pas_spec` (the X variant's `f_k` is the dose word)."""
    var s = spec_read[KS, X](sp, fs)
    if sp[unsafe_offset=SP_EXT] == Int32(0):
        s.alag_k = -1
        comptime if X:
            s.f_k = 0
        else:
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
        hstore(x, sd.unsafe_offset(k * HW))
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


# TOMBSTONE: MOJOLEARN_NLME_JETS (replaced on size by Andrew's direction, 2026-12-01) deleted 2026-12-01 by lane
# nlme-passes-1: `lap_inner_eval`, `lap_search` and `lap_stage_search` (the Laplace passes' own copy of the inner search: the search is nlme/passes.mojo's subject stage, the one kernel that holds the gradient algebra's dosing run for every method; same rule, same operations, same eta-hat); code recoverable at a2ac2eb1da.
# Restore: ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NLME_JETS.patch


@always_inline
def lap_pass[A: Int, X: Bool](s: Spec[KS], par: SubjectParams[KS], eta: Vec8, d1: Vec8, d2: Vec8, uk: Int, rf: NF,
                              ri: NI, r0: Int, r1: Int, ar: NlmeArena) -> HD[A]:
    """The subject's data term l_d as a number along this pass's directions (the observations summed in record
    order; word 0 a compensated sum, its low part in word 4 at two directions). NaN in word 0 when the parameters
    are not valid."""
    var acc = hconst[A](Float32(0.0))
    if not lap_seed[A](s, par, eta, d1, d2, uk, ar.jw().unsafe_offset(HdLayout.SEED)):
        acc.w[0] = nan32()
        return acc
    var dose = HdDose[A, X](s.model, ar, rf, ri, r0, r1, s.alag_k, s.f_k)
    var fj = hconst[A](Float32(0.0))
    var c = CSum(Float32(0.0), Float32(0.0))
    for r in range(r0, r1):
        var obs = _is_obs(ri, r)
        dose.record(rf, ri, r, obs, fj)
        if not obs:
            continue
        var lj = lap_resid(s, par, fj, rf[unsafe_offset=r * RF_STRIDE + RF_DV], uk)
        acc = hadd(acc, lj)
        c = cadd(c, lj.w[0])
    acc.w[0] = c.hi
    comptime if A == 2:
        acc.w[4] = c.lo
    comptime if X:
        if not is_finite32(c.hi):
            # lane w802, THE OVERFLOW WORD (nlme/arith.mojo `over32`; the X variant alone): an undefined data term
            # carries its cause, the overflow word for the dosing queue and NaN for every other (so nothing else
            # leaves +infinity here); `lap_stage_mid` hands it on to the subject's objective word
            acc.w[0] = over32() if dose.overflowed() else nan32()
    return acc


@always_inline
def _eta_at(eta: NF, t: Int, q: Int) -> Vec8:
    var e = Vec8(0.0)
    for a in range(q):
        e[a] = eta[unsafe_offset=t * MQ + a]
    return e


# ------------------------------------------------------------------------------------------------ the five stages

@always_inline
def lap_stage_pair[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta: NF, r2: NF, g: Int,
                   ar: NlmeArena):
    """Unit g = t np2 + p: pair pass p of subject t (pairs a <= b in row order) into r2[8 g ..]."""
    var s = lap_spec[X](sp, fs)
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
    var par = subject_params(s, phi, cov.unsafe_offset(t * ncov))
    var res = hconst[2](nan32())
    if par.ok:
        var d1 = Vec8(0.0)
        var d2 = Vec8(0.0)
        d1[a] = Float32(1.0)
        d2[b] = Float32(1.0)
        res = lap_pass[2, X](s, par, _eta_at(eta, t, s.q), d1, d2, -1, rf, ri, Int(off[unsafe_offset=t]), Int(off[unsafe_offset=t + 1]), ar)
    hstore(res, r2.unsafe_offset(g * HW))


@always_inline
def lap_stage_mid[X: Bool](sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int, eta_p: NF, r2: NF, carry: NF, y_out: NF, t: Int):
    """H, the OFV and the carry words of subject t from its pair passes."""
    var s = lap_spec[X](sp, fs)
    var par = subject_params(s, phi, cov.unsafe_offset(t * ncov))
    var y = y_out.unsafe_offset(t * OUT_STRIDE)
    var cw = carry.unsafe_offset(t * CW)
    for p in range(OUT_STRIDE):
        y[unsafe_offset=p] = Float32(0.0)
    for p in range(CW):
        cw[unsafe_offset=p] = Float32(0.0)
    var base = r2.unsafe_offset(t * lap_np2(s.q) * HW)
    if not par.ok or not is_finite32(base[unsafe_offset=0]):
        comptime if X:
            # the first pair pass's data term names the cause (lane w802, the X variant: `lap_pass`)
            y[unsafe_offset=0] = over32() if (par.ok and is_over32(base[unsafe_offset=0])) else nan32()
        else:
            y[unsafe_offset=0] = nan32()
        return
    var eta = _eta_at(eta_p, t, s.q)
    var lam_eta = matvec5(par.lam, s.q, eta)
    var l = cadd(CSum(base[unsafe_offset=0], base[unsafe_offset=4]), dot5(eta, lam_eta, s.q))
    var lm = mat5_zero()
    var idx = 0
    for i in range(s.q):
        for j in range(i, s.q):
            var w = base.unsafe_offset(idx * HW)
            if i == j:
                cw[unsafe_offset=C_LE + i] = ad(w[unsafe_offset=1], ml(Float32(2.0), lam_eta[i]))
            # H/2 = (d2 l_d + 2 Lam) / 2
            var hij = ml(Float32(0.5), ad(w[unsafe_offset=3], ml(Float32(2.0), par.lam[i * MQ + j])))
            lm[i * MQ + j] = hij
            lm[j * MQ + i] = hij
            idx += 1
    for i in range(MQ * MQ):
        cw[unsafe_offset=i] = lm[i]
    if not chol5(lm, s.q):
        y[unsafe_offset=0] = nan32()
        return
    var tot = cadd(cadd(l, par.logdet_om), chol_logdet(lm, s.q))
    y[unsafe_offset=0] = tot.hi
    y[unsafe_offset=OUT_LO] = tot.lo
    cw[unsafe_offset=C_OK] = Float32(1.0)


@always_inline
def _carry_chol(cw: NF, q: Int) -> Mat5:
    """The Cholesky factor of the carried H/2 (factored again by each later stage: the carry holds the matrix)."""
    var lm = mat5_zero()
    for i in range(MQ * MQ):
        lm[i] = cw[unsafe_offset=i]
    _ = chol5(lm, q)
    return lm^


@always_inline
def lap_stage_trace[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta: NF, carry: NF,
                    r3: NF, g: Int, ar: NlmeArena):
    """Unit g = t np3 + c nu + u: the trace pass of subject t along (w_c, w_c, u), w_c row c of L^-1, into
    r3[8 g ..]."""
    var s = lap_spec[X](sp, fs)
    var nu = s.k + s.nsig
    var np3 = s.q * nu
    if np3 == 0:
        return
    var t = g // np3
    var c = (g % np3) // nu
    var uk = g % nu
    var cw = carry.unsafe_offset(t * CW)
    if cw[unsafe_offset=C_OK] == Float32(0.0):
        return
    var par = subject_params(s, phi, cov.unsafe_offset(t * ncov))
    var linv = lower_inverse(_carry_chol(cw, s.q), s.q)
    var w = Vec8(0.0)
    for a in range(s.q):
        w[a] = linv[c * MQ + a]
    var res = lap_pass[3, X](s, par, _eta_at(eta, t, s.q), w, w, uk, rf, ri, Int(off[unsafe_offset=t]), Int(off[unsafe_offset=t + 1]), ar)
    hstore(res, r3.unsafe_offset(g * HW))


@always_inline
def lap_stage_final[X: Bool](sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int, eta_p: NF, carry: NF, r3: NF, y_out: NF, t: Int):
    """dOFV_i / dphi of subject t into y_out[1 ..] from its trace passes (module note, stage 5)."""
    _ = lap_final_v[X](sp, fs, phi, cov, ncov, eta_p, carry, r3, y_out, t, True)


@always_inline
def lap_final_v[X: Bool](sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int, eta_p: NF, carry: NF, r3: NF, y_out: NF, t: Int,
                         write: Bool) -> Vec8:
    """Stage 5's one body (lane w1120c: `lap_stage_final`'s statements, unchanged, under a name that also answers what
    they compute on the way): the implicit direction v = H^-1 (dl/deta + d log|H/2| / deta) of subject t, in the etas'
    own coordinates (zeros for a subject whose mid stage failed); with `write` (the final stage: a constant where it is
    inlined) dOFV_i / dphi into y_out[1 ..]; without it (the data stage, `lap_stage_data`) `y_out` is not touched."""
    var s = lap_spec[X](sp, fs)
    var cw = carry.unsafe_offset(t * CW)
    if cw[unsafe_offset=C_OK] == Float32(0.0):
        return Vec8(0.0)
    comptime ZF = KS + MC
    var par = subject_params(s, phi, cov.unsafe_offset(t * ncov))
    var y = y_out.unsafe_offset(t * OUT_STRIDE)
    var eta = _eta_at(eta_p, t, s.q)
    var lm = _carry_chol(cw, s.q)
    var linv = lower_inverse(lm, s.q)
    var minv = chol_inverse(lm, s.q)
    var nu = s.k + s.nsig
    var base = r3.unsafe_offset(t * s.q * nu * HW)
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
            var a0 = base[unsafe_offset=k * HW + 4]
            dzm = ad(dzm, ml(a0, pkm))
            for c in range(s.q):
                var we = linv[c * MQ + e] if e >= 0 else Float32(0.0)
                var r = base.unsafe_offset((c * nu + k) * HW)
                var dw = ml(dwc, we)
                var x = ad(ml(r[unsafe_offset=7], pkm), ml(Float32(2.0), ml(r[unsafe_offset=5], dw)))
                x = ad(x, ml(a0, ml(dw2, ml(we, we))))
                tzm = ad(tzm, x)
                bm[m * MQ + c] = ad(bm[m * MQ + c], ad(ml(r[unsafe_offset=5], pkm), ml(a0, dw)))
        dz[m] = dzm
        tz[m] = ml(Float32(0.5), tzm)
    # v = H^-1 (dl/deta + d log|H/2| / deta) = (H/2)^-1 rhs / 2; v = sum_c alpha_c w_c with alpha = L' v
    var rhs = Vec8(0.0)
    for a in range(s.q):
        rhs[a] = ad(cw[unsafe_offset=C_LE + a], tz[s.zf + a])
    var v = chol_solve(lm, s.q, rhs)
    for a in range(s.q):
        v[a] = ml(Float32(0.5), v[a])
    var alpha = Vec8(0.0)
    for c in range(s.q):
        var acc = Float32(0.0)
        for a in range(s.q):
            acc = ad(acc, ml(lm[a * MQ + c], v[a]))
        alpha[c] = acc
    if write:
        for z in range(s.zf):
            var iz = Float32(0.0)
            for c in range(s.q):
                iz = ad(iz, ml(alpha[c], bm[z * MQ + c]))
            y[unsafe_offset=1 + z] = sb(ad(dz[z], tz[z]), iz)
        _omega_grads(s, par, eta, minv, v, True, y)
        var sbase = 1 + s.k + s.c + s.nom
        for sg in range(s.nsig):
            var uk = s.k + sg
            var ts = Float32(0.0)
            var isg = Float32(0.0)
            for c in range(s.q):
                var r = base.unsafe_offset((c * nu + uk) * HW)
                ts = ad(ts, r[unsafe_offset=7])
                isg = ad(isg, ml(alpha[c], r[unsafe_offset=5]))
            y[unsafe_offset=sbase + sg] = sb(ad(base[unsafe_offset=uk * HW + 4], ml(Float32(0.5), ts)), isg)
    return v


@always_inline
def ex_p(par: SubjectParams[KS], eta: Vec8, k: Int, e: Int) -> Float32:
    """P_k = exp(log TV_k + eta_e), the value `lap_seed` gives it."""
    return ex(ad(eta[e], par.logtv[k]))


# ------------------------------------------------------------------------------------------------ the data stage

@always_inline
def _lap_psi[A: Int](s: Spec[KS], par: SubjectParams[KS], f: HD[A], y: Float32) -> HD[A]:
    """psi = dl_j / dy_j = 2 (y - f) / V(f) of one observation as a number along the pass's directions (V at f(eta),
    `lap_resid`'s V)."""
    var sda = hconst[A](par.sd_add)
    var sdp = hconst[A](par.sd_prop)
    var v: HD[A]
    if s.error == ERROR_COMBINED1:
        var t = hadd(sda, hmul(sdp, f))
        v = hmul(t, t)
    else:
        v = hadd(hmul(sda, sda), hmul(hmul(sdp, sdp), hmul(f, f)))
    return hscale(hmul(hsub(hconst[A](y), f), hrecip(v)), Float32(2.0))


@always_inline
def lap_stage_data[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta_p: NF, carry: NF,
                            r3: NF, dg: NF, word: Int, minus: Bool, scale: Float32, t: Int, ar: NlmeArena):
    """THE DATA STAGE of subject t under Laplace (lane w1120c; nlme/passes.mojo `pas_stage_data` is the other methods'):
    d OFV_i / d y_j of each of its observations at the point of the evaluation WITH THE GRADIENT that ran just before
    it, into word `word` of the record's diagnostics words (0 for a record that is no observation, NaN for the
    observations of a subject whose evaluation failed); `minus` and `scale` as `pas_stage_data`.

    THE DERIVATIVE. OFV_i = l(eta-hat; y) + log|OMEGA| + log|H/2|, H the exact Hessian of l in eta, eta-hat the
    minimiser of l. With psi_j(eta) = dl / dy_j = 2 (y_j - f_j) / V(f_j), a function of eta through f_j alone,
        the direct term                 psi_j
        the determinant's own term      d log|H/2| / dy_j = tr(H^-1 d2 psi_j / deta2) = 1/2 sum_c D_{w_c}^2 psi_j
                                        ((H/2)^-1 = sum_c w_c w_c', w_c row c of L^-1: the module note's identity with
                                        x = y_j, since dH / dy_j is the Hessian of dl / dy_j)
        the path through eta-hat        -v' d(dl/deta) / dy_j = -D_v psi_j,   v = H^-1 (dl/deta + d log|H/2| / deta),
                                        the final stage's own direction (`lap_final_v`)
        d OFV_i / d y_j = psi_j + 1/2 sum_c D_{w_c}^2 psi_j - D_v psi_j.
    The structural model enters by f_j and its first and second directional derivatives in eta, exact words of the
    two-direction number (D_w^2 f in word 3 with s = t = w; D_v f in word 1); the third derivatives are in v, which the
    evaluation's trace passes made. No derivative is taken that the estimator's own gradient does not take.

    q + 1 runs of the subject's records in this one unit (q along w_c twice, one along v), their sum kept in the
    record's own word DG_DATA_SUM between them: one writer a record.

    CARE: the data run alone launches this. Unsafe memory operations: the record words' offsets, as every stage's."""
    var s = lap_spec[X](sp, fs)
    var r0 = Int(off[unsafe_offset=t])
    var r1 = Int(off[unsafe_offset=t + 1])
    var cw = carry.unsafe_offset(t * CW)
    var par = subject_params(s, phi, cov.unsafe_offset(t * ncov))
    var ok = par.ok and cw[unsafe_offset=C_OK] != Float32(0.0)
    var eta = _eta_at(eta_p, t, s.q)
    var v = Vec8(0.0)
    var linv = mat5_zero()
    if ok:
        v = lap_final_v[X](sp, fs, phi, cov, ncov, eta_p, carry, r3, r3, t, False)
        linv = lower_inverse(_carry_chol(cw, s.q), s.q)
        for a in range(s.q):
            if not is_finite32(v[a]):
                ok = False
    for c in range(s.q + 1):
        if not ok:
            break
        var d1 = Vec8(0.0)
        var d2 = Vec8(0.0)
        if c < s.q:
            for a in range(s.q):
                d1[a] = linv[c * MQ + a]
            d2 = d1
        else:
            d1 = v
        if not lap_seed[2](s, par, eta, d1, d2, -1, ar.jw().unsafe_offset(HdLayout.SEED)):
            ok = False
            break
        var dose = HdDose[2, X](s.model, ar, rf, ri, r0, r1, s.alag_k, s.f_k)
        var fj = hconst[2](Float32(0.0))
        for r in range(r0, r1):
            var obs = _is_obs(ri, r)
            dose.record(rf, ri, r, obs, fj)
            if not obs:
                continue
            var psi = _lap_psi(s, par, fj, rf[unsafe_offset=r * RF_STRIDE + RF_DV])
            var part = ml(Float32(0.5), psi.w[3]) if c < s.q else sb(psi.w[0], psi.w[1])
            var held = r * DG_STRIDE + DG_DATA_SUM
            dg[unsafe_offset=held] = part if c == 0 else ad(dg[unsafe_offset=held], part)
    for r in range(r0, r1):
        var g = Float32(0.0)
        if _is_obs(ri, r):
            g = dg[unsafe_offset=r * DG_STRIDE + DG_DATA_SUM] if ok else nan32()
        var at = r * DG_STRIDE + word
        if minus:
            dg[unsafe_offset=at] = ml(sb(dg[unsafe_offset=at], g), scale)
        else:
            dg[unsafe_offset=at] = g
