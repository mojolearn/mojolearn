# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FO, FOCE AND FOCEI BY DIRECTIONAL PASSES (lane nlme-passes-1; the product's form since 2026-12-01: it replaced the
second-order jets over the structural parameters, docs/TOMBSTONES.md MOJOLEARN_NLME_JETS). The objectives of nlme/subject.mojo (its module note has the notation) and their
exact outer gradients, the diagnostics, the EBV variances and the simulation, computed with NO jet over the
structural parameters: every derivative is a directional derivative carried by an eight-word number (nlme/hd.mojo)
through the one catalogue of nlme/pk.mojo, so each body below is ONE size at every width (MK, MK3, MKX).

THREE STAGES per objective evaluation, their state in buffers:

  1 SUBJECT (one thread per subject, the gradient algebra: value and d / d eta_a). One state machine around ONE
    evaluation site (`pas_eval`): FOCE's population pass f(0) and df(0)/dlogTV into the per-record words; the inner
    search for eta-hat (nlme/subject.mojo `inner_search`'s rule, the Laplace passes' search); FO's two passes at
    eta = 0. It leaves eta-hat, the OFV (l + log|OMEGA| + log|M|, compensated) and the carry words: M, dl/deta, FO's
    eta*. An evaluation without the gradient is this stage alone.
  2 PASSES (one thread per subject and pass; numbers with one direction s and three directions t_i, HD[4]). With
    M = L L' and w_c the rows of L^-1 (M^-1 = sum_c w_c w_c'), pass (c, group) runs the subject's records once along
    s = w_c and three t from the list [log TV_0 .. log TV_k-1, w_0 .. w_q-1]. Each observation gives f, D_s f,
    D_t f and the exact D_s D_t f, and the pass sums, with the scalar terms of nlme/subject.mojo `obs_terms`:
        D_t l, D_s D_t l                      (the direct term and the implicit term's cross derivative)
        Y_t = D_t sum_j w_j (D_s f_j)^2       (so that d log|M| / dt = sum_c Y_t(c))
    and, in the first group of each c, the same three sums for each log residual sd (closed forms of f and D_s f).
    A direction log TV_k moves P_k at eta-hat and, for FOCE, the population prediction's P_k too (its stored
    df(0)/dlogTV_k), so the chain to the outer parameters is one product with d log TV / dz.
  3 FINAL (per subject): W' H W from the D_s D_t l of the w directions (H the exact Hessian of l in eta), the
    implicit-function direction alpha = (W' H W)^-1 W' (dl/deta + d log|M| / deta) by the rule of
    nlme/subject.mojo (Cholesky, else pivoted LU, else 2 M), then
        dOFV / dlog TV_k = D_k l + sum_c Y_k(c) - sum_c alpha_c D_{w_c} D_k l,
    OMEGA's terms by nlme/subject.mojo `_omega_grads` (unchanged) and the residual sds' the same way.

FO linearises at eta = 0: its "search" is one evaluation there, eta* = M0^-1 b, and a second pass for
sum e^2 / V + log V with e = y - f - g' eta*; its passes are s = w_c (the trace) and one more s = eta* (the direct
term), t over log TV only; it has no implicit term.

PASS COUNTS are the fit's own: q ceil((k + q) / 3) a subject (FO: (q + 1) ceil(k / 3)).

The same SUBJECT stage serves the diagnostics (PRED, IPRED, IWRES, CWRES; the posthoc search first), the EBV
variances and the Laplace passes' search (nlme/laplace_hd.mojo): one kernel holds the gradient
algebra's dosing run once. The simulation is the value-only number (HD[0]).
"""
from nlme.arith import ml, ad, sb, dv, ex, lg, sq, sqr, is_finite32, nan32, CSum, cadd, over32, is_over32
from nlme.hd import NlmeArena
from nlme.layout import (
    MQ, MC, MKX, METHOD_FO, METHOD_FOCE, METHOD_FOCEI, METHOD_LAPLACE, ETA_EXPONENTIAL, ETA_PROPORTIONAL,
    RF_DV, RF_STRIDE, OUT_STRIDE, OUT_LO, SP_EXT, DG_PRED, DG_IPRED, DG_IWRES, DG_CWRES, DG_STRIDE, ST_STRIDE,
)
from nlme.small_linalg import (
    Mat5, Vec8, mat5_zero, chol5, chol_logdet, chol_solve, chol_inverse, lower_inverse, matvec5, dot5, quad5,
    lu_solve5,
)
from nlme.spec import Spec, SubjectParams, subject_params, spec_read, NF, NI
from nlme.subject import Inner, resid_var, _vf, _is_obs, _omega_entry, _omega_grads, obs_terms, _sig_terms, _sig_vs
from nlme.diagnostics import nlme_normal
from nlme.hd import HD, HW, HPtr, hconst, hstore, hadd, haddc, hmul, hexp
from nlme.pk import HdDose, HdLayout

#: every body reads the spec at the widest width (the spec words are the same at every width)
comptime KS = MKX
comptime ZF = KS + MC

# ---- per-record words (the backend's per-record scratch at this stride)
comptime PRS = 16
comptime R_F0 = 0        # FOCE: f at eta = 0
comptime R_F0K = 1       # KS words: df(0) / dlog TV_k
comptime R_CW = 9        # CWRES: 1 + q words (b, then U's columns)

# ---- carry words per subject
comptime PCW = 40
comptime C_M = 0         # MQ x MQ: M (FO: M0)
comptime C_LE = 25       # MQ: dl/deta at eta-hat
comptime C_OK = 30
comptime C_ES = 31       # MQ: FO's eta*

# ---- result words of one pass
comptime PW = 24
comptime P_L = 0         # l (hi, lo)
comptime P_DS = 2        # D_s l
comptime P_DT = 3        # 3: D_t l
comptime P_DST = 6       # 3: D_s D_t l
comptime P_X = 9         # sum w (D_s f)^2
comptime P_Y = 10        # 3: D_t of it
comptime P_SD = 13       # 2: d l / dlog sd
comptime P_SDS = 15      # 2: D_s of it
comptime P_SY = 17       # 2: d / dlog sd of sum w (D_s f)^2

# ---- evaluation modes of the subject stage's one site
comptime EV_INT = 0      # V at f(eta): FOCEI, Laplace, the posthoc search
comptime EV_FOCE = 1     # V at the stored f(0)
comptime EV_FO = 2       # FO's first pass (eta = 0, V at f)
comptime EV_FO2 = 3      # FO's second pass: l = sum e^2 / V + log V, e = y - f - g' eta*
comptime EV_F0 = 4       # FOCE's population pass: lanes d / dlog TV_{k0 + i}, stored per record
comptime EV_PRED = 5     # the values at every row into the PRED words
comptime EV_IPRED = 6    # every row at eta-hat: IPRED, IWRES, the CWRES inputs

# ---- tasks of the subject stage
comptime TASK_OBJ = 0
comptime TASK_DIAG = 1
comptime TASK_EBV = 2

# ---- phases of its state machine
comptime PH_DONE = 0
comptime PH_F0 = 1
comptime PH_START = 2
comptime PH_RESTART = 3
comptime PH_TRIAL = 4
comptime PH_FO1 = 5
comptime PH_FO2 = 6
comptime PH_PRED = 7
comptime PH_IPRED = 8
comptime PH_ONE = 9
comptime PH_POLISH = 10
#: Newton steps on the gradient after the line search ends (see `pas_stage_subject`)
comptime POLISH = 3


@always_inline
def pas_spec[X: Bool](sp: NI, fs: NF) -> Spec[KS]:
    """The spec at the passes' width. `X` (lane w802; nlme/pk.mojo `HdWords`): the X variant's `f_k` is the dose
    word of F1, R1 and D1 (nlme/spec.mojo `spec_read`), 0 for none."""
    var s = spec_read[KS, X](sp, fs)
    if sp[unsafe_offset=SP_EXT] == Int32(0):
        s.alag_k = -1
        comptime if X:
            s.f_k = 0
        else:
            s.f_k = -1
    return s


@always_inline
def pas_nt(method: Int, q: Int, k: Int) -> Int:
    """The t directions of a pass list: log TV_k, then (FOCE, FOCEI) the w directions."""
    return k if method == METHOD_FO else k + q


@always_inline
def pas_ng(method: Int, q: Int, k: Int) -> Int:
    """Passes per s direction: three t a pass."""
    return (pas_nt(method, q, k) + 2) // 3


@always_inline
def pas_np(method: Int, q: Int, k: Int) -> Int:
    """Passes a subject (module note)."""
    if q == 0:
        return 0
    return (q + 1 if method == METHOD_FO else q) * pas_ng(method, q, k)


@always_inline
def _eta_at(eta: NF, t: Int, q: Int) -> Vec8:
    var e = Vec8(0.0)
    for a in range(q):
        e[a] = eta[unsafe_offset=t * MQ + a]
    return e


@always_inline
def _seed_param[A: Int, //](kind: Int, he: HD[A], lt: HD[A], tv: Float32) -> HD[A]:
    """P_k of a parameter with a random effect, as a number, from its eta's number `he` and its log TV's `lt`, by the
    effect's form; `tv` is TV's own value (one body of `pas_seed` and of the first-order tangent's seeds)."""
    if kind == ETA_EXPONENTIAL:
        return hexp(hadd(he, lt))
    var tvn = hexp(lt)
    tvn.w[0] = tv
    if kind == ETA_PROPORTIONAL:
        return hmul(tvn, haddc(he, Float32(1.0)))
    return hadd(tvn, he)


@always_inline
def pas_seed[K: Int, //, A: Int](s: Spec[K], par: SubjectParams[K], eta: Vec8, lane_eta: Bool, k0: Int, d1: Vec8,
                                 te0: Vec8, te1: Vec8, te2: Vec8, tk0: Int, tk1: Int, tk2: Int, sd: HPtr,
                                 punit: Bool, sk: Int) -> Bool:
    """The structural parameters as numbers of this pass, into the seed words: P_k from log TV_k and its eta, each
    carrying the pass's directions. A = 1: lane 1 + a is d / d eta_a (`lane_eta`), else lane 1 + i is
    d / dlog TV_{k0 + i}. A = 4: s moves eta along d1; t_i moves eta along te_i or log TV_{tk_i}. `punit` (SAEM's
    derivatives, nlme/saem.mojo): the directions are units on the parameters themselves instead: lane 1 + i is
    d / dP_{k0 + i}; at A = 4 s is P_sk and t_i is P_{tk_i}."""
    var ok = True
    for k in range(s.k):
        var e = Int(s.eta_of[k])
        var kind = Int(s.eta_kind[k])
        var lt = hconst[A](par.logtv[k])
        comptime if A == 1:
            if not lane_eta and not punit and k >= k0 and k - k0 < 7:
                lt.w[1 + k - k0] = Float32(1.0)
        comptime if A == 4:
            if not punit:
                if tk0 == k:
                    lt.w[2] = Float32(1.0)
                if tk1 == k:
                    lt.w[4] = Float32(1.0)
                if tk2 == k:
                    lt.w[6] = Float32(1.0)
        var x: HD[A]
        if e >= 0:
            var he = hconst[A](eta[e])
            comptime if A == 1:
                if lane_eta:
                    he.w[1 + e] = Float32(1.0)
            comptime if A == 4:
                he.w[1] = d1[e]
                he.w[2] = te0[e]
                he.w[4] = te1[e]
                he.w[6] = te2[e]
            x = _seed_param(kind, he, lt, par.tv[k])
        else:
            x = hexp(lt)
            x.w[0] = par.tv[k]
        if punit:
            comptime if A == 1:
                if k >= k0 and k - k0 < 7:
                    x.w[1 + k - k0] = Float32(1.0)
            comptime if A == 4:
                if sk == k:
                    x.w[1] = Float32(1.0)
                if tk0 == k:
                    x.w[2] = Float32(1.0)
                if tk1 == k:
                    x.w[4] = Float32(1.0)
                if tk2 == k:
                    x.w[6] = Float32(1.0)
        if not (x.w[0] > Float32(0.0)) or not is_finite32(x.w[0]):
            ok = False
        hstore(x, sd.unsafe_offset(k * HW))
    return ok


@always_inline
def pas_data[K: Int, //, X: Bool](s: Spec[K], par: SubjectParams[K], eta: Vec8, rf: NF, ri: NI, r0: Int, r1: Int,
                                  ar: NlmeArena, want_resid: Bool, mut rs: SIMD[DType.float32, 2]) -> Float32:
    """nlme/saem.mojo `saem_data` (and, `want_resid`, `saem_resid` into `rs`) over the value-only number:
    D(eta) = sum_j (r_j^2 / V_j + log V_j); NaN where the model is not defined. `X`: the pass's variant
    (nlme/pk.mojo `HdWords`; `s` read by `spec_read[K, X]`)."""
    var z8 = Vec8(0.0)
    rs = SIMD[DType.float32, 2](0.0)
    if not pas_seed[0](s, par, eta, False, 0, z8, z8, z8, z8, -1, -1, -1, ar.jw().unsafe_offset(HdLayout.SEED), False, -1):
        rs[0] = nan32()
        rs[1] = nan32()
        return nan32()
    var dose = HdDose[0, X](s.model, ar, rf, ri, r0, r1, s.alag_k, s.f_k)
    var fj = hconst[0](Float32(0.0))
    var l = Float32(0.0)
    for r in range(r0, r1):
        var obs = _is_obs(ri, r)
        dose.record(rf, ri, r, obs, fj)
        if not obs:
            continue
        var f = fj.w[0]
        var rr = sb(rf[unsafe_offset=r * RF_STRIDE + RF_DV], f)
        if want_resid:
            rs[0] = ad(rs[0], sqr(rr))
            rs[1] = ad(rs[1], sqr(dv(rr, f)))
        else:
            var v = resid_var(s, par, f)
            l = ad(l, ad(dv(sqr(rr), v), lg(v)))
    comptime if X:
        if want_resid:
            # lane w802, THE OVERFLOW WORD (nlme/arith.mojo `over32`; the X variant alone: an X False fit's queues
            # are the data's, refused at admission): SAEM's residual sums of a subject whose dosing queue
            # overflowed, once per call of the sums (their caller's own word: nlme/saem_driver.mojo `_check_stats`)
            if dose.overflowed():
                rs[0] = over32()
                rs[1] = over32()
    if not is_finite32(l):
        return nan32()
    return l


@always_inline
def pas_fail[X: Bool](l: Float32) -> Float32:
    """A failed subject's objective word from its failed evaluation's l (lane w802). The X variant: the overflow
    word where the evaluation failed by the dosing queue (`pas_eval` puts it in l), NaN for every other cause.
    X False: NaN, the one store it was before the lane (its l is not read)."""
    comptime if X:
        return over32() if is_over32(l) else nan32()
    else:
        return nan32()


@always_inline
def pas_eval[X: Bool](s: Spec[KS], par: SubjectParams[KS], eta: Vec8, mode: Int, k0: Int, es: Vec8,
                      residuals: Bool, rf: NF, ri: NI, r0: Int, r1: Int, rec: NF, dg: NF, ar: NlmeArena,
                      mut lsum: CSum) -> Inner:
    """The subject stage's one pass of the gradient algebra over the records, by `mode` (EV_*): l, dl/deta and the
    matrix M at `eta` (nlme/subject.mojo `inner_eval`), l also as a compensated sum in `lsum`; or the per-record
    words of the population pass, of PRED, of IPRED and the residuals."""
    var res = Inner(Vec8(0.0), mat5_zero(), Float32(0.0), True)
    lsum = CSum(Float32(0.0), Float32(0.0))
    var every = mode == EV_PRED or mode == EV_IPRED
    var z8 = Vec8(0.0)
    if not pas_seed[1](s, par, eta, mode != EV_F0, k0, z8, z8, z8, z8, -1, -1, -1, ar.jw().unsafe_offset(HdLayout.SEED), False, -1):
        res.ok = False
        res.l = nan32()
        if every:
            for r in range(r0, r1):
                if mode == EV_PRED:
                    dg[unsafe_offset=r * DG_STRIDE + DG_PRED] = nan32()
                else:
                    dg[unsafe_offset=r * DG_STRIDE + DG_IPRED] = nan32()
                    dg[unsafe_offset=r * DG_STRIDE + DG_IWRES] = nan32()
                    dg[unsafe_offset=r * DG_STRIDE + DG_CWRES] = nan32()
        return res^
    var interaction = s.method == METHOD_FOCEI or s.method == METHOD_LAPLACE
    var dose = HdDose[1, X](s.model, ar, rf, ri, r0, r1, s.alag_k, s.f_k, every)
    var fj = hconst[1](Float32(0.0))
    for r in range(r0, r1):
        var obs = _is_obs(ri, r)
        dose.record(rf, ri, r, obs or every, fj)
        var f = fj.w[0]
        if mode == EV_PRED:
            dg[unsafe_offset=r * DG_STRIDE + DG_PRED] = f
            continue
        if mode == EV_IPRED:
            dg[unsafe_offset=r * DG_STRIDE + DG_IPRED] = f
            dg[unsafe_offset=r * DG_STRIDE + DG_IWRES] = nan32()
            dg[unsafe_offset=r * DG_STRIDE + DG_CWRES] = nan32()
            if not residuals or not obs:
                continue
            var y = rf[unsafe_offset=r * RF_STRIDE + RF_DV]
            dg[unsafe_offset=r * DG_STRIDE + DG_IWRES] = dv(sb(y, f), sq(resid_var(s, par, f)))
            # CWRES inputs into the record's words: b = (y - E) / sd, U = G L / sd
            var vc = resid_var(s, par, f) if interaction else resid_var(s, par, dg[unsafe_offset=r * DG_STRIDE + DG_PRED])
            var sd = sq(vc)
            var ge = Float32(0.0)
            for a in range(s.q):
                ge = ad(ge, ml(fj.w[1 + a], eta[a]))
            var base = rec.unsafe_offset(r * PRS).unsafe_offset(R_CW)
            base[unsafe_offset=0] = dv(sb(y, sb(f, ge)), sd)
            for m in range(s.q):
                var acc = Float32(0.0)
                for a in range(m, s.q):
                    acc = ad(acc, ml(fj.w[1 + a], par.lchol[a * MQ + m]))
                base[unsafe_offset=1 + m] = dv(acc, sd)
            continue
        if not obs:
            continue
        if mode == EV_F0:
            rec[unsafe_offset=r * PRS + R_F0] = f
            for i in range(7):
                if k0 + i < s.k:
                    rec[unsafe_offset=r * PRS + R_F0K + k0 + i] = fj.w[1 + i]
            continue
        var rr = sb(rf[unsafe_offset=r * RF_STRIDE + RF_DV], f)
        var a: Float32
        var w: Float32
        var lj: Float32
        if mode == EV_INT:
            var v = resid_var(s, par, f)
            var iv = dv(Float32(1.0), v)
            var vf = _vf(s, par, f)
            var r2iv = ml(ml(rr, rr), iv)
            lj = ad(r2iv, lg(v))
            a = ad(ml(Float32(-2.0), ml(rr, iv)), ml(sb(iv, ml(r2iv, iv)), vf))
            w = ad(iv, ml(Float32(0.5), ml(ml(vf, vf), ml(iv, iv))))
        else:
            var v0 = resid_var(s, par, rec[unsafe_offset=r * PRS + R_F0] if mode == EV_FOCE else f)
            var iv = dv(Float32(1.0), v0)
            a = ml(Float32(-2.0), ml(rr, iv))
            w = iv
            if mode == EV_FO2:
                var e = rr
                for i in range(s.q):
                    e = sb(e, ml(fj.w[1 + i], es[i]))
                lj = ad(ml(sqr(e), iv), lg(v0))
            else:
                lj = ad(ml(sqr(rr), iv), lg(v0))
        res.l = ad(res.l, lj)
        lsum = cadd(lsum, lj)
        for i in range(s.q):
            res.g[i] = ad(res.g[i], ml(a, fj.w[1 + i]))
            for j in range(s.q):
                res.m[i * MQ + j] = ad(res.m[i * MQ + j], ml(w, ml(fj.w[1 + i], fj.w[1 + j])))
    if every or mode == EV_F0:
        comptime if X:
            # lane w802, the X variant: FOCE's population pass stores its predictions per record and returned ok
            # whatever they were; a queue overflow there is this evaluation's failure, with its cause
            if mode == EV_F0 and dose.overflowed():
                res.ok = False
                res.l = over32()
        return res^
    var le = matvec5(par.lam, s.q, eta)
    var pr = dot5(eta, le, s.q)
    res.l = ad(res.l, pr)
    lsum = cadd(lsum, pr)
    for i in range(s.q):
        res.g[i] = ad(res.g[i], ml(Float32(2.0), le[i]))
        for j in range(s.q):
            res.m[i * MQ + j] = ad(res.m[i * MQ + j], par.lam[i * MQ + j])
    if not is_finite32(res.l):
        res.ok = False
        comptime if X:
            # lane w802, the X variant: the failed evaluation's l is its cause: the overflow word for the dosing
            # queue, NaN otherwise (read only by `pas_fail`; a failed l was never compared)
            res.l = over32() if dose.overflowed() else nan32()
    return res^


@always_inline
def _cwres_tail(s: Spec[KS], ri: NI, r0: Int, r1: Int, rec: NF, dg: NF):
    """nlme/diagnostics.mojo's factor of I + U U' applied in q ordered passes over the subject's observations."""
    for m in range(s.q):
        var pi = Float32(1.0)
        var acc_b = Float32(0.0)
        var acc = Vec8(0.0)
        for r in range(r0, r1):
            if not _is_obs(ri, r):
                continue
            var base = rec.unsafe_offset(r * PRS).unsafe_offset(R_CW)
            var vj = base[unsafe_offset=1 + m]
            var t = ml(vj, pi)
            var rj = sq(ad(Float32(1.0), sqr(t)))
            var beta = dv(ml(vj, sqr(pi)), rj)
            pi = dv(pi, rj)
            var xb = dv(sb(base[unsafe_offset=0], ml(vj, acc_b)), rj)
            acc_b = ad(acc_b, ml(beta, xb))
            base[unsafe_offset=0] = xb
            for m2 in range(m + 1, s.q):
                var x = dv(sb(base[unsafe_offset=1 + m2], ml(vj, acc[m2])), rj)
                acc[m2] = ad(acc[m2], ml(beta, x))
                base[unsafe_offset=1 + m2] = x
    for r in range(r0, r1):
        if _is_obs(ri, r):
            dg[unsafe_offset=r * DG_STRIDE + DG_CWRES] = rec[unsafe_offset=r * PRS + R_CW]


@always_inline
def pas_stage_subject[X: Bool](task: Int, sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta_in: NF,
                      eta_out: NF, rec: NF, carry: NF, y_out: NF, dg: NF, st: NF, posthoc: Bool, residuals: Bool,
                      t: Int, ar: NlmeArena):
    """Stage 1 of subject t (module note), by `task`: the objective's subject stage (eta-hat to eta_out, the OFV to
    y_out, the carry words; for Laplace eta-hat alone: its own stages follow), the diagnostics (dg; the etas read
    and, after a posthoc search, written at eta_in) or the EBV variances (st)."""
    var s = pas_spec[X](sp, fs)
    var par = subject_params(s, phi, cov.unsafe_offset(t * ncov))
    var r0 = Int(off[unsafe_offset=t])
    var r1 = Int(off[unsafe_offset=t + 1])
    var laplace = s.method == METHOD_LAPLACE
    var y = y_out.unsafe_offset(t * OUT_STRIDE)
    var cw = carry.unsafe_offset(t * PCW)
    var eta = _eta_at(eta_in, t, s.q)
    var ph = PH_START
    var smode = EV_FOCE if s.method == METHOD_FOCE else EV_INT
    if task == TASK_OBJ:
        if not laplace:
            for p in range(OUT_STRIDE):
                y[unsafe_offset=p] = Float32(0.0)
            for p in range(PCW):
                cw[unsafe_offset=p] = Float32(0.0)
        for a in range(MQ):
            eta_out[unsafe_offset=t * MQ + a] = Float32(0.0)
        if not par.ok:
            if not laplace:
                y[unsafe_offset=0] = nan32()
            return
        if s.method == METHOD_FO:
            ph = PH_FO1
        elif s.method == METHOD_FOCE:
            ph = PH_F0
    elif task == TASK_DIAG:
        if not par.ok:
            for r in range(r0, r1):
                for w in range(DG_STRIDE):
                    dg[unsafe_offset=r * DG_STRIDE + w] = nan32()
            return
        smode = EV_INT
        ph = PH_START if posthoc else PH_PRED
    else:
        for a in range(s.q):
            st[unsafe_offset=t * ST_STRIDE + a] = nan32()
        if not par.ok:
            return
        ph = PH_F0 if s.method == METHOD_FOCE else PH_ONE
    if task == TASK_OBJ or (task == TASK_DIAG and posthoc):
        # a start that is not finite starts at eta = 0
        for a in range(s.q):
            if not is_finite32(eta[a]):
                eta = Vec8(0.0)
                break
    var trial = eta
    var cur = Inner(Vec8(0.0), mat5_zero(), Float32(0.0), True)
    var cur_l = CSum(Float32(0.0), Float32(0.0))
    var have = False
    var step = Vec8(0.0)
    var es = Vec8(0.0)
    var slope = Float32(0.0)
    var biggest = Float32(0.0)
    var tt = Float32(1.0)
    var steps = 0
    var halvings = 0
    var k0 = 0
    var m0 = mat5_zero()
    var polish_left = POLISH
    var merit = Float32(0.0)
    while ph != PH_DONE:  # driver-loop: over one subject's evaluations (bounded: 4 + POLISH + maxinner x 30)
        var em = smode
        var ee = trial
        if ph == PH_F0:
            em = EV_F0
            ee = Vec8(0.0)
        elif ph == PH_FO1:
            em = EV_FO
            ee = Vec8(0.0)
        elif ph == PH_FO2:
            em = EV_FO2
            ee = Vec8(0.0)
        elif ph == PH_PRED:
            em = EV_PRED
            ee = Vec8(0.0)
        elif ph == PH_IPRED:
            em = EV_IPRED
            ee = eta
        elif ph == PH_ONE:
            ee = eta
        var nl = CSum(Float32(0.0), Float32(0.0))
        var nxt = pas_eval[X](s, par, ee, em, k0, es, residuals, rf, ri, r0, r1, rec, dg, ar, nl)
        if ph == PH_F0:
            if not nxt.ok:
                if task == TASK_OBJ:
                    y[unsafe_offset=0] = pas_fail[X](nxt.l)
                ph = PH_DONE
                continue
            k0 += 7
            if k0 >= s.k:
                ph = PH_START if task == TASK_OBJ else PH_ONE
            continue
        if ph == PH_FO1:
            ph = PH_DONE
            if not nxt.ok:
                y[unsafe_offset=0] = pas_fail[X](nxt.l)
                continue
            var lm = nxt.m.copy()
            if not chol5(lm, s.q):
                y[unsafe_offset=0] = nan32()
                continue
            es = chol_solve(lm, s.q, nxt.g)
            for a in range(s.q):
                es[a] = ml(Float32(-0.5), es[a])
            m0 = nxt.m.copy()
            ph = PH_FO2
            continue
        if ph == PH_FO2:
            ph = PH_DONE
            if not nxt.ok:
                y[unsafe_offset=0] = pas_fail[X](nxt.l)
                continue
            var lm = m0.copy()
            _ = chol5(lm, s.q)
            var tot = cadd(cadd(cadd(nl, quad5(par.lam, s.q, es)), par.logdet_om), chol_logdet(lm, s.q))
            y[unsafe_offset=0] = tot.hi
            y[unsafe_offset=OUT_LO] = tot.lo
            for i in range(MQ * MQ):
                cw[unsafe_offset=C_M + i] = m0[i]
            for a in range(MQ):
                cw[unsafe_offset=C_ES + a] = es[a]
            cw[unsafe_offset=C_OK] = Float32(1.0)
            continue
        if ph == PH_PRED:
            ph = PH_IPRED
            continue
        if ph == PH_IPRED:
            ph = PH_DONE
            if residuals and nxt.ok:
                _cwres_tail(s, ri, r0, r1, rec, dg)
            continue
        if ph == PH_ONE:
            ph = PH_DONE
            if nxt.ok:
                var lm = nxt.m.copy()
                if chol5(lm, s.q):
                    var minv = chol_inverse(lm, s.q)
                    for a in range(s.q):
                        st[unsafe_offset=t * ST_STRIDE + a] = minv[a * MQ + a]
            continue
        # ---- the inner search (nlme/subject.mojo `inner_search`): the start, the restart at 0, a line-search trial
        var fin = False
        var newton = False
        if ph == PH_POLISH:
            # THE POLISH. The line search stops where float32 l no longer decreases, which leaves eta-hat about the
            # square root of l's resolution from the minimiser and the OFV (not stationary in eta: log|M|) carrying
            # that error. dl/deta is resolved far below that, so up to POLISH plain Newton steps follow, each kept
            # only while the Newton decrement g' M^-1 g falls and l does not rise beyond its own resolution.
            fin = True
            if nxt.ok and nxt.l <= ad(cur.l, ml(Float32(1.0e-5), ad(Float32(1.0), abs(cur.l)))):
                var lm = nxt.m.copy()
                if chol5(lm, s.q):
                    var st2 = chol_solve(lm, s.q, nxt.g)
                    var m2 = ml(Float32(0.5), dot5(nxt.g, st2, s.q))
                    if m2 < merit:
                        eta = trial
                        cur = nxt^
                        cur_l = nl
                        polish_left -= 1
                        if polish_left > 0 and m2 > Float32(0.0):
                            merit = m2
                            for a in range(s.q):
                                trial[a] = ad(eta[a], ml(Float32(-0.5), st2[a]))
                            continue
            polish_left = 0
        elif ph == PH_START:
            if not nxt.ok:
                trial = Vec8(0.0)
                ph = PH_RESTART
                continue
            eta = trial
            cur = nxt^
            cur_l = nl
            have = True
            newton = True
        elif ph == PH_RESTART:
            eta = Vec8(0.0)
            if nxt.ok:
                cur = nxt^
                cur_l = nl
                have = True
                newton = True
            else:
                comptime if X:
                    # lane w802, the X variant: the start and the restart at 0 both failed, the subject has no
                    # objective; its cause is the restart's (`pas_fail`), kept in `merit`, which nothing else reads
                    # without an accepted evaluation (`have`)
                    merit = nxt.l
                fin = True
        else:
            if nxt.ok and nxt.l <= ad(cur.l, ml(Float32(1.0e-4), ml(tt, slope))):
                eta = trial
                cur = nxt^
                cur_l = nl
                steps += 1
                if biggest < s.inner_tol:
                    fin = True
                else:
                    newton = True
            else:
                tt = ml(tt, Float32(0.5))
                halvings += 1
                if halvings == 30:
                    fin = True
                else:
                    for a in range(s.q):
                        trial[a] = ad(eta[a], ml(tt, step[a]))
                    continue
        if newton:
            # a new Newton step from `cur`
            if steps >= s.maxinner:
                fin = True
            else:
                var lm = cur.m.copy()
                if not chol5(lm, s.q):
                    fin = True
                else:
                    step = chol_solve(lm, s.q, cur.g)
                    biggest = Float32(0.0)
                    for a in range(s.q):
                        step[a] = ml(Float32(-0.5), step[a])
                        biggest = max(biggest, abs(step[a]))
                    slope = dot5(cur.g, step, s.q)
                    tt = Float32(1.0)
                    halvings = 0
                    trial = Vec8(0.0)
                    for a in range(s.q):
                        trial[a] = ad(eta[a], step[a])
                    ph = PH_TRIAL
        if not fin:
            continue
        if have and polish_left > 0:
            var lm = cur.m.copy()
            if chol5(lm, s.q):
                var st2 = chol_solve(lm, s.q, cur.g)
                merit = ml(Float32(0.5), dot5(cur.g, st2, s.q))
                if merit > Float32(0.0):
                    for a in range(s.q):
                        trial[a] = ad(eta[a], ml(Float32(-0.5), st2[a]))
                    ph = PH_POLISH
                    continue
        # ---- the search is over: eta-hat in `eta`, its evaluation in `cur` (when `have`)
        if task == TASK_DIAG:
            for a in range(s.q):
                eta_in[unsafe_offset=t * MQ + a] = eta[a]
            ph = PH_PRED
            continue
        ph = PH_DONE
        for a in range(MQ):
            eta_out[unsafe_offset=t * MQ + a] = eta[a]
        if laplace:
            continue
        if not have:
            y[unsafe_offset=0] = pas_fail[X](merit)
            continue
        var lm = cur.m.copy()
        if not chol5(lm, s.q):
            y[unsafe_offset=0] = nan32()
            continue
        var tot = cadd(cadd(cur_l, par.logdet_om), chol_logdet(lm, s.q))
        y[unsafe_offset=0] = tot.hi
        y[unsafe_offset=OUT_LO] = tot.lo
        for i in range(MQ * MQ):
            cw[unsafe_offset=C_M + i] = cur.m[i]
        for a in range(MQ):
            cw[unsafe_offset=C_LE + a] = cur.g[a]
        cw[unsafe_offset=C_OK] = Float32(1.0)


@always_inline
def _carry_linv(cw: NF, q: Int) -> Mat5:
    """L^-1 of the carried M = L L' (its rows are the w directions)."""
    var lm = mat5_zero()
    for i in range(MQ * MQ):
        lm[i] = cw[unsafe_offset=C_M + i]
    _ = chol5(lm, q)
    return lower_inverse(lm, q)


@always_inline
def _row8(m: Mat5, c: Int, q: Int) -> Vec8:
    var w = Vec8(0.0)
    for a in range(q):
        w[a] = m[c * MQ + a]
    return w


@always_inline
def pas_stage_pass[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta_p: NF, rec: NF,
                   carry: NF, rp: NF, g: Int, ar: NlmeArena):
    """Stage 2, unit g = t np + c ng + group: one pass of subject t along s = w_c (FO: c = q is eta*) and the three
    t of `group`, its sums into rp[PW g ..] (module note)."""
    var s = pas_spec[X](sp, fs)
    var np = pas_np(s.method, s.q, s.k)
    if np == 0:
        return
    var fo = s.method == METHOD_FO
    var nt = pas_nt(s.method, s.q, s.k)
    var ng = pas_ng(s.method, s.q, s.k)
    var t = g // np
    var c = (g % np) // ng
    var grp = g % ng
    var res = rp.unsafe_offset(g * PW)
    for i in range(PW):
        res[unsafe_offset=i] = Float32(0.0)
    var cw = carry.unsafe_offset(t * PCW)
    if cw[unsafe_offset=C_OK] == Float32(0.0):
        res[unsafe_offset=P_L] = nan32()
        return
    var par = subject_params(s, phi, cov.unsafe_offset(t * ncov))
    var linv = _carry_linv(cw, s.q)
    var d1 = Vec8(0.0)
    if c < s.q:
        d1 = _row8(linv, c, s.q)
    else:
        for a in range(s.q):
            d1[a] = cw[unsafe_offset=C_ES + a]
    var tk = SIMD[DType.int32, 4](-1)
    var te0 = Vec8(0.0)
    var te1 = Vec8(0.0)
    var te2 = Vec8(0.0)
    for i in range(3):
        var ti = grp * 3 + i
        if ti < s.k:
            tk[i] = Int32(ti)
        elif ti < nt:
            var w = _row8(linv, ti - s.k, s.q)
            if i == 0:
                te0 = w
            elif i == 1:
                te1 = w
            else:
                te2 = w
    var eta = Vec8(0.0)
    if not fo:
        eta = _eta_at(eta_p, t, s.q)
    if not pas_seed[4](s, par, eta, False, 0, d1, te0, te1, te2, Int(tk[0]), Int(tk[1]), Int(tk[2]),
                       ar.jw().unsafe_offset(HdLayout.SEED), False, -1):
        res[unsafe_offset=P_L] = nan32()
        return
    var interaction = s.method != METHOD_FOCE
    var foce = s.method == METHOD_FOCE
    var dose = HdDose[4, X](s.model, ar, rf, ri, Int(off[unsafe_offset=t]), Int(off[unsafe_offset=t + 1]), s.alag_k, s.f_k)
    var fj = hconst[4](Float32(0.0))
    var l = CSum(Float32(0.0), Float32(0.0))
    var acc = Array[Float32, PW](fill=Float32(0.0))
    for r in range(Int(off[unsafe_offset=t]), Int(off[unsafe_offset=t + 1])):
        var obs = _is_obs(ri, r)
        dose.record(rf, ri, r, obs, fj)
        if not obs:
            continue
        var f = fj.w[0]
        var f_s = fj.w[1]
        var y = rf[unsafe_offset=r * RF_STRIDE + RF_DV]
        if fo:
            var v = resid_var(s, par, f)
            var iv = dv(Float32(1.0), v)
            var iv2 = sqr(iv)
            var vf = _vf(s, par, f)
            if c == s.q:
                # the direct term along s = eta*: e = y - f - D_s f
                var e = sb(sb(y, f), f_s)
                var e2 = sqr(e)
                l = cadd(l, ad(ml(e2, iv), lg(v)))
                for i in range(3):
                    var ft = fj.w[2 + 2 * i]
                    var v0t = ml(vf, ft)
                    var x = ml(Float32(-2.0), ml(e, ml(ad(ft, fj.w[3 + 2 * i]), iv)))
                    x = sb(x, ml(e2, ml(v0t, iv2)))
                    x = ad(x, ml(v0t, iv))
                    acc[P_DT + i] = ad(acc[P_DT + i], x)
                if grp == 0:
                    for sg in range(s.nsig):
                        var vs = _sig_vs(s, par, f, sg)
                        acc[P_SD + sg] = ad(acc[P_SD + sg], sb(ml(vs, iv), ml(e2, ml(vs, iv2))))
            else:
                var fs2 = sqr(f_s)
                acc[P_X] = ad(acc[P_X], ml(iv, fs2))
                for i in range(3):
                    var x = ml(Float32(2.0), ml(iv, ml(f_s, fj.w[3 + 2 * i])))
                    x = sb(x, ml(ml(vf, fj.w[2 + 2 * i]), ml(fs2, iv2)))
                    acc[P_Y + i] = ad(acc[P_Y + i], x)
                if grp == 0:
                    for sg in range(s.nsig):
                        acc[P_SY + sg] = sb(acc[P_SY + sg], ml(_sig_vs(s, par, f, sg), ml(fs2, iv2)))
            continue
        var f0 = rec[unsafe_offset=r * PRS + R_F0] if foce else f
        var ot = obs_terms(s, par, f, f0, y, interaction)
        l = cadd(l, ot.lj)
        var fs2 = sqr(f_s)
        acc[P_DS] = ad(acc[P_DS], ml(ot.a, f_s))
        acc[P_X] = ad(acc[P_X], ml(ot.w, fs2))
        for i in range(3):
            var ft = fj.w[2 + 2 * i]
            var fst = fj.w[3 + 2 * i]
            var v0t = Float32(0.0)
            if foce and tk[i] >= Int32(0):
                v0t = ml(ot.vf, rec[unsafe_offset=r * PRS + R_F0K + Int(tk[i])])
            acc[P_DT + i] = ad(acc[P_DT + i], ad(ml(ot.a, ft), ml(ot.cl, v0t)))
            var az = ad(ml(ot.b, ft), ml(ot.ca, v0t))
            acc[P_DST + i] = ad(acc[P_DST + i], ad(ml(az, f_s), ml(ot.a, fst)))
            var wz = ad(ml(ot.wf, ft), ml(ot.cw, v0t))
            acc[P_Y + i] = ad(acc[P_Y + i], ad(ml(wz, fs2), ml(Float32(2.0), ml(ot.w, ml(f_s, fst)))))
        if grp == 0:
            for sg in range(s.nsig):
                var sv = _sig_terms(s, par, ot, sg, interaction)
                acc[P_SD + sg] = ad(acc[P_SD + sg], sv[0])
                acc[P_SDS + sg] = ad(acc[P_SDS + sg], ml(sv[1], f_s))
                acc[P_SY + sg] = ad(acc[P_SY + sg], ml(sv[2], fs2))
    for i in range(PW):
        res[unsafe_offset=i] = acc[i]
    res[unsafe_offset=P_L] = l.hi
    res[unsafe_offset=P_L + 1] = l.lo


@always_inline
def _pas_alpha(s: Spec[KS], par: SubjectParams[KS], cw: NF, base: NF, ng: Int, linv: Mat5) -> Vec8:
    """Stage 3's implicit-function direction of a FOCE / FOCEI subject (module note, FINAL): alpha with
    (W' H W) alpha = W' (dl/deta + d log|M| / deta), from the subject's carry words `cw` and its passes' sums at `base`
    (`ng` passes per s direction), `linv` = L^-1 of the carried M (its rows the w directions). One body of the
    gradient's final stage and of the data stage (`pas_stage_data`; lane w1120c moved it out of `pas_stage_final`
    unchanged: the same operations in the same order)."""
    # W' H W (upper triangle from the passes, mirrored) and W' (dl/deta + d log|M| / deta)
    var ht = mat5_zero()
    var rhs = Vec8(0.0)
    for c in range(s.q):
        var wc = _row8(linv, c, s.q)
        var lw = matvec5(par.lam, s.q, wc)
        for d in range(c, s.q):
            var ti = s.k + d
            var h = base[unsafe_offset=(c * ng + ti // 3) * PW + P_DST + ti % 3]
            h = ad(h, ml(Float32(2.0), dot5(_row8(linv, d, s.q), lw, s.q)))
            ht[c * MQ + d] = h
            ht[d * MQ + c] = h
        var x = Float32(0.0)
        for a in range(s.q):
            x = ad(x, ml(linv[c * MQ + a], cw[unsafe_offset=C_LE + a]))
        var ti = s.k + c
        for c2 in range(s.q):
            x = ad(x, base[unsafe_offset=(c2 * ng + ti // 3) * PW + P_Y + ti % 3])
        rhs[c] = x
    # alpha: H positive definite -> Cholesky; indefinite, nonsingular -> pivoted LU; singular -> 2 M (= 2 I here)
    var alpha = Vec8(0.0)
    var hl = ht.copy()
    if chol5(hl, s.q):
        alpha = chol_solve(hl, s.q, rhs)
    elif not lu_solve5(ht, s.q, rhs, alpha):
        for c in range(s.q):
            alpha[c] = ml(Float32(0.5), rhs[c])
    return alpha


@always_inline
def pas_stage_final[X: Bool](sp: NI, fs: NF, phi: NF, cov: NF, ncov: Int, eta_p: NF, carry: NF, rp: NF, y_out: NF, t: Int):
    """Stage 3: dOFV_i / dphi of subject t into y_out[1 ..] from its passes (module note). A pass that could not
    be evaluated makes the subject's objective NaN (the line search rejects the point)."""
    var s = pas_spec[X](sp, fs)
    var cw = carry.unsafe_offset(t * PCW)
    if cw[unsafe_offset=C_OK] == Float32(0.0):
        return
    var np = pas_np(s.method, s.q, s.k)
    if np == 0:
        return
    var fo = s.method == METHOD_FO
    var ng = pas_ng(s.method, s.q, s.k)
    var par = subject_params(s, phi, cov.unsafe_offset(t * ncov))
    var y = y_out.unsafe_offset(t * OUT_STRIDE)
    var base = rp.unsafe_offset(t * np * PW)
    for p in range(np):
        if not is_finite32(base[unsafe_offset=p * PW + P_L]):
            y[unsafe_offset=0] = nan32()
            return
    var lm = mat5_zero()
    for i in range(MQ * MQ):
        lm[i] = cw[unsafe_offset=C_M + i]
    _ = chol5(lm, s.q)
    var linv = lower_inverse(lm, s.q)
    var minv = chol_inverse(lm, s.q)
    var gk = Vec8(0.0)
    var sbase = 1 + s.k + s.c + s.nom
    if fo:
        var es = Vec8(0.0)
        for a in range(s.q):
            es[a] = cw[unsafe_offset=C_ES + a]
        for k in range(s.k):
            var x = base[unsafe_offset=(s.q * ng + k // 3) * PW + P_DT + k % 3]
            for c in range(s.q):
                x = ad(x, base[unsafe_offset=(c * ng + k // 3) * PW + P_Y + k % 3])
            gk[k] = x
        _omega_grads(s, par, es, minv, Vec8(0.0), False, y)
        for sg in range(s.nsig):
            var x = base[unsafe_offset=s.q * ng * PW + P_SD + sg]
            for c in range(s.q):
                x = ad(x, base[unsafe_offset=c * ng * PW + P_SY + sg])
            y[unsafe_offset=sbase + sg] = x
    else:
        var eta = _eta_at(eta_p, t, s.q)
        var alpha = _pas_alpha(s, par, cw, base, ng, linv)
        var v = Vec8(0.0)
        for a in range(s.q):
            var x = Float32(0.0)
            for c in range(s.q):
                x = ad(x, ml(alpha[c], linv[c * MQ + a]))
            v[a] = x
        for k in range(s.k):
            var dk = base[unsafe_offset=(k // 3) * PW + P_DT + k % 3]
            var tr = Float32(0.0)
            var im = Float32(0.0)
            for c in range(s.q):
                var r = base.unsafe_offset((c * ng + k // 3) * PW)
                tr = ad(tr, r[unsafe_offset=P_Y + k % 3])
                im = ad(im, ml(alpha[c], r[unsafe_offset=P_DST + k % 3]))
            gk[k] = sb(ad(dk, tr), im)
        _omega_grads(s, par, eta, minv, v, True, y)
        for sg in range(s.nsig):
            var tr = Float32(0.0)
            var im = Float32(0.0)
            for c in range(s.q):
                var r = base.unsafe_offset(c * ng * PW)
                tr = ad(tr, r[unsafe_offset=P_SY + sg])
                im = ad(im, ml(alpha[c], r[unsafe_offset=P_SDS + sg]))
            y[unsafe_offset=sbase + sg] = sb(ad(base[unsafe_offset=P_SD + sg], tr), im)
    for z in range(s.zf):
        var x = Float32(0.0)
        for k in range(s.k):
            x = ad(x, ml(par.dlogtv[k * ZF + z], gk[k]))
        y[unsafe_offset=1 + z] = x


@always_inline
def pas_stage_simulate[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, seed: UInt64,
                       n_sub: Int, n_rec: Int, eta: NF, eta_more: NF, sim: NF, u: Int, su: Int, ar: NlmeArena):
    """The simulation over the value-only number: unit u = replicate n_sub + subject (replicate 0's etas to the
    accepted table, the others' to eta_more; its DV to sim[r n_rec ..]); `su`, the unit's stream index, is u
    (eta stream 2 su, residual stream 2 su + 1: no replicate depends on the launch shape or the replicate count)."""
    var s = pas_spec[X](sp, fs)
    var rpl = u // n_sub
    var t = u % n_sub
    var par = subject_params(s, phi, cov.unsafe_offset(t * ncov))
    var eta_out = eta.unsafe_offset(t * MQ) if rpl == 0 else eta_more.unsafe_offset((u - n_sub) * MQ)
    var y_out = sim.unsafe_offset(rpl * n_rec)
    var z = Vec8(0.0)
    for a in range(s.q):
        z[a] = nlme_normal(seed, UInt64(2 * su), UInt64(a))
    var et = Vec8(0.0)
    for a in range(s.q):
        var acc = Float32(0.0)
        for b in range(a + 1):
            acc = ad(acc, ml(par.lchol[a * MQ + b], z[b]))
        et[a] = acc
        eta_out[unsafe_offset=a] = acc
    var r0 = Int(off[unsafe_offset=t])
    var r1 = Int(off[unsafe_offset=t + 1])
    var z8 = Vec8(0.0)
    var ok = pas_seed[0](s, par, et, False, 0, z8, z8, z8, z8, -1, -1, -1, ar.jw().unsafe_offset(HdLayout.SEED), False, -1) and par.ok
    var dose = HdDose[0, X](s.model, ar, rf, ri, r0, r1, s.alag_k, s.f_k)
    var fj = hconst[0](Float32(0.0))
    for r in range(r0, r1):
        y_out[unsafe_offset=r] = nan32()
        if not ok:
            continue   # the whole subject is NaN: its rows are not run
        var obs = _is_obs(ri, r)
        dose.record(rf, ri, r, obs, fj)
        if not obs:
            continue
        var f = fj.w[0]
        var eps = nlme_normal(seed, UInt64(2 * su + 1), UInt64(r - r0))
        y_out[unsafe_offset=r] = ad(f, ml(sq(resid_var(s, par, f)), eps))


@always_inline
def pas_stage_data[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, eta_p: NF, rec: NF,
                            carry: NF, rp: NF, dg: NF, word: Int, minus: Bool, scale: Float32, t: Int, ar: NlmeArena):
    """THE DATA STAGE of subject t (lane w1120c): d OFV_i / d y_j of each of its observations y_j (DV) at the point of
    the evaluation WITH THE GRADIENT that ran just before it (its etas `eta_p`, its carry words, its passes' sums, FOCE's
    population words), into word `word` of the record's diagnostics words; 0 for a record that is no observation, NaN
    for the observations of a subject whose evaluation failed. Launched only by the data run (nlme/driver.mojo
    `nlme_data_derivative`); no fit, prediction or simulation reaches it.

    THE DERIVATIVE, through each method's own approximation (nlme/subject.mojo's notation), exact with what the
    evaluation holds; the structural model enters by f_j and its FIRST derivatives g_j = df_j / deta alone (the gradient
    algebra's one run of the records, as the inner search's):

      FO     OFV_i = .. + min_eta [sum_j (y_j - f_j - g_j' eta)^2 / V_j + eta' OMEGA^-1 eta], everything else free of y:
             by the envelope of that minimum (eta* its minimiser, the carry's words)
                 d OFV_i / d y_j = 2 (y_j - f_j - g_j' eta*) / V_j           (f, g, V at eta = 0)
      FOCE, FOCEI   OFV_i = l(eta-hat; y) + log|OMEGA| + log|M(eta-hat)|, eta-hat the minimiser of l, which moves with y
             by the implicit function theorem on dl/deta = 0: with psi_j = dl_j / dy_j = 2 (y_j - f_j) / V_j and v the
             final stage's own direction, v = H^-1 (dl/deta + d log|M| / deta), H the exact Hessian of l in eta,
                 d OFV_i / d y_j = psi_j - (d psi_j / df) (v' g_j)
             d psi / df = -2 / V_j for FOCE (V at the population prediction, which y does not enter) and
             -2 / V_j - 2 (y_j - f_j) V' / V_j^2 for FOCEI. M holds no y: g, V and V' alone.
    The observation enters every residual linearly, so no further derivative of the model is needed here; the
    second derivatives in v are the passes' (D_s D_t f), computed by the evaluation.

    `minus`: the word then holds an earlier point's value u, and takes (u - this point's) * `scale`: the difference of
    two points over their step, formed here so that no host arithmetic runs over the records.

    CARE: one run of the subject's records at the gradient algebra, as one inner evaluation costs; nothing is added
    to an evaluation, and the data run alone launches this. Unsafe memory operations: the record words' offsets, as
    every stage's."""
    var s = pas_spec[X](sp, fs)
    var r0 = Int(off[unsafe_offset=t])
    var r1 = Int(off[unsafe_offset=t + 1])
    var cw = carry.unsafe_offset(t * PCW)
    var par = subject_params(s, phi, cov.unsafe_offset(t * ncov))
    var fo = s.method == METHOD_FO
    var foce = s.method == METHOD_FOCE
    var ok = par.ok and cw[unsafe_offset=C_OK] != Float32(0.0)
    var eta = Vec8(0.0)
    #: FO: eta*; FOCE, FOCEI: the implicit direction v in the etas' own coordinates
    var v = Vec8(0.0)
    var np = pas_np(s.method, s.q, s.k)
    if ok and fo:
        for a in range(s.q):
            v[a] = cw[unsafe_offset=C_ES + a]
    elif ok:
        eta = _eta_at(eta_p, t, s.q)
        if np > 0:
            var base = rp.unsafe_offset(t * np * PW)
            for p in range(np):
                if not is_finite32(base[unsafe_offset=p * PW + P_L]):
                    ok = False
            if ok:
                var linv = _carry_linv(cw, s.q)
                var alpha = _pas_alpha(s, par, cw, base, pas_ng(s.method, s.q, s.k), linv)
                for a in range(s.q):
                    var x = Float32(0.0)
                    for c in range(s.q):
                        x = ad(x, ml(alpha[c], linv[c * MQ + a]))
                    v[a] = x
                    if not is_finite32(x):
                        ok = False
    var z8 = Vec8(0.0)
    if ok:
        ok = pas_seed[1](s, par, eta, True, 0, z8, z8, z8, z8, -1, -1, -1, ar.jw().unsafe_offset(HdLayout.SEED), False, -1)
    var dose = HdDose[1, X](s.model, ar, rf, ri, r0, r1, s.alag_k, s.f_k)
    var fj = hconst[1](Float32(0.0))
    for r in range(r0, r1):
        var obs = _is_obs(ri, r)
        var g = Float32(0.0)
        if ok:
            dose.record(rf, ri, r, obs, fj)
            if obs:
                var f = fj.w[0]
                var y = rf[unsafe_offset=r * RF_STRIDE + RF_DV]
                var vg = Float32(0.0)
                for a in range(s.q):
                    vg = ad(vg, ml(v[a], fj.w[1 + a]))
                if fo:
                    g = ml(Float32(2.0), ml(sb(sb(y, f), vg), dv(Float32(1.0), resid_var(s, par, f))))
                else:
                    var f0 = rec[unsafe_offset=r * PRS + R_F0] if foce else f
                    var ot = obs_terms(s, par, f, f0, y, not foce)
                    var psi = ml(Float32(2.0), ml(ot.rr, ot.iv))
                    var slope = ml(Float32(-2.0), ot.iv)
                    if not foce:
                        slope = sb(slope, ml(Float32(2.0), ml(ot.rr, ml(ot.vf, sqr(ot.iv)))))
                    g = sb(psi, ml(slope, vg))
        elif obs:
            g = nan32()
        var at = r * DG_STRIDE + word
        if minus:
            dg[unsafe_offset=at] = ml(sb(dg[unsafe_offset=at], g), scale)
        else:
            dg[unsafe_offset=at] = g


# ---- the first-order tangent's per-record words (`pas_stage_fo_tangent`), in FOCE's per-record scratch, which FO leaves free
comptime T_Q = 0         # the residual's own slope: -(D f + D g' eta*)
comptime T_E = 1         # e = y - f - g' eta*
comptime T_IV = 2        # 1 / V
comptime T_VD = 3        # D V
comptime T_G = 4         # MQ: g = df / deta at eta = 0
comptime T_GD = 9        # MQ: D g


@always_inline
def pas_stage_fo_tangent[X: Bool](sp: NI, fs: NF, phi: NF, rf: NF, ri: NI, off: NI, cov: NF, ncov: Int, rec: NF, carry: NF,
                                  along: NF, dg: NF, word: Int, t: Int, ar: NlmeArena):
    """THE FIRST-ORDER METHOD'S MIXED DERIVATIVE of subject t in closed form (audit w1120d): D [d OFV_i / d y_j] of each
    of its observations, D the derivative along the direction `along` of phi (p words), at the point of the evaluation
    that ran just before, whose carry words hold M0 and eta*; into word `word` of the record's diagnostics words (0 for
    a record that is no observation, NaN for the observations of a subject whose evaluation failed).

    THE DERIVATIVE. The model is linear in eta, so d OFV_i / d y_j = 2 e_j / V_j, e_j = y_j - f_j - g_j' eta*, with
    M0 eta* = sum_j g_j (y_j - f_j) / V_j, M0 = LAM + sum_j g_j g_j' / V_j, LAM = OMEGA^-1 (`pas_stage_data`). Along D,
    with q_j = -(D f_j + D g_j' eta*) the slope of e_j at eta* held,
        D eta* = M0^-1 [ sum_j (D g_j e_j / V_j + g_j q_j / V_j - g_j e_j D V_j / V_j^2) - D LAM eta* ],
        D [2 e_j / V_j] = 2 [ (q_j - g_j' D eta*) / V_j - e_j D V_j / V_j^2 ],
        D LAM eta* = -LAM (D L L' + L D L') LAM eta*   (OMEGA = L L').
    D f, g and D g = D (df / deta) are the words D_s, D_t and D_s D_t of the four-direction number with s = D and the t
    the etas, as the estimator's own passes carry them: exact, no step and no third derivative of the model.

    One run of the subject's records per three etas; the sums and the answer are two passes over the kept words.

    CARE: the data run alone launches this. Unsafe memory operations: the record words' offsets, as every stage's."""
    var s = pas_spec[X](sp, fs)
    var r0 = Int(off[unsafe_offset=t])
    var r1 = Int(off[unsafe_offset=t + 1])
    var cw = carry.unsafe_offset(t * PCW)
    var par = subject_params(s, phi, cov.unsafe_offset(t * ncov))
    var ok = par.ok and cw[unsafe_offset=C_OK] != Float32(0.0)
    var es = Vec8(0.0)
    for a in range(s.q):
        es[a] = cw[unsafe_offset=C_ES + a]
    # D log TV_k
    var dlt = Vec8(0.0)
    for k in range(s.k):
        var x = Float32(0.0)
        for z in range(s.zf):
            x = ad(x, ml(par.dlogtv[k * ZF + z], along[unsafe_offset=z]))
        dlt[k] = x
    # -D LAM eta* = LAM (D L L' + L D L') w, w = LAM eta*
    var dl = mat5_zero()
    var om = s.k + s.c
    for p in range(s.nom):
        var ent = _omega_entry(s, par, p)
        var i = Int(ent[0])
        var j = Int(ent[1])
        var x = along[unsafe_offset=om + p]
        dl[i * MQ + j] = ml(par.lchol[i * MQ + i], x) if ent[2] != Int32(0) else x
    var w = matvec5(par.lam, s.q, es)
    var ltw = Vec8(0.0)
    var dltw = Vec8(0.0)
    for j in range(s.q):
        var x = Float32(0.0)
        var y = Float32(0.0)
        for i in range(s.q):
            x = ad(x, ml(par.lchol[i * MQ + j], w[i]))
            y = ad(y, ml(dl[i * MQ + j], w[i]))
        ltw[j] = x
        dltw[j] = y
    var turned = matvec5(dl, s.q, ltw)
    var other = matvec5(par.lchol, s.q, dltw)
    for a in range(s.q):
        turned[a] = ad(turned[a], other[a])
    var rhs = matvec5(par.lam, s.q, turned)
    var sbase = om + s.nom
    # the records' runs: s = D, the t three etas a run
    for grp in range(max(1, (s.q + 2) // 3)):
        for k in range(s.k):
            var lt = hconst[4](par.logtv[k])
            lt.w[1] = dlt[k]
            var x: HD[4]
            var e = Int(s.eta_of[k])
            if e >= 0:
                var he = hconst[4](Float32(0.0))
                if e // 3 == grp:
                    he.w[2 + 2 * (e % 3)] = Float32(1.0)
                x = _seed_param(Int(s.eta_kind[k]), he, lt, par.tv[k])
            else:
                x = hexp(lt)
                x.w[0] = par.tv[k]
            if not (x.w[0] > Float32(0.0)) or not is_finite32(x.w[0]):
                ok = False
            hstore(x, ar.jw().unsafe_offset(HdLayout.SEED + k * HW))
        if not ok:
            break
        var dose = HdDose[4, X](s.model, ar, rf, ri, r0, r1, s.alag_k, s.f_k)
        var fj = hconst[4](Float32(0.0))
        for r in range(r0, r1):
            var obs = _is_obs(ri, r)
            dose.record(rf, ri, r, obs, fj)
            if not obs:
                continue
            var kept = rec.unsafe_offset(r * PRS)
            if grp == 0:
                var f = fj.w[0]
                var vd = ml(_vf(s, par, f), fj.w[1])
                for sg in range(s.nsig):
                    vd = ad(vd, ml(_sig_vs(s, par, f, sg), along[unsafe_offset=sbase + sg]))
                kept[unsafe_offset=T_Q] = -fj.w[1]
                kept[unsafe_offset=T_E] = sb(rf[unsafe_offset=r * RF_STRIDE + RF_DV], f)
                kept[unsafe_offset=T_IV] = dv(Float32(1.0), resid_var(s, par, f))
                kept[unsafe_offset=T_VD] = vd
            for i in range(3):
                var a = 3 * grp + i
                if a < s.q:
                    kept[unsafe_offset=T_G + a] = fj.w[2 + 2 * i]
                    kept[unsafe_offset=T_GD + a] = fj.w[3 + 2 * i]
    if ok:
        for r in range(r0, r1):
            if not _is_obs(ri, r):
                continue
            var kept = rec.unsafe_offset(r * PRS)
            var e = kept[unsafe_offset=T_E]
            var q = kept[unsafe_offset=T_Q]
            for a in range(s.q):
                e = sb(e, ml(kept[unsafe_offset=T_G + a], es[a]))
                q = sb(q, ml(kept[unsafe_offset=T_GD + a], es[a]))
            kept[unsafe_offset=T_E] = e
            kept[unsafe_offset=T_Q] = q
            var iv = kept[unsafe_offset=T_IV]
            var held = ml(sb(q, ml(e, ml(kept[unsafe_offset=T_VD], iv))), iv)
            var eiv = ml(e, iv)
            for a in range(s.q):
                rhs[a] = ad(rhs[a], ad(ml(kept[unsafe_offset=T_GD + a], eiv), ml(kept[unsafe_offset=T_G + a], held)))
        var lm = mat5_zero()
        for i in range(MQ * MQ):
            lm[i] = cw[unsafe_offset=C_M + i]
        ok = chol5(lm, s.q)
        var des = chol_solve(lm, s.q, rhs)
        for r in range(r0, r1):
            if not _is_obs(ri, r):
                continue
            var kept = rec.unsafe_offset(r * PRS)
            var iv = kept[unsafe_offset=T_IV]
            var x = kept[unsafe_offset=T_Q]
            for a in range(s.q):
                x = sb(x, ml(kept[unsafe_offset=T_G + a], des[a]))
            x = sb(x, ml(kept[unsafe_offset=T_E], ml(kept[unsafe_offset=T_VD], iv)))
            kept[unsafe_offset=T_Q] = ml(Float32(2.0), ml(x, iv))
    for r in range(r0, r1):
        var g = Float32(0.0)
        if _is_obs(ri, r):
            g = rec[unsafe_offset=r * PRS + T_Q] if ok else nan32()
        dg[unsafe_offset=r * DG_STRIDE + word] = g
