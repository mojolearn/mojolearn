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
Cholesky solve; a pivoted LU solve when H is indefinite but nonsingular, still
exact; 2M only when H is singular to float32: lane nlme-2). FO needs no
implicit term (its eta minimiser is the exact minimiser of the quadratic).

LAPLACE (lane nlme-2; NONMEM METHOD=COND LAPLACIAN INTERACTION): V at f(eta)
as FOCEI, the same eta-hat, OFV_i = l(eta-hat) + log|OMEGA| + log|H/2| with H
the exact Hessian of l in eta. Its outer gradient needs d log|H/2| / dp, which
reads third derivatives of the predictions (third-order jets, nlme/jet.mojo;
`_laplace_trace`). Its own comptime variant of the objective body
(`nlme_subject_objective[LAPLACE=True]`), so FO, FOCE and FOCEI compile none of
it. The OFV is written with its compensated low part (nlme/layout.mojo OUT_LO).

PASSES. The final evaluation keeps each observation's derivatives in the
per-record scratch (nlme/layout.mojo W_*), so the trace and implicit terms are
two more passes over that scratch, not over the doses.

ACCURACY (float32 on every column). Sums over a subject's observations run in
record order; the sum over subjects is the fixed pairwise tree of
nlme/reduce.mojo. The inner search stops on a step below `inner_tol`.
"""
from nlme.arith import ml, ad, sb, dv, ex, lg, sq, sqr, is_finite32, nan32, CSum, cadd
from nlme.jet import JetN, NlmeArena, JetWords
from nlme.pk import SubjectDose, NlmeArenaLayout, PKC_ALL
from nlme.layout import (
    MK, MQ, MC, T3, T3K3, hixk, h3ixk, model_is_oral, METHOD_FO, METHOD_FOCE, METHOD_FOCEI, METHOD_LAPLACE,
    ERROR_ADDITIVE, ERROR_PROPORTIONAL, ETA_EXPONENTIAL, ETA_ADDITIVE, ETA_PROPORTIONAL,
    RF_TIME, RF_DV, RF_STRIDE, RI_EVID, RI_STRIDE,
    EVID_OBS, WS_STRIDE, WS_STRIDE3, W_F, W_F0, W_FZ,
    OUT_STRIDE, OUT_LO, DG_PRED, DG_IPRED, DG_IWRES, DG_CWRES, DG_STRIDE,
    MKX, ERROR_COMBINED1,
)
from nlme.small_linalg import (
    Mat5, Vec8, mat5_zero, chol5, chol_logdet, chol_solve, chol_inverse, matvec5, dot5, quad5, lu_solve5,
)
from nlme.spec import Spec, SubjectParams, subject_params, NF, NI

# THE WIDTH K (lane pmx-gaps-1): every body below is generic over the derivative width of its model's spec
# (`Spec[K]`, inferred from the argument), with these sizes and per-record scratch offsets at width K; at width MK
# they are nlme/layout.mojo's MZ, MZF, WS_STRIDE, W_FEZ and W_F0Z, so a one- or two-compartment fit runs exactly the
# code it ran before the width existed. Each body declares them as comptime locals (`ZW`, `ZF`, `WS`, `FEZ`, `F0Z`).


@fieldwise_init
struct Indiv[K: Int](Copyable, Movable):
    """Individual structural parameters at an eta: values, dP_k/dz (row k,
    ZW = K + MC + MQ columns: the outer prediction parameters then the etas) and
    the mixed second derivative d2P_k / d eta_{e_k} dz (row k). Lane
    nlme-gpu-frame-1: the two K x ZW tables live in the thread's workspace
    (nlme/pk.mojo `NlmeArenaLayout` IND): dP/dz entry i at jet word o + i,
    d2P entry i at o + K ZW + i (`dpv`, `d2pv`; an offset, no pointer field)."""
    comptime ZW = Self.K + MC + MQ
    var pv: Vec8
    var ar: NlmeArena
    var o: Int
    var ok: Bool

    @always_inline
    def dpv(self, i: Int) -> Float32:
        return self.ar.jw()[self.o + i]

    @always_inline
    def d2pv(self, i: Int) -> Float32:
        return self.ar.jw()[self.o + Self.K * Self.ZW + i]


@always_inline
def individual[K: Int, //](s: Spec[K], par: SubjectParams[K], eta: Vec8, ar: NlmeArena, slot: Int) -> Indiv[K]:
    """The individual parameters at `eta`, their tables in Indiv slot `slot` (0, or 1 for a second one live at the
    same time) of the thread's workspace, zero-filled as the arrays they were."""
    comptime ZW = K + MC + MQ
    comptime ZF = K + MC
    var o = NlmeArenaLayout[K].IND + slot * NlmeArenaLayout[K].IND_WORDS
    var base = ar.jw() + o
    for i in range(2 * K * ZW):
        base[i] = Float32(0.0)
    var ind = Indiv[K](Vec8(0.0), ar, o, par.ok)
    var dp = base
    var d2p = base + K * ZW
    for k in range(s.k):
        var e = Int(s.eta_of[k])
        var kind = Int(s.eta_kind[k])
        var tv = par.tv[k]
        var p = tv
        if e >= 0 and kind == ETA_EXPONENTIAL:
            p = ex(ad(par.logtv[k], eta[e]))
            for z in range(s.zf):
                var dl = par.dlogtv[k * ZF + z]
                dp[(k * ZW + z)] = ml(p, dl)
                d2p[(k * ZW + z)] = ml(p, dl)
            dp[(k * ZW + s.zf + e)] = p
            d2p[(k * ZW + s.zf + e)] = p
        elif e >= 0 and kind == ETA_PROPORTIONAL:
            p = ml(tv, ad(Float32(1.0), eta[e]))
            for z in range(s.zf):
                var dl = par.dlogtv[k * ZF + z]
                dp[(k * ZW + z)] = ml(p, dl)
                d2p[(k * ZW + z)] = ml(tv, dl)
            dp[(k * ZW + s.zf + e)] = tv
        else:
            # no eta, or an additive eta (P = TV + eta: d2P / deta dz = 0)
            if e >= 0:
                p = ad(tv, eta[e])
                dp[(k * ZW + s.zf + e)] = Float32(1.0)
            for z in range(s.zf):
                dp[(k * ZW + z)] = ml(tv, par.dlogtv[k * ZF + z])
        if not (p > Float32(0.0)) or not is_finite32(p):
            ind.ok = False
        ind.pv[k] = p
    return ind^


# TOMBSTONE: `obs_jet` (nlme-1's superposition of every dose since the last reset at each observation) deleted
# 2026-11-29 by lane pkpd-unify-1: every pass runs the subject's records through the one dosing-event engine
# (pkpd/engine.mojo) with the catalogue's modal state (`subject_dose`, nlme/pk.mojo `SubjectDose`). Recoverable at
# dd1866cf39.


@always_inline
def _is_obs(ri: NI, r: Int) -> Bool:
    return Int(ri[r * RI_STRIDE + RI_EVID]) == EVID_OBS


# TOMBSTONE: `_modes_c` / `_modes_d` (the central and depot modes as ModesN values, handed to SubjectDose) deleted
# 2026-11-30 by lane nlme-gpu-frame-1: nlme/pk.mojo `PkModal` writes the modes straight into the thread's workspace
# (and computes no depot modes for an IV model, which never read them). Recoverable at 42aec9686b.


@always_inline
def subject_dose[K: Int, //, S: Bool, T: Int = 1, C: Int = PKC_ALL](
    s: Spec[K], ind: Indiv[K], ar: NlmeArena, region: Int, rf: NF, ri: NI, r0: Int, r1: Int,
    every_row: Bool = False,
) -> SubjectDose[K, T, S, C]:
    """The subject's records [r0, r1) ready to run through the dosing-event engine at the individual parameters
    `ind` (jets of width K and order 1 + `S`, or third order for a third-order T): `record(r)` in row order gives
    each observation's concentration (nlme/pk.mojo `SubjectDose`); `every_row` runs the rows after the last
    observation too (PRED and IPRED of every record). Its state lives in region `region` (0, or 1 for a second run
    live at the same time) of the thread's workspace `ar` (lane nlme-gpu-frame-1). Lane pmx-gaps-2: at width MKX
    only, the estimated lag time and bioavailability of doses into CMT 1 (`SubjectDose.dose_params`, once per
    subject pass)."""
    comptime if K == MKX:
        var dose = SubjectDose[K, T, S, C](s.model, ind.pv, ar, region, rf, ri, r0, r1, every_row)
        if s.alag_k >= 0 or s.f_k >= 0:
            dose.dose_params(ind.pv, s.alag_k, s.f_k)
        return dose^
    else:
        return SubjectDose[K, T, S, C](s.model, ind.pv, ar, region, rf, ri, r0, r1, every_row)


@always_inline
def eta_grad[K: Int, //](s: Spec[K], ind: Indiv[K], f: JetN[K, 1]) -> Vec8:
    """g = df/deta from the jet's structural gradient."""
    comptime ZW = K + MC + MQ
    var g = Vec8(0.0)
    for a in range(s.q):
        var acc = Float32(0.0)
        for k in range(s.k):
            acc = ad(acc, ml(f.d[k], ind.dpv(k * ZW + s.zf + a)))
        g[a] = acc
    return g


@always_inline
def resid_var[K: Int, //](s: Spec[K], par: SubjectParams[K], f: Float32) -> Float32:
    """V(f) = sd_add^2 + sd_prop^2 f^2 (a term is zero when its model has none); lane pmx-gaps-2, at width MKX
    only: (sd_add + sd_prop f)^2 for the combined error whose standard deviations add."""
    comptime if K == MKX:
        if s.error == ERROR_COMBINED1:
            return sqr(ad(par.sd_add, ml(par.sd_prop, f)))
    return ad(sqr(par.sd_add), ml(sqr(par.sd_prop), sqr(f)))


@always_inline
def _vf[K: Int, //](s: Spec[K], par: SubjectParams[K], f: Float32) -> Float32:
    """dV/df = 2 sd_prop^2 f (lane pmx-gaps-2, width MKX: 2 sd_prop (sd_add + sd_prop f) for ERROR_COMBINED1; the
    second derivative 2 sd_prop^2 is the same for both combined forms)."""
    comptime if K == MKX:
        if s.error == ERROR_COMBINED1:
            return ml(Float32(2.0), ml(par.sd_prop, ad(par.sd_add, ml(par.sd_prop, f))))
    return ml(Float32(2.0), ml(sqr(par.sd_prop), f))


@always_inline
def _sig_vs[K: Int, //](s: Spec[K], par: SubjectParams[K], f: Float32, which: Int) -> Float32:
    """dV / d log sd for the sigma parameter `which` (phi order). Lane pmx-gaps-2, width MKX, ERROR_COMBINED1:
    2 sd_add (sd_add + sd_prop f) and 2 sd_prop f (sd_add + sd_prop f)."""
    comptime if K == MKX:
        if s.error == ERROR_COMBINED1:
            var w = ad(par.sd_add, ml(par.sd_prop, f))
            if which == 1:
                return ml(Float32(2.0), ml(ml(par.sd_prop, f), w))
            return ml(Float32(2.0), ml(par.sd_add, w))
    var prop = (s.error == ERROR_PROPORTIONAL) or (s.error != ERROR_ADDITIVE and which == 1)
    if prop:
        return ml(Float32(2.0), ml(sqr(par.sd_prop), sqr(f)))
    return ml(Float32(2.0), sqr(par.sd_add))


@always_inline
def _sig_vfs[K: Int, //](s: Spec[K], par: SubjectParams[K], f: Float32, which: Int) -> Float32:
    """d(dV/df) / d log sd: 4 sd_prop^2 f for the proportional sd, 0 otherwise. Lane pmx-gaps-2, width MKX,
    ERROR_COMBINED1: 2 sd_prop sd_add for the additive sd, 2 sd_prop (sd_add + 2 sd_prop f) for the proportional."""
    comptime if K == MKX:
        if s.error == ERROR_COMBINED1:
            if which == 1:
                return ml(Float32(2.0), ml(par.sd_prop, ad(par.sd_add, ml(Float32(2.0), ml(par.sd_prop, f)))))
            return ml(Float32(2.0), ml(par.sd_prop, par.sd_add))
    var prop = (s.error == ERROR_PROPORTIONAL) or (s.error != ERROR_ADDITIVE and which == 1)
    if prop:
        return ml(Float32(4.0), ml(sqr(par.sd_prop), f))
    return Float32(0.0)


@fieldwise_init
struct Inner(Copyable, Movable):
    # lane nlme-bits-1: the 32-byte-aligned `g` first, then the float words, so no padding follows `l` (an Inner
    # crosses `_inner_eval_called` through memory: nlme/jet.mojo NO IMPLICIT PADDING note); only the tail pads
    var g: Vec8
    var m: Mat5
    var l: Float32
    var ok: Bool


# CALLED, NOT INLINED (lane nlme-bits-1, 2026-11-30): `inner_search` reaches this body at three sites (the start, the
# restart at eta = 0, every line-search trial), each holding a whole dosing-engine state (SubjectDose: the modal jets,
# the engine workspace, the two mode sets; about 7-8 KB of thread-local storage). Inlined, every site kept its own
# copy in the kernel's frame, and CUDA reserves the frame for every resident thread of the device (the L40S: 142 SMs x
# 1536 threads), whatever the subject count: the objective launches ran out of device memory with 8 processes on one
# 46 GB L40S (tools/ops/nlme_side_diff.py, 2026-11-30). One called instantiation per K keeps one copy, live only for
# the call. Same bits: the ops are the family's pinned ones and no IEEE-exact fold crosses the call (nlme/jet.mojo
# module note, the third-order `_j*_called` precedent). Its result goes through `mut dst` (nlme/jet.mojo RULE beside
# `_jadd_called`: a by-value struct return from a `@no_inline` function lost bytes on the NVIDIA device). Lane
# nlme-gpu-frame-1: the dosing state itself now lives in the thread's workspace (region 0), passed as its three words.
@always_inline
def inner_eval[K: Int, //](s: Spec[K], par: SubjectParams[K], eta: Vec8, rf: NF, ri: NI, r0: Int, r1: Int,
                           scratch: NF, interaction: Bool, ar: NlmeArena) -> Inner:
    """l(eta), dl/deta and M at eta, from first-order jets. `interaction`:
    V at f(eta) (FOCEI); else V at the stored f(0) (FOCE). Its dosing run uses region 0 of the thread's workspace."""
    var dst = Inner(Vec8(0.0), mat5_zero(), Float32(0.0), True)
    _inner_eval_called(s, par, eta, rf, ri, r0, r1, scratch, interaction, ar.ew(), ar.jw(), dst)
    return dst^


@no_inline
def _inner_eval_called[K: Int, //](s: Spec[K], par: SubjectParams[K], eta: Vec8, rf: NF, ri: NI, r0: Int, r1: Int,
                                   scratch: NF, interaction: Bool, ew: JetWords, jw: JetWords,
                                   mut dst: Inner):
    """`inner_eval`'s one called body (its result in the caller's `dst`; the workspace as its two pointers)."""
    comptime WS = WS_STRIDE if K <= MK else WS_STRIDE3
    var res = Inner(Vec8(0.0), mat5_zero(), Float32(0.0), True)
    var ar = NlmeArena(ew, jw)
    var ind = individual(s, par, eta, ar, 0)
    if not ind.ok:
        res.ok = False
        res.l = nan32()
        dst = res^
        return
    var dose = subject_dose[False](s, ind, ar, 0, rf, ri, r0, r1)
    var fj = dose.jet()
    for r in range(r0, r1):
        var obs = _is_obs(ri, r)
        dose.record(rf, ri, r, obs, fj)
        if not obs:
            continue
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
            var vf = _vf(s, par, f)
            var r2iv = ml(sqr(rr), iv)
            lj = ad(r2iv, lg(v))
            a = ad(ml(Float32(-2.0), ml(rr, iv)), ml(sb(iv, ml(r2iv, iv)), vf))
            w = ad(iv, ml(Float32(0.5), ml(sqr(vf), sqr(iv))))
        else:
            var v0 = scratch[r * WS + W_F0]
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
    dst = res^


@always_inline
def inner_search[K: Int, //](s: Spec[K], par: SubjectParams[K], eta0: Vec8, rf: NF, ri: NI, r0: Int, r1: Int,
                             scratch: NF, interaction: Bool, ar: NlmeArena) -> Vec8:
    """eta-hat: Newton steps on l with the Hessian 2 M, each backtracked
    (Armijo, c = 1e-4) until l decreases; at most `maxinner` steps, stopping
    when the largest step component is below `inner_tol`. A start that is
    not finite starts at eta = 0."""
    var eta = eta0
    for a in range(s.q):
        if not is_finite32(eta[a]):
            eta = Vec8(0.0)
            break
    var cur = inner_eval(s, par, eta, rf, ri, r0, r1, scratch, interaction, ar)
    if not cur.ok:
        eta = Vec8(0.0)
        cur = inner_eval(s, par, eta, rf, ri, r0, r1, scratch, interaction, ar)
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
            var nxt = inner_eval(s, par, trial, rf, ri, r0, r1, scratch, interaction, ar)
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
def _f0_pass[K: Int, //](s: Spec[K], par: SubjectParams[K], rf: NF, ri: NI, r0: Int, r1: Int, scratch: NF,
                         ar: NlmeArena) -> Bool:
    """FOCE: the population prediction f(0) and df(0)/dz of every observation
    into the scratch (W_F0, W_F0Z): the residual variance's argument."""
    comptime ZW = K + MC + MQ
    comptime WS = WS_STRIDE if K <= MK else WS_STRIDE3
    comptime F0Z = W_FZ + ZW + MQ * ZW
    var ind = individual(s, par, Vec8(0.0), ar, 0)
    if not ind.ok:
        return False
    var dose = subject_dose[False](s, ind, ar, 0, rf, ri, r0, r1)
    var fj = dose.jet()
    for r in range(r0, r1):
        var obs = _is_obs(ri, r)
        dose.record(rf, ri, r, obs, fj)
        if not obs:
            continue
        scratch[r * WS + W_F0] = fj.v
        for z in range(s.zf):
            var acc = Float32(0.0)
            for k in range(s.k):
                acc = ad(acc, ml(fj.d[k], ind.dpv(k * ZW + z)))
            scratch[r * WS + F0Z + z] = acc
    return True


@always_inline
def _store_projection[K: Int, //](s: Spec[K], ind: Indiv[K], fj: JetN[K, 1], scratch: NF, r: Int):
    """df/dz (all ZW columns) and d2f / deta_a dz (rows a < q) of one
    observation into its scratch: the jet's structural derivatives chained
    through dP/dz and d2P/deta dz."""
    comptime ZW = K + MC + MQ
    comptime WS = WS_STRIDE if K <= MK else WS_STRIDE3
    comptime FEZ = W_FZ + ZW
    var nz = s.zf + s.q
    var base = r * WS
    scratch[base + W_F] = fj.v
    for z in range(nz):
        var acc = Float32(0.0)
        for k in range(s.k):
            acc = ad(acc, ml(fj.d[k], ind.dpv(k * ZW + z)))
        scratch[base + W_FZ + z] = acc
    for a in range(s.q):
        # c_l = sum_k f_kl dP_k/deta_a
        var cvec = Vec8(0.0)
        for l in range(s.k):
            var acc = Float32(0.0)
            for k in range(s.k):
                acc = ad(acc, ml(fj.h[hixk[K](k, l)], ind.dpv(k * ZW + s.zf + a)))
            cvec[l] = acc
        for z in range(nz):
            var acc = Float32(0.0)
            for l in range(s.k):
                acc = ad(acc, ml(cvec[l], ind.dpv(l * ZW + z)))
            for k in range(s.k):
                if Int(s.eta_of[k]) == a:
                    acc = ad(acc, ml(fj.d[k], ind.d2pv(k * ZW + z)))
            scratch[base + FEZ + a * ZW + z] = acc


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
def obs_terms[K: Int, //](s: Spec[K], par: SubjectParams[K], f: Float32, f0: Float32, y: Float32, interaction: Bool) -> ObsTerms:
    var rr = sb(y, f)
    if interaction:
        var v = resid_var(s, par, f)
        var iv = dv(Float32(1.0), v)
        var vf = _vf(s, par, f)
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
                    sb(iv, ml(r2, iv2)), ml(Float32(2.0), ml(rr, iv2)), -iv2, rr, iv, _vf(s, par, f0), f0)


@always_inline
def _sig_terms[K: Int, //](s: Spec[K], par: SubjectParams[K], t: ObsTerms, which: Int, interaction: Bool) -> SIMD[DType.float32, 4]:
    """(dl_j/ds, da/ds, dw/ds) for sigma parameter `which`; V at t.fv (f under
    interaction, f0 otherwise)."""
    var vs = _sig_vs(s, par, t.fv, which)
    var iv2 = sqr(t.iv)
    var r2 = sqr(t.rr)
    var y_out =SIMD[DType.float32, 4](0.0)
    y_out[0] = ml(sb(t.iv, ml(r2, iv2)), vs)
    if interaction:
        var vfs = _sig_vfs(s, par, t.fv, which)
        var iv3 = ml(iv2, t.iv)
        # da/ds = 2 r Vs/V^2 - r^2 Vfs/V^2 + 2 r^2 Vf Vs/V^3 + Vfs/V - Vf Vs/V^2
        var x = ml(Float32(2.0), ml(t.rr, ml(vs, iv2)))
        x = sb(x, ml(r2, ml(vfs, iv2)))
        x = ad(x, ml(Float32(2.0), ml(r2, ml(ml(t.vf, vs), iv3))))
        x = ad(x, ml(vfs, t.iv))
        x = sb(x, ml(ml(t.vf, vs), iv2))
        y_out[1] = x
        # dw/ds = -Vs/V^2 + Vf Vfs/V^2 - Vf^2 Vs/V^3
        var y = ml(-vs, iv2)
        y = ad(y, ml(ml(t.vf, vfs), iv2))
        y = sb(y, ml(ml(sqr(t.vf), vs), iv3))
        y_out[2] = y
    else:
        y_out[1] = ml(Float32(2.0), ml(t.rr, ml(iv2, vs)))
        y_out[2] = ml(-iv2, vs)
    return y_out


@always_inline
def _omega_entry[K: Int, //](s: Spec[K], par: SubjectParams[K], p: Int) -> SIMD[DType.int32, 4]:
    """(row, column) of OMEGA parameter p in L, and 1 when it is a diagonal
    (log) entry."""
    var y_out =SIMD[DType.int32, 4](0)
    if p < s.q:
        y_out[0] = Int32(p)
        y_out[1] = Int32(p)
        y_out[2] = Int32(1)
        return y_out
    var idx = s.q
    for a in range(1, s.q):
        for b in range(a):
            if idx == p:
                y_out[0] = Int32(a)
                y_out[1] = Int32(b)
                return y_out
            idx += 1
    return y_out


@always_inline
def _omega_grads[K: Int, //](s: Spec[K], par: SubjectParams[K], eta: Vec8, minv: Mat5, v: Vec8, implicit: Bool,
                 y_out: NF):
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
        y_out[base + p] = g


@always_inline
def _objective_tail[K: Int, //, LAPLACE: Bool](s: Spec[K], par: SubjectParams[K], ind: Indiv[K], eta: Vec8, le: Vec8,
                                               h: Mat5, lm: Mat5, dz: Array[Float32, K + MC],
                                               ds: SIMD[DType.float32, 2], interaction: Bool, rf: NF, ri: NI,
                                               r0: Int, r1: Int, scratch: NF, y_out: NF, ar: NlmeArena):
    """The objective's gradient part, after its value is written (`nlme_subject_objective_part`; moved out of the
    objective unchanged, lane nlme-fable-1): the trace terms, then `_objective_out`. `lm`: the Cholesky factor of M (FOCE, FOCEI) or of H/2 (Laplace); `h`: H (read by FOCE / FOCEI
    only); `le`, `dz`, `ds`: the final pass's dl/deta and direct z / sigma terms."""
    var minv = chol_inverse(lm, s.q)
    var u = Vec8(0.0)
    var tz = Array[Float32, K + MC](fill=Float32(0.0))
    var ts = SIMD[DType.float32, 2](0.0)
    comptime if LAPLACE:
        # ---- pass L: log|H/2|'s derivatives (third derivatives of the predictions)
        _laplace_trace(s, par, ind, rf, ri, r0, r1, scratch, minv, u, tz, ts, ar)
    else:
        _trace_m(s, par, rf, ri, r0, r1, scratch, interaction, minv, u, tz, ts)
    _objective_out[LAPLACE](s, par, eta, le, h, lm, minv, u, tz, ts, dz, ds, interaction, rf, ri, r0, r1, scratch,
                            y_out)


@always_inline
def _objective_out[K: Int, //, LAPLACE: Bool](s: Spec[K], par: SubjectParams[K], eta: Vec8, le: Vec8, h: Mat5,
                                              lm: Mat5, minv: Mat5, u: Vec8, tz: Array[Float32, K + MC],
                                              ts: SIMD[DType.float32, 2], dz: Array[Float32, K + MC],
                                              ds: SIMD[DType.float32, 2], interaction: Bool, rf: NF, ri: NI,
                                              r0: Int, r1: Int, scratch: NF, y_out: NF):
    """The gradient words from the trace terms (`u`, `tz`, `ts`): the implicit direction through eta-hat, the
    implicit terms and the outputs (`_objective_tail`'s second half, moved out unchanged; lane nlme-fable-1)."""
    # ---- v = H^-1 (dl/deta + dlog|M|/deta), the implicit function theorem's
    # direction through eta-hat. THE RULE (lane nlme-2): H positive definite ->
    # its Cholesky solve; H indefinite but nonsingular -> its pivoted LU solve,
    # still the exact derivative of eta-hat; H singular to float32 (no finite
    # LU) -> 2M, an approximation where eta-hat is not locally unique. Laplace
    # reaches here only with H/2 = lm positive definite.
    var rhs = Vec8(0.0)
    for a in range(s.q):
        rhs[a] = ad(le[a], u[a])
    var v: Vec8
    comptime if LAPLACE:
        v = chol_solve(lm, s.q, rhs)
        for a in range(s.q):
            v[a] = ml(Float32(0.5), v[a])
    else:
        var hl = h.copy()
        if chol5(hl, s.q):
            v = chol_solve(hl, s.q, rhs)
        else:
            v = Vec8(0.0)
            if not lu_solve5(h, s.q, rhs, v):
                v = chol_solve(lm, s.q, rhs)
                for a in range(s.q):
                    v[a] = ml(Float32(0.5), v[a])
    _implicit_and_out(s, par, eta, rf, ri, r0, r1, scratch, interaction, minv, v, dz, ds, tz, ts, y_out)


#: `nlme_subject_objective_part`'s PART: the whole objective; its value part only (the state the later parts need
#: goes to `carry`); its trace part only (carry in, the trace terms to carry); its gradient words only (from
#: `carry`). Lane nlme-fable-1.
comptime OBJ_PART_WHOLE = 0
comptime OBJ_PART_HEAD = 1
comptime OBJ_PART_TRACE = 2
comptime OBJ_PART_OUT = 3
#: words of one subject's carry between the parts: [0] 1.0 when a gradient is to follow the value part, [1 .. 9)
#: dl/deta, [9 .. 34) H/2 (before its factorisation), [34 .. 34 + K + MC) the direct z terms, [50], [51] the direct sigma
#: terms; from the trace part [52 .. 60) the eta trace terms u, [60 .. 60 + K + MC) the z ones, [76], [77] the sigma
#: ones
comptime NLME_CARRY = 80
comptime _CY_LE = 1
comptime _CY_LM = 9
comptime _CY_DZ = 34
comptime _CY_DS = 50
comptime _CY_U = 52
comptime _CY_TZ = 60
comptime _CY_TS = 76


def nlme_subject_objective[K: Int, //, LAPLACE: Bool = False](
    s: Spec[K], phi: NF, rf: NF, ri: NI, r0: Int, r1: Int, cov: NF, scratch: NF, eta_in: NF, eta_out: NF, y_out: NF,
    want_grad: Bool, ar: NlmeArena,
):
    """OFV_i into y_out[0] (its compensated low part into y_out[OUT_LO]) and
    dOFV_i/dphi into y_out[1 .. 1 + P) (when `want_grad`), eta-hat into
    eta_out[0 .. q). A subject whose parameters or objective are not finite
    writes NaN: the outer line search rejects the point. `ar`: the thread's
    workspace (nlme/jet.mojo `NlmeArena`; lane nlme-gpu-frame-1).

    `LAPLACE` (lane nlme-2) is the Laplace variant, run for METHOD_LAPLACE
    only (the backends pick it once per evaluation; its own device kernel):
    OFV_i = l(eta-hat) + log|OMEGA| + log|H/2| with H the exact Hessian of l in
    eta (V at f(eta): NONMEM's LAPLACIAN INTERACTION). Its outer gradient adds
    d log|H/2| / dp = tr(H^-1 dH/dp) (`_laplace_trace`, third derivatives of the
    predictions) and the implicit term through eta-hat, as FOCEI does with M.
    A subject whose H is not positive definite at eta-hat has no Laplace
    objective there: it writes NaN (the line search rejects the point)."""
    nlme_subject_objective_part[K, LAPLACE, OBJ_PART_WHOLE](s, phi, rf, ri, r0, r1, cov, scratch, eta_in, eta_out,
                                                            y_out, want_grad, ar, y_out)


@always_inline
def nlme_subject_objective_part[K: Int, LAPLACE: Bool, PART: Int, C: Int = PKC_ALL](
    s: Spec[K], phi: NF, rf: NF, ri: NI, r0: Int, r1: Int, cov: NF, scratch: NF, eta_in: NF, eta_out: NF, y_out: NF,
    want_grad: Bool, ar: NlmeArena, carry: NF,
):
    """`nlme_subject_objective`'s one body, whole or in its two parts (lane nlme-fable-1, 2026-11-30). A Metal
    library holds a kernel as one function and Apple's driver compiles it at the first launch: the width-MK Laplace
    objective as ONE kernel never finished that compile (900 s, killed), while a kernel holding its value part (the
    inner search and the final pass, the FOCEI kernel's class: 14 s) and a kernel holding its gradient part (the
    third-order trace pass and the gradient words: 13 s) each do (laptop GPU, Apple M4, metal 32023.883;
    ~/mojolearn-evidence/nlme-fable-1/exp-pA.txt). So the Apple device column launches the Laplace objective as three
    kernels in order (nlme/device_backend.mojo): OBJ_PART_HEAD writes the value words, eta-hat and the per-record
    scratch as the whole objective does, then the subject's `carry` words (NLME_CARRY of them: dl/deta, H/2, the
    direct z and sigma terms; word 0 says whether a gradient is to follow); OBJ_PART_TRACE reads
    H/2 back and factors it, rebuilds the individual parameters at eta-hat (the same call on the same words), runs the trace
    pass and carries its terms; OBJ_PART_OUT writes the gradient words from the carried terms (the trace pass and
    the gradient words in ONE kernel took 117 s to compile at MK, the trace pass alone 13 s: exp-e7.txt, exp-pA.txt). Every other column runs OBJ_PART_WHOLE, which never touches `carry`. Same bits: the parts are the
    whole body's statements in the whole body's order, and the carried words are copied exactly."""
    comptime ZW = K + MC + MQ
    comptime WS = WS_STRIDE if K <= MK else WS_STRIDE3
    comptime FEZ = W_FZ + ZW
    comptime F0Z = FEZ + MQ * ZW
    var par = subject_params(s, phi, cov)
    comptime if PART == OBJ_PART_TRACE or PART == OBJ_PART_OUT:
        comptime assert LAPLACE, "only the Laplace objective is launched in parts"
        comptime assert K + MC <= _CY_DS - _CY_DZ and K + MC <= _CY_TS - _CY_TZ and _CY_TS + 2 <= NLME_CARRY, "NLME_CARRY too small"
        if not (carry[0] == Float32(1.0)) or not par.ok:
            return
        var eta = Vec8(0.0)
        for a in range(s.q):
            eta[a] = eta_out[a]
        # H/2 as the value part formed it, factored again here (the same `chol5` on the same words)
        var lm = mat5_zero()
        comptime for i in range(MQ * MQ):
            lm[i] = carry[_CY_LM + i]
        if not chol5(lm, s.q):
            return
        var minv = chol_inverse(lm, s.q)
        var u = Vec8(0.0)
        var tz = Array[Float32, K + MC](fill=Float32(0.0))
        var ts = SIMD[DType.float32, 2](0.0)
        comptime if PART == OBJ_PART_TRACE:
            var ind = individual(s, par, eta, ar, 0)
            if not ind.ok:
                carry[0] = Float32(0.0)
                return
            # ---- pass L: log|H/2|'s derivatives (third derivatives of the predictions)
            # `C`: the trace kernel of the model's class (nlme/pk.mojo PKC_*) holds that class's closed forms only
            _laplace_trace[C](s, par, ind, rf, ri, r0, r1, scratch, minv, u, tz, ts, ar)
            comptime for a in range(8):
                carry[_CY_U + a] = u[a]
            comptime for z in range(K + MC):
                carry[_CY_TZ + z] = tz[z]
            carry[_CY_TS] = ts[0]
            carry[_CY_TS + 1] = ts[1]
        else:
            comptime for a in range(8):
                u[a] = carry[_CY_U + a]
            comptime for z in range(K + MC):
                tz[z] = carry[_CY_TZ + z]
            ts[0] = carry[_CY_TS]
            ts[1] = carry[_CY_TS + 1]
            var le = Vec8(0.0)
            comptime for a in range(8):
                le[a] = carry[_CY_LE + a]
            var dz = Array[Float32, K + MC](fill=Float32(0.0))
            comptime for z in range(K + MC):
                dz[z] = carry[_CY_DZ + z]
            var ds = SIMD[DType.float32, 2](0.0)
            ds[0] = carry[_CY_DS]
            ds[1] = carry[_CY_DS + 1]
            _objective_out[LAPLACE](s, par, eta, le, lm, lm, minv, u, tz, ts, dz, ds, True, rf, ri, r0, r1, scratch,
                                    y_out)
    else:
        comptime if PART == OBJ_PART_HEAD:
            carry[0] = Float32(0.0)
            comptime for i in range(MQ * MQ):
                carry[_CY_LM + i] = Float32(0.0)
        for p in range(OUT_STRIDE):
            y_out[p] = Float32(0.0)
        if not par.ok:
            y_out[0] = nan32()
            return
        comptime if not LAPLACE:
            if s.method == METHOD_FO:
                _subject_fo(s, par, rf, ri, r0, r1, scratch, eta_out, y_out, want_grad, ar)
                return
        var interaction: Bool
        comptime if LAPLACE:
            interaction = True
        else:
            interaction = s.method == METHOD_FOCEI
        if not interaction:
            if not _f0_pass(s, par, rf, ri, r0, r1, scratch, ar):
                y_out[0] = nan32()
                return
        var eta0 = Vec8(0.0)
        for a in range(s.q):
            eta0[a] = eta_in[a]
        var eta = inner_search(s, par, eta0, rf, ri, r0, r1, scratch, interaction, ar)
        for a in range(s.q):
            eta_out[a] = eta[a]
        # ---- final pass at eta-hat: second-order jets, scratch, l, dl/deta, M, H, direct z / sigma terms
        var ind = individual(s, par, eta, ar, 0)
        if not ind.ok:
            y_out[0] = nan32()
            return
        var dose = subject_dose[True](s, ind, ar, 0, rf, ri, r0, r1)
        var fj = dose.jet()
        # l in a compensated sum (lane nlme-2): the subject's OFV to float32^2
        var l = CSum(Float32(0.0), Float32(0.0))
        var le = Vec8(0.0)
        var m = mat5_zero()
        var h = mat5_zero()
        var dz = Array[Float32, K + MC](fill=Float32(0.0))
        var ds = SIMD[DType.float32, 2](0.0)
        for r in range(r0, r1):
            var obs = _is_obs(ri, r)
            dose.record(rf, ri, r, obs, fj)
            if not obs:
                continue
            _store_projection(s, ind, fj, scratch, r)
            var base = r * WS
            var f0 = scratch[base + W_F0] if not interaction else fj.v
            var t = obs_terms(s, par, fj.v, f0, rf[r * RF_STRIDE + RF_DV], interaction)
            l = cadd(l, t.lj)
            for i in range(s.q):
                var gi = scratch[base + W_FZ + s.zf + i]
                le[i] = ad(le[i], ml(t.a, gi))
                for j in range(s.q):
                    var gj = scratch[base + W_FZ + s.zf + j]
                    comptime if not LAPLACE:
                        m[i * MQ + j] = ad(m[i * MQ + j], ml(t.w, ml(gi, gj)))
                    var hij = ad(ml(t.b, ml(gi, gj)), ml(t.a, scratch[base + FEZ + i * ZW + s.zf + j]))
                    h[i * MQ + j] = ad(h[i * MQ + j], hij)
            if want_grad:
                for z in range(s.zf):
                    var lz = ml(t.a, scratch[base + W_FZ + z])
                    if not interaction:
                        var v0z = ml(t.vf, scratch[base + F0Z + z])
                        lz = ad(lz, ml(t.cl, v0z))
                    dz[z] = ad(dz[z], lz)
                for sgi in range(s.nsig):
                    var st = _sig_terms(s, par, t, sgi, interaction)
                    ds[sgi] = ad(ds[sgi], st[0])
        var lam_eta = matvec5(par.lam, s.q, eta)
        l = cadd(l, dot5(eta, lam_eta, s.q))
        for i in range(s.q):
            le[i] = ad(le[i], ml(Float32(2.0), lam_eta[i]))
            for j in range(s.q):
                comptime if not LAPLACE:
                    m[i * MQ + j] = ad(m[i * MQ + j], par.lam[i * MQ + j])
                h[i * MQ + j] = ad(h[i * MQ + j], ml(Float32(2.0), par.lam[i * MQ + j]))
        # lm: M (FOCE, FOCEI) or H/2 (Laplace), whose log-determinant enters the OFV
        var lm: Mat5
        comptime if LAPLACE:
            lm = mat5_zero()
            for i in range(s.q):
                for j in range(s.q):
                    var half = ml(Float32(0.5), h[i * MQ + j])
                    lm[i * MQ + j] = half
                    comptime if PART == OBJ_PART_HEAD:
                        # H/2 itself, before its factorisation, straight from the value (the note at the carry
                        # copies below): the later parts factor it again (`chol5` on the same words)
                        carry[_CY_LM + i * MQ + j] = half
        else:
            lm = m.copy()
        if not chol5(lm, s.q):
            y_out[0] = nan32()
            return
        var tot = cadd(cadd(l, par.logdet_om), chol_logdet(lm, s.q))
        y_out[0] = tot.hi
        y_out[OUT_LO] = tot.lo
        if not want_grad:
            return
        comptime if PART == OBJ_PART_HEAD:
            # the carry copies are unrolled (constant word indices), and the factor is not copied at all: H/2 goes
            # to the carry where it is formed and the later parts factor it again. Copying the Cholesky factor from
            # the local `lm` (a run-time loop over its 25 words, or the same copy unrolled) stored 0.0 for its
            # diagonal lm[0] and lm[6] and the right value for lm[5] on the Metal device (laptop GPU, metal
            # 32023.883, 2026-11-30: the gradient words came out NaN), although the library's IR loads and stores
            # each word; with two more scalar stores of lm[0] and lm[6] after the copy every word was right
            # (~/mojolearn-evidence/nlme-fable-1/native-nlme_lapmk_check.log, ir/chk_head.ll). Covered by
            # checks/native_tests/nlme_device_check.mojo test_device_and_host_laplace_same_bits / _probe.
            comptime for a in range(8):
                carry[_CY_LE + a] = le[a]
            comptime for z in range(K + MC):
                carry[_CY_DZ + z] = dz[z]
            carry[_CY_DS] = ds[0]
            carry[_CY_DS + 1] = ds[1]
            carry[0] = Float32(1.0)
        else:
            _objective_tail[LAPLACE](s, par, ind, eta, le, h, lm, dz, ds, interaction, rf, ri, r0, r1, scratch,
                                        y_out, ar)


@always_inline
def _trace_m[K: Int, //](s: Spec[K], par: SubjectParams[K], rf: NF, ri: NI, r0: Int, r1: Int, scratch: NF,
                         interaction: Bool, minv: Mat5, mut u: Vec8, mut tz: Array[Float32, K + MC],
                         mut ts: SIMD[DType.float32, 2]):
    """FOCE / FOCEI pass B: the trace terms (log|M|'s derivatives) over the
    scratch (nlme-1's body, moved out of the objective unchanged)."""
    comptime ZW = K + MC + MQ
    comptime WS = WS_STRIDE if K <= MK else WS_STRIDE3
    comptime FEZ = W_FZ + ZW
    comptime F0Z = FEZ + MQ * ZW
    for r in range(r0, r1):
        if not _is_obs(ri, r):
            continue
        var base = r * WS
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
                cross = ad(cross, ml(mg[a], scratch[base + FEZ + a * ZW + s.zf + c]))
            acc = ad(acc, ml(Float32(2.0), ml(t.w, cross)))
            u[c] = ad(u[c], acc)
        for z in range(s.zf):
            var wz = ml(t.wf, scratch[base + W_FZ + z])
            if not interaction:
                wz = ad(wz, ml(t.cw, ml(t.vf, scratch[base + F0Z + z])))
            var cross = Float32(0.0)
            for a in range(s.q):
                cross = ad(cross, ml(mg[a], scratch[base + FEZ + a * ZW + z]))
            tz[z] = ad(tz[z], ad(ml(wz, gmg), ml(Float32(2.0), ml(t.w, cross))))
        for sgi in range(s.nsig):
            var st = _sig_terms(s, par, t, sgi, interaction)
            ts[sgi] = ad(ts[sgi], ml(st[2], gmg))


@always_inline
def _implicit_and_out[K: Int, //](s: Spec[K], par: SubjectParams[K], eta: Vec8, rf: NF, ri: NI, r0: Int, r1: Int,
                                  scratch: NF, interaction: Bool, minv: Mat5, v: Vec8,
                                  dz: Array[Float32, K + MC], ds: SIMD[DType.float32, 2],
                                  tz: Array[Float32, K + MC], ts: SIMD[DType.float32, 2], y_out: NF):
    """Pass C, the implicit terms v' d(dl/deta)/dp, and the gradient words
    (nlme-1's body, moved out of the objective unchanged; `minv` is M^-1, or
    (H/2)^-1 for Laplace: OMEGA's trace term tr(minv dLam) is then
    d log|H/2| / dp, as H holds 2 OMEGA^-1)."""
    comptime ZW = K + MC + MQ
    comptime WS = WS_STRIDE if K <= MK else WS_STRIDE3
    comptime FEZ = W_FZ + ZW
    comptime F0Z = FEZ + MQ * ZW
    var iz = Array[Float32, K + MC](fill=Float32(0.0))
    var isg = SIMD[DType.float32, 2](0.0)
    for r in range(r0, r1):
        if not _is_obs(ri, r):
            continue
        var base = r * WS
        var f = scratch[base + W_F]
        var f0 = scratch[base + W_F0] if not interaction else f
        var t = obs_terms(s, par, f, f0, rf[r * RF_STRIDE + RF_DV], interaction)
        var vg = Float32(0.0)
        for a in range(s.q):
            vg = ad(vg, ml(v[a], scratch[base + W_FZ + s.zf + a]))
        for z in range(s.zf):
            var az = ml(t.b, scratch[base + W_FZ + z])
            if not interaction:
                az = ad(az, ml(t.ca, ml(t.vf, scratch[base + F0Z + z])))
            var cross = Float32(0.0)
            for a in range(s.q):
                cross = ad(cross, ml(v[a], scratch[base + FEZ + a * ZW + z]))
            iz[z] = ad(iz[z], ad(ml(az, vg), ml(t.a, cross)))
        for sgi in range(s.nsig):
            var st = _sig_terms(s, par, t, sgi, interaction)
            isg[sgi] = ad(isg[sgi], ml(st[1], vg))
    for z in range(s.zf):
        y_out[1 + z] = sb(ad(dz[z], tz[z]), iz[z])
    _omega_grads(s, par, eta, minv, v, True, y_out)
    var sbase = 1 + s.k + s.c + s.nom
    for sgi in range(s.nsig):
        y_out[sbase + sgi] = sb(ad(ds[sgi], ts[sgi]), isg[sgi])


@always_inline
def _third_l[K: Int, //](par: SubjectParams[K], t: ObsTerms) -> Float32:
    """c = d3 l_j / df3 with V at f (V = sd_add^2 + sd_prop^2 f^2, V''' = 0):
    -6 Vf/V^2 - 12 r Vf^2/V^3 + 6 r Vff/V^2 + 6 r^2 Vf Vff/V^3 - 6 r^2 Vf^3/V^4
    - 3 Vf Vff/V^2 + 2 Vf^3/V^3 (the derivative of `obs_terms`' b)."""
    var vf = t.vf
    var vff = ml(Float32(2.0), sqr(par.sd_prop))
    var iv2 = sqr(t.iv)
    var iv3 = ml(iv2, t.iv)
    var iv4 = sqr(iv2)
    var r = t.rr
    var r2 = sqr(r)
    var vf2 = sqr(vf)
    var vf3 = ml(vf2, vf)
    var c = ml(Float32(-6.0), ml(vf, iv2))
    c = sb(c, ml(Float32(12.0), ml(r, ml(vf2, iv3))))
    c = ad(c, ml(Float32(6.0), ml(r, ml(vff, iv2))))
    c = ad(c, ml(Float32(6.0), ml(r2, ml(ml(vf, vff), iv3))))
    c = sb(c, ml(Float32(6.0), ml(r2, ml(vf3, iv4))))
    c = sb(c, ml(Float32(3.0), ml(ml(vf, vff), iv2)))
    return ad(c, ml(Float32(2.0), ml(vf3, iv3)))


@always_inline
def _sig_b[K: Int, //](s: Spec[K], par: SubjectParams[K], t: ObsTerms, which: Int) -> Float32:
    """db/ds for sigma parameter `which` (b = d2 l_j / df2, V at f), with
    Vs = dV/ds, Vfs = dVf/ds, Vffs = dVff/ds:
    -2 Vs/V^2 + 4 r Vfs/V^2 - 8 r Vf Vs/V^3 - r^2 Vffs/V^2 + 2 r^2 Vff Vs/V^3
    + 4 r^2 Vf Vfs/V^3 - 6 r^2 Vf^2 Vs/V^4 + Vffs/V - Vff Vs/V^2 - 2 Vf Vfs/V^2
    + 2 Vf^2 Vs/V^3."""
    var vs = _sig_vs(s, par, t.fv, which)
    var vfs = _sig_vfs(s, par, t.fv, which)
    var prop = (s.error == ERROR_PROPORTIONAL) or (s.error != ERROR_ADDITIVE and which == 1)
    var vffs = ml(Float32(4.0), sqr(par.sd_prop)) if prop else Float32(0.0)
    var vf = t.vf
    var vff = ml(Float32(2.0), sqr(par.sd_prop))
    var iv = t.iv
    var iv2 = sqr(iv)
    var iv3 = ml(iv2, iv)
    var iv4 = sqr(iv2)
    var r = t.rr
    var r2 = sqr(r)
    var x = ml(Float32(-2.0), ml(vs, iv2))
    x = ad(x, ml(Float32(4.0), ml(r, ml(vfs, iv2))))
    x = sb(x, ml(Float32(8.0), ml(r, ml(ml(vf, vs), iv3))))
    x = sb(x, ml(r2, ml(vffs, iv2)))
    x = ad(x, ml(Float32(2.0), ml(r2, ml(ml(vff, vs), iv3))))
    x = ad(x, ml(Float32(4.0), ml(r2, ml(ml(vf, vfs), iv3))))
    x = sb(x, ml(Float32(6.0), ml(r2, ml(ml(sqr(vf), vs), iv4))))
    x = ad(x, ml(vffs, iv))
    x = sb(x, ml(ml(vff, vs), iv2))
    x = sb(x, ml(Float32(2.0), ml(ml(vf, vfs), iv2)))
    return ad(x, ml(Float32(2.0), ml(ml(sqr(vf), vs), iv3)))


@always_inline
def _laplace_trace[K: Int, //, C: Int = PKC_ALL](s: Spec[K], par: SubjectParams[K], ind: Indiv[K], rf: NF, ri: NI, r0: Int, r1: Int,
                               scratch: NF, a2: Mat5, mut u: Vec8, mut tz: Array[Float32, K + MC],
                               mut ts: SIMD[DType.float32, 2], ar: NlmeArena):
    """Laplace pass L (lane nlme-2): d log|H/2| / dtheta = tr(H^-1 dH/dtheta)
    = 0.5 tr(a2 dH/dtheta), a2 = (H/2)^-1, for every z (u: the etas, tz: the
    outer prediction parameters) and every sigma parameter (ts).

    H = sum_j (b_j g g' + a_j F) + 2 OMEGA^-1 (g = df/deta, F = d2f/deta2,
    a = dl_j/df, b = d2l_j/df2, c = d3l_j/df3). For a z or eta coordinate th:
      tr(a2 dH/dth) = sum_j [c f_th g'a2 g + 2 b g'a2 dg/dth + b f_th tr(a2 F)
                             + a tr(a2 dF/dth)],
    and for a sigma: sum_j [db/ds g'a2 g + da/ds tr(a2 F)]. The one new
    quantity is tr(a2 dF/dth), the third derivative of the prediction
    contracted with a2. Each structural parameter P_k depends on its one eta
    e_k only, so with S_ka = dP_k/deta_a (ind.dp), Q = S a2 S', Y_kl =
    sum_b a2[e_k, b] S_lb, D_k = a2[e_k, e_k] d2P_k/deta_e^2 and E_k the same
    coefficient for d3P_k/deta_e^2 dth (= dP_k/dth for an exponential eta,
    0 otherwise):
      tr(a2 dF/dth) = sum_m rho_m dP_m/dth + sum_k sig_k d2P_k/deta_e dth,
      rho_m = sum_kl Q_kl f_klm + sum_k f_km D_k + E_m f_m,  sig_k = 2 sum_l f_kl Y_kl,
    with f_k, f_kl, f_klm the third-order jet's structural derivatives, recomputed
    here at eta-hat (one pass over the doses, as the final pass). Every per-subject
    coefficient is formed once, before the observation loop."""
    comptime ZW = K + MC + MQ
    comptime WS = WS_STRIDE if K <= MK else WS_STRIDE3
    comptime FEZ = W_FZ + ZW
    # the third-order jet's lanes at this width (T3 at MK; lane pmx-gaps-1)
    comptime TW = T3 if K <= MK else T3K3
    var nz = s.zf + s.q
    # S a2 (K x q, row stride MQ), Q and Y (K x K, row stride K: at width MK the 5 x 5 layout of Mat5); lane
    # nlme-gpu-frame-1: in the thread's workspace (nlme/pk.mojo `NlmeArenaLayout` TRACE), zero-filled as the arrays
    # they were (Q and Y are read over all K x K entries)
    var sa = ar.ew() + NlmeArenaLayout[K].TRACE
    var qm = sa + K * MQ
    var ym = qm + K * K
    for i in range(NlmeArenaLayout[K].TRACE_WORDS):
        sa[i] = Float32(0.0)
    var dk = Vec8(0.0)
    var ec = Vec8(0.0)
    for k in range(s.k):
        for b in range(s.q):
            var acc = Float32(0.0)
            for a in range(s.q):
                acc = ad(acc, ml(ind.dpv(k * ZW + s.zf + a), a2[a * MQ + b]))
            sa[k * MQ + b] = acc
    for k in range(s.k):
        var e = Int(s.eta_of[k])
        for l in range(s.k):
            var acc = Float32(0.0)
            for b in range(s.q):
                acc = ad(acc, ml(sa[k * MQ + b], ind.dpv(l * ZW + s.zf + b)))
            qm[k * K + l] = acc
            if e >= 0:
                var y = Float32(0.0)
                for b in range(s.q):
                    y = ad(y, ml(a2[e * MQ + b], ind.dpv(l * ZW + s.zf + b)))
                ym[k * K + l] = y
        if e >= 0:
            dk[k] = ml(a2[e * MQ + e], ind.d2pv(k * ZW + s.zf + e))
            if Int(s.eta_kind[k]) == ETA_EXPONENTIAL:
                ec[k] = a2[e * MQ + e]
    var dose = subject_dose[True, TW, C](s, ind, ar, 0, rf, ri, r0, r1)
    var fj = dose.jet()
    for r in range(r0, r1):
        var obs = _is_obs(ri, r)
        dose.record(rf, ri, r, obs, fj)
        if not obs:
            continue
        var base = r * WS
        var f = scratch[base + W_F]
        var t = obs_terms(s, par, f, f, rf[r * RF_STRIDE + RF_DV], True)
        var c3 = _third_l(par, t)
        var g = Vec8(0.0)
        for a in range(s.q):
            g[a] = scratch[base + W_FZ + s.zf + a]
        var mg = matvec5(a2, s.q, g)
        var gag = dot5(g, mg, s.q)
        var traf = Float32(0.0)
        for a in range(s.q):
            for b in range(s.q):
                traf = ad(traf, ml(a2[a * MQ + b], scratch[base + FEZ + a * ZW + s.zf + b]))
        var rho = Vec8(0.0)
        comptime for mm in range(K):
            var acc = Float32(0.0)
            comptime for kk in range(K):
                comptime for ll in range(K):
                    comptime n3 = h3ixk[K](kk, ll, mm)
                    acc = ad(acc, ml(qm[kk * K + ll], fj.t[n3]))
            rho[mm] = acc
        for m in range(s.k):
            var acc = rho[m]
            for k in range(s.k):
                acc = ad(acc, ml(fj.h[hixk[K](k, m)], dk[k]))
            rho[m] = ad(acc, ml(ec[m], fj.d[m]))
        var sg = Vec8(0.0)
        for k in range(s.k):
            var acc = Float32(0.0)
            for l in range(s.k):
                acc = ad(acc, ml(fj.h[hixk[K](k, l)], ym[k * K + l]))
            sg[k] = ml(Float32(2.0), acc)
        for th in range(nz):
            var tth = Float32(0.0)
            for m in range(s.k):
                tth = ad(tth, ml(rho[m], ind.dpv(m * ZW + th)))
                tth = ad(tth, ml(sg[m], ind.d2pv(m * ZW + th)))
            var fth = scratch[base + W_FZ + th]
            var cross = Float32(0.0)
            for a in range(s.q):
                cross = ad(cross, ml(mg[a], scratch[base + FEZ + a * ZW + th]))
            var val = ml(c3, ml(fth, gag))
            val = ad(val, ml(Float32(2.0), ml(t.b, cross)))
            val = ad(val, ml(t.b, ml(fth, traf)))
            val = ad(val, ml(t.a, tth))
            if th < s.zf:
                tz[th] = ad(tz[th], val)
            else:
                u[th - s.zf] = ad(u[th - s.zf], val)
        for sgi in range(s.nsig):
            var st = _sig_terms(s, par, t, sgi, True)
            ts[sgi] = ad(ts[sgi], ad(ml(_sig_b(s, par, t, sgi), gag), ml(st[1], traf)))
    # tr(H^-1 .) = 0.5 tr(a2 .)
    for a in range(s.q):
        u[a] = ml(Float32(0.5), u[a])
    for z in range(s.zf):
        tz[z] = ml(Float32(0.5), tz[z])
    for sgi in range(s.nsig):
        ts[sgi] = ml(Float32(0.5), ts[sgi])


def _subject_fo[K: Int, //](s: Spec[K], par: SubjectParams[K], rf: NF, ri: NI, r0: Int, r1: Int, scratch: NF,
                            eta_out: NF, y_out: NF, want_grad: Bool, ar: NlmeArena):
    """FO: the model linearised at eta = 0 (module note)."""
    comptime ZW = K + MC + MQ
    comptime WS = WS_STRIDE if K <= MK else WS_STRIDE3
    comptime FEZ = W_FZ + ZW
    for a in range(s.q):
        eta_out[a] = Float32(0.0)
    var ind = individual(s, par, Vec8(0.0), ar, 0)
    if not ind.ok:
        y_out[0] = nan32()
        return
    var dose = subject_dose[True](s, ind, ar, 0, rf, ri, r0, r1)
    var fj = dose.jet()
    var m0 = mat5_zero()
    var bv = Vec8(0.0)
    var slv = CSum(Float32(0.0), Float32(0.0))   # compensated (lane nlme-2)
    for r in range(r0, r1):
        var obs = _is_obs(ri, r)
        dose.record(rf, ri, r, obs, fj)
        if not obs:
            continue
        _store_projection(s, ind, fj, scratch, r)
        var base = r * WS
        var v0 = resid_var(s, par, fj.v)
        var iv = dv(Float32(1.0), v0)
        var rr = sb(rf[r * RF_STRIDE + RF_DV], fj.v)
        slv = cadd(slv, lg(v0))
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
        y_out[0] = nan32()
        return
    var es = chol_solve(lm, s.q, bv)       # eta* = M0^-1 b
    var minv = chol_inverse(lm, s.q)
    var qv = cadd(slv, quad5(par.lam, s.q, es))   # the OFV's data and prior terms in one compensated sum
    var dz = Array[Float32, K + MC](fill=Float32(0.0))
    var ds = SIMD[DType.float32, 2](0.0)
    for r in range(r0, r1):
        if not _is_obs(ri, r):
            continue
        var base = r * WS
        var f = scratch[base + W_F]
        var v0 = resid_var(s, par, f)
        var iv = dv(Float32(1.0), v0)
        var iv2 = sqr(iv)
        var vf = _vf(s, par, f)
        var g = Vec8(0.0)
        for a in range(s.q):
            g[a] = scratch[base + W_FZ + s.zf + a]
        var e = sb(sb(rf[r * RF_STRIDE + RF_DV], f), dot5(g, es, s.q))
        var e2 = sqr(e)
        qv = cadd(qv, ml(e2, iv))
        if not want_grad:
            continue
        var mg = matvec5(minv, s.q, g)
        var gmg = dot5(g, mg, s.q)
        for z in range(s.zf):
            var fz = scratch[base + W_FZ + z]
            var gz = Float32(0.0)
            var cross = Float32(0.0)
            for a in range(s.q):
                var feza = scratch[base + FEZ + a * ZW + z]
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
    var tot = cadd(cadd(qv, par.logdet_om), chol_logdet(lm, s.q))
    y_out[0] = tot.hi
    y_out[OUT_LO] = tot.lo
    if not want_grad:
        return
    for z in range(s.zf):
        y_out[1 + z] = dz[z]
    _omega_grads(s, par, es, minv, Vec8(0.0), False, y_out)
    var sbase = 1 + s.k + s.c + s.nom
    for sgi in range(s.nsig):
        y_out[sbase + sgi] = ds[sgi]
