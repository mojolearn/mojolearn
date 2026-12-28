# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE OBSERVATION'S AND ONE SUBJECT'S SCALAR TERMS of the nonlinear mixed-effects objectives (lane nlme-1), shared
by every method's bodies (nlme/passes.mojo: FO, FOCE, FOCEI; nlme/laplace_hd.mojo: Laplace; nlme/saem.mojo).

NOTATION. For subject i with observations j, prediction f_j(eta), residual
r_j = y_j - f_j and residual variance V_j:

    l(eta) = sum_j (r_j^2 / V_j + log V_j) + eta' OMEGA^-1 eta

FOCEI (interaction): V_j = V(f_j(eta)); eta-hat minimises l;
    OFV_i = l(eta-hat) + log|OMEGA| + log|M|,
    M = OMEGA^-1 + sum_j (g_j g_j' / V_j + (dV_j/deta)(dV_j/deta)' / (2 V_j^2)),
    g_j = df_j / deta (the first-order approximation of half the Hessian of l).
FOCE: as FOCEI with V_j frozen at the population prediction f_j(0) (no
    eta-epsilon interaction); M = OMEGA^-1 + sum_j g_j g_j' / V_j.
FO: the model linearised at eta = 0: OFV_i = log|C_i| + r' C_i^-1 r with
    r = y - f(0), computed in q x q form: sum log V + log|OMEGA| + log|M0| +
    min_eta [sum (r - G eta)^2 / V + eta' OMEGA^-1 eta].
LAPLACE: V at f(eta) as FOCEI, the same eta-hat, OFV_i = l(eta-hat) + log|OMEGA| + log|H/2| with H the exact
    Hessian of l in eta.
(The constant n log 2 pi is left out, as NONMEM's OFV leaves it out.)

GRADIENTS ARE EXACT: the outer gradient follows eta-hat by the implicit function theorem,
dOFV/dp = D_p - v' d(dl/deta)/dp, v = H^-1 (dl/deta + dlog|M|/deta); every derivative of a prediction is a
directional derivative of an eight-word number (nlme/hd.mojo), never a jet over the structural parameters.

Here: the residual variance and its derivatives, the scalar terms of one observation (`obs_terms`, `_sig_terms`),
the inner evaluation's result (`Inner`) and OMEGA's gradient terms (`_omega_grads`). Every body is generic over the
width K of its `Spec[K]`; the pass bodies read the spec at the widest width, so one instantiation serves all.
"""
from nlme.arith import ml, ad, sb, dv, lg, sqr
from nlme.layout import (
    MQ, ERROR_ADDITIVE, ERROR_PROPORTIONAL, RI_EVID, RI_STRIDE, EVID_OBS, MKX, ERROR_COMBINED1,
)
from nlme.small_linalg import Mat5, Vec8, mat5_zero, matvec5
from nlme.spec import Spec, SubjectParams, NF, NI

# TOMBSTONE: MOJOLEARN_NLME_JETS (replaced on size by Andrew's direction, 2026-12-01) deleted 2026-12-01 by lane
# nlme-passes-1: the jet objective: `Indiv`, `individual`, `subject_dose`, `eta_grad`, `inner_eval`, `_inner_eval_called`, `inner_search`, `_f0_pass`, `_store_projection`, `nlme_subject_objective[LAPLACE]`, `_trace_m`, `_implicit_and_out`, `_third_l`, `_sig_b`, `_laplace_trace`, `_subject_fo` (second-order jets over the structural parameters, third order for the jet Laplace; one kernel a width); code recoverable at a2ac2eb1da.
# Restore: ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NLME_JETS.patch


# EARLIER TOMBSTONES of code that lived in files or functions deleted with the jets (kept verbatim: permanent record)
# (from nlme/pk.mojo at a2ac2eb1da)
# TOMBSTONE: nlme-1's own dosing code (`_mode_dose`, `pk_dose`: every earlier dose of the subject superposed in closed
# form at every observation, and nlme/subject.mojo `obs_jet`'s loop over the dose records since the last reset) deleted
# 2026-11-29 by lane pkpd-unify-1: the estimator runs the dosing-event engine of pkpd/engine.mojo (PK_METHOD_MODAL)
# with the modal state below. Recoverable at origin/lane/post090-integrate dd1866cf39 (nlme/pk.mojo,
# nlme/subject.mojo).
#
# (from nlme/jet.mojo at a2ac2eb1da)
# TOMBSTONE: `jet_words_of` (the address of a jet's own storage, 42aec9686b's third-order operand form) deleted
# 2026-11-30 by lane nlme-gpu-frame-1: the third-order ops pass their words through the workspace's op slots
# (`_third`). Recoverable at 42aec9686b.
# RESTORED 2026-11-30 by 34443620be for the Apple form only (`_third_own`: the Metal linker crashes on the op-slot form);
# the NVIDIA and AMD builds (device and host columns) keep the op slots (`_third_slots`). The tombstone above stays.
#
# (from nlme/subject.mojo at a2ac2eb1da)
# TOMBSTONE: `_modes_c` / `_modes_d` (the central and depot modes as ModesN values, handed to SubjectDose) deleted
# 2026-11-30 by lane nlme-gpu-frame-1: nlme/pk.mojo `PkModal` writes the modes straight into the thread's workspace
# (and computes no depot modes for an IV model, which never read them). Recoverable at 42aec9686b.


# TOMBSTONE: `obs_jet` (nlme-1's superposition of every dose since the last reset at each observation) deleted
# 2026-11-29 by lane pkpd-unify-1: every pass runs the subject's records through the one dosing-event engine
# (pkpd/engine.mojo) with the catalogue's modal state (`subject_dose`, nlme/pk.mojo `SubjectDose`). Recoverable at
# dd1866cf39.


@always_inline
def _is_obs(ri: NI, r: Int) -> Bool:
    return Int(ri[unsafe_offset=r * RI_STRIDE + RI_EVID]) == EVID_OBS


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
        y_out[unsafe_offset=base + p] = g
