# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The typed model specification every subject body reads (lane nlme-1): the
spec words of nlme/layout.mojo decoded once per subject into registers, and
the subject-level quantities that do not depend on the etas (typical values
and their derivatives, OMEGA's factor and inverse, the residual standard
deviations). Typed Mojo only."""
from nlme.arith import ml, ad, sb, dv, ex, lg, is_finite32
from nlme.layout import (
    MK, MQ, MC, MZF, SP_MODEL, SP_METHOD, SP_ERROR, SP_K, SP_Q, SP_C, SP_OMFULL, SP_NSIG, SP_P,
    SP_MAXINNER, SP_NCOV, SP_ZF, SP_NOM, SP_ETA_OF, SP_ETA_KIND, SP_COV_PARAM, SP_COV_COL, SP_COV_KIND,
    FS_COV_REF, FS_INNER_TOL, COV_POWER, COV_EXPONENTIAL, COV_LINEAR, ERROR_ADDITIVE, ERROR_PROPORTIONAL,
    MKX, SP_ALAG_K, SP_F_K, SP_R_K, SP_D_K, SP_LOG_F, NLME_LOG_F_BIT, nlme_dose_word,
)
from nlme.small_linalg import Mat5, Vec8, mat5_zero, lower_inverse

comptime NF = MutPointer[Float32, MutAnyOrigin]
comptime NI = MutPointer[Int32, MutAnyOrigin]
comptime IVec8 = SIMD[DType.int32, 8]


@fieldwise_init
struct Spec[K: Int](ImplicitlyCopyable, Movable):
    """The decoded spec words at derivative width K (nlme/layout.mojo `model_width`; lane pmx-gaps-1): the
    width types every body that reads this spec (`SubjectParams[K]`, nlme/subject.mojo `Indiv[K]`, the jets)."""
    # lane nlme-bits-1: the 32-byte vectors first, then the Ints, then the 4- and 1-byte words, so no padding sits
    # between fields (a Spec crosses `_inner_eval_called` by reference: nlme/jet.mojo NO IMPLICIT PADDING note)
    var eta_of: IVec8
    var eta_kind: IVec8
    var cov_param: IVec8
    var cov_col: IVec8
    var cov_kind: IVec8
    var cov_ref: Vec8
    var model: Int
    var method: Int
    var error: Int
    var k: Int
    var q: Int
    var c: Int
    var nsig: Int
    var p: Int
    var maxinner: Int
    var ncov: Int
    var zf: Int
    var nom: Int
    var alag_k: Int        # lane pmx-gaps-2: ALAG1's structural parameter, -1 for none (read at width MKX only)
    var f_k: Int           # F1's, -1 for none. Lane w802, the X variant of a pass (`spec_read[K, True]`): the dose
    #                        word of F1, R1 and D1 (nlme/layout.mojo `nlme_dose_word`), 0 for none of the three, with
    #                        NLME_LOG_F_BIT where the prediction is log f
    var inner_tol: Float32
    var full: Bool


@always_inline
def spec_read[K: Int = MK, X: Bool = False](sp: NI, fs: NF) -> Spec[K]:
    """The spec words decoded. `X` (lane w802; nlme/pk.mojo `HdWords`): the X variant of a pass reads the modelled
    rate's and duration's parameters too, and hands the three of F1, R1 and D1 on in the one word `f_k`, which
    only the dosing state reads (nlme/pk.mojo `HdDose`); X False reads the words it read before the lane."""
    var s = Spec[K](
        IVec8(-1), IVec8(0), IVec8(0), IVec8(0), IVec8(0), Vec8(0.0),
        Int(sp[unsafe_offset=SP_MODEL]), Int(sp[unsafe_offset=SP_METHOD]), Int(sp[unsafe_offset=SP_ERROR]), Int(sp[unsafe_offset=SP_K]), Int(sp[unsafe_offset=SP_Q]),
        Int(sp[unsafe_offset=SP_C]), Int(sp[unsafe_offset=SP_NSIG]), Int(sp[unsafe_offset=SP_P]), Int(sp[unsafe_offset=SP_MAXINNER]),
        Int(sp[unsafe_offset=SP_NCOV]), Int(sp[unsafe_offset=SP_ZF]), Int(sp[unsafe_offset=SP_NOM]), -1, -1, fs[unsafe_offset=FS_INNER_TOL], sp[unsafe_offset=SP_OMFULL] != Int32(0),
    )
    comptime if K == MKX:
        s.alag_k = Int(sp[unsafe_offset=SP_ALAG_K])
        s.f_k = Int(sp[unsafe_offset=SP_F_K])
        comptime if X:
            s.f_k = nlme_dose_word(s.f_k, Int(sp[unsafe_offset=SP_R_K]), Int(sp[unsafe_offset=SP_D_K]))
            if sp[unsafe_offset=SP_LOG_F] != Int32(0):
                s.f_k |= NLME_LOG_F_BIT
    else:
        comptime if X:
            s.f_k = 0
    for k in range(K):
        s.eta_of[k] = sp[unsafe_offset=SP_ETA_OF + k]
        s.eta_kind[k] = sp[unsafe_offset=SP_ETA_KIND + k]
    for c in range(MC):
        s.cov_param[c] = sp[unsafe_offset=SP_COV_PARAM + c]
        s.cov_col[c] = sp[unsafe_offset=SP_COV_COL + c]
        s.cov_kind[c] = sp[unsafe_offset=SP_COV_KIND + c]
        s.cov_ref[c] = fs[unsafe_offset=FS_COV_REF + c]
    return s


@fieldwise_init
struct SubjectParams[K: Int](Copyable, Movable):
    """What one subject's bodies share at a given phi: the typical values
    (log and linear), d log TV_k / dz over the outer prediction parameters z
    (row k, K + MC columns: MZF at width MK), OMEGA's Cholesky factor L,
    OMEGA^-1, log|OMEGA|, and the residual standard deviations."""
    comptime ZF = Self.K + MC
    var tv: Vec8
    var logtv: Vec8
    var dlogtv: Array[Float32, Self.K * Self.ZF]
    var lchol: Mat5
    var lam: Mat5
    var logdet_om: Float32
    var sd_add: Float32
    var sd_prop: Float32
    var ok: Bool


@always_inline
def subject_params[K: Int, //](s: Spec[K], phi: NF, cov: NF) -> SubjectParams[K]:
    """Decode phi (layout in nlme/layout.mojo) for one subject whose
    covariates (its first record's values) are `cov[0 .. ncov)`."""
    comptime ZF = K + MC
    var par = SubjectParams[K](
        Vec8(0.0), Vec8(0.0), Array[Float32, K * ZF](fill=Float32(0.0)), mat5_zero(), mat5_zero(),
        Float32(0.0), Float32(0.0), Float32(0.0), True,
    )
    for k in range(s.k):
        par.logtv[k] = phi[unsafe_offset=k]
        par.dlogtv[k * ZF + k] = Float32(1.0)
    for c in range(s.c):
        var k = Int(s.cov_param[c])
        var th = phi[unsafe_offset=s.k + c]
        var x = cov[unsafe_offset=Int(s.cov_col[c])]
        var cref = s.cov_ref[c]
        var kind = Int(s.cov_kind[c])
        var term = Float32(0.0)
        var dterm = Float32(0.0)
        if kind == COV_POWER:
            # (x / ref) ** theta = exp(theta * log(x / ref))
            var lr = lg(dv(x, cref))
            term = ml(th, lr)
            dterm = lr
        elif kind == COV_EXPONENTIAL:
            var dx = sb(x, cref)
            term = ml(th, dx)
            dterm = dx
        else:
            # COV_LINEAR: log(1 + theta (x - ref)); d/dtheta = (x - ref) / (1 + theta (x - ref))
            var dx = sb(x, cref)
            var one = ad(Float32(1.0), ml(th, dx))
            if not (one > Float32(0.0)):
                par.ok = False
            term = lg(one)
            dterm = dv(dx, one)
        par.logtv[k] = ad(par.logtv[k], term)
        par.dlogtv[k * ZF + s.k + c] = dterm
    for k in range(s.k):
        par.tv[k] = ex(par.logtv[k])
        if not is_finite32(par.tv[k]) or not (par.tv[k] > Float32(0.0)):
            par.ok = False
    # OMEGA = L L': diagonal exp(phi), strict lower raw (full blocks)
    var om = s.k + s.c
    var ld = Float32(0.0)
    for a in range(s.q):
        var d = phi[unsafe_offset=om + a]
        par.lchol[a * MQ + a] = ex(d)
        ld = ad(ld, d)
    if s.full:
        var idx = om + s.q
        for a in range(1, s.q):
            for b in range(a):
                par.lchol[a * MQ + b] = phi[unsafe_offset=idx]
                idx += 1
    par.logdet_om = ad(ld, ld)
    var li = lower_inverse(par.lchol, s.q)
    # OMEGA^-1 = L^-T L^-1: entry (i, j) = sum_k Li[k, i] Li[k, j]
    for i in range(s.q):
        for j in range(s.q):
            var acc = Float32(0.0)
            for kk in range(s.q):
                acc = ad(acc, ml(li[kk * MQ + i], li[kk * MQ + j]))
            par.lam[i * MQ + j] = acc
    var sg = om + s.nom
    if s.error == ERROR_ADDITIVE:
        par.sd_add = ex(phi[unsafe_offset=sg])
    elif s.error == ERROR_PROPORTIONAL:
        par.sd_prop = ex(phi[unsafe_offset=sg])
    else:
        par.sd_add = ex(phi[unsafe_offset=sg])
        par.sd_prop = ex(phi[unsafe_offset=sg + 1])
    if not is_finite32(par.logdet_om):
        par.ok = False
    return par^
