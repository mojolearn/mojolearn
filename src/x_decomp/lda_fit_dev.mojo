# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""x_decomp/lda_fit.mojo's fit loop on resident device matrices (lane
py-runtime-b): the driver text of lda_fit.mojo on `DKit`. An online epoch
is `lda_online_pass_dev` (x_decomp/kit_device.mojo) on the fit's resident
X, components and Dirichlet expectation;
the E-step takes the FAST Apple fused kernel (`launch_lda_fused_ss`) where
Python's `_fused_estep_ss` did. GPU binding only."""
from std.math import inf
from x_decomp.cells import F32Ptr
from x_decomp.kit import (
    OP_ADD, OP_ADDS, OP_DIGAMMA, OP_DIV, OP_EXP, OP_LOGS, OP_MUL, OP_SCALE, OP_SUB, mat_from,
)
from x_decomp.kit_device import DKit, DMat, lda_online_pass_dev
from x_decomp.lda_fit import LDA_F64_EPS, LDA_FLT_MIN, LdaArgs, _OP_LGAMMA
from core.member_history import history_at
from x_decomp.fast_gates import LDA_FUSED_SS
# (the fused E-step, x_decomp/lda_fast.mojo, is fast-only: imported inside `_e_ss_dev`'s `comptime if LDA_FUSED_SS`
# branch, never here)
from x_decomp.resident import _ptr, pool_alloc, pool_free


def _online_epoch_dev(mut k: DKit, X: DMat, mut C: DMat, mut ED: DMat, a: LdaArgs,
                      mut draw: Int, mut nbi: Int) raises:
    # X, C and ED stay resident across epochs: the pass reads the fit's own
    # device copies (lane consol-n0-readmission; it used to take the host X,
    # re-upload it and send C and ED home and back every epoch). The values
    # are the same float32 words, so the bits are unchanged.
    lda_online_pass_dev(k, X, C, ED, a.bs, a.mdi, a.seed, draw, nbi, a.doc_prior, a.topic_prior, a.offset,
                        a.decay, a.tol, a.total)


def _e_ss_dev(mut k: DKit, X: DMat, ED: DMat, mut Dt: DMat, mut Et: DMat, a: LdaArgs, mut ss: DMat) raises -> Bool:
    """`_fused_estep_ss`: the FAST Apple fused E-step and statistics, or
    False (main's chain) past its caps or in any other build."""
    comptime if LDA_FUSED_SS:
        from x_decomp.lda_fast import LFS_BLOCKS, LFS_DPB, LFS_K_CAP, LFS_V_CAP, launch_lda_fused_ss
        var n = X.r
        var nc = ED.r
        var v = ED.c
        if n < 1 or nc < 1 or v < 1 or nc > LFS_K_CAP or v > LFS_V_CAP:
            return False
        var groups = min(LFS_BLOCKS, (n + LFS_DPB - 1) // LFS_DPB)
        var kv = nc * v
        if n * v > 2147483647 or groups * kv > 2147483647:
            return False
        ss = DMat(nc, v)
        var sid = pool_alloc(groups * kv)
        launch_lda_fused_ss(k.ctx, X.p(), ED.p(), Dt.p(), Et.p(), _ptr(sid, groups * kv), ss.p(), n, nc, v,
                            Float32(a.doc_prior), a.mdi, Float32(a.tol), groups)
        k.ctx.synchronize()
        pool_free(sid)
        return True
    else:
        return False


def dirichlet2_dev(mut k: DKit, A: DMat) raises -> DMat:
    return k.ew2(OP_SUB, k.ew1(OP_DIGAMMA, A, 0.0), k.ew1(OP_DIGAMMA, k.rowsum(A), 0.0))


def e_step_dev(mut k: DKit, X: DMat, ED: DMat, nc: Int, a: LdaArgs, cal: Bool, rnd: Bool, mut draw: Int,
                    mut ss: DMat) raises -> DMat:
    """`_e_step`: Dt returned; ss set when cal."""
    var n = X.r
    var Dt: DMat
    if rnd:
        draw += 1
        Dt = k.ew1(OP_SCALE, k.rand_gamma(n, nc, a.seed, 61 + draw, 100.0), 0.01)
    else:
        Dt = k.const(1.0, n, nc)
    var Et = k.ew1(OP_EXP, dirichlet2_dev(k, Dt), 0.0)
    var fused = False
    if cal:
        fused = _e_ss_dev(k, X, ED, Dt, Et, a, ss)
    if not fused:
        k.lda_rows(X, ED, Dt, Et, a.doc_prior, a.mdi, a.tol)
    if cal and not fused:
        var norm_phi = k.ew1(OP_ADDS, k.mm(Et, ED, False, False), LDA_F64_EPS)
        var R = k.ew2(OP_DIV, X, norm_phi)
        ss = k.ew2(OP_MUL, k.mm(Et, R, True, False), ED)
    return Dt^


def loglik_dev(mut k: DKit, prior: Float64, distr: DMat, dirich: DMat, size: Int) raises -> Float64:
    """`_loglik`."""
    var s1 = k.word(k.total(k.ew2(OP_MUL, k.ew1(OP_SCALE, k.ew1(OP_ADDS, distr, -prior), -1.0), dirich)))
    var lgp = k.word(k.ew1(_OP_LGAMMA, k.const(prior, 1, 1), 0.0))
    var s2 = k.word(k.total(k.ew1(OP_ADDS, k.ew1(_OP_LGAMMA, distr, 0.0), -lgp)))
    var lg_ps = k.word(k.ew1(_OP_LGAMMA, k.const(prior * Float64(size), 1, 1), 0.0))
    var s3 = k.word(k.total(k.ew1(OP_SCALE, k.ew1(OP_ADDS, k.ew1(_OP_LGAMMA, k.rowsum(distr), 0.0), -lg_ps), -1.0)))
    return s1 + s2 + s3


def perplexity_dev(mut k: DKit, X: DMat, Dt: DMat, C: DMat, a: LdaArgs) raises -> Float64:
    """`_perplexity(k, M, Dt)` (no sub-sampling) with `_approx_bound`."""
    var nc = C.r
    var v = X.c
    var ddt = dirichlet2_dev(k, Dt)
    var dcomp = dirichlet2_dev(k, C)
    var score = k.word(k.total(k.lda_bound(X, ddt, dcomp, LDA_FLT_MIN)))
    score += loglik_dev(k, a.doc_prior, Dt, ddt, nc)
    score += loglik_dev(k, a.topic_prior, C, dcomp, v)
    var word_cnt = k.word(k.total(X))
    if word_cnt == 0.0:
        return inf[DType.float64]()
    return k.word(k.ew1(OP_EXP, k.const(-score / word_cnt, 1, 1), 0.0))


def lda_fit_loop_dev[HIST: Bool = False](mut k: DKit, X: DMat, mut C: DMat, mut ED: DMat, a: LdaArgs, mut draw: Int,
                          mut nbi: Int) raises -> Int:
    """The fit loop; returns n_iter_. HIST (store_history, lane w530-t11b):
    each evaluation's perplexity, already read home by `perplexity_dev`, is
    the row [perplexity, iteration], as the host column's."""
    var nc = C.r
    var last = 0.0
    var have_last = False
    var it = 0
    for i in range(1, a.max_iter + 1):
        it = i
        if a.online:
            _online_epoch_dev(k, X, C, ED, a, draw, nbi)
        else:
            var ss = k.zeros(0, 0)
            _ = e_step_dev(k, X, ED, nc, a, True, True, draw, ss)
            C = k.ew1(OP_ADDS, ss, a.topic_prior)
            ED = k.ew1(OP_EXP, dirichlet2_dev(k, C), 0.0)
            nbi += 1
        if a.evaluate_every > 0 and i % a.evaluate_every == 0:
            var none = k.zeros(0, 0)
            var Dt = e_step_dev(k, X, ED, nc, a, False, False, draw, none)
            var bound = perplexity_dev(k, X, Dt, C, a)
            comptime if HIST:
                history_at(a.history)[].add(bound, Float64(i))
            if have_last and abs(last - bound) < a.perp_tol:
                break
            last = bound
            have_last = True
    return it


def lda_fit_dev_run(
    px: F32Ptr, pc: F32Ptr, pe: F32Ptr, n: Int, v: Int, nc: Int, a: LdaArgs, mut draw: Int, mut nbi: Int
) raises -> Int:
    """`lda_fit_run` on the resident kit."""
    if v < 1 or nc < 1 or n * v > 2147483647 or nc * v > 2147483647:
        raise Error("x_decomp: lda fit shape out of range")
    if a.online and a.bs < 1:
        raise Error("x_decomp: lda batch size")
    var it = 0
    var k = DKit()
    var X = k.upload(mat_from(px, n, v))
    var C = k.upload(mat_from(pc, nc, v))
    var ED = k.upload(mat_from(pe, nc, v))
    # store_history (lane w530-t11b): the variant chosen once per fit; 0 runs the old statements
    if a.history != 0:
        it = lda_fit_loop_dev[True](k, X, C, ED, a, draw, nbi)
    else:
        it = lda_fit_loop_dev(k, X, C, ED, a, draw, nbi)
    var hc = k.get(C)
    var he = k.get(ED)
    k.sync()
    for i in range(nc * v):
        pc.unsafe_store(i, hc.d[i])
        pe.unsafe_store(i, he.d[i])
    return it
