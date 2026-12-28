# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SAEM: THE PER-UNIT BODIES (lane saem-1, 2026-11-29). Stochastic
approximation EM (Kuhn and Lavielle 2005; Monolix; the R package saemix),
written once and run one device thread or one host task per unit by both
columns (nlme/saem_device.mojo, nlme/saem_host.mojo). A unit is one MCMC chain
of one subject: unit u = chain * n_sub + subject. The driver
(nlme/saem_driver.mojo) owns the iteration loop.

THE MISSING DATA. For a random effect that enters its parameter exponentially
(P = TV exp(eta)) the chain holds psi = log P (the mu-referenced individual
parameter, invariant to the population parameters); for an additive or
proportional random effect it holds eta itself. eta = psi - log TV(phi) for the
first kind. `saem_eta` converts.

THE SIMULATION STEP (saemix `estep`). Per iteration and unit, from the unit's
own counter-based streams (seed, iteration, unit): kernel 1 draws eta from
N(0, OMEGA) and accepts on the data ratio, n1 times; kernel 2 a random walk of
one component at a time (scale rw[a, 0]), n2 sweeps; kernel 3 a random walk of
a block of m components (m = it mod (q - 1) + 2, its members drawn once per
iteration for every unit, rotated through all q offsets; scale rw[a, m - 1]),
n3 times. Accepted / tried counts per component go to the unit's statistics;
the driver adapts rw after the launch (saemix's rule, both stages at once).

-2 LOG DENSITIES (constants left out, as the family's OFV): the data term
D = sum_j (r_j^2 / V_j + log V_j) over the subject's observations, the prior
R = eta' OMEGA^-1 eta (+ log|OMEGA| where it matters).

ARITHMETIC: the family's pinned float32 (nlme/arith.mojo), sums in record
order, so a unit's result is the same on every column and vendor.
"""
from nlme.arith import ml, ad, sb, dv, ex, lg, sq, sqr, is_finite32, nan32
from nlme.layout import (
    MK, MQ, MC, MP, hixk, ETA_ADDITIVE, COV_LINEAR, ERROR_COMBINED, RF_DV, RF_STRIDE, OUT_STRIDE,
    MKX, ERROR_COMBINED1,
)
from nlme.small_linalg import Mat5, Vec8, matvec5, dot5, quad5, lower_inverse
from nlme.spec import Spec, SubjectParams, subject_params, NF, NI, IVec8
from nlme.subject import resid_var, obs_terms, ObsTerms, _sig_terms, _sig_vs, _omega_entry, _is_obs
from nlme.diagnostics import nlme_normal, _uniform
from nlme.layout import ETA_EXPONENTIAL, ETA_PROPORTIONAL
from nlme.hd import NlmeArena, HPtr, hconst
from nlme.pk import HdDose, HdLayout
from nlme.passes import pas_seed, pas_data

# ---- SAEM words (Int32, one buffer per fit; nlme/saem_types.mojo saem_words)
comptime SW_NCHAIN = 0
comptime SW_NSUB = 1
comptime SW_N1 = 2           # kernel 1 (prior) draws per iteration
comptime SW_N2 = 3           # kernel 2 (one component) sweeps per iteration
comptime SW_N3 = 4           # kernel 3 (block) passes per iteration
comptime SW_PSI = 5          # MQ words: 1 when eta a's chain holds log P
comptime SW_ETAP = SW_PSI + MQ   # MQ words: the structural parameter of eta a
comptime SW_COVA = SW_ETAP + MQ  # MC words: 1 when covariate effect c is mu-referenced
comptime SW_WORDS = 24

# ---- the per-launch parameter words (float32): phi, then the random-walk scales
comptime SPAR_RW = OUT_STRIDE            # rw[a * MQ + m]: component a, block size m + 1
comptime SPAR_WORDS = OUT_STRIDE + MQ * MQ

# ---- one unit's statistics after its iteration (float32 words); [0, SA_STAT_COLS) are SA'd
comptime SA_W = 0                        # MQ: w_a, the regression target (psi minus the non-linear offsets, or eta)
comptime SA_WW = SA_W + MQ               # MQ x MQ: w_a w_b
comptime SA_XW = SA_WW + MQ * MQ         # MC x MQ: x_c w_b for a mu-referenced covariate c
comptime SA_RADD = SA_XW + MC * MQ       # sum (y - f)^2
comptime SA_RPROP = SA_RADD + 1          # sum ((y - f) / f)^2
comptime SA_STAT_COLS = SA_RPROP + 1
comptime SA_ACC1 = SA_STAT_COLS          # kernel 1 accepted, tried
comptime SA_TRY1 = SA_ACC1 + 1
comptime SA_ACC2 = SA_TRY1 + 1           # MQ: kernel 2 accepted per component
comptime SA_TRY2 = SA_ACC2 + MQ
comptime SA_ACC3 = SA_TRY2 + MQ          # MQ: kernel 3
comptime SA_TRY3 = SA_ACC3 + MQ
comptime SA_COLS = SA_TRY3 + MQ          # 94
comptime SA_STRIDE = 96

# ---- one subject's design row: x_c of the mu-referenced covariates and their products
comptime DS_X = 0
comptime DS_XX = MC
comptime DS_COLS = MC + MC * MC
comptime DS_STRIDE = DS_COLS

# ---- importance sampling: samples per unit (saemix's MM), words per unit (max log weight, scaled sum)
comptime IS_BLOCK = 100
comptime IS_STRIDE = 2


@fieldwise_init
struct SaemSpec(ImplicitlyCopyable, Movable):
    var n_chain: Int
    var n_sub: Int
    var n1: Int
    var n2: Int
    var n3: Int
    var psi: IVec8
    var etap: IVec8
    var cova: IVec8


@always_inline
def saem_spec_read(sw: NI) -> SaemSpec:
    var w = SaemSpec(Int(sw[unsafe_offset=SW_NCHAIN]), Int(sw[unsafe_offset=SW_NSUB]), Int(sw[unsafe_offset=SW_N1]), Int(sw[unsafe_offset=SW_N2]), Int(sw[unsafe_offset=SW_N3]),
                     IVec8(0), IVec8(-1), IVec8(0))
    for a in range(MQ):
        w.psi[a] = sw[unsafe_offset=SW_PSI + a]
        w.etap[a] = sw[unsafe_offset=SW_ETAP + a]
    for c in range(MC):
        w.cova[c] = sw[unsafe_offset=SW_COVA + c]
    return w


@always_inline
def saem_eta[K: Int, //](s: Spec[K], w: SaemSpec, par: SubjectParams[K], z: Vec8) -> Vec8:
    """eta from a chain state z (log P for an exponential random effect)."""
    var e = z
    for a in range(s.q):
        if w.psi[a] != Int32(0):
            e[a] = sb(z[a], par.logtv[Int(w.etap[a])])
    return e


@always_inline
def saem_z[K: Int, //](s: Spec[K], w: SaemSpec, par: SubjectParams[K], eta: Vec8) -> Vec8:
    var z = eta
    for a in range(s.q):
        if w.psi[a] != Int32(0):
            z[a] = ad(eta[a], par.logtv[Int(w.etap[a])])
    return z


@always_inline
def saem_data[K: Int, //, X: Bool](s: Spec[K], par: SubjectParams[K], eta: Vec8, rf: NF, ri: NI, r0: Int, r1: Int,
                                   ar: NlmeArena) -> Float32:
    """D(eta) = sum_j (r_j^2 / V_j + log V_j); NaN where the model is not defined. `ar`: the thread's workspace
    (nlme/pk.mojo `HdWords[X]`; `X` the pass's variant, lane w802). The value-only number of nlme/hd.mojo through
    the one catalogue (lane nlme-passes-1)."""
    var unused = SIMD[DType.float32, 2](0.0)
    return pas_data[X](s, par, eta, rf, ri, r0, r1, ar, False, unused)


@always_inline
def saem_resid[K: Int, //, X: Bool](s: Spec[K], par: SubjectParams[K], eta: Vec8, rf: NF, ri: NI, r0: Int, r1: Int,
                                    ar: NlmeArena) -> SIMD[DType.float32, 2]:
    """(sum (y - f)^2, sum ((y - f) / f)^2): the residual statistics of the
    additive and proportional error models' closed-form M-step."""
    var res = SIMD[DType.float32, 2](0.0)
    _ = pas_data[X](s, par, eta, rf, ri, r0, r1, ar, True, res)
    return res


@always_inline
def _mh(new: Float32, cur: Float32, u: Float32) -> Bool:
    """Metropolis-Hastings on -2 log densities: accept when new - cur < -2 log u.
    A proposal where the model is not defined is rejected; any defined
    proposal replaces an undefined current state."""
    if not is_finite32(new):
        return False
    if not is_finite32(cur):
        return True
    return sb(new, cur) < ml(Float32(-2.0), lg(u))


@fieldwise_init
struct SaemBlock(ImplicitlyCopyable, Movable):
    var m: Int        # block size
    var rot: Int      # rotations per pass
    var vk: IVec8     # the block's offsets


@always_inline
def saem_block_size(q: Int, it: Int) -> Int:
    """saemix's third-kernel block size at iteration `it` (1-based)."""
    if q <= 1:
        return 1
    return it % (q - 1) + 2


@always_inline
def saem_block(q: Int, it: Int, seed: UInt64, rep: Int) -> SaemBlock:
    """The third kernel's block at iteration `it`, pass `rep` of its
    n_kernel_iter[2] passes: when m < q, component 0 and m - 1 of 1 .. q - 1
    drawn without replacement (one draw per pass, the same for every unit: the
    stream of the iteration and pass), rotated through the q offsets; else the
    whole vector once (saemix `estep`, third stage: main_estep.R:66-68 draws
    `vk` inside the loop over the passes; lane final-pmx, was one draw per
    iteration shared by its passes)."""
    var b = SaemBlock(saem_block_size(q, it), 1, IVec8(0))
    if b.m >= q:
        for a in range(q):
            b.vk[a] = Int32(a)
        return b
    var pool = IVec8(0)
    for a in range(q - 1):
        pool[a] = Int32(a + 1)
    # pass 0 keeps the iteration's stream word; pass u takes the word u below it (unit streams are below 2^31,
    # nlme/saem_types.mojo saem_check, so no pass word meets one)
    var stream = (UInt64(it) << 32) | (UInt64(0xFFFFFFFF) - UInt64(rep))
    for j in range(b.m - 1):
        var left = q - 1 - j
        var u = _uniform(seed, stream, UInt64(j))
        var r = j + min(left - 1, Int(ml(u, Float32(left))))
        var t = pool[j]
        pool[j] = pool[r]
        pool[r] = t
        b.vk[j + 1] = pool[j]
    b.rot = q
    return b


def saem_subject_init[K: Int, //](s: Spec[K], w: SaemSpec, phi: NF, cov: NF, z: NF):
    """A chain's start: eta = 0 (log TV for an exponential random effect)."""
    var par = subject_params(s, phi, cov)
    for a in range(s.q):
        z[unsafe_offset=a] = par.logtv[Int(w.etap[a])] if w.psi[a] != Int32(0) else Float32(0.0)


def saem_subject_design[K: Int, //](s: Spec[K], w: SaemSpec, phi: NF, cov: NF, dst: NF):
    """One subject's mu-referenced covariate values x_c (log(x / ref) for a
    power effect, x - ref for an exponential one: d log TV / d theta_c,
    independent of theta) and their products, into dst[0 .. DS_COLS)."""
    var par = subject_params(s, phi, cov)
    var x = Vec8(0.0)
    for c in range(s.c):
        if w.cova[c] != Int32(0):
            x[c] = par.dlogtv[Int(s.cov_param[c]) * (K + MC) +s.k + c]
    for c in range(MC):
        dst[unsafe_offset=DS_X + c] = x[c]
        for d in range(MC):
            dst[unsafe_offset=DS_XX + c * MC + d] = ml(x[c], x[d])


def saem_subject_mcmc[K: Int, //, X: Bool](s: Spec[K], w: SaemSpec, spar: NF, rf: NF, ri: NI, r0: Int, r1: Int, cov: NF, seed: UInt64,
                      it: Int, unit: Int, z: NF, ue: NF, st: NF, ar: NlmeArena):
    """One unit's simulation step at iteration `it` (module note) from its
    state z (updated in place), then its eta into ue and its statistics into
    st[0 .. SA_COLS)."""
    for i in range(SA_STRIDE):
        st[unsafe_offset=i] = Float32(0.0)
    var par = subject_params(s, spar, cov)
    if not par.ok:
        st[unsafe_offset=SA_W] = nan32()
        return
    var rw = spar.unsafe_offset(SPAR_RW)
    var zc = Vec8(0.0)
    for a in range(s.q):
        zc[a] = z[unsafe_offset=a]
    var eta = saem_eta(s, w, par, zc)
    var ly = saem_data[X](s, par, eta, rf, ri, r0, r1, ar)
    var lp = quad5(par.lam, s.q, eta)
    var stream = (UInt64(it) << 32) | UInt64(unit)
    var c = UInt64(0)
    var acc1 = Float32(0.0)
    var try1 = Float32(0.0)
    var acc2 = Vec8(0.0)
    var try2 = Vec8(0.0)
    var acc3 = Vec8(0.0)
    var try3 = Vec8(0.0)
    # kernel 1: eta from the prior N(0, OMEGA) (eta = L xi); the prior cancels in the ratio
    for _ in range(w.n1):  # driver-loop: over kernel 1's draws (a setting)
        var xi = Vec8(0.0)
        for a in range(s.q):
            xi[a] = nlme_normal(seed, stream, c)
            c += 1
        var en = Vec8(0.0)
        for a in range(s.q):
            var acc = Float32(0.0)
            for b in range(a + 1):
                acc = ad(acc, ml(par.lchol[a * MQ + b], xi[b]))
            en[a] = acc
        var lyn = saem_data[X](s, par, en, rf, ri, r0, r1, ar)
        var u = _uniform(seed, stream, c * UInt64(2))
        c += 1
        try1 = ad(try1, Float32(1.0))
        if _mh(lyn, ly, u):
            eta = en
            ly = lyn
            lp = quad5(par.lam, s.q, en)
            acc1 = ad(acc1, Float32(1.0))
    # kernel 2: a random walk of one component at a time
    for _ in range(w.n2):  # driver-loop: over kernel 2's sweeps (a setting)
        for a in range(s.q):
            var en = eta
            en[a] = ad(eta[a], ml(rw[unsafe_offset=a * MQ], nlme_normal(seed, stream, c)))
            c += 1
            var lyn = saem_data[X](s, par, en, rf, ri, r0, r1, ar)
            var lpn = quad5(par.lam, s.q, en)
            var u = _uniform(seed, stream, c * UInt64(2))
            c += 1
            try2[a] = ad(try2[a], Float32(1.0))
            if _mh(ad(lyn, lpn), ad(ly, lp), u):
                eta = en
                ly = lyn
                lp = lpn
                acc2[a] = ad(acc2[a], Float32(1.0))
    # kernel 3: a random walk of a block of components
    if w.n3 > 0:
        for rep in range(w.n3):  # driver-loop: over kernel 3's passes (a setting)
            var blk = saem_block(s.q, it, seed, rep)
            for k2 in range(blk.rot):
                var en = eta
                for j in range(blk.m):
                    var comp = (Int(blk.vk[j]) + k2) % s.q
                    en[comp] = ad(eta[comp], ml(rw[unsafe_offset=comp * MQ + blk.m - 1], nlme_normal(seed, stream, c)))
                    c += 1
                var lyn = saem_data[X](s, par, en, rf, ri, r0, r1, ar)
                var lpn = quad5(par.lam, s.q, en)
                var u = _uniform(seed, stream, c * UInt64(2))
                c += 1
                var ok = _mh(ad(lyn, lpn), ad(ly, lp), u)
                if ok:
                    eta = en
                    ly = lyn
                    lp = lpn
                for j in range(blk.m):
                    var comp = (Int(blk.vk[j]) + k2) % s.q
                    try3[comp] = ad(try3[comp], Float32(1.0))
                    if ok:
                        acc3[comp] = ad(acc3[comp], Float32(1.0))
    var zn = saem_z(s, w, par, eta)
    for a in range(s.q):
        z[unsafe_offset=a] = zn[a]
        ue[unsafe_offset=a] = eta[a]
    # the regression targets: w_a = eta_a + (log THETA_k + sum of the mu-referenced effects) for an
    # exponential random effect (psi without the non-linear covariate offsets), eta_a otherwise
    var wv = Vec8(0.0)
    for a in range(s.q):
        if w.psi[a] != Int32(0):
            var k = Int(w.etap[a])
            var mu = spar[unsafe_offset=k]
            for e in range(s.c):
                if w.cova[e] != Int32(0) and Int(s.cov_param[e]) == k:
                    mu = ad(mu, ml(spar[unsafe_offset=s.k + e], par.dlogtv[k * (K + MC) +s.k + e]))
            wv[a] = ad(eta[a], mu)
        else:
            wv[a] = eta[a]
    for a in range(s.q):
        st[unsafe_offset=SA_W + a] = wv[a]
        for b in range(s.q):
            st[unsafe_offset=SA_WW + a * MQ + b] = ml(wv[a], wv[b])
    for e in range(s.c):
        if w.cova[e] != Int32(0):
            var x = par.dlogtv[Int(s.cov_param[e]) * (K + MC) +s.k + e]
            for b in range(s.q):
                st[unsafe_offset=SA_XW + e * MQ + b] = ml(x, wv[b])
    if s.error != ERROR_COMBINED:
        var rs = saem_resid[X](s, par, eta, rf, ri, r0, r1, ar)
        st[unsafe_offset=SA_RADD] = rs[0]
        st[unsafe_offset=SA_RPROP] = rs[1]
    st[unsafe_offset=SA_ACC1] = acc1
    st[unsafe_offset=SA_TRY1] = try1
    for a in range(s.q):
        st[unsafe_offset=SA_ACC2 + a] = acc2[a]
        st[unsafe_offset=SA_TRY2 + a] = try2[a]
        st[unsafe_offset=SA_ACC3 + a] = acc3[a]
        st[unsafe_offset=SA_TRY3 + a] = try3[a]


@always_inline
def _sig_hess[K: Int, //](s: Spec[K], par: SubjectParams[K], t: ObsTerms, i: Int, j: Int) -> Float32:
    """d2 l_j / ds_i ds_j for l = r^2 / V + log V, s the log residual sds:
    (-1/V^2 + 2 r^2 / V^3) V_i V_j + (1/V - r^2 / V^2) V_ij, V_ii = 2 V_i."""
    var vi = _sig_vs(s, par, t.fv, i)
    var vj = _sig_vs(s, par, t.fv, j)
    var iv2 = sqr(t.iv)
    var r2 = sqr(t.rr)
    var x = ml(ad(-iv2, ml(Float32(2.0), ml(r2, ml(iv2, t.iv)))), ml(vi, vj))
    comptime if K == MKX:
        # lane pmx-gaps-2: V = (a + b f)^2 (ERROR_COMBINED1): V_aa = V_a + 2 a^2, V_bb = V_b + 2 (b f)^2,
        # V_ab = 2 a b f (V_ii = 2 V_i and V_ab = 0 hold for the forms below only)
        if s.error == ERROR_COMBINED1:
            var bf = ml(par.sd_prop, t.fv)
            var vij = ml(Float32(2.0), ml(par.sd_add, bf))
            if i == j:
                vij = ad(vi, ml(Float32(2.0), sqr(par.sd_add if i == 0 else bf)))
            return ad(x, ml(sb(t.iv, ml(r2, iv2)), vij))
    if i == j:
        x = ad(x, ml(sb(t.iv, ml(r2, iv2)), ml(Float32(2.0), vi)))
    return x


@always_inline
def _acc(p: NF, i: Int, x: Float32):
    p[unsafe_offset=i] = ad(p[unsafe_offset=i], x)


def saem_subject_derivs[K: Int, //, H: Bool, X: Bool](s: Spec[K], w: SaemSpec, phi: NF, rf: NF, ri: NI, r0: Int, r1: Int, cov: NF, z: NF,
                                 row: NF, hess: NF, p: Int, ar: NlmeArena):
    """The unit's complete-data -2 log likelihood L = D + R + log|OMEGA| at
    its state z into row[0], dL/dphi into row[1 .. 1 + p), and (H) the
    Louis term H/2 - g g'/4 of its exact Hessian H = d2L/dphi2 into hess
    (p x p): the SAEM M-step's numerical objective and the stochastic
    approximation of the Fisher information.

    phi enters through log TV in the prior of the psi-held random effects
    (eta = psi - log TV), through the predictions of the other parameters
    (P depends on TV), through OMEGA and through SIGMA. Exact derivatives:
    the prediction jets (first, and second under H) chained through
    dP/dphi and d2P/dphi2 (P = base (dl dl' + d2 log TV), the second
    derivative of log TV non-zero only for a linear covariate effect)."""
    for i in range(OUT_STRIDE):
        row[unsafe_offset=i] = Float32(0.0)
    comptime if H:
        for i in range(p * p):
            hess[unsafe_offset=i] = Float32(0.0)
    var par = subject_params(s, phi, cov)
    if not par.ok:
        row[unsafe_offset=0] = nan32()
        return
    var zc = Vec8(0.0)
    for a in range(s.q):
        zc[a] = z[unsafe_offset=a]
    var eta = saem_eta(s, w, par, zc)
    var zf = s.zf
    var om0 = zf
    var sg0 = zf + s.nom
    var held = IVec8(0)
    for a in range(s.q):
        if w.psi[a] != Int32(0):
            held[Int(w.etap[a])] = Int32(1)
    # the individual parameters at eta: dP/dz of the parameters whose prediction moves with phi; base of d2P/dz2
    var pz = Array[Float32, K * (K + MC)](fill=Float32(0.0))
    var pb = Vec8(0.0)
    var ind_ok = True
    for k in range(s.k):
        var e = Int(s.eta_of[k])
        var kind = Int(s.eta_kind[k])
        var tv = par.tv[k]
        var pv = tv
        var dfac = tv
        if e >= 0 and kind == ETA_EXPONENTIAL:
            pv = ex(ad(par.logtv[k], eta[e]))
            dfac = pv
        elif e >= 0 and kind == ETA_PROPORTIONAL:
            pv = ml(tv, ad(Float32(1.0), eta[e]))
            dfac = pv
        elif e >= 0:
            pv = ad(tv, eta[e])
        if not (pv > Float32(0.0)) or not is_finite32(pv):
            ind_ok = False
        if held[k] != Int32(0):
            continue
        for zz in range(zf):
            pz[k * (K + MC) + zz] = ml(dfac, par.dlogtv[k * (K + MC) + zz])
        pb[k] = tv if (e >= 0 and kind == ETA_ADDITIVE) else pv
    if not ind_ok:
        row[unsafe_offset=0] = nan32()
        return
    # d2 log TV / d theta_c^2 of a linear covariate effect: -dterm^2
    var l2 = Vec8(0.0)
    for e in range(s.c):
        if Int(s.cov_kind[e]) == COV_LINEAR:
            l2[e] = -sqr(par.dlogtv[Int(s.cov_param[e]) * (K + MC) +s.k + e])
    var g = Array[Float32, MP](fill=Float32(0.0))
    var lsum = Float32(0.0)
    if True:
        # The sums over the observations from passes of eight-word numbers with unit directions on the structural
        # parameters (lane nlme-passes-1; nlme/passes.mojo `pas_seed`, punit), no jet: A_k = sum a f_k,
        # C_kl = sum (b f_k f_l + a f_kl), S_k = sum (da/ds) f_k; then the chains through dP/dz and d2P/dz2
        # (P = base (dl dl' + d2 log TV)).
        comptime ZK = K + MC
        var a1 = Vec8(0.0)
        var sks = Array[Float32, 2 * MKX](fill=Float32(0.0))
        var ckl = Array[Float32, MKX * MKX](fill=Float32(0.0))
        var z8 = Vec8(0.0)
        var sd: HPtr = ar.jw().unsafe_offset(HdLayout.SEED)
        comptime if not H:
            var k0 = 0
            while k0 < s.k:  # driver-loop: over the turns of seven lanes (two at eight parameters)
                _ = pas_seed[1](s, par, eta, False, k0, z8, z8, z8, z8, -1, -1, -1, sd, True, -1)
                var dose = HdDose[1, X](s.model, ar, rf, ri, r0, r1, s.alag_k, s.f_k)
                var fj = hconst[1](Float32(0.0))
                for r in range(r0, r1):
                    var obs = _is_obs(ri, r)
                    dose.record(rf, ri, r, obs, fj)
                    if not obs:
                        continue
                    var t = obs_terms(s, par, fj.w[0], fj.w[0], rf[unsafe_offset=r * RF_STRIDE + RF_DV], True)
                    if k0 == 0:
                        lsum = ad(lsum, t.lj)
                        for sgi in range(s.nsig):
                            var stt = _sig_terms(s, par, t, sgi, True)
                            g[sg0 + sgi] = ad(g[sg0 + sgi], stt[0])
                    for i in range(7):
                        if k0 + i < s.k:
                            a1[k0 + i] = ad(a1[k0 + i], ml(t.a, fj.w[1 + i]))
                k0 += 7
        else:
            var first = True
            for ks in range(s.k):
                for grp in range((s.k - ks + 2) // 3):
                    var tk = SIMD[DType.int32, 4](-1)
                    for i in range(3):
                        if ks + 3 * grp + i < s.k:
                            tk[i] = Int32(ks + 3 * grp + i)
                    _ = pas_seed[4](s, par, eta, False, 0, z8, z8, z8, z8, Int(tk[0]), Int(tk[1]), Int(tk[2]), sd,
                                    True, ks)
                    var dose = HdDose[4, X](s.model, ar, rf, ri, r0, r1, s.alag_k, s.f_k)
                    var fj = hconst[4](Float32(0.0))
                    for r in range(r0, r1):
                        var obs = _is_obs(ri, r)
                        dose.record(rf, ri, r, obs, fj)
                        if not obs:
                            continue
                        var t = obs_terms(s, par, fj.w[0], fj.w[0], rf[unsafe_offset=r * RF_STRIDE + RF_DV], True)
                        var f_s = fj.w[1]
                        if first:
                            lsum = ad(lsum, t.lj)
                        if first or grp == 0:
                            for sgi in range(s.nsig):
                                var stt = _sig_terms(s, par, t, sgi, True)
                                if first:
                                    g[sg0 + sgi] = ad(g[sg0 + sgi], stt[0])
                                    for sgj in range(sgi, s.nsig):
                                        _acc(hess, (sg0 + sgi) * p + sg0 + sgj, _sig_hess(s, par, t, sgi, sgj))
                                if grp == 0:
                                    sks[ks * 2 + sgi] = ad(sks[ks * 2 + sgi], ml(stt[1], f_s))
                        if grp == 0:
                            a1[ks] = ad(a1[ks], ml(t.a, f_s))
                        for i in range(3):
                            var l = Int(tk[i])
                            if l >= 0:
                                var x = ad(ml(t.b, ml(f_s, fj.w[2 + 2 * i])), ml(t.a, fj.w[3 + 2 * i]))
                                ckl[ks * MKX + l] = ad(ckl[ks * MKX + l], x)
                                if l != ks:
                                    ckl[l * MKX + ks] = ad(ckl[l * MKX + ks], x)
                    first = False
        for zz in range(zf):
            var acc = Float32(0.0)
            for k in range(s.k):
                acc = ad(acc, ml(a1[k], pz[k * ZK + zz]))
            g[zz] = ad(g[zz], acc)
        comptime if H:
            for zz in range(zf):
                for sgi in range(s.nsig):
                    var acc = Float32(0.0)
                    for k in range(s.k):
                        acc = ad(acc, ml(sks[k * 2 + sgi], pz[k * ZK + zz]))
                    _acc(hess, zz * p + sg0 + sgi, acc)
            for z1 in range(zf):
                var cl = Vec8(0.0)
                for l in range(s.k):
                    var acc = Float32(0.0)
                    for k in range(s.k):
                        acc = ad(acc, ml(ckl[k * MKX + l], pz[k * ZK + z1]))
                    cl[l] = acc
                for z2 in range(z1, zf):
                    var fzz = Float32(0.0)
                    for l in range(s.k):
                        fzz = ad(fzz, ml(cl[l], pz[l * ZK + z2]))
                    for k in range(s.k):
                        if held[k] == Int32(0):
                            fzz = ad(fzz, ml(ml(a1[k], pb[k]), ml(par.dlogtv[k * ZK + z1], par.dlogtv[k * ZK + z2])))
                    if z1 == z2 and z1 >= s.k:
                        var e = z1 - s.k
                        var k = Int(s.cov_param[e])
                        if Int(s.cov_kind[e]) == COV_LINEAR and held[k] == Int32(0):
                            fzz = ad(fzz, ml(ml(a1[k], pb[k]), l2[e]))
                    _acc(hess, z1 * p + z2, fzz)
    # ---- the prior: eta' Lam eta + log|OMEGA|, eta_a = psi_a - log TV_k(phi) for a psi-held eta
    var v = matvec5(par.lam, s.q, eta)
    lsum = ad(lsum, ad(dot5(eta, v, s.q), par.logdet_om))
    for zz in range(zf):
        var acc = Float32(0.0)
        for a in range(s.q):
            if w.psi[a] != Int32(0):
                acc = ad(acc, ml(v[a], par.dlogtv[Int(w.etap[a]) * (K + MC) +zz]))
        g[zz] = ad(g[zz], ml(Float32(-2.0), acc))
    # u = L' v (= L^-1 eta); with E_p = dL/dp one entry e at (i, j):
    #   d(eta' Lam eta)/dp = -2 e v_i u_j, d log|OMEGA| / dp = 2 on a (log) diagonal entry
    var u = Vec8(0.0)
    for j in range(s.q):
        var acc = Float32(0.0)
        for kk in range(s.q):
            acc = ad(acc, ml(par.lchol[kk * MQ + j], v[kk]))
        u[j] = acc
    for pi in range(s.nom):
        var ent = _omega_entry(s, par, pi)
        var i = Int(ent[0])
        var j = Int(ent[1])
        var diag = ent[2] != Int32(0)
        var e = par.lchol[i * MQ + i] if diag else Float32(1.0)
        var gg = ml(Float32(-2.0), ml(e, ml(v[i], u[j])))
        if diag:
            gg = ad(gg, Float32(2.0))
        g[om0 + pi] = gg
    comptime if H:
        var ai = lower_inverse(par.lchol, s.q)
        # z z: 2 E' Lam E + 2 sum_a v_a dterm^2 (eta_zz = -d2 log TV)
        for z1 in range(zf):
            for z2 in range(z1, zf):
                var acc = Float32(0.0)
                for a in range(s.q):
                    if w.psi[a] == Int32(0):
                        continue
                    var ea = par.dlogtv[Int(w.etap[a]) * (K + MC) +z1]
                    for b in range(s.q):
                        if w.psi[b] == Int32(0):
                            continue
                        acc = ad(acc, ml(ea, ml(par.lam[a * MQ + b], par.dlogtv[Int(w.etap[b]) * (K + MC) +z2])))
                acc = ml(Float32(2.0), acc)
                if z1 == z2 and z1 >= s.k:
                    var e = z1 - s.k
                    if Int(s.cov_kind[e]) == COV_LINEAR:
                        for a in range(s.q):
                            if w.psi[a] != Int32(0) and Int(w.etap[a]) == Int(s.cov_param[e]):
                                acc = sb(acc, ml(Float32(2.0), ml(v[a], l2[e])))
                _acc(hess, z1 * p + z2, acc)
        # z omega: 2 e sum_a E[a, z] (v_i Ai[j, a] + u_j Lam[a, i])
        for zz in range(zf):
            for pi in range(s.nom):
                var ent = _omega_entry(s, par, pi)
                var i = Int(ent[0])
                var j = Int(ent[1])
                var e = par.lchol[i * MQ + i] if ent[2] != Int32(0) else Float32(1.0)
                var acc = Float32(0.0)
                for a in range(s.q):
                    if w.psi[a] == Int32(0):
                        continue
                    var t2 = ad(ml(v[i], ai[j * MQ + a]), ml(u[j], par.lam[a * MQ + i]))
                    acc = ad(acc, ml(par.dlogtv[Int(w.etap[a]) * (K + MC) +zz], t2))
                _acc(hess, zz * p + om0 + pi, ml(Float32(2.0), ml(e, acc)))
        # omega omega: 2 e e' [u_j (v_i' Ai[j', i] + u_j' Lam[i, i']) + v_i u_j' Ai[j, i']] - 2 [p = p', diagonal] e v_i u_j
        for p1 in range(s.nom):
            var en1 = _omega_entry(s, par, p1)
            var i = Int(en1[0])
            var j = Int(en1[1])
            var d1 = en1[2] != Int32(0)
            var e1 = par.lchol[i * MQ + i] if d1 else Float32(1.0)
            for p2 in range(p1, s.nom):
                var en2 = _omega_entry(s, par, p2)
                var i2 = Int(en2[0])
                var j2 = Int(en2[1])
                var e2 = par.lchol[i2 * MQ + i2] if en2[2] != Int32(0) else Float32(1.0)
                var inner = ml(u[j], ad(ml(v[i2], ai[j2 * MQ + i]), ml(u[j2], par.lam[i * MQ + i2])))
                inner = ad(inner, ml(v[i], ml(u[j2], ai[j * MQ + i2])))
                var x = ml(ml(Float32(2.0), ml(e1, e2)), inner)
                if p1 == p2 and d1:
                    x = sb(x, ml(Float32(2.0), ml(e1, ml(v[i], u[j]))))
                _acc(hess, (om0 + p1) * p + om0 + p2, x)
    row[unsafe_offset=0] = lsum
    for i in range(p):
        row[unsafe_offset=1 + i] = g[i]
    comptime if H:
        for i in range(p):
            for j in range(i, p):
                var h = sb(ml(Float32(0.5), hess[unsafe_offset=i * p + j]), ml(Float32(0.25), ml(g[i], g[j])))
                hess[unsafe_offset=i * p + j] = h
                hess[unsafe_offset=j * p + i] = h


def saem_subject_combine(sidx: Int, n_sub: Int, n_chain: Int, q: Int, p: Int, gamma: Float32, fim: Bool,
                         rows: NF, hess: NF, ue: NF, delta: NF, cm: NF, cm2: NF, cv: NF, gsub: NF):
    """One subject's post-estimation step: the chains' mean of eta and eta^2
    stochastically approximated (step gamma) into the conditional mean cm and
    second moment cm2 (cv = cm2 - cm^2); under `fim` the chains' mean score
    into Delta_i (delta, OUT_STRIDE words, the score at offset 1) and the
    chains' mean Louis term into gsub (p x p). Chains in their fixed order."""
    var inv = dv(Float32(1.0), Float32(n_chain))
    for a in range(q):
        var m1 = Float32(0.0)
        var m2 = Float32(0.0)
        for ch in range(n_chain):  # driver-loop: over the subject's chains (a setting), fixed order
            var e = ue[unsafe_offset=(ch * n_sub + sidx) * MQ + a]
            m1 = ad(m1, e)
            m2 = ad(m2, sqr(e))
        m1 = ml(m1, inv)
        m2 = ml(m2, inv)
        var c1 = ad(cm[unsafe_offset=sidx * MQ + a], ml(gamma, sb(m1, cm[unsafe_offset=sidx * MQ + a])))
        var c2 = ad(cm2[unsafe_offset=sidx * MQ + a], ml(gamma, sb(m2, cm2[unsafe_offset=sidx * MQ + a])))
        cm[unsafe_offset=sidx * MQ + a] = c1
        cm2[unsafe_offset=sidx * MQ + a] = c2
        cv[unsafe_offset=sidx * MQ + a] = max(Float32(0.0), sb(c2, sqr(c1)))
    if not fim:
        return
    for i in range(p):
        var acc = Float32(0.0)
        for ch in range(n_chain):  # driver-loop: over the subject's chains (a setting), fixed order
            acc = ad(acc, rows[unsafe_offset=(ch * n_sub + sidx) * OUT_STRIDE + 1 + i])
        acc = ml(acc, inv)
        var d0 = delta[unsafe_offset=sidx * OUT_STRIDE + 1 + i]
        delta[unsafe_offset=sidx * OUT_STRIDE + 1 + i] = ad(d0, ml(gamma, sb(acc, d0)))
    var pp = p * p
    for i in range(pp):
        var acc = Float32(0.0)
        for ch in range(n_chain):  # driver-loop: over the subject's chains (a setting), fixed order
            acc = ad(acc, hess[unsafe_offset=(ch * n_sub + sidx) * pp + i])
        gsub[unsafe_offset=sidx * pp + i] = ml(acc, inv)


def saem_subject_is[K: Int, //, X: Bool](s: Spec[K], phi: NF, rf: NF, ri: NI, r0: Int, r1: Int, cov: NF, cm: NF, cv: NF, seed: UInt64,
                    subject: Int, block: Int, n_is: Int, nu: Int, ct: Float32, dst: NF, ar: NlmeArena):
    """One block of importance samples of one subject (samples
    [block IS_BLOCK, ...) of n_is): eta = m + sd T, T_a Student t with nu
    degrees of freedom (Z / sqrt(chi2_nu / nu)), m and sd^2 the conditional
    mean and variance (OMEGA_aa where the chains gave no spread); log weight
    lw = -(D + R + log|OMEGA|) / 2 - log q(eta). dst = (max lw, sum exp(lw -
    max)) in sample order (0 in dst[1]: no defined sample)."""
    dst[unsafe_offset=0] = Float32(0.0)
    dst[unsafe_offset=1] = Float32(0.0)
    var par = subject_params(s, phi, cov)
    if not par.ok:
        return
    var lo = block * IS_BLOCK
    var hi = min(n_is, lo + IS_BLOCK)
    var sd = Vec8(0.0)
    var lsd = Float32(0.0)
    for a in range(s.q):
        var om = Float32(0.0)
        for b in range(a + 1):
            om = ad(om, sqr(par.lchol[a * MQ + b]))
        var va = cv[unsafe_offset=a]
        var sda = sq(va) if va > ml(Float32(1.0e-12), om) else sq(om)
        sd[a] = sda
        lsd = ad(lsd, lg(sda))
    var nuf = Float32(nu)
    var half = ml(Float32(0.5), ad(nuf, Float32(1.0)))
    var stream = (UInt64(block) << 32) | UInt64(subject)
    var c = UInt64(0)
    var mx = Float32(0.0)
    var se = Float32(0.0)
    for _ in range(lo, hi):  # driver-loop: over one block's samples (IS_BLOCK)
        var eta = Vec8(0.0)
        var lq = Float32(0.0)
        for a in range(s.q):
            var zn = nlme_normal(seed, stream, c)
            c += 1
            var chi = Float32(0.0)
            for _ in range(nu):  # driver-loop: over the t draw's chi-square terms (a setting)
                chi = ad(chi, sqr(nlme_normal(seed, stream, c)))
                c += 1
            var tt = dv(zn, sq(dv(chi, nuf)))
            eta[a] = ad(cm[unsafe_offset=a], ml(sd[a], tt))
            lq = ad(lq, sb(ct, ml(half, lg(ad(Float32(1.0), dv(sqr(tt), nuf))))))
        lq = sb(lq, lsd)
        var d = saem_data[X](s, par, eta, rf, ri, r0, r1, ar)
        var rr = ad(quad5(par.lam, s.q, eta), par.logdet_om)
        var lw = sb(ml(Float32(-0.5), ad(d, rr)), lq)
        if not is_finite32(lw):
            continue
        if se == Float32(0.0):
            mx = lw
            se = Float32(1.0)
        elif lw > mx:
            se = ad(ml(se, ex(sb(mx, lw))), Float32(1.0))
            mx = lw
        else:
            se = ad(se, ex(sb(lw, mx)))
    dst[unsafe_offset=0] = mx
    dst[unsafe_offset=1] = se


def saem_subject_is_combine(sidx: Int, n_blocks: Int, blocks: NF, dst: NF):
    """-2 log sum_m exp(lw_m) of one subject over its blocks, in block order
    (NaN when no sample was defined)."""
    var mx = Float32(0.0)
    var se = Float32(0.0)
    for b in range(n_blocks):  # driver-loop: over the subject's sample blocks, fixed order
        var bm = blocks[unsafe_offset=(sidx * n_blocks + b) * IS_STRIDE]
        var bs = blocks[unsafe_offset=(sidx * n_blocks + b) * IS_STRIDE + 1]
        if not (bs > Float32(0.0)):
            continue
        if se == Float32(0.0):
            mx = bm
            se = bs
        elif bm > mx:
            se = ad(ml(se, ex(sb(mx, bm))), bs)
            mx = bm
        else:
            se = ad(se, ml(bs, ex(sb(bm, mx))))
    dst[unsafe_offset=sidx] = ml(Float32(-2.0), ad(mx, lg(se))) if se > Float32(0.0) else nan32()
