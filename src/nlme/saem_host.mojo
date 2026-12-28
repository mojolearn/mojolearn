# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SAEM'S HOST COLUMN (lane saem-1, 2026-11-29): every pass over the units
(chain, subject) or the subjects is one `host_parallelize` split running the
shared bodies of nlme/saem.mojo; every sum is the fixed pairwise tree of
nlme/reduce.mojo (nlme/host_backend.mojo host_column_sums). No device
context. The records are copied from the caller's (the FOCEI backend of the
same fit takes the caller's own)."""
from core.host_parallel import host_parallelize
from nlme.layout import (
    MK, MQ, OUT_STRIDE, OUT_LO, SP_Q, NLME_RECORD_WORK, NLME_VALUE_WORK, NLME_SUBJECT_WORK,
)
from nlme.reduce import cross_row
from nlme.records import NlmeRecords
from nlme.spec import spec_read, NF, NI
from nlme.host_backend import host_column_sums, NLME_HOST_SABOTAGE, _fp, _ip
from nlme.pk import HdWords
from nlme.arith import is_over32
from nlme.driver import saem_queue_refusal
from nlme.saem import SA_RADD
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant
from nlme.passes_columns import pas_host_arena
from nlme.saem import (
    saem_spec_read, saem_subject_init, saem_subject_design, saem_subject_mcmc, saem_subject_derivs,
    saem_subject_combine, saem_subject_is, saem_subject_is_combine, SA_STRIDE, SA_COLS, SA_W, DS_STRIDE, DS_COLS,
    SPAR_WORDS, IS_BLOCK, IS_STRIDE, SW_N1, SW_N2, SW_N3,
)
from nlme.saem_driver import SaemBackend, saem_objective_words


struct SaemHost[K: Int = MK, X: Bool = False](SaemBackend):
    """SAEM's host backend at the model's derivative width K (lane pmx-gaps-1; chosen once per fit) and the pass
    variant X (lane w802; nlme/pk.mojo `HdWords`: picked once per fit from the admitted records, X False the units
    as they were before the lane)."""
    var spec: List[Int32]
    var fs: List[Float32]
    var sw: List[Int32]
    var rf: List[Float32]
    var ri: List[Int32]
    var off: List[Int32]
    var cov: List[Float32]
    var ncov: Int
    var n_sub: Int
    var n_chain: Int
    var n_units: Int
    var q: Int
    var p: Int
    var seed_m: UInt64
    var seed_is: UInt64
    var bmask: List[Float32]
    var spar: List[Float32]
    var z: List[Float32]
    var ue: List[Float32]
    var st: List[Float32]
    var rows: List[Float32]
    var hess: List[Float32]
    var delta: List[Float32]
    var cm: List[Float32]
    var cm2: List[Float32]
    var cv: List[Float32]
    var gsub: List[Float32]
    var ids: List[Float32]   # lane w802, the X variant: the subjects' IDs, for `mcmc`'s refusal (else empty)

    def __init__(out self, var spec: List[Int32], var fs: List[Float32], var sw: List[Int32], rec: NlmeRecords,
                 p: Int, var bmask: List[Float32], n_chain: Int, seed_m: UInt64, seed_is: UInt64):
        self.q = Int(spec[SP_Q])
        self.ids = List[Float32]()
        comptime if Self.X:
            self.ids = rec.sub_id.copy()
        self.spec = spec^
        self.fs = fs^
        self.sw = sw^
        self.rf = rec.rf.copy()
        self.ri = rec.ri.copy()
        self.off = rec.sub_off.copy()
        self.cov = rec.sub_cov.copy()
        self.ncov = rec.ncov
        self.n_sub = rec.n_sub
        self.n_chain = n_chain
        self.n_units = n_chain * rec.n_sub
        self.p = p
        self.seed_m = seed_m
        self.seed_is = seed_is
        self.bmask = bmask^
        self.spar = List[Float32](length=SPAR_WORDS, fill=Float32(0.0))
        self.z = List[Float32](length=self.n_units * MQ, fill=Float32(0.0))
        self.ue = List[Float32](length=self.n_units * MQ, fill=Float32(0.0))
        self.st = List[Float32](length=self.n_units * SA_STRIDE, fill=Float32(0.0))
        self.rows = List[Float32](length=self.n_units * OUT_STRIDE, fill=Float32(0.0))
        self.hess = List[Float32]()
        self.delta = List[Float32](length=self.n_sub * OUT_STRIDE, fill=Float32(0.0))
        self.cm = List[Float32](length=self.n_sub * MQ, fill=Float32(0.0))
        self.cm2 = List[Float32](length=self.n_sub * MQ, fill=Float32(0.0))
        self.cv = List[Float32](length=self.n_sub * MQ, fill=Float32(0.0))
        self.gsub = List[Float32]()

    def _set(mut self, words: List[Float32]):
        for i in range(len(words)):  # driver-loop: over the parameter words (at most SPAR_WORDS)
            self.spar[i] = words[i]

    def design(mut self) raises -> List[Float32]:
        var sp = _ip(self.spec)
        var fsp = _fp(self.fs)
        var swp = _ip(self.sw)
        var par = _fp(self.spar)
        var cov = _fp(self.cov)
        var ncov = self.ncov
        var dsr = List[Float32](length=max(1, self.n_sub * DS_STRIDE), fill=Float32(0.0))
        var dsp = _fp(dsr)

        def subject(sidx: Int) {imm sp, imm fsp, imm swp, imm par, imm cov, imm ncov, imm dsp}:
            saem_subject_design(spec_read[Self.K, Self.X](sp, fsp), saem_spec_read(swp), par, cov.unsafe_offset(sidx * ncov),
                                dsp.unsafe_offset(sidx * DS_STRIDE))

        host_parallelize(subject, self.n_sub, self.n_sub * (DS_STRIDE + 32 * ncov))  # a logarithm a covariate
        var sums = host_column_sums(dsp, self.n_sub, DS_STRIDE, DS_COLS, -1)
        _ = dsr^
        return sums^

    def init_chains(mut self, spar: List[Float32]) raises:
        self._set(spar)
        var sp = _ip(self.spec)
        var fsp = _fp(self.fs)
        var swp = _ip(self.sw)
        var par = _fp(self.spar)
        var cov = _fp(self.cov)
        var ncov = self.ncov
        var zp = _fp(self.z)
        var n_sub = self.n_sub

        def unit(u: Int) {imm sp, imm fsp, imm swp, imm par, imm cov, imm ncov, imm zp, imm n_sub}:
            saem_subject_init(spec_read[Self.K, Self.X](sp, fsp), saem_spec_read(swp), par, cov.unsafe_offset((u % n_sub) * ncov), zp.unsafe_offset(u * MQ))

        host_parallelize(unit, self.n_units, self.n_units * NLME_SUBJECT_WORK)

    def mcmc(mut self, spar: List[Float32], it: Int) raises -> List[Float32]:
        self._set(spar)
        var sp = _ip(self.spec)
        var fsp = _fp(self.fs)
        var swp = _ip(self.sw)
        var par = _fp(self.spar)
        var rf = _fp(self.rf)
        var ri = _ip(self.ri)
        var off = _ip(self.off)
        var cov = _fp(self.cov)
        var ncov = self.ncov
        var zp = _fp(self.z)
        var uep = _fp(self.ue)
        var stp = _fp(self.st)
        var n_sub = self.n_sub
        var seed = self.seed_m

        def unit(u: Int) {imm sp, imm fsp, imm swp, imm par, imm rf, imm ri, imm off, imm cov, imm ncov, imm zp,
                          imm uep, imm stp, imm n_sub, imm seed, imm it}:
            var sidx = u % n_sub
            # the task's workspace on its stack (lane nlme-gpu-frame-1; nlme/passes_columns.mojo `pas_host_arena`)
            var aw = Array[Float32, HdWords[Self.X].WORDS](uninitialized=True)
            var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            saem_subject_mcmc[Self.X](spec_read[Self.K, Self.X](sp, fsp), saem_spec_read(swp), par, rf, ri, Int(off[unsafe_offset=sidx]), Int(off[unsafe_offset=sidx + 1]),
                              cov.unsafe_offset(sidx * ncov), seed, it, u, zp.unsafe_offset(u * MQ), uep.unsafe_offset(u * MQ), stp.unsafe_offset(u * SA_STRIDE),
                              pas_host_arena[Self.X](ap))
            _ = aw^

        # one task per (chain, subject): independent units across every core; an evaluation at the start and one a
        # proposal (kernel 1 one a draw, kernels 2 and 3 one a component)
        var evals = 1 + Int(self.sw[SW_N1]) + self.q * (Int(self.sw[SW_N2]) + Int(self.sw[SW_N3]))
        host_parallelize(unit, self.n_units, self.n_chain * Int(off[unsafe_offset=n_sub]) * evals * NLME_VALUE_WORK)
        var sums = host_column_sums(stp, self.n_units, SA_STRIDE, SA_COLS, -1)
        comptime if NLME_HOST_SABOTAGE:
            sums[SA_W] = sums[SA_W] * Float32(1.00000095367431640625)
        comptime if Self.X:
            # lane w802, THE OVERFLOW WORD (nlme/arith.mojo `over32`; the X variant alone): the residual sum is
            # +infinity where a unit's dosing queue overflowed at its chain's parameters (nlme/passes.mojo
            # `pas_data`) and no other unit was undefined. One compare of a sum this step returns; the units'
            # words are read again only to name the subject in the refusal
            if is_over32(sums[SA_RADD]):
                var who = nan_f64()
                for u in range(self.n_units):  # driver-loop: over the units' words (the refusal's path, once)
                    if is_over32(self.st[u * SA_STRIDE + SA_RADD]):
                        who = Float64(self.ids[u % self.n_sub])
                        break
                raise Error(saem_queue_refusal(it, who))
        return sums^

    def evaluate(mut self, phi: List[Float32], want_grad: Bool) raises -> List[Float32]:
        self._set(phi)
        var sp = _ip(self.spec)
        var fsp = _fp(self.fs)
        var swp = _ip(self.sw)
        var par = _fp(self.spar)
        var rf = _fp(self.rf)
        var ri = _ip(self.ri)
        var off = _ip(self.off)
        var cov = _fp(self.cov)
        var ncov = self.ncov
        var zp = _fp(self.z)
        var rp = _fp(self.rows)
        var n_sub = self.n_sub
        var p = self.p

        def unit(u: Int) {imm sp, imm fsp, imm swp, imm par, imm rf, imm ri, imm off, imm cov, imm ncov, imm zp,
                          imm rp, imm n_sub, imm p}:
            var sidx = u % n_sub
            var aw = Array[Float32, HdWords[Self.X].WORDS](uninitialized=True)
            var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            saem_subject_derivs[False, Self.X](spec_read[Self.K, Self.X](sp, fsp), saem_spec_read(swp), par, rf, ri, Int(off[unsafe_offset=sidx]),
                                       Int(off[unsafe_offset=sidx + 1]), cov.unsafe_offset(sidx * ncov), zp.unsafe_offset(u * MQ), rp.unsafe_offset(u * OUT_STRIDE), rp, p,
                                       pas_host_arena[Self.X](ap))
            _ = aw^

        host_parallelize(unit, self.n_units, self.n_chain * Int(off[unsafe_offset=n_sub]) * NLME_RECORD_WORK)
        var sums = host_column_sums(rp, self.n_units, OUT_STRIDE, OUT_STRIDE, OUT_LO)
        return saem_objective_words(sums, self.bmask, self.n_chain, want_grad)

    def accept(mut self) raises:
        pass

    def fim_step(mut self, spar: List[Float32], gamma: Float32, fim: Bool) raises -> List[Float32]:
        self._set(spar)
        var p = self.p
        var pp = p * p
        if fim and len(self.hess) < self.n_units * pp:
            self.hess = List[Float32](length=self.n_units * pp, fill=Float32(0.0))
            self.gsub = List[Float32](length=self.n_sub * pp, fill=Float32(0.0))
        var sp = _ip(self.spec)
        var fsp = _fp(self.fs)
        var swp = _ip(self.sw)
        var par = _fp(self.spar)
        var rf = _fp(self.rf)
        var ri = _ip(self.ri)
        var off = _ip(self.off)
        var cov = _fp(self.cov)
        var ncov = self.ncov
        var zp = _fp(self.z)
        var rp = _fp(self.rows)
        var hp = _fp(self.hess)
        var n_sub = self.n_sub

        def unit(u: Int) {imm sp, imm fsp, imm swp, imm par, imm rf, imm ri, imm off, imm cov, imm ncov, imm zp,
                          imm rp, imm hp, imm n_sub, imm p, imm pp}:
            var sidx = u % n_sub
            var aw = Array[Float32, HdWords[Self.X].WORDS](uninitialized=True)
            var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            saem_subject_derivs[True, Self.X](spec_read[Self.K, Self.X](sp, fsp), saem_spec_read(swp), par, rf, ri, Int(off[unsafe_offset=sidx]),
                                      Int(off[unsafe_offset=sidx + 1]), cov.unsafe_offset(sidx * ncov), zp.unsafe_offset(u * MQ), rp.unsafe_offset(u * OUT_STRIDE),
                                      hp.unsafe_offset(u * pp), p, pas_host_arena[Self.X](ap))
            _ = aw^

        if fim:
            host_parallelize(unit, self.n_units, self.n_chain * Int(off[unsafe_offset=n_sub]) * NLME_RECORD_WORK)
        var uep = _fp(self.ue)
        var dp = _fp(self.delta)
        var cmp = _fp(self.cm)
        var cm2p = _fp(self.cm2)
        var cvp = _fp(self.cv)
        var gp = _fp(self.gsub)
        var n_chain = self.n_chain
        var q = self.q

        def subject(sidx: Int) {imm n_sub, imm n_chain, imm q, imm p, imm gamma, imm fim, imm rp, imm hp, imm uep,
                                 imm dp, imm cmp, imm cm2p, imm cvp, imm gp}:
            saem_subject_combine(sidx, n_sub, n_chain, q, p, gamma, fim, rp, hp, uep, dp, cmp, cm2p, cvp, gp)

        host_parallelize(subject, self.n_sub, 2 * self.n_units * (q + (p + pp if fim else 0)))
        if not fim:
            return List[Float32]()
        return host_column_sums(gp, self.n_sub, pp, pp, -1)

    def fim_cross(mut self) raises -> List[Float32]:
        var p = self.p
        var prod = List[Float32](length=max(1, self.n_sub * p * p), fill=Float32(0.0))
        var pr = _fp(prod)
        var dp = _fp(self.delta)

        def row(sidx: Int) {imm dp, imm p, imm pr}:
            cross_row(dp, sidx, p, OUT_STRIDE, pr)

        host_parallelize(row, self.n_sub, 2 * self.n_sub * p * p)
        var sums = host_column_sums(pr, self.n_sub, p * p, p * p, -1)
        _ = prod^
        return sums^

    def cond_mean(mut self) raises -> List[Float32]:
        return self.cm.copy()

    def cond_var(mut self) raises -> List[Float32]:
        return self.cv.copy()

    def is_ll(mut self, phi: List[Float32], n_is: Int, nu: Int, ct: Float32) raises -> List[Float32]:
        self._set(phi)
        var n_blocks = (n_is + IS_BLOCK - 1) // IS_BLOCK
        var blocks = List[Float32](length=self.n_sub * n_blocks * IS_STRIDE, fill=Float32(0.0))
        var ll = List[Float32](length=self.n_sub, fill=Float32(0.0))
        var sp = _ip(self.spec)
        var fsp = _fp(self.fs)
        var par = _fp(self.spar)
        var rf = _fp(self.rf)
        var ri = _ip(self.ri)
        var off = _ip(self.off)
        var cov = _fp(self.cov)
        var ncov = self.ncov
        var cmp = _fp(self.cm)
        var cvp = _fp(self.cv)
        var bp = _fp(blocks)
        var lp = _fp(ll)
        var seed = self.seed_is

        def unit(u: Int) {imm sp, imm fsp, imm par, imm rf, imm ri, imm off, imm cov, imm ncov, imm cmp, imm cvp,
                          imm bp, imm seed, imm n_blocks, imm n_is, imm nu, imm ct}:
            var sidx = u // n_blocks
            var b = u % n_blocks
            var aw = Array[Float32, HdWords[Self.X].WORDS](uninitialized=True)
            var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            saem_subject_is[Self.X](spec_read[Self.K, Self.X](sp, fsp), par, rf, ri, Int(off[unsafe_offset=sidx]), Int(off[unsafe_offset=sidx + 1]), cov.unsafe_offset(sidx * ncov),
                            cmp.unsafe_offset(sidx * MQ), cvp.unsafe_offset(sidx * MQ), seed, sidx, b, n_is, nu, ct, bp.unsafe_offset(u * IS_STRIDE),
                            pas_host_arena[Self.X](ap))
            _ = aw^

        # one task per (subject, block of samples)
        host_parallelize(unit, self.n_sub * n_blocks, Int(off[unsafe_offset=self.n_sub]) * n_is * NLME_VALUE_WORK)

        def subject(sidx: Int) {imm n_blocks, imm bp, imm lp}:
            saem_subject_is_combine(sidx, n_blocks, bp, lp)

        host_parallelize(subject, self.n_sub, 64 * self.n_sub * n_blocks)  # an exponential a block
        var sums = host_column_sums(lp, self.n_sub, 1, 1, -1)
        comptime if NLME_HOST_SABOTAGE:
            sums[0] = sums[0] * Float32(1.00000095367431640625)
        _ = blocks^
        _ = ll^
        return sums^
