# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST COLUMN of the nonlinear mixed-effects family (lane nlme-1): every
pass over the subjects is one `host_parallelize` split, one task per subject,
running the same bodies the device threads run (nlme/subject.mojo,
nlme/diagnostics.mojo); every subject sum is the fixed pairwise tree of
nlme/reduce.mojo, its chunks split across the cores. No device context."""
from core.host_parallel import host_parallelize
from nlme.layout import nlme_removed_defines
from nlme.layout import (
    MK, MQ, OUT_STRIDE, OUT_LO, DG_STRIDE, ST_STRIDE, SP_METHOD, METHOD_LAPLACE, NLME_OBJ_BOTH,
    SP_Q, SP_K, SP_NSIG,
)
from nlme.hd import HW
from nlme.laplace_hd import CW, lap_np2, lap_np3
from nlme.laplace_hd_columns import lap_host_evaluate
from nlme.reduce import red_chunks, red_pass_cell, cross_row
from nlme.records import NlmeRecords
from nlme.spec import Spec, spec_read, NF, NI
from nlme.diagnostics import nlme_subject_stats
from nlme.driver import NlmeBackend, nlme_first_over
from nlme.arith import is_over32
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant
from nlme.passes import PCW, PW, PRS, pas_np, TASK_DIAG, TASK_EBV
from nlme.passes_columns import pas_host_evaluate, pas_host_subject, pas_host_simulate
from nlme.passes_columns import pas_host_data, pas_host_fo_tangent  # lane w1120c: the data stages
from nlme.laplace_hd_columns import lap_host_data


# TOMBSTONE: MOJOLEARN_NLME_JETS (replaced on size by Andrew's direction, 2026-12-01) deleted 2026-12-01 by lane
# nlme-passes-1: `host_task_arena[K]`, `NlmeHost._objective[LAPLACE]` and the jet bodies' host tasks (diagnostics,
# EBV, simulation); code recoverable at a2ac2eb1da.
# Restore: ~/mojolearn-evidence/experiments-removed/MOJOLEARN_NLME_JETS.patch


@always_inline
def _fp(ref l: List[Float32]) -> NF:
    return NF(unsafe_from_address=Int(l.unsafe_ptr()))


@always_inline
def _ip(ref l: List[Int32]) -> NI:
    return NI(unsafe_from_address=Int(l.unsafe_ptr()))


def host_column_sums(src: NF, rows: Int, stride: Int, cols: Int, lo_col: Int) -> List[Float32]:
    """The fixed-tree sums of `cols` columns over `rows` rows (nlme/reduce.mojo;
    `lo_col` the OFV's low word, -1 for none)."""
    var res = List[Float32](length=cols, fill=Float32(0.0))
    if rows <= 0:
        return res^
    if rows == 1:
        for c in range(cols):  # driver-loop: over the columns
            res[c] = src[unsafe_offset=c]
        return res^
    var n = rows
    var cur = List[Float32]()
    var cp = src
    var cstride = stride
    while n > 1:  # driver-loop: over the passes of the tree (log64 of the rows)
        var m = red_chunks(n)
        var nxt = List[Float32](length=m * cols, fill=Float32(0.0))
        var np_ = _fp(nxt)
        var nn = n

        def cell(i: Int) {imm cp, imm cstride, imm nn, imm cols, imm np_, imm lo_col}:
            red_pass_cell(cp, cstride, nn, cols, np_, i, lo_col)

        host_parallelize(cell, m * cols, 4 * n * cols)  # a compensated sum's steps a word read
        cur = nxt^
        cp = _fp(cur)
        cstride = cols
        n = m
    for c in range(cols):  # driver-loop: over the columns
        res[c] = cur[c]
    return res^


struct NlmeHost[K: Int = MK, L: Int = NLME_OBJ_BOTH, X: Bool = False](NlmeBackend):
    """The host backend at derivative width K (lane pmx-gaps-1: the column instantiates it once per public call at
    the model's width, nlme/layout.mojo `model_width`).

    `L` (lane nlme-light-1) is which objective variant this instantiation compiles: NLME_OBJ_BOTH (the spec's method
    picks one per evaluation, as before), NLME_OBJ_PLAIN or NLME_OBJ_LAPLACE (the binary units of nlme/unit_*.mojo:
    a unit compiles only the variant it serves). An evaluation tests the same one Bool it tested before; the
    variant a unit does not compile refuses (unreachable: the routes pick the unit from the same method word).

    `X` (lane w802; nlme/pk.mojo `HdWords`): the pass variant every stage this backend runs is instantiated at,
    picked once per public call by the column from the admitted records. X False is the backend as it was before
    the lane (its one new field, `over_sub`, is set once at construction and never read)."""
    var spec: List[Int32]
    var fs: List[Float32]
    var rec: NlmeRecords
    var q: Int
    var p: Int
    var phi: List[Float32]
    var scratch: List[Float32]
    var eta_a: List[Float32]
    var eta_b: List[Float32]
    var acc_is_a: Bool
    var out: List[Float32]
    var dg: List[Float32]
    var st: List[Float32]
    var laplace: Bool            # lane nlme-2: the Laplace objective variant, read once at construction
    # lane laplace-scratch-1 (Laplace by directional passes; empty and zero for the other methods): the pass
    # results, the carry words and the fit's pass counts (nlme/laplace_hd.mojo), allocated once per fit
    var lap_r2: List[Float32]
    var lap_r3: List[Float32]
    var lap_carry: List[Float32]
    var lap_np2: Int
    var lap_np3: Int
    # lane nlme-passes-1 (empty and zero for Laplace): the pass results and the
    # carry words of FO / FOCE / FOCEI by directional passes (nlme/passes.mojo), allocated once per fit
    var pas_rp: List[Float32]
    var pas_carry: List[Float32]
    var pas_np: Int
    var over_sub: Int            # lane w802: `overflow_id`'s subject (ID order), -1 for none

    def __init__(out self, var spec: List[Int32], var fs: List[Float32], var rec: NlmeRecords, q: Int, p: Int):
        nlme_removed_defines()
        self.over_sub = -1
        self.laplace = Int(spec[SP_METHOD]) == METHOD_LAPLACE
        var np2 = 0
        var np3 = 0
        if Int(spec[SP_METHOD]) == METHOD_LAPLACE:
            np2 = lap_np2(Int(spec[SP_Q]))
            np3 = lap_np3(Int(spec[SP_Q]), Int(spec[SP_K]), Int(spec[SP_NSIG]))
        self.lap_np2 = np2
        self.lap_np3 = np3
        self.lap_r2 = List[Float32](length=rec.n_sub * np2 * HW, fill=Float32(0.0))
        self.lap_r3 = List[Float32](length=rec.n_sub * np3 * HW, fill=Float32(0.0))
        self.lap_carry = List[Float32](length=(rec.n_sub * CW if np2 > 0 else 0), fill=Float32(0.0))
        var npp = 0
        var ncw = rec.n_sub * PCW
        if Int(spec[SP_METHOD]) != METHOD_LAPLACE:
            npp = pas_np(Int(spec[SP_METHOD]), Int(spec[SP_Q]), Int(spec[SP_K]))
        self.pas_np = npp
        self.pas_rp = List[Float32](length=rec.n_sub * npp * PW, fill=Float32(0.0))
        self.pas_carry = List[Float32](length=ncw, fill=Float32(0.0))
        self.spec = spec^
        self.fs = fs^
        var n_sub = rec.n_sub
        var n_rec = rec.n_rec
        self.rec = rec^
        self.q = q
        self.p = p
        self.phi = List[Float32](length=OUT_STRIDE, fill=Float32(0.0))
        self.scratch = List[Float32](length=n_rec * PRS, fill=Float32(0.0))
        self.eta_a = List[Float32](length=n_sub * MQ, fill=Float32(0.0))
        self.eta_b = List[Float32](length=n_sub * MQ, fill=Float32(0.0))
        self.acc_is_a = True
        self.out = List[Float32](length=n_sub * OUT_STRIDE, fill=Float32(0.0))
        self.dg = List[Float32](length=n_rec * DG_STRIDE, fill=Float32(0.0))
        self.st = List[Float32](length=n_sub * ST_STRIDE, fill=Float32(0.0))

    def _acc(mut self) -> NF:
        return _fp(self.eta_a) if self.acc_is_a else _fp(self.eta_b)

    def _trial(mut self) -> NF:
        return _fp(self.eta_b) if self.acc_is_a else _fp(self.eta_a)

    def _set_phi(mut self, phi: List[Float32]):
        for i in range(len(phi)):  # driver-loop: over the outer parameters
            self.phi[i] = phi[i]

    def evaluate(mut self, phi: List[Float32], want_grad: Bool) raises -> List[Float32]:
        """One objective evaluation by directional passes (nlme/passes.mojo; Laplace: nlme/laplace_hd.mojo), the same
        code at every width, each stage split over its units across the cores; then the fixed-tree sums."""
        self._set_phi(phi)
        if self.laplace:
            lap_host_evaluate[Self.X](_ip(self.spec), _fp(self.fs), _fp(self.phi), _fp(self.rec.rf),
                              _ip(self.rec.ri), _ip(self.rec.sub_off), _fp(self.rec.sub_cov), self.rec.ncov,
                              self.rec.n_sub, self.lap_np2, self.lap_np3, self._acc(), self._trial(),
                              _fp(self.lap_r2), _fp(self.lap_r3), _fp(self.lap_carry), _fp(self.out),
                              want_grad)
        else:
            pas_host_evaluate[Self.X](_ip(self.spec), _fp(self.fs), _fp(self.phi), _fp(self.rec.rf), _ip(self.rec.ri),
                              _ip(self.rec.sub_off), _fp(self.rec.sub_cov), self.rec.ncov, self.rec.n_sub,
                              self.pas_np, self._acc(), self._trial(), _fp(self.scratch), _fp(self.pas_carry),
                              _fp(self.pas_rp), _fp(self.dg), _fp(self.st), _fp(self.out), want_grad)
        var outp = _fp(self.out)
        var sums = host_column_sums(outp, self.rec.n_sub, OUT_STRIDE, OUT_STRIDE, OUT_LO)
        comptime if Self.X:
            # lane w802, THE OVERFLOW WORD (nlme/arith.mojo `over32`; the X variant alone: an X False fit's queues
            # are the data's, refused at admission): one compare of the sum this evaluation returns; the first
            # time it is the overflow word the subject is found among the rows (once per fit)
            if is_over32(sums[0]) and self.over_sub < 0:
                self.over_sub = nlme_first_over(self.out, self.rec.n_sub)
        return sums^

    def overflow_id(self) -> Float64:
        if self.over_sub < 0:
            return nan_f64()
        return Float64(self.rec.sub_id[self.over_sub])

    def _pas_subject(mut self, task: Int, posthoc: Bool, residuals: Bool):
        """The arm's subject stage for the diagnostics or the EBV variances at the accepted etas."""
        pas_host_subject[Self.X](task, _ip(self.spec), _fp(self.fs), _fp(self.phi), _fp(self.rec.rf), _ip(self.rec.ri),
                         _ip(self.rec.sub_off), _fp(self.rec.sub_cov), self.rec.ncov, self.rec.n_sub, self._acc(),
                         self._trial(), _fp(self.scratch), _fp(self.pas_carry), _fp(self.out), _fp(self.dg),
                         _fp(self.st), posthoc, residuals)

    def accept(mut self) raises:
        self.acc_is_a = not self.acc_is_a

    def cross_products(mut self, p: Int) raises -> List[Float32]:
        var n_sub = self.rec.n_sub
        var prod = List[Float32](length=max(1, n_sub * p * p), fill=Float32(0.0))
        var pp = _fp(prod)
        var outp = _fp(self.out)

        def row(sidx: Int) {imm outp, imm p, imm pp}:
            cross_row(outp, sidx, p, OUT_STRIDE, pp)

        host_parallelize(row, n_sub, 2 * n_sub * p * p)
        var sums = host_column_sums(pp, n_sub, p * p, p * p, -1)
        _ = prod^
        return sums^

    def diagnostics(mut self, phi: List[Float32], posthoc: Bool, residuals: Bool) raises -> List[Float32]:
        self._set_phi(phi)
        self._pas_subject(TASK_DIAG, posthoc, residuals)
        return self.dg.copy()

    def stats(mut self, q: Int) raises -> List[Float32]:
        var ri = _ip(self.rec.ri)
        var off = _ip(self.rec.sub_off)
        var dgp = _fp(self.dg)
        var eta = self._acc()
        var stp = _fp(self.st)

        def subject(sidx: Int) {imm ri, imm off, imm dgp, imm eta, imm stp, imm q}:
            nlme_subject_stats(ri, dgp, Int(off[unsafe_offset=sidx]), Int(off[unsafe_offset=sidx + 1]), eta.unsafe_offset(sidx * MQ), q,
                               stp.unsafe_offset(sidx * ST_STRIDE))

        host_parallelize(subject, self.rec.n_sub, 8 * (self.rec.n_rec + q * self.rec.n_sub))
        return host_column_sums(stp, self.rec.n_sub, ST_STRIDE, 3 + 2 * q, -1)

    def ebv(mut self, phi: List[Float32], q: Int) raises -> List[Float32]:
        """One split over the subjects of the subject stage's EBV task into the stats buffer (read by `stats`
        before), then its fixed-tree sums."""
        self._set_phi(phi)
        self._pas_subject(TASK_EBV, False, False)
        return host_column_sums(_fp(self.st), self.rec.n_sub, ST_STRIDE, q, -1)

    def etas(mut self) raises -> List[Float32]:
        if self.acc_is_a:
            return self.eta_a.copy()
        return self.eta_b.copy()

    def set_etas(mut self, eta: List[Float32]) raises:
        # the caller's table becomes the accepted one (one copy, no per-word loop)
        if self.acc_is_a:
            self.eta_a = eta.copy()
        else:
            self.eta_b = eta.copy()

    def simulate(mut self, phi: List[Float32], seed: UInt64, n_rep: Int) raises -> List[Float32]:
        self._set_phi(phi)
        var n_rec = self.rec.n_rec
        var n_sub = self.rec.n_sub
        var sim = List[Float32](length=n_rep * n_rec, fill=Float32(0.0))
        # replicates 1 .. n_rep - 1 keep their etas here (lane nlme-sim-1; the device kernel's `eta_more`)
        var more = List[Float32](length=max(1, (n_rep - 1) * n_sub * MQ), fill=Float32(0.0))
        # one task per (replicate, subject): independent units across every core
        pas_host_simulate[Self.X](_ip(self.spec), _fp(self.fs), _fp(self.phi), _fp(self.rec.rf), _ip(self.rec.ri),
                          _ip(self.rec.sub_off), _fp(self.rec.sub_cov), self.rec.ncov, seed, self._acc(), _fp(more),
                          _fp(sim), n_sub, n_rep, n_rec)
        _ = more^
        return sim^

    def data_stage(mut self, word: Int, minus: Bool, scale: Float32) raises:
        """Lane w1120c: one split over the subjects of the method's data stage, over the state the last evaluation
        with the gradient left (its etas are the trial ones: no `accept` came between). The data run alone calls it."""
        if self.laplace:
            lap_host_data[Self.X](_ip(self.spec), _fp(self.fs), _fp(self.phi), _fp(self.rec.rf), _ip(self.rec.ri),
                                  _ip(self.rec.sub_off), _fp(self.rec.sub_cov), self.rec.ncov, self.rec.n_sub,
                                  self._trial(), _fp(self.lap_carry), _fp(self.lap_r3), _fp(self.dg), word, minus,
                                  scale)
        else:
            pas_host_data[Self.X](_ip(self.spec), _fp(self.fs), _fp(self.phi), _fp(self.rec.rf), _ip(self.rec.ri),
                                  _ip(self.rec.sub_off), _fp(self.rec.sub_cov), self.rec.ncov, self.rec.n_sub,
                                  self._trial(), _fp(self.scratch), _fp(self.pas_carry), _fp(self.pas_rp),
                                  _fp(self.dg), word, minus, scale)

    def fo_tangent(mut self, word: Int, along: List[Float32]) raises -> List[Float32]:
        """Audit w1120d: one split over the subjects of the first-order method's closed-form mixed derivative along
        `along` (phi's words), over the state the last evaluation left; the records' words. The data run alone calls it."""
        pas_host_fo_tangent[Self.X](_ip(self.spec), _fp(self.fs), _fp(self.phi), _fp(self.rec.rf), _ip(self.rec.ri),
                                    _ip(self.rec.sub_off), _fp(self.rec.sub_cov), self.rec.ncov, self.rec.n_sub,
                                    _fp(self.scratch), _fp(self.pas_carry), _fp(along), _fp(self.dg), word)
        return self.dg.copy()

    def data_words(mut self) raises -> List[Float32]:
        return self.dg.copy()
