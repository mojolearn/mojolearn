# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HOST COLUMN of the nonlinear mixed-effects family (lane nlme-1): every
pass over the subjects is one `host_parallelize` split, one task per subject,
running the same bodies the device threads run (nlme/subject.mojo,
nlme/diagnostics.mojo); every subject sum is the fixed pairwise tree of
nlme/reduce.mojo, its chunks split across the cores. No device context."""
from std.sys.compile import is_defined
from core.host_parallel import host_parallelize
from nlme.layout import (
    MK, MQ, nlme_ws_stride, OUT_STRIDE, OUT_LO, DG_STRIDE, ST_STRIDE, SP_METHOD, METHOD_LAPLACE, NLME_OBJ_BOTH,
    NLME_OBJ_PLAIN, NLME_OBJ_LAPLACE, NLME_LAPLACE_BUILT, SP_Q, SP_K, SP_NSIG, NLME_PASSES,
)
from nlme.hd import HW
from nlme.laplace_hd import CW, lap_np2, lap_np3
from nlme.laplace_hd_columns import lap_host_evaluate
from nlme.reduce import red_chunks, red_pass_cell, cross_row
from nlme.records import NlmeRecords
from nlme.spec import Spec, spec_read, NF, NI
from nlme.subject import nlme_subject_objective
from nlme.diagnostics import nlme_subject_diagnostics, nlme_subject_stats, nlme_subject_simulate, nlme_subject_ebv
from nlme.driver import NlmeBackend
from nlme.jet import NlmeArena
from nlme.pk import NlmeArenaLayout
from nlme.passes import PCW, PW, pas_np, TASK_DIAG, TASK_EBV
from nlme.passes_columns import pas_host_evaluate, pas_host_subject, pas_host_simulate


@always_inline
def host_task_arena[K: Int](p: NF) -> NlmeArena:
    """A host task's workspace over NlmeArenaLayout[K].WORDS words of its own at p (lane nlme-gpu-frame-1): the
    device layout's engine words, then its jet words: the same bodies read the same words."""
    return NlmeArena(p, p + NlmeArenaLayout[K].E)

#: The CPU identity gate's negative control (-D MOJOLEARN_HOST_SABOTAGE=1):
#: the host column's objective sums are scaled by (1 + 2^-20), so every fitted
#: value of the CPU column moves. Off in every shipped build.
comptime NLME_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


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
            res[c] = src[c]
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

        host_parallelize(cell, m * cols)
        cur = nxt^
        cp = _fp(cur)
        cstride = cols
        n = m
    for c in range(cols):  # driver-loop: over the columns
        res[c] = cur[c]
    return res^


struct NlmeHost[K: Int = MK, L: Int = NLME_OBJ_BOTH](NlmeBackend):
    """The host backend at derivative width K (lane pmx-gaps-1: the column instantiates it once per public call at
    the model's width, nlme/layout.mojo `model_width`).

    `L` (lane nlme-light-1) is which objective variant this instantiation compiles: NLME_OBJ_BOTH (the spec's method
    picks one per evaluation, as before), NLME_OBJ_PLAIN or NLME_OBJ_LAPLACE (the binary units of nlme/unit_*.mojo:
    a unit compiles only the variant it serves). An evaluation tests the same one Bool it tested before; the
    variant a unit does not compile refuses (unreachable: the routes pick the unit from the same method word)."""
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
    # lane laplace-scratch-1 (Laplace by directional passes; empty and zero for the other methods and in a jet
    # build, NLME_LAPLACE_BUILT): the pass
    # results, the carry words and the fit's pass counts (nlme/laplace_hd.mojo), allocated once per fit
    var lap_r2: List[Float32]
    var lap_r3: List[Float32]
    var lap_carry: List[Float32]
    var lap_np2: Int
    var lap_np3: Int
    # lane nlme-passes-1 (the arm -D MOJOLEARN_NLME_FAST_PASSES; empty and zero otherwise): the pass results and the
    # carry words of FO / FOCE / FOCEI by directional passes (nlme/passes.mojo), allocated once per fit
    var pas_rp: List[Float32]
    var pas_carry: List[Float32]
    var pas_np: Int

    def __init__(out self, var spec: List[Int32], var fs: List[Float32], var rec: NlmeRecords, q: Int, p: Int):
        self.laplace = Int(spec[SP_METHOD]) == METHOD_LAPLACE
        var np2 = 0
        var np3 = 0
        comptime if not NLME_LAPLACE_BUILT:
            if Int(spec[SP_METHOD]) == METHOD_LAPLACE:
                np2 = lap_np2(Int(spec[SP_Q]))
                np3 = lap_np3(Int(spec[SP_Q]), Int(spec[SP_K]), Int(spec[SP_NSIG]))
        self.lap_np2 = np2
        self.lap_np3 = np3
        self.lap_r2 = List[Float32](length=rec.n_sub * np2 * HW, fill=Float32(0.0))
        self.lap_r3 = List[Float32](length=rec.n_sub * np3 * HW, fill=Float32(0.0))
        self.lap_carry = List[Float32](length=(rec.n_sub * CW if np2 > 0 else 0), fill=Float32(0.0))
        var npp = 0
        var ncw = 0
        comptime if NLME_PASSES:
            ncw = rec.n_sub * PCW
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
        self.scratch = List[Float32](length=n_rec * nlme_ws_stride(Self.K), fill=Float32(0.0))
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
        self._set_phi(phi)
        # one Bool per evaluation picks the objective variant (lane nlme-2): FO,
        # FOCE and FOCEI run the variant without the Laplace code; lane nlme-light-1: a unit's instantiation
        # (L >= 0) compiles only its own variant
        if self.laplace:
            # lane laplace-scratch-2: Laplace IS the directional passes (nlme/laplace_hd.mojo), the same code at
            # every width, so every instantiation runs it whatever its L; the third-order jet objective is the
            # B arm, compiled only with -D MOJOLEARN_NLME_LAPLACE (NLME_LAPLACE_BUILT), with its own L rule
            comptime if not NLME_LAPLACE_BUILT:
                lap_host_evaluate(_ip(self.spec), _fp(self.fs), _fp(self.phi), _fp(self.rec.rf),
                                  _ip(self.rec.ri), _ip(self.rec.sub_off), _fp(self.rec.sub_cov), self.rec.ncov,
                                  self.rec.n_sub, self.lap_np2, self.lap_np3, self._acc(), self._trial(),
                                  _fp(self.lap_r2), _fp(self.lap_r3), _fp(self.lap_carry), _fp(self.out),
                                  want_grad)
            else:
                comptime if Self.L != NLME_OBJ_PLAIN:
                    self._objective[True](want_grad)
                else:
                    raise Error("RuntimeError: nlme: a Laplace evaluation reached the FO/FOCE/FOCEI unit")
        else:
            comptime if NLME_PASSES:
                # the arm: FO / FOCE / FOCEI by directional passes, the same code at every width (whatever L)
                pas_host_evaluate(_ip(self.spec), _fp(self.fs), _fp(self.phi), _fp(self.rec.rf), _ip(self.rec.ri),
                                  _ip(self.rec.sub_off), _fp(self.rec.sub_cov), self.rec.ncov, self.rec.n_sub,
                                  self.pas_np, self._acc(), self._trial(), _fp(self.scratch), _fp(self.pas_carry),
                                  _fp(self.pas_rp), _fp(self.dg), _fp(self.st), _fp(self.out), want_grad)
            elif Self.L != NLME_OBJ_LAPLACE:
                self._objective[False](want_grad)
            else:
                raise Error("RuntimeError: nlme: an FO/FOCE/FOCEI evaluation reached the Laplace unit")
        var outp = _fp(self.out)
        var sums = host_column_sums(outp, self.rec.n_sub, OUT_STRIDE, OUT_STRIDE, OUT_LO)
        comptime if NLME_HOST_SABOTAGE:
            sums[0] = sums[0] * Float32(1.00000095367431640625)
        return sums^

    def _objective[LAPLACE: Bool](mut self, want_grad: Bool):
        """One split over the subjects of the objective body."""
        var sp = _ip(self.spec)
        var fsp = _fp(self.fs)
        var php = _fp(self.phi)
        var rf = _fp(self.rec.rf)
        var ri = _ip(self.rec.ri)
        var off = _ip(self.rec.sub_off)
        var cov = _fp(self.rec.sub_cov)
        var ncov = self.rec.ncov
        var scr = _fp(self.scratch)
        var ein = self._acc()
        var eout = self._trial()
        var outp = _fp(self.out)

        def subject(sidx: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov,
                                 imm scr, imm ein, imm eout, imm outp, imm want_grad}:
            var s = spec_read[Self.K](sp, fsp)
            # the task's workspace: its own words on its stack (lane nlme-gpu-frame-1; every word written before read)
            var aw = Array[Float32, NlmeArenaLayout[Self.K].WORDS](uninitialized=True)
            var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            nlme_subject_objective[LAPLACE](s, php, rf, ri, Int(off[sidx]), Int(off[sidx + 1]), cov + sidx * ncov, scr,
                                   ein + sidx * MQ, eout + sidx * MQ, outp + sidx * OUT_STRIDE, want_grad,
                                   host_task_arena[Self.K](ap))
            # the words were used through ap: named here, after the body (AGENTS.md part 6)
            _ = aw^

        host_parallelize(subject, self.rec.n_sub)

    def _pas_subject(mut self, task: Int, posthoc: Bool, residuals: Bool):
        """The arm's subject stage for the diagnostics or the EBV variances at the accepted etas."""
        pas_host_subject(task, _ip(self.spec), _fp(self.fs), _fp(self.phi), _fp(self.rec.rf), _ip(self.rec.ri),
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

        host_parallelize(row, n_sub)
        var sums = host_column_sums(pp, n_sub, p * p, p * p, -1)
        _ = prod^
        return sums^

    def diagnostics(mut self, phi: List[Float32], posthoc: Bool, residuals: Bool) raises -> List[Float32]:
        self._set_phi(phi)
        var sp = _ip(self.spec)
        var fsp = _fp(self.fs)
        var php = _fp(self.phi)
        var rf = _fp(self.rec.rf)
        var ri = _ip(self.rec.ri)
        var off = _ip(self.rec.sub_off)
        var cov = _fp(self.rec.sub_cov)
        var ncov = self.rec.ncov
        var scr = _fp(self.scratch)
        var eta = self._acc()
        var dgp = _fp(self.dg)

        def subject(sidx: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov,
                                 imm scr, imm eta, imm dgp, imm posthoc, imm residuals}:
            var s = spec_read[Self.K](sp, fsp)
            var aw = Array[Float32, NlmeArenaLayout[Self.K].WORDS](uninitialized=True)
            var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            nlme_subject_diagnostics(s, php, rf, ri, Int(off[sidx]), Int(off[sidx + 1]), cov + sidx * ncov, scr,
                                     eta + sidx * MQ, posthoc, residuals, dgp, host_task_arena[Self.K](ap))
            _ = aw^

        comptime if NLME_PASSES:
            self._pas_subject(TASK_DIAG, posthoc, residuals)
        else:
            host_parallelize(subject, self.rec.n_sub)
        return self.dg.copy()

    def stats(mut self, q: Int) raises -> List[Float32]:
        var ri = _ip(self.rec.ri)
        var off = _ip(self.rec.sub_off)
        var dgp = _fp(self.dg)
        var eta = self._acc()
        var stp = _fp(self.st)

        def subject(sidx: Int) {imm ri, imm off, imm dgp, imm eta, imm stp, imm q}:
            nlme_subject_stats(ri, dgp, Int(off[sidx]), Int(off[sidx + 1]), eta + sidx * MQ, q,
                               stp + sidx * ST_STRIDE)

        host_parallelize(subject, self.rec.n_sub)
        return host_column_sums(stp, self.rec.n_sub, ST_STRIDE, 3 + 2 * q, -1)

    def ebv(mut self, phi: List[Float32], q: Int) raises -> List[Float32]:
        """Lane pmx-gaps-2: one split over the subjects of `nlme_subject_ebv` into the stats buffer (read by `stats`
        before), then its fixed-tree sums."""
        self._set_phi(phi)
        var sp = _ip(self.spec)
        var fsp = _fp(self.fs)
        var php = _fp(self.phi)
        var rf = _fp(self.rec.rf)
        var ri = _ip(self.rec.ri)
        var off = _ip(self.rec.sub_off)
        var cov = _fp(self.rec.sub_cov)
        var ncov = self.rec.ncov
        var scr = _fp(self.scratch)
        var eta = self._acc()
        var stp = _fp(self.st)

        def subject(sidx: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov, imm scr,
                                 imm eta, imm stp}:
            var s = spec_read[Self.K](sp, fsp)
            var aw = Array[Float32, NlmeArenaLayout[Self.K].WORDS](uninitialized=True)
            var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            nlme_subject_ebv(s, php, rf, ri, Int(off[sidx]), Int(off[sidx + 1]), cov + sidx * ncov, scr,
                             eta + sidx * MQ, stp + sidx * ST_STRIDE, host_task_arena[Self.K](ap))
            _ = aw^

        comptime if NLME_PASSES:
            self._pas_subject(TASK_EBV, False, False)
        else:
            host_parallelize(subject, self.rec.n_sub)
        return host_column_sums(stp, self.rec.n_sub, ST_STRIDE, q, -1)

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
        var sp = _ip(self.spec)
        var fsp = _fp(self.fs)
        var php = _fp(self.phi)
        var rf = _fp(self.rec.rf)
        var ri = _ip(self.rec.ri)
        var off = _ip(self.rec.sub_off)
        var cov = _fp(self.rec.sub_cov)
        var ncov = self.rec.ncov
        var eta = self._acc()
        var n_rec = self.rec.n_rec
        var n_sub = self.rec.n_sub
        var sim = List[Float32](length=n_rep * n_rec, fill=Float32(0.0))
        var simp = _fp(sim)
        # replicates 1 .. n_rep - 1 keep their etas here (lane nlme-sim-1; the device kernel's `eta_more`)
        var more = List[Float32](length=max(1, (n_rep - 1) * n_sub * MQ), fill=Float32(0.0))
        var morep = _fp(more)

        def subject(u: Int) {imm sp, imm fsp, imm php, imm rf, imm ri, imm off, imm cov, imm ncov,
                              imm eta, imm simp, imm seed, imm n_sub, imm n_rec, imm morep}:
            var r = u // n_sub
            var sidx = u % n_sub
            var s = spec_read[Self.K](sp, fsp)
            var ep = eta + sidx * MQ if r == 0 else morep + (u - n_sub) * MQ
            var aw = Array[Float32, NlmeArenaLayout[Self.K].WORDS](uninitialized=True)
            var ap: NF = aw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            nlme_subject_simulate(s, php, rf, ri, Int(off[sidx]), Int(off[sidx + 1]), cov + sidx * ncov, seed,
                                  sidx, r, n_sub, ep, simp + r * n_rec, host_task_arena[Self.K](ap))
            _ = aw^

        # one task per (replicate, subject): independent units across every core
        comptime if NLME_PASSES:
            pas_host_simulate(sp, fsp, php, rf, ri, off, cov, ncov, seed, eta, morep, simp, n_sub, n_rep, n_rec)
        else:
            host_parallelize(subject, n_rep * n_sub)
        _ = more^
        return sim^
