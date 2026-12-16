# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NONMEM-STYLE RECORDS INTO SUBJECTS (lane nlme-1): the admission of the
long-format data (ID, TIME, DV, AMT, EVID, MDV, RATE, CMT, SS, II, ADDL and
covariate columns, one row per record, float32 words in input order) into the
sorted record words every body reads (nlme/layout.mojo RF_*, RI_*).

    validate and normalise   every record, in parallel chunks across the
                             host's cores; the first refused record (lowest
                             index) is named in the error
    order                    records sorted by (ID, TIME), ties in input
                             order (a dose before an observation at the same
                             time stays before it). A parallel check finds an
                             already sorted file (the usual NONMEM data set)
                             and skips the sort; otherwise one comparison sort
                             of the record indices runs (std sort: serial by
                             nature, O(n log n), on the host before any
                             upload)
    subjects                 the runs of equal ID, by a parallel compaction
                             (each chunk counts its starts, a prefix over the
                             chunk counts, each chunk writes its starts)
    per subject (parallel)   the covariates (each subject's first record); the
                             resets (EVID 3 and 4, an SS=1 dose) are the dosing
                             engine's (pkpd/engine.mojo, lane pkpd-unify-1)

Normalisation: EVID 0 with MDV 1 is an "other" record (EVID 2); EVID absent is
1 where AMT > 0, else 0; a dose's CMT becomes the engine's 1-based compartment:
an oral model's depot 1 (CMT 0 or 1) and central 2, an IV model's central 1
(CMT 0 or 1). Refused: modelled rates (RATE -1, -2), a negative AMT or RATE,
SS outside {0, 1, 2}, SS or ADDL without a positive II, a
compartment the model does not have, non-finite ID or TIME, an observation
without a finite DV (when DV is required), a non-finite covariate on a
subject's first record, and (lane pmx-gaps-1) a subject that would have more
than 32 infusions running or 32 ADDL series pending at once in the dosing
engine (`nlme_queue_overflow`, one parallel pass over the subjects).
"""
from std.builtin.sort import sort
from std.sys.info import num_physical_cores
from core.host_parallel import host_parallelize
from nlme.arith import is_finite32, nan32
from nlme.pk import NLME_DOSE_N, NLME_ENGINE_WORDS
from pkpd.bodies import pk_q, pk_ceil
from pkpd.codes import PK_METHOD_MODAL, PK_OK, PK_ERR_QUEUE, PK_ROUTE_IV
from pkpd.engine import (
    PkNoModal, PkOptions, PK_STREAMS_MAX, PK_PENDING_MAX, pk_engine_begin, pk_record_read, pk_record_before,
    pk_record_after,
)
from nlme.layout import (
    model_is_oral, RF_TIME, RF_DV, RF_AMT, RF_RATE, RF_II, RF_STRIDE, RI_EVID, RI_CMT, RI_SS, RI_ADDL,
    RI_STRIDE, EVID_OBS, EVID_DOSE, EVID_OTHER, EVID_RESET, EVID_RESET_DOSE,
)

comptime _FP = MutPointer[Float32, MutAnyOrigin]
comptime _IP = MutPointer[Int32, MutAnyOrigin]
comptime _WP = MutPointer[Int, MutAnyOrigin]

# refusal codes of one record
comptime _OK = 0
comptime _BAD_ID = 1
comptime _BAD_TIME = 2
comptime _BAD_EVID = 3
comptime _BAD_DV = 4
comptime _BAD_AMT = 5
comptime _BAD_RATE_MODELLED = 6
comptime _BAD_RATE = 7
comptime _BAD_SS = 8
comptime _BAD_II = 9
comptime _BAD_CMT = 11
comptime _BAD_ADDL = 12


def _refusal(code: Int, record: Int) -> String:
    var at = " (record " + String(record) + ")"
    if code == _BAD_ID:
        return "ValueError: ID must be finite" + at
    if code == _BAD_TIME:
        return "ValueError: TIME must be finite" + at
    if code == _BAD_EVID:
        return "ValueError: EVID must be 0, 1, 2, 3 or 4" + at
    if code == _BAD_DV:
        return "ValueError: an observation record (EVID 0, MDV 0) needs a finite DV" + at
    if code == _BAD_AMT:
        return "ValueError: a dose needs a finite AMT >= 0" + at
    if code == _BAD_RATE_MODELLED:
        return "ValueError: modelled infusion rates and durations (RATE -1, -2) are not supported" + at
    if code == _BAD_RATE:
        return "ValueError: RATE must be finite and >= 0" + at
    if code == _BAD_SS:
        return "ValueError: SS must be 0, 1 or 2" + at
    if code == _BAD_II:
        return "ValueError: SS and ADDL need a finite II > 0" + at
    if code == _BAD_CMT:
        return "ValueError: CMT names a compartment this model cannot dose or observe" + at
    return "ValueError: ADDL must be a whole number >= 0" + at


@fieldwise_init
struct NlmeRecordInput(Copyable, Movable):
    """Addresses of the admitted float32 columns (input order; 0 = absent)."""
    var n: Int
    var ncov: Int
    var model: Int
    var need_dv: Bool
    var id: Int
    var time: Int
    var dv: Int
    var amt: Int
    var evid: Int
    var mdv: Int
    var rate: Int
    var cmt: Int
    var ss: Int
    var ii: Int
    var addl: Int
    var cov: Int


struct NlmeRecords(Movable):
    """Sorted record words, the subjects and their covariates."""
    var n_rec: Int
    var n_sub: Int
    var n_obs: Int
    var ncov: Int
    var rf: List[Float32]
    var ri: List[Int32]
    var order: List[Int]          # sorted position -> input record index
    var sub_off: List[Int32]      # n_sub + 1
    var sub_id: List[Float32]     # ascending
    var sub_cov: List[Float32]    # n_sub x ncov

    def __init__(out self):
        self.n_rec = 0
        self.n_sub = 0
        self.n_obs = 0
        self.ncov = 0
        self.rf = List[Float32]()
        self.ri = List[Int32]()
        self.order = List[Int]()
        self.sub_off = List[Int32]()
        self.sub_id = List[Float32]()
        self.sub_cov = List[Float32]()


@always_inline
def _col(addr: Int, i: Int, default: Float32) -> Float32:
    if addr == 0:
        return default
    return _FP(unsafe_from_address=addr)[i]


@always_inline
def _whole(x: Float32) -> Bool:
    return is_finite32(x) and Float32(Int(x)) == x


def _normalise(inp: NlmeRecordInput, i: Int, rf: _FP, ri: _IP) -> Int:
    """Record i's words at row i of rf / ri (input order); its refusal code."""
    var idv = _col(inp.id, i, nan32())
    var t = _col(inp.time, i, nan32())
    if not is_finite32(idv):
        return _BAD_ID
    if not is_finite32(t):
        return _BAD_TIME
    var amt = _col(inp.amt, i, Float32(0.0))
    var ev_f = _col(inp.evid, i, Float32(1.0) if amt > Float32(0.0) else Float32(0.0))
    if not _whole(ev_f) or ev_f < Float32(0.0) or ev_f > Float32(4.0):
        return _BAD_EVID
    var ev = Int(ev_f)
    var mdv = _col(inp.mdv, i, Float32(0.0))
    if ev == EVID_OBS and mdv != Float32(0.0):
        ev = EVID_OTHER
    var y = _col(inp.dv, i, nan32())
    if ev == EVID_OBS and inp.need_dv and not is_finite32(y):
        return _BAD_DV
    var rate = _col(inp.rate, i, Float32(0.0))
    var ss_f = _col(inp.ss, i, Float32(0.0))
    var ii = _col(inp.ii, i, Float32(0.0))
    var addl_f = _col(inp.addl, i, Float32(0.0))
    var cmt_f = _col(inp.cmt, i, Float32(0.0))
    var oral = model_is_oral(inp.model)
    var cmt_word = 0   # the engine's 1-based dose compartment (nlme/layout.mojo RI_CMT)
    var ss = 0
    var addl = 0
    var dose = ev == EVID_DOSE or ev == EVID_RESET_DOSE
    if dose:
        if not is_finite32(amt) or amt < Float32(0.0):
            return _BAD_AMT
        if rate == Float32(-1.0) or rate == Float32(-2.0):
            return _BAD_RATE_MODELLED
        if not is_finite32(rate) or rate < Float32(0.0):
            return _BAD_RATE
        if not _whole(ss_f) or ss_f < Float32(0.0) or ss_f > Float32(2.0):
            return _BAD_SS
        ss = Int(ss_f)
        if not _whole(addl_f) or addl_f < Float32(0.0):
            return _BAD_ADDL
        addl = Int(addl_f)
        if (ss > 0 or addl > 0) and not (is_finite32(ii) and ii > Float32(0.0)):
            return _BAD_II
        # TOMBSTONE: the refusal of a steady-state infusion longer than II (_BAD_SS_INFUSION) deleted 2026-11-29 by
        # lane pkpd-unify-1: the engine's closed-form steady state keeps the earlier infusions still running.
        if not _whole(cmt_f):
            return _BAD_CMT
        var c = Int(cmt_f)
        if oral:
            if c == 0 or c == 1:
                cmt_word = 1
            elif c == 2:
                cmt_word = 2
            else:
                return _BAD_CMT
        elif c == 0 or c == 1:
            cmt_word = 1
        else:
            return _BAD_CMT
    elif ev == EVID_OBS:
        # an observation is the central concentration
        if not _whole(cmt_f):
            return _BAD_CMT
        var c = Int(cmt_f)
        var central = 2 if oral else 1
        if c != 0 and c != central:
            return _BAD_CMT
    rf[i * RF_STRIDE + RF_TIME] = t
    rf[i * RF_STRIDE + RF_DV] = y
    rf[i * RF_STRIDE + RF_AMT] = amt if dose else Float32(0.0)
    rf[i * RF_STRIDE + RF_RATE] = rate if dose else Float32(0.0)
    rf[i * RF_STRIDE + RF_II] = ii if dose else Float32(0.0)
    rf[i * RF_STRIDE + 5] = idv
    ri[i * RI_STRIDE + RI_EVID] = Int32(ev)
    ri[i * RI_STRIDE + RI_CMT] = Int32(cmt_word)
    ri[i * RI_STRIDE + RI_SS] = Int32(ss)
    ri[i * RI_STRIDE + RI_ADDL] = Int32(addl)
    return _OK


def nlme_queue_overflow(model: Int, rf: _FP, ri: _IP, r0: Int, r1: Int) -> Int:
    """Lane pmx-gaps-1: the first sorted row of the subject's rows [r0, r1) at which the dosing engine's queues
    (PK_STREAMS_MAX running infusions, PK_PENDING_MAX pending ADDL series) would overflow, else -1. The queues depend
    on the record times only (F = 1, no lag, no modelled rates in this family), never on the parameters, so this
    holds for every evaluation of the fit. First a bound that only grows (every infusion copy a row can start, every
    ADDL row; zeroed at a reset): a subject within the limits by it is done in one pass over its rows. Only a subject
    over the bound runs the engine's own events with an empty state (PK_METHOD_MODAL with `PkNoModal`: the streams
    and pending series and nothing else)."""
    var streams = 0
    var pend = 0
    var over = False
    for r in range(r0, r1):  # driver-loop: over one subject's rows (admission, once per call)
        var ev = Int(ri[r * RI_STRIDE + RI_EVID])
        if ev == EVID_RESET or ev == EVID_RESET_DOSE:
            streams = 0
            pend = 0
        if ev != EVID_DOSE and ev != EVID_RESET_DOSE:
            continue
        var ss = Int(ri[r * RI_STRIDE + RI_SS])
        var addl = Int(ri[r * RI_STRIDE + RI_ADDL])
        if ss == 1:
            streams = 0
            pend = 0
        var amt = rf[r * RF_STRIDE + RF_AMT]
        var rate = rf[r * RF_STRIDE + RF_RATE]
        if rate > Float32(0.0) and amt > Float32(0.0):
            var copies = 1
            if ss > 0 or addl > 0:
                # the copies of this row's infusion that can run at once: ceil(dur / II) + 1
                copies = pk_ceil(pk_q(pk_q(amt, rate), rf[r * RF_STRIDE + RF_II])) + 1
            streams += copies
        if addl > 0:
            pend += 1
        if streams > PK_STREAMS_MAX or pend > PK_PENDING_MAX:
            over = True
            break
    if not over:
        return -1
    var n = NLME_DOSE_N if model_is_oral(model) else 1
    var opt = PkOptions(PK_ROUTE_IV, n, False, Float32(1e-3), Float32(1e-6), Float32(0.0), Float32(0.0), 0,
                        Float32(1e-6), Float32(1e-9), 0)
    var ws = Array[Float32, NLME_ENGINE_WORDS](uninitialized=True)
    var dm = Array[Float32, 4 * NLME_DOSE_N](fill=Float32(0.0))
    var iv = Array[Int32, 1](fill=Int32(0))
    var wsp = ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var dmp = dm.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ivp = iv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var e = pk_engine_begin[PK_METHOD_MODAL, RF_STRIDE](opt, 0, 0, rf, r0, r1)
    e.next_stop = r0 + 1
    for c in range(n):
        dm[c] = Float32(1.0)
        ws[e.r + c] = Float32(0.0)
    var st = PkNoModal()
    var t_prev = e.t_cur
    for r in range(r0, r1):  # driver-loop: over one subject's rows, in time order (admission, once per call)
        var d = pk_record_read[RF_STRIDE, RI_STRIDE](rf, ri, r)
        var s = pk_record_before[PK_METHOD_MODAL, PkNoModal, RF_STRIDE, RI_STRIDE, False](
            e, st, opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, r1, r, d, t_prev, wsp, 0, False)
        if s == PK_OK:
            s = pk_record_after[PK_METHOD_MODAL, PkNoModal, RF_STRIDE, RI_STRIDE](
                e, st, opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, d)
        if s == PK_ERR_QUEUE:
            _ = ws^
            _ = dm^
            _ = iv^
            return r
        if s != PK_OK:
            break
    _ = ws^
    _ = dm^
    _ = iv^
    return -1


def nlme_dose_param_check(rec: NlmeRecords) raises:
    """Lane pmx-gaps-2, run only for a fit that estimates ALAG1 or F1 (the columns' extended width): every dose into
    CMT 1 is a bolus without steady state, as the estimated lag and bioavailability are built for (an infusion's
    duration and a steady state would depend on them too). One task per subject; a refusal names the input record."""
    var n_sub = rec.n_sub
    var first = List[Int](length=max(1, n_sub), fill=-1)
    var fp = _WP(unsafe_from_address=Int(first.unsafe_ptr()))
    var rf = _FP(unsafe_from_address=Int(rec.rf.unsafe_ptr()))
    var ri = _IP(unsafe_from_address=Int(rec.ri.unsafe_ptr()))
    var off = _IP(unsafe_from_address=Int(rec.sub_off.unsafe_ptr()))

    def subject(s: Int) {imm fp, imm rf, imm ri, imm off}:
        for r in range(Int(off[s]), Int(off[s + 1])):  # driver-loop: over one subject's rows (admission, once per call)
            var ev = Int(ri[r * RI_STRIDE + RI_EVID])
            if ev != EVID_DOSE and ev != EVID_RESET_DOSE:
                continue
            if Int(ri[r * RI_STRIDE + RI_CMT]) != 1:
                continue
            if rf[r * RF_STRIDE + RF_RATE] > Float32(0.0) or Int(ri[r * RI_STRIDE + RI_SS]) > 0:
                fp[s] = r
                return

    host_parallelize(subject, n_sub)
    for s in range(n_sub):  # driver-loop: over the subjects' first refused rows (admission, once per call)
        if first[s] >= 0:
            raise Error("ValueError: record " + String(rec.order[first[s]]) + " is an infusion or a steady-state "
                        "dose into CMT 1; with ALAG1 or F1 estimated (dose_parameters) every dose into CMT 1 must be "
                        "a bolus without SS")
    _ = first^


def nlme_records(inp: NlmeRecordInput) raises -> NlmeRecords:
    """Validate, normalise, order and group the records (module note)."""
    var n = inp.n
    if n <= 0:
        raise Error("ValueError: the data has no records")
    var out = NlmeRecords()
    out.n_rec = n
    out.ncov = inp.ncov
    var raw_f = List[Float32](length=n * RF_STRIDE, fill=Float32(0.0))
    var raw_i = List[Int32](length=n * RI_STRIDE, fill=Int32(0))
    var rfp = _FP(unsafe_from_address=Int(raw_f.unsafe_ptr()))
    var rip = _IP(unsafe_from_address=Int(raw_i.unsafe_ptr()))
    var tasks = max(1, min(num_physical_cores(), (n + 2047) // 2048))
    var chunk = (n + tasks - 1) // tasks
    # per chunk: the first refused record and its code; whether it is in order
    var bad = List[Int](length=tasks * 2, fill=-1)
    var unsorted = List[Int](length=tasks, fill=0)
    var bp = _WP(unsafe_from_address=Int(bad.unsafe_ptr()))
    var up = _WP(unsafe_from_address=Int(unsorted.unsafe_ptr()))
    var order = List[Int](length=n, fill=0)
    var op = _WP(unsafe_from_address=Int(order.unsafe_ptr()))

    def check(task: Int) {imm inp, imm rfp, imm rip, imm bp, imm up, imm op, imm chunk, imm n}:
        var lo = task * chunk
        var hi = min(n, lo + chunk)
        for i in range(lo, hi):  # driver-loop: over one chunk's records (the chunks run in parallel)
            op[i] = i
            var code = _normalise(inp, i, rfp, rip)
            if code != _OK:
                bp[2 * task] = i
                bp[2 * task + 1] = code
                return
        for i in range(lo, hi):  # driver-loop: over one chunk's adjacent record pairs
            if i + 1 >= n:
                break
            var ida = _col(inp.id, i, Float32(0.0))
            var idb = _col(inp.id, i + 1, Float32(0.0))
            var ta = _col(inp.time, i, Float32(0.0))
            var tb = _col(inp.time, i + 1, Float32(0.0))
            if idb < ida or (idb == ida and tb < ta):
                up[task] = 1
                return

    host_parallelize(check, tasks)
    for task in range(tasks):  # driver-loop: over the chunks, in order (the lowest refused record first)
        if bad[2 * task] >= 0:
            raise Error(_refusal(bad[2 * task + 1], bad[2 * task]))
    var sorted_already = True
    for task in range(tasks):  # driver-loop: over the chunks
        if unsorted[task] != 0:
            sorted_already = False
    if not sorted_already:
        var span = Span(unsafe_ptr=order.unsafe_ptr(), length=n)

        def less(a: Int, b: Int) {imm rfp} -> Bool:
            var ia = rfp[a * RF_STRIDE + 5]
            var ib = rfp[b * RF_STRIDE + 5]
            if ia != ib:
                return ia < ib
            var ta = rfp[a * RF_STRIDE + RF_TIME]
            var tb = rfp[b * RF_STRIDE + RF_TIME]
            if ta != tb:
                return ta < tb
            return a < b

        sort(span, less)
    # gather into sorted order, and the subject starts of each chunk
    out.rf = List[Float32](length=n * RF_STRIDE, fill=Float32(0.0))
    out.ri = List[Int32](length=n * RI_STRIDE, fill=Int32(0))
    var sfp = _FP(unsafe_from_address=Int(out.rf.unsafe_ptr()))
    var sip = _IP(unsafe_from_address=Int(out.ri.unsafe_ptr()))
    var counts = List[Int](length=tasks + 1, fill=0)
    var cp = _WP(unsafe_from_address=Int(counts.unsafe_ptr()))
    var obs = List[Int](length=tasks, fill=0)
    var obp = _WP(unsafe_from_address=Int(obs.unsafe_ptr()))

    def gather(task: Int) {imm rfp, imm rip, imm sfp, imm sip, imm op, imm cp, imm obp, imm chunk, imm n}:
        var lo = task * chunk
        var hi = min(n, lo + chunk)
        var starts = 0
        var nobs = 0
        for p in range(lo, hi):  # driver-loop: over one chunk's records (the chunks run in parallel)
            var i = op[p]
            for w in range(RF_STRIDE):
                sfp[p * RF_STRIDE + w] = rfp[i * RF_STRIDE + w]
            for w in range(RI_STRIDE):
                sip[p * RI_STRIDE + w] = rip[i * RI_STRIDE + w]
            if Int(rip[i * RI_STRIDE + RI_EVID]) == EVID_OBS:
                nobs += 1
            if p == 0 or rfp[op[p - 1] * RF_STRIDE + 5] != rfp[i * RF_STRIDE + 5]:
                starts += 1
        cp[task + 1] = starts
        obp[task] = nobs

    host_parallelize(gather, tasks)
    for task in range(tasks):  # driver-loop: prefix over the chunk counts
        counts[task + 1] = counts[task + 1] + counts[task]
        out.n_obs += obs[task]
    var n_sub = counts[tasks]
    out.n_sub = n_sub
    out.sub_off = List[Int32](length=n_sub + 1, fill=Int32(0))
    out.sub_id = List[Float32](length=n_sub, fill=Float32(0.0))
    var offp = _IP(unsafe_from_address=Int(out.sub_off.unsafe_ptr()))
    var idp = _FP(unsafe_from_address=Int(out.sub_id.unsafe_ptr()))

    def place(task: Int) {imm sfp, imm offp, imm idp, imm cp, imm chunk, imm n}:
        var lo = task * chunk
        var hi = min(n, lo + chunk)
        var k = cp[task]
        for p in range(lo, hi):  # driver-loop: over one chunk's records (the chunks run in parallel)
            if p == 0 or sfp[(p - 1) * RF_STRIDE + 5] != sfp[p * RF_STRIDE + 5]:
                offp[k] = Int32(p)
                idp[k] = sfp[p * RF_STRIDE + 5]
                k += 1

    host_parallelize(place, tasks)
    out.sub_off[n_sub] = Int32(n)
    # lane pmx-gaps-1: the dosing engine holds PK_STREAMS_MAX running infusions and PK_PENDING_MAX pending ADDL
    # series per subject (pkpd/engine.mojo); data that need more are refused here, once per call, by name, instead of
    # giving that subject a NaN prediction inside the fit. One parallel pass over the subjects.
    var overflow = List[Int](length=n_sub, fill=-1)
    var ovp = _WP(unsafe_from_address=Int(overflow.unsafe_ptr()))
    var model = inp.model

    def queues(sidx: Int) {imm sfp, imm sip, imm offp, imm ovp, imm model}:
        ovp[sidx] = nlme_queue_overflow(model, sfp, sip, Int(offp[sidx]), Int(offp[sidx + 1]))

    host_parallelize(queues, n_sub)
    for sidx in range(n_sub):  # driver-loop: over the subjects' overflow words, in order (the first one named)
        if overflow[sidx] >= 0:
            raise Error("ValueError: more than " + String(PK_STREAMS_MAX) + " infusions running, or more than "
                        + String(PK_PENDING_MAX) + " records with additional doses (ADDL) still to come, at once in "
                        + "one subject (record " + String(order[overflow[sidx]]) + "); the dosing engine holds at "
                        + "most " + String(PK_STREAMS_MAX) + " of each per subject")
    _ = overflow^
    # per subject: the covariates
    var ncov = inp.ncov
    out.sub_cov = List[Float32](length=max(1, n_sub * ncov), fill=Float32(0.0))
    var scp = _FP(unsafe_from_address=Int(out.sub_cov.unsafe_ptr()))
    var covaddr = inp.cov
    var bad_cov = List[Int](length=n_sub, fill=0)
    var bcp = _WP(unsafe_from_address=Int(bad_cov.unsafe_ptr()))

    def subject(sidx: Int) {imm offp, imm scp, imm op, imm covaddr, imm ncov, imm bcp}:
        var r0 = Int(offp[sidx])
        # (lane pkpd-unify-1: the per-record reset index pass is gone; the dosing engine resets its own state)
        if ncov > 0:
            var first = op[r0]
            var cv = _FP(unsafe_from_address=covaddr)
            for c in range(ncov):  # driver-loop: over the covariate columns
                var x = cv[first * ncov + c]
                if not is_finite32(x):
                    bcp[sidx] = 1
                scp[sidx * ncov + c] = x

    if ncov > 0:
        host_parallelize(subject, n_sub)
    for sidx in range(n_sub):  # driver-loop: over the subjects' refusal words, in order
        if bad_cov[sidx] != 0:
            raise Error("ValueError: the covariates of each subject's first record must be finite (record "
                        + String(order[Int(out.sub_off[sidx])]) + ")")
    out.order = order^
    _ = raw_f^
    _ = raw_i^
    _ = bad^
    _ = unsorted^
    _ = counts^
    _ = obs^
    _ = bad_cov^
    return out^
