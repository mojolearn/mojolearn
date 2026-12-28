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
(CMT 0 or 1).

THE DOSE RECORD'S MEANING (lane w802: NONMEM's data items as the one dosing engine serves them, pkpd/engine.mojo).
F is the dose compartment's bioavailability (1; the estimated F1 for CMT 1), ALAG its lag time (0; the estimated
ALAG1 for CMT 1), R1 and D1 the model's rate and duration parameters of CMT 1 (dose_parameters 'R1', 'D1': structural
parameters like any other, so every method differentiates them), a_i and l_i the coefficient and the rate constant
of mode i of the dose compartment's unit-bolus response (nlme/pk.mojo `hd_modes`), so that a bolus B contributes
B sum_i a_i e^(-l_i t) to the concentration a time t later.

    RATE 0      a bolus: F AMT enters at TIME + ALAG.
    RATE > 0    an infusion at the rate RATE from TIME + ALAG, lasting T = F AMT / RATE (F scales the duration).
    RATE -1     an infusion at the rate R1 lasting T = F AMT / R1.
    RATE -2     an infusion lasting T = D1 at the rate F AMT / D1.
                An infusion at the rate r contributes  r sum_i a_i (1 - e^(-l_i t)) / l_i  while it runs (t <= T) and
                r sum_i a_i (e^(l_i T) - 1) e^(-l_i t) / l_i  after its end.
    ADDL, II    ADDL more doses like the record's, at TIME + k II (k = 1 .. ADDL), each with the same F, R1 or D1.
    SS 1        every amount is zeroed and every infusion and pending dose cancelled; the subject is placed at the
                steady state of the record's dose repeated every II for ever, just before one of its doses; then
                the record's own dose is given. Mode i's amount there is, for a bolus,
                    a_i F AMT e^(-l_i II) / (1 - e^(-l_i II)),
                and for an infusion at the rate r lasting T (also T > II, where m = ceil(T / II) - 1 earlier
                infusions are still running and go on running after the record),
                    a_i r [ sum_{k=1..m} (1 - e^(-l_i k II)) / l_i
                            + e^(-l_i ((m + 1) II - T)) (1 - e^(-l_i T)) / (l_i (1 - e^(-l_i II))) ].
    SS 2        the same steady state is added to the amounts the subject already has: nothing is zeroed or
                cancelled (superposition).
    SS 1 or 2, AMT 0, RATE > 0 or -1, II 0
                the steady-state infusion: the subject is at the steady state of an infusion at that rate that has
                gone on for ever, mode i's amount  a_i r / l_i  with r = F RATE (or F R1). In a one-compartment
                model the concentration is F RATE / CL. The infusion ends at the record's time, so the concentration
                falls from there as sum_i (a_i r / l_i) e^(-l_i t); an infusion that goes on is a further dose
                record at the same time. Its AMT is 0, so it is given with EVID 1: without an EVID column a record
                with no amount is an observation (the normalisation above), and its RATE and SS are not read.

What follows NONMEM by its users' guides and what is this engine's reading: the forms above are NONMEM's
(PREDPP's RATE, ADDL, II and SS data items; R_n, D_n and F_n of $PK). Three points of the steady-state infusion record
are NOT checked against NONMEM itself and are stated here so that nobody takes them for it: that F multiplies its
rate (an infinite infusion has no duration for F to scale), that it ends at the record's time, and that a lag time
does not move it. NONMEM's SS 3 (SS 1 with the current amounts as the first estimate of a numerical steady state)
is not a word of this family: the steady states here are closed forms.

Refused, each named with its record: a negative AMT; a RATE that is negative and not -1 or -2; RATE -1 or -2 into
another compartment than CMT 1, or in a model that does not name R1 (for -1) or D1 (for -2) in dose_parameters
(`nlme_rate_param_check`); SS outside {0, 1, 2}; SS or ADDL without a positive II, but for the steady-state infusion,
which takes II 0 and no ADDL and cannot take RATE -2 (a duration with no amount); SS 2 into CMT 1 while ALAG1 is
estimated (`nlme_dose_param_check`: the engine has no superposed steady state under a lag time); a compartment the
model does not have; non-finite ID or TIME; an observation without a finite DV (when DV is required); a non-finite
covariate on a subject's first record; and (lane pmx-gaps-1) a subject that would have more than 32 infusions
running or 32 ADDL series pending at once in the dosing engine (`nlme_queue_overflow`, one parallel pass over the
subjects).

THE DEVICE'S BUILD (lane w839): a prediction whose ID and TIME are a slot of the device builds the same words there with
kernels, never on the host (nlme/records_device.mojo). The bodies are this file's, `nlme_row_words`,
`nlme_queue_overflow` and `nlme_depot_dose`, and so are the words of every refusal.
"""
from std.builtin.sort import sort
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from nlme.arith import is_finite32, nan32
from nlme.pk import NLME_DOSE_N, HdWords
from pkpd.bodies import pk_q, pk_ceil, pk_min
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

#: the words `nlme_queue_overflow` is lent: the X variant's engine words and its dose modifiers (the longer layout)
comptime NLME_QUEUE_WORDS = HdWords[True].E

# refusal codes of one record
comptime _OK = 0
comptime _BAD_ID = 1
comptime _BAD_TIME = 2
comptime _BAD_EVID = 3
comptime _BAD_DV = 4
comptime _BAD_AMT = 5
# TOMBSTONE: the refusal of modelled rates and durations (_BAD_RATE_MODELLED, code 6: "modelled infusion rates and
# durations (RATE -1, -2) are not supported") deleted 2026-12-23 by lane w802: RATE -1 and RATE -2 are served (the
# module note); recoverable at 918e7c8a19.
comptime _BAD_SS_RATE_II = 6     # lane w802: a steady-state infusion (SS, AMT 0, a RATE) with another II than 0 or ADDL
comptime _BAD_RATE = 7
comptime _BAD_SS = 8
comptime _BAD_II = 9
comptime _BAD_SS_DURATION = 10   # lane w802: a steady-state infusion with RATE -2
comptime _BAD_CMT = 11
comptime _BAD_ADDL = 12
comptime _BAD_RATE_CMT = 13      # lane w802: RATE -1 / -2 into another compartment than CMT 1
# not refusals (negative): an admitted dose row whose RATE is the model's rate (-1) or duration (-2), which the chunk
# pass notes so that a model without R1 / D1 is refused by name with no second pass over the records
comptime _OK_RATE1 = -1
comptime _OK_RATE2 = -2
comptime _OK_STEADY = -3         # an admitted steady-state infusion record with a given rate (SS, AMT 0, RATE > 0)


def nlme_record_refusal(code: Int, record: Int) -> String:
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
    if code == _BAD_SS_RATE_II:
        return ("ValueError: a steady-state infusion (SS 1 or 2 with AMT 0 and a RATE) takes II 0 and no ADDL; a "
                + "repeated infusion needs AMT > 0" + at)
    if code == _BAD_SS_DURATION:
        return ("ValueError: a steady-state infusion (SS 1 or 2 with AMT 0) takes RATE > 0 or RATE -1, not RATE -2: "
                + "a modelled duration has no rate without an amount" + at)
    if code == _BAD_RATE_CMT:
        return ("ValueError: RATE -1 and RATE -2 (the modelled rate R1 and duration D1) are built for doses into "
                + "CMT 1; give this dose's RATE as a number" + at)
    if code == _BAD_RATE:
        return ("ValueError: RATE must be finite and >= 0, or -1 (the model's rate R1) or -2 (the model's duration "
                + "D1)" + at)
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
    # lane w802: the input record of the first dose whose RATE is -1 (the model's rate R1) and of the first whose
    # RATE is -2 (the model's duration D1), -1 for none: `nlme_rate_param_check` reads them, no pass over the records
    var rate_r: Int
    var rate_d: Int
    # lane w802, THE PASS VARIANT (nlme/pk.mojo `HdWords`): what of the records, by themselves, needs the X variant
    # of the passes. Both noted in the passes `nlme_records` makes anyway. `steady`: the input record of the first
    # steady-state infusion record (SS with AMT 0 and RATE > 0), -1 for none. `trains`: a subject's steady-state
    # regimen keeps more earlier infusions running than the queue holds one by one, which the X variant holds as
    # one train (refused before the lane). The fit's part (an estimated dose parameter with an infusion or a
    # steady-state dose into CMT 1) is `nlme_dose_param_check`'s. A fit that needs none of them runs X False.
    var steady: Int
    var trains: Bool

    def __init__(out self):
        self.n_rec = 0
        self.n_sub = 0
        self.n_obs = 0
        self.ncov = 0
        self.rate_r = -1
        self.rate_d = -1
        self.steady = -1
        self.trains = False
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
    return _FP(unsafe_from_address=addr)[unsafe_offset=i]


@always_inline
def _whole(x: Float32) -> Bool:
    """A whole number an int32 word holds. The range test (false for NaN and the infinities too) keeps the conversion
    defined on every column: past 2^63 a CPU and a GPU convert differently."""
    return abs(x) < Float32(2147483648.0) and Float32(Int(x)) == x


@fieldwise_init
struct NlmeRow(ImplicitlyCopyable, Movable):
    """One record's float32 values, an absent column's as its default: 0, no DV a NaN, no EVID `nlme_evid_default`."""
    var id: Float32
    var time: Float32
    var dv: Float32
    var amt: Float32
    var evid: Float32
    var mdv: Float32
    var rate: Float32
    var cmt: Float32
    var ss: Float32
    var ii: Float32
    var addl: Float32


@always_inline
def nlme_evid_default(amt: Float32) -> Float32:
    """EVID where the data has none: a record with an amount is a dose."""
    return Float32(1.0) if amt > Float32(0.0) else Float32(0.0)


@always_inline
def _normalise(inp: NlmeRecordInput, i: Int, rf: _FP, ri: _IP) -> Int:
    """Record i of the host's columns through the one body `nlme_row_words`."""
    var amt = _col(inp.amt, i, Float32(0.0))
    var row = NlmeRow(
        _col(inp.id, i, nan32()), _col(inp.time, i, nan32()), _col(inp.dv, i, nan32()), amt,
        _col(inp.evid, i, nlme_evid_default(amt)), _col(inp.mdv, i, Float32(0.0)), _col(inp.rate, i, Float32(0.0)),
        _col(inp.cmt, i, Float32(0.0)), _col(inp.ss, i, Float32(0.0)), _col(inp.ii, i, Float32(0.0)),
        _col(inp.addl, i, Float32(0.0)))
    return nlme_row_words(row, model_is_oral(inp.model), inp.need_dv, i, rf, ri)


@always_inline
def nlme_row_words(row: NlmeRow, oral: Bool, need_dv: Bool, i: Int, rf: _FP, ri: _IP) -> Int:
    """Record i's words at row i of rf / ri (input order); its refusal code. THE ONE BODY of both columns: the host's
    chunks (`_normalise`) and the device's admission kernel (nlme/records_device.mojo)."""
    var idv = row.id
    var t = row.time
    if not is_finite32(idv):
        return _BAD_ID
    if not is_finite32(t):
        return _BAD_TIME
    var amt = row.amt
    var ev_f = row.evid
    if not _whole(ev_f) or ev_f < Float32(0.0) or ev_f > Float32(4.0):
        return _BAD_EVID
    var ev = Int(ev_f)
    if ev == EVID_OBS and row.mdv != Float32(0.0):
        ev = EVID_OTHER
    var y = row.dv
    if ev == EVID_OBS and need_dv and not is_finite32(y):
        return _BAD_DV
    var rate = row.rate
    var ss_f = row.ss
    var ii = row.ii
    var addl_f = row.addl
    var cmt_f = row.cmt
    var cmt_word = 0   # the engine's 1-based dose compartment (nlme/layout.mojo RI_CMT)
    var ss = 0
    var addl = 0
    var ok = _OK       # lane w802: _OK_RATE1 / _OK_RATE2 for an admitted dose row with a modelled rate / duration
    var dose = ev == EVID_DOSE or ev == EVID_RESET_DOSE
    if dose:
        if not is_finite32(amt) or amt < Float32(0.0):
            return _BAD_AMT
        # RATE 0 a bolus, > 0 an infusion's rate, -1 the model's rate R1, -2 the model's duration D1 (the module
        # note; lane w802: -1 and -2 were refused here)
        if not is_finite32(rate):
            return _BAD_RATE
        if rate < Float32(0.0):
            if rate == Float32(-1.0):
                ok = _OK_RATE1
            elif rate == Float32(-2.0):
                ok = _OK_RATE2
            else:
                return _BAD_RATE
        if not _whole(ss_f) or ss_f < Float32(0.0) or ss_f > Float32(2.0):
            return _BAD_SS
        ss = Int(ss_f)
        if not _whole(addl_f) or addl_f < Float32(0.0):
            return _BAD_ADDL
        addl = Int(addl_f)
        if ss > 0 or addl > 0:
            if ss > 0 and amt == Float32(0.0) and rate != Float32(0.0):
                # the steady-state infusion record (lane w802; refused before by its II 0): RATE > 0 or -1, II 0,
                # no ADDL
                if rate == Float32(-2.0):
                    return _BAD_SS_DURATION
                if ii != Float32(0.0) or addl > 0:
                    return _BAD_SS_RATE_II
                if ok == _OK:
                    ok = _OK_STEADY
            elif not (is_finite32(ii) and ii > Float32(0.0)):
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
        if ok != _OK and ok != _OK_STEADY and cmt_word != 1:
            return _BAD_RATE_CMT
    elif ev == EVID_OBS:
        # an observation is the central concentration
        if not _whole(cmt_f):
            return _BAD_CMT
        var c = Int(cmt_f)
        var central = 2 if oral else 1
        if c != 0 and c != central:
            return _BAD_CMT
    rf[unsafe_offset=i * RF_STRIDE + RF_TIME] = t
    rf[unsafe_offset=i * RF_STRIDE + RF_DV] = y
    rf[unsafe_offset=i * RF_STRIDE + RF_AMT] = amt if dose else Float32(0.0)
    rf[unsafe_offset=i * RF_STRIDE + RF_RATE] = rate if dose else Float32(0.0)
    rf[unsafe_offset=i * RF_STRIDE + RF_II] = ii if dose else Float32(0.0)
    rf[unsafe_offset=i * RF_STRIDE + 5] = idv
    ri[unsafe_offset=i * RI_STRIDE + RI_EVID] = Int32(ev)
    ri[unsafe_offset=i * RI_STRIDE + RI_CMT] = Int32(cmt_word)
    ri[unsafe_offset=i * RI_STRIDE + RI_SS] = Int32(ss)
    ri[unsafe_offset=i * RI_STRIDE + RI_ADDL] = Int32(addl)
    return ok


@always_inline
def nlme_queue_overflow(model: Int, rf: _FP, ri: _IP, r0: Int, r1: Int, plain: Bool, ws: _FP) -> Int:
    """THE ONE BODY of both columns (nlme/records_device.mojo runs it a thread a subject); `ws`: the caller's words,
    `NLME_QUEUE_WORDS`, written only for a subject over the bound. Lane pmx-gaps-1: the first sorted row of the subject's rows [r0, r1) at which the dosing engine's queues
    (PK_STREAMS_MAX running infusions, PK_PENDING_MAX pending ADDL series) would overflow, else -1; or (lane w802,
    `plain`: the data has no record form of the X variant) -2 where they overflow only with a stream per earlier
    infusion of a steady-state regimen, which the X variant holds as one train. For the records
    whose times do not depend on a parameter (a bolus, RATE > 0 with F 1 and no lag) the queues depend on the record
    times only, so this holds for every evaluation of the fit. First a bound that only grows (every infusion copy a
    row can start, every ADDL row; zeroed at a reset): a subject within the limits by it is done in one pass over
    its rows. Only a subject over the bound runs the engine's own events with an empty state (PK_METHOD_MODAL with
    `PkNoModal`: the streams and pending series and nothing else).
    Lane w802: an infusion whose duration is a parameter's (RATE -1, RATE -2, or RATE > 0 into CMT 1 with F1
    estimated) is not counted here, because how many of its copies overlap is not the data's: the count is not known
    before the parameters are. What the count can still overflow, and what happens then:
    - A steady-state regimen's earlier infusions that still run are ONE train in one slot whatever their number
      (pkpd/engine.mojo `_XW`; their part of the state a closed-form sum), so an SS record never overflows by its
      duration, modelled or given (the bound above still counts them one by one: it only decides which subjects
      take the engine's own count, which is the trains').
    - The doses of an ADDL series are separate arrivals: more than 32 of them running at once (a duration over 32
      II) overflow. With a given rate that is the data's and refused here; with a modelled duration or rate it is a
      value of the parameters, and the evaluation says so: the subject's objective word is the overflow word
      (nlme/arith.mojo `over32`), the point is rejected as every point whose objective is not finite is
      (nlme/driver.mojo: a rejected trial; at the initial estimates a refusal that names the subject), and the fit
      gives one notice naming the subject (core/member_notice_code_nlme_queue.mojo). Never a bare NaN."""
    var streams = 0
    var pend = 0
    var over = False
    for r in range(r0, r1):  # driver-loop: over one subject's rows (admission, once per call)
        var ev = Int(ri[unsafe_offset=r * RI_STRIDE + RI_EVID])
        if ev == EVID_RESET or ev == EVID_RESET_DOSE:
            streams = 0
            pend = 0
        if ev != EVID_DOSE and ev != EVID_RESET_DOSE:
            continue
        var ss = Int(ri[unsafe_offset=r * RI_STRIDE + RI_SS])
        var addl = Int(ri[unsafe_offset=r * RI_STRIDE + RI_ADDL])
        if ss == 1:
            streams = 0
            pend = 0
        var amt = rf[unsafe_offset=r * RF_STRIDE + RF_AMT]
        var rate = rf[unsafe_offset=r * RF_STRIDE + RF_RATE]
        if rate > Float32(0.0) and amt > Float32(0.0):
            var copies = 1
            if ss > 0 or addl > 0:
                # the copies of this row's infusion that can run at once: ceil(dur / II) + 1
                # (cut at twice the queue: the bound asks no more, and past 2^63 the whole number is not one value
                # on every column)
                copies = pk_ceil(pk_min(pk_q(pk_q(amt, rate), rf[unsafe_offset=r * RF_STRIDE + RF_II]),
                                        Float32(2 * PK_STREAMS_MAX))) + 1
            streams += copies
        if addl > 0:
            pend += 1
        if streams > PK_STREAMS_MAX or pend > PK_PENDING_MAX:
            over = True
            break
    if not over:
        return -1
    # the engine's own events, first as the X variant holds them (a steady-state regimen's earlier infusions one
    # train): an overflow there is the data's in every variant, refused by its row
    var row = _queue_events[True](model, rf, ri, r0, r1, ws)
    if row >= 0:
        return row
    # then, where the fit could still run the X False variant (`plain`: no record form of the X variant in the
    # data, so these rows are ones the engine's PK_METHOD_MODAL knows), as that variant holds them, a stream per
    # infusion: an overflow there means the fit needs the trains (-2: `NlmeRecords.trains`)
    if plain and _queue_events[False](model, rf, ri, r0, r1, ws) >= 0:
        return -2
    return -1


@always_inline
def _queue_events[X: Bool](model: Int, rf: _FP, ri: _IP, r0: Int, r1: Int, wsp: _FP) -> Int:
    """`nlme_queue_overflow`'s engine run for one subject over the bound: the dosing engine's own events with an
    empty state (`PkNoModal`: the streams and pending series and nothing else) at the pass variant X (nlme/pk.mojo
    `HdWords`), in the caller's words `wsp` (`HdWords[X].E` at least: the engine's, then the dose modifiers); the
    first row at which a queue overflows, else -1."""
    var n = NLME_DOSE_N if model_is_oral(model) else 1
    var opt = PkOptions(PK_ROUTE_IV, n, False, Float32(1e-3), Float32(1e-6), Float32(0.0), Float32(0.0), 0,
                        Float32(1e-6), Float32(1e-9), 0)
    var iv = Array[Int32, 1](fill=Int32(0))
    var dmp = wsp.unsafe_offset(HdWords[X].EW)
    var ivp = iv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var e = pk_engine_begin[HdWords[X].METHOD, RF_STRIDE](opt, 0, 0, rf, r0, r1)
    e.next_stop = r0 + 1
    for c in range(4 * NLME_DOSE_N):  # small-loop(the dose modifiers: bioavailability 1, no lag)
        dmp[unsafe_offset=c] = Float32(1.0) if c < n else Float32(0.0)
    for c in range(n):
        wsp[unsafe_offset=e.r + c] = Float32(0.0)
    var st = PkNoModal()
    var t_prev = e.t_cur
    for r in range(r0, r1):  # driver-loop: over one subject's rows, in time order (admission, once per call)
        var d = pk_record_read[RF_STRIDE, RI_STRIDE](rf, ri, r)
        var s = pk_record_before[HdWords[X].METHOD, PkNoModal, RF_STRIDE, RI_STRIDE, False](
            e, st, opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, r1, r, d, t_prev, wsp, 0, False)
        if s == PK_OK:
            s = pk_record_after[HdWords[X].METHOD, PkNoModal, RF_STRIDE, RI_STRIDE](
                e, st, opt, wsp, ivp, wsp, 0, ivp, dmp, 0, rf, ri, d)
        if s == PK_ERR_QUEUE:
            _ = iv^
            return r
        if s != PK_OK:
            break
    _ = iv^
    return -1


def nlme_rate_param_check(rec: NlmeRecords, has_r: Bool, has_d: Bool) raises:
    """Lane w802, every public call: a RATE -1 record takes the model's rate R1 and a RATE -2 record its duration
    D1, so a model that does not name the one a record needs is refused with that record (the first, in input
    order). Two words `nlme_records` noted in its one pass: nothing is read from the records here."""
    if rec.rate_r >= 0 and not has_r:
        raise Error("ValueError: RATE -1 takes the model's infusion rate R1, which this model does not have (record "
                    + String(rec.rate_r) + "); name 'R1' in dose_parameters (NONMEM: $PK R1 = ...), or give the "
                    + "rate as a number")
    if rec.rate_d >= 0 and not has_d:
        raise Error("ValueError: RATE -2 takes the model's infusion duration D1, which this model does not have "
                    + "(record " + String(rec.rate_d) + "); name 'D1' in dose_parameters (NONMEM: $PK D1 = ...), or "
                    + "give RATE as AMT over the duration")


#: `nlme_depot_dose`'s answers
comptime NLME_DEPOT_OTHER = 0     # no dose into CMT 1, or a plain bolus
comptime NLME_DEPOT_X = 1         # an infusion or an SS 1 dose
comptime NLME_DEPOT_SS2 = 2       # an SS 2 dose


@always_inline
def nlme_depot_dose(rf: _FP, ri: _IP, r: Int) -> Int:
    """What a fit that estimates a dose parameter needs to know of record row r (`nlme_dose_param_check`; one body
    with the device's gather kernel, nlme/records_device.mojo)."""
    var ev = Int(ri[unsafe_offset=r * RI_STRIDE + RI_EVID])
    if ev != EVID_DOSE and ev != EVID_RESET_DOSE:
        return NLME_DEPOT_OTHER
    if Int(ri[unsafe_offset=r * RI_STRIDE + RI_CMT]) != 1:
        return NLME_DEPOT_OTHER
    var ss = Int(ri[unsafe_offset=r * RI_STRIDE + RI_SS])
    if ss == 2:
        return NLME_DEPOT_SS2
    if rf[unsafe_offset=r * RF_STRIDE + RF_RATE] != Float32(0.0) or ss > 0:
        return NLME_DEPOT_X
    return NLME_DEPOT_OTHER


def nlme_ss2_lag_refusal(record: Int) -> String:
    return ("ValueError: record " + String(record) + " is an SS 2 dose into CMT 1; with ALAG1 estimated "
            + "(dose_parameters) a steady state cannot be added to the amounts already there (SS 2 under a lag time); "
            + "give SS 1, or the regimen's doses as records")


def nlme_queue_refusal(record: Int) -> String:
    return ("ValueError: more than " + String(PK_STREAMS_MAX) + " infusions running, or more than "
            + String(PK_PENDING_MAX) + " records with additional doses (ADDL) still to come, at once in one subject "
            + "(record " + String(record) + "); the dosing engine holds at most " + String(PK_STREAMS_MAX)
            + " of each per subject")


def nlme_covariate_refusal(record: Int) -> String:
    return ("ValueError: the covariates of each subject's first record must be finite (record " + String(record)
            + ")")


def nlme_dose_param_check(rec: NlmeRecords, alag: Bool) raises -> Bool:
    """Run only for a fit that estimates a dose parameter (the columns' extended width), once per public call, one
    task per subject over its rows: the pass lane pmx-gaps-2 made for such a fit, which refused every infusion and
    every steady-state dose into CMT 1.
    Lane w802: those doses are served by the X variant of the passes (nlme/pk.mojo `HdWords`: the modal state
    carries them), so the pass now ANSWERS whether the fit needs that variant: True where some dose into CMT 1 is
    an infusion (a RATE, modelled ones among them) or a steady-state dose. A fit with only plain boluses into CMT 1,
    the fits this pass let through before the lane, runs X False. What is left to refuse, with ALAG1 estimated
    (`alag`): an SS 2 dose into CMT 1, which the dosing engine does not place under a lag time (pkpd/engine.mojo
    `PK_ERR_SS2_LAG`; an estimated lag is never 0); the refusal names the input record."""
    var n_sub = rec.n_sub
    # per subject: -1 nothing, -2 a dose that needs the X variant, >= 0 the row of a refused dose
    var first = List[Int](length=max(1, n_sub), fill=-1)
    var fp = _WP(unsafe_from_address=Int(first.unsafe_ptr()))
    var rf = _FP(unsafe_from_address=Int(rec.rf.unsafe_ptr()))
    var ri = _IP(unsafe_from_address=Int(rec.ri.unsafe_ptr()))
    var off = _IP(unsafe_from_address=Int(rec.sub_off.unsafe_ptr()))

    def subject(s: Int) {imm fp, imm rf, imm ri, imm off, imm alag}:
        for r in range(Int(off[unsafe_offset=s]), Int(off[unsafe_offset=s + 1])):  # driver-loop: over one subject's rows (admission, once per call)
            var form = nlme_depot_dose(rf, ri, r)
            if form == NLME_DEPOT_OTHER:
                continue
            if alag and form == NLME_DEPOT_SS2:
                fp[unsafe_offset=s] = r
                return
            fp[unsafe_offset=s] = -2
            if not alag:
                return

    host_parallelize(subject, n_sub, 8 * rec.n_rec)
    var x = False
    for s in range(n_sub):  # driver-loop: over the subjects' words (admission, once per call)
        if first[s] != -1:
            if first[s] == -2:
                x = True
                continue
            raise Error(nlme_ss2_lag_refusal(rec.order[first[s]]))
    _ = first^
    return x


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
    var tasks = host_predict_task_count_work(n, 64 * n)  # a record's words read, tested and written
    var chunk = (n + tasks - 1) // tasks
    # per chunk: the first refused record and its code; whether it is in order
    var bad = List[Int](length=tasks * 2, fill=-1)
    # then (lane w802) per chunk its first RATE -1 and first RATE -2 dose, each as record + 1
    var unsorted = List[Int](length=tasks * 4, fill=0)
    var bp = _WP(unsafe_from_address=Int(bad.unsafe_ptr()))
    var up = _WP(unsafe_from_address=Int(unsorted.unsafe_ptr()))
    var order = List[Int](length=n, fill=0)
    var op = _WP(unsafe_from_address=Int(order.unsafe_ptr()))

    def check(task: Int) {imm inp, imm rfp, imm rip, imm bp, imm up, imm op, imm chunk, imm n, imm tasks}:
        var lo = task * chunk
        var hi = min(n, lo + chunk)
        for i in range(lo, hi):  # driver-loop: over one chunk's records (the chunks run in parallel)
            op[unsafe_offset=i] = i
            var code = _normalise(inp, i, rfp, rip)
            if code != _OK:
                if code < _OK:
                    # lane w802: an admitted dose with a modelled rate (-1) or duration (-2), or a steady-state
                    # infusion record (-3): the chunk's first of each as record + 1 (0: none), in the chunk's three
                    # words after the `unsorted` words (the test above is the one every record took before)
                    var slot = tasks + 3 * task + (-code - 1)
                    if up[unsafe_offset=slot] == 0:
                        up[unsafe_offset=slot] = i + 1
                    continue
                bp[unsafe_offset=2 * task] = i
                bp[unsafe_offset=2 * task + 1] = code
                return
        for i in range(lo, hi):  # driver-loop: over one chunk's adjacent record pairs
            if i + 1 >= n:
                break
            var ida = _col(inp.id, i, Float32(0.0))
            var idb = _col(inp.id, i + 1, Float32(0.0))
            var ta = _col(inp.time, i, Float32(0.0))
            var tb = _col(inp.time, i + 1, Float32(0.0))
            if idb < ida or (idb == ida and tb < ta):
                up[unsafe_offset=task] = 1
                return

    host_parallelize(check, tasks)
    for task in range(tasks):  # driver-loop: over the chunks, in order (the lowest refused record first)
        if bad[2 * task] >= 0:
            raise Error(nlme_record_refusal(bad[2 * task + 1], bad[2 * task]))
    var sorted_already = True
    for task in range(tasks):  # driver-loop: over the chunks
        if unsorted[task] != 0:
            sorted_already = False
        # the chunks are in input order: the first chunk that saw one holds the first record
        if out.rate_r < 0 and unsorted[tasks + 3 * task] != 0:
            out.rate_r = unsorted[tasks + 3 * task] - 1
        if out.rate_d < 0 and unsorted[tasks + 3 * task + 1] != 0:
            out.rate_d = unsorted[tasks + 3 * task + 1] - 1
        if out.steady < 0 and unsorted[tasks + 3 * task + 2] != 0:
            out.steady = unsorted[tasks + 3 * task + 2] - 1
    if not sorted_already:
        var span = Span(unsafe_ptr=order.unsafe_ptr(), length=n)

        def less(a: Int, b: Int) {imm rfp} -> Bool:
            var ia = rfp[unsafe_offset=a * RF_STRIDE + 5]
            var ib = rfp[unsafe_offset=b * RF_STRIDE + 5]
            if ia != ib:
                return ia < ib
            var ta = rfp[unsafe_offset=a * RF_STRIDE + RF_TIME]
            var tb = rfp[unsafe_offset=b * RF_STRIDE + RF_TIME]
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
            var i = op[unsafe_offset=p]
            for w in range(RF_STRIDE):
                sfp[unsafe_offset=p * RF_STRIDE + w] = rfp[unsafe_offset=i * RF_STRIDE + w]
            for w in range(RI_STRIDE):
                sip[unsafe_offset=p * RI_STRIDE + w] = rip[unsafe_offset=i * RI_STRIDE + w]
            if Int(rip[unsafe_offset=i * RI_STRIDE + RI_EVID]) == EVID_OBS:
                nobs += 1
            if p == 0 or rfp[unsafe_offset=op[unsafe_offset=p - 1] * RF_STRIDE + 5] != rfp[unsafe_offset=i * RF_STRIDE + 5]:
                starts += 1
        cp[unsafe_offset=task + 1] = starts
        obp[unsafe_offset=task] = nobs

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
        var k = cp[unsafe_offset=task]
        for p in range(lo, hi):  # driver-loop: over one chunk's records (the chunks run in parallel)
            if p == 0 or sfp[unsafe_offset=(p - 1) * RF_STRIDE + 5] != sfp[unsafe_offset=p * RF_STRIDE + 5]:
                offp[unsafe_offset=k] = Int32(p)
                idp[unsafe_offset=k] = sfp[unsafe_offset=p * RF_STRIDE + 5]
                k += 1

    host_parallelize(place, tasks)
    out.sub_off[n_sub] = Int32(n)
    # lane pmx-gaps-1: the dosing engine holds PK_STREAMS_MAX running infusions and PK_PENDING_MAX pending ADDL
    # series per subject (pkpd/engine.mojo); data that need more are refused here, once per call, by name, instead of
    # giving that subject a NaN prediction inside the fit. One parallel pass over the subjects.
    var overflow = List[Int](length=n_sub, fill=-1)
    var ovp = _WP(unsafe_from_address=Int(overflow.unsafe_ptr()))
    var model = inp.model

    # lane w802: where the data has a record form of the X variant the fit runs that variant whatever the queues
    var plain = out.rate_r < 0 and out.rate_d < 0 and out.steady < 0

    def queues(sidx: Int) {imm sfp, imm sip, imm offp, imm ovp, imm model, imm plain}:
        # the engine's words on the task's own stack: not written unless the subject is over the bound
        var ws = Array[Float32, NLME_QUEUE_WORDS](uninitialized=True)
        ovp[unsafe_offset=sidx] = nlme_queue_overflow(model, sfp, sip, Int(offp[unsafe_offset=sidx]), Int(offp[unsafe_offset=sidx + 1]), plain,
                                        ws.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        _ = ws^

    host_parallelize(queues, n_sub, 32 * n)
    for sidx in range(n_sub):  # driver-loop: over the subjects' overflow words, in order (the first one named)
        if overflow[sidx] != -1:
            if overflow[sidx] == -2:
                # held as one train by the X variant (the test above is the one every subject took before)
                out.trains = True
                continue
            raise Error(nlme_queue_refusal(order[overflow[sidx]]))
    _ = overflow^
    # per subject: the covariates
    var ncov = inp.ncov
    out.sub_cov = List[Float32](length=max(1, n_sub * ncov), fill=Float32(0.0))
    var scp = _FP(unsafe_from_address=Int(out.sub_cov.unsafe_ptr()))
    var covaddr = inp.cov
    var bad_cov = List[Int](length=n_sub, fill=0)
    var bcp = _WP(unsafe_from_address=Int(bad_cov.unsafe_ptr()))

    def subject(sidx: Int) {imm offp, imm scp, imm op, imm covaddr, imm ncov, imm bcp}:
        var r0 = Int(offp[unsafe_offset=sidx])
        # (lane pkpd-unify-1: the per-record reset index pass is gone; the dosing engine resets its own state)
        if ncov > 0:
            var first = op[unsafe_offset=r0]
            var cv = _FP(unsafe_from_address=covaddr)
            for c in range(ncov):  # driver-loop: over the covariate columns
                var x = cv[unsafe_offset=first * ncov + c]
                if not is_finite32(x):
                    bcp[unsafe_offset=sidx] = 1
                scp[unsafe_offset=sidx * ncov + c] = x

    if ncov > 0:
        host_parallelize(subject, n_sub, 4 * n_sub * ncov)
    for sidx in range(n_sub):  # driver-loop: over the subjects' refusal words, in order
        if bad_cov[sidx] != 0:
            raise Error(nlme_covariate_refusal(order[Int(out.sub_off[sidx])]))
    out.order = order^
    _ = raw_f^
    _ = raw_i^
    _ = bad^
    _ = unsorted^
    _ = counts^
    _ = obs^
    _ = bad_cov^
    return out^
