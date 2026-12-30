# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECORDS ON THE DEVICE (lane w839): what nlme/records.mojo `nlme_records` builds on the host's cores, built by
kernels for a prediction, or a fit (lane w1180c), whose X (ID and TIME) is a slot of the device
(core/fold_x_device.mojo): the rows never visit the host. The keyword arrays (AMT .. ADDL, COV) are the call's host words,
uploaded once, or slots too, by their words below 0 (lane w1198); so is a fit's DV. `FIT`, a compile-time word of the two kernels
that read a record's DV or its event, is what a fit asks beside a prediction: the DV of every observation, and how many
observations there are.

    admit    a thread a record: its words and its refusal by the one body `nlme_row_words`; whether the next record
             goes before it
    order    where some record is out of order, two stable radix sorts of the record numbers (core/fast_radix_sort.mojo):
             by TIME, then by ID, so ties keep the input order, the host sort's order
    gather   a thread a record: the words in that order, the subject starts, the doses `nlme_depot_dose` tells apart
    place    the exclusive scan of the starts numbers the subjects; a thread a start writes its subject's offset, ID
             and covariates
    queue    a thread a subject, `nlme_queue_overflow`: only where some dose has a rate or an ADDL

A refusal is the host's, in its words, with the record it names: each kernel keeps the LOWEST record (or subject) of a
kind by an atomic minimum, which no order of the threads changes. Three waits a call, a dozen words each: the refusals,
the number of subjects (the sizes of what follows), the subjects' refusals.

`NlmeDeviceRecords` is what the backend reads (nlme/device_backend.mojo), whoever built it: the host's records uploaded
(`nlme_records_upload`) or these."""
from std.atomic import Atomic
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len, frs_exclusive_scan, frs_scan_blocks
from core.fold_x_device import fold_x_fill
from core.segmented_sort import float_to_sortable
from nlme.arith import is_finite32, nan32
from nlme.layout import DG_STRIDE, EVID_OBS, MQ, RF_RATE, RF_STRIDE, RI_ADDL, RI_EVID, RI_STRIDE, model_is_oral
from nlme.pack_run import nlme_fitted_at
from nlme.records import (
    NLME_DEPOT_OTHER, NLME_QUEUE_WORDS, NlmeRecordInput, NlmeRecords, NlmeRow, nlme_covariate_refusal,
    nlme_depot_dose, nlme_evid_default, nlme_queue_overflow, nlme_queue_refusal, nlme_record_refusal, nlme_row_words,
)
from nlme.spec import NF, NI

comptime NU = MutPointer[UInt32, MutAnyOrigin]
comptime _TPB = 64
comptime _NONE = Int32(2147483647)

# the notes: each the lowest record (or sorted place, or subject) of its kind, `_NONE` for none; two counts
comptime _BAD = 0         # a refused record
comptime _MODELLED = 1    # 1 a RATE -1 dose, 2 a RATE -2 dose, 3 a steady-state infusion (nlme_row_words' -1, -2, -3)
comptime _ORDER = 4       # a record the next one goes before
comptime _QUEUE = 5       # a dose with a rate or an ADDL
comptime _SUBJECTS = 6    # the number of subjects
comptime _DEPOT = 7       # a dose into CMT 1 that is no plain bolus (its sorted place)
comptime _COV = 8         # a subject with a covariate that is not finite
comptime _OVER = 9        # a subject whose queue overflows in every variant
comptime _TRAINS = 10     # a subject whose queue overflows in the variant X False alone
comptime _OBS = 11        # the number of observations (a fit's)
comptime _NOTES = 12
comptime _ID_WORD = 5     # nlme/records.mojo: a row's ID behind its RF words
comptime _ABSENT = 15     # `_keyword`: no such column


@fieldwise_init
struct NlmeDeviceRecords(Movable):
    """The sorted record words, the subjects' offsets and covariates on the device; `ids` the subjects' IDs on the host
    where the backend names one (its variant X), else empty."""
    var n_sub: Int
    var n_rec: Int
    var ncov: Int
    var rf: DeviceBuffer[DType.float32]
    var ri: DeviceBuffer[DType.int32]
    var off: DeviceBuffer[DType.int32]
    var cov: DeviceBuffer[DType.float32]
    var ids: List[Float32]


@fieldwise_init
struct NlmeHandedRecords(Movable):
    """`nlme_records_handed`'s answer: the counts and notes of `NlmeRecords` with its lists empty, the words on the
    device, `order` the input record of each sorted place, `sub_id` the subjects' IDs; `depot` what
    `nlme_dose_param_check` finds: some dose into CMT 1 is no plain bolus."""
    var words: NlmeRecords
    var rf: DeviceBuffer[DType.float32]
    var ri: DeviceBuffer[DType.int32]
    var off: DeviceBuffer[DType.int32]
    var cov: DeviceBuffer[DType.float32]
    var order: DeviceBuffer[DType.uint32]
    var sub_id: DeviceBuffer[DType.float32]
    var depot: Bool

    def for_backend(self) -> NlmeDeviceRecords:
        return NlmeDeviceRecords(self.words.n_sub, self.words.n_rec, self.words.ncov, self.rf.copy(), self.ri.copy(),
                                 self.off.copy(), self.cov.copy(), List[Float32]())

    def for_fit(self, ctx: DeviceContext) raises -> NlmeDeviceRecords:
        """`for_backend` with the subjects' IDs on the host, which a fit answers (subject_ids_) and by which its refusals
        name a subject: n_sub words home, one wait."""
        var held = self.for_backend()
        var ids = List[Float32](length=self.words.n_sub, fill=Float32(0.0))
        ctx.enqueue_copy(dst_ptr=ids.unsafe_ptr(), src_buf=self.sub_id)
        ctx.synchronize()
        swap(held.ids, ids)
        return held^


def nlme_records_upload(ctx: DeviceContext, rec: NlmeRecords) raises -> NlmeDeviceRecords:
    """The host's records onto the device. Enqueued: the caller keeps `rec` past its wait."""
    var rf = ctx.enqueue_create_buffer[DType.float32](rec.n_rec * RF_STRIDE)
    var ri = ctx.enqueue_create_buffer[DType.int32](rec.n_rec * RI_STRIDE)
    var off = ctx.enqueue_create_buffer[DType.int32](rec.n_sub + 1)
    var cov = ctx.enqueue_create_buffer[DType.float32](len(rec.sub_cov))
    ctx.enqueue_copy(dst_buf=rf, src_ptr=rec.rf.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=ri, src_ptr=rec.ri.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=off, src_ptr=rec.sub_off.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=cov, src_ptr=rec.sub_cov.unsafe_ptr())
    return NlmeDeviceRecords(rec.n_sub, rec.n_rec, rec.ncov, rf^, ri^, off^, cov^, List[Float32]())


# ---------------------------------------------------------------- the kernels


from core.launch_words import launch_tid as _thread


@always_inline
def _blocks(n: Int) -> Int:
    return max(1, (n + _TPB - 1) // _TPB)


@always_inline
def _order_key(x: Float32) -> UInt32:
    """The unsigned key whose order is the float order of a finite x, both zeros one key: the host's `<`."""
    var bits = bitcast[DType.uint32](x)
    if (bits & UInt32(0x7FFFFFFF)) == UInt32(0):
        bits = UInt32(0)
    return float_to_sortable(bits)


@always_inline
def _keyword(kw: NF, places: UInt32, j: Int, n: Int, i: Int, default: Float32) -> Float32:
    """Record i's value of keyword array j (AMT, EVID, MDV, RATE, CMT, SS, II, ADDL): `places` holds, four bits a
    column, which block of n words of `kw` it is, or `_ABSENT`."""
    var block = Int((places >> UInt32(4 * j)) & UInt32(15))
    if block == _ABSENT:
        return default
    return kw[unsafe_offset=block * n + i]


def nlme_admit_kernel[FIT: Bool](x: NF, dv: NF, kw: NF, places: UInt32, oral: Int32, rf: NF, ri: NI, order: NU, codes: NI,
                                 notes: NI, n_in: Int32):
    """`dv`: a fit's observed values, one a record; one word that is not read for a prediction."""
    var i = _thread()
    var n = Int(n_in)
    if i >= n:
        return
    var y = nan32()
    comptime if FIT:
        y = dv[unsafe_offset=i]
    var amt = _keyword(kw, places, 0, n, i, Float32(0.0))
    var row = NlmeRow(
        x[unsafe_offset=2 * i], x[unsafe_offset=2 * i + 1], y, amt, _keyword(kw, places, 1, n, i, nlme_evid_default(amt)),
        _keyword(kw, places, 2, n, i, Float32(0.0)), _keyword(kw, places, 3, n, i, Float32(0.0)),
        _keyword(kw, places, 4, n, i, Float32(0.0)), _keyword(kw, places, 5, n, i, Float32(0.0)),
        _keyword(kw, places, 6, n, i, Float32(0.0)), _keyword(kw, places, 7, n, i, Float32(0.0)))
    order[unsafe_offset=i] = UInt32(i)
    var code = nlme_row_words(row, oral != Int32(0), FIT, i, rf, ri)
    codes[unsafe_offset=i] = Int32(code)
    if code > 0:
        _ = Atomic.min(notes.unsafe_offset(_BAD), Int32(i))
        return
    if code < 0:
        _ = Atomic.min(notes.unsafe_offset(_MODELLED - code - 1), Int32(i))
    if rf[unsafe_offset=i * RF_STRIDE + RF_RATE] != Float32(0.0) or ri[unsafe_offset=i * RI_STRIDE + RI_ADDL] > Int32(0):
        _ = Atomic.min(notes.unsafe_offset(_QUEUE), Int32(i))
    if i + 1 < n:
        var a = _order_key(x[unsafe_offset=2 * i])
        var b = _order_key(x[unsafe_offset=2 * i + 2])
        if b < a or (b == a and _order_key(x[unsafe_offset=2 * i + 3]) < _order_key(x[unsafe_offset=2 * i + 1])):
            _ = Atomic.min(notes.unsafe_offset(_ORDER), Int32(i))


def nlme_key_kernel(x: NF, word: Int32, order: NU, keys: NU, n: Int32):
    var p = _thread()
    if p >= Int(n):
        return
    keys[unsafe_offset=p] = _order_key(x[unsafe_offset=2 * Int(order[unsafe_offset=p]) + Int(word)])


def nlme_gather_kernel[FIT: Bool](raw_f: NF, raw_i: NI, order: NU, rf: NF, ri: NI, start: NI, place: NI, notes: NI,
                                  n: Int32):
    var p = _thread()
    if p >= Int(n):
        return
    var i = Int(order[unsafe_offset=p])
    for w in range(RF_STRIDE):  # small-loop(a record's float words)
        rf[unsafe_offset=p * RF_STRIDE + w] = raw_f[unsafe_offset=i * RF_STRIDE + w]
    for w in range(RI_STRIDE):  # small-loop(a record's integer words)
        ri[unsafe_offset=p * RI_STRIDE + w] = raw_i[unsafe_offset=i * RI_STRIDE + w]
    var first = p == 0
    if not first:
        first = (_order_key(raw_f[unsafe_offset=Int(order[unsafe_offset=p - 1]) * RF_STRIDE + _ID_WORD])
                 != _order_key(raw_f[unsafe_offset=i * RF_STRIDE + _ID_WORD]))
    var mark = Int32(1) if first else Int32(0)
    start[unsafe_offset=p] = mark
    place[unsafe_offset=p] = mark
    if first:
        _ = Atomic.fetch_add(notes.unsafe_offset(_SUBJECTS), Int32(1))
    if nlme_depot_dose(raw_f, raw_i, i) != NLME_DEPOT_OTHER:
        _ = Atomic.min(notes.unsafe_offset(_DEPOT), Int32(p))
    comptime if FIT:
        if raw_i[unsafe_offset=i * RI_STRIDE + RI_EVID] == Int32(EVID_OBS):
            _ = Atomic.fetch_add(notes.unsafe_offset(_OBS), Int32(1))


def nlme_place_kernel(rf: NF, start: NI, place: NI, order: NU, cov: NF, ncov: Int32, off: NI, sub_id: NF, sub_cov: NF,
                      notes: NI, n: Int32, n_sub: Int32):
    var p = _thread()
    if p >= Int(n):
        return
    if p == Int(n) - 1:
        off[unsafe_offset=Int(n_sub)] = n
    if start[unsafe_offset=p] == Int32(0):
        return
    var s = Int(place[unsafe_offset=p])
    off[unsafe_offset=s] = Int32(p)
    sub_id[unsafe_offset=s] = rf[unsafe_offset=p * RF_STRIDE + _ID_WORD]
    var width = Int(ncov)
    var given = Int(order[unsafe_offset=p]) * width
    for c in range(width):  # small-loop(the covariate columns of a subject's first record)
        var v = cov[unsafe_offset=given + c]
        if not is_finite32(v):
            _ = Atomic.min(notes.unsafe_offset(_COV), Int32(s))
        sub_cov[unsafe_offset=s * width + c] = v


def nlme_queue_kernel(model: Int32, plain: Int32, rf: NF, ri: NI, off: NI, ws: NF, over: NI, notes: NI, n_sub: Int32):
    """The engine's words: on Apple the kernel's own frame, elsewhere the thread's part of `ws` (AGENTS.md part 6;
    nlme/passes_columns.mojo)."""
    var s = _thread()
    if s >= Int(n_sub):
        return
    var row = -1
    comptime if TARGET_HAS_APPLE_GPU:
        var own = Array[Float32, NLME_QUEUE_WORDS](uninitialized=True)
        row = nlme_queue_overflow(Int(model), rf, ri, Int(off[unsafe_offset=s]), Int(off[unsafe_offset=s + 1]), plain != Int32(0),
                                  own.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        _ = own^
    else:
        row = nlme_queue_overflow(Int(model), rf, ri, Int(off[unsafe_offset=s]), Int(off[unsafe_offset=s + 1]), plain != Int32(0),
                                  ws.unsafe_offset(s * NLME_QUEUE_WORDS))
    over[unsafe_offset=s] = Int32(row)
    if row >= 0:
        _ = Atomic.min(notes.unsafe_offset(_OVER), Int32(s))
    elif row == -2:
        _ = Atomic.min(notes.unsafe_offset(_TRAINS), Int32(s))


def nlme_fitted_eta_kernel(sub_id: NF, fitted_ids: NF, fitted_eta: NF, fitted: Int32, q: Int32, eta: NF, n_sub: Int32):
    """Each subject's etas by its ID, 0 for one the fit did not see (nlme/pack_run.mojo `nlme_fitted_etas`)."""
    var s = _thread()
    if s >= Int(n_sub):
        return
    var at = nlme_fitted_at(fitted_ids, Int(fitted), sub_id[unsafe_offset=s])
    for a in range(MQ):  # small-loop(the etas)
        eta[unsafe_offset=s * MQ + a] = fitted_eta[unsafe_offset=at * Int(q) + a] if at >= 0 and a < Int(q) else Float32(0.0)


def nlme_input_order_kernel(dg: NF, word: Int32, order: NU, dst: NF, n: Int32):
    """Word `word` of every sorted record's diagnostics, back in input order."""
    var p = _thread()
    if p >= Int(n):
        return
    dst[unsafe_offset=Int(order[unsafe_offset=p])] = dg[unsafe_offset=p * DG_STRIDE + Int(word)]


def nlme_input_rows_kernel(dg: NF, order: NU, dst: NF, n: Int32):
    """Every word of every sorted record's diagnostics, back in input order (a fit's: lane w1180c)."""
    var p = _thread()
    if p >= Int(n):
        return
    var row = Int(order[unsafe_offset=p])
    for w in range(DG_STRIDE):  # small-loop(a record's diagnostics words)
        dst[unsafe_offset=row * DG_STRIDE + w] = dg[unsafe_offset=p * DG_STRIDE + w]


# ---------------------------------------------------------------- the build


def _word_at[dt: DType](ctx: DeviceContext, buf: DeviceBuffer[dt], at: Int) raises -> Int:
    """One word of a buffer (a refusal's: which record it names)."""
    var got = List[Scalar[dt]](length=1, fill=Scalar[dt](0))
    var view = buf.create_sub_buffer[dt](at, 1)
    ctx.enqueue_copy(dst_ptr=got.unsafe_ptr(), src_buf=view)
    ctx.synchronize()
    _ = view^
    return Int(got[0])


def _read_notes(ctx: DeviceContext, notes: DeviceBuffer[DType.int32], mut said: List[Int32]) raises:
    ctx.enqueue_copy(dst_ptr=said.unsafe_ptr(), src_buf=notes)
    ctx.synchronize()


def _noted(word: Int32) -> Int:
    return -1 if word == _NONE else Int(word)


def _sort_records(ctx: DeviceContext, mut x: DeviceBuffer[DType.float32], mut order: DeviceBuffer[DType.uint32],
                  n: Int) raises:
    """`order` (0 .. n - 1) by (ID, TIME), ties in input order. Waits: its scratch is released here."""
    var keys = ctx.enqueue_create_buffer[DType.uint32](n)
    var spare_keys = ctx.enqueue_create_buffer[DType.uint32](n)
    var spare_order = ctx.enqueue_create_buffer[DType.uint32](n)
    var counts = ctx.enqueue_create_buffer[DType.int32](frs_counts_len(n))
    for word in range(1, -1, -1):  # driver-loop: over the two keys, TIME then ID
        ctx.enqueue_function[nlme_key_kernel](
            x.unsafe_ptr(), Int32(word), order.unsafe_ptr(), keys.unsafe_ptr(), Int32(n),
            grid_dim=(_blocks(n), 1, 1), block_dim=(_TPB, 1, 1))
        fast_radix_sort_pairs_u32(ctx, n, keys, order, spare_keys, spare_order, counts)
    ctx.synchronize()
    _ = keys^
    _ = spare_keys^
    _ = spare_order^
    _ = counts^


def nlme_records_handed[FIT: Bool = False](ctx: DeviceContext, inp: NlmeRecordInput,
                                           x_word: Int) raises -> NlmeHandedRecords:
    """`nlme_records` of records whose ID and TIME are the two columns of the slot `x_word` names (module note); `inp`
    holds the keyword arrays, neither ID nor TIME, and for a fit (`FIT`) DV: the word of its slot, or its host address."""
    var n = inp.n
    if n <= 0:
        raise Error("ValueError: the data has no records")
    var x = ctx.enqueue_create_buffer[DType.float32](2 * n)
    fold_x_fill(ctx, x, x_word, 2 * n)
    var dv = ctx.enqueue_create_buffer[DType.float32](n if FIT else 1)
    comptime if FIT:
        fold_x_fill(ctx, dv, inp.dv, n)
    # the keyword arrays given, a block of n words each
    var columns: List[Int] = [inp.amt, inp.evid, inp.mdv, inp.rate, inp.cmt, inp.ss, inp.ii, inp.addl]
    var places = UInt32(0)
    var given = 0
    for j in range(len(columns)):  # small-loop(the eight keyword arrays)
        places |= UInt32(given if columns[j] != 0 else _ABSENT) << UInt32(4 * j)
        if columns[j] != 0:
            given += 1
    var kw = ctx.enqueue_create_buffer[DType.float32](max(1, given * n))
    var cov = ctx.enqueue_create_buffer[DType.float32](max(1, n * inp.ncov))
    var blocks = List[DeviceBuffer[DType.float32]](capacity=given)
    for j in range(len(columns)):  # small-loop(the eight keyword arrays: one upload or one device copy each)
        if columns[j] != 0:
            var block = kw.create_sub_buffer[DType.float32](len(blocks) * n, n)
            fold_x_fill(ctx, block, columns[j], n)  # (the whole of `block`, whichever memory the array lies in)
            blocks.append(block^)
    if inp.ncov > 0:
        fold_x_fill(ctx, cov, inp.cov, n * inp.ncov)
    var notes = ctx.enqueue_create_buffer[DType.int32](_NOTES)
    var said = List[Int32](length=_NOTES, fill=_NONE)
    said[_SUBJECTS] = Int32(0)
    said[_OBS] = Int32(0)
    ctx.enqueue_copy(dst_buf=notes, src_ptr=said.unsafe_ptr())
    var raw_f = ctx.enqueue_create_buffer[DType.float32](n * RF_STRIDE)
    var raw_i = ctx.enqueue_create_buffer[DType.int32](n * RI_STRIDE)
    var order = ctx.enqueue_create_buffer[DType.uint32](n)
    var codes = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[nlme_admit_kernel[FIT]](
        x.unsafe_ptr(), dv.unsafe_ptr(), kw.unsafe_ptr(), places, Int32(1 if model_is_oral(inp.model) else 0), raw_f.unsafe_ptr(),
        raw_i.unsafe_ptr(), order.unsafe_ptr(), codes.unsafe_ptr(), notes.unsafe_ptr(), Int32(n),
        grid_dim=(_blocks(n), 1, 1), block_dim=(_TPB, 1, 1))
    _read_notes(ctx, notes, said)
    _ = dv^
    _ = blocks^
    _ = kw^
    if said[_BAD] != _NONE:
        var record = Int(said[_BAD])
        raise Error(nlme_record_refusal(_word_at(ctx, codes, record), record))
    _ = codes^
    var words = NlmeRecords()
    words.n_rec = n
    words.ncov = inp.ncov
    words.rate_r = _noted(said[_MODELLED])
    words.rate_d = _noted(said[_MODELLED + 1])
    words.steady = _noted(said[_MODELLED + 2])
    if said[_ORDER] != _NONE:
        _sort_records(ctx, x, order, n)
    _ = x^
    var rf = ctx.enqueue_create_buffer[DType.float32](n * RF_STRIDE)
    var ri = ctx.enqueue_create_buffer[DType.int32](n * RI_STRIDE)
    var start = ctx.enqueue_create_buffer[DType.int32](n)
    var place = ctx.enqueue_create_buffer[DType.int32](n)
    var sums = ctx.enqueue_create_buffer[DType.int32](max(1, frs_scan_blocks(n)))
    ctx.enqueue_function[nlme_gather_kernel[FIT]](
        raw_f.unsafe_ptr(), raw_i.unsafe_ptr(), order.unsafe_ptr(), rf.unsafe_ptr(), ri.unsafe_ptr(),
        start.unsafe_ptr(), place.unsafe_ptr(), notes.unsafe_ptr(), Int32(n),
        grid_dim=(_blocks(n), 1, 1), block_dim=(_TPB, 1, 1))
    frs_exclusive_scan(ctx, place, n, sums)
    _read_notes(ctx, notes, said)
    _ = raw_f^
    _ = raw_i^
    _ = sums^
    var n_sub = Int(said[_SUBJECTS])
    words.n_sub = n_sub
    words.n_obs = Int(said[_OBS])  # (0 for a prediction, which asks for none)
    var off = ctx.enqueue_create_buffer[DType.int32](n_sub + 1)
    var sub_id = ctx.enqueue_create_buffer[DType.float32](n_sub)
    var sub_cov = ctx.enqueue_create_buffer[DType.float32](max(1, n_sub * inp.ncov))
    ctx.enqueue_function[nlme_place_kernel](
        rf.unsafe_ptr(), start.unsafe_ptr(), place.unsafe_ptr(), order.unsafe_ptr(), cov.unsafe_ptr(), Int32(inp.ncov),
        off.unsafe_ptr(), sub_id.unsafe_ptr(), sub_cov.unsafe_ptr(), notes.unsafe_ptr(), Int32(n), Int32(n_sub),
        grid_dim=(_blocks(n), 1, 1), block_dim=(_TPB, 1, 1))
    var queued = said[_QUEUE] != _NONE
    var over = ctx.enqueue_create_buffer[DType.int32](n_sub if queued else 1)
    var held = 1
    comptime if not TARGET_HAS_APPLE_GPU:
        if queued:
            held = n_sub * NLME_QUEUE_WORDS
    var ws = ctx.enqueue_create_buffer[DType.float32](held)
    if queued:
        var plain = words.rate_r < 0 and words.rate_d < 0 and words.steady < 0
        ctx.enqueue_function[nlme_queue_kernel](
            Int32(inp.model), Int32(1 if plain else 0), rf.unsafe_ptr(), ri.unsafe_ptr(), off.unsafe_ptr(),
            ws.unsafe_ptr(), over.unsafe_ptr(), notes.unsafe_ptr(), Int32(n_sub),
            grid_dim=(_blocks(n_sub), 1, 1), block_dim=(_TPB, 1, 1))
    _read_notes(ctx, notes, said)
    _ = start^
    _ = place^
    _ = cov^
    _ = ws^
    if said[_OVER] != _NONE:
        raise Error(nlme_queue_refusal(_word_at(ctx, order, _word_at(ctx, over, Int(said[_OVER])))))
    _ = over^
    if said[_COV] != _NONE:
        raise Error(nlme_covariate_refusal(_word_at(ctx, order, _word_at(ctx, off, Int(said[_COV])))))
    _ = notes^
    words.trains = said[_TRAINS] != _NONE
    return NlmeHandedRecords(words^, rf^, ri^, off^, sub_cov^, order^, sub_id^, said[_DEPOT] != _NONE)
