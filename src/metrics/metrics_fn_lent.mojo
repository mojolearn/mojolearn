# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARRAYS OF A LABEL OR SCORE METRIC LENT ON THE DEVICE (lane w911, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md
part (d) T2): what the typed entry (metrics/metrics_fn_entry.mojo) does with the arrays its schema rows mark "device_read".

  fn_lent_request   once per call that was lent an array: each lent address of the request replaced by the hand-off word
                    of its slot (metrics/metric_lent.mojo `MetricLent`; below 0, core/fold_x_word.mojo) and its dtype word
                    by the plain dtype, and for each lent label side a slot for its codes. From here on the ops read a
                    score, an X or weights by that word (metrics/metrics_fn_kept.mojo `fn_kept_buffer`), which every
                    program and table entry already takes: the same kernels on the same words.
  fn_lab_of         `fn_lab` of a request's label side: the host encoder, or for a lent side THE label encoder on the device
                    (metrics/slot_entry_device.mojo MS_ENCODE). The k sorted classes come home (the ops decide by them: the
                    pos_label, `labels`, the refusals); the codes stay in their slot (`FnLab.slot`) and a run maps them
                    through the class table of the call first, on the device.
  fn_lab_number_of  the same of `fn_lab_number` (accuracy_score's number labels).
  fn_i32_of         the same of `fn_i32_labels` (the raw int32 words of a label vector).
  fn_codes_home     a lent side's codes on the host: a refusal's row, never a served call.
  fn_unit_range     whether lent scores are finite and in [0, 1]: one stage on the device, three flag words home.

THE SAME BITS. The device encoder's classes and codes are the host encoder's (metrics/metric_labels_device.mojo SAME BYTES
AS THE HOST COLUMN): integers fixed by the labels alone.

CARE: a call over host arrays pays one test of its three dtype words together (the entry's) and one compare of the
address at each label side. A lent label side: the encoder's launches and two waits (its status, its classes). No state."""
from std.memory import bitcast
from core.arena_prog_run import MetricKeptInputs, MetricRoute, metric_inputs_run
from core.admitted_refusals import admitted_finite_wording
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_SIGNED
from core.device_lent import lent_home
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fold_x_device import FOLD_X_STORE
from core.fold_x_word import fold_x_slot
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.metrics_program_plan import MetricProgramPlan
from metrics.metric_lent import MetricLent
from metrics.metrics_cluster_table import cluster_slots_run
from metrics.metrics_exp_rank_run import ProbaShape, proba_stages
from metrics.metrics_fn_labels import (
    FnClasses, FnLab, fn_float_key, fn_i32_labels, fn_i32_range_text, fn_i32_shape, fn_lab, fn_lab_number,
)
from metrics.metrics_fn_request import (
    FA_CLUSTER, FA_PRED, FA_PRED_CODES, FA_TRUE, FA_TRUE_CODES, FA_WEIGHTS, FI_COLS, FI_D, FI_N, FI_PRED_COLS,
    FI_PRED_DTYPE, FI_PRED_ROWS, FI_TRUE_COLS, FI_TRUE_DTYPE, FI_WEIGHTS_DTYPE, FN_ACCURACY, FN_CALINSKI, FN_DAVIES,
    FN_SILHOUETTE_SAMPLES, FN_SILHOUETTE_SCORE, FN_TRUSTWORTHINESS, FnWords, fn_companion,
)
from metrics.slot_ops import MS_ENCODE


@always_inline
def fn_request_lent(q: FnWords) -> Bool:
    """Whether an array of the request was lent on the device: one test of the three dtype words together. The regression
    ops ask it of none (metrics/metrics_fn_regression.mojo reads its own words)."""
    return on_device(q[unsafe_offset=FI_TRUE_DTYPE] | q[unsafe_offset=FI_PRED_DTYPE] | q[unsafe_offset=FI_WEIGHTS_DTYPE])


def _lend(op: Int, a: FnWords, q: FnWords, which: Int, dtype_word: Int, codes_word: Int, elements: Int,
          mut lent: MetricLent) raises:
    """One lent array of the request (module note `fn_lent_request`)."""
    var dtype = q[unsafe_offset=dtype_word] & ~DEVICE_ARRAY_BIT
    q[unsafe_offset=dtype_word] = dtype
    if elements < 1:
        return  # (an empty array holds no word: its address stays a host form no op reads an element of)
    var wide = dtype == MEMBER_I64 or dtype == MEMBER_F64
    a[unsafe_offset=which] = lent.slots.word(a[unsafe_offset=which], 2 * elements if wide else elements, True)
    if codes_word != 0 and (dtype != MEMBER_F32 or op == FN_ACCURACY):
        a[unsafe_offset=codes_word] = lent.codes(elements)


def fn_lent_request(op: Int, a: FnWords, q: FnWords, mut lent: MetricLent) raises:
    """The request of a call that was lent an array, as the ops read it (module note). Once per such call."""
    var x_first = (op == FN_SILHOUETTE_SCORE or op == FN_SILHOUETTE_SAMPLES or op == FN_TRUSTWORTHINESS
                   or op == FN_CALINSKI or op == FN_DAVIES)
    var n = q[unsafe_offset=FI_N]
    if on_device(q[unsafe_offset=FI_TRUE_DTYPE]):
        _lend(op, a, q, FA_TRUE, FI_TRUE_DTYPE, FA_TRUE_CODES, n * max(q[unsafe_offset=FI_COLS] if x_first else q[unsafe_offset=FI_TRUE_COLS], 1),
              lent)
    if on_device(q[unsafe_offset=FI_PRED_DTYPE]):
        # the second array's rows are the first's where the call binds one symbol for both (its own word is then 0)
        var rows = q[unsafe_offset=FI_PRED_ROWS] if q[unsafe_offset=FI_PRED_ROWS] > 0 else n
        var cols = q[unsafe_offset=FI_PRED_COLS] if x_first else max(q[unsafe_offset=FI_COLS], q[unsafe_offset=FI_PRED_COLS])
        if op == FN_TRUSTWORTHINESS:
            cols = q[unsafe_offset=FI_D]
        _lend(op, a, q, FA_PRED, FI_PRED_DTYPE, FA_PRED_CODES, rows * max(cols, 1), lent)
    if a[unsafe_offset=FA_WEIGHTS] != 0 and on_device(q[unsafe_offset=FI_WEIGHTS_DTYPE]):  # (int 27 is contingency_matrix's `dtype`: no weights there)
        _lend(op, a, q, FA_WEIGHTS, FI_WEIGHTS_DTYPE, 0, n, lent)


@always_inline
def fn_answers_there(a: FnWords, lab: FnLab) -> Bool:
    """Whether a curve function's rows stay on the device (lane w928, metrics/metric_lent.mojo `CurveLent`): the scores, the
    weights or the labels were lent there."""
    return a[unsafe_offset=FA_PRED] < 0 or a[unsafe_offset=FA_WEIGHTS] < 0 or lab.slot >= 0


# ---- the label step of a side


@always_inline
def _dtype_of(q: FnWords, which: Int) -> Int:
    return q[unsafe_offset=FI_TRUE_DTYPE] if which == FA_TRUE else q[unsafe_offset=FI_PRED_DTYPE]


@always_inline
def _codes_of(a: FnWords, which: Int) -> Int:
    return a[unsafe_offset=FA_TRUE_CODES] if which == FA_TRUE else a[unsafe_offset=FA_PRED_CODES]


def _encoded(a: FnWords, which: Int, dtype: Int, n: Int, mut home: List[UInt64]) raises -> Int:
    """THE LABEL ENCODER over the `n` labels of dtype `dtype` lent at `a[which]` (MS_ENCODE): their codes in the side's
    slot, the k sorted classes at their own width in `home`; answers k, or -2 for a NaN."""
    var item = 8 if dtype == MEMBER_I64 or dtype == MEMBER_F64 else 4
    home = List[UInt64](unsafe_uninit_length=n)  # the encoder writes its first k items alone, and only those are read
    var kept = MetricKeptInputs()
    kept.add(a[unsafe_offset=which], fold_x_slot(a[unsafe_offset=which]), List[Int32]())
    var addrs: List[Int] = [a[unsafe_offset=which]]
    var ints: List[Int] = [n, CAST_KIND_FLOAT if dtype == MEMBER_F32 or dtype == MEMBER_F64 else CAST_KIND_SIGNED, item,
                           fold_x_slot(_codes_of(a, which))]
    var outs: List[Int] = [Int(home.unsafe_ptr())]
    var values = List[Float64]()
    var k = cluster_slots_run(fn_companion(a, FA_CLUSTER, "cluster label-pair table"), MS_ENCODE, kept, addrs, ints,
                              List[Float64](), outs, values)
    _ = len(home)  # written through its address above
    return k


@always_inline
def _half(words: List[UInt64], i: Int) -> UInt32:
    """Item i of the 4-byte items the encoder packed in `words`, the first in a word's low half (every host is little-endian)."""
    return UInt32((words[i >> 1] >> UInt64(32 * (i & 1))) & UInt64(0xFFFFFFFF))


def fn_lab_of(a: FnWords, q: FnWords, which: Int, n: Int, name: String) raises -> FnLab:
    """`fn_lab` of the request's label side `which` (FA_TRUE, FA_PRED) of `n` rows (module note). A lent side is int32 or
    int64 (the schema's "device_read"), so nothing is left for the host encoder's dtype refusals."""
    var dtype = _dtype_of(q, which)
    if a[unsafe_offset=which] >= 0:
        return fn_lab(a[unsafe_offset=which], dtype, n, name)
    var home = List[UInt64]()
    var k = _encoded(a, which, dtype, n, home)
    var c = FnClasses(False)
    for i in range(k):  # small-loop(the distinct classes)
        if dtype == MEMBER_I64:
            c.append_int(bitcast[DType.int64](home[i]))
        else:
            c.append_int(Int64(bitcast[DType.int32](_half(home, i))))
    return FnLab(c^, n, fold_x_slot(_codes_of(a, which)))


def fn_lab_number_of(a: FnWords, q: FnWords, which: Int, n: Int, name: String, mut continuous: Bool) raises -> FnLab:
    """`fn_lab_number` of the request's side `which` (module note): the classes as float order keys, a NaN or an infinity
    refused and a fraction named in its words, all read from the k classes that came home."""
    var dtype = _dtype_of(q, which)
    if a[unsafe_offset=which] >= 0:
        return fn_lab_number(a[unsafe_offset=which], dtype, n, name, continuous)
    continuous = False
    var home = List[UInt64]()
    var k = _encoded(a, which, dtype, n, home)
    var c = FnClasses(False)
    var finite = k >= 0  # (-2: a NaN)
    for i in range(k):  # small-loop(the distinct classes; as many as the rows for a continuous side, refused below)
        var v: Float64
        if dtype == MEMBER_F32:
            v = Float64(bitcast[DType.float32](_half(home, i)))
        elif dtype == MEMBER_F64:
            v = bitcast[DType.float64](home[i])
        elif dtype == MEMBER_I64:
            v = Float64(bitcast[DType.int64](home[i]))
        else:
            v = Float64(bitcast[DType.int32](_half(home, i)))
        if v - v != 0.0:
            finite = False
            break
        # (a float64 of 2^53 or more is a whole number)
        if abs(v) < 9007199254740992.0 and Float64(Int(v)) != v:
            continuous = True
        c.append_int(fn_float_key(v))
    if not finite:
        raise Error("ValueError: " + admitted_finite_wording(name, "y"))
    if continuous:
        return FnLab(FnClasses(False), List[Int32](), n)
    return FnLab(c^, n, fold_x_slot(_codes_of(a, which)))


def fn_i32_table(lab: FnLab, name: String) raises -> List[Int32]:
    """The int32 value of each class of a lent int64 side (code -> label), refused in `fn_i32_labels`' words outside int32:
    the classes are sorted, so the first and the last decide."""
    var k = lab.classes.count()
    if lab.classes.ints[0] < Int64(-2147483648) or lab.classes.ints[k - 1] > Int64(2147483647):
        raise Error(fn_i32_range_text(name))
    var table = List[Int32](capacity=k)
    for i in range(k):  # small-loop(the distinct classes)
        table.append(Int32(lab.classes.ints[i]))
    return table^


def fn_i32_of(a: FnWords, q: FnWords, which: Int, n: Int, cols: Int, name: String, mut held: List[Int32],
              mut kept: MetricKeptInputs) raises -> Int:
    """`fn_i32_labels` of the request's side `which` (module note): the host words' address, or for a lent side the word a
    run finds them by in `kept`: the int32 words where they lie, or an int64 side's codes with the class values as their
    table, which the run maps first: the narrowed labels."""
    var dtype = _dtype_of(q, which)
    if a[unsafe_offset=which] >= 0:
        return fn_i32_labels(a[unsafe_offset=which], dtype, n, cols, name, held)
    fn_i32_shape(n, cols, name)
    if dtype == MEMBER_I32:
        kept.add(a[unsafe_offset=which], fold_x_slot(a[unsafe_offset=which]), List[Int32]())
        return a[unsafe_offset=which]
    var lab = fn_lab_of(a, q, which, n, name)
    kept.add(_codes_of(a, which), lab.slot, fn_i32_table(lab, name))
    return _codes_of(a, which)


def fn_codes_home(lab: FnLab) raises -> List[Int32]:
    """The codes of a lent side on the host (module note: a refusal's row)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var words = lent_home(Int(FOLD_X_STORE.get_or_create_ptr()[].ptr(lab.slot, lab.n)), lab.n)
        var codes = List[Int32](capacity=lab.n)
        for r in range(lab.n):  # refusal only: the rows' codes, once
            codes.append(bitcast[DType.int32](words[r]))
        return codes^


# ---- the scores


def fn_unit_range(route: MetricRoute, scores: Int, n: Int) raises -> Bool:
    """Whether the `n` >= 1 float32 scores of the hand-off word `scores` are finite and within [0, 1] (module note): the
    probabilities' own check (metrics/metrics_exp_rank_run.mojo `proba_stages`, one column)."""
    var kept = MetricKeptInputs()
    kept.add(scores, fold_x_slot(scores), List[Int32]())
    var plan = MetricProgramPlan()
    var column = plan.input(n)
    var flags = proba_stages(plan, column, ProbaShape(n, 2, True))[1]
    var addresses: List[Int] = [scores]
    var sizes: List[Int] = [n]
    var arena = metric_inputs_run(route.with_kept(kept), plan, addresses, sizes)
    _ = len(kept.slots)  # the run reads it through the route above
    return arena.i32(flags) == 0 and arena.i32(flags + 1) == 0
