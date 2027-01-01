# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL FUNCTIONS' TYPED ENTRY (lane P3-F6a FN-CONFCAUSAL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4
"a RUN the door sequences"): the work the causal doors do between their UNPACK and the causal request, moved into
core, Python-free, for the nine functions of `mojolearn.causal`. The generic C function call (core/function_call.mojo)
reaches it through the route row of core/function_rows_f6a.mojo; the Python doors keep their own sequence until the
Python pass, which switches them to this entry (one body: the requests, scans and refusal words are the doors'; the
scans are causal/common.mojo's, the fit is causal/propensity.mojo `propensity_fit` over the linear family's member,
called, never copied).

  op  function                 door
  0   compute_propensity_score bindings/causal_ipw_door.mojo causal_propensity_fit :154-243 (its 7-argument form)
  1   trim_propensity          causal_trim :307-353
  2   overlap_diagnostics      causal_overlap :356-435
  3   uplift_curve             bindings/causal_uplift_door.mojo causal_uplift_curve :288-361 (CURVE_UPLIFT)
  4   qini_curve               (CURVE_QINI)
  5   perfect_uplift_curve     (CURVE_PERFECT_UPLIFT)
  6   perfect_qini_curve       (CURVE_PERFECT_QINI)
  7   uplift_auc_score         causal_uplift_score :364-412 (SCORE_UPLIFT)
  8   qini_auc_score           (SCORE_QINI)

WHAT THE GENERIC CALL ALREADY DID (core/schema/functions/causal.json): the arrays' ranks, their casts (X float32 as the
door's `admit_family`, the vectors float64 as `admit_family_f64`) and the finiteness of the required ones, in the doors'
words; the option values (the reader); `device`. What is left is here, in the doors' order: the class of `p_model`
(a LogisticRegressionPropensityModel state of this library: the CAUSAL member family, lane causal E3a),
the empty and length checks, the binary treatment with both arms, the open-unit scores, clip_bounds, the
trimming rule; then the work: compute_propensity_score fits the MODEL'S LogisticRegression member (its admitted
settings, ensemble/meta_admit_causal.mojo: `logit_spec` + `logit_member` of the model, the door's) on this library's
column, the given model's or, for p_model None, the door's default LogisticRegressionPropensityModel(clip_bounds=
clip_bounds) made here as a C state the caller owns (the door makes it too and returns it), keeps the fit in that
state (Python's in-place attributes) and answers its handle as the result word; then the scores; every other op is ONE request
on the column's run entry (the route row's companion at address 17: causal/host_entry.mojo on the CPU column,
causal/native_entry.mojo on a GPU column; the request words are the doors' `Words`, so the same bits on the same
column).

THE REQUEST (all words borrowed until return; the generic call keeps the buffers):
  addresses (CAUSAL_FN_ADDRESSES):
    0 X (float32 rows x cols; 0: none), 1 treatment (float64), 2 X_pred (float32) or the propensity (float64),
    3 y_true (float64), 4 uplift (float64), 5 treatment_pred (float64; read with calibrate_p),
    6 a lent float64 list (clip_bounds; trim_propensity's bounds pair), 7 a lent text (trim_propensity's bounds
    'crump'), 8 .. 16 outputs 0 .. 8 (per op, below), 17 the column's causal run entry (`NativeDescriptorCall`)
  ints (CAUSAL_FN_INTS):
    0 1 X rows / cols, 2 3 treatment, 4 5 X_pred or propensity, 6 7 y_true, 8 9 uplift, 10 11 treatment_pred,
    12 the lent list's count, 13 the lent text's length, 14 method (trim: 0 'crump', 1 'bounds'), 15 calibrate_p,
    16 negative_effect, 17 .. 25 the capacities of outputs 0 .. 8, 26 the constant 2 (an output's shape symbol),
    27 p_model's state handle (0: None; the reader packs a function's handle param into its int slot: audit-p3-f8's
    R1-F8a'; audit-p3-f6a-RESULT.md E3A CONTRACT, filled by lane causal),
    28 + k the dtype word of the array at address k (k 0 .. 4), core/device_write.mojo DEVICE_ARRAY_BIT set where it is
    lent on the device (float32; lane w923: X, X_pred and the vectors): `_lend` puts a hand-off word (core/lent_call.mojo) in the place of its address.
    The answers are a few numbers, or a curve whose length the run decides: the host's
  floats (CAUSAL_FN_FLOATS): 0 reserved
  outputs: compute_propensity_score p, coef_ (float32), intercept_, n_iter_, n_features_in_; trim_propensity keep
  (uint8), band (2); overlap_diagnostics propensity_min, propensity_max, propensity_mean, common_support (2 each),
  n_outside_support, effective_sample_size (2), smd_unweighted, smd_weighted (d each, 0 rows without X), their row
  count; the curves x, y (n + 3 words), their point count; the scores the score.
THE RESULT: 0, or for compute_propensity_score the fitted model's state handle (its "p_model" output: the given
handle, or the default model's new state, which the caller frees). A refusal is the native error sink's text, the
doors' words.

CARE: once per call: the doors' scans (each split across the host cores by its causal/common.mojo body), the
propensity model's state (one table read; for p_model None one construction by name, which admits its member: one
schema read, one route, one capability probe, as the door admits it once per call), the member's fit, one request.
Nothing per row here. State: none of this file's (the default model's state is the caller's, in the C state table).
"""
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef, entry_ref_call
from core.member_families import MEMBER_FAMILY_CAUSAL
from core.member_schema import schema_find
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT
from core.abi.abi_core import MemberCall, MemberMatrix, member_call, member_free, MEMBER_OP_FIT, MEMBER_OP_PREDICT
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.member_state_table import member_state_find
from core.member_state_drop import member_state_free_made, member_state_mint_or_free  # lane w904: the one hand-off
from core.member_host_params import member_host_named_state
from causal.common import (
    F64P, F32P, any_not_binary, count_treated, any_outside_open_unit, ptr32, tasks_for, to_f32,
)
from causal.causal_words import LogitSpec, TRIM_NONE, TRIM_BOUNDS, TRIM_CRUMP
from causal.propensity import PropensityFit, propensity_fit
from causal.causal_plans import CAUSAL_KIND_PROPENSITY
from causal.causal_member import causal_propensity_spec, causal_propensity_keep
from causal.request import Words, DOP_PREDICT, DOP_TRIM, DOP_OVERLAP, DOP_CURVE, DOP_SCORE
from core.lent_call import LentCall
from core.device_lent import (
    LENT_NOT_BINARY, LENT_ONE, LENT_OUTSIDE_UNIT, LENT_ZERO, LentAnswers, is_lent_word, lent_address, lent_home,
    lent_slot_marks,
)
from causal.nuisance import logit_fit_at
from x_prep.lent_labels import lent_label_codes
from core.device_write import on_device
from causal.host_entry import (
    CAUSAL_CURVE_UPLIFT, CAUSAL_CURVE_QINI, CAUSAL_CURVE_PERFECT_UPLIFT, CAUSAL_CURVE_PERFECT_QINI, CAUSAL_OV_MIN,
    CAUSAL_OV_MAX, CAUSAL_OV_MEAN, CAUSAL_OV_SUPPORT, CAUSAL_OV_ESS, CAUSAL_OV_OUTSIDE, CAUSAL_OV_SMD,
)

comptime CAUSAL_FN_ABI = "mojolearn.causal.functions.v1"
comptime CAUSAL_FN_PROPENSITY = 0
comptime CAUSAL_FN_TRIM = 1
comptime CAUSAL_FN_OVERLAP = 2
comptime CAUSAL_FN_UPLIFT_CURVE = 3
comptime CAUSAL_FN_QINI_CURVE = 4
comptime CAUSAL_FN_PERFECT_UPLIFT_CURVE = 5
comptime CAUSAL_FN_PERFECT_QINI_CURVE = 6
comptime CAUSAL_FN_UPLIFT_AUC = 7
comptime CAUSAL_FN_QINI_AUC = 8
comptime CAUSAL_FN_OPERATION_COUNT = 9
comptime CAUSAL_FN_ADDRESSES = 18
comptime CAUSAL_FN_INTS = 33
comptime CAUSAL_FN_FLOATS = 1

#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime CAUSAL_FN_OPERATIONS = "0 compute_propensity_score -;1 trim_propensity -;2 overlap_diagnostics -;3 uplift_curve -;4 qini_curve -;5 perfect_uplift_curve -;6 perfect_qini_curve -;7 uplift_auc_score -;8 qini_auc_score -"

comptime _A_X = 0
comptime _A_T = 1
comptime _A_P = 2
comptime _A_Y = 3
comptime _A_U = 4
comptime _A_TP = 5
comptime _I_TP = 10
comptime _A_LIST = 6
comptime _A_TEXT = 7
comptime _A_OUT = 8
comptime _A_RUN = 17
comptime _I_X = 0
comptime _I_T = 2
comptime _I_P = 4
comptime _I_Y = 6
comptime _I_U = 8
comptime _I_LIST = 12
comptime _I_TEXT = 13
comptime _I_METHOD = 14
comptime _I_CALIBRATE = 15
comptime _I_NEGATIVE = 16
comptime _I_CAP = 17
comptime _I_MODEL = 27
comptime _I_DTYPE = 28

comptime WP = MutPointer[Int, MutUntrackedOrigin]


def _lend(operation: Int, a: WP, q: WP, mut held: LentCall) raises:
    """Every array lent on the device named by its hand-off word (core/lent_call.mojo) from here on: a matrix its float32
    words, a vector its float64 ones, widened there. Five bit tests a call."""
    for k in range(5):  # small-loop(the arrays at addresses 0 .. 4)
        if not on_device(q[unsafe_offset=_I_DTYPE + k]):
            continue
        var rows = q[unsafe_offset=2 * k]
        if k == _A_X or (k == _A_P and operation == CAUSAL_FN_PROPENSITY):
            a[unsafe_offset=k] = held.word(a[unsafe_offset=k], rows * q[unsafe_offset=2 * k + 1])
        elif rows > 0:
            a[unsafe_offset=k] = held.lend_f64(a[unsafe_offset=k], rows * max(q[unsafe_offset=2 * k + 1], 1), q[unsafe_offset=_I_DTYPE + k])


# ---- the doors' admission helpers (bindings/causal_unpack.mojo), on the request's words


def _vec(q: WP, at: Int, who: String, name: String) raises -> Int:
    """`vec64`'s checks the generic call left: a (n, c) input must have c == 1, then at least one value (its
    finiteness: the generic call). The length."""
    if q[unsafe_offset=at + 1] != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    if q[unsafe_offset=at] < 1:
        raise Error("ValueError: " + who + ": " + name + " must hold at least one value")
    return q[unsafe_offset=at]


def _vec_n(q: WP, at: Int, n: Int, who: String, name: String) raises -> Int:
    """`vec64_n`."""
    var got = _vec(q, at, who, name)
    if got != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(got) + " values for " + String(n) + " rows")
    return got


def _treatment(a: WP, q: WP, n: Int, who: String, name: String) raises:
    """`treatment64`: n values (n < 0: any length), each 0 or 1, both arms present (causal/common.mojo scans)."""
    var got = _vec(q, _I_T, who, name)
    if n >= 0 and got != n:
        raise Error("ValueError: " + who + ": " + name + " has " + String(got) + " values for " + String(n) + " rows")
    var binary: Bool
    var both = True
    if is_lent_word(a[unsafe_offset=_A_T]):  # lent on the device: one launch answers the three questions
        var marks = lent_slot_marks[DType.uint64, True](a[unsafe_offset=_A_T], got)
        binary = (marks & LENT_NOT_BINARY) == 0
        both = (marks & LENT_ZERO) != 0 and (marks & LENT_ONE) != 0
    else:
        var t = F64P(unsafe_from_address=a[unsafe_offset=_A_T])
        binary = not any_not_binary(t, got)
        if binary:
            var treated = count_treated(t, got)
            both = treated != 0 and treated != got
    if not binary:
        raise Error("ValueError: " + who + ": " + name + " must be binary (0 for control, 1 for treated)")
    if not both:
        raise Error("ValueError: " + who + ": " + name + " must hold both treated (1) and control (0) rows")


def _mat(q: WP, at: Int, name: String) raises:
    """`mat32` -> `admit_family`'s empty refusal (its rank and finiteness: the generic call), in its words."""
    var rows = q[unsafe_offset=at]
    var cols = q[unsafe_offset=at + 1]
    if rows < 1 or cols < 1:
        var shape = "(" + String(rows) + ", " + String(cols) + ")"
        var what = String("feature(s)") if rows != 0 else String("sample(s)")
        raise Error("mojolearn: " + name + " is empty, shape " + shape + ": Found array with 0 " + what + " (shape="
                    + shape + ") while a minimum of 1 is required.")


def _open_unit(a: WP, at: Int, n: Int, who: String) raises:
    """`_open_unit` (causal/common.mojo `any_outside_open_unit`, across the cores)."""
    if ((lent_slot_marks[DType.uint64, True](a[unsafe_offset=at], n) & LENT_OUTSIDE_UNIT) != 0 if is_lent_word(a[unsafe_offset=at])
            else any_outside_open_unit(F64P(unsafe_from_address=a[unsafe_offset=at]), n)):
        raise Error("ValueError: " + who + ": propensity scores must lie strictly between 0 and 1")


def _binary_y(a: WP, n: Int, who: String) raises:
    if ((lent_slot_marks[DType.uint64, True](a[unsafe_offset=_A_Y], n) & LENT_NOT_BINARY) != 0 if is_lent_word(a[unsafe_offset=_A_Y])
            else any_not_binary(F64P(unsafe_from_address=a[unsafe_offset=_A_Y]), n)):
        raise Error("ValueError: " + who + ": y_true must be binary (0 or 1)")


def _capacity(q: WP, which: Int, need: Int) raises:
    if q[unsafe_offset=_I_CAP + which] < need:
        raise Error("RuntimeError: causal function entry: output " + String(which) + " holds "
                    + String(q[unsafe_offset=_I_CAP + which]) + " words, " + String(need) + " are needed")


def _out(a: WP, k: Int) -> Int:
    return a[unsafe_offset=_A_OUT + k]


def _run(a: WP, w: Words) raises:
    """THE RUN: the request on the column's run entry (address 17, the route row's companion), as the doors' host
    bodies / `causal_run`. Every buffer the request names is the caller's or this frame's, alive through the call."""
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_RUN])[unsafe_offset=0]
    var aa: List[Int] = [w.address()]
    var pp: List[Int] = [w.count()]
    _ = entry_ref_call(EntryRef(call, 0), 0, aa, pp, List[Float64]())
    _ = w.count()  # the words were read in place by the entry above


# ---- compute_propensity_score


def _default_model(a: WP, q: WP) raises -> Int:
    """The door's `_default_propensity_model`: LogisticRegressionPropensityModel(clip_bounds=clip_bounds) (the call's
    pair, as the reader admitted it; device None: this library's column), made by name as a C state the caller owns
    (core/member_host_params.mojo `member_host_named_state`: the class's admission, which admits its LogisticRegression
    member; then the state table), as model_selection/msel_fn_entry.mojo
    `msel_fn_mint_named` makes one. Once per call with p_model
    None."""
    var name = String("LogisticRegressionPropensityModel")
    var index = schema_find(name)
    if index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named '" + name + "' in this library's schema")
    var pair = List[Float64]()
    var clip = F64P(unsafe_from_address=a[unsafe_offset=_A_LIST])
    for k in range(q[unsafe_offset=_I_LIST]):  # small-loop(the clip_bounds pair)
        pair.append(clip[unsafe_offset=k])
    var keys: List[String] = ["clip_bounds"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(pair^))
    var made = member_host_named_state(index, keys, values)
    var record = MemberSchemaRecord()
    swap(record, made.record)
    return member_state_mint_or_free(made.plan, made.state, record^)


#: the double-precision epsilon of causalml's calibration bounds
comptime _EPS = 2.220446049250313e-16


def _calibrated(scores: F64P, labels: F64P, m: Int) raises:
    """calibrate_p=True (causalml's `calibrate`): the isotonic regression of the treatment on the m scores, its values
    held to [2 eps, 1 - 2 eps] and an end below or above eps moved to eps * 1.001 inside, written over the scores. The
    fit and its values are the library's one IsotonicRegression member (x_linear/xlinear_member.mojo, on this library's
    column), which reads float32 scores and labels. One construction by name, one fit, one predict a call."""
    var name = String("IsotonicRegression")
    var index = schema_find(name)
    if index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named '" + name + "' in this library's schema")
    var keys: List[String] = ["y_min", "y_max", "out_of_bounds"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 2.0 * _EPS, String("")))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0 - 2.0 * _EPS, String("")))
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("clip")))
    var made = member_host_named_state(index, keys, values)
    var call = MemberCall(made.plan.route, made.state)
    var words = List[Float32](length=3 * m, fill=0.0)  # the scores, the labels, the calibrated scores
    to_f32(scores, m, ptr32(words))
    to_f32(labels, m, ptr32(words).unsafe_offset(m))
    var at = Int(words.unsafe_ptr())
    try:
        call.x = MemberMatrix(at, m, 1)
        call.y = MemberMatrix(at + 4 * m, m, 1)
        _ = member_call(made.plan.member, MEMBER_OP_FIT, call)
        call.y = MemberMatrix()
        call.dst = MemberMatrix(at + 8 * m, m, 1)
        _ = member_call(made.plan.member, MEMBER_OP_PREDICT, call)
    finally:
        member_free(made.plan, call)
    var fitted = ptr32(words).unsafe_offset(2 * m)
    var units = tasks_for(m, m)
    var chunk = host_predict_chunk(m, units)

    def bound(unit: Int) {imm chunk, imm m, imm fitted, imm scores}:
        for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's scores
            var p = Float64(fitted[unsafe_offset=i])
            if p < _EPS:
                p = _EPS * 1.001
            elif p > 1.0 - _EPS:
                p = 1.0 - _EPS * 1.001
            scores[unsafe_offset=i] = p

    host_parallelize(bound, units)
    _ = len(words)


def _propensity(a: WP, q: WP, treatment: Int, mut held: LentCall) raises -> Int:
    """compute_propensity_score (the door's 7-argument `causal_propensity_fit`): the door's `who` is the model's
    class name for every refusal after the class check. Returns the fitted model's state handle (the given one, or
    the default model's new state). `treatment`: its address as the call gave it, before `_lend` named its wide words."""
    var who = String("LogisticRegressionPropensityModel")
    var handle = q[unsafe_offset=_I_MODEL]
    # the given model's member state, read at its class check and used below (care-trees-stats: the state table was
    # searched a second time for the same handle after the checks)
    var state = 0
    if handle != 0:
        # the class check (causal_ipw_door.mojo:166-168): a LogisticRegressionPropensityModel state of this library
        var entry = member_state_find(handle)
        if entry[].family != MEMBER_FAMILY_CAUSAL or entry[].record.kind != CAUSAL_KIND_PROPENSITY:
            raise Error("TypeError: compute_propensity_score: p_model must be None or a mojolearn "
                        + "LogisticRegressionPropensityModel (got " + entry[].record.name + ")")
        state = entry[].state
    _mat(q, _I_X, "X")
    var n = q[unsafe_offset=_I_X]
    var d = q[unsafe_offset=_I_X + 1]
    _treatment(a, q, n, who, "y")
    var made = handle == 0
    if made:
        handle = _default_model(a, q)
    try:
        # the model's `logit_spec`, `logit_member` and `clip_pair`, in the door's order and words (the admission read
        # them when the model was made: causal/causal_member.mojo `causal_propensity_spec`)
        if made:
            state = member_state_find(handle)[].state
        var settings = causal_propensity_spec(state)
        ref spec = settings[0]
        var lo = settings[1]
        var hi = settings[2]
        var xq = a[unsafe_offset=_A_X]
        var m = n
        if a[unsafe_offset=_A_P] != 0:
            _mat(q, _I_P, "X_pred")
            if q[unsafe_offset=_I_P + 1] != d:
                raise Error("ValueError: " + who + ": X_pred has " + String(q[unsafe_offset=_I_P + 1]) + " features, X has "
                            + String(d))
            xq = a[unsafe_offset=_A_P]
            m = q[unsafe_offset=_I_P]
        _capacity(q, 0, m)
        _capacity(q, 1, d)
        var calibrate = q[unsafe_offset=_I_CALIBRATE] != 0
        var labels = a[unsafe_offset=_A_T]  # the treatment of the scored units: treatment_pred, else the fit's
        if calibrate:
            if a[unsafe_offset=_A_TP] != 0:
                labels = a[unsafe_offset=_A_TP]
                _ = _vec_n(q, _I_TP, m, "compute_propensity_score", "treatment_pred")
            elif m != n:
                raise Error("ValueError: compute_propensity_score: calibrate_p=True with X_pred needs treatment_pred, "
                            + "the treatment of its " + String(m) + " rows")
        # RUN: the member's fit on this library's column (the device-work lock is the generic call's, held around this
        # entry: core/function_call.mojo), then the scores on the same column
        var fit: PropensityFit
        if is_lent_word(a[unsafe_offset=_A_T]):  # lent on the device: its 0 and 1 as int32 classes made there, which the fit reads
            var coef = List[Float32](length=d + 1, fill=0.0)
            var rooms = LentAnswers(True)
            var at = 0
            _ = lent_label_codes(rooms, treatment, q[unsafe_offset=_I_DTYPE + _A_T], n, who, at)
            var iterations = logit_fit_at(MemberMatrix(a[unsafe_offset=_A_X], n, d), MemberMatrix(held.word(at, n), n, 1), spec,
                                          F32P(unsafe_from_address=Int(coef.unsafe_ptr())), MemberMatrix(0, 0, 1))
            _ = rooms^  # read by the fit above
            fit = PropensityFit(coef^, iterations)
        else:
            fit = propensity_fit(F32P(unsafe_from_address=a[unsafe_offset=_A_X]), F64P(unsafe_from_address=a[unsafe_offset=_A_T]), n, d, spec)
        var w = Words(DOP_PREDICT)
        w.put(xq)
        w.put(Int(fit.coef.unsafe_ptr()))
        w.put(m)
        w.put(d)
        w.put(1 if spec.intercept else 0)
        w.put_word(lo)
        w.put_word(hi)
        w.put(_out(a, 0))
        _run(a, w)
        if calibrate:
            var labels_home = List[Float32]()
            if is_lent_word(labels):  # (the calibration is a host pass over the scores: the treatment comes home beside them)
                labels_home = lent_home(lent_address(labels, 2 * m), 2 * m)  # (m float64 as their 4-byte words; counted)
                labels = Int(labels_home.unsafe_ptr())
            _calibrated(F64P(unsafe_from_address=_out(a, 0)), F64P(unsafe_from_address=labels), m)
            _ = len(labels_home)  # read through its address above
        # PACK: coef_ (d float32), intercept_ (the word after them, widened), n_iter_, n_features_in_; the fit kept in
        # the model's state (Python's in-place attributes, causal_ipw_door.mojo:235-238)
        unsafe_memcpy(dest=F32P(unsafe_from_address=_out(a, 1)),
                      src=F32P(unsafe_from_address=Int(fit.coef.unsafe_ptr())), count=d)
        MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=_out(a, 2))[] = Float64(fit.coef[d])
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=_out(a, 3))[] = Int64(fit.iterations)
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=_out(a, 4))[] = Int64(d)
        causal_propensity_keep(state, fit.coef, fit.iterations, d)
        _ = len(fit.coef)  # read through its address above
    except error:
        if made:
            member_state_free_made(handle)  # the default model is the caller's only once it has the handle
        raise error^
    return handle


# ---- trim_propensity, overlap_diagnostics


def _trim(a: WP, q: WP) raises:
    var who = String("trim_propensity")
    var n = _vec(q, _I_P, who, "propensity")
    var kind = TRIM_CRUMP
    var lower = 0.0
    var upper = 1.0
    if q[unsafe_offset=_I_METHOD] == 1:
        # method='bounds': the door's `trim_rule(bounds)`: None (no trimming), 'crump' (the reader admitted no
        # other text; it is lent here) or a (lower, upper) pair with 0 <= lower <= upper <= 1
        if q[unsafe_offset=_I_TEXT] > 0:
            kind = TRIM_CRUMP
        elif a[unsafe_offset=_A_LIST] == 0:
            kind = TRIM_NONE
        else:
            if q[unsafe_offset=_I_LIST] != 2:
                raise Error("ValueError: " + who + ": trim must be a pair of numbers")
            var b = F64P(unsafe_from_address=a[unsafe_offset=_A_LIST])
            lower = b[unsafe_offset=0]
            upper = b[unsafe_offset=1]
            if not (lower >= 0.0 and lower <= upper and upper <= 1.0):
                raise Error("ValueError: " + who + ": trim bounds must satisfy 0 <= lower <= upper <= 1")
            kind = TRIM_BOUNDS
    else:
        _open_unit(a, _A_P, n, who)
    _capacity(q, 0, n)
    _capacity(q, 1, 2)
    var sc = List[Int64](length=3, fill=Int64(0))  # kept, lower word, upper word
    var w = Words(DOP_TRIM)
    w.put(a[unsafe_offset=_A_P])
    w.put(n)
    w.put(kind)
    w.put_word(lower)
    w.put_word(upper)
    w.put(_out(a, 0))
    w.put(Int(sc.unsafe_ptr()))
    _run(a, w)
    var band = F64P(unsafe_from_address=_out(a, 1))
    band[unsafe_offset=0] = bitcast[DType.float64](sc[1])
    band[unsafe_offset=1] = bitcast[DType.float64](sc[2])
    _ = len(sc)


def _overlap(a: WP, q: WP) raises:
    var who = String("overlap_diagnostics")
    var n = _vec(q, _I_P, who, "propensity")
    _treatment(a, q, n, who, "treatment")
    _open_unit(a, _A_P, n, who)
    var has_x = a[unsafe_offset=_A_X] != 0
    var d = 0
    if has_x:
        _mat(q, _I_X, "X")
        if q[unsafe_offset=_I_X] != n:
            raise Error("ValueError: " + who + ": X has " + String(q[unsafe_offset=_I_X]) + " rows for " + String(n)
                        + " propensity scores")
        d = q[unsafe_offset=_I_X + 1]
    for k in range(4):  # small-loop(the four arm pairs' buffers)
        _capacity(q, k, 2)
    _capacity(q, 5, 2)
    _capacity(q, 6, d)
    _capacity(q, 7, d)
    var res = List[Float64](length=CAUSAL_OV_SMD + 2 * d, fill=0.0)  # causal/device.mojo OV_* layout
    var w = Words(DOP_OVERLAP)
    w.put(a[unsafe_offset=_A_X] if has_x else 0)
    w.put(d)
    w.put(a[unsafe_offset=_A_T])
    w.put(a[unsafe_offset=_A_P])
    w.put(n)
    w.put(Int(res.unsafe_ptr()))
    _run(a, w)
    # PACK (the door's copies of the finished words): the arm pairs, the count, the smd vectors and their length
    var outs: List[Int] = [CAUSAL_OV_MIN, CAUSAL_OV_MAX, CAUSAL_OV_MEAN, CAUSAL_OV_SUPPORT]
    for k in range(4):  # small-loop(the four arm pairs)
        var dst = F64P(unsafe_from_address=_out(a, k))
        dst[unsafe_offset=0] = res[outs[k]]
        dst[unsafe_offset=1] = res[outs[k] + 1]
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=_out(a, 4))[] = bitcast[DType.int64](res[CAUSAL_OV_OUTSIDE])
    var ess = F64P(unsafe_from_address=_out(a, 5))
    ess[unsafe_offset=0] = res[CAUSAL_OV_ESS]
    ess[unsafe_offset=1] = res[CAUSAL_OV_ESS + 1]
    if d > 0:
        unsafe_memcpy(dest=F64P(unsafe_from_address=_out(a, 6)), src=F64P(unsafe_from_address=Int(res.unsafe_ptr())
                      + 8 * CAUSAL_OV_SMD), count=d)
        unsafe_memcpy(dest=F64P(unsafe_from_address=_out(a, 7)), src=F64P(unsafe_from_address=Int(res.unsafe_ptr())
                      + 8 * (CAUSAL_OV_SMD + d)), count=d)
    # the smd vectors' rows: d with X, 0 without (Python's None: an empty field)
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=_out(a, 8))[] = Int64(d)
    _ = len(res)


# ---- the uplift curves and scores


def _curve(a: WP, q: WP, kind: Int) raises:
    var who = String("uplift_curve")
    if kind == CAUSAL_CURVE_QINI:
        who = "qini_curve"
    elif kind == CAUSAL_CURVE_PERFECT_UPLIFT:
        who = "perfect_uplift_curve"
    elif kind == CAUSAL_CURVE_PERFECT_QINI:
        who = "perfect_qini_curve"
    var n = _vec(q, _I_Y, who, "y_true")
    _treatment(a, q, n, who, "treatment")
    var with_u = kind == CAUSAL_CURVE_UPLIFT or kind == CAUSAL_CURVE_QINI
    if with_u:
        _ = _vec_n(q, _I_U, n, who, "uplift")
    else:
        _binary_y(a, n, who)
    _capacity(q, 0, n + 3)
    _capacity(q, 1, n + 3)
    var w = Words(DOP_CURVE)
    w.put(kind)
    w.put(a[unsafe_offset=_A_Y])
    w.put(a[unsafe_offset=_A_U] if with_u else 0)
    w.put(a[unsafe_offset=_A_T])
    w.put(n)
    w.put(1 if q[unsafe_offset=_I_NEGATIVE] != 0 else 0)
    w.put(_out(a, 0))
    w.put(_out(a, 1))
    w.put(_out(a, 2))
    _run(a, w)


def _score(a: WP, q: WP, qini: Bool) raises:
    var who = String("qini_auc_score") if qini else String("uplift_auc_score")
    var n = _vec(q, _I_Y, who, "y_true")
    _binary_y(a, n, who)
    _ = _vec_n(q, _I_U, n, who, "uplift")
    _treatment(a, q, n, who, "treatment")
    var w = Words(DOP_SCORE)
    w.put(1 if qini else 0)
    w.put(a[unsafe_offset=_A_Y])
    w.put(a[unsafe_offset=_A_U])
    w.put(a[unsafe_offset=_A_T])
    w.put(n)
    w.put(1 if q[unsafe_offset=_I_NEGATIVE] != 0 else 0)
    w.put(_out(a, 0))
    _run(a, w)


def causal_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                       ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != CAUSAL_FN_ADDRESSES or np != CAUSAL_FN_INTS or nf != CAUSAL_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: causal function entry: the request layout differs")
        if operation < 0 or operation >= CAUSAL_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown causal function " + String(operation))
        var a = WP(unsafe_from_address=aa)
        var q = WP(unsafe_from_address=pp)
        if not a[unsafe_offset=_A_RUN] or not a[unsafe_offset=_A_OUT]:
            raise Error("RuntimeError: causal function entry: the request layout differs")
        var word = 0
        var held = LentCall()
        var treatment = a[unsafe_offset=_A_T]
        _lend(operation, a, q, held)
        if operation == CAUSAL_FN_PROPENSITY:
            word = _propensity(a, q, treatment, held)  # the fitted model's state handle: the "p_model" output (the result word)
        elif operation == CAUSAL_FN_TRIM:
            _trim(a, q)
        elif operation == CAUSAL_FN_OVERLAP:
            _overlap(a, q)
        elif operation == CAUSAL_FN_UPLIFT_CURVE:
            _curve(a, q, CAUSAL_CURVE_UPLIFT)
        elif operation == CAUSAL_FN_QINI_CURVE:
            _curve(a, q, CAUSAL_CURVE_QINI)
        elif operation == CAUSAL_FN_PERFECT_UPLIFT_CURVE:
            _curve(a, q, CAUSAL_CURVE_PERFECT_UPLIFT)
        elif operation == CAUSAL_FN_PERFECT_QINI_CURVE:
            _curve(a, q, CAUSAL_CURVE_PERFECT_QINI)
        elif operation == CAUSAL_FN_UPLIFT_AUC:
            _score(a, q, False)
        else:
            _score(a, q, True)
        held.keep()  # its device words were read by the runs above, which have waited
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
