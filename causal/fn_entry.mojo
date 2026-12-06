# SPDX-License-Identifier: Apache-2.0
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
(the schema refuses every handle today: see the row), calibrate_p, the empty and length checks, the binary treatment
with both arms, the open-unit scores, clip_bounds, the trimming rule; then the work: compute_propensity_score fits
LogisticRegression(C=1.0, penalty='l2', tol=1e-4, max_iter=1000, fit_intercept=True, class_weight=None) as the linear
family's MEMBER on this library's column (the door's `logit_spec(None)` + `logit_member`: here the member's schema
words, core/member_route_resolve.mojo's route, the same member entry), then the scores; every other op is ONE request
on the column's run entry (the route row's companion at address 17: causal/host_entry.mojo on the CPU column,
causal/native_entry.mojo on a GPU column; the request words are the doors' `Words`, so the same bits on the same
column).

THE REQUEST (all words borrowed until return; the generic call keeps the buffers):
  addresses (CAUSAL_FN_ADDRESSES):
    0 X (float32 rows x cols; 0: none), 1 treatment (float64), 2 X_pred (float32) or the propensity (float64),
    3 y_true (float64), 4 uplift (float64), 5 treatment_pred (never read: the calibration it serves is refused),
    6 a lent float64 list (clip_bounds; trim_propensity's bounds pair), 7 a lent text (trim_propensity's bounds
    'crump'), 8 .. 16 outputs 0 .. 8 (per op, below), 17 the column's causal run entry (`NativeDescriptorCall`)
  ints (CAUSAL_FN_INTS):
    0 1 X rows / cols, 2 3 treatment, 4 5 X_pred or propensity, 6 7 y_true, 8 9 uplift, 10 11 treatment_pred,
    12 the lent list's count, 13 the lent text's length, 14 method (trim: 0 'crump', 1 'bounds'), 15 calibrate_p,
    16 negative_effect, 17 .. 25 the capacities of outputs 0 .. 8, 26 the constant 2 (an output's shape symbol),
    27 p_model's state handle (0: None; the reader packs a function's handle param into its int slot: audit-p3-f8's
    R1-F8a'; every handle is refused by the schema's roles until lane E3a's LogisticRegressionPropensityModel exists,
    audit-p3-f6a-RESULT.md E3A CONTRACT)
  floats (CAUSAL_FN_FLOATS): 0 reserved
  outputs: compute_propensity_score p, coef_ (float32), intercept_, n_iter_, n_features_in_; trim_propensity keep
  (uint8), band (2); overlap_diagnostics propensity_min, propensity_max, propensity_mean, common_support (2 each),
  n_outside_support, effective_sample_size (2), smd_unweighted, smd_weighted (d each, 0 rows without X), their row
  count; the curves x, y (n + 3 words), their point count; the scores the score.
THE RESULT: 0. A refusal is the native error sink's text, the doors' words.

CARE: once per call: the doors' scans (each split across the host cores by its causal/common.mojo body), the member
plan of the propensity model (one schema read, one route, one capability probe: once per call, as the door admits it
once per call), the member's fit, one request. Nothing per row here. State: none (the member state is minted and
freed inside `propensity_fit`; two libraries in one process share nothing of this file).
"""
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef, entry_ref_call
from core.member_abi import (
    MemberCall, member_call, member_kind_capabilities, MEMBER_OP_CAPABILITIES, MEMBER_CAN_FIT,
    MEMBER_CAN_EXPORT, MEMBER_GIL_FREE, MEMBER_GIL_DOOR,
)
from core.device_route import DEVICE_CPU
from core.member_schema import schema_words_staged_on
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_table import SCHEMA_INDEX_LOGISTICREGRESSION
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
)
from core.member_route_resolve import member_route, member_route_words
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT
from causal.common import F64P, F32P, any_not_binary, count_treated, any_outside_open_unit
from causal.nuisance import LogitSpec
from causal.propensity import propensity_fit, TRIM_NONE, TRIM_BOUNDS, TRIM_CRUMP
from causal.request import Words, DOP_PREDICT, DOP_TRIM, DOP_OVERLAP, DOP_CURVE, DOP_SCORE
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
comptime CAUSAL_FN_INTS = 28
comptime CAUSAL_FN_FLOATS = 1

#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime CAUSAL_FN_OPERATIONS = "0 compute_propensity_score -;1 trim_propensity -;2 overlap_diagnostics -;3 uplift_curve -;4 qini_curve -;5 perfect_uplift_curve -;6 perfect_qini_curve -;7 uplift_auc_score -;8 qini_auc_score -"

comptime _A_X = 0
comptime _A_T = 1
comptime _A_P = 2
comptime _A_Y = 3
comptime _A_U = 4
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

comptime WP = MutPointer[Int, MutUntrackedOrigin]


# ---- the doors' admission helpers (bindings/causal_unpack.mojo), on the request's words


def _vec(q: WP, at: Int, who: String, name: String) raises -> Int:
    """`vec64`'s checks the generic call left: a (n, c) input must have c == 1, then at least one value (its
    finiteness: the generic call). The length."""
    if q[at + 1] != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    if q[at] < 1:
        raise Error("ValueError: " + who + ": " + name + " must hold at least one value")
    return q[at]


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
    var t = F64P(unsafe_from_address=a[_A_T])
    if any_not_binary(t, got):
        raise Error("ValueError: " + who + ": " + name + " must be binary (0 for control, 1 for treated)")
    var treated = count_treated(t, got)
    if treated == 0 or treated == got:
        raise Error("ValueError: " + who + ": " + name + " must hold both treated (1) and control (0) rows")


def _mat(q: WP, at: Int, name: String) raises:
    """`mat32` -> `admit_family`'s empty refusal (its rank and finiteness: the generic call), in its words."""
    var rows = q[at]
    var cols = q[at + 1]
    if rows < 1 or cols < 1:
        var shape = "(" + String(rows) + ", " + String(cols) + ")"
        var what = String("feature(s)") if rows != 0 else String("sample(s)")
        raise Error("mojolearn: " + name + " is empty, shape " + shape + ": Found array with 0 " + what + " (shape="
                    + shape + ") while a minimum of 1 is required.")


def _open_unit(a: WP, at: Int, n: Int, who: String) raises:
    """`_open_unit` (causal/common.mojo `any_outside_open_unit`, across the cores)."""
    if any_outside_open_unit(F64P(unsafe_from_address=a[at]), n):
        raise Error("ValueError: " + who + ": propensity scores must lie strictly between 0 and 1")


def _binary_y(a: WP, n: Int, who: String) raises:
    if any_not_binary(F64P(unsafe_from_address=a[_A_Y]), n):
        raise Error("ValueError: " + who + ": y_true must be binary (0 or 1)")


def _capacity(q: WP, which: Int, need: Int) raises:
    if q[_I_CAP + which] < need:
        raise Error("RuntimeError: causal function entry: output " + String(which) + " holds "
                    + String(q[_I_CAP + which]) + " words, " + String(need) + " are needed")


def _out(a: WP, k: Int) -> Int:
    return a[_A_OUT + k]


def _run(a: WP, w: Words) raises:
    """THE RUN: the request on the column's run entry (address 17, the route row's companion), as the doors' host
    bodies / `causal_run`. Every buffer the request names is the caller's or this frame's, alive through the call."""
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[_A_RUN])[0]
    var aa: List[Int] = [w.address()]
    var pp: List[Int] = [w.count()]
    _ = entry_ref_call(EntryRef(call, 0), 0, aa, pp, List[Float64]())
    _ = w.count()  # the words were read in place by the entry above


# ---- compute_propensity_score


def _logit_default() raises -> LogitSpec:
    """`logit_spec(None)` and `logit_member` of the door: LogisticRegression() with C 1.0, penalty 'l2', tol 1e-4,
    max_iter 1000, fit_intercept True, class_weight None (the door's overrides; every other parameter its default)
    as the linear family's member, on THIS library's column (device None: the library's; core/member_route_resolve.mojo
    `member_route`), its NEW words the schema's (core/member_schema.mojo `schema_words_staged_on`) after the route
    words: what `mojolearn_estimator_new_named("LogisticRegression", ...)` makes. The door's ImportError when the
    member cannot fit and export. Once per call."""
    var spec = LogitSpec(1.0, 1.0e-4, 1000, True)
    ref e = schema_estimator_ref(SCHEMA_INDEX_LOGISTICREGRESSION)[]
    var keys: List[String] = ["C", "penalty", "tol", "max_iter", "fit_intercept", "class_weight"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0, String("1.0")))
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("l2")))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, 1.0e-4, String("0.0001")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, 1000.0, Int64(1000), String("1000")))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, Int64(1), String("True")))
    values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("None")))
    var packed = schema_words_staged_on(e, keys, values)
    var plan = member_route(e.family, e.kind, packed.device, MEMBER_ROUTE_MODE_DEFAULT, -1)
    member_route_words(e.family, e.kind, plan, packed.words)
    plan.params = packed.words.copy()
    plan.classes = 2
    # the family's capability union (as core/member_abi.mojo `member_resolve` asks it for the door's plans)
    var probe = MemberCall(plan.route)
    plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)
    var mask = member_kind_capabilities(plan)
    if (mask & (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT)) != (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT):
        raise Error("ImportError: LogisticRegressionPropensityModel: the LogisticRegression member cannot fit and "
                    + "export its coefficients")
    # bindings/causal_members_unpack.mojo `_on_workers` and its release rule (read once per member)
    spec.parallel = (mask & MEMBER_GIL_FREE) != 0 and plan.route.device == DEVICE_CPU
    spec.release = (mask & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) != 0
    spec.plan = plan^
    return spec^


def _propensity(a: WP, q: WP) raises:
    """compute_propensity_score (the door's 7-argument `causal_propensity_fit`): the door's `who` is the model's
    class name for every refusal after the class check."""
    var who = String("LogisticRegressionPropensityModel")
    # p_model: the schema refuses every handle today (no LogisticRegressionPropensityModel state exists before the
    # CAUSAL member family, lane E3a), so p_model is None here: the default model, clip_bounds and device the call's.
    # The handle's branch is E3a's to fill (audit-p3-f6a-RESULT.md E3A CONTRACT: the model's words and clip_bounds
    # from its state, the fit kept in that state, the state answered as the result word); until then a handle that
    # reaches here is refused in words, never fitted as the default model.
    if q[_I_MODEL] != 0:
        raise Error("NotImplementedError: mojolearn core: compute_propensity_score(p_model=<a state>) is served with "
                    + "the CAUSAL member family's LogisticRegressionPropensityModel (lane E3a); pass p_model=None")
    if q[_I_CALIBRATE] != 0:
        raise Error("NotImplementedError: compute_propensity_score: calibrate_p=True (an isotonic calibration of the "
                    + "scores) is not available; pass calibrate_p=False")
    _mat(q, _I_X, "X")
    var n = q[_I_X]
    var d = q[_I_X + 1]
    _treatment(a, q, n, who, "y")
    var spec = _logit_default()
    # clip_bounds (`clip_pair`): a pair, 0 < lower <= upper < 1
    if q[_I_LIST] != 2:
        raise Error("ValueError: " + who + ": clip_bounds must be a pair of numbers")
    var clip = F64P(unsafe_from_address=a[_A_LIST])
    var lo = clip[0]
    var hi = clip[1]
    if not (lo > 0.0 and lo <= hi and hi < 1.0):
        raise Error("ValueError: " + who + ": clip_bounds must satisfy 0 < lower <= upper < 1")
    var xq = a[_A_X]
    var m = n
    if a[_A_P] != 0:
        _mat(q, _I_P, "X_pred")
        if q[_I_P + 1] != d:
            raise Error("ValueError: " + who + ": X_pred has " + String(q[_I_P + 1]) + " features, X has " + String(d))
        xq = a[_A_P]
        m = q[_I_P]
    _capacity(q, 0, m)
    _capacity(q, 1, d)
    # RUN: the member's fit on this library's column (the device-work lock is the generic call's, held around this
    # entry: core/function_call.mojo), then the scores on the same column
    var fit = propensity_fit(F32P(unsafe_from_address=a[_A_X]), F64P(unsafe_from_address=a[_A_T]), n, d, spec)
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
    # PACK: coef_ (d float32), intercept_ (the word after them, widened), n_iter_, n_features_in_
    unsafe_memcpy(dest=F32P(unsafe_from_address=_out(a, 1)), src=F32P(unsafe_from_address=Int(fit.coef.unsafe_ptr())),
                  count=d)
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=_out(a, 2))[] = Float64(fit.coef[d])
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=_out(a, 3))[] = Int64(fit.iterations)
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=_out(a, 4))[] = Int64(d)
    _ = len(fit.coef)  # read through its address above


# ---- trim_propensity, overlap_diagnostics


def _trim(a: WP, q: WP) raises:
    var who = String("trim_propensity")
    var n = _vec(q, _I_P, who, "propensity")
    var p = F64P(unsafe_from_address=a[_A_P])
    var kind = TRIM_CRUMP
    var lower = 0.0
    var upper = 1.0
    if q[_I_METHOD] == 1:
        # method='bounds': the door's `trim_rule(bounds)`: None (no trimming), 'crump' (the reader admitted no
        # other text; it is lent here) or a (lower, upper) pair with 0 <= lower <= upper <= 1
        if q[_I_TEXT] > 0:
            kind = TRIM_CRUMP
        elif a[_A_LIST] == 0:
            kind = TRIM_NONE
        else:
            if q[_I_LIST] != 2:
                raise Error("ValueError: " + who + ": trim must be a pair of numbers")
            var b = F64P(unsafe_from_address=a[_A_LIST])
            lower = b[0]
            upper = b[1]
            if not (lower >= 0.0 and lower <= upper and upper <= 1.0):
                raise Error("ValueError: " + who + ": trim bounds must satisfy 0 <= lower <= upper <= 1")
            kind = TRIM_BOUNDS
    else:
        _open_unit(a, _A_P, n, who)
    _capacity(q, 0, n)
    _capacity(q, 1, 2)
    var sc = List[Int64](length=3, fill=Int64(0))  # kept, lower word, upper word
    var w = Words(DOP_TRIM)
    w.put(Int(p))
    w.put(n)
    w.put(kind)
    w.put_word(lower)
    w.put_word(upper)
    w.put(_out(a, 0))
    w.put(Int(sc.unsafe_ptr()))
    _run(a, w)
    var band = F64P(unsafe_from_address=_out(a, 1))
    band[0] = bitcast[DType.float64](sc[1])
    band[1] = bitcast[DType.float64](sc[2])
    _ = len(sc)


def _overlap(a: WP, q: WP) raises:
    var who = String("overlap_diagnostics")
    var n = _vec(q, _I_P, who, "propensity")
    _treatment(a, q, n, who, "treatment")
    _open_unit(a, _A_P, n, who)
    var has_x = a[_A_X] != 0
    var d = 0
    if has_x:
        _mat(q, _I_X, "X")
        if q[_I_X] != n:
            raise Error("ValueError: " + who + ": X has " + String(q[_I_X]) + " rows for " + String(n)
                        + " propensity scores")
        d = q[_I_X + 1]
    for k in range(4):  # small-loop(the four arm pairs' buffers)
        _capacity(q, k, 2)
    _capacity(q, 5, 2)
    _capacity(q, 6, d)
    _capacity(q, 7, d)
    var res = List[Float64](length=CAUSAL_OV_SMD + 2 * d, fill=0.0)  # causal/device.mojo OV_* layout
    var w = Words(DOP_OVERLAP)
    w.put(a[_A_X] if has_x else 0)
    w.put(d)
    w.put(a[_A_T])
    w.put(a[_A_P])
    w.put(n)
    w.put(Int(res.unsafe_ptr()))
    _run(a, w)
    # PACK (the door's copies of the finished words): the arm pairs, the count, the smd vectors and their length
    var outs: List[Int] = [CAUSAL_OV_MIN, CAUSAL_OV_MAX, CAUSAL_OV_MEAN, CAUSAL_OV_SUPPORT]
    for k in range(4):  # small-loop(the four arm pairs)
        var dst = F64P(unsafe_from_address=_out(a, k))
        dst[0] = res[outs[k]]
        dst[1] = res[outs[k] + 1]
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=_out(a, 4))[] = bitcast[DType.int64](res[CAUSAL_OV_OUTSIDE])
    var ess = F64P(unsafe_from_address=_out(a, 5))
    ess[0] = res[CAUSAL_OV_ESS]
    ess[1] = res[CAUSAL_OV_ESS + 1]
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
    w.put(a[_A_Y])
    w.put(a[_A_U] if with_u else 0)
    w.put(a[_A_T])
    w.put(n)
    w.put(1 if q[_I_NEGATIVE] != 0 else 0)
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
    w.put(a[_A_Y])
    w.put(a[_A_U])
    w.put(a[_A_T])
    w.put(n)
    w.put(1 if q[_I_NEGATIVE] != 0 else 0)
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
        if not a[_A_RUN] or not a[_A_OUT]:
            raise Error("RuntimeError: causal function entry: the request layout differs")
        if operation == CAUSAL_FN_PROPENSITY:
            _propensity(a, q)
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
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
