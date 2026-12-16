# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SURVIVAL FUNCTIONS' TYPED ENTRY (lane P3-F2b FN-SURVSC, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a
family descriptor entry over a WORDS request ... for the Ed families a host typed entry over the existing
`run_host(address, count)` is written first"). The eight public survival functions through the generic C function
call (core/function_call.mojo), reached through the route row of core/function_rows_f2b.mojo. Python-free; no state.

ONE BODY. Everything the Python doors do between their UNPACK and the survival RUN (bindings/survival_metrics_door.mojo
`survival_concordance`, `survival_concordance_ipcw`, `survival_dynamic_auc`, `_brier`; bindings/survival_native_door.mojo
`survival_logrank`, `survival_logrank_two`, `_logrank_run`, `_t0`, `_fh`; bindings/survival_unpack.mojo `_weights`)
is here, in their words and order: the event flags' 0 / 1 check, the survival pairs, the evaluation times inside the
test follow-up, the estimate's shape, the Brier past-training refusal, the weights' sign, t_0, the Fleming-Harrington
exponents, the joined two-group words and their codes (survival/door_run.mojo, the door's own bodies), the
comparable-pair refusal, the k-sized log-rank finish (survival/logrank.mojo `logrank_finish`). The RUN is the family's
own request (survival/run.mojo `MetricRequest` / `LogrankRequest`, its `write`), run by the column's RUN entry that
the route row names by address (slot SURV_FN_RUN_SLOT): `survival_run_host_v1` below on the CPU column (`run_host`,
the host cores), the GPU image's `survival_native_v1` (survival/native_entry.mojo, `run_device`) on a GPU column. The
same request words the Python door writes on the same column: the same bits. The Python pass switches the doors to
this entry and deletes their copies of these steps (bindings/survival_metrics_door.mojo, the log-rank half of
bindings/survival_native_door.mojo).

  SURV_FN_LOGRANK_TWO (0)          logrank_test
  SURV_FN_LOGRANK (1)              multivariate_logrank_test (the group labels encoded by THE core encoder,
                                   core/member_labels.mojo `member_labels_encode`: numeric labels)
  SURV_FN_CONCORDANCE (2)          concordance_index (lifelines: the score is a survival time, negated by the RUN)
  SURV_FN_CONCORDANCE_CENSORED (3) concordance_index_censored (scikit-survival)
  SURV_FN_CONCORDANCE_IPCW (4)     concordance_index_ipcw
  SURV_FN_DYNAMIC_AUC (5)          cumulative_dynamic_auc
  SURV_FN_BRIER (6)                brier_score
  SURV_FN_INTEGRATED_BRIER (7)     integrated_brier_score

A SURVIVAL PAIR (survival_train, survival_test) is a 2 x n float64 matrix through C: row 0 the event flags, row 1
the times (Python's tuple (event, time); a structured array's two fields are the same two rows). A C caller's matrix
with another row count is refused in the door's words.

THE REQUEST (all words borrowed until return; the generic call keeps the buffers):
  addresses (SURV_FN_ADDRESSES):
    0 .. 5   the inputs, float64 (the call casts once), in each function's order:
               logrank_test: durations_A, durations_B, event_observed_A, event_observed_B, weights_A, weights_B
               multivariate_logrank_test: event_durations, groups (labels of the dtype in ints 8), event_observed,
                 weights
               concordance_index: event_times, predicted_scores, event_observed
               concordance_index_censored: event_indicator, event_time, estimate
               the four IPCW metrics: survival_train (2 x m), survival_test (2 x n), estimate (s or s x c), times (t)
             an optional input not given is 0 (every subject observed / unit weights)
    6        the column's RUN entry: the address of a `NativeDescriptorCall` (the route row's companion)
    7 .. 13  the outputs (0: an output that does not exist in this call):
               concordance_index: the index; the two scikit-survival indices: cindex, concordant, discordant,
                 tied_risk, tied_time (Int64)
               cumulative_dynamic_auc: auc (t binary64), mean_auc; brier_score: times (t), brier_scores (t);
               integrated_brier_score: the score
               (the log-rank tests mint their RESULT: THE RESULT below)
  ints (SURV_FN_INTS): 0 .. 6 the shape symbols (each function's dims: logrank_test na nb; multivariate n g;
    concordance_index n s; censored n s e; the IPCW metrics m n ta tb s c t), 7 the weighting (LR_*), 8 the groups'
    MEMBER dtype code, 9 p's absent-value flag (log-rank) or tau's (concordance_index_ipcw), 10 q's (the schema's
    `none_flag_word`: nonzero when the value was given, 0 for None; never an in-band NaN: audit-p3-f3b SN5),
    11 .. 16 the column symbol of the array at address 0 .. 5 when it is one-dimensional in Python ("[n] or [n,c]":
    1 for a vector or an (n, 1) column, bindings/survival_unpack.mojo `_vec`; another count is refused in its words)
  floats (SURV_FN_FLOATS): 0 t_0 (log-rank) or tied_tol, 1 p (log-rank) or tau, 2 q
THE RESULT: 0, or for the two log-rank tests a RESULT handle this entry mints (core/entry_result_fields.mojo; the
call body answers it: audit-p3-f3b SN2) holding lifelines' StatisticalResult fields as `_publish_test` of
bindings/survival_native_door.mojo sets them: test_statistic, p_value, degrees_of_freedom, t_0, n_groups, the TEXT
fields test_name, null_distribution and weightings (no value for None), and p, q with the Fleming-Harrington
weighting only.

CARE: once per call: the door's checks (each one parallel scan or a model-sized loop the door ran), one request, one
RUN. The two-group joins and codes are the door's bodies. No serial row loop is added; nothing is copied that the
door did not copy. State: none (no slot, no global): a CPU and a GPU library may both compile this file.
"""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_words, native_descriptor_report
from core.host_finite_scan import host_all_finite_f64
from core.member_abi import MemberMatrix
from core.member_labels import MemberLabels, member_labels_encode
from survival.common import F64P, I32P, any_not_binary, any_not_positive, min_max, censored_at
from survival.run import Words, run_host, MetricRequest, LogrankRequest, RUN_PAIRS, RUN_AUC, RUN_BRIER
from survival.metrics import (
    PC_NUMERATOR, PC_DENOMINATOR, PC_CONCORDANT, PC_DISCORDANT, PC_TIED_RISK, PC_TIED_TIME, PC_WORDS,
)
from survival.logrank import (
    LogrankResult, logrank_finish, LR_LOGRANK, LR_WILCOXON, LR_TARONE_WARE, LR_PETO, LR_FLEMING_HARRINGTON,
)
from survival.door_run import (
    surv_check_groups, surv_join, surv_group_codes, surv_check_label_count, surv_check_group_count,
)
from survival.native_abi import SURVIVAL_OP_DEVICE_RUN
from core.result_store import ResultArray
from core.fn_entry_kit import field_f64, field_i64, field_text, fields_mint  # one set (lane W2-CORE)

comptime SURV_FN_ABI = "mojolearn.survival.functions.v1"
comptime SURV_FN_LOGRANK_TWO = 0
comptime SURV_FN_LOGRANK = 1
comptime SURV_FN_CONCORDANCE = 2
comptime SURV_FN_CONCORDANCE_CENSORED = 3
comptime SURV_FN_CONCORDANCE_IPCW = 4
comptime SURV_FN_DYNAMIC_AUC = 5
comptime SURV_FN_BRIER = 6
comptime SURV_FN_INTEGRATED_BRIER = 7
comptime SURV_FN_OPERATION_COUNT = 8
comptime SURV_FN_ADDRESSES = 14
comptime SURV_FN_INTS = 17
comptime SURV_FN_FLOATS = 3
#: The int of the first absent-value flag (p or tau; q at + 1) and of the first column symbol (address 0's).
comptime _GIVEN = 9
comptime _COLS = 11
#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime SURV_FN_OPERATIONS = "0 logrank_test -;1 multivariate_logrank_test -;2 concordance_index -;3 concordance_index_censored -;4 concordance_index_ipcw -;5 cumulative_dynamic_auc -;6 brier_score -;7 integrated_brier_score -"
#: The address slot of the column's RUN entry (the route row's companion).
comptime SURV_FN_RUN_SLOT = 6
#: The first output slot.
comptime _OUT = 7

comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _FP = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


# ---- the column's RUN entry on the CPU column (the host twin of survival/native_entry.mojo `survival_native_v1`)


def survival_run_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """RUN of one survival request on the host cores (survival/run.mojo `run_host`): a [the words' address],
    p [their count], as the GPU image's `survival_native_v1` takes them; answers 0. The words are read in place."""
    try:
        if operation != SURVIVAL_OP_DEVICE_RUN or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            raise Error("survival host run: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        run_host(a[0], p[0])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


# ---- small pieces (the doors' words)


def _run(run: NativeDescriptorCall, words: Words) raises:
    """One RUN of a written request on the column's RUN entry (the words are read in place)."""
    var addresses: List[Int] = [words.address()]
    var counts: List[Int] = [words.count()]
    _ = native_descriptor_call(run, SURVIVAL_OP_DEVICE_RUN, addresses, counts, List[Float64]())
    _ = words.count()  # alive past the call


@always_inline
def _put_f64(address: Int, value: Float64):
    if address != 0:
        _FP(unsafe_from_address=address)[0] = value


@always_inline
def _put_i64(address: Int, value: Int):
    if address != 0:
        _I64P(unsafe_from_address=address)[0] = Int64(value)


def _finite(address: Int, n: Int, who: String, name: String, part: StaticString = "") raises:
    """bindings/survival_unpack.mojo `_vec`'s finiteness refusal (one parallel scan). The refusal names `name` +
    `part`, built only when it refuses (care-trees-stats: the callers built "<name> event" per call on the
    accepting path)."""
    if n > 0 and not host_all_finite_f64(F64P(unsafe_from_address=address), n):
        raise Error("ValueError: " + who + ": " + name + String(part) + " must be finite (NaN or infinity found)")


def _flags(address: Int, n: Int, who: String, name: String, part: StaticString = "") raises:
    """bindings/survival_metrics_door.mojo `_flags` (`part`: `_finite`'s)."""
    if any_not_binary(F64P(unsafe_from_address=address), n):
        raise Error("ValueError: " + who + ": " + name + String(part) + " must hold 0 and 1 (or False and True)")


def _one_column(a: _IP, q: _IP, slot: Int, who: String, name: String) raises:
    """bindings/survival_unpack.mojo `_vec`'s shape rule: a one-dimensional input or an (n, 1) column (its column
    symbol, int _COLS + slot, is 1 for both); any other column count is refused in its words. Nothing when the
    optional array at `slot` was not given."""
    if a[slot] != 0 and q[_COLS + slot] != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")


def _tol(tol: Float64) raises -> Float64:
    """bindings/survival_metrics_door.mojo `_tol`."""
    if not (tol >= 0.0):
        raise Error("ValueError: tied_tol must be non-negative")
    return tol


def _positive(address: Int, n: Int, who: String, name: String) raises:
    """bindings/survival_unpack.mojo `_weights`' sign refusal (its finiteness and length are the call's)."""
    if address != 0 and any_not_positive(F64P(unsafe_from_address=address), n):
        raise Error("ValueError: " + who + ": " + name + " must be positive")


@fieldwise_init
struct _Pair(Copyable, Movable):
    """One survival pair: the addresses of its n event flags and n times (rows 0 and 1 of the 2 x n matrix)."""
    var event: Int
    var time: Int
    var n: Int


def _pair(address: Int, rows: Int, n: Int, who: String, name: String) raises -> _Pair:
    """bindings/survival_metrics_door.mojo `_surv`, in its words and order: a pair (event, time), both finite, at
    least one subject, the events 0 and 1."""
    if rows != 2:
        raise Error("ValueError: " + who + ": " + name + " must be a pair (event, time) or a structured array "
                    + "with the two fields (event, time)")
    var event = address
    var time = address + 8 * n
    _finite(event, n, who, name, " event")
    _finite(time, n, who, name, " time")
    if n < 1:
        raise Error("ValueError: " + who + ": " + name + " must hold at least one subject")
    _flags(event, n, who, name, " event")
    return _Pair(event, time, n)


def _times(address: Int, nt: Int, who: String, test: _Pair) raises:
    """bindings/survival_metrics_door.mojo `_times`: at least one, finite, strictly increasing, inside the test
    data's follow-up [min time, max time) (scikit-survival)."""
    _finite(address, nt, who, "times")
    if nt < 1:
        raise Error("ValueError: " + who + ": times must hold at least one time")
    var p = F64P(unsafe_from_address=address)
    for k in range(1, nt):  # small-loop(the caller's evaluation times)
        if not (p[k] > p[k - 1]):
            raise Error("ValueError: " + who + ": times must be strictly increasing")
    var range_ = min_max(F64P(unsafe_from_address=test.time), test.n)
    var lo = range_[0]
    var hi = range_[1]
    if not (p[0] >= lo and p[nt - 1] < hi):
        raise Error("ValueError: " + who + ": all times must be within follow-up time of test data: ["
                    + String(lo) + "; " + String(hi) + "[")


def _estimate(address: Int, rows: Int, cols: Int, n: Int, nt: Int, who: String) raises:
    """bindings/survival_metrics_door.mojo `_estimate`: one row per test subject, one column or one per time, finite."""
    if rows != n or (cols != 1 and cols != nt):
        raise Error("ValueError: " + who + ": estimate must have one row per test subject and one column, or one "
                    + "column per time (" + String(n) + " x " + String(nt) + ")")
    _finite(address, rows * cols, who, "estimate")


@always_inline
def _cindex(counts: List[Float64]) -> Float64:
    var den = counts[PC_DENOMINATOR]
    return counts[PC_NUMERATOR] / den if den > 0.0 else 0.0


def _put_counts(a: _IP, counts: List[Float64]):
    """The scikit-survival tuple's tail (bindings/survival_metrics_door.mojo `_ints`): the four counts, rounded."""
    _put_i64(a[_OUT + 1], Int(counts[PC_CONCORDANT] + 0.5))
    _put_i64(a[_OUT + 2], Int(counts[PC_DISCORDANT] + 0.5))
    _put_i64(a[_OUT + 3], Int(counts[PC_TIED_RISK] + 0.5))
    _put_i64(a[_OUT + 4], Int(counts[PC_TIED_TIME] + 0.5))


# ---- the concordance indices


def _concordance(lifelines: Bool, a: _IP, q: _IP, f: _FP, run: NativeDescriptorCall) raises:
    """bindings/survival_metrics_door.mojo `survival_concordance` (form 0 lifelines, form 1 scikit-survival)."""
    var who = String("concordance_index") if lifelines else String("concordance_index_censored")
    var events_name = String("event_observed") if lifelines else String("event_indicator")
    var times_at = a[0] if lifelines else a[1]
    var scores_at = a[1] if lifelines else a[2]
    var events_at = a[2] if lifelines else a[0]
    # the door's `_vec` per array, in its order: times, scores, then the events
    _one_column(a, q, 0 if lifelines else 1, who, "event_times" if lifelines else "event_time")
    _one_column(a, q, 1 if lifelines else 2, who, "predicted_scores" if lifelines else "estimate")
    _one_column(a, q, 2 if lifelines else 0, who, events_name)
    var n = q[0]
    var ns = q[1]
    # lifelines' event_observed shares the times' symbol (the call refused another length in the door's words)
    var ne = n if lifelines else q[2]
    if ns != n:
        raise Error("ValueError: " + who + ": the scores have " + String(ns) + " values for " + String(n) + " times")
    if events_at != 0:
        if ne != n:
            raise Error("ValueError: " + who + ": " + events_name + " has " + String(ne) + " values for " + String(n)
                        + " durations")
        _flags(events_at, n, who, events_name)
    var tol = 0.0 if lifelines else _tol(f[0])
    var ones = List[Float64](length=n if events_at == 0 else 0, fill=1.0)
    var counts = List[Float64](length=PC_WORDS, fill=0.0)
    var req = MetricRequest(RUN_PAIRS)
    req.n = n
    req.t = times_at
    req.e = events_at if events_at != 0 else Int(ones.unsafe_ptr())
    req.risk = scores_at
    req.negate = lifelines  # lifelines' score is a survival time: the risk is its negative
    req.tol = tol
    req.out = Int(counts.unsafe_ptr())
    _run(run, req.write())
    _ = len(ones)
    if not (counts[PC_DENOMINATOR] > 0.0):
        raise Error("ValueError: " + who + ": no comparable pairs (every subject censored, or no event before "
                    + "another subject's time)")
    _put_f64(a[_OUT], _cindex(counts))
    if not lifelines:
        _put_counts(a, counts)


def _concordance_ipcw(a: _IP, q: _IP, f: _FP, run: NativeDescriptorCall) raises:
    """bindings/survival_metrics_door.mojo `survival_concordance_ipcw`."""
    var who = String("concordance_index_ipcw")
    var train = _pair(a[0], q[2], q[0], who, "survival_train")
    var test = _pair(a[1], q[3], q[1], who, "survival_test")
    var n = test.n
    var ns = q[4]
    _one_column(a, q, 2, who, "estimate")
    _finite(a[2], ns, who, "estimate")
    if ns != n:
        raise Error("ValueError: " + who + ": estimate has " + String(ns) + " values for " + String(n)
                    + " test subjects")
    # tau's absent-value flag (the door: `args[3] is not None`); a given NaN is a value, as Python's float(nan)
    var has_tau = q[_GIVEN] != 0
    var tau = f[1]
    var tol = _tol(f[0])
    var counts = List[Float64](length=PC_WORDS, fill=0.0)
    var req = MetricRequest(RUN_PAIRS)
    req.n = n
    req.t = test.time
    req.e = test.event
    req.risk = a[2]
    req.tol = tol
    # scikit-survival: a test subject at or past tau keeps its place as a partner; its own weight is 0
    req.weighted = True
    req.ntr = train.n
    req.train_t = train.time
    req.train_e = train.event
    req.has_tau = has_tau
    req.tau = tau if has_tau else 0.0  # the door's word for None
    req.out = Int(counts.unsafe_ptr())
    _run(run, req.write())
    if not (counts[PC_DENOMINATOR] > 0.0):
        raise Error("ValueError: " + who + ": no comparable pairs")
    _put_f64(a[_OUT], _cindex(counts))
    _put_counts(a, counts)


# ---- the time-dependent AUC and the Brier scores


def _dynamic_auc(a: _IP, q: _IP, f: _FP, run: NativeDescriptorCall) raises:
    """bindings/survival_metrics_door.mojo `survival_dynamic_auc`: auc (t words) and mean_auc into the outputs."""
    var who = String("cumulative_dynamic_auc")
    var train = _pair(a[0], q[2], q[0], who, "survival_train")
    var test = _pair(a[1], q[3], q[1], who, "survival_test")
    var n = test.n
    var nt = q[6]
    _one_column(a, q, 3, who, "times")
    _times(a[3], nt, who, test)
    _estimate(a[2], q[4], q[5], n, nt, who)
    var tol = _tol(f[0])
    var auc = a[_OUT]
    var mean_auc = a[_OUT + 1]
    if auc == 0 or mean_auc == 0:
        raise Error("RuntimeError: survival function entry: cumulative_dynamic_auc's outputs are not given")
    var req = MetricRequest(RUN_AUC)
    req.n = n
    req.t = test.time
    req.e = test.event
    req.risk = a[2]
    req.cols = q[5]
    req.tol = tol
    req.ntr = train.n
    req.train_t = train.time
    req.train_e = train.event
    req.nt = nt
    req.times = a[3]
    req.out = auc
    req.out_scalar = mean_auc
    _run(run, req.write())


def _brier(integrated: Bool, a: _IP, q: _IP, run: NativeDescriptorCall) raises:
    """bindings/survival_metrics_door.mojo `_brier` (brier_score: times and the scores; integrated_brier_score: the
    trapezoid integral over the time range divided by it)."""
    var who = String("integrated_brier_score") if integrated else String("brier_score")
    var train = _pair(a[0], q[2], q[0], who, "survival_train")
    var test = _pair(a[1], q[3], q[1], who, "survival_test")
    var n = test.n
    var nt = q[6]
    _one_column(a, q, 3, who, "times")
    _times(a[3], nt, who, test)
    if integrated and nt < 2:
        raise Error("ValueError: At least two time points must be given")
    _estimate(a[2], q[4], q[5], n, nt, who)
    if q[5] != nt:
        raise Error("ValueError: " + who + ": estimate must hold one survival probability per test subject and time")
    # scikit-survival 0.28 metrics.py:655-658 reads G at the test times (and the evaluation times, which lie below
    # the largest test time); nonparametric.py:582-584 raises past the last training time unless G is 0 there,
    # which holds exactly when a training subject is censored at that time. Once per call, two host scans.
    var train_hi = min_max(F64P(unsafe_from_address=train.time), train.n)[1]
    var test_hi = min_max(F64P(unsafe_from_address=test.time), n)[1]
    if test_hi > train_hi and not censored_at(F64P(unsafe_from_address=train.time),
                                              F64P(unsafe_from_address=train.event), train.n, train_hi):
        raise Error("ValueError: " + who + ": time must be smaller than largest observed time point: "
                    + String(train_hi))
    # brier_score writes its scores into the output; integrated_brier_score keeps them on this frame's list
    var own_scores = List[Float64](length=nt if integrated else 0, fill=0.0)
    var own_area = List[Float64](length=0 if integrated else 1, fill=0.0)
    var scores = Int(own_scores.unsafe_ptr()) if integrated else a[_OUT + 1]
    var area = a[_OUT] if integrated else Int(own_area.unsafe_ptr())
    if scores == 0 or area == 0:
        raise Error("RuntimeError: survival function entry: " + who + "'s outputs are not given")
    var req = MetricRequest(RUN_BRIER)
    req.n = n
    req.t = test.time
    req.e = test.event
    req.risk = a[2]
    req.cols = nt
    req.ntr = train.n
    req.train_t = train.time
    req.train_e = train.event
    req.nt = nt
    req.times = a[3]
    req.out = scores
    req.out_scalar = area
    _run(run, req.write())
    if not integrated and a[_OUT] != 0:
        # brier_score's first value is the evaluation times as given (the door's PACK copy)
        unsafe_memcpy(dest=F64P(unsafe_from_address=a[_OUT]), src=F64P(unsafe_from_address=a[3]), count=nt)
    _ = len(own_scores)
    _ = len(own_area)


# ---- the log-rank tests


def _t0(t0: Float64) raises -> Float64:
    """bindings/survival_native_door.mojo `_t0`."""
    if t0 < 0.0 and t0 != -1.0:
        raise Error("ValueError: t_0 must be -1 (no truncation) or a non-negative time")
    return t0


def _fh(weighting: Int, p: Float64, q: Float64, p_given: Bool, q_given: Bool) raises -> Tuple[Float64, Float64]:
    """bindings/survival_native_door.mojo `_fh`: None is the absent-value flag (ints _GIVEN, _GIVEN + 1), never a
    value of p or q: a given NaN reaches the sign check, as Python's float('nan') does."""
    if weighting != LR_FLEMING_HARRINGTON:
        return (0.0, 0.0)
    if not p_given or not q_given:
        raise Error("ValueError: weightings='fleming-harrington' needs p and q")
    if not (p >= 0.0 and q >= 0.0):
        raise Error("ValueError: fleming-harrington p and q must be non-negative")
    return (p, q)


def _logrank_run(run: NativeDescriptorCall, dur: Int, ev: Int, wt: Int, codes: Int, n: Int, k: Int, t0: Float64,
                 weighting: Int, pq: Tuple[Float64, Float64]) raises -> LogrankResult:
    """bindings/survival_native_door.mojo `_logrank_run`: Z and V from the column's RUN (one `LogrankRequest`), then
    the k-sized finish on the host."""
    if n < 1 or k < 2:
        raise Error("ValueError: the log-rank test needs at least two groups and one subject")
    var z = List[Float64](length=k, fill=0.0)
    var v = List[Float64](length=(k - 1) * (k - 1), fill=0.0)
    var req = LogrankRequest()
    req.n = n
    req.k = k
    req.dur = dur
    req.ev = ev
    req.wt = wt
    req.codes = codes
    req.t0 = t0
    req.weighting = weighting
    req.p = pq[0]
    req.q = pq[1]
    req.out_z = Int(z.unsafe_ptr())
    req.out_v = Int(v.unsafe_ptr())
    _run(run, req.write())
    return logrank_finish(z, v, k)


def _weighting_word(weighting: Int) -> String:
    """The weightings value as given (the schema's enum codes; None is code 0 and has no word)."""
    if weighting == LR_WILCOXON:
        return "wilcoxon"
    if weighting == LR_TARONE_WARE:
        return "tarone-ware"
    if weighting == LR_PETO:
        return "peto"
    if weighting == LR_FLEMING_HARRINGTON:
        return "fleming-harrington"
    return ""


def _publish_test(test: LogrankResult, name: String, t0: Float64, weighting: Int, pq: Tuple[Float64, Float64],
                  n_groups: Int) raises -> Int:
    """bindings/survival_native_door.mojo `_publish_test` as a minted RESULT (module note, THE RESULT): its numbers,
    and its text fields in its words (lifelines 0.30.3 statistics.py:796-820: the weighting's name replaces
    "logrank" in test_name, "Flemington-Harrington" kept as lifelines spells it; p and q with that weighting only)."""
    var title = String("logrank")
    if weighting == LR_WILCOXON:
        title = "Wilcoxon"
    elif weighting == LR_TARONE_WARE:
        title = "Tarone-Ware"
    elif weighting == LR_PETO:
        title = "Peto"
    elif weighting == LR_FLEMING_HARRINGTON:
        title = "Flemington-Harrington"
    var fields = List[ResultArray]()
    fields.append(field_f64("test_statistic", test.statistic))
    fields.append(field_f64("p_value", test.p_value))
    fields.append(field_i64("degrees_of_freedom", test.dof))
    fields.append(field_f64("t_0", t0))
    fields.append(field_i64("n_groups", n_groups))
    var test_name: List[String] = [name.replace("logrank", title)]
    fields.append(field_text("test_name", test_name))
    var null_distribution: List[String] = [String("chi squared")]
    fields.append(field_text("null_distribution", null_distribution))
    var given = List[String]()
    if weighting != LR_LOGRANK:
        given.append(_weighting_word(weighting))
    fields.append(field_text("weightings", given))
    if weighting == LR_FLEMING_HARRINGTON:
        fields.append(field_f64("p", pq[0]))
        fields.append(field_f64("q", pq[1]))
    return fields_mint(fields^)


def _logrank_two(a: _IP, q: _IP, f: _FP, run: NativeDescriptorCall) raises -> Int:
    """bindings/survival_native_door.mojo `survival_logrank_two` (the inputs' finiteness and lengths are the
    call's, in the door's words); answers the minted RESULT."""
    var who = String("logrank_test")
    _one_column(a, q, 0, who, "durations_A")
    _one_column(a, q, 1, who, "durations_B")
    var na = q[0]
    var nb = q[1]
    surv_check_groups(na, nb)
    _one_column(a, q, 2, who, "event_observed_A")
    _one_column(a, q, 3, who, "event_observed_B")
    var t0 = _t0(f[0])
    _one_column(a, q, 4, who, "weights_A")
    _positive(a[4], na, who, "weights_A")
    _one_column(a, q, 5, who, "weights_B")
    _positive(a[5], nb, who, "weights_B")
    var weighting = q[7]
    var pq = _fh(weighting, f[1], f[2], q[_GIVEN] != 0, q[_GIVEN + 1] != 0)
    var n = na + nb
    # the joined words and the group codes (A 0, B 1): the door's bodies (survival/door_run.mojo)
    var dur = surv_join(a[0], a[1], na, nb)
    var ev = surv_join(a[2], a[3], na, nb)
    var wt = surv_join(a[4], a[5], na, nb)
    var codes = surv_group_codes(na, nb)
    var test = _logrank_run(run, Int(dur.unsafe_ptr()), Int(ev.unsafe_ptr()), Int(wt.unsafe_ptr()),
                            Int(codes.unsafe_ptr()), n, 2, t0, weighting, pq)
    _ = len(dur)
    _ = len(ev)
    _ = len(wt)
    _ = len(codes)
    return _publish_test(test, who, t0, weighting, pq, 2)


def _logrank(a: _IP, q: _IP, f: _FP, run: NativeDescriptorCall) raises -> Int:
    """bindings/survival_native_door.mojo `survival_logrank`: the labels encoded by the core encoder, one label per
    duration, at least two groups; answers the minted RESULT."""
    var who = String("multivariate_logrank_test")
    _one_column(a, q, 0, who, "event_durations")
    var n = q[0]
    var g = q[1]
    var codes = List[Int32]()
    var labels = member_labels_encode(MemberMatrix(a[1], g, 1, q[8]), who, codes)
    surv_check_label_count(g, n)
    var k = labels.count()
    surv_check_group_count(k)
    _one_column(a, q, 2, who, "event_observed")
    _one_column(a, q, 3, who, "weights")
    _positive(a[3], n, who, "weights")
    var t0 = _t0(f[0])
    var weighting = q[7]
    var pq = _fh(weighting, f[1], f[2], q[_GIVEN] != 0, q[_GIVEN + 1] != 0)
    var ones = List[Float64](length=n if (a[2] == 0 or a[3] == 0) else 0, fill=1.0)
    var ev = a[2] if a[2] != 0 else Int(ones.unsafe_ptr())
    var wt = a[3] if a[3] != 0 else Int(ones.unsafe_ptr())
    var test = _logrank_run(run, a[0], ev, wt, Int(codes.unsafe_ptr()), n, k, t0, weighting, pq)
    _ = len(ones)
    _ = len(codes)
    _ = labels.count()
    return _publish_test(test, who, t0, weighting, pq, k)


# ---- THE ENTRY


def survival_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The survival functions (module note); answers 0 in the result word."""
    try:
        if (na != SURV_FN_ADDRESSES or np != SURV_FN_INTS or nf != SURV_FN_FLOATS or aa == 0 or pp == 0 or ff == 0
                or result == 0):
            raise Error("RuntimeError: survival function entry: the request layout differs")
        if operation < 0 or operation >= SURV_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown survival function " + String(operation))
        var a = _IP(unsafe_from_address=aa)
        var q = _IP(unsafe_from_address=pp)
        var f = _FP(unsafe_from_address=ff)
        if a[SURV_FN_RUN_SLOT] == 0:
            raise Error("RuntimeError: survival function entry: no RUN entry in slot " + String(SURV_FN_RUN_SLOT))
        var run = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[SURV_FN_RUN_SLOT])[0]
        var minted = 0  # the log-rank tests' RESULT handle (module note, THE RESULT)
        if operation == SURV_FN_LOGRANK_TWO:
            minted = _logrank_two(a, q, f, run)
        elif operation == SURV_FN_LOGRANK:
            minted = _logrank(a, q, f, run)
        elif operation == SURV_FN_CONCORDANCE or operation == SURV_FN_CONCORDANCE_CENSORED:
            _concordance(operation == SURV_FN_CONCORDANCE, a, q, f, run)
        elif operation == SURV_FN_CONCORDANCE_IPCW:
            _concordance_ipcw(a, q, f, run)
        elif operation == SURV_FN_DYNAMIC_AUC:
            _dynamic_auc(a, q, f, run)
        else:
            _brier(operation == SURV_FN_INTEGRATED_BRIER, a, q, run)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = minted
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
