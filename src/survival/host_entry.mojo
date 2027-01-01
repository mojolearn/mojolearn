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
    1 for a vector or an (n, 1) column, bindings/survival_unpack.mojo `_vec`; another count is refused in its words),
    17 .. 22 the dtype word of the array at address 0 .. 5 (lane w911: its device bit says the array lies in device
    memory; the RUN reads it there and the refusals read it by RUN_SCAN; the groups' word is int 8, and groups lent there
    are coded there by RUN_CODES)
  floats (SURV_FN_FLOATS): 0 t_0 (log-rank) or tied_tol, 1 p (log-rank) or tau, 2 q
THE RESULT: 0, or the array answers of ops 5 and 6 that stay on the device (`_Stays`: a call lent an array there, for an
output of address 0), or for the two log-rank tests a RESULT handle this entry mints (core/entry_result_fields.mojo; the
call body answers it: audit-p3-f3b SN2) holding lifelines' StatisticalResult fields as `_publish_test` of
bindings/survival_native_door.mojo sets them: test_statistic, p_value, degrees_of_freedom, t_0, n_groups, the TEXT
fields test_name, null_distribution and weightings (no value for None), and p, q with the Fleming-Harrington
weighting only.

CARE: once per call: the door's checks (each one parallel scan or a model-sized loop the door ran; one device scan per
lent array), one request, one RUN. The two-group joins and codes are the RUN's (survival/run.mojo `logrank_host`,
survival/survival_device.mojo `_joined_w`). No serial row loop is added; nothing is copied that the
door did not copy. State: none (no slot, no global): a CPU and a GPU library may both compile this file.
"""
from std.memory import bitcast, unsafe_memcpy
from core.admitted_refusals import admitted_finite_wording
from core.label_storage_impl import LABELS_CONTINUOUS_WORDS
from core.device_lent import LentAnswers, LentSlots, device_answer_end, device_view, lent_words, words_home
from core.device_write import on_device
from core.fold_x_word import fold_x_wide_word
from core.lent_wide import LentWide
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_words, native_descriptor_report
from core.host_finite_scan import host_all_finite_f64
from core.abi.abi_core import MemberMatrix
from core.member_labels import member_labels_encode
from survival.common import F64P, I32P, any_not_binary, any_not_positive, min_max, censored_at
from survival.run import (
    Words, run_host, MetricRequest, LogrankRequest, ScanRequest, RUN_PAIRS, RUN_AUC, RUN_BRIER, SCAN_WORDS,
    SCAN_NOT_FINITE, SCAN_NOT_BINARY, SCAN_NOT_POSITIVE, SCAN_CENSORED_AT, MR_THERE_T, MR_THERE_E, MR_THERE_RISK,
    MR_THERE_TRAIN_T, MR_THERE_TRAIN_E, MR_THERE_TIMES, SCAN_NOT_RISING, SCAN_RISING, SCAN_NOT_WHOLE, SCAN_WHOLE,
    CodesRequest, LR_THERE_CODES, LR_THERE_DUR, LR_THERE_EV, LR_THERE_WT, LR_THERE_DUR_B, LR_THERE_EV_B,
    LR_THERE_WT_B,
)
from survival.metrics import (
    PC_NUMERATOR, PC_DENOMINATOR, PC_CONCORDANT, PC_DISCORDANT, PC_TIED_RISK, PC_TIED_TIME, PC_WORDS,
)
from survival.logrank import (
    LogrankResult, logrank_finish, LR_LOGRANK, LR_WILCOXON, LR_TARONE_WARE, LR_PETO, LR_FLEMING_HARRINGTON,
)
from survival.door_run import surv_check_groups, surv_check_label_count, surv_check_group_count
from survival.native_abi import SURVIVAL_OP_DEVICE_RUN
from core.result_store import ResultArray
from core.fn_entry_kit import FN_F64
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
comptime SURV_FN_INTS = 23
comptime SURV_FN_FLOATS = 3
#: The int of the first absent-value flag (p or tau; q at + 1) and of the first column symbol (address 0's).
comptime _GIVEN = 9
comptime _COLS = 11
#: The int of the first dtype word (address 0's; the device bit of core/device_write.mojo `on_device`).
comptime _DTYPE = 17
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
        _FP(unsafe_from_address=address)[unsafe_offset=0] = value


@always_inline
def _put_i64(address: Int, value: Int):
    if address != 0:
        _I64P(unsafe_from_address=address)[unsafe_offset=0] = Int64(value)


@always_inline
def _there(q: _IP, slot: Int) -> Bool:
    """Whether the array at address `slot` was lent where it lies on the device (its dtype word: lane w911)."""
    return on_device(q[unsafe_offset=_DTYPE + slot])


@always_inline
def _mark(q: _IP, slot: Int, bit: Int) -> Int:
    """The request's `there` bit of the array at address `slot`: 0 for a host array."""
    return bit if _there(q, slot) else 0


def _scan(run: NativeDescriptorCall, address: Int, n: Int, events: Int, at: Float64,
          mut found: List[Float64]) raises -> Int:
    """The column's RUN_SCAN over `n` lent words (survival/run.mojo `ScanRequest`): the SCAN_* flags, the smallest and
    the largest value in found[1], found[2]."""
    var req = ScanRequest(address, n, Int(found.unsafe_ptr()))
    req.events = events
    req.at = at
    _run(run, req.write())
    return Int(bitcast[DType.uint64](found[0]))


def _admit(run: NativeDescriptorCall, there: Bool, address: Int, n: Int, who: String, name: String,
           part: StaticString = "", flag: Int = 0) raises -> Tuple[Float64, Float64]:
    """bindings/survival_unpack.mojo `_vec`'s finiteness refusal, then `flag`'s: SCAN_NOT_BINARY (bindings/
    survival_metrics_door.mojo `_flags`), SCAN_NOT_POSITIVE (`_weights`' sign). One parallel scan each on the host, one
    device scan for both where the words were lent there, whose smallest and largest value it answers ((0, 0) for host
    words). The refusal names `name` + `part`, built only when it refuses (care-trees-stats: the callers built
    "<name> event" per call on the accepting path). Nothing for an array not given (address 0)."""
    if address == 0 or n < 1:
        return (0.0, 0.0)
    var least = 0.0
    var most = 0.0
    var finite: Bool
    var held = False
    if there:
        var found = List[Float64](length=SCAN_WORDS, fill=0.0)
        var flags = _scan(run, address, n, 0, 0.0, found)
        finite = (flags & SCAN_NOT_FINITE) == 0
        held = (flags & flag) != 0
        least = found[1]
        most = found[2]
    else:
        var p = F64P(unsafe_from_address=address)
        finite = host_all_finite_f64(p, n)
        if finite and flag == SCAN_NOT_BINARY:
            held = any_not_binary(p, n)
        elif finite and flag == SCAN_NOT_POSITIVE:
            held = any_not_positive(p, n)
    if not finite:
        raise Error("ValueError: " + who + ": " + name + String(part) + " must be finite (NaN or infinity found)")
    if held:
        if flag == SCAN_NOT_BINARY:
            raise Error("ValueError: " + who + ": " + name + String(part) + " must hold 0 and 1 (or False and True)")
        raise Error("ValueError: " + who + ": " + name + String(part) + " must be positive")
    return (least, most)


def _one_column(a: _IP, q: _IP, slot: Int, who: String, name: String) raises:
    """bindings/survival_unpack.mojo `_vec`'s shape rule: a one-dimensional input or an (n, 1) column (its column
    symbol, int _COLS + slot, is 1 for both); any other column count is refused in its words. Nothing when the
    optional array at `slot` was not given."""
    if a[unsafe_offset=slot] != 0 and q[unsafe_offset=_COLS + slot] != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")


def _tol(tol: Float64) raises -> Float64:
    """bindings/survival_metrics_door.mojo `_tol`."""
    if not (tol >= 0.0):
        raise Error("ValueError: tied_tol must be non-negative")
    return tol


@fieldwise_init
struct _Pair(Copyable, Movable):
    """One survival pair: the addresses of its n event flags and n times (rows 0 and 1 of the 2 x n matrix), and for a
    pair lent on the device (`there`) the range of its times, which the admission scan answered."""
    var event: Int
    var time: Int
    var n: Int
    var there: Bool
    var least: Float64
    var most: Float64

    def range_of_times(self) -> Tuple[Float64, Float64]:
        """The smallest and the largest time (the door's parallel scan for a host pair)."""
        if self.there:
            return (self.least, self.most)
        return min_max(F64P(unsafe_from_address=self.time), self.n)

    def holds_censored(self, run: NativeDescriptorCall, at: Float64) raises -> Bool:
        """Whether a subject with time `at` is censored (survival/common.mojo `censored_at`)."""
        if self.there:
            var found = List[Float64](length=SCAN_WORDS, fill=0.0)
            return (_scan(run, self.time, self.n, self.event, at, found) & SCAN_CENSORED_AT) != 0
        return censored_at(F64P(unsafe_from_address=self.time), F64P(unsafe_from_address=self.event), self.n, at)


def _pair(run: NativeDescriptorCall, there: Bool, address: Int, rows: Int, n: Int, who: String,
          name: String) raises -> _Pair:
    """bindings/survival_metrics_door.mojo `_surv`, in its words and order: a pair (event, time), both finite, at
    least one subject, the events 0 and 1."""
    if rows != 2:
        raise Error("ValueError: " + who + ": " + name + " must be a pair (event, time) or a structured array "
                    + "with the two fields (event, time)")
    var event = address
    var time = address + 8 * n
    if n < 1:
        raise Error("ValueError: " + who + ": " + name + " must hold at least one subject")
    _ = _admit(run, there, event, n, who, name, " event", SCAN_NOT_BINARY)
    var span = _admit(run, there, time, n, who, name, " time")
    return _Pair(event, time, n, there, span[0], span[1])


def _times(run: NativeDescriptorCall, there: Bool, address: Int, nt: Int, who: String, test: _Pair) raises:
    """bindings/survival_metrics_door.mojo `_times`: at least one, finite, strictly increasing, inside the test
    data's follow-up [min time, max time) (scikit-survival). Times lent on the device are read by one scan there."""
    var first = 0.0
    var last = 0.0
    var rising = True
    if there and nt > 0:
        var found = List[Float64](length=SCAN_WORDS, fill=0.0)
        var flags = _scan(run, address, nt, SCAN_RISING, 0.0, found)
        if (flags & SCAN_NOT_FINITE) != 0:
            raise Error("ValueError: " + who + ": times must be finite (NaN or infinity found)")
        rising = (flags & SCAN_NOT_RISING) == 0
        first = found[1]  # (of increasing times the least is the first and the greatest the last)
        last = found[2]
    else:
        _ = _admit(run, False, address, nt, who, "times")
        if nt < 1:
            raise Error("ValueError: " + who + ": times must hold at least one time")
        var p = F64P(unsafe_from_address=address)
        for k in range(1, nt):  # small-loop(the caller's evaluation times)
            if not (p[unsafe_offset=k] > p[unsafe_offset=k - 1]):
                rising = False
        first = p[unsafe_offset=0]
        last = p[unsafe_offset=nt - 1]
    if not rising:
        raise Error("ValueError: " + who + ": times must be strictly increasing")
    var range_ = test.range_of_times()
    var lo = range_[0]
    var hi = range_[1]
    if not (first >= lo and last < hi):
        raise Error("ValueError: " + who + ": all times must be within follow-up time of test data: ["
                    + String(lo) + "; " + String(hi) + "[")


def _estimate(run: NativeDescriptorCall, there: Bool, address: Int, rows: Int, cols: Int, n: Int, nt: Int,
              who: String) raises:
    """bindings/survival_metrics_door.mojo `_estimate`: one row per test subject, one column or one per time, finite."""
    if rows != n or (cols != 1 and cols != nt):
        raise Error("ValueError: " + who + ": estimate must have one row per test subject and one column, or one "
                    + "column per time (" + String(n) + " x " + String(nt) + ")")
    _ = _admit(run, there, address, rows * cols, who, "estimate")


@always_inline
def _cindex(counts: List[Float64]) -> Float64:
    var den = counts[PC_DENOMINATOR]
    return counts[PC_NUMERATOR] / den if den > 0.0 else 0.0


def _put_counts(a: _IP, counts: List[Float64]):
    """The scikit-survival tuple's tail (bindings/survival_metrics_door.mojo `_ints`): the four counts, rounded."""
    _put_i64(a[unsafe_offset=_OUT + 1], Int(counts[PC_CONCORDANT] + 0.5))
    _put_i64(a[unsafe_offset=_OUT + 2], Int(counts[PC_DISCORDANT] + 0.5))
    _put_i64(a[unsafe_offset=_OUT + 3], Int(counts[PC_TIED_RISK] + 0.5))
    _put_i64(a[unsafe_offset=_OUT + 4], Int(counts[PC_TIED_TIME] + 0.5))


# ---- the concordance indices


def _concordance(lifelines: Bool, a: _IP, q: _IP, f: _FP, run: NativeDescriptorCall) raises:
    """bindings/survival_metrics_door.mojo `survival_concordance` (form 0 lifelines, form 1 scikit-survival)."""
    var who = String("concordance_index") if lifelines else String("concordance_index_censored")
    var events_name = String("event_observed") if lifelines else String("event_indicator")
    var times_at = a[unsafe_offset=0] if lifelines else a[unsafe_offset=1]
    var scores_at = a[unsafe_offset=1] if lifelines else a[unsafe_offset=2]
    var events_at = a[unsafe_offset=2] if lifelines else a[unsafe_offset=0]
    # the door's `_vec` per array, in its order: times, scores, then the events
    _one_column(a, q, 0 if lifelines else 1, who, "event_times" if lifelines else "event_time")
    _one_column(a, q, 1 if lifelines else 2, who, "predicted_scores" if lifelines else "estimate")
    _one_column(a, q, 2 if lifelines else 0, who, events_name)
    var n = q[unsafe_offset=0]
    var ns = q[unsafe_offset=1]
    var t_slot = 0 if lifelines else 1
    var e_slot = 2 if lifelines else 0
    # (lane w911: the two finiteness refusals the call made before this entry; its events' are beside their 0 / 1 check)
    _ = _admit(run, _there(q, t_slot), times_at, n, who, "event_times" if lifelines else "event_time")
    _ = _admit(run, _there(q, t_slot + 1), scores_at, ns, who, "predicted_scores" if lifelines else "estimate")
    # lifelines' event_observed shares the times' symbol (the call refused another length in the door's words)
    var ne = n if lifelines else q[unsafe_offset=2]
    if ns != n:
        raise Error("ValueError: " + who + ": the scores have " + String(ns) + " values for " + String(n) + " times")
    if events_at != 0:
        if ne != n:
            raise Error("ValueError: " + who + ": " + events_name + " has " + String(ne) + " values for " + String(n)
                        + " durations")
        _ = _admit(run, _there(q, e_slot), events_at, n, who, events_name, "", SCAN_NOT_BINARY)
    var tol = 0.0 if lifelines else _tol(f[unsafe_offset=0])
    var ones = List[Float64](length=n if events_at == 0 else 0, fill=1.0)
    var counts = List[Float64](length=PC_WORDS, fill=0.0)
    var req = MetricRequest(RUN_PAIRS)
    req.n = n
    req.t = times_at
    req.e = events_at if events_at != 0 else Int(ones.unsafe_ptr())
    req.risk = scores_at
    req.negate = lifelines  # lifelines' score is a survival time: the risk is its negative
    req.tol = tol
    req.there = (_mark(q, t_slot, MR_THERE_T) | _mark(q, t_slot + 1, MR_THERE_RISK)
                 | (_mark(q, e_slot, MR_THERE_E) if events_at != 0 else 0))
    req.out = Int(counts.unsafe_ptr())
    _run(run, req.write())
    _ = len(ones)
    if not (counts[PC_DENOMINATOR] > 0.0):
        raise Error("ValueError: " + who + ": no comparable pairs (every subject censored, or no event before "
                    + "another subject's time)")
    _put_f64(a[unsafe_offset=_OUT], _cindex(counts))
    if not lifelines:
        _put_counts(a, counts)


@always_inline
def _pairs_there(q: _IP) -> Int:
    """The request's `there` of the four IPCW metrics (addresses 0 train, 1 test, 2 the estimate, 3 the times)."""
    return (_mark(q, 0, MR_THERE_TRAIN_T | MR_THERE_TRAIN_E) | _mark(q, 1, MR_THERE_T | MR_THERE_E)
            | _mark(q, 2, MR_THERE_RISK) | _mark(q, 3, MR_THERE_TIMES))


def _concordance_ipcw(a: _IP, q: _IP, f: _FP, run: NativeDescriptorCall) raises:
    """bindings/survival_metrics_door.mojo `survival_concordance_ipcw`."""
    var who = String("concordance_index_ipcw")
    var train = _pair(run, _there(q, 0), a[unsafe_offset=0], q[unsafe_offset=2], q[unsafe_offset=0], who, "survival_train")
    var test = _pair(run, _there(q, 1), a[unsafe_offset=1], q[unsafe_offset=3], q[unsafe_offset=1], who, "survival_test")
    var n = test.n
    var ns = q[unsafe_offset=4]
    _one_column(a, q, 2, who, "estimate")
    _ = _admit(run, _there(q, 2), a[unsafe_offset=2], ns, who, "estimate")
    if ns != n:
        raise Error("ValueError: " + who + ": estimate has " + String(ns) + " values for " + String(n)
                    + " test subjects")
    # tau's absent-value flag (the door: `args[3] is not None`); a given NaN is a value, as Python's float(nan)
    var has_tau = q[unsafe_offset=_GIVEN] != 0
    var tau = f[unsafe_offset=1]
    var tol = _tol(f[unsafe_offset=0])
    var counts = List[Float64](length=PC_WORDS, fill=0.0)
    var req = MetricRequest(RUN_PAIRS)
    req.n = n
    req.t = test.time
    req.e = test.event
    req.risk = a[unsafe_offset=2]
    req.tol = tol
    # scikit-survival: a test subject at or past tau keeps its place as a partner; its own weight is 0
    req.weighted = True
    req.ntr = train.n
    req.train_t = train.time
    req.train_e = train.event
    req.has_tau = has_tau
    req.tau = tau if has_tau else 0.0  # the door's word for None
    req.there = _pairs_there(q)
    req.out = Int(counts.unsafe_ptr())
    _run(run, req.write())
    if not (counts[PC_DENOMINATOR] > 0.0):
        raise Error("ValueError: " + who + ": no comparable pairs")
    _put_f64(a[unsafe_offset=_OUT], _cindex(counts))
    _put_counts(a, counts)


# ---- the time-dependent AUC and the Brier scores


struct _Stays(Movable):
    """The answers of a metric that stay on the device: an output of address 0 of a call lent an array there
    (core/function_call.mojo `_answered_there`), `nt` float64 words each, as a hand-off slot the RUN writes."""
    var answers: LentAnswers
    var slots: LentSlots
    var fields: List[ResultArray]

    def __init__(out self):
        self.answers = LentAnswers(True)
        self.slots = LentSlots()
        self.fields = List[ResultArray]()

    def place(mut self, nt: Int, mut address: Int) raises -> Int:
        """The word of one more answer; `address`: where its words lie on the device."""
        address = self.answers.alloc(8 * nt)
        return fold_x_wide_word(self.slots.slot(address, 2 * nt))

    def land(mut self, k: Int, name: String, nt: Int, address: Int) raises:
        """Answer k, its run done, as the RESULT's next field."""
        device_answer_end(sequence_ctx(), address, nt, FN_F64)
        self.fields.append(self.answers.field(k, name.copy(), FN_F64, [nt]))

    def mint(mut self) raises -> Int:
        """The RESULT's handle; 0 where no answer stayed."""
        if len(self.fields) == 0:
            return 0
        var made = List[ResultArray]()
        swap(made, self.fields)
        return fields_mint(made^)


def _dynamic_auc(a: _IP, q: _IP, f: _FP, run: NativeDescriptorCall) raises -> Int:
    """bindings/survival_metrics_door.mojo `survival_dynamic_auc`: auc (t words) and mean_auc into the outputs; the RESULT
    of an auc that stays on the device, else 0."""
    var who = String("cumulative_dynamic_auc")
    var train = _pair(run, _there(q, 0), a[unsafe_offset=0], q[unsafe_offset=2], q[unsafe_offset=0], who, "survival_train")
    var test = _pair(run, _there(q, 1), a[unsafe_offset=1], q[unsafe_offset=3], q[unsafe_offset=1], who, "survival_test")
    var n = test.n
    var nt = q[unsafe_offset=6]
    _one_column(a, q, 3, who, "times")
    _times(run, _there(q, 3), a[unsafe_offset=3], nt, who, test)
    _estimate(run, _there(q, 2), a[unsafe_offset=2], q[unsafe_offset=4], q[unsafe_offset=5], n, nt, who)
    var tol = _tol(f[unsafe_offset=0])
    var auc = a[unsafe_offset=_OUT]
    var mean_auc = a[unsafe_offset=_OUT + 1]
    var stays = _Stays()
    var left = auc == 0 and _pairs_there(q) != 0
    var auc_at = 0
    if left:
        auc = stays.place(nt, auc_at)
    if auc == 0 or mean_auc == 0:
        raise Error("RuntimeError: survival function entry: cumulative_dynamic_auc's outputs are not given")
    var req = MetricRequest(RUN_AUC)
    req.n = n
    req.t = test.time
    req.e = test.event
    req.risk = a[unsafe_offset=2]
    req.cols = q[unsafe_offset=5]
    req.tol = tol
    req.ntr = train.n
    req.train_t = train.time
    req.train_e = train.event
    req.nt = nt
    req.times = a[unsafe_offset=3]
    req.there = _pairs_there(q)
    req.out = auc
    req.out_scalar = mean_auc
    _run(run, req.write())
    if left:
        stays.land(0, String("auc"), nt, auc_at)
    return stays.mint()


def _brier(integrated: Bool, a: _IP, q: _IP, run: NativeDescriptorCall) raises -> Int:
    """bindings/survival_metrics_door.mojo `_brier` (brier_score: times and the scores; integrated_brier_score: the
    trapezoid integral over the time range divided by it); the RESULT of the answers that stay on the device, else 0."""
    var who = String("integrated_brier_score") if integrated else String("brier_score")
    var train = _pair(run, _there(q, 0), a[unsafe_offset=0], q[unsafe_offset=2], q[unsafe_offset=0], who, "survival_train")
    var test = _pair(run, _there(q, 1), a[unsafe_offset=1], q[unsafe_offset=3], q[unsafe_offset=1], who, "survival_test")
    var n = test.n
    var nt = q[unsafe_offset=6]
    _one_column(a, q, 3, who, "times")
    _times(run, _there(q, 3), a[unsafe_offset=3], nt, who, test)
    if integrated and nt < 2:
        raise Error("ValueError: At least two time points must be given")
    _estimate(run, _there(q, 2), a[unsafe_offset=2], q[unsafe_offset=4], q[unsafe_offset=5], n, nt, who)
    if q[unsafe_offset=5] != nt:
        raise Error("ValueError: " + who + ": estimate must hold one survival probability per test subject and time")
    # scikit-survival 0.28 metrics.py:655-658 reads G at the test times (and the evaluation times, which lie below
    # the largest test time); nonparametric.py:582-584 raises past the last training time unless G is 0 there,
    # which holds exactly when a training subject is censored at that time. Once per call, two host scans.
    var train_hi = train.range_of_times()[1]
    var test_hi = test.range_of_times()[1]
    if test_hi > train_hi and not train.holds_censored(run, train_hi):
        raise Error("ValueError: " + who + ": time must be smaller than largest observed time point: "
                    + String(train_hi))
    # brier_score writes its scores into the output; integrated_brier_score keeps them on this frame's list
    var own_scores = List[Float64](length=nt if integrated else 0, fill=0.0)
    var own_area = List[Float64](length=0 if integrated else 1, fill=0.0)
    var scores = Int(own_scores.unsafe_ptr()) if integrated else a[unsafe_offset=_OUT + 1]
    var area = a[unsafe_offset=_OUT] if integrated else Int(own_area.unsafe_ptr())
    var stays = _Stays()
    var lent = _pairs_there(q) != 0
    var times_left = lent and not integrated and a[unsafe_offset=_OUT] == 0
    var scores_left = lent and not integrated and scores == 0
    var times_at = 0
    var scores_at = 0
    if times_left:
        times_at = stays.answers.alloc(8 * nt)
    if scores_left:
        scores = stays.place(nt, scores_at)
    if scores == 0 or area == 0:
        raise Error("RuntimeError: survival function entry: " + who + "'s outputs are not given")
    var req = MetricRequest(RUN_BRIER)
    req.n = n
    req.t = test.time
    req.e = test.event
    req.risk = a[unsafe_offset=2]
    req.cols = nt
    req.ntr = train.n
    req.train_t = train.time
    req.train_e = train.event
    req.nt = nt
    req.times = a[unsafe_offset=3]
    req.there = _pairs_there(q)
    req.out = scores
    req.out_scalar = area
    _run(run, req.write())
    # brier_score's first value is the evaluation times as given (the door's PACK copy)
    if times_left:
        _times_kept(a[unsafe_offset=3], _there(q, 3), nt, times_at)
        stays.land(0, String("times"), nt, times_at)
    elif not integrated and a[unsafe_offset=_OUT] != 0:
        _times_home(a[unsafe_offset=3], _there(q, 3), nt, a[unsafe_offset=_OUT])
    if scores_left:
        stays.land(1 if times_left else 0, String("brier_scores"), nt, scores_at)
    _ = len(own_scores)
    _ = len(own_area)
    return stays.mint()


def _times_kept(times: Int, there: Bool, nt: Int, dst: Int) raises:
    """The times as an answer's own device words at `dst`: a copy there, or the caller's host words sent up once."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = sequence_ctx()
        var src = lent_words[DType.uint64](ctx, times, nt, there)
        var to = device_view[DType.uint64](ctx, dst, nt)
        ctx.enqueue_copy(dst_buf=to, src_buf=src)
        ctx.synchronize()
        _ = src^  # read and written by the copy above
        _ = to^


def _times_home(times: Int, there: Bool, nt: Int, dst: Int) raises:
    """The times into the caller's own host array."""
    if there:
        var home = words_home[DType.uint64](times, nt)
        unsafe_memcpy(dest=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst), src=home.unsafe_ptr(), count=nt)
        return
    unsafe_memcpy(dest=F64P(unsafe_from_address=dst), src=F64P(unsafe_from_address=times), count=nt)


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


def _logrank_run(run: NativeDescriptorCall, mut req: LogrankRequest, t0: Float64, weighting: Int,
                 pq: Tuple[Float64, Float64]) raises -> LogrankResult:
    """bindings/survival_native_door.mojo `_logrank_run`: Z and V from the column's RUN (one `LogrankRequest`, whose
    inputs, n and k the caller set), then the k-sized finish on the host."""
    var k = req.k
    if req.n < 1 or k < 2:
        raise Error("ValueError: the log-rank test needs at least two groups and one subject")
    var z = List[Float64](length=k, fill=0.0)
    var v = List[Float64](length=(k - 1) * (k - 1), fill=0.0)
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
    """bindings/survival_native_door.mojo `survival_logrank_two` (the inputs' lengths are the call's, in the door's
    words); answers the minted RESULT. The RUN joins the groups on its own column (`LogrankRequest.nb`)."""
    var who = String("logrank_test")
    _one_column(a, q, 0, who, "durations_A")
    _one_column(a, q, 1, who, "durations_B")
    var na = q[unsafe_offset=0]
    var nb = q[unsafe_offset=1]
    surv_check_groups(na, nb)
    _one_column(a, q, 2, who, "event_observed_A")
    _one_column(a, q, 3, who, "event_observed_B")
    _ = _admit(run, _there(q, 0), a[unsafe_offset=0], na, who, "durations_A")
    _ = _admit(run, _there(q, 1), a[unsafe_offset=1], nb, who, "durations_B")
    _ = _admit(run, _there(q, 2), a[unsafe_offset=2], na, who, "event_observed_A")
    _ = _admit(run, _there(q, 3), a[unsafe_offset=3], nb, who, "event_observed_B")
    var t0 = _t0(f[unsafe_offset=0])
    _one_column(a, q, 4, who, "weights_A")
    _ = _admit(run, _there(q, 4), a[unsafe_offset=4], na, who, "weights_A", "", SCAN_NOT_POSITIVE)
    _one_column(a, q, 5, who, "weights_B")
    _ = _admit(run, _there(q, 5), a[unsafe_offset=5], nb, who, "weights_B", "", SCAN_NOT_POSITIVE)
    var weighting = q[unsafe_offset=7]
    var pq = _fh(weighting, f[unsafe_offset=1], f[unsafe_offset=2], q[unsafe_offset=_GIVEN] != 0, q[unsafe_offset=_GIVEN + 1] != 0)
    var req = LogrankRequest()
    req.n = na + nb
    req.nb = nb
    req.dur = a[unsafe_offset=0]
    req.dur_b = a[unsafe_offset=1]
    req.ev = a[unsafe_offset=2]
    req.ev_b = a[unsafe_offset=3]
    req.wt = a[unsafe_offset=4]
    req.wt_b = a[unsafe_offset=5]
    req.there = (_mark(q, 0, LR_THERE_DUR) | _mark(q, 1, LR_THERE_DUR_B) | _mark(q, 2, LR_THERE_EV)
                 | _mark(q, 3, LR_THERE_EV_B) | _mark(q, 4, LR_THERE_WT) | _mark(q, 5, LR_THERE_WT_B))
    var test = _logrank_run(run, req, t0, weighting, pq)
    return _publish_test(test, who, t0, weighting, pq, 2)


def _logrank(a: _IP, q: _IP, f: _FP, run: NativeDescriptorCall) raises -> Int:
    """bindings/survival_native_door.mojo `survival_logrank`: the labels encoded by the core encoder, one label per
    duration, at least two groups; answers the minted RESULT."""
    var who = String("multivariate_logrank_test")
    _one_column(a, q, 0, who, "event_durations")
    var n = q[unsafe_offset=0]
    var g = q[unsafe_offset=1]
    var codes = List[Int32]()
    var codes_at = 0  # the codes on the device, of groups lent there
    var k = 0
    var rooms = LentAnswers(True)  # (empty, for host groups)
    if on_device(q[unsafe_offset=8]):
        surv_check_label_count(g, n)
        if g > 0:
            # what a class label may be is core/member_labels.mojo's rule: finite and whole
            var found = List[Float64](length=SCAN_WORDS, fill=0.0)
            var flags = _scan(run, a[unsafe_offset=1], g, SCAN_WHOLE, 0.0, found)
            if (flags & SCAN_NOT_FINITE) != 0:
                raise Error("ValueError: " + admitted_finite_wording(who, "y"))
            if (flags & SCAN_NOT_WHOLE) != 0:
                raise Error(LABELS_CONTINUOUS_WORDS)
            codes_at = rooms.room(g)
            _run(run, CodesRequest(a[unsafe_offset=1], g, codes_at, Int(found.unsafe_ptr())).write())
            k = Int(found[0])
    else:
        var labels = member_labels_encode(MemberMatrix(a[unsafe_offset=1], g, 1, q[unsafe_offset=8]), who, codes)
        surv_check_label_count(g, n)
        k = labels.count()
    surv_check_group_count(k)
    _one_column(a, q, 2, who, "event_observed")
    _ = _admit(run, _there(q, 0), a[unsafe_offset=0], n, who, "event_durations")
    _ = _admit(run, _there(q, 2), a[unsafe_offset=2], n, who, "event_observed")
    _one_column(a, q, 3, who, "weights")
    _ = _admit(run, _there(q, 3), a[unsafe_offset=3], n, who, "weights", "", SCAN_NOT_POSITIVE)
    var t0 = _t0(f[unsafe_offset=0])
    var weighting = q[unsafe_offset=7]
    var pq = _fh(weighting, f[unsafe_offset=1], f[unsafe_offset=2], q[unsafe_offset=_GIVEN] != 0, q[unsafe_offset=_GIVEN + 1] != 0)
    var ones = List[Float64](length=n if (a[unsafe_offset=2] == 0 or a[unsafe_offset=3] == 0) else 0, fill=1.0)
    var req = LogrankRequest()
    req.n = n
    req.k = k
    req.dur = a[unsafe_offset=0]
    req.ev = a[unsafe_offset=2] if a[unsafe_offset=2] != 0 else Int(ones.unsafe_ptr())
    req.wt = a[unsafe_offset=3] if a[unsafe_offset=3] != 0 else Int(ones.unsafe_ptr())
    req.codes = Int(codes.unsafe_ptr()) if codes_at == 0 else codes_at
    req.there = ((LR_THERE_CODES if codes_at != 0 else 0) | _mark(q, 0, LR_THERE_DUR) | (_mark(q, 2, LR_THERE_EV) if a[unsafe_offset=2] != 0 else 0)
                 | (_mark(q, 3, LR_THERE_WT) if a[unsafe_offset=3] != 0 else 0))
    var test = _logrank_run(run, req, t0, weighting, pq)
    _ = len(ones)
    _ = len(codes)
    _ = rooms^  # (the codes' words, read by the run above)
    return _publish_test(test, who, t0, weighting, pq, k)


# ---- THE ENTRY


def _widened(mut wide: LentWide, operation: Int, q: _IP) raises:
    """The arrays of the call that were lent on the device as float32 or int32, widened there (core/lent_wide.mojo): the count
    of each from the ints that hold its shape (the schema's "dims"). A call lent nothing pays the test of six words."""
    var any = 0
    for k in range(6):  # small-loop(the request's arrays)
        any |= q[unsafe_offset=_DTYPE + k]
    if operation == SURV_FN_LOGRANK:
        wide.array(1, 8, q[unsafe_offset=1])  # (the groups, whose dtype word is int 8)
    if not on_device(any):
        return
    var rows: List[Int]  # by address: the int of its rows and, after them, of its second extent (a vector reads 1)
    var cols: List[Int]
    if operation == SURV_FN_LOGRANK_TWO:
        rows = [0, 1, 0, 1, 0, 1]
        cols = [11, 12, 13, 14, 15, 16]
    elif operation == SURV_FN_LOGRANK:
        rows = [0, -1, 0, 0]
        cols = [11, -1, 13, 14]
    elif operation == SURV_FN_CONCORDANCE:
        rows = [0, 1, 0]
        cols = [11, 12, 13]
    elif operation == SURV_FN_CONCORDANCE_CENSORED:
        rows = [2, 0, 1]
        cols = [11, 12, 13]
    elif operation == SURV_FN_CONCORDANCE_IPCW:
        rows = [2, 3, 4]
        cols = [0, 1, 13]
    else:
        rows = [2, 3, 4, 6]
        cols = [0, 1, 5, 14]
    for k in range(len(rows)):  # small-loop(the operation's arrays)
        if rows[k] >= 0:
            wide.array(k, _DTYPE + k, q[unsafe_offset=rows[k]] * q[unsafe_offset=cols[k]])


def survival_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The survival functions (module note); answers 0 in the result word."""
    try:
        if (na != SURV_FN_ADDRESSES or np != SURV_FN_INTS or nf != SURV_FN_FLOATS or aa == 0 or pp == 0 or ff == 0
                or result == 0):
            raise Error("RuntimeError: survival function entry: the request layout differs")
        if operation < 0 or operation >= SURV_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown survival function " + String(operation))
        var wide = LentWide(aa, na, pp, np)
        _widened(wide, operation, _IP(unsafe_from_address=pp))
        var a = _IP(unsafe_from_address=wide.aa)
        var q = _IP(unsafe_from_address=wide.pp)
        var f = _FP(unsafe_from_address=ff)
        if a[unsafe_offset=SURV_FN_RUN_SLOT] == 0:
            raise Error("RuntimeError: survival function entry: no RUN entry in slot " + String(SURV_FN_RUN_SLOT))
        var run = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=SURV_FN_RUN_SLOT])[unsafe_offset=0]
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
            minted = _dynamic_auc(a, q, f, run)
        else:
            minted = _brier(operation == SURV_FN_INTEGRATED_BRIER, a, q, run)
        wide.keep()  # its words are read by the runs above
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = minted
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
