# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The probability, hinge and ranking metrics' function entry: one
Python-free `NativeDescriptorCall` (docs/plans/PYTHON_OUT_OF_CORE.md,
"Functions, models and training"; lane typed-core-L8, wave 4c, after
core/metrics_cluster_entry.mojo).

brier_score_loss, d2_log_loss_score, d2_brier_score, hinge_loss, dcg_score,
ndcg_score, coverage_error, label_ranking_average_precision_score and
label_ranking_loss build and run their program here
(bindings/metrics_exp_rank_run.mojo `rank_request_run`). The Python adapter
(bindings/metrics_exp_rank_door.mojo) is UNPACK (argument refusals, the
classes and codes on the host or the device, the admitted arrays, the
weights) -> `entry_ref_call` -> PACK (the float).

THE OPERATION WORD: the program (`RK_*`, 0 .. METRICS_RANK_OPERATION_COUNT -
1), plus `METRICS_RANK_OP_ADMITTED` when the caller's UNPACK already refused
the scalar arguments (the log base, ndcg's document count) and answered the
undefined D^2; an outside caller leaves it clear and they run here, before
any program.

THE REQUEST (all words borrowed until return; the caller keeps the buffers):
  addresses (METRICS_RANK_ADDRESSES):
    0 the first input: the probabilities (n, or n x k float32), the decision
      values (n x k) or the scores (n x k)
    1 the second input: the codes (n int32) or the relevance (n x k float32);
      0 for hinge_loss's zero codes (ints 3 = 1)
    2 sample weights, n float32 (0: none, unless its slot word is a slot)
    3 the score out: one binary64
    4 the x_metrics program entry: the address of a `NativeDescriptorCall`
  ints (METRICS_RANK_INTS):
    0 n, 1 k (classes, decision columns or documents), 2 the form (RK_BRIER /
    RK_D2_*: 1 one-column probabilities; RK_HINGE: 1 multiclass), 3 the option
    (RK_BRIER scale_by_half, RK_HINGE zero codes, RK_DCG / RK_NDCG
    ignore_ties), 4 top-k (0: all), 5 flags (METRICS_RANK_FLAG_*), 6 7 8
    resident store slots of the three inputs (-1: host), 9 10 11 the dtype
    words of the scores, the relevance and the weights (float32; read for
    core/device_write.mojo DEVICE_ARRAY_BIT alone: lent on the device)
  floats (METRICS_RANK_FLOATS): 0 the log base (RK_DCG)
THE CODES (RK_BRIER, RK_D2_*, RK_HINGE): in [0, 2) for the one-column and
binary forms, else in [0, k). A caller whose encoder guarantees that (the
Python door's) sets METRICS_RANK_FLAG_CODES_ADMITTED; any other caller passes
host codes and the entry checks their range once, before the program.
THE VALUES: the decision values (RK_HINGE), the scores and the relevance
(RK_DCG .. RK_RANKLOSS) are finite; weights finite, nonnegative, of positive
total. The Python door admitted them and sets METRICS_RANK_FLAG_VALUES_ADMITTED;
an outside caller passes host buffers and the entry scans them once, in
parallel, before the program (the probabilities are checked by the program).
THE RESULT: the result word is 0, or 1 when the D^2 score is undefined (fewer
than two samples: the score is NaN; the door warns); the score holds the
answer. A refusal is the native error sink's text, the public words.
"""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_resolve import (
    native_resolve_word, native_resolve_check, NATIVE_FAMILY_METRICS_RANKING, NATIVE_RESOLVE_UNKNOWN,
)
from core.admitted_ids import admitted_codes_in_range
from core.admitted_values import admitted_values_finite, admitted_weights_word, admitted_weights_refuse
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.arena_prog_run import MetricRoute
from metrics.metrics_exp_rank_run import (
    rank_request_run, RK_PROGRAMS, RK_BRIER, RK_D2_LOG, RK_D2_BRIER, RK_HINGE, RK_DCG, RK_NDCG, RK_COVERAGE,
    RK_LRAP, PROBA_UNSUMMED_WORDS,
)
from metrics.metric_lent import MetricLent, metric_check_weights
from metrics.metric_side_run import side_all_finite

comptime METRICS_RANK_ABI = "mojolearn.metrics.ranking.v1"
comptime METRICS_RANK_OPERATION_COUNT = RK_PROGRAMS
#: Bit 20 of the operation word: the caller admitted the request.
comptime METRICS_RANK_OP_ADMITTED = 1048576
comptime METRICS_RANK_ADDRESSES = 5
comptime METRICS_RANK_INTS = 12
comptime METRICS_RANK_FLOATS = 1
comptime METRICS_RANK_FLAG_RANGES = 4
comptime METRICS_RANK_FLAG_OUTPUT_RANGES = 8
comptime METRICS_RANK_FLAG_STORE = 16
#: The caller's encoder guarantees the codes' range: the entry does not scan them.
comptime METRICS_RANK_FLAG_CODES_ADMITTED = 32
#: The caller admitted the float values (finite inputs, valid weights): the entry does not scan them.
comptime METRICS_RANK_FLAG_VALUES_ADMITTED = 64
#: The result word of an undefined D^2 score (fewer than two samples).
comptime METRICS_RANK_UNDEFINED = 1

#: The operation list a later tool reads to generate adapters.
comptime METRICS_RANK_OPERATIONS = "0 brier_score_loss -;1 d2_log_loss_score -;2 d2_brier_score -;3 hinge_loss -;4 dcg_score log_base;5 ndcg_score -;6 coverage_error -;7 label_ranking_average_precision_score -;8 label_ranking_loss -"


def _finite(route: MetricRoute, address: Int, count: Int) raises -> Bool:
    """`admitted_values_finite` of host values, or the store's scan of values lent on the device."""
    return side_all_finite(route, address, count) if address < 0 else admitted_values_finite(address, count)


def _rank_caller(program: Int) -> String:
    """The public name a ranking metric's refusals carry (bindings/metrics_exp_rank_door.mojo's `caller`)."""
    if program == RK_DCG:
        return "dcg_score"
    if program == RK_NDCG:
        return "ndcg_score"
    if program == RK_COVERAGE:
        return "coverage_error"
    if program == RK_LRAP:
        return "label_ranking_average_precision_score"
    return "label_ranking_loss"


def metrics_rank_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != METRICS_RANK_ADDRESSES or np != METRICS_RANK_INTS or nf != METRICS_RANK_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: metrics ranking entry: the request layout differs")
        var admitted = operation >= METRICS_RANK_OP_ADMITTED
        var program = operation - METRICS_RANK_OP_ADMITTED if admitted else operation
        if program < 0 or program >= METRICS_RANK_OPERATION_COUNT:
            raise Error("RuntimeError: unknown ranking metric " + String(program))
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var n = q[unsafe_offset=0]
        var k = q[unsafe_offset=1]
        var form = q[unsafe_offset=2]
        var option = q[unsafe_offset=3]
        var flags = q[unsafe_offset=5]
        var proba = program == RK_BRIER or program == RK_D2_LOG or program == RK_D2_BRIER
        var zero_codes = program == RK_HINGE and option != 0
        if n < 0 or k < 0 or not a[unsafe_offset=3] or not a[unsafe_offset=4]:
            raise Error("RuntimeError: metrics ranking entry: the request layout differs")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        # lane P3-F1: an outside caller of the five ranking metrics whose values are not admitted (the C function
        # call) gets the door's refusals in the door's order and words (bindings/metrics_exp_rank_door.mojo
        # `_relevance`, `mx_scores`, `_ndcg`, `mx_weights`, `_dcg_base`): y_true finite, y_score finite, ndcg's
        # document count, the weights, dcg's base. The door (admitted, values admitted) runs none of it.
        var ranking_outside = (not admitted and program >= RK_DCG
                               and (flags & METRICS_RANK_FLAG_VALUES_ADMITTED) == 0)
        var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=4])[unsafe_offset=0]
        var route = MetricRoute(call, (flags & METRICS_RANK_FLAG_RANGES) != 0,
                                (flags & METRICS_RANK_FLAG_OUTPUT_RANGES) != 0, (flags & METRICS_RANK_FLAG_STORE) != 0)
        # lane w891: the inputs lent on the device (the five ranking metrics'), each read from its slot
        var lent = MetricLent()
        var s = lent.side(a[unsafe_offset=0], q[unsafe_offset=9], n * k)
        var y = lent.side(a[unsafe_offset=1], q[unsafe_offset=10], n * k)
        var weights = lent.side(a[unsafe_offset=2], q[unsafe_offset=11], n)
        if ranking_outside:
            if q[unsafe_offset=6] >= 0 or q[unsafe_offset=7] >= 0 or q[unsafe_offset=8] >= 0 or (n > 0 and (not a[unsafe_offset=0] or not a[unsafe_offset=1])):
                raise Error("RuntimeError: metrics ranking entry: unadmitted values must be host buffers")
            var caller = _rank_caller(program)
            if not _finite(route, y, n * k):
                raise Error("ValueError: mojolearn " + caller + ": y_true must be finite")
            if not _finite(route, s, n * k):
                raise Error("ValueError: mojolearn " + caller + ": y_score must be finite")
            if program == RK_NDCG and k <= 1:
                raise Error("ValueError: Computing NDCG is only meaningful when there is more than 1 document. Got "
                            + String(k) + " instead.")
            if a[unsafe_offset=2] != 0:
                metric_check_weights(weights, n, caller)
            if program == RK_DCG:
                if not f[unsafe_offset=0] > 0.0:
                    raise Error("ValueError: math domain error")
                if f[unsafe_offset=0] == 1.0:
                    raise Error("ZeroDivisionError: float division by zero")
            flags |= METRICS_RANK_FLAG_VALUES_ADMITTED  # scanned above: not again below
        elif not admitted:
            # The door's scalar refusals and answers, in its order and words.
            if (program == RK_D2_LOG or program == RK_D2_BRIER) and n < 2:
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=3])[] = bitcast[DType.float64](
                    UInt64(0x7FF8000000000000))
                MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = METRICS_RANK_UNDEFINED
                return 0
            if program == RK_NDCG and k <= 1:
                raise Error("ValueError: Computing NDCG is only meaningful when there is more than 1 document. Got "
                            + String(k) + " instead.")
            if program == RK_DCG:
                if not f[unsafe_offset=0] > 0.0:
                    raise Error("ValueError: math domain error")
                if f[unsafe_offset=0] == 1.0:
                    raise Error("ZeroDivisionError: float division by zero")
        if (proba or (program == RK_HINGE and not zero_codes)) and (flags & METRICS_RANK_FLAG_CODES_ADMITTED) == 0:
            # An outside caller's codes: a host buffer, range-checked once here
            # (the door's encoders guarantee the range and set the flag).
            if q[unsafe_offset=7] >= 0 or (n > 0 and not a[unsafe_offset=1]):
                raise Error("RuntimeError: metrics ranking entry: unadmitted codes must be a host buffer")
            var hi = 2 if ((proba and form != 0) or (program == RK_HINGE and form == 0)) else k
            if not admitted_codes_in_range(a[unsafe_offset=1], n, 0, hi):
                raise Error("ValueError: metrics ranking entry: a label code lies outside [0, " + String(hi) + ")")
        if (flags & METRICS_RANK_FLAG_VALUES_ADMITTED) == 0:
            # An outside caller's values: host buffers, scanned once here, in
            # parallel (the door admitted them at UNPACK and sets the flag).
            var scored = program == RK_HINGE or program >= RK_DCG
            if (scored and (q[unsafe_offset=6] >= 0 or (n > 0 and not a[unsafe_offset=0]))) or (program >= RK_DCG and q[unsafe_offset=7] >= 0) or q[unsafe_offset=8] >= 0:
                raise Error("RuntimeError: metrics ranking entry: unadmitted values must be host buffers")
            if scored and not admitted_values_finite(a[unsafe_offset=0], n * k):
                raise Error("ValueError: metrics ranking entry: the scores must be finite")
            if program >= RK_DCG and not admitted_values_finite(a[unsafe_offset=1], n * k):
                raise Error("ValueError: metrics ranking entry: y_true must be finite")
            if a[unsafe_offset=2] != 0:
                admitted_weights_refuse(admitted_weights_word(a[unsafe_offset=2], n), "metrics ranking entry")
        # Weights are present when given as a host buffer OR as a resident
        # slot (whose address word the UNPACK leaves 0; 1 stands in for it).
        var has_w = a[unsafe_offset=2] != 0 or q[unsafe_offset=8] >= 0
        var w = weights if a[unsafe_offset=2] != 0 else (1 if has_w else 0)
        # The resident slots, in the program's buffer-input order: empty (no
        # allocation) unless one is given.
        var slots = List[Int]()
        if q[unsafe_offset=6] >= 0 or (not zero_codes and q[unsafe_offset=7] >= 0) or (has_w and q[unsafe_offset=8] >= 0):
            slots = List[Int](capacity=3)
            slots.append(q[unsafe_offset=6])
            if not zero_codes:
                slots.append(q[unsafe_offset=7])
            if has_w:
                slots.append(q[unsafe_offset=8])
        var unsummed = rank_request_run(route.with_kept(lent.kept), program, s, y, w, n, k, form, option,
                                        q[unsafe_offset=4], f[unsafe_offset=0], slots, a[unsafe_offset=3])
        _ = lent^  # its slots and kept words were the run's
        if unsummed:
            raise Error(PROBA_UNSUMMED_WORDS)  # (this entry answers a number alone: it has no channel to warn on)
        _ = call
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def metrics_rank_resolve(abi: Int, family: Int, mode: Int, vendor: Int, operations: Int,
                         image_vendor: Int) -> Int:
    """The family's row of an image's exported C resolver (core/native_resolve.mojo):
    `metrics_rank_entry_v1` as a pointer word for NATIVE_FAMILY_METRICS_RANKING
    at this image's tier and `image_vendor`, a refusal word for that family
    otherwise, NATIVE_RESOLVE_UNKNOWN for another family."""
    if family != NATIVE_FAMILY_METRICS_RANKING:
        return NATIVE_RESOLVE_UNKNOWN
    var admitted = native_resolve_check(abi, mode, vendor, operations, Int(GLOBAL_NUMERIC_MODE), image_vendor,
                                        METRICS_RANK_OPERATION_COUNT)
    if admitted != 1:
        return admitted
    return native_resolve_word(metrics_rank_entry_v1)
