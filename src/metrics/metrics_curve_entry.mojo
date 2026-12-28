# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The curve metrics' function entry: one Python-free `NativeDescriptorCall`
(docs/plans/PYTHON_OUT_OF_CORE.md, "Functions, models and training"; lane
typed-core-L8, wave 4c, after core/metrics_rank_entry.mojo).

auc, average_precision_score (binary, micro, one-vs-rest) and
top_k_accuracy_score build and run their program here
(bindings/metrics_exp_curve_run.mojo `curve_request_run`); roc_curve,
det_curve and ranking_report too (`curve_sized_run`, wave 4d). The Python adapter
(bindings/metrics_exp_curve_door.mojo) is UNPACK (argument refusals, the
values, classes, flags and codes on the host or the device, the weights,
top-k's binary threshold) -> `entry_ref_call` -> PACK (the float, the
per-class Array, auc's and the fold's refusals in their Python words).

SIZED OUTPUTS (CV_ROC, CV_DET, CV_REPORT; the rule for every output whose
length is known only after the run): the caller passes each output buffer at
its upper bound (here n + 1 binary64, the old door's arena row), the entry
writes the first `count` items and returns `count` in the counts word(s);
the caller's PACK keeps the first `count` items without a second copy (the
Python door cuts its array.array store in place and wraps it).

THE OPERATION WORD: the program (`CV_*`, 0 .. METRICS_CURVE_OPERATION_COUNT -
1), plus `METRICS_CURVE_OP_ADMITTED` when the caller's UNPACK already refused
auc's point count and top-k's k; an outside caller leaves it clear and they
are refused here, before any program.

THE REQUEST (all words borrowed until return; the caller keeps the buffers):
  addresses (METRICS_CURVE_ADDRESSES):
    0 the first input: auc's x (n float64), or the scores (n, or n x k float32)
    1 the second input: auc's y (n float64), or the positive flags or class
      codes (n int32)
    2 sample weights, n float32 (0: none, unless its slot word is a slot)
    3 the score out: one binary64
    4 CV_AP_OVR with average None: the k per-class binary64 scores out (else 0);
      CV_ROC / CV_DET / CV_REPORT: the counts out, Int words (the curve's
      length; CV_REPORT the ROC and the PR lengths, 0 without curves)
    5 the x_metrics program entry: the address of a `NativeDescriptorCall`
    6 .. 11 CV_ROC / CV_DET / CV_REPORT with curves: six output buffers, each
      n + 1 binary64 (the first curve's three rows; CV_REPORT's PR curve in
      9 .. 11; else 0). CV_ROC / CV_DET / CV_REPORT's score out (3) holds two
      binary64: the negative and positive totals F, T, or roc_auc and the
      average precision
  ints (METRICS_CURVE_INTS):
    0 n, 1 k (score columns or classes), 2 the form (CV_AUC: 1 the two inputs
    are caller buffers read in place, 0 copied into program words; CV_AP_OVR:
    0 average None, 1 macro, 2 weighted; CV_TOP_K: 1 binary; CV_ROC / CV_DET:
    1 drop_intermediate; CV_REPORT: 1 include the curves), 3 top-k's k,
    4 top-k's normalize, 5 flags (METRICS_CURVE_FLAG_*), 6 7 8 resident store
    slots of the three inputs (-1: host). CV_AUC from an outside caller: 3 and 4
    are the dtype words of x and y (read for core/device_write.mojo
    DEVICE_ARRAY_BIT alone: lent on the device; an admitted caller's are 0)
  floats (METRICS_CURVE_FLOATS): 0 top-k's binary threshold (binary, k = 1;
    an outside caller's is computed here from its host scores)
THE CODES (CV_AP_*, CV_TOP_K): flags in [0, 2); codes in [0, k) (CV_TOP_K
binary: [0, 2)). A caller whose encoder guarantees that (the Python door's)
sets METRICS_CURVE_FLAG_CODES_ADMITTED; any other caller passes host codes
and the entry checks their range once, before the program.
THE VALUES (CV_AP_*, CV_TOP_K where the scores are read): the scores are
finite; weights finite, nonnegative, of positive total. The Python door
admitted them and sets METRICS_CURVE_FLAG_VALUES_ADMITTED; an outside caller
passes host buffers and the entry scans them once, in parallel, before the
program (auc's x and y are not scanned: the door does not).
THE RESULT: the result word is 0, CV_RESULT_NOT_MONOTONIC (auc: x is neither
increasing nor decreasing) or CV_RESULT_ZERO_DIVISION (an average precision's
fold divides by zero); the score or the per-class scores hold the answer.
CV_ROC / CV_DET: 0, or CV_RESULT_ZERO_CLASS (a zero total: no curve, count 0).
CV_REPORT: the CV_REPORT_* bits (ROC one class, the AP fold's zero division,
no positive class).
"""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_resolve import (
    native_resolve_word, native_resolve_check, NATIVE_FAMILY_METRICS_CURVES, NATIVE_RESOLVE_UNKNOWN,
)
from core.admitted_ids import admitted_codes_in_range
from core.admitted_values import admitted_values_finite, admitted_weights_word, admitted_weights_refuse
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.arena_prog_run import MetricRoute
from core.device_lent import lent_home
from core.device_write import on_device
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from metrics.metric_lent import CurveLent, MetricLent
from metrics.metrics_exp_curve_run import (
    curve_request_run, curve_sized_run, top_k_threshold, top_k_reads_scores, CV_PROGRAMS, CV_AUC, CV_AP_BINARY,
    CV_AP_OVR, CV_TOP_K, CV_ROC, CV_DET, CV_REPORT, CV_RESULT_NOT_MONOTONIC,
)

comptime METRICS_CURVE_ABI = "mojolearn.metrics.curves.v1"
comptime METRICS_CURVE_OPERATION_COUNT = CV_PROGRAMS
#: Bit 20 of the operation word: the caller admitted the request.
comptime METRICS_CURVE_OP_ADMITTED = 1048576
comptime METRICS_CURVE_ADDRESSES = 12
comptime METRICS_CURVE_INTS = 9
comptime METRICS_CURVE_FLOATS = 1
comptime METRICS_CURVE_FLAG_RANGES = 4
comptime METRICS_CURVE_FLAG_OUTPUT_RANGES = 8
comptime METRICS_CURVE_FLAG_STORE = 16
#: The caller's encoder guarantees the codes' range: the entry does not scan them.
comptime METRICS_CURVE_FLAG_CODES_ADMITTED = 32
#: The caller admitted the float values (finite scores, valid weights): the entry does not scan them.
comptime METRICS_CURVE_FLAG_VALUES_ADMITTED = 64

#: The operation list a later tool reads to generate adapters.
comptime METRICS_CURVE_OPERATIONS = "0 auc -;1 average_precision_score -;2 average_precision_score -;3 average_precision_score -;4 top_k_accuracy_score threshold;5 roc_curve -;6 det_curve -;7 ranking_report -"


def _float_list_text(at: Int, n: Int) -> String:
    """`str(list_of_floats)` of n binary64 words, as this core formats a float64 (refusals only; lane P3-F1)."""
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)
    var text = String("[")
    for i in range(n):  # small-loop(auc's x, refusal only)
        text += (", " if i > 0 else "") + String(src[unsafe_offset=i])
    return text + "]"


def metrics_curve_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != METRICS_CURVE_ADDRESSES or np != METRICS_CURVE_INTS or nf != METRICS_CURVE_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: metrics curve entry: the request layout differs")
        var admitted = operation >= METRICS_CURVE_OP_ADMITTED
        var program = operation - METRICS_CURVE_OP_ADMITTED if admitted else operation
        if program < 0 or program >= METRICS_CURVE_OPERATION_COUNT:
            raise Error("RuntimeError: unknown curve metric " + String(program))
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var n = q[unsafe_offset=0]
        var k = q[unsafe_offset=1]
        var form = q[unsafe_offset=2]
        var topk = q[unsafe_offset=3]
        var flags = q[unsafe_offset=5]
        var sized = program == CV_ROC or program == CV_DET or program == CV_REPORT
        var outputs = sized and (program != CV_REPORT or form != 0)
        if (n < 0 or k < 0 or not a[unsafe_offset=3] or not a[unsafe_offset=5]
                or (program == CV_AP_OVR and form == 0 and not a[unsafe_offset=4]) or (sized and not a[unsafe_offset=4])
                or (outputs and (not a[unsafe_offset=6] or not a[unsafe_offset=7] or not a[unsafe_offset=8]))
                or (outputs and program == CV_REPORT and (not a[unsafe_offset=9] or not a[unsafe_offset=10] or not a[unsafe_offset=11]))):
            raise Error("RuntimeError: metrics curve entry: the request layout differs")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        var threshold = Float32(f[unsafe_offset=0])
        if program == CV_AUC and not admitted and k > 1:
            # auc of a 2-D x and y (lane parity-main G01): origin/main's door flattened them (`_auc_f64` /
            # `flatten_mo`, bindings/metrics_exp_curve_door.mojo:166); the C call lends them row-major with their
            # columns in ints[1] (metrics.json "[n] or [n,c]"), so the n * k points are the flattened ones. Once.
            n = n * k
            k = 1
        if not admitted:
            # The door's refusals, in its words.
            if program == CV_AUC:
                if n < 2:
                    raise Error("ValueError: At least 2 points are needed to compute area under curve, but x.shape = ("
                                + String(n) + ",)")
                if form == 0 and (not a[unsafe_offset=0] or not a[unsafe_offset=1]):
                    raise Error("RuntimeError: metrics curve entry: auc's values must be host buffers")
            if program == CV_TOP_K:
                if topk < 1:
                    raise Error("ValueError: k must be a positive integer")
                if form != 0 and topk == 1:
                    # the door's host read of the scores (an outside caller's are a host buffer)
                    if q[unsafe_offset=6] >= 0 or (n > 0 and not a[unsafe_offset=0]):
                        raise Error("RuntimeError: metrics curve entry: binary top-k scores must be a host buffer")
                    threshold = top_k_threshold(a[unsafe_offset=0], n)
            if sized and n <= 0:
                raise Error("ValueError: mojolearn metrics: an empty curve has no thresholds")
        if program != CV_AUC and (flags & METRICS_CURVE_FLAG_CODES_ADMITTED) == 0:
            # An outside caller's flags or codes: a host buffer, range-checked
            # once here (the door's encoders guarantee the range and set the flag).
            if q[unsafe_offset=7] >= 0 or (n > 0 and not a[unsafe_offset=1]):
                raise Error("RuntimeError: metrics curve entry: unadmitted codes must be a host buffer")
            var hi = 2 if (program == CV_AP_BINARY or sized or (program == CV_TOP_K and form != 0)) else k
            if not admitted_codes_in_range(a[unsafe_offset=1], n, 0, hi):
                raise Error("ValueError: metrics curve entry: a label code lies outside [0, " + String(hi) + ")")
        if program != CV_AUC and (flags & METRICS_CURVE_FLAG_VALUES_ADMITTED) == 0:
            # An outside caller's values: host buffers, scanned once here, in
            # parallel (the door admitted them at UNPACK and sets the flag).
            var reads = program != CV_TOP_K or top_k_reads_scores(form != 0, topk)
            var one = program == CV_AP_BINARY or sized or (program == CV_TOP_K and form != 0)
            if (reads and (q[unsafe_offset=6] >= 0 or (n > 0 and not a[unsafe_offset=0]))) or q[unsafe_offset=8] >= 0:
                raise Error("RuntimeError: metrics curve entry: unadmitted values must be host buffers")
            if reads and not admitted_values_finite(a[unsafe_offset=0], n if one else n * k):
                raise Error("ValueError: metrics curve entry: y_score must be finite")
            if a[unsafe_offset=2] != 0:
                admitted_weights_refuse(admitted_weights_word(a[unsafe_offset=2], n), "metrics curve entry")
        var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=5])[unsafe_offset=0]
        var route = MetricRoute(call, (flags & METRICS_CURVE_FLAG_RANGES) != 0,
                                (flags & METRICS_CURVE_FLAG_OUTPUT_RANGES) != 0,
                                (flags & METRICS_CURVE_FLAG_STORE) != 0)
        # Weights are present when given as a host buffer OR as a resident
        # slot (whose address word the UNPACK leaves 0; 1 stands in for it).
        var has_w = program != CV_AUC and (a[unsafe_offset=2] != 0 or q[unsafe_offset=8] >= 0)
        var w = a[unsafe_offset=2] if a[unsafe_offset=2] != 0 else (1 if has_w else 0)
        # The resident slots, in the program's buffer-input order: empty (no
        # allocation) unless one is given. CV_AUC's program words and top-k's
        # unread scores are not buffer inputs.
        var first = (program != CV_AUC or form != 0) and (program != CV_TOP_K or top_k_reads_scores(form != 0, topk))
        var second = program != CV_AUC or form != 0
        var slots = List[Int]()
        if (first and q[unsafe_offset=6] >= 0) or (second and q[unsafe_offset=7] >= 0) or (has_w and q[unsafe_offset=8] >= 0):
            slots = List[Int](capacity=3)
            if first:
                slots.append(q[unsafe_offset=6])
            if second:
                slots.append(q[unsafe_offset=7])
            if has_w:
                slots.append(q[unsafe_offset=8])
        var word: Int
        # lane w911: an outside caller's x and y of auc lent on the device (ints 3 and 4 are their dtype words there), each
        # read from its slot as the 2n words the buffer form takes
        var lent = MetricLent()
        var first_at = a[unsafe_offset=0]
        var second_at = a[unsafe_offset=1]
        if program == CV_AUC and not admitted and on_device(q[unsafe_offset=3] | q[unsafe_offset=4]):
            first_at = lent.side(a[unsafe_offset=0], q[unsafe_offset=3], 2 * n)
            second_at = lent.side(a[unsafe_offset=1], q[unsafe_offset=4], 2 * n)
            form = 1
            route = route.with_kept(lent.kept)
        if sized:
            # the counts at a[4]; the six output addresses are words 6 .. 11 of the request
            var home = CurveLent(False)  # this entry's caller gives every row its buffer
            word = curve_sized_run(route, program, a[unsafe_offset=0], a[unsafe_offset=1], w, n, form, slots, a[unsafe_offset=3], a[unsafe_offset=4], aa + 6 * 8, home)
        else:
            var unheld = 0  # (this entry's caller warns by its own labels)
            word = curve_request_run(route, program, first_at, second_at, w, n, k, form, topk, q[unsafe_offset=4] != 0, threshold,
                                     slots, a[unsafe_offset=3], a[unsafe_offset=4], unheld)
        _ = lent^  # its slots and kept words were the run's
        if not admitted and program == CV_AUC and word == CV_RESULT_NOT_MONOTONIC:
            # An outside caller (the C function call, lane P3-F1) gets the door's refusal itself
            # (bindings/metrics_exp_curve_door.mojo `_auc`: x printed as Python prints the float list); the door,
            # admitted, raises it from the result word as before.
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                if on_device(q[unsafe_offset=3]):  # (refusal only: the lent x brought home to be printed)
                    var home = lent_home(a[unsafe_offset=0], 2 * n)
                    var text = _float_list_text(Int(home.unsafe_ptr()), n)
                    _ = len(home)  # read through its address above
                    raise Error("ValueError: x is neither increasing nor decreasing : " + text + ".")
            raise Error("ValueError: x is neither increasing nor decreasing : " + _float_list_text(a[unsafe_offset=0], n) + ".")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        _ = call
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def metrics_curve_resolve(abi: Int, family: Int, mode: Int, vendor: Int, operations: Int,
                          image_vendor: Int) -> Int:
    """The family's row of an image's exported C resolver (core/native_resolve.mojo):
    `metrics_curve_entry_v1` as a pointer word for NATIVE_FAMILY_METRICS_CURVES
    at this image's tier and `image_vendor`, a refusal word for that family
    otherwise, NATIVE_RESOLVE_UNKNOWN for another family."""
    if family != NATIVE_FAMILY_METRICS_CURVES:
        return NATIVE_RESOLVE_UNKNOWN
    var admitted = native_resolve_check(abi, mode, vendor, operations, Int(GLOBAL_NUMERIC_MODE), image_vendor,
                                        METRICS_CURVE_OPERATION_COUNT)
    if admitted != 1:
        return admitted
    return native_resolve_word(metrics_curve_entry_v1)
