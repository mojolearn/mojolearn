# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The classification metrics' function entry: one Python-free
`NativeDescriptorCall` for the family (docs/plans/PYTHON_OUT_OF_CORE.md,
"Functions, models and training"; lane typed-core-L8, wave 4b, after the
regression template core/metrics_reg_entry.mojo).

The public functions precision_recall_fscore_support, fbeta_score,
jaccard_score, balanced_accuracy_score, matthews_corrcoef,
multilabel_confusion_matrix, hamming_loss, zero_one_loss, cohen_kappa_score,
class_likelihood_ratios and classification_report build and run their program
here (bindings/mcls_classify_run.mojo `cls_request_run`). The Python adapter
(bindings/metrics_exp_cls_door.mojo) is UNPACK (argument refusals, the
classes, the chosen labels, the codes in their order, on the host or mapped on
the device) -> `entry_ref_call` -> PACK (warnings, the public values).

Two more operations (lane SC, wave 6) run the accuracy programs the
estimators' `score` ran in their doors, each moved whole (the same plan, the
same runner, the same result words; no value change):
  * METRICS_CLS_ACCURACY: accuracy_score's COUNT program
    (core/labels_accuracy_plan.mojo `label_accuracy_plan`, run by
    `metric_slots_run` on the route; was bindings/classical_labels_door.mojo
    `_accuracy_codes` / `_accuracy_run`, which the classifiers' score and the
    public accuracy reach). The head receives the program's 11 result words
    (as CLS_COUNT's: word 0 the weighted zero-total flag, words 8 and 9 the
    binary64 fraction); a weighted request whose weights total zero is
    refused here ("ZeroDivisionError: float division by zero", the door's
    words, after the run as before).
  * METRICS_CLS_ACCURACY_COPY: the accuracy of GaussianProcessClassifier
    and SVC `score` (core/gp_native_accuracy.mojo `GPCAccuracyProgram`: the
    same unweighted plan over its own arena copy of both code vectors and its
    own runner; was the run of bindings/gp_score_labels_boundary_door.mojo
    `gpc_score_result` and bindings/svc_score_boundary_door.mojo). The flag
    words METRICS_CLS_FLAG_RANGES / _OUTPUT_RANGES are its `run`'s
    `ranges` / `output_ranges` arguments (the GP door asked both, the SVC
    door its image's). Host codes only, no weights; head words 8 and 9: the
    binary64 fraction.
For both, `labels` = k = the label count; a code is in [-1, labels) (-1 or
any code outside the labels never matches). For both, address word 5 is
what the caller ALREADY BUILT (0: the entry builds it): METRICS_CLS_ACCURACY
the address of a `LabelAccuracyPlan` for (n, labels, weighted), the
COPY operation the address of a `GPCAccuracyProgram` (its codes are then
not read: words 0 and 1 may be 0). An in-image door builds them where its
old code did, so the plan's one refusal (the Int32 arena bound) keeps its
place before the image and the inputs are opened (audit ASC, wave 6).

THE OPERATION WORD: the program (`CLS_*` of bindings/mcls_classify_run.mojo,
or the two above; 0 .. METRICS_CLS_OPERATION_COUNT - 1), plus `METRICS_CLS_OP_ADMITTED` when the
caller's UNPACK already refused the label counts; an outside caller leaves the
bit clear and they are refused here, before the program is built.

THE REQUEST (all words borrowed until return; the caller keeps the buffers):
  addresses (METRICS_CLS_ADDRESSES):
    0 the true codes, n int32 (in the caller's label order; ignored where its
      slot word is a slot)
    1 the predicted codes, n int32
    2 sample weights, n float32 (0: none, unless its slot word is a slot)
    3 the head out: METRICS_CLS_HEAD_WORDS UInt32 words (the result slot's
      raw arena words; layout at `CLS_HEAD_WORDS`)
    4 the x_metrics program entry: the address of a `NativeDescriptorCall`
      (the caller resolved the image: its tier, vendor and route)
    5 6 7 8 the arrays out (0: not wanted): CLS_PRFS / CLS_REPORT precision,
      recall, F (k binary64 each) and support (k binary64 weighted, else
      int64); CLS_JACCARD the per-label scores (5); CLS_MLCM the k x 2 x 2
      matrix (5: 4k binary64 weighted, else int64)
  ints (METRICS_CLS_INTS):
    0 n, 1 the codes' label count, 2 k (the reported labels), 3 AVG, 4 ZD,
    5 FMODE, 6 kappa's weighting (0 none, 1 linear, 2 quadratic),
    7 flags (METRICS_CLS_FLAG_*), 8 9 10 resident store slots of the true
    codes, the predicted codes and the weights (-1: host)
THE CODES: in [0, ints 1) for the sums programs; in [-1, k) for CLS_KAPPA and
CLS_CLR (-1: a label outside the chosen ones). A caller whose encoder already
guarantees that (the Python door's) sets METRICS_CLS_FLAG_CODES_ADMITTED; any
other caller passes host codes, and the entry checks their range once, before
the program is built (a resident code slot without the flag is refused).
  floats (METRICS_CLS_FLOATS): 0 beta^2 (FMODE 2)
THE VALUES: weights finite, nonnegative, of positive total. The Python door
admitted them (mx_weights) and sets METRICS_CLS_FLAG_VALUES_ADMITTED; an
outside caller passes host weights and the entry scans them once, in
parallel, before the program.
THE RESULT: the result word is 0; the head and the arrays hold the answer.
A refusal is the native error sink's text, the public words.
"""
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef, entry_ref_call
from core.native_resolve import (
    native_resolve_word, native_resolve_check, NATIVE_FAMILY_METRICS_CLASSIFICATION, NATIVE_RESOLVE_UNKNOWN,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.admitted_ids import admitted_codes_in_range
from core.admitted_values import admitted_weights_word, admitted_weights_refuse
from core.arena_prog_run import MetricRoute, metric_slots_run_words
from metrics.mcls_classify_run import (
    cls_request_run, CLS_PROGRAMS, CLS_HEAD_WORDS, CLS_CLR, CLS_KAPPA,
)
from core.labels_accuracy_plan import LabelAccuracyPlan, label_accuracy_plan
from gaussian_process.gp_native_accuracy import GPCAccuracyProgram

comptime METRICS_CLS_ABI = "mojolearn.metrics.classification.v1"
# The operation codes are fixed words, never derived from CLS_PROGRAMS: a CLS
# program appended later takes 11, never 9 or 10 (audit ASC, wave 6; the
# assert in `metrics_cls_entry_v1` stops a build that would reuse them).
#: accuracy_score's COUNT program (the classifiers' score; lane SC, wave 6).
comptime METRICS_CLS_ACCURACY = 9
#: The accuracy over its own arena copy (GaussianProcessClassifier and SVC
#: score; lane SC, wave 6).
comptime METRICS_CLS_ACCURACY_COPY = 10
comptime METRICS_CLS_OPERATION_COUNT = 11
#: The accuracy head: the COUNT program's 11 result words.
comptime METRICS_CLS_ACCURACY_WORDS = 11
#: Bit 20 of the operation word: the caller admitted the label counts.
comptime METRICS_CLS_OP_ADMITTED = 1048576
comptime METRICS_CLS_ADDRESSES = 9
comptime METRICS_CLS_INTS = 11
comptime METRICS_CLS_FLOATS = 1
comptime METRICS_CLS_HEAD_WORDS = CLS_HEAD_WORDS
comptime METRICS_CLS_FLAG_RANGES = 4
comptime METRICS_CLS_FLAG_OUTPUT_RANGES = 8
comptime METRICS_CLS_FLAG_STORE = 16
#: The caller's encoder guarantees the codes' range: the entry does not scan them.
comptime METRICS_CLS_FLAG_CODES_ADMITTED = 32
#: The caller admitted the weights: the entry does not scan them.
comptime METRICS_CLS_FLAG_VALUES_ADMITTED = 64

#: The operation list a later tool reads to generate adapters (one row per
#: operation: code, the public names it answers, the float word's parameter).
comptime METRICS_CLS_OPERATIONS = "0 precision_recall_fscore_support,fbeta_score beta2;1 jaccard_score -;2 balanced_accuracy_score -;3 matthews_corrcoef -;4 multilabel_confusion_matrix -;5 hamming_loss,zero_one_loss -;6 cohen_kappa_score -;7 class_likelihood_ratios -;8 classification_report -;9 accuracy_score -;10 accuracy_score_copy -"


def _accuracy_request_run(route: MetricRoute, plan: LabelAccuracyPlan, n: Int, t: Int, p: Int, w: Int,
                          slots: List[Int], head: Int) raises:
    """accuracy_score's COUNT program over two int32 code vectors (`n` words
    each; a code outside [0, labels) never matches) and the optional float32
    weights `w` (0: none; 1 stands in for a resident slot), moved whole from
    bindings/classical_labels_door.mojo `_accuracy_codes`: the plan
    `label_accuracy_plan(n, labels, w != 0)` (`plan`: the caller's or the
    entry's, built once), the same inputs in the same order (true,
    predicted, weights) run by `metric_slots_run` on `route` with the same
    resident slots (`slots`, empty: host inputs), then the 11 result words to
    `head` and the door's zero-total refusal (weighted only), read from the
    same word."""
    var weighted = w != 0
    var inputs = 3 if weighted else 2
    # The input words on the stack (lane R1-FUN, wave 7: two Lists per call
    # before; the old door's run took the UNPACK's own Lists).
    var addresses: Array[Int, 3] = [t, p, w]
    var sizes: Array[Int, 3] = [n, n, n]
    var arena = metric_slots_run_words(route, plan.program, Int(addresses.unsafe_ptr()), Int(sizes.unsafe_ptr()),
                                       inputs, slots)
    _ = addresses
    _ = sizes
    unsafe_memcpy(dest=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=head),
                  src=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=arena.base() + 4 * plan.result_offset),
                  count=METRICS_CLS_ACCURACY_WORDS)
    var zero_total = weighted and arena.i32(plan.result_offset) != 0
    _ = arena^
    _ = plan
    if zero_total:
        raise Error("ZeroDivisionError: float division by zero")


def metrics_cls_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    comptime assert CLS_PROGRAMS == METRICS_CLS_ACCURACY, "a new CLS program takes operation code 11 or later"
    try:
        if (na != METRICS_CLS_ADDRESSES or np != METRICS_CLS_INTS or nf != METRICS_CLS_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: metrics classification entry: the request layout differs")
        var admitted = operation >= METRICS_CLS_OP_ADMITTED
        var program = operation - METRICS_CLS_OP_ADMITTED if admitted else operation
        if program < 0 or program >= METRICS_CLS_OPERATION_COUNT:
            raise Error("RuntimeError: unknown classification metric " + String(program))
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var n = q[unsafe_offset=0]
        var labels = q[unsafe_offset=1]
        var k = q[unsafe_offset=2]
        var flags = q[unsafe_offset=7]
        if n < 0 or labels < 0 or k < 0 or not a[unsafe_offset=3] or not a[unsafe_offset=4]:
            raise Error("RuntimeError: metrics classification entry: the request layout differs")
        if not admitted:
            # The door's label-count refusals, in its words (its UNPACK runs
            # them before any input is opened; kappa_stages repeats 4096).
            if (program == CLS_KAPPA or program == CLS_CLR) and k > 4096:
                raise Error("ValueError: mojolearn metrics: at most 4096 labels in a confusion matrix")
            if program == CLS_CLR and k != 2:
                raise Error("ValueError: class_likelihood_ratios needs a 2 x 2 confusion matrix")
            if program != CLS_KAPPA and program != CLS_CLR and k > labels:
                raise Error("RuntimeError: metrics classification entry: more reported labels than codes")
        if (flags & METRICS_CLS_FLAG_CODES_ADMITTED) == 0:
            # An outside caller's codes: host buffers, range-checked once here
            # (the door's encoders guarantee the range and set the flag).
            if q[unsafe_offset=8] >= 0 or q[unsafe_offset=9] >= 0 or (n > 0 and (not a[unsafe_offset=0] or not a[unsafe_offset=1])):
                raise Error("RuntimeError: metrics classification entry: unadmitted codes must be host buffers")
            var signed = (program == CLS_KAPPA or program == CLS_CLR or program == METRICS_CLS_ACCURACY
                          or program == METRICS_CLS_ACCURACY_COPY)
            var lo = -1 if signed else 0
            var hi = k if (program == CLS_KAPPA or program == CLS_CLR) else labels
            if not admitted_codes_in_range(a[unsafe_offset=0], n, lo, hi) or not admitted_codes_in_range(a[unsafe_offset=1], n, lo, hi):
                raise Error("ValueError: metrics classification entry: a label code lies outside ["
                            + String(lo) + ", " + String(hi) + ")")
        if (flags & METRICS_CLS_FLAG_VALUES_ADMITTED) == 0:
            # An outside caller's weights: a host buffer, scanned once here, in
            # parallel (the door admitted them and sets the flag).
            if q[unsafe_offset=10] >= 0:
                raise Error("RuntimeError: metrics classification entry: unadmitted weights must be a host buffer")
            if a[unsafe_offset=2] != 0:
                admitted_weights_refuse(admitted_weights_word(a[unsafe_offset=2], n), "metrics classification entry")
        var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=4])[unsafe_offset=0]
        if program == METRICS_CLS_ACCURACY_COPY:
            # The GaussianProcessClassifier / SVC score run, moved whole from
            # their doors: its own arena copy of both code vectors and its
            # runner (`ranges` / `output_ranges` the caller's words; the
            # image's capabilities decide as before), unweighted, host codes.
            if a[unsafe_offset=2] != 0 or q[unsafe_offset=8] >= 0 or q[unsafe_offset=9] >= 0 or q[unsafe_offset=10] >= 0 or (
                    a[unsafe_offset=5] == 0 and n > 0 and (not a[unsafe_offset=0] or not a[unsafe_offset=1])):
                raise Error("RuntimeError: metrics classification entry: the copied accuracy takes host codes and no weights")
            var fraction = Float64(0.0)
            if a[unsafe_offset=5] != 0:
                # the caller's program, built where its door built it (word 5)
                fraction = MutPointer[GPCAccuracyProgram, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=5])[].run(
                    call, (flags & METRICS_CLS_FLAG_RANGES) != 0, (flags & METRICS_CLS_FLAG_OUTPUT_RANGES) != 0)
            else:
                var copied = GPCAccuracyProgram(n, labels, a[unsafe_offset=0], a[unsafe_offset=1])
                fraction = copied.run(call, (flags & METRICS_CLS_FLAG_RANGES) != 0,
                                      (flags & METRICS_CLS_FLAG_OUTPUT_RANGES) != 0)
                _ = copied^
            # the binary64 as two 4-byte words, low first (the head is UInt32 words)
            var bits = bitcast[DType.uint64](fraction)
            var head = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=3])
            head[unsafe_offset=8] = UInt32(bits & 0xFFFFFFFF)
            head[unsafe_offset=9] = UInt32(bits >> 32)
            _ = call
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
            return 0
        var route = MetricRoute(call, (flags & METRICS_CLS_FLAG_RANGES) != 0,
                                (flags & METRICS_CLS_FLAG_OUTPUT_RANGES) != 0, (flags & METRICS_CLS_FLAG_STORE) != 0)
        # Weights are present when given as a host buffer OR as a resident
        # slot (whose address word the UNPACK leaves 0: the run reads the
        # slot, never the address; 1 stands in for it below).
        var has_w = a[unsafe_offset=2] != 0 or q[unsafe_offset=10] >= 0
        var w = a[unsafe_offset=2] if a[unsafe_offset=2] != 0 else (1 if has_w else 0)
        # The resident slots: empty (no allocation) unless one is given.
        var inputs = 3 if has_w else 2
        var slots = List[Int]()
        if q[unsafe_offset=8] >= 0 or q[unsafe_offset=9] >= 0 or (inputs == 3 and q[unsafe_offset=10] >= 0):
            slots = List[Int](capacity=inputs)
            for i in range(inputs):  # driver-loop: over the program's buffer inputs
                slots.append(q[unsafe_offset=8 + i])
        if program == METRICS_CLS_ACCURACY:
            if a[unsafe_offset=5] != 0:
                # the caller's plan for (n, labels, weighted), built where its door built it (word 5)
                _accuracy_request_run(route, MutPointer[LabelAccuracyPlan, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=5])[],
                                      n, a[unsafe_offset=0], a[unsafe_offset=1], w, slots, a[unsafe_offset=3])
            else:
                var plan = label_accuracy_plan(n, labels, has_w)
                _accuracy_request_run(route, plan, n, a[unsafe_offset=0], a[unsafe_offset=1], w, slots, a[unsafe_offset=3])
                _ = plan^
        else:
            cls_request_run(route, program, a[unsafe_offset=0], a[unsafe_offset=1], w, n, labels, k, q[unsafe_offset=3], q[unsafe_offset=4], q[unsafe_offset=5], f[unsafe_offset=0], q[unsafe_offset=6], slots,
                            a[unsafe_offset=3], a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8])
        _ = call
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def metrics_cls_accuracy_copy(call: NativeDescriptorCall, n: Int, classes: Int, truth: Int, prediction: Int,
                              ranges: Bool, output_ranges: Bool, built: Int) raises -> Float64:
    """One METRICS_CLS_ACCURACY_COPY request through this entry (the typed
    call of the GaussianProcessClassifier and SVC score doors, made with the
    GIL released): `n` int32 true and predicted codes at the host addresses
    (the caller keeps them alive), `classes` labels, the image's program
    entry `call`. The codes are the caller's encoder's (admitted). `built`:
    the address of the `GPCAccuracyProgram` the caller already built over
    its codes (address word 5; `truth` / `prediction` are then not read), or
    0 (the entry builds it). Answers the fraction (head words 8 and 9)."""
    var words = METRICS_CLS_FLAG_CODES_ADMITTED | METRICS_CLS_FLAG_VALUES_ADMITTED
    if ranges:
        words |= METRICS_CLS_FLAG_RANGES
    if output_ranges:
        words |= METRICS_CLS_FLAG_OUTPUT_RANGES
    var head = Array[UInt32, METRICS_CLS_HEAD_WORDS](fill=UInt32(0))
    var program = call
    var a: Array[Int, METRICS_CLS_ADDRESSES] = [
        truth, prediction, 0, Int(head.unsafe_ptr()), Int(MutPointer(to=program)), built, 0, 0, 0,
    ]
    var q: Array[Int, METRICS_CLS_INTS] = [n, classes, classes, 0, 0, 0, 0, words, -1, -1, -1]
    var f: Array[Float64, METRICS_CLS_FLOATS] = [0.0]
    _ = entry_ref_call(EntryRef(metrics_cls_entry_v1, 0), METRICS_CLS_ACCURACY_COPY + METRICS_CLS_OP_ADMITTED,
                       Int(a.unsafe_ptr()), METRICS_CLS_ADDRESSES, Int(q.unsafe_ptr()), METRICS_CLS_INTS,
                       Int(f.unsafe_ptr()), METRICS_CLS_FLOATS)
    # The request words are addresses, not owners: keep them past the call.
    _ = a
    _ = q
    _ = f
    _ = program
    return bitcast[DType.float64](UInt64(head[8]) | (UInt64(head[9]) << 32))


def metrics_cls_resolve(abi: Int, family: Int, mode: Int, vendor: Int, operations: Int, image_vendor: Int) -> Int:
    """The family's row of an image's exported C resolver (core/native_resolve.mojo):
    `metrics_cls_entry_v1` as a pointer word for NATIVE_FAMILY_METRICS_CLASSIFICATION
    at this image's tier and `image_vendor`, a refusal word for that family
    otherwise, NATIVE_RESOLVE_UNKNOWN for another family. The entry runs the
    program on the x_metrics program entry its caller names (address 4)."""
    if family != NATIVE_FAMILY_METRICS_CLASSIFICATION:
        return NATIVE_RESOLVE_UNKNOWN
    var admitted = native_resolve_check(abi, mode, vendor, operations, Int(GLOBAL_NUMERIC_MODE), image_vendor,
                                        METRICS_CLS_OPERATION_COUNT)
    if admitted != 1:
        return admitted
    return native_resolve_word(metrics_cls_entry_v1)
