# SPDX-License-Identifier: Apache-2.0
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

THE OPERATION WORD: the program (`CLS_*` of bindings/mcls_classify_run.mojo,
0 .. METRICS_CLS_OPERATION_COUNT - 1), plus `METRICS_CLS_OP_ADMITTED` when the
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
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_resolve import (
    native_resolve_word, native_resolve_check, NATIVE_FAMILY_METRICS_CLASSIFICATION, NATIVE_RESOLVE_UNKNOWN,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.admitted_ids import admitted_codes_in_range
from core.admitted_values import admitted_weights_word, admitted_weights_refuse
from bindings.arena_prog_run import MetricRoute
from bindings.mcls_classify_run import (
    cls_request_run, CLS_PROGRAMS, CLS_HEAD_WORDS, CLS_CLR, CLS_KAPPA,
)

comptime METRICS_CLS_ABI = "mojolearn.metrics.classification.v1"
comptime METRICS_CLS_OPERATION_COUNT = CLS_PROGRAMS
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
comptime METRICS_CLS_OPERATIONS = "0 precision_recall_fscore_support,fbeta_score beta2;1 jaccard_score -;2 balanced_accuracy_score -;3 matthews_corrcoef -;4 multilabel_confusion_matrix -;5 hamming_loss,zero_one_loss -;6 cohen_kappa_score -;7 class_likelihood_ratios -;8 classification_report -"


def metrics_cls_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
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
        var n = q[0]
        var labels = q[1]
        var k = q[2]
        var flags = q[7]
        if n < 0 or labels < 0 or k < 0 or not a[3] or not a[4]:
            raise Error("RuntimeError: metrics classification entry: the request layout differs")
        if not admitted:
            # The door's label-count refusals, in its words (its UNPACK runs
            # them before any input is opened; kappa_stages repeats 4096).
            if (program == CLS_KAPPA or program == CLS_CLR) and k > 4096:
                raise Error("mojolearn metrics: at most 4096 labels in a confusion matrix")
            if program == CLS_CLR and k != 2:
                raise Error("class_likelihood_ratios needs a 2 x 2 confusion matrix")
            if program != CLS_KAPPA and program != CLS_CLR and k > labels:
                raise Error("RuntimeError: metrics classification entry: more reported labels than codes")
        if (flags & METRICS_CLS_FLAG_CODES_ADMITTED) == 0:
            # An outside caller's codes: host buffers, range-checked once here
            # (the door's encoders guarantee the range and set the flag).
            if q[8] >= 0 or q[9] >= 0 or (n > 0 and (not a[0] or not a[1])):
                raise Error("RuntimeError: metrics classification entry: unadmitted codes must be host buffers")
            var lo = -1 if (program == CLS_KAPPA or program == CLS_CLR) else 0
            var hi = k if (program == CLS_KAPPA or program == CLS_CLR) else labels
            if not admitted_codes_in_range(a[0], n, lo, hi) or not admitted_codes_in_range(a[1], n, lo, hi):
                raise Error("ValueError: metrics classification entry: a label code lies outside ["
                            + String(lo) + ", " + String(hi) + ")")
        if (flags & METRICS_CLS_FLAG_VALUES_ADMITTED) == 0:
            # An outside caller's weights: a host buffer, scanned once here, in
            # parallel (the door admitted them and sets the flag).
            if q[10] >= 0:
                raise Error("RuntimeError: metrics classification entry: unadmitted weights must be a host buffer")
            if a[2] != 0:
                admitted_weights_refuse(admitted_weights_word(a[2], n), "metrics classification entry")
        var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[4])[0]
        var route = MetricRoute(call, (flags & METRICS_CLS_FLAG_RANGES) != 0,
                                (flags & METRICS_CLS_FLAG_OUTPUT_RANGES) != 0, (flags & METRICS_CLS_FLAG_STORE) != 0)
        # Weights are present when given as a host buffer OR as a resident
        # slot (whose address word the UNPACK leaves 0: the run reads the
        # slot, never the address; 1 stands in for it below).
        var has_w = a[2] != 0 or q[10] >= 0
        var w = a[2] if a[2] != 0 else (1 if has_w else 0)
        # The resident slots: empty (no allocation) unless one is given.
        var inputs = 3 if has_w else 2
        var slots = List[Int]()
        if q[8] >= 0 or q[9] >= 0 or (inputs == 3 and q[10] >= 0):
            slots = List[Int](capacity=inputs)
            for i in range(inputs):  # driver-loop: over the program's buffer inputs
                slots.append(q[8 + i])
        cls_request_run(route, program, a[0], a[1], w, n, labels, k, q[3], q[4], q[5], f[0], q[6], slots,
                        a[3], a[5], a[6], a[7], a[8])
        _ = call
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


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
