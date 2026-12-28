# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The clustering comparisons' function entry: one Python-free
`NativeDescriptorCall` (docs/plans/PYTHON_OUT_OF_CORE.md, "Functions, models
and training"; lane typed-core-L8, wave 4b, after core/metrics_reg_entry.mojo).

contingency_matrix, pair_confusion_matrix, normalized_mutual_info_score,
adjusted_mutual_info_score, and (wave 4c) calinski_harabasz_score and
davies_bouldin_score build and run their program here
(bindings/metrics_exp_common_run.mojo `cluster_request_run`). The Python
adapter (bindings/metrics_exp_cluster_door.mojo) is UNPACK (argument refusals,
each clustering's classes and codes, on the host or encoded on the device, the
trivial answers) -> `entry_ref_call` -> PACK (the Array, its dtype, the float).

THE OPERATION WORD: the program (`CLU_*`, 0 .. METRICS_CLUSTER_OPERATION_COUNT
- 1), plus `METRICS_CLUSTER_OP_ADMITTED` when the caller's UNPACK already
refused the cell cap and the average method and answered the trivial scores;
an outside caller leaves it clear and they run here, before any program.

THE REQUEST (all words borrowed until return; the caller keeps the buffers):
  addresses (METRICS_CLUSTER_ADDRESSES):
    0 the first clustering's codes, n int32 (ignored where its slot word is a
      slot); CLU_CH / CLU_DB: the rows X, n x ka float32
    1 the second clustering's codes, n int32 (CLU_CH / CLU_DB: the labels'
      codes into kb classes)
    2 the score out: one binary64 (CLU_NMI, CLU_AMI, CLU_CH, CLU_DB)
    3 the x_metrics program entry: the address of a `NativeDescriptorCall`
    4 the matrix out: ka x kb int64 (binary64 with eps; CLU_CONTINGENCY), or
      2 x 2 int64 (CLU_PAIR)
  ints (METRICS_CLUSTER_INTS):
    0 n, 1 ka, 2 kb, 3 eps given (0/1), 4 the average method (0 min,
    1 geometric, 2 arithmetic, 3 max), 5 flags (METRICS_CLUSTER_FLAG_*),
    6 7 resident store slots of the two code vectors (-1: host)
  floats (METRICS_CLUSTER_FLOATS): 0 eps
THE CODES: the first clustering's in [0, ka), the second's in [0, kb)
(CLU_CH / CLU_DB: the labels' in [0, kb); X is not codes). A
caller whose encoder already guarantees that (the Python door's) sets
METRICS_CLUSTER_FLAG_CODES_ADMITTED; any other caller passes host codes and
the entry checks their range once, before the program is built (a resident
code slot without the flag is refused).
THE VALUES (CLU_CH / CLU_DB): the rows X are finite. The Python door scanned
them (on the host, or on the device for a resident X) and sets
METRICS_CLUSTER_FLAG_VALUES_ADMITTED; an outside caller passes a host X and the
entry scans it once, in parallel, before the program.
THE RESULT: the result word is 0; the score or the matrix holds the answer.
"""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_resolve import (
    native_resolve_word, native_resolve_check, NATIVE_FAMILY_METRICS_CLUSTERING, NATIVE_RESOLVE_UNKNOWN,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.admitted_ids import admitted_codes_in_range
from core.admitted_values import admitted_values_finite
from core.arena_prog_run import MetricRoute
from metrics.metrics_exp_common_run import (
    cluster_request_run, CLU_PROGRAMS, CLU_PAIR, CLU_NMI, CLU_AMI, CLU_CH, CLU_DB, CLU_MAX_CELLS,
)

comptime METRICS_CLUSTER_ABI = "mojolearn.metrics.clustering.v1"
comptime METRICS_CLUSTER_OPERATION_COUNT = CLU_PROGRAMS
#: Bit 20 of the operation word: the caller admitted the request.
comptime METRICS_CLUSTER_OP_ADMITTED = 1048576
comptime METRICS_CLUSTER_ADDRESSES = 5
comptime METRICS_CLUSTER_INTS = 8
comptime METRICS_CLUSTER_FLOATS = 1
comptime METRICS_CLUSTER_FLAG_RANGES = 4
comptime METRICS_CLUSTER_FLAG_OUTPUT_RANGES = 8
comptime METRICS_CLUSTER_FLAG_STORE = 16
#: The caller's encoder guarantees the codes' range: the entry does not scan them.
comptime METRICS_CLUSTER_FLAG_CODES_ADMITTED = 32
#: The caller admitted the rows X (finite): the entry does not scan them.
comptime METRICS_CLUSTER_FLAG_VALUES_ADMITTED = 64

#: The operation list a later tool reads to generate adapters.
comptime METRICS_CLUSTER_OPERATIONS = "0 contingency_matrix eps;1 pair_confusion_matrix -;2 normalized_mutual_info_score -;3 adjusted_mutual_info_score -;4 calinski_harabasz_score -;5 davies_bouldin_score -"


def metrics_cluster_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != METRICS_CLUSTER_ADDRESSES or np != METRICS_CLUSTER_INTS or nf != METRICS_CLUSTER_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: metrics clustering entry: the request layout differs")
        var admitted = operation >= METRICS_CLUSTER_OP_ADMITTED
        var program = operation - METRICS_CLUSTER_OP_ADMITTED if admitted else operation
        if program < 0 or program >= METRICS_CLUSTER_OPERATION_COUNT:
            raise Error("RuntimeError: unknown clustering metric " + String(program))
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var n = q[unsafe_offset=0]
        var ka = q[unsafe_offset=1]
        var kb = q[unsafe_offset=2]
        var method = q[unsafe_offset=4]
        var flags = q[unsafe_offset=5]
        var rows = program == CLU_CH or program == CLU_DB
        var scored = program == CLU_NMI or program == CLU_AMI or rows
        # The matrix out is required only when it has words: an empty contingency matrix (no labels, 0 x 0) is a
        # zero-item store whose address is 0, and the door answered it before (audit lane A1, wave 5: this check
        # refused it as a layout error).
        var matrix_words = 8 if program == CLU_PAIR else 2 * ka * kb
        if (n < 0 or ka < 0 or kb < 0 or not a[unsafe_offset=3] or (scored and not a[unsafe_offset=2])
                or (not scored and matrix_words > 0 and not a[unsafe_offset=4])):
            raise Error("RuntimeError: metrics clustering entry: the request layout differs")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        if not admitted and rows:
            # The door's label-count refusal, in its words.
            if not (1 < kb and kb < n):
                raise Error("ValueError: Number of labels is " + String(kb) + ". Valid values are 2 to n_samples - 1 (inclusive)")
        elif not admitted:
            # The door's UNPACK decisions, in its order and words.
            if scored and (method < 0 or method > 3):
                raise Error("ValueError: 'average_method' must be 'min', 'geometric', 'arithmetic', or 'max'")
            if scored and ka == kb and (kb == 1 or kb == 0):
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=2])[] = 1.0
                return 0
            if program == CLU_AMI and (ka == 1 or kb == 1):
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=2])[] = 0.0
                return 0
            if ka * kb > CLU_MAX_CELLS:
                raise Error("ValueError: mojolearn metrics: the contingency matrix exceeds 2^24 cells")
        if (flags & METRICS_CLUSTER_FLAG_CODES_ADMITTED) == 0:
            # An outside caller's codes: host buffers, range-checked once here
            # (the door's encoders guarantee the range and set the flag).
            if (q[unsafe_offset=6] >= 0 and not rows) or q[unsafe_offset=7] >= 0 or (n > 0 and ((not a[unsafe_offset=0] and not rows) or not a[unsafe_offset=1])):
                raise Error("RuntimeError: metrics clustering entry: unadmitted codes must be host buffers")
            if (not rows and not admitted_codes_in_range(a[unsafe_offset=0], n, 0, ka)) or not admitted_codes_in_range(a[unsafe_offset=1], n, 0, kb):
                raise Error("ValueError: metrics clustering entry: a cluster code lies outside its class count")
        if rows and (flags & METRICS_CLUSTER_FLAG_VALUES_ADMITTED) == 0:
            # An outside caller's rows: a host buffer, scanned once here, in
            # parallel (the door scanned them and sets the flag).
            if q[unsafe_offset=6] >= 0 or (n > 0 and not a[unsafe_offset=0]):
                raise Error("RuntimeError: metrics clustering entry: unadmitted rows must be a host buffer")
            if not admitted_values_finite(a[unsafe_offset=0], n * ka):
                raise Error("ValueError: metrics clustering entry: X contains NaN or infinity")
        var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=3])[unsafe_offset=0]
        var route = MetricRoute(call, (flags & METRICS_CLUSTER_FLAG_RANGES) != 0,
                                (flags & METRICS_CLUSTER_FLAG_OUTPUT_RANGES) != 0,
                                (flags & METRICS_CLUSTER_FLAG_STORE) != 0)
        # The resident slots: empty (no allocation) unless one is given.
        var slots = List[Int]()
        if q[unsafe_offset=6] >= 0 or q[unsafe_offset=7] >= 0:
            slots = List[Int](capacity=2)
            slots.append(q[unsafe_offset=6])
            slots.append(q[unsafe_offset=7])
        cluster_request_run(route, program, a[unsafe_offset=0], a[unsafe_offset=1], n, ka, kb, q[unsafe_offset=3] != 0, f[unsafe_offset=0], method, slots, a[unsafe_offset=2], a[unsafe_offset=4])
        _ = call
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def metrics_cluster_resolve(abi: Int, family: Int, mode: Int, vendor: Int, operations: Int,
                            image_vendor: Int) -> Int:
    """The family's row of an image's exported C resolver (core/native_resolve.mojo):
    `metrics_cluster_entry_v1` as a pointer word for NATIVE_FAMILY_METRICS_CLUSTERING
    at this image's tier and `image_vendor`, a refusal word for that family
    otherwise, NATIVE_RESOLVE_UNKNOWN for another family."""
    if family != NATIVE_FAMILY_METRICS_CLUSTERING:
        return NATIVE_RESOLVE_UNKNOWN
    var admitted = native_resolve_check(abi, mode, vendor, operations, Int(GLOBAL_NUMERIC_MODE), image_vendor,
                                        METRICS_CLUSTER_OPERATION_COUNT)
    if admitted != 1:
        return admitted
    return native_resolve_word(metrics_cluster_entry_v1)
