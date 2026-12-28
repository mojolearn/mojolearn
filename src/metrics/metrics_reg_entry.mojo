# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The regression metrics' function entry: one Python-free `NativeDescriptorCall`
for the whole family (docs/plans/PYTHON_OUT_OF_CORE.md, "Functions, models and
training"; lane typed-core-L8, wave 3, the template of the function form).

Every decision of the public functions mean_squared_error, mean_absolute_error,
root_mean_squared_error, r2_score (its options form), mean_squared_log_error,
root_mean_squared_log_error, mean_absolute_percentage_error,
mean_pinball_loss, median_absolute_error, max_error, explained_variance_score,
mean_tweedie_deviance, mean_poisson_deviance, mean_gamma_deviance,
d2_tweedie_score, d2_pinball_score, d2_absolute_error_score and
regression_report runs here or in the RUN functions this calls
(bindings/metrics_reg_run.mojo `reg_metric_request_run`, `reg_report_run`):
the value refusals, the multioutput rule, the not-defined answer, the program
and its run on the x_metrics image's program entry. The Python adapter
(bindings/metrics_reg_door.mojo) is UNPACK -> `entry_ref_call` -> PACK.

THE OPERATION WORD: the metric code (`REG_*` of bindings/metrics_reg_run.mojo,
0 .. METRICS_REG_OPERATION_COUNT - 1), plus `METRICS_REG_OP_ADMITTED` when the
caller's UNPACK already ran the value refusals through the same functions
(`reg_check_*`), at its own points of the argument order; then none runs
twice. An outside caller leaves the bit clear and every refusal runs here.

THE REQUEST (all words borrowed until return; the caller keeps the buffers):
  addresses (METRICS_REG_ADDRESSES):
    0 y_true   n x d float32, row-major (0 when its slot word is a slot)
    1 y_pred   n x d float32
    2 sample weights, n float32 (0: none)
    3 custom multioutput weights, d binary64 (0: none; mo REG_MO_CUSTOM)
    4 values out: binary64, capacity in ints[5]
    5 the x_metrics program entry: the address of a `NativeDescriptorCall`
      (the caller resolved the image: its tier, vendor and route)
    6 the shown power, UTF-8 bytes (0: none; the Tweedie domain words)
  ints (METRICS_REG_INTS):
    0 n, 1 d, 2 mo (REG_MO_*), 3 flags (METRICS_REG_FLAG_*), 4 shown length,
    5 values capacity, 6 7 8 resident store slots of y, p, w (-1: host),
    9 10 11 the dtype words of y, p, w (float32; read for one bit,
    core/device_write.mojo DEVICE_ARRAY_BIT: the side is lent on the device)
  floats (METRICS_REG_FLOATS): 0 the alpha or the power (with FLAG_PARAM)
THE RESULT: the result word is the warning word (1: the door's "not
well-defined with less than two samples" NaN and warning). The values out:
one binary64 (d with 'raw_values'); regression_report three such results
(mse, mae, r2). A refusal is the native error sink's text, the public words.
"""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef, entry_ref_call
from core.native_resolve import (
    native_resolve_word, native_resolve_check, NATIVE_FAMILY_METRICS_REGRESSION, NATIVE_RESOLVE_UNKNOWN,
)
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.arena_prog_run import MetricRoute
from gaussian_process.gp_native_score import GPRScoreProgram, GPRScoreSnapshots, gpr_score_program, gp_r2_value
from glm.linear_score_run import MetricR2Sums
from metrics.metric_lent import MetricLent
from metrics.metrics_reg_run import reg_metric_request_run, reg_report_run
# lane seams (2026-12-10): the codes moved unchanged to core
from core.metric_codes import REG_REPORT, REG_MO_RAW, REG_MO_CUSTOM, REG_TWEEDIE, REG_D2_TWEEDIE

comptime METRICS_REG_ABI = "mojolearn.metrics.regression.v1"
#: GaussianProcessRegressor.score's R^2 (lane SC, wave 6): its own program
#: (core/gp_native_score.mojo: the linear R^2 layout over the two forced
#: float32 snapshots and the stored prediction's one scalar word, run with
#: ranges asked) and GP's constant-target policy (`gp_r2_value`), moved whole
#: from bindings/gp_score_boundary_door.mojo `gpr_score_result`. Its request:
#: address 0 y_true, 1 the prediction (n float32 each), 2 THE SCALAR WORD (one
#: float32; this operation has no weights), 4 the value out, 5 the program
#: entry; ints 0 n, 1 d = 1, 5 capacity. With METRICS_REG_OP_ADMITTED the two
#: are the caller's snapshots (`GPRScoreSnapshots`, refused at its UNPACK
#: before the image was selected), or address 3 is the program the caller
#: already built (`gpr_score_prepare`, at its UNPACK, so the program's Int32
#: arena refusal also precedes the image; 0, 1 and 2 are then not read; audit
#: ASC, wave 6); without it the entry takes the snapshots here.
comptime METRICS_REG_GP_R2 = 18
#: The metric codes REG_R2 (0) .. REG_REPORT (17), then METRICS_REG_GP_R2.
comptime METRICS_REG_OPERATION_COUNT = 19
#: Bit 20 of the operation word: the caller admitted the values.
comptime METRICS_REG_OP_ADMITTED = 1048576
comptime METRICS_REG_ADDRESSES = 7
comptime METRICS_REG_INTS = 12
comptime METRICS_REG_FLOATS = 1
comptime METRICS_REG_FLAG_FORCE_FINITE = 1
comptime METRICS_REG_FLAG_PARAM = 2
comptime METRICS_REG_FLAG_RANGES = 4
comptime METRICS_REG_FLAG_OUTPUT_RANGES = 8
comptime METRICS_REG_FLAG_STORE = 16

#: The operation list a later tool reads to generate adapters (one row per
#: operation: code, public name, the parameter the float word carries).
comptime METRICS_REG_OPERATIONS = "0 r2_score -;1 mean_squared_error -;2 mean_absolute_error -;3 root_mean_squared_error -;4 mean_squared_log_error -;5 root_mean_squared_log_error -;6 mean_absolute_percentage_error -;7 median_absolute_error -;8 explained_variance_score -;9 max_error -;10 mean_poisson_deviance -;11 mean_gamma_deviance -;12 d2_absolute_error_score -;13 mean_pinball_loss alpha;14 mean_tweedie_deviance power;15 d2_tweedie_score power;16 d2_pinball_score alpha;17 regression_report -;18 gpr_score_r2 -"


def metrics_reg_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != METRICS_REG_ADDRESSES or np != METRICS_REG_INTS or nf != METRICS_REG_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: metrics regression entry: the request layout differs")
        var admitted = operation >= METRICS_REG_OP_ADMITTED
        var metric = operation - METRICS_REG_OP_ADMITTED if admitted else operation
        if metric < 0 or metric >= METRICS_REG_OPERATION_COUNT:
            raise Error("RuntimeError: unknown regression metric " + String(metric))
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var n = q[unsafe_offset=0]
        var d = q[unsafe_offset=1]
        var mo = q[unsafe_offset=2]
        var flags = q[unsafe_offset=3]
        var capacity = q[unsafe_offset=5]
        if n < 0 or d < 1 or not a[unsafe_offset=4] or not a[unsafe_offset=5]:
            raise Error("RuntimeError: metrics regression entry: the request layout differs")
        var program = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=5])[unsafe_offset=0]
        if metric == METRICS_REG_GP_R2:
            var built = a[unsafe_offset=3] if admitted else 0
            if d != 1 or capacity < 1 or (built == 0 and (not a[unsafe_offset=2] or (n > 0 and (not a[unsafe_offset=0] or not a[unsafe_offset=1])))):
                raise Error("RuntimeError: metrics regression entry: the request layout differs")
            # The program copies the words into its arena (the snapshots are
            # not read after); the runner asks the ranges route, as the door did.
            var sums = MetricR2Sums(0.0, 0.0)
            if built != 0:
                # the caller's program (`gpr_score_prepare`), built where its door built it
                sums = MutPointer[GPRScoreProgram, MutUntrackedOrigin](unsafe_from_address=built)[].run(program, True)
            elif admitted:
                var gp_program = gpr_score_program(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], n)
                sums = gp_program.run(program, True)
                _ = gp_program^
            else:
                # an outside caller: the snapshots and their refusals here, in the door's order
                var snapshots = GPRScoreSnapshots(a[unsafe_offset=1], a[unsafe_offset=0], n)
                var gp_program = gpr_score_program(Int(snapshots.truth.unsafe_ptr()),
                                                   Int(snapshots.prediction.unsafe_ptr()), a[unsafe_offset=2], n)
                _ = snapshots^
                sums = gp_program.run(program, True)
                _ = gp_program^
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=4])[] = gp_r2_value(sums)
            _ = program
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
            return 0
        var route = MetricRoute(program, (flags & METRICS_REG_FLAG_RANGES) != 0,
                                (flags & METRICS_REG_FLAG_OUTPUT_RANGES) != 0, (flags & METRICS_REG_FLAG_STORE) != 0)
        # The custom weights, read once (the door read them once at UNPACK).
        var custom = List[Float64]()
        if mo == REG_MO_CUSTOM and not admitted:
            # An outside caller (the C function call; lane parity-main G01, the S4 owed form of
            # core/schema/functions/metrics.json): ints[4] is the count of the weights it lent at address 3 (its
            # `aux_counts`; a number given as multioutput lends none and says 1, origin/main's `float(v)` of one
            # value). The weights are read at that count, so the run's `reg_check_custom` refuses a count other than
            # d in origin/main's words and order (bindings/metrics_reg_door.mojo `_reg_new`), never reading past
            # what was lent. Once per call; the Tweedie metrics (the only users of ints[4] as the shown length)
            # take no multioutput.
            var given = max(q[unsafe_offset=4], 0)
            custom = List[Float64](capacity=given)
            if a[unsafe_offset=3]:
                var lent = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=3])
                for i in range(given):  # driver-loop: over the caller's custom output weights
                    custom.append(lent[unsafe_offset=i])
            else:
                for _ in range(given):  # driver-loop: over the caller's custom output weights (none lent)
                    custom.append(0.0)
        elif mo == REG_MO_CUSTOM and a[unsafe_offset=3]:
            var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=3])
            custom = List[Float64](capacity=d)
            for i in range(d):  # driver-loop: over the metric's outputs
                custom.append(src[unsafe_offset=i])
        # Weights are present when given as a host buffer OR as a resident
        # slot: UNPACK (bindings/arena_prog_native_door.mojo
        # `metric_inputs_unpack`) leaves a slot input's address 0, so a
        # `resident()`-kept sample_weight was dropped from the program here
        # (wave 3 defect, fixed lane typed-core-L8 wave 4b). The run reads the
        # slot, never the address; 1 stands in for it. Only an admitted caller
        # (which ran the weights check on its host buffer) may pass a slot.
        var has_w = a[unsafe_offset=2] != 0 or q[unsafe_offset=8] >= 0
        var w = a[unsafe_offset=2]
        if w == 0 and has_w:
            if not admitted:
                raise Error("RuntimeError: metrics regression entry: resident sample weights need the caller's admission")
            w = 1
        # The resident slots: empty (no allocation) unless one is given.
        var inputs = 3 if has_w else 2
        var slots = List[Int]()
        if q[unsafe_offset=6] >= 0 or q[unsafe_offset=7] >= 0 or (inputs == 3 and q[unsafe_offset=8] >= 0):
            slots = List[Int](capacity=inputs)
            for i in range(inputs):  # driver-loop: over the program's buffer inputs
                slots.append(q[unsafe_offset=6 + i])
        # lane w891: the sides lent on the device, each read from its slot by every run on `on`
        var lent = MetricLent()
        var y = lent.side(a[unsafe_offset=0], q[unsafe_offset=9], n * d)
        var p = lent.side(a[unsafe_offset=1], q[unsafe_offset=10], n * d)
        if has_w and w != 1:
            w = lent.side(w, q[unsafe_offset=11], n)
        var on = route.with_kept(lent.kept)
        var out = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=4])
        var warn = 0
        var force_finite = (flags & METRICS_REG_FLAG_FORCE_FINITE) != 0
        if metric == REG_REPORT:
            var values = List[Float64]()
            reg_report_run(on, y, p, n, d, w, mo, custom^, force_finite, admitted, slots, values, warn)
            if len(values) > capacity:
                raise Error("RuntimeError: metrics regression entry: the values buffer is too small")
            for i in range(len(values)):  # driver-loop: over the report's result words
                out[unsafe_offset=i] = values[i]
        else:
            var shown = String("")
            if a[unsafe_offset=6] and q[unsafe_offset=4] > 0:
                var bytes = List[UInt8](capacity=q[unsafe_offset=4])
                var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=6])
                for i in range(q[unsafe_offset=4]):  # driver-loop: over the shown power's bytes
                    bytes.append(src[unsafe_offset=i])
                shown = String(StringSlice(unsafe_from_utf8=Span(bytes)))
            elif not admitted and (metric == REG_TWEEDIE or metric == REG_D2_TWEEDIE):
                # An outside caller (the C function call, lane P3-F1) lends no shown text: the Tweedie domain words
                # print the power as Python's `str(power)`. Lane P3-F1B (F1 DOUBT 5): the C row's `power` union marks
                # an int given as an int in int 4 (its int form's word; the shown length, unread when address 6 is 0),
                # so an integer power reads "3" as `str(3)` and a float "3.0" as `str(3.0)`. Only an unadmitted
                # Tweedie request reaches this; the door's path is unchanged.
                shown = String(Int(f[unsafe_offset=0])) if q[unsafe_offset=4] != 0 else String(f[unsafe_offset=0])
            var per_output = List[Float64]()
            var value = reg_metric_request_run(on, metric, y, p, n, d, w, mo, custom^, force_finite,
                f[unsafe_offset=0], (flags & METRICS_REG_FLAG_PARAM) != 0, shown, admitted, not admitted, slots, per_output, warn,
                truth_tested=False)
            if len(per_output) > 0:
                if len(per_output) > capacity:
                    raise Error("RuntimeError: metrics regression entry: the values buffer is too small")
                for i in range(len(per_output)):  # driver-loop: over the metric's outputs
                    out[unsafe_offset=i] = per_output[i]
            else:
                if capacity < 1:
                    raise Error("RuntimeError: metrics regression entry: the values buffer is too small")
                out[unsafe_offset=0] = value
                if not admitted and mo == REG_MO_RAW:
                    # Lane P3-F1B (F1 DOUBT 4): 'raw_values' with fewer than two samples, where the door answers one
                    # NaN: an outside caller's [d] buffer holds that NaN in every element, never an unwritten word
                    for i in range(1, min(capacity, d)):  # small-loop(the outputs: the refusal-free NaN answer only)
                        out[unsafe_offset=i] = value
        _ = lent^  # its slots and kept words were the runs'
        _ = program
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = warn
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def metrics_reg_gp_r2(call: NativeDescriptorCall, truth: Int, prediction: Int, scalar: Int, rows: Int,
                      built: Int) raises -> Float64:
    """One admitted METRICS_REG_GP_R2 request through this entry (the typed
    call of GaussianProcessRegressor.score's door, made with the GIL
    released): `truth` and `prediction` the caller's snapshots (`rows`
    float32 words each, `GPRScoreSnapshots`, kept alive by the caller),
    `scalar` the stored prediction's one scalar word, `call` the image's
    program entry; or `built`, the address of the `GPRScoreProgram` the
    caller already built (`gpr_score_prepare`; the three words are then not
    read), 0 for none. Answers the R^2."""
    var value: Array[Float64, 1] = [0.0]
    var program = call
    var a: Array[Int, METRICS_REG_ADDRESSES] = [
        truth, prediction, scalar, built, Int(value.unsafe_ptr()), Int(MutPointer(to=program)), 0,
    ]
    var q: Array[Int, METRICS_REG_INTS] = [rows, 1, 0, 0, 0, 1, -1, -1, -1, 0, 0, 0]
    var f: Array[Float64, METRICS_REG_FLOATS] = [0.0]
    _ = entry_ref_call(EntryRef(metrics_reg_entry_v1, 0), METRICS_REG_GP_R2 + METRICS_REG_OP_ADMITTED,
                       Int(a.unsafe_ptr()), METRICS_REG_ADDRESSES, Int(q.unsafe_ptr()), METRICS_REG_INTS,
                       Int(f.unsafe_ptr()), METRICS_REG_FLOATS)
    # The request words are addresses, not owners: keep them past the call.
    _ = a
    _ = q
    _ = f
    _ = program
    return value[0]


def metrics_reg_resolve(abi: Int, family: Int, mode: Int, vendor: Int, operations: Int, image_vendor: Int) -> Int:
    """The family's row of an image's exported C resolver (core/native_resolve.mojo):
    `metrics_reg_entry_v1` as a pointer word for NATIVE_FAMILY_METRICS_REGRESSION
    at this image's tier and `image_vendor`, a refusal word for that family
    otherwise, NATIVE_RESOLVE_UNKNOWN for another family. The entry runs the
    program on the x_metrics program entry its caller names (address 5)."""
    if family != NATIVE_FAMILY_METRICS_REGRESSION:
        return NATIVE_RESOLVE_UNKNOWN
    var admitted = native_resolve_check(abi, mode, vendor, operations, Int(GLOBAL_NUMERIC_MODE), image_vendor,
                                        METRICS_REG_OPERATION_COUNT)
    if admitted != 1:
        return admitted
    return native_resolve_word(metrics_reg_entry_v1)
