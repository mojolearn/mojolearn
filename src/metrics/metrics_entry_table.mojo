# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Tier/vendor-qualified native table of the metrics binding's R^2 entries
(lane calltable-xseq, 2026-11-11).

Modeled on `core/trees_entry_table.mojo`: the same `core/entry_table.mojo`
publication and lookup under separate slot names. `_mojolearn_metrics`
(device vendor) and `_mojolearn_metrics_host` (CPU) publish one entry,
`METRICS_R2_ABI`, at module init; the regressor scores of the sequence owner
(`bindings/xseq_score_native.mojo`) call it with plain spans instead of the
Python `r2_score` / `r2_score_weighted` entries, which stay for the public
`mojolearn.metrics` functions (`python/mojolearn/_metrics_impl.py`).

Request layouts (a: addresses, p: Int words; no float words):
  MR_R2           a [y_true f32 (n), y_pred f32 (n), out f64 (1)]            p [n]
  MR_R2_WEIGHTED  a [y_true f32 (n), y_pred f32 (n), w f32 (n), out f64 (1)] p [n]
  MR_MSE / MR_MAE / MR_RMSE (lane w3f3-c, 2026-11-24): MR_R2's layout; the
  Python `mean_squared_error` / `mean_absolute_error` /
  `root_mean_squared_error` entries' bodies (the public metrics' default
  options: unweighted, one output), for the search RUN's scorers.
  MR_R2_SLOTS     a [y_true f32 (n), y_pred f32 (n), out f64 (1)]            p [n, slot_y, slot_p]
  MR_R2_WEIGHTED_SLOTS a [y_true, y_pred, w (f32, n each), out f64 (1)]      p [n, slot_y, slot_p, slot_w]
  (lane SC, wave 6) the DEVICE-INPUT R^2 the regressors' `score` runs inside
  a `resident()` scope (metrics/r2_slot_device.mojo `r2_slot_run`, MS_R2 /
  MS_R2_W: each input a resident store slot read in place, slot >= 0, or the
  host words at its address uploaded once, slot -1), moved from the score
  binding's by-name `metric_slots` export (Python lists per call); the same
  body and words. A host image has no store and refuses them.
  MR_ACCURACY          a [y_true i32 (n), y_pred i32 (n), out f64 (1)]       p [n]
  MR_ACCURACY_WEIGHTED a [y_true i32 (n), y_pred i32 (n), w f32 (n), out f64 (1)] p [n]
  (lane FW-MS, wave 6) the public accuracy_score's default fraction, unweighted
  and weighted (bindings/mcls_classify_door.mojo `_accuracy`): the bodies of the
  Python `accuracy_score` / `accuracy_score_weighted` entries
  (bindings/score_entries_pack.mojo, score_entries_host_pack.mojo), which now
  call the same `_accuracy_value` / `_accuracy_weighted_value`; the door read
  those entries by name with a boxed params list before. Only the out address
  must be non-null (an empty label pair's buffers may sit at address 0, as the
  Python entries read them).
`out` receives `Float64(value)` (the Python entries' return value); the result
word is 0. Publication and lookup are small metadata operations with no
independent numerical work to split.

Two-phase regression errors (lane XG-A, wave 7b; w6-audit-gil-window-RESULT.md "MOVED not fixed", option (a)).
The device image's by-name `mean_squared_error` / `mean_absolute_error` / `root_mean_squared_error` exports copied
y_true and y_pred (`_load_f32`) with the GIL HELD and reduced with it released; MR_MSE / MR_MAE / MR_RMSE make
the copies inside the caller's release. The public regression door calls instead:
  MR_LOAD (GIL held)      a [y_true, y_pred, handle out (one Int word)] p [n, target (MR_MSE / MR_MAE / MR_RMSE)]:
                          the image makes exactly the copies its one-call body makes (the device image: both
                          vectors, `read_f32(addr, max(0, n))`, into a `MetricsLoaded` it allocates; the host
                          image copies nothing, as its export read in place, and writes handle 0); answers 0.
  MR_ON_LOADED (released) a [handle, y_true, y_pred, out f64 (1)] p [n, target]: the rest of the target's body
                          (the device image over the handle's copies; the host image over the addresses, in place,
                          as before); `out` as MR_MSE's.
  MR_FREE                 a [handle] p [0]: the handle released (0: nothing); after ON_LOADED and on every
                          refusal after LOAD answered.
Two-phase accuracy (lane R3-FUN, wave 7 round 3; the same decision, for MR_ACCURACY / MR_ACCURACY_WEIGHTED). The
device image's by-name `accuracy_score` / `accuracy_score_weighted` exports (f2ed0dbf1e
bindings/score_entries_pack.mojo) copied y_true, y_pred (`_load_i32`) and the weights (`_load_f32`) with the GIL
HELD and computed with it released; the host image's read in place, released. The public accuracy door calls:
  MR_ACC_LOAD (GIL held)  a [y_true i32, y_pred i32, w f32 (read only for MR_ACCURACY_WEIGHTED; 0 otherwise),
                          handle out (one Int word)] p [n, target (MR_ACCURACY / MR_ACCURACY_WEIGHTED)]: the device
                          image makes exactly its one-call body's copies, in its order, into a `MetricsLoaded`; the
                          host image copies nothing and writes handle 0; answers 0.
  On a handle: MR_ON_LOADED with that target (a [handle, unread, unread, out f64 (1)], the GIL released): the
  fraction over the handle's copies; then MR_FREE. On handle 0 the door runs the one-call MR_ACCURACY /
  MR_ACCURACY_WEIGHTED released, as before (the host body reads in place).
"""
from std.memory import alloc
from core.entry_table import entry_table_publish, entry_table_read, EntryRef, entry_ref_call
from core.native_descriptor_abi import NativeDescriptorCall

comptime METRICS_R2_ABI = "mojolearn.metrics.r2.v1"
comptime MR_R2 = 0
comptime MR_R2_WEIGHTED = 1
comptime MR_MSE = 2
comptime MR_MAE = 3
comptime MR_RMSE = 4
comptime MR_R2_SLOTS = 5
comptime MR_R2_WEIGHTED_SLOTS = 6
# lane FW-MS, wave 6: accuracy_score's default fraction (appended; 0 .. 6 unchanged).
comptime MR_ACCURACY = 7
comptime MR_ACCURACY_WEIGHTED = 8
# lane XG-A, wave 7b (the GIL-window decision, option (a)): the two-phase form of MR_MSE / MR_MAE / MR_RMSE
# (appended; 0 .. 8 unchanged; module note "Two-phase regression errors").
comptime MR_LOAD = 9
comptime MR_ON_LOADED = 10
comptime MR_FREE = 11
# lane R3-FUN, wave 7 round 3: the two-phase load of MR_ACCURACY / MR_ACCURACY_WEIGHTED (appended; 0 .. 11
# unchanged; module note "Two-phase accuracy").
comptime MR_ACC_LOAD = 12
# lane w520-s4a: GradientBoosting's out-of-bag curve (metrics/gb_oob_body.mojo; appended, 0 .. 12 unchanged): a [staged raw
# predictions f32 rows x stages x dim, y f32, w f32 or 0, out f64 (stages + 1)] p [n, stages, dim, seed, loss, subsample
# (the float32 bits), alpha (the float64 bits), baseline (the float32 bits)]
comptime MR_GB_OOB = 13
comptime MR_OP_COUNT = 14


@fieldwise_init
struct MetricsEntryKey(Copyable, Movable):
    var mode: Int
    var vendor: Int


def metrics_vendor_word(vendor: StaticString) -> Int:
    """0 cpu, 1 metal, 2 cuda, 3 hip, else -1 (the bridge's mapping)."""
    if vendor == "cpu":
        return 0
    if vendor == "metal":
        return 1
    if vendor == "cuda":
        return 2
    if vendor == "hip":
        return 3
    return -1


def metrics_r2_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int, nf: Int, result: Int) raises -> Int:
    """Refuse a malformed request; returns n."""
    var want = -1
    var ints = 1
    if operation == MR_R2 or operation == MR_MSE or operation == MR_MAE or operation == MR_RMSE:
        want = 3
    elif operation == MR_R2_WEIGHTED:
        want = 4
    elif operation == MR_R2_SLOTS:
        want = 3
        ints = 3
    elif operation == MR_R2_WEIGHTED_SLOTS:
        want = 4
        ints = 4
    elif operation == MR_ACCURACY:
        want = 3
    elif operation == MR_ACCURACY_WEIGHTED:
        want = 4
    elif operation == MR_LOAD:
        want = 3
        ints = 2
    elif operation == MR_ON_LOADED:
        want = 4
        ints = 2
    elif operation == MR_FREE:
        want = 1
    elif operation == MR_ACC_LOAD:
        want = 4
        ints = 2
    elif operation == MR_GB_OOB:
        want = 4
        ints = 8
    if want < 0:
        raise Error("ValueError: metrics r2: unknown operation " + String(operation))
    if not result or na != want or np != ints or nf != 0 or not aa or not pp:
        raise Error("ValueError: metrics r2: invalid request spans")
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    # The accuracy operations read their label buffers as the Python entries did (an empty pair's address may be
    # 0); only their out address is required. The two-phase handle word may be 0 (a host image's LOAD copies
    # nothing); MR_FREE's only word is that handle.
    # Lane R2-FUN (wave 7 round 2): the public defaults' bodies (r2_score, the regression errors and their
    # two-phase form) refuse a null input address themselves, in the words of the by-name entries they replaced
    # (`f32_ptr` / `read_f32`: "mojolearn: null float32 buffer address", e.g. an empty list's Array); so, as for
    # the accuracy operations, only their out (or handle-out) address is required here.
    var accuracy = (operation == MR_ACCURACY or operation == MR_ACCURACY_WEIGHTED or operation == MR_R2
                    or operation == MR_R2_WEIGHTED or operation == MR_MSE or operation == MR_MAE
                    or operation == MR_RMSE or operation == MR_LOAD or operation == MR_ON_LOADED
                    or operation == MR_ACC_LOAD)
    var handle_first = operation == MR_ON_LOADED or operation == MR_FREE
    for i in range(want):  # small-loop(request addresses, not data)
        if handle_first and i == 0:
            continue
        if operation == MR_GB_OOB and i == 2:
            continue  # the out-of-bag curve's weights may be absent (0)
        if not a[i] and (not accuracy or i == want - 1):
            raise Error("ValueError: metrics r2: null buffer address")
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[0]


def _metrics_key_check(key: MetricsEntryKey) raises:
    if key.mode < 0 or key.mode > 1 or key.vendor < 0 or key.vendor > 3:
        raise Error("ValueError: native metrics entries: invalid tier/vendor key")


def metrics_r2_publish(key: MetricsEntryKey, publisher: Int, entry: NativeDescriptorCall) raises:
    _metrics_key_check(key)
    var schemas: List[String] = [String(METRICS_R2_ABI)]
    var operations: List[Int] = [MR_OP_COUNT]
    var entries: List[NativeDescriptorCall] = [entry]
    if key.mode == 1 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesMetricsR2IdenticalCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 0:
        entry_table_publish["MojolearnEntriesMetricsR2FastCPUV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesMetricsR2IdenticalMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 1:
        entry_table_publish["MojolearnEntriesMetricsR2FastMetalV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesMetricsR2IdenticalCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 2:
        entry_table_publish["MojolearnEntriesMetricsR2FastCUDAV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 1 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesMetricsR2IdenticalHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    elif key.mode == 0 and key.vendor == 3:
        entry_table_publish["MojolearnEntriesMetricsR2FastHIPV1"](key.mode, key.vendor, publisher, schemas, operations, entries)
    else:
        raise Error("ValueError: native metrics entries: unsupported execution key")
    _ = schemas
    _ = operations
    _ = entries


def metrics_r2_entry(key: MetricsEntryKey) raises -> NativeDescriptorCall:
    _metrics_key_check(key)
    var schema = String(METRICS_R2_ABI)
    if key.mode == 1 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesMetricsR2IdenticalCPUV1"](key.mode, key.vendor, 0, schema, MR_OP_COUNT)
    if key.mode == 0 and key.vendor == 0:
        return entry_table_read["MojolearnEntriesMetricsR2FastCPUV1"](key.mode, key.vendor, 0, schema, MR_OP_COUNT)
    if key.mode == 1 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesMetricsR2IdenticalMetalV1"](key.mode, key.vendor, 0, schema, MR_OP_COUNT)
    if key.mode == 0 and key.vendor == 1:
        return entry_table_read["MojolearnEntriesMetricsR2FastMetalV1"](key.mode, key.vendor, 0, schema, MR_OP_COUNT)
    if key.mode == 1 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesMetricsR2IdenticalCUDAV1"](key.mode, key.vendor, 0, schema, MR_OP_COUNT)
    if key.mode == 0 and key.vendor == 2:
        return entry_table_read["MojolearnEntriesMetricsR2FastCUDAV1"](key.mode, key.vendor, 0, schema, MR_OP_COUNT)
    if key.mode == 1 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesMetricsR2IdenticalHIPV1"](key.mode, key.vendor, 0, schema, MR_OP_COUNT)
    if key.mode == 0 and key.vendor == 3:
        return entry_table_read["MojolearnEntriesMetricsR2FastHIPV1"](key.mode, key.vendor, 0, schema, MR_OP_COUNT)
    raise Error("ValueError: native metrics entries: unsupported execution key")


struct MetricsR2Owner(Defaultable, Movable):
    """The image-lifetime publisher word of a metrics R^2 table."""

    var word: Int

    def __init__(out self):
        self.word = 1


def metrics_accuracy_run(entry: EntryRef, weighted: Bool, truth: Int, pred: Int, weights: Int, n: Int) raises -> Float64:
    """THE TYPED RUN of MR_ACCURACY / MR_ACCURACY_WEIGHTED (lane FW-MS, wave 6): one float64 answer (`Float64` of
    the Float32 the Python `accuracy_score` / `accuracy_score_weighted` entries returned) over n int32 labels of each
    side and, weighted, n float32 weights the caller keeps alive. `weights` is read only when `weighted`. The caller
    releases the GIL around it (as the Python entries released it around their work)."""
    var value: Array[Float64, 1] = [0.0]
    var p: Array[Int, 1] = [n]
    var f: Array[Float64, 0] = []
    if weighted:
        var a4: Array[Int, 4] = [truth, pred, weights, Int(value.unsafe_ptr())]
        _ = entry_ref_call(entry, MR_ACCURACY_WEIGHTED, a4, p, f)
    else:
        var a3: Array[Int, 3] = [truth, pred, Int(value.unsafe_ptr())]
        _ = entry_ref_call(entry, MR_ACCURACY, a3, p, f)
    var answer = value[0]
    _ = value
    return answer


# ---------------------------------------------------------------- two-phase regression errors (lane XG-A, wave 7b)


struct MetricsLoaded(Movable):
    """The device image's copies of one two-phase regression error (module note "Two-phase regression errors"):
    y_true and y_pred as its one-call body copies them. Allocated by MR_LOAD, released by MR_FREE.
    Lane R3-FUN (wave 7 round 3): also the copies of a two-phase accuracy (MR_ACC_LOAD): the int32 labels in
    `first_i32` / `second_i32` and the weights in `third` (empty unweighted). A List left empty allocates nothing;
    MR_FREE releases whichever were filled."""

    var first: List[Float32]
    var second: List[Float32]
    var first_i32: List[Int32]
    var second_i32: List[Int32]
    var third: List[Float32]

    def __init__(out self, var first: List[Float32], var second: List[Float32]):
        self.first = first^
        self.second = second^
        self.first_i32 = List[Int32]()
        self.second_i32 = List[Int32]()
        self.third = List[Float32]()

    def __init__(out self, var first_i32: List[Int32], var second_i32: List[Int32], var third: List[Float32]):
        self.first = List[Float32]()
        self.second = List[Float32]()
        self.first_i32 = first_i32^
        self.second_i32 = second_i32^
        self.third = third^


comptime MetricsLoadedPtr = MutPointer[MetricsLoaded, MutUntrackedOrigin]


def metrics_loaded_keep(var loaded: MetricsLoaded) -> Int:
    """MR_LOAD's last step on an image that copies: the copies moved into a handle it allocates; its address."""
    var slot = alloc[MetricsLoaded](1)
    slot.unsafe_write(loaded^)
    return Int(slot)


def metrics_loaded_at(handle: Int) raises -> MetricsLoadedPtr:
    """MR_ON_LOADED on an image that copies: the handle MR_LOAD wrote (refused when null)."""
    if handle == 0:
        raise Error("ValueError: metrics r2: null load handle")
    return MetricsLoadedPtr(unsafe_from_address=handle)


def metrics_loaded_free(handle: Int):
    """MR_FREE: the handle's copies and the handle released (0: nothing)."""
    if handle == 0:
        return
    var slot = MetricsLoadedPtr(unsafe_from_address=handle)
    slot.unsafe_deinit_pointee()
    slot.free()


def metrics_regression_load_run(entry: EntryRef, operation: Int, first: Int, second: Int, n: Int) raises -> Int:
    """THE TYPED LOAD of a two-phase MR_MSE / MR_MAE / MR_RMSE (`operation`): called with the GIL HELD, as the
    by-name exports made their copies. Answers the handle (0 from an image that copies nothing); a refusal raises
    and leaves nothing allocated. The caller owes one `metrics_regression_free_run` per answered handle."""
    var handle: Array[Int, 1] = [0]
    var a: Array[Int, 3] = [first, second, Int(handle.unsafe_ptr())]
    var p: Array[Int, 2] = [n, operation]
    var f: Array[Float64, 0] = []
    _ = entry_ref_call(entry, MR_LOAD, a, p, f)
    var word = handle[0]
    _ = handle
    return word


def metrics_regression_loaded_run(entry: EntryRef, handle: Int, operation: Int, first: Int, second: Int,
                                  n: Int) raises -> Float64:
    """THE TYPED RUN on a handle (MR_ON_LOADED), called with the GIL released: one float64 answer, as
    `metrics_r2_default_run` answers MR_MSE / MR_MAE / MR_RMSE. `first` / `second` are the same addresses the load
    was given (the host image reads them in place). The handle stays allocated."""
    var value: Array[Float64, 1] = [0.0]
    var a: Array[Int, 4] = [handle, first, second, Int(value.unsafe_ptr())]
    var p: Array[Int, 2] = [n, operation]
    var f: Array[Float64, 0] = []
    _ = entry_ref_call(entry, MR_ON_LOADED, a, p, f)
    var answer = value[0]
    _ = value
    return answer


def metrics_regression_free_run(entry: EntryRef, handle: Int) raises:
    """MR_FREE: the handle `metrics_regression_load_run` answered, released (after the run, and on every refusal
    between the load and the run's end)."""
    var a: Array[Int, 1] = [handle]
    var p: Array[Int, 1] = [0]
    var f: Array[Float64, 0] = []
    _ = entry_ref_call(entry, MR_FREE, a, p, f)


def metrics_accuracy_load_run(entry: EntryRef, weighted: Bool, truth: Int, pred: Int, weights: Int,
                              n: Int) raises -> Int:
    """THE TYPED LOAD of a two-phase accuracy (MR_ACC_LOAD; lane R3-FUN, wave 7 round 3): called with the GIL
    HELD, as the device image's by-name exports made these copies. `weights` is read only when `weighted`. Answers
    the handle (0 from the host image, which copies nothing: the caller then runs `metrics_accuracy_run`
    released, as before); a refusal raises and leaves nothing allocated. The caller owes one
    `metrics_regression_free_run` per nonzero handle."""
    var handle: Array[Int, 1] = [0]
    var a: Array[Int, 4] = [truth, pred, weights if weighted else 0, Int(handle.unsafe_ptr())]
    var p: Array[Int, 2] = [n, MR_ACCURACY_WEIGHTED if weighted else MR_ACCURACY]
    var f: Array[Float64, 0] = []
    _ = entry_ref_call(entry, MR_ACC_LOAD, a, p, f)
    var word = handle[0]
    _ = handle
    return word


def metrics_accuracy_loaded_run(entry: EntryRef, handle: Int, weighted: Bool, n: Int) raises -> Float64:
    """THE TYPED RUN on a nonzero accuracy handle (MR_ON_LOADED with target MR_ACCURACY / MR_ACCURACY_WEIGHTED),
    called with the GIL released: the fraction over the handle's copies, one float64 answer, as
    `metrics_accuracy_run` answers it. The handle stays allocated (freed by `metrics_regression_free_run`)."""
    var value: Array[Float64, 1] = [0.0]
    var a: Array[Int, 4] = [handle, 0, 0, Int(value.unsafe_ptr())]
    var p: Array[Int, 2] = [n, MR_ACCURACY_WEIGHTED if weighted else MR_ACCURACY]
    var f: Array[Float64, 0] = []
    _ = entry_ref_call(entry, MR_ON_LOADED, a, p, f)
    var answer = value[0]
    _ = value
    return answer
