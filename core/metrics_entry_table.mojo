# SPDX-License-Identifier: Apache-2.0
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
"""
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
comptime MR_OP_COUNT = 9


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
    if want < 0:
        raise Error("metrics r2: unknown operation " + String(operation))
    if not result or na != want or np != ints or nf != 0 or not aa or not pp:
        raise Error("metrics r2: invalid request spans")
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    # The accuracy operations read their label buffers as the Python entries did (an empty pair's address may be
    # 0); only their out address is required.
    var accuracy = operation == MR_ACCURACY or operation == MR_ACCURACY_WEIGHTED
    for i in range(want):  # small-loop(request addresses, not data)
        if not a[i] and (not accuracy or i == want - 1):
            raise Error("metrics r2: null buffer address")
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[0]


def _metrics_key_check(key: MetricsEntryKey) raises:
    if key.mode < 0 or key.mode > 1 or key.vendor < 0 or key.vendor > 3:
        raise Error("native metrics entries: invalid tier/vendor key")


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
        raise Error("native metrics entries: unsupported execution key")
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
    raise Error("native metrics entries: unsupported execution key")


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
