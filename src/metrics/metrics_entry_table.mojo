# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Tier/vendor-qualified native table of the default regression metrics and of the unweighted accuracy
(lane calltable-xseq, 2026-11-11).

Modeled on `core/trees_entry_table.mojo`: the same `core/entry_table.mojo`
publication and lookup under separate slot names. The device image
(metrics/r2_entry_device.mojo) and the host image
(metrics/host/r2_entry_host.mojo) publish one entry, `METRICS_R2_ABI`, at
module init; the metric functions, the search scorers and the regressors'
scores call it with plain spans.

Request layouts (a: addresses, the answer's last; p: Int words; no float words):
  MR_R2           a [y_true f32 (n), y_pred f32 (n), out f64 (1)]            p [n]
  MR_R2_WEIGHTED  a [y_true f32 (n), y_pred f32 (n), w f32 (n), out f64 (1)] p [n]
  MR_MSE / MR_MAE / MR_RMSE (the public metrics' default options: unweighted,
  one output): MR_R2's layout.
  MR_ACCURACY     a [y_true i32 (n), y_pred i32 (n), out f64 (1)]            p [n]
  the public accuracy_score's unweighted fraction (with weights it is the COUNT
  program's: metrics/metrics_fn_cls.mojo `_weighted_share`).
Only the out address must be non-null here: each body refuses a null input
itself, in its own words (an empty list's address may be 0). The regression
metrics answer the quotient of two binary64 sums (metrics/regression_sums.mojo),
the accuracy that of two integers; the result word is 0. Publication
and lookup are small metadata operations with no independent numerical work to
split.
"""
from core.entry_table import entry_table_publish, entry_table_read, EntryRef, entry_ref_call
from core.native_descriptor_abi import NativeDescriptorCall

comptime METRICS_R2_ABI = "mojolearn.metrics.r2.v1"
comptime MR_R2 = 0
comptime MR_R2_WEIGHTED = 1
comptime MR_MSE = 2
comptime MR_MAE = 3
comptime MR_RMSE = 4
comptime MR_ACCURACY = 5
comptime MR_OP_COUNT = 6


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
    if operation < 0 or operation >= MR_OP_COUNT:
        raise Error("ValueError: metrics r2: unknown operation " + String(operation))
    var want = 4 if operation == MR_R2_WEIGHTED else 3
    if not result or na != want or np != 1 or nf != 0 or not aa or not pp:
        raise Error("ValueError: metrics r2: invalid request spans")
    if not MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)[unsafe_offset=want - 1]:
        raise Error("ValueError: metrics r2: null buffer address")
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[unsafe_offset=0]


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


def metrics_accuracy_run(entry: EntryRef, truth: Int, pred: Int, n: Int) raises -> Float64:
    """THE TYPED RUN of MR_ACCURACY: the fraction of the n int32 labels of each side that are equal."""
    var value: Array[Float64, 1] = [0.0]
    var p: Array[Int, 1] = [n]
    var f: Array[Float64, 0] = []
    var a: Array[Int, 3] = [truth, pred, Int(value.unsafe_ptr())]
    _ = entry_ref_call(entry, MR_ACCURACY, a, p, f)
    var answer = value[0]
    _ = value
    return answer
