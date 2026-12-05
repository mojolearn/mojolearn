# SPDX-License-Identifier: Apache-2.0
# The R^2 table of a score / metrics image (core/metrics_entry_table.mojo `METRICS_R2_ABI`) reached from the key the
# image published (`metrics_r2_key`), and its typed run: ONE copy for every door that scores through it.
#
# Moved unchanged out of bindings/mcls_cluster_door.mojo (`_reg_default_entry`'s key part, `_reg_default_run`;
# lane typed-core-L8 wave 4g, 4h) by lane SCR (wave 6), so the label door's R^2 (bindings/classical_labels_door.mojo
# `labels_r2`: the linear regressors' score) and the tree doors' R^2 and accuracy
# (bindings/trees_public_score_door.mojo `trees_r2`, bindings/trees_public_mixin_score_unpack.mojo
# `gbdt_adapter_score`) call the same table operations as the regression metrics, instead of the score image's
# by-name `r2_score` / `r2_score_weighted` / `accuracy_score` / `accuracy_score_weighted` entries (which run the
# same bodies: metrics/r2_entry_device.mojo and metrics/host/r2_entry_host.mojo `_r2_value`, `_r2_weighted_value`,
# `_accuracy_value`, `_accuracy_weighted_value`).
#
# The key: `(mode, vendor word)` from an image whose table is keyed (vendor 0 cpu .. 3 hip), or
# `(mode, -1, address of the image-lifetime entry)` from a GPU build with no vendor word
# (metrics/r2_entry_device.mojo `metrics_r2_key_words`): that image's own entry, the bodies its by-name entries ran.
# Metadata reads once per public call; no loop.
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from core.entry_table import EntryRef, entry_ref_call
from core.native_descriptor_abi import NativeDescriptorCall
from core.metrics_entry_table import MetricsEntryKey, metrics_r2_entry, MR_R2_WEIGHTED
from core.metrics_entry_table import (
    metrics_accuracy_run, metrics_accuracy_load_run, metrics_accuracy_loaded_run, metrics_regression_free_run,
)


def metrics_r2_key_entry(key: PythonObject) raises -> EntryRef:
    """UNPACK: the R^2 table entry named by an image's published `metrics_r2_key` (a tuple), once per call."""
    var mode = Int(py=key[0])
    var vendor = Int(py=key[1])
    if vendor < 0:
        # A GPU build with no vendor word (wave 4h): the image published (mode, -1, address of its image-lifetime
        # entry, metrics/r2_entry_device.mojo `metrics_r2_key_words`); the same bodies its by-name entries ran
        # before 4g, one pointer read.
        var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=Int(py=key[2]))[0]
        return EntryRef(call, 0)
    return EntryRef(metrics_r2_entry(MetricsEntryKey(mode, vendor)), 0)


def metrics_r2_default_run(entry: EntryRef, operation: Int, first: Int, second: Int, weights: Int, n: Int) raises -> Float64:
    """THE TYPED RUN of the regression default table: one float64 answer (`Float64` of the Float32 the by-name
    entries returned). `weights` is read for MR_R2_WEIGHTED only. Called with the GIL released."""
    var value: Array[Float64, 1] = [0.0]
    var p: Array[Int, 1] = [n]
    var f: Array[Float64, 0] = []
    if operation == MR_R2_WEIGHTED:
        var a4: Array[Int, 4] = [first, second, weights, Int(value.unsafe_ptr())]
        _ = entry_ref_call(entry, operation, a4, p, f)
    else:
        var a3: Array[Int, 3] = [first, second, Int(value.unsafe_ptr())]
        _ = entry_ref_call(entry, operation, a3, p, f)
    var answer = value[0]
    _ = value
    return answer


def metrics_accuracy_two_phase(entry: EntryRef, weighted: Bool, ta: Int, pa: Int, wa: Int, n: Int) raises -> Float64:
    """The fraction of MR_ACCURACY / MR_ACCURACY_WEIGHTED in two phases (lane R3-FUN, wave 7 round 3;
    core/metrics_entry_table.mojo "Two-phase accuracy"): MR_ACC_LOAD with the GIL HELD (the device image copies the
    labels and weights as its by-name export did, into a handle), the fraction released on the handle, MR_FREE on
    every path after the load. Handle 0 (the host image, which reads in place): the one-call operation released, as
    before. The caller keeps the three arrays alive. Lane R3-FUN: the public accuracy door's form
    (bindings/mcls_classify_door.mojo `_accuracy`); the tree adapters' score
    (bindings/trees_public_mixin_score_unpack.mojo) is the other caller of these operations."""
    var handle = metrics_accuracy_load_run(entry, weighted, ta, pa, wa, n)
    var value = 0.0
    if handle == 0:
        with GILReleased(Python()):
            value = metrics_accuracy_run(entry, weighted, ta, pa, wa, n)
        return value
    try:
        with GILReleased(Python()):
            value = metrics_accuracy_loaded_run(entry, handle, weighted, n)
    except error:
        metrics_regression_free_run(entry, handle)
        raise error^
    metrics_regression_free_run(entry, handle)
    return value
