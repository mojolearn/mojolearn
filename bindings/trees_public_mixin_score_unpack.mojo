# SPDX-License-Identifier: Apache-2.0
# `score` of the tree ensembles that inherit scikit-learn's mixin answer
# (`_mode.ClassifierScoreMixin.score`: the accuracy of `predict(X)`;
# `_mode.RegressorScoreMixin.score`: the float32 R^2 of `predict(X)`), in one
# native call: the estimator's native predict (bindings/trees_public_boost_door.mojo)
# and the native accuracy / R^2 (bindings/trees_public_score.mojo), with no
# Python between the prediction and the metric. The metric kernels and their
# order are the ones the mixins called, so the score keeps its bits.
from std.python import Python, PythonObject
from bindings.base_helpers_key_unpack import base_helpers_key
from bindings.image_identity_entry_unpack import image_identity_entry_mode
from bindings.labels_descriptor_boundary_door import labels_scope
from bindings.base_helpers_released_unpack import base_reduce_stat_int
from bindings.py_balanced import py_fields, py_contains
from bindings.classifier_public_lifecycle_door import classifier_label_list
from bindings.py_typed_call import py_call_typed
from bindings.trees_public_inputs_door import (
    trees_table, trees_entry,
    trees_address, trees_cast, trees_decode_labels,
)
from bindings.metrics_r2_key_unpack import metrics_r2_key_entry, metrics_accuracy_two_phase
from bindings.admitted_input_unpack import admit_f32, admitted_vector
from core.host_finite_scan import host_all_finite_f32
# TOMBSTONE: trees_f32 / trees_all_finite / trees_vector uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.
from bindings.trees_public_score_door import (
    trees_r2, trees_shape_of, trees_sample_weight_f32, _metrics_mode, trees_class_codes,
)
from bindings.classical_labels_door import classical_score_from_codes, _classification_encoded as labels_classification_encoded
from bindings.trees_public_gbdt_door import _adapter_fitted
from providers.python.member_gbdt_public_door import adapter_codes, adapter_decision_function
from bindings.trees_keys_unpack import trees_keys
from bindings.py_balanced import py_item


def _metrics_table(mode: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_metrics_impl._get_binding(numeric_mode)`: the metrics binding of the
    requested mode, refused when the binary reports another."""
    var selected = _metrics_mode(mode, context)
    var metrics = trees_table(context, selected, "_mojolearn_score")
    # (audit-8, 2026-11-28: the `umap_numeric_mode` fallback read stood here; the score images register
    # `score_numeric_mode` on both columns and no `umap_numeric_mode`, so it never found an entry)
    var read_mode = trees_entry(metrics, "score_numeric_mode")
    if read_mode is not None:
        # Lane AIDR (wave 6): the table holds the score image's compiled entries, not its module: the mode word
        # from the record of the module that owns this entry (core/image_identity.mojo, no allocation); an entry
        # with no registered owner (a Python callable, an unregistered image) is called by name, as before.
        var code = image_identity_entry_mode(read_mode, "score")
        if code < 0:
            code = Int(py=py_call_typed(read_mode))
        var actual = String("fast") if code == 0 else (String("identical") if code == 1 else String("None"))
        if actual != selected:
            raise Error("RuntimeError: mojolearn metrics: requested " + selected + ", binary reports "
                        + actual + "; rebuild it")
    return metrics


def _codes_i32(codes: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    """`_as_i32_1d` of the adapter's integer class codes: int32 as they
    are, int64 range-checked and narrowed by `cast_elements`."""
    var dtype = String(codes.dtype)
    if dtype == "<i4":
        return codes
    if dtype != "<i8":
        raise Error("mojolearn metrics: y_pred must be an integer label array, got " + dtype
                    + "; the ported kernels take int32 labels")
    if n:
        var nk = trees_keys()
        var bkey = base_helpers_key(py_item(context, nk[].k_trees_helpers))
        var low = base_reduce_stat_int(bkey, trees_address(codes), 3, n, 0)
        var high = base_reduce_stat_int(bkey, trees_address(codes), 3, n, 1)
        _ = codes  # keep the code store alive through the native calls above
        if low < -2147483648 or high > 2147483647:
            raise Error("mojolearn metrics: y_pred does not fit in int32; the implemented "
                        + "kernels are the int32 instantiation (the int64 overload of "
                        + "adjusted_rand_index is the same code at a wider type and is "
                        + "not instantiated, metrics/NOT_IMPLEMENTED.tsv)")
    var out = admitted_vector(n, "<i4", context)
    trees_cast(trees_address(codes), "<i8", trees_address(out), "<i4", n, context)
    _ = out  # keep the Python object alive through the native call above
    return out


# Lane loops-trees-ab (2026-11-11): `_vocabulary_codes` (a dict lookup per row
# for unencoded labels, through the trees score's private label copy) is
# `trees_class_codes` (bindings/trees_public_score.mojo): one lookup per
# distinct label, the per-row codes native. Code recoverable at bf33328698.


def gbdt_adapter_score(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`GradientBoostingClassifier.score` (the accuracy of the class codes
    against `y` mapped through `classes_`) and `GradientBoostingRegressor.score`
    (the float32 R^2 of `predict`)."""
    var X = args[0]
    var y = args[1]
    var sample_weight = args[2]
    _ = _adapter_fitted(model, context)
    var fields = py_fields(model)
    var nk = trees_keys()
    var mode = py_item(fields, nk[].k_numeric_mode_)
    if py_contains(fields, nk[].k_classes_):
        var target = labels_classification_encoded(y, "y", context)
        if not Bool(py=PythonObject(target.kind) == py_item(fields, nk[].k__label_kind_)):
            raise Error("TypeError: score labels must have the training label type")
        var encoded = trees_class_codes(target, classifier_label_list(py_item(fields, nk[].k_classes_), context), labels_scope(model, context))
        _ = target^
        var predicted = adapter_codes(model, X, context)
        var n = Int(py=encoded.size)
        var m = Int(py=predicted.size)
        if n != m:
            raise Error("mojolearn metrics: y_true has " + String(n) + " entries and "
                        + "y_pred has " + String(m) + "; they must be the same length")
        var yp = _codes_i32(predicted, m, context)
        var metrics = _metrics_table(mode, context)
        # ONE typed call of the score image's R^2 table (lane SCR, wave 6): MR_ACCURACY / MR_ACCURACY_WEIGHTED
        # (core/metrics_entry_table.mojo `metrics_accuracy_run`), reached from the key that image published
        # (bindings/metrics_r2_key_unpack.mojo), GIL released as the by-name entries released it. Was
        # `accuracy_score` / `accuracy_score_weighted` called by name with boxed addresses and a params list; those
        # entries and these operations run the same bodies (metrics/r2_entry_device.mojo,
        # metrics/host/r2_entry_host.mojo `_accuracy_value`, `_accuracy_weighted_value`).
        var truth = trees_address(encoded)
        var pred = trees_address(yp)
        var value = Float64(0.0)
        if sample_weight is not None:
            var w = trees_sample_weight_f32(sample_weight, n, "accuracy_score", context)
            var wa = w.address
            var entry = metrics_r2_key_entry(py_item(metrics, nk[].k_metrics_r2_key))
            # Two phases (w7 round 3 R3-FUN / R3-TREE): the device image copies the caller's weights with the GIL
            # HELD (as the by-name export did, 347cf8b3b9), the fraction released on that copy.
            value = metrics_accuracy_two_phase(entry, True, truth, pred, wa, n)
            _ = w^  # keep the weights alive through the native call above
        else:
            var entry = metrics_r2_key_entry(py_item(metrics, nk[].k_metrics_r2_key))
            value = metrics_accuracy_two_phase(entry, False, truth, pred, 0, n)
        _ = encoded  # keep the label codes alive through the native call above
        _ = yp
        return PythonObject(value)
    # `as_f32_c(y, ndim=None)` then `_regression_target`.
    var target = admit_f32(y, -1, "y", context, finite=False)
    var shape = trees_shape_of(target.array, context)
    if len(shape) != 1 or target.rows * target.cols == 0:
        raise Error("y must be nonempty one-dimensional targets")
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=target.address),
                               target.rows):
        raise Error("y must be finite")
    _ = target  # keep the Python object alive through the native calls above
    var prediction = adapter_decision_function(model, X, context)
    var result = trees_r2(target.array, prediction, sample_weight, mode, context)
    _ = target^
    return PythonObject(result)
