# SPDX-License-Identifier: Apache-2.0
# Actual public RNN/MLP envelope formerly installed by _mode's Python wrappers.
# Retain fit tracking, validation, fitted errors, feature names and public output
# dtype while calling the existing xseq native owners directly.
from bindings.admitted_finite_wording import admitted_finite_wording
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_fields, py_contains
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.native_identity_key_door import NativeIdentityKey
from bindings.native_prepared_owner_unpack import prepared_get, prepared_put, prepared_drop
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_pandas_door import classical_admit_value
from bindings.mode_metadata_native_door import _fields
from bindings.linear_constructor_native_pack import _constructor_plan
from bindings.params_metadata_native_door import _resolved
from bindings.optimizer_admission_door import opt_schedule
from bindings.classical_validate_unpack import classical_view, classical_refuse_sparse, classical_estimator_name, RESHAPE_HINT
from bindings.classical_validate_run import classical_check_width
from bindings.classical_exceptions_door import classical_require_fitted
from bindings.classical_labels_door import labels_shape_of
from bindings.classical_warnings_unpack import classical_warn_column
from bindings.prep_lda_admission_door import lda_native_labels
from bindings.classifier_public_lifecycle_door import classifier_label_list
from bindings.sequential_arrays_door import sequential_address
from providers.python.estimator_lifecycle_pyapi_unpack import estimator_feature_check, estimator_fit_begin, estimator_fit_end, estimator_fit_complete
from core.host_inference_impl import host_inference_nd_finite
from bindings.py_model_records import (
    RECORDS_PREPARED, ContentRecord, content_value, records_drop, records_stampable, records_stamped_get,
    records_stamped_put,
)
from bindings.xseq_keys_unpack import (
    xseq_keys, XSEQ_OPN_RNN_FIT, XSEQ_OPN_RNN_PREDICT_PROBA, XSEQ_OPN_RNN_HIDDEN_SEQUENCE, XSEQ_OPN_RNN_SCORE,
    XSEQ_OPN_RNN_CLASSIFIER_SCORE, XSEQ_OPN_MLP_FIT, XSEQ_OPN_MLP_PREDICT_PROBA, XSEQ_OPN_MLP_SCORE,
    XSEQ_OPN_MLP_CLASSIFIER_SCORE,
)
from bindings.py_balanced import py_item


# perf3-seq-neural (2026-11-06): the admitted-fields record. A predict on a
# model whose instance fields are the very objects the last full admission
# saw (same names, same objects, same items of exact list/tuple/dict fields,
# same class) skips the per-field admission of every constructor parameter
# and fitted attribute below. The record is native, in the prepared registry
# (weak on the model, outside its `__dict__`: pickling, cloning and the
# scikit-learn dict checks see nothing). It is dropped at every fit and
# written by the first predict after one; any added, removed or replaced
# field (set_params, setattr, refit, unpickling) misses the compare and takes
# the full admission, which writes a new record. The constructor plan, the
# class metadata and `lr_schedule` are still checked on every call. Not
# noticed: attribute edits inside a field object that keeps its identity
# (an ndarray's header reassigned in place, `est.coefs_[0].shape = ...`).
comptime _OWNER_SLOT = "perf3_xseq_owner_fields_v1"
# N137 (ne3-c-cnn, 2026-11-07): the same record, stamped with the model's
# generation word (bindings/py_model_records.mojo: the watched instance
# dictionary) and the content words of the fields, so a hit is one
# generation compare plus native word compares, without the per-field
# identity walk. History lists the call never reads (`loss_curve_`,
# `validation_scores_`) stay out of the content words. Python 3.10 / 3.11
# (generation 0) keep the identity-key record above.
comptime _OWNER_STAMP = "ne3_xseq_owner_stamp_v1"


def _owner_stamp_hit(model: PythonObject, fields: PythonObject) raises -> Bool:
    var stamped = records_stamped_get(RECORDS_PREPARED, model, _OWNER_STAMP)
    return stamped is not None and py_fields(model) is fields


def _owner_stamp_put(model: PythonObject, fields: PythonObject) raises:
    if not (py_fields(model) is fields) or not records_stampable(model):
        return
    var content = ContentRecord()
    var bt = builtin_types()
    var items = py_call(bt[].t_list, py_call(fields.items))
    for i in range(len(items)):  # driver-loop: over the model's stored fields (content words, once per record)
        var name = items[i][0]
        if py_type(name) is bt[].t_str and (String(py=name) == "loss_curve_" or String(py=name) == "validation_scores_"):
            continue
        content_value(content, items[i][1], 0, 4, False)
    _ = records_stamped_put(RECORDS_PREPARED, model, _OWNER_STAMP, content^, PythonObject(True))


def _owner_record_hit(mut mods: NativeModules, model: PythonObject, fields: PythonObject) raises -> Bool:
    if _owner_stamp_hit(model, fields):
        return True
    var record = prepared_get(mods, _OWNER_SLOT, model)
    if record is None:
        return False
    var key = record.downcast_value_ptr[NativeIdentityKey]()
    var offset = 0
    var same = False
    try:
        same = key[].matches_identity(py_type(model), offset)
        same = same and key[].matches_fields(fields, List[String](), offset)
        same = same and key[].complete(offset)
    except:
        same = False
    if not same:
        prepared_drop(mods, _OWNER_SLOT, model)
    return same


def _owner_record_put(mut mods: NativeModules, model: PythonObject, fields: PythonObject, lifecycle: PythonObject) raises:
    var key = NativeIdentityKey(mods)
    key.add_identity(py_type(model))
    key.fields(fields, List[String]())
    if key.retains(model):
        return  # a self-referential field must not keep its weak owner alive
    # A defaultdict can change its own factory in place (the admission
    # checks it), so a model holding one is admitted in full on every call,
    # as bindings/sequential_admission.mojo:375 does. The class comes from
    # the connected lifecycle context (`defaultdict_class`, set by
    # _native_classical_bridge._numpy_free_context): `collections` is not
    # an import-time connected module, so asking native_loaded_module for
    # it raised ImportError on every non-fit call (pass 2, B1/H1).
    var defaultdict = py_get(lifecycle, PythonObject("defaultdict_class"))
    if defaultdict is not None:
        for k in range(len(key.objects)):  # driver-loop: over captured field ownership references
            if py_type(key.objects[k]) is defaultdict:
                return
    prepared_put(mods, _OWNER_SLOT, model, PythonObject(alloc=key^))
    _owner_stamp_put(model, fields)


def xseq_public_owner(model: PythonObject, context: PythonObject, fitting: Bool = True, append_loss: Bool = False) raises -> PythonObject:
    var nk = xseq_keys()
    # Reuse the connected constructor's native storage/ancestry contract, not
    # its execution: methods must reject replaced hooks before any field read.
    var owner_context = py_item(context, nk[].k_xseq_owner_context)
    var fields = _fields(model)
    var plan = _constructor_plan(model, fields, owner_context)
    var bt = builtin_types()
    var missing = py_item(owner_context, nk[].k_missing)
    for name in ["_CELL", "_TASK", "_LOSS_CODE", "_estimator_type"]:  # driver-loop: class metadata consumed by neural execution
        var value = _resolved(py_type(model), PythonObject(name), missing)
        if value is not missing and py_type(value) is not bt[].t_str and py_type(value) is not bt[].t_int:
            raise Error("TypeError: native neural class metadata cannot invoke Python descriptors")
    var lifecycle = py_item(context, nk[].k_xseq_lifecycle_context)
    classical_connect_numpy(lifecycle)
    var names = py_item(plan, nk[].k_names)
    var mods = NativeModules()
    if fitting:
        prepared_drop(mods, _OWNER_SLOT, model)  # the fit replaces the fields
        records_drop(RECORDS_PREPARED, model, _OWNER_STAMP)
    elif _owner_record_hit(mods, model, fields):
        # Every field is the object admitted before. A schedule object can
        # change its own fields in place, so it is admitted again.
        for i in range(len(names)):  # driver-loop: native constructor parameter names
            if String(names[i]) == "lr_schedule":
                var value = py_get(fields, names[i])
                if value is not None:
                    _ = _fields(value)
                opt_schedule(value, py_item(context, nk[].k_optimizer_context))
        return fields
    for i in range(len(names)):  # driver-loop: native constructor parameters before operation coercion
        var value = py_get(fields, names[i])
        if String(names[i]) == "lr_schedule":
            if value is not None:
                _ = _fields(value)
            opt_schedule(value, py_item(context, nk[].k_optimizer_context))
        else:
            classical_admit_value(value, lifecycle)
    for name in ["_mojolearn_fitted", "_mojolearn_fitting", "_y_1d", "_LOSS_CODE", "n_features_in_",  # driver-loop: over consumed or replaced fitted state owners
                 "n_outputs_", "n_layers_", "n_timesteps_", "out_activation_", "params_", "coefs_",
                 "intercepts_", "n_iter_", "loss_", "best_loss_", "t_", "feature_names_in_"]:
        if py_contains(fields, name):
            classical_admit_value(fields[PythonObject(name)], lifecycle)
    if py_contains(fields, nk[].k_loss_curve_):
        var curve = py_item(fields, nk[].k_loss_curve_)
        if append_loss:
            # partial_fit appends to an exact list and never consumes its earlier elements.
            if py_type(curve) is not bt[].t_list:
                raise Error("ValueError: MLP loss_curve_ must be a list before partial_fit")
        else:
            classical_admit_value(curve, lifecycle)
    if not fitting:
        _owner_record_put(mods, model, fields, lifecycle)
    return fields


def xseq_private_input(source: PythonObject, context: PythonObject, name: String) raises -> PythonObject:
    var nk = xseq_keys()
    # Exact ndarray.view is a native C storage operation. It snapshots shape,
    # strides, dtype and the data pointer into a private header, with its base
    # retaining the data owner. Exact-type admission excludes array-finalize
    # callbacks. Array/buffer/sequence conversion already yields native views;
    # giving those their own header keeps the same contract for every input.
    var lifecycle = py_item(context, nk[].k_xseq_lifecycle_context)
    var view = classical_view(source, lifecycle, name)
    if py_type(view) is not py_item(lifecycle, nk[].k_ndarray):
        raise Error("TypeError: native sequence input requires an admitted ndarray view")
    return py_call(py_item(lifecycle, nk[].k_ndarray).view, view)


def _private_argument(source: PythonObject, context: PythonObject, depth: Int = 0) raises -> PythonObject:
    if depth > 64:
        raise Error("TypeError: native sequence input nesting exceeds the supported depth")
    var b = builtin_types()
    var nk = xseq_keys()
    var lifecycle = py_item(context, nk[].k_xseq_lifecycle_context)
    var cls = py_type(source)
    if cls is b[].t_list or cls is b[].t_tuple:
        var items = Python.list()
        for i in range(len(source)):  # driver-loop: snapshot admitted argument container metadata once
            _ = py_call(items.append, _private_argument(source[i], context, depth + 1))
        return items if cls is b[].t_list else py_call(b[].t_tuple, items)
    if (cls is py_item(lifecycle, nk[].k_ndarray) or cls is b[].t_memoryview or cls is b[].t_bytearray
            or cls is py_item(lifecycle, nk[].k_array_type) or cls is py_item(lifecycle, nk[].k_array_class)):
        return xseq_private_input(source, context, "argument")
    return source


def xseq_public_labels(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = xseq_keys()
    return classifier_label_list(py_item(fields, nk[].k_classes_), py_item(context, nk[].k_xseq_lifecycle_context))


def _finite(view: PythonObject, name: String, model_name: String, context: PythonObject) raises:
    # Capture the admitted ndarray's metadata once, then validate its bytes
    # directly. No ndarray copy or CPython-dispatched numerical entry is needed
    # for strided inputs (including negative strides and swapped byte order).
    var dtype = view.dtype
    var code = Int(py=dtype.num)
    if code != 11 and code != 12:
        return
    var width = Int(py=dtype.itemsize)
    var native = Bool(py=dtype.isnative)
    var dimensions = view.shape
    var byte_strides = view.strides
    var shape = List[Int]()
    var strides = List[Int]()
    for axis in range(len(dimensions)):  # small-loop(admitted rank metadata)
        var size = Int(py=dimensions[axis])
        shape.append(size)
        strides.append(Int(py=byte_strides[axis]))
    var address = Int(py=sequential_address(view))
    try:
        host_inference_nd_finite(address, shape, strides, width, native)
    except:
        raise Error(admitted_finite_wording(model_name, name))
    _ = view


def _xseq_method(operation: Int, name: PythonObject, fitting: Bool) raises -> String:
    """The public method an operation runs, for the fitted check's message and
    the output rule of `finish`."""
    if fitting:
        return "fit"
    if operation >= 0:
        if (operation == XSEQ_OPN_RNN_SCORE or operation == XSEQ_OPN_RNN_CLASSIFIER_SCORE
                or operation == XSEQ_OPN_MLP_SCORE or operation == XSEQ_OPN_MLP_CLASSIFIER_SCORE):
            return "score"
        if operation == XSEQ_OPN_RNN_PREDICT_PROBA or operation == XSEQ_OPN_MLP_PREDICT_PROBA:
            return "predict_proba"
        if operation == XSEQ_OPN_RNN_HIDDEN_SEQUENCE:
            return "hidden_sequence"
        return "predict"
    # A name that is not an operation: the suffix rule of the former name test.
    var text = String(py=name)
    if text.endswith("score"):
        return "score"
    if text.endswith("predict_proba"):
        return "predict_proba"
    if text.endswith("hidden_sequence"):
        return "hidden_sequence"
    return "predict"


struct XseqPublicLifecycle(Movable):
    var source: PythonObject
    var original_arguments: PythonObject
    var arguments: PythonObject
    var lifecycle: PythonObject
    var fitting: Bool
    var continuing_mlp: Bool
    var classifier: Bool
    var nested: Bool
    var name: String
    var method: String
    var shape: List[Int]

    def __init__(out self, model: PythonObject, operation: Int, name: PythonObject, args: PythonObject,
                 context: PythonObject) raises:
        # bw2-sequence (2026-11-20): `operation` is the xseq code
        # (bindings/xseq_keys_unpack.mojo). The fit test, the method name and
        # the perceptron test were suffix and prefix tests of the name String
        # on every call; only a name that is not an operation (-1) still
        # reads them from its String, as before.
        var fitting = operation == XSEQ_OPN_RNN_FIT or operation == XSEQ_OPN_MLP_FIT
        var perceptron = operation >= XSEQ_OPN_MLP_FIT and operation <= XSEQ_OPN_MLP_CLASSIFIER_SCORE
        if operation < 0:
            var text = String(py=name)
            fitting = text.endswith("_fit")
            perceptron = text.startswith("mlp_")
        var incremental_mlp = operation == XSEQ_OPN_MLP_FIT and len(args) == 3
        var fields = xseq_public_owner(model, context, fitting, incremental_mlp)
        self.source = args[0]
        self.original_arguments = args  # retain every original owner through finish
        self.arguments = args
        var nk = xseq_keys()
        self.lifecycle = py_item(context, nk[].k_xseq_lifecycle_context)
        self.fitting = fitting
        self.continuing_mlp = incremental_mlp and py_contains(fields, nk[].k_coefs_)
        self.method = _xseq_method(operation, name, fitting)
        self.name = classical_estimator_name(model)
        self.shape = List[Int]()
        var b = native_loaded_module("builtins")
        self.classifier = String(py=py_call(b.getattr, py_type(model), "_estimator_type", "")) == "classifier"
        var depth = py_get(fields, nk[].k__mojolearn_fitting, PythonObject(0))
        if py_type(depth) is not b.int:
            raise Error("TypeError: native fit depth must be an exact integer")
        self.nested = Int(py=depth) > 0
        if self.fitting and self.source is None and len(args) > 9 and args[9] is not None:
            # fit(source=) / partial_fit(source=) (lane stream-fits): the BatchSource holds X and y; the arguments
            # go through as they are, and the fit door admits the exact handle and refuses X and y beside it
            # (providers/python/member_rnn_boundary_door.mojo _rnn_public_fit_source). w3-integrate-10: X None was refused here
            # as an array before the door was reached.
            return
        if not self.fitting:
            classical_require_fitted(model, False, self.method, self.lifecycle)
        # N137: `xseq_public_owner` above connected this same lifecycle
        # context (its second connection per call is gone).
        classical_refuse_sparse(self.source, self.name)
        var x = xseq_private_input(self.source, context, "X")
        var prepared = Python.list(x)
        for i in range(1, len(args)):  # driver-loop: snapshot targets/weights before validation and native execution
            classical_admit_value(args[i], self.lifecycle)
            var value = args[i]
            if i == 1 and not self.classifier and value is not None:
                value = xseq_private_input(value, context, "y")
            else:
                value = _private_argument(value, context)
            _ = py_call(prepared.append, value)
        self.arguments = prepared
        if self.nested:
            return
        var kind = String(py=x.dtype.kind)
        if kind == "c":
            raise Error("Complex data not supported: " + self.name + " got a complex X.")
        var dimensions = x.shape
        for axis in range(len(dimensions)):  # small-loop(public input rank metadata)
            self.shape.append(Int(py=dimensions[axis]))
        var rank = len(self.shape)
        if kind == "b" or kind == "i" or kind == "u" or kind == "f":
            if rank < 2:
                raise Error("Expected 2D array, got " + String("scalar" if rank == 0 else "1D") + " array instead (shape="
                    + String(py=py_call(b.repr, dimensions)) + "). " + RESHAPE_HINT)
            if rank == 2 and (self.shape[0] == 0 or self.shape[1] == 0):
                raise Error("Found array with 0 " + String("sample(s)" if self.shape[0] == 0 else "feature(s)")
                    + " (shape=" + String(py=py_call(b.repr, dimensions)) + ") while a minimum of 1 is required by " + self.name + ".")
        if perceptron:
            _finite(x, "X", self.name, context)
        if rank == 2 and (not self.fitting or self.continuing_mlp):
            var columns = py_get(fields, nk[].k_n_features_in_)
            if py_type(columns) is b.int:
                classical_check_width(self.shape[1], Int(py=columns), self.name)
            estimator_feature_check(model, fields, self.source, self.lifecycle)
        if self.fitting:
            var source_y = args[1]
            if source_y is None:
                raise Error(self.name + " requires y to be passed, but the target y is None.")
            var y = prepared[1]
            if self.classifier:
                lda_native_labels(y, self.lifecycle, True, self.name)
                if incremental_mlp and prepared[2] is not None:
                    var classes = prepared[2]
                    if len(labels_shape_of(classes, self.lifecycle)) != 1:
                        raise Error("ValueError: classes must be a one-dimensional list of possible labels")
                    lda_native_labels(classes, self.lifecycle, True, self.name)
            var target_shape = labels_shape_of(y, self.lifecycle)
            if rank > 0 and len(target_shape) > 0 and self.shape[0] != target_shape[0]:
                raise Error("Found input variables with inconsistent numbers of samples: [" + String(self.shape[0]) + ", " + String(target_shape[0]) + "]")
            # String labels remain in their native container for the label
            # encoder. Numeric targets retain the former column-warning path.
            if not self.classifier:
                if String(py=y.dtype.kind) == "c":
                    raise Error("Complex data not supported: " + self.name + " got a complex y.")
                _finite(y, "y", self.name, context)
            if len(target_shape) == 2 and target_shape[1] == 1 and py_type(source_y) is not b.list and py_type(source_y) is not b.tuple and py_type(source_y) is not b.memoryview:
                if not self.classifier:
                    classical_warn_column(self.lifecycle)
                # This is the captured target header, never source_y again.
                y = py_call(classical_view(y, self.lifecycle, "y").reshape, Python.tuple(-1))
            py_setitem(prepared, 1, y)

    def refusal(self, problem: Error) -> Error:
        # Preserve _sk_validate.reraise's single-sample/feature explanation;
        # a device failure or a typed API refusal is never relabeled as data.
        var text = String(problem)
        if self.nested or not self.fitting or len(self.shape) != 2:
            return Error(text)
        if (text.find("device_context") >= 0 or text.find("CUDA") >= 0 or text.find("HIP") >= 0
            or text.find("hipError") >= 0 or text.find("Metal") >= 0 or text.find("MTL") >= 0):
            return Error(text)
        if (text.startswith("TypeError:") or text.startswith("RuntimeError:") or text.startswith("ImportError:")
            or text.startswith("NotImplementedError:") or text.startswith("AttributeError:")
            or text.startswith("IndexError:") or text.startswith("OverflowError:")):
            return Error(text)
        if self.shape[0] == 1:
            return Error(self.name + " cannot be fit on n_samples=1: " + text)
        if self.shape[1] == 1 and not text.startswith("ZeroDivisionError:"):
            return Error(self.name + " cannot be fit on n_features=1: " + text)
        return Error(text)

    def finish(self, model: PythonObject, result: PythonObject, context: PythonObject) raises -> PythonObject:
        var nk = xseq_keys()
        if self.fitting:
            # A later incremental batch checks the original feature names, then preserves them.
            if self.nested or self.continuing_mlp:
                py_setitem(py_fields(model), nk[].k__mojolearn_fitted, PythonObject(True))
            else:
                estimator_fit_complete(model, self.source, self.classifier, self.lifecycle)
            return result
        # predict has one result for every caller (Andrew, 2026-11-22, lane
        # predict-dtype): the network's float32 values, with no caller test
        # and no float64 widening pass into a second buffer.
        return result
