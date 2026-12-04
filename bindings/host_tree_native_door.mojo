# SPDX-License-Identifier: Apache-2.0
# Whole-operation CPU tree inference: native input admission, saved-state
# validation, buffer ownership, kernel calls and completed output publication.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import PyObjectPtr, GILReleased
from bindings.py_cpython_table import cpython_table
from bindings.native_loaded_module_door import NativeModules
from bindings.trees_side_records_unpack import trees_side_get, trees_side_put, trees_key_value, trees_key_same
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_contains
from bindings.sequential_description_unpack import sequential_fields
from bindings.sequential_admission_door import _ordinary_torch, _one_of
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_input, classical_address, classical_is_array, classical_is_f32, classical_cast_kind, classical_c_order, classical_wrap_array
from bindings.classical_pandas_door import classical_admit_value, native_pandas_exact, native_pandas_f32
from bindings.native_torch_admission_door import native_torch_numpy
# Lane family-host-split-1 (2026-11-28): read from the modules that define them, not through
# bindings/host_archive_native_door.mojo (the loader of every family's saved model), which this door no longer imports.
from bindings.host_input_native_door import host_archive_check_layout, host_archive_class_values
from bindings.host_array_native_pack import host_archive_typed
from bindings.host_archive_helpers_door import host_archive_gbdt_state, host_archive_category_map
from bindings.host_archive_lifetime_door import host_archive_finalize
from bindings.native_numpy_metadata_unpack import native_numpy_dtype
from core.scaler_fit_impl import scaler_cast
from bindings.admitted_input_run import RESHAPE_HINT
from core.host_tree_impl import host_label_first_unconverted, host_label_gather_i64, host_label_gather_f64, host_tree_widen, host_tree_argmax
from core.sha256 import Sha256
from core.host_entry_table import HostEntryKey, FH_RF_PREDICT_PROBA, FH_RF_PREDICT_REG, FH_ET_PREDICT
from core.entry_table import EntryRef
from core.host_entry_table_calls import fh_ref, fh_vote, fh_groves_prepare, fh_groves_predict
from bindings.host_tree_archive_keys_unpack import host_tree_archive_keys
from bindings.py_balanced import py_item
from bindings.gbdt_importances_pack import GBDT_IMPORTANCES_FIELD, gbdt_importances_read
from bindings.host_input_native_door import host_tree_input, host_tree_cast, host_tree_constructor_fields, host_tree_scalar


def host_tree_key(context: PythonObject) raises -> EntryRef:
    """The resolved host entry (lane entry-table-zero-alloc: resolved here
    once per operation, the table refusals raise here) of the forest host
    image connected at import
    (the archive bridge records it as `host_tree_native_key`): the CPU tree
    operations run through that image's published native entry
    (core/host_entry_table_calls.mojo), not through its Python exports."""
    var nk = host_tree_archive_keys()
    var key = py_get(context, nk[].k_host_tree_native_key)
    if key is None:
        raise Error("ImportError: the CPU tree binding publishes no native entry table")
    return fh_ref(HostEntryKey(Int(py=key[0]), Int(py=key[1])))


def host_tree_array(fields: PythonObject, name: String, dtype: String, context: PythonObject) raises -> PythonObject:
    var nk = host_tree_archive_keys()
    var value = fields[name]
    if py_type(value) is not py_item(context, nk[].k_array_class):
        raise Error("TypeError: stored tree arrays must be native mojolearn Arrays")
    if String(value.dtype) != dtype or Int(py=value.ndim) != 1 or String(value.order) != "C":
        raise Error("stored tree field " + name + " must be a C-order " + dtype + " vector")
    return value


comptime _HOST_TREE_FIELDS_SLOT = "host_tree_fields_v1"


def host_tree_fields(model: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = host_tree_archive_keys()
    host_archive_check_layout(py_type(model), context)
    var b = builtin_types()
    var mro = py_call(py_item(b[].t_type.__dict__, nk[].k___mro__).__get__, py_type(model))
    var known = False
    for i in range(len(mro)):  # driver-loop: connected CPU tree class ancestry
        known = known or mro[i] is py_item(context, nk[].k_host_tree_classes)[0] or mro[i] is py_item(context, nk[].k_host_tree_classes)[1]
    if not known:
        raise Error("TypeError: this operation requires a connected CPU tree model")
    var fields = sequential_fields(model)
    var keys = py_call(b[].t_list, fields.keys())
    # p3-trees: the stored values are admitted once per stored state. The
    # identities an admission reads (exact scalars, exact containers item by
    # item) are recorded in the native side table; while they match, only
    # values whose admission depends on more than identity (Arrays,
    # ndarrays, other objects: the residual) are admitted again. Any
    # assignment, added or removed field or exact-container edit changes the
    # key and the full admission runs in its original order.
    var mods = NativeModules()
    var record = Python.list()
    var residual = Python.list()
    var recordable = True
    for i in range(len(keys)):  # driver-loop: stored native tree state names
        if py_type(keys[i]) is not b[].t_str:
            raise Error("TypeError: tree state names must be native strings")
        var key = String(keys[i])
        _ = py_call(record.append, keys[i])
        if key != "_binding" and key != "_groves" and recordable:
            if not trees_key_value(mods, record, residual, fields[key], 0):
                recordable = False
    var held = trees_side_get(_HOST_TREE_FIELDS_SLOT, model) if recordable else PythonObject(None)
    if held is not None and trees_key_same(held, record):
        for i in range(len(residual)):  # driver-loop: stored values admitted by more than identity
            classical_admit_value(residual[i][0], context, Int(py=residual[i][1]))
    else:
        for i in range(len(keys)):  # driver-loop: stored native tree state names
            var key = String(keys[i])
            if key != "_binding" and key != "_groves":
                classical_admit_value(fields[key], context)
        if recordable:
            _ = trees_side_put(_HOST_TREE_FIELDS_SLOT, model, record)
    if py_item(fields, nk[].k__binding) is not py_item(context, nk[].k_host_archive_forest_binding):
        raise Error("TypeError: tree state must retain its connected CPU binding")
    return fields


def host_tree_groves(fields: PythonObject, addresses: List[Int], context: PythonObject) raises -> PythonObject:
    var nk = host_tree_archive_keys()
    var b = builtin_types()
    var cached = py_item(fields, nk[].k__groves)
    if cached is not None:
        if py_type(cached) is not b[].t_tuple or len(cached) != 2 or py_type(cached[0]) is not b[].t_int or cached[1] is not None:
            raise Error("TypeError: CPU groves require a native lifetime handle")
        return cached[0]
    var family = 0 if String(py_item(fields, nk[].k_family)) == "rf" else 1
    # The grove operations hold the GIL: a handle is never released under a
    # running prediction (the binding's contract).
    var token = PythonObject(fh_groves_prepare(host_tree_key(context), addresses, Int(py=py_item(fields, nk[].k__n_trees)),
        Int(py=py_item(fields, nk[].k_n_features_in_)), Int(py=py_item(fields, nk[].k__num_outputs)), Int(py=py_item(fields, nk[].k__colid).size), family))
    py_setitem(fields, nk[].k__groves, Python.tuple(token, PythonObject(None)))
    return token


def host_tree_vote(fields: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = host_tree_archive_keys()
    var model_owner = fields
    var x = host_tree_input(source, context)
    var rows = Int(py=x.shape[0])
    var features = Int(py=x.shape[1])
    if features != Int(py=py_item(fields, nk[].k_n_features_in_)):
        raise Error("X feature count differs from the fitted model")
    var outputs = Int(py=py_item(fields, nk[].k__num_outputs))
    if outputs < 1:
        raise Error("stored forest output count must be positive")
    var key = host_tree_key(context)
    var addresses = List[Int](capacity=7)
    var names = Python.tuple("_offsets", "_colid", "_quesval", "_left_child", "_leaves")
    for i in range(5):  # driver-loop: the five fixed forest model buffers
        var array = host_tree_array(fields, String(names[i]), "<f4" if i == 2 or i == 4 else "<i4", context)
        addresses.append(Int(py=classical_address(array)))
    # edge-hunt-trees round 2 (2026-12-02): the vote and the groves read the five arrays through bare addresses with
    # the tree count from `_n_trees` and the node count from `_colid`. The constructor checks their sizes against each
    # other, but a restored state (`host_tree_setstate` updates the fields as given) or a reassigned array did not, and
    # a short `_offsets`, `_quesval`, `_left_child` or `_leaves` was read past its end. The constructor's check, here
    # per predict: five size words and one offset word, no per-row work.
    var n_trees = Int(py=py_item(fields, nk[].k__n_trees))
    var n_nodes = Int(py=py_item(fields, nk[].k__colid).size)
    if (n_trees < 1 or Int(py=py_item(fields, nk[].k__offsets).size) != n_trees + 1 or n_nodes < n_trees
            or Int(py=py_item(fields, nk[].k__quesval).size) != n_nodes
            or Int(py=py_item(fields, nk[].k__left_child).size) != n_nodes
            or Int(py=py_item(fields, nk[].k__leaves).size) != n_nodes * outputs
            or Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addresses[0])[n_trees]) != n_nodes):
        raise Error("forest model array shapes do not match metadata")
    var out = host_archive_typed(Python.tuple(rows, outputs), "<f4", py_item(context, nk[].k_output_context))
    var x_addr = Int(py=classical_address(x))
    var out_addr = Int(py=classical_address(out))
    var family = 0 if String(py_item(fields, nk[].k_family)) == "rf" else 1
    var wrote = 0
    if String(py_item(fields, nk[].k__inference_engine)) == "parallel_groves":
        var token = Int(py=host_tree_groves(fields, addresses, context))
        wrote = fh_groves_predict(key, token, x_addr, out_addr, rows, features, outputs, family)
    else:
        var op = FH_ET_PREDICT
        if family == 0:
            op = FH_RF_PREDICT_PROBA if Bool(py=py_item(fields, nk[].k_is_classifier)) else FH_RF_PREDICT_REG
        addresses.append(x_addr)
        addresses.append(out_addr)
        with GILReleased(Python()):
            wrote = fh_vote(key, op, addresses, rows, features, n_trees, outputs, n_nodes)
    # Pointer lists do not retain the buffers they name. In particular, x
    # can be the sole owner of a native cast/copy, rather than a caller's
    # ndarray. Its lifetime must include the consuming native call.
    _ = x^
    _ = model_owner^
    _ = addresses^
    if wrote != rows:
        raise Error("RuntimeError: forest prediction did not write every input row")
    return out


def host_tree_wide(value: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = host_tree_archive_keys()
    var owner = value
    var out = host_archive_typed(value.shape, "<f8", py_item(context, nk[].k_output_context))
    host_tree_widen(Int(py=classical_address(value)), Int(py=value.size), Int(py=classical_address(out)))
    _ = owner^
    return out


def host_tree_labels(classes: PythonObject, vote: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = host_tree_archive_keys()
    var vote_owner = vote
    var bt = builtin_types()
    if py_type(classes) is not bt[].t_list or len(classes) != Int(py=vote.shape[1]):
        raise Error("stored forest classes do not match its output count")
    classical_admit_value(classes, context)
    var integers = True
    var numbers = True
    var fits = True
    for i in range(len(classes)):  # driver-loop: distinct saved class label metadata
        var cls = py_type(classes[i])
        var integer = _one_of(cls, py_item(context, nk[].k_integer_types)) and cls is not bt[].t_bool
        var number = integer or cls is bt[].t_float
        if not number and _one_of(cls, py_item(context, nk[].k_scalar_types)):
            var kind = String(classes[i].dtype.kind)
            integer = kind == "i" or kind == "u"
            number = integer or kind == "f"
        integers = integers and integer
        numbers = numbers and number
        if integer:
            var value = py_call(bt[].t_int, classes[i])
            fits = fits and Bool(py=value >= PythonObject(-9223372036854775807 - 1)) and Bool(py=value <= PythonObject(9223372036854775807))
    var rows = Int(py=vote.shape[0])
    var indices = host_tree_argmax(Int(py=classical_address(vote)), rows, Int(py=vote.shape[1]))
    _ = vote_owner^
    if (integers and fits) or (numbers and not integers):
        # Each saved class is converted once (the same int()/float() of the
        # same object the per-row conversion made), then the rows are gathered
        # from native words: no Python object per predicted row, same bits.
        # A class that fails to convert raises only when a row selects it, as
        # before (integer classes were all range-checked above).
        var k = len(classes)
        var words_i = List[Int64](length=k, fill=0)
        var words_f = List[Float64](length=k, fill=0.0)
        var converted = List[Bool](length=k, fill=True)
        for c in range(k):  # driver-loop: over the saved class labels (model structure)
            try:
                if integers:
                    words_i[c] = Int64(Int(py=classes[c]))
                else:
                    words_f[c] = Float64(py=classes[c])
            except:
                converted[c] = False
        var failed = host_label_first_unconverted(indices, converted)
        if failed >= 0:
            # Re-run the selected class's conversion for its own error.
            if integers:
                _ = Int(py=classes[indices[failed]])
            else:
                _ = Float64(py=classes[indices[failed]])
            raise Error("TypeError: a saved class label has no native numeric word")
        var out = host_archive_typed(Python.tuple(rows), "<i8" if integers else "<f8", py_item(context, nk[].k_output_context))
        if integers:
            host_label_gather_i64(indices, words_i, Int(py=classical_address(out)))
        else:
            host_label_gather_f64(indices, words_f, Int(py=classical_address(out)))
        _ = out  # keep the Python object alive through the native gather above
        return out
    # p3-trees: the k saved class objects are read once and the n output
    # slots filled in one PyList_New(n) (PyList_SetItem with a new
    # reference), not one Python index and one bound append per row.
    var k = len(classes)
    var labels = List[PythonObject]()
    for c in range(k):  # driver-loop: over the saved class labels (model structure)
        labels.append(classes[c])
    ref cpy = Python().cpython()
    var raw = cpy.lib.get_function[PyObjectPtr]("PyList_New")(rows)
    if not raw:
        raise cpy.unsafe_get_error()
    var out = PythonObject(from_owned=raw)
    var table = cpython_table()
    for i in range(rows):  # driver-loop: publish completed native string/bool/large-integer labels
        var code = indices[i]
        if code < 0 or code >= k:
            raise Error("IndexError: list index out of range")
        if table[].PyList_SetItem(out._obj_ptr, i, cpy.Py_NewRef(labels[code]._obj_ptr)) != 0:
            raise cpy.unsafe_get_error()
    _ = labels^
    return out


# TOMBSTONE (wave 4g, lane typed-core-L3): `host_gbdt_predict` and `_host_gbdt_run` (HostGBDT's predict UNPACK
# and RUN, and the `host_tree_ctr_predict` operation GradientBoosting's CPU CTR route called) are deleted: both
# callers run the Gbdt member's CPU CTR apply (gbdt/gbdt_member.mojo `_apply_host_ctr`, moved unchanged in wave
# 4f) through providers/python/member_gbdt_host_public_door.mojo and member_gbdt_public_door.mojo. Code
# recoverable at the parent of the commit that removed it.


def host_tree_initialize_forest(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    var nk = host_tree_archive_keys()
    var fields = host_tree_constructor_fields(model, context)
    var b = Python.import_module("builtins")
    var estimator = args[0]
    var engine = args[11]
    if py_type(estimator) is not b.str or not py_contains(py_item(context, nk[].k_host_archive_forest_estimators), estimator):
        raise Error("not a forest estimator this loader reads")
    if py_type(engine) is not b.str or (String(engine) != "sequential" and String(engine) != "parallel_groves"):
        raise Error("inference_engine must be sequential or parallel_groves")
    var metadata = py_item(context, nk[].k_host_archive_forest_estimators)[estimator]
    var classifier = Bool(py=metadata[1])
    var names = Python.tuple("_offsets", "_colid", "_quesval", "_left_child", "_leaves")
    var arrays = Python.dict()
    for i in range(5):  # driver-loop: fixed constructor buffer fields
        py_setitem(arrays, names[i], args[i + 1])
        _ = host_tree_array(arrays, String(names[i]), "<f4" if i == 2 or i == 4 else "<i4", context)
    for i in range(6, 9):  # driver-loop: positive constructor dimensions
        if py_type(args[i]) is not b.int or Bool(py=args[i] < PythonObject(1)):
            raise Error("forest features, trees and outputs must be positive ints")
    var features = Int(py=args[6])
    var trees = Int(py=args[7])
    var outputs = Int(py=args[8])
    var nodes = Int(py=args[2].size)
    if Int(py=args[1].size) != trees + 1 or nodes < trees or Int(py=args[3].size) != nodes or Int(py=args[4].size) != nodes or Int(py=args[5].size) // outputs != nodes or Int(py=args[5].size) % outputs != 0:
        raise Error("forest model array shapes do not match metadata")
    if Int(py=args[1]._mv[0]) != 0 or Int(py=args[1]._mv[trees]) != nodes:
        raise Error("forest model array shapes do not match metadata")
    var classes = Python.list()
    if classifier:
        var labels = args[9]
        if labels is None:
            raise Error("a classifier archive must carry num_outputs classes")
        if py_type(labels) is py_item(context, nk[].k_array_class):
            if Int(py=labels.ndim) != 1:
                raise Error("forest class labels must be a native vector")
            classes = host_archive_class_values(labels, context)
        elif py_type(labels) is b.list or py_type(labels) is b.tuple or py_type(labels) is b.str or py_type(labels) is b.bytes or py_type(labels) is b.bytearray or py_type(labels) is py_get(context, nk[].k_ndarray):
            # Exact ndarray indexing and native sequence indexing hold element
            # references; they do not run Array.__iter__ or user protocols.
            for i in range(len(labels)):  # driver-loop: distinct constructor class labels
                var label = labels[i]
                classical_admit_value(label, context)
                _ = py_call(classes.append, label)
        else:
            raise Error("TypeError: class labels require a native sequence or array")
        if len(classes) != outputs:
            raise Error("a classifier archive must carry num_outputs classes")
    elif outputs != 1:
        raise Error("a regressor archive must carry one output")
    var module = py_item(context, nk[].k_host_archive_forest_binding)
    if module is None:
        raise Error("ImportError: " + String(py_item(context, nk[].k_host_archive_forest_binding_error)))
    if String(engine) == "parallel_groves" and not Bool(py=py_item(context, nk[].k_host_archive_forest_has_groves)):
        raise Error("RuntimeError: forest host binding predates the parallel_groves engine")
    # Reinitialization drops a previous native grove snapshot exactly once.
    host_archive_finalize(model, context)
    py_setitem(fields, nk[].k_estimator, estimator)
    py_setitem(fields, nk[].k_family, metadata[0])
    py_setitem(fields, nk[].k_is_classifier, classifier)
    py_setitem(fields, nk[].k_device, args[10])
    py_setitem(fields, nk[].k__inference_engine, engine)
    py_setitem(fields, nk[].k__groves, PythonObject(None))
    _ = py_call(fields.update, arrays)
    py_setitem(fields, nk[].k_n_features_in_, features)
    py_setitem(fields, nk[].k__n_trees, trees)
    py_setitem(fields, nk[].k__num_outputs, outputs)
    py_setitem(fields, nk[].k__binding, module)
    if classifier:
        py_setitem(fields, nk[].k_classes_, classes)
        py_setitem(fields, nk[].k_n_classes_, len(classes))


def host_tree_initialize_gbdt(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    var nk = host_tree_archive_keys()
    var fields = host_tree_constructor_fields(model, context)
    var b = Python.import_module("builtins")
    var estimator = args[7]
    if py_type(estimator) is not b.str or not py_contains(py_item(context, nk[].k_host_archive_gbdt_estimators), estimator):
        raise Error("not a gradient boosting class this loader reads")
    for i in range(5):  # driver-loop: native constructor scalar conversions
        host_tree_scalar(args[i], context)
    host_tree_scalar(args[6], context)
    var loss = py_call(b.str, args[0])
    var text = py_call(b.str, args[1])
    var losses = py_item(context, nk[].k_host_archive_gbdt_estimators)[estimator]
    if losses is not None and not py_contains(losses, loss):
        raise Error("a " + String(estimator) + " archive with loss " + String(loss) + "; that class saves " + String(py=py_call(PythonObject(", ").join, losses)) + " only")
    var state = host_archive_gbdt_state(text, py_item(context, nk[].k_output_context))
    if Int(py=py_call(b.int, args[2])) != Int(py=py_item(state, nk[].k_n_input_features)):
        raise Error("archive feature count disagrees with model text")
    if Int(py=py_call(b.int, args[3])) != Int(py=py_item(state, nk[].k_dim)):
        raise Error("archive approx_dim disagrees with model text")
    if args[6] is not None and Float64(py=py_call(b.float, args[6])) != Float64(py=py_item(state, nk[].k_bias)):
        raise Error("archive bias disagrees with model text")
    var classes = PythonObject(None) if args[4] is None else py_call(b.int, args[4])
    var module = py_item(context, nk[].k_host_archive_forest_binding)
    if module is None:
        raise Error("ImportError: " + String(py_item(context, nk[].k_host_archive_forest_binding_error)))
    py_setitem(fields, nk[].k_estimator, estimator)
    py_setitem(fields, nk[].k_loss, loss)
    py_setitem(fields, nk[].k_numeric_mode, args[5])
    py_setitem(fields, nk[].k_model_, text)
    py_setitem(fields, nk[].k__arrays, state)
    py_setitem(fields, nk[].k_n_features_in_, py_item(state, nk[].k_n_input_features))
    py_setitem(fields, nk[].k_n_model_columns_, py_item(state, nk[].k_n_features))
    py_setitem(fields, nk[].k_approx_dim_, py_item(state, nk[].k_dim))
    py_setitem(fields, nk[].k_bias_, py_item(state, nk[].k_bias))
    py_setitem(fields, nk[].k_n_classes_, classes)
    py_setitem(fields, nk[].k_is_classifier, py_contains(py_item(context, nk[].k_host_archive_gbdt_classification_losses), loss))
    py_setitem(fields, nk[].k_has_proba, py_contains(py_item(context, nk[].k_host_archive_gbdt_proba_losses), loss))
    # fx-hostgbdt: the optional category map (`GradientBoosting.category_map_`),
    # admitted by the file loader's one reader (exact int64 words, never
    # cast); its layout is checked against the fitted width at the first
    # predict, as GradientBoosting checks it.
    # The field is held only for a model with a map, so a model without
    # one keeps its stored state (and the per-call field admission of
    # host_tree_fields) exactly as before.
    if len(args) > 8 and args[8] is not None:
        var one = Python.dict()
        py_setitem(one, nk[].k_category_map, args[8])
        py_setitem(fields, nk[].k_category_map_, host_archive_category_map(one, context))
    py_setitem(fields, nk[].k__binding, module)


def host_tree_prepare(args: PythonObject, context: PythonObject) raises:
    """Every host tree operation's admission before its own work (the label scalar types, `args`), shared by
    `host_tree_operation` and HostGBDT's public predicts (providers/python/member_gbdt_host_public_door.mojo,
    wave 4g): moved unchanged."""
    var nk = host_tree_archive_keys()
    classical_connect_numpy(context)
    # NumPy string/byte labels also expose native scalar slots. Connect their
    # exact loaded types without a Python setup callback or ndarray iteration.
    var numpy = py_get(py_item(context, nk[].k_modules), nk[].k_numpy)
    # p3-trees: once connected, the scalar type tuple this wrote is recorded
    # in the context; while context["scalar_types"] is still that tuple, the
    # list copy, the two np.dtype() calls and the context write are skipped.
    var connected = py_get(context, nk[].k__host_tree_scalar_types)
    if numpy is not None and py_type(numpy) is py_item(context, nk[].k_native_module_type) and not (
            connected is not None and connected is py_item(context, nk[].k_scalar_types)):
        var scalars = py_call(builtin_types()[].t_list, py_item(context, nk[].k_scalar_types))
        var dtype_class = native_numpy_dtype(context)
        var codes = Python.tuple("U", "S")
        for i in range(2):  # driver-loop: fixed native label scalar ABI types
            var cls = py_call(dtype_class, codes[i]).type
            if not _one_of(cls, py_item(context, nk[].k_scalar_types)):
                _ = py_call(scalars.append, cls)
        var connected_types = py_call(builtin_types()[].t_tuple, scalars)
        py_setitem(context, nk[].k_scalar_types, connected_types)
        py_setitem(context, nk[].k__host_tree_scalar_types, connected_types)
    classical_admit_value(args, context)


def host_tree_operation(model: PythonObject, operation: String, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """A host tree operation but a predict (bindings/classical_trees_door.mojo sends `host_tree_predict`,
    `host_tree_proba` and `host_tree_vote` to providers/python/member_gbdt_host_public_door.mojo)."""
    var nk = host_tree_archive_keys()
    host_tree_prepare(args, context)
    if operation == "host_tree_init_forest":
        host_tree_initialize_forest(model, args, context)
        return PythonObject(None)
    if operation == "host_tree_init_gbdt":
        host_tree_initialize_gbdt(model, args, context)
        return PythonObject(None)
    if operation == "host_tree_parse":
        host_tree_scalar(args[0], context)
        var text = py_call(builtin_types()[].t_str, args[0])
        return host_archive_gbdt_state(text, py_item(context, nk[].k_output_context))
    # TOMBSTONE (wave 4g): `host_tree_ctr_predict` and `host_tree_ctr_dim` (the `_gbdt_host` Python entries
    # `gbdt_ctr_predict` / `gbdt_ctr_model_dim`) are deleted: no public method reaches them since wave 4f.
    if operation == "host_tree_setstate":
        host_archive_check_layout(py_type(model), context)
        if py_type(args[0]) is not builtin_types()[].t_dict:
            raise Error("TypeError: saved tree state must be a native dictionary")
        var restored = sequential_fields(model)
        _ = py_call(restored.update, args[0])
        py_setitem(restored, nk[].k__binding, py_item(context, nk[].k_host_archive_forest_binding))
        _ = host_tree_fields(model, context)
        return PythonObject(None)
    var fields = host_tree_fields(model, context)
    return host_tree_fitted_operation(model, fields, py_contains(fields, nk[].k__arrays), operation, args, context)


def host_tree_fitted_operation(model: PythonObject, fields: PythonObject, gbdt: Bool, operation: String,
    args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The operations of a constructed host tree model on its admitted `fields` (`host_tree_fields`); `gbdt`:
    a HostGBDT (its `_arrays` held). A HostGBDT's predicts are the Gbdt member's (wave 4g,
    providers/python/member_gbdt_host_public_door.mojo): this door serves only a HostForest's."""
    var nk = host_tree_archive_keys()
    if operation == "host_tree_getstate":
        var state = py_call(builtin_types()[].t_dict, fields)
        py_setitem(state, nk[].k__groves, PythonObject(None))
        _ = py_call(state.pop, "_binding", PythonObject(None))
        return state
    if operation == "host_tree_count":
        return py_item(py_item(fields, nk[].k__arrays), nk[].k_n_trees) if gbdt else py_item(fields, nk[].k__n_trees)
    if operation == "host_tree_engine":
        return PythonObject("sequential") if gbdt else py_item(fields, nk[].k__inference_engine)
    if operation == "host_tree_importances":
        # lane mf-imp6: HostGBDT.feature_importances_, the fit's importances
        # saved with the model (bindings/gbdt_importances_pack.mojo)
        if not gbdt:
            raise Error("AttributeError: '" + String(py_type(model).__name__) + "' object has no attribute "
                        + "'feature_importances_'")
        if py_get(fields, PythonObject(GBDT_IMPORTANCES_FIELD)) is None:
            raise Error("AttributeError: this " + String(py_type(model).__name__) + " holds no "
                        + "feature_importances_: its model was saved without them (built from model text, "
                        + "not by GradientBoosting.save after a fit)")
        return gbdt_importances_read(model, fields, py_item(context, nk[].k_output_context))
    if operation == "host_tree_hash":
        var hash = Sha256()
        if gbdt:
            hash.update_text(String(py_item(fields, nk[].k_model_)))
            # fx-hostgbdt: the category map is part of the model a
            # prediction uses (raw categorical values -> codes); a model
            # without one hashes its text only, as before.
            var category_map = py_get(fields, nk[].k_category_map_)
            if category_map is not None:
                hash.update(Int(py=classical_address(category_map)), Int(py=category_map.nbytes))
                _ = category_map  # keep the Python object alive through the native read above
        else:
            var names = Python.tuple("_offsets", "_colid", "_quesval", "_left_child", "_leaves")
            for i in range(5):  # driver-loop: the fixed forest model hash fields
                var value = host_tree_array(fields, String(names[i]), "<f4" if i == 2 or i == 4 else "<i4", context)
                hash.update(Int(py=classical_address(value)), Int(py=value.nbytes))
        return PythonObject(hash.hexdigest())
    var probability = operation == "host_tree_proba"
    # TOMBSTONE (wave 4g, lane typed-core-L3): HostGBDT's predict / predict_proba branch here (`host_gbdt_predict`,
    # the multiclass and has_proba refusals, `host_tree_wide` + FH_GBDT_SIGMOID_PAIR) moved onto the Gbdt member
    # (providers/python/member_gbdt_host_public_door.mojo; gbdt/gbdt_member.mojo kind 5, THE CPU CTR APPLY).
    # Code recoverable at the parent of the commit that removed it.
    if gbdt:
        raise Error("TypeError: a HostGBDT predict is served by the Gbdt member")
    if probability and not Bool(py=py_item(fields, nk[].k_is_classifier)):
        raise Error("AttributeError: this forest regressor has no predict_proba")
    var vote = host_tree_vote(fields, args[0], context)
    if operation == "host_tree_vote":
        return vote
    if probability:
        return vote if String(py_item(fields, nk[].k_family)) == "rf" else host_tree_wide(vote, context)
    # predict returns what the saving estimator's predict returns, for every
    # caller (Andrew, 2026-11-22, lane predict-dtype): the labels, or the
    # forest's float32 mean vote for both families with no float64 widening
    # pass, as a NumPy view when NumPy is loaded.
    if Bool(py=py_item(fields, nk[].k_is_classifier)):
        var labels = host_tree_labels(py_item(fields, nk[].k_classes_), vote, context)
        return classical_input(labels, context, "prediction") if classical_is_array(labels, context) else labels
    var flat = classical_wrap_array(vote._store, Python.tuple(vote.shape[0]), "<f4", "C", py_item(context, nk[].k_output_context))
    return classical_input(flat, context, "prediction")
