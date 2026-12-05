# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`ImportedTreeModel` (python/mojolearn/_trees_import.py; lane gbdt-import-1,
2026-11-29): each public method is one call here, by its leaf code
(`trees_import_*`, bindings/operation_names_trees.mojo, numbered after every
older trees leaf and tested last in bindings/trees_public_native_door.mojo,
so no existing operation pays a compare for it).

UNPACK: the constructor's words (exact str and bool admission, the format,
the device) and the predict words (flags, ranges, the missing value); X is
admitted and copied once into float32 C order (the TreeExplainer admission,
`_snapshot`). RUN: the x_trees glue operations XT_IMPORT_LOAD (the parse
and, on a GPU image, the one upload), XT_IMPORT_TEXTS (the stored objective
and feature names) and XT_IMPORT_PREDICT (the kernels), through the glue
entry of the image whose key the constructor reads from the table set the
model's device names, so no predict call reads the device (lane
typed-core-L9 wave 6: these were by-name exports called with boxed Python
values). PACK:
the output Array and its shape. The model lives in the table's native
registry under a handle; the owner (`TreeShapOwner`, the explainer's cache
owner type, reused: a handle and its release entry) releases it on close,
on reinitialization and when the model is collected."""
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_get, py_setitem
from bindings.mode_metadata_native_door import _fields
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_attributes_door import classical_check_layout
from bindings.trees_public_inputs_door import trees_table, trees_address, trees_reshape
from bindings.py_cpython_table import cpython_table
from bindings.cpython_utf8_unpack import cpython_utf8
from bindings.py_typed_call import typed_python_error
from bindings.admitted_input_unpack import admitted_vector
from bindings.trees_explainer_native_door import (
    TreeShapOwner, _get, _snapshot, _replace, _tree_mode, _admit_owner,
)
from bindings.trees_route_boundary_door import trees_explainer_device, trees_cpu_context
from core.device_route import device_cpu_fast
from bindings.trees_keys_unpack import trees_keys
from bindings.py_balanced import py_item
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_entry
from bindings.operation_names_trees import (
    TREES_OPN_TREES_IMPORT_INIT, TREES_OPN_TREES_IMPORT_PREDICT, TREES_OPN_TREES_IMPORT_CLOSE,
)
from xtrees.tree_import import (
    IMP_FORMAT_AUTO, IMP_FORMAT_XGBOOST, IMP_FORMAT_LIGHTGBM, IMP_META_WORDS, IMP_META_FEATURES,
    IMP_META_GROUPS, IMP_META_TREES, IMP_META_PER_ITER, IMP_META_OBJECTIVE, IMP_META_AVERAGE, IMP_META_FORMAT,
    IMP_OBJ_ARGMAX, IMP_META_CLASSES,
)
from xtrees.tree_import_kinds import IMP_KIND_MARGIN, IMP_KIND_OUTPUT, IMP_KIND_LEAF
from xtrees.glue_calls import (
    xt_ref, xt_import_shap_prepare, xt_import_shap_contribs, xt_import_shap_release, xt_import_load, xt_import_texts,
    xt_import_predict,
)
from core.trees_entry_table import TreesEntryKey

comptime _I32 = MutPointer[Int32, MutUntrackedOrigin]
comptime _NAME = "ImportedTreeModel"


def _imp_entry(table: PythonObject, name: String) raises -> PythonObject:
    """A compiled entry of the x_trees table (the TreeExplainer admission:
    a builtin function the connection installed)."""
    var entry = py_get(table, name)
    if entry is None or py_type(entry) is not py_type(native_loaded_module("builtins").len):
        raise Error("RuntimeError: " + _NAME + " requires the compiled entry " + name
                    + " (rebuild the x_trees bindings)")
    if neural_descriptor_entry(entry.__self__, name) is not entry:
        raise Error("TypeError: " + _NAME + " compiled entry changed after connection")
    return entry


def _bool(value: PythonObject, name: String) raises -> Bool:
    var b = builtin_types()
    if py_type(value) is not b[].t_bool:
        raise Error("TypeError: " + _NAME + "." + name + " must be True or False")
    return Bool(py=value)


def _exact_int(value: PythonObject, name: String) raises -> Int:
    var b = builtin_types()
    if py_type(value) is not b[].t_int:
        raise Error("TypeError: " + _NAME + "." + name + " must be an int")
    return Int(py=value)


def _construct(fields: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (model_file, model_str, format, numeric_mode, device)."""
    var b = builtin_types()
    var model_file = args[0]
    var model_str = args[1]
    var fmt = args[2]
    if (model_file is None) == (model_str is None):
        raise Error("TypeError: " + _NAME + " takes exactly one of model_file and model_str")
    var source = model_file if model_file is not None else model_str
    if py_type(source) is not b[].t_str:
        if model_file is not None:
            raise Error("TypeError: " + _NAME + " model_file must be a str path (pass os.fspath(path))")
        raise Error("TypeError: " + _NAME + " model_str must be a str (decode bytes first; UBJSON and binary"
                    " models are not read)")
    if py_type(fmt) is not b[].t_str:
        raise Error("TypeError: " + _NAME + " format must be a str")
    var fs = String(py=fmt)
    var code = IMP_FORMAT_AUTO
    if fs == "xgboost":
        code = IMP_FORMAT_XGBOOST
    elif fs == "lightgbm":
        code = IMP_FORMAT_LIGHTGBM
    elif fs != "auto":
        raise Error("ValueError: " + _NAME + " format must be 'auto', 'xgboost' or 'lightgbm', got '" + fs + "'")
    var requested = args[3]
    var nk = trees_keys()
    var mode = _tree_mode(requested if requested is not None else py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE))
    var table = trees_table(context, mode, "_mojolearn_x_trees")
    # state[0] stays the predict entry: TreeExplainer reads its siblings from it (trees_explainer_native_door.mojo
    # `_sibling(predict, ...)`); the release entry is the owner's (TreeShapOwner releases through it)
    var predict = _imp_entry(table, "x_trees_import_predict")
    var release = _imp_entry(table, "x_trees_import_release")
    # The image's trees-table key (`x_trees_native_key`: the glue entry the load, texts, predict and contributions
    # run through), read once here from the table the model's device names (lane typed-core-L9 wave 6: the load,
    # objective, feature names and predict were by-name exports called with boxed Python values). Every x_trees image
    # of this tree records it at import (python/mojolearn/_native_trees_bridge.py `_native_key`); refused, in the
    # boosting doors' words, on an image without one.
    var glue_key = py_get(table, PythonObject("x_trees_native_key"))
    if glue_key is None:
        raise Error("ImportError: mojolearn: the x_trees binding publishes no native entry table")
    var glue = xt_ref(TreesEntryKey(Int(py=glue_key[0]), Int(py=glue_key[1])))
    # UNPACK of the text: the str's own UTF-8 bytes (no copy here; RUN copies them once, as the export's
    # String(py=source) did), alive while `source` is
    var nbytes = 0
    var text = cpython_utf8(cpython_table(), source._obj_ptr, nbytes)
    if text == 0:
        raise typed_python_error()
    var meta = admitted_vector(IMP_META_WORDS, "<i4", context)
    var handle = xt_import_load(glue, text, nbytes, model_file is not None, code, trees_address(meta))
    _ = source
    # owned at once: a later refusal releases the loaded model with the owner
    var owner = PythonObject(alloc=TreeShapOwner(PythonObject(None), release, handle))
    var held = owner.downcast_value_ptr[TreeShapOwner]()
    var mp = _I32(unsafe_from_address=trees_address(meta))
    var d = Int(mp[IMP_META_FEATURES])
    var k = Int(mp[IMP_META_GROUPS])
    var nt = Int(mp[IMP_META_TREES])
    var per_iter = Int(mp[IMP_META_PER_ITER])
    var obj_code = Int(mp[IMP_META_OBJECTIVE])
    # state[7] (read by nothing yet) keeps the average_output word: the
    # tuple below names it (it was dropped from here by 1700d00892 while
    # still used, a compile error; lane shap-interact-1 restores it)
    var average = Int(mp[IMP_META_AVERAGE])
    var resolved = Int(mp[IMP_META_FORMAT])
    var n_classes = Int(mp[IMP_META_CLASSES])
    _ = meta
    # the stored texts (objective, feature names): sizes first, then the copies into exact buffers (RUN twice, once
    # per load; was two Python calls of by-name exports)
    var sizes = List[Int](length=3, fill=0)
    xt_import_texts(glue, handle, Int(sizes.unsafe_ptr()), 0, 0, 0, 0, 0, 0)
    var obj_bytes = List[UInt8](length=max(sizes[0], 1), fill=0)
    var name_bytes = List[UInt8](length=max(sizes[2], 1), fill=0)
    var name_lens = List[Int](length=max(sizes[1], 1), fill=0)
    xt_import_texts(glue, handle, Int(sizes.unsafe_ptr()), Int(obj_bytes.unsafe_ptr()), sizes[0],
                    Int(name_bytes.unsafe_ptr()), Int(name_lens.unsafe_ptr()), sizes[2], sizes[1])
    var obj_name = PythonObject(String(from_utf8=Span(obj_bytes)[0:sizes[0]]))
    # state[5] is the owner-admission list `_replace` reads for a displaced
    # owner (TreeShapOwner's layout): nothing is retained here
    # state[10] (wave 5b): the trees-table key read above
    held[].state = Python.tuple(predict, d, k, nt, per_iter, Python.list(), obj_code, average, resolved, mode,
                                glue_key)
    var changes = Python.dict()
    var names = Python.tuple("model_file", "model_str", "format", "numeric_mode", "format_", "objective_",
                             "n_features_in_", "n_outputs_", "n_trees_", "n_iterations_", "_import_native",
                             "_import_closed", "device")
    var values = Python.tuple(model_file, model_str, fmt, requested,
                              String("xgboost") if resolved == IMP_FORMAT_XGBOOST else String("lightgbm"), obj_name, d, k, nt,
                              nt // per_iter, owner, False, args[4])
    for i in range(len(names)):  # driver-loop: over fixed model state fields
        py_setitem(changes, names[i], values[i])
    # lane gbdt-gaps-1: what the source library's users read. `feature_names`
    # is XGBoost Booster's attribute (the stored names, or None; LightGBM
    # stores Column_0 ... when none were given); `classes_` (0 .. n - 1, int64)
    # and `n_classes_` as XGBClassifier and LGBMClassifier set them, only for a
    # classifier objective (a regressor has neither attribute)
    # PACK: the stored names as a list of str (the export's PACK, moved here), None when the file stores none
    var stored = PythonObject(None)
    if sizes[1] > 0:
        stored = Python.list()
        var at = 0
        var all_bytes = Span(name_bytes)
        for i in range(sizes[1]):  # small-loop(feature names: PACK, once per load)
            _ = stored.append(PythonObject(String(from_utf8=all_bytes[at:at + name_lens[i]])))
            at += name_lens[i]
    py_setitem(changes, PythonObject("feature_names"), stored)
    if n_classes > 0:
        var classes = admitted_vector(n_classes, "<i8", context)
        var cp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=trees_address(classes))
        for c in range(n_classes):  # small-loop(classes: the labels 0 .. n - 1, once per load)
            cp[c] = Int64(c)
        py_setitem(changes, PythonObject("classes_"), classes)
        py_setitem(changes, PythonObject("n_classes_"), PythonObject(n_classes))
    _replace(fields, changes, context)
    if n_classes == 0:
        # a reinitialization from a classifier's file to a regressor's
        _ = py_call(fields.pop, PythonObject("classes_"), PythonObject(None))
        _ = py_call(fields.pop, PythonObject("n_classes_"), PythonObject(None))
    return PythonObject(None)


def _tree_range(state: PythonObject, args: PythonObject) raises -> Tuple[Int, Int]:
    """[t0, t1) from iteration_range (args[3]) or start_iteration and
    num_iteration (args[5], args[6]), whole iterations."""
    var b = builtin_types()
    var nt = Int(py=state[3])
    var per_iter = Int(py=state[4])
    var n_iter = nt // per_iter
    var ir = args[3]
    var start = args[5]
    var num = args[6]
    var begin = 0
    var end = n_iter
    if ir is not None:
        if not (start is None or (py_type(start) is b[].t_int and Int(py=start) == 0)) or num is not None:
            raise Error("ValueError: " + _NAME + ".predict takes iteration_range or start_iteration/num_iteration, not both")
        if (py_type(ir) is not b[].t_tuple and py_type(ir) is not b[].t_list) or len(ir) != 2:
            raise Error("TypeError: " + _NAME + ".predict iteration_range must be a pair (begin, end)")
        begin = _exact_int(ir[0], "iteration_range")
        end = _exact_int(ir[1], "iteration_range")
        if begin == 0 and end == 0:
            end = n_iter
        if begin < 0 or end > n_iter or begin >= end:
            raise Error("ValueError: " + _NAME + ".predict iteration_range must satisfy 0 <= begin < end <= "
                        + String(n_iter) + " (or be (0, 0))")
    else:
        if start is not None:
            begin = _exact_int(start, "start_iteration")
        if begin < 0 or begin >= n_iter:
            raise Error("ValueError: " + _NAME + ".predict start_iteration must be in [0, " + String(n_iter) + ")")
        if num is not None:
            var count = _exact_int(num, "num_iteration")
            if count > 0:
                end = min(begin + count, n_iter)
    return (begin * per_iter, end * per_iter)


def _contributions(held: PythonObject, args: PythonObject, interactions: Bool, lgb_layout: Bool,
                   context: PythonObject) raises -> PythonObject:
    """predict(pred_contribs=True | pred_interactions=True | pred_contrib=True) (lane api-gaps-tab): the exact
    TreeSHAP values over the model file's node covers (XGBoost's sum_hessian, LightGBM's counts: the covers
    XGBoost's and LightGBM's own contributions use), written by the import image's layout units straight into the
    model's own layout (xtrees/shap_imported.mojo `shap_imp_contrib_*`; no re-layout on the host or the device).
    XGBoost core.py:2463-2482: (n, d + 1) for one output, (n, k, d + 1) for k (and always with strict_shape), the
    bias the last column; interactions (n, [k,] d + 1, d + 1), the bias the last row and column, the expected value
    in its corner. LightGBM basic.py:4867 (pred_contrib): (n, k (d + 1)), each output's block ending in its bias.
    One prepared explainer per call (its parents, slots and expected value), released before returning."""
    var b = builtin_types()
    var owner = held.downcast_value_ptr[TreeShapOwner]()
    var state = owner[].state
    if _bool(args[14], "training"):
        raise Error("NotImplementedError: " + _NAME + ".predict(training=True) is not supported; imported models"
                    " predict in inference mode")
    var strict = _bool(args[13], "strict_shape")
    var missing = args[7]
    if py_type(missing) is not b[].t_float and py_type(missing) is not b[].t_int:
        raise Error("TypeError: " + _NAME + ".predict missing must be a float")
    var mv = Float64(py=missing)
    if mv == mv:
        raise _missing_refusal()
    var r = _tree_range(state, args)
    if r[0] != 0 or r[1] != Int(py=state[3]):
        raise Error("NotImplementedError: " + _NAME + ".predict computes contributions over every tree; an"
                    " iteration range (iteration_range, start_iteration, num_iteration) is not supported with them")
    var snapshots = Python.dict()
    var x = _snapshot(args[0], "<f4", 2, "X", context, snapshots)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var nf = Int(py=state[1])
    if d != nf:
        raise Error("ValueError: " + _NAME + ".predict: X has " + String(d) + " features; the model has "
                    + String(nf) + " (contributions need exactly the model's features)")
    var k = Int(py=state[2])
    # RUN through the image's typed glue entry (lane typed-core-L8 wave 5b: XT_IMPORT_SHAP_PREPARE / _CONTRIBS /
    # _RELEASE, xtrees/glue_runs.mojo, the bodies of the exports this read by name and called with boxed Python
    # lists, :236-263 before): the key the constructor read from the model's table (state[10]).
    var glue_key = state[10]
    if glue_key is None:
        raise Error("RuntimeError: " + _NAME + ".predict(pred_contribs) requires the compiled entries"
                    " x_trees_import_shap_prepare / _contribs / _release (rebuild the x_trees bindings)")
    var glue = xt_ref(TreesEntryKey(Int(py=glue_key[0]), Int(py=glue_key[1])))
    var ev = admitted_vector(max(k, 1), "<f4", context)
    var meta = admitted_vector(3, "<i4", context)
    var handle = xt_import_shap_prepare(glue, trees_address(ev), trees_address(meta), owner[].handle, 0, 0, d)
    var cells = n * k * (d + 1) * ((d + 1) if interactions else 1)
    var dst = admitted_vector(max(cells, 1), "<f4", context)
    try:
        var mp = _I32(unsafe_from_address=trees_address(meta))
        var slots = Int(mp[0])
        var depth = Int(mp[1])
        var width = 8
        while width < min(slots, depth) + 1:  # small-loop(path width power of two, at most 6 steps)
            width *= 2
        if width > 256:
            raise Error("NotImplementedError: " + _NAME + ".predict(pred_contribs) supports paths with at most 255"
                        " distinct split features")
        _ = xt_import_shap_contribs(glue, handle, trees_address(x), trees_address(dst), n, slots, width, interactions)
    except error:
        xt_import_shap_release(glue, handle)
        raise error^
    xt_import_shap_release(glue, handle)
    _ = x
    _ = ev
    _ = meta
    _ = held
    if lgb_layout:
        return trees_reshape(dst, Python.tuple(n, k * (d + 1)), context)
    if interactions:
        if k == 1 and not strict:
            return trees_reshape(dst, Python.tuple(n, d + 1, d + 1), context)
        return trees_reshape(dst, Python.tuple(n, k, d + 1, d + 1), context)
    if k == 1 and not strict:
        return trees_reshape(dst, Python.tuple(n, d + 1), context)
    return trees_reshape(dst, Python.tuple(n, k, d + 1), context)


def _missing_refusal() -> Error:
    return Error("NotImplementedError: " + _NAME + ".predict(missing=...) is not supported with contributions;"
                 " pass X with NaN for the missing values")


def _predict(held: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (X, output_margin, pred_leaf, iteration_range, raw_score,
    start_iteration, num_iteration, missing, pred_contribs,
    pred_interactions, approx_contribs, pred_contrib, validate_features,
    strict_shape, training)."""
    var b = builtin_types()
    var owner = held.downcast_value_ptr[TreeShapOwner]()
    var state = owner[].state
    var margin = _bool(args[1], "output_margin") or _bool(args[4], "raw_score")
    var leaf = _bool(args[2], "pred_leaf")
    var contribs = _bool(args[8], "pred_contribs")
    var interactions = _bool(args[9], "pred_interactions")
    var lgb_contrib = _bool(args[11], "pred_contrib")
    if _bool(args[10], "approx_contribs"):
        raise Error("NotImplementedError: " + _NAME + ".predict(approx_contribs=True) (Saabas' approximation) is not"
                    " supported; the exact TreeSHAP contributions are approx_contribs=False")
    if contribs or interactions or lgb_contrib:
        # XGBoost core.py:2532-2544: one prediction type per call
        if (Int(contribs) + Int(interactions) + Int(lgb_contrib) + Int(margin) + Int(leaf)) > 1:
            raise Error("ValueError: One type of prediction at a time.")
        return _contributions(held, args, interactions, lgb_contrib, context)
    var validate = _bool(args[12], "validate_features")
    var strict = _bool(args[13], "strict_shape")
    if _bool(args[14], "training"):
        raise Error("NotImplementedError: " + _NAME + ".predict(training=True) is not supported; imported models"
                    " predict in inference mode")
    if leaf and margin:
        raise Error("ValueError: " + _NAME + ".predict takes pred_leaf or a margin output, not both")
    if leaf and strict:
        raise Error("NotImplementedError: " + _NAME + ".predict(pred_leaf=True, strict_shape=True) is not supported")
    var lightgbm = Int(py=state[8]) == IMP_FORMAT_LIGHTGBM
    var missing = args[7]
    if py_type(missing) is not b[].t_float and py_type(missing) is not b[].t_int:
        raise Error("TypeError: " + _NAME + ".predict missing must be a float")
    var mv = Float64(py=missing)
    var missing_set = mv == mv
    if missing_set and lightgbm:
        raise Error("ValueError: " + _NAME + ".predict missing applies to XGBoost models only (a LightGBM model"
                    " stores its own missing-value rule)")
    var r = _tree_range(state, args)
    var t0 = r[0]
    var t1 = r[1]
    var snapshots = Python.dict()
    var x = _snapshot(args[0], "<f4", 2, "X", context, snapshots)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var nf = Int(py=state[1])
    if (validate and d != nf) or d < nf:
        raise Error("ValueError: " + _NAME + ".predict: X has " + String(d) + " features; the model has "
                    + String(nf) + (" (validate_features=False allows more)" if validate else ""))
    var k = Int(py=state[2])
    var kind = IMP_KIND_LEAF if leaf else (IMP_KIND_MARGIN if margin else IMP_KIND_OUTPUT)
    var argmax = kind == IMP_KIND_OUTPUT and Int(py=state[6]) == IMP_OBJ_ARGMAX
    var width = (t1 - t0) if leaf else (1 if argmax else k)
    var dst = admitted_vector(max(n * width, 1), "<i4" if leaf else "<f4", context)
    # RUN through the image's typed glue entry (lane typed-core-L9 wave 6: XT_IMPORT_PREDICT, the body of the export
    # this called with two boxed Python lists): the key the constructor read from the model's table (state[10])
    var glue_key = state[10]
    var glue = xt_ref(TreesEntryKey(Int(py=glue_key[0]), Int(py=glue_key[1])))
    _ = xt_import_predict(glue, owner[].handle, trees_address(x), trees_address(dst), n, d, kind, t0, t1,
                          missing_set, mv)
    _ = x
    _ = held
    if leaf or (width > 1) or strict:
        return trees_reshape(dst, Python.tuple(n, width), context)
    return trees_reshape(dst, Python.tuple(n), context)


def trees_import_operation(model: PythonObject, operation: Int, args: PythonObject,
                           context: PythonObject) raises -> PythonObject:
    """One `trees_import_*` method by its leaf code."""
    classical_check_layout(model, context)
    var fields = _fields(model)
    if operation == TREES_OPN_TREES_IMPORT_INIT:
        # args[4] is `device`: admitted first; the table set it names is the
        # one `_construct` captures the entries from (no later device read).
        # The run context is chosen here, not by the door's route read (which
        # ran before `device` was stored): "cpu" beside a GPU set is the CPU
        # table set (trees_explainer_run's rule, without its route read).
        var device = trees_explainer_device(args[4], _NAME, context)
        var run = context
        if args[4] is not None and device.host_beside:
            var nk = trees_keys()
            var mode = args[3] if args[3] is not None else py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
            if py_type(mode) is builtin_types()[].t_str and String(py=mode) == "fast":
                device_cpu_fast()
            run = trees_cpu_context(context)
        return _construct(fields, args, run)
    var owner = _get(fields, "_import_native")
    if owner is None:
        raise Error("RuntimeError: " + _NAME + " has not been initialized by the native owner")
    _admit_owner(owner)
    var held = owner.downcast_value_ptr[TreeShapOwner]()
    if operation == TREES_OPN_TREES_IMPORT_CLOSE:
        var changes = Python.dict()
        py_setitem(changes, PythonObject("_import_closed"), PythonObject(True))
        _replace(fields, changes, context)
        held[].close()
        return PythonObject(None)
    if operation != TREES_OPN_TREES_IMPORT_PREDICT:
        raise Error("unknown " + _NAME + " operation")
    if held[].closed:
        raise Error("RuntimeError: this " + _NAME + " has been closed")
    var requested = _get(fields, "numeric_mode")
    if requested is not None and _tree_mode(requested) != String(held[].state[9]):
        raise Error("ValueError: " + _NAME + " numeric_mode changed after loading")
    return _predict(owner, args, context)
