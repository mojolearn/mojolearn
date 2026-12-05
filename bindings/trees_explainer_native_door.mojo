# SPDX-License-Identifier: Apache-2.0
# Whole TreeExplainer operations. Existing xtrees SHAP/spread kernels own all
# numerical work; this owner admits inputs, captures their metadata/storage,
# prepares the flat forest and owns cache release without Python finalizers.
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_attr import py_attr
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_fields
from bindings.mode_metadata_native_door import _fields, _class_fields, _mode
from bindings.native_instance_item_pack import native_instance_item
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.classical_attributes_door import classical_check_layout
from bindings.classical_pandas_door import classical_admit_value
from bindings.native_owner_lifetime_door import native_release_admit, native_release_weakrefs
from bindings.trees_public_state_unpack import _release_tree_values
from bindings.trees_public_inputs_door import trees_table, trees_call, trees_cast, trees_full_f32, trees_address, trees_reshape
from bindings.admitted_input_unpack import admitted_array, admitted_vector, admit_c_view, admitted_dtype, classical_view
from bindings.classical_arrays_door import classical_address, classical_c_order
# TOMBSTONE: trees_view / trees_check_rank / trees_empty / trees_vector uses (the trees admission aliases; the serial strided element copy of _snapshot) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.


def _check_rank(view: PythonObject, rank: Int, name: String) raises:
    if Int(py=view.ndim) != rank:
        raise Error("mojolearn: " + name + " must be " + String(rank) + "-D, got " + String(Int(py=view.ndim)) + "-D")
from providers.python.array_metadata_pyapi_door import array_owner_once
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_entry
from bindings.trees_keys_unpack import trees_keys
from bindings.trees_route_boundary_door import trees_explainer_device, trees_explainer_run
from bindings.classical_validate_unpack import classical_estimator_name
from providers.python.device_route_boundary_door import device_request
from core.function_device_fitted import function_device_fitted
from core.device_route import DEVICE_CPU
from bindings.operation_names_trees import TREES_OPN_TREES_EXPLAINER_INIT, TREES_OPN_TREES_EXPLAINER_CLOSE, TREES_OPN_TREES_EXPLAINER_VALUES
from bindings.operation_names_trees import TREES_OPN_TREES_EXPLAINER_INTERACTIONS
from bindings.py_balanced import py_item
# lane shap-gbdt-1: TreeExplainer over GradientBoosting (its model text read by the import entries)
from xtrees.tree_import import (
    IMP_FORMAT_GBDT, IMP_META_WORDS, IMP_META_FEATURES, IMP_META_GROUPS, IMP_META_TREES, IMP_META_COVERS,
)
from bindings.py_cpython_table import cpython_table
from bindings.cpython_utf8_unpack import cpython_utf8
# THE GLUE (wave 6 lane L3e): the explainer's stages as typed x_trees glue operations (xtrees/glue_runs.mojo).
from core.entry_table import EntryRef, entry_ref_word, entry_ref_vendor, entry_ref_unresolved
from core.native_descriptor_abi import NativeDescriptorCall
from core.trees_entry_table import TreesEntryKey
from xtrees.glue_abi import (
    XT_OP_COUNT, XT_TREE_SHAP_CACHE_RELEASE, XT_TREE_SHAP_CACHE_VALUES, XT_TREE_SHAP_CACHE_INTERACTIONS,
    XT_IMPORT_SHAP_VALUES, XT_IMPORT_SHAP_INTERACTIONS, XT_IMPORT_SHAP_RELEASE, XT_IMPORT_SHAP_RELEASE_MODEL,
    XT_IMPORT_RELEASE,
)
from xtrees.glue_calls import (
    xt_ref, xt_spread_leaves, xt_tree_shap_prepare, xt_tree_shap_values, xt_shap_handle_values, xt_handle_release,
    xt_import_load, xt_import_shap_prepare,
)

comptime _I32 = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32 = MutPointer[Float32, MutUntrackedOrigin]
comptime _U8 = MutPointer[UInt8, MutUntrackedOrigin]


def _tree_mode(value: PythonObject) raises -> String:
    # mode_metadata_native._mode now takes the operation's NativeModules view;
    # these explainer doors resolve one mode string per call, so one view here.
    var mods = NativeModules()
    return _mode(mods, value)


def _get(fields: PythonObject, name: String, default: PythonObject) raises -> PythonObject:
    return native_instance_item(fields, PythonObject(name)) if py_contains(fields, PythonObject(name)) else default


def _get(fields: PythonObject, name: String) raises -> PythonObject:
    return _get(fields, name, PythonObject(None))


def _int(value: PythonObject, name: String, positive: Bool = False) raises -> Int:
    if py_type(value) is not builtin_types()[].t_int:
        raise Error("TypeError: TreeExplainer " + name + " must be an exact integer")
    var result = Int(py=value)
    if positive and result < 1:
        raise Error("ValueError: TreeExplainer " + name + " must be positive")
    return result


def _entry(table: PythonObject, name: String, required: Bool = True) raises -> PythonObject:
    var entry = py_get(table, name)
    if entry is None and not required:
        return entry
    if entry is None or py_type(entry) is not py_type(native_loaded_module("builtins").len):
        raise Error("TypeError: TreeExplainer requires compiled entry " + name)
    if neural_descriptor_entry(entry.__self__, name) is not entry:
        raise Error("TypeError: TreeExplainer compiled entry changed after connection")
    return entry


def _kind(model: PythonObject, context: PythonObject) raises -> String:
    var cls = py_type(model)
    # The CPU host forest registers itself when its module loads (CPU installs).
    var nk = trees_keys()
    var host = py_get(context, nk[].k_trees_explainer_host_forest)
    if host is not None and cls is host:
        return "rf_regressor"  # the archive keeps its actual output count
    # Compare identities before dictionary lookup; custom metaclasses must not
    # gain a hash/equality callback while selecting the native model layout.
    for group_index in range(2):  # driver-loop: two connected class tables
        var group = "trees_classes" if group_index == 0 else "trees_boost_classes"
        var table = context[group]
        var keys = py_call(builtin_types()[].t_list, table)
        for i in range(len(keys)):  # driver-loop: connected exact tree classes
            if cls is keys[i]:
                var kind = String(table[keys[i]])
                if kind == "rf_classifier" or kind == "rf_regressor" or kind == "et_classifier" or kind == "et_regressor" or kind == "dt_classifier" or kind == "dt_regressor" or kind == "dart_classifier" or kind == "dart_regressor":
                    return kind
                # lane shap-gbdt-1: GradientBoosting and its two sklearn
                # adapters, tested after every flat kind (only a class that
                # matched no explainable kind, which raised before, pays it)
                if kind == "gbdt" or kind == "gbdt_adapter":
                    return kind
    # lane shap-interact-1: an ImportedTreeModel, tested after every built-in
    # kind (on the path that raised before, so no built-in kind pays for it)
    if _imported_model(model, context):
        return "imported"
    raise Error("NotImplementedError: TreeExplainer requires a fitted built-in flat forest, decision tree or DART model")


def _imported_model(model: PythonObject, context: PythonObject) raises -> Bool:
    """Whether model is an ImportedTreeModel (the class its module registers
    in the connection context at import, python/mojolearn/_trees_import.py)."""
    var cls = py_get(context, PythonObject("trees_import_class"))
    return cls is not None and py_type(model) is cls


def _capture(model: PythonObject, context: PythonObject, captures: PythonObject) raises -> PythonObject:
    """The model's fields, copied once per operation (its kind admitted by the
    caller, `_construct`, before this call)."""
    var identity = PythonObject(Int(model._obj_ptr))
    if not py_contains(captures, identity):
        var fields = _fields(model)
        py_setitem(captures, identity, Python.tuple(model, py_call(py_attr(fields, "copy"))))
    return captures[identity][1]


def _snapshot(source: PythonObject, dtype: String, rank: Int, name: String,
              context: PythonObject, snapshots: PythonObject) raises -> PythonObject:
    var identity = PythonObject(Int(source._obj_ptr))
    var raw = PythonObject(None)
    if py_contains(snapshots, identity):
        raw = snapshots[identity][1]
        if Int(py=raw.ndim) != rank:
            raise Error("ValueError: TreeExplainer buffer has the wrong rank")
    else:
        classical_admit_value(source, context)
        var owners = array_owner_once(source, context)
        # The source in C order (admit_c_view: a strided export is one
        # C-order copy in C), then one block copy into the snapshot, made
        # before any extension call releases the GIL. Each distinct source
        # owner is admitted/captured once per operation.
        var view = admit_c_view(source, name, context, True)
        _check_rank(view, rank, name)
        var shape = Python.tuple(Int(py=view.shape[0])) if rank == 1 else Python.tuple(Int(py=view.shape[0]),
                                                                                      Int(py=view.shape[1]))
        raw = admitted_array(shape, admitted_dtype(view, context), context)
        var dst = _U8(unsafe_from_address=trees_address(raw))
        if Int(py=view.size) > 0:
            unsafe_memcpy(dest=dst, src=_U8(unsafe_from_address=Int(py=classical_address(view))),
                   count=Int(py=view.size) * Int(py=view.itemsize))
        py_setitem(snapshots, identity, Python.tuple(source, raw, owners))
        _ = owners
        _ = view
    var source_type = String(raw.dtype)
    if source_type == dtype:
        return raw
    var out = admitted_array(raw.shape, dtype, context)
    var nk = trees_keys()
    _ = _entry(py_item(context, nk[].k_trees_helpers), "cast_elements")
    var count = Int(py=raw.shape[0]) * (Int(py=raw.shape[1]) if rank == 2 else 1)
    trees_cast(trees_address(raw), source_type, trees_address(out), dtype, count, context)
    _ = raw
    return out


def _tree_offsets_size(source: PythonObject, context: PythonObject, snapshots: PythonObject) raises -> Int:
    """A DART member's node count from its one-tree `_offsets` ([0, size]):
    read in place from an int32 C-order buffer (no snapshot Array); any
    other storage goes through `_snapshot` as before."""
    var lo = 0
    var hi = 0
    var identity = PythonObject(Int(source._obj_ptr))
    if not py_contains(snapshots, identity):
        classical_admit_value(source, context)
        var owners = array_owner_once(source, context)
        var view = classical_view(source, context, "tree offsets", True)
        _check_rank(view, 1, "tree offsets")
        if admitted_dtype(view, context) == "<i4" and classical_c_order(view, context):
            if Int(py=view.shape[0]) != 2:
                raise Error("ValueError: a DART tree must hold one tree")
            var tp = _I32(unsafe_from_address=Int(py=classical_address(view)))
            lo = Int(tp[0])
            hi = Int(tp[1])
            _ = view
            _ = owners
            if lo != 0 or hi - lo < 1:
                raise Error("ValueError: invalid DART tree offsets")
            return hi - lo
        _ = view
        _ = owners
    var tree_offsets = _snapshot(source, "<i4", 1, "tree offsets", context, snapshots)
    if Int(py=tree_offsets.shape[0]) != 2:
        raise Error("ValueError: a DART tree must hold one tree")
    var tp = _I32(unsafe_from_address=trees_address(tree_offsets))
    lo = Int(tp[0])
    hi = Int(tp[1])
    _ = tree_offsets
    if lo != 0 or hi - lo < 1:
        raise Error("ValueError: invalid DART tree offsets")
    return hi - lo


def _copy_into(source: PythonObject, dtype: String, size: Int, name: String, dest: PythonObject, at: Int,
               context: PythonObject, snapshots: PythonObject) raises:
    """Write a DART member's `size` node words into the flat buffer `dest`
    at element `at` (4-byte words). A C-order buffer already of `dtype` is
    admitted and copied in place, one block copy while the GIL is held (as
    `_snapshot` copies); any other storage (another dtype, strides, a
    source already snapshotted in this operation) goes through `_snapshot`
    (its copy and cast) and then one block copy."""
    var dst = _U8(unsafe_from_address=trees_address(dest)) + at * 4
    var identity = PythonObject(Int(source._obj_ptr))
    if not py_contains(snapshots, identity):
        classical_admit_value(source, context)
        var owners = array_owner_once(source, context)
        var view = classical_view(source, context, name, True)
        _check_rank(view, 1, name)
        if admitted_dtype(view, context) == dtype and Int(py=view.itemsize) == 4 and classical_c_order(view, context):
            if Int(py=view.shape[0]) != size:
                raise Error("ValueError: DART node buffers differ from tree offsets")
            unsafe_memcpy(dest=dst, src=_U8(unsafe_from_address=Int(py=classical_address(view))), count=size * 4)
            _ = view
            _ = owners
            _ = dest
            return
        _ = view
        _ = owners
    var part = _snapshot(source, dtype, 1, name, context, snapshots)
    if Int(py=part.shape[0]) != size:
        raise Error("ValueError: DART node buffers differ from tree offsets")
    unsafe_memcpy(dest=dst, src=_U8(unsafe_from_address=trees_address(part)), count=size * 4)
    _ = part
    _ = dest


def _flat(model: PythonObject, fields: PythonObject, context: PythonObject,
          captures: PythonObject, glue: EntryRef, snapshots: PythonObject) raises -> PythonObject:
    var kind = _kind(model, context)
    var arrays = Python.list()
    var k = 1
    var scales = PythonObject(None)
    var initial = PythonObject(None)
    if not kind.startswith("dart_"):
        k = _int(_get(fields, "_num_outputs", PythonObject(1)), "output count", True)
        var names = Python.tuple("_offsets", "_colid", "_quesval", "_left_child", "_leaves")
        for i in range(5):  # driver-loop: flat forest representation fields
            var value = _get(fields, String(names[i]))
            if value is None:
                raise Error("RuntimeError: the model is not fitted yet")
            _ = py_call(arrays.append, _snapshot(value, "<i4" if i == 0 or i == 1 or i == 3 else "<f4", 1, "forest", context, snapshots))
        var count = _int(_get(fields, "_n_trees"), "tree count", True)
        if Int(py=arrays[0].shape[0]) != count + 1:
            raise Error("ValueError: inconsistent forest tree count")
        scales = trees_full_f32(count, 1.0 / Float64(count), context)
        initial = trees_full_f32(k, 0.0, context)
    else:
        var trees = _get(fields, "trees_")
        var values = _get(fields, "tree_values_")
        var b = native_loaded_module("builtins")
        if trees is None:
            raise Error("RuntimeError: the model is not fitted yet")
        if (py_type(trees) is not b.list and py_type(trees) is not b.tuple) or (py_type(values) is not b.list and py_type(values) is not b.tuple):
            raise Error("TypeError: DART fitted trees/values require ordinary list or tuple storage")
        # Freeze these sequences before native calls permit application mutation.
        trees = py_call(b.tuple, trees)
        values = py_call(b.tuple, values)
        var count = len(trees)
        if count < 1 or len(values) != count:
            raise Error("ValueError: inconsistent DART tree values")
        k = _int(_get(fields, "n_classes_", PythonObject(1)), "output count", True)
        var init = _get(fields, "init_score_")
        if k == 1:
            classical_admit_value(init, context)
            initial = _snapshot(Python.list(init), "<f4", 1, "init_score_", context, snapshots)
        else:
            initial = _snapshot(init, "<f4", 1, "init_score_", context, snapshots)
        if Int(py=initial.shape[0]) != k:
            raise Error("ValueError: DART initial score width differs from output count")
        scales = _snapshot(_get(fields, "tree_coefs_"), "<f4", 1, "tree coefficients", context, snapshots)
        if Int(py=scales.shape[0]) != count:
            raise Error("ValueError: DART tree coefficient count differs from tree count")
        var offsets = admitted_vector(count + 1, "<i4", context)
        var off = _I32(unsafe_from_address=trees_address(offsets))
        # One pass reads each member's four node arrays where they are and
        # writes them once into the flat buffers (lane ne2-b-members, N085,
        # per fit): before, each member's whole field dictionary was copied,
        # each of its five arrays admitted, snapshotted into its own Array
        # and kept in a dictionary, and four joins copied every word again.
        # The member's fields are read once (the four values are held here,
        # so a later change to its dictionary cannot reach this operation);
        # its class is checked once per distinct class. Same words in the
        # same order: no bit changes.
        var sources = Python.list()
        var sizes = List[Int]()
        var total = 0
        # Optional, not a PythonObject(None) sentinel: Mojo 1.2.0 fails to lower a loop-carried PythonObject read and reassigned in the loop (modular/modular#7546).
        var checked = Optional[PythonObject]()
        for i in range(count):  # driver-loop: read each fitted tree's node arrays once
            var member = trees[i]
            if not checked or not (py_type(member) is checked.value()):
                _ = _kind(member, context)
                checked = py_type(member)
            var state = _fields(member)
            var size = _tree_offsets_size(_get(state, "_offsets"), context, snapshots)
            if total > 2147483647 - size:
                raise Error("ValueError: invalid DART tree offsets")
            _ = py_call(sources.append, Python.tuple(_get(state, "_colid"), _get(state, "_quesval"),
                                                     _get(state, "_left_child"), values[i]))
            sizes.append(size)
            total += size
            off[i + 1] = Int32(total)
        var columns = admitted_vector(total, "<i4", context)
        var questions = admitted_vector(total, "<f4", context)
        var children = admitted_vector(total, "<i4", context)
        var vals = admitted_vector(total, "<f4", context)
        var at = 0
        for i in range(count):  # driver-loop: write each fitted tree's nodes into the flat buffers
            var parts = sources[i]
            var size = sizes[i]
            _copy_into(parts[0], "<i4", size, "tree columns", columns, at, context, snapshots)
            _copy_into(parts[1], "<f4", size, "tree thresholds", questions, at, context, snapshots)
            _copy_into(parts[2], "<i4", size, "tree children", children, at, context, snapshots)
            _copy_into(parts[3], "<f4", size, "tree values", vals, at, context, snapshots)
            at += size
        var expanded = vals
        if k > 1:
            expanded = admitted_vector(total * k, "<f4", context)
            # XT_SPREAD_LEAVES (wave 6 lane L3e: was the by-name `x_trees_spread_leaves` with a boxed list)
            _ = xt_spread_leaves(glue, trees_address(vals), trees_address(offsets), trees_address(expanded), total,
                                 count, k)
            _ = vals  # read by address inside the call above (`expanded` no longer holds it): named again (lane lastuse-addr-arg)
        arrays = Python.list(offsets, columns, questions, children, expanded)
    return Python.tuple(py_call(builtin_types()[].t_tuple, arrays), scales, initial)


def trees_glue_key(table: PythonObject) raises -> PythonObject:
    """The x_trees glue key of a connected table, read once by a constructor: `(mode, vendor)`
    (`x_trees_native_key`), or on a build with no vendor word `(mode, -1, entry address)` (the bridge's
    `x_trees_glue_unkeyed_key`, xtrees/glue_runs.mojo `XTreesGlueUnkeyed`; wave 6 lane L3e), or None."""
    var key = py_get(table, PythonObject("x_trees_native_key"))
    if key is not None:
        return key
    var unkeyed = py_get(table, PythonObject("x_trees_glue_unkeyed_key"))
    if unkeyed is None:
        return unkeyed
    return Python.tuple(unkeyed[0], PythonObject(-1), unkeyed[1])


def _forest_words(addresses: PythonObject) raises -> List[Int]:
    """The five flat forest addresses the construction recorded (state[0]), for one values call (the former
    by-name call unboxed the same five from the same list)."""
    var out = List[Int](capacity=5)
    for i in range(5):  # small-loop(the five forest address words)
        out.append(Int(py=addresses[i]))
    return out^


def trees_glue_ref(key: PythonObject) raises -> EntryRef:
    """The glue entry a `trees_glue_key` names: the trees table's (resolved once), or the unkeyed image's own."""
    if len(key) == 3:
        var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=Int(py=key[2]))[0]
        return EntryRef(call, entry_ref_word(Int(py=key[0]), 0xFF, XT_OP_COUNT))
    return xt_ref(TreesEntryKey(Int(py=key[0]), Int(py=key[1])))


struct TreeShapOwner(Movable, Writable):
    """A native handle's owner. `release_op` 0: the handle is released by the compiled callable `release` (the
    imported model's own load handle, bindings/trees_import_door.mojo); else by that x_trees glue operation through
    `glue` (TreeExplainer's handles, wave 6 lane L3e: XT_TREE_SHAP_CACHE_RELEASE, XT_IMPORT_SHAP_RELEASE,
    XT_IMPORT_SHAP_RELEASE_MODEL, XT_IMPORT_RELEASE), with no Python call."""
    var state: PythonObject
    var release: PythonObject
    var glue: EntryRef
    var release_op: Int
    var handle: Int
    var closed: Bool

    def __init__(out self, state: PythonObject, release: PythonObject, handle: Int):
        self.state = state
        self.release = release
        self.glue = EntryRef(entry_ref_unresolved().call, 0)
        self.release_op = 0
        self.handle = handle
        self.closed = False

    def __init__(out self, state: PythonObject, glue: EntryRef, release_op: Int, handle: Int):
        self.state = state
        self.release = PythonObject(None)
        self.glue = glue
        self.release_op = release_op
        self.handle = handle
        self.closed = False

    def write_to(self, mut writer: Some[Writer]):
        writer.write("_TreeShapOwner")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)

    def _release(self, handle: Int) raises:
        if self.release_op != 0:
            xt_handle_release(self.glue, self.release_op, handle)
        else:
            _ = py_call(self.release, handle)

    def close(mut self) raises:
        var handle = self.handle
        self.handle = 0
        self.closed = True
        if handle > 0:
            self._release(handle)

    def __deinit__(deinit self):
        if self.handle > 0:
            try:
                if self.release_op != 0:
                    xt_handle_release(self.glue, self.release_op, self.handle)
                else:
                    _ = py_call(self.release, self.handle)
            except:
                pass


def _is_owner(value: PythonObject) -> Bool:
    """`type(value)` is the bound TreeShapOwner type. The binding's own type
    check (downcast_value_ptr compares the registered type object) replaces
    allocating a throwaway owner on every call only to read its type
    (p3-trees)."""
    try:
        _ = value.downcast_value_ptr[TreeShapOwner]()
        return True
    except:
        return False


def _admit_owner(owner: PythonObject) raises:
    if not _is_owner(owner):
        raise Error("TypeError: TreeExplainer requires its native cache owner")
    var nk = trees_keys()
    if py_contains(_class_fields(py_type(owner)), nk[].k___del__):
        raise Error("TypeError: TreeExplainer refuses injected Python finalizers")


def _replace(fields: PythonObject, changes: PythonObject, context: PythonObject) raises:
    var b = builtin_types()
    var names = py_call(b[].t_list, changes)
    var todo = Python.list()
    for i in range(len(names)):  # driver-loop: admit displaced owners before any state mutation
        var old = _get(fields, String(names[i]))
        if old is not changes[names[i]]:
            _ = py_call(todo.append, old)
    var seen = Python.dict()
    var at = 0
    var nk = trees_keys()
    while at < len(todo):  # driver-loop: cycle-safe owner admission without releasing Python callbacks
        var value = todo[at]
        at += 1
        var identity = PythonObject(Int(value._obj_ptr))
        if py_contains(seen, identity):
            continue
        py_setitem(seen, identity, value)
        var kept = False
        for i in range(len(names)):  # driver-loop: unchanged identities survive dictionary replacement
            kept = kept or value is changes[names[i]]
        if kept:
            continue
        if _is_owner(value):
            native_release_weakrefs(value, context)
            _admit_owner(value)
            var previous_owner = value.downcast_value_ptr[TreeShapOwner]()
            if previous_owner[].state is not None:
                native_release_admit(previous_owner[].state[5], context)
        elif py_type(value) is b[].t_list or py_type(value) is b[].t_tuple:
            native_release_weakrefs(value, context)
            for i in range(len(value)):  # driver-loop: over a displaced owner container
                _ = py_call(todo.append, value[i])
        else:
            var host = py_get(context, nk[].k_trees_explainer_host_forest)
            var tree = host is not None and py_type(value) is host
            for group_index in range(2):  # driver-loop: connected class tables
                var group = "trees_classes" if group_index == 0 else "trees_boost_classes"
                var keys = py_call(b[].t_list, context[group])
                for i in range(len(keys)):  # driver-loop: over connected exact tree classes
                    tree = tree or py_type(value) is keys[i]
            if tree:
                native_release_weakrefs(value, context)
                var mro = py_call(py_item(b[].t_type.__dict__, nk[].k___mro__).__get__, py_type(value))
                for i in range(len(mro)):  # driver-loop: over the model class ancestry
                    if py_contains(_class_fields(mro[i]), nk[].k___del__):
                        raise Error("TypeError: TreeExplainer reinitialization cannot release Python model finalizers")
                var previous = _fields(value)
                var values = py_call(b[].t_list, previous.values())
                for i in range(len(values)):  # driver-loop: over a displaced model's state fields
                    _ = py_call(todo.append, values[i])
            else:
                _release_tree_values(Python.tuple(value), py_call(b[].t_list, changes.values()), context)
    _ = py_call(fields.update, changes)


def _shap_init_words(fields: PythonObject, args: PythonObject, b: PythonObject) raises:
    """shap's other TreeExplainer words (_tree.py:162-173), args[6:10] = (feature_names, approximate, link,
    linearize_link), read once per construction (lane api-gaps-tab): feature_names is kept as given; approximate
    must be False (Saabas is not available); link must be None or "identity" (raw margins are explained);
    linearize_link (None or a bool) only matters for a non-identity link."""
    py_setitem(fields, PythonObject("feature_names"), args[6])
    py_setitem(fields, PythonObject("approximate"), args[7])
    py_setitem(fields, PythonObject("link"), args[8])
    py_setitem(fields, PythonObject("linearize_link"), args[9])
    if args[7] is not None and (py_type(args[7]) is not b.bool or Bool(py=args[7])):
        raise Error("NotImplementedError: TreeExplainer(approximate=True) (Saabas' approximation) is not supported")
    var link = args[8]
    if link is not None and not (py_type(link) is b.str and String(link) == "identity"):
        raise Error("NotImplementedError: TreeExplainer supports link=None or 'identity' only (the raw output)")
    if args[9] is not None and py_type(args[9]) is not b.bool:
        raise Error("TypeError: TreeExplainer linearize_link must be None or a bool")


def _shap_call_words(args: PythonObject, b: PythonObject, who: String) raises:
    """shap_values(X, y, tree_limit, approximate, check_additivity) / shap_interaction_values(X, y, tree_limit)
    (shap _tree.py:616-624, 800-805), read once per call: y must be None (model_output='raw' explains without
    labels), tree_limit None or -1 (every tree), approximate False; check_additivity is accepted (exact TreeSHAP is
    additive by construction; no separate check runs)."""
    if args[1] is not None:
        raise Error("NotImplementedError: TreeExplainer." + who + "(y=...) explains a loss, which needs"
                    " model_output='log_loss' (not available); pass y=None")
    var limit = args[2]
    if limit is not None and not (py_type(limit) is b.int and Int(py=limit) == -1):
        raise Error("NotImplementedError: TreeExplainer." + who + " explains every tree; tree_limit must be None"
                    " or -1")
    if len(args) > 3:
        if py_type(args[3]) is not b.bool or Bool(py=args[3]):
            raise Error("NotImplementedError: TreeExplainer.shap_values(approximate=True) is not supported")
        if py_type(args[4]) is not b.bool:
            raise Error("TypeError: TreeExplainer.shap_values check_additivity must be a bool")


def _construct(fields: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var model = args[0]
    var data = args[1]
    var perturb = args[2]
    var output = args[3]
    if py_type(perturb) is not b.str or py_type(output) is not b.str:
        raise Error("TypeError: TreeExplainer settings must be exact strings")
    if String(perturb) != "tree_path_dependent" and String(perturb) != "auto":
        raise Error("NotImplementedError: TreeExplainer supports the path-dependent algorithm only")
    # shap 0.54.1 explainers/_tree.py:283-284: "auto" is "interventional" when data is given (lane api-gaps-tab:
    # it ran path-dependent before); only data=None makes it the path-dependent algorithm
    if String(perturb) == "auto" and data is not None:
        raise Error("NotImplementedError: TreeExplainer: feature_perturbation='auto' with data is shap's"
                    " interventional algorithm, which is not available; pass"
                    " feature_perturbation='tree_path_dependent' (the node covers counted from data)")
    if len(args) > 6:
        _shap_init_words(fields, args, b)
    if String(output) != "raw":
        raise Error("NotImplementedError: TreeExplainer supports raw model output only")
    if data is None and not _imported_model(model, context) and _gbdt_kind(model, context) == "":
        raise Error("NotImplementedError: TreeExplainer requires background data for node covers")
    var captures = Python.dict()
    var snapshots = Python.dict()
    # the kind, admitted here once (it was the first step of `_capture`)
    var kind = _kind(model, context)
    if kind == "imported":
        return _construct_imported(fields, args, context, snapshots)
    if kind == "gbdt" or kind == "gbdt_adapter":
        # lane shap-gbdt-1: after the imported test, before the flat forms' capture
        return _construct_gbdt(fields, args, context, snapshots, kind)
    var state = _capture(model, context, captures)
    var requested = args[4] if args[4] is not None else _get(state, "numeric_mode")
    var nk = trees_keys()
    var mode = _tree_mode(requested if requested is not None else py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE))
    var captured_mode = _get(state, "_fit_numeric_mode")
    if captured_mode is not None and _tree_mode(captured_mode) != mode:
        raise Error("ValueError: TreeExplainer numeric_mode differs from the fitted model")
    var table = trees_table(context, mode, "_mojolearn_x_trees")
    # THE GLUE (wave 6 lane L3e): every explainer stage runs through this image's typed x_trees glue entry,
    # resolved once here and kept in the owner (was a by-name read of each export, called with boxed lists).
    var glue_key = trees_glue_key(table)
    if glue_key is None:
        raise Error("TypeError: TreeExplainer requires compiled entry x_trees_tree_shap")
    var glue = trees_glue_ref(glue_key)
    var bg = _snapshot(data, "<f4", 2, "data", context, snapshots)
    var nb = Int(py=bg.shape[0])
    var d = Int(py=bg.shape[1])
    var flat = _flat(model, state, context, captures, glue, snapshots)
    var forest = flat[0]
    var scales = flat[1]
    var ev = flat[2]
    var k = Int(py=ev.shape[0])
    var nt = Int(py=forest[0].shape[0]) - 1
    var offsets = _I32(unsafe_from_address=trees_address(forest[0]))
    if nt < 1 or offsets[0] != 0:
        raise Error("ValueError: TreeExplainer: the model holds no trees")
    var nn = Int(offsets[nt])
    for i in range(nt):  # driver-loop: forest storage extent admission before kernels dereference it
        if offsets[i + 1] <= offsets[i]:
            raise Error("ValueError: TreeExplainer requires increasing tree offsets")
    if nn < 1 or Int(py=forest[1].shape[0]) != nn or Int(py=forest[2].shape[0]) != nn or Int(py=forest[3].shape[0]) != nn or Int(py=forest[4].shape[0]) != nn * k:
        raise Error("ValueError: TreeExplainer node buffers differ from forest offsets")
    var cover = admitted_vector(nn, "<i4", context)
    var meta = admitted_vector(3, "<i4", context)
    var addresses = Python.list()
    # Hold backing storage independently; public Array slots can change.
    # The private owner must not retain mutable exposed Array metadata.
    var keep = Python.list()
    for i in range(5):  # driver-loop: over the five flat forest arrays
        _ = py_call(addresses.append, trees_address(forest[i]))
        _ = py_call(keep.append, array_owner_once(forest[i], context))
    _ = py_call(keep.append, array_owner_once(scales, context))
    _ = py_call(keep.append, array_owner_once(cover, context))
    var forest_words = List[Int](capacity=5)
    for i in range(5):  # driver-loop: over the five flat forest arrays
        forest_words.append(trees_address(forest[i]))
    var owner = PythonObject(alloc=TreeShapOwner(PythonObject(None), glue, XT_TREE_SHAP_CACHE_RELEASE, 0))
    var held = owner.downcast_value_ptr[TreeShapOwner]()
    # XT_TREE_SHAP_PREPARE: the GPU column keeps the forest, cover and leaf table under a handle (the former
    # `x_trees_tree_shap_prepare_retain`, registered on the GPU binding only), the CPU column prepares the
    # explainer's own buffers and returns 0 (the former `x_trees_tree_shap_prepare`).
    var prep_words: List[Int] = [nb, d, nt, k, nn]
    var handle = xt_tree_shap_prepare(glue, forest_words, trees_address(scales), trees_address(bg),
                                      trees_address(cover), trees_address(ev), trees_address(meta), prep_words)
    # The old door refused a non-positive retained handle where it called the retaining prepare: the GPU binding.
    # A keyed GPU glue (vendor 1-3) is that column. A glue with no vendor word (0xFF, `trees_glue_ref`) is a GPU
    # binding built with no accelerator target, whose glue runs the CPU column (xtrees/glue_runs.mojo
    # XTREES_DEVICE_OPS is False there: checks/vendor.mojo COMPILED_VENDOR "none" has no GPU target) and returns 0:
    # the plain values path then serves it, as on the host image (audit lane A3e: refusing 0 there refused every
    # explainer of such a build).
    var vendor = entry_ref_vendor(glue)
    if handle < 0 or (handle == 0 and vendor >= 1 and vendor <= 3):
        raise Error("ValueError: TreeExplainer cache handle must be positive")
    held[].handle = handle
    var mp = _I32(unsafe_from_address=trees_address(meta))
    var slots = Int(mp[0])
    var depth = Int(mp[1])
    var width = 8
    while width < min(slots, depth) + 1:  # small-loop(path width power of two, at most 6 steps)
        width *= 2
    if width > 256:
        raise Error("NotImplementedError: TreeExplainer supports paths with at most 255 distinct split features")
    # The host column's retained-cache arm (`x_trees_tree_shap_cache_enabled` / `_cache_create`) was read here by
    # name; its switch is the comptime False of providers/python/xtrees_api_pyapi_door.mojo `_TREE_SHAP_CACHE`
    # (the T44 arm, tombstoned 2026-11-15) and `tree_shap_cache_create_args` refuses always, so the read never
    # created a cache: removed with the by-name reads (wave 6 lane L3e).
    var shape = Python.tuple(nt, k, nn, slots, width)
    # state[6] / state[7] were the by-name values entries (plain, cached); the owner's glue replaces both.
    held[].state = Python.tuple(addresses, trees_address(scales), trees_address(cover), shape, d, keep,
                                PythonObject(None), PythonObject(None), mode)
    var changes = Python.dict()
    var names = Python.tuple("model", "data", "feature_perturbation", "model_output", "numeric_mode", "_bg", "n_outputs_", "_forest", "_tscale", "_cover", "_shape", "expected_value", "n_features_in_", "_shap_native", "_shap_cache", "_shap_closed")
    var expected = PythonObject(Float64(_F32(unsafe_from_address=trees_address(ev))[0])) if k == 1 else ev
    var values = Python.tuple(model, data, perturb, output, requested, bg, k, forest, scales, cover, shape, expected, d, owner, PythonObject(held[].handle) if held[].handle > 0 else PythonObject(None), False)
    for i in range(len(names)):  # driver-loop: over fixed explainer state fields
        py_setitem(changes, names[i], values[i])
    _replace(fields, changes, context)
    _ = captures
    _ = ev
    _ = meta
    return PythonObject(None)


# Lane shap-interact-1 (2026-11-29): TreeExplainer over an ImportedTreeModel,
# and the interaction values of every TreeExplainer.

# `_sibling` (a by-name read of an export beside a captured entry) deleted by wave 6 lane L3e: every call runs
# through the owner's glue of the same image (rg: no other user); recoverable at this commit's parent.


def _construct_imported(fields: PythonObject, args: PythonObject, context: PythonObject,
                        snapshots: PythonObject) raises -> PythonObject:
    """TreeExplainer(ImportedTreeModel, data=None | rows): the explainer runs
    in the model's own image (its captured predict entry's module), on the
    model's registry handle; its covers are the background rows' counts, or
    with data=None the node covers the model file stores (XGBoost
    sum_hessian, LightGBM internal_count / leaf_count: what XGBoost's
    pred_contribs and LightGBM's pred_contrib use). The state tuple has the
    layout `trees_explainer_operation` reads: state[0] None marks the
    imported form; the values run through the owner's glue with the handle."""
    var model = args[0]
    var data = args[1]
    var mfields = _fields(model)
    var mowner = _get(mfields, "_import_native")
    if mowner is None:
        raise Error("RuntimeError: TreeExplainer: the ImportedTreeModel has not been initialized")
    _admit_owner(mowner)
    var mheld = mowner.downcast_value_ptr[TreeShapOwner]()
    if mheld[].closed or mheld[].handle <= 0:
        raise Error("RuntimeError: TreeExplainer: the ImportedTreeModel has been closed")
    var mstate = mheld[].state
    var requested = args[4] if args[4] is not None else _get(mfields, "numeric_mode")
    var nk = trees_keys()
    var mode = _tree_mode(requested if requested is not None else py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE))
    if mode != String(mstate[9]):
        raise Error("ValueError: TreeExplainer numeric_mode differs from the model's")
    # THE GLUE of the model's own image (the key its constructor read, state[10]; wave 6 lane L3e: was
    # `_sibling` reads of its by-name exports beside the model's captured predict entry).
    var glue_key = mstate[10]
    if glue_key is None:
        raise Error("RuntimeError: TreeExplainer requires the compiled entry x_trees_import_shap_prepare (rebuild the x_trees bindings)")
    var glue = trees_glue_ref(glue_key)
    var d = Int(py=mstate[1])
    var k = Int(py=mstate[2])
    var nt = Int(py=mstate[3])
    var bg = PythonObject(None)
    var nb = 0
    var bg_addr = 0
    if data is not None:
        bg = _snapshot(data, "<f4", 2, "data", context, snapshots)
        nb = Int(py=bg.shape[0])
        if Int(py=bg.shape[1]) != d:
            raise Error("ValueError: TreeExplainer: data has " + String(Int(py=bg.shape[1]))
                        + " features; the model reads " + String(d))
        if nb < 1:
            raise Error("ValueError: TreeExplainer: data must hold at least one row")
        bg_addr = trees_address(bg)
    var ev = admitted_vector(k, "<f4", context)
    var meta = admitted_vector(3, "<i4", context)
    var owner = PythonObject(alloc=TreeShapOwner(PythonObject(None), glue, XT_IMPORT_SHAP_RELEASE, 0))
    var held = owner.downcast_value_ptr[TreeShapOwner]()
    var handle = xt_import_shap_prepare(glue, trees_address(ev), trees_address(meta), mheld[].handle, bg_addr, nb, d)
    if handle < 1:
        raise Error("ValueError: TreeExplainer cache handle must be positive")
    held[].handle = handle
    var mp = _I32(unsafe_from_address=trees_address(meta))
    var slots = Int(mp[0])
    var depth = Int(mp[1])
    var width = 8
    while width < min(slots, depth) + 1:  # small-loop(path width power of two, at most 6 steps)
        width *= 2
    if width > 256:
        raise Error("NotImplementedError: TreeExplainer supports paths with at most 255 distinct split features")
    var shape = Python.tuple(nt, k, 0, slots, width)
    held[].state = Python.tuple(PythonObject(None), 0, 0, shape, d, Python.list(), PythonObject(None),
                                PythonObject(None), mode)
    var changes = Python.dict()
    var names = Python.tuple("model", "data", "feature_perturbation", "model_output", "numeric_mode", "_bg", "n_outputs_", "_forest", "_tscale", "_cover", "_shape", "expected_value", "n_features_in_", "_shap_native", "_shap_cache", "_shap_closed")
    var expected = PythonObject(Float64(_F32(unsafe_from_address=trees_address(ev))[0])) if k == 1 else ev
    var vals = Python.tuple(model, data, args[2], args[3], args[4], bg, k, PythonObject(None), PythonObject(None), PythonObject(None), shape, expected, d, owner, PythonObject(held[].handle), False)
    for i in range(len(names)):  # driver-loop: over fixed explainer state fields
        py_setitem(changes, names[i], vals[i])
    _replace(fields, changes, context)
    _ = ev
    _ = meta
    _ = bg
    return PythonObject(None)


# Lane shap-gbdt-1 (2026-11-29): TreeExplainer over this library's own
# GradientBoosting (and its GradientBoostingClassifier / Regressor adapters,
# through the GradientBoosting they hold). The model text `model_` is read
# ONCE per explainer by the x_trees image's import entry
# (xtrees/tree_import.mojo `gbdt_text_load`) into an imported forest that the
# explainer itself owns, and the imported model's TreeSHAP entries explain it:
# the flat-forest, DART and imported explainers run their code unchanged.

def _gbdt_kind(model: PythonObject, context: PythonObject) raises -> String:
    """The kind `gbdt` or `gbdt_adapter` when the class of `model` is
    connected under it (python/mojolearn/_native_trees_bridge.py `register`),
    else the empty string."""
    var cls = py_type(model)
    var table = context["trees_classes"]
    var keys = py_call(builtin_types()[].t_list, table)
    for i in range(len(keys)):  # driver-loop: connected exact tree classes
        if cls is keys[i]:
            var kind = String(table[keys[i]])
            if kind == "gbdt" or kind == "gbdt_adapter":
                return kind
            return String("")
    return String("")


def _construct_gbdt(fields: PythonObject, args: PythonObject, context: PythonObject, snapshots: PythonObject,
                    kind: String) raises -> PythonObject:
    """TreeExplainer(GradientBoosting, data=None | rows). Covers: the
    background rows' counts, or with data=None the leaf weights the model
    text stores (refused by name when it stores none). The state tuple has
    the imported form's layout (state[0] None; the values run through the
    owner's glue with the handle), so `shap_values` and `shap_interaction_values`
    take the imported paths; the handle's release entry also releases the
    converted forest."""
    var model = args[0]
    var data = args[1]
    var learner = model
    if kind == "gbdt_adapter":
        learner = _get(_fields(model), "_learner_")
        if learner is None:
            raise Error("RuntimeError: the model is not fitted yet")
        if _gbdt_kind(learner, context) != "gbdt":
            raise Error("TypeError: TreeExplainer: the adapter's learner is not a GradientBoosting model")
    var lfields = _fields(learner)
    var text = _get(lfields, "model_")
    if text is None:
        raise Error("RuntimeError: the model is not fitted yet")
    if py_type(text) is not builtin_types()[].t_str:
        raise Error("TypeError: TreeExplainer: the GradientBoosting model text (model_) must be a str")
    if _get(lfields, "category_map_") is not None:
        raise Error("NotImplementedError: TreeExplainer: this GradientBoosting model has categorical features"
                    " (cat_features): its splits test a category or a target statistic, not a threshold on a"
                    " column of X, so tree SHAP values over the input columns do not apply. Explain a model"
                    " fitted without cat_features (categories encoded as numbers)")
    var requested = args[4] if args[4] is not None else _get(lfields, "numeric_mode")
    var nk = trees_keys()
    var mode = _tree_mode(requested if requested is not None else py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE))
    var fitted = _get(lfields, "numeric_mode_")
    if fitted is not None and _tree_mode(fitted) != mode:
        raise Error("ValueError: TreeExplainer numeric_mode differs from the fitted model")
    var table = trees_table(context, mode, "_mojolearn_x_trees")
    # THE GLUE (wave 6 lane L3e): XT_IMPORT_LOAD / XT_IMPORT_RELEASE / XT_IMPORT_SHAP_PREPARE /
    # XT_IMPORT_SHAP_RELEASE_MODEL and the values operations (were five by-name reads called with boxed lists).
    var glue_key = trees_glue_key(table)
    if glue_key is None:
        raise Error("TypeError: TreeExplainer requires compiled entry x_trees_import_load")
    var glue = trees_glue_ref(glue_key)
    var lmeta = admitted_vector(IMP_META_WORDS, "<i4", context)
    # The model text's UTF-8 bytes as CPython holds them (no copy; `text` stays alive in the learner's fields and
    # is named after the call); the run copies them once, as the former export's String(py=...) did (audit lane
    # A3e: a String built here first was a second copy of the whole model text).
    var cpy = cpython_table()
    var text_bytes = 0
    var text_address = cpython_utf8(cpy, text._obj_ptr, text_bytes)
    if text_address == 0:
        # a str with no UTF-8 form: the old conversion's own error, raised by the same conversion
        cpy[].PyErr_Clear()
        _ = String(py=text)
        raise Error("TypeError: TreeExplainer: the GradientBoosting model text (model_) must be a str")
    var handle = xt_import_load(glue, text_address, text_bytes, False, Int(IMP_FORMAT_GBDT), trees_address(lmeta))
    _ = text  # its UTF-8 bytes were read by address inside the call above
    if handle < 1:
        raise Error("ValueError: TreeExplainer model handle must be positive")
    # Until the explainer's handle owns the forest, this guard releases it on
    # any refusal below.
    var guard = TreeShapOwner(PythonObject(None), glue, XT_IMPORT_RELEASE, handle)
    var lp = _I32(unsafe_from_address=trees_address(lmeta))
    var d = Int(lp[IMP_META_FEATURES])
    var k = Int(lp[IMP_META_GROUPS])
    var nt = Int(lp[IMP_META_TREES])
    var bg = PythonObject(None)
    var nb = 0
    var bg_addr = 0
    if data is not None:
        bg = _snapshot(data, "<f4", 2, "data", context, snapshots)
        nb = Int(py=bg.shape[0])
        if Int(py=bg.shape[1]) != d:
            raise Error("ValueError: TreeExplainer: data has " + String(Int(py=bg.shape[1]))
                        + " features; the model reads " + String(d))
        if nb < 1:
            raise Error("ValueError: TreeExplainer: data must hold at least one row")
        bg_addr = trees_address(bg)
    elif Int(lp[IMP_META_COVERS]) == 0:
        raise Error("NotImplementedError: TreeExplainer: this GradientBoosting model stores no leaf weights for"
                    " node covers (SymmetricTree models do not store them); pass background data")
    var ev = admitted_vector(k, "<f4", context)
    var meta = admitted_vector(3, "<i4", context)
    var owner = PythonObject(alloc=TreeShapOwner(PythonObject(None), glue, XT_IMPORT_SHAP_RELEASE_MODEL, 0))
    var held = owner.downcast_value_ptr[TreeShapOwner]()
    var shap_handle = xt_import_shap_prepare(glue, trees_address(ev), trees_address(meta), handle, bg_addr, nb, d)
    # the explainer's handle now owns the forest: its release frees both
    held[].handle = shap_handle
    guard.handle = 0
    if held[].handle < 1:
        raise Error("RuntimeError: TreeExplainer: invalid native handle")
    var mp = _I32(unsafe_from_address=trees_address(meta))
    var slots = Int(mp[0])
    var depth = Int(mp[1])
    var width = 8
    while width < min(slots, depth) + 1:  # small-loop(path width power of two, at most 6 steps)
        width *= 2
    if width > 256:
        raise Error("NotImplementedError: TreeExplainer supports paths with at most 255 distinct split features")
    var shape = Python.tuple(nt, k, 0, slots, width)
    held[].state = Python.tuple(PythonObject(None), 0, 0, shape, d, Python.list(), PythonObject(None),
                                PythonObject(None), mode)
    var changes = Python.dict()
    var names = Python.tuple("model", "data", "feature_perturbation", "model_output", "numeric_mode", "_bg", "n_outputs_", "_forest", "_tscale", "_cover", "_shape", "expected_value", "n_features_in_", "_shap_native", "_shap_cache", "_shap_closed")
    var expected = PythonObject(Float64(_F32(unsafe_from_address=trees_address(ev))[0])) if k == 1 else ev
    var vals = Python.tuple(model, data, args[2], args[3], args[4], bg, k, PythonObject(None), PythonObject(None), PythonObject(None), shape, expected, d, owner, PythonObject(held[].handle), False)
    for i in range(len(names)):  # driver-loop: over fixed explainer state fields
        py_setitem(changes, names[i], vals[i])
    _replace(fields, changes, context)
    _ = ev
    _ = meta
    _ = bg
    _ = lmeta
    _ = guard^
    return PythonObject(None)


def _interactions(fields: PythonObject, owner: PythonObject, args: PythonObject,
                  context: PythonObject) raises -> PythonObject:
    """`TreeExplainer.shap_interaction_values(X)`: Float32 (n, d, d) for one
    output, else (n, d, d, n_outputs); [r, c, i] is the interaction of
    features c and i (halved, as `shap` returns it), [r, c, c] the main
    effect, and each row of a matrix sums to that feature's SHAP value. The
    entry is the interactions twin of the one `shap_values` calls, taken
    from the same module (so the same image and the same retained state);
    `shap_values` itself is unchanged."""
    var held = owner.downcast_value_ptr[TreeShapOwner]()
    if held[].closed:
        raise Error("RuntimeError: this TreeExplainer has been closed")
    if len(args) > 1:
        _shap_call_words(args, native_loaded_module("builtins"), "shap_interaction_values")
    var state = held[].state
    var requested = _get(fields, "numeric_mode")
    if requested is not None and _tree_mode(requested) != String(state[8]):
        raise Error("ValueError: TreeExplainer numeric_mode changed after preparation")
    var snapshots = Python.dict()
    var x = _snapshot(args[0], "<f4", 2, "X", context, snapshots)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    if d != Int(py=state[4]):
        raise Error("ValueError: X feature count differs from TreeExplainer background data")
    var shape = state[3]
    var nt = Int(py=shape[0])
    var k = Int(py=shape[1])
    var nn = Int(py=shape[2])
    var slots = Int(py=shape[3])
    var width = Int(py=shape[4])
    var dst = admitted_vector(n * d * d * k, "<f4", context)
    # Through the owner's glue (wave 6 lane L3e; were `_sibling` by-name reads of the interactions twins).
    if state[0] is None:
        _ = xt_shap_handle_values(held[].glue, XT_IMPORT_SHAP_INTERACTIONS, held[].handle, trees_address(x),
                                  trees_address(dst), n, slots, width)
    elif held[].handle > 0:
        _ = xt_shap_handle_values(held[].glue, XT_TREE_SHAP_CACHE_INTERACTIONS, held[].handle, trees_address(x),
                                  trees_address(dst), n, slots, width)
    else:
        var words: List[Int] = [n, d, nt, k, nn, slots, width]
        _ = xt_tree_shap_values(held[].glue, _forest_words(state[0]), Int(py=state[1]), Int(py=state[2]),
                                trees_address(x), trees_address(dst), words, True)
    _ = x
    _ = owner
    return trees_reshape(dst, Python.tuple(n, d, d) if k == 1 else Python.tuple(n, d, d, k), context)


def trees_explainer_operation(model: PythonObject, operation: Int, args: PythonObject,
                              context: PythonObject) raises -> PythonObject:
    """One `trees_explainer_*` method by its leaf code
    (bindings/operation_names_trees.mojo; lane bw3-trees). OP_LEAF_NONE (a
    name the table does not hold) reaches the same refusal as before."""
    classical_check_layout(model, context)
    var fields = _fields(model)
    if operation == TREES_OPN_TREES_EXPLAINER_INIT:
        # args[5] is the constructor's `device` (lane vdf-misc): admitted
        # first; "cpu" beside a GPU set constructs on the CPU table set, and
        # the entries captured here are the ones every `shap_values` call
        # runs (no later read of the device).
        var device = trees_explainer_device(args[5], "TreeExplainer", context)
        if args[5] is not None:
            # The explained forest's side: its own `device` (None: this
            # installation's), or the CPU for the host forest. An explicit
            # word that disagrees is refused before any work
            # (core/function_device_fitted.mojo), as for the other explainers.
            var nk = trees_keys()
            var host = py_get(context, nk[].k_trees_explainer_host_forest)
            var member = DEVICE_CPU
            if host is None or py_type(args[0]) is not host:
                member = device_request(py_fields(args[0]), native_loaded_module("builtins"))
            function_device_fitted(device, member, "TreeExplainer", classical_estimator_name(args[0]))
        return _construct(fields, args, trees_explainer_run(model, fields, args[5], device, args[4], context))
    var owner = _get(fields, "_shap_native")
    if owner is None:
        raise Error("RuntimeError: TreeExplainer has not been initialized by the native owner")
    _admit_owner(owner)
    var held = owner.downcast_value_ptr[TreeShapOwner]()
    if operation == TREES_OPN_TREES_EXPLAINER_CLOSE:
        var changes = Python.dict()
        var nk = trees_keys()
        py_setitem(changes, nk[].k__shap_cache, PythonObject(None))
        py_setitem(changes, nk[].k__shap_closed, PythonObject(True))
        _replace(fields, changes, context)
        held[].close()
        return PythonObject(None)
    if operation != TREES_OPN_TREES_EXPLAINER_VALUES:
        if operation == TREES_OPN_TREES_EXPLAINER_INTERACTIONS:
            # lane shap-interact-1: a later code, tested only off the values path
            return _interactions(fields, owner, args, context)
        raise Error("unknown TreeExplainer operation")
    if held[].closed:
        raise Error("RuntimeError: this TreeExplainer has been closed")
    if len(args) > 1:
        _shap_call_words(args, native_loaded_module("builtins"), "shap_values")
    var state = held[].state
    var requested = _get(fields, "numeric_mode")
    if requested is not None and _tree_mode(requested) != String(state[8]):
        raise Error("ValueError: TreeExplainer numeric_mode changed after preparation")
    var snapshots = Python.dict()
    var x = _snapshot(args[0], "<f4", 2, "X", context, snapshots)
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    if d != Int(py=state[4]):
        raise Error("ValueError: X feature count differs from TreeExplainer background data")
    var shape = state[3]
    var nt = Int(py=shape[0])
    var k = Int(py=shape[1])
    var nn = Int(py=shape[2])
    var slots = Int(py=shape[3])
    var width = Int(py=shape[4])
    var phi = admitted_vector(n * d * k, "<f4", context)
    # Through the owner's glue (wave 6 lane L3e; were the by-name values entries kept in state[6] / state[7]).
    if held[].handle > 0:
        var op = XT_IMPORT_SHAP_VALUES if state[0] is None else XT_TREE_SHAP_CACHE_VALUES
        _ = xt_shap_handle_values(held[].glue, op, held[].handle, trees_address(x), trees_address(phi), n, slots,
                                  width)
    else:
        var words: List[Int] = [n, d, nt, k, nn, slots, width]
        _ = xt_tree_shap_values(held[].glue, _forest_words(state[0]), Int(py=state[1]), Int(py=state[2]),
                                trees_address(x), trees_address(phi), words, False)
    _ = x
    _ = owner
    return trees_reshape(phi, Python.tuple(n, d) if k == 1 else Python.tuple(n, d, k), context)
