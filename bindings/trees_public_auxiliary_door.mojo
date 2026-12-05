# SPDX-License-Identifier: Apache-2.0
# Forest auxiliary buffer planning only. The existing x_trees entry owns every
# walk, leaf ID and strict increasing-tree prefix reduction on every target,
# reached through its typed glue table (XT_FOREST_AUXILIARY, XT_APPLY; lane SCR,
# wave 6: were the by-name exports x_trees_forest_auxiliary / x_trees_apply).
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_get, py_contains
from bindings.py_typed_call import py_call_typed
from bindings.mode_metadata_native_door import _fields
from bindings.native_instance_item_pack import native_instance_item
from bindings.classical_pandas_door import classical_admit_value
from bindings.classical_attributes_door import classical_check_layout
from bindings.trees_public_forest_door import forest_kind, forest_effective_mode, _check_mode
from bindings.trees_public_inputs_door import (
    trees_builtins, trees_address, trees_table,
)
from bindings.trees_glue_key_unpack import trees_glue_key, trees_glue_ref
from xtrees.glue_calls import xt_forest_auxiliary, xt_apply
from bindings.admitted_input_unpack import admit_f32, admitted_array, classical_view, admitted_dtype
from bindings.classical_arrays_door import classical_address, classical_c_order
from bindings.trees_keys_unpack import trees_keys
from bindings.py_balanced import py_item
from bindings.member_held_view_door import member_held_route_plan
from providers.python.forest_member_common_boundary_door import forest_member_route
from core.forest_member_run import FM_QUERY_TREE_SHAPE
from core.member_families import MEMBER_FAMILY_TREE, member_table_resolve
from core.entry_table import EntryRef, entry_ref_unresolved
from core.native_descriptor_abi import NativeDescriptorCall
from core.device_route import DeviceRoute, DEVICE_GPU
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, MemberRef, member_call, MEMBER_OP_PREDICT, MEMBER_I32, MEMBER_FAMILY_QUERY,
)
# TOMBSTONE: trees_f32 / trees_view / trees_empty uses (the trees admission aliases) deleted 2026-11-09 by lane a1b-doors-opt-in-trees-linear; code recoverable at f59d913b0b.
# Restore: experiments/removed/A1B_LABELS_ADMISSION_COPY.patch.


def _field(fields: PythonObject, name: String) raises -> PythonObject:
    if not py_contains(fields, PythonObject(name)):
        raise Error("AttributeError: forest model has no attribute '" + name + "'")
    return native_instance_item(fields, PythonObject(name))


def tree_export_state(model: PythonObject, forest: Bool) raises -> PythonObject:
    """`trees_forest_getstate` (`forest`) or `trees_gbdt_getstate`: the
    dispatcher passes the test of its leaf code (lane bw3-trees)."""
    # Shallow copies keep arbitrary application metadata by identity. Reading
    # actual dictionary storage avoids __dict__/copy hooks, and the original
    # dictionary retains removed resident owners throughout this operation.
    var fields = _fields(model)
    var state = py_call(trees_builtins().dict, fields)
    if forest:
        _ = py_call(state.pop, "_resident_holder", PythonObject(None))
        _ = py_call(state.pop, "_resident_forest", PythonObject(None))
    else:
        # IsolationForest's state is `member_isolation_forest_boundary_door.iforest_getstate`
        # (lane fix-iforest-save-device-forest: it carries the fitted forest).
        _ = py_call(state.pop, "_resident", PythonObject(None))
    _ = fields
    return state


def _dimension(fields: PythonObject, name: String, context: PythonObject) raises -> Int:
    var value = _field(fields, name)
    classical_admit_value(value, context)
    return Int(py=py_call_typed(trees_builtins().int, value))


def _model_buffers(fields: PythonObject, trees: Int, outputs: Int,
                   context: PythonObject) raises -> PythonObject:
    var names = Python.tuple("_offsets", "_colid", "_quesval", "_left_child", "_leaves")
    var types = Python.tuple("<i4", "<i4", "<f4", "<i4", "<f4")
    var addresses = Python.list()
    var owners = Python.list()
    var sizes = List[Int]()
    for i in range(5):  # driver-loop: five immutable forest buffers, no numerical work
        var value = _field(fields, String(names[i]))
        classical_admit_value(value, context)
        var view = classical_view(value, context, String(names[i]), True)
        if (Int(py=view.ndim) != 1 or admitted_dtype(view, context) != String(types[i])
                or not classical_c_order(view, context)):
            raise Error("TypeError: forest auxiliary requires flat native " + String(types[i]) + " model storage")
        _ = py_call(addresses.append, classical_address(view))
        _ = py_call(owners.append, view)
        sizes.append(Int(py=view.size))
    # The kernel checks each node/child, but an address-only ABI cannot know
    # buffer lengths. Bound offsets before handing it pointers; spare trailing
    # storage remains allowed, as in a retained prefix/slice of a forest.
    if sizes[0] < trees + 1:
        raise Error("forest auxiliary model offsets do not cover all trees")
    var offsets = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=addresses[0]))
    var previous = Int(offsets[0])
    if previous < 0:
        raise Error("forest auxiliary model offsets must be nonnegative")
    for i in range(trees):  # driver-loop: integer storage bounds for each retained tree
        var end = Int(offsets[i + 1])
        if end <= previous or end > sizes[1] or end > sizes[2] or end > sizes[3] or end > sizes[4] // outputs:
            raise Error("forest auxiliary model buffers do not match tree offsets")
        previous = end
    return Python.tuple(addresses, owners)


def forest_shape(model: PythonObject, operation: String,
                 context: PythonObject) raises -> PythonObject:
    """Finished scalar depth/leaf count from the existing native tree walk."""
    var fields = _fields(model)
    var nk = trees_keys()
    if not py_contains(fields, nk[].k__offsets):
        raise Error("RuntimeError: this estimator is not fitted yet")
    classical_admit_value(py_get(fields, nk[].k_numeric_mode), context)
    # Shape metadata historically selects the requested/default tier, without
    # imposing prediction's fitted-tier mismatch check on this integer walk.
    var requested = _check_mode(py_get(fields, nk[].k_numeric_mode))
    if requested is None:
        requested = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
        classical_admit_value(requested, context)
        requested = _check_mode(requested)
    var mode = String(requested)
    # THE MEMBER (wave 6 lane L3e): the Tree member of this mode's forest image (the image DecisionTree fits and
    # predicts on), its FM_QUERY_TREE_SHAPE (core/forest_member_run.mojo). The door called the x_trees image's
    # `x_trees_tree_shape` export by name with a boxed list. The plan: the model's held one (a fitted model: one
    # record read), else the table entry of the mode's image (no capability probe: the query reads none).
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var native_got = Optional[PythonObject]()
    try:
        native_got = trees_table(context, mode, "_mojolearn_rf")
    except error:
        # Preserve the absent-image refusal of the old public helper.
        if not String(error).startswith("ImportError:"):
            raise error^
    if not native_got:
        raise Error("NotImplementedError: mojolearn: get_depth/get_n_leaves need the x_trees binding's x_trees_tree_shape (rebuild without -D MOJOLEARN_IDN_TREE_SHAPE_NATIVE_OFF)")
    var native = native_got.value()
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, native, context)
    var keyed = True
    if prior.published and prior.plan.family == MEMBER_FAMILY_TREE:
        plan = prior.plan.copy()
    else:
        plan.family = MEMBER_FAMILY_TREE
        try:
            plan.route = forest_member_route(native, False)
        except error:
            # Only "the forest binding publishes no native entry table" (no `rf_native_key`) falls to the unkeyed
            # entry below; a vendor build never reaches it (the same one dict read as before).
            if not String(error).startswith("ImportError:"):
                raise error^
            keyed = False
        if keyed:
            plan.member = MemberRef(member_table_resolve(MEMBER_FAMILY_TREE, plan.route.mode, plan.route.vendor,
                                                         entry_ref_unresolved().call), 0)
    if not keyed:
        # A build with no vendor word (no `rf_native_key`, no member table slot): the image's own Tree member
        # entry, its address recorded once by the bridge (xtrees/tree_member.mojo `TreeMemberUnkeyed`), the form
        # of the metrics r2 key (c14e40e8e1). The old door served these builds through x_trees_tree_shape. The
        # query reads no route word.
        var unkeyed = py_get(native, PythonObject("rf_tree_member_unkeyed_key"))
        if unkeyed is None:
            raise Error("ImportError: mojolearn: the forest binding publishes no native entry table")
        plan.route = DeviceRoute(DEVICE_GPU)
        plan.route.mode = Int(py=unkeyed[0])
        plan.route.vendor = -1
        var entry = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=Int(py=unkeyed[1]))[0]
        plan.member = MemberRef(EntryRef(entry, 0), 0)
    var offsets_object = _field(fields, "_offsets")
    var left_object = _field(fields, "_left_child")
    classical_admit_value(offsets_object, context)
    classical_admit_value(left_object, context)
    var offsets = classical_view(offsets_object, context, "offsets")
    var left = classical_view(left_object, context, "left")
    if (Int(py=offsets.ndim) != 1 or admitted_dtype(offsets, context) != "<i4" or not classical_c_order(offsets, context)
            or Int(py=offsets.size) < 2):
        raise Error("TypeError: tree shape requires flat int32 offsets covering the first tree")
    if Int(py=left.ndim) != 1 or admitted_dtype(left, context) != "<i4" or not classical_c_order(left, context):
        raise Error("TypeError: tree shape requires flat int32 child storage")
    # The bound check of the first tree's node range and the walk run in the member (THE TREE SHAPE QUERY).
    var shape = List[Int32](length=2, fill=0)
    var call = MemberCall(plan.route, 0)
    call.x = MemberMatrix(Int(py=classical_address(offsets)), 1, Int(py=offsets.size), MEMBER_I32)
    call.y = MemberMatrix(Int(py=classical_address(left)), 1, Int(py=left.size), MEMBER_I32)
    call.dst = MemberMatrix(Int(shape.unsafe_ptr()), 1, 2, MEMBER_I32)
    call.flags = MEMBER_FAMILY_QUERY
    call.block = FM_QUERY_TREE_SHAPE
    _ = member_call(plan.member, MEMBER_OP_PREDICT, call)
    var value = Int(shape[0 if operation == "trees_public_forest_depth" else 1])
    _ = len(shape)
    _ = offsets  # the member read both fields' words through the addresses above
    _ = left
    _ = prior.keeper
    return PythonObject(value)


def embedding_apply(model: PythonObject, args: PythonObject,
                    context: PythonObject) raises -> PythonObject:
    """RandomTreesEmbedding.apply admission, dispatch, allocation and output."""
    var b = trees_builtins()
    var cls = py_type(model)
    if py_type(cls) is not b.type:
        raise Error("TypeError: tree embedding requires ordinary class metadata")
    var nk = trees_keys()
    var ancestry = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, cls)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var kind = Optional[PythonObject]()
    for i in range(len(ancestry)):  # driver-loop: passive class ancestry preserves inherited embedding interfaces
        var got = py_get(py_item(context, nk[].k_trees_boost_classes), ancestry[i])
        if got is not None:
            kind = got
            break
    if not kind or String(kind.value()) != "rte":
        raise Error("TypeError: tree embedding requires its connected class")
    var fields = _fields(model)
    if not py_contains(fields, nk[].k_forest_):
        raise Error("RuntimeError: this estimator is not fitted yet")
    classical_admit_value(args, context)
    var x = admit_f32(args[0], 2, "X", context, finite=False)
    var features = _dimension(fields, "n_features_in_", context)
    if x.cols != features:
        raise Error("X has " + String(x.cols) + " features, fit saw " + String(features))
    var trees = _dimension(fields, "n_trees_", context)
    if features < 1 or trees < 1 or x.rows > 2147483647 or features > 2147483647 or trees > 2147483647:
        raise Error("tree embedding requires positive Int32 dimensions")
    if x.rows > 0 and trees > 2305843009213693951 // x.rows:
        raise Error("tree embedding output exceeds addressable bytes")
    var forest = _field(fields, "forest_")
    classical_check_layout(forest, context)
    var forest_fields = _fields(forest)
    var buffers = _model_buffers(forest_fields, trees, 1, context)
    classical_admit_value(py_get(fields, nk[].k_numeric_mode), context)
    # The embedding's former _bind selected its requested/default mode.
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    classical_admit_value(mode, context)
    var native = trees_table(context, String(_check_mode(mode)), "_mojolearn_x_trees")
    # THE GLUE (lane SCR, wave 6): XT_APPLY of this image's x_trees glue entry, the body the by-name export
    # `x_trees_apply` ran (xtrees/glue_runs.mojo `apply_run`), one typed call with the GIL held as the export held
    # it; a build with no vendor word through its recorded entry; a table with neither key refused in the absent
    # export's words.
    var glue_key = trees_glue_key(native)
    if glue_key is None:
        raise Error("ImportError: mojolearn: the x_trees binding has no x_trees_apply")
    var out = admitted_array(Python.tuple(x.rows, trees), "<i4", context)
    var model_addresses = buffers[0]
    var glue = trees_glue_ref(glue_key)
    _ = xt_apply(glue, Int(py=model_addresses[0]), Int(py=model_addresses[1]), Int(py=model_addresses[2]),
                 Int(py=model_addresses[3]), x.address, trees_address(out), x.rows, features, 0, trees)
    _ = x
    _ = buffers^
    return out


def forest_auxiliary(model: PythonObject, operation: String, args: PythonObject,
                     context: PythonObject) raises -> PythonObject:
    var fields = _fields(model)
    # The old auxiliary APIs were not predict decorators: retain their own
    # fitted refusal and as_f32_c rank/empty/width validation contract.
    var nk = trees_keys()
    if not py_contains(fields, nk[].k__offsets):
        raise Error("RuntimeError: this estimator is not fitted yet")
    classical_admit_value(args, context)
    var x = admit_f32(args[0], 2, "X", context, finite=False)
    var features = _dimension(fields, "n_features_in_", context)
    if x.cols != features:
        raise Error("X has " + String(x.cols) + " features, fit saw " + String(features))
    var trees = _dimension(fields, "_n_trees", context)
    var outputs = _dimension(fields, "_num_outputs", context)
    var rows = x.rows
    if features < 1 or trees < 1 or outputs < 1:
        raise Error("forest auxiliary requires positive dimensions")
    # Existing kernel ABI limits: Int32 dimensions and signed byte offsets,
    # checked before allocating requested outputs, never workload thresholds.
    if rows > 2147483647 or features > 2147483647 or trees > 2147483647 or outputs > 2147483647:
        raise Error("forest auxiliary dimensions exceed Int32")
    if rows > 0 and (features > 2305843009213693951 // rows or trees > 2305843009213693951 // rows // outputs):
        raise Error("forest auxiliary requested buffers exceed addressable bytes")
    var leaf_requested = operation == "apply" or operation == "predict_with_leaves"
    var prefix_requested = operation == "staged_predict"
    var prediction_requested = operation == "predict_with_leaves"
    var leaf = admitted_array(Python.tuple(rows, trees), "<i4", context) if leaf_requested else PythonObject(None)
    var prefix = admitted_array(Python.tuple(rows, trees, outputs), "<f4", context) if prefix_requested else PythonObject(None)
    var prediction = admitted_array(Python.tuple(rows, outputs), "<f4", context) if prediction_requested else PythonObject(None)
    classical_admit_value(py_get(fields, nk[].k_numeric_mode), context)
    classical_admit_value(py_get(fields, nk[].k__fit_numeric_mode), context)
    var mode = forest_effective_mode(fields, context)
    var native = trees_table(context, mode, "_mojolearn_x_trees")
    # THE GLUE (lane SCR, wave 6): XT_FOREST_AUXILIARY of this image's x_trees glue entry, the body the by-name
    # export `x_trees_forest_auxiliary` ran (xtrees/glue_runs.mojo `forest_auxiliary_run`), one typed call with the
    # GIL held as the export held it. The key is the table's (`x_trees_native_key`), or on a build with no vendor
    # word the image's recorded entry (`x_trees_glue_unkeyed_key`): served as the export served it. A table with
    # neither is refused where the absent export was, in its words.
    var glue_key = trees_glue_key(native)
    if glue_key is None:
        raise Error("NotImplementedError: this tree binding does not expose combined auxiliary outputs")
    var buffers = _model_buffers(fields, trees, outputs, context)
    # DecisionTree retains its RF input convention, including a random tree
    # whose flat buffers came from the native inner ExtraTrees fit.
    var rf_input = not forest_kind(model, context).startswith("et_")
    # The five model words the export unboxed from the same list (`_model_buffers`' addresses).
    var model_addresses = buffers[0]
    var offsets_address = Int(py=model_addresses[0])
    var colid_address = Int(py=model_addresses[1])
    var quesval_address = Int(py=model_addresses[2])
    var left_address = Int(py=model_addresses[3])
    var leaves_address = Int(py=model_addresses[4])
    var leaf_address = trees_address(leaf) if leaf_requested else 0
    var prefix_address = trees_address(prefix) if prefix_requested else 0
    var prediction_address = trees_address(prediction) if prediction_requested else 0
    var glue = trees_glue_ref(glue_key)
    var wrote = xt_forest_auxiliary(glue, offsets_address, colid_address, quesval_address, left_address,
                                    leaves_address, x.address, leaf_address, prefix_address, prediction_address,
                                    rows, features, trees, outputs, rf_input)
    _ = x
    _ = buffers^
    if wrote != rows:
        raise Error("RuntimeError: forest auxiliary wrote " + String(wrote) + " of " + String(rows) + " rows")
    if operation == "apply":
        return leaf
    if operation == "staged_predict":
        return prefix
    return Python.tuple(prediction, leaf)
