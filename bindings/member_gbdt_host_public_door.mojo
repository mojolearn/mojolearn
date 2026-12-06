# SPDX-License-Identifier: Apache-2.0
"""HostGBDT's public predicts on the Gbdt member (wave 4g, lane typed-core-L3): `host_tree_predict`,
`host_tree_proba` (and `host_tree_vote`, which the door served as predict for a HostGBDT) of a saved gradient
boosting model run the member's kind 5 on THE VIEW HOLD (bindings/member_held_view_door.mojo), not the host
tree door's `host_gbdt_predict`.

UNPACK is the door's, unchanged: the host tree admission (`host_tree_prepare`, `host_tree_fields`), the
predict_proba refusals before X, X admitted as the door admitted it (a model with a category map: the
column-major coded block of `gbdt_category_admit` / `gbdt_category_apply`; else `host_tree_input`, row-major,
with the door's feature count refusal). RUN is the member's PREDICT / PREDICT_PROBA on the route
`gbdt_host_public_plan` makes once per hold miss: THE CPU CTR APPLY (`route.fourth`, the forest host entry of
the host tree context, `host_tree_key`), i.e. the door's `_host_gbdt_run` (same parse, FH_GBDT_EXPAND_CTR,
FH_GBDT_PREDICT), and for predict_proba the widened raw scores paired by FH_GBDT_SIGMOID_PAIR, as the door did.
The state reads the parse the model holds in `_arrays` by address (THE LENT PARSE, wave 7b D3; the door read it
per call): no second parse, no copy of the text. PACK: the door's output arrays (float32
rows or rows x approx_dim; float64 rows x 2), allocated as it allocated them.

THE HOLD: one state per saved model, keyed by the identities of its `model_` str, `category_map_` and (wave 7b
D3) `_arrays` (all pinned by the owner; THE OBJECT FORM's case (b), address 0 on both sides, wave 5 lane L3d), plan key and context the host tree context (one per process). A HostForest's predicts
go to the Forest member (providers/python/member_forest_host_public_door.mojo, wave 4h) after the same admission.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.memory import bitcast
from bindings.py_balanced import py_get, py_item, py_contains, py_call
from bindings.host_tree_archive_keys_unpack import host_tree_archive_keys
from bindings.host_tree_native_door import host_tree_prepare, host_tree_fields, host_tree_key, host_tree_array
from bindings.member_forest_host_public_door import host_forest_public_operation, host_tree_trees_context
from bindings.host_input_native_door import host_tree_input
from bindings.host_array_native_pack import host_archive_typed
from bindings.classical_arrays_door import classical_input, classical_address
from bindings.gbdt_category_unpack import gbdt_category_block_list, gbdt_category_admit, gbdt_category_apply
from bindings.member_held_view_door import (
    MemberHeldView, member_held_key, member_held_object_keep, member_held_view_identify, member_held_object_view,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_gbdt_boundary_door import gbdt_host_lent_state, gbdt_host_public_plan
from gbdt.gbdt_member import (
    GB_FLAG_X_COLUMN_MAJOR, GB_FLAG_X_CODED, GB_FLAG_HOST_ADMITTED, GB_HOST_ARRAYS, GB_HOST_META, GB_HOST_LEND_WORDS,
    gbdt_host_array_name, gbdt_host_array_float, gbdt_host_array_ctr_only, gbdt_host_meta_name,
)
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, member_free, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_F32,
    MEMBER_F64,
)


def _host_lend_table(arrays: PythonObject, host: PythonObject, held_arrays: PythonObject, bias: Float64) raises -> List[Int64]:
    """THE LENT PARSE (wave 7b TREE-D D3; gbdt/gbdt_member.mojo GB_FLAG_HOST_LEND): the parse words of `_arrays`,
    read as the old door's `_host_gbdt_run` read them (f2ed0dbf1e bindings/host_tree_native_door.mojo :327-395:
    the CTR table counts, the CTR arrays only for a model with CTR tables, then the predict arrays, each through
    `host_tree_array` with its refusal words; the dimensions as ints), once per hold miss instead of per call.
    Every array read is appended to `held_arrays` for the owner to pin."""
    var table = List[Int64](length=GB_HOST_LEND_WORDS, fill=0)
    var ctr_tables = Int(py=py_item(arrays, PythonObject("n_ctr_tables")))
    var tensor_tables = Int(py=py_item(arrays, PythonObject("n_tensor_tables")))
    var has_ctr = ctr_tables != 0 or tensor_tables != 0
    for i in range(GB_HOST_ARRAYS):  # driver-loop: the eighteen parsed arrays, once per hold miss
        if gbdt_host_array_ctr_only(i) and not has_ctr:
            continue
        var array = host_tree_array(arrays, gbdt_host_array_name(i), "<f4" if gbdt_host_array_float(i) else "<i4",
                                    host)
        table[i] = Int64(Int(py=classical_address(array)))
        _ = py_call(held_arrays.append, array)
    for m in range(GB_HOST_META):  # driver-loop: the fourteen parsed dimensions, once per hold miss
        table[GB_HOST_ARRAYS + m] = Int64(Int(py=py_item(arrays, PythonObject(gbdt_host_meta_name(m)))))
    # The bias the old door passed to its predict: the estimator's `bias_`, read by the caller (`_host_hold`).
    table[GB_HOST_ARRAYS + GB_HOST_META] = bitcast[DType.int64](bias)
    table[GB_HOST_ARRAYS + GB_HOST_META + 1] = 1 if Bool(py=py_item(arrays, PythonObject("non_symmetric"))) else 0
    return table^


def _host_hold(model: PythonObject, fields: PythonObject, text: PythonObject, category_map: PythonObject,
    host: PythonObject) raises -> MemberHeldView:
    """The held kind-5 state of `model`, or one imported once from its fields and kept (module note).
    THE LENT PARSE (wave 7b TREE-D D3): the state reads the parse HostGBDT holds in `_arrays` (its constructor's,
    or a loader's / unpickle's) by address, as the old door did per call; it holds no copy of the text and never
    parses it again. `_arrays` is a third key (its identity) and the owner pins it and every array read from it."""
    var nk = host_tree_archive_keys()
    var arrays = py_item(fields, nk[].k__arrays)
    # `bias_`, read on every call as the old door read it (f2ed0dbf1e bindings/host_tree_native_door.mojo :382
    # `Float64(py=py_item(fields, nk[].k_bias_))`, passed to every predict): the hold's one key word, so a
    # `bias_` the user assigns is a miss and the new state predicts with it, as the old door did (wave 7 R2-TREE).
    var bias = Float64(py=py_item(fields, nk[].k_bias_))
    # THE OBJECT FORM, case (b) (wave 5 lane L3d): (0, identity) of each pinned object on both sides.
    var keys = List[Int](capacity=6)
    member_held_key(keys, text, 0)
    member_held_key(keys, category_map, 0)
    member_held_key(keys, arrays, 0)
    var words: List[Float64] = [bias]
    var held = member_held_object_view(model, host, host, keys, words)
    if held.published:
        return held^
    # The tree connection context, on a miss only (bindings/member_forest_host_public_door.mojo
    # `host_tree_trees_context`; TFIX2-TREES: the classical context passed before carries no tree CPU route).
    var context = host_tree_trees_context(host)
    var owner = gbdt_host_public_plan(model, context, host_tree_key(host))
    var held_arrays = Python.list()
    var table = _host_lend_table(arrays, host, held_arrays, bias)
    var state = gbdt_host_lent_state(model, fields, context, owner.plan, table)
    var pins = Python.tuple(owner.pins, text, category_map, arrays, held_arrays)
    try:
        held.keeper = member_held_object_keep(model, host, host, pins, owner.plan, state, words^)
    except error:
        if not member_held_type_ready():
            var call = MemberCall(owner.plan.route, state)
            member_free(owner.plan, call)
        raise error^
    member_held_view_identify(held.keeper, keys, List[Int]())
    held.plan = owner.plan.copy()
    held.state = state
    held.published = True
    return held^


def host_gbdt_public_operation(model: PythonObject, operation: String, args: PythonObject,
    host: PythonObject) raises -> PythonObject:
    """`host_tree_predict` / `host_tree_proba` / `host_tree_vote` of a host tree model (`host` the host tree
    context; the tree connection context is read from it on a hold miss): a HostGBDT's on the Gbdt member, a
    HostForest's on the Forest member (wave 4h)."""
    host_tree_prepare(args, host)
    var fields = host_tree_fields(model, host)
    var nk = host_tree_archive_keys()
    if not py_contains(fields, nk[].k__arrays):
        return host_forest_public_operation(model, fields, operation, args, host)
    var probability = operation == "host_tree_proba"
    var flags = 0
    if probability:
        # The door's refusals, before X (the member does not repeat them: GB_FLAG_HOST_ADMITTED).
        if String(py_item(fields, nk[].k_loss)) == "MultiClass" or String(py_item(fields, nk[].k_loss)) == "MultiClassOneVsAll":
            raise Error("NotImplementedError: HostGBDT.predict_proba has no qualified multiclass transform")
        if not Bool(py=py_item(fields, nk[].k_has_proba)):
            raise Error("predict_proba is defined for Logloss and CrossEntropy")
        flags = GB_FLAG_HOST_ADMITTED
    var source = args[0]
    var text = py_item(fields, nk[].k_model_)
    var category_map = py_get(fields, nk[].k_category_map_)
    var fitted_width = Int(py=py_item(fields, nk[].k_n_features_in_))
    var dim = Int(py=py_item(fields, nk[].k_approx_dim_))
    var x_address: Int
    var rows: Int
    var cols: Int
    if category_map is not None:
        # The door's admission of a model with a map: the coded column-major block.
        var cat_columns = gbdt_category_block_list(category_map, fitted_width, host)
        var cat_keys = List[UInt64]()
        var xc = gbdt_category_admit(source, "X", cat_columns, cat_keys, host)
        if xc.cols != fitted_width:
            raise Error("mojolearn: model was fitted on " + String(fitted_width) + " features, got " + String(xc.cols))
        gbdt_category_apply(xc, cat_keys, category_map, fitted_width, host)
        x_address = xc.address
        rows = xc.rows
        cols = xc.cols
        flags |= GB_FLAG_X_COLUMN_MAJOR | GB_FLAG_X_CODED
        var held = _host_hold(model, fields, text, category_map, host)
        var out = _host_run(held, x_address, rows, cols, dim, flags, probability, host)
        _ = xc^  # the coded block lives through the member call
        return out
    var x = host_tree_input(source, host)
    rows = Int(py=x.shape[0])
    cols = Int(py=x.shape[1])
    if cols != fitted_width:
        raise Error("X feature count differs from the fitted GBDT model")
    x_address = Int(py=classical_address(x))
    var held = _host_hold(model, fields, text, category_map, host)
    var out = _host_run(held, x_address, rows, cols, dim, flags, probability, host)
    _ = x^  # the admitted input lives through the member call
    return out


def _host_run(held: MemberHeldView, x_address: Int, rows: Int, cols: Int, dim: Int, flags: Int,
    probability: Bool, host: PythonObject) raises -> PythonObject:
    """RUN + PACK: the member's predict (float32 rows, or rows x approx_dim) or predict_proba (float64 rows x
    2) into the door's output arrays."""
    var nk = host_tree_archive_keys()
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x_address, rows, cols, MEMBER_F32)
    call.flags = flags
    var output_context = py_item(host, nk[].k_output_context)
    if probability:
        var out = host_archive_typed(Python.tuple(rows, 2), "<f8", output_context)
        call.dst = MemberMatrix(Int(py=classical_address(out)), rows, 2, MEMBER_F64)
        try:
            with GILReleased(Python()):  # the door released the GIL around its kernels; the member is GIL-free
                _ = member_call(held.plan.member, MEMBER_OP_PREDICT_PROBA, call)
        except error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = out
            _ = output_context
            _ = held.keeper  # OBLIGATION 1 (R3-SHR doubt 1): named on the refusal path, past the window
            raise error^
        _ = held.keeper  # the owner (and the state) stay alive through the call above
        return out
    var out = host_archive_typed(Python.tuple(rows) if dim == 1 else Python.tuple(rows, dim), "<f4", output_context)
    call.dst = MemberMatrix(Int(py=classical_address(out)), rows, dim, MEMBER_F32)
    try:
        with GILReleased(Python()):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = out
        _ = held.keeper  # OBLIGATION 1 (R3-SHR doubt 1): named on the refusal path, past the window
        raise error^
    _ = held.keeper
    # predict: the estimator's type (lane predict-dtype, 2026-11-22): its float32 scores as a NumPy view when
    # NumPy is loaded, as the door returned them.
    return classical_input(out, host, "prediction")
