# SPDX-License-Identifier: Apache-2.0
"""HostForest's public predicts on the Forest member (wave 4h, lane typed-core-L3): `host_tree_predict`,
`host_tree_proba` and `host_tree_vote` of a saved RandomForest / ExtraTrees model run the member's predict-only
kind (core/forest_member_run.mojo kinds 2 / 3) on THE VIEW HOLD (bindings/member_held_view_door.mojo), not the
host tree door's `host_tree_vote`.

UNPACK is the door's, unchanged and in its order: the host tree admission (`host_tree_prepare`,
`host_tree_fields`, by the caller), the regressor's predict_proba refusal, X admitted by `host_tree_input` with
the door's feature count refusal, the output count refusal. On a hold miss the five stored arrays pass the door's
`host_tree_array` checks before the member imports them; the member's import makes the door's per-predict size
check ("forest model array shapes do not match metadata"). RUN is the member's PREDICT (regressor) or
PREDICT_PROBA (classifier: the votes) on THE SAVED-MODEL HOST ROUTE: the door's kernels on the forest host entry
(`route.fourth` = `host_tree_key`): fh_vote, or the grove engine over the snapshot the state owns (built at its
first predict, as the door built `_groves`). The GIL: released around the sequential vote, held around the grove
engine, as the door did. PACK is the door's: the vote as is (`host_tree_vote`; RandomForest's predict_proba),
widened to float64 (`host_tree_wide`, ExtraTrees' predict_proba), the labels (`host_tree_labels`) or the flat
float32 values.

THE HOLD: one state per saved model, keyed by the identities of its five arrays, `family`, `_inference_engine`,
`is_classifier` and `n_classes_` (every one pinned by the owner; THE OBJECT FORM's case (b), address 0 on both
sides, wave 5 lane L3d), and the words n_trees, n_features_in_ and num_outputs (a setstate or an
assignment re-imports once); plan key and context the host tree context. The state BORROWS the five arrays
(wave 7b TREE-D D4, THE BORROWED BLOCKS: read by address, as the door read them per call; no copy).
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_get, py_item, py_call, py_setitem
from bindings.host_tree_archive_keys_unpack import host_tree_archive_keys
from bindings.host_tree_native_door import host_tree_key, host_tree_array, host_tree_wide, host_tree_labels
from bindings.host_input_native_door import host_tree_input
from bindings.host_array_native_pack import host_archive_typed
from bindings.classical_arrays_door import classical_input, classical_address, classical_is_array, classical_wrap_array
from bindings.member_held_view_door import (
    MemberHeldView, member_held_key, member_held_object_keep, member_held_view_identify, member_held_object_view,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.forest_member_common_boundary_door import forest_member_state_lent
from bindings.member_forest_boundary_door import forest_host_public_plan
from core.member_abi import (
    MemberCall, MemberMatrix, member_call, member_free, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_F32,
)


def host_tree_trees_context(host: PythonObject) raises -> PythonObject:
    """The saved tree models' run context (bindings/mojolearn/_native_trees_bridge.py `host_tree_run_context`:
    the connection context on a CPU-only process, else a copy whose table set is the host images of the forest
    and gradient-boosting bindings), which the host tree context `host` holds under `host_tree_trees_context`.
    The member admissions of a saved model (`forest_member_host_admit`, the Gbdt `_host_admit`) read their
    table from it. Read once per hold miss, never per predict (a hit reads nothing here).
    TFIX2-TREES (2026-12-05): waves 4g / 4h (be8ca8909c, 732b058efa) passed the classical saved-model context
    here; it carries no `trees_cpu_bindings` and no tree CPU loader, so every HostForest / HostGBDT predict on
    a GPU installation refused "device='cpu' is not connected in this installation".
    AUDIT-T2TREES (2026-12-06): built at the FIRST hold miss of the process, not at the forest host module's
    import (lane TFIX2-TREES built it there, so on a GPU process every import of `_forest_host`, the GBDT
    door's CPU categorical path included, initialized the rf / trees / gbdt host modules whether or not a
    saved model was ever predicted). The import enters only the loader (`host_tree_run_context_load`,
    bindings/mojolearn/_forest_host.py `_register_tree_twins`); the first miss calls it once (the Python side
    keeps the one context it builds) and keeps the answer in `host`, so every later miss is one dictionary
    read, as before."""
    var trees = py_get(host, PythonObject("host_tree_trees_context"))
    if trees is not None:
        return trees
    var load = py_get(host, PythonObject("host_tree_run_context_load"))
    if load is None:
        raise Error("ImportError: device='cpu' is not connected in this installation")
    # Once per process (per host context copy): the loader is glue that loads the host modules' entry tables.
    var built = py_call(load)
    py_setitem(host, PythonObject("host_tree_trees_context"), built)
    return built


def _forest_hold(model: PythonObject, fields: PythonObject, host: PythonObject,
    keys: List[Int], var words: List[Float64], family: PythonObject, engine: PythonObject,
    is_classifier: PythonObject, n_classes: PythonObject) raises -> MemberHeldView:
    """The held predict-only state of `model`, or one imported once from its fields and kept (module note)."""
    var held = member_held_object_view(model, host, host, keys, words)
    if held.published:
        return held^
    # The tree connection context, on a miss only (`host_tree_trees_context`).
    var context = host_tree_trees_context(host)
    # The door's stored-array checks (type, dtype, rank, order), before the import reads them.
    var names = Python.tuple("_offsets", "_colid", "_quesval", "_left_child", "_leaves")
    var arrays = Python.list()
    for i in range(5):  # driver-loop: the five fixed forest model buffers
        _ = py_call(arrays.append, host_tree_array(fields, String(names[i]), "<f4" if i == 2 or i == 4 else "<i4", host))
    var owner = forest_host_public_plan(model, context, host_tree_key(host))
    # THE BORROWED BLOCKS (wave 7b TREE-D D4; core/forest_member_run.mojo FM_FLAG_BORROW): the state reads the
    # five saved arrays where they are (the door read them by address per call); the owner pins them (`arrays`,
    # and the admitted views in `lent_pins`). Before, the import copied them and kept the copy beside them.
    var lent_pins = Python.list()
    var state = forest_member_state_lent(model, context, owner.plan, lent_pins)
    # Every object whose identity is a view word is pinned (wave 5 audit A3): the family, engine, is_classifier
    # and n_classes_ objects were keyed by address without a pin, so a freed one's address could be reused by a
    # different value and still match. Built here, on a miss only.
    var pins = Python.tuple(owner.pins, arrays, Python.tuple(family, engine, is_classifier, n_classes), lent_pins)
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


def host_forest_public_operation(model: PythonObject, fields: PythonObject, operation: String, args: PythonObject,
    host: PythonObject) raises -> PythonObject:
    """`host_tree_predict` / `host_tree_proba` / `host_tree_vote` of a HostForest whose `fields` the caller
    admitted (`host_tree_prepare`, `host_tree_fields`); `host` the host tree context (the tree connection
    context is read from it on a hold miss, `host_tree_trees_context`)."""
    var nk = host_tree_archive_keys()
    var probability = operation == "host_tree_proba"
    var is_classifier = py_item(fields, nk[].k_is_classifier)
    var classifier = Bool(py=is_classifier)
    if probability and not classifier:
        raise Error("AttributeError: this forest regressor has no predict_proba")
    var x = host_tree_input(args[0], host)
    var rows = Int(py=x.shape[0])
    var features = Int(py=x.shape[1])
    if features != Int(py=py_item(fields, nk[].k_n_features_in_)):
        raise Error("X feature count differs from the fitted model")
    var outputs = Int(py=py_item(fields, nk[].k__num_outputs))
    if outputs < 1:
        raise Error("stored forest output count must be positive")
    var family = py_item(fields, nk[].k_family)
    var engine = py_item(fields, nk[].k__inference_engine)
    var n_classes = py_get(fields, nk[].k_n_classes_)
    # THE OBJECT FORM, case (b) (wave 5 lane L3d): (0, identity) of each of the nine objects, all pinned by the
    # owner (the five arrays through `_forest_hold`'s `arrays`, which are the same objects, and the four below).
    var keys = List[Int](capacity=18)
    member_held_key(keys, py_item(fields, nk[].k__offsets), 0)
    member_held_key(keys, py_item(fields, nk[].k__colid), 0)
    member_held_key(keys, py_item(fields, nk[].k__quesval), 0)
    member_held_key(keys, py_item(fields, nk[].k__left_child), 0)
    member_held_key(keys, py_item(fields, nk[].k__leaves), 0)
    member_held_key(keys, family, 0)
    member_held_key(keys, engine, 0)
    member_held_key(keys, is_classifier, 0)
    member_held_key(keys, n_classes, 0)
    var words: List[Float64] = [Float64(Int(py=py_item(fields, nk[].k__n_trees))), Float64(features),
        Float64(outputs)]
    var held = _forest_hold(model, fields, host, keys, words^, family, engine, is_classifier, n_classes)
    var vote = host_archive_typed(Python.tuple(rows, outputs), "<f4", py_item(host, nk[].k_output_context))
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(x)), rows, features, MEMBER_F32)
    call.dst = MemberMatrix(Int(py=classical_address(vote)), rows, outputs if classifier else 1, MEMBER_F32)
    var op = MEMBER_OP_PREDICT_PROBA if classifier else MEMBER_OP_PREDICT
    if String(engine) == "parallel_groves":
        # The door held the GIL around the grove engine.
        _ = member_call(held.plan.member, op, call)
    else:
        try:
            with GILReleased(Python()):  # the door released the GIL around fh_vote; the member is GIL-free
                _ = member_call(held.plan.member, op, call)
        except error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = vote
            _ = x
            _ = family
            _ = held.keeper  # OBLIGATION 1 (R3-SHR doubt 1): named on the refusal path, past the window
            raise error^
    _ = held.keeper  # the owner (and the state) stay alive through the call above
    _ = x^  # the admitted input lives through the member call
    if operation == "host_tree_vote":
        return vote
    if probability:
        return vote if String(family) == "rf" else host_tree_wide(vote, host)
    # predict returns what the saving estimator's predict returns, for every
    # caller (Andrew, 2026-11-22, lane predict-dtype): the labels, or the
    # forest's float32 mean vote for both families with no float64 widening
    # pass, as a NumPy view when NumPy is loaded.
    if classifier:
        var labels = host_tree_labels(py_item(fields, nk[].k_classes_), vote, host)
        return classical_input(labels, host, "prediction") if classical_is_array(labels, host) else labels
    var flat = classical_wrap_array(vote._store, Python.tuple(vote.shape[0]), "<f4", "C", py_item(host, nk[].k_output_context))
    return classical_input(flat, host, "prediction")
