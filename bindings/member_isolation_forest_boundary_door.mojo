# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the IsolationForest family (IsolationForest),
UNPACK / PACK for core/isolation_forest_member.mojo.

ADMIT: the estimator's own parameter checks on a scratch copy of its
instance dictionary (the unfitted template is never written) give the
thirteen NEW words; the route's `entry` is the native iforest entry of the
iforest image the bridge connected for the estimator's tier
(core/iforest_entry.mojo). DEVICE PLAN (item 28): on a GPU route the admit
reads the public thread's IsolationForest plan once
(`device_plan_current("MOJOLEARN_IFOREST_DEVICE_COUNT")`, what the
estimator's own doors read at their entry); more than one device goes into
`owner.plan.devices` (rank order, the first `count` ids), which every call
carries as `call.devices`; else the member runs on the route's one device.

PACK: EXPORT the six blocks (scalars, then the compact forest) and write the
fields a LOADED estimator holds (`_if_forest`, `offset_`, `max_samples_`,
`n_features_in_` and the resolved knobs), so its own score_samples,
decision_function, predict, save and pickle work on the result with no
training matrix. STATE: the estimator's saved forest (a loaded or unpickled
one holds it; a fitted one exports the resident forest its scores use) and
its scalars, IMPORTed into a new state; the instance dictionary is only read.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.admitted_family_door import admitted_array as family_uninit_array
from bindings.member_owner_unpack import MemberOwner, member_host_only
from bindings.py_balanced import py_call, py_item
from bindings.trees_keys_unpack import trees_keys
from bindings.trees_public_inputs_door import trees_address, trees_builtins
from bindings.trees_route_boundary_door import trees_route_context, trees_cpu_context, _process_cpu_only
from bindings.trees_public_iforest_door import (
    iforest_forest_words, iforest_member_pack_fields, iforest_member_words, iforest_validate,
    _mode, _request, _release, _iforest_entry, _train_words, _as_array,
    _FOREST_FIELD, _PREFIX, _NONFINITE, _WANT_SCORE_SAMPLES, _WANT_DECISION_FUNCTION, _WANT_PREDICT,
)
from std.python._cpython import GILReleased
from bindings.py_balanced import py_get, py_setitem, py_fields, py_contains, py_type
from bindings.admitted_input_unpack import AdmittedX, admit_f32, admitted_words, admitted_vector, classical_view
from bindings.classical_arrays_door import classical_is_f32, classical_c_order
from bindings.native_buffer_owner_pack import native_buffer_view
from bindings.native_array_storage_door import native_scratch_bytes, native_scratch_address
from bindings.trees_side_records_unpack import trees_finite_known
from bindings.forest_fit_loop_pack import forest_fit_loop_store
from bindings.trees_public_inputs_door import trees_table
from bindings.member_held_view_door import (
    MemberHeldView, member_held_key, member_held_object_keep, member_held_view_identify, member_held_object_view,
    member_held_route_plan, member_held_drop,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel_copy import host_parallel_copy_bytes
from core.iforest_entry import IF_CAP_DEVICE_SCAN, IF_CAP_RESIDENT, IF_CAP_SCORES_F64, if_entry_caps
from core.member_families import MEMBER_FAMILY_ISOLATION_FOREST
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.device_plan import DevicePlan, device_plan_current
from core.iforest_entry import if_entry_ref
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_DECISION, MEMBER_OP_SCORE_SAMPLES,
    MEMBER_F32, MEMBER_F64, MEMBER_I32,
)



def _typestr(block: Int) -> String:
    """The saved form's dtype of forest block `block` (0 offsets, 1 feature,
    2 threshold, 3 left, 4 right)."""
    return "<f4" if block == 2 else "<i4"


def _run_context(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """The run context of the member's admission, PACK and STATE: the
    estimator's own (`trees_route_context`), or for an explicit
    HostIsolationForest (its own host-only word, lane mf-iterimp3b,
    2026-11-23) the CPU table set of a GPU installation whatever its
    `device` (`trees_cpu_context`; on a CPU-only process the route context
    is that set already). One host-word read per call of the three."""
    if member_host_only(model) and not _process_cpu_only(context):
        return trees_cpu_context(context)
    return trees_route_context(model, context)


def isolation_forest_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: `owner.plan.params` (thirteen words) and `owner.plan.route`
    (`entry` the iforest entry) from the unfitted estimator, which is only
    read. `owner.pins` holds the run context, never the estimator."""
    if kind != 0:
        return False
    var run = _run_context(model, context)
    var words = iforest_member_words(model, fields, run)
    var mode = Int(words[13])
    var vendor = Int(words[14])
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = mode
    route.vendor = vendor
    route.entry = if_entry_ref(mode, vendor)
    var params = List[Float64](capacity=13)
    for i in range(13):  # small-loop(NEW words): the thirteen member parameters
        params.append(words[i])
    owner.plan.route = route^
    owner.plan.params = params^
    if vendor != 0:
        # The plan the estimator's own GPU entry reads (`_iforest_plan`),
        # read here on the public thread; the member never asks it in a call.
        var plan = device_plan_current("MOJOLEARN_IFOREST_DEVICE_COUNT")
        if not plan.single():
            var ids = List[Int](capacity=plan.count)
            for r in range(min(plan.count, len(plan.devices))):  # driver-loop: over the plan's ranks
                ids.append(plan.devices[r])
            owner.plan.devices = ids^
    owner.pins = Python.list(run)
    return True


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _array(view: MemberMatrix, typestr: String, context: PythonObject) raises -> PythonObject:
    """A new flat Array holding the block's words (one copy out of the
    state's view, as every member PACK does)."""
    var count = view.rows * view.cols
    var out = family_uninit_array(Python.tuple(count), typestr, context)
    if count > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=trees_address(out)),
                      src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=view.data), count=count * 4)
    return out


def isolation_forest_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model` (the
    caller's clone) as a loaded estimator holds them."""
    var run = _run_context(model, context)
    var call = MemberCall(plan.route, state)
    var scalars = _export(plan, call, MEMBER_BLOCK_SCALARS)
    if not scalars.dense_host(MEMBER_F64) or scalars.cols != 3:
        raise Error("member ABI: the IsolationForest scalars block is three float64 words")
    var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars.data)
    var offset = w[0]
    var max_samples = Int(w[1])
    var n_features = Int(w[2])
    var parts = Python.list()
    for i in range(5):  # driver-loop: over the five fixed forest blocks
        var view = _export(plan, call, MEMBER_BLOCK_FAMILY + i)
        _ = py_call(parts.append, _array(view, _typestr(i), run))
    var forest = Python.tuple(parts[0], parts[1], parts[2], parts[3], parts[4])
    iforest_member_pack_fields(model, fields, forest, offset, max_samples, n_features, run)


def _import(plan: MemberPlan, mut call: MemberCall, block: Int, view: MemberMatrix, flags: Int = 0) raises:
    call.block = block
    call.x = view
    call.flags = flags
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)


# THE BORROWED FOREST (lane R2-TREE, wave 7; w7-round1-SAVE-RESULT.md F2): the family-local IMPORT bit of
# isolation_forest/isolation_forest_member.mojo `IF_FLAG_BORROW`, restated here (this door does not import the
# member module); the two must stay equal.
comptime _IF_FLAG_BORROW = 140737488355328   # 2^47


def isolation_forest_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted forest of `model`. The
    caller frees it (`member_free`). Raises when the estimator is not fitted."""
    var run = _run_context(model, context)
    var nk = trees_keys()
    # The held saved forest, or the fitted estimator's resident forest read
    # out once (its scores' forest; a side record, not the dictionary).
    var forest = iforest_export_forest(model, run)
    var unpacked = iforest_forest_words(forest, run)
    var words = unpacked[0]
    var bi = trees_builtins()
    var scalars: List[Float64] = [
        Float64(py=py_call(bi.float, py_item(fields, nk[].k_offset_))),
        Float64(Int(py=py_call(bi.int, py_item(fields, nk[].k_max_samples_)))),
        Float64(Int(py=py_call(bi.int, py_item(fields, nk[].k_n_features_in_)))),
    ]
    var trees = Int(py=words[5])
    var total = Int(py=words[6])
    # The five addresses are read here, with the GIL held; the imports (the copy the door's forest run made
    # with the GIL released) touch no Python and run with it released.
    var offsets = Int(py=words[0])
    var feature = Int(py=words[1])
    var threshold = Int(py=words[2])
    var left = Int(py=words[3])
    var right = Int(py=words[4])
    var call = member_new(plan)
    var py = Python()
    try:
        with GILReleased(py):
            _import(plan, call, MEMBER_BLOCK_SCALARS, MemberMatrix(Int(scalars.unsafe_ptr()), 1, 3, MEMBER_F64))
            _import(plan, call, MEMBER_BLOCK_FAMILY, MemberMatrix(offsets, 1, trees + 1, MEMBER_I32))
            _import(plan, call, MEMBER_BLOCK_FAMILY + 1, MemberMatrix(feature, 1, total, MEMBER_I32))
            _import(plan, call, MEMBER_BLOCK_FAMILY + 2, MemberMatrix(threshold, 1, total, MEMBER_F32))
            _import(plan, call, MEMBER_BLOCK_FAMILY + 3, MemberMatrix(left, 1, total, MEMBER_I32))
            _import(plan, call, MEMBER_BLOCK_FAMILY + 4, MemberMatrix(right, 1, total, MEMBER_I32))
            call.block = 0
            call.x = MemberMatrix()
            call.flags = MEMBER_IMPORT_DONE
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = unpacked
        _ = forest
        member_free(plan, call)
        raise error
    _ = unpacked  # the five forest views stay alive through the imports above
    _ = forest
    _ = len(scalars)
    return call.state


# ------------------------------------------------ the public estimator (wave 4, lane typed-core-L3)
# IsolationForest's public fit, fit_predict, score_samples, decision_function, predict, save/pickle export
# and __getstate__ run THIS member (Python out of the core). They were the door's `_fit`, `_score`, `_run`,
# `_run_on`, `_run_forest`, `iforest_export_forest` and `iforest_getstate` (bindings/trees_public_iforest_door.mojo,
# recoverable at 65fe8d3ef0); the door keeps the admissions they share (`iforest_validate`, `_request`,
# `_train_words`, `_as_array`, the saved-forest checks).
#
# THE VIEW HOLD (bindings/member_held_view_door.mojo), plan_key = the iforest table of the estimator's mode
# (a mode switch is a miss: the door's hazard C). The state's forest stays on the device under the member's
# token (the door's side record `_TOKEN_SLOT` is gone); the owner PINS the training matrix `_x`, which the
# state borrows (no `member_own`, no copy of X). Keys (THE OBJECT FORM, case (b), wave 5 lane L3d: (0, identity)
# of a PINNED object on both sides; the hit reads no address):
#   fitted (`_x`): keys = [0, the `_x` object]; no words (no fitted scalars: the door rewrote `offset_` /
#     `max_samples_` on every call from the run, so a user write of them never reached a score). THE PLAN: a
#     hit reads no device plan (lane R1-MGPU, wave 7, restoring f2ed0dbf1e): the old door's resident key
#     (isolation_forest/estimator.mojo `IFResidentKey`: the training word and the fit parameters) held no
#     plan, so a score under another plan than the fit's (`score_isolation_forest` after a plain fit, a plain
#     score after `fit_isolation_forest`) scored the resident forest with no fit; the image read the thread's
#     plan on every run but used it only to FIT an empty entry (`if_resident_fit_if_empty`). The state scores
#     on the devices its FIT kept (`slot.devices`), as the resident entry scored on its owners.
#   loaded / unpickled (`_if_forest`): keys = [0, the saved tuple], which the owner pins; words = [offset_, max_samples_] (the door
#     passed both fields to IF_OP_FOREST_RUN on every call).
# A miss: `_x` -> a NEW state fitted on `_x` (the door's refit at a token miss: the same request, a fresh
# forest kept resident; the member scores one row in that fit, the door scored the query in it); `_if_forest`
# -> a NEW state IMPORTED from the saved arrays (one copy, once per loaded model), uploaded at its first score.
comptime _FIT_WORDS = MEMBER_BLOCK_FAMILY + 5


def _public_route(svm: PythonObject) raises -> DeviceRoute:
    """The member's route over the estimator's iforest image: its native iforest entry and key."""
    var key = py_get(svm, trees_keys()[].k_iforest_native_key)
    if key is None:
        raise Error("ImportError: mojolearn: the iforest binding publishes no native iforest entry")
    var mode = Int(py=key[0])
    var vendor = Int(py=key[1])
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = mode
    route.vendor = vendor
    route.entry = if_entry_ref(mode, vendor)
    return route^


def _thread_plan() raises -> DevicePlan:
    """The public thread's IsolationForest device plan: what the GPU image's run read on every call
    (`_iforest_plan`, bindings/_mojolearn_iforest.mojo), read once per public call here."""
    return device_plan_current("MOJOLEARN_IFOREST_DEVICE_COUNT")


# TOMBSTONE (lane R1-MGPU, wave 7): `_plan_same` (the hit's compare of the thread's device plan with the held
# plan's ranks, a plan change a miss and a whole refit) deleted with its one caller in `_public_hold`; the old
# door scored the resident forest under any plan. Recoverable at the parent of the commit that removed it.


def _public_plan(model: PythonObject, fields: PythonObject, svm: PythonObject, fitting: Bool,
    context: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's iforest table: the held one (a refit resolves nothing), else
    resolved ONCE here. `fitting`: the NEW words from the estimator's request (`_request`: its checks when the
    instance was never validated, as the door's run) and, on the GPU route only, the public thread's device
    plan (what the GPU image read at the door's run; the host image read none); else (an import) placeholder words, which an imported state never reads."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, svm, context)
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
    else:
        plan.family = MEMBER_FAMILY_ISOLATION_FOREST
        plan.kind = 0
        plan.route = _public_route(svm)
        plan.member = member_resolve_family(MEMBER_FAMILY_ISOLATION_FOREST, plan.route)
    plan.devices = List[Int]()
    if not fitting:
        var params = List[Float64](length=13, fill=0.0)
        params[1] = 1.0  # n_estimators, checked by NEW; unread by an imported state
        plan.params = params^
        return plan^
    var r = _request(model, fields, 0, 0, 0, 0, context)
    plan.params = [
        0.0, Float64(r.n_estimators), Float64(r.max_samples_mode), Float64(r.max_samples_int), r.max_samples_frac,
        Float64(r.max_depth), Float64(r.max_features_mode), Float64(r.max_features_int), r.max_features_frac,
        1.0 if r.bootstrap else 0.0, Float64(r.random_state), 1.0 if r.contamination_auto else 0.0,
        r.contamination,
    ]
    if plan.route.vendor != 0:
        # The GPU route only: the thread's plan, read here once per fit (the host image read none).
        var devices = _thread_plan()
        if not devices.single():
            var ids = List[Int](capacity=devices.count)
            for k in range(min(devices.count, len(devices.devices))):  # driver-loop: over the plan's ranks
                ids.append(devices.devices[k])
            plan.devices = ids^
    return plan^


def _public_keep(model: PythonObject, svm: PythonObject, context: PythonObject, pins: PythonObject,
    plan: MemberPlan, state: Int, keys: List[Int], var words: List[Float64]) raises -> PythonObject:
    """THE OBJECT FORM's keep, case (b) (`member_held_object_keep`, then `member_held_view_identify` with
    `keys`: no view of the state is published; every keyed object is in `pins`); frees the state only when no
    owner was made."""
    var owner = PythonObject(None)
    try:
        owner = member_held_object_keep(model, svm, context, pins, plan, state, words^)
    except error:
        if not member_held_type_ready():
            var call = MemberCall(plan.route, state)
            member_free(plan, call)
        raise error^
    member_held_view_identify(owner, keys, List[Int]())
    return owner


def _public_operation(want: Int) -> Int:
    if want == _WANT_PREDICT:
        return MEMBER_OP_PREDICT
    if want == _WANT_DECISION_FUNCTION:
        return MEMBER_OP_DECISION
    return MEMBER_OP_SCORE_SAMPLES


def _forest_state(plan: MemberPlan, forest: PythonObject, offset: Float64, max_samples: Int, n_features: Int,
    context: PythonObject, lent_pins: PythonObject) raises -> Int:
    """A new member state IMPORTED from a saved forest tuple (its checks: `iforest_forest_words`) and its
    scalars. The caller frees it. THE BORROWED FOREST: the state reads the five saved arrays where they are
    (no copy; the old door read them by address on every score); their admitted views are appended to
    `lent_pins`, which the caller's owner pins for the state's whole life."""
    var unpacked = iforest_forest_words(forest, context)
    var words = unpacked[0]
    var scalars: List[Float64] = [offset, Float64(max_samples), Float64(n_features)]
    var trees = Int(py=words[5])
    var total = Int(py=words[6])
    # The five addresses are read here, with the GIL held; the imports (the copy the door's forest run made
    # with the GIL released) touch no Python and run with it released.
    var offsets = Int(py=words[0])
    var feature = Int(py=words[1])
    var threshold = Int(py=words[2])
    var left = Int(py=words[3])
    var right = Int(py=words[4])
    var call = member_new(plan)
    var py = Python()
    try:
        with GILReleased(py):
            _import(plan, call, MEMBER_BLOCK_SCALARS, MemberMatrix(Int(scalars.unsafe_ptr()), 1, 3, MEMBER_F64))
            _import(plan, call, MEMBER_BLOCK_FAMILY, MemberMatrix(offsets, 1, trees + 1, MEMBER_I32), _IF_FLAG_BORROW)
            _import(plan, call, MEMBER_BLOCK_FAMILY + 1, MemberMatrix(feature, 1, total, MEMBER_I32), _IF_FLAG_BORROW)
            _import(plan, call, MEMBER_BLOCK_FAMILY + 2, MemberMatrix(threshold, 1, total, MEMBER_F32), _IF_FLAG_BORROW)
            _import(plan, call, MEMBER_BLOCK_FAMILY + 3, MemberMatrix(left, 1, total, MEMBER_I32), _IF_FLAG_BORROW)
            _import(plan, call, MEMBER_BLOCK_FAMILY + 4, MemberMatrix(right, 1, total, MEMBER_I32), _IF_FLAG_BORROW)
            call.block = 0
            call.x = MemberMatrix()
            call.flags = MEMBER_IMPORT_DONE
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = unpacked
        member_free(plan, call)
        raise error^
    # The admitted views (the buffers the state now reads) join the owner's pins.
    _ = py_call(lent_pins.append, unpacked[1])
    _ = forest
    _ = len(scalars)
    return call.state


def _public_hold(model: PythonObject, fields: PythonObject, svm: PythonObject, trained: Bool,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD (see above): the held state, or a new one made once and kept."""
    var nk = trees_keys()
    if trained:
        var train = py_item(fields, nk[].k__x)
        var keys = List[Int](capacity=2)
        member_held_key(keys, train, 0)  # case (b): the pinned `_x`, (0, identity) on both sides
        var held = member_held_object_view(model, svm, context, keys, List[Float64]())
        if held.published:
            return held^
        var plan = _public_plan(model, fields, svm, True, context)
        var train_x = _train_words(train, context)
        var call = member_new(plan)
        call.x = MemberMatrix(train_x.address, train_x.rows, train_x.cols, MEMBER_F32)
        var py = Python()
        try:
            # The door's run released the GIL; the member's run touches no Python.
            with GILReleased(py):
                _ = member_call(plan.member, MEMBER_OP_FIT, call)
        except error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = train_x
            _ = train
            _ = held
            member_free(plan, call)
            raise error^
        var state = call.state
        # The state borrows `_x` (or the copy `_train_words` made of a non-C-order one): the owner pins both.
        held.keeper = _public_keep(model, svm, context, Python.list(svm, context, train, train_x.array), plan, state,
                                   keys, List[Float64]())
        held.plan = plan^
        held.state = state
        held.published = True
        return held^
    var forest = fields[_FOREST_FIELD]
    var bi = trees_builtins()
    var offset = Float64(py=py_call(bi.float, py_item(fields, nk[].k_offset_)))
    var max_samples = Int(py=py_call(bi.int, py_item(fields, nk[].k_max_samples_)))
    var keys = List[Int](capacity=2)
    member_held_key(keys, forest, 0)  # case (b): the saved tuple, pinned below, (0, identity) on both sides
    var words: List[Float64] = [offset, Float64(max_samples)]
    var held = member_held_object_view(model, svm, context, keys, words)
    if held.published:
        return held^
    var plan = _public_plan(model, fields, svm, False, context)
    var n_features = Int(py=py_call(bi.int, py_item(fields, nk[].k_n_features_in_)))
    var pins = Python.list(svm, context, forest)
    var state = _forest_state(plan, forest, offset, max_samples, n_features, context, pins)
    # The owner PINS the keyed tuple (wave 5 lane L3d: it was keyed unpinned, so after two reassignments of
    # `_if_forest` a new tuple at a freed one's address could hit; the old door's side record held the forest
    # object it compared with `is`) and the admitted views of its arrays, which the state BORROWS (THE BORROWED
    # FOREST: no host copy; the tuple holds saved Arrays, never views of this state: no cycle).
    held.keeper = _public_keep(model, svm, context, pins, plan, state, keys, words^)
    held.plan = plan^
    held.state = state
    held.published = True
    return held^


def _public_fit(model: PythonObject, X: PythonObject, want: Int, context: PythonObject,
                copy_source: PythonObject) raises -> PythonObject:
    """`fit` (want < 0: the one-row fresh run) or `fit_predict` (one fresh
    run that predicts X): the door's UNPACK (its admissions, borrow and copy
    rules, unchanged), then the member's FIT, PACK and HOLD."""
    var fields = py_fields(model)
    iforest_validate(model, fields, context)
    # `input_copied_`: False when the conversion would borrow X in place (a
    # float32 C-order 2-D input). The admission borrows a float32 C-order
    # view, which the fit copies below, and casts anything else once into
    # storage the fit owns (the training matrix is the fit's own).
    var view = classical_view(X, context, "X")
    var copied = not ((view is X or view is copy_source) and Int(py=view.ndim) == 2
                      and classical_is_f32(view, context) and classical_c_order(view, context))
    var nk = trees_keys()
    py_setitem(fields, nk[].k_input_copied_, PythonObject(copied))
    # Lane perf-iforest (2026-11-13): as_array=False. With as_array=True an
    # ndarray input (the board's float32 C-order X) was never borrowed: the
    # admission allocated a ZERO-FILLED Array store (native_array_zeros, one
    # extra serial memory pass over the destination) and then copied X into
    # it, so the snapshot cost a zero fill plus a copy instead of the one
    # parallel copy into uninitialised storage described below. Record
    # measurement of candidate 4c2340386abc against 0.8.55 (ms): istella fit
    # NVIDIA L40S 197 -> 1318, AMD MI325X 180 -> 888; taxi fit NVIDIA
    # 149 -> 320, AMD 189 -> 267 (measure-candidate/{nv,amd}-p1-4c2340386abc).
    # Now a float32 C-order view is borrowed (and copied once only on a
    # refit-per-call binary, the branch below); any other input is cast once into uninitialised storage this
    # fit owns, which is kept as it is (no second copy). The same float32
    # bytes either way: no bit change.
    var x = admit_f32(view, 2, "X", context, finite=False, admitted=True)
    _ = view^
    # The svm image, its iforest entry and capability word, resolved once for
    # the whole fit (lane fx-audit, audit-trees minor: the device-scan
    # question, the borrow rule and the run each resolved them).
    var svm = trees_table(context, _mode(fields, context), "_mojolearn_iforest")
    var entry = _iforest_entry(svm)
    var caps = if_entry_caps(entry)
    var device_scan = (caps & IF_CAP_DEVICE_SCAN) != 0
    # The public door's admission (admit_x) already refused NaN and
    # infinity in this X (trees_finite_known, as the forest fit): no second
    # scan of it (lane A1 admit-trees-labels).
    if not device_scan and not trees_finite_known(X) and not host_all_finite_f32(
            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x.address), x.rows * x.cols):
        raise Error(_NONFINITE)
    _ = x  # keep the Python object alive through the native calls above
    # Caller-aliased input (hazard A, p3-trees): a float32 C-order X arrives
    # as the caller's own buffer. The resident forest token is keyed on the
    # training matrix object, so keeping the caller's buffer as `_x` let an
    # in-place edit of X after fit diverge the device forest from `_x`,
    # save() and pickle. On a refit-per-call binary the fit owns its
    # training matrix: one native
    # copy of the same float32 bytes (the forest and the scores keep their
    # bits); a resident binary borrows it (restore-iforest-kde, below).
    # `input_copied_` still reports whether the conversion copied.
    # The copy stays: every later score_samples / decision_function /
    # predict reads the training matrix again (`_score` -> `_run(...,
    # fields["_x"])` -> `iforest_run`, and the resident forest token is
    # keyed on `_x`), so X is used after fit returns. 0.8.66 regression C3
    # (iforest fit 39.6x on istella, with C1): the copy is now one parallel
    # copy across host cores instead of one serial memcpy.
    # Lane A1 admit-trees-labels (REGRESSIONS C3: the zero fill of the
    # 1.8 GB destination before the copy overwrote it): the copy lands in
    # one uninitialised byte store, which `_as_array` wraps as the fitted
    # Array (the shape `Array.from_buffer` gives a borrowed buffer). The
    # same float32 bytes: no bit change.
    # TOMBSTONE: iforest fit zero-filled trees_empty copy destination deleted 2026-11-08 by lane a1-admit-trees-labels; code recoverable at f7d10d2b09.
    # Restore: experiments/removed/A1_ADMIT_TREES_LABELS.patch.
    # Lane restore-iforest-kde (2026-11-13, history audit row 3): on a
    # binary that keeps the forest resident (`iforest_resident` 1) the fit
    # borrows a float32 C-order X again, as 0.8.55 did
    # (`git show 0e4de0f46e:bindings/mojolearn/_iforest_impl.py` 463-506:
    # `self._x = x` from as_f32_c, no copy). The resident forest is built
    # from X inside this fit and every later score_samples / decision_function
    # / predict scores that forest with no refit, so the caller's buffer is
    # read again only to refit after a token miss (a pickle or copy, a mode
    # switch) and by save(). `_x` holds the caller's buffer (its `_store` and
    # `_pin`), which keeps it alive for as long as the estimator holds `_x`.
    # Record measurement of candidate 4c2340386abc (ms), fit: istella NVIDIA
    # L40S 197 (0.8.55) -> 8,422 (0.8.66) -> 1,318, AMD MI325X 180 -> 888;
    # taxi NVIDIA 149 -> 320, AMD 189 -> 267. The copy (0292b73ab3, hazard A)
    # stays: on a refit-per-call binary (`iforest_resident` 0, the CPU column
    # with IDN_IF_RESIDENT off), whose every score refits from `_x`. The
    # B arm that copied on a resident binary too lost its A/B (see the
    # MOJOLEARN_IDN_IF_FIT_OWN_X tombstone at the top of this file).
    # Same float32 bytes either way: no bit change. What the borrow gives up:
    # a caller editing X in place after fit changes what save() and pickle
    # write (as at 0.8.55); the scores of this estimator do not change.
    var keep_borrowed = x.borrowed and (caps & IF_CAP_RESIDENT) != 0
    if keep_borrowed:
        # The caller's float32 C-order buffer itself: a mojolearn Array is
        # kept as it is (`_as_array`); an ndarray is kept as a one-dimensional
        # byte view of its buffer, whose `obj` is the caller's ndarray, so
        # `_as_array` wraps it as the zero-copy Array 0.8.55's
        # `Array.from_buffer` made.
        if py_type(x.array) is not py_item(context, nk[].k_array_class):
            var caller_view = py_call(native_buffer_view(x.array).cast, "B")
            x = admitted_words(caller_view, x.address, x.rows, x.cols)
    elif x.borrowed:
        var count = x.rows * x.cols
        var owned = native_scratch_bytes(count * 4)
        var dst = native_scratch_address(owned)
        if count > 0:
            host_parallel_copy_bytes(dst, x.address, count * 4)
        _ = x  # keep the caller's buffer alive through the copy above
        x = admitted_words(native_buffer_view(owned), dst, x.rows, x.cols)
    elif py_type(x.array) is not py_item(context, nk[].k_array_class):
        # The cast copy admit_f32 made into uninitialised storage (an ndarray
        # with NumPy): this fit owns it, so it is the training matrix as it
        # is. `_as_array` wraps its one-dimensional byte view as the fitted
        # Array (`_store` is the ndarray, which keeps the bytes alive).
        var owned_view = py_call(native_buffer_view(x.array).cast, "B")
        x = admitted_words(owned_view, x.address, x.rows, x.cols)
    var had = Python.dict()
    # `_if_forest` (a loaded or unpickled estimator's saved forest) is
    # replaced by this fit's training matrix, and restored on a refusal.
    var kept = Python.tuple("_x", "n_features_in_", _FOREST_FIELD)
    for i in range(3):  # driver-loop: over fixed call structure, small-loop(kept): the three fitted field names restored on a refusal
        if py_contains(fields, kept[i]):
            py_setitem(had, kept[i], fields[kept[i]])
    _release(model, fields)
    _ = py_call(fields.pop, _FOREST_FIELD, PythonObject(None))
    var train = _as_array(x, context)
    py_setitem(fields, nk[].k__x, train)
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(x.cols))
    # RUN: a NEW member state fitted on the training matrix (`fit`: one fresh forest scored on one row, kept
    # resident; `fit_predict`: one fresh forest that scores X), the GIL released as the door's run.
    var plan = _public_plan(model, fields, svm, True, context)
    # The previous fit's state (and its resident forest) goes before this fit runs, as the door released its
    # token record first (`_release` above dropped only a legacy record): one forest on the device at a time.
    member_held_drop(model)
    var out = PythonObject(None)
    var call = member_new(plan)
    call.x = MemberMatrix(x.address, x.rows, x.cols, MEMBER_F32)
    if want >= 0:
        out = admitted_vector(x.rows, "<i4", context) if want == _WANT_PREDICT else family_uninit_array(
            Python.tuple(x.rows), "<f4", context)
        call.fit_output = _public_operation(want)
        call.dst = MemberMatrix(trees_address(out), x.rows, 1, MEMBER_I32 if want == _WANT_PREDICT else MEMBER_F32)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = had
        _ = fields
        _ = out
        _ = x
        _ = svm
        _ = kept
        _ = train
        member_free(plan, call)
        var message = String(error)
        if device_scan and ("Input X contains" in message or "does not accept non-finite" in message):
            for i in range(3):  # driver-loop: over fixed call structure, small-loop(kept): the three fitted field names restored on a refusal
                _ = py_call(fields.pop, kept[i], PythonObject(None))
            _ = py_call(fields.update, had)
            raise Error(_NONFINITE)
        raise error^
    _ = x  # the training words stay alive through the fit above (the Array `train` holds them from here)
    _ = out  # written through its address by the fit above
    var state = call.state
    # PACK: the FIT WORDS (no forest read-out: the forest stays on the device), in the door's order:
    # `fit_loop_`, then `offset_` (the float32 offset as a float) and `max_samples_`.
    try:
        call.block = _FIT_WORDS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var w = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        forest_fit_loop_store(fields, Int(w[3]), Int(w[4]))
        py_setitem(fields, nk[].k_offset_, PythonObject(Float64(Float32(w[0]))))
        py_setitem(fields, nk[].k_max_samples_, PythonObject(Int(w[1])))
    except error:
        member_free(plan, call)
        raise error^
    # HOLD: the owner pins the training matrix the state borrows (never `member_own`).
    var keys = List[Int](capacity=2)
    member_held_key(keys, train, 0)  # case (b): the pinned `_x`, (0, identity) on both sides
    _ = _public_keep(model, svm, context, Python.list(svm, context, train), plan, state, keys, List[Float64]())
    return model if want < 0 else out


def _public_score(model: PythonObject, X: PythonObject, want: Int, wide: Bool,
    context: PythonObject) raises -> PythonObject:
    """`score_samples` / `decision_function` / `predict` on the held state. `wide`: a public caller's float64
    scores, written by the image where it can (the door's rule), else the float32 scores the caller widens."""
    var fields = py_fields(model)
    var nk = trees_keys()
    var trained = py_contains(fields, nk[].k__x)
    if not trained and not py_contains(fields, _FOREST_FIELD):
        raise Error(_PREFIX + "call fit() first")
    var x = admit_f32(X, 2, "X", context, finite=False)
    var fitted = Int(py=py_call(trees_builtins().int, py_item(fields, nk[].k_n_features_in_)))
    if x.cols != fitted:
        raise Error(_PREFIX + "X has " + String(x.cols) + " features, fit saw " + String(fitted))
    var svm = trees_table(context, _mode(fields, context), "_mojolearn_iforest")
    var held = _public_hold(model, fields, svm, trained, context)
    var n_query = x.rows
    var caps = if_entry_caps(held.plan.route.entry)
    var wide_out = (wide and want != _WANT_PREDICT and (caps & IF_CAP_RESIDENT) != 0
                    and (caps & IF_CAP_SCORES_F64) != 0)
    var values = PythonObject(None) if want == _WANT_PREDICT else family_uninit_array(
        Python.tuple(n_query), "<f8" if wide_out else "<f4", context)
    var labels = admitted_vector(n_query, "<i4", context) if want == _WANT_PREDICT else PythonObject(None)
    if n_query == 0:
        return labels if want == _WANT_PREDICT else values
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x.address, n_query, x.cols, MEMBER_F32)
    if want == _WANT_PREDICT:
        call.dst = MemberMatrix(trees_address(labels), n_query, 1, MEMBER_I32)
    else:
        call.dst = MemberMatrix(trees_address(values), n_query, 1, MEMBER_F64 if wide_out else MEMBER_F32)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, _public_operation(want), call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = held.keeper  # OBLIGATION 1 (R3-SHR doubt 1): named on the refusal path, past the window
        raise error^
    _ = held.keeper  # OBLIGATION 1: the owner (state and plan) stays named past the released window
    _ = x.array  # the lent query stays alive through the call above
    _ = values  # written through its address by the call above
    _ = labels
    return labels if want == _WANT_PREDICT else values


def iforest_export_forest(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """The fitted forest as a tuple of five Arrays (`_if_forest`'s form), for `save()` and pickle. A loaded or
    unpickled estimator returns the forest it holds. A fitted one EXPORTs the held state's forest: the resident
    forest its scores use, read out of the image once (refit from `_x` only if the image evicted it), copied
    into the five Arrays. Raises when the estimator holds neither."""
    var fields = py_fields(model)
    # The forest held since load / unpickle is the saved one: no read from the image.
    if py_contains(fields, _FOREST_FIELD):
        _ = iforest_forest_words(fields[_FOREST_FIELD], context)  # refuse a malformed held forest here
        return fields[_FOREST_FIELD]
    var nk = trees_keys()
    if not py_contains(fields, nk[].k__x):
        raise Error("RuntimeError: " + _PREFIX + "this estimator is not fitted yet")
    var svm = trees_table(context, _mode(fields, context), "_mojolearn_iforest")
    var held = _public_hold(model, fields, svm, True, context)
    var call = MemberCall(held.plan.route, held.state)
    var py = Python()
    # As the door's two IF_OP_EXPORT calls: the sizes and the read-out with the GIL released, the five
    # Arrays allocated with it held, the copy into them with it released again.
    var blocks = List[MemberMatrix](capacity=5)
    try:
        with GILReleased(py):
            for i in range(5):  # driver-loop: over the five fixed forest blocks
                blocks.append(_export(held.plan, call, MEMBER_BLOCK_FAMILY + i))
    except error:
        _ = held.keeper  # OBLIGATION 1 (R3-SHR doubt 1): named on the refusal path, past the window
        raise error^
    var parts = Python.list()
    var dests = List[Int](capacity=5)
    for i in range(5):  # driver-loop: over the five fixed forest blocks
        var out = family_uninit_array(Python.tuple(blocks[i].rows * blocks[i].cols), _typestr(i), context)
        dests.append(trees_address(out))
        _ = py_call(parts.append, out)
    try:
        with GILReleased(py):
            for i in range(5):  # driver-loop: over the five fixed forest blocks
                var count = blocks[i].rows * blocks[i].cols
                if count > 0:
                    unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dests[i]),
                                  src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=blocks[i].data),
                                  count=count * 4)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = held.keeper
        _ = parts
        raise released_error^
    # OBLIGATION 1: the owner stays named past both released windows (the blocks are views of its state).
    _ = held.keeper
    return Python.tuple(parts[0], parts[1], parts[2], parts[3], parts[4])


def iforest_getstate(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`IsolationForest.__getstate__`: the instance dictionary without the process-local resident handles,
    and, for a fitted estimator, the fitted forest (`iforest_export_forest`) in place of the training matrix,
    so a pickle or copy scores the forest this estimator scores even after the caller edits the fitted X in
    place."""
    var fields = py_fields(model)
    var state = py_call(trees_builtins().dict, fields)
    _ = py_call(state.pop, "_if_token", PythonObject(None))
    _ = py_call(state.pop, "_if_lifetime", PythonObject(None))
    var nk = trees_keys()
    if py_contains(fields, nk[].k__x) or py_contains(fields, _FOREST_FIELD):
        py_setitem(state, _FOREST_FIELD, iforest_export_forest(model, context))
        _ = py_call(state.pop, "_x", PythonObject(None))
    _ = fields
    return state


def iforest_operation_with_source(model: PythonObject, operation: String, args: PythonObject,
                                  context: PythonObject, copy_source: PythonObject,
                                  wide: Bool) raises -> PythonObject:
    """One IsolationForest operation. `wide`: the caller returns float64 scores (the public door for a caller
    outside the package), so a binary that writes them directly is asked to."""
    if operation == "trees_iforest_fit":
        return _public_fit(model, args[0], -1, context, copy_source)
    if operation == "trees_iforest_fit_predict":
        return _public_fit(model, args[0], _WANT_PREDICT, context, copy_source)
    if operation == "trees_iforest_score_samples":
        return _public_score(model, args[0], _WANT_SCORE_SAMPLES, wide, context)
    if operation == "trees_iforest_decision_function":
        return _public_score(model, args[0], _WANT_DECISION_FUNCTION, wide, context)
    if operation == "trees_iforest_predict":
        return _public_score(model, args[0], _WANT_PREDICT, False, context)
    raise Error("unknown IsolationForest operation " + operation)


def iforest_operation(model: PythonObject, operation: String, args: PythonObject,
                      context: PythonObject) raises -> PythonObject:
    return iforest_operation_with_source(model, operation, args, context, args[0], False)
