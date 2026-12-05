# SPDX-License-Identifier: Apache-2.0
"""MinMaxScaler's PUBLIC adapter (lane pyout-w4-L6, wave 4b; docs/plans/PYTHON_OUT_OF_CORE.md): fit, fit_transform,
partial_fit, transform and inverse_transform as UNPACK -> `member_call` -> PACK over the Scaler member kind 1
(core/scaler_member.mojo), the one implementation, on THE VIEW HOLD (bindings/member_held_view_door.mojo; recipe:
the lane typed-core-L1 RESULT "Lifetime scheme v2"; pattern: providers/python/prep_maxabs_public_door.mojo). The
estimator's door (bindings/minmax_native_door.mojo) keeps its parameter, archive and lifecycle operations and the
explicit host class's transform (its kernel is a compiled Python entry with no scaler table, ScalerDoorCalls), and
calls these for every other data operation.

  UNPACK  the door's configuration (`_configuration`), refit invalidation, image selection (`_minmax_entries`) and
          the `minmax_fit` refusal, in the door's order and words; X through the door's own admission
          (`scaler_operation_input`, the operation's input cache); the member route of the selection
          (`scaler_member_route`) and the member resolved ONCE per estimator route (`member_held_route_plan`).
  RUN     one member operation, the GIL released around it (the door released it around each kernel and program
          call; the member runs no Python): FIT (with `fit_output` = TRANSFORM for fit_transform: the combined
          kernel on a direct image, else fit then transform on the same rows, as the door), PARTIAL_FIT (the
          door's `scaler_minmax_partial_fit_run`, moved into the member), TRANSFORM / INVERSE_TRANSFORM (the
          derived rows are built once per fitted state in the member: the door's prepared-rows registry is gone).
  PACK    the five fitted rows as VIEWS of the state's stats block (`member_view_array`, no copy; the type the door
          published: `classical_typed`, an ndarray with NumPy connected, else an Array) pinned by the owner
          `member_held_view_keep` keeps in the estimator's record; the scalar attributes in the door's order;
          the output through the door's `_write_back` (in place for copy=False).

THE BLOCK LIST of MinMaxScaler: data_min_, data_max_, data_range_, scale_, min_ -> SCALER_BLOCK_STATS rows 0..4
(views); compared: `min_` and `scale_` (the door's transform read them per call), and `n_features_in_` ->
SCALARS[0] (a word, compared); partial_fit also checks that data_min_ / data_max_ are the held block's rows
(address arithmetic, no extra field read on transform). `n_samples_seen_` -> SCALARS[1] (written at fit and
partial_fit, never compared). `clip_` and `feature_range_` are read per transform, as the door read them, and
handed to the member as the call's six words (core/scaler_member.mojo `_transform_held`): partial_fit may change
`clip_` without a new state. A MISS (no owner: unpickle, clone, load; a reassigned min_ / scale_; a changed
n_features_in_) imports the fields once (`scaler_member_state`) and re-points the non-None fitted arrays at the
new state's views. Without the owner type loaded (`member_held_type_ready` False) fit and partial_fit copy the
attributes (`scaler_member_pack`) and each transform imports once and frees.

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's kernels split the rows.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_item, py_get, py_setitem, py_setattr, py_type
from bindings.py_scalars import builtin_types
from bindings.classical_arrays_door import classical_address, classical_typed
from providers.python.member_held_field_unpack import held_field_address
from bindings.classical_exceptions_door import classical_not_fitted_class
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_object_view, member_held_object_extra,
    member_held_key, member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from bindings.mode_metadata_native_door import _fields
from bindings.minmax_keys_unpack import minmax_keys
from bindings.minmax_metadata_unpack import _flag
from bindings.minmax_metadata_pack import minmax_range_pair
from bindings.minmax_configuration_unpack import _configuration, _features, _minmax_entries, _statistic
from bindings.scaler_door_unpack import scaler_forget_fitted
from bindings.scaler_native_run import scaler_check_features
from bindings.scaler_lifecycle_unpack import _fitted, _write_back
from providers.python.preprocessing_input_pyapi_door import ScalerInputSnapshot, scaler_operation_input
from providers.python.member_scaler_boundary_door import (
    scaler_member_route, scaler_member_pack, scaler_member_state, scaler_member_serving_state,
)
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free,
    member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM,
    MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS,
)
from core.member_families import MEMBER_FAMILY_SCALER
from core.scaler_member import SCALER_KIND_MINMAX, SCALER_BLOCK_STATS, SCALER_PARAM_COUNT


def _training_refuse(entries: PythonObject) raises:
    """The door's refusal of an image without the fit entry (its words)."""
    var nk = minmax_keys()
    if py_get(entries, nk[].k_minmax_fit) is None:
        raise Error("ImportError: HostMinMaxScaler training requires _mojolearn_preprocessing_host: "
            + String(py_get(entries, nk[].k_scaler_training_error, "minmax_fit is unavailable")))


def _words(mode: PythonObject, lower: PythonObject, upper: PythonObject, clip: Bool) raises -> List[Float64]:
    """The member's six parameter words (core/scaler_member.mojo header): kind 1, clip, -, range, mode."""
    var words: List[Float64] = [Float64(SCALER_KIND_MINMAX), 1.0 if clip else 0.0, 0.0, Float64(py=lower),
                                Float64(py=upper), 1.0 if String(mode) == "identical" else 0.0]
    return words^


def _configuration_words(configuration: PythonObject) raises -> List[Float64]:
    return _words(configuration[0], configuration[1], configuration[2], Bool(py=configuration[4]))


def _minmax_plan(model: PythonObject, entries: PythonObject, run: PythonObject, var words: List[Float64]) raises -> MemberPlan:
    """The member plan of this estimator's route: the one its held state was made with on this image selection
    and context (a refit resolves nothing; the parameter words are the operation's), else resolved ONCE here."""
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        # The hold's copy of the plan, moved out of the local view (round 1 COST F1 option (b), lane SHR-B): no
        # second copy.
        var plan = MemberPlan()
        swap(plan, prior.plan)
        plan.params = words^
        return plan^
    var owner = MemberOwner()
    owner.plan.family = MEMBER_FAMILY_SCALER
    owner.plan.kind = SCALER_KIND_MINMAX
    owner.plan.route = scaler_member_route(model, entries, run)
    owner.plan.params = words^
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_SCALER, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _run(plan: MemberPlan, mut call: MemberCall, operation: Int) raises:
    """RUN of one member operation with the GIL released (the member runs no Python; the door released the GIL
    around each of its kernel and program calls)."""
    with GILReleased(Python()):
        _ = member_call(plan.member, operation, call)


def _state_fitted(plan: MemberPlan, state: Int) -> Bool:
    """Whether `state` holds a fit (failure path only: a fit whose transform then refused)."""
    try:
        var call = MemberCall(plan.route, state)
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        return True
    except:
        return False


def _pack_views(model: PythonObject, fields: PythonObject, run: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, fit: Bool, configuration: PythonObject, kept: List[Bool]) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write, keyed by the image selection
    `entries` and the route context `run`) and point the five fitted rows at views of its stats block; `fit`:
    also the scalar attributes, in the door's `minmax_fit_publish` order. The import fallback (`fit` False)
    re-points only the rows that are not None and that the import took from the field (`kept`, lane pyout-w6-L6c:
    a transform's miss leaves an unread row it could not take as it was). Returns the owner, which frees the state from here, kept or not."""
    var call = MemberCall(plan.route, state)
    var stats = 0
    var d = 0
    var seen = 0
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        d = Int(scalars[0])
        seen = Int(scalars[1])
        call.block = SCALER_BLOCK_STATS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        stats = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    # THE OBJECT FORM (wave 6): the held keys are min_ (row 4) and scale_ (row 3), the two rows the transform reads,
    # as (row address, the published object or None); the extras data_min_ (row 0) and data_max_ (row 1), which
    # partial_fit compares.
    var words: List[Float64] = [Float64(d)]
    var owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
    var nk = minmax_keys()
    var output_context = py_item(run, nk[].k_output_context)
    var names = Python.tuple("data_min_", "data_max_", "data_range_", "scale_", "min_")
    var published = List[PythonObject](capacity=5)
    for k in range(5):  # small-loop(stats: the five fitted rows, once per fit)
        var row = PythonObject(None)
        if fit or (kept[k] and py_get(fields, names[k]) is not None):
            row = member_view_array(owner, stats + 4 * k * d, d, 0, "<f4", output_context)
            py_setitem(fields, names[k], row)
        published.append(row)
    var keys = List[Int](capacity=4)
    member_held_key(keys, published[4], stats + 16 * d)
    member_held_key(keys, published[3], stats + 12 * d)
    var extras = List[Int](capacity=4)
    member_held_key(extras, published[0], stats)
    member_held_key(extras, published[1], stats + 4 * d)
    member_held_view_identify(owner, keys, extras)
    if fit:
        py_setitem(fields, nk[].k_n_features_in_, d)
        py_setitem(fields, nk[].k_n_samples_seen_, seen)
        py_setitem(fields, nk[].k_numeric_mode_, configuration[0])
        py_setitem(fields, nk[].k_feature_range_, Python.tuple(configuration[1], configuration[2]))
        py_setitem(fields, nk[].k_clip_, configuration[4])
    return owner


def _pack_fit(model: PythonObject, fields: PythonObject, run: PythonObject, plan: MemberPlan, mut call: MemberCall,
    entries: PythonObject, configuration: PythonObject) raises:
    """PACK of a fitted new state: views on the hold, else the copying pack and the state freed."""
    if member_held_type_ready():
        _ = _pack_views(model, fields, run, plan, call.state, entries, True, configuration,
                        [True, True, True, True, True])
        return
    try:
        scaler_member_pack(model, fields, run, PythonObject(None), plan, call.state)
    finally:
        member_free(plan, call)


def minmax_public_fit(model: PythonObject, source: PythonObject, run: PythonObject, input_cache: PythonObject,
    configuration: PythonObject, project: Bool) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the scaled training rows through the
    door's `_write_back`) of the public MinMaxScaler `model` on its route context `run`. `configuration` is the
    door's `_configuration` of this operation."""
    var fields = _fields(model)
    var nk = minmax_keys()
    # UNPACK, in the door's order: the refit invalidation, the selection and its refusal, the plan, X.
    scaler_forget_fitted(fields, builtin_types())
    var entries = _minmax_entries(model, configuration[0], run)
    _training_refuse(entries)
    var plan = _minmax_plan(model, entries, run, _configuration_words(configuration))
    var snapshot = scaler_operation_input(source, run, input_cache)
    var captured = snapshot.downcast_value_ptr[ScalerInputSnapshot]()
    var values = captured[].values
    var n = captured[].metadata.source.rows
    var d = captured[].metadata.source.cols
    var output = PythonObject(None)
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(Int(py=classical_address(values)), n, d)
        if project:
            output = classical_typed(Python.tuple(n, d), "<f4", py_item(run, nk[].k_output_context))
            call.dst = MemberMatrix(Int(py=classical_address(output)), n, d)
            call.fit_output = MEMBER_OP_TRANSFORM
        # RUN
        _run(plan, call, MEMBER_OP_FIT)
    except error:
        # The door published a fit before its transform's overflow refusal: a fitted state is packed, then the
        # refusal is raised; any other failure frees the state.
        if project and _state_fitted(plan, call.state):
            var frozen = call.value != 0.0
            _pack_fit(model, fields, run, plan, call, entries, configuration)
            if frozen:
                _rows_read_only(py_item(fields, nk[].k_min_), py_item(fields, nk[].k_scale_), True)
        else:
            member_free(plan, call)
        raise error^
    _ = values
    # The member ran the door's fallback transform (fit then transform, not the combined call) and built valid
    # derived rows: the door's `minmax_transform` froze min_ / scale_ there (`call.value`, core/scaler_member.mojo
    # `_fit`). Read before the PACK, which may free the state (the word lives in `call`).
    var frozen = project and call.value != 0.0
    # PACK
    _pack_fit(model, fields, run, plan, call, entries, configuration)
    if frozen:
        _rows_read_only(py_item(fields, nk[].k_min_), py_item(fields, nk[].k_scale_), True)
    _ = entries
    if project:
        return _write_back(source, values, output, Bool(py=configuration[3]), run, snapshot)
    return model


struct _Held(Movable):
    """The state an operation runs on: its plan, handle, owner (kept alive through the call), whether it is
    loose (no owner type: the caller frees it), and the published min_ / scale_ it serves (for `_rows_read_only`)."""
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject
    var loose: Bool
    var min_value: PythonObject
    var scale_value: PythonObject

    def __init__(out self, var plan: MemberPlan, state: Int, keeper: PythonObject, loose: Bool,
                 min_value: PythonObject, scale_value: PythonObject):
        self.plan = plan^
        self.state = state
        self.keeper = keeper
        self.loose = loose
        self.min_value = min_value
        self.scale_value = scale_value


def _rows_read_only(min_value: PythonObject, scale_value: PythonObject, readonly: Bool) raises:
    """THE OLD DOOR'S HAZARD-CLASS-A PROTECTION (bindings/minmax_native_door.mojo `minmax_transform` before wave 4b):
    once the derived transform rows of min_ / scale_ are built (the member keeps them per fitted state, from the
    first transform), both published Arrays are read-only, so an in-place write raises (NumPy's read-only error
    through `__array_interface__`, the Array's own refusal) instead of being silently ignored; `readonly` False:
    partial_fit, whose new rows the door published writable until the next transform (the member drops its derived
    rows there). The door's arrays and these views are Arrays (`output_context` is NumPy-free,
    python/mojolearn/_native_minmax_bridge.py). Only the flag word is written, and only when it changes."""
    if min_value is None or scale_value is None:
        return
    if Bool(py=min_value._readonly) == readonly and Bool(py=scale_value._readonly) == readonly:
        return
    # INTEGRATION: use member_view_native_array(read_only=True)
    py_setattr(min_value, "_readonly", PythonObject(readonly))
    py_setattr(scale_value, "_readonly", PythonObject(readonly))


def _held(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject, d: Int,
    partial: Bool) raises -> _Held:
    """The held state of a fitted `model` (plan, state, keeper, loose): a hit when min_ and scale_ are the held
    views and n_features_in_ the held word (`partial`: data_min_ / data_max_ are the same block's rows too); a
    MISS imports the fields ONCE (`scaler_member_state`, after the door's own row refusals) and keeps the state,
    re-pointing the non-None rows (loose: no owner type; the caller frees)."""
    var nk = minmax_keys()
    var min_value = py_item(fields, nk[].k_min_)
    var scale_value = py_item(fields, nk[].k_scale_)
    var keys = List[Int](capacity=4)
    member_held_key(keys, min_value, held_field_address(min_value))
    member_held_key(keys, scale_value, held_field_address(scale_value))
    var words: List[Float64] = [Float64(d)]
    var held = member_held_object_view(model, entries, run, keys, words)
    if held.published and partial:
        # partial_fit also reads data_min_ / data_max_: the owner's extras (the same block's rows 0 and 1).
        var low = py_item(fields, nk[].k_data_min_)
        var high = py_item(fields, nk[].k_data_max_)
        if (low is None or high is None or not member_held_object_extra(held, 0, low, held_field_address(low))
                or not member_held_object_extra(held, 1, high, held_field_address(high))):
            held.published = False
    if held.published:
        # The hold's copy of the plan, moved out of the local view (round 1 COST F1 option (b), lane SHR-B): no
        # second copy per transform.
        var plan = MemberPlan()
        swap(plan, held.plan)
        return _Held(plan^, held.state, held.keeper, False, min_value, scale_value)
    # A MISS: the door's refusals of the rows it read, then a serving plan on the fitted mode's image and words.
    _ = _statistic(min_value, d, "min_", run)
    _ = _statistic(scale_value, d, "scale_", run)
    if partial:
        _ = _statistic(py_item(fields, nk[].k_data_min_), d, "extrema", run)
        _ = _statistic(py_item(fields, nk[].k_data_max_), d, "extrema", run)
    var bounds = minmax_range_pair(py_item(fields, nk[].k_feature_range_), run)
    var clip = _flag(py_item(fields, nk[].k_clip_), "clip_", run)
    var plan = _minmax_plan(model, entries, run, _words(py_item(fields, nk[].k_numeric_mode_), bounds[0], bounds[1], clip))
    # partial_fit read data_min_ / data_max_ (the strict import); a transform read min_ / scale_ alone (the serving
    # import: no finite scan, the extrema / data_range_ / n_samples_seen_ neither required nor tested; lane
    # pyout-w6-L6c).
    var kept: List[Bool] = [True, True, True, True, True]
    var state = 0
    if partial:
        state = scaler_member_state(model, fields, run, PythonObject(None), plan)
    else:
        state = scaler_member_serving_state(fields, plan, d, run, kept)
    if member_held_type_ready():
        var keeper = _pack_views(model, fields, run, plan, state, entries, False, PythonObject(None), kept)
        # The re-pointed rows (min_ / scale_ were read above; None stays None).
        return _Held(plan^, state, keeper, False, py_item(fields, nk[].k_min_), py_item(fields, nk[].k_scale_))
    return _Held(plan^, state, PythonObject(None), True, min_value, scale_value)


def minmax_public_partial_fit(model: PythonObject, source: PythonObject, run: PythonObject) raises -> PythonObject:
    """partial_fit of the public MinMaxScaler `model` on its route context `run`: on an unfitted scaler this is
    fit; else the door's checks in its order and words, then the member's PARTIAL_FIT on the held state."""
    var fields = _fields(model)
    var configuration = _configuration(fields, run)
    if not _fitted(fields):
        return minmax_public_fit(model, source, run, PythonObject(None), configuration, False)
    var nk = minmax_keys()
    var old_range = minmax_range_pair(py_item(fields, nk[].k_feature_range_), run)
    if old_range != Python.tuple(configuration[1], configuration[2]):
        raise Error("MinMaxScaler partial_fit: feature_range changed since the first batch")
    var fitted_mode = py_item(fields, nk[].k_numeric_mode_)
    if py_type(py_item(fields, nk[].k_n_samples_seen_)) is not builtin_types()[].t_int:
        raise Error("TypeError: MinMaxScaler n_samples_seen_ must remain a native integer")
    var d = _features(fields)
    var entries = _minmax_entries(model, fitted_mode, run)
    _training_refuse(entries)
    var held = _held(model, fields, entries, run, d, True)
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of `_held`'s result (lane SHR-B): no third copy; `held.plan` is not read after
    var state = held.state
    var keeper = held.keeper
    var loose = held.loose
    var snapshot = scaler_operation_input(source, run, PythonObject(None))
    var captured = snapshot.downcast_value_ptr[ScalerInputSnapshot]()
    var values = captured[].values
    var n = captured[].metadata.source.rows
    var batch_d = captured[].metadata.source.cols
    # The operation's range words (the door passed its configuration's), clip, and the FITTED mode (partial_fit
    # never rewrites numeric_mode_).
    # Moved into the plan (R1-PREP: no copy; `plan` lives to the end of the call, so `call.params` stays valid).
    plan.params = _words(fitted_mode, configuration[1], configuration[2], Bool(py=configuration[4]))
    var call = member_call_of(plan, state)
    try:
        call.x = MemberMatrix(Int(py=classical_address(values)), n, batch_d)
        # RUN: the batch fit, the width refusal and the merge; the stats block is updated in place, so every
        # view stays valid.
        _run(plan, call, MEMBER_OP_PARTIAL_FIT)
        _ = values
        # PACK, the door's two writes (n_samples_seen_ as the door added it).
        if loose:
            # The copying pack: new rows, n_samples_seen_ (the state's old + n), clip_ and the fitted mode.
            scaler_member_pack(model, fields, run, PythonObject(None), plan, state)
        else:
            py_setitem(fields, nk[].k_n_samples_seen_, py_item(fields, nk[].k_n_samples_seen_) + PythonObject(n))
            py_setitem(fields, nk[].k_clip_, configuration[4])
            # The rows changed in place and the member dropped its derived rows: writable until the next
            # transform, as the door's new arrays were.
            _rows_read_only(held.min_value, held.scale_value, False)
    finally:
        if loose:
            member_free(plan, call)
    _ = keeper
    _ = len(plan.params)  # the call's parameter words live past the run
    return model


def minmax_public_transform(model: PythonObject, source: PythonObject, inverse: Bool, run: PythonObject,
    input_cache: PythonObject, configuration: PythonObject) raises -> PythonObject:
    """transform / inverse_transform of the public MinMaxScaler `model` on its route context `run`
    (`configuration`: fit_transform's, else None and the fitted fields are read, as the door)."""
    var fields = _fields(model)
    var nk = minmax_keys()
    var copy = _flag(py_item(fields, nk[].k_copy), "copy", run) if configuration is None else Bool(py=configuration[3])
    if not _fitted(fields):
        _ = classical_not_fitted_class(run)
        raise Error("NotFittedError: MinMaxScaler is not fitted")
    var mode = py_item(fields, nk[].k_numeric_mode_) if configuration is None else configuration[0]
    var entries = _minmax_entries(model, mode, run)
    var snapshot = scaler_operation_input(source, run, input_cache)
    var captured = snapshot.downcast_value_ptr[ScalerInputSnapshot]()
    var values = captured[].values
    var n = captured[].metadata.source.rows
    var d = captured[].metadata.source.cols
    var fitted_d = _features(fields)
    scaler_check_features(fitted_d, d, "MinMaxScaler input feature count differs from fit")  # RUN
    var bounds = (minmax_range_pair(py_item(fields, nk[].k_feature_range_), run) if configuration is None
                  else Python.tuple(configuration[1], configuration[2]))
    var clip = _flag(py_item(fields, nk[].k_clip_), "clip_", run) if configuration is None else Bool(py=configuration[4])
    var held = _held(model, fields, entries, run, fitted_d, False)
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of `_held`'s result (lane SHR-B): no third copy; `held.plan` is not read after
    var state = held.state
    var keeper = held.keeper
    var loose = held.loose
    var output = classical_typed(Python.tuple(n, d), "<f4", py_item(run, nk[].k_output_context))
    # The six words of this transform: the fitted clip_ and feature_range_ read above, as the door read them.
    var words = _words(py_item(fields, nk[].k_numeric_mode_), bounds[0], bounds[1], clip)
    try:
        var call = member_call_of(plan, state)
        call.params = Int(words.unsafe_ptr())
        call.param_count = SCALER_PARAM_COUNT
        call.x = MemberMatrix(Int(py=classical_address(values)), n, d)
        call.dst = MemberMatrix(Int(py=classical_address(output)), n, d)
        # RUN: the member's statistic refusals, kernel, NaN fill and restore, overflow refusal.
        try:
            _run(plan, call, MEMBER_OP_INVERSE_TRANSFORM if inverse else MEMBER_OP_TRANSFORM)
        except error:
            # Failure path only. The door froze min_ / scale_ as soon as their derived rows were valid, BEFORE
            # its kernel ran, so its overflow refusal (raised only on valid rows, core/scaler_core.mojo
            # `scaler_transform_core`) left both read-only; the statistic refusals did not.
            if "overflowed in Float32" in String(error):
                _rows_read_only(held.min_value, held.scale_value, True)
            raise error^
        _ = values
        _ = output
        # The member built (or holds) the derived rows of min_ / scale_: the door made both read-only here.
        _rows_read_only(held.min_value, held.scale_value, True)
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = words^
    _ = keeper
    _ = entries
    return _write_back(source, values, output, copy, run, snapshot)
