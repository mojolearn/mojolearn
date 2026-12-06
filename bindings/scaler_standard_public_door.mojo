# SPDX-License-Identifier: Apache-2.0
"""StandardScaler's PUBLIC adapter (lane pyout-w4c-L6; docs/plans/PYTHON_OUT_OF_CORE.md): fit, fit_transform,
partial_fit, transform and inverse_transform as UNPACK -> `member_call` -> PACK over the Scaler member kind 0
(core/scaler_member.mojo), the one implementation, on THE VIEW HOLD (bindings/member_held_view_door.mojo; pattern:
providers/python/scaler_minmax_public_door.mojo). The estimator's doors (bindings/scaler_native_door.mojo
`scaler_fit_c`, bindings/scaler_lifecycle_native_door.mojo) keep the parameter, archive and lifecycle operations
and the explicit host class's transform (`scaler_transform`: its kernel is the estimators-host entry, not a scaler
table kernel the member runs), and call these for every other data operation.

  UNPACK  the door's admission in its order and words: the copy / with_mean / with_std bools, the answered mode,
          the explicit host's mode refusal, the refit invalidation, the image selection (`scaler_fit_entries`,
          `scaler_entries`), X and sample_weight (`scaler_fit_input`: the scalar weight broadcast, the length
          refusal), the fitted n_samples_seen_ of a partial_fit (`scaler_seen_view`, the door's `_seen_view`);
          the member route (`scaler_member_route`) resolved ONCE per estimator route (`member_held_route_plan`).
  RUN     one member operation, the GIL released around it (the door released it around each kernel and program
          call; the member runs no Python): FIT (with `fit_output` = TRANSFORM for fit_transform: the combined
          kernel on a direct image without weights, else fit then transform on the same rows, as the door),
          PARTIAL_FIT (the door's `scaler_standard_partial_fit_run`, moved into the member, MEMBER_SEEN_GIVEN: the
          field's counts, as the door read them), TRANSFORM / INVERSE_TRANSFORM (the derived rows are built once
          per fitted state in the member: the door's prepared-rows registry is not used on this path).
  PACK    mean_ / var_ / scale_ as VIEWS of the state's stats block rows 0..2 (`member_view_array`, no copy; the
          door's `_copy_row` type: the NumPy-free output context's Array) pinned by the owner
          `member_held_view_keep` keeps in the estimator's record (None where the door published None); the
          scalars and n_samples_seen_ (a native number, or a new row: `scaler_member_seen`) in the door's order; the
          output through the door's `_write_back`.

THE BLOCK LIST of StandardScaler: mean_, var_, scale_ -> SCALER_BLOCK_STATS rows 0..2 (views); compared: `mean_`
and `scale_` (the door's transform read them per call; 0 for None) and the words n_features_in_, with_mean_,
with_std_ (the door read the two flags per transform). `n_samples_seen_` -> SCALARS [1], [2] and the SEEN / COUNTS
block, written at fit and partial_fit and handed to the member on every partial_fit (MEMBER_SEEN_GIVEN), never
compared. A transform's MISS (no owner: unpickle, clone, load; a reassigned row; a changed word) runs the door's
refusals of the rows it read, imports them once (`scaler_member_serving_state`) and re-points the rows it took.
partial_fit never reads the hold (round 2, R2-PREP): as the door, it reads n_samples_seen_, mean_ and var_ from the
fields, merges into a NEW state (`scaler_member_partial_state`) and publishes NEW arrays, so arrays published before
keep their words and their read-only flag. Without the owner type loaded (`member_held_type_ready` False) fit and
partial_fit copy the attributes (`scaler_member_pack`) and each transform imports once and frees. As the door:
mean_ / scale_ are read-only from the transform that built their derived rows (`_rows_read_only`); a partial_fit's
new arrays are writable until the next transform.

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's kernels split the rows.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_item, py_get, py_setitem, py_setattr, py_fields
from bindings.py_scalars import builtin_types
from bindings.classical_arrays_door import classical_address, classical_typed, classical_wrap_layout
from bindings.member_held_field_unpack import held_field_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_exceptions_door import classical_not_fitted_class
from bindings.classical_pandas_door import classical_admit_value
from bindings.native_array_storage_door import native_array_unfilled
from core.native_array_layout import NativeArrayLayout, native_matrix_shape
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_object_view,
    member_held_key, member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from bindings.scaler_keys_unpack import scaler_keys
from bindings.scaler_native_run import scaler_mode_code, scaler_host_refuse, scaler_check_features
from bindings.scaler_door_unpack import (
    _bool, scaler_answered_mode, scaler_forget_fitted, scaler_fit_entries, scaler_fit_input,
)
from bindings.scaler_lifecycle_unpack import _mode, _features, _fitted, _write_back, _statistic, scaler_entries
from core.scaler_lifecycle_run import SCALER_SEEN_SOURCE_SCALAR, SCALER_SEEN_SOURCE_I64
from bindings.preprocessing_input_pyapi_door import ScalerInputSnapshot, scaler_operation_input
from bindings.member_scaler_boundary_door import (
    scaler_member_route, scaler_member_pack, scaler_member_partial_state, scaler_member_serving_state,
    scaler_member_seen,
    scaler_seen_view,
)
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_free,
    member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM,
    MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS, MEMBER_SEEN_GIVEN, MEMBER_F64, MEMBER_I64,
)
from core.member_families import MEMBER_FAMILY_SCALER
from core.scaler_member import SCALER_KIND_STANDARD, SCALER_BLOCK_STATS, SCALER_PARAM_COUNT
from core.member_schema import schema_pack
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_BOOL
from core.member_schema_table import SCHEMA_INDEX_STANDARDSCALER


def _words(with_mean: Bool, with_std: Bool, mode: PythonObject) raises -> List[Float64]:
    """The member's six parameter words (core/scaler_member.mojo header): kind 0, with_mean, with_std, -, -, mode,
    packed by the core schema (core/schema/scaler.json, core/member_schema.mojo `schema_pack`: the one packing the
    C path uses too; the two bools were admitted by `_bool` already, so it refuses nothing). The numeric mode word
    is this door's answered mode (the C library is identical-only): written over word 5. Once per fit / plan."""
    var keys = List[String]()
    keys.append(String("with_mean"))
    keys.append(String("with_std"))
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if with_mean else 0.0, String("")))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if with_std else 0.0, String("")))
    var packed = schema_pack(SCHEMA_INDEX_STANDARDSCALER, keys, values)
    var words = packed.words.copy()
    words[5] = 1.0 if String(mode) == "identical" else 0.0
    return words^


def _standard_plan(model: PythonObject, entries: PythonObject, run: PythonObject, var words: List[Float64]) raises -> MemberPlan:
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
    owner.plan.kind = SCALER_KIND_STANDARD
    owner.plan.route = scaler_member_route(model, entries, run)
    owner.plan.params = words^
    owner.plan.member = member_resolve_family(MEMBER_FAMILY_SCALER, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


def _standard_step_plan(model: PythonObject, entries: PythonObject, run: PythonObject, with_mean: Bool, with_std: Bool,
    mode: PythonObject) raises -> MemberPlan:
    """partial_fit's plan (one step of a stream; lane loop-prep): the held plan with its own words when they are this
    step's (kind 0, the fitted with_mean_ / with_std_, the mode word: every held StandardScaler plan's words were
    packed by `_words` from those three, so they are the words `_words` would pack again), else `_words` packed once
    here, as `_standard_plan`. A step no longer builds the core schema's estimator record (`schema_pack`: the
    estimator's parameter table, its texts) to pack six words it already holds. One held-route read, as before."""
    var prior = member_held_route_plan(model, entries, run)
    if not prior.published:
        return _standard_plan(model, entries, run, _words(with_mean, with_std, mode))
    var plan = MemberPlan()
    swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
    var identical = 1.0 if String(mode) == "identical" else 0.0
    if not (plan.kind == SCALER_KIND_STANDARD and len(plan.params) == SCALER_PARAM_COUNT
            and plan.params[0] == Float64(SCALER_KIND_STANDARD) and plan.params[1] == (1.0 if with_mean else 0.0)
            and plan.params[2] == (1.0 if with_std else 0.0) and plan.params[5] == identical):
        plan.params = _words(with_mean, with_std, mode)
    return plan^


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


def _rows_read_only(mean: PythonObject, scale: PythonObject, readonly: Bool) raises:
    """THE OLD DOOR'S HAZARD-CLASS-A PROTECTION (bindings/scaler_lifecycle_native_door.mojo `scaler_transform`): once
    the derived transform rows of mean_ / scale_ are built (the member keeps them per fitted state, from the first
    transform), each published Array that is not None is read-only, so an in-place write raises instead of being
    silently ignored (partial_fit publishes new writable arrays, as the door's, so no caller clears the flag now).
    The views are Arrays (`output_context` is NumPy-free). Only a changed flag word is written."""
    # INTEGRATION: use member_view_native_array(read_only=True)
    if mean is not None and Bool(py=mean._readonly) != readonly:
        py_setattr(mean, "_readonly", PythonObject(readonly))
    if scale is not None and Bool(py=scale._readonly) != readonly:
        py_setattr(scale, "_readonly", PythonObject(readonly))


def _pack_views(model: PythonObject, fields: PythonObject, run: PythonObject, plan: MemberPlan, state: Int,
    entries: PythonObject, fit: Bool, mode: PythonObject, kept: List[Bool]) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write, keyed by the image selection
    `entries` and the route context `run`) and point mean_ / var_ / scale_ at views of its stats block; `fit`: the
    door's `scaler_standard_publish` order and None rows, and the scalars. `fit` False points exactly the rows
    `kept` names at the new state: a transform's miss, the rows the import took from the field (lane pyout-w6-L6c:
    it leaves an unread var_ it could not take as it was; a None field is never taken); partial_fit, the rows the
    door's merge published (round 2). Returns the owner, which frees the state from here, kept or not."""
    var call = MemberCall(plan.route, state)
    var stats = 0
    var d = 0
    var kind = 0
    var scalar = 0.0
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        d = Int(scalars[0])
        kind = Int(scalars[1])
        scalar = scalars[2]
        call.block = SCALER_BLOCK_STATS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        stats = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    var with_mean = plan.params[1] != 0.0
    var with_std = plan.params[2] != 0.0
    # THE OBJECT FORM (wave 6): the held keys are mean_ (row 0) and scale_ (row 2), the two rows the transform reads,
    # as (row address or 0 where None, the published object or None); the extra var_ (row 1), which partial_fit reads.
    var words: List[Float64] = [Float64(d), plan.params[1], plan.params[2]]
    var owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
    var nk = scaler_keys()
    var output_context = py_item(run, nk[].k_output_context)
    var published = List[PythonObject](capacity=3)
    if not fit:
        var names = Python.tuple("mean_", "var_", "scale_")
        for k in range(3):  # small-loop(stats: the three fitted rows, once per import)
            var row = PythonObject(None)
            if kept[k]:
                row = member_view_array(owner, stats + 4 * k * d, d, 0, "<f4", output_context)
                py_setitem(fields, names[k], row)
            published.append(row)
    else:
        published.append(member_view_array(owner, stats, d, 0, "<f4", output_context)
                         if with_mean or with_std else PythonObject(None))
        published.append(member_view_array(owner, stats + 4 * d, d, 0, "<f4", output_context)
                         if with_std else PythonObject(None))
        published.append(member_view_array(owner, stats + 8 * d, d, 0, "<f4", output_context)
                         if with_std else PythonObject(None))
    var keys = List[Int](capacity=4)
    member_held_key(keys, published[0], stats if with_mean or with_std else 0)
    member_held_key(keys, published[2], stats + 8 * d if with_std else 0)
    var extras = List[Int](capacity=2)
    member_held_key(extras, published[1], stats + 4 * d if with_std else 0)
    member_held_view_identify(owner, keys, extras)
    if not fit:
        return owner
    var seen = scaler_member_seen(plan, call, kind, scalar, d, run)
    py_setitem(fields, nk[].k_mean_, published[0])
    py_setitem(fields, nk[].k_var_, published[1])
    py_setitem(fields, nk[].k_scale_, published[2])
    py_setitem(fields, nk[].k_n_features_in_, d)
    py_setitem(fields, nk[].k_n_samples_seen_, seen)
    py_setitem(fields, nk[].k_numeric_mode_, mode)
    py_setitem(fields, nk[].k_with_mean_, with_mean)
    py_setitem(fields, nk[].k_with_std_, with_std)
    return owner


def _pack_fit(model: PythonObject, fields: PythonObject, run: PythonObject, plan: MemberPlan, mut call: MemberCall,
    entries: PythonObject, mode: PythonObject) raises:
    """PACK of a fitted new state: views on the hold, else the copying pack and the state freed."""
    if member_held_type_ready():
        _ = _pack_views(model, fields, run, plan, call.state, entries, True, mode, [True, True, True])
        return
    try:
        scaler_member_pack(model, fields, run, PythonObject(None), plan, call.state)
    finally:
        member_free(plan, call)


def standard_public_fit(model: PythonObject, source: PythonObject, weight_source: PythonObject, run: PythonObject,
    input_cache: PythonObject, project: Bool) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the scaled training rows through the
    door's `_write_back`) of the public StandardScaler `model` on its route context `run`; `weight_source` the
    sample_weight given (None: none)."""
    classical_connect_numpy(run)
    var bt = builtin_types()
    var fields = py_fields(model)
    var nk = scaler_keys()
    # UNPACK, in the door's (`scaler_fit`) order and words.
    var copy = _bool(py_item(fields, nk[].k_copy), run)
    var with_mean = _bool(py_item(fields, nk[].k_with_mean), run)
    var with_std = _bool(py_item(fields, nk[].k_with_std), run)
    var mode = py_item(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(run, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    mode = scaler_answered_mode(mode, bt)
    scaler_host_refuse(Bool(py=py_get(run, nk[].k_scaler_explicit_host, False)), scaler_mode_code(String(mode)),
                       "HostStandardScaler runs identical only on the host")  # RUN
    scaler_forget_fitted(fields, bt)
    var entries = scaler_fit_entries(model, mode, run)
    var plan = _standard_plan(model, entries, run, _words(with_mean, with_std, mode))
    var batch = scaler_fit_input(source, weight_source, run, input_cache)
    var x = batch.x
    var weight = batch.weight
    var n = batch.n
    var d = batch.d
    var output = PythonObject(None)
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        if batch.weighted:
            call.weights = MemberMatrix(Int(py=classical_address(weight)), n, 1)
        if project:
            output = classical_typed(Python.tuple(n, d), "<f4", py_item(run, nk[].k_output_context))
            call.dst = MemberMatrix(Int(py=classical_address(output)), n, d)
            call.fit_output = MEMBER_OP_TRANSFORM
        # RUN
        _run(plan, call, MEMBER_OP_FIT)
    except error:
        # The door published a fit before its combined transform's overflow refusal: a fitted state is packed,
        # then the refusal is raised; any other failure frees the state.
        if project and _state_fitted(plan, call.state):
            var frozen = call.value != 0.0
            _pack_fit(model, fields, run, plan, call, entries, mode)
            if frozen:
                _rows_read_only(py_item(fields, nk[].k_mean_), py_item(fields, nk[].k_scale_), True)
        else:
            member_free(plan, call)
        raise error^
    _ = x
    _ = weight
    # Round 2 (R2-PREP; as MinMaxScaler's adapter): the member ran the door's two-step fit_transform (fit, then
    # `scaler_transform`: NaN in X, sample weights, no combined entry) and built valid derived rows, so the door's
    # transform froze mean_ / scale_ there (its registry put); the combined call froze nothing. Read before the
    # PACK, which may free the state (the word lives in `call`).
    var frozen = project and call.value != 0.0
    # PACK
    _pack_fit(model, fields, run, plan, call, entries, mode)
    if frozen:
        _rows_read_only(py_item(fields, nk[].k_mean_), py_item(fields, nk[].k_scale_), True)
    _ = entries
    if project:
        return _write_back(source, x, output, copy, run, batch.snapshot)
    return model


struct _Held(Movable):
    """The state an operation runs on: its plan, handle, owner (kept alive through the call), whether it is
    loose (no owner type: the caller frees it), and the published mean_ / scale_ it serves."""
    var plan: MemberPlan
    var state: Int
    var keeper: PythonObject
    var loose: Bool
    var mean: PythonObject
    var scale: PythonObject

    def __init__(out self, var plan: MemberPlan, state: Int, keeper: PythonObject, loose: Bool,
                 mean: PythonObject, scale: PythonObject):
        self.plan = plan^
        self.state = state
        self.keeper = keeper
        self.loose = loose
        self.mean = mean
        self.scale = scale


def _held(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject, d: Int) raises -> _Held:
    """The held state a TRANSFORM of a fitted `model` runs on: a hit when mean_ and scale_ are the held views (or
    None as held) and n_features_in_, with_mean_, with_std_ the held words; a MISS runs the door's refusals of the
    rows it read, imports them ONCE (`scaler_member_serving_state`) and keeps the state, re-pointing the rows it
    took (loose: no owner type; the caller frees). partial_fit never reads the hold (round 2: it merges into a new
    state, `standard_public_partial_fit`)."""
    var nk = scaler_keys()
    var with_mean = _bool(py_item(fields, nk[].k_with_mean_), run)
    var with_std = _bool(py_item(fields, nk[].k_with_std_), run)
    var mean = py_item(fields, nk[].k_mean_)
    var scale = py_item(fields, nk[].k_scale_)
    var keys = List[Int](capacity=4)
    member_held_key(keys, mean, held_field_address(mean))
    member_held_key(keys, scale, held_field_address(scale))
    var words: List[Float64] = [Float64(d), 1.0 if with_mean else 0.0, 1.0 if with_std else 0.0]
    var held = member_held_object_view(model, entries, run, keys, words)
    if held.published:
        # The hold's copy of the plan, moved out of the local view (round 1 COST F1 option (b), lane SHR-B): no
        # second copy per transform.
        var plan = MemberPlan()
        swap(plan, held.plan)
        return _Held(plan^, held.state, held.keeper, False, mean, scale)
    # A MISS: the door's refusals of the rows it read, then a serving plan on the fitted mode's image and words.
    if with_mean and mean is None:
        raise Error("StandardScaler mean_ is missing for a centered transform")
    if with_std and scale is None:
        raise Error("StandardScaler scale_ is missing for a scaled transform")
    if mean is not None:
        _ = _statistic(mean, d, "mean_", run)
    if scale is not None:
        _ = _statistic(scale, d, "scale_", run)
    var plan = _standard_plan(model, entries, run, _words(with_mean, with_std, py_item(fields, nk[].k_numeric_mode_)))
    # A transform read mean_ / scale_ alone (the serving import: no finite scan, var_ / n_samples_seen_ neither
    # required nor tested; lane pyout-w6-L6c).
    var kept: List[Bool] = [True, True, True]
    var state = scaler_member_serving_state(fields, plan, d, run, kept)
    if member_held_type_ready():
        var keeper = _pack_views(model, fields, run, plan, state, entries, False, PythonObject(None), kept)
        # The re-pointed rows (None stays None).
        return _Held(plan^, state, keeper, False, py_item(fields, nk[].k_mean_), py_item(fields, nk[].k_scale_))
    return _Held(plan^, state, PythonObject(None), True, mean, scale)


def standard_public_partial_fit(model: PythonObject, source: PythonObject, weight_source: PythonObject,
    run: PythonObject) raises -> PythonObject:
    """partial_fit of the public StandardScaler `model` on its route context `run`: on an unfitted scaler this is
    fit; else the door's checks in its order and words (`scaler_partial_fit` at f2ed0dbf1e: the batch admission,
    then the fitted counts and rows it read), then the member's PARTIAL_FIT on a NEW state holding the rows the
    door read (`scaler_member_partial_state`), whose merged rows are published as NEW arrays, as the door's
    `_copy_row`s were: an array published before keeps its words and its read-only flag (round 2, R2-PREP; the held
    state had been merged in place since 2010e41f4c)."""
    var fields = py_fields(model)
    if not _fitted(fields):
        return standard_public_fit(model, source, weight_source, run, PythonObject(None), False)
    _ = _mode(fields, run)
    var nk = scaler_keys()
    if (_bool(py_item(fields, nk[].k_with_mean), run) != _bool(py_item(fields, nk[].k_with_mean_), run)
            or _bool(py_item(fields, nk[].k_with_std), run) != _bool(py_item(fields, nk[].k_with_std_), run)):
        raise Error("StandardScaler partial_fit: with_mean / with_std changed since the first batch")
    var with_mean = _bool(py_item(fields, nk[].k_with_mean_), run)
    var with_std = _bool(py_item(fields, nk[].k_with_std_), run)
    var mode = scaler_answered_mode(py_item(fields, nk[].k_numeric_mode_), builtin_types())
    scaler_host_refuse(Bool(py=py_get(run, nk[].k_scaler_explicit_host, False)), scaler_mode_code(String(mode)),
                       "HostStandardScaler runs identical only on the host")  # RUN
    var entries = scaler_fit_entries(model, mode, run)
    # The batch's admission (the door's `scaler_fit_input`, before it read any fitted field).
    var batch = scaler_fit_input(source, weight_source, run, PythonObject(None))
    var x = batch.x
    var weight = batch.weight
    # UNPACK the fitted state as the door read it: n_features_in_, the counts (`_seen_view`), mean_ and var_
    # (`_statistic`, borrowed, alive to the end of the import), in its order and words.
    var d = _features(fields)
    var seen_value = py_item(fields, nk[].k_n_samples_seen_)
    var seen = scaler_seen_view(seen_value, d, run)
    var scalar: List[Float64] = [seen.scalar, 1.0 if seen.integral else 0.0]
    var old_mean = PythonObject(None)
    var old_var = PythonObject(None)
    var rows: List[Int] = [0, 0, 0]
    if py_item(fields, nk[].k_mean_) is not None:
        old_mean = _statistic(py_item(fields, nk[].k_mean_), d, "mean_", run)
        rows[0] = Int(py=classical_address(old_mean))
        if not with_mean and not with_std:
            # the batch publishes no mean_ to merge with (the door's admission of None, then its words)
            classical_admit_value(PythonObject(None), run)
            raise Error("StandardScaler mean_ must remain a finite contiguous Float32 feature vector")
        if py_item(fields, nk[].k_var_) is not None:
            old_var = _statistic(py_item(fields, nk[].k_var_), d, "var_", run)
            rows[1] = Int(py=classical_address(old_var))
    var kept = rows[0] != 0
    var plan = _standard_step_plan(model, entries, run, with_mean, with_std, mode)
    var state = scaler_member_partial_state(plan, d, rows, 0)
    _ = old_mean
    _ = old_var
    var call = member_call_of(plan, state)
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), batch.n, batch.d)
        if batch.weighted:
            call.weights = MemberMatrix(Int(py=classical_address(weight)), batch.n, 1)
        if seen.source == SCALER_SEEN_SOURCE_SCALAR:
            call.y = MemberMatrix(Int(scalar.unsafe_ptr()), 1, 2, MEMBER_F64)
        elif seen.source == SCALER_SEEN_SOURCE_I64:
            call.y = MemberMatrix(seen.row, 1, d, MEMBER_I64)
        else:
            call.y = MemberMatrix(seen.row, 1, d)
        call.flags = MEMBER_SEEN_GIVEN
        # RUN: the batch fit, the width refusal and the merge into the new state.
        _run(plan, call, MEMBER_OP_PARTIAL_FIT)
    except error:
        member_free(plan, call)
        raise error^
    _ = x
    _ = weight
    _ = seen_value
    _ = scalar^
    # PACK, the door's order: mean_ (a merge that kept it), var_ and scale_ (with with_std), n_samples_seen_.
    if not member_held_type_ready():
        try:
            scaler_member_pack(model, fields, run, PythonObject(None), plan, state)
        finally:
            member_free(plan, call)
        return model
    var published: List[Bool] = [kept, kept and with_std, kept and with_std]
    var keeper = _pack_views(model, fields, run, plan, state, entries, False, PythonObject(None), published)
    var export = MemberCall(plan.route, state)
    export.block = MEMBER_BLOCK_SCALARS
    export.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, export)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=export.dst.data)
    var kind = Int(scalars[1])
    var count = scalars[2]
    py_setitem(fields, nk[].k_n_samples_seen_, scaler_member_seen(plan, export, kind, count, d, run))
    _ = keeper
    return model


def standard_public_transform(model: PythonObject, source: PythonObject, inverse: Bool, copy_option: PythonObject,
    run: PythonObject, input_cache: PythonObject) raises -> PythonObject:
    """transform / inverse_transform of the public StandardScaler `model` on its route context `run` (`copy_option`
    None: the `copy` field, as the door)."""
    var fields = py_fields(model)
    var nk = scaler_keys()
    var copy = _bool(py_item(fields, nk[].k_copy) if copy_option is None else copy_option, run)
    if not _fitted(fields):
        _ = classical_not_fitted_class(run)
        raise Error("NotFittedError: StandardScaler is not fitted")
    var entries = scaler_entries(model, py_item(fields, nk[].k_numeric_mode_), run)
    var snapshot = scaler_operation_input(source, run, input_cache)
    var captured = snapshot.downcast_value_ptr[ScalerInputSnapshot]()
    var values = captured[].values
    var n = captured[].metadata.source.rows
    var d = captured[].metadata.source.cols
    var fitted_d = _features(fields)
    scaler_check_features(fitted_d, d, "StandardScaler input feature count differs from fit")  # RUN
    var held = _held(model, fields, entries, run, fitted_d)
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of `_held`'s result (lane SHR-B): no third copy; `held.plan` is not read after
    var state = held.state
    var keeper = held.keeper
    var loose = held.loose
    var output = PythonObject(None)
    try:
        # The door's unfilled output (fb12-rows: every exit writes it in full or raises). Allocated inside the try
        # (wave 7 round 3, R3-PREP; THE SAFETY RULES 4): a loose state is freed when the allocation raises.
        output = classical_wrap_layout(native_array_unfilled(String("f"), n * d),
                                       NativeArrayLayout(native_matrix_shape(n, d), 4), "<f4",
                                       py_item(run, nk[].k_output_context))
        var call = member_call_of(plan, state)
        call.x = MemberMatrix(Int(py=classical_address(values)), n, d)
        call.dst = MemberMatrix(Int(py=classical_address(output)), n, d)
        # RUN: the member's statistic refusals, kernel, NaN fill and restore, overflow refusal.
        try:
            _run(plan, call, MEMBER_OP_INVERSE_TRANSFORM if inverse else MEMBER_OP_TRANSFORM)
        except error:
            # Failure path only (round 2, R2-PREP; as MinMaxScaler's adapter). The door froze mean_ / scale_ as soon
            # as their derived rows were valid, BEFORE its kernel ran (old scaler_lifecycle_native_door.mojo
            # `scaler_transform`: the registry put, then `scaler_transform_core`), so its overflow refusal (raised
            # only on valid rows) left both read-only; the statistic refusals did not.
            if "overflowed in Float32" in String(error):
                _rows_read_only(held.mean, held.scale, True)
            raise error^
        _ = values
        _ = output
        # The member built (or holds) the derived rows of mean_ / scale_: the door made both read-only here.
        _rows_read_only(held.mean, held.scale, True)
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = entries
    return _write_back(source, values, output, copy, run, snapshot)
