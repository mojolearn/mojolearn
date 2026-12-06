# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Scaler family (StandardScaler, MinMaxScaler):
its place in `bindings/member_boundary_door.mojo` (recipe: MEMBER-ABI-V2.md;
RUN: core/scaler_member.mojo). Kind 0 is StandardScaler, kind 1
MinMaxScaler (`_mojolearn_member = (34, kind)` on each class).

  * `scaler_member_admit` (UNPACK, once per member): the estimator's own
    parameter checks and mode (the fit doors' words), the image entries the
    fit door selects (`scaler_fit_entries`, `_minmax_entries`) and the typed
    calls its route holds (`scaler_door_calls`: the scaler kernel entry, the
    x_prep transport entry, the direct answer), turned into the member's
    `DeviceRoute`; the six parameter words of the member file.
  * `scaler_member_pack` (PACK): the fitted attributes through the fit doors'
    own publications (`scaler_standard_publish`, `minmax_fit_publish`).
  * `scaler_member_state` (UNPACK): a member state from a fitted estimator.
    A StandardScaler whose n_samples_seen_ is a per-feature row (a fit over
    NaN columns, weights or a partial_fit merge) imports it as the SEEN
    (float32) or COUNTS (int64) block (lane pyout-w4c-L6; the door's
    `_seen_view` admission, moved here as `scaler_seen_view`).
  * `scaler_member_partial_state` (UNPACK): partial_fit's new state from the
    rows the old door's partial_fit read (round 2, R2-PREP).
  * `scaler_member_seen` (PACK): a state's n_samples_seen_ as the door
    published it.

SERIAL BY NATURE: one member's admission or publication (a few record reads
and two or three block copies); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.admitted_input_unpack import admit_x
from bindings.classical_arrays_door import classical_address
from bindings.member_owner_unpack import MemberOwner, member_host_only
from bindings.py_balanced import py_call, py_get, py_item, py_type
from bindings.scaler_keys_unpack import scaler_keys
from bindings.scaler_door_unpack import (
    _bool as scaler_bool, scaler_fit_entries, scaler_door_calls, scaler_standard_publish_seen, scaler_answered_mode,
    _copy_row,
)
from bindings.scaler_native_run import scaler_seen_source
from core.scaler_lifecycle_run import ScalerSeenView, SCALER_SEEN_SOURCE_SCALAR, SCALER_SEEN_SOURCE_I64
from bindings.classical_arrays_door import classical_is_array, classical_typed, classical_c_order
from bindings.classical_pandas_door import classical_admit_value
from bindings.py_scalars import builtin_types
from bindings.minmax_configuration_unpack import (
    _configuration as minmax_configuration, _minmax_entries as minmax_entries, minmax_fit_publish,
)
from core.device_route import DeviceRoute
from core.entry_table import entry_ref_mode, entry_ref_vendor
from core.member_route_rows import scaler_route_row
from core.hostptr import f32_ptr
from core.scaler_core import SCALER_SEEN_INT, SCALER_SEEN_FLOAT, SCALER_SEEN_INT_ROW, SCALER_SEEN_FLOAT_ROW
from core.scaler_member import (
    SCALER_KIND_STANDARD, SCALER_BLOCK_STATS, SCALER_BLOCK_SEEN, SCALER_BLOCK_COUNTS,
)
from core.prep_entry_table import PrepEntryKey, prep_store_ref
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE, MEMBER_F64, MEMBER_I64,
)


def _standard_mode(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    """StandardScaler.fit's mode word (the door's admission, in its words)."""
    var nk = scaler_keys()
    var mode = py_item(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    return scaler_answered_mode(mode, builtin_types())


def scaler_member_route(model: PythonObject, entries: PythonObject, context: PythonObject) raises -> DeviceRoute:
    """UNPACK: the member's `DeviceRoute` of the image selection `entries` (the calls the estimator's route holds:
    the scaler kernel entry, the x_prep transport entry, the direct answer, the GPU image's member store). Shared
    by `scaler_member_admit` and the public MinMaxScaler adapter (providers/python/scaler_minmax_public_door.mojo)."""
    var calls = scaler_door_calls(model, entries, context)
    if not calls.has_table:
        raise Error("ImportError: mojolearn: this scaler image publishes no scaler kernel table entry")
    var vendor = entry_ref_vendor(calls.table.scaler)
    var mode = entry_ref_mode(calls.table.scaler)
    # Lane vdf-scope-neural2: the GPU image's preprocessing member store
    # (core/prep_entry_table.mojo `prep_store_ref`), resolved once here; an
    # image without one (the host image) answers no row index.
    var store = calls.table.xprep  # a placeholder ref when there is no store (`has_store` False: never read)
    var has_store = False
    if vendor > 0:
        try:
            store = prep_store_ref(PrepEntryKey(mode, vendor))
            has_store = True
        except:
            pass
    # The family's one route row (core/member_route_rows.mojo; the C library's too, lane CAPI-DEVICES).
    return scaler_route_row(mode, vendor, calls.table.scaler, calls.table.xprep, calls.table.use_direct, store,
                            has_store)


def scaler_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator."""
    var nk = scaler_keys()
    # A host scaler class, by its context or (lane mf-iterimp3b) by its own host-only word: its plan is the
    # public class's (bindings/mojolearn/_native_msel_more.py `_connect_host_members`), whose context binds the
    # device route, so the word is read first; the refusal is the one a host scaler always had.
    if member_host_only(model) or Bool(py=py_get(context, nk[].k_scaler_explicit_host, False)):
        raise Error("TypeError: mojolearn: a host scaler class does not run as a member")
    var words = List[Float64](length=6, fill=0.0)
    words[0] = Float64(kind)
    var mode = PythonObject(None)
    var entries = PythonObject(None)
    if kind == SCALER_KIND_STANDARD:
        _ = scaler_bool(py_item(fields, nk[].k_copy), context)
        words[1] = 1.0 if scaler_bool(py_item(fields, nk[].k_with_mean), context) else 0.0
        words[2] = 1.0 if scaler_bool(py_item(fields, nk[].k_with_std), context) else 0.0
        mode = _standard_mode(fields, context)
        entries = scaler_fit_entries(model, mode, context)
    elif kind == 1:
        var configuration = minmax_configuration(fields, context)
        mode = configuration[0]
        words[1] = 1.0 if Bool(py=configuration[4]) else 0.0
        words[3] = Float64(py=configuration[1])
        words[4] = Float64(py=configuration[2])
        entries = minmax_entries(model, mode, context)
        if py_get(entries, "minmax_fit") is None:
            raise Error("ImportError: mojolearn: MinMaxScaler training requires the preprocessing binding's minmax_fit")
    else:
        raise Error("ValueError: mojolearn: unknown scaler member kind " + String(kind))
    words[5] = 1.0 if String(mode) == "identical" else 0.0
    var route = scaler_member_route(model, entries, context)
    owner.plan.route = route
    owner.plan.params = words^
    # The image entries the fit door selected pin the images for the member's life.
    owner.pins = Python.tuple(entries, mode)
    return True


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def scaler_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model` with
    the fit doors' own publications (the same names, Arrays and seen word)."""
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var d = Int(scalars[0])
    var mode = PythonObject("identical") if plan.params[5] != 0.0 else PythonObject("fast")
    if plan.kind == SCALER_KIND_STANDARD:
        var kind = Int(scalars[1])
        var scalar = scalars[2]
        var seen = scaler_member_seen(plan, call, kind, scalar, d, context)
        var stats = _export(plan, call, SCALER_BLOCK_STATS)
        # The rows are copied out of the state's block (`_copy_row`), as the fit door's publication copied them.
        scaler_standard_publish_seen(fields, f32_ptr(stats.data), d, plan.params[1] != 0.0, plan.params[2] != 0.0,
                                     mode, seen, context)
        return
    var n = Int(scalars[1])
    var view = _export(plan, call, SCALER_BLOCK_STATS)
    var rows = List[Float32](length=5 * d, fill=0.0)
    unsafe_memcpy(dest=rows.unsafe_ptr(), src=f32_ptr(view.data), count=5 * d)
    var configuration = Python.tuple(mode, plan.params[3], plan.params[4], True, plan.params[1] != 0.0)
    minmax_fit_publish(fields, rows, n, d, configuration, context)


def scaler_member_seen(plan: MemberPlan, mut call: MemberCall, kind: Int, scalar: Float64, d: Int,
    context: PythonObject) raises -> PythonObject:
    """PACK: a StandardScaler state's n_samples_seen_ (seen kind `kind`, scalar word `scalar`) as the doors
    published it: a native int or float, or a NEW per-feature row (float32 weights, `_copy_row`; int64 counts, a
    "<i8" Array of the COUNTS block). One copy of d words for a row, as the doors made."""
    if kind == SCALER_SEEN_INT:
        return PythonObject(Int(scalar))
    if kind == SCALER_SEEN_FLOAT:
        return PythonObject(scalar)
    if kind == SCALER_SEEN_FLOAT_ROW:
        var weights = _export(plan, call, SCALER_BLOCK_SEEN)
        return _copy_row(f32_ptr(weights.data), d, context)
    var counts = _export(plan, call, SCALER_BLOCK_COUNTS)
    var nk = scaler_keys()
    var seen = classical_typed(Python.tuple(d), "<i8", py_item(context, nk[].k_output_context))
    unsafe_memcpy(dest=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(seen))),
                  src=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=counts.data), count=d)
    _ = seen  # keep the Python object alive through the copy above
    return seen


def scaler_seen_view(value: PythonObject, d: Int, context: PythonObject) raises -> ScalerSeenView:
    """UNPACK the fitted n_samples_seen_ (a native int or float, or a
    per-feature int64 / float32 row, borrowed) with its refusals. Moved
    unchanged from bindings/scaler_lifecycle_native_door.mojo `_seen_view`
    (lane pyout-w4c-L6: its partial_fit is the public adapter now)."""
    classical_admit_value(value,context)
    var bt = builtin_types()
    if py_type(value) is bt[].t_int:
        return ScalerSeenView(SCALER_SEEN_SOURCE_SCALAR, Float64(py=value), Int64(py=value), True, 0)
    if py_type(value) is bt[].t_float:
        return ScalerSeenView(SCALER_SEEN_SOURCE_SCALAR, Float64(py=value), Int64(0), False, 0)
    if not classical_is_array(value, context) or Int(py=value.ndim) != 1 or Int(py=value.size) != d:
        raise Error("StandardScaler n_samples_seen_ must remain a scalar or per-feature count vector")
    var source = scaler_seen_source(String(value.dtype))  # RUN: the row's kind and its refusal
    return ScalerSeenView(source, 0, Int64(0), False, Int(py=classical_address(value)))


def _row(fields: PythonObject, name: String, d: Int, mut stats: List[Float32], offset: Int,
    context: PythonObject) raises:
    """Copy the fitted row `name` (None: left zero) into `stats` at `offset`."""
    var source = py_get(fields, name)
    if source is None:
        return
    var words = admit_x(source, 1, name, context)
    if Int(py=words.size) != d:
        raise Error("ValueError: the fitted " + name + " and n_features_in_ differ in length")
    unsafe_memcpy(dest=stats.unsafe_ptr() + offset, src=f32_ptr(Int(py=classical_address(words))), count=d)
    _ = words


def _row_raw(fields: PythonObject, name: String, d: Int, mut stats: List[Float32], offset: Int,
    context: PythonObject) raises -> Bool:
    """Copy the fitted row `name` into `stats` at `offset` as it is, no finite scan, when it is an exact float32 1-D
    C-order Array of d words (what the door's `_statistic` admits); else leave it zero and answer False."""
    var source = py_get(fields, name)
    if source is None or not classical_is_array(source, context):
        return False
    if (String(source.dtype) != "<f4" or Int(py=source.ndim) != 1 or Int(py=source.size) != d
            or not classical_c_order(source, context)):
        return False
    unsafe_memcpy(dest=stats.unsafe_ptr() + offset, src=f32_ptr(Int(py=classical_address(source))), count=d)
    _ = source
    return True


def scaler_member_serving_state(fields: PythonObject, plan: MemberPlan, d: Int, context: PythonObject,
    mut kept: List[Bool]) raises -> Int:
    """The public TRANSFORM's MISS of a StandardScaler / MinMaxScaler (lane pyout-w6-L6c): only what the old
    door's transform read. The caller has run the door's `_statistic` refusals on the rows it read (StandardScaler
    mean_ / scale_ where not None, MinMaxScaler min_ / scale_), so those are copied as they are, with no finite
    scan: a non-finite row is refused by the member's transform in the door's words and at the door's point
    (core/scaler_core.mojo `scaler_transform_core`, the stage the door ran). The rows the transform never read
    (var_; data_min_, data_max_, data_range_) are copied when they are exact float32 vectors of d words, else left
    zero; `kept[k]` says which rows (in the stats block's order) hold the field's words, so the caller re-points
    only those. n_samples_seen_ is not read (0). Partial fits import with `scaler_member_partial_state`."""
    var standard = plan.kind == SCALER_KIND_STANDARD
    var stats = List[Float32](length=(3 if standard else 5) * d, fill=0.0)
    kept = List[Bool]()
    var scalars = List[Float64]()
    if standard:
        scalars = [Float64(d), Float64(SCALER_SEEN_INT), 0.0]
        var names: List[String] = ["mean_", "var_", "scale_"]
        for index in range(3):  # small-loop(stats: the three fitted rows, once per import)
            kept.append(_row_raw(fields, names[index], d, stats, index * d, context))
    else:
        scalars = [Float64(d), 0.0]
        var names: List[String] = ["data_min_", "data_max_", "data_range_", "scale_", "min_"]
        for index in range(5):  # small-loop(stats: the five fitted MinMax rows, once per import)
            kept.append(_row_raw(fields, names[index], d, stats, index * d, context))
    var call = member_new(plan)
    try:
        call.block = SCALER_BLOCK_STATS
        call.x = MemberMatrix(Int(stats.unsafe_ptr()), 1, len(stats))
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(stats)
    _ = len(scalars)
    return call.state


def scaler_member_partial_state(plan: MemberPlan, d: Int, rows: List[Int], seen: Int) raises -> Int:
    """THE PARTIAL_FIT STATE (round 2, R2-PREP): a NEW member state holding only what the old door's partial_fit read
    of the fitted estimator, so the merge publishes new arrays as the door did (bindings/scaler_lifecycle_native_door
    `scaler_partial_fit`, bindings/minmax_native_door `minmax_partial_fit` at f2ed0dbf1e: five or three `_copy_row`
    arrays) and the arrays published before it keep their words. `rows[k]`: the address of the d float32 words of
    stats row k the caller's `_statistic` admitted (StandardScaler mean_ / var_, MinMaxScaler data_min_ /
    data_max_), copied as they are with no finite scan (the door merged NaN rows of never-seen features), or 0 (left
    zero: the merge rewrites it, or the door did not read it). `seen`: MinMaxScaler's n_samples_seen_ (the merge adds
    the batch's rows); StandardScaler's counts are handed to the partial fit itself (MEMBER_SEEN_GIVEN), so its state
    imports an integer count of 0. One copy of the rows read, the door's own count of copies."""
    var standard = plan.kind == SCALER_KIND_STANDARD
    var stats = List[Float32](length=(3 if standard else 5) * d, fill=0.0)
    for k in range(len(rows)):  # small-loop(stats: the two fitted rows the old partial_fit read)
        if rows[k] != 0:
            unsafe_memcpy(dest=stats.unsafe_ptr() + k * d, src=f32_ptr(rows[k]), count=d)
    var scalars: List[Float64] = [Float64(d), Float64(SCALER_SEEN_INT), 0.0]
    if not standard:
        scalars = [Float64(d), Float64(seen)]
    var call = member_new(plan)
    try:
        call.block = SCALER_BLOCK_STATS
        call.x = MemberMatrix(Int(stats.unsafe_ptr()), 1, len(stats))
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(stats)
    _ = len(scalars)
    return call.state


def scaler_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`.
    The caller frees it (`member_free`)."""
    var d_source = py_get(fields, "n_features_in_")
    var seen_source = py_get(fields, "n_samples_seen_")
    if d_source is None or seen_source is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var d = Int(py=d_source)
    var standard = plan.kind == SCALER_KIND_STANDARD
    var stats = List[Float32](length=(3 if standard else 5) * d, fill=0.0)
    var scalars = List[Float64]()
    var seen_row = MemberMatrix()
    var seen_block = SCALER_BLOCK_SEEN
    if standard:
        # The door's `_seen_view` admission and refusals; a row is imported in place from the borrowed field.
        var seen = scaler_seen_view(seen_source, d, context)
        var kind = SCALER_SEEN_INT if seen.integral else SCALER_SEEN_FLOAT
        if seen.source == SCALER_SEEN_SOURCE_I64:
            kind = SCALER_SEEN_INT_ROW
            seen_block = SCALER_BLOCK_COUNTS
            seen_row = MemberMatrix(seen.row, 1, d, MEMBER_I64)
        elif seen.source != SCALER_SEEN_SOURCE_SCALAR:
            kind = SCALER_SEEN_FLOAT_ROW
            seen_row = MemberMatrix(seen.row, 1, d)
        scalars = [Float64(d), Float64(kind), seen.scalar]
        _row(fields, "mean_", d, stats, 0, context)
        _row(fields, "var_", d, stats, d, context)
        _row(fields, "scale_", d, stats, 2 * d, context)
    else:
        scalars = [Float64(d), Float64(Int(py=seen_source))]
        var names: List[String] = ["data_min_", "data_max_", "data_range_", "scale_", "min_"]
        for index in range(5):  # driver-loop: the five fitted MinMax rows
            if py_get(fields, names[index]) is None:
                raise Error("NotFittedError: this member is not fitted yet")
            _row(fields, names[index], d, stats, index * d, context)
    var call = member_new(plan)
    try:
        call.block = SCALER_BLOCK_STATS
        call.x = MemberMatrix(Int(stats.unsafe_ptr()), 1, len(stats))
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if seen_row.rows > 0:
            call.block = seen_block
            call.x = seen_row
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(stats)
    _ = len(scalars)
    _ = seen_source  # the borrowed per-feature row lives past its import
    return call.state
