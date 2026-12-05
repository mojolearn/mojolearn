# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Pls family (PLSRegression, PLSCanonical, CCA):
the family's place in `bindings/member_boundary_door.mojo` (recipe:
MEMBER-ABI-V2.md; RUN: core/pls_member.mojo). Kind 0 PLSRegression,
1 PLSCanonical, 2 CCA (`_mojolearn_member = (MEMBER_FAMILY_PLS, kind)` on
each class). `context` is the PLS owner's context (the one its own door
receives).

  * `pls_member_admit` (UNPACK, once per member): the estimator's own
    settings snapshot and refusals (`_pls_settings`, `pls_algorithm_check`),
    its x_decomp entries through its device route (`decomp_entries_routed`),
    the kit words of that image in the route (`entry`, `flags`), on a GPU
    image its device pool as the scope transport (`route.fifth` with
    SEQ_ROUTE_STORE, the XDecomp member's `_store_route`: the member then
    answers a row index and a scope, core/pls_member.mojo THE RESIDENT
    ROUTE), and the eight NEW words of core/pls_member.mojo.
  * `pls_member_pack` (PACK): the fitted fields the estimator's own fit
    writes (`pls_fit_pack`'s names, into the instance and its family state),
    from the member state's blocks, and the fitted mark.
  * `pls_member_state` (UNPACK): a member state from a fitted estimator.
  * `pls_query_state` (UNPACK): a public query's hold-miss state, the
    fields that query reads (and the others when they can be held).

SERIAL BY NATURE: one member's admission or publication (record reads and
one copy per fitted block); a caller runs its members in parallel.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from std.memory import unsafe_memcpy
from bindings.admitted_input_unpack import admit_f32
from bindings.classical_arrays_door import classical_address, classical_wrap_layout
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view, member_held_object_extra,
)
from bindings.member_view_array_pack import member_view_array
from bindings.native_array_storage_door import native_array_unfilled
from core.array_metadata import ArrayMetadata
from core.member_families import MEMBER_FAMILY_PLS
from core.member_notices import member_notices_take, MEMBER_NOTICE_PLS_RESIDUAL, MEMBER_NOTICE_WORDS
from core.native_array_layout import NativeArrayLayout
from providers.python.array_layout_boundary_unpack import native_shape_unpack
from providers.python.array_metadata_pyapi_door import ArrayPin
from bindings.decomp_kit_native_door import (
    DecompDoor, decomp_entries_routed, decomp_kit_unpack, decomp_kit_publish, decomp_kit_out_shape, decomp_resident_freeze,
)
from bindings.member_owner_unpack import MemberOwner
from bindings.p3nc_fitted_freeze_unpack import fitted_is_freezable_any
from bindings.pls_boundary_pack import pls_fit_mark, pls_fit_warn
from bindings.pls_boundary_unpack import _pls_settings, _pls_input, pls_algorithm_check, pls_store
from bindings.pls_keys_unpack import (
    pls_keys, PLS_OPN_FIT, PLS_OPN_PREDICT, PLS_OPN_TRANSFORM, PLS_OPN_INVERSE_TRANSFORM,
)
from bindings.py_balanced import py_get, py_item, py_call, py_setitem
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_X_UNTESTED,
    MEMBER_PAIRED, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_F64,
)
from providers.python.classical_family_admission_pyapi_unpack import classical_family_admit
from providers.python.member_xdecomp_boundary_door import _store_route as xdecomp_store_route
from x_decomp.pls_member import PLS_IMPORT_QUERY

# The family blocks `MEMBER_BLOCK_FAMILY + j` (x_decomp/pls_member.mojo) that
# are public fields, by j; j 11 (the iteration counts) is `n_iter_`.
comptime _FAMILY_FIELD_COUNT = 11


def _family_field(j: Int) -> String:
    if j == 0:
        return "_x_mean"
    if j == 1:
        return "_x_std"
    if j == 2:
        return "_y_std"
    if j == 3:
        return "x_weights_"
    if j == 4:
        return "y_weights_"
    if j == 5:
        return "x_loadings_"
    if j == 6:
        return "y_loadings_"
    if j == 7:
        return "x_rotations_"
    if j == 8:
        return "y_rotations_"
    if j == 9:
        return "_x_scores"
    return "_y_scores"


def _pls_route(entries: PythonObject) raises -> DeviceRoute:
    """The member route of the estimator's x_decomp entries (once per member
    or per held plan): the kit words of that image, and on a GPU image its
    device pool as the scope transport (module note)."""
    var kit = decomp_kit_unpack(entries)
    var route = DeviceRoute(DEVICE_CPU)
    var key = py_get(entries, "x_decomp_native_key")
    if key is not None:
        route.mode = Int(py=key[0])
        route.vendor = Int(py=key[1])
        route.device = DEVICE_CPU if route.vendor == 0 else DEVICE_GPU
    route.entry = kit.entry
    route.flags = (1 if kit.keyed else 0) | (2 if kit.resident else 0) | (kit.present << 2)
    var resident = kit.resident and kit.keyed
    kit.close()
    if resident:
        # The same pool the kit's operations use.
        xdecomp_store_route(entries, route)
    return route


def _pls_words(settings: PythonObject, kind: Int) raises -> List[Float64]:
    """The eight NEW words of x_decomp/pls_member.mojo from a fit's settings
    snapshot (`_pls_settings` with PLS_OPN_FIT: the class constants and the
    admitted scalars)."""
    var nk = pls_keys()
    var deflation = String(py=py_item(settings, nk[].k__deflation))
    var pmode = String(py=py_item(settings, nk[].k__pmode))
    var svd = String(py=py_get(settings, nk[].k_algorithm, PythonObject("nipals"))) == "svd"
    var words: List[Float64] = [
        Float64(kind), Float64(Int(py=py_item(settings, nk[].k_n_components))),
        Float64(Int(py=py_item(settings, nk[].k_max_iter))), 1.0 if pmode == "B" else 0.0,
        1.0 if deflation == "canonical" else 0.0, 1.0 if svd else 0.0,
        1.0 if Bool(py=py_item(settings, nk[].k_scale)) else 0.0, Float64(py=py_item(settings, nk[].k_tol)),
    ]
    return words^


def pls_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator."""
    var nk = pls_keys()
    var state = classical_family_admit(model)
    var settings = _pls_settings(model, state, PLS_OPN_FIT, PythonObject("fit"), context)
    pls_algorithm_check(settings)
    var entries = decomp_entries_routed(model, settings, py_item(settings, nk[].k_numeric_mode), context)
    owner.plan.route = _pls_route(entries)
    owner.plan.params = _pls_words(settings, kind)
    owner.pins = Python.tuple(entries, state)
    return True


def pls_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the estimator's own fit does (the same names, so its own predict,
    transform and score work on the result)."""
    var nk = pls_keys()
    var family_state = classical_family_admit(model)
    var settings = _pls_settings(model, family_state, PLS_OPN_FIT, PythonObject("fit"), context)
    var entries = decomp_entries_routed(model, settings, py_item(settings, nk[].k_numeric_mode), context)
    var door = DecompDoor(entries, py_item(context, nk[].k_output_context))
    var kit = decomp_kit_unpack(entries)
    try:
        var call = MemberCall(plan.route, state)
        call.block = MEMBER_BLOCK_SCALARS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        var p = Int(scalars[1])
        var q = Int(scalars[2])
        call.block = MEMBER_BLOCK_COEF
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        pls_store(fields, family_state, "coef_",
            decomp_kit_publish(door, kit, kit.borrow(call.dst.data, call.dst.rows, call.dst.cols)))
        call.block = MEMBER_BLOCK_INTERCEPT
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var y_mean = decomp_kit_out_shape(door, kit, kit.borrow(call.dst.data, 1, q), Python.tuple(q))
        pls_store(fields, family_state, "intercept_", y_mean)
        pls_store(fields, family_state, "_y_mean",
            decomp_kit_out_shape(door, kit, kit.borrow(call.dst.data, 1, q), Python.tuple(q)))
        for j in range(_FAMILY_FIELD_COUNT):  # driver-loop: over the fitted blocks
            call.block = MEMBER_BLOCK_FAMILY + j
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            var matrix = kit.borrow(call.dst.data, call.dst.rows, call.dst.cols)
            var value: PythonObject
            if j <= 2:
                value = decomp_kit_out_shape(door, kit, matrix, Python.tuple(call.dst.rows * call.dst.cols))
            else:
                value = decomp_kit_publish(door, kit, matrix)
            pls_store(fields, family_state, _family_field(j), value)
        call.block = MEMBER_BLOCK_FAMILY + _FAMILY_FIELD_COUNT
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var counts = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        var all_iterations = Python.list()
        for k in range(call.dst.cols):  # driver-loop: publish completed component iteration counts
            _ = py_call(all_iterations.append, PythonObject(Int(counts[k])))
        pls_store(fields, family_state, "n_iter_", all_iterations)
        pls_store(fields, family_state, "n_features_in_", PythonObject(p))
        pls_store(fields, family_state, "numeric_mode_", py_item(settings, nk[].k_numeric_mode))
        # The member's y is a (rows, targets) view: one target predicts 1-D.
        pls_store(fields, family_state, "_predict_1d", PythonObject(q == 1))
        if Bool(py=py_item(settings, nk[].k__pls_regression)):
            pls_store(fields, family_state, "x_scores_", py_item(fields, PythonObject("_x_scores")))
            pls_store(fields, family_state, "y_scores_", py_item(fields, PythonObject("_y_scores")))
        pls_fit_mark(family_state, PythonObject(None))
    finally:
        kit.close()
        door.keep_alive()


def _import_field(mut call: MemberCall, plan: MemberPlan, fields: PythonObject, name: String, block: Int,
    context: PythonObject, required: Bool) raises:
    var source = py_get(fields, name)
    if source is None:
        if required:
            raise Error("NotFittedError: this member is not fitted yet (" + name + ")")
        return
    var admitted = admit_f32(source, -1, name, context, finite=False)
    call.block = block
    var two_d = Int(py=admitted.array.ndim) == 2
    call.x = MemberMatrix(admitted.address, admitted.rows if two_d else 1,
        admitted.cols if two_d else admitted.rows * admitted.cols)
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = admitted^


def pls_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`.
    The caller frees it (`member_free`)."""
    var coef = py_get(fields, "coef_")
    if coef is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var call = member_new(plan)
    try:
        _import_field(call, plan, fields, "coef_", MEMBER_BLOCK_COEF, context, True)
        _import_field(call, plan, fields, "_y_mean", MEMBER_BLOCK_INTERCEPT, context, True)
        for j in range(_FAMILY_FIELD_COUNT):  # driver-loop: over the fitted blocks
            _import_field(call, plan, fields, _family_field(j), MEMBER_BLOCK_FAMILY + j, context, j < 2)
        var p = Int(py=fields["n_features_in_"])
        var rotations = py_get(fields, "x_rotations_")
        var components = 0 if rotations is None else Int(py=rotations.shape[1])
        var q = Int(py=py_get(fields, "_y_mean").size)
        var scalars: List[Float64] = [Float64(components), Float64(p), Float64(q), 0.0]
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 4, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        _ = len(scalars)
    except error:
        member_free(plan, call)
        raise error
    return call.state


def _pls_query_admit(fields: PythonObject, name: String, ndim: Int, required: Bool, context: PythonObject,
    mut pin: ArrayPin, mut address: Int, mut rows: Int, mut cols: Int) raises -> Bool:
    """One fitted operand of a query import. `required` (the query reads it): the old door's read, in its words
    (f2ed0dbf1e bindings/pls_boundary_unpack.mojo `_fitted_row` / `_fitted_matrix`): `fields[name]` (absent: its
    KeyError), then `_pls_input` of rank `ndim` (its rank, dtype and finite refusals). Not required: False when
    absent or not admissible (nothing refused). `address` / `rows` / `cols`: the admitted words (a vector as one
    row), alive while `pin` is."""
    if required:
        var source = fields[PythonObject(name)]
        var admitted = _pls_input(source, name, context, pin, ndim)
        address = admitted.source.addr
        rows = 1 if len(admitted.shape) == 1 else admitted.shape[0]
        cols = admitted.shape[0] if len(admitted.shape) == 1 else admitted.shape[1]
        return True
    var value = py_get(fields, name)
    if value is None:
        return False
    try:
        var admitted = _pls_input(value, name, context, pin, ndim)
        address = admitted.source.addr
        rows = 1 if len(admitted.shape) == 1 else admitted.shape[0]
        cols = admitted.shape[0] if len(admitted.shape) == 1 else admitted.shape[1]
        return True
    except:
        return False


def pls_query_state(fields: PythonObject, context: PythonObject, plan: MemberPlan, operation: Int,
    paired: Bool) raises -> Int:
    """UNPACK of a public query's hold miss (wave 6 lane ANC; the caller is `_pls_hold`; a raise frees the state
    here). A new member state (PLS_IMPORT_QUERY) holding the fields this query reads, read as the old door read
    them per call, in its order and words (`_pls_reads`, `_pls_query_admit`), then every other compared field that
    is present, admissible and of the fitted size (held so that a query of another kind is served by the same
    state; nothing refused for those; one that is not is not held: its block exports empty, `_pls_pack_views`
    neither re-points nor keys it, and the query that reads it imports once, then, in the old words). Before, one
    import required coef_, `_y_mean`, `_x_mean`, `_x_std` and n_features_in_ for every query (a transform refused
    an absent coef_, a predict an absent `_x_std`), refused any present field it could not admit whether the query
    read it or not, read x_rotations_.shape, and admitted the fields it read with no finite or rank test
    (`admit_f32(..., finite=False)`) where the old door's `_pls_input` refused a NaN ("<name>: input must be
    finite; NaN/inf are unsupported") or a wrong rank (the table of lane ANB called that SAME: it was not).
    The width words: p the X mean's,
    q the target mean's when held (else 0: no query of this state reads it), the components x_rotations_'s
    (else 0; the adapter reads the block's own width)."""
    var reads = _pls_reads(operation, paired)
    var held = List[Bool](length=_VIEW_COUNT + 2, fill=False)
    var call = member_new(plan)
    var p = 0
    var q = 0
    var components = 0
    try:
        for i in range(len(reads)):  # small-loop(the query's fitted operands, in the old door's order)
            var j = reads[i]
            var pin = ArrayPin()
            var address = 0
            var rows = 0
            var cols = 0
            _ = _pls_query_admit(fields, _block_field(j), 1 if (j >= 1 and j <= 4) else 2, True, context, pin,
                address, rows, cols)
            _pls_query_import(plan, call, _block_name(j), address, rows, cols)
            _ = pin^  # the admitted words outlive the member's copy above
            held[j] = True
            if j == _KEY_BLOCK:
                p = rows * cols
            elif j == 1:
                q = rows * cols
            elif j == 9:
                components = cols
        # the other compared fields, when they can be held: `_y_mean` first (it sizes coef_ and `_y_std`)
        var others: List[Int] = [1, 0, 3, 4, 7, 8, 9, 10]
        for i in range(len(others)):  # small-loop(the eight other compared fields)
            var j = others[i]
            if held[j]:
                continue
            var pin = ArrayPin()
            var address = 0
            var rows = 0
            var cols = 0
            if not _pls_query_admit(fields, _block_field(j), 1 if (j >= 1 and j <= 4) else 2, False, context, pin,
                    address, rows, cols):
                continue
            var fits = True
            if j == 1:
                fits = rows * cols >= 1
            elif j == 0:
                fits = q >= 1 and rows == q and cols == p
            elif j == 3:
                fits = rows * cols == p
            elif j == 4:
                fits = q >= 1 and rows * cols == q
            if not fits:
                continue
            _pls_query_import(plan, call, _block_name(j), address, rows, cols)
            _ = pin^  # the admitted words outlive the member's copy above
            held[j] = True
            if j == 1:
                q = rows * cols
            elif j == 9:
                components = cols
        var scalars: List[Float64] = [Float64(components), Float64(p), Float64(q), 0.0]
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 4, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE | PLS_IMPORT_QUERY
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        _ = len(scalars)
    except error:
        member_free(plan, call)
        raise error
    return call.state


def _pls_query_import(plan: MemberPlan, mut call: MemberCall, block: Int, address: Int, rows: Int,
    cols: Int) raises:
    """One admitted operand copied into the state (the member copies the words in this call)."""
    call.block = block
    call.x = MemberMatrix(address, rows, cols)
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)


# ---------------------------------------------------------------- the public door (THE VIEW HOLD)
# (lane typed-core-L2, wave 4e.) PLSRegression, PLSCanonical and CCA's public
# fit, fit_transform, predict, transform, inverse_transform (and score's
# predict) are adapter only over this member, held from fit to query by THE
# VIEW HOLD (bindings/member_held_view_door.mojo): the fitted arrays are views
# of the state's blocks (no copy at fit: the member keeps each block once, as
# the old PACK published each once), a query compares the nine field
# addresses it reads and runs the held state with the GIL released. UNPACK
# (`pls_public_unpack`) is unchanged: same refusals, same order. Same kit
# operations in the same order, same words: x_decomp/pls_member.mojo moved
# the door's forms in (wave 4d).
# Old door code deleted (recoverable at e13dbe5553): bindings/pls_native_door.mojo
# `_pls_fit` and the query half of `pls_operation`; bindings/pls_boundary_unpack.mojo
# `pls_fit_unpack`, `pls_transform_unpack`, `pls_inverse_unpack`,
# `pls_predict_unpack`, `PlsFitUnpacked`, `PlsOperands`, `_fitted_matrix`,
# `_fitted_row`, `_target`, `_x`, `_captured`, `_matrix`;
# bindings/pls_boundary_pack.mojo `pls_fit_pack`, `pls_pair_pack`,
# `pls_predict_pack`; the door's resident record (`door.owner`).

# plan.params past the eight NEW words: what a query reads of the fit.
comptime _P_FEATURES = 8
comptime _P_TARGETS = 9
comptime _P_COMPONENTS = 10
comptime _P_ONE_D = 11
# The member's published blocks, j: 0 coef_, 1 _y_mean (and intercept_),
# 2 .. 12 `_family_field(j - 2)`, 13 the iteration counts (n_iter_).
comptime _ALL_BLOCKS = 14
# The fields a query reads (predict, transform, inverse_transform): j of the blocks above.
comptime _VIEW_COUNT = 9
# THE KEY (wave 6 lane ANC): `_x_mean` (block j 2), the one field every query reads (f2ed0dbf1e
# bindings/pls_boundary_unpack.mojo `pls_predict_unpack` :511, `pls_transform_unpack` :477, `pls_inverse_unpack`
# :496); the other eight a query reads are the owner's EXTRAS, e 0 .. 7 (`_extra_block`), each compared only by the
# queries that read it (`_pls_extra_hit`); one the state does not hold is keyed (`_PLS_UNHELD`, 0) and never hits.
comptime _KEY_BLOCK = 2
comptime _EXTRA_COUNT = 8
comptime _PLS_UNHELD = -2


def _block_name(j: Int) -> Int:
    if j == 0:
        return MEMBER_BLOCK_COEF
    if j == 1:
        return MEMBER_BLOCK_INTERCEPT
    return MEMBER_BLOCK_FAMILY + j - 2


def _block_field(j: Int) -> String:
    if j == 0:
        return "coef_"
    if j == 1:
        return "_y_mean"
    return _family_field(j - 2)


def _view_block(k: Int) -> Int:
    """The k-th compared field's block j: coef_, _y_mean, _x_mean, _x_std,
    _y_std, x_loadings_, y_loadings_, x_rotations_, y_rotations_."""
    if k < 5:
        return k
    return k + 2


def _extra_block(e: Int) -> Int:
    """The block j of extra key `e`: coef_, _y_mean, _x_std, _y_std, x_loadings_, y_loadings_, x_rotations_,
    y_rotations_ (the compared fields but `_x_mean`, in block order)."""
    if e < 2:
        return e
    if e < 4:
        return e + 1
    return e + 3


def _extra_of(j: Int) -> Int:
    """The extra key index of compared block `j` (the inverse of `_extra_block`; never `_KEY_BLOCK`)."""
    if j < 2:
        return j
    if j < 5:
        return j - 1
    return j - 3


def _pls_extra_hit(held: MemberHeldView, fields: PythonObject, j: Int) raises -> Bool:
    """THE VIEW HOLD's check of one more field a query reads (wave 6 lane ANC): block `j`'s field is still the
    view of the held state's block (its extra key: data address and identity)."""
    var value = py_get(fields, _block_field(j))
    return member_held_object_extra(held, _extra_of(j), value, _field_address(value))


def _pls_reads(operation: Int, paired: Bool) -> List[Int]:
    """The blocks j a query reads, in the old door's order (f2ed0dbf1e bindings/pls_boundary_unpack.mojo):
    predict `_x_mean`, coef_, `_y_mean` (:511-513); transform `_x_mean`, `_x_std`, x_rotations_, then with Y
    `_y_mean`, `_y_std`, y_rotations_ (:477-483); inverse_transform x_loadings_, `_x_std`, `_x_mean`, then with Y
    y_loadings_, `_y_std`, `_y_mean` (:494-501). Once per hold miss."""
    var reads = List[Int](capacity=6)
    if operation == PLS_OPN_PREDICT:
        reads.append(2)
        reads.append(0)
        reads.append(1)
    elif operation == PLS_OPN_TRANSFORM:
        reads.append(2)
        reads.append(3)
        reads.append(9)
        if paired:
            reads.append(1)
            reads.append(4)
            reads.append(10)
    else:
        reads.append(7)
        reads.append(3)
        reads.append(2)
        if paired:
            reads.append(8)
            reads.append(4)
            reads.append(1)
    return reads^


def _field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without
    one: a miss, never a refusal here."""
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _pls_kind(fields: PythonObject) raises -> Int:
    """The member kind of the settings snapshot's class (its `_mojolearn_member`
    kind): 0 PLSRegression, 1 PLSCanonical, 2 CCA."""
    var nk = pls_keys()
    if Bool(py=py_item(fields, nk[].k__pls_regression)):
        return 0
    if Bool(py=py_item(fields, nk[].k__pls_canonical)):
        return 1
    return 2


def _pls_route_plan(model: PythonObject, entries: PythonObject, context: PythonObject,
    var words: List[Float64]) raises -> MemberPlan:
    """The member plan of the estimator's entries (its route owner): the plan
    its held state was made with (a refit resolves nothing), else resolved
    ONCE here; `words` are this NEW's."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, entries, context)
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
    else:
        plan.family = MEMBER_FAMILY_PLS
        plan.route = _pls_route(entries)
        plan.member = member_resolve_family(MEMBER_FAMILY_PLS, plan.route)
    plan.kind = Int(words[0])
    plan.params = words^
    return plan^


def _pls_export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _pls_out(context: PythonObject, rows: Int, cols: Int, one_d: Bool) raises -> Tuple[PythonObject, Int]:
    """A fresh public float32 Array of `rows` x `cols` (1-D of `rows` with
    `one_d`), as the old PACK's `decomp_kit_out_shape` made it (the output
    context, unfilled: the member writes every word), and its address."""
    var nk = pls_keys()
    var n = rows * cols
    var shape = Python.tuple(rows) if one_d else Python.tuple(rows, cols)
    var result = classical_wrap_layout(native_array_unfilled(String("f"), n),
        NativeArrayLayout(native_shape_unpack(shape), 4), "<f4", py_item(context, nk[].k_output_context))
    var address = Int(py=classical_address(result)) if n else 0
    return (result, address)



def _query_freeze(fields: PythonObject, name: String) raises:
    """THE READ-ONLY RULE of the old door (bindings/pls_boundary_unpack.mojo `_fitted_matrix` / `_fitted_row` at
    f2ed0dbf1e, through bindings/decomp_kit_native_door.mojo `decomp_door_resident_input`): on a resident GPU image a
    query freezes each fitted operand it reads, at the first query that reads it, exactly when the member uploads
    that block and keeps its device copy (x_decomp/pls_member.mojo `_block`), with the old rule
    (`decomp_resident_freeze`: the Array's `_readonly` flag, which its `__array_interface__` and `__buffer__` both
    honour, plus a read-only memoryview, exactly the old rule). The fields are the hold's views (mojolearn Arrays
    of the NumPy-free output context). Once frozen: one attribute read per operand per call (the old door read its
    resident record per operand per call).
    Audit lane AMISC (wave 6): this replaced `_freeze_view` at PACK, which froze every published block (the
    weights, scores and `intercept_` too, which no old query read and the old door never froze) at the fit, before
    any query."""
    var value = py_get(fields, name)
    if value is None or Bool(py=value._readonly):
        return
    _ = decomp_resident_freeze(value)


def _pls_pack_views(model: PythonObject, fields: PythonObject, state: PythonObject, context: PythonObject,
    entries: PythonObject, mut plan: MemberPlan, member_state: Int, fit: Bool, one_d: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `member_state` to the estimator's held owner (one
    record write, pinning the entries) and point the fitted fields at its
    blocks: on a fit every field `pls_fit_pack` published (same names, same
    order, into the snapshot and the instance state), else the nine a query
    reads. Appends the query words (features, targets, components, 1-D
    predict) to `plan`. Returns the owner."""
    var nk = pls_keys()
    var call = MemberCall(plan.route, member_state)
    var addresses = List[Int]()
    var rows = List[Int]()
    var cols = List[Int]()
    var p = 0
    var q = 0
    try:
        var s = MutPointer[Float64, MutUntrackedOrigin](
            unsafe_from_address=_pls_export(plan, call, MEMBER_BLOCK_SCALARS).data)
        p = Int(s[1])
        q = Int(s[2])
        for j in range(_ALL_BLOCKS):  # driver-loop: over the fitted blocks
            var m = _pls_export(plan, call, _block_name(j))
            addresses.append(m.data)
            rows.append(m.rows)
            cols.append(m.cols)
    except error:
        member_free(plan, call)
        raise error^
    plan.params.append(Float64(p))
    plan.params.append(Float64(q))
    plan.params.append(Float64(cols[9]))
    plan.params.append(1.0 if one_d else 0.0)
    # THE OBJECT FORM (bindings/member_held_view_door.mojo): the owner first, the views, then the keys of the
    # nine compared fields (data address and identity of each published view, the root of its base chain).
    var owner = member_held_object_keep(model, entries, context, Python.tuple(entries), plan, member_state,
        List[Float64]())
    var output = py_item(context, nk[].k_output_context)
    # The views are published writable, as the old PACK's fresh arrays were; on a resident GPU image a query
    # freezes the operands it reads when the member keeps their device copies (`_query_freeze`, as the old door).
    var published = Python.dict()
    for j in range(_ALL_BLOCKS - 1):  # driver-loop: over the published blocks
        var vector = j >= 1 and j <= 4
        var view = member_view_array(owner, addresses[j], rows[j] * cols[j] if vector else rows[j],
            0 if vector else cols[j], "<f4", output)
        py_setitem(published, _block_field(j), view)
    # THE KEY: `_x_mean`; the EXTRAS: the other eight compared fields, (`_PLS_UNHELD`, 0) for a block the state
    # does not hold (a query import that could not admit it; a fit holds every block). Wave 6 lane ANC.
    var keys = List[Int](capacity=2)
    member_held_key(keys, py_item(published, _block_field(_KEY_BLOCK)), addresses[_KEY_BLOCK])
    var extras = List[Int](capacity=2 * _EXTRA_COUNT)
    for e in range(_EXTRA_COUNT):  # small-loop(the eight other compared blocks)
        var j = _extra_block(e)
        if rows[j] * cols[j] > 0:
            member_held_key(extras, py_item(published, _block_field(j)), addresses[j])
        else:
            extras.append(_PLS_UNHELD)
            extras.append(0)
    member_held_view_identify(owner, keys, extras)
    if not fit:
        # the compared fields the state holds (wave 6 lane ANC: a field it does not hold, absent or not
        # admissible, is left as the user's fields hold it; before, an empty view was published for it)
        for k in range(_VIEW_COUNT):  # small-loop(the nine compared fields)
            var j = _view_block(k)
            if rows[j] * cols[j] > 0:
                var name = _block_field(j)
                var view = py_item(published, name)
                # The re-point keeps the replaced field's read-only flag (wave 7 leftovers; lane R2-SAVE's rule,
                # c54203e38c): an unpickled model whose resident queries froze these operands holds read-only
                # Arrays, which the old queries read as they were on every route. The same freeze as
                # `_query_freeze`; one field read per miss.
                var prior = py_get(fields, PythonObject(name))
                if fitted_is_freezable_any(prior) and Bool(py=prior._readonly):
                    _ = decomp_resident_freeze(view)
                pls_store(fields, state, name, view)
        return owner
    # The old `pls_fit_pack` order.
    var counts = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addresses[_ALL_BLOCKS - 1])
    var all_iterations = Python.list()
    for k in range(cols[_ALL_BLOCKS - 1]):  # driver-loop: publish completed component iteration counts
        _ = py_call(all_iterations.append, PythonObject(Int(counts[k])))
    pls_store(fields, state, "n_iter_", all_iterations)
    for name in ["x_weights_", "y_weights_", "x_loadings_", "y_loadings_", "x_rotations_", "y_rotations_",
                 "coef_"]:  # small-loop(fixed fitted names)
        pls_store(fields, state, name, py_item(published, name))
    # intercept_ is its OWN fresh array of the target means, as the old PACK published it
    # (`decomp_kit_out_shape(door, kit, fit.y_mean, (q,))`, a second store beside `_y_mean`'s). A view of block 1
    # (wave 4e) aliased `_y_mean`, the words predict reads: an in-place write to intercept_ changed predictions
    # (audit lane AMISC, wave 6). One copy of q words per fit, as the old PACK made.
    var means = rows[1] * cols[1]
    var intercept = _pls_out(context, means, 1, True)
    if means > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=intercept[1]),
                      src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addresses[1]), count=means)
    pls_store(fields, state, "intercept_", intercept[0])
    for name in ["_x_scores", "_y_scores", "_x_mean", "_x_std", "_y_mean", "_y_std"]:  # small-loop(fixed names)
        pls_store(fields, state, name, py_item(published, name))
    pls_store(fields, state, "n_features_in_", PythonObject(p))
    pls_store(fields, state, "_predict_1d", PythonObject(one_d))
    if Bool(py=py_item(fields, nk[].k__pls_regression)):
        pls_store(fields, state, "x_scores_", py_item(published, "_x_scores"))
        pls_store(fields, state, "y_scores_", py_item(published, "_y_scores"))
    return owner


def pls_member_fit(model: PythonObject, context: PythonObject, fields: PythonObject, state: PythonObject,
    x: ArrayMetadata, x_deferred: Bool, y: ArrayMetadata, transform: Bool) raises -> PythonObject:
    """`_PLS.fit(X, y)` / `fit_transform`: X and the target admitted by
    `pls_public_unpack` (a vector target as one column: the old row and its
    transpose, the same words), a NEW member state fitted with the GIL
    released (X tested on its upload where UNPACK deferred it), the
    warning, then PACK as views. Returns the model, or fit_transform's
    (x scores, y scores) of the X and y the fit held."""
    var nk = pls_keys()
    pls_algorithm_check(fields)
    pls_store(fields, state, "numeric_mode_", py_item(fields, nk[].k_numeric_mode))
    var entries = decomp_entries_routed(model, fields, py_item(fields, nk[].k_numeric_mode), context)
    var plan = _pls_route_plan(model, entries, context, _pls_words(fields, _pls_kind(fields)))
    var n = x.shape[0]
    var one_d = len(y.shape) == 1
    var q = 1 if one_d else y.shape[1]
    var components = Int(plan.params[1])
    var tx: Tuple[PythonObject, Int] = (PythonObject(None), 0)
    var ty: Tuple[PythonObject, Int] = (PythonObject(None), 0)
    var call = member_new(plan)
    call.x = MemberMatrix(x.source.addr, n, x.shape[1])
    call.y = MemberMatrix(y.source.addr, n, q)
    call.flags = MEMBER_X_UNTESTED if x_deferred else 0
    var notices = List[Float64]()
    try:
        if transform:
            tx = _pls_out(context, n, components, False)
            ty = _pls_out(context, n, components, False)
            call.fit_output = MEMBER_OP_TRANSFORM
            call.flags |= MEMBER_PAIRED
            call.dst = MemberMatrix(tx[1], n, components)
            call.weights = MemberMatrix(ty[1], n, components)
        with GILReleased(Python()):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
        # The old PACK warned before it published anything.
        member_notices_take(plan, call.state, notices)
        for k in range(0, len(notices), MEMBER_NOTICE_WORDS):  # small-loop(the fit's notices: one at most)
            if Int(notices[k]) == MEMBER_NOTICE_PLS_RESIDUAL:
                pls_fit_warn(Int(notices[k + 1]), context)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = tx
        _ = ty
        _ = entries
        member_free(plan, call)
        raise error^
    _ = _pls_pack_views(model, fields, state, context, entries, plan, call.state, True, one_d)
    if not transform:
        return model
    return Python.tuple(tx[0], ty[0])


def _pls_hold(model: PythonObject, fields: PythonObject, state: PythonObject, context: PythonObject,
    entries: PythonObject, operation: Int, paired: Bool) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while the fields this query
    reads (`operation`, with the second operand when `paired`) are still its
    blocks; else (unpickle, clone, an assigned array) the fields imported
    ONCE (`pls_query_state`: this query's as the old door read them, the
    others when they can be held), kept, and the held ones re-pointed to the
    new state's views. Wave 6 lane ANC: the key is `_x_mean` (every query
    reads it), and the query compares only its other fields (extras): predict
    coef_, `_y_mean`; transform `_x_std`, x_rotations_ (+ `_y_mean`, `_y_std`,
    y_rotations_); inverse_transform x_loadings_, `_x_std` (+ y_loadings_,
    `_y_std`, `_y_mean`). Before, every query compared all nine. A model
    fitted in this process holds every block: 3 pairs compared (6 with Y),
    were 9."""
    var keys = List[Int](capacity=2)
    var mean = py_get(fields, _block_field(_KEY_BLOCK))
    member_held_key(keys, mean, _field_address(mean))
    var hit = member_held_object_view(model, entries, context, keys, List[Float64]())
    if hit.published:
        var same = False
        if operation == PLS_OPN_PREDICT:
            same = _pls_extra_hit(hit, fields, 0) and _pls_extra_hit(hit, fields, 1)
        elif operation == PLS_OPN_TRANSFORM:
            same = (_pls_extra_hit(hit, fields, 3) and _pls_extra_hit(hit, fields, 9)
                    and (not paired or (_pls_extra_hit(hit, fields, 1) and _pls_extra_hit(hit, fields, 4)
                                        and _pls_extra_hit(hit, fields, 10))))
        else:
            same = (_pls_extra_hit(hit, fields, 7) and _pls_extra_hit(hit, fields, 3)
                    and (not paired or (_pls_extra_hit(hit, fields, 8) and _pls_extra_hit(hit, fields, 4)
                                        and _pls_extra_hit(hit, fields, 1))))
        if same:
            return hit^
    var held = MemberHeldView()
    # A query reads no fit setting: the kind is the only NEW word it uses.
    var words = List[Float64](length=8, fill=0.0)
    words[0] = Float64(_pls_kind(fields))
    var plan = _pls_route_plan(model, entries, context, words^)
    var member_state = pls_query_state(fields, context, plan, operation, paired)
    var one_d = Bool(py=py_get(fields, "_predict_1d", PythonObject(False)))
    var owner = _pls_pack_views(model, fields, state, context, entries, plan, member_state, False, one_d)
    held.plan = plan^
    held.state = member_state
    held.keeper = owner
    held.published = True
    return held^


def pls_member_query(model: PythonObject, operation: Int, args: PythonObject, context: PythonObject,
    fields: PythonObject, state: PythonObject, x: ArrayMetadata, x_deferred: Bool) raises -> PythonObject:
    """predict(X), transform(X, Y) and inverse_transform(X, Y) of a fitted
    estimator: X admitted by `pls_public_unpack`, the second operand (args
    (X, y, Y): y wins over Y) admitted here first as the old door did, then
    the held state RUN with the GIL released into new float32 arrays (a
    pair when the call carried the second operand; predict 1-D when the
    fit's target was)."""
    var nk = pls_keys()
    var second_source = PythonObject(None)
    if operation != PLS_OPN_PREDICT:
        second_source = args[1] if args[1] is not None else args[2]
    var y_pin = ArrayPin()
    var y_rows = 0
    var y_cols = 0
    var y_address = 0
    if second_source is not None:
        # transform: Y 1-D or 2-D (a vector as one column, the old row and
        # its transpose); inverse_transform: the Y scores, 2-D.
        var ym = _pls_input(second_source, "Y", context, y_pin, -1 if operation == PLS_OPN_TRANSFORM else 2)
        y_rows = ym.shape[0]
        y_cols = 1 if len(ym.shape) == 1 else ym.shape[1]
        y_address = ym.source.addr
    var entries = decomp_entries_routed(model, fields, py_get(fields, nk[].k_numeric_mode_), context)
    var held = _pls_hold(model, fields, state, context, entries, operation, second_source is not None)
    if (held.plan.route.flags & 3) == 3:
        # A resident GPU image (keyed, resident): the member keeps a device copy of each operand this query reads
        # (x_decomp/pls_member.mojo `_block`), so they are frozen now, in the old door's read order per operation.
        if operation == PLS_OPN_PREDICT:
            _query_freeze(fields, "_x_mean")
            _query_freeze(fields, "coef_")
            _query_freeze(fields, "_y_mean")
        elif operation == PLS_OPN_TRANSFORM:
            _query_freeze(fields, "_x_mean")
            _query_freeze(fields, "_x_std")
            _query_freeze(fields, "x_rotations_")
            if second_source is not None:
                _query_freeze(fields, "_y_mean")
                _query_freeze(fields, "_y_std")
                _query_freeze(fields, "y_rotations_")
        elif operation == PLS_OPN_INVERSE_TRANSFORM:
            _query_freeze(fields, "x_loadings_")
            _query_freeze(fields, "_x_std")
            _query_freeze(fields, "_x_mean")
            if second_source is not None:
                _query_freeze(fields, "y_loadings_")
                _query_freeze(fields, "_y_std")
                _query_freeze(fields, "_y_mean")
    var p = Int(held.plan.params[_P_FEATURES])
    var q = Int(held.plan.params[_P_TARGETS])
    var components = Int(held.plan.params[_P_COMPONENTS])
    var n = x.shape[0]
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x.source.addr, n, x.shape[1])
    call.flags = MEMBER_X_UNTESTED if x_deferred else 0
    var member_op = MEMBER_OP_PREDICT
    var first: Tuple[PythonObject, Int] = (PythonObject(None), 0)
    var second: Tuple[PythonObject, Int] = (PythonObject(None), 0)
    if operation == PLS_OPN_PREDICT:
        first = _pls_out(context, n, q, held.plan.params[_P_ONE_D] != 0.0)
        call.dst = MemberMatrix(first[1], n, q)
    elif operation == PLS_OPN_TRANSFORM or operation == PLS_OPN_INVERSE_TRANSFORM:
        var inverse = operation == PLS_OPN_INVERSE_TRANSFORM
        member_op = MEMBER_OP_INVERSE_TRANSFORM if inverse else MEMBER_OP_TRANSFORM
        var width = p if inverse else components
        first = _pls_out(context, n, width, False)
        call.dst = MemberMatrix(first[1], n, width)
        if second_source is not None:
            var second_width = q if inverse else components
            second = _pls_out(context, y_rows, second_width, False)
            call.y = MemberMatrix(y_address, y_rows, y_cols)
            call.weights = MemberMatrix(second[1], y_rows, second_width)
            call.flags |= MEMBER_PAIRED
    else:
        raise Error("unknown native PLS operation")
    try:
        with GILReleased(Python()):
            _ = member_call(held.plan.member, member_op, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = second_source
        _ = held.keeper
        _ = second
        _ = first
        _ = y_pin
        raise released_error^
    # The held state, X and Y outlive RUN.
    _ = held.keeper
    _ = x
    _ = y_pin^
    if second_source is None:
        return first[0]
    return Python.tuple(first[0], second[0])
