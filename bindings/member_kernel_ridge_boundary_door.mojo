# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the KernelRidge family: its place in
`bindings/member_boundary_door.mojo` (recipe: MEMBER-ABI-V2.md; worked form
providers/python/member_linear_boundary_door.mojo). Kind 0 is KernelRidge
(`_mojolearn_member = (MEMBER_FAMILY_KERNEL_RIDGE, 0)` on the class).

  * `kernel_ridge_member_admit` (UNPACK, once per member): the estimator's
    own parameter checks (bindings/kernel_methods_boundary_unpack.mojo: the
    kernel name, degree, gamma, coef0, alpha), its binding and its mode
    check (`km_extension`: the binary's compile-time mode must be the one
    requested), the provider table in the route's entry slot, its
    capability word in `route.flags`, and the 6 parameter words of
    core/kernel_ridge_member.mojo (kernel='precomputed' among them since
    lane mf-adm3). A `fast` binding's door has no provider (it keeps its
    list and pointer entries); its member takes the image's own table
    (`kernel_method_member_provider`, lane mf-img3: the same typed bodies),
    so every configuration the door fits is admitted.
  * `kernel_ridge_member_pack` (PACK): the fitted attributes the estimator's
    own fit writes (`km_krr_fit_pack`, `kernel_public_fit_complete`), from
    the member state's blocks. A one-column y is packed 1-D (`_squeeze`).
  * `kernel_ridge_member_state` (UNPACK): a member state from a fitted
    KernelRidge.

SERIAL BY NATURE: one member's admission or publication (record reads and
one copy per fitted block); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.image_identity_pack import image_identity_words_of
from std.python._cpython import GILReleased
from bindings.admitted_family_door import admit_family_meta
from bindings.admitted_input_unpack import admit_rows_host_unchecked
from bindings.classical_attributes_door import classical_connect_numpy
from core.device_rows_door_run import DoorRowsStore
from bindings.family_common_pack import family_field
from bindings.kernel_methods_boundary_pack import km_krr_public, km_matrix, km_krr_fit_pack
from bindings.kernel_methods_boundary_unpack import (
    KmRoute, KmUnpacked, km_extension, km_int, km_bool, _km_kernel_code, _km_degree, _km_real, _km_params,
    _km_chi2_input, _km_query_scan, km_krr_fit_unpack,
)
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_owner_unpack import MemberOwner
from bindings.member_view_array_pack import member_view_native_array
from bindings.p3nc_fitted_freeze_unpack import fitted_owns_store_any, fitted_freeze_any, fitted_frozen_slot, fitted_frozen_any
from bindings.py_balanced import py_call, py_contains, py_fields, py_get, py_setitem
from bindings.svm_keys_unpack import svm_keys
from core.member_families import MEMBER_FAMILY_KERNEL_RIDGE
from kernel_methods.km_door_run import km_krr_predict_gather, km_krr_predict_scan, km_check_features
from bindings.array_metadata_pyapi_door import ArrayMetadata
from bindings.member_kernel_approx_boundary_door import kernel_approx_device_route, _ka_field_address
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, MemberRef, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_IMPORT_DONE, MEMBER_EXPORT_OWN, MEMBER_F64, MEMBER_I64, MEMBER_HOME_DEVICE,
    MEMBER_X_TESTED, MEMBER_ENTRY_TESTS, MEMBER_NO_RESIDENT,
)
from kernel_methods.descriptor_schema import KERNEL_METHOD_OPERATIONS
from kernel_methods.native_call_run import KmKernel
from bindings.array_metadata_pyapi_door import ArrayPin
from bindings.host_estimator_binding_pyapi_door import estimator_member_binding
from bindings.kernel_method_descriptor_pyapi_door import kernel_method_metadata, kernel_method_member_provider
from bindings.kernel_public_lifecycle_pyapi_unpack import kernel_public_fit_complete
from bindings.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_provider_id,
)
from x_decomp.descriptor_schema import xd_vendor_code

comptime _WHERE = "KernelRidge"
# kernel_methods/kernel_ridge_member.mojo's block names (docstring order).
comptime _B_X_FIT = MEMBER_BLOCK_FAMILY
comptime _B_DUAL = MEMBER_BLOCK_FAMILY + 1


def _krr_released(member: MemberRef, operation: Int, mut call: MemberCall) raises:
    """RUN of one member operation with the GIL released, in a function of its own (THE SAFETY RULES
    obligation 1 and its doubt 1, bindings/member_held_view_door.mojo; w7 round 3 safety, lane R3-SVM): the
    caller's Python-holding locals (the hold view and its keeper, X's owners, the result) stay alive across
    this call on every path, the raise edge included, so none is destroyed (a Py_DECREF) inside the window."""
    with GILReleased(Python()):
        _ = member_call(member, operation, call)


def kernel_ridge_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. Always True (every configuration the
    estimator's door fits has the member entry)."""
    if kind != 0:
        raise Error("ValueError: mojolearn: unknown KernelRidge member kind " + String(kind))
    # The estimator's own checks, in its fit's order (`km_krr_fit_unpack`).
    var kernel = _km_kernel_code(family_field(fields, "kernel"), _WHERE, True)
    # An explicit Host* class (its own host-only word, lane mf-iterimp3b): the host image its own methods
    # bind (`estimator_member_binding`); any other class: the estimator's binding route, as before.
    var binding = estimator_member_binding(model, "_mojolearn_kernel_methods", context)
    var route = km_extension(fields, binding, _WHERE, context)
    if not route.described():
        # A `fast` binding (lane mf-img3): its door keeps its list and pointer entries, the member runs the
        # same bodies through the image's own provider table (`kernel_method_member_provider`).
        var table = kernel_method_member_provider(fields, binding)
        route = KmRoute(binding, table, kernel_method_metadata(table, 14), neural_descriptor_provider_id(table))
    var degree = _km_degree(fields, _WHERE)
    var gamma_source = family_field(fields, "gamma")
    var gamma_kind = 1.0 if gamma_source is None else 0.0
    var gamma = 0.0 if gamma_source is None else _km_real(gamma_source, "gamma", _WHERE, context)
    var coef0 = _km_real(family_field(fields, "coef0"), "coef0", _WHERE, context)
    var alpha = _km_real(family_field(fields, "alpha"), "alpha", _WHERE, context)
    var mode = kernel_method_metadata(route.native, 13)
    # The binary's own compiled vendor word ('cpu' for the host image, else
    # 'metal' / 'cuda' / 'hip').
    # Lane IDR (wave 6): from the binding's identity record (core/image_identity.mojo) when it published one.
    var vendor_text = String()
    var image_mode = 0
    if not image_identity_words_of(binding, "kernel_methods", vendor_text, image_mode):
        vendor_text = String(py_call(neural_descriptor_entry(binding, "kernel_methods_vendor")))
    var vendor = xd_vendor_code(vendor_text)
    var entry = route.native.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry
    var device_route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    device_route.mode = mode
    device_route.vendor = vendor
    device_route.entry = EntryRef(entry, entry_ref_word(mode, vendor, KERNEL_METHOD_OPERATIONS))
    device_route.flags = route.flags
    var words = List[Float64](length=6, fill=0.0)
    words[0] = Float64(kernel)
    words[1] = Float64(degree)
    words[2] = gamma_kind
    words[3] = gamma
    words[4] = coef0
    words[5] = alpha
    owner.plan.route = device_route
    owner.plan.params = words^
    owner.pins = Python.tuple(binding, route.native)
    return True


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def kernel_ridge_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the estimator's own fit does (the same names and the same resident
    ownership record its predict reads)."""
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var n = Int(s[5])
    var d = Int(s[6])
    var t = Int(s[7])
    var info = Int(s[8])
    var u = KmUnpacked(KmRoute(PythonObject(None), PythonObject(None), 0, 0), fields)
    u.cols = d
    u.targets = t
    u.squeeze = t == 1
    u.kernel = KmKernel(Int(s[0]), Int(s[1]), s[2], s[3])
    u.alpha = s[4]
    var x_view = _export(plan, call, _B_X_FIT)
    var kept = km_matrix(n, d, context)
    if n * d > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=kept.address),
            src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x_view.data), count=n * d)
    var dual_view = _export(plan, call, _B_DUAL)
    var dual = km_krr_public(n, t, u.squeeze, context)
    if n * t > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dual.address),
            src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dual_view.data), count=n * t)
    km_krr_fit_pack(model, u, kept.value, dual.value, info)
    kernel_public_fit_complete(model, PythonObject(None))
    _ = kept^
    _ = dual^


def kernel_ridge_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`.
    The caller frees it (`member_free`)."""
    var x_source = family_field(fields, "X_fit_")
    var dual_source = family_field(fields, "dual_coef_")
    var t = km_int(family_field(fields, "n_targets_"), "n_targets_")
    var info = km_int(family_field(fields, "info_"), "info_")
    var kp = _km_params(fields, True, context)
    var x_pin = ArrayPin()
    var dual_pin = ArrayPin()
    var x_meta = admit_family_meta(x_source, 2, "X_fit_", context, x_pin)
    var dual_meta = admit_family_meta(dual_source, -1, "dual_coef_", context, dual_pin)
    var n = x_meta.source.rows
    var d = x_meta.source.cols
    if t < 1 or dual_meta.count != n * t:
        raise Error("ValueError: KernelRidge fitted arrays do not match the fitted dimensions")
    var scalars = List[Float64](length=9, fill=0.0)
    scalars[0] = Float64(kp.kernel.kernel)
    scalars[1] = Float64(kp.kernel.degree)
    scalars[2] = kp.kernel.gamma
    scalars[3] = kp.kernel.coef0
    scalars[4] = kp.alpha
    scalars[5] = Float64(n)
    scalars[6] = Float64(d)
    scalars[7] = Float64(t)
    scalars[8] = Float64(info)
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 9, MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = _B_X_FIT
        call.x = MemberMatrix(x_meta.source.addr, n, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = _B_DUAL
        call.x = MemberMatrix(dual_meta.source.addr, n, t)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = x_pin^
    _ = dual_pin^
    _ = len(scalars)
    return call.state


# ================================================================ THE PUBLIC DOOR
# (lane typed-core-L2, wave 4c, 2026-12-04: Python out of the core). The public
# KernelRidge fit / predict / score (and the multi-GPU drivers' fit / apply,
# bindings/kernel_methods_native_door.mojo) are UNPACK -> member_call -> PACK
# over THIS family's member (kernel_methods/kernel_ridge_member.mojo), with THE
# VIEW HOLD (bindings/member_held_view_door.mojo, the recipe of lane
# typed-core-L1). UNPACK is the old door's (`km_krr_fit_unpack`: y, the
# kernel words, chi2, precomputed, the host scan where the old route scanned,
# alpha, the weights; at predict the fitted check, the mode check, chi2 and the
# host scan where the old route scanned); the member is told so
# (`MEMBER_X_TESTED`). The old door's three routes are the member's: the
# provider table (identical: host-tested X, the pointer fit and the resident
# predict where the flag word has them); a `fast` binding's pointer entries in
# their list form (`MEMBER_ENTRY_TESTS`: X tested on the device, the same
# status words and wordings; a DeviceRows fold of model selection as
# device-home views, gathered on the device); the multi-GPU apply's per-call
# predict (`MEMBER_NO_RESIDENT`). A fold this route cannot take is gathered to
# host rows here first, as before. THE BLOCK LIST: X_fit_ -> FAMILY+0,
# dual_coef_ -> FAMILY+1, both compared (the old predict read both by address).
# X_fit_ is the admission's own copy when it made one (the owner pins it and
# the state reads it: no copy), else the state's own copy (MEMBER_EXPORT_OWN,
# the old door's one memcpy), or a fold's device copy back. Where the member
# keeps a device copy (flag word bit 1) both fitted arrays are made read-only
# at the first resident predict, as the old door froze them, or that predict
# runs per call when they cannot be frozen (`_krr_query_freeze`; hazard class
# A; audit lane AMISC, wave 6: they were frozen at PACK). No word is compared: the fitted scalars (`_kernel_params`, `info_`,
# `n_targets_`, `_squeeze`) are the held state's, as fitted; the predict's
# targets and squeeze are the held plan's words 6 and 7.
# Old door code deleted (recoverable at 1241d3964d): bindings/kernel_methods_native_door.mojo `_krr_fit`,
# `_krr_predict`, `_krr_resident_predict`, `_km_run`; bindings/kernel_methods_boundary_unpack.mojo
# `km_krr_predict_unpack`, `km_krr_fitted_unpack`; bindings/kernel_methods_boundary_pack.mojo the resident
# holder (`km_resident_door`, `_hit`, `_handle`, `_state`, `_keep`, `_release`, `_km_freezable`,
# `_km_freeze_fitted`, KM_RESIDENT_*) and `km_fit_owned`.

comptime _KRR_POINTER = 1  # kernel_methods/km_door_run.mojo KM_FLAG_KRR_POINTER: the resident predict


def _krr_words(kernel: KmKernel, alpha: Float64) -> List[Float64]:
    """The member's NEW words of a resolved kernel (gamma kind 0: the value
    UNPACK resolved, `_km_gamma`)."""
    var words = List[Float64](length=6, fill=0.0)
    words[0] = Float64(kernel.kernel)
    words[1] = Float64(kernel.degree)
    words[3] = kernel.gamma
    words[4] = kernel.coef0
    words[5] = alpha
    return words^


def _krr_route_plan(model: PythonObject, fields: PythonObject, binding: PythonObject, var route: KmRoute,
    context: PythonObject, var words: List[Float64], mut route_pins: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's binding: the plan its held state
    was made with (a refit resolves nothing; `route_pins` are that owner's
    first pin), else resolved ONCE here; `words` are this NEW's."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        route_pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins[0]
    else:
        var resolved = kernel_approx_device_route(fields, binding, route^)
        plan.family = MEMBER_FAMILY_KERNEL_RIDGE
        plan.kind = 0
        plan.route = resolved.route
        plan.member = member_resolve_family(MEMBER_FAMILY_KERNEL_RIDGE, plan.route)
        route_pins = resolved.pins
    plan.params = words^
    return plan^



def _krr_query_freeze(fields: PythonObject) raises -> Bool:
    """THE READ-ONLY RULE of the old door (f2ed0dbf1e bindings/kernel_methods_boundary_pack.mojo
    `km_resident_state`, `_km_freezable`, `_km_freeze_fitted`), at a resident predict, before the member uploads:
    when X_fit_ and dual_coef_ are both exact mojolearn Arrays owning their words, both are frozen (the `_readonly`
    flag, honoured by the Array's `__array_interface__` and `__buffer__`, so a NumPy view made later is read-only)
    and True comes back: the member keeps its device copy. Otherwise nothing is frozen and False: the caller sets
    MEMBER_NO_RESIDENT, the pointer predict over the host words per call, as the old door's KM_RESIDENT_NONE.
    Audit lane AMISC (wave 6): replaced `_freeze_view` at PACK, which froze both at the fit, before any predict."""
    var nk = svm_keys()
    var x_fit = py_get(fields, nk[].k_X_fit_)
    var dual = py_get(fields, nk[].k_dual_coef_)
    if not fitted_owns_store_any(x_fit) or not fitted_owns_store_any(dual):
        return False
    # the native slot by identity (admitted above), never `bool()` of a stored flag (lane TFIX3-B, GP sweep)
    if not fitted_frozen_slot(x_fit):
        _ = fitted_freeze_any(x_fit)
    if not fitted_frozen_slot(dual):
        _ = fitted_freeze_any(dual)
    return True


def _krr_prior_readonly(fields: PythonObject, key: PythonObject, fit: Bool) raises -> Bool:
    """The read-only flag an import re-point keeps (lane LEFTOVERS' rule, 32bd64b0c6; lane R2-SAVE c54203e38c):
    True when `fit` is False and the field `key` it replaces is an exact mojolearn Array marked read-only (an
    unpickled model whose resident predict froze X_fit_ and dual_coef_ before the pickle, `_krr_query_freeze`, holds
    read-only Arrays, which the old predicts read as they were). A fit publishes writable views. One field read per
    miss; a hit reads nothing."""
    if fit:
        return False
    var prior = py_get(fields, key)
    return fitted_frozen_any(prior)


def _krr_key_words(fields: PythonObject, context: PythonObject) -> List[Float64]:
    """THE VIEW HOLD's scalar words: the fitted scalars the old predict read on every call (f2ed0dbf1e
    bindings/kernel_methods_boundary_unpack.mojo `km_krr_predict_unpack` :435-456: n_targets_, `_kernel_params`,
    `_squeeze`, info_), so a hand-assigned one is a miss and one import that reads it, as the old door saw the
    write. A field that cannot be read gives no words (a miss: the import raises its own refusal). w7 round 2
    (R2-SVM): before, no word was compared and such a write was never seen."""
    var words = List[Float64]()
    try:
        var kp = _km_params(fields, True, context)
        words = [Float64(kp.kernel.kernel), Float64(kp.kernel.degree), kp.kernel.gamma, kp.kernel.coef0, kp.alpha,
                 Float64(km_int(family_field(fields, "n_targets_"), "n_targets_")),
                 1.0 if km_bool(family_field(fields, "_squeeze"), "_squeeze") else 0.0,
                 Float64(km_int(family_field(fields, "info_"), "info_"))]
    except:
        words = List[Float64]()
    return words^


def _krr_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, binding: PythonObject,
    mut plan: MemberPlan, state: Int, route_pins: PythonObject, x_keep: PythonObject, own_x: Bool, fit: Bool,
    targets: Int, squeeze: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write; pins: the route's and `x_keep`, the admission's copy the state
    reads as X_fit_) and point X_fit_ and dual_coef_ at its blocks; `fit`:
    the fitted scalars too, in the old `km_krr_fit_pack` order. `own_x`: the
    state copies the fit's X once first (MEMBER_EXPORT_OWN). Appends the
    predict's words (targets, squeeze) to `plan`. Returns the owner."""
    var nk = svm_keys()
    var call = MemberCall(plan.route, state)
    var views = List[Int]()
    var kernel = KmKernel(0, 0, 0.0, 0.0)
    var alpha = 0.0
    var n = 0
    var d = 0
    var info = 0
    try:
        if own_x:
            call.flags = MEMBER_EXPORT_OWN
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=_export(plan, call, MEMBER_BLOCK_SCALARS).data)
        kernel = KmKernel(Int(s[0]), Int(s[1]), s[2], s[3])
        alpha = s[4]
        n = Int(s[5])
        d = Int(s[6])
        info = Int(s[8])
        views.append(_export(plan, call, _B_X_FIT).data)
        views.append(_export(plan, call, _B_DUAL).data)
    except error:
        member_free(plan, call)
        raise error^
    plan.params.append(Float64(targets))
    plan.params.append(1.0 if squeeze else 0.0)
    var addresses = views^
    # THE OBJECT FORM (bindings/member_held_view_door.mojo): the owner first, the views, then their keys (data
    # address and identity of each published object: the X_FIT view, or the admission's own copy `x_keep`,
    # which the owner pins; the dual_coef_ view).
    var owner = member_held_object_keep(model, binding, context, Python.tuple(route_pins, x_keep), plan, state,
        List[Float64]())
    # mojolearn Arrays with or without NumPy, as the old door published them (`km_fit_owned`, `km_krr_public`:
    # `family_array`); writable until a resident predict freezes them (`_krr_query_freeze`). Audit lane AMISC
    # (wave 6): these were `member_view_array` (an ndarray when NumPy is connected) frozen here at PACK.
    var x_fit = x_keep
    if x_keep is None:
        x_fit = member_view_native_array(owner, addresses[0], n, d, "<f4", context,
            _krr_prior_readonly(fields, nk[].k_X_fit_, fit))
    var dual = member_view_native_array(owner, addresses[1], n, 0 if squeeze else targets, "<f4", context,
        _krr_prior_readonly(fields, nk[].k_dual_coef_, fit))
    var keys = List[Int](capacity=4)
    member_held_key(keys, x_fit, addresses[0])
    member_held_key(keys, dual, addresses[1])
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, nk[].k_X_fit_, x_fit)
    if not fit:
        py_setitem(fields, nk[].k_dual_coef_, dual)
        owner.downcast_value_ptr[MemberHeldOwner]()[].words = _krr_key_words(fields, context)
        return owner
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(d))
    py_setitem(fields, nk[].k_n_targets_, PythonObject(targets))
    py_setitem(fields, nk[].k__squeeze, PythonObject(squeeze))
    py_setitem(fields, nk[].k_dual_coef_, dual)
    py_setitem(fields, nk[].k_info_, PythonObject(info))
    py_setitem(fields, nk[].k__kernel_params, Python.tuple(
        PythonObject(kernel.kernel), PythonObject(kernel.degree), PythonObject(kernel.gamma),
        PythonObject(kernel.coef0), PythonObject(alpha)))
    # The key's scalar words of the fields as this fit published them (`_krr_key_words`).
    owner.downcast_value_ptr[MemberHeldOwner]()[].words = _krr_key_words(fields, context)
    return owner


def _krr_fold_views(mut call: MemberCall, fold: DoorRowsStore, rows: Int, cols: Int):
    """A DeviceRows fold as the member reads it (MEMBER_ENTRY_TESTS): `x` the
    base store (base rows x features), `row_index` the fold's index store."""
    var base = MemberMatrix(fold.base_id, fold.base_rows, cols)
    base.home = MEMBER_HOME_DEVICE
    var index = MemberMatrix(fold.index_id, rows, 1, MEMBER_I64)
    index.home = MEMBER_HOME_DEVICE
    call.x = base
    call.row_index = index


def kernel_ridge_public_fit(model: PythonObject, args: PythonObject, context: PythonObject, x_meta: ArrayMetadata,
    x_pin: ArrayPin, fold: DoorRowsStore) raises:
    """`KernelRidge.fit(X, y, sample_weight)`: args (binding, X, y,
    sample_weight). UNPACK as the old door (same refusals, same order), a NEW
    member state fitted with the GIL released, PACK as views. `fold` active:
    a cross-validation fold on the device (`x_meta` holds no host words),
    fitted there by the `fast` pointer entry, else gathered to host rows."""
    classical_connect_numpy(context)
    var u = km_krr_fit_unpack(model, args, context, x_meta, fold.active())
    if u.gather:
        # This route reads host words: the fold's host rows, gathered in
        # parallel out of model selection's host base (unchecked: X is
        # tested by UNPACK like any host X).
        var rows_pin = ArrayPin()
        var rows = admit_family_meta(admit_rows_host_unchecked(args[1], context), 2, "X", context, rows_pin, True)
        kernel_ridge_public_fit(model, args, context, rows, rows_pin, DoorRowsStore.none())
        _ = u
        return
    var fields = u.fields
    var binding = args[0]
    var n = u.rows
    var d = u.cols
    var t = u.targets
    # The `fast` door's pointer entries (a module without the provider that
    # registers them): X tested on the device, status words answered.
    var entry_tests = not u.route.described() and u.pointer
    var route_pins = PythonObject(None)
    var plan = _krr_route_plan(model, fields, binding, KmRoute(u.route.binding, u.route.native, u.route.flags,
        u.route.provider_id), context, _krr_words(u.kernel, u.alpha), route_pins)
    var call = member_new(plan)
    if fold.active():
        _krr_fold_views(call, fold, n, d)
    else:
        call.x = MemberMatrix(x_meta.source.addr, n, d)
    call.y = MemberMatrix(u.a[0], n, t)
    if u.weighted:
        call.weights = MemberMatrix(u.a[1], n, 1, MEMBER_F64)
    call.flags = MEMBER_X_TESTED | (MEMBER_ENTRY_TESTS if entry_tests else 0)
    try:
        _krr_released(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    # X_fit_: a fold's device copy back is the state's; else the admission's
    # own copy when it made one (pinned, read in place), else one copy.
    var x_keep = PythonObject(None)
    var own_x = False
    if not fold.active():
        if x_meta.copied and x_meta.owned_writable:
            x_keep = x_pin.keep
        else:
            own_x = True
    _ = _krr_pack_views(model, fields, context, binding, plan, call.state, route_pins, x_keep, own_x, True, t,
        u.squeeze)
    # y, the weights and X are read by the fit (and X by the copy) only.
    _ = u
    _ = x_meta
    _ = x_pin


def _krr_hold(model: PythonObject, fields: PythonObject, binding: PythonObject, var route: KmRoute,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while X_fit_ and dual_coef_
    are still its blocks; else (unpickle, clone, an assigned array) the
    fitted fields imported ONCE (`kernel_ridge_member_state`), kept, and the
    two fields re-pointed to the new state's views."""
    var nk = svm_keys()
    var x_fit = py_get(fields, nk[].k_X_fit_)
    var dual = py_get(fields, nk[].k_dual_coef_)
    var keys = List[Int](capacity=4)
    member_held_key(keys, x_fit, _ka_field_address(x_fit))
    member_held_key(keys, dual, _ka_field_address(dual))
    var held = member_held_object_view(model, binding, context, keys, _krr_key_words(fields, context))
    if held.published:
        return held^
    var kp = _km_params(fields, True, context)
    var targets = km_int(family_field(fields, "n_targets_"), "n_targets_")
    var squeeze = km_bool(family_field(fields, "_squeeze"), "_squeeze")
    var route_pins = PythonObject(None)
    var plan = _krr_route_plan(model, fields, binding, route^, context, _krr_words(kp.kernel, kp.alpha), route_pins)
    var state = kernel_ridge_member_state(model, fields, context, PythonObject(None), plan)
    var owner = _krr_pack_views(model, fields, context, binding, plan, state, route_pins, PythonObject(None), False,
        False, targets, squeeze)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def kernel_ridge_public_predict(model: PythonObject, args: PythonObject, context: PythonObject,
    xq_meta: ArrayMetadata, xq_pin: ArrayPin, resident: Bool, fold: DoorRowsStore) raises -> PythonObject:
    """`KernelRidge.predict(X)`: K(X, X_fit_) @ dual_coef_, RUN by the held
    state into a new float32 array. args (binding, X, ...). `resident` False
    (the multi-GPU driver): no device copy is kept past the call. `fold`
    active: a cross-validation fold on the device, gathered there by the
    `fast` pointer entry over the fitted host words, else gathered to host
    rows first."""
    classical_connect_numpy(context)
    var where = String("KernelRidge")
    var fields = py_fields(model)
    var nk = svm_keys()
    if not py_contains(fields, nk[].k_dual_coef_):
        raise Error("mojolearn " + where + ": call fit before predict")
    # The old door's width refusal against the fitted n_features_in_ (f2ed0dbf1e
    # bindings/kernel_methods_boundary_unpack.mojo `km_krr_predict_unpack` :432-433), before the route's mode
    # check, the chi2 sign test and the finite scan: the member's own check (over its X_fit_ width) comes after
    # those, so a query of the wrong width that also holds a NaN or a negative chi2 value was refused for those.
    km_check_features(xq_meta.source.cols, km_int(family_field(fields, "n_features_in_"), "n_features_in_"), where)
    var binding = args[0]
    var route = km_extension(fields, binding, where, context)
    var described = route.described()
    var pointer = False
    if not described:
        pointer = neural_descriptor_entry(route.binding, "kernel_ridge_predict_ptr", False) is not None
    var held = _krr_hold(model, fields, binding, route^, context)
    var kernel = Int(held.plan.params[0])
    var t = Int(held.plan.params[6])
    var squeeze = held.plan.params[7] != 0.0
    var q = xq_meta.source.rows
    var d = xq_meta.source.cols
    if fold.active():
        if km_krr_predict_gather(kernel, pointer):
            # This route reads host words: the fold's host rows (unchecked:
            # the query is tested here like any host query).
            var rows_pin = ArrayPin()
            var rows = admit_family_meta(admit_rows_host_unchecked(args[1], context), 2, "X", context, rows_pin, True)
            var fold_out = kernel_ridge_public_predict(model, args, context, rows, rows_pin, resident,
                DoorRowsStore.none())
            _ = rows_pin^
            return fold_out
    else:
        _km_chi2_input(xq_meta, kernel, where)
        if km_krr_predict_scan(described, pointer):
            # The provider route and the list entry return no status word.
            _km_query_scan(xq_meta, where)
    var dst = km_krr_public(q, t, squeeze, context)
    var call = MemberCall(held.plan.route, held.state)
    if fold.active():
        _krr_fold_views(call, fold, q, d)
    else:
        call.x = MemberMatrix(xq_meta.source.addr, q, d)
    call.dst = MemberMatrix(dst.address, q, t)
    var keep = resident
    if keep and not fold.active() and (held.plan.route.flags & _KRR_POINTER) != 0:
        # the resident predict keeps a device copy: frozen now, or the per-call predict (the old door's rule)
        keep = _krr_query_freeze(fields)
    call.flags = (MEMBER_X_TESTED | (MEMBER_ENTRY_TESTS if pointer else 0)
        | (0 if keep else MEMBER_NO_RESIDENT))
    _krr_released(held.plan.member, MEMBER_OP_PREDICT, call)
    # The held state and X outlive RUN.
    _ = held.keeper
    _ = xq_meta
    _ = xq_pin
    return dst.value
