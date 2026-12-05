# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the KernelApprox family (Nystroem, RBFSampler):
its place in `bindings/member_boundary_door.mojo` (recipe: MEMBER-ABI-V2.md;
worked form providers/python/member_linear_boundary_door.mojo). Kind 0 is
Nystroem, kind 1 RBFSampler
(`_mojolearn_member = (MEMBER_FAMILY_KERNEL_APPROX, kind)` on each class).

  * `kernel_approx_member_admit` (UNPACK, once per member): the estimator's
    own parameter checks (bindings/kernel_methods_boundary_unpack.mojo
    `km_nys_fit_unpack` / `km_rbf_fit_unpack`: the kernel name, degree,
    n_components, gamma, coef0, random_state), its binding and mode check
    (`km_extension`), gamma='scale''s capability check, the provider table
    in the route's entry slot, its capability word in `route.flags`, and
    the 9 parameter words of core/kernel_approx_member.mojo. `fast` (no
    provider on the door's route) runs the image's own provider table
    (`kernel_method_member_provider`, lane mf-lin6): admit is always True.
  * `kernel_approx_member_pack` (PACK): the fitted attributes the
    estimator's own fit writes (`km_nys_fit_pack` / `km_rbf_fit_pack`,
    `kernel_public_fit_complete`), from the member state's blocks.
  * `kernel_approx_member_state` (UNPACK): a member state from a fitted
    Nystroem or RBFSampler.

SERIAL BY NATURE: one member's admission or publication (record reads and
one copy per fitted block); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.image_identity_pack import image_identity_words_of
from std.python._cpython import GILReleased
from bindings.admitted_family_door import admit_family_meta
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_view_array_pack import member_view_native_array
from bindings.svm_keys_unpack import svm_keys
from core.member_families import MEMBER_FAMILY_KERNEL_APPROX
from bindings.family_common_pack import family_field
from bindings.kernel_methods_boundary_pack import km_matrix, km_vector, km_nys_fit_pack, km_rbf_fit_pack
from bindings.kernel_methods_boundary_unpack import (
    KmRoute, KmUnpacked, km_extension, km_int, km_number, km_seed, km_tuple, km_scale_gamma_admit,
    _km_kernel_code, _km_degree, _km_real, _km_params, _km_i32_snapshot, _km_chi2_input,
    km_nys_fit_unpack, km_rbf_fit_unpack,
)
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_contains, py_fields
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, MemberRef, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    MEMBER_IMPORT_DONE, MEMBER_X_TESTED, MEMBER_F64, MEMBER_I32,
)
from kernel_methods.descriptor_schema import KERNEL_METHOD_OPERATIONS
from kernel_methods.native_call_run import KmKernel
from kernel_methods.km_door_run import km_check_features
from providers.python.array_metadata_pyapi_door import ArrayMetadata, ArrayPin
from providers.python.host_estimator_binding_pyapi_door import estimator_member_binding
from providers.python.kernel_method_descriptor_pyapi_door import kernel_method_metadata, kernel_method_member_provider
from providers.python.kernel_public_lifecycle_pyapi_unpack import kernel_public_fit_complete
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_entry, neural_descriptor_provider_id,
)
from x_decomp.descriptor_schema import xd_vendor_code

comptime _B_FIRST = MEMBER_BLOCK_FAMILY


def _ka_released(member: MemberRef, operation: Int, mut call: MemberCall) raises:
    """RUN of one member operation with the GIL released, in a function of its own (THE SAFETY RULES
    obligation 1 and its doubt 1, bindings/member_held_view_door.mojo; w7 round 3 safety, lane R3-SVM): the
    caller's Python-holding locals (the hold view and its keeper, X's owners, the result) stay alive across
    this call on every path, the raise edge included, so none is destroyed (a Py_DECREF) inside the window."""
    with GILReleased(Python()):
        _ = member_call(member, operation, call)


def kernel_approx_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. Always True (a `fast` binding runs the
    image's own provider table, lane mf-lin6)."""
    if kind != 0 and kind != 1:
        raise Error("ValueError: mojolearn: unknown kernel approximation member kind " + String(kind))
    var nystroem = kind == 0
    var where = String("Nystroem") if nystroem else String("RBFSampler")
    # An explicit Host* class (its own host-only word, lane mf-iterimp3b): the host image its own methods
    # bind (`estimator_member_binding`); any other class: the estimator's binding route, as before.
    var binding = estimator_member_binding(model, "_mojolearn_kernel_methods", context)
    var words = List[Float64](length=9, fill=0.0)
    words[0] = Float64(kind)
    words[1] = 2.0
    words[2] = 3.0
    var seed = 0
    var q = 0
    var route = KmRoute(binding, PythonObject(None), 0, 0)
    if nystroem:
        # `km_nys_fit_unpack`'s order (the rows-dependent n_components rule
        # runs at fit, in RUN; its UserWarning is raised at PACK, below).
        var kernel = _km_kernel_code(family_field(fields, "kernel"), where, False)
        words[1] = Float64(kernel)
        words[2] = Float64(_km_degree(fields, where))
        q = km_int(family_field(fields, "n_components"), where + ".n_components")
        if q < 1:
            raise Error("mojolearn " + where + ": n_components must be positive, got " + String(q))
        var gamma_source = family_field(fields, "gamma")
        if gamma_source is None:
            words[3] = 1.0
        else:
            words[4] = _km_real(gamma_source, "gamma", where, context)
        words[5] = _km_real(family_field(fields, "coef0"), "coef0", where, context)
        seed = km_seed(family_field(fields, "random_state"), context)
        route = km_extension(fields, binding, where, context)
    else:
        # `km_rbf_fit_unpack`'s order: gamma, n_components, the seed.
        var gamma_source = family_field(fields, "gamma")
        var scaled = py_type(gamma_source) is py_type(PythonObject("")) and String(gamma_source) == "scale"
        if scaled:
            route = km_extension(fields, binding, where, context)
            # The capability half of `km_scale_gamma_admit` (the cell count
            # is tested at fit, in RUN).
            km_scale_gamma_admit(route, 1)
            words[3] = 2.0
        else:
            words[4] = _km_real(gamma_source, "gamma", where, context)
        q = km_int(family_field(fields, "n_components"), where + ".n_components")
        if q < 1:
            raise Error("mojolearn " + where + ": n_components must be positive, got " + String(q))
        seed = km_seed(family_field(fields, "random_state"), context)
        if not scaled:
            route = km_extension(fields, binding, where, context)
    words[6] = Float64(q)
    words[7] = Float64(seed & 0xFFFFFFFF)
    words[8] = Float64(seed >> 32)
    var resolved = kernel_approx_device_route(fields, binding, route^)
    owner.plan.route = resolved.route
    owner.plan.params = words^
    owner.pins = resolved.pins
    return True


struct KernelApproxRoute(Movable):
    """The member route of one kernel methods binding and what keeps its
    table loaded (`pins`: the binding and the table)."""
    var route: DeviceRoute
    var pins: PythonObject

    def __init__(out self, route: DeviceRoute, pins: PythonObject):
        self.route = route
        self.pins = pins


def kernel_approx_device_route(fields: PythonObject, binding: PythonObject, var route: KmRoute) raises -> KernelApproxRoute:
    """The member route of the door's `route` (`km_extension`): its provider
    table, or for a `fast` binding (no provider on the door's route) the
    image's own table (lane mf-lin6, as KernelRidge since lane mf-img3: the
    member runs the same bodies as the door's list and pointer entries,
    `kernel_method_member_provider`), its flag word, mode and vendor."""
    if not route.described():
        var table = kernel_method_member_provider(fields, binding)
        route = KmRoute(binding, table, kernel_method_metadata(table, 14), neural_descriptor_provider_id(table))
    var mode = kernel_method_metadata(route.native, 13)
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
    return KernelApproxRoute(device_route, Python.tuple(binding, route.native))


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _float_array(plan: MemberPlan, mut call: MemberCall, block: Int, rows: Int, cols: Int, vector: Bool,
                 context: PythonObject) raises -> PythonObject:
    """A new public float32 array holding one exported block."""
    var view = _export(plan, call, block)
    var array = km_vector(cols, "<f4", context) if vector else km_matrix(rows, cols, context)
    if rows * cols > 0:
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=array.address),
            src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data), count=rows * cols)
    return array.value


def kernel_approx_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the estimator's own fit does (the same names and `_kernel_params` /
    `_params` its transform reads)."""
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var q = Int(s[5])
    var d = Int(s[6])
    var u = KmUnpacked(KmRoute(PythonObject(None), PythonObject(None), 0, 0), fields)
    u.cols = d
    u.count = q
    u.kernel = KmKernel(Int(s[1]), Int(s[2]), s[3], s[4])
    u.seed = (Int(s[11]) << 32) | (Int(s[10]) & 0xFFFFFFFF)
    var sweeps = Int(s[7])
    var sigma = s[8]
    var scale = s[9]
    if Int(s[0]) == 0:
        # The estimator's own rule (`km_nys_fit_unpack`; sklearn Nystroem.fit):
        # admit holds no X, so RUN clamps n_components to the rows; its
        # UserWarning is the state's fit notice, raised by the caller
        # (core/member_notices.mojo), never here.
        var components = _float_array(plan, call, _B_FIRST, q, d, False, context)
        var indices_view = _export(plan, call, _B_FIRST + 1)
        var indices = km_vector(q, "<i4", context)
        if q > 0:
            unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=indices.address),
                src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=indices_view.data), count=q)
        var normalization = _float_array(plan, call, _B_FIRST + 2, q, q, False, context)
        var eigenvalues = _float_array(plan, call, _B_FIRST + 3, 1, q, True, context)
        var eigenvectors = _float_array(plan, call, _B_FIRST + 4, q, q, False, context)
        km_nys_fit_pack(u, components, indices.value, normalization, eigenvalues, eigenvectors, sweeps)
        _ = indices^
    else:
        var weights = _float_array(plan, call, _B_FIRST, d, q, False, context)
        var offset = _float_array(plan, call, _B_FIRST + 1, 1, q, True, context)
        km_rbf_fit_pack(u, weights, offset, sigma, scale)
    kernel_public_fit_complete(model, PythonObject(None))


def kernel_approx_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`.
    The caller frees it (`member_free`)."""
    var nystroem = plan.kind == 0
    var d = km_int(family_field(fields, "n_features_in_"), "n_features_in_")
    var scalars = List[Float64](length=12, fill=0.0)
    scalars[0] = Float64(plan.kind)
    var pins = List[ArrayPin]()
    var views = List[MemberMatrix]()
    var q = 0
    var seed = 0
    if nystroem:
        var kp = _km_params(fields, False, context)
        var components_pin = ArrayPin()
        var components = admit_family_meta(family_field(fields, "components_"), 2, "components_", context,
            components_pin)
        q = components.source.rows
        var indices_pin = ArrayPin()
        var indices = _km_i32_snapshot(family_field(fields, "component_indices_"), q, context, indices_pin)
        var normalization_pin = ArrayPin()
        var normalization = admit_family_meta(family_field(fields, "normalization_"), 2, "normalization_", context,
            normalization_pin)
        var eigenvalues_pin = ArrayPin()
        var eigenvalues = admit_family_meta(family_field(fields, "eigenvalues_"), 1, "eigenvalues_", context,
            eigenvalues_pin)
        var eigenvectors_pin = ArrayPin()
        var eigenvectors = admit_family_meta(family_field(fields, "eigenvectors_"), 2, "eigenvectors_", context,
            eigenvectors_pin)
        scalars[1] = Float64(kp.kernel.kernel)
        scalars[2] = Float64(kp.kernel.degree)
        scalars[3] = kp.kernel.gamma
        scalars[4] = kp.kernel.coef0
        scalars[7] = Float64(km_int(family_field(fields, "sweeps_"), "sweeps_"))
        seed = kp.seed
        views.append(MemberMatrix(components.source.addr, q, d))
        views.append(MemberMatrix(indices.source.addr, 1, q, MEMBER_I32))
        views.append(MemberMatrix(normalization.source.addr, q, q))
        views.append(MemberMatrix(eigenvalues.source.addr, 1, q))
        views.append(MemberMatrix(eigenvectors.source.addr, q, q))
        pins.append(components_pin^)
        pins.append(indices_pin^)
        pins.append(normalization_pin^)
        pins.append(eigenvalues_pin^)
        pins.append(eigenvectors_pin^)
    else:
        var params_in = km_tuple(family_field(fields, "_params"), 2, "_params")
        var weights_pin = ArrayPin()
        var weights = admit_family_meta(family_field(fields, "random_weights_"), 2, "random_weights_", context,
            weights_pin)
        q = weights.source.cols
        var offset_pin = ArrayPin()
        var offset = admit_family_meta(family_field(fields, "random_offset_"), 1, "random_offset_", context,
            offset_pin)
        if weights.source.rows != d or offset.count != q:
            raise Error("ValueError: RBFSampler fitted arrays do not match the fitted dimensions")
        scalars[1] = 2.0
        scalars[3] = km_number(params_in[0], "gamma", context)
        scalars[8] = km_number(family_field(fields, "sigma_"), "sigma_", context)
        scalars[9] = km_number(family_field(fields, "scale_"), "scale_", context)
        seed = km_int(params_in[1], "random_state")
        views.append(MemberMatrix(weights.source.addr, d, q))
        views.append(MemberMatrix(offset.source.addr, 1, q))
        pins.append(weights_pin^)
        pins.append(offset_pin^)
    scalars[5] = Float64(q)
    scalars[6] = Float64(d)
    scalars[10] = Float64(seed & 0xFFFFFFFF)
    scalars[11] = Float64(seed >> 32)
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 12, MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        for i in range(len(views)):  # driver-loop: over the kind's fitted blocks (two or five)
            call.block = _B_FIRST + i
            call.x = views[i]
            if i == len(views) - 1:
                call.flags = MEMBER_IMPORT_DONE
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = pins^
    _ = len(scalars)
    return call.state


# ================================================================ THE PUBLIC DOOR
# (lane typed-core-L2, wave 4b, 2026-12-04: Python out of the core). The public
# Nystroem and RBFSampler fit / fit_transform / transform (and the multi-GPU
# drivers' Nystroem fit / transform, bindings/kernel_methods_native_door.mojo)
# are UNPACK -> member_call -> PACK over THIS family's member
# (kernel_methods/kernel_approx_member.mojo), with THE VIEW HOLD
# (bindings/member_held_view_door.mojo, the recipe of lane typed-core-L1).
# UNPACK keeps the old door's admissions, refusals, the clamp warning and their
# order (bindings/kernel_methods_boundary_unpack.mojo `km_nys_fit_unpack` /
# `km_rbf_fit_unpack`; the envelope's finite test of RBFSampler's X); the
# member is told so (`MEMBER_X_TESTED`) and scans nothing again. RUN is the
# member over the same provider operations: Nystroem fit (8, or the pointer
# fit 9), fit_transform's one entry (7) where the flag word has it, transform
# (10); RBFSampler gamma='scale''s limbs (16), fit (11), transform (12) and,
# in a KM_FAST_RBF_RESIDENT build, the resident fit_transform (17: the request
# the `fast` door handed its list entry). A `fast` binding runs the image's
# own table (`kernel_approx_device_route`), whose bodies are its list
# entries'. THE BLOCK LIST: Nystroem components_ -> FAMILY+0,
# component_indices_ -> FAMILY+1 (int32), normalization_ -> FAMILY+2,
# eigenvalues_ -> FAMILY+3, eigenvectors_ -> FAMILY+4; RBFSampler
# random_weights_ -> FAMILY+0, random_offset_ -> FAMILY+1: all views, all
# compared (the old transform read each of them by address on every call).
# The scalars the old transform read per call (`_kernel_params`, `sweeps_`;
# `_params`, `sigma_`, `scale_`) are the key's words (`_ka_key_words`, w7
# round 2): a hand-assigned one is a miss and one import, as the old door saw it.
# Old door code deleted (recoverable at 4779b1e612): bindings/kernel_methods_native_door.mojo
# `_nys_fit`, `_nys_transform`, `_rbf_fit`, `_rbf_transform`; bindings/kernel_methods_boundary_unpack.mojo
# `km_nys_transform_unpack`, `km_rbf_transform_unpack`, the list / pointer / joint entry selection of
# `km_nys_fit_unpack` and `km_rbf_fit_unpack`.


def _ka_field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without
    one: a miss, never a refusal here."""
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _ka_key_words(fields: PythonObject, kind: Int, context: PythonObject) -> List[Float64]:
    """THE VIEW HOLD's scalar words: the fitted scalars the old transform read on every call (f2ed0dbf1e
    bindings/kernel_methods_boundary_unpack.mojo `km_nys_transform_unpack` :551, :568: `_kernel_params`,
    `sweeps_`; `km_rbf_transform_unpack` :646-660: `_params`, `sigma_`, `scale_`), so a hand-assigned one is a
    miss and one import that reads it, as the old door saw the write. A field that cannot be read gives no words
    (a miss: the import then raises its own refusal). w7 round 2 (R2-SVM): before, no word was compared and an
    assigned `sigma_` / `scale_` / `_params` was never seen."""
    var words = List[Float64]()
    try:
        if kind == 0:
            var kp = _km_params(fields, False, context)
            words = [Float64(kp.kernel.kernel), Float64(kp.kernel.degree), kp.kernel.gamma, kp.kernel.coef0,
                     Float64(kp.seed), Float64(km_int(family_field(fields, "sweeps_"), "sweeps_"))]
        else:
            var params_in = km_tuple(family_field(fields, "_params"), 2, "_params")
            words = [km_number(params_in[0], "gamma", context), Float64(km_int(params_in[1], "random_state")),
                     km_number(family_field(fields, "sigma_"), "sigma_", context),
                     km_number(family_field(fields, "scale_"), "scale_", context)]
    except:
        words = List[Float64]()
    return words^


def _ka_key_keep(owner: PythonObject, fields: PythonObject, kind: Int, context: PythonObject) raises:
    """The owner's scalar words (`_ka_key_words`) of the fields as published (a fit's scalars, or an import's
    fields as the model has them), once per fit or import."""
    owner.downcast_value_ptr[MemberHeldOwner]()[].words = _ka_key_words(fields, kind, context)


def _ka_public_plan(model: PythonObject, fields: PythonObject, binding: PythonObject, var route: KmRoute,
    context: PythonObject, kind: Int, var words: List[Float64], mut pins: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's binding: the plan its held state
    was made with (a refit resolves nothing; `pins` are that owner's), else
    resolved ONCE here (the route, the table, the member entry); `words`
    are this fit's (or this import's) NEW words."""
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
    else:
        var resolved = kernel_approx_device_route(fields, binding, route^)
        plan.family = MEMBER_FAMILY_KERNEL_APPROX
        plan.kind = kind
        plan.route = resolved.route
        plan.member = member_resolve_family(MEMBER_FAMILY_KERNEL_APPROX, plan.route)
        pins = resolved.pins
    plan.params = words^
    return plan^


def _ka_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, binding: PythonObject,
    plan: MemberPlan, state: Int, pins: PythonObject, fit: Bool, var u: KmUnpacked) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write) and point the fitted array fields at views of its blocks; `fit`:
    also the fitted scalars, in the old door's order (`km_nys_fit_pack` /
    `km_rbf_fit_pack`). The import fallback (`fit` False) re-points the array
    fields only. Returns the owner."""
    var nk = svm_keys()
    var nystroem = plan.kind == 0
    var call = MemberCall(plan.route, state)
    var views = List[Int]()
    var q = 0
    var d = 0
    var sweeps = 0
    var gamma = 0.0
    var sigma = 0.0
    var scale = 0.0
    try:
        var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=_export(plan, call, MEMBER_BLOCK_SCALARS).data)
        gamma = s[3]
        q = Int(s[5])
        d = Int(s[6])
        sweeps = Int(s[7])
        sigma = s[8]
        scale = s[9]
        for i in range(5 if nystroem else 2):  # driver-loop: over the kind's fitted blocks (two or five)
            views.append(_export(plan, call, _B_FIRST + i).data)
    except error:
        member_free(plan, call)
        raise error^
    var addresses = views^
    # THE OBJECT FORM (bindings/member_held_view_door.mojo): the owner first, the views, then their keys (data
    # address and identity of each published view, the root of its base chain), in `_ka_hold`'s order.
    var owner = member_held_object_keep(model, binding, context, pins, plan, state, List[Float64]())
    var keys = List[Int](capacity=10)
    # mojolearn Arrays with or without NumPy, as the old door published them (f2ed0dbf1e
    # bindings/kernel_methods_boundary_pack.mojo `km_matrix` / `km_vector`: `family_array`; the class docstrings
    # say "Array"). w7 round 2 (R2-SVM): these were `member_view_array`, an ndarray when NumPy is connected.
    if nystroem:
        var components = member_view_native_array(owner,addresses[0], q, d, "<f4", context)
        var indices = member_view_native_array(owner,addresses[1], q, 0, "<i4", context)
        var normalization = member_view_native_array(owner,addresses[2], q, q, "<f4", context)
        var eigenvalues = member_view_native_array(owner,addresses[3], q, 0, "<f4", context)
        var eigenvectors = member_view_native_array(owner,addresses[4], q, q, "<f4", context)
        member_held_key(keys, components, addresses[0])
        member_held_key(keys, indices, addresses[1])
        member_held_key(keys, normalization, addresses[2])
        member_held_key(keys, eigenvalues, addresses[3])
        member_held_key(keys, eigenvectors, addresses[4])
        member_held_view_identify(owner, keys, List[Int]())
        if not fit:
            py_setitem(fields, nk[].k_components_, components)
            py_setitem(fields, nk[].k_component_indices_, indices)
            py_setitem(fields, nk[].k_normalization_, normalization)
            py_setitem(fields, nk[].k_eigenvalues_, eigenvalues)
            py_setitem(fields, nk[].k_eigenvectors_, eigenvectors)
            _ka_key_keep(owner, fields, 0, context)
            return owner
        u.cols = d
        km_nys_fit_pack(u, components, indices, normalization, eigenvalues, eigenvectors, sweeps)
        _ka_key_keep(owner, fields, 0, context)
        return owner
    var weights = member_view_native_array(owner,addresses[0], d, q, "<f4", context)
    var offset = member_view_native_array(owner,addresses[1], q, 0, "<f4", context)
    member_held_key(keys, weights, addresses[0])
    member_held_key(keys, offset, addresses[1])
    member_held_view_identify(owner, keys, List[Int]())
    if not fit:
        py_setitem(fields, nk[].k_random_weights_, weights)
        py_setitem(fields, nk[].k_random_offset_, offset)
        _ka_key_keep(owner, fields, 1, context)
        return owner
    u.cols = d
    u.kernel.gamma = gamma  # gamma='scale': the member's resolved value, as the old door's RUN wrote it
    km_rbf_fit_pack(u, weights, offset, sigma, scale)
    _ka_key_keep(owner, fields, 1, context)
    return owner


def kernel_approx_public_fit(model: PythonObject, binding: PythonObject, kind: Int, transform: Bool,
    context: PythonObject, x_meta: ArrayMetadata, x_pin: ArrayPin) raises -> PythonObject:
    """`Nystroem.fit(X)` (kind 0) / `RBFSampler.fit(X)` (kind 1); with
    `transform`, `fit_transform(X)`: returns the transform of X, written by
    the same member FIT (`fit_output`), else the model. UNPACK as the old door
    (same refusals, the clamp warning, in the same order), a NEW member state
    fitted with the GIL released, PACK as views."""
    classical_connect_numpy(context)
    var fields = py_fields(model)
    var u = KmUnpacked(KmRoute(PythonObject(None), PythonObject(None), 0, 0), fields)
    if kind == 0:
        u = km_nys_fit_unpack(model, binding, context, x_meta)
    else:
        u = km_rbf_fit_unpack(model, binding, context, x_meta)
    var n = u.rows
    var d = u.cols
    var q = u.count
    var words = List[Float64](length=9, fill=0.0)
    words[0] = Float64(kind)
    words[1] = Float64(u.kernel.kernel) if kind == 0 else 2.0
    words[2] = Float64(u.kernel.degree) if kind == 0 else 3.0
    # A resolved gamma (UNPACK's `_km_gamma`: None is 1 / n_features), or RBFSampler's gamma='scale'
    # (the member computes it from the provider's exact limbs, as the old door's RUN did).
    words[3] = 2.0 if u.scaled else 0.0
    words[4] = u.kernel.gamma
    words[5] = u.kernel.coef0
    words[6] = Float64(q)  # Nystroem: already min(n_components, rows), warned in UNPACK
    words[7] = Float64(u.seed & 0xFFFFFFFF)
    words[8] = Float64(u.seed >> 32)
    var pins = PythonObject(None)
    var plan = _ka_public_plan(model, fields, binding, KmRoute(u.route.binding, u.route.native, u.route.flags,
        u.route.provider_id), context, kind, words^, pins)
    var result = PythonObject(None)
    var dst = 0
    if transform:
        var joint_dst = km_matrix(n, q, context)
        dst = joint_dst.address
        result = joint_dst.value
    var call = member_new(plan)
    call.x = MemberMatrix(x_meta.source.addr, n, d)
    call.flags = MEMBER_X_TESTED
    if transform:
        call.fit_output = MEMBER_OP_TRANSFORM
        call.dst = MemberMatrix(dst, n, q)
    try:
        _ka_released(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    # X is read by the fit only: alive until it returned.
    _ = x_meta
    _ = x_pin
    _ = _ka_pack_views(model, fields, context, binding, plan, call.state, pins, True, u^)
    if transform:
        return result
    return model


def _ka_hold(model: PythonObject, fields: PythonObject, binding: PythonObject, var route: KmRoute,
    context: PythonObject, kind: Int) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while every fitted array field
    is still its block's view; else (unpickle, clone, an assigned array) the
    fitted fields imported ONCE (`kernel_approx_member_state`), kept, and the
    array fields re-pointed to the new state's views."""
    var nk = svm_keys()
    var keys = List[Int](capacity=10)
    if kind == 0:
        var components = py_get(fields, nk[].k_components_)
        member_held_key(keys, components, _ka_field_address(components))
        var indices = py_get(fields, nk[].k_component_indices_)
        member_held_key(keys, indices, _ka_field_address(indices))
        var normalization = py_get(fields, nk[].k_normalization_)
        member_held_key(keys, normalization, _ka_field_address(normalization))
        var eigenvalues = py_get(fields, nk[].k_eigenvalues_)
        member_held_key(keys, eigenvalues, _ka_field_address(eigenvalues))
        var eigenvectors = py_get(fields, nk[].k_eigenvectors_)
        member_held_key(keys, eigenvectors, _ka_field_address(eigenvectors))
    else:
        var weights = py_get(fields, nk[].k_random_weights_)
        member_held_key(keys, weights, _ka_field_address(weights))
        var offset = py_get(fields, nk[].k_random_offset_)
        member_held_key(keys, offset, _ka_field_address(offset))
    var held = member_held_object_view(model, binding, context, keys, _ka_key_words(fields, kind, context))
    if held.published:
        return held^
    # The import's NEW words: the kind, the fitted kernel words and the
    # fitted component count (the transform's width, `kernel_approx_public_transform`);
    # the import's SCALARS block sets the fitted gamma and width.
    var words = List[Float64](length=9, fill=0.0)
    words[0] = Float64(kind)
    words[1] = 2.0
    words[2] = 3.0
    words[6] = Float64(len(py_get(fields, nk[].k_components_ if kind == 0 else nk[].k_random_offset_)))
    if kind == 0:
        var kp = _km_params(fields, False, context)
        words[1] = Float64(kp.kernel.kernel)
        words[2] = Float64(kp.kernel.degree)
        words[4] = kp.kernel.gamma
        words[5] = kp.kernel.coef0
        words[7] = Float64(kp.seed & 0xFFFFFFFF)
        words[8] = Float64(kp.seed >> 32)
    var pins = PythonObject(None)
    var plan = _ka_public_plan(model, fields, binding, route^, context, kind, words^, pins)
    var state = kernel_approx_member_state(model, fields, context, PythonObject(None), plan)
    var u = KmUnpacked(KmRoute(PythonObject(None), PythonObject(None), 0, 0), fields)
    var owner = _ka_pack_views(model, fields, context, binding, plan, state, pins, False, u^)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def kernel_approx_public_transform(model: PythonObject, binding: PythonObject, kind: Int, context: PythonObject,
    x_meta: ArrayMetadata, x_pin: ArrayPin) raises -> PythonObject:
    """`Nystroem.transform(X)` (kind 0): K(X, components_) @ normalization_.T;
    `RBFSampler.transform(X)` (kind 1): scale_ * cos(X @ random_weights_ +
    random_offset_). RUN by the held state into a new float32 array."""
    classical_connect_numpy(context)
    var where = String("Nystroem") if kind == 0 else String("RBFSampler")
    var fields = py_fields(model)
    var nk = svm_keys()
    if not py_contains(fields, nk[].k_components_ if kind == 0 else nk[].k_random_weights_):
        raise Error("mojolearn " + where + ": call fit before transform")
    # The old width refusal against the fitted n_features_in_, first (f2ed0dbf1e
    # bindings/kernel_methods_boundary_unpack.mojo `km_nys_transform_unpack` :542-543, `km_rbf_transform_unpack`
    # :640-641); the member's own check comes after the route and the chi2 sign test.
    km_check_features(x_meta.source.cols, km_int(family_field(fields, "n_features_in_"), "n_features_in_"), where)
    var route = km_extension(fields, binding, where, context)
    var held = _ka_hold(model, fields, binding, route^, context, kind)
    var m = x_meta.source.rows
    var d = x_meta.source.cols
    if kind == 0:
        # The chi2 kernels' negative-input refusal, before any device work (the
        # old UNPACK's `_km_chi2_input`; the member's own scan is skipped).
        _km_chi2_input(x_meta, Int(held.plan.params[1]), where)
    # The fitted component count: the held plan's NEW word (the fit's
    # min(n_components, rows), or the import's fitted count).
    var q = Int(held.plan.params[6])
    var dst = km_matrix(m, q, context)
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(x_meta.source.addr, m, d)
    call.dst = MemberMatrix(dst.address, m, q)
    call.flags = MEMBER_X_TESTED
    _ka_released(held.plan.member, MEMBER_OP_TRANSFORM, call)
    # The held state and X outlive RUN.
    _ = held.keeper
    _ = x_meta
    _ = x_pin
    return dst.value
