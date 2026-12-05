# SPDX-License-Identifier: Apache-2.0
"""KernelPCA's public fit, fit_transform and transform: UNPACK -> the
XNEIGHBORS member, kind 3 (core/xneighbors_member.mojo `_kp_fit`,
`_kp_transform`) -> PACK (lane L4d, wave 6). The member is the only
implementation: the door's own RUN (its dense prepare, eigensolve, alpha and
query calls through bindings/kpca_descriptor_boundary_door.mojo
`kpca_run_*`) is deleted, recoverable at 742af83e5c. Same kernels, same
requests, same order: the member runs `KPCADenseFit`, `KPCANativeDriver.eigen`,
`KPCANeighborDriver.alpha` / `.fused_query` and `KPCACenteredQuery` over the
same connection records (x_decomp/kpca_descriptor_boundary_run.mojo).

THE VIEW HOLD, object form (bindings/member_held_view_door.mojo):
  * fit: NEW + FIT into a new state; eigenvalues_, eigenvectors_, `_fit_cols`
    and `_fit_all` are views of its blocks (the door copied them into fresh
    arrays); `_fit_X` is the admitted X (the caller's own array when it was
    admitted without a copy, as before), BORROWED by the state and pinned by
    the owner. A fit that keeps no component publishes the door's two fresh
    empty arrays, pinned.
  * key: (data address, identity) of the five arrays every transform reads
    (`_fit_X`, eigenvectors_, eigenvalues_, `_fit_cols`, `_fit_all`; an array
    with no word keys address 0: its identity, pinned by the owner, is the
    key), and the words of the estimator's decomposition route (device,
    connection, mode, eigensolver connection).
  * transform: every read, admission and check of the old door, in its order
    (the five fields admitted as float32 with their finite scan, the route,
    the alpha check, the kernel, gamma, coef0, degree, the cover and width
    checks, the kernel code); then the hold and ONE member call
    (KPCA_QUERY_CURRENT): the scaled alphas from the current eigenpair words
    at every call, as the door (an in-place write to eigenvectors_ reaches the
    next transform), with the kernel words the door read this call.
  * miss (load, unpickle, clone, an assigned fitted array, a route change):
    the five admitted arrays imported ONCE into a new state and the five
    fields re-pointed to its views (the recipe's case (a)).

SERIAL BY NATURE: one public call; the kernels run inside the member.
"""
from core.mode_answer import MODE_FAMILY_KPCA, answer_mode_word
from core.device_route import DeviceRoute, device_mode_word, device_vendor_code
from core.entry_table import EntryRef, entry_ref_word
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE, MEMBER_F64,
)
from core.member_families import MEMBER_FAMILY_XNEIGHBORS
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_get, py_type, py_fields, py_setitem, py_contains, py_item
from bindings.classical_arrays_door import classical_address, classical_typed_native
from bindings.admitted_input_unpack import AdmittedX, admit_f32
from bindings.decomp_inputs_unpack import decomp_admit
from bindings.decomp_owner_common_unpack import decomp_attr
from bindings.decomp_scalar_admission_unpack import decomp_scalar_admit, decomp_scalar_repr
from bindings.decomp_scalar_compare_unpack import decomp_name_admitted
from bindings.decomp_truth_boundary_unpack import decomp_truth
from bindings.member_held_view_door import (
    MemberHeldView, member_held_key, member_held_object_keep, member_held_view_identify, member_held_object_view,
    member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from x_decomp.kpca_run import (
    kpca_gamma, kpca_check_precomputed_fit, kpca_check_precomputed_query, kpca_check_query_features,
    kpca_check_query_cover, kpca_check_alpha,
)
from x_decomp.kpca_member_words import (
    KPCA_MEMBER_KIND, KPCA_BLOCK_ROWS, KPCA_BLOCK_VALUES, KPCA_BLOCK_VECTORS, KPCA_BLOCK_COLUMNS, KPCA_BLOCK_TOTAL,
    KPCA_BLOCK_GAMMA, KPCA_QUERY_CURRENT, KPCA_FIT_ALPHAS, KPCA_QUERY_WORDS,
)
from x_decomp.descriptor_schema import XD_OPERATION_COUNT
from x_neighbors.descriptor_schema import XN_OPERATION_COUNT
from bindings.kpca_keys_unpack import KpcaKeys, kpca_keys
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from core.kpca_native_api import KPCA_NATIVE_COUNT
from core.kpca_native_plan import KPCAFitRoute, KPCA_PRECOMPUTED, kpca_shape
from bindings.decomp_device_route_door import (
    DecompRoute, decomp_route_hit, decomp_route_keep, decomp_route_resolve_device, decomp_route_on_cpu_image,
    decomp_route_expected_vendor,
)
from bindings.kpca_descriptor_boundary_door import kpca_near_connection, kpca_decomp_connection
from x_decomp.kpca_descriptor_boundary_run import (
    kpca_resident, kpca_near_driver, kpca_decomp_driver, kpca_decomp_reduction,
)

#: The held keys table: one slot fetch per door call, passed down by pointer.
comptime KpcaKeysPtr = UnsafePointer[KpcaKeys, MutUntrackedOrigin]


def _field(fields: PythonObject, key: PythonObject) raises -> PythonObject:
    """`fields[key]` (a held key) after the live-key admission."""
    lifecycle_admit_fields(fields)
    return py_item(fields, key)


def _attr(model: PythonObject, fields: PythonObject, name: String) raises -> PythonObject:
    lifecycle_admit_fields(fields)
    return decomp_attr(model, fields, name)


def _int(value: PythonObject, context: PythonObject) raises -> Int:
    decomp_scalar_admit(value, context)
    return Int(py=py_call(builtin_types()[].t_int, value))


def _float(value: PythonObject, context: PythonObject) raises -> Float64:
    decomp_scalar_admit(value, context)
    return Float64(py=py_call(builtin_types()[].t_float, value))


def _name(value: PythonObject, name: String, context: PythonObject) raises -> Bool:
    decomp_scalar_admit(value, context)
    return decomp_name_admitted(value, name)


def _f32(rows: Int, cols: Int, context: PythonObject, nk: KpcaKeysPtr, vector: Bool = False) raises -> PythonObject:
    return classical_typed_native(kpca_shape(rows, cols, vector), "<f4", py_item(context, nk[].k_output_context))


def _address(value: PythonObject) raises -> Int:
    return Int(py=classical_address(value))


def _mode(fields: PythonObject, context: PythonObject, nk: KpcaKeysPtr) raises -> String:
    lifecycle_admit_fields(fields)
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    if py_type(mode) is not py_type(PythonObject("")):
        raise Error("numeric_mode must be fast, identical or None")
    var name = String(mode)
    if name != "identical" and name != "fast":
        name = String(py_call(py_call(mode.strip).lower))
        if name != "identical" and name != "fast":
            raise Error("numeric_mode must be fast, identical or None")
    answer_mode_word(name, MODE_FAMILY_KPCA)
    return name^


def _kpca_route(model: PythonObject, fields: PythonObject, context: PythonObject) raises -> DecompRoute:
    """The estimator's resolved route (bindings/decomp_device_route_door.mojo,
    the one `DeviceRouteOwner`): `connection` is the neighbors image pair,
    `extra` the eigensolver image (-1 when it did not connect), of the device
    set or of the CPU image. A hit is the mode read, one record read and
    three pointer compares; the device is read once, on a miss. Replaces the
    per-call mode word, three table reads, provider lookups and vendor
    compares of `kpca_near_connection` / `kpca_decomp_connection`."""
    var nk = kpca_keys()
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    var hit = decomp_route_hit(model, mode, context)
    if hit.found:
        return hit.route
    var name = _mode(fields, context, nk)
    var tier = 1 if name == "identical" else 0
    var device = decomp_route_resolve_device(fields, tier, context)
    var cpu_image = decomp_route_on_cpu_image(device, context)
    var vendor = decomp_route_expected_vendor(device, context)
    var near = kpca_near_connection(name, cpu_image, vendor, context)
    var decomp = -1
    try:
        decomp = kpca_decomp_connection(name, cpu_image, vendor, context)
    except ignored:
        decomp = -1
    var route = DecompRoute(device, near, tier, decomp)
    decomp_route_keep(model, route, mode, context, PythonObject(None))
    return route


def _kpca_decomp_refused(route: DecompRoute, context: PythonObject) raises -> Int:
    """The refusal path of a fit whose route holds no eigensolver image."""
    var name = String("identical") if route.mode == 1 else String("fast")
    return kpca_decomp_connection(name, decomp_route_on_cpu_image(route.device, context),
        decomp_route_expected_vendor(route.device, context), context)


def kpca_route_vendor(model: PythonObject, context: PythonObject) raises -> String:
    """`vendor_used`: `cpu` for an estimator whose route is the CPU image,
    else this installation's vendor word (the route's images were admitted
    against it at resolution)."""
    var route = _kpca_route(model, py_fields(model), context)
    return decomp_route_expected_vendor(route.device, context)


def kpca_route_numeric_mode(model: PythonObject, context: PythonObject) raises -> String:
    """`numeric_mode_used` (lane mode-readback-2): the tier word of the
    estimator's resolved route (`identical` or `fast`): the tier its images
    were admitted against at resolution (`kpca_near_connection` refuses an
    image whose compiled mode differs). Metadata, in no loop."""
    var route = _kpca_route(model, py_fields(model), context)
    return device_mode_word(route.mode)


def _kernels(context: PythonObject, nk: KpcaKeysPtr) raises -> PythonObject:
    var table = py_item(context, nk[].k_kpca_kernels)
    lifecycle_admit_fields(table)
    return table


def _kind(kernel: PythonObject, context: PythonObject, nk: KpcaKeysPtr) raises -> Int:
    # The import-connected name table belongs to UNPACK. Keys and the input
    # scalar are admitted before hashing, and RUN receives only a native code.
    var value = py_item(_kernels(context, nk), kernel)
    if py_type(value) is not py_type(PythonObject(0)):
        raise Error("TypeError: KernelPCA kernel codes require exact native integers")
    return Int(py=value)


def kpca_kernel_unpack(kernel: PythonObject, fields: PythonObject, callable_fn: PythonObject, context: PythonObject,
                       nk: KpcaKeysPtr) raises -> Bool:
    """The kernel's admission, in its order and words (the door's fit and the member admission
    providers/python/member_xneighbors_boundary_door.mojo `_kpca_admit` each wrote it): a native kernel name or
    'precomputed', no learned pre-image, no kernel_params. Returns `precomputed`. `kernel` is the caller's read of
    `fields["kernel"]` (its first read, as before); `callable_fn` is builtins.callable as the caller already holds it."""
    if Bool(py=py_call(callable_fn, kernel)):
        raise Error("NotImplementedError: KernelPCA: callable kernels require a native kernel name")
    var precomputed = _name(kernel, "precomputed", context)
    if not py_contains(_kernels(context, nk), kernel) and not precomputed:
        raise Error("NotImplementedError: KernelPCA: kernel=" + decomp_scalar_repr(kernel, context) + " is not implemented")
    if decomp_truth(_field(fields, nk[].k_fit_inverse_transform), context):
        raise Error("NotImplementedError: KernelPCA: fit_inverse_transform=True is not implemented (the learned pre-image map that inverse_transform needs); construct KernelPCA with fit_inverse_transform=False")
    if decomp_truth(_field(fields, nk[].k_kernel_params), context):
        raise Error("NotImplementedError: KernelPCA: kernel_params is not implemented")
    return precomputed


def kpca_member_route(route: DecompRoute, decomp: Int, context: PythonObject) raises -> DeviceRoute:
    """The member route of the estimator's resolved decomposition `route`
    (`_kpca_route`): `entry` = the neighbors connection's x_neighbors entry,
    `second` / `third` = the eigensolver connection `decomp`'s KernelPCA and
    reduction entries (absent for `decomp` < 0: a transform reads only
    `entry`), the route's (mode, vendor) words. A vendor word that names no
    accelerator is refused in the loader's words. Shared by the public
    adapter below and the member admission
    (providers/python/member_xneighbors_boundary_door.mojo `_kpca_admit`).
    Three connection-table reads, once per fit or import."""
    var vendor_word = decomp_route_expected_vendor(route.device, context)
    var vendor = device_vendor_code(vendor_word)
    if vendor < 0:
        raise Error("ImportError: mojolearn: the KernelPCA decomposition image was compiled with NO accelerator "
            + "target (its vendor read-back says '" + vendor_word + "'); it cannot run a kernel anywhere. Rebuild "
            + "it on a box with the GPU present.")
    var built = DeviceRoute(route.device)
    built.mode = route.mode
    built.vendor = vendor
    built.entry = EntryRef(kpca_near_driver(route.connection).native.entry,
        entry_ref_word(built.mode, vendor, XN_OPERATION_COUNT))
    if decomp >= 0:
        built.second = EntryRef(kpca_decomp_driver(decomp).entry, entry_ref_word(built.mode, vendor, KPCA_NATIVE_COUNT))
        built.third = EntryRef(kpca_decomp_reduction(decomp), entry_ref_word(built.mode, vendor, XD_OPERATION_COUNT))
        built.has_second = True
        built.has_third = True
    return built^


def _kpca_plan(model: PythonObject, context: PythonObject, route: DecompRoute, decomp: Int) raises -> MemberPlan:
    """The member plan of one fit or import: `kpca_member_route` of the
    estimator's route, and the member entry resolved ONCE per estimator (the
    held owner's while its route has this mode and vendor, else
    `member_resolve_family`)."""
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_XNEIGHBORS
    plan.kind = KPCA_MEMBER_KIND
    plan.route = kpca_member_route(route, decomp, context)
    var prior = member_held_route_plan(model, context, context)
    if (prior.published and prior.plan.family == MEMBER_FAMILY_XNEIGHBORS and prior.plan.kind == KPCA_MEMBER_KIND
            and prior.plan.route.mode == plan.route.mode and prior.plan.route.vendor == plan.route.vendor):
        plan.member = prior.plan.member
    else:
        plan.member = member_resolve_family(MEMBER_FAMILY_XNEIGHBORS, plan.route)
    _ = prior^
    return plan^


@always_inline
def _kpca_key(mut keys: List[Int], value: PythonObject, address: Int, words: Int) raises:
    """One compared array's key: its data address and identity; an array with
    no word keys address 0 (the owner pins it: its identity is the key)."""
    member_held_key(keys, value, address if words > 0 else 0)


def _kpca_route_words(route: DecompRoute) -> List[Float64]:
    """The hold's words: the estimator's resolved decomposition route (a
    changed mode or device resolves another route: the held state's member
    route is that route's)."""
    var words: List[Float64] = [Float64(route.device), Float64(route.connection), Float64(route.mode),
        Float64(route.extra)]
    return words^


def _kpca_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, nk: KpcaKeysPtr,
    plan: MemberPlan, state: Int, fit_x: PythonObject, fit_address: Int, fit_features: Int,
    var words: List[Float64], fit: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the held owner (one record write) and
    publish eigenvalues_, eigenvectors_, `_fit_cols`, `_fit_all` as views of
    its blocks, in `kpca_fit`'s order of fields. `fit`: `_fit_X` is `fit_x`
    (the admitted X the state borrowed, at `fit_address`, `fit_features`
    wide; pinned by the owner) and n_features_in_ is written; else (the
    re-point after an import) `_fit_X` is a view of the imported rows block.
    No kept component: eigenvalues_ / eigenvectors_ are the door's fresh empty
    arrays (no word to view), pinned. On a failure before the owner exists the
    state is freed here."""
    var call = MemberCall(plan.route, state)
    var rows = 0
    var features = fit_features
    var kept = 0
    var rows_address = fit_address
    var values_address = 0
    var vectors_address = 0
    var columns_address = 0
    var total_address = 0
    var values = PythonObject(None)
    var vectors = PythonObject(None)
    var pins = PythonObject(None)
    try:
        call.block = KPCA_BLOCK_VALUES
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        values_address = call.dst.data
        kept = call.dst.cols
        call.block = KPCA_BLOCK_VECTORS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        vectors_address = call.dst.data
        rows = call.dst.rows
        if not fit:
            call.block = KPCA_BLOCK_ROWS
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
            rows_address = call.dst.data
            features = call.dst.cols
        call.block = KPCA_BLOCK_COLUMNS
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        columns_address = call.dst.data
        call.block = KPCA_BLOCK_TOTAL
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        total_address = call.dst.data
        if kept == 0:
            # The door's arrays of a fit that kept nothing (`_f32(kept, 0)`, `_f32(rows, kept)`).
            values = _f32(0, 0, context, nk, True)
            vectors = _f32(rows, 0, context, nk)
            pins = Python.tuple(context, fit_x, values, vectors)
        else:
            pins = Python.tuple(context, fit_x)
    except error:
        member_free(plan, call)
        raise error^
    var owner = member_held_object_keep(model, context, context, pins, plan, state, words^)
    var ocontext = py_item(context, nk[].k_output_context)
    if kept > 0:
        values = member_view_array(owner, values_address, kept, 0, "<f4", ocontext)
        vectors = member_view_array(owner, vectors_address, rows, kept, "<f4", ocontext)
    var fitted = fit_x if fit else member_view_array(owner, rows_address, rows, features, "<f4", ocontext)
    var columns = member_view_array(owner, columns_address, rows, 0, "<f4", ocontext)
    var total = member_view_array(owner, total_address, 1, 0, "<f4", ocontext)
    # The transform's key order: `_fit_X`, eigenvectors_, eigenvalues_, `_fit_cols`, `_fit_all`.
    var keys = List[Int](capacity=10)
    _kpca_key(keys, fitted, rows_address, rows * features)
    _kpca_key(keys, vectors, vectors_address, rows * kept)
    _kpca_key(keys, values, values_address, kept)
    _kpca_key(keys, columns, columns_address, rows)
    _kpca_key(keys, total, total_address, 1)
    member_held_view_identify(owner, keys, List[Int]())
    lifecycle_admit_fields(fields)
    py_setitem(fields, nk[].k_eigenvalues_, values)
    py_setitem(fields, nk[].k_eigenvectors_, vectors)
    py_setitem(fields, nk[].k__fit_X, fitted)
    py_setitem(fields, nk[].k__fit_cols, columns)
    py_setitem(fields, nk[].k__fit_all, total)
    if fit:
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(features))
    return owner


def _kpca_public_fit(model: PythonObject, source: PythonObject, context: PythonObject, nk: KpcaKeysPtr,
    fields: PythonObject) raises -> MemberHeldView:
    """`kpca_fit`'s UNPACK, in its order and words (the kernel admission, X,
    the precomputed shape, gamma and `_gamma`, the route and its eigensolver
    refusal, n_components, eigen_solver, the kernel code, degree and coef0
    off the resident route, remove_zero_eig), then NEW + FIT (GIL released)
    and PACK AS VIEWS. The held state, for fit_transform."""
    var kernel = _field(fields, nk[].k_kernel)
    var precomputed = kpca_kernel_unpack(kernel, fields, native_loaded_module("builtins").callable, context, nk)
    var x = decomp_admit(source, "KernelPCA", context)
    # The door's order: refused before `_gamma` is written (the member's own check of it is one compare more).
    kpca_check_precomputed_fit(precomputed, x.rows, x.cols)  # RUN
    var gamma_value = _field(fields, nk[].k_gamma)
    var gamma_given = gamma_value is not None
    var gamma_word = _float(gamma_value, context) if gamma_given else 0.0
    py_setitem(fields, nk[].k__gamma, PythonObject(kpca_gamma(gamma_given, gamma_word, x.cols)))  # RUN
    var device_route = _kpca_route(model, fields, context)
    var near = device_route.connection
    var decomp = device_route.extra
    if decomp < 0:
        # The eigensolver image did not connect at resolution: say why, in
        # the words and at the stage the per-call connection said it.
        decomp = _kpca_decomp_refused(device_route, context)
    var requested_value = _field(fields, nk[].k_n_components)
    var requested = -1 if requested_value is None else _int(requested_value, context)
    var auto = _name(_field(fields, nk[].k_eigen_solver), "auto", context)
    var kind = KPCA_PRECOMPUTED if precomputed else _kind(kernel, context, nk)
    var resident = kpca_resident(near)
    var degree = 0
    var coef0 = 0.0
    if not KPCAFitRoute(x.rows, requested, kind, auto, resident).resident and not precomputed:
        # The door's reads: off the resident route only, never for a precomputed fit.
        degree = _int(_field(fields, nk[].k_degree), context)
        coef0 = _float(_field(fields, nk[].k_coef0), context)
    # Read before the RUN here (the door read it between its prepare and its eigensolve): a refusal of it alone
    # has the same words; the member's FIT is one call.
    var remove_zero = decomp_truth(_field(fields, nk[].k_remove_zero_eig), context)
    var plan = _kpca_plan(model, context, device_route, decomp)
    var params: List[Float64] = [Float64(KPCA_MEMBER_KIND), Float64(kind), Float64(requested), 1.0 if auto else 0.0,
        1.0 if resident else 0.0, 1.0 if gamma_given else 0.0, gamma_word, Float64(degree), coef0,
        1.0 if remove_zero else 0.0, 0.0]
    plan.params = params^
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(x.address, x.rows, x.cols)
        with GILReleased(Python()):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        member_free(plan, call)
        raise error^
    var held = MemberHeldView()
    held.keeper = _kpca_pack_views(model, fields, context, nk, plan, call.state, x.array, x.address, x.cols,
        _kpca_route_words(device_route), True)
    held.state = call.state
    held.plan = plan^
    held.published = True
    _ = x  # borrowed by the state, pinned by the owner from here on
    return held^


def kpca_fit(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`KernelPCA.fit(X)`: the model."""
    var nk = kpca_keys()
    var fields = py_fields(model)
    _ = _kpca_public_fit(model, source, context, nk, fields)
    return model


def kpca_fit_transform(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`KernelPCA.fit_transform(X)`: the fit, then the door's own steps after
    it (eigenvectors_ and eigenvalues_ admitted as float32 with their finite
    scan, the alpha check), then the fitted rows' unscaled alphas (one member
    call, KPCA_FIT_ALPHAS) into a fresh rows x kept array. The door's second
    route read (a hit: the route the fit just used) is not repeated."""
    var nk = kpca_keys()
    var fields = py_fields(model)
    var held = _kpca_public_fit(model, source, context, nk, fields)
    var vectors = admit_f32(_attr(model, fields, "eigenvectors_"), 2, "eigenvectors_", context)
    var values = admit_f32(_attr(model, fields, "eigenvalues_"), 1, "eigenvalues_", context)
    kpca_check_alpha(values.rows, vectors.cols)  # RUN
    var dst = _f32(vectors.rows, vectors.cols, context, nk)
    var call = MemberCall(held.plan.route, held.state)
    call.dst = MemberMatrix(_address(dst), vectors.rows, vectors.cols)
    call.block = KPCA_FIT_ALPHAS
    try:
        with GILReleased(Python()):
            _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = vectors
        _ = values
        _ = held
        _ = dst
        raise released_error^
    _ = held.keeper  # the held owner (its state) through the member call above
    _ = vectors
    _ = values
    return dst


def _kpca_import(model: PythonObject, fields: PythonObject, context: PythonObject, nk: KpcaKeysPtr,
    route: DecompRoute, fitted: AdmittedX, vectors: AdmittedX, values: AdmittedX, columns: AdmittedX,
    total: AdmittedX, gamma: Float64, var words: List[Float64]) raises -> MemberHeldView:
    """A MISS: the five fields as this transform admitted them (no second
    read or admission) imported ONCE into a new state, kept, and the fields
    re-pointed to its views. The NEW words a fit alone reads are unread by an
    import (n_components, eigen_solver, remove_zero_eig, the resident word);
    the kernel words of a transform are the call's own (KPCA_QUERY_CURRENT).
    A block with no word is given a valid address of one spare word, never
    read (the member's view rule asks for an address)."""
    var plan = _kpca_plan(model, context, route, route.extra)
    var params: List[Float64] = [Float64(KPCA_MEMBER_KIND), 0.0, -1.0, 0.0, 0.0, 1.0, gamma, 0.0, 0.0, 0.0, 0.0]
    plan.params = params^
    var spare = List[Float32](length=1, fill=Float32(0.0))
    var nothing = Int(spare.unsafe_ptr())
    var held_gamma: List[Float64] = [gamma]
    var call = member_new(plan)
    try:
        call.block = KPCA_BLOCK_ROWS
        call.x = MemberMatrix(fitted.address if fitted.rows * fitted.cols > 0 else nothing, fitted.rows, fitted.cols)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = KPCA_BLOCK_VALUES
        call.x = MemberMatrix(values.address if values.rows > 0 else nothing, 1, values.rows)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = KPCA_BLOCK_VECTORS
        call.x = MemberMatrix(vectors.address if vectors.rows * vectors.cols > 0 else nothing, vectors.rows,
            vectors.cols)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = KPCA_BLOCK_COLUMNS
        call.x = MemberMatrix(columns.address if columns.rows > 0 else nothing, 1, columns.rows)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = KPCA_BLOCK_TOTAL
        call.x = MemberMatrix(total.address if total.rows > 0 else nothing, 1, total.rows)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = KPCA_BLOCK_GAMMA
        call.x = MemberMatrix(Int(held_gamma.unsafe_ptr()), 1, 1, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = spare^
    _ = held_gamma^
    var held = MemberHeldView()
    held.keeper = _kpca_pack_views(model, fields, context, nk, plan, call.state, PythonObject(None), 0, 0,
        words^, False)
    held.state = call.state
    held.plan = plan^
    held.published = True
    return held^


def kpca_transform(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """`KernelPCA.transform(X)`: the old door's reads, admissions and checks
    in its order (X; `_fit_X`; the route; eigenvectors_, eigenvalues_ and the
    alpha check; the kernel and the precomputed width; `_fit_cols`,
    `_fit_all`; `_gamma`, coef0, degree; the cover and feature-width checks;
    the kernel code), then THE VIEW HOLD and one member call
    (KPCA_QUERY_CURRENT, GIL released) into a fresh query rows x kept array."""
    var nk = kpca_keys()
    var fields = py_fields(model)
    var q = decomp_admit(source, "KernelPCA", context)
    var fit_x = _attr(model, fields, "_fit_X")
    var fitted = admit_f32(fit_x, 2, "_fit_X", context)
    var device_route = _kpca_route(model, fields, context)
    # The door's `_kpca_scaled_alphas` admissions (its alpha RUN is the member's, below).
    var vectors_field = _attr(model, fields, "eigenvectors_")
    var vectors = admit_f32(vectors_field, 2, "eigenvectors_", context)
    var values_field = _attr(model, fields, "eigenvalues_")
    var values = admit_f32(values_field, 1, "eigenvalues_", context)
    kpca_check_alpha(values.rows, vectors.cols)  # RUN
    var count = vectors.cols
    var kernel = _field(fields, nk[].k_kernel)
    var precomputed = _name(kernel, "precomputed", context)
    kpca_check_precomputed_query(precomputed, q.cols, fitted.rows)  # RUN
    var columns_field = _attr(model, fields, "_fit_cols")
    var columns = admit_f32(columns_field, 1, "_fit_cols", context)
    var total_field = _attr(model, fields, "_fit_all")
    var total = admit_f32(total_field, 1, "_fit_all", context)
    var gamma = _float(_attr(model, fields, "_gamma"), context)
    var coef0 = _float(_field(fields, nk[].k_coef0), context)
    var degree = _int(_field(fields, nk[].k_degree), context)
    # Rebound public storage must contain every word the existing
    # kernels read. Longer vectors retain their prior prefix behavior.
    kpca_check_query_cover(vectors.rows, fitted.rows, columns.rows, total.rows)  # RUN
    kpca_check_query_features(precomputed, q.cols, fitted.cols)  # RUN
    var kind = KPCA_PRECOMPUTED if precomputed else _kind(kernel, context, nk)
    # TOMBSTONE: MOJOLEARN_XN_OLD_ITEMS (unmeasured old-path arm; the tiled / resident / fused forms are the only forms) deleted 2026-12-02 by lane/owed-deletions; code recoverable at 3758b6481a.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_XN_OLD_ITEMS.patch
    var keys = List[Int](capacity=10)
    _kpca_key(keys, fit_x, fitted.address, fitted.rows * fitted.cols)
    _kpca_key(keys, vectors_field, vectors.address, vectors.rows * vectors.cols)
    _kpca_key(keys, values_field, values.address, values.rows)
    _kpca_key(keys, columns_field, columns.address, columns.rows)
    _kpca_key(keys, total_field, total.address, total.rows)
    var words = _kpca_route_words(device_route)
    var held = member_held_object_view(model, context, context, keys, words)
    if not held.published:
        held = _kpca_import(model, fields, context, nk, device_route, fitted, vectors, values, columns, total, gamma,
            words^)
    var dst = _f32(q.rows, count, context, nk)
    var current: List[Float64] = [Float64(kind), Float64(degree), gamma, coef0]
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(q.address, q.rows, q.cols)
    call.dst = MemberMatrix(_address(dst), q.rows, count)
    call.block = KPCA_QUERY_CURRENT
    call.params = Int(current.unsafe_ptr())
    call.param_count = KPCA_QUERY_WORDS
    try:
        with GILReleased(Python()):
            _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = columns
        _ = q
        _ = vectors
        _ = values
        _ = fitted
        _ = held
        _ = total
        _ = dst
        raise released_error^
    _ = current^
    _ = held.keeper  # the held owner (its state, blocks and pinned rows) through the member call above
    _ = q
    _ = fitted
    _ = vectors
    _ = values
    _ = columns
    _ = total
    return dst
