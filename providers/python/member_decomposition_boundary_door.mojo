# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Decomposition family (PCA, TruncatedSVD): its
place in `bindings/member_boundary_door.mojo` (recipe: MEMBER-ABI-V2.md;
RUN: core/decomposition_member.mojo). Kind 0 is PCA, kind 1 TruncatedSVD
(`_mojolearn_member = (31, kind)` on each class).

  * `decomposition_member_admit` (UNPACK, once per member): the estimator's
    own route through the decomposition resolver (`pca_route`, the
    TruncatedSVD door's `_route`: a hit is one record read), turned into the
    member's `DeviceRoute` (the native entries of its connections and their
    capability bits), and the nine parameter words of the member file. The
    parameter refusals are the estimators' own, in the order their fits
    raise the data-independent ones; the data-dependent ones (n_components
    against the shape, a wide 'full' fit) the member raises at its fit.
  * `decomposition_member_pack` (PACK): the fitted attributes of the
    estimator's own fit, from the member state's blocks.
  * `decomposition_member_state` (UNPACK): a member state from a fitted
    estimator.

SERIAL BY NATURE: one member's admission or publication (a few record reads
and five or six block copies); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.admitted_input_unpack import admit_x
from bindings.classical_arrays_door import classical_address
from bindings.classical_validate_unpack import classical_view
from providers.python.array_metadata_pyapi_door import ArrayPin, array_shape_once, array_metadata_once
from bindings.member_owner_unpack import MemberOwner
from bindings.py_balanced import py_call, py_get, py_item, py_type, py_setitem
from bindings.sequential_arrays_door import sequential_array, sequential_address
from bindings.pca_keys_unpack import pca_keys
from bindings.pca_descriptor_boundary_door import pca_route, PCA_PROVIDER_PINS
from bindings.decomp_device_route_door import DecompRoute, decomp_route_expected_vendor
from bindings.decomp_scalar_admission_unpack import decomp_scalar_admit, decomp_scalar_repr
from bindings.tsvd_descriptor_boundary_door import tsvd_connect, tsvd_provider
from bindings.tsvd_route_unpack import _route as tsvd_route, _decomp as tsvd_decomp, _algorithm as tsvd_algorithm
from bindings.tsvd_route_unpack import _int as tsvd_int, _f32 as tsvd_f32, _address as tsvd_address
from bindings.tsvd_route_unpack import _host_only as tsvd_host_only
from bindings.tsvd_route_unpack import _attr as tsvd_attr
from bindings.tsvd_keys_unpack import tsvd_keys
from bindings.py_balanced import py_fields, py_contains
from bindings.decomp_inputs_unpack import decomp_admit, decomp_input_copied
from bindings.decomp_csr_door import decomp_csr_capable
from x_decomp.tsvd_run import (
    _too_small as tsvd_too_small, tsvd_component_count, tsvd_normalizer_check, tsvd_fold_route, tsvd_csr_fit_route,
    tsvd_check_features, tsvd_check_components,
)
from core.decomposition_member import DECOMP_KIND_TSVD
from bindings.tsvd_owner_boundary_unpack import tsvd_owner_drop
from x_decomp.tsvd_run import tsvd_tol_refuse, tsvd_algorithm_code, TSVD_ALGO_RANDOMIZED, TSVD_QFIX_BIT
from providers.python.pca_fit_scalar_pyapi_unpack import PCAFitScalar
from providers.python.pca_fit_model_pyapi_unpack import pca_fit_host_only, pca_fit_preflight
from x_decomp.pca_descriptor_boundary_run import pca_driver, pca_capabilities, pca_vendor, pca_whiten_capability
from x_decomp.tsvd_descriptor_boundary_run import tsvd_driver, tsvd_capabilities, tsvd_qfix, tsvd_vendor
from core.device_route import DeviceRoute
from core.estimators_entry_table import (
    EstimatorsEntryKey, decomp_fold_entry, DECOMP_FOLD_PCA, DECOMP_FOLD_TSVD, DECOMP_FOLD_STORE,
)
from x_prep.transport_abi import XP_OP_COUNT
from core.entry_table import EntryRef, entry_ref_word
from core.hostptr import f32_ptr
from core.pca_native_api import (
    PCA_NATIVE_COUNT, PCA_CAP_EXACT, PCA_CAP_FULL, PCA_CAP_RANDOMIZED, pca_vendor_code,
)
from core.tsvd_native_api import TSVD_NATIVE_COUNT, TSVD_CAP_FUSED, TSVD_CAP_RANDOMIZED, TSVD_CAP_TSQR, TSVD_CAP_RESIDENT
from core.decomposition_member import (
    DECOMP_KIND_PCA, DECOMP_BLOCK_COMPONENTS, DECOMP_BLOCK_MEAN, DECOMP_BLOCK_VARIANCE, DECOMP_BLOCK_RATIO,
    DECOMP_BLOCK_SINGULAR, DECOMP_ROUTE_FUSED, DECOMP_ROUTE_TSQR, DECOMP_ROUTE_TSQR_MISSING, DECOMP_ROUTE_RANDOMIZED, DECOMP_ROUTE_RESIDENT,
    DECOMP_ROUTE_FOLD, DECOMP_ROUTE_XD_STORE,
)
from providers.python.neural_descriptor_pyapi_door import (
    NeuralDescriptorProvider, neural_descriptor_connect_factory_once,
)
from x_prep.transport_abi import XP_TRANSPORT_ABI
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE, MEMBER_F64,
)
# The public PCA door (wave 4e, lane typed-core-L5): the old door's UNPACK pieces and the view hold.
from std.python._cpython import GILReleased
from core.member_abi import (
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_X_FINITE, MEMBER_X_CSR,
    MEMBER_STATE_UNTESTED, MEMBER_HOME_DEVICE, MEMBER_I64, member_resolve_family, MEMBER_NO_RESIDENT,
)
from core.member_families import MEMBER_FAMILY_DECOMPOSITION
from core.decomposition_member import DECOMP_PARAM_COUNT, DECOMP_SOLVER_AUTO
from core.decomposition_member import pca_csr_exact, pca_csr_plan
from core.decomp_csr_impl import csr_rows_ascending
from core.device_route import DEVICE_CPU
from core.native_array_layout import NativeArrayLayout
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_view_array_pack import member_view_array, member_view_native_array
from bindings.p3nc_fitted_freeze_unpack import fitted_owns_store_any, fitted_freeze_any, fitted_is_freezable_any
from bindings.native_loaded_module_door import NativeModules
from providers.python.array_layout_boundary_unpack import native_shape_unpack
from providers.python.array_layout_boundary_pack import native_shape_pack
from bindings.sequential_admission_door import sequential_admit_value
from bindings.pca_exact_run import pca_too_small
from bindings.pca_fit_run import (
    pca_fit_route as pca_fit_solver_route, pca_check_shape, pca_keep_mode, pca_keep_plan, pca_check_solver_count,
    pca_check_oversamples, pca_check_solver_caps, PCA_KIND_COUNT, PCA_KIND_FRACTION, PCA_KIND_MLE, PCA_KEEP_COUNT,
    PCA_KEEP_FRACTION,
)
from x_decomp.pca_descriptor_boundary_run import pca_mode
from providers.python.classical_family_admission_pyapi_unpack import classical_family_admit
from providers.python.pca_fit_scalar_pyapi_unpack import pca_fit_scalar_capture
from providers.python.pca_fit_model_pyapi_unpack import pca_fit_route as pca_fit_estimator_route
from providers.python.pca_fit_model_pyapi_pack import pca_fit_fields
from providers.python.pca_model_pyapi_unpack import pca_query_admitted
from bindings.decomp_csr_unpack import DecompCsr, decomp_admit_densified
from bindings.host_sparse_native_door import host_sparse_format
from bindings.pca_csr_fit_door import pca_csr_eligible, pca_csr_connection, pca_csr_query_connection
from bindings.admitted_input_unpack import admit_x_unrecorded, AdmittedX
from bindings.device_rows_door import door_is_device_rows
from bindings.classical_validate_run import classical_check_width



def _route_of(route: DecompRoute, vendor_code: Int) -> DeviceRoute:
    # The decomposition resolver's words: `vendor_code` is the connection's
    # PCA-style vendor code (1 cpu, 2 metal, 3 cuda, 4 hip).
    var built = DeviceRoute(route.device)
    built.mode = route.mode
    built.vendor = vendor_code - 1
    return built


def _xd_store_route(context: PythonObject, key: String, mut route: DeviceRoute) raises:
    """Lane vdf-scope-neural5: a randomized TruncatedSVD member's fold store (lane vdf-scope-neural6: and a
    randomized PCA member's, `key` "pca_decomp_store"). The GPU x_decomp image's device
    pool as a scope transport (x_decomp/member_store.mojo `x_decomp_store_v1`, connected at import by
    python/mojolearn/_native_tsvd_bridge.py as `tsvd_decomp_store[mode]`, _native_pca_bridge.py as
    `pca_decomp_store[mode]`) into `route.third` with
    DECOMP_ROUTE_XD_STORE, resolved once here: the member puts the scoped X there once and takes each fold's rows
    on the device for the randomized driver (`source` = `-(id + 1)`). A host route or an image exporting no store
    keeps the route as it was (host rows). The connection is held by the process record of
    `neural_descriptor_connect_factory_once`."""
    if route.vendor <= 0:
        return
    var table = py_get(context, key)
    if table is None:
        return
    var mode = String("identical") if route.mode == 1 else String("fast")
    var factory = py_get(table, PythonObject(mode))
    if factory is None:
        return
    var provider = neural_descriptor_connect_factory_once(factory, String(XP_TRANSPORT_ABI), XP_OP_COUNT)
    var entry = provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry
    route.third = EntryRef(entry, entry_ref_word(route.mode, route.vendor, XP_OP_COUNT))
    route.has_third = True
    route.flags |= DECOMP_ROUTE_XD_STORE


def _fold_base_loaded(context: PythonObject, mode: Int) raises -> Bool:
    """Whether the family's import loaded the base image of `mode` (1 identical, 0 `fast`) with its fold entry
    (python/mojolearn/_native_decomp_device_bridge.py `connect_fold_bases`, `context["decomp_fold_bases"]`)."""
    var bases = py_get(context, PythonObject("decomp_fold_bases"))
    if bases is None:
        return False
    var got = py_get(bases, PythonObject("identical" if mode == 1 else "fast"))
    return got is not None and Bool(py=got)


def _fold_route(context: PythonObject, mut route: DeviceRoute, which: Int) raises:
    """Lane vdf-scope-neural2: THE RESIDENT ROUTE of the PCA / TruncatedSVD
    members. On a GPU route (identical, or `fast` since lane
    vdf-scope-neural6: the `fast` base image's table, its fold entries run
    `fast` kernels), the base image's resident-fold entry
    of the kind (`which`, core/estimators_entry_table.mojo DECOMP_FOLD_PCA /
    DECOMP_FOLD_TSVD) in `route.fourth` and the fold store's transport entry
    in `route.fifth` with DECOMP_ROUTE_FOLD, resolved once here. The family's
    import loaded the base image of every mode (lane vdf-tail-a,
    `connect_fold_bases`), so its table is published before this reads it: a
    loaded image with no table refuses here, never a quiet host-rows member.
    A host route, or an install without the base image of the route's mode,
    is kept as it was, so its kind answers no row index."""
    if (route.mode != 1 and route.mode != 0) or route.vendor <= 0:
        return
    var loaded = _fold_base_loaded(context, route.mode)
    try:
        var key = EstimatorsEntryKey(route.mode, route.vendor)
        var fold = decomp_fold_entry(key, which)
        var store = decomp_fold_entry(key, DECOMP_FOLD_STORE)
        var count = PCA_NATIVE_COUNT if which == DECOMP_FOLD_PCA else TSVD_NATIVE_COUNT
        route.fourth = EntryRef(fold, entry_ref_word(route.mode, route.vendor, count))
        route.has_fourth = True
        route.fifth = EntryRef(store, entry_ref_word(route.mode, route.vendor, XP_OP_COUNT))
        route.has_fifth = True
        route.flags |= DECOMP_ROUTE_FOLD
    except error:
        if loaded:
            raise Error("mojolearn: the " + (String("identical") if route.mode == 1 else String("fast"))
                        + " base image is loaded but its decomposition fold table is not readable: " + String(error))


def _randomized_words(fields: PythonObject, power_name: String, context: PythonObject,
    mut words: List[Float64]) raises:
    """n_oversamples, the power iterations ('auto': -1), the seed word."""
    var b = builtin_types()
    var normalizer = fields["power_iteration_normalizer"]
    var name = String(normalizer) if py_type(normalizer) is b[].t_str else String("")
    if name != "auto" and name != "QR" and name != "LU" and name != "none":
        raise Error("power_iteration_normalizer must be 'auto', 'QR', 'LU' or 'none'")
    var seed = fields["random_state"]
    if seed is not None and py_type(seed) is not b[].t_int:
        raise Error("TypeError: random_state must be None or an int (the counter-based RNG takes an integer seed)")
    words[6] = Float64(tsvd_int(fields["n_oversamples"], context))
    if words[6] < 0.0:
        raise Error("n_oversamples must be nonnegative")
    var power = fields[power_name]
    words[7] = -1.0 if (py_type(power) is b[].t_str and String(power) == "auto") else Float64(tsvd_int(power, context))
    if seed is not None:
        # The Philox seed is taken mod 2^32 with Python integer semantics.
        words[8] = Float64(Int(py=py_call(py_item(b[].t_int.__dict__, "__and__"), seed, PythonObject(0xFFFFFFFF))))


def _pca_member_route(held: DecompRoute, connection: Int, capabilities: Int, context: PythonObject,
    strict: Bool) raises -> DeviceRoute:
    """The PCA member's route from the estimator's PCA connection: `entry` its native entry, `flags` its
    PCA_CAP_* word, and THE RESIDENT ROUTE (`_fold_route`). `strict` False (the public door, lane typed-core-L5
    wave 4e): an unreadable fold table leaves the route without its fold entry, as the old public door fitted and
    transformed every plain X without reading that table."""
    var route = _route_of(held, pca_vendor_code(pca_vendor(connection)))
    route.entry = EntryRef(pca_driver(connection).entry, entry_ref_word(route.mode, route.vendor, PCA_NATIVE_COUNT))
    route.flags = capabilities
    if strict:
        _fold_route(context, route, DECOMP_FOLD_PCA)
    else:
        try:
            _fold_route(context, route, DECOMP_FOLD_PCA)
        except ignored:
            pass  # `_fold_route` writes the route only after both entries are read
    return route^


def _pca_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    var nk = pca_keys()
    var b = builtin_types()
    var mode = py_get(fields, "numeric_mode")
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    if py_type(mode) is not b[].t_str:
        raise Error("TypeError: numeric_mode must be identical, fast or None")
    var held = pca_route(model, fields, mode, context)
    var connection = held.connection
    if pca_fit_host_only(model):
        raise Error("ImportError: mojolearn: no CPU implementation of the PCA fit on the host class; "
                    + "the host PCA transforms a saved model only")
    var capabilities = pca_capabilities(connection)
    var preflight = pca_fit_preflight(fields, "fit", context)
    var solver = preflight[0]
    var whiten = preflight[1]
    if whiten:
        pca_whiten_capability(connection)
    var randomized = solver == "randomized"
    var words = List[Float64](length=9, fill=0.0)
    words[0] = 0.0
    words[1] = -1.0
    words[4] = 2.0 if randomized else (1.0 if solver == "full" else 0.0)
    words[5] = 1.0 if whiten else 0.0
    var requested = py_item(fields, nk[].k_n_components)
    if not randomized and py_type(requested) is b[].t_str and String(requested) == "mle":
        words[2] = 2.0
    elif not randomized and (py_type(requested) is b[].t_float or py_type(requested) is py_item(context, nk[].k_float64).type):
        var fraction = Float64(py=PCAFitScalar(requested, context).convert("fit", context, False))
        if not (fraction > 0 and fraction < 1):
            raise Error("mojolearn PCA: a float n_components must be in (0, 1)")
        words[2] = 1.0
        words[3] = fraction
    elif requested is not None:
        words[1] = Float64(Int(py=PCAFitScalar(requested, context).convert("fit", context, True)))
    if randomized:
        _randomized_words(fields, "iterated_power", context, words)
        if (capabilities & PCA_CAP_RANDOMIZED) == 0:
            raise Error("NotImplementedError: mojolearn PCA: this build of _mojolearn_decomp does not export "
                        + "pca_fit_randomized; rebuild it with bindings/build_decomp.sh")
    elif (capabilities & PCA_CAP_EXACT) == 0:
        raise Error("NotImplementedError: mojolearn PCA: this build of _mojolearn_decomp does not export "
                    + "pca_fit_owned; rebuild it with bindings/build_decomp.sh")
    if solver == "full" and (capabilities & PCA_CAP_FULL) == 0:
        raise Error("NotImplementedError: mojolearn PCA: svd_solver='full' needs the dense arm and this build of "
                    + "_mojolearn_decomp does not export it; rebuild it with bindings/build_decomp.sh")
    var route = _pca_member_route(held, connection, capabilities, context, True)
    if randomized:
        # Lane vdf-scope-neural6: the randomized fit takes its fold in the x_decomp store; the estimators image's
        # randomized driver reads that process-wide pool (x_decomp/resident.mojo X_DECOMP_POOL) in place.
        _xd_store_route(context, "pca_decomp_store", route)
    owner.plan.route = route
    owner.plan.params = words^
    owner.pins = Python.tuple(PCA_PROVIDER_PINS.get_or_create_ptr()[].providers[connection], mode)


def _tsvd_member_route(held: DecompRoute, extra: Int, randomized: Bool, context: PythonObject,
    strict: Bool) raises -> DeviceRoute:
    """The TruncatedSVD member's route (moved out of `_tsvd_admit`, lane typed-core-L5 wave 4f): `entry` the
    estimators image's TSVD driver, `second` the x_decomp image's (`extra`: randomized, TSQR and the CSR routes),
    the FUSED / RESIDENT / TSQR / RANDOMIZED flags from the two capability words, THE RESIDENT ROUTE
    (`_fold_route`) and, for a randomized fit, the x_decomp store. `strict` False (the public door): an
    unreadable fold table leaves the route without its fold entry, as for PCA."""
    var route = _route_of(held, tsvd_vendor(held.connection))
    route.entry = EntryRef(tsvd_driver(held.connection).entry,
        entry_ref_word(route.mode, route.vendor, TSVD_NATIVE_COUNT))
    var held_caps = tsvd_capabilities(held.connection)
    var flags = DECOMP_ROUTE_FUSED if (held_caps & TSVD_CAP_FUSED) != 0 else 0
    if (held_caps & TSVD_CAP_RESIDENT) != 0:
        flags |= DECOMP_ROUTE_RESIDENT
    if extra >= 0:
        route.second = EntryRef(tsvd_driver(extra).entry, entry_ref_word(route.mode, route.vendor, TSVD_NATIVE_COUNT))
        route.has_second = True
        var qfix = 0
        try:
            qfix = tsvd_qfix(extra)
        except ignored:
            # The door treats an unavailable flag entry as zero (the Gram fit).
            qfix = 0
        var second = tsvd_capabilities(extra)
        if (qfix & TSVD_QFIX_BIT) != 0:
            flags |= DECOMP_ROUTE_TSQR if (second & TSVD_CAP_TSQR) != 0 else DECOMP_ROUTE_TSQR_MISSING
        if (second & TSVD_CAP_RANDOMIZED) != 0:
            flags |= DECOMP_ROUTE_RANDOMIZED
    route.flags = flags
    if strict:
        _fold_route(context, route, DECOMP_FOLD_TSVD)
    else:
        try:
            _fold_route(context, route, DECOMP_FOLD_TSVD)
        except ignored:
            pass  # `_fold_route` writes the route only after both entries are read
    if randomized and (route.flags & DECOMP_ROUTE_RANDOMIZED) != 0:
        _xd_store_route(context, "tsvd_decomp_store", route)
    return route^


def _tsvd_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises:
    var b = builtin_types()
    if tsvd_host_only(model):
        raise Error("TypeError: mojolearn: the host TruncatedSVD class does not run as a member")
    var tolerance = fields["tol"]
    decomp_scalar_admit(tolerance, context)
    tsvd_tol_refuse(Float64(py=py_call(b[].t_float, tolerance)))  # RUN (x_decomp/tsvd_run.mojo)
    var algorithm = tsvd_algorithm_code(tsvd_algorithm(fields))  # RUN
    if algorithm < 0:
        raise Error("NotImplementedError: mojolearn TruncatedSVD: algorithm=" + decomp_scalar_repr(fields["algorithm"], context)
                    + " is not implemented; this class runs ('covariance_eigh', 'jacobi', 'randomized'). "
                    + "'arpack' is scipy's svds (implicitly restarted Lanczos), a different algorithm; "
                    + "accepting the name and running the Gram arm would be a silent substitution, which is "
                    + "why this raises (decomposition/NOT_IMPLEMENTED.tsv)")
    var held = tsvd_route(model, fields, context)
    var words = List[Float64](length=9, fill=0.0)
    words[0] = 1.0
    var requested = fields["n_components"]
    words[1] = -1.0 if requested is None else Float64(tsvd_int(requested, context))
    var randomized = algorithm == TSVD_ALGO_RANDOMIZED
    words[4] = 2.0 if randomized else 0.0
    var extra = held.extra
    if randomized:
        if extra < 0:
            var decomp = tsvd_decomp(held, context)
            if py_type(decomp) is b[].t_str:
                raise Error(String(decomp))
            extra = tsvd_connect(decomp, held.mode, decomp_route_expected_vendor(held.device, context))
        _randomized_words(fields, "n_iter", context, words)
    owner.plan.route = _tsvd_member_route(held, extra, randomized, context, True)
    owner.plan.params = words^
    # The connections' images, as the door's provider pins hold them.
    owner.pins = Python.tuple(tsvd_provider(held.connection), tsvd_provider(extra) if extra >= 0 else PythonObject(None))


def decomposition_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator."""
    if kind == DECOMP_KIND_PCA:
        _pca_admit(model, fields, context, owner)
    elif kind == 1:
        _tsvd_admit(model, fields, context, owner)
    else:
        raise Error("ValueError: mojolearn: unknown decomposition member kind " + String(kind))
    return True


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _pca_array(view: MemberMatrix, matrix: Bool, context: PythonObject) raises -> PythonObject:
    var nk = pca_keys()
    var shape = Python.tuple(view.rows, view.cols) if matrix else Python.tuple(view.cols)
    var array = sequential_array(shape, py_item(context, nk[].k_float32), context)
    var count = view.rows * view.cols
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=sequential_address(array))), src=f32_ptr(view.data), count=count)
    return array


def _tsvd_array(view: MemberMatrix, matrix: Bool, context: PythonObject) raises -> PythonObject:
    var shape = Python.tuple(view.rows, view.cols) if matrix else Python.tuple(view.cols)
    var array = tsvd_f32(shape, context)
    var count = view.rows * view.cols
    if count > 0:
        unsafe_memcpy(dest=f32_ptr(tsvd_address(array, context)), src=f32_ptr(view.data), count=count)
    return array


def decomposition_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the estimator's own fit does (the same names and array types its own
    transform, inverse_transform and save read)."""
    var call = MemberCall(plan.route, state)
    var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
    var pca = plan.kind == DECOMP_KIND_PCA
    if pca:
        var noise = scalars[0]
        var keep = Int(scalars[1])
        var cols = Int(scalars[2])
        var rows = Int(scalars[3])
        var components = _pca_array(_export(plan, call, DECOMP_BLOCK_COMPONENTS), True, context)
        var mean = _pca_array(_export(plan, call, DECOMP_BLOCK_MEAN), False, context)
        var variance = _pca_array(_export(plan, call, DECOMP_BLOCK_VARIANCE), False, context)
        var ratio = _pca_array(_export(plan, call, DECOMP_BLOCK_RATIO), False, context)
        var singular = _pca_array(_export(plan, call, DECOMP_BLOCK_SINGULAR), False, context)
        # The member was fitted on the caller's own rows, never on the user's array.
        py_setitem(fields, "input_copied_", True)
        py_setitem(fields, "components_", components)
        py_setitem(fields, "mean_", mean)
        py_setitem(fields, "explained_variance_", variance)
        py_setitem(fields, "explained_variance_ratio_", ratio)
        py_setitem(fields, "singular_values_", singular)
        py_setitem(fields, "noise_variance_", PythonObject(noise))
        py_setitem(fields, "n_components_", keep)
        py_setitem(fields, "n_features_in_", cols)
        py_setitem(fields, "n_samples_", rows)
        py_setitem(fields, "_mojolearn_fitted", True)
        return
    var keep = Int(scalars[0])
    var cols = Int(scalars[1])
    # New components replace the old: a resident device copy of the old goes now.
    tsvd_owner_drop(model)
    var components = _tsvd_array(_export(plan, call, DECOMP_BLOCK_COMPONENTS), True, context)
    var variance = _tsvd_array(_export(plan, call, DECOMP_BLOCK_VARIANCE), False, context)
    var ratio = _tsvd_array(_export(plan, call, DECOMP_BLOCK_RATIO), False, context)
    var singular = _tsvd_array(_export(plan, call, DECOMP_BLOCK_SINGULAR), False, context)
    py_setitem(fields, "input_copied_", True)
    py_setitem(fields, "components_", components)
    py_setitem(fields, "singular_values_", singular)
    py_setitem(fields, "explained_variance_", variance)
    py_setitem(fields, "explained_variance_ratio_", ratio)
    py_setitem(fields, "n_components_", PythonObject(keep))
    py_setitem(fields, "n_features_in_", PythonObject(cols))
    py_setitem(fields, "_mojolearn_fitted", True)


def _import(plan: MemberPlan, mut call: MemberCall, fields: PythonObject, name: String, ndim: Int, block: Int,
    context: PythonObject) raises:
    var source = py_get(fields, name)
    if source is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var words = admit_x(source, ndim, name, context)
    var size = Int(py=words.size)
    call.block = block
    call.x = MemberMatrix(Int(py=classical_address(words)), 1, size)
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    _ = words


# The public query miss's stand-in bits (`_decomposition_state`'s `stand_in`): a fitted array the old public query
# never read, whose own words did not admit, imported as zero words; the re-point neither publishes that block nor
# keys it from the state (the user's attribute is left as it was and keyed as it is).
comptime _STAND_VARIANCE = 1
comptime _STAND_RATIO = 2
comptime _STAND_SINGULAR = 4


def _import_words(plan: MemberPlan, mut call: MemberCall, block: Int, address: Int, size: Int) raises:
    call.block = block
    call.x = MemberMatrix(address, 1, size)
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_IMPORT, call)


def _import_pca_read(plan: MemberPlan, mut call: MemberCall, fields: PythonObject, name: String,
    expected: List[Int], block: Int, context: PythonObject) raises:
    """A PCA fitted array the old public query read, read as it read it (f2ed0dbf1e
    providers/python/pca_input_pyapi_unpack.mojo `pca_state_snapshot`, its tests, order and words): present, then
    C-order native float32 of the fitted shape, borrowed (no cast, no scan: the whitened transform's finite and
    sign scans are the member's per-call retest under MEMBER_STATE_UNTESTED, in the old order). An empty block
    (n_components_ 0) imports no word."""
    if not py_contains(fields, name):
        raise Error("PCA fitted state is missing " + name)
    var source = py_item(fields, name)
    var pin = ArrayPin()
    var view = classical_view(source, context, name)
    var shape = array_shape_once(view, context)
    var captured = array_metadata_once(view, shape^, name, context, pin,
                                      allow_non_native=True, allow_unsupported=True)
    var same_shape = len(captured.shape) == len(expected)
    if same_shape:
        for axis in range(len(expected)):  # small-loop(fitted vector/matrix dimensions)
            same_shape = same_shape and captured.shape[axis] == expected[axis]
    if not same_shape or not captured.castable or not captured.native_byte_order or not captured.f32_c():
        raise Error("PCA requires C-order float32 " + name + " with the fitted shape")
    var size = captured.count
    var spare = List[Float32](length=1, fill=0.0)
    _import_words(plan, call, block, captured.source.addr if size > 0 else Int(spare.unsafe_ptr()), size)
    _ = len(spare)
    _ = view
    _ = source
    _ = pin^


def _import_unread(plan: MemberPlan, mut call: MemberCall, fields: PythonObject, name: String, block: Int,
    keep: Int, context: PythonObject) raises -> Bool:
    """A fitted array the old public query never read (no value of it can change that query's result): its own
    words when they admit as `keep` float32 values (cast, NO finite scan: the NaN explained_variance_ratio_ of a
    zero-variance fit imports), else `keep` zero words stand in and False is returned (the caller then leaves the
    user's attribute as it was). Never refuses: the old query did not read the field."""
    var source = py_get(fields, name)
    var words = PythonObject(None)
    if source is not None and keep > 0:
        try:
            words = admit_x(source, 1, name, context, finite=False)
            if Int(py=words.size) != keep:
                words = PythonObject(None)
        except:
            words = PythonObject(None)
    if words is None:
        var zeros = List[Float32](length=keep + 1, fill=0.0)
        _import_words(plan, call, block, Int(zeros.unsafe_ptr()), keep)
        _ = len(zeros)
        # an empty block (keep 0) of a present field is that field's value: re-pointed as before
        return keep == 0 and source is not None
    _import_words(plan, call, block, Int(py=classical_address(words)), keep)
    _ = words
    return True


def decomposition_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan) raises -> Int:
    """UNPACK: a new member state holding the fitted attributes of `model`.
    The caller frees it (`member_free`)."""
    var stand_in = 0
    return _decomposition_state(model, fields, context, plan, False, False, 0, 0, 0, stand_in)


def _import_tsvd_components(plan: MemberPlan, mut call: MemberCall, model: PythonObject, fields: PythonObject,
    context: PythonObject) raises:
    """TruncatedSVD components_ as the old public queries read it (f2ed0dbf1e bindings/tsvd_native_door.mojo
    `_attr` :119-123 then admit_x with its finite test, `_project` :644-645 / `tsvd_inverse_transform` :699-700):
    an absent field is Python's AttributeError (transform tested presence before, in its own words)."""
    var stored = tsvd_attr(model, fields, "components_")
    var words = admit_x(stored, 2, "components_", context)
    _import_words(plan, call, DECOMP_BLOCK_COMPONENTS, Int(py=classical_address(words)), Int(py=words.size))
    _ = words
    _ = stored


def _decomposition_state(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    query: Bool, whiten: Bool, count: Int, features: Int, fit_rows: Int, mut stand_in: Int) raises -> Int:
    """`decomposition_member_state`; `query`: the public query's hold miss (after unpickle, load, clone or an
    assigned field), which imports each field as the old public query read it and nothing it did not read:
    PCA components_ / mean_ (and, whitening, singular_values_ / explained_variance_) by `_import_pca_read`;
    TruncatedSVD components_ by admit_x with its finite test (f2ed0dbf1e bindings/tsvd_native_door.mojo
    `_project` :645, `_csr_transform` :477, `tsvd_inverse_transform` :700); every other array by `_import_unread`
    (its stand-in bits in `stand_in`); PCA noise_variance_ (never read by the query) 0.0 when not a number. The
    META callers (`query` False) are unchanged. Under `query` the counts are the words the public query already
    admitted and converted (`count`, `features`, PCA `fit_rows`), not read again."""
    var pca = plan.kind == DECOMP_KIND_PCA
    var scalars = List[Float64]()
    var keep = count
    var cols = features
    if query:
        if pca:
            # noise_variance_: never read by transform / inverse_transform; 0.0 when absent or not a number
            var noise = Float64(0.0)
            var noise_source = py_get(fields, "noise_variance_")
            if noise_source is not None:
                try:
                    noise = Float64(py=noise_source)
                except:
                    noise = 0.0
            scalars = [noise, Float64(count), Float64(features), Float64(fit_rows)]
        else:
            scalars = [Float64(count), Float64(features)]
    else:
        var keep_source = py_get(fields, "n_components_")
        var cols_source = py_get(fields, "n_features_in_")
        if keep_source is None or cols_source is None or py_get(fields, "components_") is None:
            raise Error("NotFittedError: this member is not fitted yet")
        if pca:
            var rows_source = py_get(fields, "n_samples_")
            var noise_source = py_get(fields, "noise_variance_")
            scalars = [Float64(py=noise_source) if noise_source is not None else 0.0, Float64(Int(py=keep_source)),
                Float64(Int(py=cols_source)), Float64(Int(py=rows_source)) if rows_source is not None else 0.0]
        else:
            scalars = [Float64(Int(py=keep_source)), Float64(Int(py=cols_source))]
    stand_in = 0
    var call = member_new(plan)
    try:
        if query:
            if pca:
                _import_pca_read(plan, call, fields, "components_", [keep, cols], DECOMP_BLOCK_COMPONENTS, context)
                _import_pca_read(plan, call, fields, "mean_", [cols], DECOMP_BLOCK_MEAN, context)
            else:
                _import_tsvd_components(plan, call, model, fields, context)
            if pca and whiten:
                _import_pca_read(plan, call, fields, "singular_values_", [keep], DECOMP_BLOCK_SINGULAR, context)
                _import_pca_read(plan, call, fields, "explained_variance_", [keep], DECOMP_BLOCK_VARIANCE, context)
            else:
                if not _import_unread(plan, call, fields, "singular_values_", DECOMP_BLOCK_SINGULAR, keep, context):
                    stand_in |= _STAND_SINGULAR
                if not _import_unread(plan, call, fields, "explained_variance_", DECOMP_BLOCK_VARIANCE, keep,
                                      context):
                    stand_in |= _STAND_VARIANCE
            if not _import_unread(plan, call, fields, "explained_variance_ratio_", DECOMP_BLOCK_RATIO, keep,
                                  context):
                stand_in |= _STAND_RATIO
        else:
            _import(plan, call, fields, "components_", 2, DECOMP_BLOCK_COMPONENTS, context)
            if pca:
                _import(plan, call, fields, "mean_", 1, DECOMP_BLOCK_MEAN, context)
            _import(plan, call, fields, "explained_variance_", 1, DECOMP_BLOCK_VARIANCE, context)
            _import(plan, call, fields, "explained_variance_ratio_", 1, DECOMP_BLOCK_RATIO, context)
            _import(plan, call, fields, "singular_values_", 1, DECOMP_BLOCK_SINGULAR, context)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = len(scalars)
    return call.state


# ---------------------------------------------------------------- THE PUBLIC DOOR: PCA (lane typed-core-L5, wave 4e)
# UNPACK -> member_call -> PACK over the decomposition member with the view hold (as NMF, FastICA, FactorAnalysis in
# member_xdecomp_boundary_door.mojo). The old door (bindings/pca_fit_native_door.mojo `pca_fit_operation`,
# bindings/pca_query_native_unpack.mojo `pca_query_operation` / `_pca_csr_query`, bindings/pca_csr_fit_door.mojo
# `pca_csr_fit` / `_pca_csr_publish`; deleted here, recoverable at 73fa5f3076) is kept stage by stage: its
# admissions, refusals and their order, its scalar snapshots, its routes (dense, CSR, the DeviceRows fold), its
# outputs and its attribute writes. The member runs the same requests on the same entries: the dense entry is the
# connection's PCA driver (`route.entry`), the CSR entry the decomposition image's TruncatedSVD connection
# (`route.second`, per CSR call as before), the fold entry the identical base image's `pca_fold_native_v1`
# (`route.fourth`: the same function and store the door's `pca_fold_connection` capsule reached,
# core/pca_native_fold.mojo:96-108 and core/mojolearn_run.mojo:110-114).
#
# Blocks (recipe step 1): components_ -> DECOMP_BLOCK_COMPONENTS, mean_ -> DECOMP_BLOCK_MEAN, explained_variance_
# -> DECOMP_BLOCK_VARIANCE, explained_variance_ratio_ -> DECOMP_BLOCK_RATIO, singular_values_ ->
# DECOMP_BLOCK_SINGULAR: all five are views. Compared per call: components_, mean_, explained_variance_,
# singular_values_ (what the old door read by address: the first two every call, the last two when whitening).
# Words compared: whiten, n_samples_, n_features_in_, n_components_ (the query admission's decoded words, which the
# old door read per call), so a changed whiten or fitted count imports once with the current words.

# TOMBSTONE: pca_input_snapshot (PCA's own X admission: a zero-filled cast destination and its own cast/scan call; its refusals were admit_x's wording with est PCA) deleted 2026-11-08 by lane a3-admit-decomp-prep-metrics; code recoverable at f7d10d2b09.
# Restore: experiments/removed/A3_ADMISSION_HELPERS.patch. PCA reads
# bindings/decomp_inputs.mojo decomp_admit (admit_x_unrecorded).
# (Moved here verbatim from providers/python/pca_input_pyapi_unpack.mojo, deleted by lane typed-core-L5 wave 4e with
# its `pca_state_snapshot`, recoverable at 73fa5f3076: the member re-tests the whitened state, MEMBER_STATE_UNTESTED.)


def _pca_output(shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """A query's float32 output from NumPy's own allocation (`ndarray(shape, dtype)`: C order, owned, writable),
    its words uninitialised: the member writes every word before the door returns it (moved from
    bindings/pca_query_native_unpack.mojo, fix-classical-infer-xq)."""
    var nk = pca_keys()
    var dtype = py_item(context, nk[].k_float32)
    var mods = NativeModules()
    var layout = NativeArrayLayout(native_shape_unpack(shape), Int(py=dtype.itemsize))
    var packed_shape = native_shape_pack(layout.shape)
    var result = py_call(py_item(context, nk[].k_ndarray), packed_shape, dtype=dtype)
    mods.released()
    return result^


def _pca_new_plan(held: DecompRoute, connection: Int, context: PythonObject) raises -> MemberPlan:
    """The member plan of the estimator's PCA connection, resolved ONCE (the caller first asks the held owner)."""
    var owner = MemberOwner()
    owner.plan.route = _pca_member_route(held, connection, pca_capabilities(connection), context, False)
    var plan = owner.plan.copy()
    plan.family = MEMBER_FAMILY_DECOMPOSITION
    plan.kind = DECOMP_KIND_PCA
    plan.member = member_resolve_family(MEMBER_FAMILY_DECOMPOSITION, plan.route)
    return plan^


def _pca_csr_route(mut call: MemberCall, csr_connection: Int) raises:
    """The CSR call's `route.second`: the decomposition image's TruncatedSVD connection the old door connected
    for this call (`pca_csr_connection` / `pca_csr_query_connection`)."""
    call.route.second = EntryRef(tsvd_driver(csr_connection).entry,
        entry_ref_word(call.route.mode, call.route.vendor, TSVD_NATIVE_COUNT))
    call.route.has_second = True


def _pca_key(mut keys: List[Int], value: PythonObject) raises:
    """THE OBJECT KEY of one compared field (bindings/member_held_view_door.mojo; lane HK's recipe, applied by audit
    lane A5, wave 5): its data address (-1: no such array, a miss) and the identity of that same field object."""
    member_held_key(keys, value, _pca_field_address(value))


def _pca_empty_key(mut keys: List[Int]):
    """The key of an empty component-sized block (no components: see `_pca_view_keys`): (0, 0) on both sides, so
    the hold does not rest on it, as the address form keyed it 0."""
    keys.append(0)
    keys.append(0)


def _pca_view_keys(fields: PythonObject, count: Int) raises -> List[Int]:
    """The compared blocks' keys (THE OBJECT KEY: address and identity), in the block-list order.
    With no components (`count` = n_components_ = 0, 'mle' empty) the three component-sized blocks have no words
    and NumPy gives an empty array an address of its own, so they are keyed (0, 0) here and in `_pca_pack_views`:
    the hold rests on mean_ (n_features_in_ words, always present) and the words, and a call reads no word of an
    empty block (the old door read count = 0 rows of them), so the value cannot differ. Imports once, not per call."""
    var keys = List[Int](capacity=8)
    if count == 0:
        _pca_empty_key(keys)
        _pca_key(keys, py_get(fields, "mean_"))
        _pca_empty_key(keys)
        _pca_empty_key(keys)
        return keys^
    _pca_key(keys, py_get(fields, "components_"))
    _pca_key(keys, py_get(fields, "mean_"))
    _pca_key(keys, py_get(fields, "explained_variance_"))
    _pca_key(keys, py_get(fields, "singular_values_"))
    return keys^


def _pca_field_address(value: PythonObject) -> Int:
    if value is None:
        return -1
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _pca_pack_views(model: PythonObject, state: PythonObject, context: PythonObject, plan: MemberPlan,
    member_state: Int, provider: PythonObject, whiten: Bool, fit: Bool, copied: Bool, mut keep_out: Int,
    stand_in: Int = 0) raises -> PythonObject:
    """PACK AS VIEWS: hand `member_state` to the estimator's held owner (one record write) and point the five
    fitted arrays of `state` (the admitted instance dictionary) at views of its blocks; `fit`: also the old
    door's scalar attributes, in its order. Returns the owner, n_components_ in `keep_out`. Used by fit and by
    the hold's import (the re-point). `stand_in` (the import's `_STAND_*` bits): a block whose field the old
    query never read and whose words did not admit is not re-pointed; a compared one is keyed from the field the
    user left (the key `_pca_view_keys` reads on the next call, so it hits)."""
    var nk = pca_keys()
    var call = MemberCall(plan.route, member_state)
    var noise = Float64(0.0)
    var keep = 0
    var cols = 0
    var rows = 0
    var blocks = List[Int](length=5, fill=0)
    var pins = provider
    try:
        # a compared field left as the user's (a stand-in) is keyed as it is, so the owner pins it (the hold's
        # rule); built inside the try (round 3 safety, NEW-TO-KEEP: a raise here frees the state)
        if (stand_in & (_STAND_VARIANCE | _STAND_SINGULAR)) != 0:
            pins = Python.tuple(provider, py_get(state, nk[].k_explained_variance_),
                py_get(state, nk[].k_singular_values_))
        var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        noise = scalars[0]
        keep = Int(scalars[1])
        cols = Int(scalars[2])
        rows = Int(scalars[3])
        blocks[0] = _export(plan, call, DECOMP_BLOCK_COMPONENTS).data
        blocks[1] = _export(plan, call, DECOMP_BLOCK_MEAN).data
        blocks[2] = _export(plan, call, DECOMP_BLOCK_VARIANCE).data
        blocks[3] = _export(plan, call, DECOMP_BLOCK_RATIO).data
        blocks[4] = _export(plan, call, DECOMP_BLOCK_SINGULAR).data
    except error:
        member_free(plan, call)
        raise error^
    var has_components = keep > 0
    var words: List[Float64] = [1.0 if whiten else 0.0, Float64(rows), Float64(cols), Float64(keep)]
    var owner = member_held_object_keep(model, provider, context, pins, plan, member_state, words^)
    var components = member_view_array(owner, blocks[0], keep, cols, "<f4", context)
    var mean = member_view_array(owner, blocks[1], cols, 0, "<f4", context)
    var variance = member_view_array(owner, blocks[2], keep, 0, "<f4", context)
    var ratio = member_view_array(owner, blocks[3], keep, 0, "<f4", context)
    var singular = member_view_array(owner, blocks[4], keep, 0, "<f4", context)
    # THE OBJECT KEY of the four compared views; keep = 0: the empty blocks keyed (0, 0) (see `_pca_view_keys`), so
    # the next call hits the hold
    var keys = List[Int](capacity=8)
    if has_components:
        member_held_key(keys, components, blocks[0])
    else:
        _pca_empty_key(keys)
    member_held_key(keys, mean, blocks[1])
    if has_components:
        if (stand_in & _STAND_VARIANCE) != 0:
            _pca_key(keys, py_get(state, nk[].k_explained_variance_))
        else:
            member_held_key(keys, variance, blocks[2])
        if (stand_in & _STAND_SINGULAR) != 0:
            _pca_key(keys, py_get(state, nk[].k_singular_values_))
        else:
            member_held_key(keys, singular, blocks[4])
    else:
        _pca_empty_key(keys)
        _pca_empty_key(keys)
    member_held_view_identify(owner, keys, List[Int]())
    if fit:
        py_setitem(state, nk[].k_input_copied_, copied)
    py_setitem(state, nk[].k_components_, components)
    py_setitem(state, nk[].k_mean_, mean)
    if (stand_in & _STAND_VARIANCE) == 0:
        py_setitem(state, nk[].k_explained_variance_, variance)
    if (stand_in & _STAND_RATIO) == 0:
        py_setitem(state, nk[].k_explained_variance_ratio_, ratio)
    if (stand_in & _STAND_SINGULAR) == 0:
        py_setitem(state, nk[].k_singular_values_, singular)
    if fit:
        py_setitem(state, nk[].k_noise_variance_, PythonObject(noise))
        py_setitem(state, nk[].k_n_components_, keep)
        py_setitem(state, nk[].k_n_features_in_, cols)
        py_setitem(state, nk[].k_n_samples_, rows)
        py_setitem(state, nk[].k__mojolearn_fitted, True)
    keep_out = keep
    return owner


def _pca_fit_run(model: PythonObject, state: PythonObject, context: PythonObject, var plan: MemberPlan,
    provider: PythonObject, var call: MemberCall, whiten: Bool, copied: Bool) raises -> Int:
    """RUN the fit `call` (a NEW state of `plan`, its views set) with the GIL released, freed on failure, then
    PACK AS VIEWS. Returns n_components_."""
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    var keep = 0
    _ = _pca_pack_views(model, state, context, plan, call.state, provider, whiten, True, copied, keep)
    return keep


def _pca_crop(projection: PythonObject, rows: Int, keep: Int, context: PythonObject) raises -> PythonObject:
    """The old door's packed-prefix copy of fit_transform's output when n_components_ is below the request's
    count (a fraction or 'mle'), including a matrix result for an empty component axis."""
    var nk = pca_keys()
    var cropped = sequential_array(Python.tuple(rows, keep), py_item(context, nk[].k_float32), context)
    if keep > 0:
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(py=sequential_address(cropped))),
               src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(py=sequential_address(projection))),
               count=rows * keep * 4)
    _ = projection  # the original allocation lives through the copy
    return cropped


@fieldwise_init
struct _PCACsrFit(Movable):
    """`taken` False: 'auto' cannot keep the asked count with the randomized solver; the door densifies."""
    var taken: Bool
    var result: PythonObject


def _pca_csr_fit(model: PythonObject, state: PythonObject, fields: PythonObject, mut csr: DecompCsr,
    solver: String, mut settings: List[PCAFitScalar], count_setting: Int, csr_connection: Int, route: DecompRoute,
    connection: Int, provider: PythonObject, project: Bool, operation: String, context: PythonObject) raises -> _PCACsrFit:
    """The CSR fit (fit_transform with `project`), never densified: the old `pca_csr_fit`'s stages and words, the
    sparse rule as RUN (`pca_csr_exact` / `pca_csr_plan`), the fit by the member (MEMBER_X_CSR)."""
    var nk = pca_keys()
    var bt = builtin_types()
    var rows = csr.rows
    var cols = csr.cols
    var solver_word = 2 if solver == "randomized" else (DECOMP_SOLVER_AUTO if solver == "auto" else 0)
    var exact = pca_csr_exact(solver_word, cols)  # RUN: the path, once, from the shape in hand
    if rows < 2 or (not exact and cols < 2):
        raise Error(pca_too_small(rows, cols))
    var requested = py_item(fields, nk[].k_n_components)
    var requested_count = -1
    if requested is not None:
        requested_count = Int(py=settings[count_setting].convert(operation, context, True))
    var count = pca_csr_plan(solver_word, False, 0, requested_count, rows, cols)  # RUN, the old door's refusals
    if count == 0:
        return _PCACsrFit(False, PythonObject(None))
    var words = List[Float64](length=DECOMP_PARAM_COUNT, fill=0.0)
    words[0] = Float64(DECOMP_KIND_PCA)
    words[1] = Float64(requested_count)
    words[4] = Float64(solver_word)
    if not exact:
        # The randomized options, in the dense randomized branch's order and words.
        var normalizer = py_item(fields, nk[].k_power_iteration_normalizer)
        if py_type(normalizer) is not bt[].t_str or (String(normalizer) != "auto" and String(normalizer) != "QR" and String(normalizer) != "LU" and String(normalizer) != "none"):
            raise Error("power_iteration_normalizer must be 'auto', 'QR', 'LU' or 'none'")
        var seed_value = py_item(fields, nk[].k_random_state)
        if seed_value is not None and py_type(seed_value) is not bt[].t_int:
            raise Error("TypeError: random_state must be None or an int (the counter-based RNG takes an integer seed)")
        var extra_setting = pca_fit_scalar_capture(py_item(fields, nk[].k_n_oversamples), settings, context)
        var power_setting = pca_fit_scalar_capture(py_item(fields, nk[].k_iterated_power), settings, context)
        var oversamples = Int(py=settings[extra_setting].convert(operation, context, True))
        if oversamples < 0:
            raise Error("n_oversamples must be nonnegative")
        var iterations = -1
        var power = py_item(fields, nk[].k_iterated_power)
        if not (py_type(power) is bt[].t_str and String(power) == "auto"):
            iterations = Int(py=settings[power_setting].convert(operation, context, True))
        var seed = 0
        if seed_value is not None:
            seed = Int(py=py_call(py_item(bt[].t_int.__dict__, nk[].k___and__), seed_value, PythonObject(0xFFFFFFFF)))
        words[6] = Float64(oversamples)
        words[7] = Float64(iterations)
        words[8] = Float64(seed)
    var plan = _pca_public_plan(model, route, connection, provider, context)
    plan.params = words^
    var projection = PythonObject(None)
    # NEW-TO-KEEP (round 3 safety): the projection allocated and its address read before NEW, so no raise between
    # NEW and the fit's try leaks the state (same allocation, still before the fit)
    var projection_address = 0
    if project:
        projection = sequential_array(Python.tuple(rows, count), py_item(context, nk[].k_float32), context)
        projection_address = Int(py=sequential_address(projection))
    var call = member_new(plan)
    _pca_csr_route(call, csr_connection)
    call.x = MemberMatrix(csr.request_block(True, 0, 0, 0), rows, cols)
    call.flags = MEMBER_X_CSR
    if project:
        call.fit_output = MEMBER_OP_TRANSFORM
        call.dst = MemberMatrix(projection_address, rows, count)
    _ = _pca_fit_run(model, state, context, plan^, provider, call^, False, csr.copied())
    csr.keep_alive()
    return _PCACsrFit(True, projection if project else model)


def _pca_public_plan(model: PythonObject, route: DecompRoute, connection: Int, provider: PythonObject,
    context: PythonObject) raises -> MemberPlan:
    """The plan the estimator's held state was made with for this connection (a refit resolves nothing), else
    resolved once here."""
    var prior = member_held_route_plan(model, provider, context)
    if prior.published:
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    return _pca_new_plan(route, connection, context)


def pca_public_fit(model: PythonObject, args: PythonObject, project: Bool, context: PythonObject) raises -> PythonObject:
    """`PCA.fit(X, y=None)` / `fit_transform(X, y=None)`: the old door's UNPACK in its order, a NEW member state
    fitted (dense, CSR or the DeviceRows fold), PACK AS VIEWS. Returns the model or the projection."""
    var nk = pca_keys()
    var state = classical_family_admit(model)
    if len(args) != 2:
        raise Error("TypeError: native PCA fitting requires X and ignored y")
    # The ignored target keeps its native input admission; X uses PCA's own admission below.
    sequential_admit_value(args[1], context)
    if py_get(context, nk[].k_ndarray) is None:
        raise Error("ImportError: mojolearn: PCA requires optional NumPy support. Install it with: "
                    + 'python -m pip install "mojolearn[numpy]" ("mojolearn[verify]" also includes NumPy).')
    var operation = String("fit_transform") if project else String("fit")
    var fields = pca_fit_fields(state, operation, context)
    var route = pca_fit_estimator_route(model, fields, context)
    var connection = route.connection
    var capabilities = pca_capabilities(connection)
    if pca_fit_host_only(model):
        raise Error("ImportError: mojolearn: no CPU implementation of the PCA fit on the host class; "
                    + "the host PCA transforms a saved model only")
    var preflight = pca_fit_preflight(fields, operation, context)
    var solver = preflight[0]
    var whiten = preflight[1]
    if whiten:
        pca_whiten_capability(connection)
    # Mutable scalar storage frozen before input preparation can release the GIL.
    var settings = List[PCAFitScalar]()
    var count_setting = pca_fit_scalar_capture(py_item(fields, nk[].k_n_components), settings, context)
    var extra_setting = -1
    var power_setting = -1
    if solver == "randomized":
        extra_setting = pca_fit_scalar_capture(py_item(fields, nk[].k_n_oversamples), settings, context)
        power_setting = pca_fit_scalar_capture(py_item(fields, nk[].k_iterated_power), settings, context)
    var source = args[0]
    var provider = PCA_PROVIDER_PINS.get_or_create_ptr()[].providers[connection]
    # An identical exact fit (no projection) of a DeviceRows fold resident on the device is gathered there by the
    # fold entry (no host gather, no upload of X); the decision reads only what the old door read
    # (`pca_fold_connection` was connected only for a DeviceRows fold). A `device="cpu"` estimator takes the
    # fold's host rows.
    var fold_ok = False
    var plan = MemberPlan()
    var plan_ready = False
    if (pca_mode(connection) == 1 and not project and solver != "randomized"
            and route.device != DEVICE_CPU and door_is_device_rows(source, context)):
        plan = _pca_public_plan(model, route, connection, provider, context)
        plan_ready = True
        fold_ok = (plan.route.flags & DECOMP_ROUTE_FOLD) != 0 and plan.route.has_fourth
    # The input's kind, read once: a SciPy CSR X under the sparse rule is fitted without densifying; every other
    # sparse X is densified as before; a dense X is admitted with its finite test deferred to the entry.
    var format = host_sparse_format(source)
    var x: AdmittedX
    if format.byte_length() > 0:
        if format == "csr" and pca_csr_eligible(solver, whiten, py_item(fields, nk[].k_n_components)):
            var csr_connection = pca_csr_connection(route.device, route.mode, context)
            if csr_connection >= 0:
                var csr = DecompCsr(source, "PCA", context)
                # audit-9: a row storing a column twice is densified as before (nothing written before this test)
                if csr_rows_ascending(csr.ptr, csr.idx, csr.rows):
                    var sparse = _pca_csr_fit(model, state, fields, csr, solver, settings, count_setting,
                                              csr_connection, route, connection, provider, project, operation, context)
                    if sparse.taken:
                        _ = settings^
                        _ = fields^
                        return sparse.result
                csr.keep_alive()
        x = decomp_admit_densified(source, format, context)
    else:
        x = admit_x_unrecorded(source, "PCA", context, defer_finite=True, device_x=fold_ok)
    var on_device = x.store.active()
    var rows = x.rows
    var cols = x.cols
    var b = builtin_types()
    var source_type = py_type(source)
    # Native C-f32 ndarray/Array/buffer inputs read in place are uncopied; sequences, sparse, pandas, Torch are not.
    var direct = source_type is py_item(context, nk[].k_ndarray) or source_type is py_item(context, nk[].k_array_class) or source_type is b[].t_memoryview or source_type is py_item(context, nk[].k_array_type) or source_type is b[].t_bytearray
    var copied = not direct or not x.borrowed
    # RUN: the route and the shape refusals (bindings/pca_fit_run.mojo), at the old door's stage.
    var fit_route = pca_fit_solver_route(solver == "full", solver == "randomized", cols, capabilities)
    var randomized = fit_route.randomized
    pca_check_shape(fit_route, rows, cols, pca_mode(connection))
    # UNPACK: n_components' kind (exact type tests); RUN: the kept-component rule.
    var requested = py_item(fields, nk[].k_n_components)
    var kind = PCA_KIND_COUNT
    if randomized:
        pass  # the randomized solver reads an integer count only
    elif py_type(requested) is b[].t_str and String(requested) == "mle":
        kind = PCA_KIND_MLE
    elif py_type(requested) is b[].t_float or py_type(requested) is py_item(context, nk[].k_float64).type:
        kind = PCA_KIND_FRACTION
    var keep_mode = pca_keep_mode(kind, randomized)
    var fraction = Float64(0)
    var count_given = 0
    if keep_mode == PCA_KEEP_FRACTION:
        fraction = Float64(py=settings[count_setting].convert(operation, context, False))
    elif keep_mode == PCA_KEEP_COUNT and requested is not None:
        count_given = Int(py=settings[count_setting].convert(operation, context, True))
    var count = pca_keep_plan(keep_mode, rows, cols, fraction, requested is not None, count_given)
    pca_check_solver_count(fit_route, count, rows, cols)
    var words = List[Float64](length=DECOMP_PARAM_COUNT, fill=0.0)
    words[0] = Float64(DECOMP_KIND_PCA)
    words[1] = Float64(count) if keep_mode == PCA_KEEP_COUNT else -1.0
    words[2] = Float64(keep_mode)
    words[3] = fraction
    words[4] = 2.0 if randomized else (1.0 if solver == "full" else 0.0)
    words[5] = 1.0 if whiten else 0.0
    if randomized:
        var normalizer = py_item(fields, nk[].k_power_iteration_normalizer)
        if py_type(normalizer) is not b[].t_str or (String(normalizer) != "auto" and String(normalizer) != "QR" and String(normalizer) != "LU" and String(normalizer) != "none"):
            raise Error("power_iteration_normalizer must be 'auto', 'QR', 'LU' or 'none'")
        var seed_value = py_item(fields, nk[].k_random_state)
        if seed_value is not None and py_type(seed_value) is not b[].t_int:
            raise Error("TypeError: random_state must be None or an int (the counter-based RNG takes an integer seed)")
        var oversamples = Int(py=settings[extra_setting].convert(operation, context, True))
        pca_check_oversamples(oversamples)
        var iterations = -1
        var power = py_item(fields, nk[].k_iterated_power)
        if not (py_type(power) is b[].t_str and String(power) == "auto"):
            iterations = Int(py=settings[power_setting].convert(operation, context, True))
        pca_check_solver_caps(randomized, capabilities)
        # The low 32 bits of the seed by Python's int.__and__ (UNPACK's read of an arbitrary-precision int).
        if seed_value is not None:
            words[8] = Float64(Int(py=py_call(py_item(b[].t_int.__dict__, nk[].k___and__), seed_value, PythonObject(0xFFFFFFFF))))
        words[6] = Float64(oversamples)
        words[7] = Float64(iterations)
    else:
        pca_check_solver_caps(randomized, capabilities)
    if not plan_ready:
        plan = _pca_public_plan(model, route, connection, provider, context)
    plan.params = words^
    var projection = PythonObject(None)
    # NEW-TO-KEEP (round 3 safety): the projection allocated and its address read before NEW, so no raise between
    # NEW and the fit's try leaks the state (same allocation, still before the fit)
    var projection_address = 0
    if project:
        projection = sequential_array(Python.tuple(rows, count), py_item(context, nk[].k_float32), context)
        projection_address = Int(py=sequential_address(projection))
    var call = member_new(plan)
    if on_device:
        call.x = MemberMatrix(x.store.base_id, x.store.base_rows, cols)
        call.x.home = MEMBER_HOME_DEVICE
        call.row_index = MemberMatrix(x.store.index_id, rows, 1, MEMBER_I64)
        call.row_index.home = MEMBER_HOME_DEVICE
    else:
        call.x = MemberMatrix(x.address, rows, cols)
    call.flags = MEMBER_X_FINITE if x.finite else 0
    if project:
        call.fit_output = MEMBER_OP_TRANSFORM
        call.dst = MemberMatrix(projection_address, rows, count)
    var keep = _pca_fit_run(model, state, context, plan^, provider, call^, whiten, copied)
    if project and keep != count:
        projection = _pca_crop(projection, rows, keep, context)
    _ = settings^
    _ = fields^
    _ = x^
    return projection if project else model


def _pca_hold(model: PythonObject, fields: PythonObject, connection: Int, whiten: Bool, fit_rows: Int,
    features: Int, count: Int, context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when the compared arrays are still its views and the decoded words
    are its own, for this connection; else the fitted attributes imported ONCE into a new state (with the current
    whiten), kept, and the five arrays re-pointed to its views."""
    var nk = pca_keys()
    var provider = PCA_PROVIDER_PINS.get_or_create_ptr()[].providers[connection]
    var words: List[Float64] = [1.0 if whiten else 0.0, Float64(fit_rows), Float64(features), Float64(count)]
    var held = member_held_object_view(model, provider, context, _pca_view_keys(fields, count), words)
    if held.published:
        return held^
    var plan: MemberPlan
    var prior = member_held_route_plan(model, provider, context)
    if prior.published:
        plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
    else:
        var mode = py_get(fields, nk[].k_numeric_mode)
        if mode is None:
            mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
        plan = _pca_new_plan(pca_route(model, fields, mode, context), connection, context)
    var params = List[Float64](length=DECOMP_PARAM_COUNT, fill=0.0)
    params[0] = Float64(DECOMP_KIND_PCA)
    params[1] = -1.0
    params[5] = 1.0 if whiten else 0.0
    plan.params = params^
    var stand_in = 0
    var state = _decomposition_state(model, fields, context, plan, True, whiten, count, features, fit_rows, stand_in)
    var keep = 0
    var owner = _pca_pack_views(model, classical_family_admit(model), context, plan, state, provider, whiten, False,
                                False, keep, stand_in)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def pca_public_query(model: PythonObject, source: PythonObject, inverse: Bool, context: PythonObject) raises -> PythonObject:
    """`PCA.transform(X)` / `inverse_transform(X)`: the old door's admission (settings, fitted words and the
    connection, the per-model record), the hold, one member call with the GIL released."""
    var admitted = pca_query_admitted(model, context, String("inverse_transform") if inverse else String("transform"))
    var fields = admitted.fields
    var fit_rows = admitted.state.fit_rows
    var features = admitted.state.features
    var count = admitted.state.count
    var whiten = admitted.state.whiten
    var connection = admitted.state.connection
    var held = MemberHeldView()
    # A DeviceRows fold of a plain identical transform is gathered on the device by the fold entry (the old door's
    # condition; the vendor word is read for a DeviceRows fold only); its route is the held plan's.
    var fold_ok = False
    if (not inverse and not whiten and pca_mode(connection) == 1 and door_is_device_rows(source, context)
            and pca_vendor(connection) != "cpu"):
        held = _pca_hold(model, fields, connection, whiten, fit_rows, features, count, context)
        fold_ok = (held.plan.route.flags & DECOMP_ROUTE_FOLD) != 0 and held.plan.route.has_fourth
    var py = Python()
    var format = host_sparse_format(source)
    var x: AdmittedX
    if format.byte_length() > 0:
        # an explicit host inference class (HostPCA) keeps its densified projection (its saved-model contract)
        if format == "csr" and not inverse and not whiten and not pca_fit_host_only(model):
            var csr_connection = pca_csr_query_connection(pca_vendor(connection), pca_mode(connection), context)
            if csr_connection >= 0:
                var csr = DecompCsr(source, "PCA", context)
                classical_check_width(csr.cols, features, "PCA")
                if not held.published:
                    held = _pca_hold(model, fields, connection, whiten, fit_rows, features, count, context)
                var output = _pca_output(Python.tuple(csr.rows, count), context)
                var call = MemberCall(held.plan.route, held.state)
                _pca_csr_route(call, csr_connection)
                call.x = MemberMatrix(csr.request_block(False, 0, 0, 0), csr.rows, csr.cols)
                call.dst = MemberMatrix(Int(py=sequential_address(output)), csr.rows, count)
                call.flags = MEMBER_X_CSR
                try:
                    with GILReleased(py):
                        _ = member_call(held.plan.member, MEMBER_OP_TRANSFORM, call)
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = csr
                    _ = held.keeper
                    _ = output
                    raise released_error^
                csr.keep_alive()
                _ = held.keeper
                return output
        x = decomp_admit_densified(source, format, context)
    else:
        x = admit_x_unrecorded(source, "PCA", context, defer_finite=not inverse and not whiten, device_x=fold_ok)
    var rows = x.rows
    if x.cols != (count if inverse else features):
        if inverse:
            raise Error("mojolearn PCA component count differs from fit")
        classical_check_width(x.cols, features, "PCA")
    if not held.published:
        held = _pca_hold(model, fields, connection, whiten, fit_rows, features, count, context)
    var output = _pca_output(Python.tuple(rows, features if inverse else count), context)
    var call = MemberCall(held.plan.route, held.state)
    if x.store.active():
        call.x = MemberMatrix(x.store.base_id, x.store.base_rows, x.cols)
        call.x.home = MEMBER_HOME_DEVICE
        call.row_index = MemberMatrix(x.store.index_id, rows, 1, MEMBER_I64)
        call.row_index.home = MEMBER_HOME_DEVICE
    else:
        call.x = MemberMatrix(x.address, rows, x.cols)
    call.dst = MemberMatrix(Int(py=sequential_address(output)), rows, features if inverse else count)
    if whiten:
        # the old door's per-call scan of the four fitted buffers, now views of the state's blocks, with its
        # whiten capability refusal in the old order (components_, mean_, capability, fit rows, singular_values_,
        # explained_variance_): the member tests the plan route's PCA_CAP_* word (wave 4f; the old order costs
        # the same on the success path: one capability word test either way)
        call.flags = MEMBER_STATE_UNTESTED
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_INVERSE_TRANSFORM if inverse else MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = x
        _ = held.keeper
        _ = output
        raise released_error^
    _ = x^
    _ = held.keeper
    return output


# ---------------------------------------------------------- THE PUBLIC DOOR: TruncatedSVD (lane typed-core-L5, wave 4f)
# UNPACK -> member_call -> PACK over the decomposition member with the view hold, as PCA above. The old door
# (bindings/tsvd_native_door.mojo `tsvd_fit` for a non-host model, `_csr_fit`, `_csr_transform`, `_project`,
# `tsvd_transform`, `tsvd_inverse_transform`, `_resident_lease`, `_reads_stored`; recoverable at a622721c6f) is
# kept stage by stage: tol and algorithm, the input's kind, input_copied_, the shape refusal, the component count,
# the randomized options in their order and words, its outputs and its attribute writes in its order. The member
# runs the same requests on the same entries: the estimators image's TSVD driver (`route.entry`: Gram, fused,
# explained, transform, inverse), the x_decomp image's (`route.second`, the door's `route.extra`: randomized,
# TSQR, the CSR fit and projection), the base image's TSVD fold entry (`route.fourth`: a DeviceRows fold fit), and
# the resident lease of the components (the member's own, opened at the first transform of a fitted state, as the
# door's `tsvd_owner_lease` was opened at the first transform of a fitted model). The host class
# (`_HOST_INFERENCE_ONLY`) keeps its own fit (bindings/tsvd_native_door.mojo `tsvd_fit`: its CPU connection and
# late mode refusal); its transform and inverse_transform run here on the same route the old door used for it.
#
# Blocks: components_ -> DECOMP_BLOCK_COMPONENTS, singular_values_ -> DECOMP_BLOCK_SINGULAR,
# explained_variance_ -> DECOMP_BLOCK_VARIANCE, explained_variance_ratio_ -> DECOMP_BLOCK_RATIO: all four views.
# Compared per call: components_ (the one array the old door read per call, by address). Words compared:
# n_features_in_, n_components_ (the old door read both per call), so a replaced array or count imports once.


def _tsvd_new_plan(held: DecompRoute, extra: Int, randomized: Bool, context: PythonObject) raises -> MemberPlan:
    """The member plan of the estimator's TruncatedSVD route, resolved ONCE per route (the caller first asks the
    held owner)."""
    var plan = MemberPlan()
    plan.route = _tsvd_member_route(held, extra, randomized, context, False)
    plan.family = MEMBER_FAMILY_DECOMPOSITION
    plan.kind = DECOMP_KIND_TSVD
    plan.member = member_resolve_family(MEMBER_FAMILY_DECOMPOSITION, plan.route)
    return plan^


def _tsvd_public_plan(model: PythonObject, held: DecompRoute, provider: PythonObject, randomized: Bool,
    context: PythonObject) raises -> MemberPlan:
    """The plan the held state was made with for this route (a refit resolves nothing), else resolved once. A
    randomized fit on a plan made by an exact fit adds the x_decomp store once (kept with the next owner)."""
    var prior = member_held_route_plan(model, provider, context)
    if not prior.published:
        return _tsvd_new_plan(held, held.extra, randomized, context)
    var plan = MemberPlan()
    swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
    if (randomized and (plan.route.flags & DECOMP_ROUTE_RANDOMIZED) != 0
            and (plan.route.flags & DECOMP_ROUTE_XD_STORE) == 0):
        _xd_store_route(context, "tsvd_decomp_store", plan.route)
    return plan^


def _tsvd_random_words(fields: PythonObject, context: PythonObject, mut words: List[Float64]) raises:
    """The old door's randomized options (`_randomized` / `_csr_fit`), in its order and words:
    power_iteration_normalizer, n_iter ('auto': -1), n_oversamples, random_state's type, the seed's low 32 bits.
    A given n_iter goes to the driver as given, a negative one included (word [3] = 1: the member reads word [7]
    literally), as the old door's request did; 'auto' is word [7] = -1 with word [3] = 0."""
    var nk = tsvd_keys()
    var b = builtin_types()
    var normalizer = py_item(fields, nk[].k_power_iteration_normalizer)
    var name = String(normalizer) if py_type(normalizer) is b[].t_str else String("")
    tsvd_normalizer_check(name)  # RUN
    var n_iter = py_item(fields, nk[].k_n_iter)
    var auto = py_type(n_iter) is b[].t_str and String(n_iter) == "auto"
    var iterations = 0 if auto else tsvd_int(n_iter, context)
    var oversamples = tsvd_int(py_item(fields, nk[].k_n_oversamples), context)
    var seed = py_item(fields, nk[].k_random_state)
    if seed is None:
        seed = PythonObject(0)
    elif py_type(seed) is not b[].t_int:
        raise Error("TypeError: random_state must be None or an int (the counter-based RNG takes an integer seed)")
    # The Philox seed is taken mod 2^32, with Python integer semantics.
    var word = py_call(py_item(b[].t_int.__dict__, nk[].k___and__), seed, PythonObject(0xFFFFFFFF))
    words[6] = Float64(oversamples)
    words[3] = 0.0 if auto else 1.0
    words[7] = -1.0 if auto else Float64(iterations)
    words[8] = Float64(Int(py=word))


def _decomp_prior_readonly(fields: PythonObject, key: PythonObject, fit: Bool) raises -> Bool:
    """The read-only flag a hold-miss re-point keeps (wave 7 leftovers; lane R2-SAVE's rule, c54203e38c /
    337ed7f0cd): True when `fit` is False and the field `key` it replaces is an exact mojolearn Array marked
    read-only (an unpickled model whose resident query froze components_ before the pickle holds a read-only Array,
    which the old queries read as it was on every route). A fit publishes writable views. One field read per miss;
    a hit reads nothing."""
    if fit:
        return False
    var prior = py_get(fields, key)
    return fitted_is_freezable_any(prior) and Bool(py=prior._readonly)


def _tsvd_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    member_state: Int, provider: PythonObject, pins: PythonObject, fit: Bool, stand_in: Int = 0) raises -> PythonObject:
    """PACK AS VIEWS: hand `member_state` to the estimator's held owner (one record write) and point the four
    fitted arrays at views of its blocks, in the old door's order; `fit`: also n_components_, n_features_in_.
    `stand_in` (the import's `_STAND_*` bits): a block whose field the old query never read and whose words did
    not admit is not re-pointed (none of the three is compared by the hold)."""
    var nk = tsvd_keys()
    var call = MemberCall(plan.route, member_state)
    var keep = 0
    var cols = 0
    var blocks = List[Int](length=4, fill=0)
    try:
        var scalars_view = _export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=scalars_view.data)
        keep = Int(scalars[0])
        cols = Int(scalars[1])
        blocks[0] = _export(plan, call, DECOMP_BLOCK_COMPONENTS).data
        blocks[1] = _export(plan, call, DECOMP_BLOCK_SINGULAR).data
        blocks[2] = _export(plan, call, DECOMP_BLOCK_VARIANCE).data
        blocks[3] = _export(plan, call, DECOMP_BLOCK_RATIO).data
    except error:
        member_free(plan, call)
        raise error^
    var words: List[Float64] = [Float64(cols), Float64(keep)]
    var owner = member_held_object_keep(model, provider, context, pins, plan, member_state, words^)
    # mojolearn Arrays of the NumPy-free output context, as the old door published them (`_f32`: classical_typed
    # over `output_context`), writable until a resident query freezes components_ (`_tsvd_query_freeze`). Audit
    # lane AMISC (wave 6): these were `member_view_array` over the TruncatedSVD context, which the door connects
    # to NumPy (bindings/tsvd_native_door.mojo `classical_connect_numpy`): ndarrays where the old door gave Arrays.
    var output = py_item(context, nk[].k_output_context)
    # An import re-point keeps each replaced field's read-only flag (`_decomp_prior_readonly`; wave 7 leftovers).
    var components = member_view_native_array(owner, blocks[0], keep, cols, "<f4", output,
        _decomp_prior_readonly(fields, nk[].k_components_, fit))
    var keys = List[Int](capacity=2)
    member_held_key(keys, components, blocks[0])  # THE OBJECT KEY of the one compared view
    member_held_view_identify(owner, keys, List[Int]())
    py_setitem(fields, nk[].k_components_, components)
    if (stand_in & _STAND_SINGULAR) == 0:
        py_setitem(fields, nk[].k_singular_values_, member_view_native_array(owner, blocks[1], keep, 0, "<f4", output,
            _decomp_prior_readonly(fields, nk[].k_singular_values_, fit)))
    if (stand_in & _STAND_VARIANCE) == 0:
        py_setitem(fields, nk[].k_explained_variance_,
                   member_view_native_array(owner, blocks[2], keep, 0, "<f4", output,
                       _decomp_prior_readonly(fields, nk[].k_explained_variance_, fit)))
    if (stand_in & _STAND_RATIO) == 0:
        py_setitem(fields, nk[].k_explained_variance_ratio_,
                   member_view_native_array(owner, blocks[3], keep, 0, "<f4", output,
                       _decomp_prior_readonly(fields, nk[].k_explained_variance_ratio_, fit)))
    if fit:
        py_setitem(fields, nk[].k_n_components_, PythonObject(keep))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
    return owner


def _tsvd_fit_run(model: PythonObject, fields: PythonObject, context: PythonObject, var plan: MemberPlan,
    provider: PythonObject, pins: PythonObject, var call: MemberCall) raises:
    """RUN the fit `call` (a NEW state of `plan`) with the GIL released, freed on failure, then PACK AS VIEWS."""
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = _tsvd_pack_views(model, fields, context, plan, call.state, provider, pins, True)


def tsvd_public_fit(model: PythonObject, source: PythonObject, project: Bool, fold: Bool,
    context: PythonObject) raises -> PythonObject:
    """`TruncatedSVD.fit(X)` / `fit_transform(X)` of a non-host model: the old door's UNPACK in its order, a NEW
    member state fitted (dense, CSR or the DeviceRows fold), PACK AS VIEWS. Returns the projection (else None).
    `fold`: the operation may fit a DeviceRows fold on the device (fit only, as the old door)."""
    var nk = tsvd_keys()
    var b = builtin_types()
    var fields = py_fields(model)
    var tolerance = tsvd_attr(model, fields, "tol")
    decomp_scalar_admit(tolerance, context)
    tsvd_tol_refuse(Float64(py=py_call(b[].t_float, tolerance)))  # RUN
    var algorithm = tsvd_algorithm_code(tsvd_algorithm(fields))  # RUN
    if algorithm < 0:
        raise Error("NotImplementedError: mojolearn TruncatedSVD: algorithm=" + decomp_scalar_repr(py_item(fields, nk[].k_algorithm), context)
                    + " is not implemented; this class runs ('covariance_eigh', 'jacobi', 'randomized'). "
                    + "'arpack' is scipy's svds (implicitly restarted Lanczos), a different algorithm; "
                    + "accepting the name and running the Gram arm would be a silent substitution, which is "
                    + "why this raises (decomposition/NOT_IMPLEMENTED.tsv)")
    var randomized = algorithm == TSVD_ALGO_RANDOMIZED
    # The estimator's route: one record read when resolved (the old door read it here and resolved it where it
    # connected; a first fit's resolution now precedes X's admission).
    var held = tsvd_route(model, fields, context)
    var provider = tsvd_provider(held.connection)
    # The owner pins the estimators image's provider, as PCA's; the x_decomp image of `route.second` stays held
    # by the process's provider pins (TSVD_PROVIDER_PINS), as the old door relied on: no tuple per fit.
    var pins = provider
    # A DeviceRows fold of an identical exact fit is gathered on the device by the base image's fold entry (the
    # old door's `tsvd_fold_route`, its entry now the plan's); read only for a DeviceRows X.
    var fold_ok = False
    var plan = MemberPlan()
    var plan_ready = False
    if (tsvd_fold_route(fold, True, False, held.mode, held.device == DEVICE_CPU, algorithm)  # RUN
            and door_is_device_rows(source, context)):
        plan = _tsvd_public_plan(model, held, provider, randomized, context)
        plan_ready = True
        fold_ok = (plan.route.flags & DECOMP_ROUTE_FOLD) != 0 and plan.route.has_fourth
    var requested = py_item(fields, nk[].k_n_components)
    var given = requested is not None
    var words = List[Float64](length=DECOMP_PARAM_COUNT, fill=0.0)
    words[0] = Float64(DECOMP_KIND_TSVD)
    words[4] = 2.0 if randomized else 0.0
    var format = host_sparse_format(source)
    var admitted: AdmittedX
    if format.byte_length() > 0:
        if tsvd_csr_fit_route(format == "csr", algorithm, False) and decomp_csr_capable(held.extra):  # RUN
            var csr = DecompCsr(source, "TruncatedSVD", context)
            # audit-9: a row storing a column twice or out of order is densified as before (nothing written yet)
            if csr_rows_ascending(csr.ptr, csr.idx, csr.rows):
                py_setitem(fields, nk[].k_input_copied_, PythonObject(csr.copied()))
                var rows = csr.rows
                var cols = csr.cols
                if rows < 2 or cols < 2:
                    raise Error(tsvd_too_small(rows, cols))
                var nc = tsvd_component_count(given, tsvd_int(requested, context) if given else 0, rows, cols)  # RUN
                words[1] = Float64(nc) if given else -1.0
                _tsvd_random_words(fields, context, words)
                if not plan_ready:
                    plan = _tsvd_public_plan(model, held, provider, randomized, context)
                plan.params = words^
                # NEW-TO-KEEP (round 3 safety): the projection allocated before NEW (no raise between NEW and
                # the fit's try leaks the state)
                var projection = PythonObject(None)
                var projection_address = 0
                if project:
                    projection = tsvd_f32(Python.tuple(rows, nc), context)
                    projection_address = tsvd_address(projection, context)
                var call = member_new(plan)
                call.x = MemberMatrix(csr.request_block(False, 0, 0, 0), rows, cols)
                call.flags = MEMBER_X_CSR
                if project:
                    call.fit_output = MEMBER_OP_TRANSFORM
                    call.dst = MemberMatrix(projection_address, rows, nc)
                _tsvd_fit_run(model, fields, context, plan^, provider, pins, call^)
                csr.keep_alive()
                return projection
            csr.keep_alive()
        admitted = decomp_admit_densified(source, format, context)
    else:
        admitted = admit_x_unrecorded(source, "TruncatedSVD", context, defer_finite=True, device_x=fold_ok)
    py_setitem(fields, nk[].k_input_copied_, PythonObject(decomp_input_copied(admitted, context)))
    var rows = admitted.rows
    var cols = admitted.cols
    if rows < 2 or cols < 2:
        raise Error(tsvd_too_small(rows, cols))
    var nc = tsvd_component_count(given, tsvd_int(requested, context) if given else 0, rows, cols)  # RUN
    words[1] = Float64(nc) if given else -1.0
    var on_device = admitted.store.active()
    var extra = held.extra
    if randomized and not on_device:
        # The route's x_decomp connection; one that did not connect is refused in the old door's words.
        if extra < 0:
            var decomp = tsvd_decomp(held, context)
            if py_type(decomp) is b[].t_str:
                raise Error(String(decomp))
        _tsvd_random_words(fields, context, words)
        if extra < 0:
            extra = tsvd_connect(tsvd_decomp(held, context), held.mode,
                                 decomp_route_expected_vendor(held.device, context))
            plan = _tsvd_new_plan(held, extra, True, context)
            plan_ready = True
    if not plan_ready:
        plan = _tsvd_public_plan(model, held, provider, randomized, context)
    plan.params = words^
    # NEW-TO-KEEP (round 3 safety): the projection allocated before NEW (no raise between NEW and the fit's try
    # leaks the state)
    var projection = PythonObject(None)
    var projection_address = 0
    if project:
        projection = tsvd_f32(Python.tuple(rows, nc), context)
        projection_address = tsvd_address(projection, context)
    var call = member_new(plan)
    if on_device:
        call.x = MemberMatrix(admitted.store.base_id, admitted.store.base_rows, cols)
        call.x.home = MEMBER_HOME_DEVICE
        call.row_index = MemberMatrix(admitted.store.index_id, rows, 1, MEMBER_I64)
        call.row_index.home = MEMBER_HOME_DEVICE
    else:
        call.x = MemberMatrix(admitted.address, rows, cols)
    call.flags = MEMBER_X_FINITE if admitted.finite else 0
    if project:
        call.fit_output = MEMBER_OP_TRANSFORM
        call.dst = MemberMatrix(projection_address, rows, nc)
    _tsvd_fit_run(model, fields, context, plan^, provider, pins, call^)
    _ = admitted^
    return projection


def _tsvd_hold(model: PythonObject, fields: PythonObject, held: DecompRoute, features: Int, count: Int,
    context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state when components_ is still its view and n_features_in_ /
    n_components_ are its own, for this route; else the fitted attributes imported ONCE into a new state, kept,
    and the four arrays re-pointed to its views."""
    var nk = tsvd_keys()
    var provider = tsvd_provider(held.connection)
    var words: List[Float64] = [Float64(features), Float64(count)]
    var keys = List[Int](capacity=2)
    _pca_key(keys, py_get(fields, nk[].k_components_))
    var hold = member_held_object_view(model, provider, context, keys, words)
    if hold.published:
        return hold^
    var plan: MemberPlan
    var prior = member_held_route_plan(model, provider, context)
    if prior.published:
        plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
    else:
        plan = _tsvd_new_plan(held, held.extra, False, context)
    var params = List[Float64](length=DECOMP_PARAM_COUNT, fill=0.0)
    params[0] = Float64(DECOMP_KIND_TSVD)
    params[1] = -1.0
    plan.params = params^
    var stand_in = 0
    var state = _decomposition_state(model, fields, context, plan, True, False, count, features, 0, stand_in)
    var owner = _tsvd_pack_views(model, fields, context, plan, state, provider, provider, False, stand_in)
    hold.plan = plan^
    hold.state = state
    hold.keeper = owner
    hold.published = True
    return hold^


def _tsvd_query_freeze(fields: PythonObject, flags: Int) raises -> Int:
    """THE READ-ONLY RULE of the old door (f2ed0dbf1e bindings/tsvd_owner_boundary_unpack.mojo `tsvd_owner_lease`,
    from `_project` and `tsvd_inverse_transform`): on a route whose member keeps a resident lease of components_
    (DECOMP_ROUTE_RESIDENT, `_lease` in core/decomposition_member.mojo), the dense transform and inverse_transform
    freeze components_ (the `_readonly` flag, honoured by the Array's `__array_interface__` and `__buffer__`) when it
    is an exact mojolearn Array owning its words, and answer 0 (the lease is kept); any other storage is left alone
    and MEMBER_NO_RESIDENT comes back (lease 0: the per-call upload, as the old door). Other routes: 0, nothing read.
    Audit lane AMISC (wave 6): before, the member kept the lease and nothing froze components_ at all, so an
    in-place write left the device copy stale."""
    if (flags & DECOMP_ROUTE_RESIDENT) == 0:
        return 0
    var nk = tsvd_keys()
    var components = py_get(fields, nk[].k_components_)
    if not fitted_owns_store_any(components):
        return MEMBER_NO_RESIDENT
    if not Bool(py=components._readonly):
        _ = fitted_freeze_any(components)
    return 0


def tsvd_public_query(model: PythonObject, source: PythonObject, inverse: Bool,
    context: PythonObject) raises -> PythonObject:
    """`TruncatedSVD.transform(X)` / `inverse_transform(X)`: the old door's admissions, fitted-word reads and
    refusals in its order, the hold, one member call with the GIL released."""
    var nk = tsvd_keys()
    var fields = py_fields(model)
    var py = Python()
    if inverse:
        # X @ components_ (no mean); Z admitted with its finite test, as the old door's decomp_admit
        var z = decomp_admit(source, "TruncatedSVD", context)
        var z_rows = z.rows
        var nc_in = tsvd_int(tsvd_attr(model, fields, "n_components_"), context)
        tsvd_check_components(nc_in, z.cols)  # RUN
        var nf = tsvd_int(tsvd_attr(model, fields, "n_features_in_"), context)
        var restored = tsvd_f32(Python.tuple(z_rows, nf), context)
        var hold = _tsvd_hold(model, fields, tsvd_route(model, fields, context), nf, nc_in, context)
        var back = MemberCall(hold.plan.route, hold.state)
        back.x = MemberMatrix(z.address, z_rows, nc_in)
        back.dst = MemberMatrix(tsvd_address(restored, context), z_rows, nf)
        back.flags = _tsvd_query_freeze(fields, hold.plan.route.flags)
        try:
            with GILReleased(py):
                _ = member_call(hold.plan.member, MEMBER_OP_INVERSE_TRANSFORM, back)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = fields
            _ = z
            _ = restored
            _ = hold.keeper
            raise released_error^
        _ = z^
        _ = hold.keeper
        return restored
    if not py_contains(fields, nk[].k_components_):
        raise Error("mojolearn TruncatedSVD: call fit before transform")
    # The input's kind, read once: a SciPy CSR X is projected without densifying when the route's x_decomp image
    # exports the CSR routes (an explicit host inference class keeps its densified projection, its saved-model
    # contract); every other sparse X is densified as before; a dense X's finite test is the entry's.
    var format = host_sparse_format(source)
    var admitted: AdmittedX
    if format.byte_length() > 0:
        if format == "csr" and not tsvd_host_only(model):
            var held = tsvd_route(model, fields, context)
            if decomp_csr_capable(held.extra):
                var csr = DecompCsr(source, "TruncatedSVD", context)
                var csr_features = tsvd_int(tsvd_attr(model, fields, "n_features_in_"), context)
                tsvd_check_features(csr_features, csr.cols)  # RUN
                var csr_nc = tsvd_int(tsvd_attr(model, fields, "n_components_"), context)
                var csr_hold = _tsvd_hold(model, fields, held, csr_features, csr_nc, context)
                var projected = tsvd_f32(Python.tuple(csr.rows, csr_nc), context)
                var sparse = MemberCall(csr_hold.plan.route, csr_hold.state)
                sparse.x = MemberMatrix(csr.request_block(False, 0, 0, 0), csr.rows, csr.cols)
                sparse.dst = MemberMatrix(tsvd_address(projected, context), csr.rows, csr_nc)
                sparse.flags = MEMBER_X_CSR
                try:
                    with GILReleased(py):
                        _ = member_call(csr_hold.plan.member, MEMBER_OP_TRANSFORM, sparse)
                except released_error:
                    # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                    _ = fields
                    _ = projected
                    _ = csr
                    _ = csr_hold.keeper
                    raise released_error^
                csr.keep_alive()
                _ = csr_hold.keeper
                return projected
        admitted = decomp_admit_densified(source, format, context)
    else:
        admitted = admit_x_unrecorded(source, "TruncatedSVD", context, defer_finite=True)
    var rows = admitted.rows
    var cols = admitted.cols
    var features = tsvd_int(tsvd_attr(model, fields, "n_features_in_"), context)
    tsvd_check_features(features, cols)  # RUN
    var nc = tsvd_int(tsvd_attr(model, fields, "n_components_"), context)
    var out = tsvd_f32(Python.tuple(rows, nc), context)
    var hold = _tsvd_hold(model, fields, tsvd_route(model, fields, context), features, nc, context)
    var call = MemberCall(hold.plan.route, hold.state)
    call.x = MemberMatrix(admitted.address, rows, cols)
    call.dst = MemberMatrix(tsvd_address(out, context), rows, nc)
    call.flags = (MEMBER_X_FINITE if admitted.finite else 0) | _tsvd_query_freeze(fields, hold.plan.route.flags)
    try:
        with GILReleased(py):
            _ = member_call(hold.plan.member, MEMBER_OP_TRANSFORM, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = admitted
        _ = out
        _ = hold.keeper
        raise released_error^
    _ = admitted^
    _ = hold.keeper
    return out
