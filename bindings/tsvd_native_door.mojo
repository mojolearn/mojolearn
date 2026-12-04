# SPDX-License-Identifier: Apache-2.0
# The native TruncatedSVD owner: every public TruncatedSVD operation (fit,
# fit_transform, transform, inverse_transform) is one call into tsvd_c. It
# checks the parameters and converts X once, selects the numeric-mode
# bindings, runs the route the Python shell ran with the same native
# kernels and typed requests in the same order, and stores the
# fitted attributes under the names, types and shapes the shell stored:
#   algorithm='randomized'   x_decomp_tsvd_randomized (x_decomp/tsvd_owner.mojo),
#                            the steps `_randomized_decompose` sequenced
#   FAST TSVD_QFIX, tall X   x_decomp_tsvd_tsqr, the steps `_tsvd_tsqr_components`
#                            sequenced, then tsvd_explained
#   otherwise (the Gram)     tsvd_fit_explained, or tsvd_fit then tsvd_explained
# fit_transform projects the X the fit converted (tsvd_transform), with no
# second conversion and no Python between the two.
from core.mode_answer import MODE_FAMILY_TSVD, answer_mode_word
from std.python import Python, PythonObject
from bindings.py_cpython_table import cpython_table
from bindings.native_loaded_module_door import NativeModules
from bindings.native_class_admission_door import class_record, class_admit
from std.python._cpython import PyObjectPtr
from bindings.py_scalars import builtin_types
from bindings.py_error_raise import (
    native_error_raise, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_IMPORT, ERR_ATTRIBUTE, ERR_RUNTIME,
)
from bindings.py_balanced import py_call, py_get, py_type, py_fields, py_setitem, py_contains
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_typed
from bindings.native_buffer_address_unpack import native_buffer_address
from bindings.admitted_input_unpack import admit_x, AdmittedX, admitted_finite_refuse, admit_x_unrecorded
from bindings.decomp_inputs_unpack import decomp_admit, decomp_input_copied
from bindings.host_sparse_native_door import host_sparse_format
from bindings.decomp_csr_unpack import decomp_admit_densified
from bindings.public_lifecycle_owner_door import lifecycle_begin, lifecycle_end, lifecycle_complete, lifecycle_result
from bindings.decomp_scalar_admission_unpack import decomp_scalar_admit, decomp_scalar_repr
from x_decomp.tsvd_run import (
    _too_small, tsvd_component_count, tsvd_normalizer_check, tsvd_tol_refuse, tsvd_algorithm_code, tsvd_fold_route,
    tsvd_csr_fit_route, tsvd_tsqr_route, tsvd_tsqr_refuse, tsvd_randomized_refuse, tsvd_exact_route,
    tsvd_check_features, tsvd_check_components, tsvd_check_stored_shape, tsvd_resident_capable, TSVD_QFIX_BIT,
    TSVD_ALGO_RANDOMIZED,
)
from core.pca_native_api import PCAFoldStore
from core.tsvd_native_api import (
    TSVDFitRequest, TSVDQueryRequest, TSVD_GRAM, TSVD_FUSED, TSVD_EXPLAINED,
    TSVD_RANDOMIZED, TSVD_TSQR, TSVD_FOLD, TSVD_CAP_FUSED, TSVD_CAP_RANDOMIZED,
    TSVD_CAP_TSQR, TSVD_CAP_RESIDENT,
)
from bindings.tsvd_descriptor_boundary_door import (
    tsvd_factory,
    tsvd_connect,
    tsvd_run_fit,
    tsvd_run_query,
)
from x_decomp.tsvd_descriptor_boundary_run import tsvd_capabilities, tsvd_qfix, tsvd_vendor
from core.pca_native_api import pca_vendor_name
from bindings.decomp_device_route_door import (
    decomp_route_hit, decomp_route_keep, decomp_route_resolve_device, decomp_route_on_cpu_image, decomp_cpu_table,
    decomp_route_expected_vendor, DecompRoute,
)
from bindings.tsvd_owner_boundary_unpack import tsvd_owner_drop, tsvd_owner_lease, TSVDLeasePin
from bindings.tsvd_keys_unpack import (
    tsvd_keys, TSVD_OPN_FIT, TSVD_OPN_FIT_TRANSFORM, TSVD_OPN_TRANSFORM, TSVD_OPN_VENDOR_USED,
)
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item
from bindings.py_c_entry import c_entry_args
from providers.python.member_decomposition_boundary_door import tsvd_public_fit, tsvd_public_query
from bindings.tsvd_route_unpack import (
    _host_only, _attr, _int, _mode, _host_connection, TSVDRouted, _route_read, _route_tables, _route_resolve,
    _route, _decomp, _components, _address, _f32, _algorithm,
)

#: The classes TruncatedSVD's entry raises (its ladder before the conversion: these, else ValueError).
comptime _TSVD_ERRORS = ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_IMPORT | ERR_ATTRIBUTE | ERR_RUNTIME


def _admitted(model: PythonObject, context: PythonObject) raises -> Bool:
    var nk = tsvd_keys()
    # TruncatedSVD itself or a subclass: its MRO, read through type's own
    # descriptor, holds the connected class.
    var b = builtin_types()
    var cls = py_type(model)
    if py_type(cls) is not b[].t_type:
        return False
    var target = py_item(context, nk[].k_tsvd_class)
    if py_type(target) is not b[].t_type:
        return False
    # CPython's own subtype test walks the same tp_mro by identity in one
    # native call (no MRO tuple fetch or per-row Python indexing).
    # Resolved once per process in the shared table (pass 2), not by name per call.
    var t = cpython_table()
    return t[].PyType_IsSubtype(cls._obj_ptr, target._obj_ptr) != 0


def tsvd_route_vendor(model: PythonObject, fields: PythonObject, context: PythonObject) raises -> String:
    """`vendor_used`: the vendor word the estimator's compiled image reports
    (`cpu` for a `device="cpu"` estimator), read from its resolved route."""
    return pca_vendor_name(tsvd_vendor(_route(model, fields, context).connection))


def _randomized(model: PythonObject, fields: PythonObject, x: PythonObject, rows: Int, cols: Int, nc: Int,
                route: DecompRoute, context: PythonObject, test: Bool) raises:
    """algorithm='randomized': `_randomized_decompose(x, nc, center=False,
    ...)` as one x_decomp call, its arrays stored as the shell stored them."""
    var nk = tsvd_keys()
    var b = builtin_types()
    # The route's x_decomp connection; one that did not connect is refused
    # here and below at the stages the per-call connection refused it.
    var connection = route.extra
    if connection < 0:
        var decomp = _decomp(route, context)
        if py_type(decomp) is b[].t_str:
            raise Error(String(decomp))
    var normalizer = py_item(fields, nk[].k_power_iteration_normalizer)
    var name = String(normalizer) if py_type(normalizer) is b[].t_str else String("")
    tsvd_normalizer_check(name)  # RUN
    if connection < 0:
        connection = tsvd_connect(_decomp(route, context), route.mode, decomp_route_expected_vendor(route.device, context))
    var n_iter = py_item(fields, nk[].k_n_iter)
    var auto = py_type(n_iter) is b[].t_str and String(n_iter) == "auto"
    var iterations = 0 if auto else _int(n_iter, context)
    var oversamples = _int(py_item(fields, nk[].k_n_oversamples), context)
    var seed = py_item(fields, nk[].k_random_state)
    if seed is None:
        seed = PythonObject(0)
    elif py_type(seed) is not b[].t_int:
        raise Error("TypeError: random_state must be None or an int (the counter-based RNG takes an integer seed)")
    tsvd_randomized_refuse((tsvd_capabilities(connection) & TSVD_CAP_RANDOMIZED) != 0)  # RUN
    # The Philox seed is taken mod 2^32, with Python integer semantics
    # (`_Kit.rand`'s `int(seed) & 0xFFFFFFFF`).
    var word = py_call(py_item(b[].t_int.__dict__, nk[].k___and__), seed, PythonObject(0xFFFFFFFF))
    var components = _f32(Python.tuple(nc, cols), context)
    var singular = _f32(Python.tuple(nc), context)
    var variance = _f32(Python.tuple(nc), context)
    var ratio = _f32(Python.tuple(nc), context)
    # Lane a8d: `test` appends the finite flag; the driver returns X's
    # finite status word, taken off the variance total it computes anyway.
    var request = TSVDFitRequest(_address(x, context), _address(components, context), _address(singular, context),
        _address(variance, context), _address(ratio, context), rows, cols, nc, oversamples, iterations,
        auto, Int(py=word), test, TSVD_RANDOMIZED, PCAFoldStore())
    var result = tsvd_run_fit(connection, request)
    if test:
        admitted_finite_refuse(result.finite, _TSVD_EST)
    _ = components  # keep the Python object alive through the native call above
    _ = ratio  # keep the Python object alive through the native call above
    _ = variance  # keep the Python object alive through the native call above
    _ = singular  # keep the Python object alive through the native call above
    py_setitem(fields, nk[].k_components_, components)
    py_setitem(fields, nk[].k_singular_values_, singular)
    py_setitem(fields, nk[].k_explained_variance_, variance)
    py_setitem(fields, nk[].k_explained_variance_ratio_, ratio)


def _tsqr_connection(route: DecompRoute, rows: Int, cols: Int, nc: Int) raises -> Int:
    # The old kit treats an unavailable flag entry as zero. Keep that refusal
    # order: an unavailable decomposition image (the route's `extra` did not
    # connect) does not disable the Gram fit.
    if route.extra < 0:
        return -1
    var flags = 0
    try:
        flags = tsvd_qfix(route.extra)
    except ignored:
        return -1
    if tsvd_tsqr_route((flags & TSVD_QFIX_BIT) != 0, rows, cols, nc):  # RUN
        return route.extra
    return -1


comptime _TSVD_EST = "TruncatedSVD"


# TOMBSTONE: _tsvd_scan (the parallel host scan of a deferred X before the TSQR and randomized drivers) deleted 2026-11-09 by lane a8d-device-x-decomp-manifold; code recoverable at 0ce88411d3.
# Both drivers now return X's finite status word over their own upload
# (x_decomp/tsvd_owner.mojo `finite_word`), as the Gram entries do.


def _exact(model: PythonObject, fields: PythonObject, admitted: AdmittedX, rows: Int, cols: Int, nc: Int,
           route: DecompRoute, connection: Int, context: PythonObject) raises:
    """Existing TSQR/Gram/fused route, preserving each public publication stage."""
    var nk = tsvd_keys()
    var x = admitted.array
    var test = not admitted.finite
    var variance = _f32(Python.tuple(nc), context)
    var ratio = _f32(Python.tuple(nc), context)
    py_setitem(fields, nk[].k_explained_variance_, variance)
    py_setitem(fields, nk[].k_explained_variance_ratio_, ratio)
    var components = _f32(Python.tuple(nc, cols), context)
    var singular = _f32(Python.tuple(nc), context)
    var request = TSVDFitRequest(_address(x, context), _address(components, context), _address(singular, context),
        _address(variance, context), _address(ratio, context), rows, cols, nc, 0, 0, False, 0, test,
        TSVD_GRAM, PCAFoldStore())
    var tsqr = _tsqr_connection(route, rows, cols, nc)
    if tsqr >= 0:
        tsvd_tsqr_refuse((tsvd_capabilities(tsqr) & TSVD_CAP_TSQR) != 0)  # RUN
        request.route = TSVD_TSQR
        var result = tsvd_run_fit(tsqr, request)
        if test:
            admitted_finite_refuse(result.finite, _TSVD_EST)
        py_setitem(fields, nk[].k_components_, components)
        py_setitem(fields, nk[].k_singular_values_, singular)
    else:
        py_setitem(fields, nk[].k_components_, components)
        py_setitem(fields, nk[].k_singular_values_, singular)
        request.route = tsvd_exact_route((tsvd_capabilities(connection) & TSVD_CAP_FUSED) != 0)  # RUN
        var fused = request.route == TSVD_FUSED
        var result = tsvd_run_fit(connection, request)
        if test:
            admitted_finite_refuse(result.finite, _TSVD_EST)
        if fused:
            _ = x
            _ = components
            _ = singular
            _ = variance
            _ = ratio
            return
    request.route = TSVD_EXPLAINED
    request.test_finite = False
    _ = tsvd_run_fit(connection, request)
    _ = x
    _ = components
    _ = singular
    _ = variance
    _ = ratio


# TOMBSTONE-NOTE (lane typed-core-L5 wave 4f): `_csr_fit`, `_csr_transform`, `tsvd_transform` and
# `tsvd_inverse_transform` moved to the decomposition member and the public door
# (core/decomposition_member.mojo `_fit_tsvd_csr` / `_query_tsvd_csr`,
# providers/python/member_decomposition_boundary_door.mojo `tsvd_public_fit` / `tsvd_public_query`); the old
# code is recoverable at a622721c6f.


def tsvd_fit[PROJECT: Bool = False](model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """Fit of the HOST class (`_HOST_INFERENCE_ONLY`; every other TruncatedSVD fits through
    providers/python/member_decomposition_boundary_door.mojo `tsvd_public_fit`, lane typed-core-L5 wave 4f):
    its own CPU connection and late mode refusal, a sparse X densified, the randomized or exact route; with
    PROJECT (fit_transform) the projection of the X the fit converted (`_project`, no second conversion), else
    None. The host class never took the CSR or the DeviceRows fold route (both refused `host`), so those branches
    went with the move."""
    var nk = tsvd_keys()
    var b = builtin_types()
    var fields = py_fields(model)
    # New components replace the old: their device copy goes now (N351).
    tsvd_owner_drop(model)
    var tolerance = _attr(model, fields, "tol")
    decomp_scalar_admit(tolerance, context)
    tsvd_tol_refuse(Float64(py=py_call(b[].t_float, tolerance)))  # RUN
    var algorithm = tsvd_algorithm_code(_algorithm(fields))  # RUN
    if algorithm < 0:
        raise Error("NotImplementedError: mojolearn TruncatedSVD: algorithm=" + decomp_scalar_repr(py_item(fields, nk[].k_algorithm), context)
                    + " is not implemented; this class runs ('covariance_eigh', 'jacobi', 'randomized'). "
                    + "'arpack' is scipy's svds (implicitly restarted Lanczos), a different algorithm; "
                    + "accepting the name and running the Gram arm would be a silent substitution, which is "
                    + "why this raises (decomposition/NOT_IMPLEMENTED.tsv)")
    var routed = _route_read(model, fields, context)
    var format = host_sparse_format(source)
    var admitted: AdmittedX
    if format.byte_length() > 0:
        admitted = decomp_admit_densified(source, format, context)
    else:
        admitted = admit_x_unrecorded(source, "TruncatedSVD", context, defer_finite=True)
    py_setitem(fields, nk[].k_input_copied_, PythonObject(decomp_input_copied(admitted, context)))
    var rows = admitted.rows
    var cols = admitted.cols
    if rows < 2 or cols < 2:
        raise Error(_too_small(rows, cols))
    var nc = _components(fields, rows, cols, context)
    var x = admitted.array
    # The explicit host class keeps its own CPU connection and its late mode
    # refusal; its route stays unresolved (the x_decomp image is connected by
    # the fit that needs it, as before).
    var route = routed.route
    var connection = _host_connection(model, fields, context)
    if algorithm == TSVD_ALGO_RANDOMIZED:
        _randomized(model, fields, x, rows, cols, nc, route, context, not admitted.finite)
    else:
        _exact(model, fields, admitted, rows, cols, nc, route, connection, context)
    py_setitem(fields, nk[].k_n_components_, PythonObject(nc))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
    comptime if PROJECT:
        var projected = _project(model, fields, admitted, context)
        _ = x^
        _ = admitted^
        return projected
    else:
        _ = x^
        _ = admitted^
        return PythonObject(None)


def _resident_lease(model: PythonObject, connection: Int, stored: PythonObject,
                    components: PythonObject, context: PythonObject) raises -> TSVDLeasePin:
    # Keep the existing read-only/owning-array rule and resident fallback.
    # The native lease owner pins the image and component storage through RUN.
    if not tsvd_resident_capable(tsvd_capabilities(connection)):  # RUN
        return TSVDLeasePin(PythonObject(None), 0)
    if components is not stored and not _reads_stored(stored, components, context):
        tsvd_owner_drop(model)
        return TSVDLeasePin(PythonObject(None), 0)
    return tsvd_owner_lease(model, connection, stored)


def _reads_stored(stored: PythonObject, components: PythonObject, context: PythonObject) raises -> Bool:
    """Whether the admitted `components` are the stored Array's own words, read in place. With NumPy connected
    `admit_x` hands back an ndarray VIEW of the fit's mojolearn Array (bindings/sequential_inputs_door.mojo
    `sequential_input`), a new object on every call, so the identity test alone dropped the lease on every
    transform of a NumPy process and each call uploaded the components again (lane gs-fix-4:
    test_tsvd_native_boundary / test_decomp_resident_lifecycle, 0 leases on the L40S). A cast copy (another
    dtype or order) has its own address and stays per call, as before. One type compare and two address reads."""
    var nk = tsvd_keys()
    if py_type(stored) is not py_item(context, nk[].k_array_class):
        return False
    return _address(components, context) == Int(py=stored._addr)


def _project(model: PythonObject, fields: PythonObject, admitted: AdmittedX, context: PythonObject,
             test: Bool = False) raises -> PythonObject:
    """`transform` of a converted X: X V^T through tsvd_transform. `test`
    (lane a7d): X was admitted with `defer_finite` and not scanned; the
    entry tests it over its own upload and returns the status word."""
    var nk = tsvd_keys()
    var x = admitted.array
    var rows = admitted.rows
    var cols = admitted.cols
    tsvd_check_features(_int(_attr(model, fields, "n_features_in_"), context), cols)  # RUN
    var nc = _int(_attr(model, fields, "n_components_"), context)
    var out = _f32(Python.tuple(rows, nc), context)
    var connection = _route(model, fields, context).connection
    var stored = py_item(fields, nk[].k_components_)
    var components = admit_x(stored, 2, "components_", context)
    var lease = _resident_lease(model, connection, stored, components, context)
    var request = TSVDQueryRequest(admitted.address, _address(components, context), _address(out, context),
        rows, cols, nc, False, test, lease.lease > 0, lease.lease)
    var status = tsvd_run_query(connection, request)
    if test:
        admitted_finite_refuse(status, _TSVD_EST)
    _ = lease
    _ = x
    _ = components  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    _ = components^
    return out


def tsvd_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = c_entry_args(args_ptr, 4, "TypeError: tsvd_native_call requires model, operation, arguments and connected context")
        var model = call[0]
        var b = builtin_types()
        if py_type(call[1]) is not b[].t_str or py_type(call[2]) is not b[].t_tuple:
            raise Error("TypeError: native TruncatedSVD operation and argument tuple are required")
        var nk = tsvd_keys()
        var operation = py_op_code(nk[].ops, call[1])
        var args = call[2]
        var context = call[3]
        if py_type(context) is not b[].t_dict:
            raise Error("TypeError: native TruncatedSVD requires connected context")
        if not _admitted(model, context):
            raise Error("TypeError: the native TruncatedSVD owner requires a TruncatedSVD instance")
        classical_connect_numpy(context)
        if operation < 0:
            raise Error("unknown private TruncatedSVD operation")
        if operation == TSVD_OPN_VENDOR_USED:
            # A metadata read: no lifecycle, no X.
            return PythonObject(tsvd_route_vendor(model, py_fields(model), context)).steal_data()
        # The shared lifecycle owner takes the method name: built once, as before.
        var method = String(py=call[1])
        # The whole public lifecycle (the former `_mode` wrappers): fitted
        # check (NotFittedError), X refusals, width and feature-name checks,
        # fit bookkeeping, NumPy results for callers outside the package. A
        # scipy.sparse X is densified by decomp_input (documented).
        var depth = lifecycle_begin(model, method, args[0], True, True, True, context)
        var result = PythonObject(None)
        try:
            # Lane typed-core-L5 wave 4f: every operation but the host class's fit runs on the decomposition
            # member (providers/python/member_decomposition_boundary_door.mojo); the host test is the class
            # record the old fit read once per fit.
            if operation == TSVD_OPN_FIT or operation == TSVD_OPN_FIT_TRANSFORM:
                var project = operation == TSVD_OPN_FIT_TRANSFORM
                if _host_only(model):
                    if project:
                        # the transform projects the X the fit converted: one conversion (inside tsvd_fit)
                        result = tsvd_fit[True](model, args[0], context)
                    else:
                        _ = tsvd_fit(model, args[0], context)
                        result = model
                else:
                    result = tsvd_public_fit(model, args[0], project, not project, context)
                    if not project:
                        result = model
            elif operation == TSVD_OPN_TRANSFORM:
                result = tsvd_public_query(model, args[0], False, context)
            else:
                result = tsvd_public_query(model, args[0], True, context)
        finally:
            lifecycle_end(model, method, depth)
        lifecycle_complete(model, method, args[0], False, context)
        result = lifecycle_result(model, method, result, "", context)
        return result.steal_data()
    except error:
        return native_error_raise(error, _TSVD_ERRORS)
