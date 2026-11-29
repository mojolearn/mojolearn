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
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.native_class_admission_door import class_record, class_admit
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error
from bindings.native_error_class import error_without_class
from bindings.py_balanced import py_call, py_get, py_type, py_fields, py_setitem, py_contains
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_typed
from bindings.native_buffer_address_unpack import native_buffer_address
from bindings.admitted_input_unpack import admit_x, AdmittedX, admitted_finite_refuse, admit_x_unrecorded
from bindings.device_rows_door import door_rows_refuse
from bindings.decomp_inputs_unpack import decomp_admit, decomp_input_copied
from bindings.host_sparse_native_door import host_sparse_format
from bindings.decomp_csr_unpack import DecompCsr, decomp_admit_densified
from core.decomp_csr_impl import csr_rows_ascending
from bindings.decomp_csr_door import decomp_csr_capable, decomp_csr_fit, decomp_csr_project
from bindings.public_lifecycle_owner_door import lifecycle_begin, lifecycle_end, lifecycle_complete, lifecycle_result
from bindings.decomp_scalar_admission_unpack import decomp_scalar_admit, decomp_scalar_repr
from x_decomp.tsvd_run import _too_small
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
from core.device_route import DEVICE_CPU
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

#: x_decomp/tsqr_core.mojo TS_MAX_N (`_linalg_impl._TS_MAX_N`): the widest X the TSQR takes
comptime _TS_MAX_N = 512
#: x_decomp/qfix.mojo TSVD_QFIX's bit in `x_decomp_qfix_flags`
comptime _QFIX_TSVD = 2


def _admitted(model: PythonObject, context: PythonObject) raises -> Bool:
    var nk = tsvd_keys()
    # TruncatedSVD itself or a subclass: its MRO, read through type's own
    # descriptor, holds the connected class.
    var b = native_loaded_module("builtins")
    var cls = py_type(model)
    if py_type(cls) is not b.type:
        return False
    var target = py_item(context, nk[].k_tsvd_class)
    if py_type(target) is not b.type:
        return False
    # CPython's own subtype test walks the same tp_mro by identity in one
    # native call (no MRO tuple fetch or per-row Python indexing).
    # Resolved once per process in the shared table (pass 2), not by name per call.
    var t = cpython_table()
    return t[].PyType_IsSubtype(cls._obj_ptr, target._obj_ptr) != 0


def _host_only(model: PythonObject) raises -> Bool:
    var nk = tsvd_keys()
    # An explicit host inference class (`_HOST_INFERENCE_ONLY` in its class
    # dictionaries) transforms a saved model; it never fits.
    # Depends only on the class rows: resolved once per class state
    # (native_class_admission re-checks after any class modification).
    var mods = NativeModules()
    var cls = py_type(model)
    var record = class_record(mods, _HOST_ONLY_SLOT, cls)
    if record is not None:
        return Bool(py=record)
    var b = native_loaded_module("builtins")
    var mro = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, cls)
    var found = False
    for k in range(len(mro)):  # driver-loop: over the model class's MRO
        var class_fields = py_call(py_item(b.type.__dict__, nk[].k___dict__).__get__, mro[k])
        if py_get(class_fields, nk[].k__HOST_INFERENCE_ONLY) is not None:
            found = True
            break
    class_admit(mods, _HOST_ONLY_SLOT, cls, PythonObject(found))
    return found


comptime _HOST_ONLY_SLOT = "tsvd_host_inference_only_v1"


def _attr(model: PythonObject, fields: PythonObject, name: String) raises -> PythonObject:
    """`model.<name>` for an instance field, with Python's AttributeError."""
    if not py_contains(fields, name):
        raise Error("AttributeError: '" + String(py_type(model).__name__) + "' object has no attribute '" + name + "'")
    return fields[name]


def _int(value: PythonObject, context: PythonObject) raises -> Int:
    decomp_scalar_admit(value, context)
    return Int(py=py_call(native_loaded_module("builtins").int, value))


def _mode(fields: PythonObject, context: PythonObject) raises -> String:
    var nk = tsvd_keys()
    # The estimator's numeric mode (None: the process mode), as
    # `_backend.binding` resolves it.
    var b = native_loaded_module("builtins")
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    if py_type(mode) is not b.str:
        raise Error("numeric_mode must be fast, identical or None")
    # The exact spellings answer natively (two Python calls per use before;
    # p3 rank 833); any other text is normalized as before.
    var text = String(py=mode)
    if text == "identical" or text == "fast":
        answer_mode_word(text, MODE_FAMILY_TSVD)
        return text
    var name = String(py_call(py_call(mode.strip).lower))
    if name != "identical" and name != "fast":
        raise Error("numeric_mode must be fast, identical or None")
    answer_mode_word(name, MODE_FAMILY_TSVD)
    return name


def _host_connection(model: PythonObject, fields: PythonObject, context: PythonObject) raises -> Int:
    var nk = tsvd_keys()
    # Keep _HostBound._bind's late mode refusal without calling that Python
    # method or loading a module during fit. Import setup pins the CPU image.
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is not None and (py_type(mode) is not py_type(PythonObject("")) or String(mode) != "identical"):
        var type_type = native_loaded_module("builtins").type
        var name = String(py_call(py_item(type_type.__dict__, nk[].k___name__).__get__, py_type(model)))
        raise Error("mojolearn: " + name + " runs IDENTICAL only on the host; this model was saved " + decomp_scalar_repr(mode, context))
    return tsvd_connect(py_item(context, nk[].k_tsvd_host_factory), 1, "cpu")


@fieldwise_init
struct TSVDRouted(Movable):
    """The estimator's route as one operation reads it. `found`: `route` is
    resolved. Otherwise `route` holds the device and tier the resolution
    will use (connection -1), and `mode` is the object it is stored for."""
    var found: Bool
    var route: DecompRoute
    var mode: PythonObject


def _route_read(model: PythonObject, fields: PythonObject, context: PythonObject) raises -> TSVDRouted:
    """The per-call read (bindings/decomp_device_route_door.mojo): the mode
    object (the process default when None), one record read and three
    pointer compares; the device is not read. A miss validates the mode word and the
    device where the old code validated the mode (before X is admitted); the
    binding tables are read by `_route_resolve`, where the old code
    connected."""
    var nk = tsvd_keys()
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    var hit = decomp_route_hit(model, mode, context)
    if hit.found:
        return TSVDRouted(True, hit.route, mode)
    var tier = 1 if _mode(fields, context) == "identical" else 0
    var device = decomp_route_resolve_device(fields, tier, context)
    return TSVDRouted(False, DecompRoute(device, -1, tier), mode)


def _route_tables(route: DecompRoute, context: PythonObject) raises -> Bool:
    """True when the route reads the CPU image's tables (`tsvd_cpu_bindings`,
    `tsvd_cpu_decomp`: a `cpu` route of a GPU installation, identical only)."""
    var cpu_image = decomp_route_on_cpu_image(route.device, context)
    if cpu_image:
        # Both tables load together (one `connect_cpu`); the late connect
        # runs at most once, on the first missing one.
        if decomp_cpu_table(context, PythonObject("tsvd_cpu_bindings")) is None or py_get(context, "tsvd_cpu_decomp") is None:
            raise Error("ImportError: device='cpu' is not connected in this installation")
    return cpu_image


def _route_resolve(model: PythonObject, routed: TSVDRouted, context: PythonObject) raises -> DecompRoute:
    """The estimator's resolved route: on a miss, the estimators image's
    connection and (when it connects) the x_decomp image's, of the device
    tables or of the CPU tables, stored for the estimator's later calls."""
    if routed.found:
        return routed.route
    var b = native_loaded_module("builtins")
    var route = routed.route
    var cpu_image = _route_tables(route, context)
    var name = String("identical") if route.mode == 1 else String("fast")
    var vendor = decomp_route_expected_vendor(route.device, context)
    var factory = tsvd_factory(context, String("tsvd_cpu_bindings") if cpu_image else String("tsvd_bindings"), name)
    route.connection = tsvd_connect(factory, route.mode, vendor)
    # The x_decomp image (randomized, TSQR). One that is unbuilt or foreign
    # is refused by the fit that needs it, in the old words (`_decomp_refuse`).
    var decomp = tsvd_factory(context, String("tsvd_cpu_decomp") if cpu_image else String("tsvd_decomp"), name)
    if py_type(decomp) is not b.str:
        try:
            route.extra = tsvd_connect(decomp, route.mode, vendor)
        except ignored:
            route.extra = -1
    decomp_route_keep(model, route, routed.mode, context, Python.tuple(factory, decomp))
    return route


def _route(model: PythonObject, fields: PythonObject, context: PythonObject) raises -> DecompRoute:
    var routed = _route_read(model, fields, context)
    return _route_resolve(model, routed, context)


def _decomp(route: DecompRoute, context: PythonObject) raises -> PythonObject:
    """The x_decomp factory of a route whose `extra` did not connect (the
    refusal path of a fit that needs it)."""
    var name = String("identical") if route.mode == 1 else String("fast")
    return tsvd_factory(context, String("tsvd_cpu_decomp") if _route_tables(route, context) else String("tsvd_decomp"), name)


def tsvd_route_vendor(model: PythonObject, fields: PythonObject, context: PythonObject) raises -> String:
    """`vendor_used`: the vendor word the estimator's compiled image reports
    (`cpu` for a `device="cpu"` estimator), read from its resolved route."""
    return pca_vendor_name(tsvd_vendor(_route(model, fields, context).connection))


def _components(fields: PythonObject, rows: Int, cols: Int, context: PythonObject) raises -> Int:
    var nk = tsvd_keys()
    # `_component_count`: n_components (None: the smaller dimension) in [1, cols].
    var requested = py_item(fields, nk[].k_n_components)
    var value = min(rows, cols) if requested is None else _int(requested, context)
    if value < 1 or value > cols:
        raise Error("mojolearn n_components must be in [1, " + String(cols) + "], got " + String(value))
    return value


def _address(value: PythonObject, context: PythonObject) raises -> Int:
    var nk = tsvd_keys()
    # Only admitted native arrays reach this UNPACK helper. Array owns its
    # address slot; other admitted storage exposes the native buffer directly.
    if py_type(value) is py_item(context, nk[].k_array_class):
        return Int(py=value._addr)
    return native_buffer_address(value)


def _f32(shape: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = tsvd_keys()
    # A zero-filled C-order float32 mojolearn Array (`_buffer.empty`).
    return classical_typed(shape, "<f4", py_item(context, nk[].k_output_context))


def _algorithm(fields: PythonObject) raises -> String:
    """The algorithm name ('' for a non-str value, which no arm accepts)."""
    var nk = tsvd_keys()
    var value = py_item(fields, nk[].k_algorithm)
    if py_type(value) is native_loaded_module("builtins").str:
        return String(value)
    return ""


def _randomized(model: PythonObject, fields: PythonObject, x: PythonObject, rows: Int, cols: Int, nc: Int,
                route: DecompRoute, context: PythonObject, test: Bool) raises:
    """algorithm='randomized': `_randomized_decompose(x, nc, center=False,
    ...)` as one x_decomp call, its arrays stored as the shell stored them."""
    var nk = tsvd_keys()
    var b = native_loaded_module("builtins")
    # The route's x_decomp connection; one that did not connect is refused
    # here and below at the stages the per-call connection refused it.
    var connection = route.extra
    if connection < 0:
        var decomp = _decomp(route, context)
        if py_type(decomp) is b.str:
            raise Error(String(decomp))
    var normalizer = py_item(fields, nk[].k_power_iteration_normalizer)
    var name = String(normalizer) if py_type(normalizer) is b.str else String("")
    if name != "auto" and name != "QR" and name != "LU" and name != "none":
        raise Error("power_iteration_normalizer must be 'auto', 'QR', 'LU' or 'none'")
    if connection < 0:
        connection = tsvd_connect(_decomp(route, context), route.mode, decomp_route_expected_vendor(route.device, context))
    var n_iter = py_item(fields, nk[].k_n_iter)
    var auto = py_type(n_iter) is b.str and String(n_iter) == "auto"
    var iterations = 0 if auto else _int(n_iter, context)
    var oversamples = _int(py_item(fields, nk[].k_n_oversamples), context)
    var seed = py_item(fields, nk[].k_random_state)
    if seed is None:
        seed = PythonObject(0)
    elif py_type(seed) is not b.int:
        raise Error("TypeError: random_state must be None or an int (the counter-based RNG takes an integer seed)")
    if (tsvd_capabilities(connection) & TSVD_CAP_RANDOMIZED) == 0:
        raise Error("NotImplementedError: mojolearn TruncatedSVD: this build of _mojolearn_x_decomp does not export "
                    + "x_decomp_tsvd_randomized; rebuild it with bindings/build_x_decomp.sh")
    # The Philox seed is taken mod 2^32, with Python integer semantics
    # (`_Kit.rand`'s `int(seed) & 0xFFFFFFFF`).
    var word = py_call(py_item(b.int.__dict__, nk[].k___and__), seed, PythonObject(0xFFFFFFFF))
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
    if (flags & _QFIX_TSVD) == 0:
        return -1
    if cols >= 1 and cols <= _TS_MAX_N and rows >= cols and nc >= 1 and nc <= cols:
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
        if (tsvd_capabilities(tsqr) & TSVD_CAP_TSQR) == 0:
            raise Error("NotImplementedError: mojolearn TruncatedSVD: this build of _mojolearn_x_decomp does not export "
                        + "x_decomp_tsvd_tsqr; rebuild it with bindings/build_x_decomp.sh")
        request.route = TSVD_TSQR
        var result = tsvd_run_fit(tsqr, request)
        if test:
            admitted_finite_refuse(result.finite, _TSVD_EST)
        py_setitem(fields, nk[].k_components_, components)
        py_setitem(fields, nk[].k_singular_values_, singular)
    else:
        py_setitem(fields, nk[].k_components_, components)
        py_setitem(fields, nk[].k_singular_values_, singular)
        var fused = (tsvd_capabilities(connection) & TSVD_CAP_FUSED) != 0
        request.route = TSVD_FUSED if fused else TSVD_GRAM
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


def _csr_fit(model: PythonObject, fields: PythonObject, source: PythonObject, route: DecompRoute,
             context: PythonObject, project: Bool, mut taken: Bool) raises -> PythonObject:
    """algorithm='randomized' on a SciPy CSR X (lane sc-sparse-pca-1): the
    uncentred randomized solver of x_decomp/csr_pca.mojo on the caller's
    CSR, never densified (bindings/decomp_csr_door.mojo), its arrays stored
    under the dense randomized fit's names, shapes and types; with `project`
    the fitted projection X components_^T is returned (else None).
    `taken` False (audit-9): a row stores a column twice or out of order;
    nothing was written and the caller densifies as before (the explained
    variance's column deviations, `csr_segment_css_cell`, centre each stored
    word, exact only for one word per (row, column))."""
    var nk = tsvd_keys()
    var b = native_loaded_module("builtins")
    var x = DecompCsr(source, _TSVD_EST, context)
    if not csr_rows_ascending(x.ptr, x.idx, x.rows):
        x.keep_alive()
        taken = False
        return PythonObject(None)
    py_setitem(fields, nk[].k_input_copied_, PythonObject(x.copied()))
    var rows = x.rows
    var cols = x.cols
    if rows < 2 or cols < 2:
        raise Error(_too_small(rows, cols))
    var nc = _components(fields, rows, cols, context)
    # `_randomized`'s option refusals, in its order and words
    var normalizer = py_item(fields, nk[].k_power_iteration_normalizer)
    var name = String(normalizer) if py_type(normalizer) is b.str else String("")
    if name != "auto" and name != "QR" and name != "LU" and name != "none":
        raise Error("power_iteration_normalizer must be 'auto', 'QR', 'LU' or 'none'")
    var n_iter = py_item(fields, nk[].k_n_iter)
    var auto = py_type(n_iter) is b.str and String(n_iter) == "auto"
    var iterations = 0 if auto else _int(n_iter, context)
    var oversamples = _int(py_item(fields, nk[].k_n_oversamples), context)
    var seed = py_item(fields, nk[].k_random_state)
    if seed is None:
        seed = PythonObject(0)
    elif py_type(seed) is not b.int:
        raise Error("TypeError: random_state must be None or an int (the counter-based RNG takes an integer seed)")
    var word = py_call(py_item(b.int.__dict__, nk[].k___and__), seed, PythonObject(0xFFFFFFFF))
    var components = _f32(Python.tuple(nc, cols), context)
    var singular = _f32(Python.tuple(nc), context)
    var variance = _f32(Python.tuple(nc), context)
    var ratio = _f32(Python.tuple(nc), context)
    var projection = PythonObject(None)
    var projection_address = 0
    if project:
        projection = _f32(Python.tuple(rows, nc), context)
        projection_address = _address(projection, context)
    _ = decomp_csr_fit(route.extra, x, False, False, nc, oversamples, iterations, auto, Int(py=word),
        _address(components, context), 0, _address(variance, context), _address(ratio, context),
        _address(singular, context), projection_address, _TSVD_EST)
    x.keep_alive()
    py_setitem(fields, nk[].k_components_, components)
    py_setitem(fields, nk[].k_singular_values_, singular)
    py_setitem(fields, nk[].k_explained_variance_, variance)
    py_setitem(fields, nk[].k_explained_variance_ratio_, ratio)
    py_setitem(fields, nk[].k_n_components_, PythonObject(nc))
    py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
    return projection


def _csr_transform(model: PythonObject, fields: PythonObject, source: PythonObject, connection: Int,
                   context: PythonObject) raises -> PythonObject:
    """`transform` of a SciPy CSR X (lane sc-sparse-pca-1): X components_^T
    by the sparse projection, never densified."""
    var nk = tsvd_keys()
    var x = DecompCsr(source, _TSVD_EST, context)
    if x.cols != _int(_attr(model, fields, "n_features_in_"), context):
        raise Error("mojolearn TruncatedSVD feature count differs from fit")
    var nc = _int(_attr(model, fields, "n_components_"), context)
    var stored = py_item(fields, nk[].k_components_)
    var components = admit_x(stored, 2, "components_", context)
    if Int(py=components.shape[0]) != nc or Int(py=components.shape[1]) != x.cols:
        raise Error("mojolearn TruncatedSVD components_ shape differs from fit")
    var out = _f32(Python.tuple(x.rows, nc), context)
    decomp_csr_project(connection, x, _address(components, context), 0, _address(out, context), nc, _TSVD_EST)
    x.keep_alive()
    _ = components  # keep the Python object alive through the native call above
    _ = stored
    return out


def tsvd_fit[PROJECT: Bool = False](model: PythonObject, source: PythonObject, context: PythonObject,
                                    fold: Bool = False) raises -> PythonObject:
    """Fit; with PROJECT (fit_transform) return the projection of the X the
    fit converted (`_project`, no second conversion), else None.
    Fit-only resident folds retain their native store descriptor, with no host X.
    Lane sc-sparse-pca-1: the projection moved here from `tsvd_c` (the same
    `_project` call on the same admitted X and the same fields dictionary,
    one `py_fields` read fewer), so a CSR fit can return its own.
    """
    var nk = tsvd_keys()
    var b = native_loaded_module("builtins")
    var fields = py_fields(model)
    # New components replace the old: their device copy goes now (N351).
    tsvd_owner_drop(model)
    var tolerance = _attr(model, fields, "tol")
    decomp_scalar_admit(tolerance, context)
    if Float64(py=py_call(b.float, tolerance)) != 0.0:
        raise Error("NotImplementedError: mojolearn TruncatedSVD: tol is ARPACK's convergence tolerance "
                    + "and algorithm='arpack' is not implemented; leave tol=0.0")
    var algorithm = _algorithm(fields)
    if algorithm != "randomized" and algorithm != "covariance_eigh" and algorithm != "jacobi":
        raise Error("NotImplementedError: mojolearn TruncatedSVD: algorithm=" + decomp_scalar_repr(py_item(fields, nk[].k_algorithm), context)
                    + " is not implemented; this class runs ('covariance_eigh', 'jacobi', 'randomized'). "
                    + "'arpack' is scipy's svds (implicitly restarted Lanczos), a different algorithm; "
                    + "accepting the name and running the Gram arm would be a silent substitution, which is "
                    + "why this raises (decomposition/NOT_IMPLEMENTED.tsv)")
    # A SciPy sparse X (TruncatedSVD's main input) is densified once, and the
    # input_copied_ flag is read off the admission (no second view of X).
    # Lane a7d: a borrowed X is not scanned here (defer_finite); the Gram
    # entries test it over their own upload; the TSQR and randomized drivers
    # return its status word too (lane a8d).
    # Lane a8d: an identical exact (Gram) fit of a cross-validation fold
    # resident on the device is gathered there by the base binding's
    # `tsvd_fit_fold` (no host gather, no upload of X); the TSQR route is
    # `fast` only and the randomized driver uploads X itself, so those (and
    # the host class) get the fold's host rows.
    # A `device="cpu"` estimator takes the fold's host rows too: the fold
    # entry is the device image's.
    var host = _host_only(model)
    var routed = _route_read(model, fields, context)
    var fold_entry = py_get(context, nk[].k_tsvd_fold_factory)
    var fold_ok = (fold and fold_entry is not None and not host and routed.route.mode == 1
                   and routed.route.device != DEVICE_CPU and algorithm != "randomized")
    # Lane sc-sparse-pca-1: the input's kind, read once here where decomp_admit read it. A SciPy CSR X of a
    # randomized fit is fitted without densifying (`_csr_fit`) when the route's decomposition image exports the
    # CSR routes; every other sparse X is densified as before; a dense X is admitted exactly as decomp_admit
    # admitted it (one format read, one test).
    var format = host_sparse_format(source)
    var admitted: AdmittedX
    if format.byte_length() > 0:
        if format == "csr" and algorithm == "randomized" and not host:
            var resolved = _route_resolve(model, routed, context)
            routed = TSVDRouted(True, resolved, routed.mode)
            if decomp_csr_capable(resolved.extra):
                var taken = True
                var projected = _csr_fit(model, fields, source, resolved, context, PROJECT, taken)
                if taken:
                    return projected
        admitted = decomp_admit_densified(source, format, context)
    else:
        admitted = admit_x_unrecorded(source, "TruncatedSVD", context, defer_finite=True, device_x=fold_ok)
    py_setitem(fields, nk[].k_input_copied_, PythonObject(decomp_input_copied(admitted, context)))
    var rows = admitted.rows
    var cols = admitted.cols
    if rows < 2 or cols < 2:
        raise Error(_too_small(rows, cols))
    var nc = _components(fields, rows, cols, context)
    if admitted.store.active():
        var components = _f32(Python.tuple(nc, cols), context)
        var singular = _f32(Python.tuple(nc), context)
        var variance = _f32(Python.tuple(nc), context)
        var ratio = _f32(Python.tuple(nc), context)
        var connection = tsvd_connect(fold_entry, 1, String(py_item(context, nk[].k_vendor)))
        var request = TSVDFitRequest(0, _address(components, context), _address(singular, context),
            _address(variance, context), _address(ratio, context), rows, cols, nc, 0, 0, False, 0, True,
            TSVD_FOLD, PCAFoldStore(admitted.store.base_id, admitted.store.base_rows, admitted.store.index_id))
        var words = tsvd_run_fit(connection, request)
        _ = components
        _ = singular
        _ = variance
        _ = ratio
        door_rows_refuse(words.finite, words.in_range, _TSVD_EST, admitted.store.base_rows)
        py_setitem(fields, nk[].k_components_, components)
        py_setitem(fields, nk[].k_singular_values_, singular)
        py_setitem(fields, nk[].k_explained_variance_, variance)
        py_setitem(fields, nk[].k_explained_variance_ratio_, ratio)
        py_setitem(fields, nk[].k_n_components_, PythonObject(nc))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(cols))
        comptime if PROJECT:
            return _project(model, fields, admitted, context)
        else:
            _ = admitted^
            return PythonObject(None)
    var x = admitted.array
    # The explicit host class keeps its own CPU connection and its late mode
    # refusal; its route stays unresolved (the x_decomp image is connected by
    # the fit that needs it, as before).
    var route = routed.route
    var connection = -1
    if host:
        connection = _host_connection(model, fields, context)
    else:
        route = _route_resolve(model, routed, context)
        connection = route.connection
    if algorithm == "randomized":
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
    if (tsvd_capabilities(connection) & TSVD_CAP_RESIDENT) == 0:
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
    if cols != _int(_attr(model, fields, "n_features_in_"), context):
        raise Error("mojolearn TruncatedSVD feature count differs from fit")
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


def tsvd_transform(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = tsvd_keys()
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k_components_):
        raise Error("mojolearn TruncatedSVD: call fit before transform")
    # Lane a7d: no host scan of a borrowed X; the transform entry tests it.
    # Lane sc-sparse-pca-1: the input's kind, read once here where decomp_admit read it. A SciPy CSR X is
    # projected without densifying (`_csr_transform`) when the route's decomposition image exports the CSR
    # routes; every other sparse X is densified as before; a dense X is admitted exactly as before.
    var format = host_sparse_format(source)
    var admitted: AdmittedX
    if format.byte_length() > 0:
        # an explicit host inference class keeps its densified projection (its saved-model contract)
        if format == "csr" and not _host_only(model):
            var route = _route(model, fields, context)
            if decomp_csr_capable(route.extra):
                return _csr_transform(model, fields, source, route.extra, context)
        admitted = decomp_admit_densified(source, format, context)
    else:
        admitted = admit_x_unrecorded(source, _TSVD_EST, context, defer_finite=True)
    var x = admitted.array
    var out = _project(model, fields, admitted, context, not admitted.finite)
    _ = x^
    _ = admitted^
    return out


def tsvd_inverse_transform(model: PythonObject, source: PythonObject, context: PythonObject) raises -> PythonObject:
    """X @ components_ (`inverse_transform` without the mean: its pointer is
    the components, a valid float32 address the entry does not read)."""
    var fields = py_fields(model)
    var admitted = decomp_admit(source, "TruncatedSVD", context)
    var z = admitted.array
    var rows = admitted.rows
    var nc = _int(_attr(model, fields, "n_components_"), context)
    if admitted.cols != nc:
        raise Error("mojolearn TruncatedSVD component count differs from fit")
    var nf = _int(_attr(model, fields, "n_features_in_"), context)
    var out = _f32(Python.tuple(rows, nf), context)
    var connection = _route(model, fields, context).connection
    var stored = _attr(model, fields, "components_")
    var components = admit_x(stored, 2, "components_", context)
    var lease = _resident_lease(model, connection, stored, components, context)
    var request = TSVDQueryRequest(admitted.address, _address(components, context), _address(out, context),
        rows, nf, nc, True, False, lease.lease > 0, lease.lease)
    _ = tsvd_run_query(connection, request)
    _ = lease
    _ = z  # keep the Python object alive through the native call above
    _ = components  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    _ = components^
    _ = z^
    _ = admitted^
    return out


def tsvd_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        if len(call) != 4:
            raise Error("TypeError: tsvd_native_call requires model, operation, arguments and connected context")
        var model = call[0]
        var b = native_loaded_module("builtins")
        if py_type(call[1]) is not b.str or py_type(call[2]) is not b.tuple:
            raise Error("TypeError: native TruncatedSVD operation and argument tuple are required")
        var nk = tsvd_keys()
        var operation = py_op_code(nk[].ops, call[1])
        var args = call[2]
        var context = call[3]
        if py_type(context) is not b.dict:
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
            if operation == TSVD_OPN_FIT:
                _ = tsvd_fit(model, args[0], context, True)
                result = model
            elif operation == TSVD_OPN_FIT_TRANSFORM:
                # the transform projects the X the fit converted: one conversion (inside tsvd_fit)
                result = tsvd_fit[True](model, args[0], context)
            elif operation == TSVD_OPN_TRANSFORM:
                result = tsvd_transform(model, args[0], context)
            else:
                result = tsvd_inverse_transform(model, args[0], context)
        finally:
            lifecycle_end(model, method, depth)
        lifecycle_complete(model, method, args[0], False, context)
        result = lifecycle_result(model, method, result, "", context)
        return result.steal_data()
    except error:
        if String(error) == PYTHON_ERROR_PENDING:
            return optimizer_python_error(error^)
        if String(error).startswith("TypeError:"):
            return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
        if String(error).startswith("NotImplementedError:"):
            return raise_python_exception(error_without_class(error, "NotImplementedError"), ExceptionType("PyExc_NotImplementedError"))
        if String(error).startswith("ImportError:"):
            return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
        if String(error).startswith("AttributeError:"):
            return raise_python_exception(error_without_class(error, "AttributeError"), ExceptionType("PyExc_AttributeError"))
        if String(error).startswith("RuntimeError:"):
            return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
        return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)
