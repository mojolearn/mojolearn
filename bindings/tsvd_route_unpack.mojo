# SPDX-License-Identifier: Apache-2.0
# TruncatedSVD's UNPACK helpers: the host-class test, the attribute and scalar reads, the numeric-mode word, the
# estimator's route (read, resolve, keep), the x_decomp factory, the component count, the array address and the
# zero-filled float32 output. Moved verbatim from bindings/tsvd_native_door.mojo by lane typed-core-L5 wave 4f, so
# the public door (providers/python/member_decomposition_boundary_door.mojo) and the entry door
# (bindings/tsvd_native_door.mojo, which calls it) share them without an import cycle.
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
from bindings.device_rows_door import door_rows_refuse
from bindings.decomp_inputs_unpack import decomp_admit, decomp_input_copied
from bindings.host_sparse_native_door import host_sparse_format
from bindings.decomp_csr_unpack import DecompCsr, decomp_admit_densified
from core.decomp_csr_impl import csr_rows_ascending
from bindings.decomp_csr_door import decomp_csr_capable, decomp_csr_fit, decomp_csr_project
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
from bindings.py_c_entry import c_entry_args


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
    var b = builtin_types()
    var mro = py_call(py_item(b[].t_type.__dict__, nk[].k___mro__).__get__, cls)
    var found = False
    for k in range(len(mro)):  # driver-loop: over the model class's MRO
        var class_fields = py_call(py_item(b[].t_type.__dict__, nk[].k___dict__).__get__, mro[k])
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
    return Int(py=py_call(builtin_types()[].t_int, value))


def _mode(fields: PythonObject, context: PythonObject) raises -> String:
    var nk = tsvd_keys()
    # The estimator's numeric mode (None: the process mode), as
    # `_backend.binding` resolves it.
    var b = builtin_types()
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    if py_type(mode) is not b[].t_str:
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
        var type_type = builtin_types()[].t_type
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
    var b = builtin_types()
    var route = routed.route
    var cpu_image = _route_tables(route, context)
    var name = String("identical") if route.mode == 1 else String("fast")
    var vendor = decomp_route_expected_vendor(route.device, context)
    var factory = tsvd_factory(context, String("tsvd_cpu_bindings") if cpu_image else String("tsvd_bindings"), name)
    route.connection = tsvd_connect(factory, route.mode, vendor)
    # The x_decomp image (randomized, TSQR). One that is unbuilt or foreign
    # is refused by the fit that needs it, in the old words (`_decomp_refuse`).
    var decomp = tsvd_factory(context, String("tsvd_cpu_decomp") if cpu_image else String("tsvd_decomp"), name)
    if py_type(decomp) is not b[].t_str:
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




def _components(fields: PythonObject, rows: Int, cols: Int, context: PythonObject) raises -> Int:
    var nk = tsvd_keys()
    # `_component_count`: n_components (None: the smaller dimension) in [1, cols].
    var requested = py_item(fields, nk[].k_n_components)
    var given = requested is not None
    return tsvd_component_count(given, _int(requested, context) if given else 0, rows, cols)  # RUN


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
    if py_type(value) is builtin_types()[].t_str:
        return String(value)
    return ""
