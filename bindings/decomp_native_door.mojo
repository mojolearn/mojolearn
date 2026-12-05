# SPDX-License-Identifier: Apache-2.0
# The native owner door of the decomposition expansion's estimators
# (FastICA, ...): every public operation of those classes is one call into
# decomp_c, which admits the model by its connected class and dispatches the
# operation to the class's native file (FastICA, the random projections: the XDecomp member's public door).
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_c_entry import c_entry_args
from bindings.native_loaded_module_door import NativeModules
from bindings.native_prepared_owner_unpack import prepared_get, prepared_put
from std.python._cpython import PyObjectPtr
from bindings.py_error_raise import native_error_raise, ERR_ATTRIBUTE, ERR_IMPORT, ERR_NOT_IMPLEMENTED, ERR_PENDING, ERR_RUNTIME, ERR_TYPE, ERR_ZERO_DIVISION
from bindings.py_balanced import py_call, py_get, py_type, py_fields
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.kpca_native_door import kpca_fit, kpca_fit_transform, kpca_transform, kpca_route_vendor, kpca_route_numeric_mode
from bindings.classical_error_boundary_pack import classical_python_error
from providers.python.family_public_lifecycle_pyapi_door import family_lifecycle_begin, family_lifecycle_finish
from providers.python.family_public_lifecycle_run import kpca_lifecycle_spec
from providers.python.neighbors_public_lifecycle_pyapi_door import neighbors_public_end, neighbors_public_refusal
from providers.python.member_xdecomp_boundary_door import (
    rp_public_fit, rp_public_query, rp_public_components, rp_public_set_components, rp_public_getstate,
    ica_public_fit, ica_public_query, fa_public_fit, fa_public_query,
    nmf_public_fit, nmf_public_fit_transform, nmf_public_transform, nmf_public_inverse,
    lda_public_fit, lda_public_partial_fit, lda_public_query,
)
from core.xdecomp_member import XDECOMP_KIND_GRP, XDECOMP_KIND_SRP
from bindings.decomp_public_lifecycle_unpack import decomp_public_begin
from bindings.decomp_public_lifecycle_pack import decomp_public_finish
from x_decomp.decomp_public_lifecycle_run import decomp_public_method
from bindings.public_lifecycle_owner_door import lifecycle_end
from bindings.nmf_descriptor_boundary_door import nmf_route_vendor, nmf_route_numeric_mode
from bindings.decomp_device_route_door import decomp_device_admit, decomp_route_clear
from bindings.decomp_kit_native_door import decomp_kit_device_operation, decomp_kit_numeric_mode_used


comptime _DECOMP_FAMILY_SLOT = "decomp_family_class_v1"


def _family(model: PythonObject, context: PythonObject) raises -> String:
    """The connected class the model's MRO holds ('' for none)."""
    var b = builtin_types()
    var cls = py_type(model)
    if py_type(cls) is not b[].t_type:
        return ""
    var classes = context["decomp_classes"]
    # One weak record per class (p3 ranks 411, 421): the answer is reused
    # while the connected class table is the same object (a reconnect makes
    # a new one). The record holds no reference to the class itself, so the
    # weak key still dies with it. Not noticed: assigning `cls.__bases__`
    # after the first call.
    var mods = NativeModules()
    var held = prepared_get(mods, _DECOMP_FAMILY_SLOT, cls)
    if held is not None and held[0] is classes:
        return String(py=held[1])
    var mro = py_call(b[].t_type.__dict__["__mro__"].__get__, cls)
    var names = py_call(b[].t_list, classes.keys())
    var found = String("")
    for k in range(len(mro)):  # driver-loop: over the model class's MRO
        for j in range(len(names)):  # driver-loop: over the connected classes
            if mro[k] is classes[names[j]]:
                found = String(names[j])
                break
        if found.byte_length() > 0:
            break
    prepared_put(mods, _DECOMP_FAMILY_SLOT, cls, Python.tuple(classes, PythonObject(found)))
    return found


def _kpca_public(model: PythonObject, operation: String, args: PythonObject,
                 context: PythonObject) raises -> PythonObject:
    # The whole public lifecycle (fitted check, X validation, width and
    # feature names, fit bookkeeping, NumPy results) around the owner
    # (providers/python/family_public_lifecycle_pyapi.mojo).
    var result = PythonObject(None)
    var lifecycle = kpca_lifecycle_spec(operation)
    if lifecycle.method.byte_length() == 0:
        if operation == "numeric_mode_used":
            # `numeric_mode_used()` (lane mode-readback-2): the tier of the
            # images the estimator's route admitted, the route `vendor_used`
            # reads. Reached only by a name no public method has.
            return PythonObject(kpca_route_numeric_mode(model, context))
        raise Error("unknown private KernelPCA operation")
    var public = family_lifecycle_begin(model, operation, lifecycle, args, 0, context)
    try:
        var x = public.args[0]
        if operation == "fit":
            result = kpca_fit(model, x, context)
        elif operation == "fit_transform":
            result = kpca_fit_transform(model, x, context)
        else:
            result = kpca_transform(model, x, context)
    except error:
        var failure = neighbors_public_refusal(error, public, model)
        raise failure^
    finally:
        neighbors_public_end(model, public)
    return family_lifecycle_finish(model, lifecycle, result, public, context)


def _decomp_dispatch(model: PythonObject, family: String, operation: String, args: PythonObject,
                     context: PythonObject) raises -> PythonObject:
    var result = PythonObject(None)
    if operation == "device_set":
        # The constructor and `set_params` of a class with a Python
        # constructor: the device is checked where it is given (shared words,
        # refused before the estimator changes) and the estimator's route is
        # dropped, so its next operation reads the device once.
        decomp_device_admit(args[0], context)
        decomp_route_clear(model)
        return result
    if operation == "vendor_used" and family != "NMF":
        # FastICA, FactorAnalysis, LatentDirichletAllocation and the random
        # projections: the vendor of the x_decomp image the estimator's route
        # names (`cpu` for a `device="cpu"` estimator).
        return decomp_kit_device_operation(model, False, args, context)
    if family == "FastICA":
        # UNPACK -> member_call -> PACK over the XDecomp member with the view hold (wave 4b,
        # providers/python/member_xdecomp_boundary_door.mojo `ica_public_*`).
        if operation == "fit":
            result = ica_public_fit(model, args[0], False, context)
        elif operation == "fit_transform":
            result = ica_public_fit(model, args[0], True, context)
        elif operation == "transform" or operation == "inverse_transform":
            result = ica_public_query(model, args[0], operation == "inverse_transform", context)
        elif operation == "numeric_mode_used":
            # lane mode-readback-2: the tier of the x_decomp image the route
            # names (the image vendor_used reads); after every older operation
            result = decomp_kit_numeric_mode_used(model, context)
        else:
            raise Error("unknown private FastICA operation")
    elif family == "NMF":
        # UNPACK -> member_call -> PACK over the XDecomp member with the view hold (wave 4c,
        # providers/python/member_xdecomp_boundary_door.mojo `nmf_public_*`).
        if operation == "fit":
            result = nmf_public_fit(model, args[0], args[1], context)
        elif operation == "fit_transform":
            result = nmf_public_fit_transform(model, args[0], args[1], args[2], True, context)
        elif operation == "transform":
            result = nmf_public_transform(model, args[0], context)
        elif operation == "inverse_transform":
            result = nmf_public_inverse(model, args[0], context)
        elif operation == "vendor_used":
            result = PythonObject(nmf_route_vendor(model, py_fields(model), context))
        elif operation == "numeric_mode_used":
            # lane mode-readback-2: the compiled tier of the NMF image the route
            # resolved; after every older operation
            result = PythonObject(nmf_route_numeric_mode(model, py_fields(model), context))
        else:
            raise Error("unknown private NMF operation")
    elif family == "FactorAnalysis":
        # UNPACK -> member_call -> PACK over the XDecomp member with the view hold (wave 4b,
        # providers/python/member_xdecomp_boundary_door.mojo `fa_public_*`).
        if operation == "fit":
            result = fa_public_fit(model, args[0], False, context)
        elif operation == "fit_transform":
            # `_Base.fit_transform`: fit, then transform(X), the same two
            # steps in this one call (X admitted once)
            result = fa_public_fit(model, args[0], True, context)
        elif operation == "transform":
            result = fa_public_query(model, args[0], 0, context)
        elif operation == "get_covariance":
            result = fa_public_query(model, PythonObject(None), 1, context)
        elif operation == "get_precision":
            result = fa_public_query(model, PythonObject(None), 2, context)
        elif operation == "score_samples":
            result = fa_public_query(model, args[0], 3, context)
        elif operation == "score":
            result = fa_public_query(model, args[0], 4, context)
        elif operation == "numeric_mode_used":
            # lane mode-readback-2: the tier of the x_decomp image the route
            # names (the image vendor_used reads); after every older operation
            result = decomp_kit_numeric_mode_used(model, context)
        else:
            raise Error("unknown private FactorAnalysis operation")
    elif family == "LatentDirichletAllocation":
        # UNPACK -> member_call -> PACK over the XDecomp member with the view hold (wave 5,
        # providers/python/member_xdecomp_boundary_door.mojo `lda_public_*`).
        if operation == "fit":
            result = lda_public_fit(model, args[0], False, False, context)
        elif operation == "fit_transform":
            # the transform projects the X the fit converted: one conversion
            result = lda_public_fit(model, args[0], True, Bool(py=args[1]), context)
        elif operation == "partial_fit":
            result = lda_public_partial_fit(model, args[0], context)
        elif operation == "transform":
            result = lda_public_query(model, args[0], 2, Bool(py=args[1]), context)
        elif operation == "score":
            result = lda_public_query(model, args[0], 3, False, context)
        elif operation == "perplexity":
            result = lda_public_query(model, args[0], 4, Bool(py=args[1]), context)
        elif operation == "numeric_mode_used":
            # lane mode-readback-2: the tier of the x_decomp image the route
            # names (the image vendor_used reads); after every older operation
            result = decomp_kit_numeric_mode_used(model, context)
        else:
            raise Error("unknown private LatentDirichletAllocation operation")
    elif family == "GaussianRandomProjection" or family == "SparseRandomProjection":
        # Adapter only (lane typed-core-L5, wave 4): UNPACK -> the XDecomp member -> PACK, with the view hold
        # (providers/python/member_xdecomp_boundary_door.mojo `rp_public_*`).
        var kind = XDECOMP_KIND_SRP if family == "SparseRandomProjection" else XDECOMP_KIND_GRP
        if operation == "fit" or operation == "fit_transform":
            # fit_transform projects the X the fit admitted: one conversion
            result = rp_public_fit(model, args[0], kind, operation == "fit_transform", context)
        elif operation == "transform" or operation == "inverse_transform":
            result = rp_public_query(model, args[0], kind, operation == "inverse_transform", context)
        elif operation == "components":
            result = rp_public_components(model)
        elif operation == "set_components":
            rp_public_set_components(model, args[0])
        elif operation == "getstate":
            result = rp_public_getstate(model)
        elif operation == "numeric_mode_used":
            # lane mode-readback-2: the tier of the x_decomp image the route
            # names (the image vendor_used reads); after every older operation
            result = decomp_kit_numeric_mode_used(model, context)
        else:
            raise Error("unknown private random projection operation")
    else:
        raise Error("unknown private decomposition estimator")
    return result


def decomp_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = c_entry_args(args_ptr, 4, "TypeError: decomp_native_call requires model, operation, arguments and connected context")
        var model = call[0]
        var b = builtin_types()
        if py_type(call[1]) is not b[].t_str or py_type(call[2]) is not b[].t_tuple:
            raise Error("TypeError: native decomposition operation and argument tuple are required")
        var operation = String(call[1])
        var args = call[2]
        var context = call[3]
        if py_type(context) is not b[].t_dict:
            raise Error("TypeError: native decomposition requires connected context")
        var family = _family(model, context)
        if family == "":
            raise Error("TypeError: the native decomposition owner requires a connected estimator")
        classical_connect_numpy(context)
        var result = PythonObject(None)
        if family == "KernelPCA" and operation == "vendor_used":
            result = PythonObject(kpca_route_vendor(model, context))
        elif family == "KernelPCA":
            # KernelPCA runs its own public lifecycle (family_public_lifecycle_pyapi);
            # every other family runs the decomposition lifecycle here.
            result = _kpca_public(model, operation, args, context)
        else:
            var method = decomp_public_method(operation)
            var depth = decomp_public_begin(model, method, args, True, True, context)
            try:
                result = _decomp_dispatch(model, family, operation, args, context)
            finally:
                lifecycle_end(model, method, depth)
            result = decomp_public_finish(model, method, args, result, "", context)
        return result.steal_data()
    except error:
        if String(error).startswith("NotFittedError:"):
            return classical_python_error(error^, args_ptr)
        return native_error_raise(error, ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_IMPORT | ERR_ATTRIBUTE | ERR_RUNTIME | ERR_ZERO_DIVISION)
