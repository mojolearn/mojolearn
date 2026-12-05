# SPDX-License-Identifier: Apache-2.0
# Explicit CPU KDE keeps its existing serial kernel and fixed sum order;
# query preparation, stored-buffer ownership and result publication are native.
# The PACK half of the former `bindings/host_kde_native.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `bindings/host_kde_native_unpack.mojo`.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import PyObjectPtr, GILReleased
from providers.python.neural_descriptor_pyapi_door import NeuralDescriptorProvider, neural_descriptor_connect_once
from core.kde_native_api import KDE_NATIVE_ABI, KDE_NATIVE_COUNT, KDENativeDriver, KDEQueryRequest
from bindings.py_balanced import py_call, py_type, py_get, py_contains
from bindings.classical_attributes_door import classical_getattribute
from bindings.classical_pandas_door import _pd_type_fields
from bindings.classical_arrays_door import classical_input, classical_address, classical_is_array, classical_is_f32, classical_c_order, classical_kind
from bindings.host_array_native_pack import host_archive_typed
from bindings.host_inference_scalars_door import host_inference_scalar, host_inference_primitive_number
from bindings.host_inference_features_unpack import host_inference_feature_names
from bindings.host_kde_bandwidth_native_unpack import kde_bandwidth_code, kde_native_bandwidth
from bindings.host_kernel_inference_native_unpack import _kernel_entry, _kernel_buffer
from bindings.host_svc_native_door import _svc_input
from bindings.host_kde_fit_native_door import _kde_cast
from bindings.host_iforest_native_door import host_iforest_alias_types
from bindings.host_rest_keys_unpack import host_rest_keys
from bindings.py_balanced import py_item


def _kde_option_value(value: PythonObject, context: PythonObject, numeric: Bool = False) raises -> PythonObject:
    var nk = host_rest_keys()
    var cls = py_type(value)
    var native_str = py_type(PythonObject(""))
    # p3-neighbors-cluster: the common exact cases answer before the NumPy
    # dtype constructions below (PyUnicode_FromObject of an exact str is the
    # str itself; an exact float or int takes the numeric branch unchanged).
    if cls is native_str:
        return value
    if numeric and (cls is py_type(PythonObject(0.0)) or cls is py_type(PythonObject(0))):
        host_inference_scalar(value, context)
        return value
    var native_bytes = py_item(context, nk[].k_host_kde_bytes_type)
    var numpy_str = PythonObject(None)
    var numpy_bytes = PythonObject(None)
    if py_get(context, nk[].k_ndarray) is not None:
        # N392 (lane ne3-g-svc-gp-neighbors): the U and S scalar classes from
        # the one per-constructor record (`host_iforest_alias_types`: the
        # constructor, then the types of 'q', 'Q', 'g', 'U', 'S'), not two
        # np.dtype() constructions per option on every call.
        var types = host_iforest_alias_types(context)
        numpy_str = types[4]
        numpy_bytes = types[5]
    var text = cls is native_str or cls is numpy_str
    if not text and py_type(cls) is py_type(native_str):
        var mro = py_call(py_item(py_type(native_str).__dict__, nk[].k___mro__).__get__, cls)
        for i in range(len(mro)):  # driver-loop: native string ancestry without value protocols
            if mro[i] is native_str:
                text = True
                break
        if text:
            var native_string_slot = py_item(native_str.__dict__, nk[].k___str__)
            for i in range(len(mro)):  # driver-loop: refuse overridden string/numeric hooks before conversion
                if mro[i] is native_str:
                    break
                var fields = _pd_type_fields(mro[i])
                var slot = py_get(fields, nk[].k___str__)
                if (slot is not None and slot is not native_string_slot) or py_contains(fields, nk[].k___del__) or (numeric and (py_contains(fields, nk[].k___float__) or py_contains(fields, nk[].k___index__))):
                    raise Error("TypeError: KDE option strings cannot invoke Python conversion hooks")
    if text:
        # CPython copies Unicode subclass contents directly. Neither __str__
        # nor another Python value protocol participates in this conversion.
        ref cpy = Python().cpython()
        var result = cpy.lib.get_function[PyObjectPtr]("PyUnicode_FromObject")(value._obj_ptr)
        if not result:
            raise cpy.unsafe_get_error()
        return PythonObject(from_owned=result)
    if cls is native_bytes or cls is numpy_bytes or cls is py_get(context, nk[].k_host_kde_bytearray_type):
        # The old numeric entry stringified byte options before reporting its
        # unknown kernel/metric error; bandwidth instead parsed their bytes.
        return value if numeric else py_call(native_str, value)
    if numeric:
        host_inference_scalar(value, context)
        return value
    raise Error("TypeError: KDE kernel and metric require native strings without Python conversion hooks")


def host_kde_inference(model: PythonObject, fields: PythonObject, source: PythonObject, total: Bool,
                       context: PythonObject, public: Bool) raises -> PythonObject:
    var nk = host_rest_keys()
    if not py_contains(fields, nk[].k__x):
        raise Error("KernelDensity requires fit before scoring")
    var query = _svc_input(source, context)
    var rows = Int(py=query.shape[0])
    var features = Int(py=py_item(fields, nk[].k_n_features_in_))
    if Int(py=query.shape[1]) != features:
        raise Error("KernelDensity query width differs from fitted dimensions")
    if not Bool(py=py_get(fields, nk[].k__mojolearn_fitting, False)):
        host_inference_feature_names(model, fields, context)
    var train = classical_input(py_item(fields, nk[].k__x), context, "KDE fitted samples")
    if Int(py=train.ndim) != 2 or Int(py=train.shape[1]) != features:
        raise Error("KernelDensity fitted sample shape differs from fitted dimensions")
    if not classical_is_f32(train, context) or (not classical_is_array(train, context) and not Bool(py=train.dtype.isnative)):
        raise Error("KernelDensity fitted samples require native float32 storage")
    # edge-hunt-classical round 2 (2026-12-02): kde_score_samples reads `train` as row-major words (it takes no
    # layout word), but a Fortran-order `_x` (a saved buffer reassigned or restored in F order) was accepted as it is
    # and its column-major bytes scored as rows: silently wrong densities for any `_x` with more than one row and
    # column. Such a buffer (or a strided one, refused before) is copied once into C-order float32 (_kde_cast, the
    # fit's own cast) for this call; `_x` itself is unchanged. A C-order `_x` (every fit's and load's) takes no copy.
    # The same defect and fix as IsolationForest's (host_iforest_native_door.mojo, edge-hunt-trees).
    if not classical_c_order(train, context):
        train = _kde_cast(train, context, "KernelDensity fitted samples")
    var count = Int(py=train.shape[0])
    if features < 1 or count < 1 or count > 2147483647 // features:
        raise Error("KernelDensity fitted dimensions exceed native indexing")
    var weight = py_get(fields, nk[].k__w)
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var weights = Optional[PythonObject]()
    if weight is not None:
        weights = _kernel_buffer(weight, count, "<f4", context)
    # Derive the fixed native constructor from a C-created scalar. A patched
    # builtins.float must never install a callback on this numerical boundary.
    var bandwidth_value = classical_getattribute(model, PythonObject("bandwidth"), context)
    var code = kde_bandwidth_code(bandwidth_value, context)
    if code != "":
        bandwidth_value = kde_native_bandwidth(bandwidth_value, code, context)
    else:
        bandwidth_value = host_inference_primitive_number(bandwidth_value, context)
    bandwidth_value = _kde_option_value(bandwidth_value, context, True)
    var bandwidth = py_call(py_type(PythonObject(Float64(0.0))), bandwidth_value)
    var kernel = _kde_option_value(classical_getattribute(model, PythonObject("kernel"), context), context)
    var metric = _kde_option_value(classical_getattribute(model, PythonObject("metric"), context), context)
    var out = host_archive_typed(Python.tuple(rows), "<f4", py_item(context, nk[].k_output_context))
    # The explicit host entry has no resident-fit registry. Each call uses
    # the supplied saved buffers, as the original CPU path did.
    # The recorded entry is still admitted here (its refusals: unavailable, or not the fixed native entry); the
    # scores then go through the typed KDE ABI of that entry's own image (`kde_native_api_v1`, KDE_QUERY:
    # core/kde_native_api.mojo), not a by-name call with boxed words (wave 6 FW-MISC). The image's
    # `kde_score_samples` export unboxed exactly these words into the same KDEQueryRequest and ran
    # `KDEHostKernels.query` with the GIL released (bindings/_mojolearn_density_host.mojo:62-113): the same
    # request reaches the same kernel. Bandwidth: rounded to float32 and widened, as that export did.
    var entry = _kernel_entry("kde_score_samples", context)
    var provider = neural_descriptor_connect_once(entry.__self__, "kde_native_api_v1", String(KDE_NATIVE_ABI),
                                                  KDE_NATIVE_COUNT)
    var driver = KDENativeDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
    var has_weights = Bool(weights)
    var request = KDEQueryRequest(Int(py=classical_address(train)), Int(py=classical_address(query)),
        Int(py=classical_address(weights.value())) if has_weights else 0, Int(py=classical_address(out)),
        count, rows, features, Float64(Float32(Float64(py=bandwidth))), has_weights, total, String(py=kernel),
        String(py=metric))
    var scored = Float64(0.0)
    try:
        with GILReleased(Python()):
            scored = driver.query(request)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = query
        _ = train
        _ = out
        _ = entry
        _ = provider
        # The public validation wrapper normalizes only plain native
        # nonfinite errors; other CPU kernel failures remain builtin Exception.
        var text = String(error)
        if ("NaN" in text or "Infinit" in text or "infinit" in text
                or "nonfinite" in text or "non-finite" in text
                or "not finite" in text or "requires finite" in text or "must be finite" in text):
            var name = py_call(py_item(builtin_types()[].t_type.__dict__, nk[].k___name__).__get__, py_type(model))
            raise Error("Input X contains NaN or infinity (" + String(name) + ": " + text + ")")
        raise Error("HostKDEKernelError: " + text)
    _ = train^
    _ = query^
    _ = weights^
    _ = provider^  # the provider pins the image whose entry ran above
    if total:
        return PythonObject(scored)
    return classical_input(out, context, "log density") if public and py_get(context, nk[].k_ndarray) is not None else out
