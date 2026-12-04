# SPDX-License-Identifier: Apache-2.0
# RobustScaler's quantile_range and option admission (UNPACK of bindings/robust_native_pack.mojo); its keys are
# bindings/robust_keys_unpack.mojo, generated from tools/keys_tables/robust.keys.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_fields
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.
from bindings.native_numpy_metadata_unpack import native_numpy_dtype
from bindings.classical_warnings_unpack import classical_warning, _warning_fields
from bindings.sequential_admission_door import _one_of
from bindings.robust_keys_unpack import robust_keys
from bindings.py_balanced import py_item


def _truth(value: PythonObject, context: PythonObject) raises -> Bool:
    var nk = robust_keys()
    var b = builtin_types()
    var cls = py_type(value)
    if value is None or cls is b[].t_bool or cls is b[].t_int or cls is b[].t_float or cls is b[].t_complex or cls is b[].t_str or cls is b[].t_bytes or cls is b[].t_list or cls is b[].t_tuple or cls is b[].t_dict or cls is b[].t_range or _one_of(cls,py_item(context, nk[].k_scalar_types)):
        return Bool(py=value)
    raise Error("TypeError: RobustScaler options require native values; Python truth hooks cannot execute")


def _complex_warning(context: PythonObject) raises:
    var nk = robust_keys()
    var b = builtin_types()
    var module = py_get(py_item(context, nk[].k_modules),"numpy.exceptions")
    if module is None:
        module = py_get(py_item(context, nk[].k_modules),nk[].k_numpy)
    if module is None or py_type(module) is not py_type(native_loaded_module("sys")):
        raise Error("TypeError: complex quantiles require native NumPy warning metadata")
    var category = py_get(_warning_fields(py_fields(module)),nk[].k_ComplexWarning)
    if py_type(category) is not b[].t_type:
        raise Error("TypeError: complex quantiles require a native warning category")
    var ancestry = py_call(py_item(b[].t_type.__dict__, nk[].k___mro__).__get__,category)
    for i in range(len(ancestry)):  # driver-loop: admit warning class metadata before its native slot guard
        var mapping = py_call(py_item(b[].t_type.__dict__, nk[].k___dict__).__get__,ancestry[i])
        var keys = py_call(b[].t_list,mapping)
        for k in range(len(keys)):  # driver-loop: class keys may otherwise invoke Python equality during lookup
            if py_type(keys[k]) is not b[].t_str:
                raise Error("TypeError: complex quantile warning keys require native strings")
    if py_type(py_call(b[].t_type.__getattribute__,category,"__name__")) is not b[].t_str:
        raise Error("TypeError: complex quantile warning names require native strings")
    classical_warning("Casting complex values to real discards the imaginary part",category,context,PythonObject(None))


def _number(value: PythonObject, context: PythonObject) raises -> Float64:
    var nk = robust_keys()
    var b = builtin_types()
    var cls = py_type(value)
    if cls is b[].t_bool or cls is b[].t_int or cls is b[].t_float or cls is b[].t_str or cls is b[].t_bytes or _one_of(cls,py_item(context, nk[].k_scalar_types)):
        return Float64(py=py_call(b[].t_float,value))
    if py_get(context,nk[].k_ndarray) is not None:
        var constructor = native_numpy_dtype(context)
        for code in ["S", "U", "g", "c8", "c16", "G"]:  # small-loop(params: supported native quantile scalar kinds)
            if cls is py_call(constructor,code).type:
                if code == "c8" or code == "c16" or code == "G":
                    _complex_warning(context)
                    return Float64(py=py_call(b[].t_float,value.real))
                return Float64(py=py_call(b[].t_float,value))
    raise Error("TypeError: RobustScaler quantiles require native numbers; Python conversion hooks cannot execute")


def _quantile_array(value: PythonObject, context: PythonObject) raises:
    # Exact ndarray alone is insufficient: user DTypes can own element
    # access. Match the descriptor's exact native class before dtype fields
    # or __getitem__. Object elements are admitted separately by _number.
    var dtype = value.dtype
    var constructor = native_numpy_dtype(context)
    var admitted = False
    for code in ["?","i1","u1","i2","u2","i4","u4","i8","u8","f2","f4","f8","g","c8","c16","G","S","U","O"]:  # small-loop(params: builtin native quantile descriptor kinds)
        if py_type(dtype) is py_type(py_call(constructor,code)):
            admitted = True
            break
    if not admitted:
        raise Error("TypeError: RobustScaler quantiles require native numeric, string or object storage; custom and structured dtypes cannot execute")
    if Int(py=value.ndim) != 1:
        raise Error("TypeError: RobustScaler quantile_range requires one-dimensional scalar metadata")
