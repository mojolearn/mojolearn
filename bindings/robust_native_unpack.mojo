# SPDX-License-Identifier: Apache-2.0
# RobustScaler's quantile_range and option admission (UNPACK of bindings/robust_native_pack.mojo); its keys are
# bindings/robust_keys_unpack.mojo, generated from tools/keys_tables/robust.keys.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.image_identity_entry_unpack import image_identity_entry_words
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get, py_fields
# TOMBSTONE: P1_NATIVE_SKLEARN_TAGS (removed: native code importing sklearn.utils._tags and building its Tag dataclasses; the tags are built by the Python compatibility layer, _mode.sklearn_tags) deleted 2026-11-09 by lane p1-python-callbacks-worst; code recoverable at e68654a757.
# Restore: experiments/removed/P1_NATIVE_SKLEARN_TAGS.patch.
from bindings.native_numpy_metadata_unpack import native_numpy_dtype
from bindings.classical_warnings_unpack import classical_warning, _warning_fields
from bindings.sequential_admission_door import _one_of
from bindings.robust_keys_unpack import robust_keys
from bindings.py_balanced import py_item, py_contains
from bindings.robust_keys_unpack import RobustKeys
from bindings.classical_arrays_door import classical_is_array, classical_input
from bindings.sequential_admission_door import sequential_admit_value
from gemm.f16_widen import f16_bits_to_f32
from x_prep.robust_native_run import robust_select_route

comptime _KEYS = UnsafePointer[RobustKeys, MutUntrackedOrigin]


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


# The quantile_range admission and the quantile route's words (moved here from bindings/robust_native_pack.mojo by
# lane pyout-L6: the Prep member boundary reads them, and the door now reaches that boundary through its public
# adapter, so they live below both).

def _quantiles(value: PythonObject, context: PythonObject, nk: _KEYS) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var cls = py_type(value)
    var source = value
    if classical_is_array(value,context):
        var shape = py_call(py_item(py_item(context, nk[].k_array_fields), nk[].k_shape),value,py_item(context, nk[].k_array_class))
        var dtype = py_call(py_item(py_item(context, nk[].k_array_fields), nk[].k_dtype),value,py_item(context, nk[].k_array_class))
        var order = py_call(py_item(py_item(context, nk[].k_array_fields), nk[].k_order),value,py_item(context, nk[].k_array_class))
        if py_type(dtype) is not b.str:
            raise Error("TypeError: RobustScaler quantile Array dtype must be native metadata")
        if py_type(shape) is not b.tuple or len(shape) != 1 or py_type(shape[0]) is not b.int or py_type(order) is not b.str or (String(order) != "C" and String(order) != "F"):
            raise Error("TypeError: RobustScaler quantile Array shape and order must be native metadata")
        var code = String(dtype)
        if code != "<f2" and code != "<f4" and code != "<f8" and code != "<i1" and code != "<i4" and code != "<i8" and code != "<u1" and code != "<u2" and code != "<u4":
            raise Error("TypeError: RobustScaler quantile Array requires supported numeric storage")
        source = py_call(py_item(py_item(context, nk[].k_array_fields), nk[].k__mv),value,py_item(context, nk[].k_array_class))
        if py_type(source) is not b.memoryview:
            raise Error("TypeError: RobustScaler quantile Array requires a native memoryview")
        sequential_admit_value(source,context)
        if py_get(context,nk[].k_ndarray) is not None:
            source = classical_input(value,context)
        elif code == "<f2":
            if String(source.format) != "H":
                raise Error("TypeError: RobustScaler half quantile Array requires native half-word storage")
            if len(source) != 2:
                raise Error("RobustScaler quantile_range must contain two values")
            return Python.tuple(Float64(f16_bits_to_f32(UInt16(Int(py=source[0])))),Float64(f16_bits_to_f32(UInt16(Int(py=source[1])))))
    if py_type(source) is b.memoryview:
        # Admission checks the exact exporter before any native buffer
        # acquisition/release or element access. Object/structured formats
        # are refused before they can produce callback-bearing scalars.
        sequential_admit_value(source,context)
        var format = String(source.format)
        if format.byte_length() == 2 and (format.startswith("@") or format.startswith("=") or format.startswith("<") or format.startswith(">") or format.startswith("!")):
            var scalar_format = String(format[byte=1:2])
            format = scalar_format
        if format != "?" and format != "b" and format != "B" and format != "h" and format != "H" and format != "i" and format != "I" and format != "l" and format != "L" and format != "q" and format != "Q" and format != "n" and format != "N" and format != "e" and format != "f" and format != "d":
            raise Error("TypeError: RobustScaler quantile buffers require native numeric formats")
        if Int(py=source.ndim) != 1:
            raise Error("TypeError: RobustScaler quantile_range requires one-dimensional scalar metadata")
        if py_get(context,nk[].k_ndarray) is not None:
            # Native ndarray buffer access also preserves half and endian
            # formats that CPython memoryview scalar indexing cannot read.
            source = classical_input(source,context)
    if py_type(source) is py_get(context,nk[].k_ndarray):
        _quantile_array(source,context)
    elif cls is not b.list and cls is not b.tuple and cls is not b.range and cls is not b.str and cls is not b.bytes and cls is not b.memoryview and cls is not py_get(context,nk[].k_ndarray):
        if not classical_is_array(value,context):
            raise Error("TypeError: RobustScaler quantile_range requires native sequence metadata")
    if len(source) != 2:
        raise Error("RobustScaler quantile_range must contain two values")
    return Python.tuple(_number(source[0],context),_number(source[1],context))


def robust_select_unpack(mode: PythonObject, entries: PythonObject, context: PythonObject, nk: _KEYS) raises -> Bool:
    """The quantile route's four words, each read only when the ones before it hold (the door's order before the
    conversion); RUN `robust_select_route` decides."""
    var fast = String(mode) == "fast"
    var qselect = fast and Bool(py=py_item(context, nk[].k_robust_qselect))
    var host_column = qselect and py_contains(entries, nk[].k_x_prep_host_column)
    var metal = False
    if qselect and not host_column:
        var vendor = py_get(entries, nk[].k_x_prep_vendor)
        if vendor is not None:
            # Lane AIDR (wave 6): the vendor text from the identity record of the module owning the entry
            # (core/image_identity.mojo); an entry with no registered owner is called, as before.
            var vendor_text = String()
            var vendor_mode = 0
            if not image_identity_entry_words(vendor, "x_prep", vendor_text, vendor_mode):
                vendor_text = String(py_call(vendor))
            metal = vendor_text == "metal"
    return robust_select_route(fast, qselect, host_column, metal)


def robust_range_refuse(given: PythonObject) raises:
    """The refusal of a quantile_range outside [0, 100] (RUN `robust_range_valid` decided it). Only an exact builtin
    sequence of builtin scalars is shown by repr on this error path; an ndarray repr would run NumPy's Python
    formatting."""
    var b = native_loaded_module("builtins")
    if py_type(given) is b.tuple or py_type(given) is b.list:
        var safe = True
        for k in range(2):  # small-loop(params: the two admitted quantile metadata values)
            var cls = py_type(given[k])
            safe = safe and (cls is b.float or cls is b.int or cls is b.bool or cls is b.str or cls is b.bytes)
        if safe:
            raise Error("mojolearn: invalid quantile range " + String(py_call(b.repr,given)))
    raise Error("mojolearn: invalid quantile range")
