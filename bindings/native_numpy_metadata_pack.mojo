# SPDX-License-Identifier: Apache-2.0
# Admit NumPy's native dtype constructor before any live-module field call.
# The PACK half of the former `bindings/native_numpy_metadata.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `bindings/native_numpy_metadata_unpack.mojo`.
from bindings.native_loaded_module_door import native_loaded_module
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_balanced import py_call, py_type, py_get, py_setitem
from bindings.native_class_admission_door import dict_keys_admitted, dict_keys_admit
from bindings.py_cpython_table import cpython_table
from bindings.native_keys_unpack import native_keys
from bindings.py_balanced import py_item


def native_numpy_module_fields(module: PythonObject) raises -> PythonObject:
    # The caller admits the exact native module class. The public C API
    # returns its actual dictionary without looking up mutable object or
    # invoking a module attribute hook.
    ref cpy = Python().cpython()
    var pointer = cpython_table()[].PyModule_GetDict(module._obj_ptr)
    if not pointer:
        raise cpy.unsafe_get_error()
    var fields = PythonObject(from_borrowed=pointer)
    # The key scan walks the whole module namespace (hundreds of names for
    # NumPy). It runs again only after the namespace was edited (watched).
    if dict_keys_admitted(fields):
        return fields
    var keys = py_call(py_type(Python.list()),fields)
    var string_type = py_type(PythonObject(""))
    for i in range(len(keys)):  # driver-loop: over dictionary lookup must not invoke a custom key's equality
        if py_type(keys[i]) is not string_type:
            raise Error("TypeError: NumPy native module fields require native string keys")
    dict_keys_admit(fields)
    return fields


def native_numpy_type(name: String, context: PythonObject) raises -> PythonObject:
    # Obtain type from a C-created scalar, independent of builtins.type.
    var type_class = py_type(py_type(PythonObject(0)))
    var nk = native_keys()
    var modules = py_item(context, nk[].k_modules)
    var module_type = py_type(native_loaded_module("sys"))
    var numpy = py_get(modules, nk[].k_numpy)
    var owner = py_get(modules, "numpy._core._multiarray_umath")
    if owner is None:
        owner = py_get(modules, "numpy.core._multiarray_umath")
    if numpy is None or owner is None or py_type(numpy) is not module_type or py_type(owner) is not module_type:
        raise Error("TypeError: ndarray dtype requires NumPy's native extension metadata")
    var dtype = py_get(native_numpy_module_fields(owner), PythonObject(name))
    var key = PythonObject("native_numpy_" + name)
    var retained = py_get(context, key)
    if retained is not None and dtype is retained:
        # This exact static extension type already passed the flag, name and
        # owner checks below; a static type's flags, metaclass, __name__ and
        # __module__ cannot change. Only the public namespace binding can.
        if py_get(native_numpy_module_fields(numpy), PythonObject(name)) is not dtype:
            raise Error("TypeError: np." + name + " must remain NumPy's native type; Python callbacks cannot execute")
        return dtype
    # The type descriptor itself refuses non-types without invoking them.
    # Python-created types/metaclasses carry HEAPTYPE; the supported NumPy
    # dtype constructor and its metaclass are static extension types.
    var flags = py_item(type_class.__dict__, nk[].k___flags__)
    if dtype is None or (Int(py=py_call(flags.__get__, dtype)) & 512) != 0 or (Int(py=py_call(flags.__get__, py_type(dtype))) & 512) != 0:
        raise Error("TypeError: np." + name + " must be NumPy's native type")
    if String(py_call(type_class.__getattribute__, dtype, "__name__")) != name or String(py_call(type_class.__getattribute__, dtype, "__module__")) != "numpy":
        raise Error("TypeError: np." + name + " must be owned by NumPy's native extension")
    if retained is not None and retained is not dtype:
        raise Error("TypeError: NumPy's native " + name + " type has been replaced")
    if py_get(native_numpy_module_fields(numpy), PythonObject(name)) is not dtype:
        raise Error("TypeError: np." + name + " must remain NumPy's native type; Python callbacks cannot execute")
    py_setitem(context, key, dtype)
    return dtype


def native_numpy_asarray(cache: PythonObject, modules: PythonObject) raises -> PythonObject:
    """NumPy's C `asarray`, read from its extension module's own dictionary
    (`numpy._core._multiarray_umath`, `numpy.core._multiarray_umath` on NumPy
    1.x), never from the public `numpy` namespace: a rebinding of
    `numpy.asarray` (a monkeypatch, a wrapper) is never called by a native
    publication (no Python callback in RUN; lane TFIX2-OWNERS: the member view
    PACK and the native-Array view read called `numpy.asarray` through the
    live module on every publication). Resolved once per `cache` dictionary
    (the caller's context) and kept under `native_numpy_asarray`; later calls
    are one dictionary read. Refused unless it is a builtin function."""
    var key = PythonObject("native_numpy_asarray")
    var retained = py_get(cache, key)
    if retained is not None:
        return retained
    var module_type = py_type(native_loaded_module("sys"))
    var owner = py_get(modules, "numpy._core._multiarray_umath")
    if owner is None:
        owner = py_get(modules, "numpy.core._multiarray_umath")
    if owner is None or py_type(owner) is not module_type:
        raise Error("TypeError: a NumPy view of a native array requires NumPy's native extension")
    var function = py_get(native_numpy_module_fields(owner), PythonObject("asarray"))
    if function is None or py_type(function) is not py_type(native_loaded_module("builtins").len):
        raise Error("TypeError: a NumPy view of a native array requires NumPy's native asarray")
    py_setitem(cache, key, function)
    return function
