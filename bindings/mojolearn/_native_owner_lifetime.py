# SPDX-License-Identifier: Apache-2.0
"""Import-time identities for native owner replacement admission."""

_HEAPTYPE = 1 << 9  # Py_TPFLAGS_HEAPTYPE
_PROBED = []  # glue: [(buffer wrapper class or None, gc.get_referents or None)] after the first connection


def _referents():
    # glue: the C traversal (tp_traverse) reader of the buffer wrapper below; it runs no Python code
    import gc
    from types import BuiltinFunctionType
    return gc.get_referents if type(gc.get_referents) is BuiltinFunctionType else None


def _buffer_wrapper_class():
    # glue: on Python 3.12+ (PEP 688) a memoryview of a Python-level exporter (a mojolearn Array, whose
    # `__buffer__` NumPy reads before `__array_interface__`) holds CPython's internal buffer wrapper as its
    # `.obj`, which references the inner memoryview and the exporter (its C traversal). A public fitted
    # view published as `numpy.asarray(Array)` has this chain as its base. None where the interpreter has
    # no Python-level exporters (3.10 / 3.11: `memoryview` refuses the probe) or reports the exporter itself.
    import gc

    class _Probe:  # glue: one throwaway exporter, probed once at import
        __slots__ = ()

        def __buffer__(self, flags):
            return memoryview(b"")

    probe = _Probe()
    try:
        view = memoryview(probe)
    except TypeError:
        return None
    # The wrapper's references are read while the view still holds its buffer (lane TFIX2-OWNERS): the first
    # form released the view first; a released wrapper need not keep (or traverse) its inner memoryview and
    # exporter, and a probe that finds no exporter returns None, which refuses every public fitted view published
    # as `numpy.asarray(Array)` at the next refit or set_params (the 3.14 suite run of 87f80f3c20: LinearRegression
    # / Ridge refit, GRUClassifier, RFE(Ridge), "cannot release Python-owned metadata (<class '_buffer_wrapper'>)").
    # A fitted view's wrapper is never released while NumPy holds it, which is the state the release walk reads,
    # so the probe reads the same state.
    try:
        holder = view.obj
        wrapper = type(holder)
        if holder is None or holder is probe or wrapper.__flags__ & _HEAPTYPE:  # glue: a static C type only
            return None
        if not any(item is probe for item in gc.get_referents(holder)):  # glue: it must reference its exporter
            return None
        return wrapper
    finally:
        view.release()


def connect_owner_context(context):
    # glue: retain supported native slot/weak-reference identities at import
    from types import BuiltinFunctionType, MemberDescriptorType, MethodType, ModuleType
    import datetime
    import mmap
    import sys
    import weakref
    from ._array import Array

    slots = {name: vars(Array)[name] for name in ("_store", "_base", "_pin", "_mv", "_addr", "_readonly", "shape", "dtype", "ndim", "size", "nbytes", "itemsize", "strides", "order")}  # glue: every Array slot retains an owner
    if any(type(slot) is not MemberDescriptorType for slot in slots.values()):  # glue: connect only fixed native owner slots
        raise TypeError("native owner admission requires native Array slots")
    if type(weakref.getweakrefs) is not BuiltinFunctionType:
        raise TypeError("native owner admission requires native weak-reference inspection")
    callback = vars(weakref.ReferenceType)["__callback__"]
    if (type(callback) is not MemberDescriptorType
            or callback.__objclass__ is not weakref.ReferenceType
            or callback.__name__ != "__callback__"):
        raise TypeError("native owner admission requires the native weak-reference callback descriptor")
    context.update(owner_array_slots=slots, owner_getweakrefs=weakref.getweakrefs,
                   owner_weakref_class=weakref.ReferenceType, owner_weakref_callback=callback,
                   owner_mmap_class=mmap.mmap, owner_method_class=MethodType,
                   # the records' death callback (bindings/py_model_records.mojo)
                   # is a bound compiled entry; ClassLabels is read from the
                   # loaded mojolearn._labels (no import at release time)
                   owner_builtin_function_class=BuiltinFunctionType, owner_sys_modules=sys.modules,
                   # a resident entry records its compiled binding module; it is
                   # admitted while sys.modules still holds it (read through the
                   # ModuleType __dict__ slot, never a module __getattr__)
                   owner_module_class=ModuleType, owner_module_dict=vars(ModuleType)["__dict__"],
                   # the exact capsule type (datetime's C API capsule is one);
                   # only the resident capsules' own name is admitted natively
                   owner_capsule_class=type(datetime.datetime_CAPI),
                   owner_native_types=dict(type=type, object=object, list=list, tuple=tuple,
                                           dict=dict, str=str, bytes=bytes, bytearray=bytearray,
                                           bool=bool, int=int, float=float, complex=complex,
                                           memoryview=memoryview))
    if not _PROBED:  # glue: probed once per process, then shared by every family's context
        _PROBED.append((_buffer_wrapper_class(), _referents()))
    context.update(owner_buffer_wrapper_class=_PROBED[0][0], owner_referents=_PROBED[0][1])
    # the base of the ndarray read from a native-Array view field (bindings/native_owner_lifetime_door.mojo
    # `_interface_carrier_slots`)
    from ._array import _ArrayInterface
    context["owner_array_interface_class"] = _ArrayInterface
    # The shared native Array materializer is also used by training-buffer
    # copies (including CPU ByteLM inference/training). Its historical arena
    # key must reference these same admitted builtins and retained Array slots.
    # Connect once here; native layout/mutation checks still run at each use.
    context["arena_native_types"] = context["owner_native_types"]
