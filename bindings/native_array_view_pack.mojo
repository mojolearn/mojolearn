# SPDX-License-Identifier: Apache-2.0
# Zero-copy ndarray view of an admitted Array's retained native exporter.
# Imported by both input and public-output owners; no model-specific routing.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.py_cpython_table import cpython_table
from bindings.native_loaded_module_door import NativeModules
from bindings.native_class_admission_door import class_record, class_admit
from bindings.native_buffer_owner_pack import native_buffer_view, native_storage_allocate
from bindings.native_owner_registry_unpack import registered_native_owner_pins
from bindings.native_array_storage_admission_door import array_storage_context
from bindings.native_numpy_metadata_pack import native_numpy_asarray
from bindings.sequential_admission_door import sequential_admit_value, _one_of, _ctypes_array_owner
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_setattr
from bindings.native_keys_unpack import native_keys
from bindings.py_balanced import py_item


comptime _VIEW_CLASS_SLOT = "array_view_class_keys_v1"


def _namespace(cls: PythonObject) raises -> PythonObject:
    var b = builtin_types()
    var nk = native_keys()
    var fields = py_call(py_item(b[].t_type.__dict__, nk[].k___dict__).__get__, cls)
    # The exact-string key scan of the Array class namespace runs once per
    # class state (native_class_admission), not once per fitted-output view.
    var mods = NativeModules()
    if class_record(mods, _VIEW_CLASS_SLOT, cls) is not None:
        return fields
    var names = py_call(b[].t_list, fields.keys())
    for i in range(len(names)):  # driver-loop: over refuse foreign equality hooks before slot lookups
        if py_type(names[i]) is not b[].t_str:
            raise Error("TypeError: native Array storage requires exact string class keys")
    class_admit(mods, _VIEW_CLASS_SLOT, cls, PythonObject(True))
    return fields


def native_array_ndarray_view(value: PythonObject, context: PythonObject) raises -> PythonObject:
    # A raw Array._mv may be an ownerless memory_at view. Build the ndarray
    # from its admitted backing store and offset instead, retaining that store
    # through the native memoryview after the model/Array has been released.
    var nk = native_keys()
    var cls = py_item(context, nk[].k_array_class)
    var slots = py_item(context, nk[].k_array_storage_slots)
    var namespace = _namespace(cls)
    var names = Python.tuple("_store", "_mv", "_addr", "_readonly", "shape", "dtype", "order")
    var values = Python.dict()
    for i in range(len(names)):  # driver-loop: over native Array storage metadata, no Python properties
        var name = names[i]
        if py_get(namespace, name) is not slots[name]:
            raise Error("TypeError: native output requires the connected Array storage slots")
        py_setitem(values, name, py_call(slots[name].__get__, value, cls))
    var b = builtin_types()
    if (py_type(py_item(values, nk[].k__addr)) is not b[].t_int or py_type(py_item(values, nk[].k__readonly)) is not b[].t_bool
            or py_type(py_item(values, nk[].k_shape)) is not b[].t_tuple or py_type(py_item(values, nk[].k_dtype)) is not b[].t_str
            or py_type(py_item(values, nk[].k_order)) is not b[].t_str):
        raise Error("TypeError: native output requires ordinary Array shape and storage metadata")
    if not py_contains(py_item(context, nk[].k_array_storage_dtypes), py_item(values, nk[].k_dtype)):
        raise Error("TypeError: native output requires a supported numeric Array dtype")
    var shape = py_item(values, nk[].k_shape)
    var empty = False
    for i in range(len(shape)):  # driver-loop: over admit dimensions before ndarray's native constructor
        if py_type(shape[i]) is not b[].t_int or Int(py=shape[i]) < 0:
            raise Error("TypeError: native output requires nonnegative native shape dimensions")
        empty = empty or Int(py=shape[i]) == 0
    var order = String(py_item(values, nk[].k_order))
    if order != "C" and order != "F":
        raise Error("TypeError: native output requires contiguous C or F order")
    var store = py_item(values, nk[].k__store)
    # The owner of a public fitted VIEW's words (below); None for every other Array.
    var pinned = PythonObject(None)
    if store is None:
        # The native mapped-preprocessing output keeps an owning memoryview
        # slice in _mv and has no _store. This is safe only when the view has
        # an actual exporter; ownerless memory_at views need their _store.
        store = py_item(values, nk[].k__mv)
        if py_type(store) is not b[].t_memoryview:
            raise Error("TypeError: native output Array has no retained storage exporter")
        if store.obj is None:
            # A public fitted VIEW of THE VIEW HOLD (bindings/member_view_array_pack.mojo,
            # member_family_view_pack.mojo, the tree door's `_tree_view`): no `_store`, a raw `_mv` over the
            # member state's block, and the words owned by the Array's `_pin`, an exact registered native owner
            # (the estimator's MemberHeldOwner). Its ndarray is built below as for any Array and then re-based on
            # a carrier that pins the Array (`_pinned_ndarray`), so the state outlives every ndarray of it. Before
            # this branch every user read of such a field with NumPy loaded (`cluster_centers_`, a tree's arrays,
            # `support_vectors_`, ...) was refused here (audit lane ARL, wave 6). Refusal path only: no Array
            # admitted before reaches this test.
            pinned = _registered_pin(value, cls, namespace, slots)
            if pinned is None:
                raise Error("TypeError: native output Array has no retained storage exporter")
    elif py_type(store) is b[].t_memoryview and store.obj is None:
        # An exporter-less `_store` (a neural snapshot of a public fitted view,
        # bindings/native_array_snapshot_door.mojo): pinned the same way when its `_pin` is a registered native
        # owner; otherwise served as before.
        pinned = _registered_pin(value, cls, namespace, slots)
    var store_type = py_type(store)
    if store_type is b[].t_memoryview:
        sequential_admit_value(store, context)
    elif (store is None or not (_one_of(store_type, py_item(context, nk[].k_buffer_owner_types))
            or _one_of(store_type, py_item(context, nk[].k_scalar_types)) or _ctypes_array_owner(store_type, context))):
        # General input admission accepts Array/list values too. They are not
        # native buffer exporters; never ask them for a Python buffer hook.
        raise Error("TypeError: native output requires a native storage buffer, not a Python exporter")
    var buffer = native_buffer_view(store)
    if not Bool(py=buffer.contiguous):
        raise Error("TypeError: native output requires contiguous retained storage")
    # Public Py_buffer layout, as used by native_buffer_address. ANY_CONTIGUOUS
    # (0x98) accepts both original C and Fortran storage without packing/copying.
    ref cpy = Python().cpython()
    var exported = List[Int](length=10, fill=0)
    var pointer = exported.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutUntrackedOrigin]()
    if cpython_table()[].PyObject_GetBuffer(buffer._obj_ptr, pointer, Int32(0x98)) != 0:
        raise cpy.unsafe_get_error()
    var address = exported[0]
    var size = exported[2]
    cpython_table()[].PyBuffer_Release(pointer)
    # `pointer` is an untracked-origin pointer into `exported`, so its last
    # tracked use was `exported[2]` above and ASAP destruction could free the
    # list before PyBuffer_Release reads the Py_buffer (view->obj, then its
    # DECREF). Keep the storage alive past the release.
    _ = exported^
    var offset = 0 if empty else Int(py=py_item(values, nk[].k__addr)) - address
    if offset < 0 or offset > size:
        raise Error("ValueError: native output view lies outside its retained storage")
    if Bool(py=py_item(values, nk[].k__readonly)) and not Bool(py=buffer.readonly):
        buffer = py_call(buffer.toreadonly)
    # Exact ndarray C construction only: no asarray, Array.__array__, Python
    # buffer protocol, dtype conversion, or data copy. NumPy validates span.
    var built = py_call(py_item(context, nk[].k_ndarray), shape, dtype=py_item(values, nk[].k_dtype), buffer=buffer,
                        offset=offset, order=py_item(values, nk[].k_order))
    if pinned is None or empty:
        # (An empty view reads no words: its ndarray needs no owner.)
        return built^
    return _pinned_ndarray(value, built, slots)


comptime _CARRIER_CLASS_SLOT = "array_view_carrier_class_v1"


def _registered_pin(value: PythonObject, cls: PythonObject, namespace: PythonObject,
                    slots: PythonObject) raises -> PythonObject:
    """The `_pin` of an Array whose words a native owner holds (a public
    fitted view: bindings/admitted_input_unpack.mojo `admitted_raw_view` has
    no exporter, so its caller pins what owns the words in the Array's `_pin`),
    when it is an exact registered native owner type
    (bindings/native_owner_registry_unpack.mojo: a compiled type with no Python
    hooks; MemberHeldOwner since lane RL, wave 6); None otherwise. Read
    through the connected slot descriptor, as every slot above. The key is the
    key table's (round 1 COST, lane R1-SHR: a str was built on every read of
    such a field since c524d41324)."""
    var key = native_keys()[].k__pin
    var descriptor = py_get(slots, key)
    if descriptor is None or py_get(namespace, key) is not descriptor:
        return PythonObject(None)
    var pin = py_call(descriptor.__get__, value, cls)
    if pin is None or not registered_native_owner_pins(py_type(pin)):
        return PythonObject(None)
    return pin


def _carrier_admit(carrier_class: PythonObject, slots: PythonObject) raises:
    """`carrier_class` is python/mojolearn/_array.py `_ArrayInterface` as
    connected: an exact plain class (ancestry itself and object) whose two
    slots `_owner` and `__array_interface__` are member descriptors and which
    defines no attribute, buffer, array or finalizer hook, so NumPy reads its
    `__array_interface__` slot and keeps it as the base with no Python code
    run. Once per class state (native_class_admission), as `_namespace`."""
    var mods = NativeModules()
    if class_record(mods, _CARRIER_CLASS_SLOT, carrier_class) is not None:
        return
    var b = builtin_types()
    var nk = native_keys()
    if py_type(carrier_class) is not b[].t_type:
        raise Error("TypeError: native output requires the connected Array interface carrier class")
    var fields = py_call(py_item(b[].t_type.__dict__, nk[].k___dict__).__get__, carrier_class)
    var ancestry = py_call(py_item(b[].t_type.__dict__, nk[].k___mro__).__get__, carrier_class)
    if len(ancestry) != 2 or ancestry[1] is not b[].t_type.__base__:
        raise Error("TypeError: native output requires the connected Array interface carrier class")
    var names = py_call(b[].t_list, fields.keys())
    for i in range(len(names)):  # driver-loop: over the carrier class keys before any lookup
        if py_type(names[i]) is not b[].t_str:
            raise Error("TypeError: native Array storage requires exact string class keys")
    var member_type = py_type(py_get(slots, PythonObject("_pin")))
    for name in ["_owner", "__array_interface__"]:  # small-loop(the carrier's two slots)
        if py_type(py_get(fields, PythonObject(name))) is not member_type:
            raise Error("TypeError: native output requires the connected Array interface carrier class")
    for name in ["__getattr__", "__getattribute__", "__setattr__", "__del__", "__buffer__", "__release_buffer__",
                 "__array_struct__", "__array__"]:  # small-loop(eight fixed hook names)
        if py_get(fields, PythonObject(name)) is not None:
            raise Error("TypeError: native output requires the connected Array interface carrier class")
    class_admit(mods, _CARRIER_CLASS_SLOT, carrier_class, PythonObject(True))


def _pinned_ndarray(array: PythonObject, built: PythonObject, slots: PythonObject) raises -> PythonObject:
    """`built` (an exact ndarray over the view's raw words: span, offset and
    read-only already settled by NumPy above) re-based on a carrier that pins
    `array`, and through its `_pin` the owner of the words: the
    `Array.__array__` form (bindings/array_native_door.mojo `_array_protocol`),
    with the carrier's interface read from `built` (NumPy's own C getset).
    The result is a zero-copy ndarray of the same words, shape, dtype and
    writability whose base is the carrier, on every Python version. The
    carrier class and the module table come from the Array's own import-time
    context (python/mojolearn/_array.py `_ARRAY_CONTEXT`, read natively by
    `array_storage_context`), so every caller's context serves."""
    var array_context = array_storage_context()
    var carrier_class = py_get(array_context, PythonObject("interface_class"))
    if carrier_class is None:
        raise Error("TypeError: native output Array has no retained storage exporter")
    _carrier_admit(carrier_class, slots)
    var nk = native_keys()
    var modules = py_get(array_context, nk[].k_modules)
    var numpy = PythonObject(None) if modules is None else py_get(modules, nk[].k_numpy)
    if numpy is None:
        raise Error("TypeError: native output Array has no retained storage exporter")
    var carrier = native_storage_allocate(carrier_class)
    py_setattr(carrier, "_owner", array)
    py_setattr(carrier, "__array_interface__", built.__array_interface__)
    # NumPy's C asarray from its extension module, resolved once into the Array context (never the public
    # `numpy.asarray` binding a monkeypatch can replace: no Python callback; lane TFIX2-OWNERS).
    var result = py_call(native_numpy_asarray(array_context, modules), carrier)
    _ = built  # the words are the state's, kept by `array`; `built` only lends its interface
    return result^
