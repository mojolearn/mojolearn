# SPDX-License-Identifier: Apache-2.0
"""Capture native Array slots and retained buffer metadata without input hooks."""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_cpython_table import cpython_table
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.mode_metadata_native_door import _class_fields
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem
from providers.python.borrowed_buffer_pyapi_unpack import admit_native_buffer_exporter, AdmittedBorrowedBuffer
from bindings.native_keys_unpack import native_keys
from bindings.native_owner_registry_unpack import registered_native_owner_pins
from bindings.py_balanced import py_item


def native_array_slots(context: PythonObject) raises -> PythonObject:
    # Callers without an operation handle keep their per-call module checks.
    var mods = NativeModules()
    return native_array_slots(mods, context)


def native_array_slots(mut mods: NativeModules, context: PythonObject) raises -> PythonObject:
    # `mods`: the operation's admitted module connections (one check per GIL
    # release window instead of one per Array).
    var b = mods.module("builtins")
    var nk = native_keys()
    var cls = py_item(context, nk[].k_array_class)
    if py_type(cls) is not b.type:
        raise Error("TypeError: neural arrays require their native storage class")
    var namespace = _class_fields(mods, cls)
    var names = Python.tuple(nk[].k__store, nk[].k__base, nk[].k__pin, nk[].k__mv, nk[].k__addr, nk[].k__readonly,
        nk[].k_shape, nk[].k_dtype, nk[].k_ndim, nk[].k_size, nk[].k_nbytes, nk[].k_itemsize, nk[].k_strides, nk[].k_order)
    var slots = Python.dict()
    var types = mods.module("types")
    for i in range(len(names)):  # small-loop(names: native Array slots): fixed storage descriptor schema only
        var slot = py_get(namespace, names[i])
        if (py_type(slot) is not types.MemberDescriptorType or slot.__objclass__ is not cls
                or not Bool(py=slot.__name__ == names[i])):
            raise Error("TypeError: neural Array storage descriptors changed")
        py_setitem(slots, names[i], slot)
    var mro = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, cls)
    for i in range(len(mro)):  # driver-loop: over the Array class ancestry (fixed native storage class hierarchy)
        var row = _class_fields(mods, mro[i])
        if py_contains(row, nk[].k___getattr__) or py_contains(row, nk[].k___del__):
            raise Error("TypeError: neural Array metadata hooks are not supported")
        # Native admission metadata and retained owner registry: the two
        # protocol names, held keys (was a loop building each str per class).
        var own = py_get(row, nk[].k___getattribute__)
        if own is not None and own is not py_item(b.object.__dict__, nk[].k___getattribute__):
            raise Error("TypeError: neural Array metadata hooks are not supported")
        own = py_get(row, nk[].k___setattr__)
        if own is not None and own is not py_item(b.object.__dict__, nk[].k___setattr__):
            raise Error("TypeError: neural Array metadata hooks are not supported")
    return slots


def native_array_snapshot(value: PythonObject, context: PythonObject, all_dtypes: Bool = False) raises -> PythonObject:
    # Callers without an operation handle keep their per-call module checks.
    var mods = NativeModules()
    return native_array_snapshot(mods, value, context, all_dtypes)


def native_array_snapshot(mut mods: NativeModules, value: PythonObject, context: PythonObject, all_dtypes: Bool = False) raises -> PythonObject:
    # Capture every Array metadata word once through native member descriptors.
    # The returned passive view retains both the original owner and a real
    # buffer export; execution never consults mutable caller shape/stride slots.
    var b = mods.module("builtins")
    var nk = native_keys()
    var cls = py_item(context, nk[].k_array_class)
    if py_type(value) is not cls:
        raise Error("TypeError: neural Array input requires its exact native class")
    var slots = native_array_slots(mods, context)
    var values = Python.dict()
    var names = py_call(b.list, slots.keys())
    for i in range(len(names)):  # driver-loop: over the native Array metadata names, captured once
        py_setitem(values, names[i], py_call(slots[names[i]].__get__, value, cls))
    # Native size and address words (held keys; was a loop building each str).
    if (py_type(py_item(values, nk[].k__addr)) is not b.int or py_type(py_item(values, nk[].k_ndim)) is not b.int
            or py_type(py_item(values, nk[].k_size)) is not b.int or py_type(py_item(values, nk[].k_nbytes)) is not b.int
            or py_type(py_item(values, nk[].k_itemsize)) is not b.int):
        raise Error("TypeError: neural Array dimensions and addresses require native integers")
    if (py_type(py_item(values, nk[].k_shape)) is not b.tuple or py_type(py_item(values, nk[].k_strides)) is not b.tuple
            or py_type(py_item(values, nk[].k_dtype)) is not b.str or py_type(py_item(values, nk[].k_order)) is not b.str
            or py_type(py_item(values, nk[].k__readonly)) is not b.bool):
        raise Error("TypeError: neural Array metadata requires native shape, dtype and layout")
    var shape = py_item(values, nk[].k_shape)
    var strides = py_item(values, nk[].k_strides)
    var count = 1
    var itemsize = Int(py=py_item(values, nk[].k_itemsize))
    var dtype = String(py_item(values, nk[].k_dtype))
    var code = "f" if dtype == "<f4" else ("i" if dtype == "<i4" else ("b" if dtype == "<i1" else ("H" if dtype == "<u2" else "")))
    var expected_itemsize = 1 if code == "b" else (2 if code == "H" else 4)
    if all_dtypes:
        if dtype == "<f8" or dtype == "<i8":
            code = "d" if dtype == "<f8" else "q"
            expected_itemsize = 8
        elif dtype == "<u4":
            code = "I"
            expected_itemsize = 4
        elif dtype == "<u1":
            code = "B"
            expected_itemsize = 1
        elif dtype == "<f2":
            code = "H"
            expected_itemsize = 2
    if code == "" or itemsize != expected_itemsize or len(shape) != len(strides) or Int(py=py_item(values, nk[].k_ndim)) != len(shape):
        raise Error("TypeError: neural Array storage dtype or rank is inconsistent")
    for i in range(len(shape)):  # driver-loop: over the tensor rank (dimension metadata, not elements)
        if py_type(shape[i]) is not b.int or py_type(strides[i]) is not b.int:
            raise Error("TypeError: neural Array shape/strides require native integers")
        var n = Int(py=shape[i])
        if n < 0 or (n != 0 and count > 2147483647 // n):
            raise Error("neural Array shape exceeds native indexing")
        count *= n
    if Int(py=py_item(values, nk[].k_size)) != count or Int(py=py_item(values, nk[].k_nbytes)) != count * itemsize:
        raise Error("neural Array size differs from shape")
    var order = String(py_item(values, nk[].k_order))
    if order != "C" and order != "F":
        raise Error("neural Array requires contiguous C or F layout")
    var step = itemsize
    for i in range(len(shape)):  # driver-loop: over the tensor rank, verifying the declared contiguous layout
        var axis = len(shape) - i - 1 if order == "C" else i
        if count > 0 and Int(py=shape[axis]) > 1 and Int(py=strides[axis]) != step:
            raise Error("neural Array strides differ from its declared layout")
        step *= Int(py=shape[axis])
    var store = py_item(values, nk[].k__store)
    if store is None:
        store = py_item(values, nk[].k__mv)
        if py_type(store) is not b.memoryview:
            raise Error("TypeError: neural Array needs retained native storage")
        if store.obj is None:
            # A public fitted VIEW (bindings/member_view_array_pack.mojo and its kin): a raw `_mv` over a member
            # state's block whose words the Array's `_pin`, an exact registered native owner (the estimator's
            # MemberHeldOwner), owns. The snapshot keeps `value` in `_base` and the owner in `_pin` (copied
            # below), so the words outlive it; bindings/native_array_view_pack.mojo pins an exporter-less store
            # through that `_pin` (audit lane ARL, wave 6: refused here before; the old doors' Arrays had a
            # `_store`). Refusal path only.
            var owner = py_item(values, nk[].k__pin)
            if owner is None or not registered_native_owner_pins(py_type(owner)):
                raise Error("TypeError: neural Array needs retained native storage")
    admit_native_buffer_exporter(store)
    var pin = AdmittedBorrowedBuffer(store)
    var layout = pin.layout.value().copy()
    var offset = Int(py=py_item(values, nk[].k__addr)) - layout.address
    if count == 0:
        offset = 0
    var compact = layout.contiguous()
    var f_step = layout.itemsize
    var f_compact = True
    for i in range(len(layout.shape)):  # small-loop(layout.shape: exporter rank): checks dimension strides not buffer elements
        f_compact = f_compact and layout.suboffsets[i] < 0 and (layout.shape[i] <= 1 or layout.strides[i] == f_step)
        f_step *= layout.shape[i]
    # Empty native exporters have no reachable elements. CPython/NumPy may
    # report zero strides for their nonzero axes while admitting C and F order.
    compact = compact or f_compact or layout.count == 0
    if not compact or offset < 0 or offset + count * itemsize > layout.count * layout.itemsize:
        raise Error("neural Array lies outside its retained native storage")
    # _mv is mutable too: copying it blindly would reintroduce arbitrary
    # format/shape/buffer hooks when a downstream operation reads the snapshot.
    var original_view = py_item(values, nk[].k__mv)
    if py_type(original_view) is not b.memoryview:
        raise Error("TypeError: native Array requires its native memoryview storage")
    admit_native_buffer_exporter(original_view)
    var view_pin = AdmittedBorrowedBuffer(original_view)
    var view_layout = view_pin.layout.value().copy()
    if (view_pin.format != code or view_layout.itemsize != itemsize
            or view_layout.count != count
            or (count > 0 and view_layout.address != Int(py=py_item(values, nk[].k__addr)))):
        raise Error("TypeError: native Array memoryview differs from its captured storage")
    if (layout.readonly or view_layout.readonly) and not Bool(py=py_item(values, nk[].k__readonly)):
        raise Error("TypeError: native Array cannot mark read-only storage writable")
    var retained = py_call(b.memoryview, store)
    var retained_view = py_call(b.memoryview, original_view)
    var result = py_call(b.object.__new__, cls)
    for i in range(len(names)):  # driver-loop: over the captured metadata names, published via native slot setters
        py_call(slots[names[i]].__set__, result, values[names[i]])
    py_call(py_item(slots, nk[].k__store).__set__, result, retained)
    py_call(py_item(slots, nk[].k__mv).__set__, result, retained_view)
    py_call(py_item(slots, nk[].k__base).__set__, result, value)
    _ = pin^
    _ = view_pin^
    return result




struct NativeArrayAdmission(Copyable, Movable):
    """Array class admission captured by one full `native_array_slots` guard.

    `recheck()` is the post-release re-check for a long native operation such
    as a generation loop: kernel/worker calls may release the GIL, so another
    thread can mutate the Array class while they run. Re-check exactly once per
    GIL-release window; it is not redundant. It reuses the admitted builtins,
    getters and descriptors (no module-connection scan, no per-row module
    lookup) and inspects only the mutable rows of the admitted ancestry
    (immutable builtin rows such as `object` cannot acquire hooks). Any
    difference from the admitted state reruns the full guard, so a refusal
    raises the same error the full guard raises.
    """

    var cls: PythonObject
    var mro: PythonObject
    var slots: PythonObject
    var rows: List[PythonObject]
    var slot_names: List[PythonObject]
    var slot_values: List[PythonObject]
    var type_cls: PythonObject
    var str_cls: PythonObject
    var mro_get: PythonObject
    var dict_get: PythonObject
    var object_getattribute: PythonObject
    var object_setattr: PythonObject

    def __init__(out self, context: PythonObject) raises:
        self.slots = native_array_slots(context)
        var b = native_loaded_module("builtins")
        var nk = native_keys()
        self.cls = py_item(context, nk[].k_array_class)
        self.type_cls = b.type
        self.str_cls = b.str
        self.mro_get = py_item(b.type.__dict__, nk[].k___mro__).__get__
        self.dict_get = py_item(b.type.__dict__, nk[].k___dict__).__get__
        self.object_getattribute = py_item(b.object.__dict__, nk[].k___getattribute__)
        self.object_setattr = py_item(b.object.__dict__, nk[].k___setattr__)
        self.mro = py_call(self.mro_get, self.cls)
        self.rows = List[PythonObject]()
        self.slot_names = List[PythonObject]()
        self.slot_values = List[PythonObject]()
        ref cpy = Python().cpython()
        # Retain the fixed descriptor schema once. The private slots dictionary
        # was created by native_array_slots; no caller can mutate this record.
        var position = Int(0)
        var key = PyObjectPtr()
        var value = PyObjectPtr()
        var next_item = cpy.lib.get_function[Int32]("PyDict_Next")
        for i in range(len(self.slots)):  # driver-loop: over the fixed Array descriptor slots (cold native capture)
            if next_item(self.slots._obj_ptr, Pointer(to=position), Pointer(to=key), Pointer(to=value)) == 0:
                raise Error("native Array descriptor schema changed during capture")
            self.slot_names.append(PythonObject(from_owned=cpy.Py_NewRef(key)))
            self.slot_values.append(PythonObject(from_owned=cpy.Py_NewRef(value)))
        for i in range(len(self.mro)):  # driver-loop: over the Array class ancestry (fixed native storage class hierarchy)
            # Py_TPFLAGS_IMMUTABLETYPE (1 << 8): attributes cannot be set.
            var flags = cpython_table()[].PyType_GetFlags(self.mro[i]._obj_ptr)
            if (flags & UInt64(1 << 8)) == 0:
                self.rows.append(self.mro[i])

    def _unchanged(self, context: PythonObject) raises -> Bool:
        var nk = native_keys()
        var cls = py_item(context, nk[].k_array_class)
        if cls is not self.cls or py_type(cls) is not self.type_cls:
            return False
        if py_call(self.mro_get, cls) is not self.mro:
            return False
        ref cpy = Python().cpython()
        for i in range(len(self.rows)):  # driver-loop: over the Array class namespaces (fixed native storage class hierarchy
            var row = py_call(self.dict_get, self.rows[i])
            var iter_table = cpython_table()
            var raw_iterator = iter_table[].PyObject_GetIter(row._obj_ptr)
            if not raw_iterator:
                raise cpy.unsafe_get_error()
            var iterator = PythonObject(from_owned=raw_iterator)
            # Admit ALL live keys before keyed reads, including keys inserted
            # after the last GIL window. Native iteration avoids constructing a
            # Python keys view and list on every check; exact strings still
            # prevent foreign hash/equality hooks during the later lookups.
            for k in range(len(row)):  # driver-loop: over one class namespace's metadata names, validated first
                var raw_key = iter_table[].PyIter_Next(iterator._obj_ptr)
                if not raw_key:
                    if cpy.PyErr_Occurred():
                        raise cpy.unsafe_get_error()
                    return False
                var key = PythonObject(from_owned=raw_key)
                if py_type(key) is not self.str_cls:
                    return False
            if py_contains(row, nk[].k___getattr__) or py_contains(row, nk[].k___del__):
                return False
            var own = py_get(row, PythonObject("__getattribute__"))
            if own is not None and own is not self.object_getattribute:
                return False
            own = py_get(row, PythonObject("__setattr__"))
            if own is not None and own is not self.object_setattr:
                return False
            if self.rows[i] is self.cls:
                for j in range(len(self.slot_names)):  # small-loop(slot_names: native Array slots): reuse retained descriptor vectors
                    if py_get(row, self.slot_names[j]) is not self.slot_values[j]:
                        return False
        return True

    def recheck(self, context: PythonObject) raises:
        if not self._unchanged(context):
            _ = native_array_slots(context)
