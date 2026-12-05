# SPDX-License-Identifier: Apache-2.0
# Schema-driven `save` for the public estimator classes.
#
# Classes connect save steps or a fixed native family name at definition
# (python/mojolearn/_native_archive_bridge.py `register`). Typed families
# bypass the step interpreter and its temporary maps. For remaining schemas,
# this owner reads fitted fields from the instance dictionary, applies the
# steps' refusals, packs the metadata vectors and writes the deterministic
# NPZ through `classical_archive_write`: the same member names, dtypes,
# shapes and bytes the 0.8.55 Python writer (`_serialize.write_npz`) wrote.
# No Python save code, constructor, property or callback runs.
#
# A step is a tuple whose first item names its kind:
#
#   ("need", field, exc, msg)          raise exc(msg) unless the instance holds field
#   ("need", field, exc, msg, marker, why)  ... with exc(why) instead when the instance holds marker
#   ("need_set", field, exc, msg)      ... unless it holds field and field is not None
#   ("need_set", field, exc, msg, marker, why)  ... with exc(why) instead when marker is held and not None
#   ("need_true", field, exc, msg)     ... unless it holds field and field is true
#   ("need_str", field, exc, msg)      ... unless field is a str
#   ("refuse_set", field, exc, msg)    raise exc(msg) when field is held and not None
#   ("refuse_in", field, values, exc, msg)
#                                      raise exc(msg) when field equals one of values
#   ("need_eq", field, value, exc, msg, shown)
#                                      raise exc(msg) unless field == value
#   ("need_in", field, values, exc, msg, shown)
#                                      raise exc(msg) unless field is in values
#                                      (msg's {0}, {1}, ... are repr() of the
#                                      fields named in the tuple `shown`)
#   ("choice", field, key, names, saved, fallback, exc, name_msg, code_msg)
#                                      a (name, code) pair under the derived
#                                      field `key` (read later through the
#                                      path (key, 0) or (key, 1)): a str field
#                                      is its own name, refused by name_msg
#                                      unless it is in the table `names`
#                                      (name -> code); with a fallback (name,
#                                      code) pair, a callable, a bool or a
#                                      non-int field takes the fallback;
#                                      otherwise code = int(field), refused by
#                                      code_msg unless it is in the table
#                                      `saved` (code -> name). Messages carry
#                                      {value} (repr of the field) and {code}.
#   ("check_array", field, dtype, items, exc, msg)
#                                      raise exc(msg) unless the field's array has
#                                      typestr dtype and the shape the int items
#                                      give; msg may name {want} (that shape),
#                                      {dtype} and {shape} (the field's own)
#   ("format", member, text)           a constant text member
#   ("estimator", member)              the class name
#   ("mode", member, prefix)           the numeric mode a predict would use now
#   ("str", member, field)             str(field) for a builtin scalar field
#   ("lower", member, field)           str(field).lower()
#   ("init_name", member, field, alt)  field when it is a str, else alt
#   ("array", member, field)           the field's array, as stored
#   ("flat", member, field)            the field's array in C order, shape (size,)
#   ("head", member, field, count)     the first max(count, 1) elements of a 1-D array
#   ("reshape", member, field, items)  the field's array in C order with the shape
#                                      the items give, one per dimension (whole
#                                      items); a size mismatch raises Array.reshape's
#                                      ValueError
#   ("i8" | "i4" | "f8" | "f4", member, items)
#                                      one packed vector, an item per element
#   ("when", field, value, steps)      run steps when field == value
#   ("when_set", field, steps)         run steps when the instance holds field and
#                                      field is not None (no == on an array)
#   ("unless", field, value, steps)    run steps when field is held and field != value
#   ("classes", member, field)         when the instance holds field: the class
#                                      labels as `_labels.classes_member` stored
#                                      them (int64 Array for integer or bool
#                                      labels, float64 Array for real labels,
#                                      the list of str for str labels)
#   ("utf8", member, field)            str(field) for a builtin scalar field,
#                                      as its UTF-8 bytes in a `<u1` Array
#   ("forest_engine", format)          the 0.8.55 `ForestProtocol._archive_inference_metadata`:
#                                      a model predicting with the
#                                      'parallel_groves' engine writes
#                                      format + "-parallel-groves-1" and its
#                                      effective numeric_mode
#
# An item is ("int", field), ("bool", field), ("const", number),
# ("dim", field, axis), ("size", field), ("len", field), ("none", field, sentinel),
# ("noneflag", field), ("setflag", field), ("float", field), ("float_or", field, default),
# ("none_real", field, sentinel) (sentinel when field is None, else float(field)),
# ("int_or", field, default), ("bool_or", field, default), ("code", field, table)
# ("if_eq", field, value, item, item), ("strict", field, exc, msg),
# ("none_or", field, sentinel, item), ("at_least", item, low, exc, msg) or
# ("mod", item, modulus). "strict" is the field as an int, refused with
# exc(msg) unless it is an int and not a bool ({type} in msg names the held
# type); "none_or" is sentinel when field is None, else item; "at_least" is
# item, refused with exc(msg) below low; "mod" is item % modulus (floored,
# as Python's %).
#   ("class_table", member, field, integral, real)
#                                      a classifier's class table as
#                                      `_labels.classes_member` wrote it: <i8
#                                      for integer (or all-bool) labels, <f8
#                                      for real labels, a list of str (a <U
#                                      member) for str labels; `integral` and
#                                      `real` are numbers.Integral and
#                                      numbers.Real, fixed at register
#   ("kernel", field, table, dtype, kinds, params, ls_len, ls)
#                                      a Gaussian process kernel's postfix node
#                                      list (`Kernel._nodes()`) as four members:
#                                      kinds <i4, params `dtype`, ls_len <i4 and
#                                      the length-scale table `dtype` (one 1.0
#                                      when empty). `table` maps each kernel
#                                      class to its node layout: ("leaf", kind,
#                                      param field or None, scales field or
#                                      None), ("pair", left, right, op field) or
#                                      ("nodes", saved node list field)
#   ("stack", member, field, attr, dtype, item)
#                                      the storage bytes of `attr` of every
#                                      element of the list `field`, joined as a
#                                      (len, item) array of `dtype`
#   ("each", member, field, attr, dtype)
#                                      `attr` of every element of the list
#                                      `field`, as an <i8 or <f8 vector
#
# Two more items: ("mul", item, item) and ("kernel_ls", field, table), the
# length-scale count of a "kernel" step's kernel. A field is an instance-dictionary
#   ("when_in", field, values, steps)  run steps when field is held and equals one of values
#   ("when_none", field, steps)        run steps when field is absent or None
#   ("rows", member, dtype, field, items)
#                                      one packed vector of dtype ("<i8", "<i4",
#                                      "<f8", "<f4"): for each element of the list
#                                      field, its items in order; an item's field
#                                      paths start at "_", the element
#   ("concat", member, dtype, field, key)
#                                      the C-order elements of element[key] for each
#                                      element of the list field, in order, as one flat
#                                      dtype vector (4-byte dtypes)
# One more item: ("sum", field, key), the int sum of element[key] over the
# list field.
#   ("flatten", member, counts, dtype, field)
#                                      int() of every label of every element of
#                                      the list field (an Array or a list), as one
#                                      dtype vector, and each element's count as an
#                                      <i8 vector under `counts`
#   ("need_either", field, marker, exc, msg)
#                                      raise exc(msg) unless the instance holds
#                                      field or marker
#   ("device_array", member, field, marker, entry, items, dtype, exc, msg)
#                                      the field's array as stored; when only the
#                                      marker is held (a resident fit left the
#                                      array on the device), a new C-order dtype
#                                      array of the shape the items give, written
#                                      by the compiled `entry(handle, address,
#                                      count)` of the binding in the resident
#                                      tuple `_resident = (key, handle, binding)`;
#                                      exc(msg) when that tuple is gone. The
#                                      instance is not changed.
# name, or a tuple path: a name, then dictionary keys and sequence indices.
# ("noneflag", field) is 1 when field is None, ("setflag", field) 1 when it
# is not. Messages may name the class as {cls}.
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from core.archive_entry_table import archive_export_family, archive_ref, archive_resident_export
from core.parallel_entry_table import ParallelEntryKey
# THE IVF STATE (lane IVF, wave 6): IVFIndex's list vectors are exported through its member state.
from std.python.bindings import lookup_py_type_object
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.ivf_held_door import ivf_held_export
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.classical_attributes_door import _type_mro
from providers.python.array_metadata_pyapi_door import array_shape_once
from bindings.gp_kernel_public_native_door import gp_kernel_nodes
from bindings.gp_mapping_boundary_unpack import gp_mapping_snapshot
from bindings.classifier_public_lifecycle_door import classifier_label_list
from bindings.gp_label_snapshot_native_unpack import gp_label_list as _label_list
from bindings.gp_state_admission_native_unpack import _gp_scalar_fields, _gp_array_fields, _gp_admit_binary_class
from bindings.mode_metadata_native_door import _fields
from bindings.mode_answer_door import answer_mode_object
from core.mode_answer import MODE_FAMILY_FOREST
from providers.python.classical_family_admission_pyapi_unpack import classical_family_admit
from bindings.py_balanced import py_call, py_type, py_get, py_setitem, py_contains, py_fields, py_item
from bindings.classical_arrays_door import classical_address, classical_wrap_array, classical_is_array, classical_input, classical_dtype_str, classical_c_bytes, _store_code
from bindings.classical_pandas_door import classical_admit_value
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_archive_door import classical_archive_write, _archive_array, _archive_unpack_member, _archive_class_name_unpack
from bindings.classical_archive_read_door import _archive_builtin_repr
from providers.python.member_isolation_forest_boundary_door import iforest_export_forest
from std.python import PythonObject
from bindings.py_balanced import py_fields, py_setitem
from bindings.classical_archive_door import _archive_open, _archive_methods, _archive_pack_members, _archive_file_call
from core.native_archive_write import NativeArchiveMember
from core.native_archive_cholesky import NativeCholeskyArchivePlan, NativeCholeskyArchiveSaved, native_cholesky_archive_members
from providers.python.array_layout_boundary_unpack import native_shape_unpack
from core.linear_metadata import linear_mode_name
from core.native_archive_cholesky import NativeCholeskyArchiveSaved, native_cholesky_save_factor
from bindings.classical_keys_unpack import classical_keys
from core.native_archive_writer import native_archive_cd_members, native_archive_forest_members
from core.native_archive_writer import native_archive_pca_members, native_archive_tsvd_members
from core.native_archive_writer import native_archive_kde_members, native_archive_dbscan_members, native_archive_gmm_members
from core.native_archive_writer import native_archive_logistic_members, native_archive_spectral_members
from core.native_archive_writer import native_archive_radius_members, native_archive_embedding_members
from core.native_archive_writer import native_archive_holtwinters_members, native_archive_svr_members
from core.native_archive_writer import native_archive_hdbscan_members, native_archive_gbdt_members
from core.native_archive_writer import native_archive_kmeans_members, native_archive_agglomerative_members
from core.native_archive_writer import native_archive_knn_members, native_archive_arima_members, native_archive_umap_members
from core.native_archive_writer import native_archive_svc_members, native_archive_iforest_members
from core.native_archive_writer import native_archive_gpr_members, native_archive_gpc_members
from core.native_archive_writer import native_archive_kernel_members
from core.native_archive_writer import native_archive_ann_members, native_archive_ivf_members, ARCHIVE_IVF_FORMAT


# ---- from bindings/cholesky_archive_native_unpack.mojo (inlined: its one importer is this file) ----
# SPDX-License-Identifier: Apache-2.0
# Cholesky archive final-owner PACK and file output ownership.


def cholesky_archive_write(path: PythonObject, var factor: NativeArchiveMember,
                           state: NativeCholeskyArchiveSaved, pins: List[PythonObject],
                           context: PythonObject) raises -> PythonObject:
    var members = native_cholesky_archive_members(factor^, state)
    var opened = _archive_open(path, context)
    var file = opened[0]
    var methods = _archive_methods(file, context)
    try:
        _archive_pack_members(file, methods, members)
    finally:
        if Bool(py=opened[1]):
            _ = _archive_file_call(methods["close"], file)
        _ = members
        _ = pins
    return path

def _schema_dictionary(value: PythonObject) raises:
    var b = builtin_types()
    if py_type(value) is not b[].t_dict:
        raise Error("TypeError: saved field storage requires an exact dictionary")
    # The key types are read through the dictionary's C iterator: no key
    # list is built and no key is boxed into a Python call per entry. Every
    # field access repeats this walk, so it stays pointer reads only.
    ref cpy = Python().cpython()
    var next = cpy.lib.get_function[Int32]("PyDict_Next")
    var str_class = b[].t_str
    var int_class = b[].t_int
    var position = 0
    var key = PyObjectPtr()
    var item = PyObjectPtr()
    var admitted = True
    while next(value._obj_ptr, MutPointer(to=position), MutPointer(to=key), MutPointer(to=item)) != 0:  # driver-loop: exact metadata keys before any dictionary lookup
        var key_type = cpy.PyObject_Type(key)
        admitted = key_type == str_class._obj_ptr or key_type == int_class._obj_ptr
        cpy.Py_DecRef(key_type)
        if not admitted:
            break
    _ = value  # keep the dictionary alive through the borrowed key reads above
    _ = str_class
    _ = int_class
    if not admitted:
        raise Error("TypeError: saved field paths require native string or integer keys")


def _schema_index(value: PythonObject, index: PythonObject) raises -> PythonObject:
    var b = builtin_types()
    var kind = py_type(value)
    if kind is b[].t_dict:
        _schema_dictionary(value)
        if py_type(index) is not b[].t_str and py_type(index) is not b[].t_int:
            raise Error("TypeError: saved mapping indices require native strings or integers")
    elif kind is b[].t_tuple or kind is b[].t_list:
        if py_type(index) is not b[].t_int:
            raise Error("TypeError: saved sequence indices require exact integers")
    else:
        raise Error("TypeError: saved field paths require exact native containers")
    return py_item(value, index)  # tail-call fix (2026-11-12): a std subscript returned directly is emitted as an LLVM tail call; LLVM may drop the borrowed key's stack store (Mojo 1.2.0). Read through the C API.


def _schema_float(value: PythonObject, context: PythonObject) raises -> Float64:
    host_inference_scalar(value, context)
    return Float64(py=value)


def _schema_equal(value: PythonObject, other: PythonObject, context: PythonObject) raises -> Bool:
    host_inference_scalar(value, context, True)
    host_inference_scalar(other, context, True)
    return Bool(py=value == other)


def _schema_hash_scalar(value: PythonObject, context: PythonObject) raises -> PythonObject:
    host_inference_scalar(value, context)
    return value


def _schema_shape(value: PythonObject, context: PythonObject) raises -> List[Int]:
    classical_admit_value(value, context)
    if not classical_is_array(value, context) and py_type(value) is not py_get(context, "ndarray"):
        raise Error("TypeError: saved array dimensions require native array storage")
    return array_shape_once(value, context)


def _schema_length(value: PythonObject, context: PythonObject) raises -> Int:
    var b = builtin_types()
    # Native container descriptors bypass subclass __len__, preserving e.g.
    # ClassLabels storage without invoking its Python public array facade.
    var ancestry = _type_mro(py_type(value))
    for i in range(len(ancestry)):  # driver-loop: admit a native container base without arbitrary protocols
        if ancestry[i] is b[].t_list:
            return Int(py=py_call(b[].t_list.__dict__["__len__"], value))
        if ancestry[i] is b[].t_tuple:
            return Int(py=py_call(b[].t_tuple.__dict__["__len__"], value))
        if ancestry[i] is b[].t_dict:
            return Int(py=py_call(b[].t_dict.__dict__["__len__"], value))
    if py_type(value) is b[].t_str or py_type(value) is b[].t_bytes or py_type(value) is b[].t_bytearray or py_type(value) is b[].t_memoryview or py_type(value) is context["array_type"]:
        return len(value)
    var shape = _schema_shape(value, context)
    if len(shape) == 0:
        raise Error("TypeError: len() of unsized saved array")
    return shape[0]


def archive_schema_lookup(cls: PythonObject, table: PythonObject) raises -> PythonObject:
    """The entry of `table` for `cls` or its nearest connected ancestor, or None."""
    var b = builtin_types()
    var mro = py_call(b[].t_type.__dict__["__mro__"].__get__, cls)
    for i in range(len(mro)):  # driver-loop: over the loading class's ancestry metadata
        if py_contains(table, mro[i]):
            return table[mro[i]]
    return PythonObject(None)


def _schema_fail(kind: PythonObject, text: PythonObject, name: String) raises:
    raise Error(String(kind) + ": " + String(text).replace("{cls}", name))


def _schema_field(fields: PythonObject, key: PythonObject, name: String) raises -> PythonObject:
    _schema_dictionary(fields)
    if py_type(key) is not py_type(PythonObject("")):
        raise Error("TypeError: saved field names require exact strings")
    if not py_contains(fields, key):
        raise Error("AttributeError: '" + name + "' object has no attribute '" + String(key) + "'")
    return py_item(fields, key)  # tail-call fix (2026-11-12): a std subscript returned directly is emitted as an LLVM tail call; LLVM may drop the borrowed key's stack store (Mojo 1.2.0). Read through the C API.


def _schema_has(fields: PythonObject, path: PythonObject) raises -> Bool:
    var b = builtin_types()
    var key = path[0] if py_type(path) is b[].t_tuple else path
    if py_type(key) is not b[].t_str:
        raise Error("TypeError: saved field names require exact strings")
    return py_contains(fields, key)


def _schema_value(fields: PythonObject, path: PythonObject, name: String) raises -> PythonObject:
    """The field a path names: an instance field, then keys and indices."""
    var b = builtin_types()
    if py_type(path) is not b[].t_tuple:
        return _schema_field(fields, path, name)
    # Optional, not a PythonObject read and reassigned in the loop (the
    # modular/modular#7546 pattern, suspected of a wrong reference drop under
    # Mojo 1.2.0; runtime-fix-save-forest). Same reads, same order.
    var value = Optional[PythonObject](_schema_field(fields, path[0], name))
    for i in range(1, len(path)):  # driver-loop: over the fixed steps of one schema field path
        value = Optional[PythonObject](_schema_index(value.value(), path[i]))
    return value.value()


def _schema_shown(fields: PythonObject, msg: PythonObject, shown: PythonObject, name: String) raises -> PythonObject:
    """`msg` with {0}, {1}, ... replaced by repr() of the fields `shown` names."""
    var b = builtin_types()
    var text = String(msg)
    for i in range(len(shown)):  # driver-loop: over the fixed fields one refusal message names
        var shown_value = _schema_value(fields, shown[i], name)
        text = text.replace("{" + String(i) + "}", _schema_repr_shown(shown_value))
    return PythonObject(text)


def _schema_choice(fields: PythonObject, step: PythonObject, name: String, context: PythonObject) raises:
    """The ("choice", ...) step: stores (name, code) under the derived field."""
    var b = native_loaded_module("builtins")
    var value = _schema_value(fields, step[1], name)
    var names = step[3]
    var saved = step[4]
    var fallback = step[5]
    var shown = _schema_repr_shown(value)
    if py_type(value) is b.str:
        if not py_contains(names, value):
            _schema_fail(step[6], PythonObject(String(step[7]).replace("{value}", shown)), name)
        py_setitem(fields, step[2], Python.tuple(value, names[value]))
        return
    if fallback is not None:
        if py_type(value) is not b.int:
            py_setitem(fields, step[2], fallback)
            return
    var code = PythonObject(_schema_int(value, "choice", context))
    if not py_contains(saved, code):
        var text = String(step[8]).replace("{value}", shown).replace("{code}", String(py_call(b.repr, code)))
        _schema_fail(step[6], PythonObject(text), name)
    py_setitem(fields, step[2], Python.tuple(saved[code], code))
def _schema_list(value: PythonObject, label: String) raises -> PythonObject:
    """A list or tuple field, refused otherwise (no Python iteration protocol runs)."""
    var b = builtin_types()
    if py_type(value) is not b[].t_list and py_type(value) is not b[].t_tuple:
        raise Error("TypeError: saved field " + label + " must be a list")
    return value


def _schema_int(value: PythonObject, label: String, context: PythonObject) raises -> Int:
    """int(value) for the builtin numbers a fitted field holds (a float
    truncates toward zero, as int() does)."""
    var b = builtin_types()
    host_inference_scalar(value, context)
    if value is None:
        raise Error("TypeError: int() argument must be a string, a bytes-like object or a real number, not 'NoneType' (" + label + ")")
    if py_type(value) is b[].t_float:
        return Int(Float64(py=value))
    return Int(py=value)


def _schema_truth(value: PythonObject, context: PythonObject) raises -> Bool:
    host_inference_scalar(value, context, True)
    return Bool(py=value)


def _schema_label(path: PythonObject) raises -> String:
    var b = builtin_types()
    return String(path[0]) if py_type(path) is b[].t_tuple else String(path)


def _schema_real(fields: PythonObject, item: PythonObject, name: String,
                 context: PythonObject) raises -> Float64:
    var kind = String(item[0])
    if kind == "float":
        return _schema_float(_schema_value(fields, item[1], name), context)
    if kind == "float_or":
        if not _schema_has(fields, item[1]):
            return Float64(py=item[2])
        return _schema_float(_schema_value(fields, item[1], name), context)
    if kind == "const":
        return Float64(py=item[1])
    if kind == "none_real":
        var value = _schema_value(fields, item[1], name)
        return Float64(py=item[2]) if value is None else _schema_float(value, context)
    if kind == "if_eq":
        var chosen = item[3] if _schema_equal(_schema_value(fields, item[1], name), item[2], context) else item[4]
        return _schema_real(fields, chosen, name, context)
    return Float64(_schema_whole(fields, item, name, context))


def _schema_whole(fields: PythonObject, item: PythonObject, name: String,
                  context: PythonObject) raises -> Int:
    var kind = String(item[0])
    if kind == "int":
        return _schema_int(_schema_value(fields, item[1], name), _schema_label(item[1]), context)
    if kind == "bool":
        return 1 if _schema_truth(_schema_value(fields, item[1], name), context) else 0
    if kind == "const":
        return _schema_int(item[1], "constant", context)
    if kind == "dim":
        var shape = _schema_shape(_schema_value(fields, item[1], name), context)
        return shape[Int(py=item[2])]
    if kind == "size":
        var shape = _schema_shape(_schema_value(fields, item[1], name), context)
        var count = 1
        for dimension in shape:  # driver-loop: saved array rank metadata
            count *= dimension
        return count
    if kind == "len":
        return _schema_length(_schema_value(fields, item[1], name), context)
    if kind == "none":
        var value = _schema_value(fields, item[1], name)
        return _schema_int(item[2], "sentinel", context) if value is None else _schema_int(value, _schema_label(item[1]), context)
    if kind == "noneflag":
        return 1 if _schema_value(fields, item[1], name) is None else 0
    if kind == "setflag":
        return 0 if _schema_value(fields, item[1], name) is None else 1
    if kind == "int_or":
        if not _schema_has(fields, item[1]):
            return _schema_int(item[2], "default", context)
        return _schema_int(_schema_value(fields, item[1], name), _schema_label(item[1]), context)
    if kind == "bool_or":
        if not _schema_has(fields, item[1]):
            return 1 if Bool(py=item[2]) else 0
        return 1 if _schema_truth(_schema_value(fields, item[1], name), context) else 0
    if kind == "code":
        var key = _schema_hash_scalar(_schema_value(fields, item[1], name), context)
        if not py_contains(item[2], key):
            raise Error("ValueError: mojolearn " + name + ": " + _schema_label(item[1]) + " has no saved code")
        return _schema_int(item[2][key], "code", context)
    if kind == "if_eq":
        var chosen = item[3] if _schema_equal(_schema_value(fields, item[1], name), item[2], context) else item[4]
        return _schema_whole(fields, chosen, name, context)
    if kind == "strict":
        # An int and not a bool, as `isinstance(v, int)` after the bool
        # refusal (bool has no subclasses, so the type test is exact).
        var b = builtin_types()
        var value = _schema_value(fields, item[1], name)
        if py_type(value) is not b[].t_int:
            var held = String(py_call(b[].t_type.__dict__["__name__"].__get__, py_type(value)))
            raise Error(String(item[2]) + ": " + String(item[3]).replace("{cls}", name).replace("{type}", held))
        return Int(py=value)
    if kind == "none_or":
        if _schema_value(fields, item[1], name) is None:
            return _schema_int(item[2], "sentinel", context)
        return _schema_whole(fields, item[3], name, context)
    if kind == "at_least":
        var whole = _schema_whole(fields, item[1], name, context)
        if whole < _schema_int(item[2], "bound", context):
            raise Error(String(item[3]) + ": " + String(item[4]).replace("{cls}", name))
        return whole
    if kind == "mod":
        var whole = _schema_whole(fields, item[1], name, context)
        var modulus = _schema_int(item[2], "modulus", context)
        if modulus <= 0:
            raise Error("RuntimeError: a saved modulus must be positive")
        var rest = whole % modulus
        if rest < 0:
            rest += modulus
        return rest
    if kind == "mul":
        return _schema_whole(fields, item[1], name, context) * _schema_whole(fields, item[2], name, context)
    if kind == "kernel_ls":
        var nodes = _schema_kernel_snapshot(_schema_value(fields, item[1], name), item[2], context)
        var total = 0
        for i in range(len(nodes)):  # driver-loop: over the kernel's postfix nodes
            total += len(nodes[i][2])
        return total
    if kind == "sum":
        var elements = _schema_list(_schema_value(fields, item[1], name), _schema_label(item[1]))
        var total = 0
        for i in range(len(elements)):  # driver-loop: over the fitted sub-models of one list field
            total += _schema_int(_schema_index(elements[i], item[2]), String(item[2]), context)
        return total
    raise Error("RuntimeError: unknown saved item kind " + kind)


def _schema_vector(fields: PythonObject, dtype: String, items: PythonObject, name: String,
                   context: PythonObject) raises -> PythonObject:
    """One packed metadata vector, an Array of `dtype` as Array.from_list made it."""
    var count = len(items)
    var vector = _schema_zeros(dtype, count, context)
    var address = Int(py=classical_address(vector))
    _ = vector  # keep the Python object alive through the native call above
    for i in range(count):  # driver-loop: over the fixed elements of one saved metadata vector
        _schema_put(address, i, dtype, fields, items[i], name, context)
        _ = vector  # keep the Python object alive through the native call above
    return vector


def _schema_zeros(dtype: String, count: Int, context: PythonObject) raises -> PythonObject:
    """A zeroed C-order Array of `count` elements of `dtype`."""
    var store = py_call(context["array_type"], _store_code(dtype))
    var raw = py_call(builtin_types()[].t_bytes, count * Int(py=store.itemsize))
    _ = py_call(store.frombytes, raw)
    return classical_wrap_array(store, Python.tuple(count), dtype, "C", context)


def _schema_put(address: Int, i: Int, dtype: String, fields: PythonObject, item: PythonObject,
                name: String, context: PythonObject) raises:
    """Element `i` of the packed vector at `address`: one item, as
    Array.from_list(..., dtype) stores it."""
    if dtype == "<i8":
        var i64 = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
        i64[i] = Int64(_schema_whole(fields, item, name, context))
    elif dtype == "<i4":
        var i32 = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)
        var whole = _schema_whole(fields, item, name, context)
        if whole < -2147483648 or whole > 2147483647:
            raise Error("OverflowError: saved int32 field is out of range")
        i32[i] = Int32(whole)
    elif dtype == "<f8":
        var f64 = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
        f64[i] = _schema_real(fields, item, name, context)
    elif dtype == "<f4":
        # Array.from_list(..., "<f4") stores through the C (float) cast:
        # one round-to-nearest of the binary64 value.
        var f32 = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)
        f32[i] = Float32(_schema_real(fields, item, name, context))
    else:
        raise Error("RuntimeError: unknown saved vector dtype " + dtype)


def _schema_rows(fields: PythonObject, dtype: String, path: PythonObject, items: PythonObject,
                 name: String, context: PythonObject) raises -> PythonObject:
    """The items of every element of a list field, element by element, as
    one packed vector (a "rows" step)."""
    var elements = _schema_list(_schema_value(fields, path, name), _schema_label(path))
    var width = len(items)
    var vector = _schema_zeros(dtype, len(elements) * width, context)
    var address = Int(py=classical_address(vector))
    _ = vector  # keep the Python object alive through the native call above
    for e in range(len(elements)):  # driver-loop: over the fitted sub-models of one list field
        var row = Python.dict()
        py_setitem(row, "_", elements[e])
        for k in range(width):  # driver-loop: over the fixed items of one saved row
            _schema_put(address, e * width + k, dtype, row, items[k], name, context)
            _ = vector  # keep the Python object alive through the native call above
    return vector


def _schema_concat(fields: PythonObject, dtype: String, path: PythonObject, key: PythonObject,
                   name: String, context: PythonObject) raises -> PythonObject:
    """element[key] of every element of a list field, C-order elements
    concatenated into one flat `dtype` vector (a "concat" step)."""
    var elements = _schema_list(_schema_value(fields, path, name), _schema_label(path))
    var joined = py_call(context["archive_bytearray_type"])
    for e in range(len(elements)):  # driver-loop: over the fitted sub-models of one list field
        var element = elements[e]
        var block = _schema_field(element, key, name) if py_type(element) is builtin_types()[].t_dict else element[key]
        var parts = _schema_bytes(block, context)
        if String(parts[0]) != dtype:
            raise Error("TypeError: saved block " + String(key) + " holds " + String(parts[0]) + ", the format stores " + dtype)
        _ = py_call(joined.extend, parts[1])
    var width = Int(py=py_call(context["array_type"], _store_code(dtype)).itemsize)
    return _schema_copy(joined, dtype, 0, len(joined) // width, context)


def _schema_packed(values: PythonObject, dtype: String, context: PythonObject) raises -> PythonObject:
    """A list of builtin numbers as Array.from_list(values, dtype) stores
    them (the array module's C conversion and range checks)."""
    var store = py_call(context["array_type"], _store_code(dtype), values)
    return classical_wrap_array(store, Python.tuple(len(values)), dtype, "C", context)


def _schema_bytes(value: PythonObject, context: PythonObject) raises -> Tuple[String, PythonObject]:
    """(typestr, C-order bytes) of a saved array field."""
    classical_admit_value(value, context)
    var array = value if classical_is_array(value, context) or py_type(value) is py_get(context, "ndarray") else classical_input(value, context)
    var typestr: String
    var raw: PythonObject
    if classical_is_array(array, context):
        var parts = _archive_array(array, context)
        typestr = String(parts[0])
        raw = parts[2]
    else:
        typestr = classical_dtype_str(array, context)
        raw = py_call(context["archive_bytes_type"]) if Int(py=array.nbytes) == 0 else classical_c_bytes(array, "model field", context)
    if typestr == "|u1":
        typestr = "<u1"
    return (typestr, raw)


def _schema_copy(raw: PythonObject, dtype: String, first: Int, count: Int, context: PythonObject) raises -> PythonObject:
    """A C-order Array of `count` elements of `raw` from element `first`."""
    var store = py_call(context["array_type"], _store_code(dtype))
    var width = Int(py=store.itemsize)
    var view = py_call(builtin_types()[].t_memoryview, raw)
    var builtins = native_loaded_module("builtins")
    var getitem = py_call(builtins.getattr, view, PythonObject("__getitem__"))
    var part = py_call(getitem, py_call(builtins.slice, first * width, (first + count) * width))
    _ = py_call(store.frombytes, part)
    return classical_wrap_array(store, Python.tuple(count), dtype, "C", context)


def _schema_shaped(raw: PythonObject, dtype: String, shape: PythonObject, context: PythonObject) raises -> PythonObject:
    """A C-order Array of `shape` holding all of `raw`."""
    var store = py_call(context["array_type"], _store_code(dtype))
    _ = py_call(store.frombytes, raw)
    return classical_wrap_array(store, shape, dtype, "C", context)


def _schema_text_member(value: PythonObject, lower: Bool) raises -> PythonObject:
    """str(value) for a builtin scalar; refuses a value whose str would run
    Python code."""
    var b = builtin_types()
    var cls = py_type(value)
    var text = PythonObject(None)
    if cls is b[].t_str:
        text = value
    elif value is None or cls is b[].t_bool or cls is b[].t_int or cls is b[].t_float:
        text = PythonObject(_archive_builtin_repr(value))
    else:
        raise Error("TypeError: a saved name field must be a str")
    return py_call(text.lower) if lower else text


def _schema_mode(fields: PythonObject, prefix: PythonObject, context: PythonObject) raises -> PythonObject:
    """The tier `predict` would run on now, persisted so a loaded model
    never silently changes tier (`numeric_mode` or the process default)."""
    var b = builtin_types()
    var mode = py_get(fields, "numeric_mode")
    host_inference_scalar(mode, context, True)
    if mode is None or not Bool(py=mode):
        mode = context["backend_fields"]["_DEFAULT_MODE"]
    if py_type(mode) is not b[].t_str:
        var shown = _archive_builtin_repr(mode) if mode is None or py_type(mode) is b[].t_bool or py_type(mode) is b[].t_int or py_type(mode) is b[].t_float else String("<" + String(py_call(b[].t_type.__dict__["__name__"].__get__, py_type(mode))) + ">")
        raise Error("ValueError: " + String(prefix) + "cannot save invalid numeric_mode " + shown)
    var folded = py_call(py_call(mode.strip).lower)
    if String(folded) != "fast" and String(folded) != "identical":
        raise Error("ValueError: " + String(prefix) + "cannot save invalid numeric_mode " + _archive_builtin_repr(mode))
    return folded


def _schema_repr_shown(value: PythonObject) raises -> String:
    """repr(value) for a builtin scalar; `<type>` for anything whose repr
    would run Python code."""
    var b = builtin_types()
    var cls = py_type(value)
    if value is None or cls is b[].t_str or cls is b[].t_bool or cls is b[].t_int or cls is b[].t_float:
        return _archive_builtin_repr(value)
    return "<" + String(py_call(b[].t_type.__dict__["__name__"].__get__, cls)) + ">"


def _schema_classes(value: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    # The older "classes" schema spelling shares the admitted class-table
    # owner; it must not revive len/index/ABC callbacks on caller state.
    return _schema_class_table(value, PythonObject(None), PythonObject(None), context)


def _schema_valid_mode(mode: PythonObject) raises -> PythonObject:
    """`ForestProtocol._validated_mode`."""
    var b = native_loaded_module("builtins")
    if mode is None:
        return mode
    if not Bool(py=py_call(b.isinstance, mode, b.str)):
        raise Error("ValueError: numeric_mode must be fast, identical or None")
    var folded = py_call(b.str.lower, py_call(b.str.strip, mode))
    if String(py=folded) != "fast" and String(py=folded) != "identical":
        raise Error("ValueError: numeric_mode must be fast, identical or None")
    return folded


def _schema_forest_mode(fields: PythonObject, context: PythonObject) raises -> PythonObject:
    """`ForestProtocol._effective_mode`: the mode captured at fit, else the
    requested one, else the process default."""
    var requested = _schema_valid_mode(py_get(fields, "numeric_mode"))
    if requested is not None:
        # The fit captured the answered word (trees_public_forest_door
        # `_check_mode`); the save compares against the same answer. Once per
        # save, beside the two word builds `_schema_valid_mode` already makes.
        var requested_word = String(py=requested)
        answer_mode_object(requested, requested_word, MODE_FAMILY_FOREST)
    var captured = py_get(fields, "_fit_numeric_mode")
    if captured is not None:
        if py_type(captured) is not py_type(PythonObject("")):
            raise Error("TypeError: saved fitted mode requires an exact string")
        if requested is not None and not Bool(py=requested == captured):
            raise Error("ValueError: This forest was fitted with numeric_mode=" + _schema_repr_shown(captured)
                        + "; refit or use set_params before changing numeric_mode")
        return captured
    if requested is not None:
        return requested
    return context["backend_fields"]["_DEFAULT_MODE"]


def _schema_forest_engine(fields: PythonObject, context: PythonObject) raises -> String:
    """`ForestProtocol._prediction_engine`."""
    var b = native_loaded_module("builtins")
    var engine = py_get(fields, "inference_engine", PythonObject("sequential"))
    var valid = Bool(py=py_call(b.isinstance, engine, b.str))
    # str.__str__ (not str()) so a str subclass's own __str__ cannot change the text.
    var str_str = py_call(b.getattr, b.str, PythonObject("__str__"))
    var text = String(py=py_call(str_str, engine)) if valid else String("")
    if not valid or (text != "auto" and text != "sequential" and text != "parallel_groves"):
        raise Error("ValueError: inference_engine must be 'auto', 'sequential' or 'parallel_groves'")
    if text == "auto":
        return String("parallel_groves") if Bool(py=_schema_forest_mode(fields, context) == PythonObject("fast")) else String("sequential")
    return text
def _schema_label_kind(label: PythonObject, integral: PythonObject, real: PythonObject,
                       context: PythonObject) raises -> Int:
    # Exact admitted primitives only. The legacy integral/real metadata stays
    # in the schema ABI but its Python ABC __instancecheck__ never executes.
    var b = native_loaded_module("builtins")
    var cls = py_type(label)
    if cls is b.bool:
        return 0
    if cls is b.int:
        return 1
    if cls is b.float:
        return 2
    if cls is b.str:
        return 3
    var scalars = py_get(context, "scalar_types")
    if scalars is not None:
        for i in range(len(scalars)):  # driver-loop: import-connected native numeric scalar identities
            if cls is scalars[i]:
                var kind = String(label.dtype.kind)
                if kind == "b":
                    return 0
                if kind == "i" or kind == "u":
                    return 1
                if kind == "f":
                    return 2
                return 4
    # The caller has already refused Python subclasses/protocols. NumPy str_
    # is an admitted native Unicode subtype and retains its original meaning.
    if Bool(py=py_call(b.isinstance, label, b.str)):
        return 3
    return 4


def _schema_label_store(values: PythonObject, code: String, dtype: String, context: PythonObject) raises -> PythonObject:
    """`Array.from_list(values, dtype)` for a flat list of builtin numbers,
    with its refusal of a value the dtype cannot hold."""
    var store = _schema_label_from_list(values, code, dtype, context)
    return classical_wrap_array(store, Python.tuple(len(values)), dtype, "C", context)


def _schema_label_from_list(values: PythonObject, code: String, dtype: String, context: PythonObject) raises -> PythonObject:
    # Returned from inside try, not a PythonObject(None) reassigned inside it
    # (suspected wrong reference drop under Mojo 1.2.0, the
    # modular/modular#7546 family; runtime-fix-save-forest).
    try:
        return py_call(context["array_type"], code, values)
    except error:
        raise Error("TypeError: mojolearn: cannot build a " + dtype + " Array from these values: " + String(error))


def _schema_class_table(value: PythonObject, integral: PythonObject, real: PythonObject,
                    context: PythonObject) raises -> PythonObject:
    """`_labels.classes_member(value)`: int64 when every label is an integer
    (bools excluded) or every label is a bool, float64 when every label is a
    real number (bools excluded), the list of str when every label is a str."""
    var b = builtin_types()
    var source = classifier_label_list(value, context)
    classical_admit_value(source, context)
    var kind = py_type(source)
    var labels = py_call(b[].t_list, source) if kind is b[].t_list or kind is b[].t_tuple else _label_list(source, context)
    # Object buffers may contain caller objects: refuse before comparison,
    # numeric conversion or error formatting can invoke any of their hooks.
    classical_admit_value(labels, context)
    var count = len(labels)
    var integers = True
    var reals = True
    var bools = True
    var texts = True
    for i in range(count):  # driver-loop: over the distinct class labels' kinds
        var kind = _schema_label_kind(labels[i], integral, real, context)
        bools = bools and kind == 0
        integers = integers and kind == 1
        reals = reals and (kind == 1 or kind == 2)
        texts = texts and kind == 3
    var packed = Python.list()
    if integers or bools:
        for i in range(count):  # driver-loop: over the distinct class labels
            _ = py_call(packed.append, py_call(b[].t_int, labels[i]))
        return _schema_label_store(packed, "q", "<i8", context)
    if reals:
        for i in range(count):  # driver-loop: over the distinct class labels
            _ = py_call(packed.append, py_call(b[].t_float, labels[i]))
        return _schema_label_store(packed, "d", "<f8", context)
    if texts:
        # str.__str__ gives the exact str of a str subclass without its hooks.
        var exact = b[].t_str.__dict__["__str__"]
        for i in range(count):  # driver-loop: over the distinct class labels
            _ = py_call(packed.append, py_call(exact, labels[i]))
        return packed
    raise Error("ValueError: mojolearn: classes_ holds labels no model file can carry")


def _schema_kernel_layouts(table: PythonObject) raises:
    # Validate every import-connected layout before node capture or keyed lookup.
    var b = builtin_types()
    if py_type(table) is not b[].t_dict:
        raise Error("TypeError: saved kernel layouts require native dictionary/list storage")
    var captured = gp_mapping_snapshot[False](table)
    for i in range(len(captured.keys)):  # driver-loop: all key identities before dictionary lookup can compare one
        if py_type(captured.keys[i]) is not b[].t_type:
            raise Error("TypeError: saved kernel layout keys require native classes")
    for i in range(len(captured.keys)):  # driver-loop: fixed layout words before shared GP node capture
        var layout = table[captured.keys[i]]
        if py_type(layout) is not b[].t_tuple or len(layout) == 0 or py_type(layout[0]) is not b[].t_str:
            raise Error("TypeError: saved kernel layouts require exact tuples and native names")
        var how = String(layout[0])
        if how == "leaf":
            if len(layout) != 4 or py_type(layout[1]) is not b[].t_int:
                raise Error("TypeError: saved leaf layouts require native integer kinds")
            for j in range(2, 4):  # small-loop(leaf parameter and length-scale field names)
                if layout[j] is not None and py_type(layout[j]) is not b[].t_str:
                    raise Error("TypeError: saved kernel fields require native names")
        elif how == "pair" or how == "nodes":
            if len(layout) != (4 if how == "pair" else 2):
                raise Error("TypeError: saved kernel layout has an invalid field count")
            for j in range(1, len(layout)):  # small-loop(pair or saved-node field names)
                if py_type(layout[j]) is not b[].t_str:
                    raise Error("TypeError: saved kernel fields require native names")
        else:
            raise Error("RuntimeError: unknown saved kernel layout")


def _schema_kernel_nodes(kernel: PythonObject, table: PythonObject, nodes: PythonObject) raises:
    # Archive destination admission retains its position before layout admission.
    var b = builtin_types()
    if py_type(table) is not b[].t_dict or py_type(nodes) is not b[].t_list:
        raise Error("TypeError: saved kernel layouts require native dictionary/list storage")
    _schema_kernel_layouts(table)
    var captured = gp_kernel_nodes(kernel, table)
    _ = py_call(nodes.extend, captured)


def _schema_kernel_snapshot(kernel: PythonObject, table: PythonObject, context: PythonObject) raises -> PythonObject:
    # One capture per step (lane p5-cpu-route-relabel-and-dead-code, 2026-11-09):
    # the per-save capture cache needed a whole copy of the shared context on
    # every save to hold it; a kernel's postfix nodes are a handful, and the
    # kernel and kernel_ls steps of one save read the same unchanged graph.
    var nodes = Python.list()
    _schema_kernel_nodes(kernel, table, nodes)
    return nodes


def _schema_kernel(model_fields: PythonObject, step: PythonObject, values: PythonObject, name: String,
                   context: PythonObject) raises:
    """The four kernel members of a "kernel" step, as `_kernel_arrays` and
    GaussianProcessRegressor.save packed them with Array.from_list."""
    var b = builtin_types()
    var nodes = _schema_kernel_snapshot(_schema_value(model_fields, step[1], name), step[2], context)
    var dtype = String(step[3])
    var code = _store_code(dtype)
    var kinds = Python.list()
    var params = Python.list()
    var lengths = Python.list()
    var scales = Python.list()
    for i in range(len(nodes)):  # driver-loop: over the kernel's postfix nodes
        var node = nodes[i]
        _ = py_call(kinds.append, py_call(b[].t_int, node[0]))
        _ = py_call(params.append, py_call(b[].t_float, node[1]))
        _ = py_call(lengths.append, len(node[2]))
        for j in range(len(node[2])):  # driver-loop: over one node's length scales
            _ = py_call(scales.append, py_call(b[].t_float, node[2][j]))
    if len(scales) == 0:
        _ = py_call(scales.append, PythonObject(Float64(1.0)))
    py_setitem(values, step[4], _schema_label_store(kinds, "i", "<i4", context))
    py_setitem(values, step[5], _schema_label_store(params, code, dtype, context))
    py_setitem(values, step[6], _schema_label_store(lengths, "i", "<i4", context))
    py_setitem(values, step[7], _schema_label_store(scales, code, dtype, context))


def _schema_elements(fields: PythonObject, field: PythonObject, attr: PythonObject,
                     name: String) raises -> PythonObject:
    """`attr` of every element of the list field `field`, from each
    element's instance dictionary."""
    var b = builtin_types()
    var items = py_call(b[].t_list, _schema_value(fields, field, name))
    var result = Python.list()
    for i in range(len(items)):  # driver-loop: over a fitted model's sub-model list
        var own = py_fields(items[i])
        _ = py_call(result.append, _schema_field(own, attr, String(py_type(items[i]).__name__)))
    return result


def _schema_stack(fields: PythonObject, step: PythonObject, name: String,
                  context: PythonObject) raises -> PythonObject:
    """`_gpc_impl._stacked`: the elements' storage bytes joined and read as
    one C-order (count, width) array of `dtype`."""
    var b = builtin_types()
    var parts = _schema_elements(fields, step[2], step[3], name)
    var dtype = String(step[4])
    var width = _schema_whole(fields, step[5], name, context)
    var joined = py_call(b[].t_bytearray)
    for i in range(len(parts)):  # driver-loop: over a fitted model's sub-model list
        var part = parts[i]
        if classical_is_array(part, context):
            var view = py_call(context["array_fields"]["_mv"], part, context["array_class"])
            _ = py_call(joined.extend, py_call(view.cast, "B"))
        else:
            _ = py_call(joined.extend, _schema_bytes(part, context)[1])
    var store = py_call(context["array_type"], _store_code(dtype))
    var shape = Python.tuple(len(parts), width)
    var need = len(parts) * width * Int(py=store.itemsize)
    if len(joined) != need:
        raise Error("ValueError: mojolearn: " + String(len(joined)) + " bytes do not fill shape "
                    + _archive_builtin_repr(shape) + " of " + dtype + " (" + String(need) + " bytes)")
    _ = py_call(store.frombytes, joined)
    return classical_wrap_array(store, shape, dtype, "C", context)


def _schema_each(fields: PythonObject, step: PythonObject, name: String,
                 context: PythonObject) raises -> PythonObject:
    """`Array.from_list([int|float(e.attr) for e in field], dtype)`."""
    var b = builtin_types()
    var parts = _schema_elements(fields, step[2], step[3], name)
    var dtype = String(step[4])
    var packed = Python.list()
    for i in range(len(parts)):  # driver-loop: over a fitted model's sub-model list
        _ = py_call(packed.append, py_call(b[].t_float if dtype == "<f8" else b[].t_int, parts[i]))
    return _schema_label_store(packed, _store_code(dtype), dtype, context)


def _schema_flatten(fields: PythonObject, step: PythonObject, values: PythonObject, name: String,
                    context: PythonObject) raises:
    """A "flatten" step: `[int(c) for cl in field for c in cl]` and
    `[len(cl) for cl in field]`."""
    var b = builtin_types()
    var dtype = String(step[3])
    var elements = _schema_list(_schema_value(fields, step[4], name), _schema_label(step[4]))
    var packed = Python.list()
    var counts = Python.list()
    for e in range(len(elements)):  # driver-loop: over a fitted model's per-output class lists
        var element = elements[e]
        var labels = element
        if py_type(element) is not b[].t_list and py_type(element) is not b[].t_tuple:
            var parts = _schema_bytes(element, context)
            var store = py_call(context["array_type"], _store_code(parts[0]))
            _ = py_call(store.frombytes, parts[1])
            labels = py_call(b[].t_list, store)
        for i in range(len(labels)):  # driver-loop: over one output's class labels
            _ = py_call(packed.append, py_call(b[].t_float if dtype == "<f8" else b[].t_int, labels[i]))
        _ = py_call(counts.append, PythonObject(len(labels)))
    py_setitem(values, step[1], _schema_packed(packed, dtype, context))
    py_setitem(values, step[2], _schema_packed(counts, "<i8", context))


def _schema_device_array(fields: PythonObject, step: PythonObject, name: String,
                         context: PythonObject) raises -> PythonObject:
    """A "device_array" step's array (see the step table above)."""
    var b = native_loaded_module("builtins")
    if _schema_has(fields, step[2]):
        return _schema_value(fields, step[2], name)
    var held = py_get(fields, "_resident")
    if held is not None and py_type(held) is lookup_py_type_object[MemberHeldOwner]():
        # THE IVF STATE (lane IVF, wave 6; bindings/ivf_held_door.mojo): IVFIndex's device index is a neighbors
        # member state; its list vectors are exported through it (the same IVF_OP_INDEX_EXPORT body the
        # image's `ivf_flat_index_export` ran through the archive export table), GIL HELD as before, into the
        # file's array; the estimator is unchanged.
        var ivf_rows = _schema_whole(fields, step[5][0], name, context)
        var ivf_cols = _schema_whole(fields, step[5][1], name, context)
        var ivf_dtype = String(step[6])
        var ivf_store = py_call(context["array_type"], _store_code(ivf_dtype))
        _ = py_call(ivf_store.frombytes, py_call(context["archive_bytes_type"],
                                                 ivf_rows * ivf_cols * Int(py=ivf_store.itemsize)))
        ivf_held_export(held, Int(py=py_call(ivf_store.buffer_info)[0]), ivf_rows, ivf_cols)
        _ = held  # the owner keeps the state alive through the copy above
        return classical_wrap_array(ivf_store, Python.tuple(ivf_rows, ivf_cols), ivf_dtype, "C", context)
    if held is None or py_type(held) is not b.tuple or len(held) != 3:
        _schema_fail(step[7], step[8], name)
    var dims = Python.list()
    var count = 1
    for i in range(len(step[5])):  # driver-loop: over the fixed dimension items of one saved shape
        var dim = _schema_whole(fields, step[5][i], name, context)
        _ = py_call(dims.append, dim)
        count *= dim
    var dtype = String(step[6])
    var store = py_call(context["array_type"], _store_code(dtype))
    var width = Int(py=store.itemsize)
    _ = py_call(store.frombytes, py_call(context["archive_bytes_type"], count * width))
    var export = py_call(b.getattr, held[2], step[4], PythonObject(None))
    if export is None or py_type(export) is not py_type(b.len):
        raise Error("TypeError: mojolearn " + name + ": the resident index has no compiled " + String(step[4]))
    # UNPACK: the image that minted the handle is the compiled entry's module;
    # its (tier, vendor) key was recorded at load
    # (python/mojolearn/_native_table_key.py). The copy runs through that
    # image's archive export table (core/archive_entry_table.mojo), not its
    # Python door.
    var family = archive_export_family(String(step[4]))
    var key = py_get(context["native_table_keys"], export.__self__)
    if family < 0 or key is None:
        raise Error("TypeError: mojolearn " + name + ": the resident index has no native export " + String(step[4]))
    var export_entry = archive_ref(family, ParallelEntryKey(Int(py=key[0]), Int(py=key[1])))
    var handle = Int(py=held[1])
    var dst = Int(py=py_call(store.buffer_info)[0])
    # GIL HELD (lane fx-small, 2026-11-21): the export reads the image's
    # resident registry (x_ann/resident.mojo ANN_REGISTRY, ivf/resident.mojo
    # IVF_FLAT_REGISTRY), an unlocked dictionary that every other reader and
    # writer (prepare, register, search, release) touches with the GIL held;
    # releasing it here let a concurrent release pop the entry mid-copy.
    _ = archive_resident_export(export_entry, handle, dst, count)
    _ = held  # keep the resident index's owner alive through the native copy above
    return classical_wrap_array(store, py_call(b.tuple, dims), dtype, "C", context)


def _schema_run(model: PythonObject, fields: PythonObject, steps: PythonObject, values: PythonObject,
                name: String, context: PythonObject) raises:
    var b = builtin_types()
    for k in range(len(steps)):  # driver-loop: over the fixed save steps of one class
        var step = steps[k]
        var kind = String(step[0])
        if kind == "need":
            if not _schema_has(fields, step[1]):
                # the refusal's own path (audit-8, 2026-11-28): a six-word step names a marker field whose
                # presence gives the true reason (UMAP fitted from a graph without X); a save that passes, and
                # every four-word step, tests nothing more
                if len(step) == 6 and _schema_has(fields, step[4]):
                    _schema_fail(step[2], step[5], name)
                _schema_fail(step[2], step[3], name)
        elif kind == "need_set":
            if not _schema_has(fields, step[1]) or _schema_value(fields, step[1], name) is None:
                # lane chem-graph-2: the six-word form, as `need` above: the marker is read only on this refusal
                # path, so a save that passes tests nothing more
                if len(step) == 6 and _schema_has(fields, step[4]) and _schema_value(fields, step[4], name) is not None:
                    _schema_fail(step[2], step[5], name)
                _schema_fail(step[2], step[3], name)
        elif kind == "need_true":
            if not _schema_has(fields, step[1]) or not _schema_truth(_schema_value(fields, step[1], name), context):
                _schema_fail(step[2], step[3], name)
        elif kind == "need_str":
            if not _schema_has(fields, step[1]) or py_type(_schema_value(fields, step[1], name)) is not b[].t_str:
                _schema_fail(step[2], step[3], name)
        elif kind == "refuse_set":
            if _schema_has(fields, step[1]) and _schema_value(fields, step[1], name) is not None:
                _schema_fail(step[2], step[3], name)
        elif kind == "refuse_in":
            if _schema_has(fields, step[1]) and py_contains(step[2], _schema_hash_scalar(_schema_value(fields, step[1], name), context)):
                _schema_fail(step[3], step[4], name)
        elif kind == "need_eq":
            if not _schema_equal(_schema_value(fields, step[1], name), step[2], context):
                _schema_fail(step[3], _schema_shown(fields, step[4], step[5], name), name)
        elif kind == "need_in":
            if not py_contains(step[2], _schema_hash_scalar(_schema_value(fields, step[1], name), context)):
                _schema_fail(step[3], _schema_shown(fields, step[4], step[5], name), name)
        elif kind == "choice":
            _schema_choice(fields, step, name, context)
        elif kind == "check_array":
            var value = _schema_value(fields, step[1], name)
            var parts = _schema_bytes(value, context)
            var want = Python.list()
            for j in range(len(step[3])):  # driver-loop: over the fixed dimensions of one saved array check
                _ = py_call(want.append, _schema_whole(fields, step[3][j], name, context))
            var wanted = py_call(b[].t_tuple, want)
            var got = py_call(b[].t_tuple, value.shape)
            if parts[0] != String(step[2]) or not Bool(py=got == wanted):
                var text = String(step[5]).replace("{want}", _archive_builtin_repr(wanted))
                text = text.replace("{dtype}", parts[0]).replace("{shape}", _archive_builtin_repr(got))
                _schema_fail(step[4], PythonObject(text), name)
        elif kind == "iforest_fitted":
            # IsolationForest.save on an unfitted estimator: it holds neither
            # a training matrix nor a saved forest. `step`: (kind, refusal
            # class, refusal text).
            if not _schema_has(fields, PythonObject("_x")) and not _schema_has(fields, PythonObject("_if_forest")):
                _schema_fail(step[1], step[2], name)
        elif kind == "iforest_forest":
            # IsolationForest.save (lane fix-iforest-save-device-forest,
            # format mojolearn-iforest-2): the fitted forest itself, read
            # from the resident forest the scores use (the device's node
            # arrays, or the CPU column's oracle trees), in place of the
            # training matrix, which a resident fit borrows from the caller.
            # The export resolves the knobs of an instance assembled without
            # fit or load (`_validate_params()`, the former `iforest_knobs`
            # step) through the tree owner's tables, connected with the
            # schema as `iforest_trees_context`. It runs before the `ints`
            # and `reals` steps, which read the resolved knobs.
            var forest = iforest_export_forest(model, context["host_archive_context"]["iforest_trees_context"])
            var members = Python.tuple("tree_offsets", "node_feature", "node_threshold", "node_left", "node_right")
            for j in range(5):  # driver-loop: over the five fixed forest members
                py_setitem(values, members[j], forest[j])
        elif kind == "format":
            py_setitem(values, step[1], step[2])
        elif kind == "estimator":
            py_setitem(values, step[1], PythonObject(name))
        elif kind == "mode":
            py_setitem(values, step[1], _schema_mode(fields, step[2], context))
        elif kind == "str":
            py_setitem(values, step[1], _schema_text_member(_schema_value(fields, step[2], name), False))
        elif kind == "lower":
            py_setitem(values, step[1], _schema_text_member(_schema_value(fields, step[2], name), True))
        elif kind == "init_name":
            var value = _schema_value(fields, step[2], name)
            py_setitem(values, step[1], value if py_type(value) is b[].t_str else step[3])
        elif kind == "array":
            py_setitem(values, step[1], _schema_value(fields, step[2], name))
        elif kind == "flat":
            var parts = _schema_bytes(_schema_value(fields, step[2], name), context)
            var width = Int(py=py_call(context["array_type"], _store_code(parts[0])).itemsize)
            py_setitem(values, step[1], _schema_copy(parts[1], parts[0], 0, len(parts[1]) // width, context))
        elif kind == "head":
            var parts = _schema_bytes(_schema_value(fields, step[2], name), context)
            var width = Int(py=py_call(context["array_type"], _store_code(parts[0])).itemsize)
            var total = len(parts[1]) // width
            var count = max(_schema_whole(fields, Python.tuple("int", step[3]), name, context), 1)
            py_setitem(values, step[1], _schema_copy(parts[1], parts[0], 0, min(count, total), context))
        elif kind == "reshape":
            var parts = _schema_bytes(_schema_value(fields, step[2], name), context)
            var width = Int(py=py_call(context["array_type"], _store_code(parts[0])).itemsize)
            var total = len(parts[1]) // width
            var dims = Python.list()
            var count = 1
            for i in range(len(step[3])):  # driver-loop: over the fixed dimension items of one saved shape
                var dim = _schema_whole(fields, step[3][i], name, context)
                _ = py_call(dims.append, dim)
                count *= dim
            var shape = py_call(b[].t_tuple, dims)
            if count != total:
                raise Error("ValueError: mojolearn: cannot reshape size " + String(total) + " into " + _archive_builtin_repr(shape))
            py_setitem(values, step[1], _schema_shaped(parts[1], parts[0], shape, context))
        elif kind == "i8" or kind == "i4" or kind == "f8" or kind == "f4":
            var dtype = String("<") + kind
            py_setitem(values, step[1], _schema_vector(fields, dtype, step[2], name, context))
        elif kind == "classes":
            if _schema_has(fields, step[2]):
                py_setitem(values, step[1], _schema_classes(_schema_value(fields, step[2], name), name, context))
        elif kind == "utf8":
            var text = _schema_text_member(_schema_value(fields, step[2], name), False)
            var raw = py_call(b[].t_str.encode, text, "utf-8")
            py_setitem(values, step[1], _schema_copy(raw, "<u1", 0, len(raw), context))
        elif kind == "forest_engine":
            if _schema_forest_engine(fields, context) == "parallel_groves":
                py_setitem(values, "format", PythonObject(String(step[1]) + "-parallel-groves-1"))
                py_setitem(values, "numeric_mode", _schema_forest_mode(fields, context))
        elif kind == "class_table":
            py_setitem(values, step[1], _schema_class_table(_schema_value(fields, step[2], name), step[3], step[4], context))
        elif kind == "kernel":
            _schema_kernel(fields, step, values, name, context)
        elif kind == "stack":
            py_setitem(values, step[1], _schema_stack(fields, step, name, context))
        elif kind == "each":
            py_setitem(values, step[1], _schema_each(fields, step, name, context))
        elif kind == "when":
            if _schema_has(fields, step[1]) and _schema_equal(_schema_value(fields, step[1], name), step[2], context):
                _schema_run(model, fields, step[3], values, name, context)
        elif kind == "when_set":
            if _schema_has(fields, step[1]) and _schema_value(fields, step[1], name) is not None:
                _schema_run(model, fields, step[2], values, name, context)
        elif kind == "unless":
            if _schema_has(fields, step[1]) and not _schema_equal(_schema_value(fields, step[1], name), step[2], context):
                _schema_run(model, fields, step[3], values, name, context)
        elif kind == "when_in":
            if _schema_has(fields, step[1]) and py_contains(step[2], _schema_hash_scalar(_schema_value(fields, step[1], name), context)):
                _schema_run(model, fields, step[3], values, name, context)
        elif kind == "when_none":
            if not _schema_has(fields, step[1]) or _schema_value(fields, step[1], name) is None:
                _schema_run(model, fields, step[2], values, name, context)
        elif kind == "rows":
            py_setitem(values, step[1], _schema_rows(fields, String(step[2]), step[3], step[4], name, context))
        elif kind == "flatten":
            _schema_flatten(fields, step, values, name, context)
        elif kind == "need_either":
            if not _schema_has(fields, step[1]) and not _schema_has(fields, step[2]):
                _schema_fail(step[3], step[4], name)
        elif kind == "device_array":
            py_setitem(values, step[1], _schema_device_array(fields, step, name, context))
        elif kind == "concat":
            py_setitem(values, step[1], _schema_concat(fields, String(step[2]), step[3], step[4], name, context))
        else:
            raise Error("RuntimeError: unknown save step " + kind)


def _schema_gp_state(fields: PythonObject, steps: PythonObject, context: PythonObject) raises:
    # Only GP schemas contain a kernel step. Check precisely their consumed
    # scalar/buffer owners before schema casts or binary-state traversal.
    var gaussian = False
    for i in range(len(steps)):  # driver-loop: fixed save-schema operation metadata
        gaussian = gaussian or String(steps[i][0]) == "kernel"
    if not gaussian:
        return
    _gp_scalar_fields(fields, Python.tuple("numeric_mode", "n_features_in_", "info_", "normalize_y_", "_alpha", "_y_train_mean", "_y_train_std", "log_marginal_likelihood_value_", "_max_iter_predict", "n_classes_"), context)
    _gp_array_fields(fields, Python.tuple("X_train_", "L_", "alpha_"), context)
    if py_contains(fields, "estimators_"):
        var family = py_fields(native_loaded_module("mojolearn._native_family_bridge"))["_CONTEXT"]
        _gp_admit_binary_class(family)
        var fits = _schema_list(fields["estimators_"], "estimators_")
        for i in range(len(fits)):  # driver-loop: one passive stored Laplace state per class
            if py_type(fits[i]) is not family["family_gp_binary_laplace"]:
                raise Error("TypeError: GP archives require native-connected binary state")
            var own = _fields(fits[i])
            _gp_array_fields(own, Python.tuple("y_train_", "L_", "pi_", "W_sr_"), context)
            _gp_scalar_fields(own, Python.tuple("log_marginal_likelihood_value_", "n_iter_", "nb_"), context)


def _cholesky_archive_field(values: List[PythonObject], present: List[Bool], names: List[String],
                            index: Int, owner_name: String) raises -> PythonObject:
    if not present[index]:
        raise Error("AttributeError: '" + owner_name + "' object has no attribute '" + names[index] + "'")
    return values[index]


def _cholesky_archive_mode(var mode: PythonObject, context: PythonObject) raises -> String:
    host_inference_scalar(mode, context, True)
    if mode is None or not Bool(py=mode):
        mode = context["backend_fields"]["_DEFAULT_MODE"]
    var failure = String("ValueError: mojolearn Cholesky: cannot save invalid numeric_mode ")
    if py_type(mode) is not py_type(PythonObject("")):
        raise Error(failure + _schema_repr_shown(mode))
    try:
        return linear_mode_name(String(mode))
    except:
        raise Error(failure + _archive_builtin_repr(mode))


def _cholesky_archive_save(model: PythonObject, fields: PythonObject, path: PythonObject,
                           context: PythonObject) raises -> PythonObject:
    _schema_dictionary(fields)
    var name = _archive_class_name_unpack(py_type(model))
    var names: List[String] = ["L_", "numeric_mode", "n_", "info_", "nb_", "_logdet", "jitter_", "jitter"]
    var values = List[PythonObject]()
    var present = List[Bool]()
    for field in names:  # unpack: snapshot fixed public owner pins before conversions can release the GIL
        present.append(py_contains(fields, PythonObject(field)))
        values.append(py_get(fields, PythonObject(field)))
    if not present[0]:
        raise Error("RuntimeError: mojolearn Cholesky: call fit before save")
    var state = NativeCholeskyArchiveSaved()
    state.mode = _cholesky_archive_mode(values[1], context)
    var pins = List[PythonObject]()
    var factor = _archive_unpack_member("L", values[0], context, pins)
    state.n = _schema_int(_cholesky_archive_field(values, present, names, 2, name), "n_", context)
    # Keep the original public shape (including rank zero). Buffer admission
    # may use a rank-one descriptor for scalar serialization, but validation
    # must still report the public field's own shape without copying its data.
    var shape = native_shape_unpack(values[0].shape)
    native_cholesky_save_factor(factor.dtype, shape, state.n)
    state.info = _schema_int(_cholesky_archive_field(values, present, names, 3, name), "info_", context)
    state.nb = _schema_int(_cholesky_archive_field(values, present, names, 4, name), "nb_", context)
    state.logdet = _schema_float(_cholesky_archive_field(values, present, names, 5, name), context)
    state.jitter = _schema_float(_cholesky_archive_field(values, present, names, 6, name), context)
    var jitter = _cholesky_archive_field(values, present, names, 7, name)
    if jitter is not None:
        state.jitter_parameter = _schema_float(jitter, context)
    var result = cholesky_archive_write(path, factor^, state, pins, context)
    _ = values
    return result


# ---- typed save (lane SAVE, wave 6): UNPACK here, the format in core/native_archive_writer.mojo ----
# A class registered with `native=<word>` (python/mojolearn/_native_archive_bridge.py `register`) saves through
# its format's core writer: this adapter reads the fields with the interpreter's own leaf helpers in the
# schema's step order (the same refusals, words and order; no shallow copy of the instance dict, which only the
# interpreter's derived `choice` fields needed), opens the file after every refusal as `classical_archive_write`
# did, unpacks the members whose bytes are the caller's objects in member-name order (the old unpack order) and
# makes ONE core call. The step tuple stays registered: `digest_` runs it (bindings/fitted_digest_door.mojo).


def _schema_owner(cls: PythonObject, table: PythonObject) raises -> PythonObject:
    """The class of `cls`'s ancestry whose entry `archive_schema_lookup` takes
    (the first one `table` holds), or None: the same walk, the same tests."""
    var b = builtin_types()
    var mro = py_call(b[].t_type.__dict__["__mro__"].__get__, cls)
    for i in range(len(mro)):  # driver-loop: over the saving class's ancestry metadata
        if py_contains(table, mro[i]):
            return mro[i]
    return PythonObject(None)


def _typed_begin(path: PythonObject, context: PythonObject) raises -> PythonObject:
    """(file, methods, close): `classical_archive_write`'s opening, made after
    every field refusal and before any member unpack, as before."""
    var opened = _archive_open(path, context)
    var methods = _archive_methods(opened[0], context)
    return Python.tuple(opened[0], methods, opened[1])


def _typed_end(io: PythonObject) raises:
    """`classical_archive_write`'s `finally`: close a file the save opened."""
    if Bool(py=io[2]):
        _ = _archive_file_call(py_item(io[1], classical_keys()[].k_close), io[0])


def _typed_fitted(fields: PythonObject, field: String, name: String) raises:
    """`_native_archive_bridge.fitted(field)`: the `need` step's default
    refusal."""
    if not _schema_has(fields, PythonObject(field)):
        _schema_fail(PythonObject("RuntimeError"), PythonObject("this estimator is not fitted yet"), name)


def _typed_int(fields: PythonObject, field: String, name: String, context: PythonObject) raises -> Int:
    """An `("int", field)` item (`_schema_whole`)."""
    return _schema_int(_schema_value(fields, PythonObject(field), name), field, context)


def _typed_bool(fields: PythonObject, field: String, name: String, context: PythonObject) raises -> Bool:
    """A `("bool", field)` item (`_schema_whole`: 1 or 0)."""
    return _schema_truth(_schema_value(fields, PythonObject(field), name), context)


def _typed_float(fields: PythonObject, field: String, name: String, context: PythonObject) raises -> Float64:
    """A `("float", field)` item (`_schema_real`)."""
    return _schema_float(_schema_value(fields, PythonObject(field), name), context)


def _typed_mode(fields: PythonObject, context: PythonObject) raises -> Bool:
    """The `head()` mode step (prefix "mojolearn: "): True for fast, False for
    identical (`_schema_mode` admits no other word)."""
    return String(py=_schema_mode(fields, PythonObject("mojolearn: "), context)) == "fast"


def _typed_save_cd(fields: PythonObject, path: PythonObject, name: String,
                   context: PythonObject) raises -> PythonObject:
    """ElasticNet / Lasso (`_CD_SCHEMA`, python/mojolearn/_solver_impl.py):
    fitted(coef_), head, coef, intercept, hyper, meta."""
    _typed_fitted(fields, "coef_", name)
    var fast = _typed_mode(fields, context)
    var coef = _schema_value(fields, PythonObject("coef_"), name)
    var intercept = _typed_float(fields, "intercept_", name, context)
    var alpha = _typed_float(fields, "alpha", name, context)
    var l1_ratio = _typed_float(fields, "l1_ratio", name, context)
    var tol = _typed_float(fields, "tol", name, context)
    var features = _typed_int(fields, "n_features_in_", name, context)
    var fit_intercept = _typed_bool(fields, "fit_intercept", name, context)
    var max_iter = _typed_int(fields, "max_iter", name, context)
    var n_iter = _typed_int(fields, "n_iter_", name, context)
    var io = _typed_begin(path, context)
    var pins = List[PythonObject]()
    var members = List[NativeArchiveMember]()
    try:
        var admitted = List[NativeArchiveMember]()
        admitted.append(_archive_unpack_member("coef", coef, context, pins))
        members = native_archive_cd_members(admitted^, name, fast, intercept, alpha, l1_ratio, tol,
                                            features, fit_intercept, max_iter, n_iter)
        _archive_pack_members(io[0], io[1], members)
    finally:
        _typed_end(io)
        _ = pins
        _ = members
    return path


def _typed_save_forest(fields: PythonObject, path: PythonObject, name: String, context: PythonObject,
                       tree: Bool, extra: Bool) raises -> PythonObject:
    """RandomForest* (`_SAVE_SCHEMA`, python/mojolearn/randomforest.py),
    DecisionTree* (`tree`: `_TREE_SAVE_SCHEMA`'s `refuse_set _random_inner`
    step first, python/mojolearn/_trees_decision_tree.py) and ExtraTrees*
    (`extra`: meta of six words, python/mojolearn/extratrees.py): fitted
    (_offsets), the five model arrays, meta, classes when held, then the
    `forest_engine` step (the groves tag and the effective mode)."""
    if tree:
        var inner = PythonObject("_random_inner")
        if _schema_has(fields, inner) and _schema_value(fields, inner, name) is not None:
            _schema_fail(PythonObject("NotImplementedError"),
                         PythonObject("a splitter='random' tree saves through ExtraTrees; not carried yet"), name)
    _typed_fitted(fields, "_offsets", name)
    var offsets = _schema_value(fields, PythonObject("_offsets"), name)
    var colid = _schema_value(fields, PythonObject("_colid"), name)
    var quesval = _schema_value(fields, PythonObject("_quesval"), name)
    var left = _schema_value(fields, PythonObject("_left_child"), name)
    var leaves = _schema_value(fields, PythonObject("_leaves"), name)
    var meta = List[Int]()
    meta.append(_typed_int(fields, "n_features_in_", name, context))
    meta.append(_typed_int(fields, "_n_trees", name, context))
    meta.append(_typed_int(fields, "_num_outputs", name, context))
    if extra:
        meta.append(1 if _typed_bool(fields, "depth_cap_bound_", name, context) else 0)
        meta.append(_typed_int(fields, "max_depth_resolved_", name, context))
        meta.append(_typed_int(fields, "max_features_", name, context))
    # Optional, not a PythonObject(None) reassigned (the modular/modular#7546 pattern).
    var classes = Optional[PythonObject]()
    if _schema_has(fields, PythonObject("classes_")):
        classes = Optional[PythonObject](_schema_classes(_schema_value(fields, PythonObject("classes_"), name),
                                                         name, context))
    var groves = _schema_forest_engine(fields, context) == "parallel_groves"
    var mode = Optional[PythonObject]()
    if groves:
        mode = Optional[PythonObject](_schema_forest_mode(fields, context))
    var io = _typed_begin(path, context)
    var pins = List[PythonObject]()
    var members = List[NativeArchiveMember]()
    try:
        var admitted = List[NativeArchiveMember]()
        if classes:
            admitted.append(_archive_unpack_member("classes", classes.value(), context, pins))
        admitted.append(_archive_unpack_member("colid", colid, context, pins))
        admitted.append(_archive_unpack_member("leaves", leaves, context, pins))
        admitted.append(_archive_unpack_member("left_child", left, context, pins))
        if mode:
            admitted.append(_archive_unpack_member("numeric_mode", mode.value(), context, pins))
        admitted.append(_archive_unpack_member("offsets", offsets, context, pins))
        admitted.append(_archive_unpack_member("quesval", quesval, context, pins))
        members = native_archive_forest_members(admitted^, name, extra, groves, meta)
        _archive_pack_members(io[0], io[1], members)
    finally:
        _typed_end(io)
        _ = pins
        _ = members
    return path


def _typed_text(fields: PythonObject, field: String, name: String, lower: Bool) raises -> PythonObject:
    """A `str` (`lower`: `lower`) step's value (`_schema_text_member`)."""
    return _schema_text_member(_schema_value(fields, PythonObject(field), name), lower)


def _typed_field(fields: PythonObject, field: String, name: String) raises -> PythonObject:
    """An `array` step's value: the field as held (`_schema_value`)."""
    return _schema_value(fields, PythonObject(field), name)


def _typed_admit(names: List[String], values: List[PythonObject], context: PythonObject,
                 mut pins: List[PythonObject]) raises -> List[NativeArchiveMember]:
    """The caller-object members, unpacked in the order given (member-name
    order, as `classical_archive_write` unpacked them), after the open."""
    var admitted = List[NativeArchiveMember]()
    for i in range(len(names)):  # driver-loop: over a format's fixed caller-object members
        admitted.append(_archive_unpack_member(names[i], values[i], context, pins))
    return admitted^


def _typed_save_decomposition(fields: PythonObject, path: PythonObject, name: String, context: PythonObject,
                              pca: Bool) raises -> PythonObject:
    """PCA (python/mojolearn/decomposition.py: fitted(components_), head,
    svd_solver, components, mean, singular_values, explained_variance,
    explained_variance_ratio, noise_variance, meta) and TruncatedSVD
    (fitted(components_), head, algorithm, components, singular_values,
    meta)."""
    _typed_fitted(fields, "components_", name)
    var fast = _typed_mode(fields, context)
    var names = List[String]()
    var values = List[PythonObject]()
    var noise = Float64(0)
    var meta = List[Int]()
    if pca:
        var solver = _typed_text(fields, "svd_solver", name, False)
        var components = _typed_field(fields, "components_", name)
        var mean = _typed_field(fields, "mean_", name)
        var singular = _typed_field(fields, "singular_values_", name)
        var variance = _typed_field(fields, "explained_variance_", name)
        var ratio = _typed_field(fields, "explained_variance_ratio_", name)
        noise = _typed_float(fields, "noise_variance_", name, context)
        meta.append(_typed_int(fields, "n_components_", name, context))
        meta.append(_typed_int(fields, "n_features_in_", name, context))
        meta.append(_typed_int(fields, "n_samples_", name, context))
        meta.append(1 if _typed_bool(fields, "whiten", name, context) else 0)
        names = ["components", "explained_variance", "explained_variance_ratio", "mean", "singular_values",
                 "svd_solver"]
        values = [components, variance, ratio, mean, singular, solver]
    else:
        var algorithm = _typed_text(fields, "algorithm", name, False)
        var components = _typed_field(fields, "components_", name)
        var singular = _typed_field(fields, "singular_values_", name)
        meta.append(_typed_int(fields, "n_components_", name, context))
        meta.append(_typed_int(fields, "n_features_in_", name, context))
        names = ["algorithm", "components", "singular_values"]
        values = [algorithm, components, singular]
    var io = _typed_begin(path, context)
    var pins = List[PythonObject]()
    var members = List[NativeArchiveMember]()
    try:
        var admitted = _typed_admit(names, values, context, pins)
        if pca:
            members = native_archive_pca_members(admitted^, name, fast, noise, meta)
        else:
            members = native_archive_tsvd_members(admitted^, name, fast, meta)
        _archive_pack_members(io[0], io[1], members)
    finally:
        _typed_end(io)
        _ = pins
        _ = members
        _ = values
    return path


def _typed_flat(fields: PythonObject, field: String, name: String, context: PythonObject) raises -> PythonObject:
    """A `flat` step's value, as the interpreter made it: the field's C-order
    bytes in a new 1-D Array of its dtype (kept here, with its copy, so the
    dtype admission of `_store_code` refuses what it refused)."""
    var parts = _schema_bytes(_schema_value(fields, PythonObject(field), name), context)
    var width = Int(py=py_call(context["array_type"], _store_code(parts[0])).itemsize)
    return _schema_copy(parts[1], parts[0], 0, len(parts[1]) // width, context)


def _typed_dim(fields: PythonObject, field: String, axis: Int, name: String, context: PythonObject) raises -> Int:
    """A `("dim", field, axis)` item (`_schema_whole`)."""
    var shape = _schema_shape(_schema_value(fields, PythonObject(field), name), context)
    return shape[axis]


def _typed_write(word: String, path: PythonObject, names: List[String], values: List[PythonObject],
                 name: String, fast: Bool, ints: List[Int], reals: List[Float64],
                 context: PythonObject) raises -> PythonObject:
    """Open the file (after every field refusal), unpack the caller-object
    members in name order, ONE core writer call for `word` with the typed
    words (`ints` / `reals` in the writer's documented order), write."""
    var io = _typed_begin(path, context)
    var pins = List[PythonObject]()
    var members = List[NativeArchiveMember]()
    try:
        var admitted = _typed_admit(names, values, context, pins)
        if word == "kde":
            members = native_archive_kde_members(admitted^, name, fast, reals[0], ints)
        elif word == "dbscan":
            members = native_archive_dbscan_members(admitted^, name, fast, reals[0], ints)
        elif word == "gmm":
            members = native_archive_gmm_members(admitted^, name, fast, ints, reals)
        elif word == "logistic":
            members = native_archive_logistic_members(admitted^, name, fast, ints)
        elif word == "spectral":
            members = native_archive_spectral_members(admitted^, name, fast, reals[0], ints)
        elif word == "radius":
            members = native_archive_radius_members(admitted^, name, fast, reals[0], reals[1], ints)
        elif word == "embedding":
            members = native_archive_embedding_members(admitted^, name, fast, ints)
        elif word == "holtwinters":
            members = native_archive_holtwinters_members(admitted^, name, fast, reals[0], ints)
        elif word == "svr":
            # reals: hyper (five words), then the poly / sigmoid kernel_params (two words) or nothing
            var hyper = List[Float64]()
            var kernel_params = List[Float64]()
            for i in range(len(reals)):  # small-loop(reals): the format's fixed float words
                if i < 5:
                    hyper.append(reals[i])
                else:
                    kernel_params.append(reals[i])
            members = native_archive_svr_members(admitted^, name, fast, hyper, ints, kernel_params)
        elif word == "hdbscan":
            members = native_archive_hdbscan_members(admitted^, name, fast, ints, reals)
        elif word == "gbdt":
            members = native_archive_gbdt_members(admitted^, name, fast, ints, reals[0])
        elif word == "kmeans":
            members = native_archive_kmeans_members(admitted^, name, fast, ints, reals)
        elif word == "knn":
            members = native_archive_knn_members(admitted^, name, fast, reals[0], ints)
        elif word == "arima1" or word == "arima2":
            members = native_archive_arima_members(admitted^, name, fast, word == "arima2", ints)
        elif word == "umap":
            # reals: extras (four words), then controls (six words)
            var extras = List[Float64]()
            var controls = List[Float64]()
            for i in range(len(reals)):  # small-loop(reals): the format's fixed float words
                if i < 4:
                    extras.append(reals[i])
                else:
                    controls.append(reals[i])
            members = native_archive_umap_members(admitted^, name, extras, ints, controls)
        elif word == "svc":
            # reals: labels (2), hyper (4), then coef0 (0 or 1); ints: meta (6), then break_ties (0 or 1)
            var labels = List[Float64]()
            var hyper = List[Float64]()
            var coef0 = List[Float64]()
            for i in range(len(reals)):  # small-loop(reals): the format's fixed float words
                if i < 2:
                    labels.append(reals[i])
                elif i < 6:
                    hyper.append(reals[i])
                else:
                    coef0.append(reals[i])
            var meta = List[Int]()
            var ties = List[Int]()
            for i in range(len(ints)):  # small-loop(ints): the format's fixed int words
                if i < 6:
                    meta.append(ints[i])
                else:
                    ties.append(ints[i])
            members = native_archive_svc_members(admitted^, name, fast, labels, hyper, meta, coef0, ties)
        elif word == "iforest":
            members = native_archive_iforest_members(admitted^, name, fast, ints, reals)
        elif word == "gpr":
            members = native_archive_gpr_members(admitted^, name, fast, ints, reals)
        elif word == "gpc":
            members = native_archive_gpc_members(admitted^, fast, ints)
        elif word == "kernel_ridge" or word == "nystroem" or word == "rbf_sampler":
            var kind = 0
            if word == "nystroem":
                kind = 1
            elif word == "rbf_sampler":
                kind = 2
            members = native_archive_kernel_members(admitted^, name, fast, kind, reals, ints)
        elif word == "empty":
            # An ARIMA instance holding no n_exog_: neither of its schema's branches wrote a member.
            members = admitted^
        elif word == "agglomerative":
            members = native_archive_agglomerative_members(admitted^, name, fast, ints)
        else:
            raise Error("RuntimeError: unknown native save writer " + word)
        _archive_pack_members(io[0], io[1], members)
    finally:
        _typed_end(io)
        _ = pins
        _ = members
    _ = values
    return path


def _typed_save_kde(fields: PythonObject, path: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """KernelDensity (python/mojolearn/density.py): fitted(_x), head, kernel,
    metric, x, bandwidth, meta (setflag _w), weights when _w is set."""
    _typed_fitted(fields, "_x", name)
    var fast = _typed_mode(fields, context)
    var kernel = _typed_text(fields, "kernel", name, False)
    var metric = _typed_text(fields, "metric", name, False)
    var x = _typed_field(fields, "_x", name)
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "bandwidth", name, context))
    var ints = List[Int]()
    ints.append(_typed_int(fields, "n_features_in_", name, context))
    ints.append(_typed_int(fields, "n_samples_fit_", name, context))
    ints.append(0 if _schema_value(fields, PythonObject("_w"), name) is None else 1)
    var names: List[String] = ["kernel", "metric"]
    var values: List[PythonObject] = [kernel, metric]
    if _schema_has(fields, PythonObject("_w")) and _schema_value(fields, PythonObject("_w"), name) is not None:
        names.append("weights")
        values.append(_typed_field(fields, "_w", name))
    names.append("x")
    values.append(x)
    return _typed_write("kde", path, names, values, name, fast, ints, reals, context)


def _typed_save_dbscan(fields: PythonObject, path: PythonObject, name: String,
                       context: PythonObject) raises -> PythonObject:
    """DBSCAN (python/mojolearn/density.py): fitted(labels_), need_true
    prediction_data, need_set components_, head, metric (lower), algorithm,
    components, core_sample_indices, core_labels, labels, eps, meta."""
    var unstored = PythonObject(
        "mojolearn DBSCAN.save: prediction data was not stored; fit with DBSCAN(prediction_data=True). A model "
        + "without it can label no new row, so there is nothing a saved file could serve")
    _typed_fitted(fields, "labels_", name)
    var stored = PythonObject("prediction_data")
    if not _schema_has(fields, stored) or not _schema_truth(_schema_value(fields, stored, name), context):
        _schema_fail(PythonObject("ValueError"), unstored, name)
    var held = PythonObject("components_")
    if not _schema_has(fields, held) or _schema_value(fields, held, name) is None:
        _schema_fail(PythonObject("ValueError"), unstored, name)
    var fast = _typed_mode(fields, context)
    var metric = _typed_text(fields, "metric", name, True)
    var algorithm = _typed_text(fields, "algorithm", name, False)
    var components = _typed_field(fields, "components_", name)
    var indices = _typed_field(fields, "core_sample_indices_", name)
    var core_labels = _typed_field(fields, "_core_labels", name)
    var labels = _typed_field(fields, "labels_", name)
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "eps", name, context))
    var ints = List[Int]()
    ints.append(_typed_int(fields, "n_features_in_", name, context))
    ints.append(_typed_int(fields, "n_samples_fit_", name, context))
    ints.append(_typed_int(fields, "min_samples", name, context))
    var names: List[String] = ["algorithm", "components", "core_labels", "core_sample_indices", "labels", "metric"]
    var values: List[PythonObject] = [algorithm, components, core_labels, indices, labels, metric]
    return _typed_write("dbscan", path, names, values, name, fast, ints, reals, context)


def _typed_save_gmm(fields: PythonObject, path: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """GaussianMixture (python/mojolearn/mixture.py): fitted(weights_),
    refuse_set _ext, need means_, head, covariance_type, init_params,
    weights, means / covariances / precisions_cholesky (flat), log_det_chol,
    ints, reals."""
    _typed_fitted(fields, "weights_", name)
    var ext = PythonObject("_ext")
    if _schema_has(fields, ext) and _schema_value(fields, ext, name) is not None:
        _schema_fail(PythonObject("NotImplementedError"), PythonObject(
            "mojolearn GaussianMixture: save() carries the default fit's model format only; a fit with the "
            + "options routed to x_cluster is not saved (x_cluster/NOT_IMPLEMENTED.tsv)"), name)
    if not _schema_has(fields, PythonObject("means_")):
        _schema_fail(PythonObject("AttributeError"), PythonObject("'{cls}' object has no attribute 'means_'"), name)
    var fast = _typed_mode(fields, context)
    var covariance_type = _typed_text(fields, "covariance_type", name, False)
    var init_params = _typed_text(fields, "init_params", name, False)
    var weights = _typed_field(fields, "weights_", name)
    var means = _typed_flat(fields, "means_", name, context)
    var covariances = _typed_flat(fields, "covariances_", name, context)
    var precisions = _typed_flat(fields, "precisions_cholesky_", name, context)
    var log_det = _typed_field(fields, "log_det_chol_", name)
    var ints = List[Int]()
    ints.append(_typed_dim(fields, "means_", 0, name, context))
    ints.append(_typed_dim(fields, "means_", 1, name, context))
    ints.append(_typed_int(fields, "n_iter_", name, context))
    ints.append(1 if _typed_bool(fields, "converged_", name, context) else 0)
    ints.append(_typed_int(fields, "max_iter", name, context))
    ints.append(_typed_int(fields, "random_state", name, context))
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "lower_bound_", name, context))
    reals.append(_typed_float(fields, "tol", name, context))
    reals.append(_typed_float(fields, "reg_covar", name, context))
    var names: List[String] = ["covariance_type", "covariances", "init_params", "log_det_chol", "means",
                               "precisions_cholesky", "weights"]
    var values: List[PythonObject] = [covariance_type, covariances, init_params, log_det, means, precisions, weights]
    return _typed_write("gmm", path, names, values, name, fast, ints, reals, context)


def _typed_need(fields: PythonObject, field: String, kind: String, text: String, name: String) raises:
    """A four-word `need` step."""
    if not _schema_has(fields, PythonObject(field)):
        _schema_fail(PythonObject(kind), PythonObject(text), name)


def _typed_need_set(fields: PythonObject, field: String, kind: String, text: String, name: String) raises:
    """A four-word `need_set` step."""
    var key = PythonObject(field)
    if not _schema_has(fields, key) or _schema_value(fields, key, name) is None:
        _schema_fail(PythonObject(kind), PythonObject(text), name)


def _typed_refuse_set(fields: PythonObject, field: String, kind: String, text: String, name: String) raises:
    """A `refuse_set` step."""
    var key = PythonObject(field)
    if _schema_has(fields, key) and _schema_value(fields, key, name) is not None:
        _schema_fail(PythonObject(kind), PythonObject(text), name)


def _typed_none(fields: PythonObject, path: PythonObject, label: String, sentinel: Int, name: String,
                context: PythonObject) raises -> Int:
    """A `("none", field, sentinel)` item (`_schema_whole`)."""
    var value = _schema_value(fields, path, name)
    return _schema_int(PythonObject(sentinel), "sentinel", context) if value is None else _schema_int(value, label, context)


def _typed_head_array(fields: PythonObject, path: PythonObject, count_field: String, name: String,
                      context: PythonObject) raises -> PythonObject:
    """A `head` step's value, as the interpreter made it (its copy kept, as
    `_typed_flat`): the first max(count, 1) elements of a 1-D array."""
    var parts = _schema_bytes(_schema_value(fields, path, name), context)
    var width = Int(py=py_call(context["array_type"], _store_code(parts[0])).itemsize)
    var total = len(parts[1]) // width
    var count = max(_typed_int(fields, count_field, name, context), 1)
    return _schema_copy(parts[1], parts[0], 0, min(count, total), context)


def _typed_save_logistic(fields: PythonObject, path: PythonObject, name: String,
                         context: PythonObject) raises -> PythonObject:
    """LogisticRegression (python/mojolearn/linear_model.py): fitted(_w), head,
    w, class_table classes, meta."""
    _typed_fitted(fields, "_w", name)
    var fast = _typed_mode(fields, context)
    var w = _typed_field(fields, "_w", name)
    var classes = _schema_class_table(_typed_field(fields, "classes_", name), PythonObject(None),
                                      PythonObject(None), context)
    var ints = List[Int]()
    ints.append(_typed_int(fields, "n_features_in_", name, context))
    ints.append(1 if _typed_bool(fields, "fit_intercept", name, context) else 0)
    var names: List[String] = ["classes", "w"]
    var values: List[PythonObject] = [classes, w]
    return _typed_write("logistic", path, names, values, name, fast, ints, List[Float64](), context)


def _typed_save_spectral(fields: PythonObject, path: PythonObject, name: String,
                         context: PythonObject) raises -> PythonObject:
    """SpectralClustering (python/mojolearn/_spectral_impl.py): fitted(labels_),
    need_set _pd_eigenvalues, head, affinity, eigenvalues, eigenvectors, diag,
    centroids, labels, eigen_tol, meta, x when affinity is nearest_neighbors."""
    _typed_fitted(fields, "labels_", name)
    _typed_need_set(fields, "_pd_eigenvalues", "ValueError",
                    "mojolearn SpectralClustering.save: prediction data was not stored; fit with "
                    + "SpectralClustering(prediction_data=True). A model without it can label no new row, so "
                    + "there is nothing a saved file could serve", name)
    var fast = _typed_mode(fields, context)
    var affinity = _typed_text(fields, "affinity", name, False)
    var eigenvalues = _typed_field(fields, "_pd_eigenvalues", name)
    var eigenvectors = _typed_field(fields, "_pd_eigenvectors", name)
    var diag = _typed_field(fields, "_pd_diag", name)
    var centroids = _typed_field(fields, "_pd_centroids", name)
    var labels = _typed_field(fields, "labels_", name)
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "_eigen_tol", name, context))
    var neighbors = PythonObject("nearest_neighbors")
    var ints = List[Int]()
    ints.append(_typed_int(fields, "_n_clusters", name, context))
    ints.append(_typed_int(fields, "n_components_", name, context))
    ints.append(_typed_int(fields, "_n_neighbors", name, context))
    ints.append(_typed_int(fields, "_n_init", name, context))
    ints.append(_typed_int(fields, "_seed", name, context))
    ints.append(1 if _schema_value(fields, PythonObject("random_state"), name) is None else 0)
    ints.append(_typed_dim(fields, "_pd_diag", 0, name, context))
    if _schema_equal(_schema_value(fields, PythonObject("affinity"), name), neighbors, context):
        ints.append(_typed_int(fields, "n_features_in_", name, context))
    else:
        ints.append(_schema_int(PythonObject(0), "constant", context))
    var names: List[String] = ["affinity", "centroids", "diag", "eigenvalues", "eigenvectors", "labels"]
    var values: List[PythonObject] = [affinity, centroids, diag, eigenvalues, eigenvectors, labels]
    var affinity_key = PythonObject("affinity")
    if _schema_has(fields, affinity_key) and _schema_equal(_schema_value(fields, affinity_key, name), neighbors, context):
        names.append("x")
        values.append(_typed_field(fields, "_fit_X", name))
    return _typed_write("spectral", path, names, values, name, fast, ints, reals, context)


def _typed_save_radius(fields: PythonObject, path: PythonObject, name: String,
                       context: PythonObject) raises -> PythonObject:
    """RadiusNeighbors (python/mojolearn/neighbors.py): need_set _index (the
    fingerprint reason when _fp_index is set), head, metric, algorithm,
    radius, p, index, meta."""
    var index_key = PythonObject("_index")
    if not _schema_has(fields, index_key) or _schema_value(fields, index_key, name) is None:
        var marker = PythonObject("_fp_index")
        if _schema_has(fields, marker) and _schema_value(fields, marker, name) is not None:
            _schema_fail(PythonObject("RuntimeError"), PythonObject(
                "mojolearn: save does not store a model fitted on a fingerprint metric ('tanimoto', 'jaccard', "
                + "'minmax'); keep the fingerprints and call fit again"), name)
        _schema_fail(PythonObject("RuntimeError"), PythonObject("this estimator is not fitted yet"), name)
    var fast = _typed_mode(fields, context)
    var metric = _typed_text(fields, "metric", name, False)
    var algorithm = _typed_text(fields, "algorithm", name, False)
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "radius", name, context))
    reals.append(_typed_float(fields, "p", name, context))
    var index = _typed_field(fields, "_index", name)
    var ints = List[Int]()
    ints.append(_typed_int(fields, "n_features_in_", name, context))
    ints.append(_typed_int(fields, "n_samples_fit_", name, context))
    var names: List[String] = ["algorithm", "index", "metric"]
    var values: List[PythonObject] = [algorithm, index, metric]
    return _typed_write("radius", path, names, values, name, fast, ints, reals, context)


def _typed_save_embedding(fields: PythonObject, path: PythonObject, name: String,
                          context: PythonObject) raises -> PythonObject:
    """Embedding (python/mojolearn/embedding.py): head, plan, weight, meta
    (padding_idx None -> -1)."""
    var fast = _typed_mode(fields, context)
    var plan = _typed_text(fields, "plan", name, False)
    var weight = _typed_field(fields, "weight", name)
    var ints = List[Int]()
    ints.append(_typed_int(fields, "num_embeddings", name, context))
    ints.append(_typed_int(fields, "embedding_dim", name, context))
    ints.append(_typed_none(fields, PythonObject("padding_idx"), "padding_idx", -1, name, context))
    var names: List[String] = ["plan", "weight"]
    var values: List[PythonObject] = [plan, weight]
    return _typed_write("embedding", path, names, values, name, fast, ints, List[Float64](), context)


def _typed_save_holtwinters(fields: PythonObject, path: PythonObject, name: String,
                            context: PythonObject) raises -> PythonObject:
    """ExponentialSmoothing (python/mojolearn/_tsa_impl.py): need_true
    fit_executed_flag, head, seasonal, initialization_method, the seven
    arrays, meta, eps."""
    var flag = PythonObject("fit_executed_flag")
    if not _schema_has(fields, flag) or not _schema_truth(_schema_value(fields, flag, name), context):
        _schema_fail(PythonObject("ValueError"), PythonObject("mojolearn ExponentialSmoothing: fit() the model before save()"),
                     name)
    var fast = _typed_mode(fields, context)
    var seasonal = _typed_text(fields, "seasonal", name, False)
    var initialization = _typed_text(fields, "initialization_method", name, False)
    var components = _typed_field(fields, "_comps", name)
    var sse = _typed_field(fields, "sse_", name)
    var alpha = _typed_field(fields, "alpha_", name)
    var beta = _typed_field(fields, "beta_", name)
    var gamma = _typed_field(fields, "gamma_", name)
    var n_iter = _typed_field(fields, "n_iter_", name)
    var criterion = _typed_field(fields, "criterion_", name)
    var ints = List[Int]()
    ints.append(_typed_int(fields, "n", name, context))
    ints.append(_typed_int(fields, "ts_num", name, context))
    ints.append(_typed_int(fields, "seasonal_periods", name, context))
    ints.append(_typed_int(fields, "start_periods", name, context))
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "eps", name, context))
    var names: List[String] = ["alpha", "beta", "components", "criterion", "gamma", "initialization_method", "n_iter",
                               "seasonal", "sse"]
    var values: List[PythonObject] = [alpha, beta, components, criterion, gamma, initialization, n_iter, seasonal, sse]
    return _typed_write("holtwinters", path, names, values, name, fast, ints, reals, context)


def _typed_save_svr(fields: PythonObject, path: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """SVR (python/mojolearn/_svm_impl.py): fitted(dual_coef_), refuse_set
    _fp_kernel_rows, head, kernel, gamma, the four arrays, hyper, meta, and
    kernel_params for the poly / sigmoid kernels."""
    _typed_fitted(fields, "dual_coef_", name)
    _typed_refuse_set(fields, "_fp_kernel_rows", "RuntimeError",
                      "mojolearn: save does not store a model fitted with kernel='tanimoto' or 'minmax'; keep the "
                      + "fingerprints and call fit again", name)
    var fast = _typed_mode(fields, context)
    var kernel = _typed_text(fields, "_hp_kernel", name, False)
    var gamma = _typed_text(fields, "_hp_gamma", name, False)
    var dual = _typed_field(fields, "dual_coef_", name)
    var vectors = _typed_field(fields, "support_vectors_", name)
    var support = _typed_field(fields, "support_", name)
    var intercept = _typed_field(fields, "intercept_", name)
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "_hp_C", name, context))
    reals.append(_typed_float(fields, "_hp_epsilon", name, context))
    reals.append(_typed_float(fields, "_hp_tol", name, context))
    reals.append(_typed_float(fields, "_hp_cache_size", name, context))
    reals.append(_typed_float(fields, "_gamma", name, context))
    var ints = List[Int]()
    ints.append(_typed_int(fields, "n_features_in_", name, context))
    ints.append(_typed_int(fields, "n_support_", name, context))
    ints.append(_typed_int(fields, "n_iter_", name, context))
    ints.append(_typed_int(fields, "_hp_max_iter", name, context))
    ints.append(_typed_int(fields, "_hp_nochange_steps", name, context))
    var kernel_key = PythonObject("_hp_kernel")
    if _schema_has(fields, kernel_key) and py_contains(Python.tuple("poly", "sigmoid"),
                                                       _schema_hash_scalar(_schema_value(fields, kernel_key, name), context)):
        reals.append(_typed_float(fields, "_hp_degree", name, context))
        reals.append(_typed_float(fields, "_hp_coef0", name, context))
    var names: List[String] = ["dual_coef", "gamma", "intercept", "kernel", "support", "support_vectors"]
    var values: List[PythonObject] = [dual, gamma, intercept, kernel, support, vectors]
    return _typed_write("svr", path, names, values, name, fast, ints, reals, context)


def _typed_save_hdbscan(fields: PythonObject, path: PythonObject, name: String,
                        context: PythonObject) raises -> PythonObject:
    """HDBSCAN (python/mojolearn/hdbscan.py): need labels_, need_set
    _prediction_data, need_str metric / cluster_selection_method, head, the two
    texts, the prediction arrays (selected_clusters by its `head` step), ints,
    reals."""
    _typed_need(fields, "labels_", "ValueError",
                "mojolearn HDBSCAN.save: this HDBSCAN instance is not fitted yet; call fit first", name)
    _typed_need_set(fields, "_prediction_data", "ValueError",
                    "mojolearn HDBSCAN.save: Prediction data not yet generated. Fit with HDBSCAN(prediction_data=True); "
                    + "cuML refuses the same call the same way (hdbscan.pyx:1104-1108)", name)
    var str_class = builtin_types()[].t_str
    var names_text = "mojolearn HDBSCAN.save: metric and cluster_selection_method must be names"
    for which in range(2):  # driver-loop: over the schema's two need_str steps
        var field = String("metric")
        if which == 1:
            field = "cluster_selection_method"
        var key = PythonObject(field)
        if not _schema_has(fields, key) or py_type(_schema_value(fields, key, name)) is not str_class:
            _schema_fail(PythonObject("ValueError"), PythonObject(names_text), name)
    var fast = _typed_mode(fields, context)
    var metric = _typed_text(fields, "metric", name, False)
    var method = _typed_text(fields, "cluster_selection_method", name, False)
    var raw = _typed_field(fields, "_raw_data", name)
    var core = _typed_field(fields, "core_distances_", name)
    var labels = _typed_field(fields, "labels_", name)
    var data = PythonObject("_prediction_data")
    var parents = _schema_value(fields, Python.tuple(data, "parents"), name)
    var lambdas = _schema_value(fields, Python.tuple(data, "lambdas"), name)
    var deaths = _schema_value(fields, Python.tuple(data, "deaths"), name)
    var selected = _typed_head_array(fields, Python.tuple(data, "selected_clusters"), "n_clusters_", name, context)
    var children = _schema_value(fields, Python.tuple(data, "index_into_children"), name)
    var exemplars = _schema_value(fields, Python.tuple(data, "exemplar_idx"), name)
    var offsets = _schema_value(fields, Python.tuple(data, "exemplar_label_offsets"), name)
    var ints = List[Int]()
    ints.append(_typed_int(fields, "n_features_in_", name, context))
    ints.append(_typed_int(fields, "n_clusters_", name, context))
    ints.append(_typed_int(fields, "n_outliers_", name, context))
    ints.append(_typed_int(fields, "n_boruvka_rounds_", name, context))
    ints.append(_typed_int(fields, "n_condensed_clusters_", name, context))
    ints.append(_schema_int(_schema_value(fields, Python.tuple(data, "n_edges"), name), "_prediction_data", context))
    ints.append(_typed_int(fields, "min_cluster_size", name, context))
    ints.append(_typed_none(fields, PythonObject("min_samples"), "min_samples", -1, name, context))
    ints.append(_typed_int(fields, "max_cluster_size", name, context))
    ints.append(1 if _typed_bool(fields, "allow_single_cluster", name, context) else 0)
    ints.append(_schema_int(_schema_value(fields, Python.tuple(data, "n_exemplars"), name), "_prediction_data", context))
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "alpha", name, context))
    reals.append(_typed_float(fields, "cluster_selection_epsilon", name, context))
    var names: List[String] = ["cluster_selection_method", "core_distances", "deaths", "exemplar_idx",
                               "exemplar_label_offsets", "index_into_children", "labels", "lambdas", "metric",
                               "parents", "raw_data", "selected_clusters"]
    var values: List[PythonObject] = [method, core, deaths, exemplars, offsets, children, labels, lambdas, metric,
                                      parents, raw, selected]
    return _typed_write("hdbscan", path, names, values, name, fast, ints, reals, context)


def _typed_save_gbdt(fields: PythonObject, path: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """GradientBoosting* (python/mojolearn/ensemble.py): need model_, need_set
    model_, the mode, loss, model (utf8), meta, bias, category_map and
    feature_importances when held."""
    _typed_need(fields, "model_", "AttributeError", "'{cls}' object has no attribute 'model_'", name)
    _typed_need_set(fields, "model_", "RuntimeError", "mojolearn: save() before fit()", name)
    var fast = _typed_mode(fields, context)
    var loss = _typed_field(fields, "loss", name)
    # The `utf8` step, as the interpreter made it (str.encode refuses a surrogate in its words).
    var text = _typed_text(fields, "model_", name, False)
    var encoded = py_call(builtin_types()[].t_str.encode, text, "utf-8")
    var model_bytes = _schema_copy(encoded, "<u1", 0, len(encoded), context)
    var ints = List[Int]()
    ints.append(_typed_int(fields, "n_features_in_", name, context))
    ints.append(_typed_int(fields, "approx_dim_", name, context))
    ints.append(_typed_none(fields, PythonObject("n_classes_"), "n_classes_", -1, name, context))
    ints.append(_typed_none(fields, PythonObject("best_iteration_"), "best_iteration_", -1, name, context))
    ints.append(1 if _typed_bool(fields, "stopped_early_", name, context) else 0)
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "bias_", name, context))
    var names = List[String]()
    var values = List[PythonObject]()
    var category = PythonObject("category_map_")
    if _schema_has(fields, category) and _schema_value(fields, category, name) is not None:
        names.append("category_map")
        values.append(_schema_value(fields, category, name))
    var importances = PythonObject("_feature_importances_")
    if _schema_has(fields, importances) and _schema_value(fields, importances, name) is not None:
        names.append("feature_importances")
        values.append(_schema_value(fields, importances, name))
    names.append("loss")
    values.append(loss)
    names.append("model")
    values.append(model_bytes)
    return _typed_write("gbdt", path, names, values, name, fast, ints, reals, context)


def _typed_step(steps: PythonObject, at: Int, kind: String) raises -> PythonObject:
    """Entry `at` of the class's registered steps, which must be a `kind` step:
    the fixed table and refusal words a typed save reads from it (as the
    interpreter's arm read them)."""
    var b = builtin_types()
    if py_type(steps) is not b[].t_tuple or len(steps) <= at:
        raise Error("RuntimeError: the save schema does not hold the " + kind + " step its writer reads")
    var step = steps[at]
    if py_type(step) is not b[].t_tuple or len(step) == 0 or py_type(step[0]) is not b[].t_str or String(step[0]) != kind:
        raise Error("RuntimeError: the save schema does not hold the " + kind + " step its writer reads")
    return step


def _typed_save_kmeans(admitted: PythonObject, steps: PythonObject, path: PythonObject, name: String,
                       context: PythonObject) raises -> PythonObject:
    """KMeans (python/mojolearn/cluster.py): need_set cluster_centers_, the
    metric and init `choice` steps (their tables and words read from the
    registered steps 1 and 2, on a shallow copy of the instance dict as
    before), need labels_, head, metric, init, centers, labels, meta, reals."""
    var metric_step = _typed_step(steps, 1, "choice")
    var init_step = _typed_step(steps, 2, "choice")
    # The interpreter's shallow copy: a `choice` adds its derived field there, never to the model.
    var fields = py_call(builtin_types()[].t_dict, admitted)
    _typed_need_set(fields, "cluster_centers_", "RuntimeError", "this estimator is not fitted yet", name)
    _schema_choice(fields, metric_step, name, context)
    _schema_choice(fields, init_step, name, context)
    _typed_need(fields, "labels_", "AttributeError", "'{cls}' object has no attribute 'labels_'", name)
    var fast = _typed_mode(fields, context)
    var metric = _schema_text_member(_schema_value(fields, Python.tuple(metric_step[2], 0), name), False)
    var start = _schema_text_member(_schema_value(fields, Python.tuple(init_step[2], 0), name), False)
    var centers = _typed_field(fields, "cluster_centers_", name)
    var labels = _typed_field(fields, "labels_", name)
    var ints = List[Int]()
    ints.append(_typed_dim(fields, "cluster_centers_", 0, name, context))
    ints.append(_typed_dim(fields, "cluster_centers_", 1, name, context))
    var size = 1
    var label_shape = _schema_shape(_schema_value(fields, PythonObject("labels_"), name), context)
    for dimension in label_shape:  # driver-loop: saved array rank metadata
        size *= dimension
    ints.append(size)
    ints.append(_typed_int(fields, "n_iter_", name, context))
    var metric_code = Python.tuple(metric_step[2], 1)
    ints.append(_schema_int(_schema_value(fields, metric_code, name), _schema_label(metric_code), context))
    var init_code = Python.tuple(init_step[2], 1)
    ints.append(_schema_int(_schema_value(fields, init_code, name), _schema_label(init_code), context))
    ints.append(_typed_int(fields, "max_iter", name, context))
    ints.append(_typed_int(fields, "n_init", name, context))
    ints.append(_typed_int(fields, "random_state", name, context))
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "inertia_", name, context))
    reals.append(_typed_float(fields, "sum_scale_", name, context))
    reals.append(_typed_float(fields, "weight_scale_", name, context))
    reals.append(_typed_float(fields, "tol", name, context))
    reals.append(_typed_float(fields, "oversampling_factor", name, context))
    var names: List[String] = ["centers", "init", "labels", "metric"]
    var values: List[PythonObject] = [centers, start, labels, metric]
    return _typed_write("kmeans", path, names, values, name, fast, ints, reals, context)


def _typed_save_agglomerative(fields: PythonObject, steps: PythonObject, path: PythonObject, name: String,
                              context: PythonObject) raises -> PythonObject:
    """AgglomerativeClustering (python/mojolearn/_hierarchy_impl.py):
    fitted(labels_), need_eq linkage and need_in metric (value, table, words
    and shown fields read from the registered steps 1 and 2, as the
    interpreter's arms), need_set _fit_X (step 3), head, metric, x, labels,
    meta."""
    var equal_step = _typed_step(steps, 1, "need_eq")
    var listed_step = _typed_step(steps, 2, "need_in")
    var stored_step = _typed_step(steps, 3, "need_set")
    _typed_fitted(fields, "labels_", name)
    if not _schema_equal(_schema_value(fields, equal_step[1], name), equal_step[2], context):
        _schema_fail(equal_step[3], _schema_shown(fields, equal_step[4], equal_step[5], name), name)
    if not py_contains(listed_step[2], _schema_hash_scalar(_schema_value(fields, listed_step[1], name), context)):
        _schema_fail(listed_step[3], _schema_shown(fields, listed_step[4], listed_step[5], name), name)
    if not _schema_has(fields, stored_step[1]) or _schema_value(fields, stored_step[1], name) is None:
        _schema_fail(stored_step[2], stored_step[3], name)
    var fast = _typed_mode(fields, context)
    var metric = _typed_text(fields, "metric", name, False)
    var x = _typed_field(fields, "_fit_X", name)
    var labels = _typed_field(fields, "labels_", name)
    var ints = List[Int]()
    ints.append(_typed_int(fields, "n_clusters_", name, context))
    ints.append(_typed_int(fields, "n_features_in_", name, context))
    ints.append(_typed_int(fields, "n_leaves_", name, context))
    var names: List[String] = ["labels", "metric", "x"]
    var values: List[PythonObject] = [labels, metric, x]
    return _typed_write("agglomerative", path, names, values, name, fast, ints, List[Float64](), context)


def _typed_save_knn(fields: PythonObject, path: PythonObject, name: String, context: PythonObject,
                    kind: Int) raises -> PythonObject:
    """NearestNeighbors (`kind` 0), KNeighborsClassifier (1),
    KNeighborsRegressor (2) (python/mojolearn/neighbors.py `_knn_schema`): the
    class's `require` steps, need_set _index (the fingerprint reason when
    _fp_index is set), head, metric, algorithm, weights (or "uniform"), p,
    index, meta, then y_cols and the classifier's flattened classes."""
    if kind > 0:
        _typed_need_set(fields, "_y_cols", "RuntimeError", "this estimator is not fitted yet", name)
    if kind == 1:
        _typed_refuse_set(fields, "_label_names", "ValueError",
                          "mojolearn: save stores integer class labels; this model was fit on str labels", name)
    var index_key = PythonObject("_index")
    if not _schema_has(fields, index_key) or _schema_value(fields, index_key, name) is None:
        var marker = PythonObject("_fp_index")
        if _schema_has(fields, marker) and _schema_value(fields, marker, name) is not None:
            _schema_fail(PythonObject("RuntimeError"), PythonObject(
                "mojolearn: save does not store a model fitted on a fingerprint metric ('tanimoto', 'jaccard', "
                + "'minmax'); keep the fingerprints and call fit again"), name)
        _schema_fail(PythonObject("RuntimeError"), PythonObject("this estimator is not fitted yet"), name)
    var fast = _typed_mode(fields, context)
    var metric = _typed_text(fields, "metric", name, False)
    var algorithm = _typed_text(fields, "algorithm", name, False)
    var weights_key = PythonObject("weights")
    # `when_none` then `when_set`: exactly one of the two holds.
    var weights = PythonObject("uniform")
    if _schema_has(fields, weights_key) and _schema_value(fields, weights_key, name) is not None:
        weights = _typed_text(fields, "weights", name, False)
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "p", name, context))
    var index = _typed_field(fields, "_index", name)
    var ints = List[Int]()
    ints.append(_typed_int(fields, "n_features_in_", name, context))
    ints.append(_typed_int(fields, "n_samples_fit_", name, context))
    ints.append(_typed_int(fields, "n_neighbors", name, context))
    ints.append(_typed_int(fields, "query_tile", name, context))
    if not _schema_has(fields, PythonObject("outputs_2d_")):
        ints.append(0)
    else:
        ints.append(1 if _typed_bool(fields, "outputs_2d_", name, context) else 0)
    if kind > 0:
        if _schema_value(fields, PythonObject("_y_cols"), name) is None:
            ints.append(_schema_int(PythonObject(1), "sentinel", context))
        else:
            ints.append(_typed_dim(fields, "_y_cols", 0, name, context))
    else:
        ints.append(_schema_int(PythonObject(1), "constant", context))
    var names = List[String]()
    var values = List[PythonObject]()
    names.append("algorithm")
    values.append(algorithm)
    var y_cols = PythonObject(None)
    if kind > 0:
        y_cols = _typed_field(fields, "_y_cols", name)
    if kind == 1:
        # The `flatten` step, as the interpreter made it (int() of every label, the array module's refusals).
        var flat = Python.dict()
        _schema_flatten(fields, Python.tuple("flatten", "classes", "class_counts", "<i8", "_classes_list"), flat,
                        name, context)
        names.append("class_counts")
        values.append(flat["class_counts"])
        names.append("classes")
        values.append(flat["classes"])
    names.append("index")
    values.append(index)
    names.append("metric")
    values.append(metric)
    names.append("weights")
    values.append(weights)
    if kind > 0:
        names.append("y_cols")
        values.append(y_cols)
    return _typed_write("knn", path, names, values, name, fast, ints, reals, context)


def _typed_reshape(fields: PythonObject, field: String, dims: List[String], name: String,
                   context: PythonObject) raises -> PythonObject:
    """A `reshape` step's value, as the interpreter made it (its copy kept):
    the field's C-order bytes as a new Array of the shape the int fields
    `dims` give, refused when the sizes differ."""
    var b = builtin_types()
    var parts = _schema_bytes(_schema_value(fields, PythonObject(field), name), context)
    var width = Int(py=py_call(context["array_type"], _store_code(parts[0])).itemsize)
    var total = len(parts[1]) // width
    var shaped = Python.list()
    var count = 1
    for i in range(len(dims)):  # driver-loop: over the fixed dimension items of one saved shape
        var dim = _typed_int(fields, dims[i], name, context)
        _ = py_call(shaped.append, dim)
        count *= dim
    var shape = py_call(b[].t_tuple, shaped)
    if count != total:
        raise Error("ValueError: mojolearn: cannot reshape size " + String(total) + " into " + _archive_builtin_repr(shape))
    return _schema_shaped(parts[1], parts[0], shape, context)


def _typed_save_arima(fields: PythonObject, path: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """ARIMA (python/mojolearn/_arima_impl.py): need params_, then the members
    of `mojolearn-arima-1` (n_exog_ == 0) or `mojolearn-arima-2` (n_exog_ held
    and != 0; meta + n_exog_, exog); neither when n_exog_ is not held (an
    archive with no member, as the interpreter wrote)."""
    _typed_need(fields, "params_", "ValueError", "mojolearn ARIMA: call fit() before save", name)
    var exog_key = PythonObject("n_exog_")
    var which = 0
    if _schema_has(fields, exog_key) and _schema_equal(_schema_value(fields, exog_key, name), PythonObject(0), context):
        which = 1
    elif _schema_has(fields, exog_key) and not _schema_equal(_schema_value(fields, exog_key, name), PythonObject(0),
                                                             context):
        which = 2
    if which == 0:
        return _typed_write("empty", path, List[String](), List[PythonObject](), name, False, List[Int](),
                            List[Float64](), context)
    var fast = _typed_mode(fields, context)
    var trend = _typed_text(fields, "trend", name, True)
    var method = _typed_text(fields, "method", name, False)
    var series: List[String] = ["batch_size_", "n_obs_"]
    var y = _typed_reshape(fields, "_y", series, name, context)
    var params = _typed_field(fields, "params_", name)
    var x = _typed_field(fields, "x_", name)
    var x0 = _typed_field(fields, "x0_", name)
    var fx = _typed_field(fields, "fx_", name)
    var n_iter = _typed_field(fields, "n_iter_", name)
    var retcode = _typed_field(fields, "retcode_", name)
    var llf = _typed_field(fields, "llf_", name)
    var aic = _typed_field(fields, "aic_", name)
    var bic = _typed_field(fields, "bic_", name)
    var ints = List[Int]()
    var order = PythonObject("order")
    var seasonal = PythonObject("seasonal_order")
    for i in range(3):  # driver-loop: over the fixed order words
        ints.append(_schema_int(_schema_value(fields, Python.tuple(order, i), name), "order", context))
    for i in range(4):  # driver-loop: over the fixed seasonal-order words
        ints.append(_schema_int(_schema_value(fields, Python.tuple(seasonal, i), name), "seasonal_order", context))
    ints.append(_typed_int(fields, "k_", name, context))
    ints.append(_typed_int(fields, "batch_size_", name, context))
    ints.append(_typed_int(fields, "n_obs_", name, context))
    ints.append(_typed_int(fields, "maxiter", name, context))
    if not _schema_has(fields, PythonObject("input_copied_")):
        ints.append(0)
    else:
        ints.append(1 if _typed_bool(fields, "input_copied_", name, context) else 0)
    var names: List[String] = ["aic", "bic"]
    var values: List[PythonObject] = [aic, bic]
    if which == 2:
        ints.append(_typed_int(fields, "n_exog_", name, context))
        var exog_dims: List[String] = ["batch_size_", "n_obs_", "n_exog_"]
        names.append("exog")
        values.append(_typed_reshape(fields, "_exog", exog_dims, name, context))
    var rest: List[String] = ["fx", "llf", "method", "n_iter", "params", "retcode", "trend", "x", "x0", "y"]
    var held: List[PythonObject] = [fx, llf, method, n_iter, params, retcode, trend, x, x0, y]
    for i in range(len(rest)):  # driver-loop: over the format's fixed member list
        names.append(rest[i])
        values.append(held[i])
    var word = String("arima1")
    if which == 2:
        word = "arima2"
    return _typed_write(word, path, names, values, name, fast, ints, List[Float64](), context)


def _typed_save_umap(fields: PythonObject, path: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """UMAP (python/mojolearn/_umap_impl.py): need _transform_training (the
    graph-without-X reason when _umap_supplied_graph_no_x is held), format,
    estimator, numeric_mode (the fit's mode text), metric, init name, extras,
    training, embedding, meta, controls (config words of _transform_config)."""
    if not _schema_has(fields, PythonObject("_transform_training")):
        if _schema_has(fields, PythonObject("_umap_supplied_graph_no_x")):
            _schema_fail(PythonObject("ValueError"), PythonObject(
                "UMAP save needs the training rows: this model was fitted from a graph without X; fit(X, graph=...) "
                + "keeps X and can be saved"), name)
        _schema_fail(PythonObject("ValueError"), PythonObject("UMAP save requires a successful fit"), name)
    var mode = _typed_text(fields, "_transform_mode", name, False)
    var metric = _typed_text(fields, "metric", name, False)
    var init_value = _schema_value(fields, PythonObject("init"), name)
    var start = init_value if py_type(init_value) is builtin_types()[].t_str else PythonObject("array")
    var config = PythonObject("_transform_config")
    var reals = List[Float64]()
    for i in range(11, 15):  # driver-loop: over the fixed extras config words
        reals.append(_schema_float(_schema_value(fields, Python.tuple(config, i), name), context))
    var training = _typed_field(fields, "_transform_training", name)
    var embedding = _typed_field(fields, "_transform_embedding", name)
    var ints = List[Int]()
    var meta_words: List[Int] = [0, 1, 2, 7, 10]
    for i in range(len(meta_words)):  # driver-loop: over the fixed meta config words
        ints.append(_schema_int(_schema_value(fields, Python.tuple(config, meta_words[i]), name), "_transform_config",
                                context))
    ints.append(1 if _schema_value(fields, PythonObject("n_epochs"), name) is None else 0)
    if not _schema_has(fields, PythonObject("input_copied_")):
        ints.append(0)
    else:
        ints.append(1 if _typed_bool(fields, "input_copied_", name, context) else 0)
    var control_words: List[Int] = [3, 4, 5, 6, 8, 9]
    for i in range(len(control_words)):  # driver-loop: over the fixed control config words
        reals.append(_schema_float(_schema_value(fields, Python.tuple(config, control_words[i]), name), context))
    var names: List[String] = ["embedding", "init", "metric", "numeric_mode", "training"]
    var values: List[PythonObject] = [embedding, start, metric, mode, training]
    return _typed_write("umap", path, names, values, name, False, ints, reals, context)


def _typed_save_svc(fields: PythonObject, path: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """SVC (python/mojolearn/_svm_impl.py), in the schema's order:
    fitted(dual_coef_), refuse_set _fp_kernel_rows, head, kernel, gamma, the
    four arrays, classes when held, labels, hyper, the binary meta (no
    _pairs), coef0 (poly / sigmoid), prob_ab (probability=True), then the
    one-vs-one block (meta, labels [0, 1], shape, break_ties, and the pair
    rows / blocks packed by the interpreter's `_schema_rows` /
    `_schema_concat`, unchanged: their element reads and refusals)."""
    _typed_fitted(fields, "dual_coef_", name)
    _typed_refuse_set(fields, "_fp_kernel_rows", "RuntimeError",
                      "mojolearn: save does not store a model fitted with kernel='tanimoto' or 'minmax'; keep the "
                      + "fingerprints and call fit again", name)
    var fast = _typed_mode(fields, context)
    var kernel = _typed_text(fields, "_hp_kernel", name, False)
    var gamma = _typed_text(fields, "_hp_gamma", name, False)
    var dual = _typed_field(fields, "dual_coef_", name)
    var vectors = _typed_field(fields, "support_vectors_", name)
    var support = _typed_field(fields, "support_", name)
    var intercept = _typed_field(fields, "intercept_", name)
    var classes = Optional[PythonObject]()
    if _schema_has(fields, PythonObject("classes_")):
        classes = Optional[PythonObject](_schema_classes(_typed_field(fields, "classes_", name), name, context))
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "_label0", name, context))
    reals.append(_typed_float(fields, "_label1", name, context))
    reals.append(_typed_float(fields, "_hp_C", name, context))
    reals.append(_typed_float(fields, "_hp_tol", name, context))
    reals.append(_typed_float(fields, "_hp_cache_size", name, context))
    reals.append(_typed_float(fields, "_gamma", name, context))
    var pairs_key = PythonObject("_pairs")
    var ints = List[Int]()
    if not _schema_has(fields, pairs_key) or _schema_value(fields, pairs_key, name) is None:
        ints.append(_typed_int(fields, "n_features_in_", name, context))
        ints.append(_typed_int(fields, "n_support_", name, context))
        ints.append(_typed_int(fields, "n_iter_", name, context))
        ints.append(_typed_int(fields, "_hp_max_iter", name, context))
        ints.append(_typed_int(fields, "_hp_nochange_steps", name, context))
        ints.append(_typed_int(fields, "_hp_degree", name, context))
    var kernel_key = PythonObject("_hp_kernel")
    if _schema_has(fields, kernel_key) and py_contains(Python.tuple("poly", "sigmoid"),
                                                       _schema_hash_scalar(_schema_value(fields, kernel_key, name), context)):
        reals.append(_typed_float(fields, "_hp_coef0", name, context))
    var prob = Optional[PythonObject]()
    var prob_key = PythonObject("_prob_ab")
    if _schema_has(fields, prob_key) and _schema_value(fields, prob_key, name) is not None:
        var items = Python.tuple(Python.tuple("float", Python.tuple("_", 0)), Python.tuple("float", Python.tuple("_", 1)))
        prob = Optional[PythonObject](_schema_rows(fields, "<f8", prob_key, items, name, context))
    var multi = _schema_has(fields, pairs_key) and _schema_value(fields, pairs_key, name) is not None
    var names = List[String]()
    var values = List[PythonObject]()
    if classes:
        names.append("classes")
        values.append(classes.value())
    names.append("dual_coef")
    values.append(dual)
    names.append("gamma")
    values.append(gamma)
    names.append("intercept")
    values.append(intercept)
    names.append("kernel")
    values.append(kernel)
    var shape = PythonObject(None)
    if multi:
        ints.append(_typed_int(fields, "n_features_in_", name, context))
        ints.append(_typed_dim(fields, "support_", 0, name, context))
        ints.append(_schema_whole(fields, Python.tuple("sum", pairs_key, "n_iter"), name, context))
        ints.append(_typed_int(fields, "_hp_max_iter", name, context))
        ints.append(_typed_int(fields, "_hp_nochange_steps", name, context))
        ints.append(_typed_int(fields, "_hp_degree", name, context))
        reals[0] = _schema_real(fields, Python.tuple("const", 0.0), name, context)
        reals[1] = _schema_real(fields, Python.tuple("const", 1.0), name, context)
        shape = _typed_text(fields, "decision_function_shape", name, False)
        ints.append(1 if _typed_bool(fields, "_hp_break_ties", name, context) else 0)
        var meta_items = Python.tuple(Python.tuple("int", Python.tuple("_", "i")), Python.tuple("int", Python.tuple("_", "j")),
                                      Python.tuple("dim", Python.tuple("_", "dual"), 1),
                                      Python.tuple("int", Python.tuple("_", "n_iter")))
        var pair_meta = _schema_rows(fields, "<i8", pairs_key, meta_items, name, context)
        var pair_b = _schema_rows(fields, "<f4", pairs_key, Python.tuple(Python.tuple("float", Python.tuple("_", "b"))),
                                  name, context)
        var pair_support = _schema_concat(fields, "<i4", pairs_key, PythonObject("support"), name, context)
        var pair_dual = _schema_concat(fields, "<f4", pairs_key, PythonObject("dual"), name, context)
        var pair_sv = _schema_concat(fields, "<f4", pairs_key, PythonObject("sv"), name, context)
        var block_names: List[String] = ["pair_b", "pair_dual", "pair_meta", "pair_support", "pair_sv"]
        var blocks: List[PythonObject] = [pair_b, pair_dual, pair_meta, pair_support, pair_sv]
        for i in range(len(block_names)):  # driver-loop: over the format's fixed one-vs-one members
            names.append(block_names[i])
            values.append(blocks[i])
    if prob:
        names.append("prob_ab")
        values.append(prob.value())
    if multi:
        names.append("shape")
        values.append(shape)
    names.append("support")
    values.append(support)
    names.append("support_vectors")
    values.append(vectors)
    return _typed_write("svc", path, names, values, name, fast, ints, reals, context)


def _typed_save_iforest(model: PythonObject, admitted: PythonObject, path: PythonObject, name: String,
                        context: PythonObject) raises -> PythonObject:
    """IsolationForest (python/mojolearn/_iforest_impl.py): iforest_fitted,
    head, the fitted forest (`iforest_export_forest`: the held state's
    EXPORT blocks, as before), ints, reals. The fields are read from the
    interpreter's shallow copy, taken before the export as it was."""
    var fields = py_call(builtin_types()[].t_dict, admitted)
    if not _schema_has(fields, PythonObject("_x")) and not _schema_has(fields, PythonObject("_if_forest")):
        _schema_fail(PythonObject("RuntimeError"), PythonObject("this estimator is not fitted yet"), name)
    var fast = _typed_mode(fields, context)
    var forest = iforest_export_forest(model, context["host_archive_context"]["iforest_trees_context"])
    var ints = List[Int]()
    var int_fields: List[String] = ["_n_estimators", "_max_samples_mode", "_max_samples_int", "_max_depth",
                                    "_max_features_mode", "_max_features_int"]
    for i in range(len(int_fields)):  # driver-loop: over the format's fixed knob words
        ints.append(_typed_int(fields, int_fields[i], name, context))
    ints.append(1 if _typed_bool(fields, "_bootstrap", name, context) else 0)
    ints.append(_typed_int(fields, "_seed", name, context))
    ints.append(1 if _typed_bool(fields, "_contamination_auto", name, context) else 0)
    ints.append(_typed_int(fields, "n_features_in_", name, context))
    ints.append(_typed_int(fields, "max_samples_", name, context))
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "_max_samples_frac", name, context))
    reals.append(_typed_float(fields, "_max_features_frac", name, context))
    reals.append(_typed_float(fields, "_contamination", name, context))
    reals.append(_typed_float(fields, "offset_", name, context))
    # forest = (tree_offsets, node_feature, node_threshold, node_left, node_right)
    var names: List[String] = ["node_feature", "node_left", "node_right", "node_threshold", "tree_offsets"]
    var values: List[PythonObject] = [forest[1], forest[3], forest[4], forest[2], forest[0]]
    return _typed_write("iforest", path, names, values, name, fast, ints, reals, context)


def _typed_float_or(fields: PythonObject, field: String, default: Float64, name: String,
                    context: PythonObject) raises -> Float64:
    """A `("float_or", field, default)` item (`_schema_real`)."""
    if not _schema_has(fields, PythonObject(field)):
        return default
    return _typed_float(fields, field, name, context)


def _typed_save_gpr(admitted: PythonObject, steps: PythonObject, path: PythonObject, name: String,
                    context: PythonObject) raises -> PythonObject:
    """GaussianProcessRegressor (python/mojolearn/_gp_impl.py): the GP state
    admission (`_schema_gp_state`), fitted(alpha_), the kernel step (its node
    table read from registered step 1; `_schema_kernel` packs its four
    members, unchanged), head, X_train, L (flat), alpha, ints, reals; on the
    interpreter's shallow copy, as before."""
    var kernel_step = _typed_step(steps, 1, "kernel")
    var fields = py_call(builtin_types()[].t_dict, admitted)
    _schema_gp_state(fields, steps, context)
    _typed_fitted(fields, "alpha_", name)
    var nodes = Python.dict()
    _schema_kernel(fields, kernel_step, nodes, name, context)
    var fast = _typed_mode(fields, context)
    var x_train = _typed_field(fields, "X_train_", name)
    var factor = _typed_flat(fields, "L_", name, context)
    var alpha = _typed_field(fields, "alpha_", name)
    var ints = List[Int]()
    ints.append(_typed_int(fields, "n_features_in_", name, context))
    ints.append(_typed_int(fields, "info_", name, context))
    if not _schema_has(fields, PythonObject("normalize_y_")):
        ints.append(0)
    else:
        ints.append(1 if _typed_bool(fields, "normalize_y_", name, context) else 0)
    ints.append(_schema_whole(fields, Python.tuple("kernel_ls", kernel_step[1], kernel_step[2]), name, context))
    var reals = List[Float64]()
    reals.append(_typed_float(fields, "_alpha", name, context))
    reals.append(_typed_float_or(fields, "_y_train_mean", 0.0, name, context))
    reals.append(_typed_float_or(fields, "_y_train_std", 1.0, name, context))
    reals.append(_typed_float(fields, "log_marginal_likelihood_value_", name, context))
    var names: List[String] = ["L", "X_train", "alpha", "kinds", "ls", "ls_len", "params"]
    var values: List[PythonObject] = [factor, x_train, alpha, nodes[kernel_step[4]], nodes[kernel_step[7]],
                                      nodes[kernel_step[6]], nodes[kernel_step[5]]]
    return _typed_write("gpr", path, names, values, name, fast, ints, reals, context)


def _typed_save_gpc(admitted: PythonObject, steps: PythonObject, path: PythonObject, name: String,
                    context: PythonObject) raises -> PythonObject:
    """GaussianProcessClassifier (python/mojolearn/_gpc_impl.py): the GP state
    admission, then registered steps 0 (fitted), 3 (mode, its prefix), 4
    (kernel), 5 (class_table), 6 (x), 7 (meta: its items evaluated by
    `_schema_whole`), 8-11 (`stack`) and 12-14 (`each`), each by the
    interpreter's own helper, on its shallow copy, in that order."""
    var fitted = _typed_step(steps, 0, "need")
    var mode_step = _typed_step(steps, 3, "mode")
    var kernel_step = _typed_step(steps, 4, "kernel")
    var table_step = _typed_step(steps, 5, "class_table")
    var x_step = _typed_step(steps, 6, "array")
    var meta_step = _typed_step(steps, 7, "i8")
    var fields = py_call(builtin_types()[].t_dict, admitted)
    _schema_gp_state(fields, steps, context)
    if not _schema_has(fields, fitted[1]):
        _schema_fail(fitted[2], fitted[3], name)
    var fast = String(py=_schema_mode(fields, mode_step[2], context)) == "fast"
    var nodes = Python.dict()
    _schema_kernel(fields, kernel_step, nodes, name, context)
    var classes = _schema_class_table(_schema_value(fields, table_step[2], name), table_step[3], table_step[4], context)
    var x = _schema_value(fields, x_step[2], name)
    var ints = List[Int]()
    var items = meta_step[2]
    for i in range(len(items)):  # driver-loop: over the fixed items of one saved metadata vector
        ints.append(_schema_whole(fields, items[i], name, context))
    var stacked = List[PythonObject]()
    for k in range(8, 12):  # driver-loop: over the format's four stacked per-class members (y, L, pi, wsr)
        stacked.append(_schema_stack(fields, _typed_step(steps, k, "stack"), name, context))
    var each = List[PythonObject]()
    for k in range(12, 15):  # driver-loop: over the format's three per-class vectors (lml, n_iter, nb)
        each.append(_schema_each(fields, _typed_step(steps, k, "each"), name, context))
    var names: List[String] = ["L", "classes", "kinds", "kparams", "lml", "ls", "ls_len", "n_iter", "nb", "pi", "wsr",
                               "x", "y"]
    var values: List[PythonObject] = [stacked[1], classes, nodes[kernel_step[4]], nodes[kernel_step[5]], each[0],
                                      nodes[kernel_step[7]], nodes[kernel_step[6]], each[1], each[2], stacked[2],
                                      stacked[3], x, stacked[0]]
    return _typed_write("gpc", path, names, values, name, fast, ints, List[Float64](), context)


def _typed_at_int(fields: PythonObject, field: String, index: Int, name: String, context: PythonObject) raises -> Int:
    """An `("int", (field, index))` item (`_schema_whole`; its label is `field`)."""
    return _schema_int(_schema_value(fields, Python.tuple(field, index), name), field, context)


def _typed_at_float(fields: PythonObject, field: String, index: Int, name: String,
                    context: PythonObject) raises -> Float64:
    """A `("float", (field, index))` item (`_schema_real`)."""
    return _schema_float(_schema_value(fields, Python.tuple(field, index), name), context)


def _typed_save_kernel(fields: PythonObject, path: PythonObject, name: String, context: PythonObject,
                       word: String) raises -> PythonObject:
    """KernelRidge, Nystroem, RBFSampler (python/mojolearn/kernel_methods.py):
    fitted, the arrays (KernelRidge's dual by its `flat` step), hyper, meta,
    then head LAST (these schemas end with it: the mode refusal comes after
    every array and meta read, as before)."""
    var names = List[String]()
    var values = List[PythonObject]()
    var reals = List[Float64]()
    var ints = List[Int]()
    if word == "kernel_ridge":
        _typed_fitted(fields, "dual_coef_", name)
        var x_fit = _typed_field(fields, "X_fit_", name)
        var dual = _typed_flat(fields, "dual_coef_", name, context)
        for i in range(2, 5):  # driver-loop: over the fixed kernel parameter words
            reals.append(_typed_at_float(fields, "_kernel_params", i, name, context))
        ints.append(_typed_dim(fields, "X_fit_", 0, name, context))
        ints.append(_typed_int(fields, "n_features_in_", name, context))
        ints.append(_typed_int(fields, "n_targets_", name, context))
        ints.append(_typed_at_int(fields, "_kernel_params", 0, name, context))
        ints.append(_typed_at_int(fields, "_kernel_params", 1, name, context))
        ints.append(_typed_int(fields, "info_", name, context))
        ints.append(1 if _typed_bool(fields, "_squeeze", name, context) else 0)
        names = ["dual", "x_fit"]
        values = [dual, x_fit]
    elif word == "nystroem":
        _typed_fitted(fields, "components_", name)
        var components = _typed_field(fields, "components_", name)
        var indices = _typed_field(fields, "component_indices_", name)
        var normalization = _typed_field(fields, "normalization_", name)
        var eigenvalues = _typed_field(fields, "eigenvalues_", name)
        var eigenvectors = _typed_field(fields, "eigenvectors_", name)
        reals.append(_typed_at_float(fields, "_kernel_params", 2, name, context))
        reals.append(_typed_at_float(fields, "_kernel_params", 3, name, context))
        ints.append(_typed_dim(fields, "components_", 0, name, context))
        ints.append(_typed_dim(fields, "components_", 1, name, context))
        ints.append(_typed_at_int(fields, "_kernel_params", 0, name, context))
        ints.append(_typed_at_int(fields, "_kernel_params", 1, name, context))
        ints.append(_typed_at_int(fields, "_kernel_params", 4, name, context))
        ints.append(_typed_int(fields, "sweeps_", name, context))
        names = ["component_indices", "components", "eigenvalues", "eigenvectors", "normalization"]
        values = [indices, components, eigenvalues, eigenvectors, normalization]
    else:
        _typed_fitted(fields, "random_weights_", name)
        var weights = _typed_field(fields, "random_weights_", name)
        var offset = _typed_field(fields, "random_offset_", name)
        reals.append(_typed_at_float(fields, "_params", 0, name, context))
        reals.append(_typed_float(fields, "sigma_", name, context))
        reals.append(_typed_float(fields, "scale_", name, context))
        ints.append(_typed_dim(fields, "random_weights_", 0, name, context))
        ints.append(_typed_dim(fields, "random_weights_", 1, name, context))
        ints.append(_typed_at_int(fields, "_params", 1, name, context))
        names = ["random_offset", "random_weights"]
        values = [offset, weights]
    var fast = _typed_mode(fields, context)
    return _typed_write(word, path, names, values, name, fast, ints, reals, context)


def _typed_index_steps(steps: PythonObject, ivf: Bool) raises:
    """The registered steps of an index format, checked before any field is
    read: only the kinds its writer reads, the head once, the vectors its
    writer names once each (IVFIndex `meta`; an x_ann index `params` and
    `fitted`), IVFIndex's tag, no member name twice. A schema edited without
    its writer refuses here, before the file is opened."""
    var b = builtin_types()
    var right = py_type(steps) is b[].t_tuple
    var seen = List[String]()
    var k = 0
    while right and k < len(steps):  # driver-loop: over the fixed save steps of one class
        var step = steps[k]
        k += 1
        if py_type(step) is not b[].t_tuple or len(step) < 2 or py_type(step[0]) is not b[].t_str:
            right = False
            break
        var kind = String(step[0])
        if kind == "need" or kind == "need_either":
            continue
        if py_type(step[1]) is not b[].t_str:
            right = False
            break
        var member = String(step[1])
        if kind == "format":
            right = member == "format" and len(step) == 3 and py_type(step[2]) is b[].t_str
            if right and ivf:
                right = String(step[2]) == ARCHIVE_IVF_FORMAT
        elif kind == "estimator":
            right = member == "estimator"
        elif kind == "mode":
            right = member == "numeric_mode"
        elif kind == "i8":
            right = member == "meta" if ivf else (member == "params" or member == "fitted")
        else:
            right = kind == "array" or kind == "device_array"
        for i in range(len(seen)):  # small-loop(members): a format's fixed member list
            right = right and seen[i] != member
        seen.append(member)
    var wanted: List[String] = ["format", "estimator", "numeric_mode"]
    if ivf:
        wanted.append("meta")
    else:
        wanted.append("params")
        wanted.append("fitted")
    for i in range(len(wanted)):  # small-loop(the head and vector members)
        var held = False
        for j in range(len(seen)):  # small-loop(members): a format's fixed member list
            held = held or seen[j] == wanted[i]
        right = right and held
    if not right:
        raise Error("RuntimeError: the save schema does not hold the steps its writer reads")


def _typed_save_index(fields: PythonObject, steps: PythonObject, path: PythonObject, name: String,
                      context: PythonObject, ivf: Bool) raises -> PythonObject:
    """IVFIndex (`ivf`, python/mojolearn/_ivf_impl.py) and the four x_ann
    indexes (python/mojolearn/_expansion_ann.py `_ann_save_schema`). These
    formats are described by the classes' tables, which the registered steps
    and the reader's layout (`host_archive_ann_layouts`) both come from, so
    the steps are READ here in their order, each by the interpreter's own arm:
    the `need` / `need_either` refusals, the mode, every vector item by
    `_schema_whole` (the `strict` / CagraIndex seed refusals in their words),
    each array by `_schema_value`, a device-held array by
    `_schema_device_array` (unchanged: one export, GIL held, before the file
    is opened). Then the file, the arrays unpacked in name order (the old
    unpack order) and ONE core writer call."""
    _typed_index_steps(steps, ivf)
    var tag = String("")
    var fast = False
    var params = List[Int]()
    var fitted = List[Int]()
    var meta = List[Int]()
    var names = List[String]()
    var values = List[PythonObject]()
    for k in range(len(steps)):  # driver-loop: over the fixed save steps of one class
        var step = steps[k]
        var kind = String(step[0])
        if kind == "need":
            if not _schema_has(fields, step[1]):
                if len(step) == 6 and _schema_has(fields, step[4]):
                    _schema_fail(step[2], step[5], name)
                _schema_fail(step[2], step[3], name)
        elif kind == "need_either":
            if not _schema_has(fields, step[1]) and not _schema_has(fields, step[2]):
                _schema_fail(step[3], step[4], name)
        elif kind == "format":
            tag = String(step[2])
        elif kind == "mode":
            fast = String(py=_schema_mode(fields, step[2], context)) == "fast"
        elif kind == "i8":
            var items = step[2]
            var words = List[Int]()
            for i in range(len(items)):  # driver-loop: over the fixed elements of one saved metadata vector
                words.append(_schema_whole(fields, items[i], name, context))
            var member = String(step[1])
            if member == "meta":
                meta = words^
            elif member == "params":
                params = words^
            else:
                fitted = words^
        elif kind == "array":
            names.append(String(step[1]))
            values.append(_schema_value(fields, step[2], name))
        elif kind == "device_array":
            names.append(String(step[1]))
            values.append(_schema_device_array(fields, step, name, context))
    # The arrays in name order (String byte order, the old writer's `sort`).
    var order = List[Int]()
    for i in range(len(names)):  # small-loop(members): the format's saved arrays
        var at = len(order)
        for j in range(len(order)):  # small-loop(members): the format's saved arrays
            if names[i] < names[order[j]]:
                at = j
                break
        order.insert(at, i)
    var sorted_names = List[String]()
    var sorted_values = List[PythonObject]()
    for i in range(len(order)):  # small-loop(members): the format's saved arrays
        sorted_names.append(names[order[i]].copy())
        sorted_values.append(values[order[i]])
    var io = _typed_begin(path, context)
    var pins = List[PythonObject]()
    var members = List[NativeArchiveMember]()
    try:
        var admitted = _typed_admit(sorted_names, sorted_values, context, pins)
        if ivf:
            members = native_archive_ivf_members(admitted^, name, fast, meta)
        else:
            members = native_archive_ann_members(admitted^, tag, name, fast, params, fitted)
        _archive_pack_members(io[0], io[1], members)
    finally:
        _typed_end(io)
        _ = pins
        _ = members
    _ = values
    _ = sorted_values
    return path


def _typed_save(word: String, model: PythonObject, fields: PythonObject, steps: PythonObject, path: PythonObject,
                name: String, context: PythonObject) raises -> PythonObject:
    """The core writer the class registered (`native=` word)."""
    if word == "ann" or word == "ivf":
        return _typed_save_index(fields, steps, path, name, context, word == "ivf")
    if word == "kernel_ridge" or word == "nystroem" or word == "rbf_sampler":
        return _typed_save_kernel(fields, path, name, context, word)
    if word == "iforest":
        return _typed_save_iforest(model, fields, path, name, context)
    if word == "gpr":
        return _typed_save_gpr(fields, steps, path, name, context)
    if word == "gpc":
        return _typed_save_gpc(fields, steps, path, name, context)
    if word == "svc":
        return _typed_save_svc(fields, path, name, context)
    if word == "arima":
        return _typed_save_arima(fields, path, name, context)
    if word == "umap":
        return _typed_save_umap(fields, path, name, context)
    if word == "knn" or word == "knn_classifier" or word == "knn_regressor":
        return _typed_save_knn(fields, path, name, context,
                               1 if word == "knn_classifier" else (2 if word == "knn_regressor" else 0))
    if word == "kmeans":
        return _typed_save_kmeans(fields, steps, path, name, context)
    if word == "agglomerative":
        return _typed_save_agglomerative(fields, steps, path, name, context)
    if word == "logistic":
        return _typed_save_logistic(fields, path, name, context)
    if word == "spectral":
        return _typed_save_spectral(fields, path, name, context)
    if word == "radius":
        return _typed_save_radius(fields, path, name, context)
    if word == "embedding":
        return _typed_save_embedding(fields, path, name, context)
    if word == "holtwinters":
        return _typed_save_holtwinters(fields, path, name, context)
    if word == "svr":
        return _typed_save_svr(fields, path, name, context)
    if word == "hdbscan":
        return _typed_save_hdbscan(fields, path, name, context)
    if word == "gbdt":
        return _typed_save_gbdt(fields, path, name, context)
    if word == "kde":
        return _typed_save_kde(fields, path, name, context)
    if word == "dbscan":
        return _typed_save_dbscan(fields, path, name, context)
    if word == "gmm":
        return _typed_save_gmm(fields, path, name, context)
    if word == "pca" or word == "tsvd":
        return _typed_save_decomposition(fields, path, name, context, word == "pca")
    if word == "cd":
        return _typed_save_cd(fields, path, name, context)
    if word == "forest" or word == "tree" or word == "extratrees":
        return _typed_save_forest(fields, path, name, context, word == "tree", word == "extratrees")
    raise Error("RuntimeError: unknown native save writer " + word)


def archive_schema_save(model: PythonObject, path: PythonObject, context: PythonObject) raises -> PythonObject:
    """`model.save(path)` for a class with a connected save schema."""
    # Validate connected class descriptors and dictionary keys before lookup
    # or reading any saved field; no __dict__ property or metaclass hook runs.
    var admitted = classical_family_admit(model)
    var cls = py_type(model)
    var schemas = context["archive_save_schemas"]
    var owner = _schema_owner(cls, schemas)
    if owner is None:
        raise Error("TypeError: " + String(cls.__name__) + " has no connected save schema")
    var steps = py_item(schemas, owner)
    # A fitted field may be an ndarray when the caller loaded NumPy.
    classical_connect_numpy(context)
    if py_type(steps) is py_type(PythonObject("")):
        if String(steps) == "native_cholesky":
            return _cholesky_archive_save(model, admitted, path, context)
        raise Error("TypeError: unsupported native saved schema")
    # The format's core writer when the matched class registered one (one
    # dictionary read per save).
    var writers = py_get(context, PythonObject("archive_save_writers"))
    if writers is not None:
        var word = py_get(writers, owner)
        if word is not None:
            return _typed_save(String(py=word), model, admitted, steps, path, String(cls.__name__), context)
    # A shallow copy: "choice" steps add derived fields, never to the model.
    var fields = py_call(builtin_types()[].t_dict, admitted)
    _schema_gp_state(fields, steps, context)
    var values = Python.dict()
    _schema_run(model, fields, steps, values, String(cls.__name__), context)
    return classical_archive_write(path, values, context)
