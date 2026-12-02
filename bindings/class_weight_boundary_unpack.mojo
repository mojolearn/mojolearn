# SPDX-License-Identifier: Apache-2.0
"""Exact dictionary/scalar UNPACK for native class-weight plans."""
from std.memory import bitcast
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_cpython_table import cpython_table
from bindings.cpython_borrowed_pack import borrowed_item
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_get
from bindings.label_admission_native_unpack import labels_admit_primitive, labels_primitive_kind
from bindings.sequential_admission_door import _one_of
from bindings.native_scalar_decode_unpack import native_scalar_buffer_dtype
from core.class_weight_plan import ClassWeightInputs, class_weight_kind, class_weight_value, class_weight_dict_refused
from bindings.class_weight_absent_unpack import class_weight_absent_message

comptime CLASS_WEIGHT_CLASSICAL = 0
comptime CLASS_WEIGHT_SVC = 1
comptime CLASS_WEIGHT_TREES = 2


def class_weight_admit_dictionary[Values: Bool = True](value: PythonObject, context: PythonObject) raises:
    # PyDict_Next reads the admitted native dict storage. Admit keys/values before any
    # class hashing or numeric conversion, retaining the original refusal order.
    # Native List storage, not Array (smoke-triage C01 pattern, reproduced on the Mac
    # in an optimized Mojo 1.2 build): an Array whose address goes to a callee as an
    # Int reads back its fill words afterwards (PyDict_Next looked empty).
    var cursor = List[Int](length=1, fill=0)
    var items = List[PyObjectPtr](length=2, fill=PyObjectPtr())
    var api = cpython_table()
    while api[].PyDict_Next(value._obj_ptr, Int(cursor.unsafe_ptr()),
                           Int(items.unsafe_ptr()), Int(items.unsafe_ptr() + 1)):
        _ = labels_admit_primitive(PythonObject(from_borrowed=items[0]), context)
        comptime if Values:
            _ = labels_admit_primitive(PythonObject(from_borrowed=items[1]), context)
    _ = cursor^
    _ = items^
    _ = value


def class_weight_dictionary_values[Profile: Int = CLASS_WEIGHT_CLASSICAL](value: PythonObject, classes: PythonObject,
                                   context: PythonObject) raises -> ClassWeightInputs:
    # This is exact input-dictionary admission, before RUN. Keep the existing
    # set-difference semantics for every supported native numeric key, including
    # NumPy extended/weak comparisons and arbitrary-size integers. No private
    # Python container carries numerical weight state into RUN.
    var b = native_loaded_module("builtins")
    comptime if Profile == CLASS_WEIGHT_TREES:
        # Tree constructor admission also accepts exact pathlib objects for
        # unrelated options. Those keys still have Python hash/equality hooks;
        # only native label primitives may enter the key-set operation below.
        if not _one_of(py_type(value), context["mapping_types"]):
            raise Error("TypeError: class_weight requires an exact native dictionary")
        # Tree admission includes exact OrderedDict/defaultdict as well as
        # dict. Their native dictionary storage needs no user protocol, and
        # GetItemWithError keeps dict.get's no-default-factory semantics.
        class_weight_admit_dictionary[False](value, context)
    var keys = value
    comptime if Profile != CLASS_WEIGHT_TREES:
        keys = py_call(b.list, value)
    comptime if Profile == CLASS_WEIGHT_SVC:
        for i in range(len(keys)):  # exact dictionary key UNPACK, before hashing
            if labels_primitive_kind(py_type(keys[i]), context) == 0:
                raise Error("TypeError: class_weight keys must be native numbers or strings")
    var unknown = py_call(py_call(b.set, keys).difference, classes)
    if len(unknown) > 0:
        # Only when a key names no class: the classes it leaves unweighted
        # decide (core/class_weight_plan.mojo `class_weight_dict_refused`,
        # scikit-learn 1.9.1's rule). An accepted extra key is never looked up
        # below: the loop reads the dict at y's classes only.
        var unweighted = py_call(py_call(b.set, classes).difference, keys)
        if class_weight_dict_refused(len(unknown), len(unweighted)):
            # scikit-learn's words, naming the unweighted classes
            # (sklearn/utils/class_weight.py:114-120; lane mf-gate6: before it
            # "class_weight contains labels absent from y").
            raise Error(class_weight_absent_message(classes, value, b))
    var result = ClassWeightInputs()
    var is_tuple = py_type(classes) is b.tuple
    var api = cpython_table()
    ref cpy = Python().cpython()
    # lane loop-calls: resolved once before the loop (was one lookup per iteration): the tree profile's two type tables
    var tree_bool_types = PythonObject(None)
    var tree_scalar_types = PythonObject(None)
    comptime if Profile == CLASS_WEIGHT_TREES:
        tree_bool_types = py_get(context, "bool_types")
        tree_scalar_types = context["scalar_types"]
    for i in range(len(classes)):  # exact scalar UNPACK requires the GIL
        var key = borrowed_item(classes, i, is_tuple)
        var raw = api[].PyDict_GetItemWithError(value._obj_ptr, key)
        if not raw:
            if cpy.PyErr_Occurred():
                raise cpy.unsafe_get_error()
            result.append(1.0, True)
            continue
        var item = PythonObject(from_borrowed=raw)
        var cls = py_type(item)
        comptime if Profile == CLASS_WEIGHT_CLASSICAL:
            class_weight_kind(labels_admit_primitive(item, context))
        elif Profile == CLASS_WEIGHT_TREES:
            # Keep the tree family's existing exact scalar membership rather
            # than silently widening it to every label scalar alias.
            var is_bool = cls is b.bool or (tree_bool_types is not None and _one_of(cls, tree_bool_types))
            if is_bool or not (cls is b.int or cls is b.float or _one_of(cls, tree_scalar_types)):
                raise Error("class weights must be finite nonnegative real numbers")
        else:
            class_weight_kind(labels_primitive_kind(cls, context))
        var number = Float64(0)
        var exact_one = False
        if cls is b.float or cls is b.int:
            number = api[].PyFloat_AsDouble(raw)
            if cpy.PyErr_Occurred():
                raise cpy.unsafe_get_error()
            class_weight_value(number)
            # No other integer rounds to binary64 one: neighboring integers
            # differ by at least one, far beyond its rounding interval. Reuse
            # the required float conversion instead of another CPython call.
            exact_one = number == 1
        else:
            # Decode the exact NumPy scalar's buffer once. Native conversion
            # preserves binary64 rounding and exact source equality without
            # entering a NumPy numeric slot or a Python warning callback.
            var scalar = native_scalar_buffer_dtype(item, item.dtype)
            number = bitcast[DType.float64](scalar.real.float64_bits())
            class_weight_value(number)
            exact_one = scalar.equals_integer(1)
        result.append_validated(number, exact_one)
    _ = value
    _ = classes
    return result^
