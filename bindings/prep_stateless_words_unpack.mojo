# SPDX-License-Identifier: Apache-2.0
"""The stateless preprocessing door's word helpers (`_repr`, `_int_like`, `_degrees`) and its column-major output
builder (`_take_f`), and (lane pyout-w4g-L6) `_fam`, `_pt_flags`, `quantile_subsample_rows`, moved unchanged from bindings/prep_stateless_native_door.mojo (lane pyout-w4f-L6). A leaf: it
imports no preprocessing door and no member boundary, so the member admission leaf
(providers/python/member_prep_route_unpack.mojo) and the public adapters the stateless door calls import it without
a module cycle (AGENTS.md part 6). Its importers: the stateless, encode and iterative-imputer doors, the Prep member
boundary, the PolynomialFeatures adapter."""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_get
from bindings.classical_arrays_door import classical_wrap_array
from bindings.py_scalars import builtin_types
from bindings.prep_entry_cache_unpack import prep_entry_word


def _repr(value: PythonObject) raises -> String:
    return String(py_call(native_loaded_module("builtins").repr, value))


def _int_like(value: PythonObject, context: PythonObject) raises -> Bool:
    # numbers.Integral without its Python __instancecheck__: Python ints
    # (bool included) and NumPy integer scalars when NumPy is connected.
    var b = native_loaded_module("builtins")
    if Bool(py=py_call(b.isinstance, value, b.int)):
        return True
    var integer = py_get(context, "integer")
    return integer is not None and Bool(py=py_call(b.isinstance, value, integer))


def _degrees(fields: PythonObject, context: PythonObject) raises -> Tuple[Int, Int]:
    var b = builtin_types()
    var degree = fields["degree"]
    var lo = 0
    var hi = 0
    if _int_like(degree, context):
        hi = Int(py=py_call(b[].t_int, degree))
    else:
        var pair = py_call(b[].t_tuple, degree)
        if len(pair) != 2:
            raise Error("mojolearn: invalid degree " + _repr(degree))
        lo = Int(py=py_call(b[].t_int, pair[0]))
        hi = Int(py=py_call(b[].t_int, pair[1]))
    if hi < 0 or lo < 0 or lo > hi:
        raise Error("mojolearn: invalid degree " + _repr(degree))
    return (lo, hi)


def _take_f(storage: PythonObject, offset: Int, rows: Int, cols: Int, context: PythonObject) raises -> PythonObject:
    # The (rows, cols) column-major block p2m_transpose wrote, as an F-order Array.
    var b = builtin_types()
    var part = py_call(b[].t_memoryview, storage)[py_call(b[].t_slice, offset, offset + rows * cols)]
    var store = py_call(context["array_type"], "f")
    _ = py_call(store.frombytes, py_call(part.cast, "B"))
    return classical_wrap_array(store, Python.tuple(rows, cols), "<f4", "F", context["output_context"])


# Lane pyout-w4g-L6: the binding words `_fam` / `_pt_flags` and QuantileTransformer's subsample read moved unchanged
# from the stateless door, so the Prep member admission leaf and the Quantile / Power adapters import them without
# a module cycle.
def _fam(mode: PythonObject, entries: PythonObject) raises -> Int:
    # `_idn_fam`: the IDENTICAL binding's family switches, 0 on another tier.
    if String(mode) != "identical":
        return 0
    return prep_entry_word(entries, "x_prep_idn_fam")  # read once per binding


def _pt_flags(mode: PythonObject, entries: PythonObject) raises -> Int:
    # `_ptimpute_flags`: the FAST binding's x_prep_ptimpute_flags, else 0.
    if String(mode) != "fast":
        return 0
    return prep_entry_word(entries, "x_prep_ptimpute_flags")  # read once per binding


def quantile_subsample_rows(subsample: PythonObject) raises -> Int:
    """QuantileTransformer's subsample as its row count (-1: None), one body
    for the door's fit and the member's admission (lane mf-ens6).
    scikit-learn refuses a subsample below 1
    (sklearn/preprocessing/_data.py QuantileTransformer._parameter_constraints:
    "subsample": [Interval(Integral, 1, None, closed="left"), None]): refused
    here in its InvalidParameterError words."""
    if subsample is None:
        return -1
    var rows = Int(py=py_call(builtin_types()[].t_int, subsample))
    if rows < 1:
        raise Error("ValueError: The 'subsample' parameter of QuantileTransformer must be an int in the range "
                    + "[1, inf) or None. Got " + _repr(subsample) + " instead.")
    return rows
