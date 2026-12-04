# SPDX-License-Identifier: Apache-2.0
"""The encode door's shared parameter checks (`_truth`, `_is_str`, `_is_float`, `_is_nan_value`, `_real_like`,
`_float`), SimpleImputer's `missing_values` and median-route reads (`_missing_mark`, `_qselect`), the run
capabilities of an operation (`enc_caps`) and the family bit IDN_STATS_BLOCKED, moved unchanged from
bindings/prep_encode_native_door.mojo (lane pyout-w4g-L6). A leaf: it imports no preprocessing door and no member
boundary, so the Prep member admission leaf (providers/python/member_prep_route_unpack.mojo) and the public adapters
the encode door calls import them without a module cycle (AGENTS.md part 6). The encode door imports them back."""
from std.python import PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_get
from bindings.py_scalars import builtin_types
from bindings.py_typed_call import py_call_typed
from bindings.prep_entry_cache_unpack import prep_entry_text
from bindings.prep_owner_route_unpack import prep_route_caps
from bindings.x_prep_native_owner_door import xprep_caps
from bindings.x_prep_native_owner_run import XprepCaps


# x_prep_idn_fam bit 1: IDN_STATS_BLOCKED.
comptime IDN_STATS_BLOCKED = 1


def enc_caps(model: PythonObject, entries: PythonObject) raises -> XprepCaps:
    """The run capabilities of an estimator's operation, once per operation
    at UNPACK: from its device route when the route holds this selection
    (one record read, one pointer compare), else read from `entries` by name
    (`xprep_caps`). These are the reads `EncProg.run(entries, context, model)`
    makes; an operation that takes them here runs with `run_caps`, and its
    typed stage builder gets `has_out` as the plain `region` value."""
    var caps = prep_route_caps(model, entries)
    if caps.held:
        return caps
    return xprep_caps(entries)


def _truth(value: PythonObject) raises -> Bool:
    return Bool(py=py_call(builtin_types()[].t_bool, value))


def _is_str(value: PythonObject) raises -> Bool:
    var b = native_loaded_module("builtins")
    return Bool(py=py_call(b.isinstance, value, b.str))


def _is_float(value: PythonObject) raises -> Bool:
    var b = native_loaded_module("builtins")
    return Bool(py=py_call(b.isinstance, value, b.float))


def _is_nan_value(value: PythonObject) raises -> Bool:
    # `_is_nan_value`: a Python float (or subclass) that is NaN.
    if not _is_float(value):
        return False
    var v = Float64(py=value)
    return v != v


def _real_like(value: PythonObject, context: PythonObject) raises -> Bool:
    # numbers.Real without its Python __instancecheck__: Python ints, bools
    # and floats, and NumPy integer and floating scalars when connected.
    var b = native_loaded_module("builtins")
    if Bool(py=py_call(b.isinstance, value, b.int)) or Bool(py=py_call(b.isinstance, value, b.float)):
        return True
    var integer = py_get(context, "integer")
    if integer is not None and Bool(py=py_call(b.isinstance, value, integer)):
        return True
    var floats = py_get(context, "float_types")
    return floats is not None and Bool(py=py_call(b.isinstance, value, floats))


def _float(value: PythonObject) raises -> Float64:
    return Float64(py=py_call_typed(builtin_types()[].t_float, value))


def _missing_mark(missing: PythonObject) raises -> Tuple[Bool, Float64]:
    # UNPACK of `missing_values`: (a numeric value is marked NaN, the value);
    # nothing is marked for None or NaN.
    if missing is None or _is_nan_value(missing):
        return (False, 0.0)
    return (True, _float(missing))


def _qselect(mode: PythonObject, entries: PythonObject, context: PythonObject) raises -> Bool:
    # `_prep2_qselect(mode, 1)`: MOJOLEARN_X_PREP_FAST_QSELECT=1 (read at
    # import) on the FAST tier of a Metal device binding.
    if not Bool(py=context["prep_encode_qselect"]):
        return False
    var text = py_call(builtin_types()[].t_str, mode)
    if String(py_call(py_call(text.strip).lower)) != "fast":
        return False
    if py_get(entries, "x_prep_host_column") is not None:
        return False
    return prep_entry_text(entries, "x_prep_vendor") == "metal"  # read once per binding
