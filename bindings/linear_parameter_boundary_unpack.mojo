# SPDX-License-Identifier: Apache-2.0
"""Unpack Ridge / LinearRegression options. The Python values are read as schema values here; the CORE SCHEMA
(core/schema/linear.json through core/member_schema.mojo, the one implementation the C path uses) checks them in
this door's order with this door's words and packs the member's NEW words (lane CAPI, 2026-12-05: the door's own
status / error calls and its word lists are gone).

What stays here, and why: reading a Python object (a str alpha is a TEXT value; Python's float() of any other
alpha, whose failure words are Python's own; the repr of a non-str solver; normalize's truthiness, read only after
alpha and solver passed, as before, so a raising __bool__ keeps its position). Each stage is one `schema_check`."""
from std.python import PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type
from core.member_schema import schema_check, schema_pack
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT
from core.member_schema_table import SCHEMA_INDEX_RIDGE, SCHEMA_INDEX_LINEARREGRESSION


def linear_ridge_parameters_values(alpha_object: PythonObject, solver: PythonObject,
    normalize: PythonObject) raises -> Float64:
    """Ridge's alpha, solver and normalize admitted in the door's order (alpha, then solver, then normalize);
    returns alpha. The refusal texts are the schema's (core/member_schema_table.mojo SCHEMA_TEXT_RIDGE_*)."""
    var b = native_loaded_module("builtins")
    var keys = List[String]()
    var values = List[SchemaValue]()
    var alpha = Float64(0.0)
    keys.append(String("alpha"))
    if py_type(alpha_object) is b.str:
        # A string is not a numeric alpha (Float64's string parser would admit values the public comparison
        # contract refuses): the schema's TEXT refusal.
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String(alpha_object)))
    else:
        try:
            alpha = Float64(py=alpha_object)
        except problem:
            raise Error("TypeError: " + String(problem))
        # Python's str() of the given object is the refusal's display; read only when it refuses.
        var display = String(py_call(b.str, alpha_object)) if alpha < 0.0 else String("")
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, alpha, display^))
    keys.append(String("solver"))
    if py_type(solver) is b.str:
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String(solver)))
    else:
        # Any other object is refused by the schema with its repr (read only for this refused case).
        values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, String(py_call(b.repr, solver))))
    schema_check(SCHEMA_INDEX_RIDGE, keys, values)
    var stage = List[String]()
    stage.append(String("normalize"))
    var flag = List[SchemaValue]()
    flag.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if Bool(py=normalize) else 0.0, String("")))
    schema_check(SCHEMA_INDEX_RIDGE, stage, flag)
    return alpha


def linear_member_words(ridge: Bool, intercept: Bool, alpha: Float64) raises -> List[Float64]:
    """The member's NEW words [kind, fit_intercept, alpha] packed by the core schema (the C path's packing);
    alpha (Ridge) and the options were admitted already, so nothing is refused here. Once per fit / plan."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    keys.append(String("fit_intercept"))
    values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if intercept else 0.0, String("")))
    if ridge:
        keys.append(String("alpha"))
        values.append(SchemaValue(SCHEMA_VALUE_FLOAT, alpha, String("")))
    var packed = schema_pack(SCHEMA_INDEX_RIDGE if ridge else SCHEMA_INDEX_LINEARREGRESSION, keys, values)
    return packed.words.copy()


def classical_ridge_parameters(fields: PythonObject) raises:
    _ = linear_ridge_parameters_values(fields["alpha"], fields["solver"], fields["normalize"])
