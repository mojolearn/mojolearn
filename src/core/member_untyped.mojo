# SPDX-License-Identifier: Apache-2.0
"""AN UNTYPED DOUBLE, READ BY THE PARAMETER'S VALUE TYPE (lane adapters-thin, 2026-12-09; adapters-dedup-INVENTORY rows
25-26; capi/mojolearn_core.h MOJOLEARN_VALUE_UNTYPED 1024). R and MATLAB have no int literal (8 is a double), so each
adapter decided by hand whether a whole double given to a parameter is an int or a float (r/mojolearn/R/model.R
`.ml_values`, matlab/mojolearn/+mojolearn/private/mojolearn_mex.c `ml_value_of`), from the manifest's value type:

    a WHOLE finite double given to a parameter whose value type takes an int is an INT when the type takes no float or
    |v| > 1, else it stays a FLOAT (max_features = 1 is the fraction 1.0, max_features = 3 the count 3)

That rule now lives here, verbatim, once. The adapter ors MOJOLEARN_VALUE_UNTYPED into the FLOAT kind of a top-level
named value; capi `_c_named_into` decodes it as a FLOAT marked untyped (`integer` = UNTYPED_MARK, a word no FLOAT
carries otherwise: a FLOAT reads `number`); the schema reader resolves it where every given value meets its parameter
(core/member_schema.mojo `_finals`), and get_param answers the resolved kind. The int / float words of the type: the
param's `untyped_rule` (GEN writes it where the stated value type differs from what kind_texts imply), else derived
from kind_texts (INT / FLOAT taken: their text is ""). Inside a TREE each adapter keeps its own reading (open decision 3).

Cost: one compare per given value (`untyped_marked`); the rule only for a marked value, once per construction or call.
"""
from core.member_schema_types import SchemaValue, SchemaParam, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT
from core.member_schema_types import SCHEMA_VALUE_NUMBERS  # lane core10 (J2: an untyped scalar as a list of one)
# lane core-forms (B5): an untyped CONTAINER (a numeric array, a text) read by the parameter's stated value type
from core.member_schema_types import (
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_OBJECT, SCHEMA_INTEGERS_BOOLS, SCHEMA_UNTYPED_ARRAY,
    SCHEMA_UNTYPED_LIST, SCHEMA_UNTYPED_TUPLE, SCHEMA_UNTYPED_INTEGERS, SCHEMA_UNTYPED_BOOLS_MASK, SCHEMA_UNTYPED_TEXTS,
    SCHEMA_UNTYPED_STR,
)

#: the `integer` word of a FLOAT decoded from MOJOLEARN_VALUE_UNTYPED ("uTypedNo" read as bytes; no FLOAT carries it).
#: Lane core-forms (B5): also the word of an untyped NUMBERS / ARRAY / TEXT value (capi `_c_named_into`)
comptime UNTYPED_MARK = Int64(0x7554797065644E6F)
#: lane core-forms (B5): the word of an untyped numeric array given with a BOOL element dtype (a logical vector)
comptime UNTYPED_BOOLS_MARK = Int64(0x7554797065644E62)


@always_inline
def untyped_marked(value: SchemaValue) -> Bool:
    """A value decoded from MOJOLEARN_VALUE_UNTYPED, not yet resolved: a FLOAT, or (lane core-forms, B5) a numeric
    container (NUMBERS / ARRAY: a described array of any real, integer or bool dtype) or a TEXT."""
    if value.integer == UNTYPED_MARK:
        return (value.kind == SCHEMA_VALUE_FLOAT or value.kind == SCHEMA_VALUE_NUMBERS
                or value.kind == SCHEMA_VALUE_ARRAY or value.kind == SCHEMA_VALUE_TEXT)
    return value.integer == UNTYPED_BOOLS_MARK and (value.kind == SCHEMA_VALUE_NUMBERS
                                                   or value.kind == SCHEMA_VALUE_ARRAY)


def _untyped_container(p: SchemaParam, value: SchemaValue) -> SchemaValue:
    """An untyped CONTAINER read by `p`'s stated value type (lane core-forms, B5; the rule R's `.ml_values` and MATLAB's
    `ml_value_of` each kept, merged: where they disagreed R's is taken, see below). Parts: `p.untyped_parts`.
      a TEXT                       a TEXTS list of one where the type takes "texts" and not "str" (MATLAB's rule; R
                                   sends several texts as TEXTS itself), else the TEXT
      a bool array                 INTEGERS marked BOOLS (a mask) where the type takes "integers" / "bools_mask"
      an integer array             INTEGERS (exact) where the type takes an array, list, tuple, integers or a mask
      a real array                 for a mask the float ARRAY it is (the old Python package refused a float array
                                   there in its words, "... got dtype <f8": MATLAB's reading, not R's; audit
                                   core-forms); INTEGERS (each a whole number, else refused) for "integers" /
                                   positions without an array / list / tuple form; else ARRAY where the type takes
                                   "array", NUMBERS where it takes "tuple" / "list"
      anything else                an OBJECT value: the parameter's own kind refusal (in its words) at its stage
    Once per marked value."""
    var parts = p.untyped_parts
    if value.kind == SCHEMA_VALUE_TEXT:
        var out = value.copy()
        out.integer = Int64(0)
        if (parts & SCHEMA_UNTYPED_TEXTS) != 0 and (parts & SCHEMA_UNTYPED_STR) == 0:
            var items: List[String] = [value.text.copy()]
            out.texts = items^
        return out^
    var bools = value.integer == UNTYPED_BOOLS_MARK
    var exact = len(value.exact) > 0
    var listy = (parts & (SCHEMA_UNTYPED_ARRAY | SCHEMA_UNTYPED_LIST | SCHEMA_UNTYPED_TUPLE)) != 0
    var mask = (parts & SCHEMA_UNTYPED_BOOLS_MASK) != 0
    var integers = (parts & SCHEMA_UNTYPED_INTEGERS) != 0 or p.positions
    var out = value.copy()
    out.integer = Int64(0)
    if bools and (integers or mask):
        out.integer = Int64(SCHEMA_INTEGERS_BOOLS)
        return out^
    if exact and (listy or integers or mask):
        return out^  # (the INTEGERS form: NUMBERS / ARRAY with its exact elements)
    if not exact and mask:
        # audit core-forms (R and MATLAB disagreed; the old Python package decides: bindings/prep_scprep_native_door.mojo
        # `_column_indices` at 216b2387dc took '|b1' or '<i8' / '<i4' only and refused a float array "TypeError: columns
        # must be a boolean mask or integer column indices, got dtype <f8"): a REAL array given to a mask parameter is the
        # float array it is, refused by the parameter's own reading in those words (x_prep/prep_schema_hooks.mojo
        # `rowtotal_columns_hook`), never turned into indices (the lane had taken R's reading)
        out.kind = SCHEMA_VALUE_ARRAY
        out.exact = List[Int64]()
        return out^
    if not exact and integers and not listy:
        var whole = List[Int64](capacity=len(value.numbers))
        for k in range(len(value.numbers)):  # small-loop(the value's elements, once per marked value)
            var x = value.numbers[k]
            if not (x == x and x > -9.2e18 and x < 9.2e18 and Float64(Int64(x)) == x):
                return SchemaValue(SCHEMA_VALUE_OBJECT, 0.0, String("a numeric array holding a value that is not a "
                    + "whole number"))
            whole.append(Int64(x))
        out.exact = whole^
        return out^
    if (parts & SCHEMA_UNTYPED_ARRAY) != 0:
        out.kind = SCHEMA_VALUE_ARRAY
        out.exact = List[Int64]()
        return out^
    if (parts & (SCHEMA_UNTYPED_TUPLE | SCHEMA_UNTYPED_LIST)) != 0:
        out.kind = SCHEMA_VALUE_NUMBERS
        out.cols = 0
        out.exact = List[Int64]()
        return out^
    return SchemaValue(SCHEMA_VALUE_OBJECT, 0.0, String("a numeric array"))


def untyped_rule(p: SchemaParam) -> Int:
    """The int / float words of `p`'s value type: 1 an int and no float, 2 both, 0 no int."""
    if p.untyped_rule >= 0:
        return p.untyped_rule
    if len(p.kind_texts) <= SCHEMA_VALUE_FLOAT:
        return 0
    if p.kind_texts[SCHEMA_VALUE_INT].byte_length() > 0:
        return 0
    return 2 if p.kind_texts[SCHEMA_VALUE_FLOAT].byte_length() == 0 else 1


def untyped_resolve(p: SchemaParam, value: SchemaValue) -> SchemaValue:
    """`value` (marked untyped) as the R / MATLAB rule reads it for `p` (module note): an INT of its exact value, or the
    FLOAT unmarked; an untyped container by `_untyped_container` (lane core-forms, B5). Once per marked value."""
    if value.kind != SCHEMA_VALUE_FLOAT:
        return _untyped_container(p, value)
    var x = value.number
    var rule = untyped_rule(p)
    var whole = x == x and x - x == 0.0 and x > -9.2e18 and x < 9.2e18 and Float64(Int(x)) == x
    if (len(p.kind_texts) > SCHEMA_VALUE_NUMBERS and p.kind_texts[SCHEMA_VALUE_NUMBERS].byte_length() == 0
            and p.kind_texts[SCHEMA_VALUE_INT].byte_length() > 0 and p.kind_texts[SCHEMA_VALUE_FLOAT].byte_length() > 0):
        # lane core10 (item 2, J2: R's / MATLAB's scalar is a vector of length one): a parameter that takes only a LIST
        # of numbers (no scalar) reads the untyped double as the list of it, its exact int too when whole (an INT_LIST);
        # Python never sends an untyped value, so its own refusal of a scalar there is unchanged
        var one: List[Float64] = [x]
        var listed = SchemaValue(one^)
        if whole:
            listed.exact = [Int64(Int(x))]
        listed.text = value.text.copy()
        return listed^
    if rule != 0 and whole and (rule == 1 or x > 1.0 or x < -1.0):
        return SchemaValue(SCHEMA_VALUE_INT, x, Int64(Int(x)), value.text.copy())
    var out = value.copy()
    out.integer = Int64(0)
    return out^


def untyped_resolve_given(e: SchemaEstimator, keys: List[String], mut values: List[SchemaValue]):
    """Every marked value of a state's named values resolved by its parameter, IN PLACE, where the record keeps them
    (thin-core audit: core/member_host_door.mojo `_made_record`, so every later reader of the record's values, the model
    save, get_params, clone and set_params' rebuild, sees the resolved INT / FLOAT, never the mark; was resolved only
    in `_finals` and get_param). One compare per value; a name scan only for a marked one; once per construction."""
    for k in range(len(values)):  # small-loop(the state's named values, once per construction)
        if not untyped_marked(values[k]):
            continue
        for j in range(len(e.params)):  # small-loop(the estimator's parameters, for a marked value only)
            if k < len(keys) and e.params[j].name == keys[k]:
                values[k] = untyped_resolve(e.params[j], values[k])
                break
