# SPDX-License-Identifier: Apache-2.0
"""AN UNTYPED DOUBLE, READ BY THE PARAMETER'S VALUE TYPE (lane adapters-thin, 2026-12-09; adapters-dedup-INVENTORY rows
25-26; capi/mojolearn_core.h MOJOLEARN_VALUE_UNTYPED 1024). R and MATLAB have no int literal (8 is a double), so each
adapter decided by hand whether a whole double given to a parameter is an int or a float (r/mojolearn/R/model.R
`.ml_values`, matlab/mojolearn/+mojolearn/private/mojolearn_mex.c `ml_value_of_given`), from the manifest's value type:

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

#: the `integer` word of a FLOAT decoded from MOJOLEARN_VALUE_UNTYPED ("uTypedNo" read as bytes; no FLOAT carries it)
comptime UNTYPED_MARK = Int64(0x7554797065644E6F)


@always_inline
def untyped_marked(value: SchemaValue) -> Bool:
    """A FLOAT decoded from MOJOLEARN_VALUE_UNTYPED, not yet resolved."""
    return value.kind == SCHEMA_VALUE_FLOAT and value.integer == UNTYPED_MARK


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
    FLOAT unmarked. Once per marked value."""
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
