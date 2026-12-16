# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FORECAST SCHEMA'S PARAMETER HOOK (lane AUDIT-GEN, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16, FILE FIX
"none_rule intercept_unless_differenced" of core/schema/forecast.json): ARIMA `trend` as the member's intercept word
(the param's pack word, forecast.json word 8: the door's `k_`).

The door's arithmetic (bindings/arima_lifecycle_pyapi_door.mojo :75-86 `arima_initialize`, at construction, after
`order` and `seasonal_order` were read):
  None            -> 0 when order[1] + seasonal_order[1] (d + D) is nonzero, else 1 (statsmodels' rule: an intercept
                     unless the model differences)
  a str (lower()) -> 'c' 1, 'n' 0, any other: the param's enum_text ("trend is refused; use None, 'n' or 'c'. ...")
  any other kind  -> the param's kind texts, before the hook runs ("trend must be None, 'n' or 'c'; ...")
No cond test reads a tuple's element, so the None rule is this hook (SCHEMA-GEN DEVIATION 8).

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Python-free; once per construction, never per row. Serial by nature.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
    SCHEMA_PACK_NONE,
)
from core.member_schema_text import schema_param_index, schema_word_put, schema_hook_refuse, schema_text_format

#: core/schema/forecast.json "trend" pack word (the door's intercept `k_`), when the generator leaves the hook none
comptime _ARIMA_TREND_WORD = 8


def _second(finals: List[SchemaValue], at: Int) -> Float64:
    """Element 1 of a tuple param's final value (order[1] = d, seasonal_order[1] = D); 0 when it has none (a value
    the param's own checks refuse before this hook is reached)."""
    if at < 0 or at >= len(finals):
        return 0.0
    ref v = finals[at]
    if (v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY) and len(v.numbers) > 1:
        return v.numbers[1]
    return 0.0


def arima_trend_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                     validate: Bool) raises:
    """ARIMA trend (module note): the intercept word."""
    ref p = e.params[at]
    var value = finals[at].copy()
    var intercept = 0.0
    if value.kind == SCHEMA_VALUE_NONE:
        var differenced = _second(finals, schema_param_index(e, "order")) + _second(
            finals, schema_param_index(e, "seasonal_order"))
        intercept = 0.0 if differenced != 0.0 else 1.0
    elif value.kind == SCHEMA_VALUE_TEXT:
        var name = value.text.lower()
        if name == "c":
            intercept = 1.0
        elif name != "n":
            _ = schema_hook_refuse(validate, schema_text_format(p.enum_text, value, e.name))
            return
    else:
        # a kind the kind texts let through (none do today): the door's words for a non-str
        if value.kind < len(p.kind_texts) and p.kind_texts[value.kind].byte_length() > 0:
            _ = schema_hook_refuse(validate, schema_text_format(p.kind_texts[value.kind], value, e.name))
        return
    schema_word_put(words, p.index if p.pack != SCHEMA_PACK_NONE else _ARIMA_TREND_WORD, intercept)
