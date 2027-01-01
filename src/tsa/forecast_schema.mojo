# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FORECAST SCHEMA'S PARAMETER HOOK (lane AUDIT-GEN, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16, FILE FIX
"none_rule intercept_unless_differenced" of core/schema/forecast.json): ARIMA `trend` as the member's trend word
(the param's pack word, forecast.json word 8; core/arima_trend_word.mojo says what its bits are).

At construction, after `order` and `seasonal_order` were read (statsmodels 0.15.0 `prepare_trend_spec`):
  None            -> 0 when order[1] + seasonal_order[1] (d + D) is nonzero, else 1 (an intercept unless the model
                     differences)
  a str (lower()) -> 'n' 0, 'c' 1, 't' 2, 'ct' 3, 'ctt' 7, any other: the param's enum_text
  a list          -> bit j for every entry j above 0 (a zero or negative entry leaves its power out, as there)
  any other kind  -> the param's kind texts, before the hook runs
then a term of an order below d + D, the constant 'c' included, is refused in statsmodels' words
(`arima_trend_refuse_eliminated`).
No cond test reads a tuple's element, so the None rule is this hook (SCHEMA-GEN DEVIATION 8).

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Python-free; once per construction, never per row. Serial by nature.
"""
from core.arima_trend_word import (
    ARIMA_CONCENTRATES, ARIMA_FREE_AR, ARIMA_FREE_MA, ARIMA_KEEPS_DIFFERENCES, ARIMA_OFFSET_GREATEST, ARIMA_OFFSET_LEAST,
    ARIMA_TREND_MAX_POWER, arima_trend_check, arima_trend_count, arima_trend_refuse_eliminated, arima_trend_shifted,
)
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
    SCHEMA_PACK_NONE,
)
from core.member_schema_text import (
    schema_param_index, schema_word_put, schema_hook_refuse, schema_text_format, schema_number_of,
)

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


def _yes(e: SchemaEstimator, finals: List[SchemaValue], name: String, default: Bool) raises -> Bool:
    """The truth of a truthy param's final value as simple_differencing's is read below: a number that is not 0, a text."""
    var at = schema_param_index(e, name)
    if at < 0 or at >= len(finals):
        return default
    if finals[at].kind == SCHEMA_VALUE_TEXT:
        return finals[at].text.byte_length() > 0
    return finals[at].number != 0.0


def arima_trend_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                     validate: Bool) raises:
    """ARIMA trend (module note): the trend's word (core/arima_trend_word.mojo)."""
    ref p = e.params[at]
    var value = finals[at].copy()
    var trend = 0
    var d = _second(finals, schema_param_index(e, "order"))
    var seasonal_d = _second(finals, schema_param_index(e, "seasonal_order"))
    if value.kind == SCHEMA_VALUE_NONE:
        trend = 0 if d + seasonal_d != 0.0 else 1
    elif value.kind == SCHEMA_VALUE_TEXT:
        var name = value.text.lower()
        if name == "c":
            trend = 1
        elif name == "t":
            trend = 2
        elif name == "ct":
            trend = 3
        elif name == "ctt":
            trend = 7
        elif name != "n":
            _ = schema_hook_refuse(validate, schema_text_format(p.enum_text, value, e.name))
            return
    elif value.kind == SCHEMA_VALUE_NUMBERS or value.kind == SCHEMA_VALUE_ARRAY:
        for j in range(len(value.numbers)):  # small-loop(the polynomial's entries): entry j above 0 holds the power j
            if value.numbers[j] > 0.0:
                trend |= 1 << min(j, ARIMA_TREND_MAX_POWER + 1)
    else:
        # a kind the kind texts let through (none do today): the door's words for a non-str
        if value.kind < len(p.kind_texts) and p.kind_texts[value.kind].byte_length() > 0:
            _ = schema_hook_refuse(validate, schema_text_format(p.kind_texts[value.kind], value, e.name))
        return
    if validate:
        arima_trend_check(trend, Int(d), Int(seasonal_d))
        arima_trend_refuse_eliminated(trend, Int(d), Int(seasonal_d))
    # simple_differencing=False is one more bit of the word (core/arima_trend_word.mojo); nothing to keep without a difference
    var simple = schema_param_index(e, "simple_differencing")
    if (simple >= 0 and simple < len(finals) and d + seasonal_d != 0.0 and finals[simple].number == 0.0
            and finals[simple].kind != SCHEMA_VALUE_TEXT):
        trend |= ARIMA_KEEPS_DIFFERENCES
    # what the fit searches (lane w1289d), three bits more: each a yes or no whose own row reads it
    if not _yes(e, finals, "enforce_stationarity", True):
        trend |= ARIMA_FREE_AR
    if not _yes(e, finals, "enforce_invertibility", True):
        trend |= ARIMA_FREE_MA
    if _yes(e, finals, "concentrate_scale", False):
        trend |= ARIMA_CONCENTRATES
    # trend_offset (lane w1289c): where time starts, nothing to a model that holds no power of time. Its own row read it as a
    # whole number in the word's range
    var offset_at = schema_param_index(e, "trend_offset")
    if offset_at >= 0 and offset_at < len(finals) and arima_trend_count(trend) > 0:
        var offset = Int(schema_number_of(finals[offset_at], 1.0))
        if offset >= ARIMA_OFFSET_LEAST and offset <= ARIMA_OFFSET_GREATEST:
            trend |= arima_trend_shifted(offset)
    schema_word_put(words, p.index if p.pack != SCHEMA_PACK_NONE else _ARIMA_TREND_WORD, Float64(trend))
