# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FORECAST-SEQ SCHEMA'S PARAMETER HOOK (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16,
FILE FIX "ets_spec"): ETS `model`, checked by the rule already in core
(sequence/forecast_seq_admit.mojo `ets_spec_check`: three letters, the damped and season rules, in the door's order
and words) and packed as the member's three letter codes (error, trend, season) from the param's pack word
(forecast_seq.json "letters": 2).

  ETS        model = the three letters; damped = the `damped` parameter's truthiness, None both; season_length its int
  (DampedETS(error=E) was ETS(model=E + "AN", damped=True); the class was deleted by lane w520-d1)

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Python-free; once per construction. Serial by nature.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_PACK_NONE,
)
from core.member_schema_text import (
    schema_param_index, schema_word_put, schema_number_of, schema_hook_refuse, schema_text_format,
)
from sequence.forecast_seq_admit import ets_spec_check

#: forecast_seq.json "letters": the first of the three letter words when the generator leaves the hook no pack word
comptime _ETS_LETTERS_WORD = 2


def _truthy(value: SchemaValue) -> Bool:
    if value.kind == SCHEMA_VALUE_TEXT:
        return value.text.byte_length() > 0
    if value.kind == SCHEMA_VALUE_NONE:
        return False
    return value.number != 0.0


def ets_spec_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                  validate: Bool) raises:
    """ETS model (module note)."""
    ref p = e.params[at]
    var value = finals[at].copy()
    if value.kind != SCHEMA_VALUE_TEXT:
        _ = schema_hook_refuse(validate, schema_text_format(p.kind_texts[value.kind], value, e.name))
        return
    var spec = value.text.copy()
    # (DampedETS's `error` branch, its spec error + "AN" with damped True, went with the class: lane w520-d1, plan
    # NO_DUPLICATES T19; ETS(model=error + "AN", damped=True) packs the same words through this one path)
    # TOMBSTONE: W520_D1_WAVE1_SECOND_PATHS (removed API) deleted 2026-12-20 by lane w520-d1; code recoverable at
    # 064887f131: DampedETS and the hook's error branch.
    # Restore: ~/mojolearn-evidence/experiments-removed/W520_D1_WAVE1_SECOND_PATHS.patch (docs/TOMBSTONES.md).
    var d = schema_param_index(e, "damped")
    var damped = 1  # 2: None, both a damped and an undamped trend tried, as statsforecast's AutoETS does
    if d >= 0 and d < len(finals):
        damped = 2 if finals[d].kind == SCHEMA_VALUE_NONE else (1 if _truthy(finals[d]) else 0)
    var s = schema_param_index(e, "season_length")
    var period = Int(schema_number_of(finals[s], 1.0)) if s >= 0 and s < len(finals) else 1
    var codes = List[Int]()
    try:
        codes = ets_spec_check(spec, damped, period)
    except error:
        _ = schema_hook_refuse(validate, String(error))
        return
    var first = p.index if p.pack != SCHEMA_PACK_NONE else _ETS_LETTERS_WORD
    for k in range(len(codes)):  # small-loop(the three letter codes of one model)
        schema_word_put(words, first + k, Float64(codes[k]))
