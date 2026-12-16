# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DECOMPOSITION SCHEMA'S PARAMETER HOOK (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16,
FILE FIX "pca_n_components"): PCA's `n_components`, read as the door reads it into core/decomposition_member.mojo's
NEW words [1] n_components (-1 None), [2] keep mode (0 the count, 1 a fraction, 2 'mle'), [3] the fraction:

  None       -> (-1, 0, 0): min(n_samples, n_features), the member's count rule
  'mle'      -> (-1, 2, 0)
  an int     -> (n, 0, 0)  (a bool is an int; the member refuses a count outside [1, n_features] in its words)
  a float    -> (-1, 1, f) for f in (0, 1), else "mojolearn PCA: a float n_components must be in (0, 1)"
  another str: int() of it (the param's str kind text when it does not parse: Python's int() words)

Words: the param's pack word, then the next two (decomposition.json "pack" 1, keep 2, fraction 3). Called by
core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False: pack
only, never raise). Python-free; once per fit stage. Serial by nature.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT,
    SCHEMA_VALUE_BOOL,
)
from core.member_schema_text import schema_word_put, schema_hook_refuse, schema_text_format, schema_parse_int

comptime PCA_FRACTION_TEXT: StaticString = "mojolearn PCA: a float n_components must be in (0, 1)"


def pca_n_components_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """PCA n_components (module note)."""
    ref p = e.params[at]
    var value = finals[at].copy()
    var count = -1.0
    var keep = 0.0
    var fraction = 0.0
    if value.kind == SCHEMA_VALUE_NONE:
        pass
    elif value.kind == SCHEMA_VALUE_TEXT:
        if value.text == "mle":
            keep = 2.0
        else:
            var parsed = schema_parse_int(value.text)
            if not parsed.ok:
                _ = schema_hook_refuse(validate, schema_text_format(p.kind_texts[SCHEMA_VALUE_TEXT], value, e.name))
                return
            count = parsed.number
    elif value.kind == SCHEMA_VALUE_FLOAT:
        if not (value.number > 0.0 and value.number < 1.0):
            _ = schema_hook_refuse(validate, String(PCA_FRACTION_TEXT))
            return
        keep = 1.0
        fraction = value.number
    elif value.kind == SCHEMA_VALUE_INT or value.kind == SCHEMA_VALUE_BOOL:
        count = Float64(Int(value.integer)) if value.kind == SCHEMA_VALUE_INT else value.number
    else:
        _ = schema_hook_refuse(validate, schema_text_format(p.kind_texts[value.kind], value, e.name))
        return
    schema_word_put(words, p.index, count)
    schema_word_put(words, p.index + 1, keep)
    schema_word_put(words, p.index + 2, fraction)
