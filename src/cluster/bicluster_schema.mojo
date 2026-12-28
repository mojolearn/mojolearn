# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE `n_clusters` HOOK OF SpectralBiclustering (lane w738, 2026-12-23; spec C16; core/schema/cluster_ext.json): an
int, the row clusters and the column clusters alike, or a pair (n_row_clusters, n_column_clusters), into NEW words 1
and 2 (cluster/clext_words.mojo). Their upper bound, the rows of X, is the fit's check.

Called by core/member_schema_hooks.mojo `schema_hooks_dispatch` with `(e, at, finals, mut words, validate)` (`validate`
False: pack only, never raise). Once per construction and stage check. Serial by nature."""
from core.member_lent import lent_f64_ptr, lent_len
from core.member_schema_text import schema_hook_refuse, schema_text_format, schema_word_put
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_INT, SCHEMA_VALUE_NUMBERS,
)

comptime _ROW_WORD = 1
comptime _COLUMN_WORD = 2
comptime _TEXT_KIND: StaticString = "InvalidParameterError: The 'n_clusters' parameter of {estimator} must be an int in the range [1, inf) or an instance of 'tuple'. Got {repr} instead."
comptime _TEXT_PAIR: StaticString = "ValueError: Incorrect parameter n_clusters has value: {repr}. It should either be a single integer or an iterable with two integers: (n_row_clusters, n_column_clusters) And the values are should be in the range: (1, n_samples)"


def _count(x: Float64) -> Bool:
    """x is a whole number of at least 1."""
    return x >= 1.0 and x <= 9007199254740992.0 and Float64(Int(x)) == x


def biclusters_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                    validate: Bool) raises:
    """n_clusters (module note)."""
    ref given = finals[at]  # read in place
    if given.kind == SCHEMA_VALUE_INT:
        if not _count(given.number):
            _ = schema_hook_refuse(validate, schema_text_format(String(_TEXT_KIND), given, e.name))
            return
        schema_word_put(words, _ROW_WORD, given.number)
        schema_word_put(words, _COLUMN_WORD, given.number)
        return
    if given.kind != SCHEMA_VALUE_NUMBERS and given.kind != SCHEMA_VALUE_ARRAY:
        _ = schema_hook_refuse(validate, schema_text_format(String(_TEXT_KIND), given, e.name))
        return
    var pair = lent_f64_ptr(given)
    if lent_len(given) != 2 or not _count(pair[unsafe_offset=0]) or not _count(pair[unsafe_offset=1]):
        _ = schema_hook_refuse(validate, schema_text_format(String(_TEXT_PAIR), given, e.name))
        return
    schema_word_put(words, _ROW_WORD, pair[unsafe_offset=0])
    schema_word_put(words, _COLUMN_WORD, pair[unsafe_offset=1])
