# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DENSITY SCHEMA'S PARAMETER HOOKS (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16, FILE
FIX "unknown_as_text" / "dict_rule"): KernelDensity's names and metric_params, as the door packs and checks them
(bindings/member_density_boundary_door.mojo `_kde_words`, bindings/kde_public_native_unpack.mojo `_kde_validate`):

  kde_name_hook            `kernel` (pack word 2) / `metric` (pack word 3): a name in the param's spellings packs its
                           code; any other name packs -1 and travels as text: word 4 the kernel text's byte count,
                           word 5 the metric's (both written once either is a text), then the kernel's bytes, then
                           the metric's (core/cluster_member_words.mojo `member_words_append_text`). The kernel is
                           read before the metric (kde words order), so the bytes land in the door's order.
  kde_metric_params_hook   `metric_params` (a dict): exactly one entry (cuML's rule) whose value, read as a float,
                           must be 2 (neighbors/neighbors_kde_run.mojo, the door's words); nothing is packed.

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Python-free; once per fit stage. Serial by nature.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_DICT
from core.member_schema_text import (
    schema_param_index, schema_word_put, schema_hook_refuse, schema_text_format, schema_text_repr, schema_float_repr,
)
from core.cluster_member_words import member_words_append_text
from neighbors.neighbors_kde_run import kde_check_metric_params_count, kde_minkowski_supported, kde_refuse_minkowski

#: `_kde_words`: [4] the kernel text's byte count, [5] the metric's, then the bytes (a name outside the tables)
comptime _KDE_KERNEL_LENGTH_WORD = 4
comptime _KDE_METRIC_LENGTH_WORD = 5


def _code(e: SchemaEstimator, at: Int, name: String) -> Float64:
    for k in range(len(e.params[at].spellings)):  # small-loop(the names of one KernelDensity parameter)
        if e.params[at].spellings[k] == name:
            return e.params[at].codes[k]
    return -1.0


def kde_name_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                  validate: Bool) raises:
    """KernelDensity kernel / metric by name (module note)."""
    ref p = e.params[at]
    var value = finals[at].copy()
    if value.kind != SCHEMA_VALUE_TEXT:
        _ = schema_hook_refuse(validate, schema_text_format(p.kind_texts[value.kind], value, e.name))
        return
    var code = _code(e, at, value.text)
    schema_word_put(words, p.index, code)
    if code >= 0.0:
        return
    # a name outside the table travels as its text; the kernel's length word and bytes come first
    var length_word = _KDE_KERNEL_LENGTH_WORD if p.name == "kernel" else _KDE_METRIC_LENGTH_WORD
    if len(words) <= _KDE_METRIC_LENGTH_WORD:
        schema_word_put(words, _KDE_METRIC_LENGTH_WORD, 0.0)
    schema_word_put(words, length_word, Float64(value.text.byte_length()))
    if p.name == "kernel":
        member_words_append_text(words, value.text)
        return
    # the metric's bytes follow the kernel's: a kernel text the kernel hook appended is already there
    member_words_append_text(words, value.text)


def kde_metric_params_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                           validate: Bool) raises:
    """KernelDensity metric_params (module note): one entry, its value 2."""
    var value = finals[at].copy()
    if value.kind != SCHEMA_VALUE_DICT:
        return  # None (and an empty value): nothing to check
    var count = len(value.keys) if len(value.keys) > 0 else len(value.numbers) // 2
    if count == 0:
        return  # an empty dict is falsy: the door does not read it
    try:
        kde_check_metric_params_count(count)
    except error:
        _ = schema_hook_refuse(validate, String(error))
        return
    var p = value.numbers[0] if len(value.keys) > 0 else value.numbers[1]
    if not kde_minkowski_supported(p):
        try:
            # Python's repr of p (bindings/kde_public_native_unpack.mojo:175 `family_repr(p)`; afam1-e2 A1)
            kde_refuse_minkowski(schema_text_repr(value), schema_float_repr(p))
        except error:
            _ = schema_hook_refuse(validate, String(error))
    _ = len(words)
