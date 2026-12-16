# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONSTRUCTION'S STEPS AND THE SETTINGS A RESTORE CARRIES, FROM THE SCHEMA (lane core-state, 2026-12-07;
docs/plans/NOT_IN_CORE_2026-12-07.md rows 28 and 31). Every adapter SEQUENCED a construction as two or three C calls
and decided which: Python's template (`_construct_with`, `_held_groups` + the hidden bind_params, the dict param sent as
None then delivered, `_fit` / `_fit_arrays` of a "construct_input" class), Julia's `_construct_with` / `_bind_held` /
`_deliver_named` / `_construct_input`, Go's `bindHeld` / `deliverNamed`, MATLAB's `bind_held` / `deliver_named`, Rust,
C++, R and mojo_api each their own. The core now answers them, and the C library runs them as ONE call
(mojolearn_estimator_new_with_block, WIRING W-CS1 in ~/mojolearn-evidence/briefs-20261207/core-state-RESULT.md):

  member_construct_steps(index) -> List[Int]
        the methods (indices into the estimator's methods) the construction's ARRAY BLOCK is handed to right after the
        state is made by name, in the schema's parameter order, each once: every parameter's `delivered_by` (a
        "named_arrays" dict: CausalLM's weights -> load_state_dict; a "held_arrays" list: an optimizer's params ->
        bind_params; a dict param delivered by its method: the byte LM trainer's parameters). Empty: none.
  member_construct_fit(index) -> Int
        the FIT method the construction runs on its data ("construct_input": WaveletPacket(data), BatchFeed(batches)),
        -1 none (SchemaEstimator.construct_fit, written by the generator)
  member_construct_settings_keys(value) -> List[String], member_construct_settings_values(value) -> List[SchemaValue]
        row 31: a restore's SETTINGS (SCVI.set_state's init_params: get_state's dict entry of the constructor's
        settings) as the named values set_params takes (core/member_host_params.mojo `member_host_set_params`), so the
        C library applies them to the state BEFORE the restore's checks, as the old set_state merged them (WIRING
        W-CS2). A DICT value (text keys, numeric values) or None (nothing to apply); any other kind refused in the
        Python adapter's words ("init_params must be a dict").

Pure readers of the schema and of one value: no state, nothing per call of any other operation. Cost: once per
construction that delivers arrays or fits (a scan of the estimator's few parameters), once per restore with settings.
"""
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_DICT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT,
    SCHEMA_NAMED_ARRAYS,
)


def member_construct_steps(index: Int, made_index: Int = -1, has_block: Bool = True) raises -> List[Int]:
    """The methods the construction's array block is delivered to, in parameter order, each once (module note).
    Lane wire6 (genfix3 G3-5): `index` is the class the caller NAMED (its params say what is delivered: LanguageModel's
    `parameters`), `made_index` the class of the state it made (a named constructor's, C56: Sequential, whose methods
    the indices name; -1: the same class). A dict param's delivery (an "ignored" param with delivered_by: a
    delivered_forms dict sent at NEW) is a step only when the call carries a block (`has_block`): given None, the
    constructor draws its own (LanguageModel at its first fit); a named_arrays / held_arrays param's always is."""
    var steps = List[Int]()
    if index < 0:
        return steps^
    ref e = schema_estimator_ref(index)[]
    var n_methods = len(schema_estimator_ref(made_index if made_index >= 0 else index)[].methods)
    for p in range(len(e.params)):  # small-loop(the estimator's parameters, once per construction)
        var m = e.params[p].delivered_by
        if m < 0 or m >= n_methods:
            continue
        if not has_block and e.params[p].reads != SCHEMA_NAMED_ARRAYS:
            continue
        var seen = False
        for k in range(len(steps)):  # small-loop(the delivering methods: one or two)
            if steps[k] == m:
                seen = True
        if not seen:
            steps.append(m)
    return steps^


def member_construct_fit(index: Int) raises -> Int:
    """The FIT method a construction runs on its data (-1 none: every class but a "construct_input" one)."""
    if index < 0:
        return -1
    ref e = schema_estimator_ref(index)[]
    var m = e.construct_fit
    if m < 0 or m >= len(e.methods):
        return -1
    return m


def _settings_check(value: SchemaValue) raises -> Bool:
    """True when `value` carries settings to apply (a DICT with entries); None or an empty DICT: nothing to apply;
    anything else refused in the Python adapter's words (`_restore_settings`)."""
    if value.kind == SCHEMA_VALUE_NONE:
        return False
    if value.kind != SCHEMA_VALUE_DICT:
        raise Error("TypeError: init_params must be a dict")
    if len(value.keys) == 0:
        return False  # (numeric keys, `keys` empty) are not parameter names: the dict names no setting
    return True


def member_construct_settings_keys(value: SchemaValue) raises -> List[String]:
    """The settings' names (a DICT's text keys), in the dict's order; empty when there is nothing to apply."""
    var keys = List[String]()
    if not _settings_check(value):
        return keys^
    for k in range(len(value.keys)):  # small-loop(the settings of one restore)
        keys.append(value.keys[k].copy())
    return keys^


def member_construct_settings_values(value: SchemaValue) raises -> List[SchemaValue]:
    """The settings' values as named values (a whole number an INT, as Python's int; any other a FLOAT), paired with
    `member_construct_settings_keys`."""
    var values = List[SchemaValue]()
    if not _settings_check(value):
        return values^
    var count = len(value.keys)
    for k in range(count):  # small-loop(the settings of one restore)
        # lane audit-move-a: a TEXT setting (ABI 13's DICT text values: SCVI's gene_likelihood='zinb', dispersion) is
        # the text, as the old set_state merged it (it read as NaN before); the range test runs before Int(x), so a
        # NaN or infinite setting is never converted
        if len(value.texts) == count and value.texts[k].byte_length() > 0:
            values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value.texts[k].copy()))
            continue
        var x = value.numbers[k] if k < len(value.numbers) else 0.0
        if x > -9.0e15 and x < 9.0e15 and x == Float64(Int(x)):
            values.append(SchemaValue(SCHEMA_VALUE_INT, x, Int64(Int(x)), String("")))
        else:
            values.append(SchemaValue(SCHEMA_VALUE_FLOAT, x, String("")))
    return values^
