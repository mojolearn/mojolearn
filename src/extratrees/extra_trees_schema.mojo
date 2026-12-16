# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXTRA-TREES SCHEMA'S PARAMETER HOOK (lane AUDIT-GEN, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C16, FILE
FIX "max_features_slots" of core/schema/extra_trees.json): ExtraTreesClassifier / ExtraTreesRegressor `max_features`
as the two forest slots the Python door fills, (spec, fraction), from the param's pack slot k (slot k: the spec,
slot k + 1: the fraction). Each slot is the schema's SCHEMA_PACK_SLOT layout (core/member_schema.mojo `_put`): its
int64 bits, its float64 view, 0.

The door's arithmetic (bindings/trees_public_forest_door.mojo :981 `_et_max_features`, reached from `_et_config` :864
after `_et_derive` :505-507 turned the regressor's float 1.0 into None):
  regressor (kind 1): a FLOAT 1.0 is None (an int 1 and True are not: `isinstance(mf, int)`)
  None            -> (MAX_FEATURES_ALL -3, 0.0)
  'sqrt' / 'log2' -> (-1, 0.0) / (-2, 0.0) (extratrees/estimator.mojo MAX_FEATURES_SQRT / _LOG2 / _ALL)
  another str     -> refused with the param's enum_text ("max_features={repr} is not a recognised form; ...")
  an int (not a bool) -> (int(v), 0.0)
  anything else   -> (0, float(v)): a float, a bool (True -> 1.0); its range is the member's own refusal
                     (extratrees/estimator.mojo `resolve_max_features`: "max_features as a fraction must be in (0, 1]")
The door raises its refusal at the fit after X's finite test (the param's stage fit_data). A kind the door's float()
refuses (a tuple, an array, a dict) is refused by the param's kind texts before the hook runs.

Called by core/member_schema_table.mojo `schema_hook` with `(e, at, finals, mut words, validate)` (`validate` False:
pack only, never raise). Python-free; once per construction / fit stage, never per row. Serial by nature.
"""
from std.memory import bitcast
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_PACK_SLOT,
)
from core.member_schema_text import schema_word_put, schema_hook_refuse, schema_text_format, schema_text_type

#: extratrees/estimator.mojo MAX_FEATURES_SQRT / MAX_FEATURES_LOG2 / MAX_FEATURES_ALL (the door's `_MF_*` codes,
#: bindings/mojolearn/extratrees.py :105 "estimator.mojo's max_features sentinels, same values in the same words")
comptime _ET_MF_SQRT = -1
comptime _ET_MF_LOG2 = -2
comptime _ET_MF_ALL = -3
#: core/schema/extra_trees.json kind 1: ExtraTreesRegressor (its float 1.0 is None, `_et_derive`)
comptime _ET_REGRESSOR_KIND = 1


def _slot_put(e: SchemaEstimator, mut words: List[Float64], slot: Int, integer: Int64, x: Float64):
    """Forest slot `slot` = (integer's bits, x, 0), as the schema's SLOT pack writes one (core/member_schema.mojo
    `_put`)."""
    var at = e.slot_head + 3 * slot
    schema_word_put(words, at, bitcast[DType.float64](integer))
    schema_word_put(words, at + 1, x)
    schema_word_put(words, at + 2, 0.0)


def et_max_features_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                         validate: Bool) raises:
    """ExtraTrees max_features (module note): the (spec, fraction) slot pair from the param's pack slot."""
    ref p = e.params[at]
    if p.pack != SCHEMA_PACK_SLOT:
        _ = schema_hook_refuse(validate, "RuntimeError: mojolearn core: " + e.name + "." + p.name
            + " packs a forest slot (core/schema/extra_trees.json)")
        return
    var value = finals[at].copy()
    var spec = Int64(0)
    var fraction = 0.0
    var is_none = value.kind == SCHEMA_VALUE_NONE
    if e.kind == _ET_REGRESSOR_KIND and value.kind == SCHEMA_VALUE_FLOAT and value.number == 1.0:
        is_none = True  # `_et_derive`: mf == 1.0 and not isinstance(mf, int) -> None
    if is_none:
        spec = Int64(_ET_MF_ALL)
    elif value.kind == SCHEMA_VALUE_TEXT:
        if value.text == "sqrt":
            spec = Int64(_ET_MF_SQRT)
        elif value.text == "log2":
            spec = Int64(_ET_MF_LOG2)
        else:
            _ = schema_hook_refuse(validate, schema_text_format(p.enum_text, value, e.name))
            return
    elif value.kind == SCHEMA_VALUE_INT:
        spec = value.integer  # `_is_integral` and not a bool: int(v), exact
    elif value.kind == SCHEMA_VALUE_FLOAT or value.kind == SCHEMA_VALUE_BOOL:
        fraction = value.number  # float(v): a float as given, True 1.0, False 0.0
    else:
        # a kind the param's kind texts let through but float() refuses: Python's own words
        _ = schema_hook_refuse(validate, "TypeError: float() argument must be a string or a real number, not '"
            + schema_text_type(value) + "'")
        return
    var slot = p.index
    _slot_put(e, words, slot, spec, Float64(Int(spec)))
    # the fraction slot: a float's int64 view is its int() as the schema's float slots carry it (`_put`)
    var whole = Int64(0)
    if fraction == fraction and fraction > -9.2e18 and fraction < 9.2e18:
        whole = Int64(Int(fraction))
    _slot_put(e, words, slot + 1, whole, fraction)
