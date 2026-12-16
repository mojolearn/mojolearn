# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The conformal estimators' construction words that a plain pack cannot write (lane misc-a2, 2026-12-07;
core/schema/conformal.json, the member core/conformal_member.mojo): `confidence_level`, a float OR a sequence of
floats (MAPIE's), kept with its form so the methods read it as the door does (bindings/conformal_unpack.mojo
`conf_levels`: a list of any length; `conf_level_one`: exactly one float, not a one-element list). Words
[CONF_W_LEVELS] the level count, [CONF_W_FORM] 1 a scalar / 2 a sequence, then the levels from CONF_HEAD on (the
tail). The range check (each strictly between 0 and 1) and the count check run at the methods, where the door raises
them (in their words); only a value that is no number at all is refused here. Pure: no state; once per construction."""
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY,
    SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
)
from core.member_schema_text import schema_word_put, schema_hook_refuse

#: The NEW words (core/conformal_member.mojo reads the same numbers).
comptime CONF_W_KIND = 0
comptime CONF_W_EST = 1          # the nested estimator's C handle bits (WORD_BITS: the reader's `_put_handle`); 0 None
comptime CONF_W_EST2 = 2         # ConformalizedQuantileRegressor's list [lower, upper, median]: items 2 and 3
comptime CONF_W_EST3 = 3
comptime CONF_W_SCORE = 4        # conformity_score's code
comptime CONF_W_PREFIT = 5
comptime CONF_W_SEED_GIVEN = 6   # random_state: 0 None, 1 an int at word 7
comptime CONF_W_SEED = 7
comptime CONF_W_KREG_GIVEN = 8   # k_reg: 0 None, 1 an int at word 9
comptime CONF_W_KREG = 9
comptime CONF_W_LAMBDA = 10
comptime CONF_W_METHOD = 11      # CrossConformalRegressor's method code
comptime CONF_W_CV = 12          # CrossConformalRegressor's cv
comptime CONF_W_LEVELS = 13
comptime CONF_W_FORM = 14
#: leftovers (2026-12-07, genfix OPEN): 1 when SplitConformalClassifier's conformity_scores_ is 2-D (Python's
#: `passes` > 1: conformity_score 'raps', k_reg None and more than one confidence level, bindings/
#: conformal_estimator_door.mojo :333), else 0; the attribute's rank by this word (schema "shape_by_word"). Read by no
#: member computation (the member's export already answers the passes x n block)
comptime CONF_W_PASSES2 = 15
comptime CONF_HEAD = 16
comptime CONF_FORM_SCALAR = 1
comptime CONF_FORM_LIST = 2


def _raps_kreg_none(e: SchemaEstimator, finals: List[SchemaValue]) -> Bool:
    """conformity_score 'raps' and k_reg None among the construction's final values (SplitConformalClassifier; False
    for a class without them). A scan of the parameters, once per construction."""
    var raps = False
    var kreg_none = False
    for j in range(min(len(e.params), len(finals))):  # small-loop(the estimator's parameters, once per construction)
        if e.params[j].name == "conformity_score":
            raps = finals[j].kind == SCHEMA_VALUE_TEXT and finals[j].text == "raps"
        elif e.params[j].name == "k_reg":
            kreg_none = finals[j].kind == SCHEMA_VALUE_NONE
    return raps and kreg_none


def conformal_levels_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                          validate: Bool) raises:
    """`confidence_level` (module note)."""
    if at >= len(finals):
        return
    ref v = finals[at]
    while len(words) < CONF_HEAD:  # small-loop(the head words before the tail, once)
        words.append(0.0)
    if v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_INT:
        var x = v.number if v.kind == SCHEMA_VALUE_FLOAT else Float64(Int(v.integer))
        schema_word_put(words, CONF_W_LEVELS, 1.0)
        schema_word_put(words, CONF_W_FORM, Float64(CONF_FORM_SCALAR))
        words.append(x)
        return
    if v.kind == SCHEMA_VALUE_NUMBERS or (v.kind == SCHEMA_VALUE_ARRAY and v.cols <= 1):
        schema_word_put(words, CONF_W_LEVELS, Float64(len(v.numbers)))
        schema_word_put(words, CONF_W_FORM, Float64(CONF_FORM_LIST))
        for k in range(len(v.numbers)):  # small-loop(the levels of one construction)
            words.append(v.numbers[k])
        if len(v.numbers) > 1 and _raps_kreg_none(e, finals):
            schema_word_put(words, CONF_W_PASSES2, 1.0)
        return
    _ = schema_hook_refuse(validate, "TypeError: " + e.name + ": confidence_level must be a float or a sequence of "
        + "floats")
