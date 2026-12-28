# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COUNT NAIVE BAYES CLASSES' `alpha` HOOK (docs/plans/SCHEMA_READER_SPEC.md C16): MultinomialNB, BernoulliNB and
ComplementNB take a number, or one smoothing a feature (scikit-learn 1.9.1 sklearn/naive_bayes.py `_check_alpha`), into the
member's NEW words (naive_bayes/naive_bayes_member.mojo module note):

  a number    [1] the smoothing, [2] 0.
  an array    [2] how many smoothings there are, and those values after the nine words of the head, before the priors
              (alpha stands before class_prior in the schema's order, in which the tails are appended).

With force_alpha=False a smoothing below 1e-10 is 1e-10. The number's own range is the schema row's (`min`); the array's
length is checked against X's features at the fit, by the member.

Called by the generated hook dispatch with `(e, at, finals, mut words, validate)` (`validate` False: pack only, never
raise). Once per construction and per fit stage check; one pass over the values given."""
from core.member_schema_text import schema_word_put, schema_hook_refuse, schema_text_format
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NUMBERS,
    SCHEMA_VALUE_ARRAY,
)

# the words of the member's note, named here so the hook imports no member
comptime _ALPHA_WORD = 1
comptime _COUNT_WORD = 2
#: scikit-learn's alpha_lower_bound
comptime _FLOOR = 1e-10


def _forced(e: SchemaEstimator, finals: List[SchemaValue]) -> Bool:
    """`force_alpha`'s truth (True when it is not among the values)."""
    for k in range(min(len(e.params), len(finals))):  # small-loop(the estimator's parameters)
        if e.params[k].name == "force_alpha":
            ref value = finals[k]
            if value.kind == SCHEMA_VALUE_INT or value.kind == SCHEMA_VALUE_FLOAT or value.kind == SCHEMA_VALUE_BOOL:
                return value.number != 0.0
            return True
    return True


def nb_alpha_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                  validate: Bool) raises:
    """`alpha` of MultinomialNB, BernoulliNB and ComplementNB (module note)."""
    if at >= len(finals):
        return
    ref value = finals[at]
    var floor = 0.0 if _forced(e, finals) else _FLOOR
    if value.kind == SCHEMA_VALUE_INT or value.kind == SCHEMA_VALUE_FLOAT or value.kind == SCHEMA_VALUE_BOOL:
        schema_word_put(words, _ALPHA_WORD, max(value.number, floor))
        schema_word_put(words, _COUNT_WORD, 0.0)
        return
    if value.kind != SCHEMA_VALUE_NUMBERS and value.kind != SCHEMA_VALUE_ARRAY:
        _ = schema_hook_refuse(validate, schema_text_format("ValueError: The 'alpha' parameter of {estimator} must be a "
            + "float in the range [0.0, inf) or an array-like. Got {repr} instead.", value, e.name))
        return
    var count = len(value.numbers)
    if value.cols > 1 and count // value.cols > 1:
        _ = schema_hook_refuse(validate, "ValueError: alpha must be 1-dimensional (one smoothing a feature), got an array "
                               + "of shape (" + String(count // value.cols) + ", " + String(value.cols) + ")")
        return
    if count == 0:
        _ = schema_hook_refuse(validate, "ValueError: alpha holds no value: give a number, or one smoothing a feature")
        return
    for k in range(count):  # small-loop(one smoothing a feature, once per construction and stage check)
        if not (value.numbers[k] >= 0.0):
            _ = schema_hook_refuse(validate, "ValueError: All values in alpha must be greater than 0.")
            return
    schema_word_put(words, _ALPHA_WORD, 0.0)
    schema_word_put(words, _COUNT_WORD, Float64(count))
    while len(words) < e.words:  # small-loop(the head words before the tail, once)
        words.append(0.0)
    for k in range(count):  # small-loop(one smoothing a feature, once per construction)
        words.append(max(value.numbers[k], floor))
