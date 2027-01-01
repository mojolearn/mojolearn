# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LIBRARY'S OWN WORD FOR AN ENUM PARAMETER: what the library itself asks of an estimator it makes, where no word of
the public parameter names it. The value is a TEXT (what get_params shows) whose `integer` holds MEMBER_OWN_WORD and, in
its low byte, the parameter's code; core/member_schema.mojo `_enum` packs that code for a text that is none of the
parameter's spellings. No caller can give one: the C library decodes every TEXT with an `integer` of 0, or UNTYPED_MARK
(core/member_untyped.mojo), so the same text given by a caller is refused in the parameter's own words. The mark travels
with the value's copies (a clone, set_params of another parameter) and with its words in a meta-estimator's file
(core/member_meta_archive.mojo `_save_value`).

A leaf. Once per construction of such an estimator; nothing anywhere else."""
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_TEXT

#: LogisticRegression's code of the quasi-Newton solver (core/schema/logistic.json solver "lbfgs")
comptime _LOGISTIC_QUASI_NEWTON = 0
#: "OwnWord" and a low byte of 0, the code's place
comptime MEMBER_OWN_WORD = Int64(0x4F776E576F726400)
comptime _CODE_MASK = Int64(255)


def member_own_word(text: String, code: Int) -> SchemaValue:
    """The value shown as `text` that packs `code`, 0 .. 255."""
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, MEMBER_OWN_WORD | (Int64(code) & _CODE_MASK), text.copy())


def member_own_code(value: SchemaValue) -> Int:
    """The code of a value `member_own_word` made, -1 for every other."""
    if value.kind != SCHEMA_VALUE_TEXT or (value.integer & ~_CODE_MASK) != MEMBER_OWN_WORD:
        return -1
    return Int(value.integer & _CODE_MASK)


def logistic_owl_qn_solver() -> SchemaValue:
    """LogisticRegression's `solver` for an l1 part where the library chooses it: OWL-QN, the quasi-Newton solver's form
    for that penalty (glm/impl/qn/qn_solvers.mojo `min_owlqn`), the intercept without a penalty. The public words that
    take an l1 part name other fits: 'saga' steps on one row after another, 'liblinear' penalizes the intercept."""
    return member_own_word(String("owl-qn"), _LOGISTIC_QUASI_NEWTON)
