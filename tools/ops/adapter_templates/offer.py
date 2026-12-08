# SPDX-License-Identifier: Apache-2.0
"""WHAT AN ADAPTER OFFERS IN THIS PASS: moved to plan.py (lane plans, 2026-12-07).

Every rule this module held lives in tools/ops/adapter_templates/plan.py, the one language-neutral step that turns the
manifest into call plans. This name stays only so a template not yet rendering from plans (and the generated files'
header line, which names this file) keeps its reading unchanged; a converted template imports plan only. Delete this
shim when the last template is converted.
"""
from adapter_templates.plan import (  # noqa: F401
    ADMIT_DST_KINDS, ADMIT_KINDS, ADMIT_RESULT_KINDS, CALL_FORMS, DIGEST_STRUCTURE, KEYWORD_INPUTS, LAYOUT_SPARSE,
    RUNTIME_INPUTS, TUPLE_TEXT_SEPARATOR, attribute_answer, call_form, constructor_of, dict_delivered,
    estimator_reason, filled_from, flag_methods, header_lines, held_array, held_arrays, hidden, lent_params,
    method_reason, offered, positional_keywords, public_name, sparse_array, state_outputs, stated_case_value,
    stated_value, tuple_text, tuple_texts, unused_names)
