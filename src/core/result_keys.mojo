# SPDX-License-Identifier: Apache-2.0
"""THE KEY SEGMENTS A CALLER'S KEY IS WRITTEN AS (core/result_store.mojo THE KEY SEGMENTS). Moved here unchanged from
core/answer_fields.mojo (lane core-asks, item 3, 2026-12-11) so a container attribute keyed by label VALUES
(core/member_container_result.mojo, LogisticRegressionCV.scores_) writes its keys with the same four words as
get_params and mojolearn_estimator_present: answer_fields imports core/member_param_tree, which imports
core/member_host_door, which imports core/member_container_result, so that module cannot import answer_fields.
answer_fields imports these names from here. Once per key; nothing per row.
"""
from core.member_schema_text import schema_float_repr


def _all_digits(text: String) -> Bool:
    """`text` is one or more decimal digits (a segment the readers take as an integer key)."""
    var src = text.as_bytes()
    if len(src) == 0:
        return False
    for b in range(len(src)):  # small-loop(one key's bytes)
        if src[b] < UInt8(48) or src[b] > UInt8(57):
            return False
    return True


def answer_text_key(text: String) -> String:
    """A TEXT key as a path segment (core/result_store.mojo THE KEY SEGMENTS; audit core-forms: a "." in a key split the
    path): "%" written "%25", "." written "%2E", and "%s" before it when the text is empty or all digits (a text, never
    read as an integer key). Once per key."""
    var escaped = text.replace("%", "%25").replace(".", "%2E")
    if (text.byte_length() == 0 or _all_digits(text) or text.startswith("@") or text == "notices"
            or text == "notice_categories"):
        return String("%s") + escaped
    return escaped^


def answer_int_key(v: Int64) -> String:
    """An INT key as a path segment: its digits when 0 or more, else "%i" and its digits (a "-" is no digit: the readers
    would take "-1" as a text). Once per key."""
    if v >= 0:
        return String(v)
    return String("%i") + String(v)


def answer_float_key(x: Float64) -> String:
    """A FLOAT key as a path segment: "%r" and Python's repr with "." written "%2E" (audit core-forms: the repr's "."
    split the path). Once per key."""
    return String("%r") + schema_float_repr(x).replace(".", "%2E")
