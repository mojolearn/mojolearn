# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Python's repr of a parsed JSON value (lane untangle-nn, 2026-12-09): `_json_value_repr`, moved UNCHANGED out of
tokenizer/tokenizer_member.mojo (which imports it back), so the Hugging Face tokenizer core
(transformer/hf_tokenizer_core.mojo) writes its refusal texts without compiling the tokenizer member. A leaf: the
floor's JSON and repr words only; called once per refusal text."""
from core.native_json_value import JSON_NUMBER, JsonDoc, json_kind, json_string, json_write
from core.py_str_repr import py_str_repr


def _json_value_repr(doc: JsonDoc, node: Int) raises -> String:
    """Python's repr of a json.loads value (the door's `_py_repr` of an encoder.json id in its refusal)."""
    var kind = json_kind(doc, node)
    if kind == JSON_NUMBER:
        return doc.text[node].copy()
    if kind == 4:  # JSON_STRING
        return py_str_repr(json_string(doc, node))
    if kind == 0:
        return String("None")
    if kind == 1:
        return String("False")
    if kind == 2:
        return String("True")
    var out = List[UInt8]()
    json_write(doc, node, out)
    var text = String(StringSlice(unsafe_from_utf8=Span(out)))
    _ = len(out)
    return text^
