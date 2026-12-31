# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN OPERATOR AS AN ARGUMENT OF A RECORDED CALL (lane w1188; a leaf since lane w1204, 2026-12-31): the text a function node of a
session holds a uint32 array in, read and written, for the derivative rules of the functions that take an operator
(spectral/rules_operator.mojo, multigrid/rules_multigrid.mojo). Once a binding of a rule. State: none."""
from core.member_dtypes import MEMBER_U32
from core.native_json_value import JsonDoc, json_count, json_item, json_member, json_number_int


def operator_there(doc: JsonDoc, node: Int) raises -> Bool:
    """Whether an argument of a call is an operator's words: a uint32 array of one axis of the call's own."""
    if json_member(doc, node, "@array") < 0:
        return False
    var code = json_member(doc, node, "@dtype")
    var shape = json_member(doc, node, "@shape")
    return code >= 0 and shape >= 0 and json_number_int(doc, code) == MEMBER_U32 and json_count(doc, shape) == 1


def operator_read(doc: JsonDoc, node: Int) raises -> List[UInt32]:
    """The words of an argument `operator_there` has found."""
    var items = json_member(doc, node, "@array")
    var count = json_count(doc, items)
    var words = List[UInt32](capacity=count)
    for k in range(count):  # small-loop(the operator's words, once a binding)
        words.append(UInt32(json_number_int(doc, json_item(doc, items, k))))
    return words^


def operator_written(words: List[UInt32]) -> String:
    """An operator's words as the argument of a call."""
    var text = String("{\"@array\": [")
    for k in range(len(words)):  # small-loop(the operator's words, once a binding)
        text += (String(", ") if k > 0 else String("")) + String(Int(words[k]))
    return text + "], \"@dtype\": " + String(MEMBER_U32) + ", \"@shape\": [" + String(len(words)) + "]}"
