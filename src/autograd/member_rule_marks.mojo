# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RULE'S PARAMETER THAT IS A FITTED ATTRIBUTE OF WHOLE NUMBERS (lane w1106h, 2026-12-30): "#whole name" among the
parameters of a line (autograd/member_family.mojo A LINE) is the VALUES of attribute `name`, a few whole numbers a
fit chose once (AutoARIMA's order_: the (p, d, q, P, D, Q, s, k) its search kept). A discrete choice of a fit is no
number a gradient passes; it decides WHICH statement the rule is, so it belongs to what the rule is bound with: two
states that chose differently bind two rules (autograd/function_rules.mojo `member_rule_word` hashes the numbers).

Beside "#name" (an attribute's length) and "#over limit name" (a condition on one) of autograd/member_node.mojo
`member_rule_values`, which calls this. Read once per state (the values a state's record keeps), and again after a call
that may move them, as every rule parameter. At most MARK_MOST numbers: a longer attribute answers none, and the rule
that asked has no statement for it. State: none. Unsafe memory operations: none of its own (the callee's words are lent
for one call, as every reader of core/verify_c.mojo lends them)."""
from core.float_text import decimal_float64
from core.fn_entry_kit import fn_lent
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT
from core.result_array import RESULT_DTYPE_TEXT
from core.result_store import result_at
from core.verify_c import verify_c_present, verify_c_result_free

#: the most whole numbers one such parameter holds (an order of eight words for each of a few series)
comptime MARK_MOST = 64


def member_all_over(state: Int, words: String) -> SchemaValue:
    """Whether every value of a fitted attribute is above a limit, 1 or 0: `words` is "limit name" (a rule's "#over limit
    name", autograd/member_family.mojo). 0 where the state has no such numbers. It answers one of two numbers, not the
    values, so states that differ in them share a rule's binding. Once per state, over the attribute's own values (one a
    column or a component). (Moved here unchanged from the kernels' text, lane w1110: it reads any class's
    attribute, and the member node, which calls it, imports no family's module.)"""
    var over = False
    try:
        var cut = words.find(" ")
        var limit = decimal_float64(String(words[byte=:cut]))
        var shown = verify_c_present(state, String(words[byte=cut + 1:]))
        try:
            var kept = result_at(shown)
            for i in range(len(kept[].arrays)):  # small-loop(the attribute's fields: one)
                ref field = kept[].arrays[i]
                if field.name.startswith("@") or field.dtype != MEMBER_F32 or field.count() < 1:
                    continue
                over = True
                for v in fn_lent[DType.float32](Int(field.data.unsafe_ptr()), field.count()):  # admission: once a state
                    if not (Float64(v) > limit):
                        over = False
        finally:
            verify_c_result_free(shown)
    except:
        over = False
    return SchemaValue(SCHEMA_VALUE_INT, 1.0 if over else 0.0, Int64(1 if over else 0), String(""))


def member_text_values(state: Int, name: String) -> SchemaValue:
    """The texts of the fitted attribute `name` (one a series: the model a search kept, AutoTheta's and ETS's model_),
    as ONE text with a '|' between them; an empty text where the state has no such attribute, where it holds no
    text, or more than MARK_MOST of them. "#texts name" among a rule's parameters."""
    var joined = List[UInt8]()
    try:
        var shown = verify_c_present(state, name)
        try:
            var kept = result_at(shown)
            for i in range(len(kept[].arrays)):  # small-loop(the attribute's fields: one)
                ref field = kept[].arrays[i]
                if field.name.startswith("@") or field.dtype != RESULT_DTYPE_TEXT:
                    continue
                # (the texts stand one after another, each ended by a byte of 0)
                var texts = 0
                var between = False
                for b in range(len(field.data)):  # admission: once a state (a few short names)
                    if field.data[b] == UInt8(0):
                        texts += 1
                        between = len(joined) > 0
                        continue
                    if between:
                        joined.append(UInt8(ord("|")))
                        between = False
                    joined.append(field.data[b])
                if texts > MARK_MOST:
                    joined.clear()
                break
        finally:
            verify_c_result_free(shown)
    except:
        joined.clear()
    var text = String("")
    try:
        text = String(from_utf8=Span(joined))
    except:
        text = String("")
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text^)


def member_real_words(state: Int, name: String) raises -> List[Float64]:
    """The float64 words of the fitted attribute `name`, a record of a fit's structure and of the numbers that go with it (lane w1268: the
    calibrators' kinds, slopes and knots); none where it holds other words. Read once a call that is taken apart."""
    var found = List[Float64]()
    var shown = verify_c_present(state, name)
    try:
        var kept = result_at(shown)
        for i in range(len(kept[].arrays)):  # small-loop(the attribute's fields: one)
            ref field = kept[].arrays[i]
            if not field.name.startswith("@") and field.dtype == MEMBER_F64 and field.count() > 0:
                found.extend(fn_lent[DType.float64](Int(field.data.unsafe_ptr()), field.count()))  # admission: once a call
                break
    finally:
        verify_c_result_free(shown)
    return found^


def member_whole_values(state: Int, name: String) -> SchemaValue:
    """The values of the fitted attribute `name` of whole numbers (int64 or int32 words) as a tuple of numbers; an empty
    tuple where the state has no such attribute, where it holds other words, or more than MARK_MOST of them."""
    var found = List[Float64]()
    try:
        var shown = verify_c_present(state, name)
        try:
            var kept = result_at(shown)
            for i in range(len(kept[].arrays)):  # small-loop(the attribute's fields: one)
                ref field = kept[].arrays[i]
                if field.name.startswith("@") or field.count() < 1 or field.count() > MARK_MOST:
                    continue
                if field.dtype == MEMBER_I64:
                    for v in fn_lent[DType.int64](Int(field.data.unsafe_ptr()), field.count()):  # admission: once a state
                        found.append(Float64(Int(v)))
                    break
                if field.dtype == MEMBER_I32:
                    for v in fn_lent[DType.int32](Int(field.data.unsafe_ptr()), field.count()):  # admission: once a state
                        found.append(Float64(Int(v)))
                    break
        finally:
            verify_c_result_free(shown)
    except:
        found.clear()
    return SchemaValue(found^)
