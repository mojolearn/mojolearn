# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RULE'S PARAMETER THAT IS A FITTED ATTRIBUTE OF WHOLE NUMBERS (lane w1106h, 2026-12-30): "#whole name" among the
parameters of a line of autograd/member_rules.mojo MEMBER_RULES is the VALUES of attribute `name`, a few whole numbers a
fit chose once (AutoARIMA's order_: the (p, d, q, P, D, Q, s, k) its search kept). A discrete choice of a fit is no
number a gradient passes; it decides WHICH statement the rule is, so it belongs to what the rule is bound with: two
states that chose differently bind two rules (autograd/member_rules.mojo `member_rule_word` hashes the numbers).

Beside "#name" (an attribute's length) and "#over limit name" (a condition on one) of autograd/member_node.mojo
`member_rule_values`, which calls this. Read once per state (the values a state's record keeps), and again after a call
that may move them, as every rule parameter. At most MARK_MOST numbers: a longer attribute answers none, and the rule
that asked has no statement for it. State: none. Unsafe memory operations: none of its own (the callee's words are lent
for one call, as every reader of core/verify_c.mojo lends them)."""
from core.fn_entry_kit import fn_lent
from core.member_dtypes import MEMBER_I32, MEMBER_I64
from core.member_schema_types import SchemaValue
from core.result_store import result_at
from core.verify_c import verify_c_present, verify_c_result_free

#: the most whole numbers one such parameter holds (an order of eight words for each of a few series)
comptime MARK_MOST = 64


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
