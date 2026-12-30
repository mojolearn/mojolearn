# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROWS OF THE `rules` UNIT (lane w1110, 2026-12-30; what is left since lane w1110e; AGENTS.md "Where a body lives"; docs/
ARCHITECTURE.md; autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_rules(operation, ask, made)`, asked AFTER every family:
what is said of an estimator's method that no family has a rule for. IT HOLDS NO RULE, NO FORM AND NO PROGRAM:

  WORDS     why the method has none (autograd/member_reasons.mojo), where its family said nothing
  MEMBER    of a node without a rule: it reads no parameter, no layer holds values for it, and the call's own values leave no map
  FIT_KEYS  of a class without a rule through its fit: none

THE RULES are with the operations they differentiate, answered by their families' rows: `<family>/rule_rows_<name>.mojo`, a function's
by autograd/rule_family.mojo, a class's method by autograd/member_family.mojo; autograd/rule_rows.mojo (the single library) lists them
all, and capi/split/front/autograd/rule_rows.mojo says which unit compiles each. This file was the table of every rule (lane w877's
autograd/function_rules.mojo; `git mv`: its history is this file's).

In the split library this module is compiled into the unit `rules` alone (capi/split/unit_rules.mojo).

CARE: a node of an estimator's method without a rule asks MEMBER once per session; the words are a refusal's. State: none. Unsafe memory
operations: none."""
from autograd.member_reasons import member_reason_words
from autograd.rule_door import RuleAsk, RuleMade, RULE_OP_FIT_KEYS, RULE_OP_MEMBER, RULE_OP_WORDS


def rule_rows_rules(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer to one question of the rule door that no family answered (module note). True: answered."""
    if operation == RULE_OP_WORDS:
        if made.text.byte_length() == 0:
            made.text = member_reason_words(ask.name)
        return False
    if operation == RULE_OP_MEMBER:
        made.ruled = True
        return True
    return operation == RULE_OP_FIT_KEYS
