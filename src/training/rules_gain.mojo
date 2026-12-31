# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""nn.init.calculate_gain IN ITS PARAMETER, over autograd/function_rule_state.mojo; answered by training/rule_rows_training.mojo: the
gain of 'leaky_relu' is sqrt(2 / (1 + a^2)) for the negative slope a; every other gain is a number of its own, which `param` does not
move (the reference reads it for 'leaky_relu' alone).

CARE: once per node. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked

comptime GAIN_RULE = 22316


def gain_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "nn.init.calculate_gain":
        return String("")
    return String(". Its rule serves param, given as a tensor")


def gain_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The gain, -1 where these arguments have none here."""
    var slope = s.arg(String("param"))
    if slope < 0 or call.output != 0 or s.p.shapes[slope].count() != 1:
        return -1
    if call.text("nonlinearity", String("")) != "leaky_relu":
        return stated_beside(s, s.answer)
    var made = s.formula(String("sqrt(2/(1+a*a))"), [String("a")], [s.p.line(slope)])
    stated_checked(s, made, s.answer)
    return made
