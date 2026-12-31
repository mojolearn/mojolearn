# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DRAWN ROWS AS THEIR OWN FORMULA (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the functions since
lane w1110d), over autograd/function_rule_state.mojo, and THE RULE ROWS that answer for them (autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_drawn(operation, ask, made)`.

  resample.resample, utils.shuffle, model_selection.train_test_split   each row answered IS a row given: the function is asked with the
                                          rows' numbers in their place (21113)
  stats.bootstrap, stats.permutation_test   resample/rules_resampled.mojo, whose table is resample's (21116)

WHICH UNIT COMPILES IT: `meta`, the one that holds the table mojolearn.resample.functions.v1 (conformal/function_rows_f6a.mojo);
train_test_split's table is mojolearn.msel.functions.v1 (unit metricsfn), and its rule is this one:
capi/split/front/autograd/rule_rows.mojo `_beside` sends it here. The single library calls it from autograd/rule_rows.mojo.

THE CHECK: where the rows taken are not the function's own answer to 0.002 of its size, the backward is refused in words.

CARE: once per node, output and set of shapes; the loops are over a call's arguments. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_checked, stated_reads_all
from autograd.function_rule_steps import _counting, _index
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.rule_text import rule_value_text as _value_text
from resample.rules_resampled import RESAMPLED_RULE, fn_resampled_find, fn_resampled_state, fn_resampled_words

comptime DRAWN_RULE = 21113


def _drawn(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The rows of one of the arrays given, at the places the function draws: asked of it with the rows' numbers for an array."""
    var given = s.items(String("arrays"))
    if len(given) == 0:
        return -1
    var which = 0
    var asked = 0
    if call.name.endswith("train_test_split"):
        which = call.output // 2 - 1  # (part j of output k of two is number k + 2 (j + 1))
        asked = 2 + call.output % 2
    elif len(given) > 1 or call.output > 0:
        which = call.output - 1
    if which < 0 or which >= len(given):
        return -1
    var x = given[which]
    var n = s.p.dim(x, 0)
    var count = call.out_shape.d[0]
    if s.p.rank(x) < 1 or n >= 16777216:
        return -1
    var args: List[Int] = [_counting(s.p, n)]
    var words = String("\"arrays\": [{\"@input\": 0}]")
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[k] != "arrays":
            words += String(", \"") + call.array_keys[k] + "\": {\"@input\": " + String(len(args)) + "}"
            args.append(s.raw[k])
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.keys[k] != "device":
            var fine = True
            words += String(", \"") + call.keys[k] + "\": " + _value_text(call.values[k], fine)
    var places: Int
    if asked == 0:
        places = s.p.call(call.name, args, words, [count])
    else:
        var other = n - count  # (every row is in one of the two parts, unless fewer were asked for)
        var called = s.p.call(call.name, args, words, [count if asked == 2 else max(other, 1)])
        places = s.p.output(called, asked, [count])
    var made = _index(s.p, x, [s.hold(places)], [count])
    stated_checked(s, made, s.answer)
    return made


struct DrawnRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var found = name == "resample.resample" or name == "utils.shuffle" or name == "model_selection.train_test_split"
        return DRAWN_RULE if found else fn_resampled_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == DRAWN_RULE or rule == RESAMPLED_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if DrawnRules.find(name) < 0 or fn_resampled_find(name) >= 0:
            return fn_resampled_words(name)
        return String(". Its rule serves the arrays whose rows it answers, with respect to arrays")

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return not call.complex and stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return _drawn(call, s) if rule == DRAWN_RULE else fn_resampled_state(call, s)


def rule_rows_drawn(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the drawn rows' rule to one question of the rule door (module note)."""
    return rule_rows_of[DrawnRules](operation, ask, made)
