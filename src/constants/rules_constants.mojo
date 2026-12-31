# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE CONVERSIONS inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE). With g the
gradient of the answer:

  convert_temperature      g times the new scale's degrees in a kelvin over the old one's: 9 / 5 for Fahrenheit and Rankine, 1 for
                           Celsius and Kelvin. The 9 and the 5 are applied each by itself, so the factor is not rounded first
  lambda2nu, nu2lambda     y = c / x: - g y / x

The table's functions answer constants. Once per node, output and set of shapes. No state; no unsafe memory operation."""
from autograd.function_rule_kit import RuleBuild, RuleCall
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

#: the rules' numbers: 22400 and 22401, this family's alone
comptime CONSTANTS_FIRST = 22400
comptime _TEMPERATURE = CONSTANTS_FIRST
comptime _LIGHT = CONSTANTS_FIRST + 1


def _fine(call: RuleCall, name: String) -> Bool:
    """Whether the scale argument `name` counts in fifths of ninths (Fahrenheit, Rankine)."""
    var scale = call.text(name, String("")).lower()
    return scale == "fahrenheit" or scale == "f" or scale == "rankine" or scale == "r"


def _temperature(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var x = call.array("val")
    if x < 0:
        return False
    var g = r.gradient()
    if not r.wants(x):
        return True
    var old = _fine(call, String("old_scale"))
    var new = _fine(call, String("new_scale"))
    if old != new:
        var times = r.backward.scale(g, Float32(9) if new else Float32(5))
        var per = r.backward.number(times, Float32(5) if new else Float32(9))
        g = r.backward.div(times, per)
    r.give(x, g)
    return True


def _light(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var x = call.array("lambda_")
    if x < 0:
        x = call.array("nu")
    if x < 0:
        return False
    var kept = r.keep_input(x)
    var y = r.keep_answer()
    var g = r.gradient()
    if r.wants(x):
        var moved = r.backward.div(r.backward.mul(g, y), kept)
        r.give(x, r.backward.scale(moved, Float32(-1)))
    r.refuse_answer(False, String("the answer is not finite at 0, and has no derivative there"))
    return True


struct ConstantsRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "constants.convert_temperature":
            return _TEMPERATURE
        if name == "constants.lambda2nu" or name == "constants.nu2lambda":
            return _LIGHT
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == _TEMPERATURE or rule == _LIGHT

    @staticmethod
    def words(name: String) raises -> String:
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return _temperature(call, r) if rule == _TEMPERATURE else _light(call, r)


def rule_rows_constants(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the conversions' rules to one question of the rule door."""
    return rule_rows_of[ConstantsRules](operation, ask, made)
