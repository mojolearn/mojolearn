# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORST SCENARIOS AND A STRESS TEST AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d),
T4; beside the functions since lane w1110d, answered by mcrisk/rule_rows_mcrisk.mojo): which scenarios are the worst is constant
between the points where it changes; the numbers made with that choice are a formula (autograd/function_rule_state.mojo).

  mcrisk.value_at_risk, expected_shortfall, var_es   minus the k-th smallest scenario; minus the mean of the k smallest
  mcrisk.stress_test                 the scenarios times the positions

Two scenarios equal at the tail's end are refused in words: which of them is in it is a choice.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement
from checks.numerics import identical_mul64

comptime TAILS_FIRST = 21105

#: float32 holds every whole number up to here: the most scenarios whose places in order are read as numbers
comptime _MOST_PLACED = 16777216


def tails_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var found = (name == "mcrisk.value_at_risk" or name == "mcrisk.expected_shortfall" or name == "mcrisk.var_es"
                 or name == "mcrisk.stress_test")
    return TAILS_FIRST if found else -1


def tails_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if tails_find(name) < 0:
        return String("")
    if name == "mcrisk.stress_test":
        return String(". Its rule serves dense real matrices")
    return String(". Its rule serves scenarios without a tie at the tail's end")


def tails_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name != "mcrisk.stress_test":
        return _tail(call, s)
    var positions = s.arg(String("positions"))
    var scenarios = s.arg(String("scenarios"))
    if call.output != 0 or positions < 0 or scenarios < 0 or s.p.rank(positions) != 1 or s.p.rank(scenarios) != 2:
        return -1
    return s.p.line(s.p.matmul(scenarios, s.p.reshape(positions, [s.p.dim(positions, 0), 1])))


def _tail(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var pnl = s.arg(String("pnl"))
    if pnl < 0 or s.p.rank(pnl) > 2 or s.p.rank(pnl) < 1 or call.output > 1:
        return -1
    var n = s.p.dim(pnl, 0)
    var m = 1 if s.p.rank(pnl) == 1 else s.p.dim(pnl, 1)
    # mcrisk/risk.mojo `mc_tail_count`, the same float64 statement (its product rounded before the sum on every column)
    var k = max(Int(identical_mul64(Float64(n), 1.0 - call.real("confidence", 0.99)) + 1e-9), 1)
    if k > n or n > _MOST_PLACED:
        return -1
    var ordered = s.sorted(s.p.transpose(s.p.reshape(pnl, [n, m])))  # (m, n), ascending
    var last = s.p.narrow(ordered, 1, k - 1, 1)
    var words = String("two scenarios at the end of the tail are equal, and which of them is in it is a choice")
    if k < n:
        s.refuse(s.p.compare(RULE_EQ, s.hold(last), s.hold(s.p.narrow(ordered, 1, k, 1))), words)
    if call.name == "mcrisk.expected_shortfall" or call.output == 1:
        return s.p.scale(s.p.sum(s.p.narrow(ordered, 1, 0, k), [1]), Float32(-1.0 / Float64(k)))
    if k > 1:
        s.refuse(s.p.compare(RULE_EQ, s.hold(last), s.hold(s.p.narrow(ordered, 1, k - 2, 1))), words)
    return s.p.scale(last, Float32(-1))
