# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATIONARITY TEST AS ITS OWN FORMULA (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the function
since lane w1110d), over autograd/function_rule_state.mojo, and THE RULE ROWS that answer for it (autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_tsa(operation, ask, made)`, kpss_test's statistic (21115).

WHICH UNIT COMPILES IT: `series`, the one that holds the table mojolearn.tsa.stationarity.v1 (tsa/function_rows_f9.mojo); the
single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation; the loops of the statement are over the differences and the lags. State: none.
Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement, stated_checked, stated_reads_all
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from core.d64_words import dsqrt64  # the owned float64 sqrt: a host number that enters the gradient's bits

comptime STATIONARITY_RULE = 21115


def _stationary(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The KPSS statistic of each column after its differences: the squares of the running sums over n^2, over the long-run variance by
    Bartlett's weights on ceil(12 (n / 100)^(1/4)) lags."""
    var y = s.arg(String("y"))
    if call.complex or y < 0 or call.output != 1:
        return -1
    var n = s.p.dim(y, 0)
    var k = s.p.shapes[y].count() // n
    var x = s.p.reshape(y, [n, k])
    for turn in range(2):  # small-loop(the seasonal differences, then the simple ones)
        var gap = call.whole("s", 0) if turn == 0 else 1
        for _ in range(call.whole("D", 0) if turn == 0 else call.whole("d", 0)):  # small-loop(at most two differences)
            var m = s.p.dim(x, 0)
            if gap < 1 or m <= gap:
                return -1
            x = s.p.sub(s.p.narrow(x, 0, gap, m - gap), s.p.narrow(x, 0, 0, m - gap))
    n = s.p.dim(x, 0)
    var ratio = Float64(n) / 100.0
    var root = 12.0 * dsqrt64(dsqrt64(ratio))
    var lags = Int(root)
    if Float64(lags) < root:
        lags += 1
    var c = s.p.sub(x, s.mean(x, [0]))
    var shape = s.p.shapes[c]
    var sums = s.p.node(75, [c], [0, 0, 0], List[Float32](), shape)  # (75: the session's cumsum)
    var above = s.p.scale(s.p.sum(s.p.mul(sums, sums), [0]), Float32(1.0 / (Float64(n) * Float64(n))))
    var under = s.p.scale(s.p.sum(s.p.mul(c, c), [0]), Float32(1.0 / Float64(n)))
    for l in range(1, min(lags, n - 1) + 1):  # small-loop(the lags: at most a few tens)
        var products = s.p.sum(s.p.mul(s.p.narrow(c, 0, 0, n - l), s.p.narrow(c, 0, l, n - l)), [0])
        var share = 2.0 / Float64(n) * (1.0 - Float64(l) / Float64(lags + 1))
        under = s.p.add(under, s.p.scale(products, Float32(share)))
    var made = s.p.line(s.p.div(above, under))
    stated_checked(s, made, s.answer, "0.0001")
    return made


struct SeriesTestRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return STATIONARITY_RULE if name == "kpss_test" else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == STATIONARITY_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return String(". Its rule serves the data; the settings are constants") if name == "kpss_test" else String("")

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def admits(rule: Int, call: RuleCall) raises -> Bool:
        return stated_reads_all(call, False)  # (a setting given as a tensor: the refusal names it)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        return _stationary(call, s)


def rule_rows_tsa(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the stationarity test's rule to one question of the rule door (module note)."""
    return rule_rows_of[SeriesTestRules](operation, ask, made)
