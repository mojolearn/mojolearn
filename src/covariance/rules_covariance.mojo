# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COVARIANCES AND THEIR LIKELIHOOD AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d),
T4; beside the functions since lane w1110d, answered by covariance/rule_rows_covariance.mojo): one statement each (autograd/
function_rule_state.mojo), after scikit-learn's definitions.

  covariance.oas, ledoit_wolf, ledoit_wolf_shrinkage   the covariance shrunk towards the mean variance, or the share itself
  covariance.log_likelihood          (log det P - tr(S P) - p log 2 pi) / 2

CARE: once per node, output and set of shapes; no loop over rows. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_rows import _centred, _is_table
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_expr import rule_row

comptime COVARIANCES_FIRST = 21102

comptime COVARIANCE_NAMES: StaticString = """
covariance.oas,covariance.ledoit_wolf,covariance.ledoit_wolf_shrinkage,covariance.log_likelihood
"""

comptime _LOG_2PI = 1.8378770664093453


def covariances_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return COVARIANCES_FIRST if rule_row(COVARIANCE_NAMES, name, row) >= 0 else -1


def covariances_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    return String(". Its rule serves dense real matrices") if covariances_find(name) >= 0 else String("")


def covariances_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name == "covariance.log_likelihood":
        var emp = s.arg(String("emp_cov"))
        var precision = s.arg(String("precision"))
        if not _is_table(s, emp) or not _is_table(s, precision) or call.output != 0:
            return -1
        var p = s.p.dim(precision, 0)
        var made = s.call(String("linalg.slogdet"), [String("a")], [precision], List[Int]())
        var log_volume = s.p.reshape(s.part(made, 1, List[Int]()), [1])
        var fit = s.total(s.p.mul(emp, precision))
        var whole = s.p.sub(s.p.sub(log_volume, fit), s.constant(Float64(p) * _LOG_2PI))
        return s.p.scale(whole, Float32(0.5))
    var x = s.arg(String("X"))
    if not _is_table(s, x) or call.output > 1:
        return -1
    if call.name == "covariance.oas":
        return tables_shrunk(call, s, x, String("oas"), 0.0, call.output)
    if call.name == "covariance.ledoit_wolf_shrinkage":
        return tables_shrunk(call, s, x, String("ledoit_wolf"), 0.0, 1) if call.output == 0 else -1
    return tables_shrunk(call, s, x, String("ledoit_wolf"), 0.0, call.output)


def tables_shrunk(call: RuleCall, mut s: RuleStatement, x: Int, how: String, given: Float64, output: Int) raises -> Int:
    """The covariance of the rows x shrunk towards the mean variance times the identity (`output` 0) or the share itself (1).
    `how`: 'none', 'given' (the share `given`), 'oas', 'ledoit_wolf'. The classes' too (covariance/rule_rows_estimators.mojo)."""
    var n = s.p.dim(x, 0)
    var p = s.p.dim(x, 1)
    if n < 2 or (p < 2 and how != "none" and how != "given"):
        return -1
    var rows = x if call.truth("assume_centered", False) else _centred(s, x)
    var emp = s.p.scale(s.p.matmul(s.p.transpose(rows), rows), Float32(1.0 / Float64(n)))
    if how == "none":
        return emp if output == 0 else -1
    var unit = s.p.pattern(p, RULE_EQ)
    var level = s.p.scale(s.total(s.p.mul(emp, unit)), Float32(1.0 / Float64(p)))  # the mean variance
    var squares = s.total(s.p.mul(emp, emp))
    var share: Int
    if how == "given":
        share = s.constant(given)
    elif how == "oas":
        var mean_square = s.p.scale(squares, Float32(1.0 / Float64(p * p)))
        share = s.formula(String("R=(a+m*m)/((n+1)*(a-m*m/p)); where(lt(R,1),R,1)"),
                          [String("a"), String("m"), String("n"), String("p")],
                          [mean_square, level, s.constant(Float64(n)), s.constant(Float64(p))])
    else:
        # beta over delta: the variance of the entries over their distance from level I (Ledoit and Wolf)
        var each = s.p.sum(s.p.mul(rows, rows), [1])
        var fourth = s.total(s.p.mul(each, each))
        share = s.formula(String("B=(f/n-q)/(p*n); D=(q-p*m*m)/p; where(lt(B,D),B/D,1)"),
                          [String("f"), String("q"), String("m"), String("n"), String("p")],
                          [fourth, squares, level, s.constant(Float64(n)), s.constant(Float64(p))])
    if output == 1:
        return share
    var one = s.p.reshape(share, [1, 1])
    var kept = s.p.sub(emp, s.p.mul(emp, one))
    var added = s.p.mul(unit, s.p.mul(one, s.p.reshape(level, [1, 1])))
    return s.p.add(kept, added)
