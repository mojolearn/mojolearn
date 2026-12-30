# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRAPHICAL LASSO BY ITS OPTIMALITY CONDITIONS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; with the
covariances' rules since lane w1110d, answered by covariance/rule_rows_covariance.mojo), over autograd/function_rule_state.mojo:

  covariance.graphical_lasso         on the entries P_ij that are not 0: (P^-1)_ij = S_ij + alpha sign(P_ij)

WHICH ENTRIES ARE IN: the solver writes exact zeros. REFUSED in words: more than 45 variables.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_NE
from autograd.function_rule_parts import FITS_FIRST
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_support import _in, _moving, _solve

comptime GRAPHICAL_LASSO = FITS_FIRST

comptime _MOST_GRAPH = 45


def graph_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    return String(". Its rule serves the data; the settings are constants") if name == "covariance.graphical_lasso" else String("")


def graph_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other output the statement reads: the precision for the covariance, the covariance for the precision."""
    if call.output < 2 and call.out_shape.ndim == 2:
        outputs = [1 - call.output]
        dims = [call.out_shape.dims()]


def graph_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The covariance or the precision as it moves with the empirical one; -1: no rule for these arguments."""
    var given = s.arg(String("emp_cov"))
    if call.complex or given < 0 or len(s.others) != 1 or s.p.rank(given) != 2 or call.output > 1:
        return -1
    var p = s.p.dim(given, 0)
    if p > _MOST_GRAPH:
        return -1
    var w = s.answer if call.output == 0 else s.others[0]
    var precision = s.others[0] if call.output == 0 else s.answer
    var inside = s.p.reshape(_in(s, precision), [p * p, 1])
    # (the condition the answer is taken to meet: an entry that is in stands alpha from the empirical one, the diagonal on it)
    var names: List[String] = [String("i"), String("w"), String("g"), String("o"), String("a")]
    var values: List[Int] = [inside, s.p.reshape(w, [p * p, 1]), s.p.reshape(s.hold(given), [p * p, 1]),
                             s.p.reshape(s.p.pattern(p, RULE_NE), [p * p, 1]),
                             s.p.full([1, 1], Float32(call.real("alpha", 0.0)))]
    s.refuse(s.formula(String("i*(1-le(abs(abs(w-g)-a*o),0.01*(a+abs(g))+0.00001))"), names, values),
             String("the solver stopped before a solution"))
    # (W D W)_ij = sum over k, l of W_ik W_lj D_kl
    var left = s.p.reshape(w, [p, 1, p, 1])
    var right = s.p.reshape(s.p.transpose(w), [1, p, 1, p])
    var table = s.p.reshape(s.p.mul(left, right), [p * p, p * p])
    var unit = s.p.pattern(p * p, RULE_EQ)
    var both = s.p.mul(inside, s.p.transpose(inside))
    var rest = s.p.sub(s.p.number(inside, Float32(1)), inside)
    var system = s.hold(s.p.add(s.p.mul(table, both), s.p.mul(unit, rest)))
    var step = s.p.mul(inside, s.p.reshape(_moving(s, given), [p * p, 1]))
    var turned = s.p.reshape(_solve(s, system, step), [p, p])  # minus how far the precision moves
    if call.output == 1:
        return s.p.sub(precision, turned)
    return s.p.add(w, s.p.matmul(s.p.matmul(w, turned), w))
