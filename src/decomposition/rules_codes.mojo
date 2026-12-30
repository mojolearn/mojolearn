# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SPARSE CODES AS THEIR OWN FORMULA (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the function since
lane w1110d, answered by decomposition/rule_rows_logdet.mojo): which atoms a row uses is constant between the points where it
changes; the codes made with that choice are a formula (autograd/function_rule_state.mojo).

  decomposition.sparse_encode        on the atoms S whose code is not 0 (the solvers write exact zeros): D_S D_S' w = D_S x - c, c what
                                     the penalty adds, constant; 'threshold' D_S x - c. 'lars' stops between two such points: no rule.
                                     The coders' transform too (decomposition/rules_components.mojo, word `coded`)

An atom at the edge of its support has the slope of the support the answer shows. REFUSED in words: a Gram matrix or products given
beside the data.

CARE: once per node and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_NE
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_support import _on_support

comptime CODES_FIRST = 21107

comptime _MOST_VALUES = 67108864


def codes_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "decomposition.sparse_encode":
        return String("")
    return String(". Its rule serves X and the dictionary on the atoms chosen, for every algorithm but 'lars', without gram or cov")


def codes_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The codes' formula, -1 where these arguments have none here."""
    if call.complex or call.output != 0 or s.arg(String("gram")) >= 0 or s.arg(String("cov")) >= 0:
        return -1
    return choices_coded(s, s.arg(String("X")), s.arg(String("dictionary")), s.answer, call.text("algorithm", String("lasso_lars")))


def choices_coded(mut s: RuleStatement, x: Int, atoms: Int, answer: Int, algorithm: String) raises -> Int:
    """The codes of the rows x (n, f) by the dictionary `atoms` (k, f), whose support `answer` (n, k) shows."""
    if x < 0 or atoms < 0 or s.p.rank(x) != 2 or s.p.rank(atoms) != 2 or s.p.dim(x, 1) != s.p.dim(atoms, 1) or algorithm == "lars":
        return -1
    var n = s.p.dim(x, 0)
    var k = s.p.dim(atoms, 0)
    if n * k * k > _MOST_VALUES or s.p.shapes[answer].count() != n * k:
        return -1
    var code = s.p.reshape(answer, [n, k])
    var turned = s.p.transpose(atoms)
    var products = s.p.matmul(x, turned)
    if algorithm == "threshold":
        return s.p.mul(products, s.hold(s.p.compare(RULE_NE, code, s.p.number(code, Float32(0)))))
    return _on_support(s, s.p.matmul(atoms, turned), products, code)
