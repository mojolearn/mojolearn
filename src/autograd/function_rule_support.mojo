# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LEAST SQUARES ON A SUPPORT THE ANSWER SHOWS, IN A RULE'S STATEMENT (lane w1106, 2026-12-29; a module of its own since lane
w1110d; AGENTS.md "Where a body lives"): the solvers write exact zeros, so the places that are not 0 are the support, and the
codes solve D_S D_S' w = D_S x - c on it, c what the penalty adds, constant. Read by the rules of the sparse codes
(decomposition/rules_codes.mojo) and of the matching pursuits (x_linear/rules_least_squares.mojo), each its own family's.

CARE: runs when a rule is bound, once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RULE_NE
from autograd.function_rule_state import RuleStatement


def _on_support(mut s: RuleStatement, gram: Int, products: Int, code: Int) raises -> Int:
    """The rows w (n, k), 0 outside the places where `code` is not 0, with G_SS w_S = b_S - c_S: `gram` G (k, k), `products` b (n, k), c
    the constant that makes `code` itself the solution."""
    var n = s.p.dim(products, 0)
    var k = s.p.dim(products, 1)
    var chosen = s.hold(s.p.compare(RULE_NE, code, s.p.number(code, Float32(0))))  # (n, k)
    var both = s.p.mul(s.p.reshape(chosen, [n, k, 1]), s.p.reshape(chosen, [n, 1, k]))
    var apart = s.p.sub(s.p.number(chosen, Float32(1)), chosen)
    var held_out = s.p.mul(s.p.pattern(k, RULE_EQ), s.p.reshape(apart, [n, k, 1]))
    var system = s.p.add(s.p.mul(both, s.p.reshape(gram, [1, k, k])), held_out)
    var right = s.p.reshape(s.p.mul(products, chosen), [n, k, 1])
    var shift = s.hold(s.p.sub(s.p.matmul(s.hold(system), s.p.reshape(code, [n, k, 1])), s.hold(right)))
    var made = s.call(String("linalg.solve"), [String("a"), String("b")], [system, s.p.add(right, shift)], [n, k, 1])
    return s.p.reshape(made, [n, k])
