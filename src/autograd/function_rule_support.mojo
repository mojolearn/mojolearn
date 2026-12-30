# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""STEPS OF A STATEMENT WHOSE ANSWER MEETS A CONDITION (lanes w1106 and w1106g; a module of its own since lane w1110d; AGENTS.md
"Where a body lives"): at the answer the conditions F(x, data) = 0 hold, so x moves by -A^-1 dF, A the conditions' own derivative in
x: the system solved, what moves alone, the places that are not 0; and least squares on a support the answer shows: the solvers
write exact zeros, so the places that are not 0 are the support, and the codes solve D_S D_S' w = D_S x - c on it, c what the
penalty adds, constant.

Read by the rules of the sparse codes (decomposition/rules_codes.mojo), of the matching pursuits and the penalized paths
(x_linear/rules_least_squares.mojo, rules_paths.mojo), of the graphical lasso (covariance/rules_graphical_lasso.mojo), of the
penalized Cox path (survival/rules_cox_path.mojo), of the CVaR portfolios (portfolio/rules_cvar.mojo) and of the dose-response
curves (pharmadev/rules_doses.mojo), each its own family's.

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


def _solve(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    return s.call(String("linalg.solve"), [String("a"), String("b")], [a, b], s.p.dims(b))


def _moving(mut s: RuleStatement, v: Int) raises -> Int:
    """v less itself held: 0, with v's derivative."""
    return s.p.sub(v, s.hold(v))


def _in(mut s: RuleStatement, v: Int) raises -> Int:
    """1 where v is not 0, held."""
    return s.hold(s.p.compare(RULE_NE, v, s.p.number(v, Float32(0))))
