# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GaussianProcessClassifier.predict_proba OF TWO CLASSES IN X (lane w1268), answered by kernel_methods/rule_rows_kernels.mojo (the form
`classified`). With s_j the training rows, a = y_train_ - pi_, w = W_sr_ and B = L_ L_^T, the latent normal at x has

  mean m = sum_j k(x, s_j) a_j,        variance v = k(x, x) - (w k)^T B^-1 (w k)

and the second class's chance is the reference's series (Williams and Barber's error functions, sklearn's LAMBDAS l and COEFS c)

  p = 1/2 sum_i c_i erf(l_i m / sqrt(1 + 2 v l_i^2)) + 1/2 sum_i c_i
  dp/dm = D_1 / sqrt(pi),   dp/dv = -m D_3 / sqrt(pi),   D_q = sum_i c_i (l_i r_i)^q exp(-(l_i r_i m)^2),   r_i = 1 / sqrt(1 + 2 v l_i^2)

THE c_i REACH 3517 AND THEIR SUM IS 1, so a sum in float32 would keep three digits. Each term is written as the term of l = 0.4 times
1 + (exp(e_i) - 1), e_i the logarithm of their ratio, a small number that has its own digits: the ones add to the sum of the c_i, and
what is left is a tenth of its size. The kernel's own derivative is kernel_methods/rules_kernels.mojo's.

SERVED: X, for a state of two classes fitted on detached tensors. Where k(x, x) moves with x (DotProduct, the linear, poly and sigmoid
pairwise kernels) its own derivative joins, dp/dv dk(x, x). OF MORE CLASSES (one against the rest) the answer is the second classes'
chances of the binary models, estimators_, over their sum: the engine runs each as a node, with this rule (the line GP_OF_MEMBERS of
kernel_methods/rule_rows_kernels.mojo; autograd/member_compose.mojo, the form `shares`). A pairwise vote has no predict_proba.

CARE: one call of the latent function and one solve of n systems of the training rows, when a recorded call runs. State: none. Unsafe
memory operations: none."""
from autograd.function_node_words import OPS_FUNCTION, fn_node_words
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark, RULE_GE
from autograd.function_rule_steps import _formula
from autograd.member_rule_kit import member_kept, member_path, member_read
from autograd.rankn import ShapeN
from kernel_methods.rules_kernels import (
    KernelNode, KernelRead, PAIR_KERNEL_REFUSAL, _diagonal_moves, _diagonal_pull, kernel_guard, kernel_pull, member_process_tree,
    process_guard_rows,
)

#: the reference's l and c but for l = 0.4 (c = 3516.89893646), whose term the others are measured by
comptime _TERMS = 4
comptime _ROOT_PI = 1.7724538509055159


def classifier_words(name: String) -> String:
    """What the refusal of a method of the class adds, "" for another class. Error path only."""
    if not name.startswith("GaussianProcessClassifier."):
        return String("")
    return String(". Its rule serves predict_proba in X, for a state fitted on detached tensors; a predicted class is a choice, and no gradient "
                  + "passes through its fit")


def _diagonal_moves_in(tree: List[KernelNode], mut fine: Bool) -> Bool:
    """Whether k(x, x) moves with x; `fine` False: beside a power that is no whole number, which `_diagonal_pull` does not state."""
    var moves = False
    var powers = True
    for k in range(len(tree)):  # small-loop(a kernel's objects)
        moves = moves or _diagonal_moves(tree[k])
        if tree[k].name == "Exponentiation" and tree[k].numbers[0] != Float64(Int(tree[k].numbers[0])):
            powers = False
    fine = powers or not moves
    return moves


def _moment(mut p: RuleProgram, m: Int, v: Int, q: Float64) raises -> Int:
    """D_q (module note), elementwise in the latent mean and variance."""
    var none = List[String]()
    var base = _formula(p, String("1+0.32*v"), [String("v")], [v], none)[0]
    var lambdas: List[Float64] = [0.41, 0.37, 0.44, 0.39]
    var coefs: List[Float64] = [-1854.8214151, 221.29346712, 128.12323805, -2010.49422654]
    var logs: List[Float64] = [0.024692612590371414, -0.07796154146971181, 0.09531017980432493, -0.025317807984289897]  # log(l / 0.4)
    var total = p.full([1, 1], Float32(0.99999999))
    for i in range(_TERMS):  # small-loop(the series' other terms)
        var apart = lambdas[i] * lambdas[i] - 0.16
        # Z: the ratio (1 + 2 v l^2) / (1 + 2 v 0.16) less 1
        var names: List[String] = [String("v"), String("b"), String("d"), String("m"), String("g"), String("q"), String("c")]
        var values: List[Int] = [v, base, p.full([1, 1], Float32(apart)), m, p.full([1, 1], Float32(q * logs[i])),
                                 p.full([1, 1], Float32(q)), p.full([1, 1], Float32(coefs[i]))]
        var text = String("Z=2*v*d/b; E=g-0.5*q*log1p(Z)-m*m*d/(b*(b+2*v*d)); c*expm1(E)")
        total = p.add(total, _formula(p, text, names, values, none)[0])
    var front = _formula(p, String("exp(0-0.16*m*m/b)*0.4/sqrt(b)"), [String("m"), String("b")], [m, base], none)[0]
    if q == 3.0:
        front = _formula(p, String("f*0.16/b"), [String("f"), String("b")], [front, base], none)[0]
    return p.mul(front, total)


def classifier_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, n: Int, d: Int, c: Int) raises -> Bool:
    """The programs of predict_proba; False: none for this state."""
    var t = call.whole("#X_train_", 0)
    var tree = List[KernelNode]()
    var root = member_process_tree(call, tree, d)
    var fine = True
    var turns = _diagonal_moves_in(tree, fine)
    if c != 2 or t < 1 or root < 0 or not fine:
        return False
    ref f = r.forward
    var rows = member_read(f, call, state, String("X_train_"), [t, d])
    var labels = member_read(f, call, state, String("y_train_"), [1, t])
    var chances = member_read(f, call, state, String("pi_"), [1, t])
    var roots = member_read(f, call, state, String("W_sr_"), [1, t])
    var factor = f.mul(member_read(f, call, state, String("L_"), [t, t]), f.pattern(t, RULE_GE))
    var words = fn_node_words(member_path(call, String("latent_mean_and_variance")),
                              String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"))
    var line: List[Int] = [n]
    var latent = f.node(OPS_FUNCTION, [state, x], words, List[Float32](), ShapeN.of(line))
    var spread = f.reshape(f.output(latent, 1, line), [n, 1])
    var middle = f.reshape(latent, [n, 1])
    var asked = KernelRead(x, rows, False, len(tree))
    var near = asked.value(f, tree, root)  # (n, t)
    var system = f.matmul(factor, f.transpose(factor))
    var solved = f.call(String("linalg.solve"), [system, f.transpose(f.mul(near, roots))], rule_mark(String("a"), 0) + ", "
                        + rule_mark(String("b"), 1), [t, n])
    # dp/dk(x_i, s_j) = dp/dm a_j + dp/dv (-2 w_j (B^-1 w k)_j)
    var by_mean = f.scale(_moment(f, middle, spread, 1.0), Float32(1.0 / _ROOT_PI))
    var by_spread = f.scale(f.mul(middle, _moment(f, middle, spread, 3.0)), Float32(-1.0 / _ROOT_PI))
    var pulled = f.scale(f.mul(f.transpose(solved), roots), Float32(-2))
    var slopes = f.add(f.mul(by_mean, f.sub(labels, chances)), f.mul(by_spread, pulled))
    var weights = member_kept(r, slopes)
    var marks = member_kept(r, rows)
    var spreads = member_kept(r, by_spread) if turns else -1
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var one = p.sub(p.narrow(g, 1, 1, 1), p.narrow(g, 1, 0, 1))  # (the first class's chance is 1 - p)
    var read_of = KernelRead(given, marks, False, len(tree))
    var back = kernel_pull(p, tree, root, p.mul(weights, one), read_of)
    if turns:
        var itself = KernelRead(given, given, True, len(tree))
        var own = _diagonal_pull(p, tree, root, p.mul(spreads, one), given, itself)
        if own >= 0:
            back = own if back < 0 else p.add(back, own)
    if back >= 0:
        r.give(x, back)
    r.give_zero(x)  # (a constant kernel: the chance does not move)
    var held = KernelRead(x, process_guard_rows(r, call, state, tree, t, d), False, len(tree))
    var flag = kernel_guard(r.guard, tree, root, held)
    if flag >= 0:
        r.refuse_if(flag, String(PAIR_KERNEL_REFUSAL))
    return True
