# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NEW ROWS PLACED BY A FITTED STATE, AS THEIR OWN FORMULAS (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)):
statements of the form `stated` (autograd/member_family.mojo THE STATEMENTS), each in X for a state fitted on detached
tensors, answered by decomposition/rule_rows_components.mojo.

  factored     NMF.transform (solver 'cd'): on the components S a row uses (coordinate descent writes exact zeros),
               H_S H_S' w = H_S x - c: decomposition/rules_codes.mojo `choices_coded`
  topics       LatentDirichletAllocation.transform: the variational parameters g of a document solve
               g = a + e s,  e_k = exp(psi(g_k) - psi(sum g)),  s_k = sum over the words of x_w b_kw / (sum_i e_i b_iw);
               the implicit function theorem at the g answered, one small system a document. Their sum is the prior's K a plus the
               document's count (the sum over k of e_k s_k is the sum of x), so the shares answered give g back
  geodesic     Isomap.transform by n_neighbors and Euclid's metric: d_i = the least over the near rows j of |x - x_j| + D_ji, then
               -(d^2) / 2 centred by its row, times the scaled eigenvectors
  barycentre   LocallyLinearEmbedding.transform: Z = the near rows less x, (Z Z' + r I) w = 1, r = reg trace(Z Z'); the embedding
               of the near rows by w / sum w

WHICH ROWS ARE NEAR is constant between the points where two distances are equal, and refused in words there: which of the two is
near is a choice. Two equal least paths share the gradient.

CARE: once per node, set of shapes and of parameters. A recorded call pays the reads of the attributes `placed_reads` lists. State:
none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _index
from autograd.function_rule_support import _on_support

comptime _MOST_VALUES = 67108864


def placed_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """What the statement `word` reads of the state, and the extents; False: no rule for these arguments."""
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim != 2 or call.out_shape.ndim != 2:
        return False
    var d = call.in_shapes[x].d[1]
    var c = call.out_shape.d[1]
    if word == "factored":
        if call.text("solver", String("cd")) != "cd" or call.whole("#components_", 0) != c:
            return False  # (the multiplicative updates write no exact zero: which components a row uses is not told)
        names.append(String("components_"))
        dims.append([c, d])
        return True
    if word == "topics":
        names.append(String("exp_dirichlet_component_"))
        dims.append([c, d])
        names.append(String("doc_topic_prior_"))
        dims.append([1, 1])
        return True
    var rows = call.whole("#fit_X_", 0)
    var near = call.whole("n_neighbors", 5)
    if rows < 1 or near < 1 or near > rows:
        return False
    names.append(String("fit_X_"))
    dims.append([rows, d])
    if word == "barycentre":
        names.append(String("embedding_"))
        dims.append([rows, c])
        return True
    var metric = call.text("metric", String("minkowski"))
    if call.at("radius") >= 0 or (metric != "minkowski" and metric != "euclidean") or call.real("p", 2.0) != 2.0:
        return False
    names.append(String("dist_matrix_"))
    dims.append([rows, rows])
    names.append(String("eigenvectors_scaled_"))
    dims.append([rows, c])
    return True


def placed_state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
    """The method's formula, -1 where these arguments have none here."""
    var x = s.arg(String("X"))
    if x < 0:
        return -1
    if word == "factored":
        return _factored(call, s, x)
    if word == "topics":
        return _topics(call, s, x)
    return _near(call, s, x, word == "geodesic")


# ================================================================================================ factors
def _factored(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """The rows w of X = W H on the components each uses: (H H' + r I)_SS w_S = (H x)_S less a constant, r the squared part of
    the penalty on W, features x alpha_W x (1 - l1_ratio) (x_decomp/nmf_native_api.mojo `nmf_regularization`; audit w1106l: the
    rule read no penalty, and a penalized fit's slope was the plain one's). Its absolute part is the constant."""
    var components = s.others[0]
    var n = s.p.dim(x, 0)
    var k = s.p.dim(components, 0)
    if n * k * k > _MOST_VALUES or s.p.shapes[s.answer].count() != n * k:
        return -1
    var turned = s.p.transpose(components)
    var gram = s.p.matmul(components, turned)
    var ridge = Float64(s.p.dim(x, 1)) * call.real("alpha_W", 0.0) * (1.0 - call.real("l1_ratio", 0.0))
    if ridge != 0.0:
        var unit = s.p.pattern(k, RULE_EQ)
        var added = s.p.scale(unit, Float32(ridge))
        gram = s.p.add(gram, added)
    var products = s.p.matmul(x, turned)
    var code = s.p.reshape(s.answer, [n, k])
    return _on_support(s, gram, products, code)


# ================================================================================================ topics
def _topics(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    var n = s.p.dim(x, 0)
    var w = s.p.dim(x, 1)
    var k = call.out_shape.d[1]
    if n * k * max(w, k) > _MOST_VALUES:
        return -1
    var words = s.others[0]  # (k, w)
    var turned = s.p.transpose(words)
    var counts = s.hold(s.p.sum(x, [1]))
    var whole = s.p.add(counts, s.p.scale(s.others[1], Float32(k)))
    var gamma = s.hold(s.p.mul(s.answer, whole))  # (n, k)
    var weight = s.hold(s.formula(String("exp(digamma(g)-digamma(t))"), [String("g"), String("t")], [gamma, whole]))
    var mixed = s.hold(s.p.matmul(weight, words))  # (n, w): what the topics expect of each word
    var shares = s.p.matmul(s.p.div(x, mixed), turned)  # (n, k)
    var stepped = s.p.add(s.others[1], s.p.mul(weight, shares))
    # the derivative of the step in g: through e, whose own is e_i (psi'(g_i) at i = j, less psi'(sum g))
    var held = s.hold(shares)
    var spread = s.p.div(s.hold(x), s.p.mul(mixed, mixed))
    var by_word = s.p.mul(s.p.reshape(spread, [n, 1, w]), s.p.reshape(words, [1, k, w]))
    var cross = s.p.matmul(by_word, s.p.reshape(turned, [1, w, k]))  # (n, k, k)
    var unit = s.p.reshape(s.p.pattern(k, RULE_EQ), [1, k, k])
    var in_weight = s.p.sub(s.p.mul(unit, s.p.reshape(held, [n, k, 1])), s.p.mul(s.p.reshape(weight, [n, k, 1]), cross))
    var own = s.formula(String("e*polygamma(1,g)"), [String("e"), String("g")], [weight, gamma])
    var shared = s.formula(String("e*polygamma(1,t)"), [String("e"), String("t")], [weight, whole])
    var weight_in = s.p.sub(s.p.mul(unit, s.p.reshape(own, [n, k, 1])), s.p.reshape(shared, [n, k, 1]))
    var system = s.hold(s.p.sub(unit, s.p.matmul(in_weight, weight_in)))
    var rest = s.p.reshape(s.p.sub(stepped, gamma), [n, k, 1])
    var moved = s.call(String("linalg.solve"), [String("a"), String("b")], [system, rest], [n, k, 1])
    var step = s.p.reshape(moved, [n, k])
    # the steps end where the topics move by less than mean_change_tol on average, or at their most: a Newton step further than
    # 2 % of a topic's weight and 0.01 is a row they left short of the point the derivative is of (audit w1106l)
    s.refuse(s.formula(String("gt(abs(m),0.02*g+0.01)"), [String("m"), String("g")], [s.hold(step), gamma]),
             String("a row's topics did not settle (max_doc_update_iter, mean_change_tol)"))
    var made = s.p.add(gamma, step)
    return s.p.div(made, s.p.sum(made, [1]))


# ================================================================================================ near rows
def _near(call: RuleCall, mut s: RuleStatement, x: Int, geodesic: Bool) raises -> Int:
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var rows = s.p.dim(s.others[0], 0)
    var c = call.out_shape.d[1]
    var near = call.whole("n_neighbors", 5)
    if n * rows * max(d, near) > _MOST_VALUES or n * near * near * d > _MOST_VALUES:
        return -1
    var still = s.p.sub(s.p.reshape(s.hold(x), [n, 1, d]), s.p.reshape(s.others[0], [1, rows, d]))
    var apart = s.p.reshape(s.p.sum(s.p.mul(still, still), [2]), [n, rows])
    var order = s.places(apart, False)
    var places = s.p.narrow(order, 1, 0, near)  # (n, near), nearest first
    if near < rows:
        var ends = s.picked(apart, s.p.narrow(order, 1, near - 1, 2))
        s.refuse(s.p.compare(RULE_EQ, s.p.narrow(ends, 1, 0, 1), s.p.narrow(ends, 1, 1, 1)),
                 String("two fitted rows are equally far from a row at the edge of its neighbours, and which of them is near is a choice"))
    var close = _index(s.p, s.others[0], [places], [n, near])  # (n, near, d)
    var steps = s.p.sub(close, s.p.reshape(x, [n, 1, d]))
    if geodesic:
        var squares = s.p.sum(s.p.mul(steps, steps), [2])  # (n, near, 1)
        var reach = s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("q")], [squares])
        var paths = s.p.add(_index(s.p, s.others[1], [places], [n, near]), reach)  # (n, near, rows)
        var least = s.p.reshape(s.p.scale(s.p.largest(s.p.scale(paths, Float32(-1)), [1]), Float32(-1)), [n, rows])
        var gram = s.p.scale(s.p.mul(least, least), Float32(-0.5))
        # (less the fitted columns' means, plus the mean of all: constants)
        return s.p.matmul(s.p.sub(gram, s.mean(gram, [1])), s.others[2])
    var gram = s.p.matmul(steps, s.p.transpose(steps))  # (n, near, near)
    var unit = s.p.reshape(s.p.pattern(near, RULE_EQ), [1, near, near])
    var trace = s.p.sum(s.p.mul(gram, unit), [1, 2])
    var part = s.p.reshape(s.constant(call.real("reg", 1e-3)), [1, 1, 1])
    var ridge = s.formula(String("where(gt(t,0),r*t,r)"), [String("t"), String("r")], [trace, part])
    var system = s.p.add(gram, s.p.mul(unit, ridge))
    var ones = s.p.full([n, near, 1], Float32(1))
    var weights = s.call(String("linalg.solve"), [String("a"), String("b")], [system, ones], [n, near, 1])
    var shares = s.p.div(weights, s.p.sum(weights, [1]))
    var there = _index(s.p, s.others[1], [places], [n, near])  # (n, near, c)
    return s.p.reshape(s.p.sum(s.p.mul(shares, there), [1]), [n, c])
