# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NEW ROWS PLACED BY A FITTED STATE, AS THEIR OWN FORMULAS (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)):
statements of the form `stated` (autograd/member_rules_stated.mojo is their frame), each in X for a state fitted on detached
tensors.

  factored     NMF.transform (solver 'cd'): on the components S a row uses (coordinate descent writes exact zeros),
               H_S H_S' w = H_S x - c: autograd/function_rules_choices.mojo `choices_coded`
  topics       LatentDirichletAllocation.transform: the variational parameters g of a document solve
               g = a + e s,  e_k = exp(psi(g_k) - psi(sum g)),  s_k = sum over the words of x_w b_kw / (sum_i e_i b_iw);
               the implicit function theorem at the g answered, one small system a document. Their sum is the prior's K a plus the
               document's count (the sum over k of e_k s_k is the sum of x), so the shares answered give g back
  geodesic     Isomap.transform by n_neighbors and Euclid's metric: d_i = the least over the near rows j of |x - x_j| + D_ji, then
               -(d^2) / 2 centred by its row, times the scaled eigenvectors
  barycentre   LocallyLinearEmbedding.transform: Z = the near rows less x, (Z Z' + r I) w = 1, r = reg trace(Z Z'); the embedding
               of the near rows by w / sum w
  harmonized   ComBat.transform without continuous covariates: a feature over its site's scale, (x - m) / sqrt(delta) + a constant;
               a row of the reference site as it is. The site and the categorical columns are names: constant

WHICH ROWS ARE NEAR is constant between the points where two distances are equal, and refused in words there: which of the two is
near is a choice. Two equal least paths share the gradient.

CARE: once per node, set of shapes and of parameters. A recorded call pays the reads of the attributes `placed_reads` lists. State:
none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement
from autograd.function_rules_choices import choices_coded
from autograd.function_rules_maps import _index

comptime _MOST_VALUES = 67108864


def placed_serves(word: String) -> Bool:
    """Whether statement `word` is one of this module's. Once per binding."""
    return (word == "factored" or word == "topics" or word == "geodesic" or word == "barycentre" or word == "harmonized")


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
    if word == "harmonized":
        var sites = call.whole("#batches_", 0)
        if sites < 1 or len(_labels(call, "continuous_cols")) > 0:
            return False
        names.append(String("batches_"))
        dims.append([1, sites])
        names.append(String("delta_star_"))
        dims.append([sites, c])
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
        return choices_coded(s, x, s.others[0], s.answer, String("cd"))
    if word == "topics":
        return _topics(call, s, x)
    if word == "harmonized":
        return _harmonized(call, s, x)
    return _near(call, s, x, word == "geodesic")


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
    var made = s.p.add(gamma, s.p.reshape(moved, [n, k]))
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


# ================================================================================================ sites
def _labels(call: RuleCall, name: String) raises -> List[Int]:
    """The columns a list parameter names; none where it is not given."""
    if call.at(name) < 0:
        return List[Int]()
    return call.whole_list(name)


def _harmonized(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    var n = s.p.dim(x, 0)
    var width = s.p.dim(x, 1)
    var c = call.out_shape.d[1]
    var sites = s.p.dim(s.others[0], 1)
    var site = call.whole("batch_col", 0)
    var names = _labels(call, "categorical_cols")
    names.append(site)
    var named = List[Bool](length=width, fill=False)
    for k in range(len(names)):  # small-loop(the columns that are names)
        var at = names[k] if names[k] >= 0 else names[k] + width
        if at < 0 or at >= width:
            return -1
        named[at] = True
    site = site if site >= 0 else site + width
    var parts = List[Int]()  # the features, in the table's order: a slice for each run of them
    var start = 0
    while start < width:  # small-loop(the runs of columns between two that are names)
        if named[start]:
            start += 1
            continue
        var end = start
        while end < width and not named[end]:  # small-loop(the table's columns)
            end += 1
        parts.append(s.p.narrow(x, 1, start, end - start))
        start = end
    if len(parts) == 0:
        return -1
    var features = s.p.join(parts, 1)
    if s.p.dim(features, 1) != c or call.out_shape.d[0] != n:
        return -1
    var label = s.hold(s.p.narrow(x, 1, site, 1))
    var mine = s.p.compare(RULE_EQ, label, s.others[0])  # (n, sites)
    var scale = s.p.reciprocal(s.p.sqrt(s.p.matmul(mine, s.others[1])))
    if call.at("ref_batch") >= 0:
        var kept = s.p.compare(RULE_EQ, label, s.p.reshape(s.constant(call.real("ref_batch", 0.0)), [1, 1]))
        scale = s.p.pick(kept, s.p.full([n, c], Float32(1)), scale)
    return s.p.mul(features, s.hold(scale))
