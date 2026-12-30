# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""EMBEDDINGS, FACTORIZATIONS, ORBITS AND A FEW FORMULAS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4),
over autograd/function_rule_state.mojo. An answer that is a solution moves by the conditions it meets, its iterations unread.

  manifold.spectral_embedding        eigenvectors of the normalized graph, each by its bordered system, over the roots of the degrees
  manifold.locally_linear_embedding  (method 'standard') eigenvectors of (I - W)'(I - W), W the barycenter weights of the neighbours
  manifold.smacof                    (metric) the stress' gradient is 0; the turns and shifts, which leave the stress as it is, held at 0
  cluster.estimate_bandwidth         the mean distance to the k-th neighbour
  decomposition.randomized_svd       singular triplets, as the exact ones it approximates (refused where it is not near them)
  decomposition.fastica              the sources, as many as features, 'parallel': their covariance is I and E[g(s) s'] is symmetric
  decomposition.non_negative_factorization   W for the H given (update_H=False): on the entries that are not 0, (X - W H) H' = 0
  preprocessing.quantile_transform   the place among the quantiles, linear between two of them
  feature_extraction.image.img_to_graph      |x_i - x_j| of two neighbours, the values on the diagonal
  standard_bins                      k / n of a third of the box's diagonal
  causal.overlap_diagnostics         its formulas in the propensities and the covariates
  astro.vincenty_direct              Vincenty's series; its fixed point written four times over
  astro.state_to_kepler              the elements; an angle moves by (x dy - y dx) / (x^2 + y^2)
  astro.kepler_propagate             Lagrange's f and g, the change of eccentric anomaly by Kepler's equation differentiated
  astro.propagate_orbits, ballistic_trajectory   without drag or J2 the same; else the motion written by 48 or fewer Runge-Kutta steps,
                                     whatever integrator the call names: the derivative of the motion, not of the integrator's steps

REFUSED in words: two eigenvalues that are one; an answer that did not converge; circular and equatorial orbits for the elements they
do not have; more than 48 output times of a motion with drag; more rows than 512 of an eigenvector's system. dict_learning's answer is
the last of alternating passes and randomized_range_finder's any basis of a range: neither meets a condition that names it.

CARE: once per node, output and set of shapes; the loops are over a call's axes, times and columns. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, RULE_NE
from autograd.function_rule_parts import EMBEDDINGS_FIRST
from autograd.function_rule_state import RuleStatement, STATED_WHOLE
from autograd.function_rules_expr import rule_row
from autograd.function_rule_steps import _counting, _index, _spread
from autograd.rule_sparse import eigen_apart as _apart, eigen_bordered as _bordered, sparse_args, sparse_lines, sparse_table

comptime EMBEDDING_NAMES: StaticString = """
manifold.spectral_embedding,manifold.locally_linear_embedding,manifold.smacof,cluster.estimate_bandwidth
decomposition.randomized_svd,decomposition.fastica,decomposition.non_negative_factorization
preprocessing.quantile_transform,feature_extraction.image.img_to_graph,standard_bins,causal.overlap_diagnostics
astro.vincenty_direct,astro.state_to_kepler,astro.kepler_propagate,astro.propagate_orbits,astro.ballistic_trajectory
"""

comptime _MOST_VALUES = 67108864
comptime _MOST_SYSTEM = 512
comptime _MOST_STEPS = 48
comptime _FAR = 1e30
comptime _RADIAN = 57.29577951308232
comptime _EARTH = 398600441800000.0


def embeddings_find(name: String) raises -> Int:
    var row = String("")
    return EMBEDDINGS_FIRST if rule_row(EMBEDDING_NAMES, name, row) >= 0 else -1


def embeddings_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "decomposition.dict_learning" or name == "decomposition.dict_learning_online":
        return String(". Its answer is the last of passes that take turns at the code and the dictionary: no condition holds at it. "
                      + "decomposition.sparse_encode has a rule in the data and the dictionary")
    if name == "utils.extmath.randomized_range_finder":
        return String(". Its answer is any basis of a range; decomposition.randomized_svd has a rule")
    if name == "manifold.diffusion_pseudotime":
        return String(". It is given a fitted map; its steps of the path are choices")
    if name == "causal.compute_propensity_score":
        return String(". Its model picks its penalty by cross-validation; LogisticRegression recorded in the session has a rule")
    if name.startswith("model_selection."):
        return String(". Its answer is that of fitted estimators: record their fit, predict and the score")
    if embeddings_find(name) < 0:
        return String("")
    if name == "manifold.locally_linear_embedding":
        return String(". Its rule serves X of at most 511 rows, with method='standard'")
    if name == "manifold.spectral_embedding":
        return String(". Its rule serves a precomputed adjacency of at most 511 rows")
    if name == "manifold.smacof":
        return String(". Its rule serves metric dissimilarities, of at most 500 coordinates")
    if name == "decomposition.fastica":
        return String(". Its rule serves the sources, as many as features and at most 16, with algorithm='parallel' and unit variance; "
                      + "K and W are read from them")
    if name == "decomposition.non_negative_factorization":
        return String(". Its rule serves W in X and H, with update_H=False, the squared loss and no penalty; with both unknown a scale "
                      + "moves freely between them")
    if name == "feature_extraction.image.img_to_graph":
        return String(". Its rule serves an image of at most 4096 pixels, without a mask")
    if name.startswith("astro."):
        return String(". Its rule serves the state, the times and the points; the constants are numbers")
    return String(". Its rule serves the data; the settings are constants")


def embeddings_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents."""
    ref name = call.name
    if name == "manifold.locally_linear_embedding" or name == "manifold.smacof":
        var x = call.array(String("X") if name.endswith("_embedding") else String("dissimilarities"))
        if call.output == 1 and x >= 0:
            outputs = [0]
            dims = [[call.in_shapes[x].d[0], call.whole("n_components", 2)]]
    elif name == "decomposition.randomized_svd":
        var m = call.array("M")
        if m < 0 or call.in_shapes[m].ndim != 2 or call.output > 2:
            return
        var k = call.out_shape.d[1 if call.output == 0 else 0]
        for j in range(3):  # small-loop(u, s and vt)
            if j != call.output:
                outputs.append(j)
                if j == 0:
                    dims.append([call.in_shapes[m].d[0], k])
                elif j == 1:
                    dims.append([k])
                else:
                    dims.append([k, call.in_shapes[m].d[1]])
    elif name == "feature_extraction.image.img_to_graph" and call.output == 1:
        var image = call.array("img")
        if image >= 0:
            outputs = [STATED_WHOLE + 2, STATED_WHOLE + 3]
            dims = [[call.out_shape.count()], [call.in_shapes[image].count() + 1]]
    elif name.startswith("astro.") and _closed(call) and call.output < 2:
        outputs = [1 - call.output]
        dims = [call.out_shape.dims()]


def embeddings_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    ref name = call.name
    if name == "manifold.spectral_embedding":
        return _spectral(call, s)
    if name == "manifold.locally_linear_embedding":
        return _local(call, s)
    if name == "manifold.smacof":
        return _scaling(call, s)
    if name == "cluster.estimate_bandwidth":
        return _bandwidth(call, s)
    if name == "decomposition.randomized_svd":
        return _triplets(call, s)
    if name == "decomposition.fastica":
        return _sources(call, s)
    if name == "decomposition.non_negative_factorization":
        return _parts_of(call, s)
    if name == "preprocessing.quantile_transform":
        return _among(call, s)
    if name == "feature_extraction.image.img_to_graph":
        return _pixels(call, s)
    if name == "standard_bins":
        return _bins(call, s)
    if name == "causal.overlap_diagnostics":
        return _overlap(call, s)
    if name == "astro.vincenty_direct":
        return _geodesic(call, s)
    if name == "astro.state_to_kepler":
        return _elements_of(call, s)
    return _two_bodies(call, s) if _closed(call) else _motion(call, s)


# ================================================================================================ steps
def _moving(mut s: RuleStatement, v: Int) raises -> Int:
    """v less itself held: 0, with v's derivative."""
    return s.p.sub(v, s.hold(v))


def _checked(mut s: RuleStatement, made: Int, known: Int) raises:
    """Refuses where `made` is not the function's own answer `known`."""
    var a = s.hold(s.p.line(made))
    var b = s.p.line(known)
    var off = s.formula(String("gt(abs(a-b),0.002*abs(b)+0.0001)"), [String("a"), String("b")], [a, b])
    s.refuse(off, String("the formula does not give the function's answer in float32"))


def _apart_squared(mut s: RuleStatement, x: Int) raises -> Int:
    """(n, n): the squared distances between the rows of x (n, d)."""
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var steps = s.p.sub(s.p.reshape(x, [n, 1, d]), s.p.reshape(x, [1, n, d]))
    return s.p.reshape(s.p.sum(s.p.mul(steps, steps), [2]), [n, n])


def _alone(mut s: RuleStatement, table: Int, values: Int) raises:
    """Refuses where one of the k eigenvalues `values` of the symmetric `table` is another of its eigenvalues too, to 1e-6 of the
    greatest."""
    var n = s.p.dim(table, 0)
    var k = s.p.shapes[values].count()
    var every = s.p.reshape(s.call(String("linalg.eigvalsh"), [String("a")], [s.hold(table)], [n]), [1, n])
    var most = s.p.reshape(s.p.worst(s.p.abs(every)), [1, 1])
    var near = s.formula(String("le(abs(e-v),0.000001*m)"), [String("e"), String("v"), String("m")],
                         [every, s.p.reshape(s.hold(values), [k, 1]), most])
    var many = s.p.sum(near, [1])
    s.refuse(s.p.compare(RULE_GT, many, s.p.number(many, Float32(1))),
             String("two eigenvalues are one, and their vectors are any basis"))


def _vectors(mut s: RuleStatement, table: Int, known: Int) raises -> Int:
    """(n, k): the eigenvectors `known` of the symmetric `table` (n, n), each of length 1, moving with it."""
    var k = s.p.dim(known, 1)
    var turned = s.p.matmul(table, known)
    var values = s.hold(s.p.sum(s.p.mul(known, turned), [0]))  # (1, k)
    var rest = s.p.sub(turned, s.p.mul(known, values))
    s.refuse(s.formula(String("gt(abs(r),0.01)"), [String("r")], [s.hold(rest)]), String("the vectors answered are not converged"))
    _alone(s, table, values)
    return s.p.add(known, _bordered(s, s.hold(table), s.p.reshape(values, [k]), known, _moving(s, rest)))


# ================================================================================================ embeddings
def _spectral(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.output != 0 or call.text("affinity", String("precomputed")) != "precomputed" or call.out_shape.ndim != 2:
        return -1
    var given = sparse_args(call, s, String("adjacency"))
    if len(given) != 1 or given[0].rows != given[0].cols or given[0].rows + 1 > _MOST_SYSTEM:
        return -1
    var n = given[0].rows
    var graph = s.p.mul(sparse_table(s, given[0]), s.p.pattern(n, RULE_NE))
    var degree = s.p.sum(graph, [1])  # (n, 1)
    var root = -1
    var table: Int
    if call.truth("norm_laplacian", True):
        root = s.formula(String("where(gt(d,0),sqrt(where(gt(d,0),d,1)),1)"), [String("d")], [degree])
        table = s.p.div(s.p.div(graph, root), s.p.transpose(root))
    else:
        table = s.p.sub(graph, s.p.mul(s.p.pattern(n, RULE_EQ), degree))
    var known = s.answer
    if root >= 0:
        known = s.p.mul(known, s.hold(root))
    var length = s.hold(s.p.sqrt(s.p.sum(s.p.mul(known, known), [0])))
    var moved = s.p.mul(_vectors(s, table, s.hold(s.p.div(known, length))), length)
    return s.p.div(moved, root) if root >= 0 else moved


def _local(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The weights w_i of row i's k neighbours: (Z Z' + r I) w = 1, scaled to the sum 1, Z the neighbours less the row and r = `reg`
    times the trace. The embedding: the eigenvectors of M = (I - W)'(I - W), its first left out; the error: their eigenvalues' sum."""
    var x = s.arg(String("X"))
    if x < 0 or s.p.rank(x) != 2 or call.text("method", String("standard")) != "standard" or call.output > 1:
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var k = call.whole("n_neighbors", 0)
    if n + 1 > _MOST_SYSTEM or k < 1 or k >= n or n * n * d > _MOST_VALUES:
        return -1
    var known = s.answer
    if call.output == 1:
        if len(s.others) != 1:
            return -1
        known = s.others[0]
    var held = s.hold(x)
    var far = s.p.add(_apart_squared(s, held), s.p.scale(s.p.pattern(n, RULE_EQ), Float32(_FAR)))
    var places = s.p.narrow(s.places(far, False), 1, 0, k)  # (n, k)
    var near = _index(s.p, x, [places], [n, k])  # (n, k, d)
    var z = s.p.sub(near, s.p.reshape(x, [n, 1, d]))
    var gram = s.p.matmul(z, s.p.transpose(z))
    var unit = s.p.reshape(s.p.pattern(k, RULE_EQ), [1, k, k])
    var trace = s.p.sum(s.p.mul(gram, unit), [1, 2])  # (n, 1, 1)
    var ridge = s.formula(String("r*where(gt(t,0),t,1)"), [String("r"), String("t")], [s.constant(call.real("reg", 0.001)), trace])
    var raw = s.call(String("linalg.solve"), [String("a"), String("b")],
                     [s.p.add(gram, s.p.mul(unit, ridge)), s.p.full([n, k, 1], Float32(1))], [n, k, 1])
    var weight = s.p.reshape(s.p.div(raw, s.p.sum(raw, [1])), [n, 1, k])
    # W, dense: the row's weight at the column a neighbour is
    var column = s.p.reshape(_counting(s.p, n), [1, n, 1])
    var at = s.p.compare(RULE_EQ, s.p.reshape(places, [n, 1, k]), column)  # (n, n, k)
    var wide = s.p.reshape(s.p.sum(s.p.mul(at, weight), [2]), [n, n])
    var rest = s.p.sub(s.p.pattern(n, RULE_EQ), wide)
    var table = s.p.matmul(s.p.transpose(rest), rest)
    if call.output == 1:
        var error = s.total(s.p.mul(known, s.p.matmul(table, known)))
        _checked(s, error, s.answer)
        return s.p.reshape(error, call.out_shape.dims())
    return _vectors(s, table, known)


def _scaling(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """At the answer Y the gradient of the stress, R_i = sum over j of (1 - t_ij / d_ij) (y_i - y_j), is 0. Its derivative H in Y is
    singular in the shifts and turns of Y: bordered by them."""
    var t = s.arg(String("dissimilarities"))
    if t < 0 or not call.truth("metric", True) or s.p.rank(t) != 2 or call.output > 1:
        return -1
    var n = s.p.dim(t, 0)
    var known = s.answer
    if call.output == 1:
        if len(s.others) != 1 or not call.is_text("normalized_stress") and call.truth("normalized_stress", False):
            return -1
        known = s.others[0]
    if s.p.rank(known) != 2 or s.p.dim(known, 0) != n:
        return -1
    var d = s.p.dim(known, 1)
    if n * d + d * (d + 1) // 2 > _MOST_SYSTEM:
        return -1
    var unit = s.p.pattern(n, RULE_EQ)
    var off = s.p.pattern(n, RULE_NE)
    var far = s.p.sqrt(s.p.add(_apart_squared(s, known), unit))  # (1 on the diagonal)
    var ratio = s.p.mul(s.p.div(t, far), off)
    var share = s.p.sub(off, ratio)  # 1 - t / d, 0 on the diagonal
    var pull = s.p.sub(s.p.mul(s.p.sum(share, [1]), known), s.p.matmul(share, known))  # (n, d)
    s.refuse(s.formula(String("gt(abs(p),0.005*n*m)"), [String("p"), String("n"), String("m")],
                       [s.hold(pull), s.constant(Float64(n)), s.p.reshape(s.p.worst(far), [1, 1])]),
             String("the embedding did not converge: a smaller eps and more max_iter"))
    if call.output == 1:
        var short = s.p.mul(s.p.sub(far, t), off)
        var made = s.p.scale(s.total(s.p.mul(short, short)), Float32(0.5))
        _checked(s, made, s.answer)
        return s.p.reshape(made, call.out_shape.dims())
    # H: the block of rows i and j is -[(1 - t / d) I + t / d^3 u u'], u = y_i - y_j; the diagonal's makes the sum 0
    var step = s.p.sub(s.p.reshape(known, [n, 1, d]), s.p.reshape(known, [1, n, d]))
    var square = s.p.mul(s.p.reshape(step, [n, n, d, 1]), s.p.reshape(step, [n, n, 1, d]))
    var bend = s.p.reshape(s.p.div(ratio, s.p.mul(far, far)), [n, n, 1, 1])
    var axes = s.p.reshape(s.p.pattern(d, RULE_EQ), [1, 1, d, d])
    var block = s.p.add(s.p.mul(s.p.reshape(share, [n, n, 1, 1]), axes), s.p.mul(bend, square))
    var whole = s.p.sub(s.p.mul(s.p.sum(block, [1]), s.p.reshape(unit, [n, n, 1, 1])), block)
    var table = s.p.reshape(s.p.permute(whole, [0, 2, 1, 3]), [n * d, n * d])
    # the shifts along each axis, and the turns of each pair of axes
    var free = List[Int]()
    var frame = s.p.pattern(d, RULE_EQ)
    for a in range(d):  # small-loop(the embedding's axes)
        var row = s.p.narrow(frame, 0, a, 1)
        free.append(s.p.reshape(_spread(s.p, row, [n, d]), [n * d, 1]))
        for b in range(a + 1, d):  # small-loop(as above)
            var turn = s.p.matmul(s.p.transpose(s.p.narrow(frame, 0, b, 1)), row)
            turn = s.p.sub(turn, s.p.transpose(turn))
            free.append(s.p.reshape(s.p.matmul(known, turn), [n * d, 1]))
    var border = s.p.join(free, 1)
    var q = len(free)
    var above = s.p.join([table, border], 1)
    var below = s.p.pad(s.p.transpose(border), 1, 0, q)
    var right = s.p.pad(s.p.reshape(s.p.scale(_moving(s, pull), Float32(-1)), [n * d, 1]), 0, 0, q)
    var moved = s.call(String("linalg.solve"), [String("a"), String("b")], [s.hold(s.p.join([above, below], 0)), right], [n * d + q, 1])
    return s.p.add(known, s.p.reshape(s.p.narrow(moved, 0, 0, n * d), [n, d]))


def _bandwidth(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    if x < 0 or s.p.rank(x) != 2 or call.output != 0:
        return -1
    var n = s.p.dim(x, 0)
    var drawn = call.whole("n_samples", 0)
    if n * n * s.p.dim(x, 1) > _MOST_VALUES or drawn > 0 and drawn < n:
        return -1
    var k = max(1, Int(Float64(n) * call.real("quantile", 0.3)))
    if k > n:
        return -1
    var ordered = s.sorted(_apart_squared(s, x))
    var each = s.formula(String("where(gt(d,0),sqrt(where(gt(d,0),d,1)),0)"), [String("d")], [s.p.narrow(ordered, 1, k - 1, 1)])
    var made = s.p.reshape(s.mean(each, [0]), call.out_shape.dims())
    _checked(s, made, s.answer)
    return made


# ================================================================================================ factorizations
def _triplets(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """[[0, M], [M', 0]] [u; v] = s [u; v]."""
    var a = s.arg(String("M"))
    if a < 0 or s.p.rank(a) != 2 or call.output > 2 or len(s.others) != 2:
        return -1
    var n = s.p.dim(a, 0)
    var m = s.p.dim(a, 1)
    var parts = List[Int]()
    var next = 0
    for j in range(3):  # small-loop(u, s and vt)
        if j == call.output:
            parts.append(s.answer)
        else:
            parts.append(s.others[next])
            next += 1
    var left = parts[0]
    var k = s.p.dim(left, 1)
    var values = s.p.line(parts[1])
    var right = s.p.transpose(parts[2])
    var scaled = s.p.reshape(values, [1, k])
    var above = s.p.sub(s.p.matmul(a, right), s.p.mul(left, scaled))
    var below = s.p.sub(s.p.matmul(s.p.transpose(a), left), s.p.mul(right, scaled))
    var rest = s.p.join([above, below], 0)
    s.refuse(s.formula(String("gt(abs(r),0.01*m)"), [String("r"), String("m")], [s.hold(rest), s.p.reshape(s.p.worst(values), [1, 1])]),
             String("the triplets answered are not those of the matrix: more n_iter or n_oversamples"))
    _apart(s, values, k)
    if call.output == 1:
        return s.p.add(values, s.p.line(s.p.sum(s.p.mul(left, _moving(s, above)), [0])))
    if n + m + 1 > _MOST_SYSTEM:
        return -1
    var held = s.hold(a)
    var both = s.p.join([s.p.pad(held, 1, n, 0), s.p.pad(s.p.transpose(held), 1, 0, m)], 0)
    _alone(s, both, values)
    var vectors = s.p.join([left, right], 0)
    var moved = s.p.add(vectors, _bordered(s, both, values, vectors, _moving(s, rest)))
    if call.output == 0:
        return s.p.narrow(moved, 0, 0, n)
    return s.p.transpose(s.p.narrow(moved, 0, n, m))


def _sources(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The sources S (n, p) = (X - its mean) A' for a square A: S'S / n = I, and E[g(s_i) s_j] = E[g(s_j) s_i], the fixed point of the
    symmetric decorrelation. S moves to Y = (X - mean) A', A held, then by a small D: S + S D', p^2 equations for D."""
    var x = s.arg(String("X"))
    if (x < 0 or s.p.rank(x) != 2 or call.output != 2 or call.out_shape.ndim != 2 or call.text("algorithm", String("parallel")) != "parallel"
            or call.text("whiten", String("unit-variance")) != "unit-variance" or call.at("whiten") >= 0 and not call.is_text("whiten")
            or call.at("fun_args") >= 0):
        return -1
    var n = s.p.dim(x, 0)
    var p = s.p.dim(x, 1)
    if call.out_shape.d[1] != p or p > 16 or n * p * p > _MOST_VALUES:
        return -1
    var share = Float32(1.0 / Float64(n))
    var known = s.answer
    var centred = s.p.sub(x, s.mean(x, [0]))
    var held = s.hold(centred)
    var normal = s.p.matmul(s.p.transpose(held), held)
    var demix = s.hold(s.call(String("linalg.solve"), [String("a"), String("b")], [normal, s.p.matmul(s.p.transpose(held), known)], [p, p]))
    var y = s.p.add(known, _moving(s, s.p.matmul(centred, demix)))
    var fun = call.text("fun", String("logcosh"))
    var text = String("tanh(s)")
    var slope = String("1-tanh(s)*tanh(s)")
    if fun == "exp":
        text = String("s*exp(-0.5*s*s)")
        slope = String("(1-s*s)*exp(-0.5*s*s)")
    elif fun == "cube":
        text = String("s*s*s")
        slope = String("3*s*s")
    var g = s.formula(text, [String("s")], [y])
    var second = s.p.scale(s.p.matmul(s.p.transpose(y), y), share)  # E[s s']
    var cross = s.p.scale(s.p.matmul(s.p.transpose(g), y), share)  # C_ij = E[g(s_i) s_j]
    var uneven = s.p.sub(cross, s.p.transpose(cross))
    var unit = s.p.pattern(p, RULE_EQ)
    s.refuse(s.formula(String("gt(abs(a)+abs(b),0.01)"), [String("a"), String("b")], [s.hold(uneven), s.hold(s.p.sub(second, unit))]),
             String("the sources did not converge, or do not have unit variance: a smaller tol and more max_iter"))
    # the p^2 equations: (i, j) with i <= j that of the covariance, i > j that of the symmetry
    var slopes = s.formula(slope, [String("s")], [known])
    var pairs = s.p.reshape(s.p.mul(s.p.reshape(known, [n, p, 1]), s.p.reshape(known, [n, 1, p])), [n, p * p])
    var third = s.p.reshape(s.p.scale(s.p.matmul(s.p.transpose(slopes), pairs), share), [p, 1, p, p])  # E[g'(s_i) s_l s_j]: (i, ., l, j)
    var by_k = s.p.reshape(unit, [p, 1, p, 1])  # i = k, over (i, j, k, l)
    var by_l = s.p.reshape(unit, [1, p, 1, p])  # j = l
    var of_j = s.p.reshape(unit, [1, p, p, 1])  # j = k
    var of_i = s.p.reshape(unit, [p, 1, 1, p])  # i = l
    var lengths = s.p.add(s.p.mul(by_k, by_l), s.p.mul(of_j, of_i))
    var first = s.p.mul(s.p.permute(third, [0, 3, 1, 2]), by_k)  # E[g'(s_i) s_l s_j] where i = k
    var other = s.p.mul(s.p.reshape(s.hold(cross), [p, 1, 1, p]), of_j)  # C_il where j = k
    var half = s.p.add(first, other)
    var turned = s.p.sub(half, s.p.permute(half, [1, 0, 2, 3]))
    var upper = s.p.pattern(p, RULE_LE)
    var system = s.p.pick(s.p.reshape(upper, [p, p, 1, 1]), lengths, turned)
    var short = s.p.pick(upper, _moving(s, second), _moving(s, uneven))
    var step = s.call(String("linalg.solve"), [String("a"), String("b")],
                      [s.hold(s.p.reshape(system, [p * p, p * p])), s.p.reshape(s.p.scale(short, Float32(-1)), [p * p, 1])], [p * p, 1])
    return s.p.add(y, s.p.matmul(known, s.p.transpose(s.p.reshape(step, [p, p]))))


def _parts_of(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var h = s.arg(String("H"))
    if (x < 0 or h < 0 or call.truth("update_H", True) or call.output != 0 or call.real("alpha_W", 0.0) != 0.0
            or call.text("beta_loss", String("frobenius")) != "frobenius" or call.at("beta_loss") >= 0 and not call.is_text("beta_loss")
            or s.p.rank(x) != 2 or s.p.rank(h) != 2):
        return -1
    var n = s.p.dim(x, 0)
    var k = s.p.dim(h, 0)
    if n * k * k > _MOST_VALUES or s.p.dim(h, 1) != s.p.dim(x, 1):
        return -1
    var w = s.answer
    var inside = s.hold(s.p.compare(RULE_GT, w, s.p.number(w, Float32(0))))
    var turned = s.p.transpose(h)
    var gram = s.p.matmul(h, turned)
    var short = s.p.sub(s.p.matmul(x, turned), s.p.matmul(w, gram))
    var names: List[String] = [String("r"), String("i"), String("m")]
    s.refuse(s.formula(String("i*gt(abs(r),0.01*m)"), names, [s.hold(short), inside, s.p.reshape(s.p.worst(gram), [1, 1])]),
             String("the factor did not converge: a smaller tol and more max_iter"))
    var both = s.p.mul(s.p.reshape(inside, [n, k, 1]), s.p.reshape(inside, [n, 1, k]))
    var out_of = s.p.sub(s.p.number(inside, Float32(1)), inside)
    var unit = s.p.reshape(s.p.pattern(k, RULE_EQ), [1, k, k])
    var system = s.p.add(s.p.mul(s.p.reshape(gram, [1, k, k]), both), s.p.mul(unit, s.p.reshape(out_of, [n, k, 1])))
    var step = s.p.reshape(s.p.mul(inside, _moving(s, short)), [n, k, 1])
    var moved = s.call(String("linalg.solve"), [String("a"), String("b")], [s.hold(system), step], [n, k, 1])
    return s.p.add(w, s.p.reshape(moved, [n, k]))


# ================================================================================================ formulas
def _among(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """With q the m quantiles of a line of n values (q_k at place k (n - 1) / (m - 1) of the sorted ones, linear between two), a value
    between q_i and q_(i+1) is (i + (x - q_i) / (q_(i+1) - q_i)) / (m - 1)."""
    var x = s.arg(String("X"))
    if x < 0 or s.p.rank(x) != 2 or call.output != 0:
        return -1
    var across = call.whole("axis", 0) == 1
    var rows = x if across else s.p.transpose(x)  # (lines, n)
    var lines = s.p.dim(rows, 0)
    var n = s.p.dim(rows, 1)
    var m = min(call.whole("n_quantiles", 1000), n)
    if m < 2 or lines * n * m > _MOST_VALUES or n > call.whole("subsample", 100000):
        return -1
    var ordered = s.sorted(rows)
    var place = s.p.reshape(s.p.scale(_counting(s.p, m), Float32(Float64(n - 1) / Float64(m - 1))), [1, m])
    var below = s.formula(String("floor(p+0.0001)"), [String("p")], [place])
    var above = s.formula(String("where(lt(b,n),b+1,b)"), [String("b"), String("n")], [below, s.constant(Float64(n - 1))])
    var low = s.picked(ordered, _spread(s.p, below, [lines, m]))
    var high = s.picked(ordered, _spread(s.p, above, [lines, m]))
    var marks = s.formula(String("a+(b-a)*(p-f)"), [String("a"), String("b"), String("p"), String("f")], [low, high, place, below])
    var under = s.p.compare(RULE_GE, s.p.reshape(s.hold(rows), [lines, n, 1]), s.p.reshape(s.hold(marks), [lines, 1, m]))
    var count = s.p.reshape(s.p.sum(under, [2]), [lines, n])
    var at = s.hold(s.formula(String("where(lt(c,1),0,where(gt(c,m),m-1,c-1))"), [String("c"), String("m")], [count, s.constant(Float64(m - 1))]))
    var start = s.picked(marks, at)
    var end = s.picked(marks, s.p.add(at, s.p.number(at, Float32(1))))
    var names: List[String] = [String("i"), String("x"), String("a"), String("b")]
    var made = s.formula(String("i+where(gt(b,a),(x-a)/where(gt(b,a),b-a,1),0)"), names, [at, rows, start, end])
    made = s.p.scale(made, Float32(1.0 / Float64(m - 1)))
    var known = s.answer if across else s.p.transpose(s.answer)
    if call.text("output_distribution", String("uniform")) == "normal":
        # the ends are cut at 1e-7: constants
        var inside = s.hold(s.formula(String("gt(p,0.0000002)*lt(p,0.9999998)"), [String("p")], [made]))
        var safe = s.p.pick(inside, made, s.p.number(made, Float32(0.5)))
        made = s.p.pick(inside, s.special(String("ndtri"), [safe]), known)
    _checked(s, made, known)
    return made if across else s.p.transpose(made)


def _pixels(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("img"))
    if x < 0 or s.arg(String("mask")) >= 0 or s.p.rank(x) < 2 or s.p.rank(x) > 3:
        return -1
    var n = s.p.shapes[x].count()
    if n > 4096:
        return -1
    var line = s.p.line(x)
    # how many steps apart two pixels are, over the axes
    var apart = s.p.full([n, n], Float32(0))
    var place = _counting(s.p, n)
    var step = n
    for axis in range(s.p.rank(x)):  # small-loop(the image's axes: at most 3)
        var extent = s.p.dim(x, axis)
        step = step // extent
        var names: List[String] = [String("k"), String("s"), String("e")]
        var at = s.formula(String("Q=floor((k+0.5)/s); Q-e*floor((Q+0.5)/e)"), names, [place, s.constant(Float64(step)), s.constant(Float64(extent))])
        apart = s.p.add(apart, s.p.abs(s.p.sub(s.p.reshape(at, [n, 1]), s.p.reshape(at, [1, n]))))
    var beside = s.p.compare(RULE_EQ, apart, s.p.number(apart, Float32(1)))
    var steps = s.p.abs(s.p.sub(s.p.reshape(line, [n, 1]), s.p.reshape(line, [1, n])))
    var table = s.p.add(s.p.mul(steps, beside), s.p.mul(s.p.pattern(n, RULE_EQ), s.p.reshape(line, [n, 1])))
    if call.output == 0:
        return s.p.reshape(table, call.out_shape.dims())
    if call.output != 1 or len(s.others) != 2:
        return -1
    var count = call.out_shape.count()
    return _index(s.p, table, [sparse_lines(s, s.others[1], count), s.others[0]], [count])


def _bins(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("pos"))
    var given = call.at("max_dist")
    if x < 0 or s.p.rank(x) != 2 or call.output != 0 or given >= 0 and call.real("max_dist", 0.0) != 0.0:
        return -1
    var many = call.out_shape.count()
    var highest = s.p.largest(x, [1])
    var lowest = s.p.scale(s.p.largest(s.p.scale(x, Float32(-1)), [1]), Float32(-1))
    var wide = s.p.sub(highest, lowest)
    var most = s.p.sqrt(s.total(s.p.mul(wide, wide)))
    var made = s.p.mul(s.p.scale(_counting(s.p, many), Float32(1.0 / (3.0 * Float64(many - 1)))), most)
    _checked(s, made, s.answer)
    return made


def _overlap(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var t = s.arg(String("treatment"))
    var p = s.arg(String("propensity"))
    if t < 0 or p < 0 or s.p.shapes[t].count() != s.p.shapes[p].count() or call.output == 4 or call.output > 7:
        return -1
    var n = s.p.shapes[p].count()
    var score = s.p.reshape(p, [1, n])
    var arm = s.p.reshape(s.hold(t), [1, n])
    var member = s.p.join([s.p.compare(RULE_EQ, arm, s.p.number(arm, Float32(0))), s.p.compare(RULE_EQ, arm, s.p.number(arm, Float32(1)))], 0)
    var count = s.p.sum(member, [1])  # (2, 1)
    var made: Int
    if call.output < 2 or call.output == 3:
        var away = s.p.full([1, 1], Float32(-_FAR))
        var lowest = s.p.scale(s.p.largest(s.p.pick(member, s.p.scale(score, Float32(-1)), away), [1]), Float32(-1))
        var highest = s.p.largest(s.p.pick(member, score, away), [1])
        made = lowest if call.output == 0 else highest
        if call.output == 3:
            var low = s.p.worst(lowest)
            var high = s.p.scale(s.p.worst(s.p.scale(highest, Float32(-1))), Float32(-1))
            made = s.p.join([low, high], 0)
    elif call.output == 2:
        made = s.p.div(s.p.sum(s.p.mul(member, score), [1]), count)
    else:
        var weight = s.p.mul(member, s.p.join([s.formula(String("1/(1-p)"), [String("p")], [score]),
                                               s.formula(String("1/p"), [String("p")], [score])], 0))
        var total = s.p.sum(weight, [1])
        if call.output == 5:
            made = s.p.div(s.p.mul(total, total), s.p.sum(s.p.mul(weight, weight), [1]))
        else:
            var x = s.arg(String("X"))
            if x < 0 or s.p.rank(x) != 2 or s.p.dim(x, 0) != n:
                return -1
            var centred = s.p.sub(x, s.hold(s.mean(x, [0])))
            var mean = s.p.div(s.p.matmul(member, centred), count)  # (2, d)
            var square = s.p.div(s.p.matmul(member, s.p.mul(centred, centred)), count)
            var names: List[String] = [String("q"), String("m"), String("n")]
            var spread_ = s.formula(String("(q-m*m)*n/(n-1)"), names, [square, mean, count])
            var pooled = s.p.sqrt(s.p.scale(s.p.sum(spread_, [0]), Float32(0.5)))
            if call.output == 7:
                mean = s.p.div(s.p.matmul(weight, centred), total)
            made = s.p.div(s.p.sub(s.p.narrow(mean, 0, 1, 1), s.p.narrow(mean, 0, 0, 1)), pooled)
    made = s.p.line(made)
    _checked(s, made, s.answer)
    return made


# ================================================================================================ angles
def _turn(mut s: RuleStatement, y: Int, x: Int) raises -> Int:
    """0, with the derivative of the angle whose sine and cosine go as y and x, in radians."""
    var square = s.hold(s.p.add(s.p.mul(y, y), s.p.mul(x, x)))
    s.refuse(s.formula(String("lt(q,0.00000001)"), [String("q")], [square]), String("an angle that is not defined there"))
    var names: List[String] = [String("a"), String("b"), String("c"), String("d"), String("q")]
    var up = _moving(s, y)
    var right = _moving(s, x)
    var held_x = s.hold(x)
    var held_y = s.hold(y)
    return s.formula(String("(b*a-c*d)/q"), names, [up, held_x, held_y, right, square])


def _angle(mut s: RuleStatement, known: Int, y: Int, x: Int, unit: Float64) raises -> Int:
    """The angle answered, `unit` to a radian, moving with y and x; refused where it is not theirs."""
    var turned = s.p.scale(_turn(s, y, x), Float32(unit))
    var names: List[String] = [String("k"), String("u"), String("y"), String("x")]
    var off = s.formula(String("gt((cos(k/u)*x+sin(k/u)*y),0.9999*sqrt(x*x+y*y))"), names, [known, s.constant(unit), s.hold(y), s.hold(x)])
    s.refuse(s.p.sub(s.p.number(off, Float32(1)), off), String("the angle written again is not the function's own"))
    return s.p.add(known, turned)


# ================================================================================================ the geodesic
def _geodesic(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """Vincenty's direct series on WGS-84, U the reduced latitude, a the azimuth, g the angle on the auxiliary sphere."""
    if call.output > 2:
        return -1
    var unit = _RADIAN if call.truth("deg", True) else 1.0
    var rows = List[Int]()
    var named: List[String] = [String("lat1"), String("lon1"), String("azimuth1"), String("distance")]
    for k in range(4):  # small-loop(the four arguments)
        var v = s.arg(named[k])
        if v < 0:
            return -1
        rows.append(s.p.line(v))
    var turn = s.constant(1.0 / unit)
    var both: List[String] = [String("v"), String("u")]
    var up = s.formula(String("0.9966471893352525*sin(v*u)"), both, [rows[0], turn])
    var along_ = s.formula(String("cos(v*u)"), both, [rows[0], turn])
    var size = s.formula(String("sqrt(a*a+b*b)"), [String("a"), String("b")], [up, along_])
    var su = s.p.div(up, size)
    var cu = s.p.div(along_, size)
    var sa = s.formula(String("sin(v*u)"), both, [rows[2], turn])
    var ca = s.formula(String("cos(v*u)"), both, [rows[2], turn])
    var e = s.p.mul(cu, sa)  # the sine of the geodesic's azimuth at the equator
    var f = s.formula(String("1-e*e"), [String("e")], [e])
    # twice the angle from the equator to the start: its cosine and sine
    var pair: List[String] = [String("s"), String("c")]
    var ends: List[Int] = [su, s.p.mul(cu, ca)]
    var c2 = s.formula(String("Q=s*s+c*c; where(gt(Q,0),(c*c-s*s)/where(gt(Q,0),Q,1),1)"), pair, ends)
    var s2 = s.formula(String("Q=s*s+c*c; where(gt(Q,0),2*s*c/where(gt(Q,0),Q,1),0)"), pair, ends)
    var wave = s.p.scale(f, Float32(0.006739496742276434))
    var big = s.formula(String("1+w/16384*(4096+w*(-768+w*(320-175*w)))"), [String("w")], [wave])
    var small = s.formula(String("w/1024*(256+w*(-128+w*(74-47*w)))"), [String("w")], [wave])
    var first = s.formula(String("d/6356752.314245179/a"), [String("d"), String("a")], [rows[3], big])
    var angle = first
    var names: List[String] = [String("g"), String("b"), String("c"), String("s"), String("o")]
    for _ in range(4):  # small-loop(the fixed point: each turn takes the error times less than 0.004)
        var text = String("S=sin(g); C=cos(g); M=c*C-s*S; ")
        text += "o+b*S*(M+b/4*(C*(2*M*M-1)-b/6*M*(4*S*S-3)*(4*M*M-3)))"
        angle = s.formula(text, names, [angle, small, c2, s2, first])
    var sg = s.sin(angle)
    var cg = s.cos(angle)
    var five: List[String] = [String("s"), String("c"), String("a"), String("p"), String("q")]
    var numbers: List[Int] = [su, cu, ca, sg, cg]
    var back = s.formula(String("s*p-c*q*a"), five, numbers)
    if call.output == 0:
        var north = s.formula(String("s*q+c*p*a"), five, numbers)
        var flat = s.formula(String("0.9966471893352525*sqrt(e*e+t*t)"), [String("e"), String("t")], [e, back])
        return s.p.reshape(_angle(s, s.p.line(s.answer), north, flat, unit), call.out_shape.dims())
    if call.output == 2:
        return s.p.reshape(_angle(s, s.p.line(s.answer), e, s.p.scale(back, Float32(-1)), unit), call.out_shape.dims())
    var east = _turn(s, s.p.mul(sg, sa), s.formula(String("c*q-s*p*a"), five, numbers))
    var text = String("K=0.0033528106647474805; C=K/16*f*(4+K*(4-3*f)); M=c*cos(g)-s*sin(g); ")
    text += "(1-C)*K*e*(g+C*sin(g)*(M+C*cos(g)*(2*M*M-1)))"
    var less = s.formula(text, [String("f"), String("e"), String("g"), String("c"), String("s")], [f, e, angle, c2, s2])
    var moved = s.p.scale(s.p.sub(east, _moving(s, less)), Float32(unit))
    return s.p.reshape(s.p.add(s.p.add(s.p.line(s.answer), _moving(s, rows[1])), moved), call.out_shape.dims())


# ================================================================================================ two bodies
def _state_of(mut s: RuleStatement, r: Int, v: Int, mu: Float64, mut lengths: Int, mut speeds: Int) raises -> List[Int]:
    """The six numbers of each body, (bodies, 1) each, in units where the body's distance and the constant are 1."""
    var bodies = s.p.shapes[r].count() // 3
    var place = s.p.reshape(r, [bodies, 3])
    var speed = s.p.reshape(v, [bodies, 3])
    lengths = s.hold(s.p.sqrt(s.p.sum(s.p.mul(place, place), [1])))
    speeds = s.hold(s.formula(String("sqrt(m/l)"), [String("m"), String("l")], [s.constant(mu), lengths]))
    var near = s.p.div(place, lengths)
    var slow = s.p.div(speed, speeds)
    var parts = List[Int]()
    for k in range(3):  # small-loop(x, y, z)
        parts.append(s.p.narrow(near, 1, k, 1))
    for k in range(3):  # small-loop(as above)
        parts.append(s.p.narrow(slow, 1, k, 1))
    return parts^


def _six() -> List[String]:
    return [String("x"), String("y"), String("z"), String("a"), String("b"), String("c")]


def _elements_of(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """h = r x v, e = (v^2 - 1 / r) r - (r.v) v, the node (-h_y, h_x): inc from |h_xy| and h_z, raan from h_x and -h_y, argp from
    e_z |h| and e.node, nu from (r.v) |h| and h^2 - r."""
    var r = s.arg(String("r"))
    var v = s.arg(String("v"))
    if r < 0 or v < 0 or s.p.shapes[r].count() != s.p.shapes[v].count() or call.output > 5:
        return -1
    var lengths = -1
    var speeds = -1
    var parts = _state_of(s, r, v, call.real("mu", _EARTH), lengths, speeds)
    var unit = _RADIAN if call.truth("deg", False) else 1.0
    var known = s.p.reshape(s.answer, [s.p.dim(parts[0], 0), 1])
    var names = _six()
    var common = String("R=sqrt(x*x+y*y+z*z); W=a*a+b*b+c*c; D=x*a+y*b+z*c; H=y*c-z*b; I=z*a-x*c; J=x*b-y*a; T=W-1/R; ")
    var made: Int
    if call.output == 0:
        made = s.p.mul(s.formula(common + "1/(2/R-W)", names, parts), lengths)
        _checked(s, s.p.div(made, lengths), s.p.div(known, lengths))
    elif call.output == 1:
        var square = s.formula(common + "(T*x-D*a)*(T*x-D*a)+(T*y-D*b)*(T*y-D*b)+(T*z-D*c)*(T*z-D*c)", names, parts)
        s.refuse(s.formula(String("lt(q,0.00000001)"), [String("q")], [square]), String("a circular orbit's eccentricity has no derivative"))
        made = s.p.sqrt(square)
        _checked(s, made, known)
    elif call.output == 2:
        var flat = s.formula(common + "H*H+I*I", names, parts)
        s.refuse(s.formula(String("lt(q,0.00000001)"), [String("q")], [flat]), String("an equatorial orbit's inclination has no derivative"))
        made = _angle(s, known, s.p.sqrt(flat), s.formula(common + "J", names, parts), unit)
    elif call.output == 3:
        made = _angle(s, known, s.formula(common + "H", names, parts), s.formula(common + "0-I", names, parts), unit)
    elif call.output == 4:
        var flat = s.formula(common + "H*H+I*I", names, parts)
        s.refuse(s.formula(String("lt(q,0.00000001)"), [String("q")], [flat]), String("an equatorial orbit has no node"))
        made = _angle(s, known, s.formula(common + "(T*z-D*c)*sqrt(H*H+I*I+J*J)", names, parts),
                      s.formula(common + "H*(T*y-D*b)-I*(T*x-D*a)", names, parts), unit)
    else:
        made = _angle(s, known, s.formula(common + "D*sqrt(H*H+I*I+J*J)", names, parts),
                      s.formula(common + "H*H+I*I+J*J-R", names, parts), unit)
    return s.p.reshape(made, call.out_shape.dims())


def _closed(call: RuleCall) raises -> Bool:
    """The motion is that of two bodies: Kepler's."""
    if call.name == "astro.kepler_propagate":
        return True
    return call.name == "astro.propagate_orbits" and call.text("force_model", String("two_body")) == "two_body"


def _two_bodies(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """r(t) = f r0 + g v0 and v(t) = f' r0 + g' v0; E the change of eccentric anomaly, whose cosine and sine the answer itself gives (f
    and f' are areas over h), and which moves by Kepler's equation E - (1 - 1/a) sin E + d (1 - cos E) / sqrt(a) = t / a^(3/2), d = r0.v0."""
    var r = s.arg(String("r0"))
    var v = s.arg(String("v0"))
    var time = s.arg(String("t") if call.name.endswith("kepler_propagate") else String("t_eval"))
    if r < 0 or v < 0 or time < 0 or s.p.shapes[r].count() != s.p.shapes[v].count() or call.output > 1 or len(s.others) != 1:
        return -1
    var times = s.p.shapes[time].count()
    var lengths = -1
    var speeds = -1
    var parts = _state_of(s, r, v, call.real("mu", _EARTH), lengths, speeds)
    var bodies = s.p.dim(parts[0], 0)
    if call.out_shape.count() != bodies * times * 3:
        return -1
    var since = s.p.reshape(time, [1, times])
    if not call.name.endswith("kepler_propagate"):
        since = s.p.sub(since, s.p.reshape(s.number_or(call, String("t0"), 0.0), [1, 1]))
    var passed = s.p.div(s.p.mul(since, speeds), lengths)  # (bodies, T)
    var place = s.p.reshape(s.answer if call.output == 0 else s.others[0], [bodies, times, 3])
    var speed = s.p.reshape(s.others[0] if call.output == 0 else s.answer, [bodies, times, 3])
    var names = _six()
    names.append(String("p"))
    names.append(String("q"))
    names.append(String("w"))
    var start = parts.copy()
    var here = List[Int]()
    var there = List[Int]()
    for k in range(3):  # small-loop(x, y, z)
        here.append(s.p.div(s.p.reshape(s.p.narrow(place, 2, k, 1), [bodies, times]), lengths))
        there.append(s.p.div(s.p.reshape(s.p.narrow(speed, 2, k, 1), [bodies, times]), speeds))
    var known = List[Int]()
    for k in range(6):  # small-loop(the state)
        known.append(s.hold(start[k]))
    var area = String("H=y*c-z*b; I=z*a-x*c; J=x*b-y*a; Q=H*H+I*I+J*J; ")
    var f = s.formula(area + "((q*c-w*b)*H+(w*a-p*c)*I+(p*b-q*a)*J)/Q", names,
                      [known[0], known[1], known[2], known[3], known[4], known[5], here[0], here[1], here[2]])
    var slope = s.formula(area + "((q*c-w*b)*H+(w*a-p*c)*I+(p*b-q*a)*J)/Q", names,
                          [known[0], known[1], known[2], known[3], known[4], known[5], there[0], there[1], there[2]])
    var far = s.formula(String("sqrt(p*p+q*q+w*w)"), [String("p"), String("q"), String("w")], here)
    var first = s.formula(String("sqrt(x*x+y*y+z*z)"), [String("x"), String("y"), String("z")], [start[0], start[1], start[2]])
    var axis = s.formula(String("1/(2/r-a*a-b*b-c*c)"), [String("r"), String("a"), String("b"), String("c")],
                         [first, start[3], start[4], start[5]])
    var d = s.formula(String("x*a+y*b+z*c"), _six(), start)
    s.refuse(s.p.compare(RULE_LE, axis, s.p.number(axis, Float32(0))), String("the orbit is not an ellipse"))
    # the change of eccentric anomaly, held: its cosine c, its sine s and, by Kepler's equation, itself
    var small: List[String] = [String("f"), String("r"), String("a"), String("l")]
    var c = s.hold(s.formula(String("1-(1-f)*r/a"), small, [f, first, axis, far]))
    var sine = s.hold(s.formula(String("0-f*r*l/sqrt(a)"), small, [slope, first, axis, far]))
    s.refuse(s.formula(String("gt(abs(c*c+s*s-1),0.02)"), [String("c"), String("s")], [c, sine]),
             String("the motion written again is not the function's own"))
    var all: List[String] = [String("c"), String("s"), String("r"), String("a"), String("d"), String("t")]
    var numbers: List[Int] = [c, sine, first, axis, d, passed]
    var turned = s.formula(String("t/(a*sqrt(a))+(1-r/a)*s-d/sqrt(a)*(1-c)"), all, numbers)
    var rate = s.hold(s.formula(String("1-(1-r/a)*c+d/sqrt(a)*s"), all, numbers))
    var step = s.p.div(_moving(s, turned), rate)  # dE
    all.append(String("e"))
    all.append(String("k"))
    numbers.append(step)
    numbers.append(s.hold(turned))
    var circle = String("C=c-s*e; S=s+c*e; ")
    var ends = List[Int]()
    if call.output == 0:
        ends = [s.formula(circle + "1-a/r*(1-C)", all, numbers), s.formula(circle + "t-a*sqrt(a)*(k+e-S)", all, numbers)]
    else:
        var length = String("L=a+(r-a)*C+d*sqrt(a)*S; ")
        ends = [s.formula(circle + length + "0-sqrt(a)/(r*L)*S", all, numbers), s.formula(circle + length + "1-a/L*(1-C)", all, numbers)]
    var made = List[Int]()
    for k in range(3):  # small-loop(x, y, z)
        var one = s.p.add(s.p.mul(ends[0], start[k]), s.p.mul(ends[1], start[k + 3]))
        made.append(s.p.reshape(s.p.mul(one, lengths if call.output == 0 else speeds), [bodies, times, 1]))
    var moved = _moving(s, s.p.join(made, 2))
    return s.p.add(s.answer, s.p.reshape(moved, call.out_shape.dims()))


# ================================================================================================ the other motions
def _motion(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The state by classical Runge-Kutta steps, as many between two output times as 48 allow, checked against the answer to 1 percent
    of the state's length."""
    var r = s.arg(String("r0"))
    var v = s.arg(String("v0"))
    var time = s.arg(String("t_eval"))
    if r < 0 or v < 0 or time < 0 or s.p.shapes[r].count() != s.p.shapes[v].count() or call.output > 1:
        return -1
    var times = s.p.shapes[time].count()
    var bodies = s.p.shapes[r].count() // 3
    if times > _MOST_STEPS or call.out_shape.count() != bodies * times * 3:
        return -1
    var steps = _MOST_STEPS // times
    var names = _six()
    var numbers = List[Int]()
    var texts = _force(call, s, names, numbers)
    var place = s.p.reshape(r, [bodies, 3])
    var speed = s.p.reshape(v, [bodies, 3])
    var state = List[Int]()
    for k in range(6):  # small-loop(the state)
        state.append(s.p.narrow(place if k < 3 else speed, 1, k % 3, 1))
    var line = s.p.line(time)
    var before = s.p.reshape(s.number_or(call, String("t0"), 0.0), [1, 1])
    var made = List[Int]()
    for t in range(times):  # driver-loop: over the output times, each from the state of the one before
        var now = s.p.reshape(s.p.narrow(line, 0, t, 1), [1, 1])
        var h = s.p.scale(s.p.sub(now, before), Float32(1.0 / Float64(steps)))
        before = now
        for _ in range(steps):  # driver-loop: over the steps of one interval
            var total = List[Int]()
            var slope = List[Int]()
            for stage in range(4):  # small-loop(the four stages)
                var at = state.copy()
                if stage > 0:
                    var part = s.p.scale(h, Float32(1.0 if stage == 3 else 0.5))
                    for k in range(6):  # small-loop(the state)
                        at[k] = s.p.add(state[k], s.p.mul(part, slope[k]))
                slope = [at[3], at[4], at[5]]
                var args = at.copy()
                for k in range(len(numbers)):  # small-loop(the force's constants)
                    args.append(numbers[k])
                for k in range(3):  # small-loop(x, y, z)
                    slope.append(s.formula(texts[k], names, args))
                for k in range(6):  # small-loop(the state)
                    var weighed = s.p.scale(slope[k], Float32(1.0 if stage == 0 or stage == 3 else 2.0))
                    if stage == 0:
                        total.append(weighed)
                    else:
                        total[k] = s.p.add(total[k], weighed)
            for k in range(6):  # small-loop(the state)
                state[k] = s.p.add(state[k], s.p.scale(s.p.mul(h, total[k]), Float32(1.0 / 6.0)))
        var first = 0 if call.output == 0 else 3
        made.append(s.p.reshape(s.p.join([state[first], state[first + 1], state[first + 2]], 1), [bodies, 1, 3]))
    var all = s.p.join(made, 1)
    var known = s.p.reshape(s.answer, [bodies, times, 3])
    var size = s.p.sqrt(s.p.sum(s.p.mul(known, known), [2]))
    s.refuse(s.formula(String("gt(abs(a-b),0.01*n+0.001)"), [String("a"), String("b"), String("n")], [s.hold(all), known, size]),
             String("the motion in 48 steps is not the function's own: fewer or nearer output times"))
    return s.p.reshape(s.p.add(known, _moving(s, all)), call.out_shape.dims())


def _force(call: RuleCall, mut s: RuleStatement, mut names: List[String], mut numbers: List[Int]) raises -> List[String]:
    """The acceleration along x, y and z as expressions of the state x, y, z, a, b, c and the constants appended here."""
    var falls = call.name == "astro.ballistic_trajectory"
    var model = String("drag") if falls else call.text("force_model", String("two_body"))
    var drags = (falls or model.endswith("drag")) and call.real("ballistic_coefficient", 0.0) != 0.0
    names.append(String("m"))
    numbers.append(s.constant(call.real("g", 9.80665) if falls else call.real("mu", _EARTH)))
    var common = String("")
    var parts: List[String] = [String("x-x"), String("y-y"), String("z-z-m")]
    if not falls:
        names.append(String("q"))
        numbers.append(s.constant(call.real("r_eq", 6378137.0)))
        common = String("S=x*x+y*y+z*z; R=sqrt(S); K=m/(S*R); ")
        parts = [String("0-K*x"), String("0-K*y"), String("0-K*z")]
        if model.startswith("j2"):
            names.append(String("j"))
            numbers.append(s.constant(call.real("j2", 0.00108262668)))
            common += "C=1.5*j*K*(q/R)*(q/R); F=5*z*z/S; "
            parts[0] += "+C*x*(F-1)"
            parts[1] += "+C*y*(F-1)"
            parts[2] += "+C*z*(F-3)"
    if drags:
        var added: List[String] = [String("k"), String("h"), String("l"), String("o")]
        var values: List[Float64] = [0.5 * call.real("rho0", 1.225) * call.real("ballistic_coefficient", 0.0), call.real("h0", 0.0),
                                     call.real("scale_height", 8500.0), 0.0 if falls else call.real("omega", 7.292115e-05)]
        for k in range(4):  # small-loop(the air's constants)
            names.append(added[k].copy())
            numbers.append(s.constant(values[k]))
        common += "U=a+o*y; V=b-o*x; N=U*U+V*V+c*c; "
        common += "D=k*exp(0-(" + (String("z") if falls else String("R-q")) + "-h)/l)*where(gt(N,0),sqrt(where(gt(N,0),N,1)),0); "
        parts[0] += "-D*U"
        parts[1] += "-D*V"
        parts[2] += "-D*c"
    var texts = List[String]()
    for k in range(3):  # small-loop(x, y, z)
        texts.append(common + parts[k])
    return texts^
