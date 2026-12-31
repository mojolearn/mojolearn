# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""EMBEDDINGS AND FACTORIZATIONS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the functions since
lane w1110e, answered by decomposition/rule_rows_logdet.mojo), over autograd/function_rule_state.mojo. An answer that is a solution moves
by the conditions it meets, its iterations unread.

  manifold.spectral_embedding        eigenvectors of the normalized graph, each by its bordered system, over the roots of the degrees
  manifold.locally_linear_embedding  (method 'standard') eigenvectors of (I - W)'(I - W), W the barycenter weights of the neighbours
  manifold.smacof                    (metric) the stress' gradient is 0; the turns and shifts, which leave the stress as it is, held at 0
  decomposition.randomized_svd       singular triplets, as the exact ones it approximates (refused where it is not near them)
  decomposition.fastica              the sources, as many as features, 'parallel': their covariance is I and E[g(s) s'] is symmetric
  decomposition.non_negative_factorization   W for the H given (update_H=False): on the entries that are not 0, (X - W H) H' = 0

REFUSED in words: two eigenvalues that are one; an answer that did not converge; more rows than 512 of an eigenvector's system.
  decomposition.dict_learning, dict_learning_online   the code and the atoms, where the passes converged (decomposition/rules_dictionary.mojo)
  utils.extmath.randomized_range_finder   the Q of a QR of A (A' A)^q W, W the drawn matrix as the function answers it of the unit matrix

CARE: once per node, output and set of shapes; the loops are over a call's axes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_LE, RULE_NE, rule_mark
from autograd.function_rule_parts import EMBEDDINGS_FIRST
from autograd.function_rule_rows import _apart_squared
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting, _index, _spread
from autograd.function_rule_support import _moving
from autograd.function_rules_expr import rule_row
from autograd.rule_sparse import eigen_apart as _apart, eigen_bordered as _bordered, sparse_args, sparse_table
from core.member_schema_types import SCHEMA_VALUE_TEXT, SchemaValue
from decomposition.rules_dictionary import learned_outputs, learned_state, learned_words

comptime EMBEDDING_NAMES: StaticString = """
manifold.spectral_embedding,manifold.locally_linear_embedding,manifold.smacof
decomposition.randomized_svd,decomposition.fastica,decomposition.non_negative_factorization
decomposition.dict_learning,decomposition.dict_learning_online,utils.extmath.randomized_range_finder
"""

comptime _MOST_VALUES = 67108864
comptime _MOST_SYSTEM = 512
comptime _FAR = 1e30
#: the most columns of A, and power iterations, of a range finder's rule: the drawn matrix is asked of a unit matrix of that size
comptime _MOST_DRAWN = 2048
comptime _MOST_TURNS = 32


def embeddings_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return EMBEDDINGS_FIRST if rule_row(EMBEDDING_NAMES, name, row) >= 0 else -1


def embeddings_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name == "decomposition.dict_learning" or name == "decomposition.dict_learning_online":
        return learned_words()
    if name == "utils.extmath.randomized_range_finder":
        return String(". Its rule serves A, with size at most A's smaller side and at most 2048 columns of A: the drawn matrix stands")
    if name == "manifold.diffusion_pseudotime":
        return String(". It is given a fitted map; its steps of the path are choices")
    if name == "manifold.locally_linear_embedding":
        return String(". Its rule serves X of at most 511 rows, with method='standard'")
    if name == "manifold.spectral_embedding":
        return String(". Its rule serves a precomputed adjacency of at most 511 rows, with respect to adjacency")
    if name == "manifold.smacof":
        return String(". Its rule serves metric dissimilarities, of at most 500 coordinates")
    if name == "decomposition.randomized_svd":
        return String(". Its rule serves the data; the settings are constants")
    if name == "decomposition.fastica":
        return String(". Its rule serves the sources, as many as features and at most 16, with algorithm='parallel' and unit variance; "
                      + "K and W are read from them")
    if name == "decomposition.non_negative_factorization":
        return String(". Its rule serves W in X and H, with update_H=False, the squared loss and no penalty; with both unknown a scale "
                      + "moves freely between them")
    return String("")


def embeddings_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents."""
    ref name = call.name
    if name.startswith("decomposition.dict_learning"):
        learned_outputs(call, outputs, dims)
    elif name == "manifold.locally_linear_embedding" or name == "manifold.smacof":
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
    if name == "decomposition.randomized_svd":
        return _triplets(call, s)
    if name == "decomposition.fastica":
        return _sources(call, s)
    if name == "utils.extmath.randomized_range_finder":
        return _basis(call, s)
    if name == "decomposition.dict_learning" or name == "decomposition.dict_learning_online":
        return learned_state(call, s)
    return _parts_of(call, s)


# ================================================================================================ steps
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


def eigenvectors_of(mut s: RuleStatement, table: Int, known: Int) raises -> Int:
    """`known` (n, k), eigenvectors of the symmetric `table` of any lengths, moving with it, each at its own length."""
    var length = s.hold(s.p.sqrt(s.p.sum(s.p.mul(known, known), [0])))
    return s.p.mul(_vectors(s, table, s.hold(s.p.div(known, length))), length)


# ================================================================================================ embeddings
def _spectral(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.output != 0 or call.text("affinity", String("precomputed")) != "precomputed" or call.out_shape.ndim != 2:
        return -1
    var given = sparse_args(call, s, String("adjacency"))
    if len(given) != 1 or given[0].rows != given[0].cols or given[0].rows + 1 > _MOST_SYSTEM:
        return -1
    return laplacian_vectors(s, sparse_table(s, given[0]), call.truth("norm_laplacian", True))


def laplacian_vectors(mut s: RuleStatement, weights: Int, normalized: Bool) raises -> Int:
    """The answer, (n, k): the eigenvectors of the Laplacian of the graph `weights` (n, n), its diagonal unread, over the roots of the
    degrees where it is `normalized`. (Out of `_spectral`, unchanged, for the classes of the same body: lane w1249.)"""
    var n = s.p.dim(weights, 0)
    var graph = s.p.mul(weights, s.p.pattern(n, RULE_NE))
    var degree = s.p.sum(graph, [1])  # (n, 1)
    var root = -1
    var table: Int
    if normalized:
        root = s.formula(String("where(gt(d,0),sqrt(where(gt(d,0),d,1)),1)"), [String("d")], [degree])
        table = s.p.div(s.p.div(graph, root), s.p.transpose(root))
    else:
        table = s.p.sub(graph, s.p.mul(s.p.pattern(n, RULE_EQ), degree))
    var known = s.answer
    if root >= 0:
        known = s.p.mul(known, s.hold(root))
    var moved = eigenvectors_of(s, table, known)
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
        stated_checked(s, error, s.answer, "0.0001")
        return s.p.reshape(error, call.out_shape.dims())
    return _vectors(s, table, known)


def _scaling(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """At the answer Y the gradient of the stress, R_i = sum over j of (1 - t_ij / d_ij) (y_i - y_j), is 0. Its derivative H in Y is
    singular in the shifts and turns of Y: bordered by them."""
    var t = s.arg(String("dissimilarities"))
    if t < 0 or not call.truth("metric", True) or s.p.rank(t) != 2 or call.output > 1:
        return -1
    var known = s.answer
    if call.output == 1:
        if len(s.others) != 1 or not call.is_text("normalized_stress") and call.truth("normalized_stress", False):
            return -1
        known = s.others[0]
    var made = scaled_places(s, t, known, call.output == 1)
    return s.p.reshape(made, call.out_shape.dims()) if made >= 0 else -1


def scaled_places(mut s: RuleStatement, t: Int, known: Int, stress: Bool) raises -> Int:
    """The places `known` (n, d) of least stress for the dissimilarities t (n, n), or (`stress`) that stress. (Out of `_scaling`,
    unchanged, for the class of the same body: lane w1249.)"""
    var n = s.p.dim(t, 0)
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
    if stress:
        var short = s.p.mul(s.p.sub(far, t), off)
        var made = s.p.scale(s.total(s.p.mul(short, short)), Float32(0.5))
        stated_checked(s, made, s.answer, "0.0001")
        return made
    return free_places(s, known, share, s.p.div(ratio, s.p.mul(far, far)), -1, pull, 0.0)


def free_places(mut s: RuleStatement, known: Int, share: Int, bend: Int, beside: Int, pull: Int, reach: Float64) raises -> Int:
    """The places `known` (n, d) at which the n d numbers `pull` are 0, moving as `pull` does with `known` held. pull_i = sum over j of
    a_ij (y_i - y_j), a symmetric (n, n) and 0 on the diagonal, with the derivative in the places
      sum over j of (a_ij I + b_ij u u')(dy_i - dy_j) + `beside` dy,   u = y_i - y_j
    where `share` is a, `bend` b and `beside` (n d, n d) or -1: none. It is singular in the shifts and the turns of the places, which
    are held. (Out of `scaled_places`, whose a is 1 - t / d and b is t / d^3, for the class whose places are a t-SNE's: lane w1249.)
    `reach` above 0: how far the places may be from the stationary ones, as a share of the greatest coordinate, told by Newton's
    step from them (one more solve of the guard's); a pull that is small says nothing of that where the table is nearly singular."""
    var n = s.p.dim(known, 0)
    var d = s.p.dim(known, 1)
    var unit = s.p.pattern(n, RULE_EQ)
    var step = s.p.sub(s.p.reshape(known, [n, 1, d]), s.p.reshape(known, [1, n, d]))
    var square = s.p.mul(s.p.reshape(step, [n, n, d, 1]), s.p.reshape(step, [n, n, 1, d]))
    var axes = s.p.reshape(s.p.pattern(d, RULE_EQ), [1, 1, d, d])
    var block = s.p.add(s.p.mul(s.p.reshape(share, [n, n, 1, 1]), axes), s.p.mul(s.p.reshape(bend, [n, n, 1, 1]), square))
    var whole = s.p.sub(s.p.mul(s.p.sum(block, [1]), s.p.reshape(unit, [n, n, 1, 1])), block)
    var table = s.p.reshape(s.p.permute(whole, [0, 2, 1, 3]), [n * d, n * d])
    if beside >= 0:
        table = s.p.add(table, beside)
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
    if reach > 0.0 and s.side == 1:
        var short = s.p.pad(s.p.reshape(s.hold(pull), [n * d, 1]), 0, 0, q)
        var newton = s.call(String("linalg.solve"), [String("a"), String("b")], [s.hold(s.p.join([above, below], 0)), short], [n * d + q, 1])
        s.refuse(s.formula(String("1-le(abs(e),r*m)"), [String("e"), String("r"), String("m")],
                           [s.p.narrow(newton, 0, 0, n * d), s.constant(reach), s.p.reshape(s.p.worst(s.p.abs(known)), [1, 1])]),
                 String("the places are no minimum of the divergence: more max_iter, or another learning_rate"))
    return s.p.add(known, s.p.reshape(s.p.narrow(moved, 0, 0, n * d), [n, d]))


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


def _basis(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """randomized_range_finder's Q (lane w1249): the columns of A (A' A)^q W made orthonormal from the first on, W the drawn test matrix.
    What stands between the products only takes combinations of the columns before (a QR, an LU's L, nothing), so column j of Q spans
    with those before it what the first j + 1 columns of A (A' A)^q W do, and is that QR's up to its sign, which stands. W is not
    answered, but the function answers it of the unit matrix: with no power iteration, its columns made orthonormal the same way,
    which changes none of those spans."""
    var a = s.arg(String("A"))
    if a < 0 or s.p.rank(a) != 2 or call.output != 0 or call.out_shape.ndim != 2:
        return -1
    var m = s.p.dim(a, 0)
    var n = s.p.dim(a, 1)
    var k = call.out_shape.d[1]
    var turns = call.whole("n_iter", 0)
    if k < 1 or k > n or k > m or n > _MOST_DRAWN or turns < 0 or turns > _MOST_TURNS:
        return -1  # (columns past the matrix' smaller side complete the basis: they are drawn, and no part of the range)
    var members = rule_mark(String("A"), 0) + ", \"size\": " + String(k) + ", \"n_iter\": 0"
    var at = call.at("random_state")
    if at >= 0:
        members += ", \"random_state\": " + String(call.values[at].integer)
    var drawn = s.p.call(call.name, [s.p.pattern(n, RULE_EQ)], members, [n, k])
    var economic = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("economic"))
    var keys: List[String] = [String("a")]
    var named: List[String] = [String("mode")]
    var values: List[SchemaValue] = [economic.copy()]
    var spanned = s.p.matmul(a, drawn)
    for _ in range(turns):  # driver-loop: over the power iterations
        spanned = s.call_with(String("linalg.qr"), keys, [spanned], named, values, [m, k])
        var across = s.p.matmul(s.p.transpose(a), spanned)
        across = s.call_with(String("linalg.qr"), keys, [across], named, values, [n, k])
        spanned = s.p.matmul(a, across)
    var made = s.call_with(String("linalg.qr"), keys, [spanned], named, values, [m, k])
    var signs = s.hold(s.p.sign(s.p.sum(s.p.mul(s.hold(made), s.answer), [0])))
    made = s.p.mul(made, signs)
    stated_checked(s, made, s.answer, "0.002")
    return made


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
