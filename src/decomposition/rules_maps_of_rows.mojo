# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE AN EMBEDDING PUTS THE ROWS IT WAS FITTED ON, THROUGH THE FIT (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part
(f)), answered by decomposition/rule_rows_maps.mojo. The classes' answers are those of the functions of the same bodies, so the statements
are decomposition/rules_embeddings.mojo's, after the graph each class makes of its rows:

  SpectralEmbedding.embedding_, SpectralClustering.embedding_
        the graph: exp(-gamma |x_i - x_j|^2) with affinity='rbf' (gamma None: 1 / the columns), the rows themselves with 'precomputed';
        then the normalized Laplacian's eigenvectors. A graph of nearest rows is 0 and 1: constant, and refused
  DiffusionMap  the graph W given: K = W / (q q'), q its rows' sums; T = K / (z z'), z the roots of K's rows' sums
        embedding_    T's eigenvectors v; eigenvalues_   v' T v
        pseudotime    D_i / max D, D_i^2 = sum_l (e_l / (1 - e_l))^2 (v_il - v_rl)^2 from the root r (e_l >= 0.9994: the factor 1)
  MDS.embedding_, MDS.stress_     smacof's, of the rows' Euclidean distances, or of the dissimilarities given
  TSNE.embedding_, TSNE.kl_divergence_     by the conditions of the divergence's minimum (decomposition/rules_neighbour_places.mojo)

REFUSED in words: what those statements refuse (two eigenvalues that are one, a fit that did not converge, more rows than 511), and a
pseudotime two of whose rows stand at 0.

CARE: once per node, output and set of shapes; the solves are over at most 512 unknowns. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_NE
from autograd.function_rule_rows import _apart_squared
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.member_family import MEMBER_FIT_ROWS, member_fit_tensors
from autograd.rule_door import RULE_FIT_X
from decomposition.rules_embeddings import eigenvectors_of, laplacian_vectors, scaled_places
from decomposition.rules_neighbour_places import neighbour_places

comptime _MOST_ROWS = 511
comptime _MOST_VALUES = 67108864


def maps_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The other numbers of the fit a statement reads; False: no rule for these arguments."""
    var given = call.whole("@fit", 0)
    if member_fit_tensors(given) < 1:
        return False
    var rows = call.in_shapes[len(call.in_shapes) - member_fit_tensors(given)]
    if rows.ndim != 2 or rows.d[0] > _MOST_ROWS or rows.d[0] < 2:
        return False
    var n = rows.d[0]
    if call.name == "DiffusionMap.eigenvalues_" or call.name == "DiffusionMap.pseudotime":
        var k = call.whole("#eigenvalues_", 0)
        if k < 1 or given != RULE_FIT_X:
            return False
        names.append(String("embedding_"))
        dims.append([n, k])
    elif call.name == "MDS.stress_" or call.name == "TSNE.kl_divergence_":
        names.append(String("embedding_"))
        dims.append([n, call.whole("n_components", 2)])
    return True


def maps_state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
    """The answer's formula, -1 where these arguments have none (module note)."""
    var x = s.arg(String(MEMBER_FIT_ROWS))
    if x < 0 or s.p.rank(x) != 2:
        return -1
    if word == "spectral":
        return _by_laplacian(call, s, x)
    if word == "diffusion":
        return _by_diffusion(call, s, x)
    if word == "neighbours":
        return neighbour_places(call, s, x)
    return _by_scaling(call, s, x)


def _by_laplacian(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    var clusters = call.name.startswith("SpectralClustering.")
    var affinity = call.text("affinity", String("rbf") if clusters else String("nearest_neighbors"))
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    if call.out_shape.ndim != 2:
        return -1
    if affinity == "precomputed":
        return laplacian_vectors(s, x, True) if d == n else -1
    if affinity != "rbf" or n * n * d > _MOST_VALUES:
        return -1
    var gamma = call.real("gamma", 1.0 if clusters else 1.0 / Float64(d))
    var weights = s.formula(String("exp(0-g*q)"), [String("g"), String("q")], [s.constant(gamma), _apart_squared(s, x)])
    return laplacian_vectors(s, weights, True)


def _by_diffusion(call: RuleCall, mut s: RuleStatement, w: Int) raises -> Int:
    var n = s.p.dim(w, 0)
    if s.p.dim(w, 1) != n:
        return -1
    var q = s.p.sum(w, [1])
    var kernel = s.p.div(s.p.div(w, q), s.p.transpose(q))
    var z = s.p.sqrt(s.p.sum(kernel, [1]))
    var table = s.p.div(s.p.div(kernel, z), s.p.transpose(z))
    # (the graph given is taken as symmetric, which the fit requires: the two halves of a cell move alike)
    table = s.p.scale(s.p.add(table, s.p.transpose(table)), Float32(0.5))
    if call.name == "DiffusionMap.embedding_":
        return eigenvectors_of(s, table, s.answer) if call.out_shape.ndim == 2 else -1
    if len(s.others) != 1:
        return -1
    var known = s.others[0]
    var k = s.p.dim(known, 1)
    if call.name == "DiffusionMap.eigenvalues_":
        var values = s.p.line(s.p.sum(s.p.mul(known, s.p.matmul(table, known)), [0]))
        stated_checked(s, values, s.answer, "0.0001")
        return values
    var vectors = eigenvectors_of(s, table, known)
    var held = s.hold(vectors)
    var values = s.p.sum(s.p.mul(held, s.p.matmul(table, held)), [0])  # (1, k), moving as the eigenvalues do
    # the root is the row at 0
    var at_root = s.hold(s.p.compare(RULE_EQ, s.p.reshape(s.answer, [n, 1]), s.p.full([1, 1], Float32(0))))
    var count = s.p.sum(at_root, [0])
    s.refuse(s.p.compare(RULE_NE, count, s.p.full([1, 1], Float32(1))), String("two rows stand at the pseudotime 0"))
    var root = s.p.matmul(s.p.transpose(at_root), vectors)
    var factor = s.formula(String("where(lt(e,0.9994),e/where(lt(e,0.9994),1-e,1),1)"), [String("e")], [values])
    var steps = s.p.mul(s.p.sub(vectors, root), factor)
    var squares = s.p.sum(s.p.mul(steps, steps), [1])
    var far = s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("q")], [squares])
    var made = s.p.line(s.p.div(far, s.p.largest(far, [0])))
    if k < 1 or call.out_shape.count() != n:
        return -1
    stated_checked(s, made, s.answer, "0.0001")
    return made


def _by_scaling(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    var n = s.p.dim(x, 0)
    if not call.truth("metric_mds", True):
        return -1
    var stress = call.name == "MDS.stress_"
    if stress and not call.is_text("normalized_stress") and call.truth("normalized_stress", False):
        return -1
    var metric = call.text("metric", String("euclidean"))
    var t: Int
    if metric == "precomputed":
        t = x
        if s.p.dim(x, 1) != n:
            return -1
    elif metric == "euclidean" and call.at("metric_params") < 0 and n * n * s.p.dim(x, 1) <= _MOST_VALUES:
        var squares = _apart_squared(s, x)
        t = s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("q")], [squares])
    else:
        return -1
    if not stress:
        return scaled_places(s, t, s.answer, False)
    var known = s.others[0] if len(s.others) == 1 else -1
    return scaled_places(s, t, known, True) if known >= 0 else -1
