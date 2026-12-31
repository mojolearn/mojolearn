# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HARMONY'S CORRECTED CELLS, IN THE CELLS, THROUGH THE FIT (audit w1249a, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)),
answered by cluster/rule_rows_clusterers.mojo: Harmony.embedding_, R_ and cluster_centers_. The fit is a fixed count of passes
(x_cluster/harmony.mojo), each a formula of the cells Z and of what the pass before left, so its derivative is the passes', written again
one by one. Which cluster a cell begins in (the k-means), the order of the blocks (the seed's stream) and how many rounds were run stand.

  start       U = Z over its rows' lengths; Y the means of U by the k-means' labels, of length 1
  a round     R = softmax(-|u_i - y_j|^2 / sigma) along j, and S that R
              a block of cells B, in the stream's order: with R of the other cells alone, for cell i of batch b and cluster j
                  E = pr_b sum_l R_lj        O = sum over the cells l of batch b of R_lj
                  R_ij = S_ij ((2 E + 1) / (O + E + 1))^theta, over its sum along j
              the ridge regression of Z on the batches, a cluster at a time. For one covariate its matrix is an arrow, solved in closed
              form: L the penalty (lamb, or alpha E), q = L / (O + L), c = R / (O + L)
                  w0_j = sum_i q_ij R_ij z_i / sum_i q_ij R_ij
                  embedding_i = z_i - sum_j c_ij (sum over the cells l of i's batch of R_lj z_l - O_ij w0_j)
              U the corrected cells and Y the w0, each of length 1

E and O are written by cell (a batch's number stands at each of its cells), so no count of batches enters: products of n by n tables.

REFUSED in words: several batch covariates, reference_values, theta or lamb a list, max_iter_kmeans above 5 (the test that ends a round's
iterations early begins after the fifth, and the state does not say how many were run), more than 1024 blocks in all, more than 2048
cells, a batch that is no tensor of the session, a cell at the origin; passes that do not give the fit's answer again in float32.

CARE: once per node, output and set of shapes; the loops are over rounds, iterations and blocks, about twenty operations each. The fit pays
nothing for it. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, rule_mark
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _add_at, _counting
from autograd.member_family import MEMBER_FIT_ROWS, MEMBER_FIT_TARGET
from cluster.rules_groups import _means
from x_cluster.bodies import SplitMix64
from x_cluster.harmony import _block_order, harmony_blocks

comptime _MOST_CELLS = 2048
comptime _MOST_BLOCKS = 1024
#: the iterations of a round that are run whatever the objective does (x_cluster/harmony.mojo HM_WINDOW + 2)
comptime _ALL_RUN = 5


def _whole_one(call: RuleCall, name: String) raises -> Int:
    var held = call.whole_list(name)
    return held[0] if len(held) == 1 else 0


def _is_list(call: RuleCall, name: String) -> Bool:
    var at = call.at(name)
    return at >= 0 and (len(call.values[at].numbers) > 0 or call.is_text(name))


def _of_length_one(mut s: RuleStatement, v: Int) raises -> Int:
    """The rows of v over their lengths (a row of zeros: no number, which the guard refuses)."""
    return s.p.div(v, s.p.sqrt(s.p.sum(s.p.mul(v, v), [1])))


def _near(mut s: RuleStatement, u: Int, y: Int, sigma: Float64) raises -> Int:
    """(n, k): the softmax along the clusters of -|u_i - y_j|^2 / sigma."""
    var ends = s.p.add(s.p.sum(s.p.mul(u, u), [1]), s.p.transpose(s.p.sum(s.p.mul(y, y), [1])))
    var far = s.p.sub(ends, s.p.scale(s.p.matmul(u, s.p.transpose(y)), Float32(2)))
    var v = s.p.scale(far, Float32(-1.0 / sigma))
    var powers = s.exp(s.p.sub(v, s.hold(s.p.largest(v, [1]))))
    return s.p.div(powers, s.p.sum(powers, [1]))


def _turned(mut s: RuleStatement, r: Int, base: Int, mask: Int, same: Int, share: Int, theta: Int) raises -> Int:
    """(n, k): R after the cells of `mask` (n, 1) took theirs anew, the others' R standing (module note, a block of cells)."""
    var rest = s.p.mul(r, s.p.sub(s.p.number(mask, Float32(1)), mask))
    var seen = s.p.matmul(same, rest)
    var expected = s.p.mul(s.p.sum(rest, [0]), share)
    var penalty = s.formula(String("exp(t*log((2*e+1)/(o+e+1)))"), [String("t"), String("e"), String("o")], [theta, expected, seen])
    var taken = s.p.mul(base, penalty)
    taken = s.p.div(taken, s.p.sum(taken, [1]))
    return s.p.add(rest, s.p.mul(taken, mask))


def harmonized_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The fit's passes again (module note), -1 where these arguments have none."""
    var z = s.arg(String(MEMBER_FIT_ROWS))
    var batch = s.arg(String(MEMBER_FIT_TARGET))
    if z < 0 or batch < 0 or s.p.rank(z) != 2:
        return -1
    var n = s.p.dim(z, 0)
    var d = s.p.dim(z, 1)
    var k = _whole_one(call, String("#whole n_clusters_"))
    var rounds = _whole_one(call, String("#whole n_iter_"))
    var turns = call.whole("max_iter_kmeans", 4)
    if (s.p.shapes[batch].count() != n or n < 2 or n > _MOST_CELLS or k < 1 or k > n or rounds < 1 or turns < 1 or turns > _ALL_RUN
            or call.at("reference_values") >= 0 or _is_list(call, String("theta")) or _is_list(call, String("lamb"))):
        return -1
    var blocks = harmony_blocks(n, call.real("block_size", 0.05))
    if rounds * turns * blocks > _MOST_BLOCKS:
        return -1
    var seed = 0
    if call.at("random_state") >= 0:
        seed = Int(call.values[call.at("random_state")].integer)
    var sigma = call.real("sigma", 0.1)
    var tau = call.real("tau", 0.0)
    var given = s.p.values(batch, call.in_ids[call.array(MEMBER_FIT_TARGET)])
    var same = s.hold(s.p.compare(RULE_EQ, s.p.reshape(given, [n, 1]), s.p.reshape(given, [1, n])))
    var many = s.hold(s.p.sum(same, [1]))  # (n, 1): the cells of the cell's batch
    var share = s.hold(s.p.scale(many, Float32(1.0 / Float64(n))))
    var theta = s.p.full([n, 1], Float32(call.real("theta", 2.0)))
    if tau > 0.0:
        theta = s.hold(s.formula(String("x=m/w; t*(1-exp(0-x*x))"), [String("m"), String("w"), String("t")],
                                 [many, s.constant(Float64(k) * tau), theta]))
    var penalty = call.real("lamb", -1.0)  # (None, and -1: estimated)
    # the start
    var u = _of_length_one(s, z)
    var labels = s.p.full([n], Float32(0))
    if k > 1:
        var members = (rule_mark(String("X"), 0) + ", \"n_clusters\": " + String(k) + ", \"n_init\": 10, \"max_iter\": 25, \"tol\": 0.0001, "
                       + "\"random_state\": " + String(seed))
        labels = s.p.values(s.p.output(s.p.call(String("cluster.k_means"), [s.hold(u)], members, [k, d]), 1, [n]), True)
    var y = _of_length_one(s, _means(s, u, s.p.full([n], Float32(1)), labels, k))
    var stream = SplitMix64(UInt64(seed) ^ UInt64(0x48524D59))  # (x_cluster/harmony.mojo `harmony_fit`)
    var length = n // blocks
    var longer = n - length * blocks
    var r = -1
    var moved = -1
    var counting = _counting(s.p, n)
    for _ in range(rounds):  # driver-loop: over Harmony's rounds
        r = _near(s, u, y, sigma)
        var base = r
        for _ in range(turns):  # driver-loop: over the clustering iterations
            var order = _block_order(stream, n)
            var cells = s.hold(s.formula(String("v=a*s+c; v-n*floor(v/n)"), [String("s"), String("a"), String("c"), String("n")],
                                         [counting, s.constant(Float64(order[0])), s.constant(Float64(order[1])), s.constant(Float64(n))]))
            var lo = 0
            for bl in range(blocks):  # driver-loop: over the blocks (each reads the ones before it)
                var size = length + (1 if bl < longer else 0)
                if size > 0:
                    var mask = _add_at(s.p, [n], [s.p.narrow(cells, 0, lo, size)], [size], s.p.full([size], Float32(1)))
                    r = _turned(s, r, base, s.hold(s.p.reshape(mask, [n, 1])), same, share, theta)
                lo += size
        # the ridge correction
        var seen = s.p.matmul(same, r)
        var ridge = s.p.full([1, 1], Float32(penalty))
        if penalty == -1.0:
            ridge = s.p.scale(s.p.mul(s.p.sum(r, [0]), share), Float32(call.real("alpha", 0.2)))
        var below = s.p.add(seen, ridge)
        var weights = s.p.mul(s.p.div(ridge, below), r)
        var middles = s.p.div(s.p.matmul(s.p.transpose(weights), z), s.p.transpose(s.p.sum(weights, [0])))  # (k, d)
        var each = s.p.div(r, below)
        var of_batch = s.p.matmul(s.p.mul(s.p.matmul(each, s.p.transpose(r)), same), z)
        moved = s.p.sub(z, s.p.sub(of_batch, s.p.matmul(s.p.mul(each, seen), middles)))
        y = _of_length_one(s, middles)
        u = _of_length_one(s, moved)
    var made = moved
    if call.name.endswith(".R_"):
        made = r
    elif call.name.endswith(".cluster_centers_"):
        made = y
    if s.p.shapes[made].count() != call.out_shape.count():
        return -1
    stated_checked(s, made, s.answer, "0.0001")
    return made
