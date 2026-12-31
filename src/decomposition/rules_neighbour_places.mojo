# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE T-SNE PUTS THE ROWS IT WAS FITTED ON, THROUGH THE FIT (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)),
answered by decomposition/rule_rows_maps.mojo beside the other embeddings. TSNE.embedding_ and TSNE.kl_divergence_ in the rows X:

  D_ij = |x_i - x_j|^2     p_j|i = exp(-b_i D_ij) / its sum over row i's nearest rows (every other one with method='exact'), b_i such
  that the entropy of p_.|i is log(perplexity)     P = (p + p') / 2 n     w_ij = 1 / (1 + |y_i - y_j|^2), Q = w / Z, Z the sum of w
  the places Y         a minimum of KL = sum P log(P / Q): sum over j of (P_ij - Q_ij) w_ij (y_i - y_j) = 0 for every i

b_i moves with D by its own equation: at the root b of H(b) = log(perplexity) the step b - (H - log(perplexity)) / H'(b), H' = -b Var(D),
is b itself with b's derivative. The places move by the conditions above (decomposition/rules_embeddings.mojo `free_places`, their shifts
and turns held, which no distance between the places reads); the divergence, at a minimum in Y, by P alone.

REFUSED in words: places that are not a minimum (the descent was cut short by max_iter, by n_iter_without_progress or a learning rate):
a pull above 0.005 of the greatest sum of attractions, or a minimum that Newton's step puts further off than 0.01 of the greatest
coordinate (a small pull alone does not say it: along a direction in which the divergence hardly bends the minimum is far); a metric other than Euclid's; more than 512 coordinates. Which rows are nearest stands, as it does between two distances' ties.

CARE: once per node, output and set of shapes; the root is found by 30 halvings in the backward and in its guard, n^2 numbers each.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_NE
from autograd.function_rule_rows import _apart_squared
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting
from checks.numerics import identical_log64
from decomposition.rules_embeddings import free_places

comptime _MOST_VALUES = 67108864
comptime _MOST_SYSTEM = 512
comptime _FAR = 1e30
#: how far the places may be from the minimum by Newton's step, over the greatest coordinate (the derivative is off by as much)
comptime _REACH = 0.01
comptime _HALVINGS = 30


def neighbour_places(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """The answer's formula, -1 where these arguments have none (module note)."""
    var divergence = call.name == "TSNE.kl_divergence_"
    if divergence and len(s.others) != 1:
        return -1
    var known = s.others[0] if divergence else s.answer
    var n = s.p.dim(x, 0)
    if s.p.rank(known) != 2 or n < 3 or n * n * s.p.dim(x, 1) > _MOST_VALUES:
        return -1
    var d = s.p.dim(known, 1)
    if call.text("metric", String("euclidean")) != "euclidean" or not divergence and n * d + d * (d + 1) // 2 > _MOST_SYSTEM:
        return -1
    known = s.hold(known)
    var perplexity = call.real("perplexity", 30.0)
    var near = min(Int(3.0 * perplexity) + 1, n - 1)
    if call.text("method", String("barnes_hut")) == "exact":
        near = n - 1
    var joint = _affinities(s, x, perplexity, near)
    var off = s.p.pattern(n, RULE_NE)
    var close = s.p.mul(s.p.reciprocal(s.p.add(_apart_squared(s, known), s.constant(1.0))), off)  # w
    var whole = s.p.reshape(s.total(close), [1, 1])  # Z
    var share = s.p.mul(s.p.sub(joint, s.p.div(close, whole)), close)  # a = (P - Q) w
    var drawn = s.p.mul(s.hold(joint), close)
    var pull = s.p.sub(s.p.mul(s.p.sum(share, [1]), known), s.p.matmul(share, known))  # (n, d)
    var size = s.p.sum(s.p.mul(drawn, s.p.sqrt(_apart_squared(s, known))), [1])
    s.refuse(s.formula(String("gt(abs(p),0.005*m)"), [String("p"), String("m")], [s.hold(pull), s.p.reshape(s.p.worst(size), [1, 1])]),
             String("the places are no minimum of the divergence: more max_iter, or another learning_rate"))
    if divergence:
        var made = s.total(s.formula(String("where(gt(p,0),p*log(where(gt(p,0),p,1)*z/where(gt(w,0),w,1)),0)"),
                                     [String("p"), String("z"), String("w")], [joint, whole, close]))
        stated_checked(s, made, s.answer, "0.0001")
        return s.p.reshape(made, call.out_shape.dims())
    # d a_ij = (P - 2 w / Z) dw + w^2 / Z^2 dZ, dw = -2 w^2 u . (dy_i - dy_j), dZ = -4 sum over k of v_k . dy_k, v_k = sum over j of w^2 u
    var held = s.hold(joint)
    var square = s.p.mul(close, close)
    var bend = s.formula(String("0-2*(p-2*w/z)*w*w"), [String("p"), String("w"), String("z")], [held, close, whole])
    var out_of = s.p.reshape(s.p.sub(s.p.mul(s.p.sum(square, [1]), known), s.p.matmul(square, known)), [n * d, 1])
    var beside = s.p.scale(s.p.div(s.p.matmul(out_of, s.p.transpose(out_of)), s.p.mul(whole, whole)), Float32(-4))
    return free_places(s, known, s.hold(share), bend, beside, pull, _REACH)


def _affinities(mut s: RuleStatement, x: Int, perplexity: Float64, near: Int) raises -> Int:
    """P (n, n), moving with x (module note); `near`: how many rows a row's affinities are taken over."""
    var n = s.p.dim(x, 0)
    var off = s.p.pattern(n, RULE_NE)
    var apart = _apart_squared(s, x)
    var told = off
    if near < n - 1:
        var far = s.p.add(s.hold(apart), s.p.scale(s.p.pattern(n, RULE_EQ), Float32(_FAR)))
        var places = s.p.narrow(s.places(far, False), 1, 0, near)  # (n, near)
        var column = s.p.reshape(_counting(s.p, n), [1, n, 1])
        told = s.hold(s.p.reshape(s.p.sum(s.p.compare(RULE_EQ, s.p.reshape(places, [n, 1, near]), column), [2]), [n, n]))
    # row i's distances less its least: the probabilities and the entropy are the same, and no exponential is 0 of all of them
    var still = s.hold(apart)
    var least = s.p.scale(s.p.largest(s.p.sub(s.p.scale(still, Float32(-1)), s.p.scale(s.p.sub(s.p.number(told, Float32(1)), told), Float32(_FAR))), [1]),
                          Float32(-1))
    var rest = s.p.mul(s.p.sub(still, least), told)
    var goal = s.constant(identical_log64(perplexity))
    var mean = s.p.scale(s.p.sum(rest, [1]), Float32(1.0 / Float64(near)))
    var unit = s.formula(String("where(gt(m,0),m,1)"), [String("m")], [mean])  # (n, 1): b in units of 1 / the mean distance
    var low = s.p.full([n, 1], Float32(-20))
    var high = s.p.full([n, 1], Float32(40))
    for _ in range(_HALVINGS):  # driver-loop: over the halvings of the interval that holds log b
        var middle = s.p.scale(s.p.add(low, high), Float32(0.5))
        var wide = s.p.compare(RULE_GT, _entropy(s, rest, told, s.p.div(s.exp(middle), unit)), goal)
        low = s.p.pick(wide, middle, low)
        high = s.p.pick(wide, high, middle)
    var root = s.hold(s.p.div(s.exp(s.p.scale(s.p.add(low, high), Float32(0.5))), unit))
    # one step of Newton from the root, D moving: b with its derivative
    var moving = s.p.mul(s.p.sub(apart, least), told)
    var chance = s.hold(_chances(s, rest, told, root))
    var centre = s.p.sum(s.p.mul(chance, rest), [1])
    var spread = s.p.sum(s.p.mul(chance, s.p.mul(s.p.sub(rest, centre), s.p.sub(rest, centre))), [1])
    var slope = s.hold(s.p.mul(root, spread))  # -H'
    s.refuse(s.formula(String("le(v,0)"), [String("v")], [slope]), String("a row's nearest rows stand at one distance from it"))
    var entropy = _entropy(s, moving, told, root)
    var beta = s.p.add(root, s.p.div(s.p.sub(entropy, s.hold(entropy)), slope))
    var given = _chances(s, moving, told, beta)
    return s.p.scale(s.p.add(given, s.p.transpose(given)), Float32(0.5 / Float64(n)))


def _chances(mut s: RuleStatement, rest: Int, told: Int, beta: Int) raises -> Int:
    var raw = s.p.mul(s.exp(s.p.scale(s.p.mul(rest, beta), Float32(-1))), told)
    return s.p.div(raw, s.p.sum(raw, [1]))


def _entropy(mut s: RuleStatement, rest: Int, told: Int, beta: Int) raises -> Int:
    """(n, 1): log of the sum of exp(-b r), plus b times the mean of r, over the rows told."""
    var raw = s.p.mul(s.exp(s.p.scale(s.p.mul(rest, beta), Float32(-1))), told)
    var total = s.p.sum(raw, [1])
    var mean = s.p.div(s.p.sum(s.p.mul(raw, rest), [1]), total)
    return s.p.add(s.log(total), s.p.mul(beta, mean))
