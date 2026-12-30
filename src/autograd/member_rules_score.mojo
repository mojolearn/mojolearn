# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT OF AN ESTIMATOR'S SCORE (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)): a score is a
number made of the answers P of another method of the same estimator, so its rule is that method's own rule after the score's
derivative in P. No second copy of either:

  r2        1 - sum w (y - P)^2 / sum w (y - mean y)^2 for each target, their mean          P = predict
  poisson, gamma   1 - D(y, P) / D(y, mean y), D the deviance of the family                  P = predict
  mean, sum the mean or the sum of the rows' log densities                                   P = score_samples
  criterion minus twice their sum (bic, aic: the penalty of the parameters' count is constant)  P = score_samples
  gaussian  -1/2 of the mean of the squared Mahalanobis distances, and constants            P = mahalanobis
  nearest   minus the sum of w times the squared distance to the nearest centre               P = transform

The score's derivative in P, in y and in sample_weight is its formula's, by autograd/function_rule_state.mojo. The inner rule's
programs and its guard are written into this rule's. Refused in words: targets that are all equal (the function answers a fixed
number there), and what the inner rule refuses.

  error_norm(C)   |C - S|^2, over the number of features with scaling, its root without squared: the Frobenius norm (S the
                  fitted covariance_); norm='spectral' has none here: linalg.svdvals of the difference is the node to use

CARE: once per node, set of shapes and of parameters. A recorded call of a score pays one more call of the inner method (its answers
are not among the score's own), nothing when no gradient is asked. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement, _written, rule_pull
from autograd.member_rule_kit import member_kept, member_method, member_read
from autograd.rankn import ShapeN


def member_score_x(call: RuleCall) -> Int:
    """The input of a score's rows: X, or the name the reference gives it (X_test, comp_cov)."""
    var x = call.array("X")
    if x < 0:
        x = call.array("X_test")
    return x if x >= 0 else call.array("comp_cov")


def member_score_inner(call: RuleCall, method: String, kind: String, x: Int, state: Int) raises -> RuleCall:
    """The call of the inner method the score is made of, with the state's parameters; its answer has rank 0 where these
    arguments have no rule."""
    var dims = List[Int]()
    var n = call.in_shapes[x].d[0]
    if kind == "r2" or kind == "poisson" or kind == "gamma":
        var y = call.array("y")
        if y >= 0 and call.in_shapes[y].ndim >= 1 and call.in_shapes[y].ndim <= 2 and call.in_shapes[y].d[0] == n:
            dims = call.in_shapes[y].dims()
    elif kind == "nearest":
        dims.append(n)
        dims.append(call.whole("n_clusters", 8))
    else:
        dims.append(n)
    var dot = call.name.rfind(".")
    var keys: List[String] = [String("@state"), String("X")]
    var shapes = List[ShapeN]()
    shapes.append(call.in_shapes[state])
    shapes.append(call.in_shapes[x])
    var ids: List[Bool] = [call.in_ids[state], False]
    var inner = RuleCall(String(call.name[byte=:dot]) + "." + method, call.keys, call.values, keys, [0, 1], shapes, ids,
                         ShapeN.of(dims), 0, False)
    inner.door = call.door  # lane w1110 (autograd/rule_door.mojo THE DOOR IS AN ADDRESS)
    return inner^


def _score_of(call: RuleCall, mut s: RuleStatement, kind: String, p: Int, y: Int, w: Int) raises -> Int:
    """The score as a formula of the inner answers p, the targets y and the weights w (-1: none), one number."""
    var n = s.p.dim(p, 0)
    if kind == "mean" or kind == "gaussian":
        var middle = s.mean(p, [0])
        return middle if kind == "mean" else s.p.scale(middle, Float32(-0.5))
    if kind == "sum":
        return s.total(p)
    if kind == "criterion":
        return s.p.scale(s.total(p), Float32(-2))
    var weights = w
    if weights >= 0 and s.p.rank(p) == 2:
        weights = s.p.reshape(weights, [n, 1])
    if kind == "nearest":
        var nearest = s.p.scale(s.p.largest(s.p.scale(p, Float32(-1)), [1]), Float32(-1))
        var squares = s.p.mul(nearest, nearest)
        if weights >= 0:
            squares = s.p.mul(squares, weights)
        return s.p.scale(s.total(squares), Float32(-1))
    var middle: Int
    if weights < 0:
        middle = s.mean(y, [0])
    else:
        middle = s.p.div(s.p.sum(s.p.mul(y, weights), [0]), s.p.sum(weights, [0]))
    var lost: Int
    var spread: Int
    var names: List[String] = [String("y"), String("p")]
    var text = String("(y-p)*(y-p)")
    if kind == "poisson":
        text = String("where(eq(y,0),p,y*log(y/p)-y+p)")
    elif kind == "gamma":
        text = String("log(p/y)+y/p-1")
    lost = s.formula(text, names, [y, p])
    spread = s.formula(text, names, [y, middle])
    if weights >= 0:
        lost = s.p.mul(lost, weights)
        spread = s.p.mul(spread, weights)
    var share = s.p.div(s.p.sum(lost, [0]), s.p.sum(spread, [0]))
    var one = s.p.number(share, Float32(1))
    var each = s.p.sub(one, share)
    if s.p.rank(p) == 2:
        each = s.mean(each, [1])
    return s.p.line(each)


def member_score_programs(call: RuleCall, mut r: RuleBuild, method: String, kind: String, x: Int, state: Int,
                          inner: RuleCall, build: RuleBuild) raises -> Bool:
    """The score's programs into `r`, from the inner rule's finished ones (`build`)."""
    var iy = call.array("y") if kind == "r2" or kind == "poisson" or kind == "gamma" else -1
    var iw = call.array("sample_weight")
    var dims = inner.out_shape.dims()
    var answers = member_method(r.forward, call, state, x, method, dims)
    var made = _written(r.forward, build.forward.p, [state, x, answers])
    var held = List[Int]()
    for j in range(len(build.saved)):  # small-loop(what the inner backward reads)
        held.append(member_kept(r, made[build.saved[j]]))
    var p = member_kept(r, answers)
    var y = r.keep_input(iy) if iy >= 0 else -1
    var w = r.keep_input(iw) if iw >= 0 else -1
    var g = r.gradient()
    var s = RuleStatement(call, 0)
    swap(s.p, r.backward)
    var y_at = s.p.values(y, call.in_ids[iy]) if y >= 0 else -1
    var w_at = s.p.values(w, call.in_ids[iw]) if w >= 0 else -1
    var value = _score_of(call, s, kind, p, y_at, w_at)
    var seed = s.p.reshape(g, [1])
    var by: List[Int] = [p]
    if y_at >= 0:
        by.append(y_at)
    if w_at >= 0:
        by.append(w_at)
    var grads = rule_pull(s, s.p.reshape(value, [1]), seed, by)
    held.append(s.p.reshape(grads[0], dims))
    var pulled = _written(s.p, build.backward.p, held)
    swap(s.p, r.backward)
    r.give(x, pulled[0 if call.in_ids[state] else 1])
    if y_at >= 0:
        r.give(iy, grads[1])
    if w_at >= 0 and grads[len(by) - 1] >= 0:
        r.give(iw, grads[len(by) - 1])
    r.pruned = True
    # the guard: the inner rule's, targets that are all equal, and an answer that is no number
    var flags = List[Int]()
    var words = String("the score is not a finite number, or every target is the same")
    if build.guard_text.byte_length() > 0:
        var again = member_method(r.guard, call, state, x, method, dims)
        var inside = _written(r.guard, build.guard.p, [state, x, again])
        flags.append(r.guard.reshape(inside[0], [1]))
        words += String(", or ") + build.guard_text
    if iy >= 0:
        var targets = r.guard.values(iy, call.in_ids[iy])
        var most = r.guard.largest(targets, [0])
        var least = r.guard.scale(r.guard.largest(r.guard.scale(targets, Float32(-1)), [0]), Float32(-1))
        flags.append(r.guard.worst(r.guard.compare(RULE_EQ, most, least)))
        if kind == "poisson" and r.wants(iy):
            # (y log(y / p) falls away from 0 with an infinite slope: a count of 0 has no derivative of its own, where the
            # formula's branch for it would answer 0: audit w1106l)
            var none = r.guard.number(targets, Float32(0))
            flags.append(r.guard.worst(r.guard.compare(RULE_EQ, targets, none)))
            words += String(", or a target that requires a gradient is 0, where the Poisson deviance has none")
    var bad = r.bad_answer(False)
    flags.append(r.guard.worst(bad))
    var all = r.guard.join(flags, 0)
    r.refuse_if(all, words)
    return True


def member_distance_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int) raises -> Bool:
    """error_norm (module note)."""
    if call.in_shapes[x].ndim != 2 or call.in_ids[x] or call.text("norm", String("frobenius")) != "frobenius":
        return False
    var d = call.in_shapes[x].d[0]
    var fitted = member_kept(r, member_read(r.forward, call, state, "covariance_", [d, d]))
    var given = r.keep_input(x)
    var y = r.keep_answer()
    var g = r.gradient()
    var share = 1.0 / Float64(d) if call.truth("scaling", True) else 1.0
    var apart = r.backward.sub(given, fitted)
    var weight = r.backward.reshape(g, [1, 1])
    if call.truth("squared", True):
        weight = r.backward.scale(weight, Float32(2.0 * share))
    else:
        # the root: (C - S) share / its answer
        weight = r.backward.scale(r.backward.div(weight, r.backward.reshape(y, [1, 1])), Float32(share))
        r.refuse_answer(True, String("the matrix given is the fitted covariance itself, where the norm has no derivative"))
    r.give(x, r.backward.mul(apart, weight))
    return True
