# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""COMPONENTS AND CODES (lanes w887, 2026-12-25, and w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (f); beside the
decompositions since lane w1110e, answered by decomposition/rule_rows_components.mojo).

  scores       PCA, ClassicalMDS (Euclidean) .fit_transform: Fc V, V the leading eigenvectors of Fc'Fc, F the rows and Fc the
               centred ones; for no more rows than columns U sqrt(w), U and w of Fc Fc'. Whitened: over the deviations. Each
               component in the sign answered
  coded        DictionaryLearning, MiniBatchDictionaryLearning, SparseCoder .transform: decomposition/rules_codes.mojo's formula
               of decomposition.sparse_encode by components_
  solve        Cholesky.solve: Y = S X, S the inverse the state holds: dX = S^T G
  PCA.transform THROUGH THE FIT   Z = (X - f) V^T, V the leading eigenvectors of S = Fc^T Fc. With U, w all of them and H =
               dV U over (w_i - w_j), 0 at i = j:  dS = (H U^T)^T V, dFc = Fc (dS + dS^T). The components' signs are constants of
               the fit

REFUSED in words: randomized components, whitened ones through the fit, two equal eigenvalues where a component is one of them.

CARE: once per node, set of shapes and of parameters. The guard of the projection (the eigenvalues of the training rows' scatter) is
computed at each recorded call through a fit: a PCA keeps only those of the components it kept. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark, RULE_EQ, RULE_GT, RULE_LT
from autograd.function_rule_state import RuleStatement
from autograd.member_rule_kit import member_keep, member_kept, member_method
from decomposition.rules_codes import choices_coded


def inverse_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, n: Int) raises -> Bool:
    """Cholesky.solve (module note)."""
    var one = r.forward.pattern(n, RULE_EQ)
    var inverse = member_method(r.forward, call, state, one, String("solve"), [n, n])
    var held = member_kept(r, inverse)
    var g = r.gradient()
    var turned = r.backward.transpose(held)
    var back = r.backward.matmul(turned, g)
    r.give(x, back)
    return True


def scores_of(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """The statement `scores`; -1: none for these arguments."""
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var c = call.out_shape.d[1]
    if call.out_shape.d[0] != n or c > min(n, d) or call.truth("whiten", False) and n < 2:
        return -1
    var solver = call.text("svd_solver", String("auto"))
    if solver == "randomized" or solver == "arpack" or call.text("metric", String("euclidean")) != "euclidean":
        return -1
    var rows = s.p.sub(x, s.mean(x, [0]))
    var turned = s.p.transpose(rows)
    var dual = n <= d
    var m = n if dual else d
    var square = s.p.matmul(rows, turned) if dual else s.p.matmul(turned, rows)
    var values = s.call(String("linalg.eigh"), [String("a")], [square], [m])
    var vectors = s.part(values, 1, [m, m])
    # (ascending there: the leading ones from the last back)
    var leading = s.p.narrow(s.p.flip(vectors, [1]), 1, 0, c)
    var sizes = s.p.reshape(s.p.narrow(s.p.flip(values, [0]), 0, 0, c), [1, c])
    var made: Int
    if dual:
        made = leading if call.truth("whiten", False) else s.p.mul(leading, s.p.sqrt(sizes))
    else:
        made = s.p.matmul(rows, leading)
        if call.truth("whiten", False):
            made = s.p.div(made, s.p.sqrt(sizes))
    if call.truth("whiten", False):
        made = s.p.mul(made, s.p.reshape(s.p.sqrt(s.constant(Float64(n - 1))), [1, 1]))
    # a component's sign is a choice of the fit, and constant
    var answered = s.hold(s.p.reshape(s.answer, [n, c]))
    var along = s.p.sum(s.p.mul(answered, s.hold(made)), [0])
    return s.p.mul(made, s.p.sign(along))


def coded_of(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """The statement `coded` over the state's components_; -1: none for these arguments."""
    var n = s.p.dim(x, 0)
    var k = s.p.dim(s.others[0], 0)
    var algorithm = call.text("transform_algorithm", String("omp"))
    if not call.truth("split_sign", False):
        return choices_coded(s, x, s.others[0], s.answer, algorithm)
    if call.out_shape.count() != 2 * n * k:
        return -1
    # the codes' positive parts, then their negative parts with the other sign
    var both = s.p.reshape(s.answer, [n, 2 * k])
    var up = s.p.narrow(both, 1, 0, k)
    var down = s.p.narrow(both, 1, k, k)
    var made = choices_coded(s, x, s.others[0], s.p.sub(up, down), algorithm)
    if made < 0:
        return -1
    var none = s.p.number(up, Float32(0))
    var above = s.p.mul(made, s.hold(s.p.compare(RULE_GT, up, none)))
    var below = s.p.mul(made, s.hold(s.p.compare(RULE_GT, down, none)))
    return s.p.join([above, s.p.scale(below, Float32(-1))], 1)


# ================================================================================================ through the fit
def _mean(mut p: RuleProgram, a: Int, m: Int) raises -> Int:
    var total = p.sum(a, [0])
    return p.scale(total, Float32(1) / Float32(m))


def projection_fit_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int) raises -> Bool:
    """PCA.transform, or (x < 0) PCA.components_, through the fit (module note); False: none for these settings. The node's inputs:
    the state, X, then the fit's X."""
    var first = len(call.in_shapes) - 1
    if first != (2 if x >= 0 else 1) or call.in_ids[first] or call.in_shapes[first].ndim != 2:
        return False
    if x >= 0 and call.truth("whiten", False) or call.out_shape.ndim != 2:
        return False
    var solver = call.text("svd_solver", String("auto"))
    if solver == "randomized" or solver == "arpack":
        return False
    var d = call.in_shapes[first].d[1]
    var m = call.in_shapes[first].d[0]
    var c = call.out_shape.d[1] if x >= 0 else call.out_shape.d[0]
    if x < 0 and call.out_shape.d[1] != d:
        return False
    var v = member_keep(r, call, state, String("components_"), [c, d]) if x >= 0 else r.keep_answer()
    var data = r.keep_input(first)
    var asked = -1
    if x >= 0:
        asked = r.keep_input(x)
    var g = r.gradient()
    var own = -1
    ref p = r.backward
    var middle = _mean(p, data, m)
    var points = p.sub(data, middle)
    var dv = g  # the gradient of V, (c, d)
    if x >= 0:
        var query = p.sub(asked, middle)
        own = p.matmul(g, v)
        var g_turned = p.transpose(g)
        dv = p.matmul(g_turned, query)
    var points_turned = p.transpose(points)
    var s = p.matmul(points_turned, points)
    var values = p.call(String("linalg.eigh"), [s], rule_mark(String("a"), 0), [d])
    var u = p.output(values, 1, [d, d])
    # component i is eigenvector d - 1 - i of the ascending order: the leading ones from the last back
    var order = p.pattern(d, RULE_EQ)
    var backwards = p.flip(order, [0])
    var leading = p.narrow(backwards, 0, 0, c)
    var w_line = p.reshape(values, [d, 1])
    var chosen = p.matmul(leading, w_line)
    var all = p.reshape(values, [1, d])
    var gaps = p.sub(chosen, all)
    var safe = p.add(gaps, leading)  # (1 at the component itself, whose term is 0)
    var turned = p.matmul(dv, u)
    var ones = p.number(leading, Float32(1))
    var others = p.sub(ones, leading)
    var kept = p.mul(turned, others)
    var h = p.div(kept, safe)
    var u_turned = p.transpose(u)
    var t = p.matmul(h, u_turned)
    var t_turned = p.transpose(t)
    var ds = p.matmul(t_turned, v)
    var ds_turned = p.transpose(ds)
    var both = p.add(ds, ds_turned)
    var d_points = p.matmul(points, both)
    var shift = _mean(p, d_points, m)
    if x >= 0:
        var total = p.sum(g, [0])
        var moved = p.matmul(total, v)
        var share = p.scale(moved, Float32(1) / Float32(m))
        shift = p.add(shift, share)
    var back = p.sub(d_points, shift)
    if x >= 0:
        r.give(x, own)
    r.give(first, back)
    ref q = r.guard
    var q_middle = _mean(q, first, m)
    var q_points = q.sub(first, q_middle)
    var q_turned = q.transpose(q_points)
    var q_s = q.matmul(q_turned, q_points)
    var q_values = q.call(String("linalg.eigh"), [q_s], rule_mark(String("a"), 0), [d])
    var q_order = q.pattern(d, RULE_EQ)
    var q_back = q.flip(q_order, [0])
    var q_leading = q.narrow(q_back, 0, 0, c)
    var q_line = q.reshape(q_values, [d, 1])
    var q_chosen = q.matmul(q_leading, q_line)
    var q_all = q.reshape(q_values, [1, d])
    var q_gaps = q.sub(q_chosen, q_all)
    var apart = q.abs(q_gaps)
    var most = q.largest(q_all, [1])
    var bound = q.scale(most, Float32(1.1920929e-07) * Float32(max(m, d)))
    var near = q.compare(RULE_LT, apart, bound)
    var q_ones = q.number(q_leading, Float32(1))
    var q_others = q.sub(q_ones, q_leading)
    var flag = q.mul(near, q_others)
    r.refuse_if(flag, String("two of the fitted data's variances are equal to float32's precision, where a component is not ")
                + "determined")
    return True
