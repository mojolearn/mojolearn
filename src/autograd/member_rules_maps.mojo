# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE OTHER FITTED MAPS (lane w887, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)):
the gradient in X of a method of a fitted state whose map is affine without its matrix being an attribute, or smooth with
a derivative in closed form. The lines are in autograd/member_rules.mojo's one table; G is the gradient of the answer Y,
and a line's form is one of

  matrix     Y = h(Z), Z = X A + b, A asked of the fitted map itself (autograd/member_rule_kit.mojo `member_matrix`; the
             attribute column names the method that is Z): dX = dZ A^T. Links: identity; exp (dZ = G Y); softmax
             (dZ = Y (G - sum G Y)); log_softmax (dZ = G - softmax sum G); kept (a value that was missing takes none)
  same       Y = X + what does not depend on X: dX = G
  solve      Y = S X, S the inverse the state holds: dX = S^T G
  centres    Y_k = |x - c_k|: dX = x sum_k H_k - H C, H = G / Y; refused at Y = 0
  quadratic  Y = f (x - m) P (x - m)^T + c, P symmetric, f the link: dX = 2 f G (x - m) P
  kernel     Y = K(X, S) W + b (the link says how W is made): dX by the kernel (autograd/member_rules_kernels.mojo)
  normal     Y = the log densities of k Gaussians, or their softmax, or the log of their sum: with dZ the gradient of the
             log densities, dX = sum_k dZ_k (m_k - x) P_k
  density    Y = log sum_j w_j k(|x - x_j| / h) (autograd/member_rules_kernels.mojo)
  curve      Y elementwise in X, or a row over its norm or total: one line of calculus each (`_curve`)
  polynomial Y_j = a product of at most `degree` columns: the sum over its factors of G times the other factors
  splines    Y = B-spline bases of each column: the derivative of a basis from the two bases of one degree less
  layers     Y = a multilayer perceptron: the chain rule over its coefs_ and intercepts_
  sketch     Y = the circular convolution of a row's count sketches (autograd/member_rules_smooth.mojo)
  copula     Y = the density of a copula, or its logarithm (autograd/member_rules_smooth.mojo)

A "#name" in a line's parameters is the length of that fitted attribute, which a program must state before it runs.

CARE: built once per binding; nothing here runs per call but the attribute reads and, for `matrix` and `solve`, one call
of the estimator on d + 1 (d) rows, when a recorded call of the method runs. State: none. Unsafe memory operations:
none."""
from checks.numerics import identical_log64  # host numbers that enter the gradient's bits: the owned float64 functions
from core.d64_words import dsqrt64
from core.member_schema_types import SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, RULE_EQ, RULE_GT, RULE_LT, RULE_GE, RULE_LE, RULE_NE,
)
from autograd.member_rule_kit import (
    member_read, member_keep, member_kept, member_items, member_method, member_matrix, member_class_pull, member_pair_pull,
    member_whole, MR_RELU, MR_SIGMOID, MR_TANH, MR_EXP, MR_LOG, MR_FLOOR, MR_SIN,
)
from autograd.member_rules_kernels import (
    PairKernel, pair_kernel_known, pair_kernel_value, pair_kernel_pull, pair_kernel_guard, PAIR_KERNEL_REFUSAL,
    member_process_rule, member_density_rule,
)
from autograd.member_rules_smooth import member_sketch_rule, member_copula_rule


def member_map_rule(call: RuleCall, mut r: RuleBuild, columns: List[String], x: Int, state: Int) raises -> Bool:
    """The rule of a line whose form this module holds; False: none for this call. X is a matrix (n, d); the answer has
    one or two axes."""
    var n = call.in_shapes[x].d[0]
    var d = call.in_shapes[x].d[1]
    var c = call.out_shape.d[1] if call.out_shape.ndim == 2 else 1
    ref form = columns[1]
    if form == "matrix":
        return _matrix(call, r, x, state, columns[2], columns[4], n, d, c)
    if form == "same":
        var g = r.gradient()
        r.give(x, g)
        return True
    if form == "solve":
        var one = r.forward.pattern(n, RULE_EQ)
        var inverse = member_method(r.forward, call, state, one, String("solve"), [n, n])
        var held = member_kept(r, inverse)
        var g = r.gradient()
        var turned = r.backward.transpose(held)
        var back = r.backward.matmul(turned, g)
        r.give(x, back)
        return True
    if form == "centres":
        return _centres(call, r, x, state, columns[2], d, c)
    if form == "quadratic":
        return _quadratic(call, r, x, state, columns[2], columns[4], n, d)
    if form == "kernel":
        return _kernel(call, r, x, state, columns[2], columns[4], n, d, c)
    if form == "normal":
        return _normal(call, r, x, state, columns[4], n, d, c)
    if form == "density":
        return member_density_rule(call, r, x, state, n, d)
    if form == "sketch":
        return member_sketch_rule(call, r, x, state, n, d, c)
    if form == "copula":
        return member_copula_rule(call, r, x, n, d)
    if form == "curve":
        return _curve(call, r, x, state, columns[4], n, d, c)
    if form == "polynomial":
        return _polynomial(call, r, x, state, d, c)
    if form == "splines":
        return _splines(call, r, x, state, n, d, c)
    if form == "layers":
        return _layers(call, r, x, state, columns[4], n, d, c)
    return False


def _matrix(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, method: String, link: String, n: Int, d: Int,
            c: Int) raises -> Bool:
    var marker = call.at("missing_values")
    if marker >= 0 and call.values[marker].number == call.values[marker].number:
        return False  # (a number that stands for a missing one: the map is not affine at it)
    if call.at("binarize") >= 0:
        return False  # (the values are compared with a threshold first: piecewise constant)
    var smoothing = call.at("alpha")
    if smoothing >= 0:
        # (naive Bayes with nothing smoothed: a log probability is -inf and a count of 0 leaves it out, no affine map)
        ref given_alpha = call.values[smoothing]
        if len(given_alpha.numbers) == 0 and given_alpha.number == 0.0:
            return False
        for k in range(len(given_alpha.numbers)):  # small-loop(one smoothing a feature, once per binding)
            if given_alpha.numbers[k] == 0.0:
                return False
    if call.text("pooling_func", String("mean")) != "mean":
        return False  # (the largest, the smallest, the middle column of a group: which one is a choice)
    var name = method.copy() if method.byte_length() > 0 else String(call.name[byte=call.name.rfind(".") + 1:])
    var a = member_matrix(r.forward, call, state, name, d, c)
    var held = member_kept(r, a)
    var y = -1
    if link == "exp" or link == "softmax" or link == "log_softmax":
        y = r.keep_answer()
    var given = -1
    if link == "kept":
        given = r.keep_input(x)
    var g = r.gradient()
    var dz = g
    if link == "exp":
        dz = r.backward.mul(g, y)
    elif y >= 0:
        dz = member_class_pull(r.backward, g, y, link == "log_softmax")
    var rows = r.backward.reshape(dz, [n, c])
    var turned = r.backward.transpose(held)
    var back = r.backward.matmul(rows, turned)
    if given >= 0:
        var there = r.backward.compare(RULE_EQ, given, given)  # 0 for a NaN
        back = r.backward.mul(back, there)
    r.give(x, back)
    return True


def _centres(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, attribute: String, d: Int, c: Int) raises -> Bool:
    """The Euclidean distance to each centre, whose slope is (x - c) / |x - c|: none on a centre, refused in words there."""
    if call.out_shape.ndim != 2:
        return False
    var centres = member_keep(r, call, state, attribute, [c, d])
    var given = r.keep_input(x)
    var y = r.keep_answer()
    var g = r.gradient()
    var h = r.backward.div(g, y)
    var total = r.backward.sum(h, [1])
    var out = r.backward.mul(given, total)
    var towards = r.backward.matmul(h, centres)
    var back = r.backward.sub(out, towards)
    r.give(x, back)
    r.refuse_answer(True, String("a row lies on a centre, where its distance has no derivative"))
    return True


def _quadratic(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, attribute: String, factor: String, n: Int,
               d: Int) raises -> Bool:
    if call.out_shape.ndim != 1:
        return False
    var middle = member_keep(r, call, state, attribute, [1, d])
    var precision = member_keep(r, call, state, String("get_precision"), [d, d])
    var given = r.keep_input(x)
    var g = r.gradient()
    var off = r.backward.sub(given, middle)
    var pulled = r.backward.matmul(off, precision)
    var column = r.backward.reshape(g, [n, 1])
    var weighted = r.backward.mul(pulled, column)
    var back = r.backward.scale(weighted, Float32(2.0 * atof(factor)))
    r.give(x, back)
    return True


# ------------------------------------------------------------------ kernels


def _support_link(link: String) -> Bool:
    """A support vector machine: gamma is the state's own number, whatever word it was asked by."""
    return link == "machine" or link == "one_class" or link == "platt" or link == "log_platt"


def _kernel(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, attribute: String, link: String, n: Int, d: Int,
            c: Int) raises -> Bool:
    """A kernel expansion over the rows `attribute`; the link names how the weights of the kernel's columns are held. The
    kernels and their derivatives are autograd/member_rules_kernels.mojo's."""
    if link == "process":
        return member_process_rule(call, r, x, state, n, d, c)
    var m = call.whole("#" + attribute, 0)
    if m < 1:
        return False
    var support = _support_link(link)
    var kernel = PairKernel(call.text("kernel", String("linear") if link == "ridge" or link == "components"
                                      else String("rbf")), 1.0, call.real("coef0", 0.0 if support else 1.0), 3)
    var scale = Float32(1)  # (of K itself: SVGP's kernel variance)
    if support:
        if call.at("kernel") >= 0 and not call.is_text("kernel"):
            return False
        if link != "one_class" and c > 2:
            return False  # (more classes: the answer counts the pairs' votes)
        if link == "machine" and c != 1:
            return False
    elif link == "inducing":
        var length = call.real("lengthscale", 1.0)
        kernel.gamma = 0.5 / (length * length)
        scale = Float32(call.real("kernel_variance", 1.0))
    else:
        if call.is_text("gamma"):
            return False
        if link == "map" and call.at("kernel_params") >= 0:
            return False  # (the kernel's numbers given a second way)
        var usual = 1.0 / Float64(d)
        if link == "labels":
            if kernel.kind != "rbf":
                return False  # (the nearest rows' votes: a discrete search)
            usual = 20.0
        elif kernel.kind == "chi2" and link != "components":
            usual = 1.0
        kernel.gamma = call.real("gamma", usual)
    if kernel.kind == "polynomial":
        kernel.kind = String("poly")
    var degree = call.real("degree", 3.0)
    if kernel.kind == "poly" and (degree < 1.0 or degree != Float64(Int(degree))):
        return False
    kernel.degree = Int(degree)
    if not pair_kernel_known(kernel.kind):
        return False  # (one given as its matrix, or a kernel of counts)
    var rows = member_keep(r, call, state, attribute, [m, d])
    # the support vector machines' gamma: K(x, s; g) is K at g = 1 of x sqrt(g) and s sqrt(g) for the Gaussian, of x g and
    # s for the kernels of the inner product
    var by = -1
    if support and kernel.kind != "linear":
        var gamma = member_read(r.forward, call, state, String("_gamma"), [1, 1])
        var factor = r.forward.sqrt(gamma) if kernel.kind == "rbf" else gamma
        by = member_kept(r, factor)
    var weights = -1
    var values = -1
    var slope = -1
    if support:
        weights = member_keep(r, call, state, String("dual_coef_"), [1, m])
        if link == "platt" or link == "log_platt":
            slope = member_keep(r, call, state, String("probA_"), [1, 1])
    elif link == "ridge":
        weights = member_keep(r, call, state, String("dual_coef_"), [m, c])
    elif link == "inducing":
        weights = member_keep(r, call, state, String("alpha_"), [m, 1])
    elif link == "map":
        weights = member_keep(r, call, state, String("normalization_"), [c, m])
    elif link == "labels":
        weights = member_keep(r, call, state, String("label_distributions_"), [m, c])
    else:  # components: the centred kernel's projection on its eigenvectors over the roots of its eigenvalues
        weights = member_keep(r, call, state, String("eigenvectors_"), [m, c])
        values = member_keep(r, call, state, String("eigenvalues_"), [1, c])
    var y = -1
    if link == "platt" or link == "log_platt" or link == "labels":
        y = r.keep_answer()
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var dz = p.reshape(g, [n, c])
    var held = -1
    if link == "labels":
        # Y = P / sum P, P = K D: dP = (G - sum G Y) / sum P
        held = pair_kernel_value(p, kernel, given, rows)
        var parts = p.matmul(held, weights)
        var total = p.sum(parts, [1])
        var weighted = p.mul(g, y)
        var along = p.sum(weighted, [1])
        var centred = p.sub(g, along)
        dz = p.div(centred, total)
    elif y >= 0:
        # P(second class) = sigmoid(-A f + B'), A the fitted slope: dZ = (G1 - G0) p0 p1, df = -A dZ; and libsvm holds
        # each probability between 1e-7 and 1 - 1e-7 (svm/impl/svc_rows.mojo `sp_clamp`), a constant beyond
        var logs = link == "log_platt"
        dz = member_pair_pull(p, g, y, logs)
        var against = p.scale(slope, Float32(-1))
        dz = p.mul(dz, against)
        var edge = p.number(y, Float32(identical_log64(1.0e-7)) if logs else Float32(1.0e-7))
        var free = p.compare(RULE_GT, y, edge)
        var first = p.narrow(free, 1, 0, 1)
        var second = p.narrow(free, 1, 1, 1)
        var both = p.mul(first, second)
        dz = p.mul(dz, both)
    var dk: Int
    if support or link == "map":
        dk = p.matmul(dz, weights)
    else:
        if values >= 0:  # (an eigenvalue that is not positive has a component of zeros)
            var none = p.number(values, Float32(0))
            var there = p.compare(RULE_GT, values, none)
            var one = p.number(values, Float32(1))
            var safe = p.pick(there, values, one)
            var root = p.sqrt(safe)
            var over = p.div(dz, root)
            dz = p.mul(over, there)
        var turned = p.transpose(weights)
        dk = p.matmul(dz, turned)
        if values >= 0:  # (a row of the kernel less its own mean)
            var total = p.sum(dk, [1])
            var mean = p.scale(total, Float32(1) / Float32(m))
            dk = p.sub(dk, mean)
    dk = p.scale(dk, scale)
    var back: Int
    if by >= 0:
        var points = p.mul(given, by)
        var marks = p.mul(rows, by) if kernel.kind == "rbf" else rows
        var pulled = pair_kernel_pull(p, kernel, dk, points, marks, -1)
        back = p.mul(pulled, by)
    else:
        back = pair_kernel_pull(p, kernel, dk, given, rows, held)
    r.give(x, back)
    if link == "labels":
        var answer = r.guard.sum(r.n, [1])
        var none = r.guard.number(answer, Float32(0))
        var far = r.guard.compare(RULE_EQ, answer, none)
        r.refuse_if(far, String("a row is so far from every fitted row that its kernel is 0 with each"))
    elif kernel.kind == "laplacian" or kernel.kind == "cosine":
        # (a direction's guard reads x alone)
        var marks = member_read(r.guard, call, state, attribute, [m, d]) if kernel.kind == "laplacian" else -1
        var flag = pair_kernel_guard(r.guard, kernel, x, marks, False)
        r.refuse_if(flag, String(PAIR_KERNEL_REFUSAL))
    return True


# ------------------------------------------------------------------ Gaussian densities


def _normal(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, link: String, n: Int, d: Int, c: Int) raises -> Bool:
    """The link is "<family> <what the answer is>": the log densities (joint), their softmax or its logarithm, two classes'
    difference (pair) or the logarithm of their sum (sum)."""
    var cut = link.find(" ")
    var family = String(link[byte=:cut])
    var answer = String(link[byte=cut + 1:])
    var means = String("theta_") if family == "naive" else String("means_")
    var k = call.whole("#" + means, 0)
    if k < 1:
        return False
    if answer == "pair" and call.out_shape.ndim == 2:
        answer = String("joint")
    if answer == "pair" and k != 2:
        return False
    if (answer == "joint" or answer == "softmax" or answer == "log_softmax") and c != k:
        return False
    var centres = member_keep(r, call, state, means, [k, d])
    var shape = call.text("covariance_type", String("full"))
    var precisions = List[Int]()
    var spreads = List[Int]()
    if family == "naive":
        precisions.append(member_keep(r, call, state, String("var_"), [k, d]))
    elif family == "mixture":
        var dims: List[Int] = [k, d, d]
        if shape == "tied":
            dims = [d, d]
        elif shape == "diag":
            dims = [k, d]
        elif shape == "spherical":
            dims = [k, 1]
        precisions.append(member_keep(r, call, state, String("precisions_"), dims))
    else:
        # a class's precision is R diag(1 / s) R^T
        var squares = List[List[Int]]()
        var lines = List[List[Int]]()
        for _ in range(k):  # small-loop(the classes)
            squares.append([d, d])
            lines.append([1, d])
        var turns = member_items(r.forward, call, state, String("rotations_"), squares)
        var sizes = member_items(r.forward, call, state, String("scalings_"), lines)
        for j in range(k):  # small-loop(the classes)
            precisions.append(member_kept(r, turns[j]))
            spreads.append(member_kept(r, sizes[j]))
    var shares = -1
    if answer == "sum":
        var of = member_method(r.forward, call, state, x, String("predict_proba"), [n, k])
        shares = member_kept(r, of)
    var y = -1
    if answer == "softmax" or answer == "log_softmax":
        y = r.keep_answer()
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var dz = g
    if answer == "sum":
        var column = p.reshape(g, [n, 1])
        dz = p.mul(shares, column)
    elif answer == "pair":
        var column = p.reshape(g, [n, 1])
        var less = p.scale(column, Float32(-1))
        dz = p.join([less, column], 1)
    elif y >= 0:
        dz = member_class_pull(p, g, y, answer == "log_softmax")
    var back: Int
    if family == "discriminant":
        back = -1
        for j in range(k):  # small-loop(the classes)
            var centre = p.narrow(centres, 0, j, 1)
            var apart = p.sub(centre, given)
            var turned = p.matmul(apart, precisions[j])
            var over = p.div(turned, spreads[j])
            var back_turn = p.transpose(precisions[j])
            var pulled = p.matmul(over, back_turn)
            var weight = p.narrow(dz, 1, j, 1)
            var part = p.mul(pulled, weight)
            back = part if back < 0 else p.add(back, part)
    elif family == "mixture" and shape == "full":
        var stacked = p.reshape(centres, [k, 1, d])
        var points = p.reshape(given, [1, n, d])
        var apart = p.sub(stacked, points)
        var pulled = p.matmul(apart, precisions[0])
        var turned = p.transpose(dz)
        var weight = p.reshape(turned, [k, n, 1])
        var parts = p.mul(pulled, weight)
        var total = p.sum(parts, [0])
        back = p.reshape(total, [n, d])
    elif family == "mixture" and shape == "tied":
        var towards = p.matmul(dz, centres)
        var total = p.sum(dz, [1])
        var out = p.mul(given, total)
        var apart = p.sub(towards, out)
        back = p.matmul(apart, precisions[0])
    else:  # a precision a column (or one for all of them) of each class
        var precision = precisions[0]
        if family == "naive":
            precision = p.reciprocal(precision)
        var scaled = p.mul(centres, precision)
        var towards = p.matmul(dz, scaled)
        var weights = p.matmul(dz, precision)
        var out = p.mul(given, weights)
        back = p.sub(towards, out)
        if family == "naive" and y >= 0:
            # a column whose mean and variance are one number in every class (constant in the fitted data) is left out of
            # every class's sum (naive_bayes/nb.mojo `gnb_jll_unit`): its slope is 0, where the rounding of sum_k dz_k,
            # which is 0, would be multiplied by the reciprocal of a variance near 1e-9
            var first_centre = p.narrow(centres, 0, 0, 1)
            var first_precision = p.narrow(precision, 0, 0, 1)
            var other_centre = p.compare(RULE_NE, centres, first_centre)
            var other_precision = p.compare(RULE_NE, precision, first_precision)
            var differs = p.add(other_centre, other_precision)
            var most = p.largest(differs, [0])
            var none = p.number(most, Float32(0))
            var told = p.compare(RULE_GT, most, none)
            back = p.mul(back, told)
    r.give(x, back)
    return True


# ------------------------------------------------------------------ elementwise maps, norms, features


def _curve(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, what: String, n: Int, d: Int, c: Int) raises -> Bool:
    if what == "fourier" or what == "skewed":
        # sqrt(2 / c) cos(Z W + b), Z = X, or log(X + skewedness)
        var w = member_keep(r, call, state, String("random_weights_"), [d, c])
        var b = member_keep(r, call, state, String("random_offset_"), [1, c])
        var given = r.keep_input(x)
        var g = r.gradient()
        ref p = r.backward
        var z = given
        var shifted = -1
        if what == "skewed":
            var by = p.number(given, Float32(call.real("skewedness", 1.0)))
            shifted = p.add(given, by)
            z = p._unary(MR_LOG, shifted)
        var turned = p.matmul(z, w)
        var phase = p.add(turned, b)
        var sine = p._unary(MR_SIN, phase)
        var pulled = p.mul(g, sine)
        var w_turned = p.transpose(w)
        var back = p.matmul(pulled, w_turned)
        var size = p.scale(back, Float32(-dsqrt64(2.0 / Float64(c))))
        if shifted >= 0:
            size = p.div(size, shifted)
        r.give(x, size)
        return True
    if call.out_shape.ndim != 2:
        return False
    if what == "additive":
        return _additive(call, r, x, d, c)
    if c != d:
        return False
    if what == "power":
        return _power(call, r, x, state, d)
    if what == "norm":
        return _norm(call, r, x)
    if what == "total":
        if call.truth("exclude_highly_expressed", False):
            return False  # (which columns count depends on the values: a step)
        var total = member_keep(r, call, state, String("target_sum_"), [1, 1])
        var out = member_keep(r, call, state, String("excluded_"), [1, d])
        var given = r.keep_input(x)
        var y = r.keep_answer()
        var g = r.gradient()
        ref p = r.backward
        var one = p.number(out, Float32(1))
        var counted = p.sub(one, out)
        var parts = p.mul(given, counted)
        var sums = p.sum(parts, [1])
        var straight = p.mul(g, total)
        var weighted = p.mul(g, y)
        var along = p.sum(weighted, [1])
        var shared = p.mul(along, counted)
        var apart = p.sub(straight, shared)
        var back = p.div(apart, sums)
        r.give(x, back)
        var given_out = member_read(r.guard, call, state, String("excluded_"), [1, d])
        var unit = r.guard.number(given_out, Float32(1))
        var mask = r.guard.sub(unit, given_out)
        var kept = r.guard.mul(x, mask)
        var rows = r.guard.sum(kept, [1])
        var none = r.guard.number(rows, Float32(0))
        var flag = r.guard.compare(RULE_EQ, rows, none)
        r.refuse_if(flag, String("a row whose total is 0 is not scaled by it"))
        return True
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    if what == "log1p":
        var one = p.number(given, Float32(1))
        var up = p.add(given, one)
        var back = p.div(g, up)
        if call.at("base") >= 0:
            back = p.scale(back, Float32(1.0 / identical_log64(call.real("base", 2.0))))
        r.give(x, back)
        # (asked of x, not of the answer: a missing value answers NaN and its own gradient is NaN, as PowerTransformer's; it
        # refuses no other row)
        var least = r.guard.number(x, Float32(-1))
        var flag = r.guard.compare(RULE_LE, x, least)
        r.refuse_if(flag, String("the logarithm of a value plus one that is not positive has no derivative"))
        return True
    if what == "asinh":
        var cofactor = call.real("cofactor", 5.0)
        var square = p.mul(given, given)
        var by = p.number(square, Float32(cofactor * cofactor))
        var both = p.add(square, by)
        var root = p.sqrt(both)
        var back = p.div(g, root)
        r.give(x, back)
        return True
    return False


def _power(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, d: Int) raises -> Bool:
    """Yeo-Johnson: dy/dx = (|x| + 1)^(sign(x) (l - 1)); Box-Cox: x^(l - 1); then over the deviation. A `fast` GPU fit
    may hold anchors (x_prep/pt_center.mojo `center_apply`): a column of one sign is then answered as (g(x) - g(anchor)) /
    t^a, and its deviation is that one's, so the slope is over t^a too: t = |anchor| + 1 (Box-Cox: the anchor), a = l where
    the anchor's kind is above 0, 2 - l below it, and no anchor where it is 0. A missing value's own gradient is NaN."""
    var box = call.text("method", String("yeo-johnson")) == "box-cox"
    var anchored = call.whole("#anchor_", 0) == d
    var exponents = member_keep(r, call, state, String("lambdas_"), [1, d])
    var anchors = -1
    var kinds = -1
    if anchored:
        anchors = member_keep(r, call, state, String("anchor_"), [1, d])
        kinds = member_keep(r, call, state, String("anchor_kind_"), [1, d])
    var spread = -1
    if call.truth("standardize", True):
        spread = member_keep(r, call, state, String("scaler_scale_"), [1, d])
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var one = p.number(exponents, Float32(1))
    var less = p.sub(exponents, one)
    var logs: Int
    if box:
        logs = p._unary(MR_LOG, given)
    else:
        var size = p.abs(given)
        var up = p.add(size, one)
        var log_up = p._unary(MR_LOG, up)
        var side = p.sign(given)
        logs = p.mul(log_up, side)
    var power = p.mul(logs, less)
    if anchored:
        # (the two exponents summed first: each factor alone may leave float32)
        var none = p.number(kinds, Float32(0))
        var up_side = p.compare(RULE_GT, kinds, none)
        var held = p.compare(RULE_NE, kinds, none)
        var two = p.number(exponents, Float32(2))
        var mirrored = p.sub(two, exponents)
        var a = p.pick(up_side, exponents, mirrored)
        var far = p.abs(anchors)
        var base = far if box else p.add(far, one)
        var safe = p.pick(held, base, one)  # (no anchor: t = 1, whose logarithm is 0)
        var log_t = p._unary(MR_LOG, safe)
        var shift = p.mul(a, log_t)
        power = p.sub(power, shift)
    var slope = p._unary(MR_EXP, power)
    var back = p.mul(g, slope)
    if spread >= 0:
        back = p.div(back, spread)
    r.give(x, back)
    return True


def _norm(call: RuleCall, mut r: RuleBuild, x: Int) raises -> Bool:
    """Y = x / N: dX = (G - N'(x) sum(G Y)) / N, N' = Y for the Euclidean norm, sign(x) for the sum of the absolute values,
    and sign(x) at the largest one for the maximum. The class leaves a row of zeros as it is, and every row beside it has
    the norm 1: the map jumps there, so that row is refused. |x| at 0 takes the slope 0, as the session's own abs."""
    var kind = call.text("norm", String("l2"))
    if kind != "l2" and kind != "l1" and kind != "max":
        return False
    var given = r.keep_input(x)
    var y = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    var size: Int
    var slope: Int
    if kind == "l2":
        var square = p.mul(given, given)
        var total = p.sum(square, [1])
        size = p.sqrt(total)
        slope = y
    else:
        var sizes = p.abs(given)
        slope = p.sign(given)
        if kind == "l1":
            size = p.sum(sizes, [1])
        else:
            size = p.largest(sizes, [1])
            var at = p.compare(RULE_EQ, sizes, size)
            slope = p.mul(slope, at)
    var weighted = p.mul(g, y)
    var along = p.sum(weighted, [1])
    var part = p.mul(slope, along)
    var apart = p.sub(g, part)
    var back = p.div(apart, size)
    r.give(x, back)
    ref q = r.guard
    if kind == "max":
        # (two columns that tie for the largest value, as those of a row of zeros do: the norm has a corner)
        var a = q.abs(x)
        var most = q.largest(a, [1])
        var at = q.compare(RULE_EQ, a, most)
        var ties = q.sum(at, [1])
        var single = q.number(ties, Float32(1))
        var several = q.compare(RULE_GT, ties, single)
        var none = q.number(most, Float32(0))
        var empty = q.compare(RULE_EQ, most, none)
        var flag = q.add(several, empty)
        r.refuse_if(flag, String("two columns of a row tie for its largest value, where the maximum has no derivative, ")
                    + "or the row is all zeros")
        return True
    var parts = q.mul(x, x) if kind == "l2" else q.abs(x)
    var total = q.sum(parts, [1])
    var none = q.number(total, Float32(0))
    var empty = q.compare(RULE_EQ, total, none)
    r.refuse_if(empty, String("a row of zeros has no direction: the map jumps there"))
    return True


def _additive(call: RuleCall, mut r: RuleBuild, x: Int, d: Int, c: Int) raises -> Bool:
    """The chi-squared features: sqrt(x s), then for j = 1, 2 the columns f cos(j s log x) and f sin(j s log x), f a multiple
    of sqrt(x): each derivative is the answer's own words over x."""
    if c % d != 0 or (c // d) % 2 != 1:
        return False
    var steps = (c // d + 1) // 2
    var interval = call.real("sample_interval", 0.0)
    if call.at("sample_interval") < 0:
        if steps > 3:
            return False
        interval = 0.8 if steps == 1 else (0.5 if steps == 2 else 0.4)
    var given = r.keep_input(x)
    var y = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    var first = p.narrow(y, 1, 0, d)
    var g_first = p.narrow(g, 1, 0, d)
    var product = p.mul(g_first, first)
    var total = p.scale(product, Float32(0.5))
    for j in range(1, steps):  # small-loop(the sampled steps: at most two)
        var cosines = p.narrow(y, 1, (2 * j - 1) * d, d)
        var sines = p.narrow(y, 1, 2 * j * d, d)
        var g_cos = p.narrow(g, 1, (2 * j - 1) * d, d)
        var g_sin = p.narrow(g, 1, 2 * j * d, d)
        var turn = Float32(Float64(j) * interval)
        var half_cos = p.scale(cosines, Float32(0.5))
        var turn_sin = p.scale(sines, turn)
        var d_cos = p.sub(half_cos, turn_sin)
        var half_sin = p.scale(sines, Float32(0.5))
        var turn_cos = p.scale(cosines, turn)
        var d_sin = p.add(half_sin, turn_cos)
        var one = p.mul(g_cos, d_cos)
        var two = p.mul(g_sin, d_sin)
        total = p.add(total, one)
        total = p.add(total, two)
    var back = p.div(total, given)
    r.give(x, back)
    var none = r.guard.number(x, Float32(0))
    var flag = r.guard.compare(RULE_LE, x, none)
    r.refuse_if(flag, String("the features are square roots of the values, which have no derivative at 0"))
    return True


def _polynomial(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, d: Int, c: Int) raises -> Bool:
    """Feature j is the product of its factors, a column repeated as its power says, and 1 for the rest. S_t[j, i] is 1 where
    factor t of feature j is column i, read off powers_ by its running sums; Z_t = X S_t^T + (1 where there is no factor
    t); dX = sum_t (G times the other factors) S_t."""
    var degree = call.whole("degree", 2)
    var at = call.at("degree")
    if at >= 0 and (call.values[at].kind == SCHEMA_VALUE_NUMBERS or call.values[at].kind == SCHEMA_VALUE_ARRAY):
        if len(call.values[at].numbers) != 2:
            return False
        degree = Int(call.values[at].numbers[1])
    if degree < 1 or call.out_shape.ndim != 2:
        return False
    var whole = member_whole(r.forward, call, state, String("powers_"), [c, d])
    var held = member_kept(r, whole)
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var upper = p.pattern(d, RULE_LE)
    var sums = p.matmul(held, upper)
    var before = p.sub(sums, held)
    var total = p.narrow(sums, 1, d - 1, 1)
    var places = List[Int]()
    var factors = List[Int]()
    for t in range(1, degree + 1):  # small-loop(a feature's factors: the degree)
        var mark = p.number(sums, Float32(t) - Float32(0.5))
        var reached = p.compare(RULE_GT, sums, mark)
        var early = p.compare(RULE_LT, before, mark)
        var place = p.mul(reached, early)
        var absent = p.compare(RULE_LT, total, mark)
        var turned = p.transpose(place)
        var values = p.matmul(given, turned)
        var ones = p.transpose(absent)
        places.append(place)
        factors.append(p.add(values, ones))
    var back = -1
    for t in range(degree):  # small-loop(as above)
        var weight = g
        for s in range(degree):  # small-loop(as above)
            if s != t:
                weight = p.mul(weight, factors[s])
        var part = p.matmul(weight, places[t])
        back = part if back < 0 else p.add(back, part)
    r.give(x, back)
    return True


def _splines(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, n: Int, d: Int, c: Int) raises -> Bool:
    """Cox and de Boor: the bases of one degree less at x, then B' = p (B_i / (t_{i+p} - t_i) - B_{i+1} / (t_{i+p+1} -
    t_{i+1})). Outside the base interval "constant" answers constants (slope 0), "linear" goes on with the slope at the
    end, "continue" with the last polynomial; "periodic" wraps x into the interval and adds the last p bases to the first
    p. A knot span of length 0 takes 0 / 0 as 0, de Boor's convention and the class's (x_prep/spline.mojo `_bsplvb`)."""
    var degree = call.whole("degree", 3)
    var outside = call.text("extrapolation", String("constant"))
    var knots = call.whole("#bsplines_", 0)
    var missing = call.text("handle_missing", String("error")) == "zeros"
    if degree < 1 or knots < 2 * degree + 2 or call.out_shape.ndim != 2:
        return False
    var bases = knots - degree - 1
    var periodic = outside == "periodic"
    var splines = bases - degree if periodic else bases
    var kept = splines if call.truth("include_bias", True) else splines - 1
    if c != d * kept:
        return False
    var lines = List[List[Int]]()
    for _ in range(d):  # small-loop(the columns)
        lines.append([1, knots])
    var items = member_items(r.forward, call, state, String("bsplines_"), lines)
    var joined = r.forward.join(items, 0)
    var held = member_kept(r, joined)
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var t = p.reshape(held, [1, d, knots])
    var low = p.narrow(t, 2, degree, 1)
    var high = p.narrow(t, 2, knots - degree - 1, 1)
    var v = p.reshape(given, [n, d, 1])
    var there = -1
    if missing:  # (a missing value's features are zeros: a constant)
        there = p.compare(RULE_EQ, v, v)
        v = p.pick(there, v, low)
    if periodic:
        var period = p.sub(high, low)
        var from_low = p.sub(v, low)
        var turns = _over_span(p, from_low, period)
        var whole = p._unary(MR_FLOOR, turns)
        var gone = p.mul(whole, period)
        var left_over = p.sub(from_low, gone)
        v = p.add(low, left_over)
    var below = p.compare(RULE_LT, v, low)
    var above = p.compare(RULE_GT, v, high)
    var floor = p.pick(below, low, v)
    var inside = p.pick(above, high, floor)
    var at = v if outside == "continue" else inside
    # degree 0: the interval that holds x, the last one closed on the right
    var starts = p.narrow(t, 2, 0, knots - 1)
    var ends = p.narrow(t, 2, 1, knots - 1)
    var from_start = p.compare(RULE_GE, inside, starts)
    var to_end = p.compare(RULE_LT, inside, ends)
    var open = p.mul(from_start, to_end)
    var is_last = p.compare(RULE_GE, starts, high)
    var under = p.compare(RULE_LT, starts, high)
    var closes = p.compare(RULE_EQ, ends, high)
    var on_end = p.compare(RULE_GE, inside, high)
    var last = p.mul(closes, on_end)
    var last_one = p.mul(last, under)
    var early = p.number(is_last, Float32(1))
    var before = p.sub(early, is_last)
    var open_in = p.mul(open, before)
    var b = p.add(open_in, last_one)
    var width = knots - 1
    for q in range(1, degree):  # small-loop(the degrees below the splines' own: two for cubic ones)
        width -= 1
        var left = p.narrow(b, 2, 0, width)
        var right = p.narrow(b, 2, 1, width)
        var t0 = p.narrow(t, 2, 0, width)
        var t1 = p.narrow(t, 2, 1, width)
        var tq = p.narrow(t, 2, q, width)
        var tq1 = p.narrow(t, 2, q + 1, width)
        var rise = p.sub(at, t0)
        var span = p.sub(tq, t0)
        var up = _over_span(p, rise, span)
        var fall = p.sub(tq1, at)
        var span1 = p.sub(tq1, t1)
        var down = _over_span(p, fall, span1)
        var one = p.mul(up, left)
        var two = p.mul(down, right)
        b = p.add(one, two)
    var left = p.narrow(b, 2, 0, bases)
    var right = p.narrow(b, 2, 1, bases)
    var t0 = p.narrow(t, 2, 0, bases)
    var t1 = p.narrow(t, 2, 1, bases)
    var tp = p.narrow(t, 2, degree, bases)
    var tp1 = p.narrow(t, 2, degree + 1, bases)
    var span = p.sub(tp, t0)
    var span1 = p.sub(tp1, t1)
    var one = _over_span(p, left, span)
    var two = _over_span(p, right, span1)
    var apart = p.sub(one, two)
    var slopes = p.scale(apart, Float32(degree))
    if periodic:
        var first = p.narrow(slopes, 2, 0, splines)
        var again = p.narrow(slopes, 2, splines, degree)
        var wrapped = p.pad(again, 2, 0, splines - degree)
        slopes = p.add(first, wrapped)
    if kept < splines:
        slopes = p.narrow(slopes, 2, 0, kept)
    var blocks = p.reshape(g, [n, d, kept])
    var weighted = p.mul(blocks, slopes)
    var total = p.sum(weighted, [2])
    var back = p.reshape(total, [n, d])
    if outside == "constant":
        var out = p.add(below, above)
        var single = p.number(out, Float32(1))
        var within = p.sub(single, out)
        var flat = p.reshape(within, [n, d])
        back = p.mul(back, flat)
    if there >= 0:
        var known = p.reshape(there, [n, d])
        back = p.mul(back, known)
    r.give(x, back)
    return True


def _over_span(mut p: RuleProgram, a: Int, span: Int) raises -> Int:
    """a / span, and a itself where the span is 0: every such a is 0 or multiplies a basis that is 0 there."""
    var none = p.number(span, Float32(0))
    var empty = p.compare(RULE_EQ, span, none)
    var safe = p.add(span, empty)
    return p.div(a, safe)


def _layers(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, link: String, n: Int, d: Int, c: Int) raises -> Bool:
    """H_0 = X, H_l = a(H_{l-1} C_l + b_l), Y = o(H_L C + b): the hidden values computed again, then the chain rule."""
    var hidden: List[Int] = [100]
    var at = call.at("hidden_layer_sizes")
    if at >= 0:
        if call.values[at].kind == SCHEMA_VALUE_INT or call.values[at].kind == SCHEMA_VALUE_FLOAT:
            hidden = [Int(call.values[at].number)]
        else:
            hidden = List[Int]()
            for j in range(len(call.values[at].numbers)):  # small-loop(the hidden layers)
                hidden.append(Int(call.values[at].numbers[j]))
    var activation = call.text("activation", String("relu"))
    if activation != "relu" and activation != "tanh" and activation != "logistic" and activation != "identity":
        return False
    # lane w1106i: fitted on a label indicator the last layer has one logistic output a label, each its own; before, such an
    # answer was differentiated as a softmax over the labels: a wrong gradient. Two classes have one logistic output too, but
    # one output for two columns
    var labels = (link != "identity" and call.text("#text out_activation_", String("")) == "logistic"
                  and call.text("#text n_outputs_", String("")) == String(c))
    var outputs = 1 if link != "identity" and c == 2 and not labels else c  # (two classes: one output, its sigmoid and the rest)
    var weights_dims = List[List[Int]]()
    var offsets_dims = List[List[Int]]()
    var width = d
    for j in range(len(hidden) + 1):  # small-loop(the layers)
        var next = hidden[j] if j < len(hidden) else outputs
        weights_dims.append([width, next])
        offsets_dims.append([1, next])
        width = next
    var weights = member_items(r.forward, call, state, String("coefs_"), weights_dims)
    var offsets = member_items(r.forward, call, state, String("intercepts_"), offsets_dims)
    var held = List[Int]()
    var held_offsets = List[Int]()
    for j in range(len(weights)):  # small-loop(as above)
        held.append(member_kept(r, weights[j]))
        held_offsets.append(member_kept(r, offsets[j]))
    var y = -1
    # (a regressor of loss='poisson' ends in an exponential, whose slope is the answer: lane w1106i)
    var grows = link == "identity" and call.text("#text out_activation_", String("")) == "exp"
    if link != "identity" or grows:
        y = r.keep_answer()
    var given = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    var values = List[Int]()  # each hidden layer's values after its activation
    var h = given
    for j in range(len(hidden)):  # small-loop(as above)
        var product = p.matmul(h, held[j])
        h = p.add(product, held_offsets[j])
        if activation == "relu":
            h = p._unary(MR_RELU, h)
        elif activation == "tanh":
            h = p._unary(MR_TANH, h)
        elif activation == "logistic":
            h = p._unary(MR_SIGMOID, h)
        values.append(h)
    var dz = p.reshape(g, [n, c])
    if grows:
        var slope = p.reshape(y, [n, c])
        dz = p.mul(dz, slope)
    if link != "identity":
        var logs = link == "log_classes"
        if labels:
            # P = s(Z), each label its own: dZ = G P (1 - P); of L = log P: dZ = G (1 - e^L)
            var chance = p._unary(MR_EXP, y) if logs else y
            var one = p.number(chance, Float32(1))
            var rest = p.sub(one, chance)
            dz = p.mul(dz, rest)
            if not logs:
                dz = p.mul(dz, y)
        else:
            dz = member_pair_pull(p, g, y, logs) if c == 2 else member_class_pull(p, g, y, logs)
    for back in range(len(held)):  # small-loop(the layers, the last first)
        var j = len(held) - 1 - back
        var turned = p.transpose(held[j])
        dz = p.matmul(dz, turned)
        if j == 0:
            break
        var a = values[j - 1]
        if activation == "relu":
            var none = p.number(a, Float32(0))
            var on = p.compare(RULE_GT, a, none)
            dz = p.mul(dz, on)
        elif activation == "tanh":
            var square = p.mul(a, a)
            var one = p.number(square, Float32(1))
            var slope = p.sub(one, square)
            dz = p.mul(dz, slope)
        elif activation == "logistic":
            var one = p.number(a, Float32(1))
            var rest = p.sub(one, a)
            var slope = p.mul(a, rest)
            dz = p.mul(dz, slope)
    r.give(x, dz)
    return True
