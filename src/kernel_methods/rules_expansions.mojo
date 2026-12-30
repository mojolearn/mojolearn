# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KERNEL EXPANSIONS AND KERNEL SAMPLERS (lanes w887 and w899, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f); beside the
kernel methods since lane w1110e, answered by kernel_methods/rule_rows_kernels.mojo): the gradient in X of a method of a fitted state.
G is the gradient of the answer Y, and a line's form is one of

  kernel     Y = K(X, S) W + b (the link says how W is made): dX by the kernel (kernel_methods/rules_kernels.mojo)
  curve      RBFSampler and SkewedChi2Sampler: sqrt(2 / c) cos(Z W + b), Z = X or log(X + skewedness); AdditiveChi2Sampler
  sketch     PolynomialCountSketch, THE TENSOR SKETCH: Y = C_1 * ... * C_p, * the circular convolution, C_t = sqrt(g) X S_t +
             sqrt(c0) s_t, S_t the signed 0 / 1 matrix that indexHash_ and bitHash_ write. The gradient of C_t is the circular
             correlation of G with the convolution of the other sketches, irfft(rfft(G) conj(prod_{s != t} rfft(C_s))), and
             dX = sqrt(g) sum_t D_t S_t^T

CARE: built once per binding; nothing here runs per call but the attribute reads, when a recorded call of the method runs; the sketch's
backward is one transform a degree, and one for G. State: none. Unsafe memory operations: none."""
from checks.numerics import identical_log64  # host numbers that enter the gradient's bits: the owned float64 functions
from core.d64_words import dsqrt64
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark, RULE_EQ, RULE_GT, RULE_LE, RULE_LT
from autograd.member_rule_kit import (
    member_keep, member_kept, member_pair_pull, member_read, member_whole, MR_CUMSUM, MR_LOG, MR_SIN,
)
from autograd.rankn import ShapeN
from kernel_methods.rules_kernels import (
    PAIR_KERNEL_REFUSAL, PairKernel, member_process_rule, pair_kernel_guard, pair_kernel_known, pair_kernel_pull,
    pair_kernel_value,
)


def _support_link(link: String) -> Bool:
    """A support vector machine: gamma is the state's own number, whatever word it was asked by."""
    return link == "machine" or link == "one_class" or link == "platt" or link == "log_platt"


def expansion_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, attribute: String, link: String, n: Int, d: Int,
                   c: Int) raises -> Bool:
    """A kernel expansion over the rows `attribute`; the link names how the weights of the kernel's columns are held. The
    kernels and their derivatives are kernel_methods/rules_kernels.mojo's."""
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


# ------------------------------------------------------------------ the samplers


def sampler_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, what: String, d: Int, c: Int) raises -> Bool:
    """Random Fourier features (`fourier`, and `skewed` of the logarithms), or the additive chi-squared features."""
    if what == "additive":
        return call.out_shape.ndim == 2 and _additive(call, r, x, d, c)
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


def _times(mut p: RuleProgram, a: Int, b: Int, conjugate: Bool) raises -> Int:
    """The product of two tensors of (re, im) pairs, b conjugated or not."""
    var ar = p.narrow(a, -1, 0, 1)
    var ai = p.narrow(a, -1, 1, 1)
    var br = p.narrow(b, -1, 0, 1)
    var bi = p.narrow(b, -1, 1, 1)
    var rr = p.mul(ar, br)
    var ii = p.mul(ai, bi)
    var ri = p.mul(ar, bi)
    var ir = p.mul(ai, br)
    var re = p.add(rr, ii) if conjugate else p.sub(rr, ii)
    var im = p.sub(ir, ri) if conjugate else p.add(ir, ri)
    return p.join([re, im], -1)


def _spectrum(mut p: RuleProgram, a: Int) raises -> Int:
    """The real transform of the rows of a, as pairs."""
    var dims: List[Int] = [p.dim(a, 0), p.dim(a, 1) // 2 + 1, 2]
    return p.call(String("fft.rfft"), [a], rule_mark(String("x"), 0) + ", \"axis\": 1, \"pairs\": true", dims)


def sketch_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, n: Int, d: Int, c: Int) raises -> Bool:
    """PolynomialCountSketch.transform (module note THE TENSOR SKETCH)."""
    var degree = call.whole("degree", 2)
    var gamma = call.real("gamma", 1.0)
    var offset = call.real("coef0", 0.0)
    if call.out_shape.ndim != 2 or degree < 1 or gamma < 0.0 or offset < 0.0 or call.whole("#indexHash_", 0) != degree:
        return False
    var h = d + (1 if offset != 0.0 else 0)
    # the signed matrices (degree, h, c), once per recorded call
    ref f = r.forward
    var places = member_whole(f, call, state, String("indexHash_"), [degree, h, 1])
    var signs = member_whole(f, call, state, String("bitHash_"), [degree, h, 1])
    var ones = f.full([1, 1, c], Float32(1))
    var counted = f.node(MR_CUMSUM, [ones], [2, 0, 0], List[Float32](), ShapeN.of([1, 1, c]))
    var one = f.number(counted, Float32(1))
    var columns = f.sub(counted, one)
    var apart = f.sub(places, columns)
    var far = f.abs(apart)
    var half = f.number(far, Float32(0.5))
    var there = f.compare(RULE_LT, far, half)
    var signed = f.mul(there, signs)
    var held = member_kept(r, signed)
    var given = r.keep_input(x) if degree > 1 else -1
    var g = r.gradient()
    ref p = r.backward
    var root = Float32(dsqrt64(gamma))
    var marks = List[Int]()
    var spectra = List[Int]()
    for t in range(degree):  # small-loop(the sketches: the degree)
        var plane = p.narrow(held, 0, t, 1)
        var matrix = p.reshape(plane, [h, c])
        marks.append(p.narrow(matrix, 0, 0, d))
        if degree > 1:
            var product = p.matmul(given, marks[t])
            var sketch = p.scale(product, root)
            if h > d:
                var last = p.narrow(matrix, 0, d, 1)
                var added = p.scale(last, Float32(dsqrt64(offset)))
                sketch = p.add(sketch, added)
            spectra.append(_spectrum(p, sketch))
    var total = -1
    var of_g = _spectrum(p, g) if degree > 1 else -1
    for t in range(degree):  # small-loop(as above)
        var part = g
        if degree > 1:
            var spectrum = of_g
            for s in range(degree):  # small-loop(as above)
                if s != t:
                    spectrum = _times(p, spectrum, spectra[s], True)
            part = p.call(String("fft.irfft"), [spectrum], rule_mark(String("x"), 0) + ", \"axis\": 1, \"pairs\": true, \"n\": "
                          + String(c), [n, c])
        var turned = p.transpose(marks[t])
        var pulled = p.matmul(part, turned)
        total = pulled if total < 0 else p.add(total, pulled)
    var back = p.scale(total, root)
    r.give(x, back)
    return True
