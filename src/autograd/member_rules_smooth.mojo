# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVES OF THREE MORE SMOOTH MAPS (lane w899, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f), T-f2),
each on the library's own functions. G is the gradient of the answer.

THE TENSOR SKETCH (PolynomialCountSketch): Y = C_1 * ... * C_p, * the circular convolution, C_t = sqrt(g) X S_t + sqrt(c0) s_t,
S_t the signed 0 / 1 matrix that indexHash_ and bitHash_ write. The gradient of C_t is the circular correlation of G with
the convolution of the other sketches, irfft(rfft(G) conj(prod_{s != t} rfft(C_s))), and dX = sqrt(g) sum_t D_t S_t^T.

THE COPULAS, u one row of X, l = log c(u) (the density's own gradient is c dl):
  Gaussian   z = N^-1(u): dl/du = -(R^-1 z - z) / phi(z)
  Student t  z = T^-1(u; v), q = z R^-1 z^T: dl/du = ((v + 1) z / (v + z^2) - (v + d) R^-1 z / (v + q)) / t(z; v)
  Clayton    b = sum u^-t - d + 1: dl/du = ((t d + 1) u^(-t - 1) / b - (1 + t) / u);  dC/du = C^(1 + t) u^(-t - 1)
  Gumbel     x = -log u, s = sum x^t, a = s^(1/t): dC/du = C a^(1 - t) x^(t - 1) / u, and with a_x = a x^(t - 1) / s
             dl/du = -(1 + (t - 1) / x - a_x - 2 (t - 1) x^(t - 1) / s - (t - 1) a_x / (a (a + t - 1))) / u
             (every power taken of x over the row's larger one)
  Frank      dC/du = h, and dl/du = 2 t h - t (`_frank_slope` says how h is taken at any t)
The parameters are the object's. A call that names others (`args`) is refused: its answer is not the one of the object's.

THE SPHERICAL TRANSFORMS are linear, so each one's gradient is its adjoint, which is the other one: with w_k the weights of
the grid's latitudes and h_m = 1 for the orders the real transform holds once (0, and nlon / 2) and 1/2 for the others,
  analysis   dX = w_k (2 pi / nlon) synthesis(h_m G),   synthesis   dX = analysis(G nlon / (2 pi w_k)) / h_m
in the normalization "ortho", the other ones a factor a degree. The vector transforms are the same with l (l + 1), which the
analysis divides by. The weights are read off the library's own transform of one ring a latitude.

CARE: built once per binding. A backward calls each function it needs once (the sketch: one transform a degree, and one for
G). State: none. Unsafe memory operations: none."""
from core.d64_words import dsqrt64  # the owned float64 sqrt: host numbers that enter the gradient's bits
from core.member_schema_types import SCHEMA_VALUE_TEXT
from autograd.function_node import OPS_FUNCTION, fn_node_words
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EQ, RULE_LT, RULE_GE, RULE_LE,
)
from autograd.member_rule_kit import member_whole, member_kept, member_refuse, MR_CUMSUM, MR_EXP, MR_LOG
from autograd.rankn import ShapeN

comptime _TWO_PI: Float64 = 6.283185307179586

# ------------------------------------------------------------------ the tensor sketch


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


def member_sketch_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, n: Int, d: Int, c: Int) raises -> Bool:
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


# ------------------------------------------------------------------ the copulas


def _raised(mut p: RuleProgram, a: Int, exponent: Float64) -> Int:
    return p.power(a, Float32(exponent))


def _correlation_text(call: RuleCall, d: Int) raises -> String:
    """The correlation matrix the object holds, as an array of numbers of a call: the identity, one number, or a matrix."""
    var at = call.at("corr")
    var text = String("[")
    if at >= 0 and call.values[at].kind == SCHEMA_VALUE_TEXT:
        return String("")
    var count = len(call.values[at].numbers) if at >= 0 else 0
    if count > 0 and count != d * d:
        return String("")
    for i in range(d):  # small-loop(the margins, once per binding)
        text += ", [" if i > 0 else "["
        for j in range(d):  # small-loop(as above)
            var one = 1.0 if i == j else 0.0
            if count > 0:
                one = call.values[at].numbers[i * d + j]
            elif at >= 0 and i != j:
                one = call.values[at].number
            text += (", " if j > 0 else "") + String(one)
        text += "]"
    return text + "]"


def _elliptical(call: RuleCall, mut p: RuleProgram, u: Int, inverse: Int, n: Int, d: Int, df: Float64) raises -> Int:
    """dl/du of the Gaussian copula (df 0) or of Student's."""
    if df == 0.0:
        var z = p.call(String("special.ndtri"), [u], rule_mark(String("y"), 0), [n, d])
        var turned = p.matmul(z, inverse)
        var less = p.sub(z, turned)
        var square = p.mul(z, z)
        var half = p.scale(square, Float32(0.5))
        var grown = p._unary(MR_EXP, half)  # 1 / phi(z) = sqrt(2 pi) exp(z^2 / 2)
        var over = p.mul(less, grown)
        return p.scale(over, Float32(dsqrt64(_TWO_PI)))
    var freedom = p.full([1, 1], Float32(df))
    var z = p.call(String("special.stdtrit"), [freedom, u], rule_mark(String("df"), 0) + ", " + rule_mark(String("p"), 1),
                   [n, d])
    var turned = p.matmul(z, inverse)
    var product = p.mul(turned, z)
    var form = p.sum(product, [1])
    var by = p.number(form, Float32(df))
    var under = p.add(form, by)
    var pulled = p.div(turned, under)
    var main = p.scale(pulled, Float32(df + Float64(d)))
    var square = p.mul(z, z)
    var each = p.add(square, by)
    var tail = p.div(z, each)
    var tails = p.scale(tail, Float32(df + 1.0))
    var slope = p.sub(tails, main)
    var density = p.call(String("stats.t.pdf"), [z, freedom], rule_mark(String("x"), 0) + ", " + rule_mark(String("df"), 1),
                         [n, d])
    return p.div(slope, density)


def _less_one(mut p: RuleProgram, a: Int, factor: Float64) raises -> Int:
    """exp(factor a) - 1, without the cancellation near 0."""
    var scaled = p.scale(a, Float32(factor))
    var dims = p.dims(a)
    return p.call(String("special.expm1"), [scaled], rule_mark(String("x"), 0), dims)


def _exp_of(mut p: RuleProgram, a: Int, factor: Float64) raises -> Int:
    var scaled = p.scale(a, Float32(factor))
    return p._unary(MR_EXP, scaled)


def _frank_slope(mut p: RuleProgram, u: Int, v: Int, theta: Float64) raises -> Int:
    """dC/du of Frank's copula, e^-tu (1 - e^-tv) / D with D = (1 - e^-t) - (1 - e^-tu) (1 - e^-tv), in the three forms whose
    terms neither cancel nor leave float32 (mcrisk/copula.mojo's own split at |t| = 1): as written for |t| <= 1; over e^-tu
    for t > 1; and times e^tv over it for t < -1."""
    var one = p.number(u, Float32(1))
    if theta > 1.0:
        var top = _less_one(p, v, -theta)
        var rest = p.sub(one, u)
        var first = _less_one(p, rest, -theta)
        var apart = p.sub(v, u)
        var ratio = _exp_of(p, apart, -theta)
        var low = _less_one(p, u, -theta)
        var second = p.mul(ratio, low)
        var under = p.add(first, second)
        return p.div(top, under)
    if theta < -1.0:
        var top = _less_one(p, v, theta)
        var low = _less_one(p, u, theta)
        var of_v = _exp_of(p, v, theta)
        var both = p.add(u, v)
        var past = p.sub(both, one)
        var of_both = _exp_of(p, past, theta)
        var apart = p.sub(of_v, of_both)
        var under = p.add(low, apart)
        return p.div(top, under)
    var low = _less_one(p, u, -theta)
    var side = _less_one(p, v, -theta)
    var whole = _less_one(p, one, -theta)
    var product = p.mul(low, side)
    var under = p.add(whole, product)
    var falling = _exp_of(p, u, -theta)
    var top = p.mul(falling, side)
    return p.div(top, under)


def _archimedean(call: RuleCall, mut p: RuleProgram, family: String, u: Int, y: Int, d: Int, theta: Float64,
                 cdf: Bool) raises -> Int:
    """dC/du (`cdf`; y holds C) or dl/du of the Clayton, Gumbel and Frank copulas."""
    if family == "FrankCopula":
        var first = p.narrow(u, 1, 0, 1)
        var second = p.narrow(u, 1, 1, 1)
        var a = _frank_slope(p, first, second, theta)
        var b = _frank_slope(p, second, first, theta)
        var both = p.join([a, b], 1)
        if cdf:
            return both
        var twice = p.scale(both, Float32(2.0 * theta))
        var by = p.number(twice, Float32(theta))
        return p.sub(twice, by)
    if family == "ClaytonCopula":
        var turned = p.reciprocal(u)
        if cdf:
            var share = p.mul(turned, y)
            return _raised(p, share, 1.0 + theta)
        var part = _raised(p, u, -theta)
        var sums = p.sum(part, [1])
        var less = p.number(sums, Float32(d - 1))
        var base = p.sub(sums, less)
        var main = p.div(part, base)
        var grown = p.scale(main, Float32(theta * Float64(d) + 1.0))
        var level = p.number(grown, Float32(1.0 + theta))
        var apart = p.sub(grown, level)
        return p.mul(apart, turned)
    # over the row's larger x: x^t itself leaves float32 for a large t (0.001^20 is 0, and the slope 0 / 0)
    var logs = p._unary(MR_LOG, u)
    var x = p.scale(logs, Float32(-1))
    var most = p.largest(x, [1])
    var part_of = p.div(x, most)
    var power = _raised(p, part_of, theta - 1.0)
    var part = p.mul(power, part_of)
    var s = p.sum(part, [1])
    var root = _raised(p, s, 1.0 / theta)
    var a = p.mul(root, most)
    var whole = p.mul(s, most)
    var share = p.div(power, whole)  # x^(t - 1) / (x^t + y^t)
    var slope = p.mul(share, a)  # a's own derivative in x: a x^(t - 1) / s, which is a^(1 - t) x^(t - 1)
    if cdf:
        var fall = p.mul(slope, y)
        return p.div(fall, u)
    var one = p.number(x, Float32(1))
    var more = theta - 1.0
    var turned = p.reciprocal(x)
    var first = p.scale(turned, Float32(more))
    var lead = p.add(one, first)
    var second = p.scale(share, Float32(2.0 * more))
    var by = p.number(a, Float32(more))
    var raised = p.add(a, by)
    var under = p.mul(a, raised)
    var bent = p.div(slope, under)
    var third = p.scale(bent, Float32(more))
    var some = p.sub(lead, slope)
    var next = p.sub(some, second)
    var total = p.sub(next, third)
    var over = p.div(total, u)
    return p.scale(over, Float32(-1))


def member_copula_rule(call: RuleCall, mut r: RuleBuild, x: Int, n: Int, d: Int) raises -> Bool:
    var cut = call.name.find(".")
    var family = String(call.name[byte=:cut])
    var method = String(call.name[byte=cut + 1:])
    if call.out_shape.ndim != 1:
        return False
    var elliptical = family == "GaussianCopula" or family == "StudentTCopula"
    var df = call.real("df", 0.0) if family == "StudentTCopula" else 0.0
    var theta = call.real("theta", 0.0)
    if family == "StudentTCopula" and df <= 0.0:
        return False
    if not elliptical and (call.at("theta") < 0 or (family != "ClaytonCopula" and d != 2)):
        return False
    if family == "FrankCopula" and abs(Float32(theta)) < Float32(1.1754944e-38):
        return False  # (a parameter that float32 holds as 0: the slopes are ratios of it)
    var inverse = -1
    if elliptical:
        var text = _correlation_text(call, d)
        if text.byte_length() == 0:
            return False
        var found = r.forward.call(String("linalg.inv"), List[Int](), String("\"a\": {\"@array\": ") + text + "}", [d, d])
        inverse = member_kept(r, found)
    var given = r.keep_input(x)
    var y = r.keep_answer() if method != "logpdf" else -1
    var g = r.gradient()
    ref p = r.backward
    var held = p.reshape(y, [n, 1]) if y >= 0 else -1
    var slope = (_elliptical(call, p, given, inverse, n, d, df) if elliptical
                 else _archimedean(call, p, family, given, held, d, theta, method == "cdf"))
    var column = p.reshape(g, [n, 1])
    if method == "pdf":
        column = p.mul(column, held)
    var back = p.mul(slope, column)
    r.give(x, back)
    if call.named("#args"):  # (known when the node is planned: autograd/member_rules.mojo `fn_member_params`)
        member_refuse(r, String("the call's args take the place of the copula's own parameters, which the rule reads"))
        return True
    # the ends of the unit interval, where the margins' quantiles are infinite; and Clayton's distribution function, never 0
    # inside it, whose u^-t has left float32 where it answers 0
    var gone = r.bad_answer(method == "cdf" and family == "ClaytonCopula")
    ref q = r.guard
    var none = q.number(x, Float32(0))
    var one = q.number(x, Float32(1))
    var low = q.compare(RULE_LE, x, none)
    var high = q.compare(RULE_GE, x, one)
    var ends = q.add(low, high)
    var bad = q.worst(ends)
    var lost = q.worst(gone)
    var flag = q.add(bad, lost)
    r.refuse_if(flag, String("a value at an end of (0, 1), or an answer that is not a finite number"))
    return True


# ------------------------------------------------------------------ the spherical transforms


def _sphere_new(mut p: RuleProgram, name: String, call: RuleCall, nlat: Int, nlon: Int, lmax: Int, mmax: Int) raises -> Int:
    """Another transform object on the call's grid, "ortho"."""
    var text = String("{\"@new\": {\"nlat\": ") + String(nlat) + ", \"nlon\": " + String(nlon) + ", \"lmax\": "
    text += String(lmax) + ", \"mmax\": " + String(mmax) + ", \"grid\": \"" + call.text("grid", String("equiangular"))
    text += "\", \"norm\": \"ortho\", \"csphase\": "
    text += "true}}" if call.truth("csphase", True) else "false}}"
    return p.node(OPS_FUNCTION, List[Int](), fn_node_words(name, text), List[Float32](), ShapeN.of([1]))


def _sphere_call(mut p: RuleProgram, name: String, made: Int, a: Int, dims: List[Int]) raises -> Int:
    var words = fn_node_words(name + ".__call__",
                              String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}, \"pairs\": true}"))
    var answer = p.node(OPS_FUNCTION, [made, a], words, List[Float32](), ShapeN.of([ShapeN.of(dims).count(), 1]))
    return p.reshape(answer, dims)


def _ring_weights(mut p: RuleProgram, call: RuleCall, nlat: Int, nlon: Int) raises -> Int:
    """(1, nlat, 1): w_k 2 pi / nlon. The coefficient of degree 0 of the field that is 1 on ring k is w_k sqrt(pi)."""
    var made = _sphere_new(p, String("RealSHT"), call, nlat, 2, 1, 1)
    var each = p.pattern(nlat, RULE_EQ)
    var rings = p.reshape(each, [nlat, nlat, 1])
    var both = p.full([1, 1, 2], Float32(1))
    var fields = p.mul(rings, both)
    var pairs = _sphere_call(p, String("RealSHT"), made, fields, [nlat, 2])
    var real = p.narrow(pairs, 1, 0, 1)
    var weights = p.reshape(real, [1, nlat, 1])
    return p.scale(weights, Float32(2.0 * dsqrt64(0.5 * _TWO_PI) / Float64(nlon)))


def _degrees(mut p: RuleProgram, a: Int, axis: Int, kind: Int, back: Bool) raises -> Int:
    """a times (`back`: over) a number of its degree l on `axis`: kind 0 sqrt(2 l + 1); kind 1 l (l + 1), 1 at l = 0."""
    var dims = List[Int](length=p.rank(a), fill=1)
    dims[axis] = p.dim(a, axis)
    var ones = p.full(dims, Float32(1))
    var counted = p.node(MR_CUMSUM, [ones], [axis, 0, 0], List[Float32](), ShapeN.of(dims))
    var one = p.number(counted, Float32(1))
    var factor: Int
    if kind == 0:
        var twice = p.scale(counted, Float32(2))
        var odd = p.sub(twice, one)
        factor = p.sqrt(odd)
    else:
        var degree = p.sub(counted, one)
        var product = p.mul(degree, counted)
        var none = p.number(product, Float32(0))
        var first = p.compare(RULE_EQ, product, none)
        factor = p.add(product, first)
    return p.div(a, factor) if back else p.mul(a, factor)


def member_sphere_rule(call: RuleCall, mut r: RuleBuild, x: Int) raises -> Bool:
    var name = String(call.name[byte=:call.name.find(".")])
    var inverse = name.startswith("Inverse")
    var vector = name.endswith("VectorSHT")
    var norm = call.text("norm", String("ortho"))
    if vector and norm == "schmidt":
        return False  # (its two parts are scaled by two degrees: no factor a degree)
    var grid = call.out_shape if inverse else call.in_shapes[x]
    var waves = call.in_shapes[x] if inverse else call.out_shape
    var least = 3 if vector else 2
    if len(call.in_shapes) != 2 or grid.ndim < least or waves.ndim < least + 1 or waves.d[waves.ndim - 1] != 2:
        return False
    var nlat = grid.d[grid.ndim - 2]
    var nlon = grid.d[grid.ndim - 1]
    var lmax = waves.d[waves.ndim - 3]
    var mmax = waves.d[waves.ndim - 2]
    var planes = 2 if vector else 1
    var fields = grid.count() // (planes * nlat * nlon)
    if fields < 1 or fields * planes * lmax * mmax * 2 != waves.count():
        return False
    var g = r.gradient()
    ref p = r.backward
    var weights = _ring_weights(p, call, nlat, nlon)
    var last = 1.0 if 2 * (mmax - 1) == nlon else (2.0 if inverse else 0.5)
    var other = String("Real") if inverse else String("InverseReal")
    other += "VectorSHT" if vector else "SHT"
    var made = _sphere_new(p, other, call, nlat, nlon, lmax, mmax)
    var coefficients: List[Int] = [fields * planes, lmax, mmax, 2]
    var points: List[Int] = [fields * planes, nlat, nlon]
    var given = coefficients.copy()
    if vector:
        given = [fields, 2, lmax, mmax, 2]
    var laid = points.copy()
    if vector:
        laid = [fields, 2, nlat, nlon]
    var root = dsqrt64(2.0 * _TWO_PI)  # "four-pi" and "schmidt": the analysis is this times "ortho", the synthesis over it
    var back: Int
    if inverse:
        var values = p.reshape(g, points)
        var over = p.div(values, weights)
        var whole = p.reshape(over, laid)
        var sums = _sphere_call(p, other, made, whole, coefficients)
        back = p.ends(sums, 2, Float32(1), Float32(2), Float32(last))
        if vector:
            back = _degrees(p, back, 1, 1, False)
        if norm == "schmidt":
            back = _degrees(p, back, 1, 0, False)
        if norm != "ortho":
            back = p.scale(back, Float32(1.0 / root))
    else:
        var waves_g = p.reshape(g, coefficients)
        var halved = p.ends(waves_g, 2, Float32(1), Float32(0.5), Float32(last))
        if vector:
            halved = _degrees(p, halved, 1, 1, True)
        if norm == "schmidt":
            halved = _degrees(p, halved, 1, 0, True)
        if norm != "ortho":
            halved = p.scale(halved, Float32(root))
        var whole = p.reshape(halved, given)
        var sums = _sphere_call(p, other, made, whole, points)
        back = p.mul(sums, weights)
    var dims = r.forward.shapes[x].dims()
    var shaped = r.backward.reshape(back, dims)
    r.give(x, shaped)
    return True
