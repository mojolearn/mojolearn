# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LAWS OF VECTORS AND MATRICES AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (d)
T4), and the discrepancies and bounds of stats.qmc: one statement a law (autograd/function_rule_state.mojo) over linalg.inv,
linalg.slogdet and the elementwise functions. With |A| a determinant and constants left out (they move nothing):

  multivariate_normal   log f = -(q + log |S|) / 2, q = (x - m)' S^-1 (x - m); its entropy log |S| / 2; its cdf in x and mean:
                        d/dx_i = phi(x_i) times the cdf of the others given x_i, one call of the function a coordinate
  multivariate_t        log f = -(df + d) / 2 log(1 + q / df) - log |S| / 2; its cdf in x and loc as the normal one's, the others given
                        x_i Student's of df + 1 degrees
  matrix_normal         log f = -(tr(V^-1 D' U^-1 D) + p log |U| + n log |V|) / 2, D = X - M (n, p)
  matrix_t              log f = -(df + n + p - 1) / 2 log |I + U^-1 D V^-1 D'| - (p log |U| + n log |V|) / 2
  wishart               log f = ((n - d - 1) log |X| - tr(S^-1 X) - n log |S|) / 2
  invwishart            log f = (n log |S| - (n + d + 1) log |X| - tr(S X^-1)) / 2
  dirichlet, dirichlet_multinomial, multinomial, normal_inverse_gamma, vonmises_fisher   sums of logarithms and of log Gamma
  vonmises_fisher.fit   mu = m / |m|, m the mean vector; kappa solves A(kappa) = R = |m|, so dkappa = dR / A', A' = 1 - R^2 -
                        (d - 1) R / kappa
A density has the derivatives of its logarithm times itself, read from the answer.

A SYMMETRIC ARGUMENT (a covariance, a scale, a Wishart point) is differentiated as the matrix it is given as: the gradient
is the symmetric matrix G with df = sum G_ij dS_ij for a symmetric change dS, as linalg.inv's and PyTorch's. A function that reads
the lower triangle alone answers the same for a symmetric change. A vector given for a matrix is its diagonal, a number that times
the identity, and has the gradient of those.

REFUSED in words: the degrees of freedom and kappa (numbers of the call, never tensors), counts and numbers of trials (whole), a
singular covariance (allow_singular), a cdf in the covariance (an integral of its own), the mean edge of
a spanning tree and distances other than Euclid's in qmc.geometric_discrepancy.

CARE: once per node, output and set of shapes; the loops are over coordinates of a cdf. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT
from autograd.function_rule_state import RuleStatement, stated_beside as _beside, stated_number
from autograd.function_rule_steps import _counting
from autograd.rule_text import rule_cut, rule_row

comptime MATRIX_LAWS_FIRST = 20300

comptime MATRIX_LAW_NAMES: StaticString = """
stats.multivariate_normal.pdf,stats.multivariate_normal.logpdf,stats.multivariate_normal.entropy,stats.multivariate_normal.cdf
stats.multivariate_t.pdf,stats.multivariate_t.logpdf,stats.multivariate_t.entropy,stats.multivariate_t.cdf
stats.matrix_normal.pdf,stats.matrix_normal.logpdf,stats.matrix_normal.entropy,stats.matrix_t.pdf,stats.matrix_t.logpdf
stats.wishart.pdf,stats.wishart.logpdf,stats.wishart.mode,stats.wishart.entropy,stats.wishart.mean,stats.wishart.var
stats.invwishart.pdf,stats.invwishart.logpdf,stats.invwishart.mode,stats.invwishart.entropy,stats.invwishart.mean
stats.invwishart.var
stats.dirichlet.pdf,stats.dirichlet.logpdf,stats.dirichlet.entropy,stats.dirichlet.mean,stats.dirichlet.var,stats.dirichlet.cov
stats.dirichlet_multinomial.pmf,stats.dirichlet_multinomial.logpmf,stats.dirichlet_multinomial.mean
stats.dirichlet_multinomial.var,stats.dirichlet_multinomial.cov
stats.multinomial.pmf,stats.multinomial.logpmf,stats.multinomial.entropy,stats.multinomial.mean,stats.multinomial.cov
stats.normal_inverse_gamma.pdf,stats.normal_inverse_gamma.logpdf,stats.normal_inverse_gamma.mean,stats.normal_inverse_gamma.var
stats.vonmises_fisher.pdf,stats.vonmises_fisher.logpdf,stats.vonmises_fisher.entropy,stats.vonmises_fisher.fit
stats.qmc.scale,stats.qmc.discrepancy,stats.qmc.update_discrepancy,stats.qmc.geometric_discrepancy
"""

#: the most points whose pairs a discrepancy's rule holds, and the most coordinates of a cdf's
comptime _MOST_POINTS = 2048
comptime _MOST_COORDINATES = 16


def fn_matrix_laws_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    return MATRIX_LAWS_FIRST if rule_row(MATRIX_LAW_NAMES, name, row) >= 0 else -1


def fn_matrix_laws_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fn_matrix_laws_find(name) < 0:
        return String("")
    if name == "stats.multivariate_t.cdf":
        return String(". Its rule serves x and loc, at most 16 coordinates and a shape that is not singular")
    if name.endswith(".cdf"):
        return String(". Its rule serves x and mean, at most 16 coordinates and a covariance that is not singular")
    if name.startswith("stats.qmc."):
        return String(". Its rule serves samples of at most 2048 points (geometric_discrepancy: 'mindist' of Euclidean distances)")
    return String(". Its rule serves the points, means and matrices or concentrations that are no whole numbers, and no singular matrix")


# ================================================================================================ steps
def _matrix(mut s: RuleStatement, v: Int, d: Int) raises -> Int:
    """A matrix argument as (d, d): itself, its diagonal, or a number times the identity; -1 for another form."""
    var count = s.p.shapes[v].count()
    if s.p.rank(v) == 2 and s.p.dim(v, 0) == d and s.p.dim(v, 1) == d:
        return v
    if s.p.rank(v) > 1 or (count != d and count != 1):
        return -1
    var unit = s.p.pattern(d, RULE_EQ)
    var entries = s.p.reshape(v, [1, count])
    return s.p.mul(unit, entries)


def _size_of(s: RuleStatement, v: Int) -> Int:
    """The dimension of a matrix argument: a matrix' or a diagonal's extent, 1 for a number."""
    return s.p.dim(v, 0) if s.p.rank(v) >= 1 else 1


def _inverse(mut s: RuleStatement, a: Int) raises -> Int:
    return s.call(String("linalg.inv"), [String("a")], [a], s.p.dims(a))


def _log_volume(mut s: RuleStatement, a: Int) raises -> Int:
    """log |det a| of each matrix of the stack a (..., d, d), with one axis of length 1 more."""
    var lead = s.p.lead(a, 2)
    var made = s.call(String("linalg.slogdet"), [String("a")], [a], lead)
    var logs = s.part(made, 1, lead)
    lead.append(1)
    return s.p.reshape(logs, lead)


def _last_sum(mut s: RuleStatement, v: Int) raises -> Int:
    """The sum over the last axis, kept with length 1."""
    var last: List[Int] = [s.p.rank(v) - 1]
    return s.p.sum(v, last)


def _traced(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """tr(a b) of stacks (..., d, d), b symmetric or its product's transpose taken by the caller: the sum of a_ij b_ji, with one
    axis of length 1."""
    var turned = s.p.transpose(b)
    var each = s.p.mul(a, turned)
    var dims = s.p.lead(each, 2)
    dims.append(s.p.dim(each, -1) * s.p.dim(each, -2))
    return _last_sum(s, s.p.reshape(each, dims))


def _as_density(call: RuleCall, mut s: RuleStatement, logs: Int) raises -> Int:
    """The logarithm of the density itself, or the density: its answer times that of its logarithm."""
    if call.name.endswith(".logpdf") or call.name.endswith(".logpmf"):
        return logs
    var shaped = s.p.reshape(logs, call.out_shape.dims())
    return s.p.mul(s.answer, shaped)


# ================================================================================================ the statements
def fn_matrix_laws_state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula (module note); -1: no rule for these arguments."""
    var parts = rule_cut(call.name, ord("."))
    var law = parts[1].copy()
    var what = parts[2].copy()
    if law == "qmc":
        return _spread_of_points(call, s, what)
    if law == "normal_inverse_gamma":
        return _normal_inverse_gamma(call, s, what)
    if law == "vonmises_fisher":
        return _directional(call, s, what)
    if call.output != 0:
        return -1
    if law == "multivariate_normal" or law == "multivariate_t":
        return _elliptical(call, s, law == "multivariate_t", what)
    if law == "matrix_normal" or law == "matrix_t":
        return _matrix_variate(call, s, law == "matrix_t", what)
    if law == "wishart" or law == "invwishart":
        return _scatter(call, s, law == "invwishart", what)
    if law == "dirichlet":
        return _dirichlet(call, s, what)
    return _counts(call, s, law == "multinomial", what)


def _elliptical(call: RuleCall, mut s: RuleStatement, student: Bool, what: String) raises -> Int:
    var cov = s.arg(String("shape") if student else String("cov"))
    var mean = s.arg(String("loc") if student else String("mean"))
    if call.truth("allow_singular", False) or (cov >= 0 and s.p.rank(cov) > 2):
        return -1
    var x = s.arg(String("x"))
    var d = 1
    if cov >= 0 and s.p.shapes[cov].count() > 1:
        d = _size_of(s, cov)
    elif mean >= 0 and s.p.shapes[mean].count() > 1:
        d = s.p.shapes[mean].count()
    elif x >= 0 and s.p.rank(x) >= 2:
        d = s.p.dim(x, -1)
    if cov < 0:
        cov = s.constant(call.real("shape" if student else "cov", 1.0))
    var full = _matrix(s, cov, d)
    if full < 0:
        return -1
    if what == "entropy":
        return _beside(s, s.p.scale(_log_volume(s, full), Float32(0.5)))
    if x < 0 or s.p.shapes[x].count() % d != 0:
        return -1
    if mean < 0:
        mean = s.constant(call.real("loc" if student else "mean", 0.0))
    var m = s.p.shapes[x].count() // d
    var line = s.p.reshape(mean, [1, s.p.shapes[mean].count()])
    var apart = s.p.sub(s.p.reshape(x, [m, d]), line)
    if what == "cdf":
        if (s.wants(String("shape") if student else String("cov")) or s.arg(String("lower_limit")) >= 0
                or d > _MOST_COORDINATES):
            return -1
        var degrees = call.real("df", 1.0) if student else 0.0
        return _box(s, apart, full, m, d, degrees if degrees - degrees == 0.0 else 0.0)
    var inverse = _inverse(s, full)
    var distance = _last_sum(s, s.p.mul(s.p.matmul(apart, inverse), apart))
    var volume = _log_volume(s, full)
    var logs: Int
    var df = call.real("df", 1.0)
    if student and df - df == 0.0:
        logs = s.formula(String("-0.5*(f+d)*log1p(q/f)-0.5*v"), [String("q"), String("v"), String("f"), String("d")],
                         [distance, volume, s.constant(df), s.constant(Float64(d))])
    else:
        logs = s.formula(String("-0.5*(q+v)"), [String("q"), String("v")], [distance, volume])
    return _as_density(call, s, logs)


def _box(mut s: RuleStatement, apart: Int, cov: Int, m: Int, d: Int, df: Float64) raises -> Int:
    """The normal cdf (`df` 0), or Student's with `df` degrees of freedom, at the points `apart` (m, d) from the mean, as the numbers
    it is and its derivative in each coordinate."""
    var slopes = List[Int]()
    for i in range(d):  # small-loop(the coordinates: at most _MOST_COORDINATES)
        var own = s.p.narrow(apart, 1, i, 1)
        var spread = s.p.reshape(s.p.narrow(s.p.narrow(cov, 0, i, 1), 1, i, 1), [1, 1])
        var slope: Int
        if df > 0.0:
            slope = s.formula(String("exp(lgamma(0.5*(f+1))-lgamma(0.5*f)-0.5*log(3.141592653589793*f*v)-0.5*(f+1)*log1p(x*x/(f*v)))"),
                              [String("x"), String("v"), String("f")], [own, spread, s.constant(df)])
        else:
            slope = s.formula(String("0.3989422804014327*exp(-0.5*x*x/v)/sqrt(v)"), [String("x"), String("v")], [own, spread])
        if d > 1:
            # the other coordinates given this one: a normal law of d - 1; a Student's of df + 1 degrees, whose scale has the factor
            # (df + x_i^2 / S_ii) / (df + 1): the points are divided by its root
            var column = _without(s, s.p.narrow(cov, 1, i, 1), 0, i, d)
            var rest = _without(s, _without(s, cov, 0, i, d), 1, i, d)
            var given = s.p.div(column, spread)
            var lost = s.p.matmul(given, s.p.transpose(column))
            var left = s.p.sub(rest, lost)
            var moved = s.p.matmul(own, s.p.transpose(given))
            var at = s.p.sub(_without(s, apart, 1, i, d), moved)
            var law = String("stats.multivariate_normal.cdf")
            var members = String("\"x\": {\"@input\": 0}, \"cov\": {\"@input\": 1}")
            if df > 0.0:
                law = String("stats.multivariate_t.cdf")
                members = String("\"x\": {\"@input\": 0}, \"shape\": {\"@input\": 1}, \"df\": ") + String(df + 1.0)
                at = s.formula(String("a*sqrt((f+1)/(f+x*x/v))"), [String("a"), String("x"), String("v"), String("f")],
                               [at, own, spread, s.constant(df)])
            var others = s.p.call(law, [at, left], members, [m])
            slope = s.p.mul(slope, s.p.reshape(others, [m, 1]))
        slopes.append(slope)
    var by_point = s.p.join(slopes, 1)
    var steps = s.p.mul(s.p.sub(apart, s.hold(apart)), s.hold(by_point))
    var total = _last_sum(s, steps)
    return s.p.add(s.p.reshape(s.answer, [m, 1]), total)


def _without(mut s: RuleStatement, v: Int, axis: Int, i: Int, d: Int) raises -> Int:
    """v without place i of `axis`, of extent d."""
    if i == 0:
        return s.p.narrow(v, axis, 1, d - 1)
    var first = s.p.narrow(v, axis, 0, i)
    if i == d - 1:
        return first
    var last = s.p.narrow(v, axis, i + 1, d - 1 - i)
    return s.p.join([first, last], axis)


def _matrix_variate(call: RuleCall, mut s: RuleStatement, student: Bool, what: String) raises -> Int:
    var row_word = String("row_spread") if student else String("rowcov")
    var column_word = String("col_spread") if student else String("colcov")
    var u = s.number_or(call, row_word, 1.0)
    var v = s.number_or(call, column_word, 1.0)
    var x = s.arg(String("X"))
    var n = _size_of(s, u)
    var p = _size_of(s, v)
    if what != "entropy":
        if x < 0 or s.p.rank(x) < 2:
            return -1
        n = s.p.dim(x, -2)
        p = s.p.dim(x, -1)
    u = _matrix(s, u, n)
    v = _matrix(s, v, p)
    if u < 0 or v < 0:
        return -1
    var volumes = s.p.add(s.p.scale(_log_volume(s, u), Float32(0.5 * Float64(p))),
                          s.p.scale(_log_volume(s, v), Float32(0.5 * Float64(n))))
    if what == "entropy":
        return volumes
    var mean = s.arg(String("mean"))
    if mean >= 0:
        if s.p.rank(mean) != 2:
            return -1
        x = s.p.sub(x, mean)
    # U^-1 D V^-1
    var turned = s.p.matmul(s.p.matmul(_inverse(s, u), x), _inverse(s, v))
    var logs: Int
    if student:
        var df = call.real("df", 1.0)
        var product = s.p.matmul(turned, s.p.transpose(x))
        var inside = s.p.add(product, s.p.pattern(n, RULE_EQ))
        logs = s.p.scale(_log_volume(s, inside), Float32(-0.5 * (df + Float64(n + p) - 1.0)))
    else:
        var each = s.p.mul(turned, x)
        var dims = s.p.lead(each, 2)
        dims.append(n * p)
        logs = s.p.scale(_last_sum(s, s.p.reshape(each, dims)), Float32(-0.5))
    return _as_density(call, s, s.p.sub(logs, volumes))


def _scatter(call: RuleCall, mut s: RuleStatement, inverted: Bool, what: String) raises -> Int:
    var scale = s.arg(String("scale"))
    var df = 0.0
    if scale < 0 or not stated_number(call, String("df"), df) or s.p.rank(scale) > 2:
        return -1
    var d = _size_of(s, scale)
    var size = Float64(d)
    var full = _matrix(s, scale, d)
    if full < 0:
        return -1
    if what == "mean":
        return s.p.scale(full, Float32(1.0 / (df - size - 1.0) if inverted else df))
    if what == "mode":
        return s.p.scale(full, Float32(1.0 / (df + size + 1.0) if inverted else df - size - 1.0))
    if what == "entropy":
        return s.p.scale(_log_volume(s, full), Float32(0.5 * (size + 1.0)))
    if what == "var":
        # df (S_ij^2 + S_ii S_jj); the inverse law's weighs the two
        var unit = s.p.pattern(d, RULE_EQ)
        var own = _last_sum(s, s.p.mul(full, unit))
        var pairs = s.p.matmul(own, s.p.transpose(own))
        var squares = s.p.mul(full, full)
        if not inverted:
            return s.p.scale(s.p.add(squares, pairs), Float32(df))
        var under = (df - size) * (df - size - 1.0) * (df - size - 1.0) * (df - size - 3.0)
        return s.p.add(s.p.scale(squares, Float32((df - size + 1.0) / under)), s.p.scale(pairs, Float32((df - size - 1.0) / under)))
    # the points: the first two axes hold a matrix, a third counts them
    var x = s.arg(String("x"))
    if x < 0:
        return -1
    var rank = s.p.rank(x)
    var points: Int
    if rank == 3:
        points = s.p.permute(x, [2, 0, 1])
    elif rank <= 1 and d == 1:
        points = s.p.reshape(x, [s.p.shapes[x].count(), 1, 1])
    else:
        points = _matrix(s, x, d)
        if points < 0:
            return -1
        points = s.p.reshape(points, [1, d, d])
    if s.p.dim(points, 1) != d or s.p.dim(points, 2) != d:
        return -1
    var own = _log_volume(s, points)
    var volume = s.p.reshape(_log_volume(s, full), [1, 1])
    var one = s.p.reshape(full, [1, d, d])
    var logs: Int
    if inverted:
        var trace = _traced(s, one, _inverse(s, points))
        logs = s.p.sub(s.p.sub(s.p.scale(volume, Float32(df)), s.p.scale(own, Float32(df + size + 1.0))), trace)
    else:
        var trace = _traced(s, s.p.reshape(_inverse(s, full), [1, d, d]), points)
        logs = s.p.sub(s.p.sub(s.p.scale(own, Float32(df - size - 1.0)), s.p.scale(volume, Float32(df))), trace)
    return _as_density(call, s, s.p.scale(logs, Float32(0.5)))


def _shares(mut s: RuleStatement, alpha: Int, mut total: Int) raises -> Int:
    """alpha over its sum along the last axis; `total` that sum."""
    total = _last_sum(s, alpha)
    return s.p.div(alpha, total)


def _covariance_of(mut s: RuleStatement, share: Int, factor: Int) raises -> Int:
    """factor (diag(share) - share share'), share (..., k), factor (..., 1)."""
    var k = s.p.dim(share, -1)
    var tall = s.p.dims(share)
    tall.append(1)
    var column = s.p.reshape(share, tall)
    var wide = s.p.lead(share, 1)
    wide.append(1)
    wide.append(k)
    var row = s.p.reshape(share, wide)
    var unit = s.p.pattern(k, RULE_EQ)
    var difference = s.p.sub(s.p.mul(column, unit), s.p.matmul(column, row))
    var by = s.p.dims(factor)
    by.append(1)
    return s.p.mul(difference, s.p.reshape(factor, by))


def _dirichlet(call: RuleCall, mut s: RuleStatement, what: String) raises -> Int:
    var alpha = s.arg(String("alpha"))
    if alpha < 0 or s.p.rank(alpha) != 1:
        return -1
    var k = s.p.dim(alpha, 0)
    var total = -1
    var share = _shares(s, alpha, total)
    if what == "mean":
        return share
    if what == "var":
        return s.formula(String("m*(1-m)/(t+1)"), [String("m"), String("t")], [share, total])
    if what == "cov":
        return _covariance_of(s, share, s.formula(String("1/(t+1)"), [String("t")], [total]))
    var each = s.formula(String("lgamma(a)"), [String("a")], [alpha])
    var volume = s.p.sub(_last_sum(s, each), s.formula(String("lgamma(t)"), [String("t")], [total]))
    if what == "entropy":
        var rest = _last_sum(s, s.formula(String("(a-1)*digamma(a)"), [String("a")], [alpha]))
        var whole = s.formula(String("(t-k)*digamma(t)"), [String("t"), String("k")], [total, s.constant(Float64(k))])
        return s.p.sub(s.p.add(volume, whole), rest)
    var x = s.arg(String("x"))
    if x < 0 or s.p.rank(x) < 1 or (s.p.dim(x, 0) != k and s.p.dim(x, 0) != k - 1):
        return -1
    var given = s.p.dim(x, 0)
    var rows = s.p.transpose(s.p.reshape(x, [given, s.p.shapes[x].count() // given]))
    if given == k - 1:
        # the component that is left out: 1 less the others
        var others = _last_sum(s, rows)
        rows = s.p.join([rows, s.p.sub(s.p.number(others, Float32(1)), others)], 1)
    var logs = s.formula(String("where(eq(a,1),0*x,(a-1)*log(x))"), [String("a"), String("x")], [alpha, rows])
    if s.wants(String("alpha")):
        logs = s.formula(String("(a-1)*log(x)"), [String("a"), String("x")], [alpha, rows])
    var y = s.p.sub(_last_sum(s, logs), volume)
    return _as_density(call, s, y)


def _counts(call: RuleCall, mut s: RuleStatement, plain: Bool, what: String) raises -> Int:
    """The multinomial law (`plain`: probabilities p) and the Dirichlet multinomial one (concentrations alpha)."""
    var law = s.arg(String("p") if plain else String("alpha"))
    if law < 0 or s.p.rank(law) < 1 or s.wants(String("x")) or s.wants(String("n")):
        return -1
    var n = s.number_or(call, String("n"), 0.0)
    var trials = s.p.dims(n)
    if s.p.shapes[n].count() == 1:
        trials = List[Int]()
    trials.append(1)
    var by = s.p.reshape(n, trials)  # (..., 1), beside the outcomes' axis
    var total = -1
    var share = law
    if not plain:
        share = _shares(s, law, total)
    if what == "mean":
        return s.p.mul(share, by)
    if what == "cov" or what == "var":
        var factor = by
        if not plain:
            factor = s.formula(String("n*(n+t)/(1+t)"), [String("n"), String("t")], [by, total])
        if what == "cov":
            return _covariance_of(s, share, factor)
        return s.formula(String("m*(1-m)*f"), [String("m"), String("f")], [share, factor])
    if what == "entropy":
        # -n sum p log p + the mean of sum log x!, each count a binomial one
        var number = 0.0
        if not stated_number(call, String("n"), number) or number < 0.0 or number > 4096.0:
            return -1
        var count = Int(number) + 1
        var places = _counting(s.p, count)
        var tall = s.p.dims(law)
        tall.append(1)
        var wide = s.p.dims(law)
        wide.append(count)
        var masses = s.call(String("stats.binom.pmf"), [String("k"), String("n"), String("p")],
                            [places, s.constant(number), s.p.reshape(law, tall)], wide)
        var logs = s.formula(String("lgamma(k+1)"), [String("k")], [places])
        var mixed = _last_sum(s, s.p.mul(masses, logs))
        var single = s.p.reshape(mixed, s.p.dims(law))
        var own = s.formula(String("-n*p*log(p)"), [String("n"), String("p")], [s.constant(number), law])
        return _last_sum(s, s.p.add(single, own))
    var x = s.arg(String("x"))
    if x < 0:
        return -1
    if plain:
        return _as_density(call, s, _last_sum(s, s.formula(String("where(eq(x,0),0,x*log(p))"), [String("x"), String("p")], [x, law])))
    var each = _last_sum(s, s.formula(String("lgamma(x+a)-lgamma(a)"), [String("x"), String("a")], [x, law]))
    var whole = s.formula(String("lgamma(t)-lgamma(n+t)"), [String("t"), String("n")], [total, by])
    return _as_density(call, s, s.p.add(each, whole))


def _normal_inverse_gamma(call: RuleCall, mut s: RuleStatement, what: String) raises -> Int:
    var mu = s.number_or(call, String("mu"), 0.0)
    var lam = s.number_or(call, String("lmbda"), 1.0)
    var a = s.number_or(call, String("a"), 1.0)
    var b = s.number_or(call, String("b"), 1.0)
    var names: List[String] = [String("m"), String("l"), String("a"), String("b")]
    var values: List[Int] = [mu, lam, a, b]
    var y: Int
    if what == "mean" or what == "var":
        if call.output > 1:
            return -1
        if what == "mean":
            y = mu if call.output == 0 else s.formula(String("b/(a-1)"), names, values)
        else:
            y = s.formula(String("b/((a-1)*l)") if call.output == 0 else String("b*b/((a-1)*(a-1)*(a-2))"), names, values)
        y = s.p.add(y, s.p.full(call.out_shape.dims(), Float32(0)))
        return _beside(s, y) if s.p.rank(y) > 0 else _beside(s, s.p.line(y))
    var x = s.number_or(call, String("x"), 0.0)
    var s2 = s.number_or(call, String("s2"), 1.0)
    names.append(String("x"))
    names.append(String("v"))
    values.append(x)
    values.append(s2)
    var logs = s.formula(String("0.5*log(l)+a*log(b)-lgamma(a)-(a+1.5)*log(v)-(b+0.5*l*(x-m)*(x-m))/v"), names, values)
    if s.p.shapes[logs].count() != call.out_shape.count():
        logs = s.p.add(logs, s.p.full(call.out_shape.dims(), Float32(0)))
    return _as_density(call, s, logs)


def _directional(call: RuleCall, mut s: RuleStatement, what: String) raises -> Int:
    if what == "fit":
        var x = s.arg(String("x"))
        if x < 0 or s.p.rank(x) != 2 or call.output > 1:
            return -1
        var d = s.p.dim(x, 1)
        var middle = s.mean(x, [0])
        var length = s.p.sqrt(_last_sum(s, s.p.mul(middle, middle)))
        if call.output == 0:
            return s.p.div(middle, length)
        var kappa = s.p.reshape(s.answer, [1, 1])
        var slope = s.formula(String("1/(1-r*r-(d-1)*r/k)"), [String("r"), String("k"), String("d")],
                              [length, kappa, s.constant(Float64(d))])
        return s.along(kappa, length, slope)
    if call.output != 0:
        return -1
    var mu = s.arg(String("mu"))
    if mu < 0:
        return -1
    if what == "entropy":
        return _beside(s, s.p.line(s.answer))  # (the same in every direction)
    var x = s.arg(String("x"))
    if x < 0 or s.p.rank(x) < 1:
        return -1
    var cosine = _last_sum(s, s.p.mul(x, s.p.line(mu)))
    return _as_density(call, s, s.p.scale(cosine, Float32(call.real("kappa", 1.0))))


# ------------------------------------------------------------------------------------------------ points in the unit cube
def _product(mut s: RuleStatement, v: Int) raises -> Int:
    """The product of the positive numbers v over the last axis, kept with length 1."""
    return s.exp(_last_sum(s, s.log(v)))


def _spread_of_points(call: RuleCall, mut s: RuleStatement, what: String) raises -> Int:
    var x = s.arg(String("sample"))
    if x < 0 or s.p.rank(x) != 2 or call.output != 0:
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    if what == "scale":
        var low = s.number_or(call, String("l_bounds"), 0.0)
        var high = s.number_or(call, String("u_bounds"), 1.0)
        var text = String("(x-l)/(u-l)") if call.truth("reverse", False) else String("x*(u-l)+l")
        return s.formula(text, [String("x"), String("l"), String("u")], [x, low, high])
    if n > _MOST_POINTS:
        return -1
    if what == "update_discrepancy":
        var new = s.arg(String("x_new"))
        if new < 0:
            return -1
        var at = s.p.reshape(new, [1, d])
        var many = Float64(n + 1)
        var alone = s.formula(String("A=abs(x-0.5);1+0.5*A-0.5*A*A"), [String("x")], [at])
        var twice = s.formula(String("1+abs(x-0.5)"), [String("x")], [at])
        var pairs = s.formula(String("1+0.5*(abs(x-0.5)+abs(y-0.5)-abs(x-y))"), [String("x"), String("y")], [at, x])
        var first = s.p.scale(s.p.line(_product(s, alone)), Float32(-2.0 / many))
        var second = s.p.scale(s.total(_product(s, pairs)), Float32(2.0 / (many * many)))
        var third = s.p.scale(s.p.line(_product(s, twice)), Float32(1.0 / (many * many)))
        return s.p.add(s.p.add(first, second), third)
    var tall = s.p.reshape(x, [n, 1, d])
    var wide = s.p.reshape(x, [1, n, d])
    if what == "geometric_discrepancy":
        if call.text("method", String("mindist")) != "mindist" or call.text("metric", String("euclidean")) != "euclidean":
            return -1
        # the least distance of two points that differ
        var apart = s.p.sub(tall, wide)
        var squares = s.p.reshape(_last_sum(s, s.p.mul(apart, apart)), [n, n])
        var none = s.p.number(squares, Float32(0))
        var differ = s.p.compare(RULE_GT, squares, none)
        var turned = s.p.pick(differ, s.p.scale(squares, Float32(-1)), s.p.number(squares, Float32(-3.4028234e38)))
        var least = s.p.scale(s.p.largest(s.p.line(turned), [0]), Float32(-1))
        return s.p.sqrt(least)
    var how = call.text("method", String("CD"))
    var many = Float64(n + 1) if call.truth("iterative", False) else Float64(n)
    var single = String("")
    var double: String
    if how == "CD":
        single = String("A=abs(x-0.5);1+0.5*A-0.5*A*A")
        double = String("1+0.5*(abs(x-0.5)+abs(y-0.5)-abs(x-y))")
    elif how == "WD":
        double = String("A=abs(x-y);1.5-A+A*A")
    elif how == "MD":
        single = String("A=abs(x-0.5);1.6666666666666667-0.25*A-0.25*A*A")
        double = String("A=abs(x-y);1.875-0.25*abs(x-0.5)-0.25*abs(y-0.5)-0.75*A+0.5*A*A")
    elif how == "L2-star":
        single = String("1-x*x")
        double = String("1-where(gt(x,y),x,where(gt(y,x),y,0.5*(x+y)))")
    else:
        return -1
    var both = _product(s, s.formula(double, [String("x"), String("y")], [tall, wide]))
    var y = s.p.scale(s.total(both), Float32(1.0 / (many * many)))
    if single.byte_length() > 0:
        var alone = s.total(_product(s, s.formula(single, [String("x")], [x])))
        var factor = -2.0 / many
        if how == "L2-star":
            for _ in range(d):  # small-loop(the coordinates: the power of 1/2 of the star discrepancy's second term)
                factor *= 0.5
        y = s.p.add(y, s.p.scale(alone, Float32(factor)))
    if how != "L2-star":
        return y
    # the root of the mean square: its answer is known, half the square's derivative over it
    return s.p.div(y, s.p.scale(s.hold(s.p.line(s.answer)), Float32(2)))
