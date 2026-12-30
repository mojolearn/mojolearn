# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COPULAS' RULE AND ITS ROWS (lane w899, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f), T-f2; beside the classes since lane
w1110e; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE INTERFACE): `rule_rows_copulas(operation, ask, made)`, as
autograd/member_family.mojo asks a family of classes. The form `copula`: the density of a copula, its logarithm or its distribution
function, on the library's own functions. G is the gradient of the answer, u one row of X, l = log c(u) (the density's own gradient is
c dl):

  Gaussian   z = N^-1(u): dl/du = -(R^-1 z - z) / phi(z)
  Student t  z = T^-1(u; v), q = z R^-1 z^T: dl/du = ((v + 1) z / (v + z^2) - (v + d) R^-1 z / (v + q)) / t(z; v)
  Clayton    b = sum u^-t - d + 1: dl/du = ((t d + 1) u^(-t - 1) / b - (1 + t) / u);  dC/du = C^(1 + t) u^(-t - 1)
  Gumbel     x = -log u, s = sum x^t, a = s^(1/t): dC/du = C a^(1 - t) x^(t - 1) / u, and with a_x = a x^(t - 1) / s
             dl/du = -(1 + (t - 1) / x - a_x - 2 (t - 1) x^(t - 1) / s - (t - 1) a_x / (a (a + t - 1))) / u
             (every power taken of x over the row's larger one)
  Frank      dC/du = h, and dl/du = 2 t h - t (`_frank_slope` says how h is taken at any t)
The parameters are the object's. A call that names others (`args`) is refused: its answer is not the one of the object's.

WHICH UNIT COMPILES IT: `random`, which holds the member family COPULA; the single library calls it from autograd/rule_rows.mojo.

CARE: built once per binding. A backward calls each function it needs once. State: none. Unsafe memory operations: none."""
from core.d64_words import dsqrt64  # the owned float64 sqrt: host numbers that enter the gradient's bits
from core.member_schema_types import SCHEMA_VALUE_TEXT
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark, RULE_GE, RULE_LE
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.member_rule_kit import member_kept, member_refuse, MR_EXP, MR_LOG
from autograd.rule_door import RuleAsk, RuleMade

comptime COPULA_LINES: StaticString = """
GaussianCopula.logpdf,GaussianCopula.pdf|copula||corr,#args|
StudentTCopula.logpdf,StudentTCopula.pdf|copula||corr,df,#args|
ClaytonCopula.logpdf,ClaytonCopula.pdf,ClaytonCopula.cdf,GumbelCopula.logpdf,GumbelCopula.pdf,GumbelCopula.cdf,FrankCopula.logpdf,FrankCopula.pdf,FrankCopula.cdf|copula||theta,#args|
"""

comptime _TWO_PI: Float64 = 6.283185307179586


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


def copula_rule(call: RuleCall, mut r: RuleBuild, x: Int, n: Int, d: Int) raises -> Bool:
    """The programs of a copula's density, its logarithm or its distribution function; False: none for these arguments."""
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
    if call.named("#args"):  # (known when the node is planned: autograd/member_family.mojo `member_line_params`)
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


struct CopulaRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 11 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return COPULA_LINES

    @staticmethod
    def map_rule(call: RuleCall, mut r: RuleBuild, columns: List[String], x: Int, state: Int, n: Int, d: Int,
                 c: Int) raises -> Bool:
        return columns[1] == "copula" and copula_rule(call, r, x, n, d)


def rule_rows_copulas(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the copulas' classes to one question of the rule door (module note)."""
    return member_rows_of[CopulaRules](operation, ask, made)
