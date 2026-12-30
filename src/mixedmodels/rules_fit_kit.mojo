# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE MIXED MODELS' STATEMENTS ARE WRITTEN WITH (lane w1120b, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part
(f.c)): the words the frame of mixedmodels/rules_fit.mojo and the three classes' statements share (rules_fit_gee.mojo,
rules_fit_lmm.mojo, rules_fit_glmm.mojo), here so that a class's module imports them without importing the frame that
calls it.

  MixedRows       the rows of one fit as a statement reads them: the responses (the value a gradient is taken in), the
                  design, the random design, which rows are of one group, and which equations the fit solved
  MixedMade       what a class states: its estimating equations' values at the fitted numbers, the Jacobian of those
                  equations as the ENGINE answers it, the engine's own value of the equations, the unit a Newton
                  decrement is measured in, and the answer
  mixed_factor, mixed_forward, mixed_back
                  the Cholesky factor of a small symmetric positive definite matrix whose CELLS are values (one a group,
                  carried by each of the group's rows, or one number), and its two triangular solves, written cell by
                  cell in session operations: sums, products, quotients, roots. Every step is a form the deriver of
                  autograd/function_rule_state.mojo has the adjoint of AND can differentiate again, which a called
                  factorization is not; the matrices here are q x q or p x p, a few cells
  mixed_mean, mixed_spread
                  the canonical links' mean and the root of the variance function, by the family's code

A GROUP'S SUM WITHOUT A GROUP AXIS. `same` is (n, n), 1.0 where two rows are of one group; `same @ v` is, at each row,
the sum of v over that row's group. A quantity of a group is carried by each of its rows, and a sum over the groups is
the sum over the rows of the quantity over the group's size. No value of a statement has the groups as an axis, so a
statement needs no group count, and unequal groups need no padding.

CARE: everything here runs when a rule is bound, once per node and set of shapes. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleCall, rule_mark, RULE_EPS, RULE_EQ, RULE_LT, RULE_NE
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting
from autograd.member_rules_series_kit import series_scaled

#: mixedmodels/common.mojo MM_FAMILY_*, restated (a rule's module compiles nothing of the fit)
comptime MIXED_GAUSSIAN = 0
comptime MIXED_BINOMIAL = 1
comptime MIXED_POISSON = 2
#: mixedmodels/gee.mojo MM_COV_*, restated
comptime MIXED_INDEPENDENCE = 0
comptime MIXED_EXCHANGEABLE = 1
comptime MIXED_AR1 = 2
#: the whole numbers of the attribute spec_codes_ (mixedmodels/mixedmodels_member.mojo `_fit_rows`): the family, the
#: working correlation, REML, what the plain equations do not state, the dependence estimator's ddof
comptime MIXED_CODES = 5
comptime MIXED_CODE_FAMILY = 0
comptime MIXED_CODE_COV = 1
comptime MIXED_CODE_REML = 2
comptime MIXED_CODE_OTHER = 3
comptime MIXED_CODE_DDOF = 4
#: the rule's parameter that holds them (autograd/member_rule_marks.mojo `member_whole_values`)
comptime MIXED_CODES_MARK = "#whole spec_codes_"


struct MixedRows(Copyable, Movable):
    """The rows of one fit as a statement reads them. `y` (n, 1): the responses, the value a gradient is taken in.
    `x` (n, p): the design. `z` (n, q): the random design (-1 for GEE). `same` (n, n): 1.0 where two rows are of one
    group. `sizes` (n, 1): the size of each row's group. `codes` (1, n): each row's group, its place among the sorted
    labels (read by an answer that has the groups as an axis: random_effects). `family`, `cov`, `reml`, `ddof`: the
    fit's own record of which equations it solved (the attribute spec_codes_)."""
    var n: Int
    var p: Int
    var q: Int
    var y: Int
    var x: Int
    var z: Int
    var same: Int
    var sizes: Int
    var codes: Int
    var family: Int
    var cov: Int
    var reml: Bool
    var ddof: Int

    def __init__(out self):
        self.n = 0
        self.p = 0
        self.q = 0
        self.y = -1
        self.x = -1
        self.z = -1
        self.same = -1
        self.sizes = -1
        self.codes = -1
        self.family = MIXED_GAUSSIAN
        self.cov = MIXED_INDEPENDENCE
        self.reml = False
        self.ddof = 0


struct MixedMade(Copyable, Movable):
    """One class's statement. `score` (1, K): the estimating equations' values at the fitted numbers, a function of
    them and of the responses. `system` (K, K): the Jacobian of those equations in the fitted numbers, as the engine
    answers it (no value of the statement). `told` (1, K), -1 where the engine answers none in these coordinates: the
    engine's own value of the equations. `unit` (1, 1): what a Newton decrement of the equations is measured in.
    `answer`: the method's or the attribute's own value, any shape of the answer's count; -1: no rule for it."""
    var score: Int
    var system: Int
    var told: Int
    var unit: Int
    var answer: Int

    def __init__(out self):
        self.score = -1
        self.system = -1
        self.told = -1
        self.unit = -1
        self.answer = -1


def mixed_effects(words: Int) -> Int:
    """q of q (q + 1) / 2 = `words`, the words of a lower triangle; -1 where no q has that many."""
    var q = 0
    while (q * (q + 1)) // 2 < words:  # small-loop(at most a few steps)
        q += 1
    return q if (q * (q + 1)) // 2 == words and q > 0 else -1


def mixed_sum(mut s: RuleStatement, v: Int) raises -> Int:
    """The sum of every element of `v`, (1, 1)."""
    return s.p.reshape(s.total(v), [1, 1])


def mixed_mean(mut s: RuleStatement, eta: Int, family: Int) raises -> Int:
    """The canonical link's mean of the linear predictor `eta`: itself (Gaussian), 1 / (1 + exp(-eta)) (binomial),
    exp(eta) (Poisson)."""
    if family == MIXED_BINOMIAL:
        var one = s.p.number(eta, Float32(1))
        var turned = s.p.scale(eta, Float32(-1))
        var grown = s.exp(turned)
        var under = s.p.add(one, grown)
        return s.p.div(one, under)
    if family == MIXED_POISSON:
        return s.exp(eta)
    return eta


def mixed_variance(mut s: RuleStatement, mu: Int, family: Int) raises -> Int:
    """The variance function at the mean `mu`: mu (1 - mu) (binomial), mu (Poisson); -1 for the Gaussian family, whose
    variance function is 1."""
    if family == MIXED_BINOMIAL:
        var one = s.p.number(mu, Float32(1))
        var rest = s.p.sub(one, mu)
        return s.p.mul(mu, rest)
    if family == MIXED_POISSON:
        return mu
    return -1


def mixed_spread(mut s: RuleStatement, mu: Int, family: Int) raises -> Int:
    """The root of the variance function at `mu`; -1 for the Gaussian family (1 everywhere)."""
    var variance = mixed_variance(s, mu, family)
    return s.p.sqrt(variance) if variance >= 0 else -1


def mixed_factor(mut s: RuleStatement, cells: List[Int], size: Int) raises -> List[Int]:
    """The lower Cholesky factor C of the symmetric positive definite matrix whose cell (a, b), b <= a, is the value
    cells[a size + b] (the cells above the diagonal are not read): C's cells the same way, -1 above the diagonal. The
    values broadcast against each other (a column a group's rows carry, or one number). Row by row, each sum ascending:
    C_ab = (M_ab - sum_{c < b} C_ac C_bc) / C_bb, C_aa = sqrt(M_aa - sum_{c < a} C_ac^2)."""
    var factor = List[Int](length=size * size, fill=-1)
    for a in range(size):  # small-loop(the matrix's rows: a few)
        for b in range(a + 1):  # small-loop(the cells of a row up to its diagonal)
            var left = cells[a * size + b]
            for c in range(b):  # small-loop(the cells before it)
                var product = s.p.mul(factor[a * size + c], factor[b * size + c])
                left = s.p.sub(left, product)
            if a == b:
                factor[a * size + b] = s.p.sqrt(left)
            else:
                factor[a * size + b] = s.p.div(left, factor[b * size + b])
    return factor^


def mixed_logdet(mut s: RuleStatement, factor: List[Int], size: Int) raises -> Int:
    """log |C C'| = 2 sum_a log C_aa, of the factor `mixed_factor` made."""
    var total = -1
    for a in range(size):  # small-loop(the diagonal)
        var logged = s.log(factor[a * size + a])
        total = logged if total < 0 else s.p.add(total, logged)
    return s.p.scale(total, Float32(2))


def mixed_forward(mut s: RuleStatement, factor: List[Int], right: List[Int], size: Int) raises -> List[Int]:
    """v of C v = `right` (one value a row of the system): v_a = (right_a - sum_{c < a} C_ac v_c) / C_aa."""
    var found = List[Int]()
    for a in range(size):  # small-loop(the system's rows)
        var left = right[a]
        for c in range(a):  # small-loop(the rows before it)
            var product = s.p.mul(factor[a * size + c], found[c])
            left = s.p.sub(left, product)
        found.append(s.p.div(left, factor[a * size + a]))
    return found^


def mixed_back(mut s: RuleStatement, factor: List[Int], right: List[Int], size: Int) raises -> List[Int]:
    """u of C' u = `right`: u_a = (right_a - sum_{c > a} C_ca u_c) / C_aa, the last row first."""
    var found = List[Int](length=size, fill=-1)
    for back in range(size):  # small-loop(the system's rows, the last first)
        var a = size - 1 - back
        var left = right[a]
        for c in range(a + 1, size):  # small-loop(the rows after it)
            var product = s.p.mul(factor[c * size + a], found[c])
            left = s.p.sub(left, product)
        found[a] = s.p.div(left, factor[a * size + a])
    return found^


def mixed_by_group(mut s: RuleStatement, rows: MixedRows, columns: List[Int], groups: Int) raises -> Int:
    """(groups, len(columns)): the quantities `columns`, each (n, 1) and carried by every row of a group, with the groups
    as an axis, in the order of their sorted labels: row i is the mean over group i's rows of what they carry (they
    carry one number, so the mean is that number, and it moves with every row of the group alike)."""
    var counted = _counting(s.p, groups)
    var places = s.p.reshape(counted, [groups, 1])
    var member = s.p.compare(RULE_EQ, places, rows.codes)  # (groups, n)
    var found = List[Int]()
    for a in range(len(columns)):  # small-loop(the random effects of one group: a few)
        var shared = s.p.div(columns[a], rows.sizes)
        found.append(s.p.matmul(member, shared))            # (groups, 1)
    return s.p.join(found, 1)


def mixed_solvable(mut s: RuleStatement, matrix: Int, size: Int, words: String) raises -> Int:
    """`matrix` (size, size) as a solve may take it. In the backward's program: itself (the guard has passed it). In the
    guard's: zeros where it holds a value that is not finite, and the identity where it is then singular to float32 (its
    smallest singular value under `size` epsilon times its largest, or all of them 0), with that as a condition of the
    statement in `words`: so the refusal is the guard's words and never a factorization's error."""
    if s.side == 0:
        return matrix
    var none = s.p.number(matrix, Float32(0))
    var itself = s.p.sub(matrix, matrix)  # 0, and not a number for an infinity or a NaN
    var lost = s.p.compare(RULE_NE, itself, none)
    var held = s.p.pick(lost, none, matrix)
    var values = s.p.call(String("linalg.svdvals"), [held], rule_mark(String("a"), 0), [size])
    var largest = s.p.largest(values, [0])
    var least = s.p.scale(largest, RULE_EPS * Float32(size))
    var singular = s.p.compare(RULE_LT, values, least)
    var nothing = s.p.number(values, Float32(0))
    var empty = s.p.compare(RULE_EQ, values, nothing)
    var worst_singular = s.p.worst(singular)
    var worst_empty = s.p.worst(empty)
    var worst_lost = s.p.worst(lost)
    var partly = s.p.add(worst_singular, worst_empty)
    var unsolved = s.p.add(partly, worst_lost)
    s.refuse(unsolved, words)
    var unit = s.p.pattern(size, RULE_EQ)
    var flag = s.p.reshape(unsolved, [1, 1])
    return s.p.pick(flag, unit, held)


def mixed_inverse(mut s: RuleStatement, matrix: Int, size: Int, words: String) raises -> Int:
    """The inverse of `matrix` (size, size), a number of the engine that no gradient passes: by its own scale (the kit's
    `series_scaled`: its rows and columns over the roots of its diagonal, so that parameters of different units do not
    decide whether float32 can solve it), one solve of the identity, and the scale taken out again. Refused in `words`
    where it cannot be solved (`mixed_solvable`)."""
    var root = -1
    var even = series_scaled(s, matrix, size, root)
    var safe = mixed_solvable(s, even, size, words)
    var unit = s.p.pattern(size, RULE_EQ)
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var solved = s.p.call(String("linalg.solve"), [safe, unit], members, [size, size])
    var by_rows = s.p.div(solved, root)
    var across = s.p.transpose(root)
    return s.p.div(by_rows, across)


def mixed_predicted(call: RuleCall, mut s: RuleStatement, rows: MixedRows, slopes: Int, own: Int) raises -> Int:
    """predict's answer from the fixed effects `slopes` (1, p) alone: the inverse link of exog @ slopes + offset +
    log(exposure), for the rows given, or, without an exog, for the model's own rows `own` (n, p; -1 where the frame
    read none). -1: no rule for these arguments."""
    var exog = s.arg(String("exog"))
    var design = exog if exog >= 0 else own
    if design < 0 or s.p.rank(design) != 2 or s.p.dim(design, 1) != rows.p:
        return -1
    var count = s.p.dim(design, 0)
    if call.out_shape.count() != count:
        return -1
    var column = s.p.transpose(slopes)
    var line = s.p.matmul(design, column)  # (count, 1)
    var offset = s.arg(String("offset"))
    if offset >= 0:
        if s.p.shapes[offset].count() != count:
            return -1
        line = s.p.add(line, s.p.reshape(offset, [count, 1]))
    var exposure = s.arg(String("exposure"))
    if exposure >= 0:
        if s.p.shapes[exposure].count() != count:
            return -1
        var logged = s.log(s.p.reshape(exposure, [count, 1]))
        line = s.p.add(line, logged)
    return mixed_mean(s, line, rows.family)
