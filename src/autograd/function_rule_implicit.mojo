# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IMPLICIT FUNCTION THEOREM, ONCE (lane w1376, 2026-12-31; AGENTS.md "No duplicates", "Where a body lives"): the steps every
derivative rule takes that differentiates THROUGH A SOLUTION and not through the iterations that found it. Part of the kit a rule
is written with (autograd/function_rule_kit.mojo, autograd/function_rule_state.mojo): it imports no family.

A solution z of a system in the data d:

    a root          F(z, d) = 0                   (an optimum is the root of its objective's gradient)
    a fixed point   z = T(z, d)                   (F = z - T)

moves with d as dz = -(dF/dz)^-1 dF/dd, so a gradient b of a loss in z is worth, in d,

    -(dF/dd)' u,        (dF/dz)' u = b                                                        (THE ONE SOLVE)

WHAT WAS WHERE (each family had stated parts of this for itself; their bodies are here, unchanged, and those copies are gone):
  autograd/member_rules_series_kit.mojo   series_hessian, series_clean, series_scaled, series_settled: the forecasters', the
                                          Gaussian processes' and the mixed models' (`implicit_hessian`, `implicit_clean`,
                                          `implicit_scaled`, `implicit_settled`)
  autograd/member_rule_kit.mojo           member_finite, member_refuse_unsettled: the linear models' fits' and the kernel machines'
                                          (`implicit_finite`, `implicit_refuse_unsettled`)
  glm/rules_implicit_fit.mojo             the solve of its two rules, written out twice (`implicit_solve`)
  ot/rules_ot.mojo                        `_through_fixed_point`'s repetition and its test (`implicit_fixed_point`)
The test whether a system can be solved in float32 stood twice, in series_settled and in member_refuse_unsettled, word for
word: `implicit_unsolved`.

THE STEPS, and which form of a rule takes which:
  dF/dz         a rule that states its objective (a statement) has it from the deriver, a row a parameter: `implicit_hessian`.
                A rule that writes its system by hand (a design's F~' diag F~, a kernel's matrix) hands it in.
  the solve     DIRECT, of the system as a matrix: `implicit_solve`, the library's solve of two matrices, the one form the
                deriver has the adjoint of and can differentiate twice. Before it `implicit_scaled` measures each unknown by
                its own curvature. BY REPETITION, where dF/dz is only had as a product (a fixed point whose map is a solver
                of its own): u = b + (dT/dz)' u from u = b, `implicit_fixed_point`, which holds where the map contracts and
                says so where it did not settle.
  -(dF/dd)' u   the rule's own: a statement pulls u through its stated F (autograd/function_rule_state.mojo `along`,
                `rule_pull`); a hand rule writes the products.
  THE GUARD     the theorem holds at a solution with a system that can be solved. `implicit_clean` / `implicit_finite` take
                what is no number out before a factorization would raise on it; `implicit_unsolved` says whether float32 can
                solve the system; `implicit_settled` and `implicit_refuse_unsettled` put the conditions together for a rule
                of each form. A fit that did not reach its solution is refused in the rule's words, never differentiated.

WHO DOES NOT CALL IT, AND WHY (optimize/implicit_rule.mojo says the same of the host's side): a system with a structure is
solved by the structure, which is the family's own mathematics (an observation's corrections, stages in time, a cone
program's indefinite system), and the solvers of a saved program are recorded programs of their own
(optimize/rules_solvers.mojo). Those solve on the host or inside a kernel; this module is for rules that are programs of
session operations. A layer of a Sequential whose answer is a solution (autograd/nn_equilibrium.mojo, nn_quadratic.mojo) has a
backward of launches on the tape's buffers and no program: it says there, by the two signatures, why `implicit_solve` cannot be
its solve. optimize/rules_robust.mojo calls `implicit_scaled`, `implicit_unsolved` and `implicit_solve` for an optimum's x.

IDENTITY. Session operations and the library's own solve and singular values, in one order: the same bits on every column.
CARE: everything here runs when a rule is bound, once per node, output and set of shapes; the loops are over the free
parameters of a fit and the repetitions of an adjoint (a fixed count). Nothing runs per call or per element, and a call that
records no gradient reaches none of it. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleProgram, rule_mark, RULE_EPS, RULE_EQ, RULE_GT, RULE_LT, RULE_NE
from autograd.function_rule_state import RuleStatement, rule_pull

#: a Newton step may still lower the objective by this part of its own size (tsa/rules_series.mojo THE GUARD)
comptime _SHORT = Float32(1.0e-3)
#: the adjoint of a fixed point has settled where its last repetition moved it by less than this part of its largest number
comptime _SETTLED = Float32(0.001)


# ================================================================================================ what is no number
def implicit_finite(mut p: RuleProgram, v: Int, mut lost: Int) raises -> Int:
    """Value `v` with 0 where it holds an infinity or a NaN, and into `lost` the flag of those places (1.0 there): what a
    guard hands a factorization that raises on such a value, so that the refusal is the guard's words and never that
    error (audit w1100a). x - x is 0 for every finite x and a NaN for the others."""
    var none = p.number(v, Float32(0))
    var itself = p.sub(v, v)
    lost = p.compare(RULE_NE, itself, none)
    return p.pick(lost, none, v)


def implicit_clean(mut s: RuleStatement, v: Int, mut flags: List[Int]) raises -> Int:
    """`implicit_finite` of a statement's value, with one more flag for the places that held no number."""
    var lost = 0
    var held = implicit_finite(s.p, v, lost)
    flags.append(s.p.worst(lost))
    return held


# ================================================================================================ the system
def implicit_hessian(mut s: RuleStatement, slope: Int, free: Int, series: Int, k: Int, held: Int, keep: Int) raises -> Int:
    """dF/dz of a stated objective: H of every series as one block-diagonal matrix (series k, series k): row j of a series'
    block is the deriver's gradient of g_j in the free parameters (tsa/rules_series.mojo THE RULE). k passes of the deriver
    over the objective's nodes. `held`, `keep` (lane w1106h; -1 for a fit without bounds): `slope` is already 0 at a
    parameter the optimizer holds on a bound, so its row is; its column is taken out here and its diagonal is 1."""
    var one = s.p.full([series, 1], Float32(1))
    var by: List[Int] = [free]
    var rows = List[Int]()
    for j in range(k):  # small-loop(the free parameters)
        var part = s.p.narrow(slope, 1, j, 1)
        var row = rule_pull(s, part, one, by)[0]
        if row < 0:
            row = s.p.full([series, k], Float32(0))  # (g_j does not move with theta: a row of zeros, which the guard refuses)
        if keep >= 0:
            var free_columns = s.p.mul(row, keep)
            var on_bound = s.p.narrow(held, 1, j, 1)
            var unit = s.p.full([1, 1], Float32(1))
            var at_j = s.p.pad(unit, 1, j, k - 1 - j)
            var own = s.p.mul(on_bound, at_j)
            row = s.p.add(free_columns, own)
        rows.append(s.p.reshape(row, [series, 1, k]))
    var blocks = s.p.join(rows, 1)
    if series == 1:
        return s.p.reshape(blocks, [k, k])
    var spread = s.p.reshape(blocks, [series, k, 1, k])
    var unit = s.p.pattern(series, RULE_EQ)
    var same = s.p.reshape(unit, [series, 1, series, 1])
    var placed = s.p.mul(spread, same)
    return s.p.reshape(placed, [series * k, series * k])


def implicit_scaled(mut s: RuleStatement, system: Int, size: Int, mut root: Int) raises -> Int:
    """The matrix `system` (size, size) with its rows and columns divided by the roots `root` (size, 1) of its diagonal's
    sizes (1 where the diagonal is 0): H u = b is (H / (root root')) (root u) = b / root. The parameters of one fit are
    numbers of very different units (a coefficient, a variance of a series in the thousands), and whether float32 can
    solve their Hessian does not depend on those units once each is measured by its own curvature."""
    var unit = s.p.pattern(size, RULE_EQ)
    var cells = s.p.mul(system, unit)
    var summed = s.p.sum(cells, [1])
    var sizes = s.p.abs(summed)
    var none = s.p.number(sizes, Float32(0))
    var one = s.p.number(sizes, Float32(1))
    var empty = s.p.compare(RULE_EQ, sizes, none)
    var measured = s.p.pick(empty, one, sizes)
    root = s.p.sqrt(measured)
    var by_rows = s.p.div(system, root)
    var across = s.p.transpose(root)
    return s.p.div(by_rows, across)


def implicit_solve(mut p: RuleProgram, system: Int, right: Int, size: Int, columns: Int) raises -> Int:
    """THE ONE SOLVE: u (size, columns) of `system` u = `right`, by the library's solve of two matrices, written by
    `RuleProgram.call` itself: the form the deriver has the adjoint of and can differentiate twice
    (autograd/function_rule_state.mojo `_plain_solve`). A symmetric system is its own transpose; a rule whose system is
    not hands in the transpose."""
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    return p.call(String("linalg.solve"), [system, right], members, [size, columns])


def implicit_unsolved(mut p: RuleProgram, matrix: Int, size: Int, n: Int) raises -> Int:
    """One value, above 0 where float32 cannot solve `matrix` (size, size; finite): a singular value under the largest
    times float32's epsilon times max(n, size) (n: the observations the system was made of), or a matrix of zeros, whose
    largest value is 0 too. By the library's own singular values."""
    var values = p.call(String("linalg.svdvals"), [matrix], rule_mark(String("a"), 0), [size])
    var largest = p.largest(values, [0])
    var least = p.scale(largest, RULE_EPS * Float32(max(n, size)))
    var singular = p.compare(RULE_LT, values, least)
    var none = p.number(values, Float32(0))
    var empty = p.compare(RULE_EQ, values, none)  # (a matrix of zeros: its largest value is 0 too)
    var worst_singular = p.worst(singular)
    var worst_empty = p.worst(empty)
    return p.add(worst_singular, worst_empty)


# ================================================================================================ the guard
def implicit_settled(mut s: RuleStatement, system: Int, slope: Int, measure: Int, stop: Float32, room: Int, step: Float32,
                     series: Int, k: Int, n: Int, mut root: Int, mut flags: List[Int]) raises -> Int:
    """The guard's conditions on a fit whose objective is stated (tsa/rules_series.mojo THE GUARD) into `flags`, and the
    matrix its solves are given: the Hessian by its own scale (`implicit_scaled`, whose `root` it answers), or the identity
    where that cannot be solved. `measure`: what a drop of each series' objective is measured against, (series, 1); `stop`:
    the optimizer's tolerance; `room`: a narrower one by series, or -1; `step`: the step of an optimizer whose gradient is
    a forward difference, 0 for an exact one."""
    var size = series * k
    var held = implicit_clean(s, system, flags)
    var even = implicit_scaled(s, held, size, root)
    var unsolved = implicit_unsolved(s.p, even, size, n)
    flags.append(unsolved)
    var unit = s.p.pattern(size, RULE_EQ)
    var flag = s.p.reshape(unsolved, [1, 1])
    var safe = s.p.pick(flag, unit, even)
    # the Newton decrement of each series: g' H^-1 g, the slope by the same scale
    var column = s.p.reshape(slope, [size, 1])
    var finite = implicit_clean(s, column, flags)
    var right = s.p.div(finite, root)
    var moved = implicit_solve(s.p, safe, right, size, 1)
    var g_rows = s.p.reshape(right, [series, k])
    var step_rows = s.p.reshape(moved, [series, k])
    var product = s.p.mul(g_rows, step_rows)
    var drop = s.p.sum(product, [1])
    var falls = s.p.abs(drop)
    var against = s.p.abs(measure)
    var part = s.p.scale(against, _SHORT)
    var least = s.p.number(part, stop)
    if room >= 0:
        var narrower = s.p.compare(RULE_LT, room, least)
        least = s.p.pick(narrower, room, least)
    var allowed = s.p.add(part, least)
    if step > Float32(0):
        # lane w1106h: AN OPTIMIZER WHOSE GRADIENT IS A FORWARD DIFFERENCE of step `step` stops where that difference is
        # 0, which is half a step from the objective's own stationary point in every parameter, in the coordinates the
        # optimizer works in. A point d from the minimum has the decrement d' H d, at most |d|_max^2 times the sum of
        # |H|; d is taken as a whole step in the stated parameters (twice the half step: the map from the optimizer's
        # coordinates to them has slopes of the order of 1), so the bound is 4 (step / 2)^2 = step^2 times that sum
        var sizes = s.p.abs(held)
        var by_series = s.p.reshape(sizes, [series, k * series * k])
        var summed = s.p.sum(by_series, [1])
        var slack = s.p.scale(summed, step * step)
        allowed = s.p.add(allowed, slack)
    var short = s.p.compare(RULE_GT, falls, allowed)
    flags.append(s.p.worst(short))
    return safe


def implicit_refuse_unsettled(mut r: RuleBuild, unsettled: Int, whole: Int, a: Int, size: Int, m: Int, words: String) raises:
    """The guard's one value and its `words`, for a rule that writes its system by hand (glm/rules_implicit_fit.mojo,
    kernel_methods/rules_kernel_fits.mojo), from values of the guard's program: `unsettled` (1.0 where the condition does
    not hold), the condition itself `whole`, and the system `a`, (size, size), of `m` observations."""
    ref q = r.guard
    # (audit w1100a) a value that left float32's range (exp of a large eta in a log link's slope) makes the system or the
    # condition an infinity or a NaN: no comparison above holds for a NaN, and the library's svdvals raises on one. Such a
    # fit is refused in the guard's words: the places are found, and the factorization is given zeros there
    var lost_system = 0
    var held = implicit_finite(q, a, lost_system)
    var lost_point = 0
    _ = implicit_finite(q, whole, lost_point)
    var unsolved = implicit_unsolved(q, held, size, m)
    var worst_point = q.worst(unsettled)
    var worst_lost = q.worst(lost_system)
    var worst_left = q.worst(lost_point)
    var mostly = q.add(worst_point, unsolved)
    var nearly = q.add(mostly, worst_lost)
    var flagged = q.add(nearly, worst_left)
    r.refuse_if(flagged, words)


# ================================================================================================ a fixed point, by repetition
trait ImplicitStep:
    def turned(self, mut s: RuleStatement, each: Int) raises -> Int:
        """b + (dT/dz)' `each`, for the gradient b the step holds: one repetition of the adjoint of z = T(z, d), of values
        the statement holds (a repetition is no part of what the deriver differentiates)."""
        ...


def implicit_fixed_point[F: ImplicitStep](mut s: RuleStatement, step: F, given: Int, repetitions: Int,
                                          words: String) raises -> Int:
    """u of u = b + (dT/dz)' u, b = `given`, by `repetitions` repetitions from u = b (the Neumann series of
    (1 - (dT/dz)')^-1 b, which converges where the map contracts). The statement refuses in `words` where the last
    repetition still moved u by more than a thousandth of its largest number. Every value is held: the deriver reads u as
    a number of the point, and the rule moves what it states with it (`RuleStatement.along`)."""
    var each = s.hold(given)
    var change = each
    for _ in range(repetitions):  # small-loop(the repetitions of the adjoint: a fixed count of the rule's)
        var next = s.hold(step.turned(s, each))
        change = s.p.sub(next, each)
        each = next
    var most = s.p.worst(s.p.abs(each))
    var off = s.p.worst(s.p.abs(change))
    s.refuse(s.p.compare(RULE_GT, off, s.p.scale(most, _SETTLED)), words)
    return each
