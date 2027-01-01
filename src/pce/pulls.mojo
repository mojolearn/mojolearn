# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FROM THE NUMBERS OF A RECURRENCE BACK TO THE NUMBERS OF ITS LAW: the gradients of generate_expansion and generate_quadrature in the
distributions' own arrays (core/dist_law_words.mojo THE LAW), whose words what makes a distribution (stats.Normal, stats.Mixture, ..)
gives gradients in its parameters.

THE RULE OF GAUSS (`gauss_pull`). With T the recurrence's matrix (a_k on the diagonal, r_k = sqrt(b_k) beside it) and v_i its unit
eigenvector at node i, v_ik = sqrt(w_i) psi_k(x_i): dx_i = v_i' dT v_i, and of w_i = v_i0^2,
dw_i = 2 v_i0 sum_(m != i) v_m0 (v_m' dT v_i) / (x_i - x_m).

THE RECURRENCE (`recurrence_pull`), a_k and b_k of loc + scale z being loc + scale a0_k and scale^2 b0_k:
  shift, scale   da_k = 1 and a0_k; db_k = 0 and 2 scale b0_k: of every distribution with a shift and a scale and no other number
  beta (a, b)    with s = a + b - 2, t = 2 k + s, A = b - 1, B = a - 1: a0_k = (1 + D) / 2, D = (B^2 - A^2) / (t (t + 2)), and b0_k the
                 product (k + A)(k + B) k (k + s) / (t^2 (t + 1)(t - 1)), by their logarithms
  gamma (a)      1 and k (chi2: 1 and 2 k in the degrees of freedom)
  Poisson        1 and k in the mean
  binomial       n - 2 k and k (n - k + 1)(1 - 2 p) in p
  negative b.    q / p and k q / p^2 in the size r; -(2 k + r) / p^2 and -k (k + r - 1)(2 - p) / p^3 in p
  a table        the adjoint of Stieltjes' procedure (`_stieltjes_pull`) in its points and its masses
  a mixture      of distributions with a shift and a scale alone: the same over the nodes loc + scale z of each, z and the nodes'
                 shares held (the integral's own nodes: core/dist_law_run.mojo), and in the weights
Every other number (another distribution's shape, a truncation's bounds) is refused in words. A corner of a support or a table's tails
have the gradient 0: the numbers they are made of have theirs. Whole numbers (a binomial law's n) have none.

Host side, once a call: a few dozen numbers of a model's structure, by binary64 words; the rule's own matrices are steps on the
call's column. No state."""
from core.cell_call import CellCall
from core.contin_d64 import (
    CONT_CAUCHY, CONT_EXPON, CONT_GUMBEL_L, CONT_GUMBEL_R, CONT_HALFCAUCHY, CONT_HALFNORM, CONT_LAPLACE, CONT_LOGISTIC, CONT_MAXWELL,
    CONT_RAYLEIGH, CONT_UNIFORM,
)
from core.d64_words import D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dfrom_int, dgt, dlt, dmul, dneg, dsub, dw
from core.dist_law_words import CW_S1, CW_WEIGHT, DL_MAGIC, DL_POINTS, LawPart
from core.law_codes import (
    LAW_ALPHA, LAW_ERLANG, ST_BERNOULLI, ST_BETA, ST_BINOM, ST_CHI2, ST_GAMMA, ST_GEOM, ST_NBINOM, ST_NORM, ST_POISSON,
)
from core.law_kinds import is_further_law, law_code, law_row, law_shape_count
from core.native_descriptor_abi import NativeDescriptorCall
from pce.cells import PC_SPIN, PC_SPIN_PULL, PC_SPIN_TURN, PceCells
from pce.recurrence import Recurrence, _closed, _law_points, _Points, _stieltjes, _table_points, law_recurrence
from pce.words import JW_HEAD, Joint, pce_refused


def _zeros(count: Int) -> List[UInt64]:
    return List[UInt64](length=count, fill=D64_ZERO)


def _shapeless(base: Int) -> Bool:
    """Whether a base law has no number of its own: a shift and a scale are all that moves it."""
    if base == ST_NORM:
        return True
    if not is_further_law(base):
        return False
    var row = law_row(base)
    if row >= LAW_ALPHA:
        return law_shape_count(row) == 0
    return (row == CONT_EXPON or row == CONT_UNIFORM or row == CONT_CAUCHY or row == CONT_LOGISTIC or row == CONT_LAPLACE
            or row == CONT_GUMBEL_R or row == CONT_GUMBEL_L or row == CONT_RAYLEIGH or row == CONT_HALFNORM or row == CONT_HALFCAUCHY
            or row == CONT_MAXWELL)


def _moves_whole(part: LawPart) -> Bool:
    """Whether a shift and a scale are all that moves this component."""
    return part.plain() and not part.is_table() and _shapeless(part.base)


def _not_served(d: Int) -> Error:
    return pce_refused("no gradient is served in the numbers of variable " + String(d) + "'s distribution: it is of one with a shift and a "
                       + "scale alone (normal, uniform, exponential, ..), a mixture of those, a table of points, or a beta, gamma, chi2, "
                       + "Poisson, binomial or negative binomial one")


# ---------------------------------------------------------------- Gauss' rule


def gauss_pull[DEVICE: Bool](recurrence: Recurrence, nodes: List[UInt64], in_nodes: List[UInt64], in_weights: List[UInt64],
                             mut one: List[UInt64], mut two: List[UInt64]) raises:
    """The gradients in the first a_k and b_k, into `one` and `two`, of a rule of as many nodes from those in its nodes and its
    weights."""
    var n = len(nodes)
    var numbers: List[UInt64] = [UInt64(n)]
    for k in range(n):  # small-loop(the matrix of one rule)
        numbers.append(recurrence.one[k])
    for k in range(n):  # small-loop(as above)
        numbers.append(recurrence.two[k])
    var pulls = in_nodes.copy()
    pulls.extend(in_weights.copy())
    var call = CellCall[PceCells, DEVICE]()
    var p = call.says(numbers^)
    var x = call.says(nodes.copy())
    var g = call.says(pulls^)
    var v = call.room(n * n)
    call.run[PC_SPIN](n, 8 * n, p, x, 0, 0, v, 0)
    var h = call.room(n * n)
    call.run[PC_SPIN_TURN](n * n, 8 * n, p, v, x, g, h, 0)
    var made = call.room(2 * n)
    call.run[PC_SPIN_PULL](2 * n, 4 * n, p, v, h, 0, made, 0)
    var found = call.home(made)
    call.finish()
    for k in range(n):  # small-loop(as above)
        one[k] = dw(found[k])
        two[k] = dw(found[n + k])


# ---------------------------------------------------------------- Stieltjes' procedure


def _stieltjes_pull(points: _Points, count: Int, one: List[UInt64], two: List[UInt64]) raises -> _Points:
    """The gradients in the points and in their weights from those in the a_k and b_k: the procedure's steps from the last one back.
    With N_k and F_k the sums of w p_k^2 and w x p_k^2: a_k = F_k / N_k, b_k = N_k / N_(k-1), p_(k+1) = (x - a_k) p_k - b_k p_(k-1)."""
    var n = len(points.x)
    var made = Recurrence(count)
    var rows = List[List[UInt64]]()
    _stieltjes[True](points, made, rows)
    var norms = List[UInt64]()
    for k in range(len(rows)):  # small-loop(the degrees)
        if k == 0:
            var total = D64_ZERO
            for q in range(n):  # small-loop(the points that stand for a law)
                total = dadd(total, points.w[q])
            norms.append(total)
        else:
            norms.append(dmul(norms[k - 1], made.two[k]))
    var pull = _Points()
    pull.x = _zeros(n)
    pull.w = _zeros(n)
    var ahead = _zeros(n)  # the gradient in p_(k+1)
    var later = _zeros(n)  # what p_(k+2) gives p_k
    var from_next = D64_ZERO  # what b_(k+1) gives N_k
    for back in range(len(rows)):  # small-loop(the degrees: a chain)
        var k = len(rows) - 1 - back
        var in_a = one[k]
        var in_b = two[k] if k > 0 else D64_ZERO
        for q in range(n):  # small-loop(the points that stand for a law)
            in_a = dsub(in_a, dmul(ahead[q], rows[k][q]))
            if k > 0:
                in_b = dsub(in_b, dmul(ahead[q], rows[k - 1][q]))
        var in_first = ddiv(in_a, norms[k])
        var in_norm = dsub(from_next, dmul(in_first, made.one[k]))
        from_next = D64_ZERO
        if k > 0:
            in_norm = dadd(in_norm, ddiv(in_b, norms[k - 1]))
            from_next = dneg(ddiv(dmul(in_b, made.two[k]), norms[k - 1]))
        for q in range(n):  # small-loop(as above)
            var p = rows[k][q]
            var square = dmul(p, p)
            var both = dadd(in_norm, dmul(in_first, points.x[q]))
            pull.x[q] = dadd(pull.x[q], dadd(dmul(ahead[q], p), dmul(dmul(in_first, points.w[q]), square)))
            pull.w[q] = dadd(pull.w[q], dmul(both, square))
            var own = dadd(later[q], dmul(ahead[q], dsub(points.x[q], made.one[k])))
            own = dadd(own, dmul(dmul(D64_TWO, dmul(points.w[q], p)), both))
            later[q] = dneg(dmul(made.two[k], ahead[q])) if k > 0 else D64_ZERO
            ahead[q] = own
    return pull^


# ---------------------------------------------------------------- the law's words


def _affine(words: List[UInt64], part: LawPart) -> Tuple[UInt64, UInt64]:
    """A component's shift and scale."""
    if len(part.ops) == 0:
        return (D64_ZERO, D64_ONE)
    return (words[part.op_word(0) + 1], words[part.op_word(0) + 2])


def _give_affine(part: LawPart, in_loc: D64, in_scale: D64, mut pull: List[UInt64]):
    if len(part.ops) > 0:
        pull[part.op_word(0) + 1] = in_loc
        pull[part.op_word(0) + 2] = in_scale


def _shape_pull(words: List[UInt64], part: LawPart, base: Recurrence, scale: D64, one: List[UInt64], two: List[UInt64],
                mut pull: List[UInt64]):
    """The gradients in the shapes of a law with a closed recurrence (module note), whose numbers without shift and scale are
    `base`."""
    var first = D64_ZERO
    var second = D64_ZERO
    var s1 = words[part.at + CW_S1]
    var s2 = words[part.at + CW_S1 + 1]
    var square = dmul(scale, scale)
    var erlang = part.base == law_code(LAW_ERLANG)
    for k in range(len(base.one)):  # small-loop(the degrees)
        if k > 0 and not dgt(base.two[k], D64_ZERO):
            break  # (past the points of a law with few of them)
        var in_a = dmul(scale, one[k])
        var in_b = dmul(square, two[k]) if k > 0 else D64_ZERO
        var at = dfrom_int(k)
        if part.base == ST_BETA:
            var a = dsub(s2, D64_ONE)
            var b = dsub(s1, D64_ONE)
            var s = dadd(a, b)
            var t = dadd(dfrom_int(2 * k), s)
            var below = dmul(t, dadd(t, D64_TWO))
            var turn = dsub(dmul(D64_TWO, base.one[k]), D64_ONE)  # D
            var by_a: D64
            var by_b: D64
            if k == 0:
                by_a = ddiv(dsub(dneg(D64_ONE), turn), dadd(s, D64_TWO))
                by_b = ddiv(dsub(D64_ONE, turn), dadd(s, D64_TWO))
            else:
                var both = ddiv(dmul(turn, dmul(D64_TWO, dadd(t, D64_ONE))), below)
                by_a = dsub(ddiv(dmul(dw(-2.0), a), below), both)
                by_b = dsub(ddiv(dmul(D64_TWO, b), below), both)
                var log_both = dneg(dadd(ddiv(D64_TWO, t), ddiv(D64_ONE, dadd(t, D64_ONE))))
                if k > 1:
                    log_both = dadd(log_both, dsub(ddiv(D64_ONE, dadd(at, s)), ddiv(D64_ONE, dsub(t, D64_ONE))))
                var weight = dmul(in_b, base.two[k])
                second = dadd(second, dmul(weight, dadd(log_both, ddiv(D64_ONE, dadd(at, a)))))
                first = dadd(first, dmul(weight, dadd(log_both, ddiv(D64_ONE, dadd(at, b)))))
            second = dadd(second, dmul(in_a, dmul(D64_HALF, by_a)))
            first = dadd(first, dmul(in_a, dmul(D64_HALF, by_b)))
        elif part.base == ST_GAMMA or erlang or part.base == ST_POISSON:
            first = dadd(first, dadd(in_a, dmul(in_b, at)))
        elif part.base == ST_CHI2:
            first = dadd(first, dadd(in_a, dmul(in_b, dmul(D64_TWO, at))))
        elif part.base == ST_BINOM or part.base == ST_BERNOULLI:
            var trials = s1 if part.base == ST_BINOM else D64_ONE
            var p = s2 if part.base == ST_BINOM else s1
            var by_a = dsub(trials, dmul(D64_TWO, at))
            var by_b = dmul(dmul(at, dadd(dsub(trials, at), D64_ONE)), dsub(D64_ONE, dmul(D64_TWO, p)))
            var each = dadd(dmul(in_a, by_a), dmul(in_b, by_b))
            if part.base == ST_BINOM:
                second = dadd(second, each)
            else:
                first = dadd(first, each)
        elif part.base == ST_NBINOM or part.base == ST_GEOM:
            var size = s1 if part.base == ST_NBINOM else D64_ONE
            var p = s2 if part.base == ST_NBINOM else s1
            var other = dsub(D64_ONE, p)
            var squared = dmul(p, p)
            var by_a = dneg(ddiv(dadd(dmul(D64_TWO, at), size), squared))
            var by_b = dneg(ddiv(dmul(dmul(at, dsub(dadd(at, size), D64_ONE)), dsub(D64_TWO, p)), dmul(squared, p)))
            var each = dadd(dmul(in_a, by_a), dmul(in_b, by_b))
            if part.base == ST_NBINOM:
                second = dadd(second, each)
                first = dadd(first, dadd(dmul(in_a, ddiv(other, p)), dmul(in_b, ddiv(dmul(at, other), squared))))
            else:
                first = dadd(first, each)
    pull[part.at + CW_S1] = first
    pull[part.at + CW_S1 + 1] = second


def _finite(pull: List[UInt64]) raises:
    for k in range(len(pull)):  # small-loop(the words of a law)
        if not dlt(dabs(pull[k]), dw(1.0e300)):
            raise pce_refused("the gradient in a distribution's numbers is not finite at this order: lower it")


def recurrence_pull(joint: Joint, d: Int, count: Int, one: List[UInt64], two: List[UInt64],
                    compute: NativeDescriptorCall) raises -> List[UInt64]:
    """The gradient in each word of variable d's law from those in the first `count` of its a_k and b_k."""
    var law = joint.law(d)
    var pull = _zeros(len(joint.laws[d]))
    var alone = len(law.parts) == 1 and law.parts[0].plain()
    var in_loc = D64_ZERO
    var in_scale = D64_ZERO
    if alone and law.parts[0].base == DL_POINTS:
        var points = _table_points(joint.laws[d], law)
        var rows = law.parts[0].load // 4
        var load = law.parts[0].load_word()
        if len(points.x) < rows:
            raise pce_refused("no gradient is served in the numbers of a table with a mass of 0: leave its point out")
        var by = _affine(joint.laws[d], law.parts[0])
        var found = _stieltjes_pull(points, count, one, two)
        for q in range(rows):  # small-loop(the points of a table)
            pull[load + q] = dmul(by[1], found.x[q])
            pull[load + rows + q] = found.w[q]
            in_loc = dadd(in_loc, found.x[q])
            in_scale = dadd(in_scale, dmul(found.x[q], joint.laws[d][load + q]))
        _give_affine(law.parts[0], in_loc, in_scale, pull)
        _finite(pull)
        return pull^
    var base = Recurrence(count)
    if alone and _closed(joint.laws[d], law, base):
        var by = _affine(joint.laws[d], law.parts[0])
        for k in range(count):  # small-loop(the degrees)
            in_loc = dadd(in_loc, one[k])
            in_scale = dadd(in_scale, dmul(one[k], base.one[k]))
            if k > 0:
                in_scale = dadd(in_scale, dmul(two[k], dmul(dmul(D64_TWO, by[1]), base.two[k])))
        if not _shapeless(law.parts[0].base):
            _shape_pull(joint.laws[d], law.parts[0], base, by[1], one, two, pull)
        _give_affine(law.parts[0], in_loc, in_scale, pull)
        _finite(pull)
        return pull^
    if alone and _moves_whole(law.parts[0]):
        var by = _affine(joint.laws[d], law.parts[0])
        var made = law_recurrence(joint, d, count, compute)
        for k in range(count):  # small-loop(the degrees)
            in_loc = dadd(in_loc, one[k])
            in_scale = dadd(in_scale, ddiv(dmul(one[k], dsub(made.one[k], by[0])), by[1]))
            if k > 0:
                in_scale = dadd(in_scale, ddiv(dmul(dmul(D64_TWO, two[k]), made.two[k]), by[1]))
        _give_affine(law.parts[0], in_loc, in_scale, pull)
        _finite(pull)
        return pull^
    for k in range(len(law.parts)):  # small-loop(a mixture's components)
        if len(law.parts) == 1 or not _moves_whole(law.parts[k]):
            raise _not_served(d)
    var points = _law_points(joint, d, compute)
    var found = _stieltjes_pull(points, count, one, two)
    for k in range(len(law.parts)):  # small-loop(a mixture's components)
        var by = _affine(joint.laws[d], law.parts[k])
        var share = joint.laws[d][law.parts[k].at + CW_WEIGHT]
        var in_share = D64_ZERO
        in_loc = D64_ZERO
        in_scale = D64_ZERO
        for q in range(len(points.x)):  # small-loop(the nodes of a law's integral)
            if points.of[q] == k:
                in_loc = dadd(in_loc, found.x[q])
                in_scale = dadd(in_scale, ddiv(dmul(found.x[q], dsub(points.x[q], by[0])), by[1]))
                in_share = dadd(in_share, ddiv(dmul(found.w[q], points.w[q]), share))
        _give_affine(law.parts[k], in_loc, in_scale, pull)
        pull[law.parts[k].at + CW_WEIGHT] = in_share
    _finite(pull)
    return pull^


def shifted_pull(joint: Joint, d: Int, nodes: List[UInt64], pulls: List[UInt64]) raises -> List[UInt64]:
    """The gradient in each word of variable d's law from those in nodes that move as loc + scale z does, z held: those of every rule
    of a law that a shift and a scale alone move, whose weights stand still."""
    var law = joint.law(d)
    if len(law.parts) != 1 or not _moves_whole(law.parts[0]):
        raise pce_refused("rule='clenshaw_curtis', rule='leja' and a sparse grid have a gradient in the numbers of a distribution with a shift "
                          + "and a scale alone (normal, uniform, exponential, ..), and variable " + String(d) + "'s is another: use "
                          + "rule='gaussian' with sparse=False")
    var by = _affine(joint.laws[d], law.parts[0])
    var in_loc = D64_ZERO
    var in_scale = D64_ZERO
    for q in range(len(nodes)):  # small-loop(the nodes: a structure)
        in_loc = dadd(in_loc, pulls[q])
        in_scale = dadd(in_scale, ddiv(dmul(pulls[q], dsub(nodes[q], by[0])), by[1]))
    var pull = _zeros(len(joint.laws[d]))
    _give_affine(law.parts[0], in_loc, in_scale, pull)
    _finite(pull)
    return pull^


def pulls_laid(given: List[UInt64], joint: Joint, parts: List[List[UInt64]]) -> List[UInt64]:
    """The gradient in the array `given` of the joint law `joint` of independent variables from those in the words of each law: a law
    by itself, or behind the joint law's head."""
    if given[0] == dw(Float64(DL_MAGIC)):
        return parts[0].copy()
    var made = _zeros(JW_HEAD + joint.variables())
    for d in range(joint.variables()):  # small-loop(the variables)
        made.extend(parts[d].copy())
    return made^
