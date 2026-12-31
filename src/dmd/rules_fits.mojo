# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE FITS of mojolearn.dmd (lanes w1293 and w1310, 2026-12-31), each its fit's own formula with the ranks, and the
modes a penalty or a window kept, held where the call left them. dmd/rule_parts.mojo holds the steps and the notation.

THE LINEAR FITS are one formula (`_linear`). With U the leading left singular vectors of X to the rank r the call chose, moving by dU,
    T = U' X,  H = U' Y,   F = H T' (T T' + t)^-1          the operator, t = tikhonov |X| where a ridge is asked
    both ways:  C = F (H H' + t') (T H')^-1                 whose eigenvalues are the squares of the ones answered
    the modes are J w, J = U, or (exact, and compressed) J = Y T' (T T' + t)^-1
so nothing but dU is needed of the singular vectors. (T T' is diag(s^2): the rows of T are taken over s first, which leaves 1.)
    the snapshots       hankeldmd_fit: stacked first; hodmd_fit: cut to svd_rank_extra first (its small series is that one, turned)
    cdmd_fit            U is that of C X, T and H are of C X and C Y, and J of Y. C is the array the recording call kept
    rdmd_fit            X and Y are P X and P Y, P the projection on the sketch's range, which moves through every power iteration:
                        an orthonormal basis Q of a moving Z moves by (1 - Q Q') dZ Z^+. Where the sketch holds all of the snapshots'
                        range, P X is X itself, and a change of X stays in it
    optdmd_fit          P the leading left singular vectors of N = Y X^+ X, the operator P' Y X^+ P and the modes P w
    dmdc_fit            B known: the fit of X and Y - B I. Else E = [X; I]^+ to svd_rank_omega, E1 its columns for X and E2 for I, Q
                        the leading left singular vectors of Y: the operator Q' Y E1 Q, the modes Y E1 Q w, and B = Q Q' Y E2
THE AMPLITUDES: least squares on the first snapshot, or on the snapshot opt names; or on all of them, the
quadratic form of dmd/steps.mojo `dm_form`, solved for the amplitudes that are not 0 (spdmd_fit).
A MODE'S PHASE is the algorithm's, so a gradient is that of what does not depend on it, as PyTorch's of linalg.eig: a reconstruction, a
mode's sizes, |b|. Where the answer holds only the first rows of the modes the fit worked with, the others are found again and turned
beside them (`_placed`).

mrdmd_fit (`_levels`): level after level, each window of what the levels before left, with the modes that were kept. A window has few
columns, so its fit is taken on them: K = X^+ Y has the operator's eigenvalues, and the mode j is X z_j (exact: Y z_j) with K z_j =
w_j z_j. One bordered matrix a mode, [[K - w_j, z_j / |z_j|], [z_j' / |z_j|, 0]], gives by its inverse both dz_j and dw_j and the left
eigenvector y_j, whose product with X^+ x_0 (exact: (Y X^+ X)^+ x_0) is the amplitude. No order of the modes that were not kept, nor how
many there were, is needed. Which window a mode is of is read from the answer.

bopdmd_fit (`_exponents`): the exponents w are where g(w) = 0, g_i = sum_l (A' R)[i, l] conj(B[i, l]), A = t o Phi, R = H - Phi B, B =
Phi^+ H (dmd/exponents.mojo), so dw = -J^-1 (g in X and t), J the derivative of g in the 2 r real numbers of w, whole: Kaufman's step
leaves a part of it out, which an iteration may and a derivative may not. A part of an exponent that a constraint holds does not move.

REFUSED in words: rescale_mode; an eigenvalue that is repeated to float32's precision; for all snapshots together, an eigenvalue 0; in
mrdmd_fit opt and tlsq_rank; a bopdmd_fit whose iteration ended before a stationary point, or whose exponents 'conjugate_pairs' holds
together.

CARE: once per node, output and set of shapes; the loops are over a call's arguments, the power iterations of a sketch and the windows of
a tree. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_KEPT_NUMBER
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_NE, rule_mark
from autograd.function_rule_state import RuleStatement, STATED_WHOLE
from autograd.function_rule_steps import _index
from core.member_schema_types import SCHEMA_VALUE_BOOL
from dmd.levels import DM_COLUMNS_A_CYCLE
from dmd.rule_parts import (
    _Two, _as_pairs, _at, _back, _first, _fitted, _function, _identity, _inverted, _is_real, _least, _one_over, _outside, _pairs, _placed,
    _powers, _projected, _rank, _solve, _sound, _stacked, _step, _subspace, _svd, _times, _turn, _weighed, _whole_power,
)

comptime _BOTH_WAYS = "dmd.fbdmd_fit"
comptime _DELAYED = "dmd.hankeldmd_fit"
comptime _HIGHER = "dmd.hodmd_fit"
comptime _COMPRESSED = "dmd.cdmd_fit"
comptime _RANDOMIZED = "dmd.rdmd_fit"
comptime _SPARSE = "dmd.spdmd_fit"
comptime _OPTIMAL = "dmd.optdmd_fit"
#: the inputs of a system with control: I of the module notes
comptime _INPUTS = "control_input"

#: how far, in turns of the largest time, the exponents may be from where the derivative of the error is 0
comptime _REACHED: StaticString = "1-le(abs(d)*t,0.01)"


# ---------------------------------------------------------------- what a call answered


def fit_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other answers a fit's formula reads, in their order: the modes, the eigenvalues, and what its own form takes."""
    var x = call.array(String("X"))
    if x < 0 or call.in_shapes[x].ndim < 2 or call.output > 2:
        return
    var m = call.in_shapes[x].d[0]
    var r = call.out_shape.d[1 if call.output == 0 else 0]
    var levels = call.name == "dmd.mrdmd_fit"
    for k in range(3 if levels or call.name == "dmd.bopdmd_fit" else 2):  # small-loop(the answers)
        if k != call.output:
            outputs.append(k)
            if k == 0:
                dims.append([m, r, 2])
            else:
                dims.append([r, 2])
    if levels:
        outputs.append(STATED_WHOLE + 3)
        dims.append([r])
        outputs.append(STATED_WHOLE + 4)
        dims.append([r, 2])
    var kept = _kept_dims(call)
    if len(kept) > 0:
        outputs.append(FN_KEPT_NUMBER)
        dims.append(kept^)


def _known(call: RuleCall, mut s: RuleStatement, k: Int) raises -> Int:
    """Answer k, one of the first of `fit_outputs`, as numbers no gradient passes."""
    if k == call.output:
        return s.hold(s.answer)
    return s.others[k if k < call.output else k - 1]


def _sketch_given(call: RuleCall) -> Bool:
    var at = call.at(String("test_matrix"))
    return at >= 0 and len(call.values[at].numbers) > 0


def _sketch_width(call: RuleCall, m: Int, n: Int) -> Int:
    """The columns of rdmd_fit's sketch: dmd/fit.mojo `_range`; of the caller's test_matrix, its own."""
    var most = min(m, n)
    if _sketch_given(call):
        return len(call.values[call.at(String("test_matrix"))].numbers) // n
    var asked = call.real(String("svd_rank"), 0.0)
    if asked >= 1.0 and asked < Float64(most):
        return min(Int(asked) + call.whole(String("oversampling"), 10), most)
    return most


def _kept_dims(call: RuleCall) -> List[Int]:
    """The extents of what the recording call kept: cdmd_fit's matrix (K, M), or the K rows it drew; rdmd_fit's numbers (N, L), read where
    the sketch may hold less than the snapshots' range. Nothing for another fit."""
    var dims = List[Int]()
    if call.name != _COMPRESSED and call.name != _RANDOMIZED:
        return dims^
    var x = call.array(String("X"))
    var m = call.in_shapes[x].d[0]
    var n = call.in_shapes[x].d[1]
    if call.name == _RANDOMIZED:
        var wide = _sketch_width(call, m, n)
        if wide < min(m, n) or _sketch_given(call):  # (as many random columns as the rank can need hold the range; a given matrix may not)
            dims.append(n)
            dims.append(wide)
        return dims^
    var at = call.at(String("compression_matrix"))
    if at < 0 or call.is_text(String("compression_matrix")):
        dims.append(min(n - 1, m))
        if at >= 0 and call.values[at].text == "sample":
            return dims^
    else:
        dims.append(len(call.values[at].numbers) // m)
    dims.append(m)
    return dims^


# ---------------------------------------------------------------- the amplitudes


def _over_all(mut s: RuleStatement, modes: Int, powers: Int, x: Int, b: Int, some: Bool) raises -> Int:
    """The amplitudes (r, 1, 2) for which modes diag(b) powers is nearest the snapshots x, all moving; some: those that are 0 in the known
    b stay 0, and the others are the nearest without them."""
    var r = s.p.dim(modes, 1)
    var turned = s.p.adjoint(modes, True)
    var past = s.p.conjugate(s.p.pair_matmul(powers, s.p.adjoint(powers, True)))
    var p = _times(s, past, s.p.pair_matmul(turned, modes))
    var q = s.p.sum(_times(s, s.p.conjugate(powers), s.p.pair_matmul(turned, x)), [1])
    if some:
        var size = s.p.sum(s.p.mul(b, b), [1, 2])  # (r, 1, 1)
        var kept = s.p.compare(RULE_NE, size, s.p.number(size, Float32(0)))
        var gone = s.p.sub(s.p.number(kept, Float32(1)), kept)
        p = s.p.mul(s.p.mul(p, kept), s.p.reshape(kept, [1, r, 1]))
        p = s.p.add(p, s.p.mul(_identity(s, r), gone))
        q = s.p.mul(q, kept)
    return _solve(s, p, q)


def _amplitudes(call: RuleCall, mut s: RuleStatement, modes: Int, dmodes: Int, eigs: Int, deigs: Int, x: Int) raises -> Int:
    """The answered amplitudes (r, 2) with their derivative: of the still modes and eigenvalues, which move by dmodes and deigs, and the
    moving snapshots x."""
    var r = s.p.dim(eigs, 0)
    var n = s.p.dim(x, 1)
    var b = s.p.reshape(s.hold(s.answer), [r, 1, 2])
    var opt = call.at(String("opt"))
    var named = opt >= 0 and call.values[opt].kind != SCHEMA_VALUE_BOOL
    if call.name == _SPARSE or (call.truth(String("opt"), False) and not named):
        var powers = _powers(s, eigs, deigs, n)
        return s.p.reshape(_over_all(s, s.p.add(modes, dmodes), powers, x, b, call.name == _SPARSE), [r, 2])
    var at = call.whole(String("opt"), 0) if named else 0
    if at < 0:
        at += n
    if at < 0 or at >= n:
        return -1
    return s.p.reshape(_least(s, modes, dmodes, s.p.narrow(x, 1, at, 1), b), [r, 2])


# ---------------------------------------------------------------- the linear fits


def _compressed(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """C x of the matrix of pairs x, C what the call kept: a real matrix, or the rows it drew."""
    var c = s.others[len(s.others) - 1]
    if s.p.rank(c) == 1:
        return _index(s.p, x, [c], [s.p.dim(c, 0)])
    return s.p.pair_of(s.p.matmul(c, s.p.pair_part(x, 0)), s.p.matmul(c, s.p.pair_part(x, 1)))


def _basis(mut s: RuleStatement, z: Int, real: Bool) raises -> Int:
    """An orthonormal basis of the range of the moving matrix of pairs z, whose rows are no fewer than its columns, moving with that range
    (module note): z's left singular vectors."""
    var f = _svd(s, s.hold(z), real)
    var kept = _sound(s, f, s.p.dim(z, 0), s.p.dim(z, 1))
    var gone = s.p.sub(s.p.full([f.k], Float32(1)), kept)
    var over = s.p.div(kept, s.p.add(s.p.mul(f.values, kept), gone))
    var seen = _weighed(s, s.p.pair_matmul(_step(s, z), f.v), over, True)
    return s.p.add(f.u, _outside(s, seen, f.u))


def _sketched(call: RuleCall, mut s: RuleStatement, x: Int, one: Int, two: Int, real: Bool) raises -> _Two:
    """rdmd_fit's snapshots: P one and P two, P the projection on the sketch's range (module note)."""
    var m = s.p.dim(x, 0)
    var n = s.p.dim(x, 1)
    var most = min(m, n)
    if _sketch_width(call, m, n) >= most and not _sketch_given(call):
        return _Two(one, two)
    var w = s.others[len(s.others) - 1]
    var wide = s.p.dim(w, 1)
    var turned = s.p.adjoint(x, True)
    var q = _basis(s, s.p.pair_matmul(x, _as_pairs(s, w)), real)
    for _ in range(call.whole(String("power_iters"), 2)):  # small-loop(the power iterations)
        var back = _basis(s, s.p.pair_matmul(turned, q), real)
        q = _basis(s, s.p.pair_matmul(x, back), real)
    var over = s.p.adjoint(q, True)
    var first = s.p.pair_matmul(q, s.p.pair_matmul(over, one))
    var second = s.p.pair_matmul(q, s.p.pair_matmul(over, two))
    if wide >= most:
        return _Two(first, second)
    # the sketch holds all where the first singular value it has no column for is rounding
    var f = _svd(s, s.hold(x), real)
    var more = s.p.narrow(_sound(s, f, m, n), 0, wide, 1)
    var part = s.p.reshape(more, [1, 1, 1])
    return _Two(s.p.pick(part, first, one), s.p.pick(part, second, two))


def _ridge(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """tikhonov_regularization times the Frobenius norm of the moving matrix of pairs x, (1, 1); -1 where no ridge is asked."""
    var weight = call.real(String("tikhonov_regularization"), 0.0)
    if weight == 0.0:
        return -1
    var size = s.p.sqrt(s.total(s.p.mul(x, x)))
    return s.p.reshape(s.p.scale(size, Float32(weight)), [1, 1])


def _answered(call: RuleCall, mut s: RuleStatement, operator: Int, roots: Bool, lead: Int, exact: Bool, side: Int, x: Int) raises -> Int:
    """The answer from the moving r x r `operator` (roots: the eigenvalues are roots of its own) and the moving map `lead` (m, r) from its
    eigenvectors to the modes the fit worked with, of which the first `side` rows are answered; exact: the columns of `lead` are not
    orthonormal. x: the snapshots of the amplitudes."""
    var modes = _known(call, s, 0)
    var eigs = _known(call, s, 1)
    var r = s.p.dim(eigs, 0)
    var known = s.hold(operator)
    var own = _times(s, eigs, eigs) if roots else eigs
    var head = s.hold(lead)
    var w: Int
    if s.p.dim(lead, 0) > side:
        w = _placed(s, known, s.p.narrow(head, 0, 0, side), own, modes)
    elif exact:
        w = s.hold(_fitted(s, head, modes))
    else:
        w = s.hold(s.p.pair_matmul(s.p.adjoint(head, True), modes))
    var moved = _turn(s, s.p.sub(operator, known), w, own)
    var deigs = moved.line
    if roots:
        deigs = s.p.scale(_times(s, deigs, _one_over(s, eigs)), Float32(0.5))
    if call.output == 1:
        return s.p.add(eigs, deigs)
    var dmodes = s.p.add(s.p.pair_matmul(s.p.sub(lead, head), w), s.p.pair_matmul(head, moved.dw))
    if call.output == 0:
        return s.p.add(modes, s.p.narrow(dmodes, 0, 0, side))
    var whole = modes if s.p.dim(lead, 0) == side else s.hold(s.p.pair_matmul(head, w))
    return _amplitudes(call, s, whole, dmodes, eigs, deigs, x)


def _steps(call: RuleCall, mut s: RuleStatement, x: Int, one_in: Int, two_in: Int, side: Int, real: Bool) raises -> Int:
    """The fit of the pairs of columns (one_in, two_in), whose first `side` rows are the snapshots' (module note, THE LINEAR FITS); x: the
    snapshots of the amplitudes, with every row. Moving matrices of pairs."""
    var pair = _projected(s, one_in, two_in, call.whole(String("tlsq_rank"), 0), real)
    var one = pair.one
    var two = pair.two
    if call.name == _RANDOMIZED:
        var seen = _sketched(call, s, x, one, two, real)
        one = seen.one
        two = seen.two
    var one_seen = one
    var two_seen = two
    var compressed = call.name == _COMPRESSED
    if compressed:
        one_seen = _compressed(call, s, one)
        two_seen = _compressed(call, s, two)
    var r = s.p.dim(_known(call, s, 1), 0)
    var f = _subspace(s, one_seen, r, real)
    var u = s.p.add(f.u, f.du)
    var turned = s.p.adjoint(u, True)
    var t = _weighed(s, s.p.pair_matmul(turned, one_seen), f.s_back, False)  # T over s
    var h = s.p.pair_matmul(turned, two_seen)
    var gram = s.p.pair_matmul(t, s.p.adjoint(t, True))
    var ridge = _ridge(call, s, one_seen)
    if ridge >= 0:
        var back = s.p.reshape(s.p.mul(f.s_back, f.s_back), [1, r])
        gram = s.p.add(gram, _as_pairs(s, s.p.mul(s.p.mul(s.p.pattern(r, RULE_EQ), back), ridge)))
    var k = s.p.pair_matmul(h, s.p.adjoint(t, True))  # H T' over s
    var operator = _weighed(s, s.p.adjoint(_solve(s, gram, s.p.adjoint(k, True)), True), f.s_back, True)
    var roots = call.name == _BOTH_WAYS or call.truth(String("forward_backward"), False)
    if roots:
        var ahead = s.p.pair_matmul(h, s.p.adjoint(h, True))
        var other = _ridge(call, s, h)
        if other >= 0:
            ahead = s.p.add(ahead, _as_pairs(s, s.p.mul(s.p.pattern(r, RULE_EQ), other)))
        var right = s.p.pair_matmul(ahead, s.p.adjoint(operator, True))
        operator = s.p.adjoint(_weighed(s, _solve(s, k, right), f.s_back, False), True)
    var exact = compressed or call.truth(String("exact"), call.name == _SPARSE)
    var lead = u
    if exact:
        var across = _solve(s, gram, s.p.pair_matmul(t, s.p.adjoint(two, True)))
        lead = _weighed(s, s.p.adjoint(across, True), f.s_back, True)
    return _answered(call, s, operator, roots, lead, exact, side, x)


def _nearest_map(call: RuleCall, mut s: RuleStatement, x: Int, one_in: Int, two_in: Int, real: Bool) raises -> Int:
    """optdmd_fit (module note)."""
    var pair = _projected(s, one_in, two_in, call.whole(String("tlsq_rank"), 0), real)
    var back = _back(s, pair.one, real)
    var seen = s.p.pair_matmul(pair.two, s.p.pair_matmul(back, pair.one))
    var f = _subspace(s, seen, s.p.dim(_known(call, s, 1), 0), real)
    var p = s.p.add(f.u, f.du)
    var operator = s.p.pair_matmul(s.p.pair_matmul(s.p.adjoint(p, True), pair.two), s.p.pair_matmul(back, p))
    return _answered(call, s, operator, False, p, False, s.p.dim(x, 0), x)


def _linear(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.at(String("rescale_mode")) >= 0 or not _at(s, String("X")) or call.output > 2:
        return -1
    if len(_kept_dims(call)) > 0 and not call.kept:
        return -1
    var x = _pairs(s, String("X"), 2)
    var real = _is_real(s, String("X"), 2)
    if s.p.rank(x) != 3 or s.p.rank(_known(call, s, 0)) != 3 or s.p.rank(_known(call, s, 1)) != 2:
        return -1
    var m = s.p.dim(x, 0)
    if call.name == _HIGHER:
        var f = _svd(s, s.hold(x), real)
        var count = _rank(call, s, s.hold(x), real, String("svd_rank_extra"), String("0"))
        x = _function(s, x, f, _first(s, f.k, count), False)
    if call.name == _HIGHER or call.name == _DELAYED:
        var d = call.whole(String("d"), 1)
        if d < 1 or d >= s.p.dim(x, 1):
            return -1
        x = _stacked(s, x, d)
    var n = s.p.dim(x, 1)
    var one = x
    var two: Int
    if _at(s, String("Y")):
        two = _pairs(s, String("Y"), 2)
        real = real and _is_real(s, String("Y"), 2)
    else:
        one = s.p.narrow(x, 1, 0, n - 1)
        two = s.p.narrow(x, 1, 1, n - 1)
    if call.name == _OPTIMAL:
        return _nearest_map(call, s, x, one, two, real)
    return _steps(call, s, x, one, two, m, real)


# ---------------------------------------------------------------- with control


def _controlled(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """dmdc_fit (module note)."""
    if not _at(s, String("X")) or not _at(s, String(_INPUTS)):
        return -1
    var x = _pairs(s, String("X"), 2)
    var inputs = _pairs(s, String(_INPUTS), 2)
    var m = s.p.dim(x, 0)
    var n = s.p.dim(x, 1)
    if call.output == 4:
        return s.p.reshape(s.p.narrow(x, 1, 0, 1), [m, 2])
    var real = _is_real(s, String("X"), 2) and _is_real(s, String(_INPUTS), 2)
    var one = s.p.narrow(x, 1, 0, n - 1)
    var two = s.p.narrow(x, 1, 1, n - 1)
    if _at(s, String("B_known")):
        var b = _pairs(s, String("B_known"), 2)
        if call.output == 3:
            return b
        real = real and _is_real(s, String("B_known"), 2)
        return _steps(call, s, one, one, s.p.sub(two, s.p.pair_matmul(b, inputs)), m, real)
    var pair = _projected(s, one, two, call.whole(String("tlsq_rank"), 0), real)
    var both = s.p.join([pair.one, inputs], 0)
    var still = s.hold(both)
    var f = _svd(s, still, real)
    var count = _rank(call, s, still, real, String("svd_rank_omega"), String("-1"))
    var back = _function(s, both, f, _first(s, f.k, count), True)
    if call.output == 3:
        # Q Q' Y is Y cut to its rank
        var known = s.hold(pair.two)
        var g = _svd(s, known, real)
        var kept = _first(s, g.k, _rank(call, s, known, real, String("svd_rank"), String("0")))
        var cut = _function(s, pair.two, g, kept, False)
        return s.p.pair_matmul(cut, s.p.narrow(back, 1, m, s.p.dim(inputs, 0)))
    if call.output > 2:
        return -1
    var g = _subspace(s, pair.two, s.p.dim(_known(call, s, 1), 0), real)
    var q = s.p.add(g.u, g.du)
    var lead = s.p.pair_matmul(pair.two, s.p.pair_matmul(s.p.narrow(back, 1, 0, m), q))
    var operator = s.p.pair_matmul(s.p.adjoint(q, True), lead)
    return _answered(call, s, operator, False, lead, True, m, x)


def _response(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """dmdc_reconstruct: x_(k+1) = Phi (w o z_k) + B u_k with z_0 = Phi^+ x_0 and z_(k+1) = w o z_k + Phi^+ B u_k. The recurrence is a sum
    of w^j f_(k - j), taken by doubling: z <- z + w^s (z moved by s columns), s = 1, 2, 4, .., each a step with an adjoint."""
    var names: List[String] = [String("modes"), String("eigs"), String("B"), String("start"), String(_INPUTS)]
    for k in range(len(names)):  # small-loop(the arrays)
        if not _at(s, names[k]):
            return -1
    var modes = _pairs(s, names[0], 2)
    var eigs = _pairs(s, names[1], 1)
    var b = _pairs(s, names[2], 2)
    var start = _pairs(s, names[3], 1)
    var inputs = _pairs(s, names[4], 2)
    var m = s.p.dim(modes, 0)
    var r = s.p.dim(modes, 1)
    var t = s.p.dim(inputs, 1)
    var first = s.p.reshape(start, [m, 1, 2])
    var pushed = s.p.pair_matmul(b, inputs)
    var z = _fitted(s, modes, s.p.join([first, pushed], 1))
    var by = s.p.reshape(eigs, [r, 1, 2])
    var power = by
    var shift = 1
    while shift <= t:  # small-loop(the doublings)
        var before = s.p.pad(s.p.narrow(z, 1, 0, t + 1 - shift), 1, shift, 0)
        z = s.p.add(z, _times(s, power, before))
        shift *= 2
        if shift <= t:
            power = _times(s, power, power)
    var next = s.p.add(s.p.pair_matmul(modes, _times(s, by, s.p.narrow(z, 1, 0, t))), pushed)
    return s.p.join([first, next], 1)


# ---------------------------------------------------------------- the levels


struct _KeptModes(Movable):
    """What the levels so far moved the answered modes by: (m, R, 2), (R, 2) and (R, 2)."""
    var modes: Int
    var eigs: Int
    var amplitudes: Int

    def __init__(out self, modes: Int, eigs: Int, amplitudes: Int):
        self.modes = modes
        self.eigs = eigs
        self.amplitudes = amplitudes


def _row(mut s: RuleStatement, x: Int) raises -> Int:
    """The matrix of pairs x (n, R, 2) as R columns (R, n, 1, 2)."""
    var n = s.p.dim(x, 0)
    var count = s.p.dim(x, 1)
    return s.p.reshape(s.p.permute(x, [1, 0, 2]), [count, n, 1, 2])


def _of_window(call: RuleCall, mut s: RuleStatement, window: Int, mine: Int, known: _KeptModes, real: Bool) raises -> _KeptModes:
    """How the modes that `mine` (R,) has a 1 for, kept in the moving `window` (m, width, 2), move with it (module note, mrdmd_fit); 0
    for the others. known: the answered modes, eigenvalues a column and amplitudes."""
    var m = s.p.dim(window, 0)
    var width = s.p.dim(window, 1)
    var count = s.p.dim(mine, 0)
    var step = max(width // (DM_COLUMNS_A_CYCLE * call.whole(String("max_cycles"), 1)), 1)
    var columns = List[Int]()
    for i in range(0, width, step):  # small-loop(8 max_cycles columns and a few)
        columns.append(s.p.narrow(window, 1, i, 1))
    var thin = s.p.join(columns, 1)
    var n = len(columns) - 1
    # (a window that kept nothing: ones in the place of its snapshots, so that every step below has numbers; its answer is left out)
    var some = s.p.reshape(s.p.largest(mine, [0]), [1, 1, 1])
    var x = s.p.pick(some, s.p.narrow(thin, 1, 0, n), _as_pairs(s, s.p.full([m, n], Float32(1))))
    var y = s.p.narrow(thin, 1, 1, n)
    var still = s.hold(x)
    var f = _svd(s, still, real)
    var back = _function(s, x, f, _first(s, f.k, _rank(call, s, still, real, String("svd_rank"), String("0"))), True)
    var k = s.p.pair_matmul(back, y)
    var dk = _step(s, k)
    var exact = call.truth(String("exact"), False)
    var eigs = _whole_power(s, known.eigs, step)  # of one thinned column
    var on = s.p.reshape(mine, [count, 1, 1, 1])
    var off = s.p.sub(s.p.number(on, Float32(1)), on)
    # z, and its length where the mode is of this window, else 1
    var z = s.p.pair_matmul(s.hold(back), known.modes)
    if exact:
        z = _times(s, z, s.p.reshape(_one_over(s, eigs), [1, count, 2]))
    z = s.hold(z)
    var column = _row(s, z)
    var size = s.p.sqrt(s.p.add(s.p.mul(s.p.sum(s.p.mul(column, column), [1, 3]), on), off))
    var unit = s.p.div(column, size)
    # the bordered matrices, 1 for the modes of other windows, and their inverses
    var place = s.p.reshape(s.p.pattern(n, RULE_EQ), [1, n, n, 1])
    var shifted = s.p.sub(s.p.reshape(s.hold(k), [1, n, n, 2]), s.p.mul(s.p.reshape(eigs, [count, 1, 1, 2]), place))
    var corner = s.p.full([count, 1, 1, 2], Float32(0))
    var above = s.p.join([shifted, unit], 2)
    var below = s.p.join([s.p.adjoint(unit, True), corner], 2)
    var one = s.p.reshape(_identity(s, n + 1), [1, n + 1, n + 1, 2])
    var whole = _inverted(s, s.p.pick(on, s.p.join([above, below], 1), one))
    var wide = s.p.narrow(whole, 2, 0, n)
    # dz and dw: the inverse times (-dK z, 0)
    var push = _row(s, s.p.pair_matmul(dk, z))
    var solved = s.p.scale(s.p.pair_matmul(wide, push), Float32(-1))
    var dz = s.p.narrow(solved, 1, 0, n)
    var dw = s.p.scale(s.p.div(s.p.narrow(solved, 1, n, 1), size), Float32(-1))
    # the mode X X^+ X z (exact: Y z), of the length for which X X^+ X z is 1
    var flat = s.p.permute(s.p.reshape(s.p.add(column, dz), [count, n, 2]), [1, 0, 2])
    var held = s.p.pair_matmul(x, s.p.pair_matmul(back, s.p.pair_matmul(x, flat)))
    var was = s.hold(held)
    var along = s.p.sum(s.p.sum(s.p.mul(was, s.p.sub(held, was)), [0]), [2])  # (1, R, 1)
    var made = s.p.pair_matmul(y, flat) if exact else held
    var dmodes = s.p.sub(_step(s, made), s.p.mul(known.modes, along))
    dz = s.p.sub(dz, s.p.mul(column, s.p.reshape(along, [count, 1, 1, 1])))
    # the amplitude y' c, y' z = 1: y' the inverse's last row over |z|
    var c: Int
    var first = s.p.narrow(x, 1, 0, 1)
    if exact:
        c = s.p.pair_matmul(_back(s, s.p.pair_matmul(y, s.p.pair_matmul(back, x)), real), first)
    else:
        c = s.p.pair_matmul(back, first)
    var here = s.p.reshape(s.hold(c), [1, n, 1, 2])
    var left = s.p.div(s.p.narrow(wide, 1, n, 1), size)  # (R, 1, n, 2)
    var pushed = s.p.pair_matmul(left, s.p.reshape(dk, [1, n, n, 2]))
    var turned = s.p.sub(_times(s, dw, left), pushed)
    var length = s.p.scale(s.p.div(s.p.pair_matmul(left, dz), size), Float32(-1))
    var dleft = s.p.pair_matmul(s.p.join([turned, length], 2), s.p.pair_matmul(wide, here))
    var damplitudes = s.p.add(dleft, s.p.pair_matmul(left, s.p.reshape(_step(s, c), [1, n, 1, 2])))
    # an eigenvalue a column: w^(1 / step)
    var line = s.p.reshape(dw, [count, 2])
    if step > 1:
        line = s.p.scale(_times(s, _times(s, line, _one_over(s, eigs)), known.eigs), Float32(1.0 / Float64(step)))
    var rows = s.p.reshape(mine, [count, 1])
    return _KeptModes(s.p.mul(dmodes, s.p.reshape(mine, [1, count, 1])), s.p.mul(line, rows),
                 s.p.mul(s.p.reshape(damplitudes, [count, 2]), rows))


def _levels(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """mrdmd_fit (module note)."""
    if (not _at(s, String("X")) or call.output > 2 or call.whole(String("tlsq_rank"), 0) != 0 or call.truth(String("opt"), False)):
        return -1
    var x = _pairs(s, String("X"), 2)
    var real = _is_real(s, String("X"), 2)
    var n = s.p.dim(x, 1)
    var known = _KeptModes(_known(call, s, 0), _known(call, s, 1), _known(call, s, 2))
    var count = s.p.dim(known.eigs, 0)
    var level = s.others[2]
    var starts = s.p.reshape(s.p.narrow(s.others[3], 1, 0, 1), [count])
    var modes = known.modes
    var eigs = known.eigs
    var amplitudes = known.amplitudes
    var rest = x
    var last = call.whole(String("max_level"), 2)
    for l in range(last + 1):  # small-loop(the levels, each reading what the ones before left)
        var bins = 1 << l
        var start = 0
        var pieces = List[Int]()
        for b in range(bins):  # small-loop(the windows)
            var width = n // bins + (1 if b < n % bins else 0)
            var window = s.p.narrow(rest, 1, start, width)
            var mine = s.p.mul(s.p.compare(RULE_EQ, level, s.p.full([count], Float32(l))),
                               s.p.compare(RULE_EQ, starts, s.p.full([count], Float32(start))))
            var moved = _of_window(call, s, window, mine, known, real)
            modes = s.p.add(modes, moved.modes)
            eigs = s.p.add(eigs, moved.eigs)
            amplitudes = s.p.add(amplitudes, moved.amplitudes)
            if l < last:
                # what is left: the window less its modes, whose eigenvalues are 1 in the place of the other windows'
                var rows = s.p.reshape(mine, [count, 1])
                var ones = _as_pairs(s, s.p.full([count], Float32(1)))
                var powers = _powers(s, s.p.pick(rows, known.eigs, ones), moved.eigs, width)
                var sizes = s.p.reshape(s.p.mul(s.p.add(known.amplitudes, moved.amplitudes), rows), [count, 1, 2])
                var slow = s.p.pair_matmul(s.p.add(known.modes, moved.modes), _times(s, sizes, powers))
                if real:
                    slow = _as_pairs(s, s.p.pair_part(slow, 0))
                pieces.append(s.p.sub(window, slow))
            start += width
        if l < last:
            rest = s.p.join(pieces, 1)
    return modes if call.output == 0 else (eigs if call.output == 1 else amplitudes)


# ---------------------------------------------------------------- the exponents


def _down(mut s: RuleStatement, x: Int) raises -> Int:
    """The sums of x (.., r, k, 2) over k, as (.., r, 2)."""
    var axis = s.p.rank(x) - 2
    var kept = s.p.lead(x, 2)
    kept.append(2)
    return s.p.reshape(s.p.sum(x, [axis]), kept)


def _held_by(call: RuleCall, word: String) -> Bool:
    """eig_constraints is `word`, or a list that holds it."""
    var at = call.at(String("eig_constraints"))
    if at < 0:
        return False
    if call.values[at].text == word:
        return True
    for k in range(len(call.values[at].texts)):  # small-loop(the words given)
        if call.values[at].texts[k] == word:
            return True
    return False


def _free(call: RuleCall, mut s: RuleStatement, eigs: Int) raises -> Int:
    """1 for each of the 2 r real numbers of the exponents that no constraint holds, (2 r,): of 'stable', a real part that is 0 is held."""
    var r = s.p.dim(eigs, 0)
    var re = s.p.full([r], Float32(1))
    if _held_by(call, String("imag")):
        re = s.p.full([r], Float32(0))
    elif _held_by(call, String("stable")):
        re = s.p.compare(RULE_NE, s.p.pair_part(eigs, 0), s.p.full([r], Float32(0)))
    return s.p.line(s.p.pair_of(re, s.p.full([r], Float32(1))))


def _exponents(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """bopdmd_fit (module note)."""
    if not _at(s, String("X")) or not _at(s, String("t")):
        return -1
    if call.output == 3:
        return s.arg(String("t"))
    if call.output > 2 or _held_by(call, String("conjugate_pairs")):
        return -1
    var x = _pairs(s, String("X"), 2)
    var real = _is_real(s, String("X"), 2)
    var m = s.p.dim(x, 0)
    var n = s.p.dim(x, 1)
    var w = _known(call, s, 1)
    var r = s.p.dim(w, 0)
    if call.truth(String("use_proj"), True) and r < min(m, n):  # (fitted in the r leading singular vectors: to X cut to them)
        var f = _svd(s, s.hold(x), real)
        x = _function(s, x, f, _first(s, f.k, s.p.full([1], Float32(r))), False)
    var h = s.p.permute(x, [1, 0, 2])  # a row a time
    var t = s.p.reshape(s.arg(String("t")), [n, 1, 1])
    var then = s.hold(t)
    # the exponentials, each column of length 1, moving with the times
    var ones = _as_pairs(s, s.p.full([r], Float32(1)))
    var members = (rule_mark(String("eigs"), 0, True) + ", " + rule_mark(String("amplitudes"), 1, True) + ", "
                   + rule_mark(String("t"), 2))
    var raw = s.p.call(String("dmd.bopdmd_dynamics"), [w, ones, s.p.reshape(then, [n])], members, [r, n, 2])
    var powers = s.p.permute(raw, [1, 0, 2])
    var lengths = s.p.sqrt(s.p.sum(s.p.sum(s.p.mul(powers, powers), [0]), [2]))  # (1, r, 1)
    var phi = s.hold(s.p.div(powers, lengths))
    var rate = s.p.reshape(w, [1, r, 2])
    var slope = _times(s, phi, rate)
    var moving = s.p.add(phi, s.p.mul(slope, s.p.sub(t, then)))
    # g in X and t, and the derivative of g in w, a direction a row of the stack
    var b = _fitted(s, moving, h)
    var left = s.p.sub(h, s.p.pair_matmul(moving, b))
    var a = s.p.mul(moving, t)
    var g = _down(s, _times(s, s.p.pair_matmul(s.p.adjoint(a, True), left), s.p.conjugate(b)))
    var b_still = s.hold(b)
    var r_still = s.hold(left)
    var a_still = s.p.mul(phi, then)
    var count = 2 * r
    var ways = s.p.reshape(s.p.pattern(count, RULE_EQ), [count, 1, r, 2])
    var dphi = _times(s, s.p.reshape(a_still, [1, n, r, 2]), ways)
    var turned = s.p.adjoint(phi, True)
    var inverse = _inverted(s, s.p.pair_matmul(turned, phi))
    var first = s.p.pair_matmul(s.p.adjoint(dphi, True), r_still)
    var second = s.p.pair_matmul(turned, s.p.pair_matmul(dphi, b_still))
    var db = s.p.pair_matmul(inverse, s.p.sub(first, second))
    var dr = s.p.scale(s.p.add(s.p.pair_matmul(dphi, b_still), s.p.pair_matmul(phi, db)), Float32(-1))
    var across = s.p.adjoint(a_still, True)
    var da = s.p.adjoint(s.p.mul(dphi, then), True)
    var seen = s.p.add(s.p.pair_matmul(da, r_still), s.p.pair_matmul(across, dr))
    var one = _times(s, seen, s.p.conjugate(b_still))
    var two = _times(s, s.p.pair_matmul(across, r_still), s.p.conjugate(db))
    var j = s.p.transpose(s.p.reshape(_down(s, s.p.add(one, two)), [count, count]))
    # what a constraint holds has the row and the column of the identity
    var free = _free(call, s, w)
    var rows = s.p.reshape(free, [count, 1])
    var stay = s.p.mul(s.p.pattern(count, RULE_EQ), s.p.sub(s.p.number(rows, Float32(1)), rows))
    j = s.p.add(s.p.mul(s.p.mul(j, rows), s.p.reshape(free, [1, count])), stay)
    var back = s.hold(s.p.call(String("linalg.inv"), [s.hold(j)], rule_mark(String("a"), 0), [count, count]))
    var step = s.p.matmul(back, s.p.mul(s.p.reshape(g, [count, 1]), rows))
    var longest = s.p.reshape(s.p.worst(s.p.abs(then)), [1, 1])
    var far = s.formula(String(_REACHED), [String("d"), String("t")], [s.hold(step), longest])
    s.refuse(far, String("the iteration ended before the exponents of the least error were reached: ask for more steps (maxiter) or a "
                         + "smaller eps_stall"))
    var dw = s.p.reshape(s.p.scale(_step(s, step), Float32(-1)), [r, 2])
    if call.output == 1:
        return s.p.add(w, dw)
    # the modes: the rows of B at the exponents and times as they move
    var last = s.p.add(moving, _times(s, a_still, s.p.reshape(dw, [1, r, 2])))
    var made = s.p.div(_fitted(s, last, h), s.p.reshape(lengths, [r, 1, 1]))
    var sizes = s.p.sqrt(s.p.sum(s.p.sum(s.p.mul(made, made), [1]), [2]))  # (r, 1, 1)
    if call.output == 2:
        return _as_pairs(s, s.p.reshape(sizes, [r]))
    return s.p.permute(s.p.div(made, sizes), [1, 0, 2])


def fit_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The formula of a fit; -1: none for these arguments."""
    if call.name == "dmd.dmdc_fit":
        return _controlled(call, s)
    if call.name == "dmd.dmdc_reconstruct":
        return _response(call, s)
    if call.name == "dmd.mrdmd_fit":
        return _levels(call, s)
    if call.name == "dmd.bopdmd_fit":
        return _exponents(call, s)
    return _linear(call, s)
