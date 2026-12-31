# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.dmd (lane w1293, 2026-12-31) inside a recorded program, each its function's own formula
(autograd/function_rule_state.mojo), with the rows of the family for the rule door. ' is the conjugate transpose, o the product
element by element; complex numbers are float pairs, a last axis of 2, and every matrix here is taken as one.

  dmd_fit    in X and Y, at the rank r the call chose. With X = U S V' whole, U1, S1, V1 its first r and U2, S2, V2 the rest, the
             subspaces move by
                 U2' dU1 = F o (U2' dX V1 S1 + S2 V2' dX' U1),   F[j, i] = 1 / (s_i^2 - s_j^2)
             and outside U by (1 - U U') dX V1 S1^-1; V1 alike with dX'. (A turn of U1 within itself changes neither the eigenvalues
             nor the modes, and is left out.) The reduced operator B = U1' Y V1 S1^-1 then moves by
                 dB = dU1' Y V1 S1^-1 + U1' dY V1 S1^-1 + U1' Y dV1 S1^-1 - B (U1' dX V1) S1^-1
             With B W = W diag(w) and C = W^-1 dB W: dw = diag C and dW = W (E o C), E[i, j] = 1 / (w_j - w_i) off the diagonal, less
             the part of each column along itself that would change its length. The modes are U1 W, or Y V1 S1^-1 W; the amplitudes
             b = Phi^+ x of the first snapshot move as least squares do. A MODE'S PHASE is the algorithm's, so a gradient is that of
             what does not depend on it, as PyTorch's of linalg.eig: a reconstruction, a mode's sizes, |b|
  dmd_forecast, dmd_dynamics, mrdmd_reconstruct and the bopdmd_ ones
             Phi (b o w^e): in the modes and the amplitudes as they stand, in w by e w^e dw / w; in the times by w^e log(w) / dt
  dmd_predict          Phi (w o Phi^+ X)
  dmd_frequency, ..    Im and Re of dw / w over dt (an exponent's own parts for bopdmd_)
  pseudo_hankel_matrix, zero_mean        linear
  compute_svd          s: ds_i = Re u_i' dX v_i
  compute_tlsq         X P with P = V1 V1' the projection on the leading right singular vectors of X above Y

REFUSED: an eigenvalue that is repeated to float32's precision, an eigenvalue 0 where its logarithm is asked, and in words the fits
with another step in them (a fit of pseudo_hankel_matrix's answer is the delayed one, and has its gradient).
CARE: once per node, output and set of shapes; the loops are over a call's arguments. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_PAIRS
from autograd.function_rule_kit import RuleCall, RULE_EQ, rule_mark
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting
from autograd.rule_door import RULE_T_PAIRS, RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.rule_text import rule_value_text

comptime DMD_FIRST = 22600
comptime _FIT = DMD_FIRST
comptime _FORECAST = DMD_FIRST + 1
comptime _DYNAMICS = DMD_FIRST + 2
comptime _PREDICT = DMD_FIRST + 3
comptime _FREQUENCY = DMD_FIRST + 4
comptime _GROWTH = DMD_FIRST + 5
comptime _HANKEL = DMD_FIRST + 6
comptime _MEAN = DMD_FIRST + 7
comptime _EXP_FORECAST = DMD_FIRST + 8
comptime _EXP_DYNAMICS = DMD_FIRST + 9
comptime _EXP_FREQUENCY = DMD_FIRST + 10
comptime _EXP_GROWTH = DMD_FIRST + 11
comptime _LEVELS = DMD_FIRST + 12
comptime _SVD = DMD_FIRST + 13
comptime _TLSQ = DMD_FIRST + 14

comptime _TWO_PI_BACK = Float32(0.15915494309189535)


# ---------------------------------------------------------------- arrays as pairs


def _at(call: RuleCall, s: RuleStatement, name: String) -> Bool:
    return call.array(name) >= 0 and s.arg(name) >= 0


def _pairs(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    """Array argument `name` as float pairs (.., 2), a real one with an imaginary part of zeros."""
    var v = s.arg(name)
    if call.in_complex[call.array(name)]:
        return v
    var none = s.p.full(s.p.dims(v), Float32(0))
    return s.p.pair_of(v, none)


def _step(mut s: RuleStatement, v: Int) raises -> Int:
    """v less its own value: 0, with v's derivative."""
    return s.p.sub(v, s.hold(v))


def _times(mut s: RuleStatement, x: Int, y: Int) raises -> Int:
    """x o y of pairs, their axes broadcast."""
    var xr = s.p.pair_part(x, 0)
    var xi = s.p.pair_part(x, 1)
    var yr = s.p.pair_part(y, 0)
    var yi = s.p.pair_part(y, 1)
    var re = s.p.sub(s.p.mul(xr, yr), s.p.mul(xi, yi))
    var im = s.p.add(s.p.mul(xr, yi), s.p.mul(xi, yr))
    return s.p.pair_of(re, im)


def _one_over(mut s: RuleStatement, x: Int) raises -> Int:
    """1 / x of pairs that no gradient passes."""
    var re = s.p.pair_part(x, 0)
    var im = s.p.pair_part(x, 1)
    var size = s.p.add(s.p.mul(re, re), s.p.mul(im, im))
    var less = s.p.scale(im, Float32(-1))
    return s.p.pair_of(s.p.div(re, size), s.p.div(less, size))


def _weighed(mut s: RuleStatement, x: Int, by: Int, across: Bool) raises -> Int:
    """The matrix x (.., k, 2) with its columns (across), or its rows, times the real numbers `by` (k,)."""
    var k = s.p.dim(by, 0)
    var dims: List[Int] = [1, k, 1]
    if not across:
        dims = [k, 1, 1]
    return s.p.mul(x, s.p.reshape(by, dims))


def _inverted(mut s: RuleStatement, x: Int) raises -> Int:
    """The inverse of the square matrix of pairs x, which no gradient passes: the first block column of its real form's."""
    var r = s.p.dim(x, 0)
    var re = s.p.pair_part(x, 0)
    var im = s.p.pair_part(x, 1)
    var top = s.p.join([re, s.p.scale(im, Float32(-1))], 1)
    var low = s.p.join([im, re], 1)
    var form = s.p.join([top, low], 0)
    var whole = s.hold(s.p.call(String("linalg.inv"), [form], rule_mark(String("a"), 0), [2 * r, 2 * r]))
    var left = s.p.narrow(whole, 1, 0, r)
    return s.p.pair_of(s.p.narrow(left, 0, 0, r), s.p.narrow(left, 0, r, r))


# ---------------------------------------------------------------- the leading subspaces of a matrix


struct _Subspace(Movable):
    """The first r singular triples of a still matrix, the derivatives of its two subspaces (0 where none moves), and U1' dX V1."""
    var u: Int
    var s_back: Int
    var v: Int
    var du: Int
    var dv: Int
    var inner: Int

    def __init__(out self, u: Int, s_back: Int, v: Int, du: Int, dv: Int, inner: Int):
        self.u = u
        self.s_back = s_back
        self.v = v
        self.du = du
        self.dv = dv
        self.inner = inner


def _outside(mut s: RuleStatement, seen: Int, whole: Int) raises -> Int:
    """seen less its part in the range of the orthonormal `whole`."""
    var part = s.p.pair_matmul(s.p.adjoint(whole, True), seen)
    return s.p.sub(seen, s.p.pair_matmul(whole, part))


def _subspace(mut s: RuleStatement, x: Int, r: Int, real: Bool) raises -> _Subspace:
    """Of the matrix of pairs x (m, n, 2); real: its imaginary part is zeros."""
    var m = s.p.dim(x, 0)
    var n = s.p.dim(x, 1)
    var k = min(m, n)
    var still = s.hold(x)
    var u: Int
    var values: Int
    var v: Int
    if real:
        var one = s.p.call(String("linalg.svd"), [s.p.pair_part(still, 0)], rule_mark(String("a"), 0) + ", \"full_matrices\": false",
                           [m, k])
        values = s.p.output(one, 1, [k])
        var vh = s.p.output(one, 2, [k, n])
        u = s.p.pair_of(one, s.p.full([m, k], Float32(0)))
        v = s.p.pair_of(s.p.transpose(vh), s.p.full([n, k], Float32(0)))
    else:
        u = s.p.call(String("linalg.interpolative.svd"), [still], rule_mark(String("A"), 0, True) + ", \"eps_or_k\": " + String(k)
                     + ", \"rand\": false", [m, k, 2])
        values = s.p.output(u, 1, [k])
        v = s.p.output(u, 2, [n, k, 2])
    u = s.hold(u)
    v = s.hold(v)
    values = s.hold(values)
    var u1 = s.p.narrow(u, 1, 0, r)
    var v1 = s.p.narrow(v, 1, 0, r)
    var s1 = s.p.narrow(values, 0, 0, r)
    var back = s.p.reciprocal(s1)
    var step = s.p.sub(x, still)
    var right = s.p.pair_matmul(step, v1)  # dX V1
    var left = s.p.pair_matmul(s.p.adjoint(step, True), u1)  # dX' U1
    var inner = s.p.pair_matmul(s.p.adjoint(u1, True), right)
    var du = _weighed(s, _outside(s, right, u), back, True)
    var dv = _weighed(s, _outside(s, left, v), back, True)
    if k > r:
        var q = k - r
        var u2 = s.p.narrow(u, 1, r, q)
        var v2 = s.p.narrow(v, 1, r, q)
        var s2 = s.p.narrow(values, 0, r, q)
        var a = s.p.pair_matmul(s.p.adjoint(u2, True), right)
        var b = s.p.pair_matmul(s.p.adjoint(v2, True), left)
        var gap = s.p.sub(s.p.reshape(s.p.mul(s1, s1), [1, r, 1]), s.p.reshape(s.p.mul(s2, s2), [q, 1, 1]))
        var f = s.p.reciprocal(gap)
        var for_u = s.p.mul(f, s.p.add(_weighed(s, a, s1, True), _weighed(s, b, s2, False)))
        var for_v = s.p.mul(f, s.p.add(_weighed(s, a, s2, False), _weighed(s, b, s1, True)))
        du = s.p.add(du, s.p.pair_matmul(u2, for_u))
        dv = s.p.add(dv, s.p.pair_matmul(v2, for_v))
    return _Subspace(u1, back, v1, du, dv, inner)


# ---------------------------------------------------------------- the fit


def _plain(call: RuleCall) -> Bool:
    """The fit without a step this formula has not (module note)."""
    return (call.whole("tlsq_rank", 0) == 0 and not call.truth("opt", False) and call.at("rescale_mode") < 0
            and not call.truth("forward_backward", False) and call.real("tikhonov_regularization", 0.0) == 0.0)


def _fit(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if not _plain(call) or not _at(call, s, String("X")) or call.output > 2:
        return -1
    var x = _pairs(call, s, String("X"))
    var real = not call.in_complex[call.array(String("X"))]
    if s.p.rank(x) != 3:
        return -1
    var m = s.p.dim(x, 0)
    var n = s.p.dim(x, 1)
    var one = x
    var two: Int
    if _at(call, s, String("Y")):
        two = _pairs(call, s, String("Y"))
    else:
        one = s.p.narrow(x, 1, 0, n - 1)
        two = s.p.narrow(x, 1, 1, n - 1)
    var modes = s.hold(s.answer) if call.output == 0 else s.others[0]
    var eigs = s.hold(s.answer) if call.output == 1 else s.others[len(s.others) - 1]
    if s.p.rank(modes) != 3 or s.p.rank(eigs) != 2:
        return -1
    var r = s.p.dim(eigs, 0)
    var exact = call.truth("exact", False)
    var f = _subspace(s, one, r, real)
    var y = s.hold(two)
    var dy = s.p.sub(two, y)
    var seen = _weighed(s, s.p.pair_matmul(y, f.v), f.s_back, True)  # Y V1 S1^-1
    var u_turned = s.p.adjoint(f.u, True)
    var operator = s.hold(s.p.pair_matmul(u_turned, seen))
    # dB
    var moved_y = _weighed(s, s.p.pair_matmul(dy, f.v), f.s_back, True)
    var moved_v = _weighed(s, s.p.pair_matmul(y, f.dv), f.s_back, True)
    var by_inner = _weighed(s, f.inner, f.s_back, True)
    var db = s.p.add(s.p.pair_matmul(s.p.adjoint(f.du, True), seen), s.p.pair_matmul(u_turned, s.p.add(moved_y, moved_v)))
    db = s.p.sub(db, s.p.pair_matmul(operator, by_inner))
    # W, from the modes: U1' Phi, and for the exact ones, U1' Phi = B W = W diag(w)
    var w = s.p.pair_matmul(u_turned, modes)
    if exact:
        w = _times(s, w, s.p.reshape(_one_over(s, eigs), [1, r, 2]))
    w = s.hold(w)
    var c = s.p.pair_matmul(_inverted(s, w), s.p.pair_matmul(db, w))
    var on = s.p.reshape(s.p.pattern(r, RULE_EQ), [r, r, 1])
    # w_j - w_i, and 1 on the diagonal
    var apart = s.p.sub(s.p.reshape(eigs, [1, r, 2]), s.p.reshape(eigs, [r, 1, 2]))
    var ones = s.p.pair_of(s.p.pattern(r, RULE_EQ), s.p.full([r, r], Float32(0)))
    var filled = s.p.add(apart, ones)
    if r > 1:
        var gap = s.p.sum(s.p.mul(filled, filled), [2])
        var most = s.p.reshape(s.p.worst(s.p.sum(s.p.mul(eigs, eigs), [1])), [1, 1, 1])
        var close = s.formula(String("(1-d)*le(g,1e-10*m)"), [String("d"), String("g"), String("m")], [on, gap, most])
        s.refuse(close, String("an eigenvalue is repeated to float32's precision, and has no derivative there"))
    if call.output == 1:
        var line = s.p.reshape(s.p.sum(s.p.mul(c, on), [1]), [r, 2])
        return s.p.add(eigs, line)
    var off = s.p.sub(s.p.number(on, Float32(1)), on)
    var g = s.p.mul(_times(s, _one_over(s, filled), c), off)
    var dw = s.p.pair_matmul(w, g)
    # the length of a column stays 1: less w Re(w' dw)
    var along = s.p.sum(s.p.sum(s.p.mul(w, dw), [0]), [2])
    dw = s.p.sub(dw, s.p.mul(w, along))
    var dmodes: Int
    if exact:
        var first = s.p.pair_matmul(s.p.add(moved_y, moved_v), w)
        var less = s.p.pair_matmul(s.p.pair_matmul(seen, by_inner), w)
        dmodes = s.p.add(s.p.sub(first, less), s.p.pair_matmul(seen, dw))
    else:
        dmodes = s.p.add(s.p.pair_matmul(f.du, w), s.p.pair_matmul(f.u, dw))
    if call.output == 0:
        return s.p.add(modes, dmodes)
    var b = s.p.reshape(s.hold(s.answer), [r, 1, 2])
    var moved = _least(s, modes, dmodes, s.p.narrow(x, 1, 0, 1), b)
    return s.p.reshape(moved, [r, 2])


def _least(mut s: RuleStatement, modes: Int, dmodes: Int, x: Int, b: Int) raises -> Int:
    """b = modes^+ x with its derivative in the modes (their derivative dmodes) and in x: the least squares solution b, known."""
    var turned = s.p.adjoint(modes, True)
    var gram = _inverted(s, s.p.pair_matmul(turned, modes))
    var still = s.hold(x)
    var step = s.p.sub(s.p.sub(x, still), s.p.pair_matmul(dmodes, b))
    var rest = s.hold(s.p.sub(still, s.p.pair_matmul(modes, b)))
    var right = s.p.add(s.p.pair_matmul(turned, step), s.p.pair_matmul(s.p.adjoint(dmodes, True), rest))
    return s.p.add(b, s.p.pair_matmul(gram, right))


# ---------------------------------------------------------------- the dynamics


def _numbers(call: RuleCall, name: String) raises -> String:
    """The named value `name` as the caller gave it, a JSON member; nothing where it was left out."""
    var at = call.at(name)
    if at < 0:
        return String("")
    var fine = True
    return String(", \"") + name + "\": " + rule_value_text(call.values[at], fine)


def _moves(call: RuleCall, mut s: RuleStatement, wide: Int, rate: Bool, levels: Bool) raises -> Int:
    """b o w^e, (r, wide, 2), with its derivative in the eigenvalues, the amplitudes and the times."""
    if not _at(call, s, String("eigs")) or not _at(call, s, String("amplitudes")):
        return -1
    var eigs = _pairs(call, s, String("eigs"))
    var b = _pairs(call, s, String("amplitudes"))
    if s.p.rank(eigs) != 2 or s.p.rank(b) != 2:
        return -1
    var r = s.p.dim(eigs, 0)
    var still = s.hold(eigs)
    var ones = s.p.pair_of(s.p.full([r], Float32(1)), s.p.full([r], Float32(0)))
    var given = _at(call, s, String("t"))
    var args: List[Int] = [still, ones]
    var members = rule_mark(String("eigs"), 0, True) + ", " + rule_mark(String("amplitudes"), 1, True)
    var place: String
    if levels:
        # (the windows as whole numbers; modes of the identity make the dynamics themselves)
        place = String("dmd.mrdmd_reconstruct")
        args.append(s.p.pair_of(s.p.pattern(r, RULE_EQ), s.p.full([r, r], Float32(0))))
        args.append(s.raw[_place_of(call, String("windows"))])
        args.append(s.raw[_place_of(call, String("levels"))])
        members += ", " + rule_mark(String("modes"), 2, True) + ", " + rule_mark(String("windows"), 3) + ", " + rule_mark(
            String("levels"), 4) + _numbers(call, String("n_samples")) + _numbers(call, String("level"))
    else:
        place = String("dmd.bopdmd_dynamics") if rate else String("dmd.dmd_dynamics")
        if given:
            args.append(s.p.line(s.hold(s.arg(String("t")))))
            members += ", " + rule_mark(String("t"), 2)
        if not rate:
            members += _numbers(call, String("n_samples")) + _numbers(call, String("t0")) + _numbers(call, String("dt"))
    var powers = s.hold(s.p.call(place, args, members, [r, wide, 2]))
    # e, the steps from the first time
    var e: Int
    if levels:
        var starts = s.p.narrow(s.arg(String("windows")), 1, 0, 1)
        e = s.p.sub(s.p.reshape(_counting(s.p, wide), [1, wide]), starts)
    elif given:
        var t = s.p.reshape(s.arg(String("t")), [1, wide])
        if not rate:
            var from_first = s.p.sub(t, s.p.full([1, 1], Float32(call.real("t0", 0.0))))
            t = s.p.scale(from_first, Float32(1.0 / call.real("dt", 1.0)))
        e = t
    else:
        e = s.p.reshape(_counting(s.p, wide), [1, wide])
    var e_still = s.p.reshape(s.hold(e), [s.p.dim(e, 0), wide, 1])
    var amplitudes = s.p.reshape(b, [r, 1, 2])
    var made = _times(s, amplitudes, powers)
    var known = s.hold(made)
    # e dw / w, or t dw
    var step = _step(s, eigs)
    if not rate:
        step = _times(s, step, _one_over(s, still))
    made = s.p.add(made, _times(s, known, s.p.mul(s.p.reshape(step, [r, 1, 2]), e_still)))
    if given and not levels and s.wants(String("t")):
        var slope = still
        if not rate:
            slope = _logarithm(s, still)
        var move = s.p.reshape(_step(s, e), [1, wide, 1])
        made = s.p.add(made, s.p.mul(_times(s, known, s.p.reshape(slope, [r, 1, 2])), move))
    return made


def _place_of(call: RuleCall, name: String) -> Int:
    """Where array argument `name` stands among the call's arrays."""
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[k] == name:
            return k
    return -1


def _logarithm(mut s: RuleStatement, w: Int) raises -> Int:
    """log w of still pairs (r, 2), by the library's own growth rate and frequency."""
    var r = s.p.dim(w, 0)
    var mark = rule_mark(String("eigs"), 0, True)
    var re = s.p.call(String("dmd.dmd_growth_rate"), [w], mark, [r])
    var turn = s.p.call(String("dmd.dmd_frequency"), [w], mark, [r])
    return s.hold(s.p.pair_of(re, s.p.scale(turn, Float32(6.283185307179586))))


def _forecast(call: RuleCall, mut s: RuleStatement, rate: Bool, levels: Bool) raises -> Int:
    if not _at(call, s, String("modes")) or call.out_shape.ndim != 3 or call.output != 0:
        return -1
    if levels and (not _at(call, s, String("windows")) or not _at(call, s, String("levels"))):
        return -1
    var modes = _pairs(call, s, String("modes"))
    if s.p.rank(modes) != 3:
        return -1
    var moved = _moves(call, s, call.out_shape.d[1], rate, levels)
    if moved < 0:
        return -1
    return s.p.pair_matmul(modes, moved)


def _predict(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if not _at(call, s, String("modes")) or not _at(call, s, String("eigs")) or not _at(call, s, String("X")):
        return -1
    var modes = _pairs(call, s, String("modes"))
    var eigs = _pairs(call, s, String("eigs"))
    var x = _pairs(call, s, String("X"))
    if s.p.rank(modes) != 3 or s.p.rank(eigs) != 2 or s.p.rank(x) != 3:
        return -1
    var still = s.hold(modes)
    var turned = s.p.adjoint(still, True)
    var gram = _inverted(s, s.p.pair_matmul(turned, still))
    var z = s.hold(s.p.pair_matmul(gram, s.p.pair_matmul(turned, s.hold(x))))
    var inside = _least(s, still, s.p.sub(modes, still), x, z)
    var by = s.p.reshape(eigs, [s.p.dim(eigs, 0), 1, 2])
    return s.p.pair_matmul(modes, _times(s, by, inside))


def _rate_of(call: RuleCall, mut s: RuleStatement, rule: Int) raises -> Int:
    if not _at(call, s, String("eigs")):
        return -1
    var eigs = _pairs(call, s, String("eigs"))
    if s.p.rank(eigs) != 2:
        return -1
    var step = _step(s, eigs)
    if rule == _FREQUENCY or rule == _GROWTH:
        step = s.p.scale(_times(s, step, _one_over(s, s.hold(eigs))), Float32(1.0 / call.real("dt", 1.0)))
    var moved: Int
    if rule == _FREQUENCY or rule == _EXP_FREQUENCY:
        moved = s.p.scale(s.p.pair_part(step, 1), _TWO_PI_BACK)
    else:
        moved = s.p.pair_part(step, 0)
    return s.p.add(s.hold(s.answer), moved)


# ---------------------------------------------------------------- the tools


def _tools(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    if not _at(call, s, String("X")):
        return -1
    var x = s.arg(String("X"))
    var complex = call.in_complex[call.array(String("X"))]
    if s.p.rank(x) != (3 if complex else 2):
        return -1
    var n = s.p.dim(x, 1)
    if rule == _HANKEL:
        var d = call.whole("d", 1)
        if d < 1 or d > n:
            return -1
        var blocks = List[Int]()
        for i in range(d):  # small-loop(the delays)
            blocks.append(s.p.narrow(x, 1, i, n - d + 1))
        return s.p.join(blocks, 0)
    if rule == _MEAN:
        var mean = s.mean(x, [1])
        if call.output == 1:
            return mean
        return s.p.sub(x, mean)
    var pairs = _pairs(call, s, String("X"))
    if rule == _SVD:
        if call.output != 1 or len(s.others) != 2:
            return -1
        var u = s.others[0]
        var v = s.others[1]
        var r = s.p.dim(u, 1)
        if not complex:
            u = s.p.pair_of(u, s.p.full(s.p.dims(u), Float32(0)))
            v = s.p.pair_of(v, s.p.full(s.p.dims(v), Float32(0)))
        var seen = s.p.pair_matmul(_step(s, pairs), v)
        var each = s.p.sum(s.p.sum(s.p.mul(u, seen), [0]), [2])
        return s.p.add(s.hold(s.answer), s.p.reshape(each, [r]))
    # compute_tlsq
    if not _at(call, s, String("Y")) or call.output > 1:
        return -1
    var y_complex = call.in_complex[call.array(String("Y"))]
    var y = _pairs(call, s, String("Y"))
    var both = s.p.join([pairs, y], 0)
    var most = min(s.p.dim(both, 0), n)
    var rank = min(call.whole("tlsq_rank", 0), most)
    if rank < 1:  # (no projection: the arrays themselves)
        return s.arg(String("X")) if call.output == 0 else s.arg(String("Y"))
    var f = _subspace(s, both, rank, not (complex or y_complex))
    var own = pairs if call.output == 0 else y
    var still = s.hold(own)
    var turned = s.p.adjoint(f.v, True)
    var made = s.p.pair_matmul(s.p.pair_matmul(own, f.v), turned)
    var one = s.p.pair_matmul(s.p.pair_matmul(still, f.dv), turned)
    var two = s.p.pair_matmul(s.p.pair_matmul(still, f.v), s.p.adjoint(f.dv, True))
    made = s.p.add(made, s.p.add(one, two))
    if complex or y_complex:
        return made
    return s.p.pair_part(made, 0)


struct DmdRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("dmd."):
            return -1
        var names: List[String] = [
            String("dmd.dmd_fit"), String("dmd.dmd_forecast"), String("dmd.dmd_dynamics"), String("dmd.dmd_predict"),
            String("dmd.dmd_frequency"), String("dmd.dmd_growth_rate"), String("dmd.pseudo_hankel_matrix"), String("dmd.zero_mean"),
            String("dmd.bopdmd_forecast"), String("dmd.bopdmd_dynamics"), String("dmd.bopdmd_frequency"), String("dmd.bopdmd_growth_rate"),
            String("dmd.mrdmd_reconstruct"), String("dmd.compute_svd"), String("dmd.compute_tlsq"),
        ]
        for k in range(len(names)):  # small-loop(the family's functions)
            if names[k] == name:
                return DMD_FIRST + k
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= DMD_FIRST and rule <= _TLSQ

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith("dmd."):
            return String("")
        if name == "dmd.dmd_fit":
            return String(". Its rule serves modes, eigs and amplitudes in X and Y at the rank the call chose, with exact either way and "
                          + "every other setting its default (tlsq_rank 0, opt False, no rescale_mode, no forward_backward, no "
                          + "tikhonov_regularization); n_samples is a whole number")
        if name.endswith("_fit"):
            return String(". dmd.dmd_fit has a rule; of the delays, take dmd.dmd_fit of dmd.pseudo_hankel_matrix(X, d), which is this fit and "
                          + "has one")
        if name == "dmd.dmdc_reconstruct":
            return String(". Without inputs dmd.dmd_forecast answers the same snapshots, and has a rule")
        if name == "dmd.compute_svd":
            return String(". Its rule serves s in X; for the vectors take linalg.svd, which has one")
        if name == "dmd.compute_rank":
            return String(". A rank is a whole number, which has no derivative")
        return String(". Its rule serves the arrays of numbers; whole numbers have no derivative")

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_PAIRS

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_PAIRS

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        var x = call.array(String("X"))
        if x < 0:
            return
        var m = call.in_shapes[x].d[0]
        if rule == _FIT and call.output <= 2:
            var r = call.out_shape.d[1 if call.output == 0 else 0]
            if call.output != 0:
                outputs.append(0)
                dims.append([m, r, 2])
            if call.output != 1:
                outputs.append(1)
                dims.append([r, 2])
        if rule == _SVD and call.output == 1 and call.in_shapes[x].ndim >= 2:
            var r = call.out_shape.d[0]
            var n = call.in_shapes[x].d[1]
            outputs.append(0)
            outputs.append(2)
            if call.in_complex[x]:
                dims.append([m, r, 2])
                dims.append([n, r, 2])
            else:
                dims.append([m, r])
                dims.append([n, r])

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == _FIT:
            return _fit(call, s)
        if rule == _FORECAST or rule == _EXP_FORECAST or rule == _LEVELS:
            return _forecast(call, s, rule == _EXP_FORECAST, rule == _LEVELS)
        if rule == _DYNAMICS or rule == _EXP_DYNAMICS:
            if call.out_shape.ndim != 3 or call.output != 0:
                return -1
            return _moves(call, s, call.out_shape.d[1], rule == _EXP_DYNAMICS, False)
        if rule == _PREDICT:
            return _predict(call, s)
        if rule == _HANKEL or rule == _MEAN or rule == _SVD or rule == _TLSQ:
            return _tools(rule, call, s)
        return _rate_of(call, s, rule)


def rule_rows_dmd(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of mojolearn.dmd's rules to one question of the rule door (module note)."""
    return rule_rows_of[DmdRules](operation, ask, made)
