# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE GRADIENTS OF mojolearn.dmd ARE MADE OF (lanes w1293 and w1310, 2026-12-31): the steps that more than one formula of
dmd/rules_dmd.mojo and dmd/rules_fits.mojo takes, written into a statement (autograd/function_rule_state.mojo). ' is the conjugate
transpose, o the product element by element. Every matrix is one of float pairs, (M, N, 2), and every vector (R, 2): a real argument
gets an imaginary part of zeros. STILL: a number no gradient passes; MOVING: one that does.

  _subspace    the first r singular triples of X = U S V', and how their two subspaces move:
                   U2' dU1 = F o (U2' dX V1 S1 + S2 V2' dX' U1),   F[j, i] = 1 / (s_i^2 - s_j^2)
               and outside U by (1 - U U') dX V1 S1^-1; V1 alike with dX'. (A turn of U1 within itself changes no answer of this family,
               and is left out.)
  _function    U h(S) V' or its V h(S) U', h(s) = s or 1 / s for the values that are kept and 0 for the others: X cut to a rank, or the
               inverse of that. With M = U' dX V, it moves inside by
                   U [G o (M + M') / 2 + H o (M - M') / 2] V',   G = (h_i - h_j) / (s_i - s_j),   H = (h_i + h_j) / (s_i + s_j)
               (Daleckii and Krein's formula for [[0, X], [X', 0]], whose eigenvalues are s and -s) and outside by
               (1 - U U') dX V (h / s) V' + U (h / s) U' dX (1 - V V'). Two values that are both kept are never divided by their
               difference, so equal ones do no harm; which are kept is a mask, so a rank the numbers choose needs no extent
  _turn        B W = W diag(w), the columns of W of length 1. With C = W^-1 dB W: dw = diag C and dW = W (E o C), E[i, j] =
               1 / (w_j - w_i) off the diagonal, less the part of each column along itself that would change its length
  _least       b = Phi^+ x, known, with its derivative: (Phi' Phi)^-1 (Phi' (dx - dPhi b) + dPhi' (x - Phi b))
  _solve       a^-1 b, either moving, by linalg.solve of the real forms, a step the deriver has the adjoint of

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_LT, rule_mark
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting
from autograd.rule_text import rule_value_text
from decomposition.eig_general_cells import GE_EPS


# ---------------------------------------------------------------- arrays as pairs


def _at(s: RuleStatement, name: String) -> Bool:
    return s.arg(name) >= 0


def _is_real(s: RuleStatement, name: String, axes: Int) -> Bool:
    """Array argument `name`, of `axes` axes, holds real numbers: complex ones have one axis more, of 2. (Every function of the family
    refuses an array of another number of axes, so the rank says it.)"""
    return s.p.rank(s.arg(name)) == axes


def _pairs(mut s: RuleStatement, name: String, axes: Int) raises -> Int:
    """Array argument `name` of `axes` axes as float pairs (.., 2), a real one with an imaginary part of zeros."""
    var v = s.arg(name)
    if s.p.rank(v) != axes:
        return v
    var none = s.p.full(s.p.dims(v), Float32(0))
    return s.p.pair_of(v, none)


def _numbers(call: RuleCall, name: String) raises -> String:
    """The named value `name` as the caller gave it, a JSON member; nothing where it was left out."""
    var at = call.at(name)
    if at < 0:
        return String("")
    var fine = True
    return String(", \"") + name + "\": " + rule_value_text(call.values[at], fine)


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


def _whole_power(mut s: RuleStatement, x: Int, k: Int) raises -> Int:
    """x^k of pairs, element by element, k >= 1, by repeated squaring."""
    var made = -1
    var square = x
    var left = k
    while left > 0:  # small-loop(the bits of a whole exponent)
        if left % 2 == 1:
            made = square if made < 0 else _times(s, made, square)
        left //= 2
        if left > 0:
            square = _times(s, square, square)
    return made


def _weighed(mut s: RuleStatement, x: Int, by: Int, across: Bool) raises -> Int:
    """The matrix x (.., k, 2) with its columns (across), or its rows, times the real numbers `by` (k,)."""
    var k = s.p.dim(by, 0)
    var dims: List[Int] = [1, k, 1]
    if not across:
        dims = [k, 1, 1]
    return s.p.mul(x, s.p.reshape(by, dims))


def _as_pairs(mut s: RuleStatement, re: Int) raises -> Int:
    """The real array `re` as pairs."""
    return s.p.pair_of(re, s.p.full(s.p.dims(re), Float32(0)))


def _identity(mut s: RuleStatement, n: Int) raises -> Int:
    return _as_pairs(s, s.p.pattern(n, RULE_EQ))


def _real_form(mut s: RuleStatement, x: Int) raises -> Int:
    """[[re, -im], [im, re]] of the matrix of pairs x, or of each of a stack of them: the same map on (re, im)."""
    var re = s.p.pair_part(x, 0)
    var im = s.p.pair_part(x, 1)
    var top = s.p.join([re, s.p.scale(im, Float32(-1))], -1)
    var low = s.p.join([im, re], -1)
    return s.p.join([top, low], -2)


def _inverted(mut s: RuleStatement, x: Int) raises -> Int:
    """The inverse of the square matrix of pairs x, or of each of a stack, which no gradient passes: the first block column of its real
    form's."""
    var r = s.p.dim(x, -2)
    var form = _real_form(s, x)
    var whole = s.hold(s.p.call(String("linalg.inv"), [form], rule_mark(String("a"), 0), s.p.dims(form)))
    var left = s.p.narrow(whole, -1, 0, r)
    return s.p.pair_of(s.p.narrow(left, -2, 0, r), s.p.narrow(left, -2, r, r))


def _solve(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """a^-1 b of the pairs a (r, r, 2) and b (r, q, 2), either of them moving."""
    var r = s.p.dim(a, 0)
    var q = s.p.dim(b, 1)
    var form = _real_form(s, a)
    var right = s.p.join([s.p.pair_part(b, 0), s.p.pair_part(b, 1)], 0)
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    var made = s.p.call(String("linalg.solve"), [form, right], members, [2 * r, q])
    return s.p.pair_of(s.p.narrow(made, 0, 0, r), s.p.narrow(made, 0, r, r))


def _fitted(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """The least squares solution of a z = b, a (m, r, 2) of independent columns, either of them moving."""
    var turned = s.p.adjoint(a, True)
    return _solve(s, s.p.pair_matmul(turned, a), s.p.pair_matmul(turned, b))


def _stacked(mut s: RuleStatement, x: Int, d: Int) raises -> Int:
    """The delay embedding of x (m, n) or of pairs (m, n, 2): d blocks, block i the columns from i on."""
    var n = s.p.dim(x, 1)
    var blocks = List[Int]()
    for i in range(d):  # small-loop(the delays)
        blocks.append(s.p.narrow(x, 1, i, n - d + 1))
    return s.p.join(blocks, 0)


# ---------------------------------------------------------------- singular values


struct _Factors(Movable):
    """X = u diag(values) v' of a still matrix of pairs: u (m, k, 2), values (k,), v (n, k, 2), k the shorter side."""
    var u: Int
    var values: Int
    var v: Int
    var k: Int

    def __init__(out self, u: Int, values: Int, v: Int, k: Int):
        self.u = u
        self.values = values
        self.v = v
        self.k = k


def _svd(mut s: RuleStatement, still: Int, real: Bool) raises -> _Factors:
    """Of the still matrix of pairs (m, n, 2); real: its imaginary part is zeros."""
    var m = s.p.dim(still, 0)
    var n = s.p.dim(still, 1)
    var k = min(m, n)
    var u: Int
    var values: Int
    var v: Int
    if real:
        var one = s.p.call(String("linalg.svd"), [s.p.pair_part(still, 0)], rule_mark(String("a"), 0) + ", \"full_matrices\": false",
                           [m, k])
        values = s.p.output(one, 1, [k])
        var vh = s.p.output(one, 2, [k, n])
        u = _as_pairs(s, one)
        v = _as_pairs(s, s.p.transpose(vh))
    else:
        u = s.p.call(String("linalg.interpolative.svd"), [still], rule_mark(String("A"), 0, True) + ", \"eps_or_k\": " + String(k)
                     + ", \"rand\": false", [m, k, 2])
        values = s.p.output(u, 1, [k])
        v = s.p.output(u, 2, [n, k, 2])
    return _Factors(s.hold(u), s.hold(values), s.hold(v), k)


def _sound(mut s: RuleStatement, f: _Factors, rows: Int, cols: Int) raises -> Int:
    """1 for each singular value above float32's rounding of the largest, else 0: dmd/steps.mojo `dm_rank`'s own line."""
    var most = s.p.narrow(f.values, 0, 0, 1)
    var least = s.p.scale(most, GE_EPS * Float32(max(rows, cols)))
    return s.p.compare(RULE_GT, f.values, least)


def _first(mut s: RuleStatement, k: Int, count: Int) raises -> Int:
    """1 for the first `count` of k places, a value (1,), else 0."""
    return s.p.compare(RULE_LT, _counting(s.p, k), count)


def _rank(call: RuleCall, mut s: RuleStatement, still: Int, real: Bool, name: String, default: String) raises -> Int:
    """How many singular values of the still matrix the setting `name` keeps, a value (1,): dmd.compute_rank's own answer."""
    var part = s.p.pair_part(still, 0) if real else still
    var at = call.at(name)
    var fine = True
    var asked = default.copy() if at < 0 else rule_value_text(call.values[at], fine)
    var members = rule_mark(String("X"), 0, not real) + ", \"svd_rank\": " + asked
    var found = s.p.call(String("dmd.compute_rank"), [part], members, List[Int]())
    return s.p.reshape(s.p.values(found, True), [1])


def _outside(mut s: RuleStatement, seen: Int, whole: Int) raises -> Int:
    """seen less its part in the range of the orthonormal `whole`."""
    var part = s.p.pair_matmul(s.p.adjoint(whole, True), seen)
    return s.p.sub(seen, s.p.pair_matmul(whole, part))


struct _Subspace(Movable):
    """The first r singular triples of a still matrix and the derivatives of its two subspaces (0 where none moves)."""
    var u: Int
    var s_back: Int
    var v: Int
    var du: Int
    var dv: Int

    def __init__(out self, u: Int, s_back: Int, v: Int, du: Int, dv: Int):
        self.u = u
        self.s_back = s_back
        self.v = v
        self.du = du
        self.dv = dv


def _subspace(mut s: RuleStatement, x: Int, r: Int, real: Bool) raises -> _Subspace:
    """Of the moving matrix of pairs x (m, n, 2); real: its imaginary part is zeros."""
    var still = s.hold(x)
    var f = _svd(s, still, real)
    var u1 = s.p.narrow(f.u, 1, 0, r)
    var v1 = s.p.narrow(f.v, 1, 0, r)
    var s1 = s.p.narrow(f.values, 0, 0, r)
    var back = s.p.reciprocal(s1)
    var step = s.p.sub(x, still)
    var right = s.p.pair_matmul(step, v1)  # dX V1
    var left = s.p.pair_matmul(s.p.adjoint(step, True), u1)  # dX' U1
    var du = _weighed(s, _outside(s, right, f.u), back, True)
    var dv = _weighed(s, _outside(s, left, f.v), back, True)
    if f.k > r:
        var q = f.k - r
        var u2 = s.p.narrow(f.u, 1, r, q)
        var v2 = s.p.narrow(f.v, 1, r, q)
        var s2 = s.p.narrow(f.values, 0, r, q)
        var a = s.p.pair_matmul(s.p.adjoint(u2, True), right)
        var b = s.p.pair_matmul(s.p.adjoint(v2, True), left)
        var gap = s.p.sub(s.p.reshape(s.p.mul(s1, s1), [1, r, 1]), s.p.reshape(s.p.mul(s2, s2), [q, 1, 1]))
        var over = s.p.reciprocal(gap)
        var for_u = s.p.mul(over, s.p.add(_weighed(s, a, s1, True), _weighed(s, b, s2, False)))
        var for_v = s.p.mul(over, s.p.add(_weighed(s, a, s2, False), _weighed(s, b, s1, True)))
        du = s.p.add(du, s.p.pair_matmul(u2, for_u))
        dv = s.p.add(dv, s.p.pair_matmul(v2, for_v))
    return _Subspace(u1, back, v1, du, dv)


def _function(mut s: RuleStatement, x: Int, f: _Factors, kept: Int, inverse: Bool) raises -> Int:
    """U h(S) V' of the moving matrix of pairs x = U S V' (f: its factors), h(s) = s for the values that `kept` (k,) has a 1 for and 0
    for the others; or, inverse, V h(S) U' with h(s) = 1 / s (module note)."""
    var k = f.k
    var gone = s.p.sub(s.p.full([k], Float32(1)), kept)
    var filled = s.p.add(s.p.mul(f.values, kept), gone)  # (1 where a value is not kept: no 0 is divided by)
    var h = s.p.div(kept, filled) if inverse else s.p.mul(f.values, kept)
    var over = s.p.div(h, filled)
    var down: List[Int] = [k, 1]
    var along: List[Int] = [1, k]
    # one of a kept value and one that is not: h_i over the difference, and over the sum
    var mixed = s.p.mul(s.p.reshape(kept, down), s.p.reshape(gone, along))
    var other = s.p.sub(s.p.full([k, k], Float32(1)), mixed)
    var own = s.p.reshape(f.values, down)
    var its = s.p.reshape(f.values, along)
    var top = s.p.mul(mixed, s.p.reshape(h, down))
    var near = s.p.div(top, s.p.add(s.p.mul(mixed, s.p.sub(own, its)), other))
    var far = s.p.div(top, s.p.add(s.p.mul(mixed, s.p.add(own, its)), other))
    var by_even = s.p.add(near, s.p.transpose(near))
    var by_odd = s.p.add(far, s.p.transpose(far))
    # two kept ones: 1 and 1 of h = s; -h_i h_j and h_i h_j of h = 1 / s
    if inverse:
        var both = s.p.mul(s.p.reshape(h, down), s.p.reshape(h, along))
        by_even = s.p.sub(by_even, both)
        by_odd = s.p.add(by_odd, both)
    else:
        var both = s.p.mul(s.p.reshape(kept, down), s.p.reshape(kept, along))
        by_even = s.p.add(by_even, both)
        by_odd = s.p.add(by_odd, both)
    var step = _step(s, x)
    var right = s.p.pair_matmul(step, f.v)  # dX V
    var left = s.p.pair_matmul(s.p.adjoint(step, True), f.u)  # dX' U
    var m = s.p.pair_matmul(s.p.adjoint(f.u, True), right)
    var turned = s.p.adjoint(m, True)
    var even = s.p.scale(s.p.add(m, turned), Float32(0.5))
    var odd = s.p.scale(s.p.sub(m, turned), Float32(0.5))
    var inner = s.p.add(s.p.mul(even, s.p.reshape(by_even, [k, k, 1])), s.p.mul(odd, s.p.reshape(by_odd, [k, k, 1])))
    var for_u = _weighed(s, _outside(s, right, f.u), over, True)
    var for_v = _weighed(s, _outside(s, left, f.v), over, True)
    var known = _as_pairs(s, s.p.mul(s.p.pattern(k, RULE_EQ), s.p.reshape(h, along)))
    if inverse:
        # (the adjoint of the other form)
        var last = s.p.adjoint(f.u, True)
        var middle = s.p.add(s.p.pair_matmul(f.v, s.p.add(known, s.p.adjoint(inner, True))), for_v)
        return s.p.add(s.p.pair_matmul(middle, last), s.p.pair_matmul(f.v, s.p.adjoint(for_u, True)))
    var last = s.p.adjoint(f.v, True)
    var middle = s.p.add(s.p.pair_matmul(f.u, s.p.add(known, inner)), for_u)
    return s.p.add(s.p.pair_matmul(middle, last), s.p.pair_matmul(f.u, s.p.adjoint(for_v, True)))


def _back(mut s: RuleStatement, x: Int, real: Bool) raises -> Int:
    """x^+ of the moving matrix of pairs x, at the rank its singular values above rounding have."""
    var f = _svd(s, s.hold(x), real)
    var kept = _sound(s, f, s.p.dim(x, 0), s.p.dim(x, 1))
    return _function(s, x, f, kept, True)


struct _Two(Movable):
    """Two matrices of pairs."""
    var one: Int
    var two: Int

    def __init__(out self, one: Int, two: Int):
        self.one = one
        self.two = two


def _projected(mut s: RuleStatement, x: Int, y: Int, tlsq_rank: Int, real: Bool) raises -> _Two:
    """x P and y P with P = V1 V1' the projection on the tlsq_rank leading right singular vectors of x above y; 0 leaves them."""
    var most = min(s.p.dim(x, 0) + s.p.dim(y, 0), s.p.dim(x, 1))
    var rank = min(tlsq_rank, most)
    if rank < 1:
        return _Two(x, y)
    var f = _subspace(s, s.p.join([x, y], 0), rank, real)
    var turned = s.p.adjoint(f.v, True)
    var moved = s.p.adjoint(f.dv, True)
    var made = List[Int]()
    for k in range(2):  # small-loop(the two)
        var own = x if k == 0 else y
        var still = s.hold(own)
        var whole = s.p.pair_matmul(s.p.pair_matmul(own, f.v), turned)
        var one = s.p.pair_matmul(s.p.pair_matmul(still, f.dv), turned)
        var two = s.p.pair_matmul(s.p.pair_matmul(still, f.v), moved)
        made.append(s.p.add(whole, s.p.add(one, two)))
    return _Two(made[0], made[1])


# ---------------------------------------------------------------- eigenvectors and amplitudes


struct _Turned(Movable):
    """The derivatives, 0 with what moves, of the eigenvalues (r, 2) and of the eigenvectors (r, r, 2)."""
    var line: Int
    var dw: Int

    def __init__(out self, line: Int, dw: Int):
        self.line = line
        self.dw = dw


def _turn(mut s: RuleStatement, db: Int, w: Int, eigs: Int) raises -> _Turned:
    """Of the still r x r operator whose eigenvectors are the columns of w, of length 1, and whose eigenvalues are `eigs` (r, 2), when it
    moves by db (module note)."""
    var r = s.p.dim(eigs, 0)
    var c = s.p.pair_matmul(_inverted(s, w), s.p.pair_matmul(db, w))
    var on = s.p.reshape(s.p.pattern(r, RULE_EQ), [r, r, 1])
    # w_j - w_i, and 1 on the diagonal
    var apart = s.p.sub(s.p.reshape(eigs, [1, r, 2]), s.p.reshape(eigs, [r, 1, 2]))
    var filled = s.p.add(apart, _identity(s, r))
    if r > 1:
        var gap = s.p.sum(s.p.mul(filled, filled), [2])
        var most = s.p.reshape(s.p.worst(s.p.sum(s.p.mul(eigs, eigs), [1])), [1, 1, 1])
        var close = s.formula(String("(1-d)*le(g,1e-10*m)"), [String("d"), String("g"), String("m")], [on, gap, most])
        s.refuse(close, String("an eigenvalue is repeated to float32's precision, and has no derivative there"))
    var line = s.p.reshape(s.p.sum(s.p.mul(c, on), [1]), [r, 2])
    var off = s.p.sub(s.p.number(on, Float32(1)), on)
    var g = s.p.mul(_times(s, _one_over(s, filled), c), off)
    var dw = s.p.pair_matmul(w, g)
    # the length of a column stays 1: less w Re(w' dw)
    var along = s.p.sum(s.p.sum(s.p.mul(w, dw), [0]), [2])
    dw = s.p.sub(dw, s.p.mul(w, along))
    return _Turned(line, dw)


def _placed(mut s: RuleStatement, operator: Int, head: Int, eigs: Int, modes: Int) raises -> Int:
    """The eigenvectors (r, r, 2) of the still r x r `operator`, in the order of the known `eigs` (r, 2) and with the phases for which
    head w is the known `modes`: what a fit answered only the first rows of. The vectors are dmd.dmd_fit's own of the pairs (1, operator),
    whose map is the operator; each is put beside the nearest of `eigs` and turned."""
    var r = s.p.dim(eigs, 0)
    var members = rule_mark(String("X"), 0) + ", " + rule_mark(String("Y"), 1, True) + ", \"svd_rank\": " + String(r)
    var found = s.p.call(String("dmd.dmd_fit"), [s.p.pattern(r, RULE_EQ), operator], members, [r, r, 2])
    var own = s.p.output(found, 1, [r, 2])
    var apart = s.p.sub(s.p.reshape(eigs, [r, 1, 2]), s.p.reshape(own, [1, r, 2]))
    var less = s.p.scale(s.p.reshape(s.p.sum(s.p.mul(apart, apart), [2]), [r, r]), Float32(-1))
    var nearest = s.p.compare(RULE_EQ, less, s.p.largest(less, [1]))  # row j: a 1 at the place of the answered eigenvalue j
    var w = s.p.pair_matmul(found, _as_pairs(s, s.p.transpose(nearest)))
    var raw = s.p.pair_matmul(head, w)
    var size = s.p.sum(s.p.sum(s.p.mul(raw, raw), [0]), [2])
    var seen = s.p.sum(_times(s, s.p.conjugate(raw), modes), [0])
    var none = s.p.compare(RULE_EQ, size, s.p.number(size, Float32(0)))  # (a mode no sensor sees: any phase)
    var phase = s.p.div(seen, s.p.add(size, none))
    phase = s.p.add(phase, s.p.join([none, s.p.full([1, r, 1], Float32(0))], 2))
    return s.hold(_times(s, w, phase))


def _least(mut s: RuleStatement, modes: Int, dmodes: Int, x: Int, b: Int) raises -> Int:
    """b = modes^+ x with its derivative in the modes (their derivative dmodes) and in x: the least squares solution b, known."""
    var turned = s.p.adjoint(modes, True)
    var gram = _inverted(s, s.p.pair_matmul(turned, modes))
    var still = s.hold(x)
    var step = s.p.sub(s.p.sub(x, still), s.p.pair_matmul(dmodes, b))
    var rest = s.hold(s.p.sub(still, s.p.pair_matmul(modes, b)))
    var right = s.p.add(s.p.pair_matmul(turned, step), s.p.pair_matmul(s.p.adjoint(dmodes, True), rest))
    return s.p.add(b, s.p.pair_matmul(gram, right))


def _powers(mut s: RuleStatement, eigs: Int, deigs: Int, wide: Int) raises -> Int:
    """w^k for k = 0 .. wide - 1, (r, wide, 2), of the still eigenvalues eigs (r, 2) that move by deigs: known powers, and by
    k w^k dw / w."""
    var r = s.p.dim(eigs, 0)
    var ones = _as_pairs(s, s.p.full([r], Float32(1)))
    var members = rule_mark(String("eigs"), 0, True) + ", " + rule_mark(String("amplitudes"), 1, True) + ", \"n_samples\": " + String(wide)
    var known = s.hold(s.p.call(String("dmd.dmd_dynamics"), [eigs, ones], members, [r, wide, 2]))
    var rate = s.p.reshape(_times(s, deigs, _one_over(s, eigs)), [r, 1, 2])
    var k = s.p.reshape(_counting(s.p, wide), [1, wide, 1])
    return s.p.add(known, _times(s, known, s.p.mul(rate, k)))
