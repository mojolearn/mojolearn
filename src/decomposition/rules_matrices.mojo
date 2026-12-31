# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MATRIX FUNCTIONS, BANDED MATRICES AND MATRIX EQUATIONS AS THEIR OWN FORMULAS (lane w1106, 2026-12-29;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4): one statement each (autograd/function_rule_state.mojo) over the functions
of linalg that have a rule.

  sinhm, coshm, tanhm     (e^A - e^-A) / 2, (e^A + e^-A) / 2, coshm^-1 sinhm
  cosm, sinm, tanm        exp([[0, -A], [A, 0]]) = [[cos A, -sin A], [sin A, cos A]]; tanm = cosm^-1 sinm
  logm, fractional_matrix_power   the adjoint of a function f of a matrix is its derivative at A' along the gradient G, and
                          f([[A', G], [0, A']]) = [[f(A'), that], [0, f(A')]] (autograd/function_rule_state.mojo)
  signm                   S = signm(A), N = S A: N dS + dS N = dA - S dA S
  funm                    the function its word names;   expm_frechet   the corner of exp([[A, E], [0, A]])
  solve_continuous_are    F = r^-1 (b' x e + s'), M = (a - b F) e^-1, and with R the equation's left side at a fixed x:
                          M' dx + dx M = -e^-T dR e^-1
  solve_discrete_are      F = (r + b' x b)^-1 (b' x a + s'), M as above:  M' dx M - dx + e^-T dR e^-1 = 0
  eigh_tridiagonal, eigvalsh_tridiagonal, eig_banded, eigvals_banded   the full matrix' eigh, each vector in the sign answered
  cholesky_banded         the full matrix' factor, read along its bands;   cho_solve_banded   two triangular solves of it
  orthogonal_procrustes   R = polar(A' B)'s orthogonal factor, scale = the sum of A' B's singular values
  subspace_angles         arccos of the singular values of Qa' Qb, the Q factors of A and B
  orth                    the left singular vectors, in the signs answered;   null_space of one column q: dq = -A^+ dA q
  rq                      qr of the matrix with its rows and columns reversed;   qr_multiply   qr's own factors
  qr_update, qr_insert, qr_delete   qr of the matrix they stand for: Q R + u v', or Q R with rows or columns more or fewer
  matrix_balance          T^-1 A T, T constant between the powers of two and the permutation it takes
  matmul_toeplitz         a convolution with (r reversed, c)
  companion, fiedler, fiedler_companion, leslie, diagsvd   the place of each number

A SYMMETRIC MATRIX is differentiated as linalg.eigh's rule does: in the triangle that is read. The bands of a banded matrix are
its triangle; an entry outside the matrix is not read and takes 0.

THE SERVED FORMS. One matrix, no stack, except the matrix functions of the first six lines and orthogonal_procrustes. Real
arrays and real answers (a logarithm of a matrix with a negative eigenvalue is complex: refused).
REFUSED in words: orth and subspace_angles below full rank, null_space of two
columns or more (any basis of it), rq and qr_* where a factor has columns that are any basis of the rest, eigenvalues selected by
an interval ('v': which ones it holds may change).

THE GUARD computes the derivative itself: equal eigenvalues of a vector's matrix, an angle of 0 and a singular matrix give a number
that is not finite, and the backward is refused.

CARE: once per node, output and set of shapes; the loops are over a call's words. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement, stated_beside as _beside
from autograd.function_rule_steps import _counting, _index
from autograd.rule_text import rule_row
from autograd.program import same_shape
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT

comptime MATRICES_FIRST = 20700

comptime _HYPERBOLIC = MATRICES_FIRST
comptime _CIRCULAR = MATRICES_FIRST + 1
comptime _LOGM = MATRICES_FIRST + 2
comptime _SIGNM = MATRICES_FIRST + 3
comptime _FUNM = MATRICES_FIRST + 4
comptime _FRECHET = MATRICES_FIRST + 5
comptime _CARE = MATRICES_FIRST + 6
comptime _DARE = MATRICES_FIRST + 7
comptime _TRIDIAGONAL = MATRICES_FIRST + 8
comptime _BANDED = MATRICES_FIRST + 9
comptime _BAND_FACTOR = MATRICES_FIRST + 10
comptime _BAND_SOLVE = MATRICES_FIRST + 11
comptime _PROCRUSTES = MATRICES_FIRST + 12
comptime _ANGLES = MATRICES_FIRST + 13
comptime _ORTH = MATRICES_FIRST + 14
comptime _NULL = MATRICES_FIRST + 15
comptime _RQ = MATRICES_FIRST + 16
comptime _QR_TIMES = MATRICES_FIRST + 17
comptime _QR_CHANGED = MATRICES_FIRST + 18
comptime _BALANCE = MATRICES_FIRST + 19
comptime _TOEPLITZ_TIMES = MATRICES_FIRST + 20
comptime _PLACED = MATRICES_FIRST + 21

#: one line a rule, in the order of their numbers
comptime MATRIX_NAMES: StaticString = """
linalg.sinhm,linalg.coshm,linalg.tanhm
linalg.cosm,linalg.sinm,linalg.tanm
linalg.logm,linalg.fractional_matrix_power
linalg.signm
linalg.funm
linalg.expm_frechet
linalg.solve_continuous_are
linalg.solve_discrete_are
linalg.eigh_tridiagonal,linalg.eigvalsh_tridiagonal
linalg.eig_banded,linalg.eigvals_banded
linalg.cholesky_banded
linalg.cho_solve_banded
linalg.orthogonal_procrustes
linalg.subspace_angles
linalg.orth
linalg.null_space
linalg.rq
linalg.qr_multiply
linalg.qr_update,linalg.qr_insert,linalg.qr_delete
linalg.matrix_balance
linalg.matmul_toeplitz
linalg.companion,linalg.fiedler,linalg.fiedler_companion,linalg.leslie,linalg.diagsvd
"""


def fn_matrices_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    var line = rule_row(MATRIX_NAMES, name, row)
    if line < 0:
        return -1
    return MATRICES_FIRST + line - 1  # (line 0 is the empty one before the first row)


def fn_matrices_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var rule = fn_matrices_find(name)
    if rule < 0:
        return String("")
    if rule <= _FRECHET:
        return String(". Its rule serves a real matrix, or a stack of them, whose answer is real")
    if rule == _TRIDIAGONAL:
        return String(". Its rule serves d and e, one real matrix: every eigenvalue or those of select='i'")
    if rule == _BANDED:
        return String(". Its rule serves one real matrix, every eigenvalue or those of select='i'")
    if rule == _ANGLES or rule == _ORTH:
        return String(". Its rule serves one real matrix each, of full column rank")
    if rule == _NULL:
        return String(". Its rule serves one real matrix whose null space has one column")
    if rule == _RQ or rule == _QR_TIMES or rule == _QR_CHANGED:
        return String(". Its rule serves one real matrix without pivoting, and factors that hold no basis of the rest")
    if rule == _PROCRUSTES:
        return String(". Its rule serves real matrices")
    return String(". Its rule serves one real matrix, no stack")


def fn_matrices_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]):
    """The other outputs a statement reads: matrix_balance's T for its B."""
    if call.name == "linalg.matrix_balance" and call.output == 0 and not call.truth("separate", False):
        outputs.append(1)
        dims.append(call.out_shape.dims())


def fn_matrices_state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if rule == _HYPERBOLIC or rule == _CIRCULAR or rule == _LOGM or rule == _SIGNM:
        return _function_of(call, s, String(call.name[byte=7:]))
    if rule == _FUNM:
        if not call.truth("disp", True):
            return -1
        var word = call.text("func", String(""))
        if word == "exp" or word == "log" or word == "sqrt" or word == "sin" or word == "cos":
            return _function_of(call, s, word + "m")
        if word == "sinh" or word == "cosh" or word == "tanh":
            return _function_of(call, s, word + "m")
        return -1
    if rule == _FRECHET:
        return _frechet(call, s)
    if rule == _CARE or rule == _DARE:
        return _riccati(call, s, rule == _DARE)
    if rule == _TRIDIAGONAL:
        return _tridiagonal(call, s)
    if rule == _BANDED:
        return _banded(call, s)
    if rule == _BAND_FACTOR:
        return _band_factor(call, s)
    if rule == _BAND_SOLVE:
        return _band_solve(call, s)
    if rule == _PROCRUSTES:
        return _procrustes(call, s)
    if rule == _ANGLES:
        return _angles(call, s)
    if rule == _ORTH:
        return _orth(call, s)
    if rule == _NULL:
        return _null(call, s)
    if rule == _RQ:
        return _rq(call, s)
    if rule == _QR_TIMES:
        return _qr_times(call, s)
    if rule == _QR_CHANGED:
        return _qr_changed(call, s)
    if rule == _BALANCE:
        return _balanced(call, s)
    if rule == _TOEPLITZ_TIMES:
        return _toeplitz_times(call, s)
    return _placed(call, s)


# ================================================================================================ steps
def _text_value(word: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, word.copy())


def _truth_value(yes: Bool) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if yes else 0.0, String(""))


def _expm(mut s: RuleStatement, a: Int) raises -> Int:
    return s.call(String("linalg.expm"), [String("A")], [a], s.p.dims(a))


def _solve(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    return s.call(String("linalg.solve"), [String("a"), String("b")], [a, b], s.p.dims(b))


def _inverse(mut s: RuleStatement, a: Int) raises -> Int:
    return s.call(String("linalg.inv"), [String("a")], [a], s.p.dims(a))


def _corners(mut s: RuleStatement, a: Int, b: Int, c: Int, d: Int) raises -> Int:
    """[[a, b], [c, d]] of each matrix of the stacks."""
    var above = s.p.join([a, b], -1)
    var below = s.p.join([c, d], -1)
    return s.p.join([above, below], -2)


def _corner(mut s: RuleStatement, a: Int, row: Int, column: Int) raises -> Int:
    """The quarter (row, column) of a matrix of even extents."""
    var n = s.p.dim(a, -1) // 2
    var rows = s.p.narrow(a, -2, row * n, n)
    return s.p.narrow(rows, -1, column * n, n)


def _is_matrix(s: RuleStatement, v: Int) -> Bool:
    return v >= 0 and s.p.rank(v) == 2


def _diagonal(mut s: RuleStatement, line: Int) raises -> Int:
    """The square matrix with the numbers `line` on its diagonal."""
    var n = s.p.dim(line, 0)
    var unit = s.p.pattern(n, RULE_EQ)
    var row = s.p.reshape(line, [1, n])
    return s.p.mul(unit, row)


def _as_answered(mut s: RuleStatement, v: Int) raises -> Int:
    """The columns of v, each in the sign of the answer's: a vector's sign is a choice, and constant."""
    var columns = s.p.reshape(s.answer, s.p.dims(v))
    var each = s.p.mul(columns, v)
    var along = s.p.sum(each, [0])
    var side = s.p.sign(along)
    return s.p.mul(v, side)


def _qr(mut s: RuleStatement, a: Int, k: Int) raises -> Int:
    """Factor `k` (0 Q, 1 R) of the economic qr of a, (m, n) with m >= n."""
    var m = s.p.dim(a, 0)
    var n = s.p.dim(a, 1)
    var made = s.call_with(String("linalg.qr"), [String("a")], [a], [String("mode")], [_text_value(String("economic"))], [m, n])
    if k == 0:
        return made
    return s.part(made, 1, [n, n])


# ================================================================================================ functions of a matrix
def _function_of(call: RuleCall, mut s: RuleStatement, name: String) raises -> Int:
    var a = s.arg(String("A"))
    if a < 0 or s.p.rank(a) < 2 or call.output != 0 or call.out_shape.ndim != s.p.rank(a):
        return -1
    var dims = s.p.dims(a)
    if name == "expm":
        return _expm(s, a)
    if name == "sqrtm":
        return s.call(String("linalg.sqrtm"), [String("A")], [a], dims)
    if name == "logm":
        return s.call(String("linalg.logm"), [String("A")], [a], dims)
    if name == "fractional_matrix_power":
        if call.at("t") < 0 or call.is_text("t"):
            return -1
        return s.call_with(String("linalg.fractional_matrix_power"), [String("A")], [a], [String("t")],
                           [call.values[call.at("t")].copy()], dims)
    if name == "signm":
        var side = s.hold(s.p.reshape(s.answer, dims))
        var still = s.hold(a)
        var size = s.p.matmul(side, still)
        var step = s.p.sub(a, still)
        var around = s.p.matmul(s.p.matmul(side, step), side)
        var right = s.p.sub(step, around)
        var move = s.call(String("linalg.solve_sylvester"), [String("a"), String("b"), String("q")], [size, size, right], dims)
        return s.p.add(side, move)
    if name == "cosm" or name == "sinm" or name == "tanm":
        var none = s.p.full(dims, Float32(0))
        var less = s.p.scale(a, Float32(-1))
        var turned = _expm(s, _corners(s, none, less, a, none))
        if name == "cosm":
            return _corner(s, turned, 0, 0)
        var sine = _corner(s, turned, 1, 0)
        if name == "sinm":
            return sine
        var cosine = _corner(s, turned, 0, 0)
        return _solve(s, cosine, sine)
    var up = s.p.scale(_expm(s, a), Float32(0.5))
    var against = s.p.scale(a, Float32(-1))
    var down = s.p.scale(_expm(s, against), Float32(0.5))
    if name == "sinhm":
        return s.p.sub(up, down)
    if name == "coshm":
        return s.p.add(up, down)
    if name == "tanhm":
        var even = s.p.add(up, down)
        var odd = s.p.sub(up, down)
        return _solve(s, even, odd)
    return -1


def _frechet(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    var e = s.arg(String("E"))
    if a < 0 or e < 0 or s.p.rank(a) < 2 or not same_shape(s.p.shapes[a], s.p.shapes[e]):
        return -1
    if call.output == 0 and call.truth("compute_expm", True):
        return _beside(s, _expm(s, a))  # (e^A does not move with E: its gradient there is 0, and said to be)
    if call.output > 1:
        return -1
    var none = s.p.full(s.p.dims(a), Float32(0))
    var both = _expm(s, _corners(s, a, e, none, a))
    return _corner(s, both, 0, 1)


# ================================================================================================ matrix equations
def _riccati(call: RuleCall, mut s: RuleStatement, discrete: Bool) raises -> Int:
    """x of a Riccati equation: its answer, and the move the equation's own change asks for (module note)."""
    var a = s.arg(String("a"))
    var b = s.arg(String("b"))
    var q = s.arg(String("q"))
    var r = s.arg(String("r"))
    var e = s.arg(String("e"))
    var cross = s.arg(String("s"))
    if r < 0 and call.at("r") >= 0 and not call.is_text("r"):
        r = s.constant(call.real("r", 1.0))  # (a number, for one input)
    if not _is_matrix(s, a) or not _is_matrix(s, b) or not _is_matrix(s, q) or r < 0 or call.output != 0:
        return -1
    if (e >= 0 and not _is_matrix(s, e)) or (cross >= 0 and not _is_matrix(s, cross)):
        return -1
    var n = s.p.dim(a, 0)
    var m = s.p.dim(b, 1)
    if s.p.shapes[r].count() != m * m:
        return -1
    r = s.p.reshape(r, [m, m])
    var x = s.hold(s.p.reshape(s.answer, [n, n]))
    # the equation's left side at the answer: 0 there, and its change with a, b, q, r, e and s
    var turned_a = s.p.transpose(a)
    var turned_b = s.p.transpose(b)
    var xa = s.p.matmul(x, a)
    var xb = s.p.matmul(x, b)
    var xe = x if e < 0 else s.p.matmul(x, e)
    var weight = r
    var lines: Int  # (m, n): b' x e + s', or b' x a + s'
    var left: Int
    if discrete:
        weight = s.p.add(r, s.p.matmul(turned_b, xb))
        lines = s.p.matmul(turned_b, xa)
        var held = x if e < 0 else s.p.matmul(s.p.transpose(e), xe)
        left = s.p.sub(s.p.matmul(turned_a, xa), held)
    else:
        lines = s.p.matmul(turned_b, xe)
        var first = s.p.matmul(turned_a, xe)
        left = s.p.add(first, s.p.transpose(first))
    if cross >= 0:
        lines = s.p.add(lines, s.p.transpose(cross))
    var gain = _solve(s, weight, lines)
    var taken = s.p.matmul(s.p.transpose(lines), gain)
    left = s.p.add(s.p.sub(left, taken), q)
    # the closed loop, which the change of x passes through, held at its value
    var loop = s.p.sub(a, s.p.matmul(b, gain))
    if e >= 0:
        var over = s.hold(_inverse(s, s.hold(e)))
        loop = s.p.matmul(loop, over)
        left = s.p.matmul(s.p.matmul(s.p.transpose(over), left), over)
    var turned = s.p.transpose(s.hold(loop))
    var move: Int
    if discrete:
        move = s.call(String("linalg.solve_discrete_lyapunov"), [String("a"), String("q")], [turned, left], [n, n])
    else:
        var less = s.p.scale(left, Float32(-1))
        move = s.call(String("linalg.solve_continuous_lyapunov"), [String("a"), String("q")], [turned, less], [n, n])
    return s.p.add(x, move)


# ================================================================================================ banded matrices
def _symmetric(call: RuleCall, mut s: RuleStatement, full: Int, lower: Bool, only: Bool) raises -> Int:
    """The eigenvalues, or the vectors in the signs answered, of the matrix `full`, of which one triangle is read."""
    var n = s.p.dim(full, 0)
    var start = 0
    var count = n
    var which = call.at("select")
    if which >= 0:
        if call.is_text("select"):
            var word = call.text("select", String("a"))
            if word == "i" or word == "index":
                start = -1
            elif word != "a" and word != "all":
                return -1
        else:
            var code = call.whole("select", 0)
            if code == 2:
                start = -1
            elif code != 0:
                return -1
    if start < 0:
        var ends = call.whole_list("select_range")
        if len(ends) != 2 or ends[0] < 0 or ends[1] < ends[0] or ends[1] >= n:
            return -1
        start = ends[0]
        count = ends[1] - ends[0] + 1
    var flag: List[SchemaValue] = [_truth_value(lower)]
    if call.output == 0:
        var w = s.call_with(String("linalg.eigvalsh"), [String("a")], [full], [String("lower")], flag, [n])
        return s.p.narrow(w, 0, start, count)
    if call.output != 1 or only:
        return -1
    var made = s.call_with(String("linalg.eigh"), [String("a")], [full], [String("lower")], flag, [n])
    var v = s.part(made, 1, [n, n])
    var chosen = s.p.narrow(v, 1, start, count)
    return _as_answered(s, chosen)


def _tridiagonal(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var d = s.arg(String("d"))
    var e = s.arg(String("e"))
    if d < 0 or e < 0 or s.p.rank(d) != 1 or s.p.rank(e) != 1 or s.p.dim(e, 0) + 1 != s.p.dim(d, 0):
        return -1
    var middle = _diagonal(s, d)
    var beside = _diagonal(s, e)
    beside = s.p.pad(s.p.pad(beside, 0, 1, 0), 1, 0, 1)
    var full = s.p.add(middle, beside)
    var only = call.name == "linalg.eigvalsh_tridiagonal" or call.truth("eigvals_only", False)
    return _symmetric(call, s, full, True, only)


def _from_bands(mut s: RuleStatement, bands: Int, lower: Bool) raises -> Int:
    """The triangle of a matrix whose bands are the rows of `bands` (u + 1, n): the lower one of a[i, j] = bands[i - j, j], or
    the upper one of a[i, j] = bands[u + i - j, j]; 0 elsewhere."""
    var u = s.p.dim(bands, 0) - 1
    var n = s.p.dim(bands, 1)
    var line = _counting(s.p, n)
    var i = s.p.reshape(line, [n, 1])
    var j = s.p.reshape(line, [1, n])
    var names: List[String] = [String("i"), String("j"), String("u")]
    var wide = s.constant(Float64(u))
    var inside: Int
    var row: Int
    if lower:
        inside = s.formula(String("ge(i,j)*le(i-j,u)"), names, [i, j, wide])
        row = s.formula(String("where(ge(i,j),where(le(i-j,u),i-j,0),0)"), names, [i, j, wide])
    else:
        inside = s.formula(String("le(i,j)*le(j-i,u)"), names, [i, j, wide])
        row = s.formula(String("where(le(i,j),where(le(j-i,u),u+i-j,0),0)"), names, [i, j, wide])
    var entries = _index(s.p, bands, [row, j], [n, n])
    return s.p.mul(entries, inside)


def _to_bands(mut s: RuleStatement, full: Int, u: Int, lower: Bool, outside: Int) raises -> Int:
    """The bands (u + 1, n) of the triangle `full`, and the numbers of `outside` where no entry of the matrix stands."""
    var n = s.p.dim(full, 0)
    var k = s.p.reshape(_counting(s.p, u + 1), [u + 1, 1])
    var j = s.p.reshape(_counting(s.p, n), [1, n])
    var last = s.constant(Float64(n - 1))
    var wide = s.constant(Float64(u))
    var names: List[String] = [String("k"), String("j"), String("n"), String("u")]
    var inside: Int
    var row: Int
    if lower:
        inside = s.formula(String("le(j+k,n)"), names, [k, j, last, wide])
        row = s.formula(String("where(le(j+k,n),j+k,0)"), names, [k, j, last, wide])
    else:
        inside = s.formula(String("ge(j+k,u)"), names, [k, j, last, wide])
        row = s.formula(String("where(ge(j+k,u),j+k-u,0)"), names, [k, j, last, wide])
    var entries = _index(s.p, full, [row, j], [u + 1, n])
    var bands = s.p.pick(inside, entries, outside)
    return bands


def _banded(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var bands = s.arg(String("a_band"))
    if not _is_matrix(s, bands):
        return -1
    var lower = call.truth("lower", False)
    var full = _from_bands(s, bands, lower)
    var only = call.name == "linalg.eigvals_banded" or call.truth("eigvals_only", False)
    return _symmetric(call, s, full, lower, only)


def _band_factor(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var bands = s.arg(String("ab"))
    if not _is_matrix(s, bands) or call.output != 0:
        return -1
    var lower = call.truth("lower", False)
    var full = _from_bands(s, bands, lower)
    var n = s.p.dim(bands, 1)
    var factor = s.call_with(String("linalg.cholesky"), [String("a")], [full], [String("lower")], [_truth_value(lower)], [n, n])
    return _to_bands(s, factor, s.p.dim(bands, 0) - 1, lower, bands)


def _band_solve(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var bands = s.arg(String("cb"))
    var b = s.arg(String("b"))
    if not _is_matrix(s, bands) or b < 0 or s.p.rank(b) > 2 or s.p.rank(b) < 1 or call.output != 0:
        return -1
    var lower = call.truth("lower", False)
    var factor = _from_bands(s, bands, lower)
    var lead = factor if lower else s.p.transpose(factor)
    var tail = s.p.transpose(factor) if lower else factor
    var n = s.p.dim(bands, 1)
    var right = b if s.p.rank(b) == 2 else s.p.reshape(b, [n, 1])
    var keys: List[String] = [String("a"), String("b")]
    var dims = s.p.dims(right)
    var first = s.call_with(String("linalg.solve_triangular"), keys, [lead, right], [String("lower")], [_truth_value(True)], dims)
    return s.call_with(String("linalg.solve_triangular"), keys, [tail, first], [String("lower")], [_truth_value(False)], dims)


# ================================================================================================ factors
def _procrustes(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    var b = s.arg(String("B"))
    if a < 0 or b < 0 or s.p.rank(a) < 2 or s.p.rank(b) != s.p.rank(a) or call.output > 1:
        return -1
    var both = s.p.matmul(s.p.transpose(a), b)
    if call.output == 0:
        return s.call(String("linalg.polar"), [String("a")], [both], s.p.dims(both))
    var lead = s.p.lead(both, 1)
    var sizes = s.call(String("linalg.svdvals"), [String("a")], [both], lead)
    var last: List[Int] = [s.p.rank(sizes) - 1]
    return s.p.sum(sizes, last)


def _angles(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    var b = s.arg(String("B"))
    if not _is_matrix(s, a) or not _is_matrix(s, b) or call.output != 0:
        return -1
    var most = min(s.p.dim(a, 1), s.p.dim(b, 1))
    if s.p.dim(a, 1) > s.p.dim(a, 0) or s.p.dim(b, 1) > s.p.dim(b, 0) or call.out_shape.count() != most:
        return -1
    var first = _qr(s, a, 0)
    var second = _qr(s, b, 0)
    var cosines = s.call(String("linalg.svdvals"), [String("a")], [s.p.matmul(s.p.transpose(first), second)], [most])
    # the angles descend, so the cosines ascend: the slope of arccos, about the angles answered
    var ascending = s.p.flip(cosines, [0])
    var answered = s.p.line(s.answer)
    var slope = s.formula(String("-1/sin(t)"), [String("t")], [answered])
    return s.along(s.hold(answered), ascending, slope)


def _orth(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    if not _is_matrix(s, a) or call.output != 0 or call.out_shape.ndim != 2:
        return -1
    var m = s.p.dim(a, 0)
    var n = s.p.dim(a, 1)
    if n > m or call.out_shape.d[1] != n:
        return -1
    var u = s.call_with(String("linalg.svd"), [String("a")], [a], [String("full_matrices")], [_truth_value(False)], [m, n])
    return _as_answered(s, u)


def _null(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    if not _is_matrix(s, a) or call.output != 0 or call.out_shape.ndim != 2 or call.out_shape.d[1] != 1:
        return -1
    var m = s.p.dim(a, 0)
    var n = s.p.dim(a, 1)
    if m != n - 1:
        return -1  # (with as many rows as columns or more, a change of the matrix leaves no null space)
    var q = s.hold(s.p.reshape(s.answer, [n, 1]))
    var still = s.hold(a)
    var back = s.call(String("linalg.pinv"), [String("a")], [still], [n, m])
    var step = s.p.sub(a, still)
    var move = s.p.matmul(back, s.p.matmul(step, q))
    return s.p.sub(q, move)


def _rq(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("a"))
    if not _is_matrix(s, a) or call.output > 1:
        return -1
    var m = s.p.dim(a, 0)
    var n = s.p.dim(a, 1)
    var economic = call.text("mode", String("full")) == "economic"
    if m > n or (m < n and not economic):
        return -1  # (the full Q's first rows are any basis of the rest)
    var turned = s.p.transpose(s.p.flip(a, [0, 1]))
    var factor = _qr(s, turned, 1 - call.output)
    return s.p.flip(s.p.transpose(factor), [0, 1])


def _qr_times(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("a"))
    var c = s.arg(String("c"))
    if not _is_matrix(s, a) or c < 0 or s.p.rank(c) > 2 or s.p.rank(c) < 1 or call.output > 1:
        return -1
    if call.truth("pivoting", False) or s.p.dim(a, 0) < s.p.dim(a, 1):
        return -1
    if call.output == 1:
        return _beside(s, _qr(s, a, 1))  # (R does not move with c)
    var q = _qr(s, a, 0)
    var k = s.p.dim(q, 1)
    if call.text("mode", String("right")) == "right":
        var row = c if s.p.rank(c) == 2 else s.p.reshape(c, [1, s.p.dim(c, 0)])
        return s.p.matmul(row, q)
    var column = c if s.p.rank(c) == 2 else s.p.reshape(c, [s.p.dim(c, 0), 1])
    if s.p.dim(column, 0) != k:
        return -1
    return s.p.matmul(q, column)


def _qr_changed(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var q = s.arg(String("Q"))
    var r = s.arg(String("R"))
    if not _is_matrix(s, q) or not _is_matrix(s, r) or call.output > 1:
        return -1
    var made = s.p.matmul(q, r)
    var m = s.p.dim(made, 0)
    var n = s.p.dim(made, 1)
    var by_row = call.text("which", String("row")) == "row"
    if call.name == "linalg.qr_update":
        var u = s.arg(String("u"))
        var v = s.arg(String("v"))
        if u < 0 or v < 0 or s.p.rank(u) != s.p.rank(v) or s.p.rank(u) > 2:
            return -1
        if s.p.rank(u) == 1:
            u = s.p.reshape(u, [m, 1])
            v = s.p.reshape(v, [n, 1])
        made = s.p.add(made, s.p.matmul(u, s.p.transpose(v)))
    else:
        var axis = 0 if by_row else 1
        var length = m if by_row else n
        if call.at("k") < 0:
            return -1
        var k = call.whole("k", 0)
        if k < 0:
            k += length
        if k < 0 or k > length:
            return -1
        var after = k
        var parts = List[Int]()
        if k > 0:
            parts.append(s.p.narrow(made, axis, 0, k))
        if call.name == "linalg.qr_insert":
            var u = s.arg(String("u"))
            if u < 0 or s.p.rank(u) > 2:
                return -1
            if s.p.rank(u) == 1:
                u = s.p.reshape(u, [1, n]) if by_row else s.p.reshape(u, [m, 1])
            parts.append(u)
        else:
            after = k + call.whole("p", 1)
        if after < length:
            parts.append(s.p.narrow(made, axis, after, length - after))
        if len(parts) == 0:
            return -1
        made = s.p.join(parts, axis)
    # the answer's factor must be the one qr answers without a basis of the rest
    var rows = s.p.dim(made, 0)
    var columns = s.p.dim(made, 1)
    if rows < columns or call.out_shape.ndim != 2:
        return -1
    if call.output == 0 and call.out_shape.d[1] != columns:
        return -1
    var factor = _qr(s, made, call.output)
    if call.output == 1:
        return s.p.fit(factor, 0, call.out_shape.d[0])  # (the full R has rows of zeros below)
    return factor


def _balanced(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    if not _is_matrix(s, a) or call.output != 0 or len(s.others) == 0:
        return -1
    var t = s.hold(s.others[0])
    var over = s.hold(_inverse(s, t))
    return s.p.matmul(s.p.matmul(over, a), t)


# ================================================================================================ matrices made of a few numbers
def _toeplitz_times(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var c = s.arg(String("c"))
    var r = s.arg(String("r"))
    var x = s.arg(String("x"))
    if c < 0 or x < 0 or s.p.rank(c) != 1 or s.p.rank(x) > 2 or s.p.rank(x) < 1 or call.output != 0:
        return -1
    if r < 0:
        r = c
    if s.p.rank(r) != 1:
        return -1
    var m = s.p.dim(c, 0)
    var k = s.p.dim(r, 0)
    if s.p.dim(x, 0) != k:
        return -1
    var line = c
    if k > 1:
        var row = s.p.flip(s.p.narrow(r, 0, 1, k - 1), [0])  # (r[0] is not read)
        line = s.p.join([row, c], 0)
    var columns = 1 if s.p.rank(x) == 1 else s.p.dim(x, 1)
    var long = s.p.reshape(line, [m + k - 1, 1])
    var wide = s.p.reshape(x, [k, columns])
    var whole = s.call(String("signal.fftconvolve"), [String("in1"), String("in2")], [long, wide], [m + 2 * k - 2, columns])
    var product = s.p.narrow(whole, 0, k - 1, m)
    return product


def _placed(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """companion, fiedler, fiedler_companion, leslie, diagsvd. The ones of a companion matrix are constants, which a statement
    leaves out: only its derivative is read."""
    if call.output != 0:
        return -1
    if call.name == "linalg.leslie":
        var f = s.arg(String("f"))
        var kept = s.arg(String("s"))
        if f < 0 or kept < 0 or s.p.rank(f) != 1 or s.p.rank(kept) != 1:
            return -1
        var n = s.p.dim(f, 0)
        var above = s.p.pad(s.p.reshape(f, [1, n]), 0, 0, n - 1)
        var below = s.p.pad(s.p.pad(_diagonal(s, kept), 0, 1, 0), 1, 0, 1)
        return s.p.add(above, below)
    if call.name == "linalg.diagsvd":
        var sizes = s.arg(String("s"))
        if sizes < 0 or s.p.rank(sizes) != 1 or call.out_shape.ndim != 2:
            return -1
        var square = _diagonal(s, sizes)
        var tall = s.p.fit(square, 0, call.out_shape.d[0])
        return s.p.fit(tall, 1, call.out_shape.d[1])
    var a = s.arg(String("a"))
    if a < 0 or s.p.rank(a) != 1:
        return -1
    var n = s.p.dim(a, 0)
    if call.name == "linalg.fiedler":
        var down = s.p.reshape(a, [n, 1])
        var across = s.p.reshape(a, [1, n])
        return s.formula(String("abs(x-y)"), [String("x"), String("y")], [down, across])
    if n < 2:
        return -1
    var first = s.p.narrow(a, 0, 0, 1)
    var over = s.p.scale(s.p.div(s.p.narrow(a, 0, 1, n - 1), first), Float32(-1))  # c_1 .. c_(n - 1)
    if call.name == "linalg.companion":
        return s.p.pad(s.p.reshape(over, [1, n - 1]), 0, 0, n - 2)
    # the pentadiagonal one: c_1 at (0, 0); of an even row i, c_(i + 1) before the diagonal and c_(i + 2) after it
    var size = n - 1
    var made = s.p.pad(s.p.pad(s.p.reshape(s.p.narrow(over, 0, 0, 1), [1, 1]), 0, 0, size - 1), 1, 0, size - 1)
    if size > 1:
        var line = _counting(s.p, size - 1)
        var even = s.formula(String("eq(i,2*floor(i/2))"), [String("i")], [line])
        var after = s.p.mul(s.p.narrow(over, 0, 1, size - 1), even)
        made = s.p.add(made, s.p.pad(s.p.pad(_diagonal(s, after), 0, 0, 1), 1, 1, 0))
        # (row i = j + 1 is even where j is odd; its number is c_(j + 2))
        var odd = s.formula(String("1-e"), [String("e")], [even])
        var before = s.p.mul(s.p.narrow(over, 0, 1, size - 1), odd)
        made = s.p.add(made, s.p.pad(s.p.pad(_diagonal(s, before), 0, 1, 0), 1, 0, 1))
    return made
