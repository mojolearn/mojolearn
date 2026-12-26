# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE OTHER LINEAR ALGEBRA FUNCTIONS (lane w916, 2026-12-25; task R2 of the composition
programme): the products, the triangular, Cholesky, LU, banded, Toeplitz and circulant solves, the factors, the matrix
functions, the matrix equations and the matrices made of a few numbers. Beside autograd/function_rules_linalg.mojo, in its
form: the adjoint of the function's differential, in session operations and, where a system, a factor or a convolution is
needed, the library's own function as a node. G is the gradient of the output, ' the transpose of the last two axes; a
stack is differentiated matrix by matrix, and what was broadcast is summed back to its input.

  matmul(a, b)      A = op(a), B = op(b): dA = G B', dB = A' G, each through its own transpose flag; a 1-D a is a row, a
                    1-D b a column
  solve_triangular  Z the solve with trans turned: dB = Z, dA = -Z x' (trans: -x Z') in the triangle that is read, without
                    the diagonal for unit_diagonal
  cho_factor        linalg.cholesky's own rule;  cho_solve: Z = the same solve of G: dB = Z, dL = -(Z x' + x Z') L in the
                    lower triangle, dU = -U (Z x' + x Z') in the upper one
  lu, lu_factor     A = P L U, L1 and U1 the leading K x K parts: with M = L1^-1 (P' dA)1 U1^-1, dL1 = L1 low(M) and dU1 =
                    upp(M) U1, so M's gradient is low(L1' GL1 - GU2 U2') + upp(GU1 U1' - L2' GL2); rows below K take
                    GL2 U1^-T and columns past K take L1^-T GU2       refused where a pivot is 0
  lu_solve          Z the solve with trans turned: dB = Z; the factors take, with (S, T) = (Z, x), or (x, Z) for trans, and
                    t = P' S: dL = -t (U T)' below the diagonal, dU = -(L' t) T' on and above it. pair=1 in a fast library
                    refines on a: x is a^-1 b whatever the last digits of lu are, so da = -Z x' and lu takes 0
                                                                                              refused where a pivot is 0
  qr                A = Q R, M = R GR' - GQ' Q: dA = (GQ + Q c(M)) R^-T, c(M) the lower triangle of M with its mirror; a
                    wide A = [A1 A2]: GQ takes A2 GR2' more, and dA2 = Q GR2; pivoting: the columns put back
                                                                             refused where R's diagonal has a 0
  pinv(a)           B = a^+ of full rank: dA = -B' G B' + (I - A B) G' B B' (M > N) + B' B G' (I - B A) (N > M)
  pinvh(a)          -B G B, read in the one triangle     both refused below full rank by the function's own cutoff
  cond(x, p)        p None, 2, -2: the two singular values' u v'; else, with Y = x^-1 and N the norm's own slope:
                    norm(Y) N(x) - Y' (norm(x) N(Y)) Y'
                             refused where a value (column, row) it takes is tied with another, and where x is singular
  expm(A)           expm_frechet(A', G);   sqrtm(A) = X: the S of X' S + S X' = G       refused where A is singular
  polar(a)          a = W diag(s) Vh, J = W' G Vh', H = (G + G') / 2: of u: W ((J - J') / (s_i + s_j)) Vh, and the part of G
                    outside a's columns (rows) over s; of p ('right'): W ((2 s_i / (s_i + s_j)) o (Vh H Vh')) Vh, and
                    2 W Vh H outside a's rows; 'left' is the same of a'      refused where a singular value is 0
  solve_sylvester   Z of a' Z + Z b' = G: dq = Z, da = -Z x', db = -x' Z       refused where a and -b share an eigenvalue
  solve_continuous_lyapunov   Z of a' Z + Z a = G: dq = Z, da = -(Z x' + Z' x)   refused where two eigenvalues sum to 0
  solve_discrete_lyapunov     Z of a' Z a - Z + G = 0: dq = Z, da = Z a x' + Z' a x  refused where two multiply to 1
  solve_banded      Z by the bands of a', which are ab's read from the last row, each moved along by its own diagonal:
                    dB = Z, d ab[r, j] = -sum of Z[j + r - u] x[j];   solveh_banded: a band beside the main one stands for
                    two entries
  solve_toeplitz    Z by the matrix of (r, c): dB = Z, dc[k] = -sum of Z[i] x[i - k], dr[k] = -sum of Z[i] x[i + k] (r[0] is
                    not read: 0; no r: c takes both)
  solve_circulant   Z by the circulant of c read backwards: dB = Z, dc[k] = -sum of Z[i + k] x[i], places modulo n
                                                                 singular='lstsq' refused where the matrix is singular
  toeplitz, circulant, hankel, convolution_matrix   each number takes the sum of G over the places that hold it: the sums
                    along the diagonals; block_diag: its own block of G; khatri_rao: G times the other factor, summed

WHERE A SIDE IS SERVED the gradient is a limit from the side of the call: the pivots of lu, lu_factor and of a pivoted qr
stay the rows and columns the call chose (two entries that tie for a pivot are two sides); the permutation itself (lu's p)
is constant there: 0. Nothing is refused for a pivot that is small and not 0.

ENTRIES THAT ARE NOT READ (the other triangle, the corners of ab outside the matrix, r[0]) take 0. An entry that stands for
two (pinvh's triangle, solveh_banded's bands) takes both.

NO RULE (the node refuses by name; `fn_linalg2_words` says what is served): complex arrays and answers; qr's mode 'raw', and
Q's columns past N for mode 'full' (any basis of the rest); lu_solve given the kept pair as a handle.

WIDTHS. The backward runs in float32, the session's width. The banded, Toeplitz and special matrices' functions compute in
float64: their solves here do too, on inputs rounded once to float32, and the products after them are float32. fftconvolve
makes the sums over the diagonals of solve_toeplitz and solve_circulant, so that a long system needs no matrix of its order;
its error is of the order of 1e-7 of the largest sum.

CARE: once per node and set of shapes; the loops are over axes and block_diag's list. State: none. Unsafe memory
operations: none."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from core.d64_words import dsqrt64  # the owned float64 sqrt
from autograd.rankn import ShapeN, rn_broadcast
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, rule_mark, rule_axes_text, rule_number_text, RULE_EPS, RULE_EQ, RULE_GT, RULE_LT,
    RULE_GE, RULE_LE, _CUMSUM,
)
# the steps the first module of these rules already has, and cholesky's rule, which is cho_factor's
from autograd.function_rules_linalg import (
    _with, _column, _read_part, _truth_text, _thin_svd, _equal_pairs, _zero_values, _either, _extreme_lines, _number_text,
    _cholesky, _SYMMETRIC,
)

#: the rules' numbers in the table of autograd/function_rules.mojo: 8900 .. 8929
comptime FN_RULE_LINALG2_FIRST = 8900
comptime FN_RULE_LINALG2_LAST = FN_RULE_LINALG2_FIRST + 29
comptime _MATMUL = FN_RULE_LINALG2_FIRST
comptime _TRIANGULAR = FN_RULE_LINALG2_FIRST + 1
comptime _CHO_FACTOR = FN_RULE_LINALG2_FIRST + 2
comptime _CHO_SOLVE = FN_RULE_LINALG2_FIRST + 3
comptime _LU = FN_RULE_LINALG2_FIRST + 4
comptime _LU_FACTOR = FN_RULE_LINALG2_FIRST + 5
comptime _LU_SOLVE = FN_RULE_LINALG2_FIRST + 6
comptime _QR = FN_RULE_LINALG2_FIRST + 7
comptime _PINV = FN_RULE_LINALG2_FIRST + 8
comptime _PINVH = FN_RULE_LINALG2_FIRST + 9
comptime _COND = FN_RULE_LINALG2_FIRST + 10
comptime _EXPM = FN_RULE_LINALG2_FIRST + 11
comptime _SQRTM = FN_RULE_LINALG2_FIRST + 12
comptime _POLAR = FN_RULE_LINALG2_FIRST + 13
comptime _SYLVESTER = FN_RULE_LINALG2_FIRST + 14
comptime _LYAPUNOV = FN_RULE_LINALG2_FIRST + 15
comptime _DISCRETE = FN_RULE_LINALG2_FIRST + 16
comptime _BANDED = FN_RULE_LINALG2_FIRST + 17
comptime _BANDED_POS = FN_RULE_LINALG2_FIRST + 18
comptime _SOLVE_TOEPLITZ = FN_RULE_LINALG2_FIRST + 19
comptime _SOLVE_CIRCULANT = FN_RULE_LINALG2_FIRST + 20
comptime _TOEPLITZ = FN_RULE_LINALG2_FIRST + 21
comptime _CIRCULANT = FN_RULE_LINALG2_FIRST + 22
comptime _HANKEL = FN_RULE_LINALG2_FIRST + 23
comptime _CONVOLUTION = FN_RULE_LINALG2_FIRST + 24
comptime _BLOCK_DIAG = FN_RULE_LINALG2_FIRST + 25
comptime _KHATRI_RAO = FN_RULE_LINALG2_FIRST + 26

#: a session operation the kit has no method for: slices of a tensor at the numbers an ids tensor holds
#: (autograd/ops_api.mojo OPS_TAKE; not imported: ops_api imports the rules)
comptime _OP_TAKE = 41
#: the number of R in the answer of qr's mode 'r', which is the tuple (R,): part 0 of output 1 of 3
#: (autograd/function_node.mojo `fn_outputs`, THE NUMBERS)
comptime _R_ALONE = 4


def fn_linalg2_find(name: String) -> Int:
    """The rule of linalg function `name` in this module, -1 for none. Once per function node per session."""
    if not name.startswith("linalg."):
        return -1
    if name == "linalg.matmul":
        return _MATMUL
    if name == "linalg.solve_triangular":
        return _TRIANGULAR
    if name == "linalg.cho_factor":
        return _CHO_FACTOR
    if name == "linalg.cho_solve":
        return _CHO_SOLVE
    if name == "linalg.lu":
        return _LU
    if name == "linalg.lu_factor":
        return _LU_FACTOR
    if name == "linalg.lu_solve":
        return _LU_SOLVE
    if name == "linalg.qr":
        return _QR
    if name == "linalg.pinv":
        return _PINV
    if name == "linalg.pinvh":
        return _PINVH
    if name == "linalg.cond":
        return _COND
    if name == "linalg.expm":
        return _EXPM
    if name == "linalg.sqrtm":
        return _SQRTM
    if name == "linalg.polar":
        return _POLAR
    if name == "linalg.solve_sylvester":
        return _SYLVESTER
    if name == "linalg.solve_continuous_lyapunov":
        return _LYAPUNOV
    if name == "linalg.solve_discrete_lyapunov":
        return _DISCRETE
    if name == "linalg.solve_banded":
        return _BANDED
    if name == "linalg.solveh_banded":
        return _BANDED_POS
    if name == "linalg.solve_toeplitz":
        return _SOLVE_TOEPLITZ
    if name == "linalg.solve_circulant":
        return _SOLVE_CIRCULANT
    if name == "linalg.toeplitz":
        return _TOEPLITZ
    if name == "linalg.circulant":
        return _CIRCULANT
    if name == "linalg.hankel":
        return _HANKEL
    if name == "linalg.convolution_matrix":
        return _CONVOLUTION
    if name == "linalg.block_diag":
        return _BLOCK_DIAG
    if name == "linalg.khatri_rao":
        return _KHATRI_RAO
    return -1


def fn_linalg2_words(name: String) -> String:
    """What the rule of linalg function `name` serves, for the refusal of what it does not; empty: every argument, or a
    function without a rule here. Error path only."""
    var rule = fn_linalg2_find(name)
    if rule < 0:
        return String("")
    if rule == _MATMUL:
        return String(". Its rule serves a and b, arrays that hold an element")
    if rule == _TRIANGULAR or rule == _CHO_SOLVE:
        return String(". Its rule serves the matrix (two dimensions or more) and b (one or more)")
    if rule == _CHO_FACTOR or rule == _PINV or rule == _LU_FACTOR or rule == _LU or rule == _COND or rule == _POLAR:
        return String(". Its rule serves a matrix of two dimensions or more, or a stack of them")
    if rule == _LU_SOLVE:
        return String(". Its rule serves lu, a and b, given as the arrays lu and piv (with a and pair), not as lu_and_piv")
    if rule == _QR:
        return (String(". Its rule serves R, and Q for mode 'economic' or for an a with no more rows than columns; not mode ")
                + "'raw', nor the columns mode 'full' adds to Q, which are any basis of the rest")
    if rule == _SOLVE_CIRCULANT:
        return String(". Its rule serves c and b, real arrays of one dimension or more")
    if rule == _SOLVE_TOEPLITZ:
        return String(". Its rule serves c, r and b, real arrays of one dimension or more")
    if rule == _SQRTM:
        return String(". Its rule serves a real A whose square root is real (no negative eigenvalue)")
    if rule == _EXPM:
        return String(". Its rule serves a real A")
    if rule >= _TOEPLITZ:
        return String(". Its rule serves every real array it is given")
    return String(". Its rule serves every array it is given, real matrices of two dimensions or more")


def fn_linalg2_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note)."""
    if call.complex:
        return False
    if rule == _MATMUL:
        return _matmul(call, r)
    if rule == _TRIANGULAR:
        return _triangular(call, r)
    if rule == _CHO_SOLVE:
        return _cho_solve(call, r)
    if rule == _LU_SOLVE:
        return _lu_solve(call, r)
    if rule == _SYLVESTER:
        return _sylvester(call, r)
    if rule == _LYAPUNOV or rule == _DISCRETE:
        return _lyapunov(call, r, rule == _DISCRETE)
    if rule == _BANDED or rule == _BANDED_POS:
        return _banded(call, r, rule == _BANDED_POS)
    if rule == _SOLVE_TOEPLITZ:
        return _solve_toeplitz(call, r)
    if rule == _SOLVE_CIRCULANT:
        return _solve_circulant(call, r)
    if rule == _TOEPLITZ or rule == _HANKEL:
        return _two_lines(call, r, rule == _HANKEL)
    if rule == _BLOCK_DIAG:
        return _block_diag(call, r)
    if rule == _KHATRI_RAO:
        return _khatri_rao(call, r)
    # the functions of one array
    if len(call.array_keys) != 1 or call.array_inputs[0] != 0 or call.in_ids[0]:
        return False
    if rule == _CIRCULANT:
        return _circulant(call, r)
    if rule == _CONVOLUTION:
        return _convolution(call, r)
    if rule == _EXPM:
        return _expm(call, r)
    if rule == _SQRTM:
        return _sqrtm(call, r)
    if call.in_shapes[0].ndim < 2:
        return False
    if rule == _CHO_FACTOR:
        return call.output == 0 and _cholesky(call, r)
    if rule == _LU:
        return _lu(call, r)
    if rule == _LU_FACTOR:
        return _lu_factor(call, r)
    if rule == _QR:
        return _qr(call, r)
    if rule == _PINV:
        return _pinv(call, r)
    if rule == _PINVH:
        return _pinvh(call, r)
    if rule == _COND:
        return _cond(call, r)
    if rule == _POLAR:
        return _polar(call, r)
    return False


# ---------------------------------------------------------------- shared steps

def _lead_of(shape: ShapeN, core: Int) -> List[Int]:
    """The extents of `shape` before its last `core` axes."""
    var dims = List[Int]()
    for k in range(shape.ndim - core):  # small-loop(the tensor's axes: at most 8)
        dims.append(shape.d[k])
    return dims^


def _keep_ids(mut r: RuleBuild, k: Int, dims: List[Int]) raises -> Int:
    """Visible output k of the call, an array of whole numbers, for the backward (`RuleBuild.keep_output` keeps floats)."""
    var v = r.forward.output(r.n, k, dims)
    r.forward.answer(v)
    r.saved.append(len(r.forward.p.outs) - 1)
    return r.backward.input(r.forward.shapes[v], True)


def _transposed(call: RuleCall) -> Bool:
    """The `trans` of a solve: 'T', 'C', 1 or 2."""
    if call.is_text("trans"):
        return call.text("trans", String("N")) != "N"
    return call.whole("trans", 0) != 0


def _triangle(mut p: RuleProgram, v: Int, lower: Bool, strict: Bool) raises -> Int:
    """The lower (upper) triangle of the square v, without its diagonal for `strict`; 0 elsewhere."""
    var kind = RULE_GE if lower else RULE_LE
    if strict:
        kind = RULE_GT if lower else RULE_LT
    var kept = p.pattern(p.dim(v, -1), kind)
    return p.mul(v, kept)


def _solved_by(mut p: RuleProgram, t: Int, b: Int, lower: Bool, transposed: Bool, unit: Bool) raises -> Int:
    """linalg.solve_triangular of the triangular t and the matrix b, whose stack is t's or the whole broadcast one."""
    var members = (rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1) + ", \"trans\": "
                   + String(1 if transposed else 0) + ", \"lower\": " + _truth_text(lower) + ", \"unit_diagonal\": "
                   + _truth_text(unit))
    var shape = p.dims(b)
    return p.call(String("linalg.solve_triangular"), [t, b], members, shape)


def _over_upper(mut p: RuleProgram, v: Int, u: Int) raises -> Int:
    """v u^-T of an upper triangular u."""
    var turned = p.transpose(v)
    var solved = _solved_by(p, u, turned, False, False, False)
    return p.transpose(solved)


def _exchanged(mut p: RuleProgram, piv: Int, v: Int, back: Bool) raises -> Int:
    """P v (`back`: P' v) of the row interchanges `piv` that linalg.lu_factor answers: linalg.lu_solve with the factor I,
    which leaves the interchanges alone (P I I x = v is x = P' v)."""
    var n = p.dim(v, -2)
    var eye = p.pattern(n, RULE_EQ)
    var members = (rule_mark(String("lu"), 0) + ", " + rule_mark(String("piv"), 1) + ", " + rule_mark(String("b"), 2)
                   + ", \"trans\": " + String(0 if back else 1))
    var shape = p.dims(v)
    return p.call(String("linalg.lu_solve"), [eye, piv, v], members, shape)


def _one_hot(mut p: RuleProgram, ids: Int, n: Int) raises -> Int:
    """(..., R, n): 1.0 in row i at column ids[i], of the whole numbers `ids` (..., R)."""
    var numbers = p.values(ids, True)
    var rows = p.reshape(numbers, _with(p.lead(ids, 1), p.dim(ids, -1), 1))
    var from_one = p.add(rows, p.number(rows, Float32(1)))
    # the column numbers, counted from 1
    var ones = p.full([1, n], Float32(1))
    var shape = p.shapes[ones]
    var columns = p.node(_CUMSUM, [ones], [1, 0, 0], List[Float32](), shape)
    return p.compare(RULE_EQ, from_one, columns)


def _zero_pivot(mut p: RuleProgram, u: Int) raises -> Int:
    """1.0 for each 0 on the diagonal of the square u."""
    var n = p.dim(u, -1)
    var on = p.pattern(n, RULE_EQ)
    var one = p.number(u, Float32(1))
    var diagonal = p.pick(on, u, one)
    var zero = p.number(u, Float32(0))
    return p.compare(RULE_EQ, diagonal, zero)


def _finite_part(mut p: RuleProgram, v: Int) raises -> Int:
    """v with 0 for what is not finite: a guard asks a function that refuses such a matrix only about finite ones."""
    var zero = p.number(v, Float32(0))
    var itself = p.sub(v, v)  # 0, and not a number for an infinity or a NaN
    var finite = p.compare(RULE_EQ, itself, zero)
    return p.pick(finite, v, zero)


def _sheared(mut p: RuleProgram, v: Int, left: Int, width: Int) raises -> Int:
    """(..., R, width): word (r, c) is v[r, c + r - left] of v (..., R, N), 0 past its ends. The rows, W words each with
    their zeros, are read again as rows of W + 1."""
    var rows = p.dim(v, -2)
    var wide = width + rows - 1
    var padded = p.pad(v, -1, left, wide - left - p.dim(v, -1))
    var lead = p.lead(v, 2)
    var flat = p.reshape(padded, _with(lead, rows * wide))
    var longer = p.pad(flat, -1, 0, rows)
    var table = p.reshape(longer, _with(lead, rows, wide + 1))
    return p.narrow(table, -1, 0, width)


def _diagonal_sums(mut p: RuleProgram, g: Int) raises -> Int:
    """(..., M + N - 1): word t is the sum of g (..., M, N) over the places (i, j) with j - i = t - (M - 1)."""
    var m = p.dim(g, -2)
    var count = m + p.dim(g, -1) - 1
    var lined = _sheared(p, g, m - 1, count)
    var total = p.sum(lined, [p.rank(lined) - 2])
    return p.reshape(total, _with(p.lead(g, 2), count))


def _backwards(mut p: RuleProgram, v: Int) -> Int:
    """v read from the end of its last axis."""
    var axes: List[Int] = [p.rank(v) - 1]
    return p.flip(v, axes)


def _without_first(mut p: RuleProgram, v: Int) raises -> Int:
    """v with 0 in the first place of its last axis."""
    return p.ends(v, -1, Float32(0), Float32(1), Float32(1))


def _lag_sums(mut p: RuleProgram, a: Int, b: Int) raises -> Int:
    """(..., 2 n - 1): word t is the sum over i of a[i] b[i - (t - (n - 1))], of a and b of one shape (..., n), each line of
    a with its own of b: signal.fftconvolve with b read backwards."""
    var last = p.rank(a) - 1
    var turned = _backwards(p, b)
    var dims = p.dims(a)
    dims[last] = 2 * dims[last] - 1
    var axes: List[Int] = [last]
    var members = (rule_mark(String("in1"), 0) + ", " + rule_mark(String("in2"), 1) + ", \"mode\": \"full\", \"axes\": "
                   + rule_axes_text(axes))
    return p.call(String("signal.fftconvolve"), [a, turned], members, dims)


def _lines_of(mut p: RuleProgram, a: Int, b: Int) raises -> Int:
    """`_lag_sums` of each column of a and b (..., n, K), added over the columns: (..., 2 n - 1)."""
    var n = p.dim(a, -2)
    var sums = _lag_sums(p, p.transpose(a), p.transpose(b))
    var total = p.sum(sums, [p.rank(sums) - 2])
    return p.reshape(total, _with(p.lead(a, 2), 2 * n - 1))


# ---------------------------------------------------------------- products and triangular solves

def _matmul(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ia = call.array("a")
    var ib = call.array("b")
    if len(call.array_keys) != 2 or ia < 0 or ib < 0:
        return False
    var ra = call.in_shapes[ia].ndim
    var rb = call.in_shapes[ib].ndim
    if ra < 1 or rb < 1 or call.in_shapes[ia].count() == 0 or call.in_shapes[ib].count() == 0:
        return False
    var ta = call.truth("transpose_a", False)
    var tb = call.truth("transpose_b", False)
    var a = r.keep_input(ia) if r.wants(ib) else -1
    var b = r.keep_input(ib) if r.wants(ia) else -1
    var g = r.gradient()
    # the product with the axis a 1-D operand dropped from it
    var rows = 1
    if ra > 1:
        rows = call.in_shapes[ia].d[ra - 1 if ta else ra - 2]
    var columns = 1
    if rb > 1:
        columns = call.in_shapes[ib].d[rb - 2 if tb else rb - 1]
    var lead = _lead_of(call.out_shape, (1 if ra > 1 else 0) + (1 if rb > 1 else 0))
    g = r.backward.reshape(g, _with(lead, rows, columns))
    if r.wants(ia):
        b = r.backward.values(b, call.in_ids[ib])
        var bm = _column(r.backward, b, rb == 1)
        if not tb:
            bm = r.backward.transpose(bm)
        var da = r.backward.matmul(g, bm)
        if ta:
            da = r.backward.transpose(da)
        r.give(ia, da)  # (a row's own axis of 1 is summed away with the stack's)
    if r.wants(ib):
        a = r.backward.values(a, call.in_ids[ia])
        if ra == 1:
            a = r.backward.reshape(a, [1, call.in_shapes[ia].d[0]])
        if not ta:
            a = r.backward.transpose(a)
        var db = r.backward.matmul(a, g)
        if tb:
            db = r.backward.transpose(db)
        if rb == 1:
            db = r.backward.reshape(db, _with(r.backward.lead(db, 2), call.in_shapes[ib].d[0]))
        r.give(ib, db)
    return True


def _triangular(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ia = call.array("a")
    var ib = call.array("b")
    if len(call.array_keys) != 2 or ia < 0 or ib < 0 or call.in_shapes[ia].ndim < 2 or call.in_shapes[ib].ndim < 1:
        return False
    var vector = call.in_shapes[ib].ndim == 1
    var transposed = _transposed(call)
    var lower = call.truth("lower", False)
    var unit = call.truth("unit_diagonal", False)
    var a = r.keep_input(ia)
    var y = r.keep_answer() if r.wants(ia) else -1
    var g = r.gradient()
    var right = _column(r.backward, g, vector)
    var z = _solved_by(r.backward, a, right, lower, not transposed, unit)
    if r.wants(ia):
        var x = _column(r.backward, y, vector)
        var product: Int
        if transposed:
            product = r.backward.matmul(x, r.backward.transpose(z))
        else:
            product = r.backward.matmul(z, r.backward.transpose(x))
        var whole = r.backward.scale(product, Float32(-1))
        var part = _triangle(r.backward, whole, lower, unit)
        r.give(ia, part)
    if r.wants(ib):
        var answer_shape = r.backward.dims(g)
        var db = r.backward.reshape(z, answer_shape)
        r.give(ib, db)
    return True


def _cho_solve(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ic = call.array("c")
    var ib = call.array("b")
    if len(call.array_keys) != 2 or ic < 0 or ib < 0 or call.in_shapes[ic].ndim < 2 or call.in_shapes[ib].ndim < 1:
        return False
    var vector = call.in_shapes[ib].ndim == 1
    var lower = call.truth("lower", False)
    var c = r.keep_input(ic)
    var y = r.keep_answer() if r.wants(ic) else -1
    var g = r.gradient()
    var right = _column(r.backward, g, vector)
    var shape = r.backward.dims(right)
    # (the matrix is symmetric: its solve is its own adjoint)
    var z = r.backward.call(String("linalg.cho_solve"), [c, right],
                            rule_mark(String("c"), 0) + ", " + rule_mark(String("b"), 1) + ", \"lower\": "
                            + _truth_text(lower), shape)
    if r.wants(ic):
        var x = _column(r.backward, y, vector)
        var one = r.backward.matmul(z, r.backward.transpose(x))
        var both = r.backward.add(one, r.backward.transpose(one))
        var factor = _triangle(r.backward, c, lower, False)
        var product: Int
        if lower:
            product = r.backward.matmul(both, factor)
        else:
            product = r.backward.matmul(factor, both)
        var whole = r.backward.scale(product, Float32(-1))
        var part = _triangle(r.backward, whole, lower, False)
        r.give(ic, part)
    if r.wants(ib):
        var answer_shape = r.backward.dims(g)
        var db = r.backward.reshape(z, answer_shape)
        r.give(ib, db)
    r.refuse_answer(False, String("the solution is not finite: the factor has a 0 on its diagonal, or the solution is beyond ")
                    + "float32's range")
    return True


# ---------------------------------------------------------------- LU

comptime _PIVOT_WORDS = "a pivot is 0, and the rule divides by the pivots"


def _lu_middle(mut p: RuleProgram, l: Int, u: Int, gl: Int, gu: Int) raises -> Int:
    """low(L' GL) + upp(GU U') of the square parts (-1: a factor whose gradient is 0; module note)."""
    var phi = -1
    if gl >= 0:
        var product = p.matmul(p.transpose(l), gl)
        phi = _triangle(p, product, True, True)
    if gu >= 0:
        var product = p.matmul(gu, p.transpose(u))
        var upper = _triangle(p, product, False, False)
        phi = upper if phi < 0 else p.add(phi, upper)
    return phi


def _lu(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Outputs: 0 p (absent with permute_l), 1 l (..., M, K), 2 u (..., K, N)."""
    if call.output == 0:
        _ = r.gradient()  # the permutation is constant while the pivots are the ones the call chose: gradient 0
        return True
    if call.output != 1 and call.output != 2:
        return False
    var of_l = call.output == 1
    var permuted = call.truth("permute_l", False)
    var indices = call.truth("p_indices", False)
    var rank = call.in_shapes[0].ndim
    var lead = _lead_of(call.in_shapes[0], 2)
    var m = call.in_shapes[0].d[rank - 2]
    var n = call.in_shapes[0].d[rank - 1]
    var k = min(m, n)
    var l_shape = _with(lead, m, k)
    var u_shape = _with(lead, k, n)
    var l = r.keep_answer() if of_l else r.keep_output(1, l_shape)
    var u = r.keep_output(2, u_shape) if of_l else r.keep_answer()
    var order: Int
    if permuted:
        order = r.keep_input(0)
    elif indices:
        order = _keep_ids(r, 0, _with(lead, m))
    else:
        order = r.keep_output(0, _with(lead, m, m))
    var g = r.gradient()
    if permuted:
        # the call answered P L and no P: the same factors once more, with P apart
        order = r.backward.call(String("linalg.lu"), [order], rule_mark(String("a"), 0), _with(lead, m, m))
        l = r.backward.output(order, 1, l_shape)
        if of_l:
            g = r.backward.matmul(r.backward.transpose(order), g)
    var l1 = r.backward.narrow(l, -2, 0, k)
    var u1 = r.backward.narrow(u, -1, 0, k)
    var phi: Int
    var past = -1  # the gradient of U's columns past K
    if of_l:
        phi = _lu_middle(r.backward, l1, u1, r.backward.narrow(g, -2, 0, k), -1)
        if m > k:
            var below = r.backward.narrow(g, -2, k, m - k)
            var l2 = r.backward.narrow(l, -2, k, m - k)
            var product = r.backward.matmul(r.backward.transpose(l2), below)
            phi = r.backward.sub(phi, _triangle(r.backward, product, False, False))
    else:
        phi = _lu_middle(r.backward, l1, u1, -1, r.backward.narrow(g, -1, 0, k))
        if n > k:
            past = r.backward.narrow(g, -1, k, n - k)
            var u2 = r.backward.narrow(u, -1, k, n - k)
            var product = r.backward.matmul(past, r.backward.transpose(u2))
            phi = r.backward.sub(phi, _triangle(r.backward, product, True, True))
    # P' dA, by its rows above and below K and its columns before and past it
    var top = _solved_by(r.backward, l1, phi, True, True, True)
    if m > k:
        if of_l:
            top = r.backward.join([top, r.backward.narrow(g, -2, k, m - k)], -2)
        else:
            top = r.backward.pad(top, -2, 0, m - k)
    var d = _over_upper(r.backward, top, u1)
    if n > k:
        if of_l:
            d = r.backward.pad(d, -1, 0, n - k)
        else:
            d = r.backward.join([d, _solved_by(r.backward, l1, past, True, True, True)], -1)
    if not indices or permuted:
        d = r.backward.matmul(order, d)
    elif len(lead) == 0:
        # a = l[p, :] @ u: row i of a is row p[i] of the product
        var axis: List[Int] = [0]
        var shape = r.backward.shapes[d]
        d = r.backward.node(_OP_TAKE, [d, order], axis, List[Float32](), shape)
    else:
        d = r.backward.matmul(_one_hot(r.backward, order, m), d)
    r.give(0, d)
    var factor = r.guard.output(r.n, 2, u_shape) if of_l else r.n
    var flag = _zero_pivot(r.guard, r.guard.narrow(factor, -1, 0, k))
    r.refuse_if(flag, String(_PIVOT_WORDS))
    return True


def _lu_factor(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Outputs: 0 lu, 1 piv, 2 singular, 3 pair, 4 a (the matrix itself, when pair is 1)."""
    if call.output == 4:
        var g = r.gradient()
        r.give(0, g)
        return True
    if call.output != 0:
        return False
    var rank = call.in_shapes[0].ndim
    var n = call.in_shapes[0].d[rank - 1]
    var lu = r.keep_answer()
    var piv = _keep_ids(r, 1, _with(_lead_of(call.in_shapes[0], 2), n))
    var g = r.gradient()
    var l = r.backward.add(_triangle(r.backward, lu, True, True), r.backward.pattern(n, RULE_EQ))
    var u = _triangle(r.backward, lu, False, False)
    # (each product reads only its own factor's places of G)
    var phi = _lu_middle(r.backward, l, u, g, g)
    var top = _solved_by(r.backward, lu, phi, True, True, True)
    var d = _over_upper(r.backward, top, lu)
    var da = _exchanged(r.backward, piv, d, False)
    r.give(0, da)
    var flag = _zero_pivot(r.guard, r.n)
    r.refuse_if(flag, String(_PIVOT_WORDS))
    return True


def _lu_solve(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var il = call.array("lu")
    var ip = call.array("piv")
    var ib = call.array("b")
    var ia = call.array("a")
    if il < 0 or ip < 0 or ib < 0 or len(call.array_keys) != (3 if ia < 0 else 4) or call.at("lu_and_piv") >= 0:
        return False
    if call.in_shapes[il].ndim < 2 or call.in_shapes[ip].ndim < 1 or call.in_shapes[ib].ndim < 1 or not call.in_ids[ip]:
        return False
    var vector = call.in_shapes[ib].ndim == 1
    var transposed = _transposed(call)
    # the refining solve of a pair (x_decomp/qfix.mojo LU_QFIX: a fast library's, and not for trans)
    var refined = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and call.whole("pair", 0) != 0 and not transposed
    var of_a = refined and r.wants(ia)
    var of_lu = r.wants(il) and not refined
    var lu = r.keep_input(il)
    var piv = r.keep_input(ip)
    var y = r.keep_answer() if of_a or of_lu else -1
    var g = r.gradient()
    var right = _column(r.backward, g, vector)
    var shape = r.backward.dims(right)
    var z = r.backward.call(String("linalg.lu_solve"), [lu, piv, right],
                            rule_mark(String("lu"), 0) + ", " + rule_mark(String("piv"), 1) + ", "
                            + rule_mark(String("b"), 2) + ", \"trans\": " + String(0 if transposed else 1), shape)
    if of_a or of_lu:
        var x = _column(r.backward, y, vector)
        if of_a:
            var product = r.backward.matmul(z, r.backward.transpose(x))
            var da = r.backward.scale(product, Float32(-1))
            r.give(ia, da)
        else:
            var words = r.backward.values(lu, call.in_ids[il])
            var n = r.backward.dim(words, -1)
            var low = _triangle(r.backward, words, True, True)
            var l = r.backward.add(low, r.backward.pattern(n, RULE_EQ))
            var u = _triangle(r.backward, words, False, False)
            var first = x if transposed else z
            var second = z if transposed else x
            var t = _exchanged(r.backward, piv, first, True)
            var us = r.backward.matmul(u, second)
            var dl = r.backward.matmul(t, r.backward.transpose(us))
            var lt = r.backward.matmul(r.backward.transpose(l), t)
            var du = r.backward.matmul(lt, r.backward.transpose(second))
            var both = r.backward.add(_triangle(r.backward, dl, True, True), _triangle(r.backward, du, False, False))
            var less = r.backward.scale(both, Float32(-1))
            r.give(il, less)
    if r.wants(ib):
        var answer_shape = r.backward.dims(g)
        var db = r.backward.reshape(z, answer_shape)
        r.give(ib, db)
    var factor = r.guard.values(il, call.in_ids[il])
    var flag = _zero_pivot(r.guard, factor)
    r.refuse_if(flag, String("a pivot of lu is 0, where the solve answers 0 in the place of a quotient"))
    return True


# ---------------------------------------------------------------- QR

def _qr(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Outputs: 0 Q, 1 R, 2 P; of mode 'r' without pivoting: R alone, number `_R_ALONE`."""
    var mode = call.text("mode", String("full"))
    if mode == "raw":
        return False
    var alone = mode == "r"
    var full = mode == "full" or mode == "qr"
    var pivoting = call.truth("pivoting", False)
    var of_q = not alone and call.output == 0
    if not of_q and call.output != 1 and not (alone and call.output == _R_ALONE):
        return False
    var rank = call.in_shapes[0].ndim
    var lead = _lead_of(call.in_shapes[0], 2)
    var m = call.in_shapes[0].d[rank - 2]
    var n = call.in_shapes[0].d[rank - 1]
    var k = min(m, n)
    if of_q and full and m > n:
        return False  # the columns past N are any basis of the rest
    var r_shape = _with(lead, m if full or alone else k, n)
    var a = -1
    var q = -1
    var rr = -1
    var order = -1
    if alone:
        a = r.keep_input(0)
    else:
        q = r.keep_answer() if of_q else r.keep_output(0, _with(lead, m, m if full else k))
        rr = r.keep_output(1, r_shape) if of_q else r.keep_answer()
        if pivoting:
            order = _keep_ids(r, 2, _with(lead, n))
    var g = r.gradient()
    if alone:
        # the call answered R without Q
        q = r.backward.call(String("linalg.qr"), [a], rule_mark(String("a"), 0) + ", \"mode\": \"economic\", \"pivoting\": "
                            + _truth_text(pivoting), _with(lead, m, k))
        rr = r.backward.output(q, 1, _with(lead, k, n))
        if pivoting:
            order = r.backward.output(q, 2, _with(lead, n))
    q = r.backward.narrow(q, -1, 0, k)
    rr = r.backward.narrow(rr, -2, 0, k)
    var r1 = r.backward.narrow(rr, -1, 0, k)
    var middle = -1    # M = R GR' - GQ' Q
    var outer = -1     # GQ, with A2 GR2' of a wide matrix
    var past = -1      # GR2, the gradient of R's columns past K
    if of_q:
        outer = g
    else:
        var gr = r.backward.narrow(g, -2, 0, k)
        middle = r.backward.matmul(r1, r.backward.transpose(r.backward.narrow(gr, -1, 0, k)))
        if n > k:
            past = r.backward.narrow(gr, -1, k, n - k)
            var a2 = r.backward.matmul(q, r.backward.narrow(rr, -1, k, n - k))
            outer = r.backward.matmul(a2, r.backward.transpose(past))
    if outer >= 0:
        var product = r.backward.matmul(r.backward.transpose(outer), q)
        middle = r.backward.scale(product, Float32(-1)) if middle < 0 else r.backward.sub(middle, product)
    var low = _triangle(r.backward, middle, True, True)
    var on = r.backward.mul(middle, r.backward.pattern(k, RULE_EQ))
    var mirrored = r.backward.add(r.backward.add(low, r.backward.transpose(low)), on)
    var core = r.backward.matmul(q, mirrored)
    if outer >= 0:
        core = r.backward.add(core, outer)
    var d = _over_upper(r.backward, core, r1)
    if n > k:
        if past >= 0:
            d = r.backward.join([d, r.backward.matmul(q, past)], -1)
        else:
            d = r.backward.pad(d, -1, 0, n - k)
    if pivoting:
        # column j of the factored matrix is column P[j] of a
        d = r.backward.matmul(d, _one_hot(r.backward, order, n))
    r.give(0, d)
    var factor = r.guard.output(r.n, 1, r_shape) if of_q else r.n
    var square = r.guard.narrow(r.guard.narrow(factor, -2, 0, k), -1, 0, k)
    var kept = r.guard.mul(square, r.guard.pattern(k, RULE_EQ))
    var diagonal = r.guard.reshape(r.guard.sum(kept, [rank - 2]), _with(lead, k))
    var flag = _zero_values(r.guard, diagonal, max(m, n))  # (R's diagonal is not negative: linalg.qr's sign rule)
    r.refuse_if(flag, String("R has a 0 on its diagonal to float32's precision (the columns it factors depend on each ")
                + "other), where Q and R have no derivative")
    return True


# ---------------------------------------------------------------- the pseudo-inverses and the condition number

comptime _RANK_WORDS = "the matrix has less than full rank by the function's cutoff, where the pseudo-inverse jumps"


def _pinv(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    if call.output != 0:
        return False
    var rank = call.in_shapes[0].ndim
    var m = call.in_shapes[0].d[rank - 2]
    var n = call.in_shapes[0].d[rank - 1]
    var a = r.keep_input(0) if m != n else -1
    var b = r.keep_answer()
    var g = r.gradient()
    var b_turned = r.backward.transpose(b)
    var left = r.backward.matmul(b_turned, g)
    var product = r.backward.matmul(left, b_turned)
    var da = r.backward.scale(product, Float32(-1))
    if m != n:
        var g_turned = r.backward.transpose(g)
        var term: Int
        if m > n:
            term = r.backward.matmul(g_turned, r.backward.matmul(b, b_turned))
            var inside = r.backward.matmul(a, r.backward.matmul(b, term))
            term = r.backward.sub(term, inside)
        else:
            term = r.backward.matmul(r.backward.matmul(b_turned, b), g_turned)
            var inside = r.backward.matmul(r.backward.matmul(term, b), a)
            term = r.backward.sub(term, inside)
        da = r.backward.add(da, term)
    r.give(0, da)
    # the rank the cutoff kept is the trace of a B: no second factorization
    var each = r.guard.mul(0, r.guard.transpose(r.n))
    _refuse_rank(r, each, rank, min(m, n))
    return True


def _refuse_rank(mut r: RuleBuild, each: Int, rank: Int, full: Int) raises:
    """No derivative where the values `each` of the guard, added over a matrix, give less than `full` (the trace of a
    projection: a whole number to rounding)."""
    var trace = r.guard.sum(each, [rank - 2, rank - 1])
    var least = r.guard.number(trace, Float32(full) - Float32(0.5))
    var enough = r.guard.compare(RULE_GE, trace, least)
    var zero = r.guard.number(trace, Float32(0))
    var flag = r.guard.compare(RULE_EQ, enough, zero)  # (a NaN is not enough)
    r.refuse_if(flag, String(_RANK_WORDS))


def _pinvh(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    if call.output != 0:
        return False
    var rank = call.in_shapes[0].ndim
    var n = call.in_shapes[0].d[rank - 1]
    var lower = call.truth("lower", True)
    var b = r.keep_answer()
    var g = r.gradient()
    var left = r.backward.matmul(b, g)
    var product = r.backward.matmul(left, b)
    var whole = r.backward.scale(product, Float32(-1))
    var part = _read_part(r.backward, whole, _SYMMETRIC, lower)
    r.give(0, part)
    # the trace of A B, A's other triangle standing for this one: twice the places beside the diagonal
    var read_once = _triangle(r.guard, 0, lower, False)
    var beside = _triangle(r.guard, 0, lower, True)
    var twice = r.guard.add(read_once, beside)
    var each = r.guard.mul(twice, r.n)
    _refuse_rank(r, each, rank, n)
    return True


def _norm_text(call: RuleCall) -> String:
    """cond's p as the JSON of linalg.norm's ord."""
    var word = call.text("p", String(""))
    if word == "":
        return _number_text(call.real("p", 2.0))
    return String("\"nuc\"") if word == "nuc" else String("\"fro\"")


def _matrix_norm(mut p: RuleProgram, v: Int, order: String) raises -> Int:
    """linalg.norm of each matrix of v, (..., 1, 1)."""
    var rank = p.rank(v)
    var axes: List[Int] = [rank - 2, rank - 1]
    var members = (rule_mark(String("a"), 0) + ", \"ord\": " + order + ", \"axis\": " + rule_axes_text(axes)
                   + ", \"keepdims\": true")
    return p.call(String("linalg.norm"), [v], members, _with(p.lead(v, 2), 1, 1))


def _norm_slope(mut p: RuleProgram, v: Int, size: Int, word: String, order: Float64) raises -> Int:
    """The gradient of the norm `size` of each matrix of v: v / size (Frobenius), U Vh ('nuc'), the signs of the one column
    (row) whose sum is the norm (1, -1, inf, -inf)."""
    if word == "nuc":
        var parts = _thin_svd(p, v)
        return p.matmul(parts[0], parts[2])
    if word != "":
        return p.div(v, size)
    var rank = p.rank(v)
    var by_column = order == 1.0 or order == -1.0
    var chosen = _extreme_lines(p, v, rank - 2 if by_column else rank - 1, rank - 1 if by_column else rank - 2, order < 0.0)
    return p.mul(p.sign(v), chosen)


def _cond(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var word = call.text("p", String(""))
    var order = call.real("p", 2.0)
    var rank = call.in_shapes[0].ndim
    var lead = _lead_of(call.in_shapes[0], 2)
    var m = call.in_shapes[0].d[rank - 2]
    var n = call.in_shapes[0].d[rank - 1]
    var k = min(m, n)
    var singular = String("the matrix is singular, or its condition number is beyond float32's range")
    var one_each = _with(lead, 1, 1)
    if word == "" and (order == 2.0 or order == -2.0):
        if k == 1:
            _ = r.gradient()  # one singular value: the number is 1 for every matrix but 0
            r.refuse_answer(False, singular)
            return True
        var x = r.keep_input(0)
        var g = r.gradient()
        var parts = _thin_svd(r.backward, x)
        var top = r.backward.matmul(r.backward.narrow(parts[0], -1, 0, 1), r.backward.narrow(parts[2], -2, 0, 1))
        var bottom = r.backward.matmul(r.backward.narrow(parts[0], -1, k - 1, 1), r.backward.narrow(parts[2], -2, k - 1, 1))
        var largest = r.backward.reshape(r.backward.narrow(parts[1], -1, 0, 1), one_each)
        var least = r.backward.reshape(r.backward.narrow(parts[1], -1, k - 1, 1), one_each)
        # y = above / under: dy = (d above - y d under) / under
        var above = top if order > 0.0 else bottom
        var under = bottom if order > 0.0 else top
        var divisor = least if order > 0.0 else largest
        var ratio = r.backward.div(largest if order > 0.0 else least, divisor)
        var change = r.backward.sub(above, r.backward.mul(under, ratio))
        var weight = r.backward.div(r.backward.reshape(g, one_each), divisor)
        var dx = r.backward.mul(change, weight)
        r.give(0, dx)
        var known = _finite_part(r.guard, 0)
        var values = r.guard.call(String("linalg.svdvals"), [known], rule_mark(String("a"), 0), _with(lead, k))
        var pairs = _equal_pairs(r.guard, values, max(m, n))
        var ends = _either(r.guard, r.guard.narrow(pairs, -2, 0, 1), r.guard.narrow(pairs, -2, k - 1, 1))
        var none = r.guard.narrow(_zero_values(r.guard, values, max(m, n)), -1, k - 1, 1)
        var bad = r.bad_answer(False)
        var flag = _either(r.guard, _either(r.guard, ends, none), bad)
        r.refuse_if(flag, String("the largest or the smallest singular value is repeated, or one is 0, to float32's ")
                    + "precision, where the condition number has no derivative")
        return True
    if m != n:
        return False
    var x = r.keep_input(0)
    var g = r.gradient()
    var norm_text = _norm_text(call)
    var inverse = r.backward.call(String("linalg.inv"), [x], rule_mark(String("a"), 0), _with(lead, n, n))
    var x_size = _matrix_norm(r.backward, x, norm_text)
    var y_size = _matrix_norm(r.backward, inverse, norm_text)
    var weight = r.backward.reshape(g, one_each)
    var first = r.backward.mul(_norm_slope(r.backward, x, x_size, word, order), r.backward.mul(weight, y_size))
    var inner = r.backward.mul(_norm_slope(r.backward, inverse, y_size, word, order), r.backward.mul(weight, x_size))
    var turned = r.backward.transpose(inverse)
    var second = r.backward.matmul(r.backward.matmul(turned, inner), turned)
    var dx = r.backward.sub(first, second)
    r.give(0, dx)
    if word != "":
        r.refuse_answer(False, singular)
        return True
    # two columns (rows) that tie for a norm, of x or of its inverse. Where the number is infinite there is no inverse, and
    # linalg.inv is asked for the identity's
    var each = r.guard.reshape(r.n, one_each)
    var zero = r.guard.number(each, Float32(0))
    var there = r.guard.compare(RULE_EQ, r.guard.sub(each, each), zero)
    var safe = r.guard.pick(there, 0, r.guard.pattern(n, RULE_EQ))
    var other = r.guard.call(String("linalg.inv"), [safe], rule_mark(String("a"), 0), _with(lead, n, n))
    var ties = _either(r.guard, _tied(r.guard, safe, order), _tied(r.guard, other, order))
    var bad = r.bad_answer(False)
    var flag = _either(r.guard, ties, bad)
    r.refuse_if(flag, String("two columns (or rows) of the matrix or of its inverse have the sum that is the norm, or the ")
                + "matrix is singular, where the condition number has no derivative")
    return True


def _tied(mut p: RuleProgram, v: Int, order: Float64) raises -> Int:
    """1.0 for each matrix of v two of whose columns (order 1, -1; else rows) have the sum that is its norm."""
    var rank = p.rank(v)
    var by_column = order == 1.0 or order == -1.0
    var among = rank - 1 if by_column else rank - 2
    var lines = _extreme_lines(p, v, rank - 2 if by_column else rank - 1, among, order < 0.0)
    var count = p.sum(lines, [among])
    return p.compare(RULE_GT, count, p.number(count, Float32(1)))


# ---------------------------------------------------------------- the matrix functions

def _expm(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var a = r.keep_input(0)
    var g = r.gradient()
    var shape = r.backward.dims(g)  # (one number of fewer dimensions is a 1 x 1 matrix)
    var turned = r.backward.transpose(r.backward.reshape(a, shape))
    var d = r.backward.call(String("linalg.expm_frechet"), [turned, g],
                            rule_mark(String("A"), 0) + ", " + rule_mark(String("E"), 1) + ", \"compute_expm\": false", shape)
    r.give(0, d)
    return True


def _sqrtm(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var y = r.keep_answer()
    var g = r.gradient()
    var shape = r.backward.dims(g)
    var turned = r.backward.transpose(y)
    var s = r.backward.call(String("linalg.solve_sylvester"), [turned, g],
                            rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 0) + ", " + rule_mark(String("q"), 1),
                            shape)
    r.give(0, s)
    # A's eigenvalues are the squares of X's: one of A within n eps of 0 is one of X within the root of that
    var n = r.guard.dim(r.n, -1)
    var values = _eigenvalues(r.guard, _finite_part(r.guard, r.n))
    var sizes = r.guard.add(r.guard.abs(values[0]), r.guard.abs(values[1]))
    var top = r.guard.largest(sizes, [r.guard.rank(sizes) - 1])
    var bound = r.guard.scale(top, Float32(dsqrt64(Float64(n) * Float64(RULE_EPS))))
    var none = r.guard.compare(RULE_LE, sizes, bound)
    var met = _meeting(r.guard, values, values, False, n)  # (and a pair beside the cut along the negative numbers)
    var bad = r.bad_answer(False)
    var flag = _either(r.guard, _either(r.guard, none, met), bad)
    r.refuse_if(flag, String("the matrix is singular, or has an eigenvalue on the negative axis, to float32's precision, ")
                + "where its square root has no derivative")
    return True


def _polar(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Outputs: 0 u, 1 p."""
    if call.output != 0 and call.output != 1:
        return False
    var rank = call.in_shapes[0].ndim
    var lead = _lead_of(call.in_shapes[0], 2)
    var m = call.in_shapes[0].d[rank - 2]
    var n = call.in_shapes[0].d[rank - 1]
    var k = min(m, n)
    var a = r.keep_input(0)
    var g = r.gradient()
    var parts = _thin_svd(r.backward, a)
    var w = parts[0]
    var vh = parts[2]
    var down = r.backward.reshape(parts[1], _with(lead, k, 1))
    var across = r.backward.reshape(parts[1], _with(lead, 1, k))
    var sums = r.backward.add(down, across)
    var d: Int
    if call.output == 0:
        var wg = r.backward.matmul(r.backward.transpose(w), g)
        var v = r.backward.transpose(vh)
        var j = r.backward.matmul(wg, v)
        var skew = r.backward.div(r.backward.sub(j, r.backward.transpose(j)), sums)
        var core = r.backward.matmul(w, skew)
        if m > k:
            var outside = r.backward.sub(g, r.backward.matmul(w, wg))
            core = r.backward.add(core, r.backward.div(r.backward.matmul(outside, v), across))
        d = r.backward.matmul(core, vh)
        if n > k:
            var outside = r.backward.sub(wg, r.backward.matmul(j, vh))
            d = r.backward.add(d, r.backward.matmul(w, r.backward.div(outside, down)))
    else:
        # 'left' is 'right' of a' = Vh' diag(s) W'
        var left = call.text("side", String("right")) == "left"
        var basis = r.backward.transpose(w) if left else vh
        var other = r.backward.transpose(vh) if left else w
        var half = r.backward.scale(r.backward.add(g, r.backward.transpose(g)), Float32(0.5))
        var lines = r.backward.matmul(basis, half)
        var inner = r.backward.matmul(lines, r.backward.transpose(basis))
        var share = r.backward.div(r.backward.scale(down, Float32(2)), sums)
        var core = r.backward.matmul(r.backward.mul(share, inner), basis)
        if (m if left else n) > k:
            var outside = r.backward.sub(lines, r.backward.matmul(inner, basis))
            core = r.backward.add(core, r.backward.scale(outside, Float32(2)))
        d = r.backward.matmul(other, core)
        if left:
            d = r.backward.transpose(d)
    r.give(0, d)
    var values = r.guard.call(String("linalg.svdvals"), [0], rule_mark(String("a"), 0), _with(lead, k))
    var flag = _zero_values(r.guard, values, max(m, n))
    r.refuse_if(flag, String("a singular value is 0 to float32's precision, where the polar factors have no derivative"))
    return True


# ---------------------------------------------------------------- the matrix equations

def _eigenvalues(mut p: RuleProgram, a: Int) raises -> List[Int]:
    """[the real parts, the imaginary parts] (..., N) of the eigenvalues of a (linalg.eigvals)."""
    var line = _with(p.lead(a, 2), p.dim(a, -1))
    var w = p.call(String("linalg.eigvals"), [a], rule_mark(String("a"), 0), _with(line, 2))
    var found: List[Int] = [p.reshape(p.narrow(w, -1, 0, 1), line), p.reshape(p.narrow(w, -1, 1, 1), line)]
    return found^


def _meeting(mut p: RuleProgram, first: List[Int], second: List[Int], product: Bool, size: Int) raises -> Int:
    """(..., M, N): 1.0 where an eigenvalue of the `first` and one of the `second` add up to 0 (`product`: multiply to 1)
    within `size` times float32's epsilon of their sizes."""
    var m = p.dim(first[0], -1)
    var n = p.dim(second[0], -1)
    var lead_a = p.lead(first[0], 1)
    var lead_b = p.lead(second[0], 1)
    var re_a = p.reshape(first[0], _with(lead_a, m, 1))
    var im_a = p.reshape(first[1], _with(lead_a, m, 1))
    var re_b = p.reshape(second[0], _with(lead_b, 1, n))
    var im_b = p.reshape(second[1], _with(lead_b, 1, n))
    var top_a = p.largest(p.add(p.abs(re_a), p.abs(im_a)), [p.rank(re_a) - 2])
    var top_b = p.largest(p.add(p.abs(re_b), p.abs(im_b)), [p.rank(re_b) - 1])
    var re: Int
    var im: Int
    var scale: Int
    if product:
        var whole = p.sub(p.mul(re_a, re_b), p.mul(im_a, im_b))
        re = p.sub(whole, p.number(whole, Float32(1)))
        im = p.add(p.mul(re_a, im_b), p.mul(im_a, re_b))
        var tops = p.mul(top_a, top_b)
        scale = p.add(tops, p.number(tops, Float32(1)))
    else:
        re = p.add(re_a, re_b)
        im = p.add(im_a, im_b)
        scale = p.add(top_a, top_b)
    var gap = p.add(p.abs(re), p.abs(im))
    return p.compare(RULE_LE, gap, p.scale(scale, Float32(size) * RULE_EPS))


def _sylvester(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ia = call.array("a")
    var ib = call.array("b")
    var iq = call.array("q")
    if len(call.array_keys) != 3 or ia < 0 or ib < 0 or iq < 0:
        return False
    if call.in_shapes[ia].ndim < 2 or call.in_shapes[ib].ndim < 2 or call.in_shapes[iq].ndim < 2:
        return False
    var a = r.keep_input(ia)
    var b = r.keep_input(ib)
    var x = r.keep_answer() if r.wants(ia) or r.wants(ib) else -1
    var g = r.gradient()
    var a_turned = r.backward.transpose(r.backward.values(a, call.in_ids[ia]))
    var b_turned = r.backward.transpose(r.backward.values(b, call.in_ids[ib]))
    var shape = r.backward.dims(g)
    var z = r.backward.call(String("linalg.solve_sylvester"), [a_turned, b_turned, g],
                            rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1) + ", " + rule_mark(String("q"), 2),
                            shape)
    if r.wants(ia) or r.wants(ib):
        var x_turned = r.backward.transpose(x)
        if r.wants(ia):
            var product = r.backward.matmul(z, x_turned)
            var da = r.backward.scale(product, Float32(-1))
            r.give(ia, da)
        if r.wants(ib):
            var product = r.backward.matmul(x_turned, z)
            var db = r.backward.scale(product, Float32(-1))
            r.give(ib, db)
    r.give(iq, z)
    var first = _eigenvalues(r.guard, ia)
    var second = _eigenvalues(r.guard, ib)
    var flag = _meeting(r.guard, first, second, False, max(r.guard.dim(ia, -1), r.guard.dim(ib, -1)))
    r.refuse_if(flag, String("a and -b have an eigenvalue in common to float32's precision, where the equation has no single ")
                + "solution")
    return True


def _lyapunov(call: RuleCall, mut r: RuleBuild, discrete: Bool) raises -> Bool:
    var ia = call.array("a")
    var iq = call.array("q")
    if len(call.array_keys) != 2 or ia < 0 or iq < 0 or call.in_shapes[ia].ndim < 2 or call.in_shapes[iq].ndim < 2:
        return False
    var a = r.keep_input(ia)
    var x = r.keep_answer() if r.wants(ia) else -1
    var g = r.gradient()
    a = r.backward.values(a, call.in_ids[ia])
    var turned = r.backward.transpose(a)
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("q"), 1)
    if discrete and call.is_text("method"):
        members += ", \"method\": \"" + call.text("method", String("")) + "\""
    var shape = r.backward.dims(g)
    var z = r.backward.call(call.name, [turned, g], members, shape)
    if r.wants(ia):
        # <Z, da m + m' da'> of m = x (discrete: x a' and a x), each term's place for da
        var z_turned = r.backward.transpose(z)
        var x_turned = r.backward.transpose(x)
        var da: Int
        if discrete:
            var one = r.backward.matmul(z, r.backward.matmul(a, x_turned))
            var two = r.backward.matmul(z_turned, r.backward.matmul(a, x))
            da = r.backward.add(one, two)
        else:
            var one = r.backward.matmul(z, x_turned)
            var two = r.backward.matmul(z_turned, x)
            da = r.backward.scale(r.backward.add(one, two), Float32(-1))
        r.give(ia, da)
    r.give(iq, z)
    var values = _eigenvalues(r.guard, ia)
    var flag = _meeting(r.guard, values, values, discrete, r.guard.dim(ia, -1))
    if discrete:
        r.refuse_if(flag, String("two eigenvalues of a multiply to 1 to float32's precision, where the equation has no single ")
                    + "solution")
    else:
        r.refuse_if(flag, String("two eigenvalues of a add up to 0 to float32's precision, where the equation has no single ")
                    + "solution")
    return True


# ---------------------------------------------------------------- the banded, Toeplitz and circulant systems

def _band_products(mut p: RuleProgram, left: Int, right: Int, rows: Int, above: Int) raises -> Int:
    """(..., rows, n): word (r, j) is the sum over the columns c of left[j + r - above, c] right[j, c], 0 where the first
    place is none, of left and right (..., n, K)."""
    var lead = p.lead(left, 2)
    var n = p.dim(left, -2)
    var columns = p.dim(left, -1)
    var one_row = _with(_with(lead, columns), 1, n)
    var tall = p.reshape(p.transpose(left), one_row)
    var ones = p.full([rows, 1], Float32(1))
    var repeated = p.mul(tall, ones)
    var moved = _sheared(p, repeated, above, n)
    var weights = p.reshape(p.transpose(right), one_row)
    var product = p.mul(moved, weights)
    var total = p.sum(product, [p.rank(product) - 3])
    return p.reshape(total, _with(lead, rows, n))


def _banded(call: RuleCall, mut r: RuleBuild, symmetric: Bool) raises -> Bool:
    var ia = call.array("ab")
    var ib = call.array("b")
    if len(call.array_keys) != 2 or ia < 0 or ib < 0 or call.in_shapes[ia].ndim < 2 or call.in_shapes[ib].ndim < 1:
        return False
    var vector = call.in_shapes[ib].ndim == 1
    var rows = call.in_shapes[ia].d[call.in_shapes[ia].ndim - 2]
    var n = call.in_shapes[ia].d[call.in_shapes[ia].ndim - 1]
    var lower = call.truth("lower", False)
    var above = call.whole("u", 0)
    var below = call.whole("l", 0)
    if not symmetric and above + below + 1 != rows:
        return False
    var ab = r.keep_input(ia)
    var y = r.keep_answer() if r.wants(ia) else -1
    var g = r.gradient()
    var right = _column(r.backward, g, vector)
    var shape = r.backward.dims(right)
    var marks = rule_mark(String("ab"), 0) + ", " + rule_mark(String("b"), 1)
    var z: Int
    if symmetric:
        z = r.backward.call(call.name, [ab, right], marks + ", \"lower\": " + _truth_text(lower), shape)
    else:
        # the bands of a': the diagonal k of a is the diagonal -k of a', its words k places to the left
        var words = r.backward.values(ab, call.in_ids[ia])
        var over: List[Int] = [r.backward.rank(words) - 2]
        var turned = _sheared(r.backward, r.backward.flip(words, over), below, n)
        z = r.backward.call(call.name, [turned, right],
                            marks + ", \"l\": " + String(above) + ", \"u\": " + String(below), shape)
    if r.wants(ia):
        var x = _column(r.backward, y, vector)
        var product: Int
        if symmetric:
            var place = 0 if lower else rows - 1
            var one = _band_products(r.backward, z, x, rows, place)
            var two = _band_products(r.backward, x, z, rows, place)
            product = r.backward.add(one, two)
            # the main diagonal's entries stand for one each
            product = r.backward.ends(product, -2, Float32(0.5 if lower else 1.0), Float32(1), Float32(1.0 if lower else 0.5))
        else:
            product = _band_products(r.backward, z, x, rows, above)
        var da = r.backward.scale(product, Float32(-1))
        r.give(ia, da)
    if r.wants(ib):
        var answer_shape = r.backward.dims(g)
        var db = r.backward.reshape(z, answer_shape)
        r.give(ib, db)
    return True


def _stretched(mut p: RuleProgram, v: Int, lead: List[Int]) raises -> Int:
    """The lines v (..., n) repeated to the stack `lead`."""
    var dims = _with(lead, p.dim(v, -1))
    if ShapeN.of(dims).count() == p.shapes[v].count():
        return p.reshape(v, dims)
    var ones = p.full(_with(lead, 1), Float32(1))
    return p.mul(v, ones)


def _solve_toeplitz(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ic = call.array("c")
    var ir = call.array("r")
    var ib = call.array("b")
    if ic < 0 or ib < 0 or len(call.array_keys) != (2 if ir < 0 else 3):
        return False
    if call.in_shapes[ic].ndim < 1 or call.in_shapes[ib].ndim < 1 or (ir >= 0 and call.in_shapes[ir].ndim < 1):
        return False
    var vector = call.in_shapes[ib].ndim == 1
    var n = call.in_shapes[ic].d[call.in_shapes[ic].ndim - 1]
    var of_t = r.wants(ic) or r.wants(ir)
    var c = r.keep_input(ic)
    var row = r.keep_input(ir) if ir >= 0 else -1
    var y = r.keep_answer() if of_t else -1
    var g = r.gradient()
    var right = _column(r.backward, g, vector)
    var shape = r.backward.dims(right)
    c = r.backward.values(c, call.in_ids[ic])
    var z: Int
    if ir < 0 or n == 1:
        # T is symmetric
        z = r.backward.call(call.name, [c, right], rule_mark(String("c"), 0) + ", " + rule_mark(String("b"), 1), shape)
    else:
        # T' has the first column (c[0], r[1:]) and the first row c
        row = r.backward.values(row, call.in_ids[ir])
        var lead = rn_broadcast(ShapeN.of(r.backward.lead(c, 1)), ShapeN.of(r.backward.lead(row, 1))).dims()
        var corner = _stretched(r.backward, r.backward.narrow(c, -1, 0, 1), lead)
        var rest = _stretched(r.backward, r.backward.narrow(row, -1, 1, n - 1), lead)
        var column = r.backward.join([corner, rest], -1)
        z = r.backward.call(call.name, [column, c, right],
                            rule_mark(String("c"), 0) + ", " + rule_mark(String("r"), 1) + ", " + rule_mark(String("b"), 2),
                            shape)
    if of_t:
        var x = _column(r.backward, y, vector)
        var sums = r.backward.scale(_lines_of(r.backward, z, x), Float32(-1))  # by i - j, from -(n - 1)
        var on_below = r.backward.narrow(sums, -1, n - 1, n)
        var above = _without_first(r.backward, _backwards(r.backward, r.backward.narrow(sums, -1, 0, n)))
        if ir >= 0:
            r.give(ic, on_below)
            r.give(ir, above)
        else:
            var both = r.backward.add(on_below, above)
            r.give(ic, both)
    if r.wants(ib):
        var answer_shape = r.backward.dims(g)
        var db = r.backward.reshape(z, answer_shape)
        r.give(ib, db)
    return True


def _axis_to_end(rank: Int, axis: Int) -> List[Int]:
    """The axes in their order with `axis` last."""
    var order = List[Int]()
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        if k != axis:
            order.append(k)
    order.append(axis)
    return order^


def _end_to_axis(rank: Int, axis: Int) -> List[Int]:
    """The order that undoes `_axis_to_end`."""
    var order = List[Int]()
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        if k < axis:
            order.append(k)
        elif k == axis:
            order.append(rank - 1)
        else:
            order.append(k - 1)
    return order^


def _give_lines(mut r: RuleBuild, i: Int, v: Int, axis: Int, shape: ShapeN) raises:
    """The gradient v (the systems' axes, then n) of input i, whose systems lie along `axis`: summed over the axes the
    input was repeated along, then its own axis put back."""
    var order = _axis_to_end(shape.ndim, axis)
    var dims = List[Int]()
    for k in range(shape.ndim):  # small-loop(the array's axes: at most 8)
        dims.append(shape.d[order[k]])
    var own = r.backward.sum_to(v, ShapeN.of(dims))
    var placed = r.backward.permute(own, _end_to_axis(shape.ndim, axis))
    r.give(i, placed)


def _solve_circulant(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ic = call.array("c")
    var ib = call.array("b")
    if len(call.array_keys) != 2 or ic < 0 or ib < 0 or call.in_shapes[ic].ndim < 1 or call.in_shapes[ib].ndim < 1:
        return False
    var c_shape = call.in_shapes[ic]
    var b_shape = call.in_shapes[ib]
    var rank = call.out_shape.ndim
    var c_axis = call.whole("caxis", -1)
    var b_axis = call.whole("baxis", 0)
    var out_axis = call.whole("outaxis", 0)
    c_axis = c_axis + c_shape.ndim if c_axis < 0 else c_axis
    b_axis = b_axis + b_shape.ndim if b_axis < 0 else b_axis
    out_axis = out_axis + rank if out_axis < 0 else out_axis
    if c_axis < 0 or c_axis >= c_shape.ndim or b_axis < 0 or b_axis >= b_shape.ndim or out_axis < 0 or out_axis >= rank:
        return False
    var n = c_shape.d[c_axis]
    var least = call.text("singular", String("raise")) == "lstsq"
    var limit = call.at("tol")
    var c = r.keep_input(ic)
    var y = r.keep_answer() if r.wants(ic) else -1
    var g = r.gradient()
    c = r.backward.values(c, call.in_ids[ic])
    var lines = r.backward.permute(c, _axis_to_end(c_shape.ndim, c_axis))
    if n > 2:
        # the transposed matrix's first column: c[0], c[n - 1], .., c[1]
        var rest = _backwards(r.backward, r.backward.narrow(lines, -1, 1, n - 1))
        lines = r.backward.join([r.backward.narrow(lines, -1, 0, 1), rest], -1)
    var gm = r.backward.permute(g, _axis_to_end(rank, out_axis))
    var shape = r.backward.dims(gm)
    var members = (rule_mark(String("c"), 0) + ", " + rule_mark(String("b"), 1)
                   + ", \"caxis\": -1, \"baxis\": -1, \"outaxis\": -1")
    if least:
        members += ", \"singular\": \"lstsq\""
    if limit >= 0:
        members += ", \"tol\": " + rule_number_text(call.values[limit])
    var z = r.backward.call(call.name, [lines, gm], members, shape)
    if r.wants(ic):
        var x = r.backward.permute(y, _axis_to_end(rank, out_axis))
        var sums = _lag_sums(r.backward, z, x)
        var wrapped = r.backward.narrow(sums, -1, n - 1, n)
        if n > 1:
            # place i - n is place i
            var before = r.backward.pad(r.backward.narrow(sums, -1, 0, n - 1), -1, 1, 0)
            wrapped = r.backward.add(wrapped, before)
        var dc = r.backward.scale(wrapped, Float32(-1))
        _give_lines(r, ic, dc, c_axis, c_shape)
    if r.wants(ib):
        _give_lines(r, ib, z, b_axis, b_shape)
    if least:
        # the matrix's eigenvalues are the transform of c, and the function cuts them at tol
        var given = r.guard.permute(r.guard.values(ic, call.in_ids[ic]), _axis_to_end(c_shape.ndim, c_axis))
        var half = r.guard.dims(given)
        half[len(half) - 1] = n // 2 + 1
        var w = r.guard.call(String("fft.rfft"), [given], rule_mark(String("x"), 0), _with(half, 2))
        var squares = r.guard.sum(r.guard.mul(w, w), [r.guard.rank(w) - 1])
        var sizes = r.guard.reshape(r.guard.sqrt(squares), half)
        var bound: Int
        if limit >= 0:
            bound = r.guard.number(sizes, Float32(call.values[limit].number))
        else:
            bound = r.guard.scale(r.guard.largest(sizes, [r.guard.rank(sizes) - 1]), Float32(n) * RULE_EPS)
        var flag = r.guard.compare(RULE_LE, sizes, bound)
        r.refuse_if(flag, String("the circulant matrix is singular by the function's tolerance, where the least-squares ")
                    + "solution jumps")
    return True


# ---------------------------------------------------------------- the matrices made of a few numbers

def _two_lines(call: RuleCall, mut r: RuleBuild, hankel: Bool) raises -> Bool:
    """toeplitz (c the first column, r the first row, by default c) and hankel (c the first column, r the last row, by
    default zeros); r[0] is not read."""
    var ic = call.array("c")
    var ir = call.array("r")
    if ic < 0 or len(call.array_keys) != (1 if ir < 0 else 2) or call.out_shape.ndim < 2:
        return False
    var g = r.gradient()
    var m = r.backward.dim(g, -2)
    var n = r.backward.dim(g, -1)
    var dc: Int
    var dr = -1
    if hankel:
        # the sums by i + j: those along the diagonals of G with its columns read backwards, read backwards
        var turned = _backwards(r.backward, g)
        var sums = _backwards(r.backward, _diagonal_sums(r.backward, turned))
        dc = r.backward.narrow(sums, -1, 0, m)
        if ir >= 0:
            dr = _without_first(r.backward, r.backward.narrow(sums, -1, m - 1, n))
    else:
        var sums = _diagonal_sums(r.backward, g)
        dc = _backwards(r.backward, r.backward.narrow(sums, -1, 0, m))
        dr = _without_first(r.backward, r.backward.narrow(sums, -1, m - 1, n))
        if ir < 0:
            dc = r.backward.add(dc, dr)
    r.give(ic, dc)
    if ir >= 0:
        r.give(ir, dr)
    return True


def _circulant(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var g = r.gradient()
    var n = r.backward.dim(g, -1)
    var sums = _diagonal_sums(r.backward, g)
    var dc = _backwards(r.backward, r.backward.narrow(sums, -1, 0, n))
    if n > 1:
        # c[k] stands above the main diagonal too, n - k places from it
        var above = _backwards(r.backward, r.backward.narrow(sums, -1, n, n - 1))
        dc = r.backward.add(dc, r.backward.pad(above, -1, 1, 0))
    r.give(0, dc)
    return True


def _convolution(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var rank = call.in_shapes[0].ndim
    var count = call.in_shapes[0].d[rank - 1] if rank > 0 else 1
    var g = r.gradient()
    var rows = r.backward.dim(g, -2)
    var n = r.backward.dim(g, -1)
    # the first row of the 'full' matrix that the mode keeps: entry (i, j) is a[i + first - j]
    var mode = call.text("mode", String("full"))
    var first = 0
    if mode == "valid":
        first = min(n, count) - 1
    elif mode == "same":
        first = (min(n, count) - 1) // 2
    var sums = _diagonal_sums(r.backward, g)
    var da = _backwards(r.backward, r.backward.narrow(sums, -1, rows + first - count, count))
    r.give(0, da)
    return True


def _block_diag(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var g = r.gradient()
    var row = 0
    var column = 0
    for k in range(len(call.array_inputs)):  # small-loop(the call's blocks)
        var i = call.array_inputs[k]
        if i < 0:
            return False
        var rank = call.in_shapes[i].ndim
        var m = call.in_shapes[i].d[rank - 2] if rank > 1 else 1
        var n = call.in_shapes[i].d[rank - 1] if rank > 0 else 1
        if r.wants(i) and call.in_shapes[i].count() > 0:
            var rows = r.backward.narrow(g, -2, row, m)
            var block = r.backward.narrow(rows, -1, column, n)
            r.give(i, block)
        row += m
        column += n
    return True


def _khatri_rao(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ia = call.array("a")
    var ib = call.array("b")
    if len(call.array_keys) != 2 or ia < 0 or ib < 0 or call.in_shapes[ia].ndim < 2 or call.in_shapes[ib].ndim < 2:
        return False
    var n = call.in_shapes[ia].d[call.in_shapes[ia].ndim - 2]
    var m = call.in_shapes[ib].d[call.in_shapes[ib].ndim - 2]
    var columns = call.in_shapes[ia].d[call.in_shapes[ia].ndim - 1]
    var a = r.keep_input(ia) if r.wants(ib) else -1
    var b = r.keep_input(ib) if r.wants(ia) else -1
    var g = r.gradient()
    # row i m + j of the answer is row i of a times row j of b
    var lead = r.backward.lead(g, 2)
    var table = r.backward.reshape(g, _with(_with(lead, n), m, columns))
    var last = r.backward.rank(table) - 1
    if r.wants(ia):
        b = r.backward.values(b, call.in_ids[ib])
        var rows = r.backward.reshape(b, _with(_with(r.backward.lead(b, 2), 1), m, columns))
        var total = r.backward.sum(r.backward.mul(table, rows), [last - 1])
        var da = r.backward.reshape(total, _with(lead, n, columns))
        r.give(ia, da)
    if r.wants(ib):
        a = r.backward.values(a, call.in_ids[ia])
        var rows = r.backward.reshape(a, _with(_with(r.backward.lead(a, 2), n), 1, columns))
        var total = r.backward.sum(r.backward.mul(table, rows), [last - 2])
        var db = r.backward.reshape(total, _with(lead, m, columns))
        r.give(ib, db)
    return True
