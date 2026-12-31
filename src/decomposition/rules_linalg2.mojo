# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE OTHER LINEAR ALGEBRA FUNCTIONS (lane w916, 2026-12-25; task R2 of the composition
programme): the products, the triangular, Cholesky, LU, banded, Toeplitz and circulant solves, the factors, the matrix
functions, the matrix equations and the matrices made of a few numbers. Beside decomposition/rules_linalg.mojo, in its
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
                    refines on a, x = x0 + Q (b - a x0) with Q the solve by lu and x0 = Q b, and each argument takes its own
                    share: Z1 = Q' G, Z2 = Q' (G - a' Z1): dB = Z1 + Z2, da = -Z1 x0', and lu takes S = [Z1 Z2], T =
                    [x - x0, x0], which is what refining leaves of it; elsewhere x is not read from a, which takes 0. a and
                    lu are one matrix: refused in words where one of the two alone requires a gradient
                                                                                              refused where a pivot is 0
  qr                A = Q R, M = R GR' - GQ' Q: dA = (GQ + Q c(M)) R^-T, c(M) the lower triangle of M with its mirror; a
                    wide A = [A1 A2]: GQ takes A2 GR2' more, and dA2 = Q GR2; pivoting: the columns put back
                                                                             refused where R's diagonal has a 0
  pinv(a)           B = a^+: dA = -B' G B' + (I - A B) G' B B' + B' B G' (I - B A), at any rank (BELOW FULL RANK)
  pinvh(a)          the same of the symmetric matrix of the one triangle, read in that triangle
  cond(x, p)        p None, 2, -2: the two singular values' u v'; 'nuc': U diag(sum(1 / s) - sum(s) / s^2) Vh; else, with Y =
                    x^-1 and N the norm's own slope: norm(Y) N(x) - Y' (norm(x) N(Y)) Y'      refused where x is singular
  expm(A)           expm_frechet(A', G);   sqrtm(A) = X: the S of X' S + S X' = G       refused where A is singular
  polar(a)          a = W diag(s) Vh, J = W' G Vh', H = (G + G') / 2: of u: W ((J - J') / (s_i + s_j)) Vh, and the part of G
                    outside a's columns (rows) over s; of p ('right'): W ((2 s_i / (s_i + s_j)) o (Vh H Vh')) Vh, and
                    2 W Vh H outside a's rows; 'left' is the same of a'      refused where a singular value is 0
  solve_sylvester   Z of a' Z + Z b' = G: dq = Z, da = -Z x', db = -x' Z       refused where a and -b share an eigenvalue
  solve_continuous_lyapunov   Z of a' Z + Z a = G: dq = Z, da = -(Z x' + Z' x)   refused where two eigenvalues sum to 0
  solve_discrete_lyapunov     Z of a' Z a - Z + G = 0: dq = Z, da = Z a x' + Z' a x  refused where two multiply to 1
                    (these two conditions are the call's own warning that it moved the coefficients: `fn_linalg2_unmet`)
  solve_banded      Z by the bands of a', which are ab's read from the last row, each moved along by its own diagonal:
                    dB = Z, d ab[r, j] = -sum of Z[j + r - u] x[j];   solveh_banded: a band beside the main one stands for
                    two entries
  solve_toeplitz    Z by the matrix of (r, c): dB = Z, dc[k] = -sum of Z[i] x[i - k], dr[k] = -sum of Z[i] x[i + k] (r[0] is
                    not read: 0; no r: c takes both)
  solve_circulant   Z by the circulant of c read backwards: dB = Z, dc[k] = -sum of Z[i + k] x[i], places modulo n; the same
                    for singular='lstsq' of a singular matrix                refused where its tolerance is 0 and cuts
  toeplitz, circulant, hankel, convolution_matrix   each number takes the sum of G over the places that hold it: the sums
                    along the diagonals; block_diag: its own block of G; khatri_rao: G times the other factor, summed

WHERE A SIDE IS SERVED the gradient is a limit from the side of the call: the pivots of lu, lu_factor and of a pivoted qr
stay the rows and columns the call chose (two entries that tie for a pivot are two sides); the permutation itself (lu's p)
is constant there: 0. Nothing is refused for a pivot that is small and not 0. TIES IN cond are PyTorch's and JAX's choice:
the columns (rows) that tie for the norm share it equally, as a maximum's gradient; of a repeated singular value the vectors
the factorization answers first (last) take it.

BELOW FULL RANK the pseudo-inverse is still a smooth function as it is computed: a singular value under the cutoff atol +
rtol max(s) stays cut when the matrix moves a little. The rule is the derivative along matrices of that rank, PyTorch's and
JAX's, and it is the function's where the cut values are 0 to float32's precision, which is what the default cutoff cuts. A
tolerance the caller gives may cut more: then the rule asks for full rank, by the function's own count (`_pinv_guard`).

WHAT A GUARD COMPUTES. cho_solve, lu, lu_factor, lu_solve, qr, cond, expm, pinv and pinvh with their own cutoff and
solve_circulant read the call's inputs and answers, no function called; the matrix equations read the call's own warning.
polar: the eigenvalues of its K x K symmetric factor (values only; the M x N factorization is not repeated). sqrtm: the
eigenvalues of the root, which the call does not answer. pinv and pinvh given a tolerance and not return_rank: the call
again, for its count. solve_discrete_lyapunov through its n^2 equations: the eigenvalues of a.

ENTRIES THAT ARE NOT READ (the other triangle, the corners of ab outside the matrix, r[0]) take 0. An entry that stands for
two (pinvh's triangle, solveh_banded's bands) takes both.

COMPLEX ARRAYS (lane w1026). A complex tensor is float32 pairs, a last axis of 2, and the gradient of a complex value z is
dL/d re z + i dL/d im z (PyTorch's convention). For a map that is holomorphic in its arrays the adjoint is the real one's
with every ' the CONJUGATE transpose and every product the complex one (autograd/function_rule_kit.mojo `adjoint`,
`pair_matmul`), and a function given a value of the rule's program reads it as complex by its mark (`rule_mark`'s pairs).
Served so: expm (expm_frechet at A^H of the pairs G) and solve_sylvester of three complex arrays (Z of a^H Z + Z b^H = G:
dq = Z, da = -Z x^H, db = -x^H Z). Which inputs hold pairs is the session's word (`RuleCall.in_complex`): a shape cannot
say it.
NO RULE (the node refuses by name; `fn_linalg2_words` says what is served): complex arrays and answers of every other
function here, and real and complex arrays mixed; qr's mode 'raw', and Q's columns past N for mode 'full' (any basis of
the rest); lu_solve given the kept pair as a handle.

WIDTHS. The backward runs in float32, the session's width. The banded, Toeplitz and special matrices' functions compute in
float64: their solves here do too, on inputs rounded once to float32, and the products after them are float32.

THE TOEPLITZ AND CIRCULANT SOLVES. The adjoint solve is the library's solve of the transposed system (solve_toeplitz,
solve_circulant): it gives Z, and Z is b's whole gradient. No convolution stands in for it. What c and r take is a different
quantity, -Z x' added along its diagonals because one number of c stands on a whole diagonal, which is the correlation of Z
and x; signal.fftconvolve makes it in n words where Z x' holds n^2, more than the call itself. Its error is of the order of
1e-7 of |Z| |x|, float32's own rounding of the two.

MEMORY. A gradient holds a small multiple of what its call holds: one matrix used with a stack takes its sum in one product
(`_outer`), the bands' sums are made by blocks (`_band_products`), an order of rows is a list of places and not a matrix.
lu with permute_l=True answers no P, and cond no singular vector and no inverse: their gradient, not the call, factors once
more. qr with mode='r' answers no Q, which its gradient reads off a and R by one triangular solve.

WHERE IT LIVES (lane w1110, 2026-12-30; AGENTS.md "Where a body lives"). This module was autograd/function_rules_linalg2.mojo
(`git mv`): it lives with the functions it differentiates and is answered by their rows, decomposition/rule_rows_linalg.mojo.

CARE: once per node and set of shapes; the loops are over axes and block_diag's list. State: none. Unsafe memory
operations: none."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from core.d64_words import dsqrt64  # the owned float64 sqrt
from autograd.rankn import ShapeN, rn_broadcast
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, rule_mark, rule_axes_text, rule_number_text, RULE_EPS, RULE_EQ, RULE_GT, RULE_LT,
    RULE_GE, RULE_LE, RULE_NE,
)
# the steps the first module of these rules already has, and cholesky's rule, which is cho_factor's: its public names, under
# the short ones the bodies below use
from decomposition.rules_linalg import rule_extents as _with
from decomposition.rules_linalg import rule_column as _column
from decomposition.rules_linalg import rule_read_part as _read_part
from decomposition.rules_linalg import rule_truth_text as _truth_text
from decomposition.rules_linalg import rule_thin_svd as _thin_svd
from decomposition.rules_linalg import rule_zero_values as _zero_values
from decomposition.rules_linalg import rule_either as _either
from decomposition.rules_linalg import rule_shared_lines as _shared_lines  # (lane w1026: linalg.norm's shares too)
from core.native_json_value import json_float_text as _number_text
from decomposition.rules_linalg import rule_weighted_product as _weighted_product
from decomposition.rules_linalg import rule_cholesky as _cholesky
from decomposition.rules_linalg import RULE_SYMMETRIC as _SYMMETRIC
# lane w1026: the stack's steps, moved there whole (linalg.solve's rule takes the one product too)
from decomposition.rules_linalg import rule_lead_of as _lead_of
from decomposition.rules_linalg import rule_stack_count as _stack_count
from decomposition.rules_linalg import rule_columns_together as _columns_together
from decomposition.rules_linalg import rule_outer as _outer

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
#: and the numbers of an ids tensor repeated along axes of 1 (OPS_EXPAND), a value of each line at the place an ids tensor
#: holds (autograd/session_ops_extra.mojo OPS_GATHER_AXIS), and its adjoint (autograd/nn_scatter.mojo OPS_SCATTER_ADD)
comptime _OP_EXPAND = 71
comptime _OP_GATHER = 182
comptime _OP_SCATTER_ADD = 113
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


def fn_linalg2_pairs(rule: Int) -> Bool:
    """The rules here that serve complex arrays (lane w1026; module note COMPLEX ARRAYS; autograd/function_rules.mojo
    `fn_rule_pairs`)."""
    return rule == _EXPM or rule == _SYLVESTER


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
        return (String(". Its rule serves lu, a and b, given as the arrays lu and piv (with a and pair), not as lu_and_piv; lu ")
                + "and a, which are one matrix, must both require the gradient or neither")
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
        return String(". Its rule serves a real A, and a complex one (a tensor a function answered as complex, or one "
                      + "marked \"@complex\")")
    if rule == _SYLVESTER:
        return String(". Its rule serves a, b and q, three real matrices or three complex ones")
    if name == "linalg.block_diag":
        return String(". Its rule serves every real array it is given, each holding an element, with respect to arrs")
    if rule >= _TOEPLITZ:
        return String(". Its rule serves every real array it is given, each holding an element")
    return String(". Its rule serves every array it is given, real matrices of two dimensions or more")


def fn_linalg2_unmet(rule: Int, notices: List[String]) -> String:
    """The condition of rule `rule` that the call which left the warnings `notices` (the session's record of the call, read
    in place through the rule door: lane w1110) did not meet by its own word, "" for none: a matrix
    equation whose solve met two eigenvalues it could not tell apart and moved them (LAPACK's trsyl, SciPy's warning). The
    answer is that of other coefficients, and the adjoint solve would move them too. The call's own decision, read from
    the record it left: no eigenvalue is computed again. Once per node that carries a gradient and whose call warned."""
    if rule != _SYLVESTER and rule != _LYAPUNOV and rule != _DISCRETE:
        return String("")
    for k in range(len(notices)):  # small-loop(one call's warnings: none or one)
        if "obtained via perturbing the coefficients" not in notices[k]:
            continue
        if rule == _SYLVESTER:
            return String("a and -b have an eigenvalue in common to float32's precision, where the equation has no single "
                          + "solution")
        return String("two eigenvalues of a add up to 0 (of the discrete equation: multiply to 1) to float32's precision, "
                      + "where the equation has no single solution")
    return String("")


def fn_linalg2_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note)."""
    var pairs = False
    for i in range(len(call.in_complex)):  # small-loop(the node's inputs)
        pairs = pairs or call.in_complex[i]
    if call.complex or pairs:
        # lane w1026 (COMPLEX ARRAYS, module note): two rules serve them, each where every array and the answer are
        # complex; every other one has none, as before
        if rule == _EXPM and len(call.array_keys) == 1 and call.array_inputs[0] == 0 and call.complex and pairs:
            return _expm(call, r)
        if rule == _SYLVESTER and call.complex:
            return _sylvester(call, r)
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


def _over_upper(mut p: RuleProgram, v: Int, u: Int, turned: Bool = True) raises -> Int:
    """v u^-T of an upper triangular u; v u^-1 without `turned`."""
    var solved = _solved_by(p, u, p.transpose(v), False, not turned, False)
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


def _order_places(mut p: RuleProgram, v: Int, order: Int, columns: Bool) raises -> Int:
    """The whole numbers `order`, one a row (`columns`: a column) of v, repeated along that row (column): v's shape."""
    var seen = _with(p.lead(order, 1), 1, p.dim(order, -1)) if columns else _with(p.dims(order), 1)
    var line = p.reshape(order, seen)
    var shape = p.shapes[v]
    return p.node(_OP_EXPAND, [line], shape.dims(), List[Float32](), shape)


def _taken(mut p: RuleProgram, v: Int, order: Int, columns: Bool) raises -> Int:
    """(..., M, N): row i (`columns`: column i) is row (column) order[i] of v, each matrix by its own `order` of whole
    numbers, (..., M) ((..., N))."""
    var shape = p.shapes[v]
    var axis: List[Int] = [shape.ndim - 1 if columns else shape.ndim - 2]
    if shape.ndim == 2:
        return p.node(_OP_TAKE, [v, order], axis, List[Float32](), shape)
    var places = _order_places(p, v, order, columns)
    return p.node(_OP_GATHER, [v, places], axis, List[Float32](), shape)


def _put_back(mut p: RuleProgram, v: Int, order: Int, columns: Bool) raises -> Int:
    """The adjoint of `_taken`: row (column) i of v goes to place order[i]."""
    var shape = p.shapes[v]
    var axis: List[Int] = [shape.ndim - 1 if columns else shape.ndim - 2]
    var places = _order_places(p, v, order, columns)
    var empty = p.full(shape.dims(), Float32(0))
    return p.node(_OP_SCATTER_ADD, [empty, places, v], axis, List[Float32](), shape)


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
    # (a 1-D operand takes no transpose flag: the function refuses one)
    if r.wants(ia):
        b = r.backward.values(b, call.in_ids[ib])
        var bm = _column(r.backward, b, rb == 1)
        if tb:
            bm = r.backward.transpose(bm)
        var target = call.in_shapes[ia]
        if ra == 1:
            target = ShapeN.of([1, target.d[0]])
        var da = _outer(r.backward, bm, g, target) if ta else _outer(r.backward, g, bm, target)
        r.give(ia, da)  # (a row's own axis of 1 is summed away with the stack's)
    if r.wants(ib):
        a = r.backward.values(a, call.in_ids[ia])
        if ra == 1:
            a = r.backward.reshape(a, [1, call.in_shapes[ia].d[0]])
        if not ta:
            a = r.backward.transpose(a)
        var g_turned = r.backward.transpose(g)
        var target = call.in_shapes[ib]
        if rb == 1:
            target = ShapeN.of([target.d[0], 1])
        var db = _outer(r.backward, g_turned, a, target) if tb else _outer(r.backward, a, g_turned, target)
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
        var product = _outer(r.backward, x if transposed else z, z if transposed else x, call.in_shapes[ia])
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
        var one = _outer(r.backward, z, x, call.in_shapes[ic])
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
        r.give_zero(0)  # the permutation is constant while the pivots are the ones the call chose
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
        # the call answered P L and no P: the same factors once more, with the order of the rows apart
        order = r.backward.call(String("linalg.lu"), [order], rule_mark(String("a"), 0) + ", \"p_indices\": true",
                                _with(lead, m))
        l = r.backward.output(order, 1, l_shape)
        if of_l:
            g = _put_back(r.backward, g, order, False)  # row i of P L is row order[i] of L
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
    if indices or permuted:
        d = _taken(r.backward, d, order, False)  # a = l[p, :] @ u: row i of a is row p[i] of the product
    else:
        d = r.backward.matmul(order, d)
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
    # PAIR 1: lu and a are one matrix, factored and as it was. Which of the two x is read from is the library's own choice
    # (a fast one refines x on a, an identical one reads lu alone), so a gradient that is asked of one of them only would
    # be all of it or nothing by the library it runs in: refused in words (`fn_linalg2_words`)
    var paired = call.whole("pair", 0) != 0
    if ia >= 0 and r.wants(ia) != r.wants(il) and (paired or r.wants(ia)):
        return False
    # the refining solve (x_decomp/qfix.mojo LU_QFIX: a fast library's, and not for trans): with Q the solve by lu,
    # x0 = Q b and x = x0 + Q (b - a x0)
    var refined = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and paired and ia >= 0 and not transposed
    var lu = r.keep_input(il)
    var piv = r.keep_input(ip)
    var a = r.keep_input(ia) if refined else -1
    var b = r.keep_input(ib) if refined and r.wants(il) else -1
    var y = r.keep_answer() if r.wants(il) else -1
    var g = r.gradient()
    var right = _column(r.backward, g, vector)
    var shape = r.backward.dims(right)
    var marks = (rule_mark(String("lu"), 0) + ", " + rule_mark(String("piv"), 1) + ", " + rule_mark(String("b"), 2)
                 + ", \"trans\": ")
    var turned = marks + String(0 if transposed else 1)
    var z = r.backward.call(String("linalg.lu_solve"), [lu, piv, right], turned, shape)
    # x's change with the matrix P L U is -S T', S and T the columns of these two
    var first = -1
    var second = -1
    if r.wants(il):
        var x = _column(r.backward, y, vector)
        first = x if transposed else z
        second = z if transposed else x
    if refined:
        # each argument's own share of x0 + Q (b - a x0): z1 = Q' G is the residual's, z2 = Q' (G - a' z1) is x0's
        a = r.backward.values(a, call.in_ids[ia])
        var pulled = r.backward.matmul(r.backward.transpose(a), z)
        var rest = r.backward.sub(right, pulled)
        var z2 = r.backward.call(String("linalg.lu_solve"), [lu, piv, rest], turned, shape)
        if r.wants(il):
            var plain = r.backward.call(String("linalg.lu_solve"), [lu, piv, b], marks + "0", r.backward.dims(g))
            var x0 = _column(r.backward, plain, vector)
            var product = _outer(r.backward, z, x0, call.in_shapes[ia])
            var da = r.backward.scale(product, Float32(-1))
            r.give(ia, da)
            var step = r.backward.sub(second, x0)
            first = r.backward.join([z, z2], -1)
            second = r.backward.join([step, x0], -1)
        z = r.backward.add(z, z2)
    elif ia >= 0:
        r.give_zero(ia)  # (x is not read from a here)
    if r.wants(il):
        var n = r.backward.dim(lu, -1)
        var low = _triangle(r.backward, lu, True, True)
        var l = r.backward.add(low, r.backward.pattern(n, RULE_EQ))
        var u = _triangle(r.backward, lu, False, False)
        var t = _exchanged(r.backward, piv, first, True)
        var us = r.backward.matmul(u, second)
        var dl = _outer(r.backward, t, us, call.in_shapes[il])
        var lt = r.backward.matmul(r.backward.transpose(l), t)
        var du = _outer(r.backward, lt, second, call.in_shapes[il])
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
    rr = r.backward.narrow(rr, -2, 0, k)
    var r1 = r.backward.narrow(rr, -1, 0, k)
    if alone:
        # the call answered R without Q: Q = A1 R1^-1 of the columns it factored first, a solve and no second factorization
        if pivoting:
            a = _taken(r.backward, a, order, True)
        var a1 = r.backward.narrow(a, -1, 0, k)
        q = _over_upper(r.backward, a1, r1, False)
    else:
        q = r.backward.narrow(q, -1, 0, k)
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
        d = _put_back(r.backward, d, order, True)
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

def _pinv(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    if call.output != 0:
        return False
    var rank = call.in_shapes[0].ndim
    var m = call.in_shapes[0].d[rank - 2]
    var n = call.in_shapes[0].d[rank - 1]
    var a = r.keep_input(0)
    var b = r.keep_answer()
    var g = r.gradient()
    var b_turned = r.backward.transpose(b)
    var g_turned = r.backward.transpose(g)
    var left = r.backward.matmul(b_turned, g)
    var product = r.backward.matmul(left, b_turned)
    # (every product below is held in the smaller of M x M and N x N, or in M x N)
    var columns: Int  # G' B B'
    var rows: Int     # B' B G'
    var inside: Int   # A B G' B B'
    var past: Int     # B' B G' B A
    if m >= n:
        columns = r.backward.matmul(g_turned, r.backward.matmul(b, b_turned))
        rows = r.backward.matmul(b_turned, r.backward.matmul(b, g_turned))
        inside = r.backward.matmul(a, r.backward.matmul(b, columns))
        past = r.backward.matmul(rows, r.backward.matmul(b, a))
    else:
        columns = r.backward.matmul(r.backward.matmul(g_turned, b), b_turned)
        rows = r.backward.matmul(r.backward.matmul(b_turned, b), g_turned)
        inside = r.backward.matmul(r.backward.matmul(a, b), columns)
        past = r.backward.matmul(r.backward.matmul(rows, b), a)
    var beside = r.backward.sub(columns, inside)
    var below = r.backward.sub(rows, past)
    var outside = r.backward.add(beside, below)
    var da = r.backward.sub(outside, product)
    r.give(0, da)
    _pinv_guard(call, r, min(m, n))
    return True


def _pinv_guard(call: RuleCall, mut r: RuleBuild, full: Int) raises:
    """Where the pseudo-inverse has the derivative of the module note. With its own cutoff what it cuts is 0 to float32's
    precision, and the matrix of zeros alone is refused: every step from it is kept. A tolerance the caller gives may cut
    values that are not 0, or none: every value must be kept, by the function's own count of them (its `rank`, which the
    call answered, or else the same call asked for it: the one decision there is, never a second test of the matrix)."""
    if call.at("atol") < 0 and call.at("rtol") < 0:
        var sizes = r.guard.abs(r.n)
        var top = r.guard.largest(sizes, [r.guard.rank(r.n) - 2, r.guard.rank(r.n) - 1])
        var zero = r.guard.number(top, Float32(0))
        var none = r.guard.compare(RULE_EQ, top, zero)
        r.refuse_if(none, String("the matrix is 0, where the pseudo-inverse jumps"))
        return
    var lead = r.guard.lead(r.n, 2)
    var asked = r.n
    if not call.truth("return_rank", False):
        var members = rule_mark(String("a"), 0) + ", \"return_rank\": true"
        var numbers: List[String] = [String("atol"), String("rtol")]
        for k in range(2):  # small-loop(the two tolerances)
            var at = call.at(numbers[k])
            if at >= 0:
                members += ", \"" + numbers[k] + "\": " + _number_text(call.values[at].number)
        members += ", \"check_finite\": " + _truth_text(call.truth("check_finite", True))
        if call.name == "linalg.pinvh":
            members += ", \"lower\": " + _truth_text(call.truth("lower", True))
        asked = r.guard.call(call.name, [0], members, call.out_shape.dims())
    var ranks = r.guard.output(asked, 1, lead)
    var counts = r.guard.values(r.guard.line(ranks), True)
    var wanted = r.guard.number(counts, Float32(full))
    var flag = r.guard.compare(RULE_NE, counts, wanted)
    r.refuse_if(flag, String("the matrix has less than full rank by the tolerance the call was given, and the rule holds ")
                + "for one that cuts nothing")


def _pinvh(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    if call.output != 0:
        return False
    var rank = call.in_shapes[0].ndim
    var n = call.in_shapes[0].d[rank - 1]
    var lower = call.truth("lower", True)
    var a = r.keep_input(0)
    var b = r.keep_answer()
    var g = r.gradient()
    # the matrix of the one triangle that is read
    var beside = _triangle(r.backward, a, lower, True)
    var whole = r.backward.add(_triangle(r.backward, a, lower, False), r.backward.transpose(beside))
    # _pinv's three terms, of a symmetric a and B: the last two are each other's mirror, for the two halves of G
    var left = r.backward.matmul(b, g)
    var product = r.backward.matmul(left, b)
    var half = r.backward.scale(r.backward.add(g, r.backward.transpose(g)), Float32(0.5))
    var squares = r.backward.matmul(r.backward.matmul(half, b), b)
    var outside = r.backward.sub(squares, r.backward.matmul(whole, r.backward.matmul(b, squares)))
    var s = r.backward.sub(r.backward.scale(outside, Float32(2)), product)
    var part = _read_part(r.backward, s, _SYMMETRIC, lower)
    r.give(0, part)
    _pinv_guard(call, r, n)
    return True


def _norm_text(call: RuleCall) -> String:
    """cond's p as the JSON of linalg.norm's ord ('nuc' takes no norm: `_cond`)."""
    if call.is_text("p"):
        return String("\"fro\"")
    return _number_text(call.real("p", 2.0))


def _matrix_norm(mut p: RuleProgram, v: Int, order: String) raises -> Int:
    """linalg.norm of each matrix of v, (..., 1, 1)."""
    var rank = p.rank(v)
    var axes: List[Int] = [rank - 2, rank - 1]
    var members = (rule_mark(String("a"), 0) + ", \"ord\": " + order + ", \"axis\": " + rule_axes_text(axes)
                   + ", \"keepdims\": true")
    return p.call(String("linalg.norm"), [v], members, _with(p.lead(v, 2), 1, 1))


def _norm_slope(mut p: RuleProgram, v: Int, size: Int, word: String, order: Float64) raises -> Int:
    """The gradient of the norm `size` of each matrix of v: v / size (Frobenius), the signs of the column (row) whose sum is
    the norm (1, -1, inf, -inf), shared equally by those that tie for it."""
    if word != "":
        return p.div(v, size)
    var rank = p.rank(v)
    var by_column = order == 1.0 or order == -1.0
    var among = rank - 1 if by_column else rank - 2
    return p.mul(p.sign(v), _shared_lines(p, v, rank - 2 if by_column else rank - 1, among, order < 0.0))


def _cond(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var word = call.text("p", String(""))
    var order = call.real("p", 2.0)
    var rank = call.in_shapes[0].ndim
    var lead = _lead_of(call.in_shapes[0], 2)
    var m = call.in_shapes[0].d[rank - 2]
    var n = call.in_shapes[0].d[rank - 1]
    var k = min(m, n)
    var singular = String("the matrix is singular to float32's precision, where the condition number has no derivative")
    var one_each = _with(lead, 1, 1)
    if word == "" and (order == 2.0 or order == -2.0):
        if k == 1:
            r.give_zero(0)  # one singular value: the number is 1 for every matrix but 0
            r.refuse_answer(False, singular)
            return True
        # (a repeated value: the pair of vectors the factorization answers first or last, as PyTorch's and JAX's rule)
        var x = r.keep_input(0)
        var g = r.gradient()
        var parts = _thin_svd(r.backward, x)
        var top =r.backward.matmul(r.backward.narrow(parts[0], -1, 0, 1), r.backward.narrow(parts[2], -2, 0, 1))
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
        # the least value is 0 to float32's precision where it is within max(M, N) epsilons of the largest one, and their
        # quotient is what the call answered
        var least_ratio = Float32(max(m, n)) * RULE_EPS
        var answer = r.guard.line(r.n)
        var none: Int
        if order > 0.0:
            none = r.guard.compare(RULE_GE, answer, r.guard.number(answer, Float32(1) / least_ratio))
        else:
            none = r.guard.compare(RULE_LE, answer, r.guard.number(answer, least_ratio))
        var bad = r.bad_answer(False)
        var flag = _either(r.guard, none, bad)
        r.refuse_if(flag, singular)
        return True
    if m != n:
        return False
    var x = r.keep_input(0)
    var g = r.gradient()
    if word == "nuc":
        # sum(s) sum(1 / s): one factorization gives both norms and both slopes
        var parts = _thin_svd(r.backward, x)
        var axis: List[Int] = [rank - 2]  # (the values' one axis after the stack's)
        var inverses = r.backward.reciprocal(parts[1])
        var x_sum = r.backward.sum(parts[1], axis)
        var y_sum = r.backward.sum(inverses, axis)
        var pull = r.backward.mul(x_sum, r.backward.mul(inverses, inverses))
        var change = r.backward.sub(y_sum, pull)
        var weights = r.backward.mul(change, r.backward.reshape(g, _with(lead, 1)))
        var dx = _weighted_product(r.backward, parts[0], weights, parts[2])
        r.give(0, dx)
        r.refuse_answer(False, singular)
        return True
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
    r.refuse_answer(False, singular)  # (a singular matrix answers an infinity)
    return True


# ---------------------------------------------------------------- the matrix functions

def _expm(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    # (lane w1026) a complex A, pairs: the Frechet derivative at the conjugate transpose, of the pairs G
    var pairs = call.in_complex[0]
    var a = r.keep_input(0)
    var g = r.gradient()
    var shape = r.backward.dims(g)  # (one number of fewer dimensions is a 1 x 1 matrix)
    var turned = r.backward.adjoint(r.backward.reshape(a, shape), pairs)
    var d = r.backward.call(String("linalg.expm_frechet"), [turned, g],
                            rule_mark(String("A"), 0, pairs) + ", " + rule_mark(String("E"), 1, pairs)
                            + ", \"compute_expm\": false", shape)
    r.give(0, d)
    r.refuse_answer(False, String("the exponential is beyond float32's range"))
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
    # A's eigenvalues are the squares of X's: one of A within n eps of 0 is one of X within the root of that. The forward
    # answers no eigenvalue, and warns of one that is exactly 0 only: what rounding leaves of a singular matrix (a
    # covariance of few rows) would pass, and its gradient would be a large number that means nothing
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
    var left = call.text("side", String("right")) == "left"
    # THE FACTORS WITHOUT A SECOND ONE OF a: the K x K symmetric factor H, a u' = W diag(s) W' (M < N) or u' a = Vh' diag(s)
    # Vh (M > N; either for a square a), is the p the call answered or one product of a and its u, and the other vectors
    # are u times H's, for u = W Vh
    var of_rows = m < n or (m == n and left)
    var answered = left == of_rows
    var u_shape = _with(lead, m, n)
    var u = r.keep_answer() if call.output == 0 else r.keep_output(0, u_shape)
    var kept: Int
    if not answered:
        kept = r.keep_input(0)
    elif call.output == 1:
        kept = r.keep_answer()
    else:
        kept = r.keep_output(1, _with(lead, k, k))
    var g = r.gradient()
    var h = kept if answered else _small_factor(r.backward, kept, u, of_rows)
    var s = r.backward.call(String("linalg.eigh"), [h], rule_mark(String("a"), 0), _with(lead, k))
    var vectors = r.backward.output(s, 1, _with(lead, k, k))
    var w = vectors
    var vh = r.backward.transpose(vectors)
    if of_rows:
        vh = r.backward.matmul(vh, u)
    else:
        w = r.backward.matmul(u, vectors)
    var down = r.backward.reshape(s, _with(lead, k, 1))
    var across = r.backward.reshape(s, _with(lead, 1, k))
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
    # the singular values of a are the eigenvalues of H
    var h_there: Int
    if not answered:
        var u_there = r.n if call.output == 0 else r.guard.output(r.n, 0, u_shape)
        h_there = _small_factor(r.guard, 0, u_there, of_rows)
    elif call.output == 1:
        h_there = r.n
    else:
        h_there = r.guard.output(r.n, 1, _with(lead, k, k))
    var values = r.guard.call(String("linalg.eigvalsh"), [h_there], rule_mark(String("a"), 0), _with(lead, k))
    var flag = _zero_values(r.guard, values, 2 * max(m, n))  # (the error of H and that of its eigenvalues)
    r.refuse_if(flag, String("a singular value is 0 to float32's precision, where the polar factors have no derivative"))
    return True


def _small_factor(mut p: RuleProgram, a: Int, u: Int, of_rows: Bool) raises -> Int:
    """The symmetric factor of a with its polar factor u: a u' (`of_rows`) or u' a."""
    if of_rows:
        return p.matmul(a, p.transpose(u))
    return p.matmul(p.transpose(u), a)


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
    # lane w1026 (COMPLEX ARRAYS): three complex arrays, pairs: the same equations with every ' the conjugate transpose and
    # every product the complex one. Real and complex arrays mixed have no rule
    var pairs = call.in_complex[ia]
    if call.in_complex[ib] != pairs or call.in_complex[iq] != pairs or call.complex != pairs:
        return False
    if pairs and (call.in_shapes[ia].ndim < 3 or call.in_shapes[ib].ndim < 3 or call.in_shapes[iq].ndim < 3):
        return False
    var a = r.keep_input(ia)
    var b = r.keep_input(ib)
    var x = r.keep_answer() if r.wants(ia) or r.wants(ib) else -1
    var g = r.gradient()
    var a_turned = r.backward.adjoint(r.backward.values(a, call.in_ids[ia]), pairs)
    var b_turned = r.backward.adjoint(r.backward.values(b, call.in_ids[ib]), pairs)
    var shape = r.backward.dims(g)
    var z = r.backward.call(String("linalg.solve_sylvester"), [a_turned, b_turned, g],
                            rule_mark(String("a"), 0, pairs) + ", " + rule_mark(String("b"), 1, pairs) + ", "
                            + rule_mark(String("q"), 2, pairs), shape)
    if r.wants(ia) or r.wants(ib):
        if pairs:
            # -Z X^H and -X^H Z (a matrix used with a stack takes its sum when it is given: `RuleBuild.give`)
            var x_turned = r.backward.adjoint(x, True)
            if r.wants(ia):
                r.give(ia, r.backward.scale(r.backward.pair_matmul(z, x_turned), Float32(-1)))
            if r.wants(ib):
                r.give(ib, r.backward.scale(r.backward.pair_matmul(x_turned, z), Float32(-1)))
        else:
            if r.wants(ia):
                var product = _outer(r.backward, z, x, call.in_shapes[ia])
                var da = r.backward.scale(product, Float32(-1))
                r.give(ia, da)
            if r.wants(ib):
                var product = _outer(r.backward, r.backward.transpose(x), r.backward.transpose(z), call.in_shapes[ib])
                var db = r.backward.scale(product, Float32(-1))
                r.give(ib, db)
    r.give(iq, z)
    return True  # (a and -b with an eigenvalue in common: `fn_linalg2_unmet`)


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
    # (two eigenvalues of a that add up to 0, or multiply to 1: `fn_linalg2_unmet`. The discrete equation solved through its
    # n^2 equations, by method 'direct' and below n = 10, forms no eigenvalue and warns of none: they are asked for here, a
    # work of n^3 beside the call's n^6)
    var method = call.text("method", String("")).lower()
    if discrete and (method == "direct" or (method == "" and r.guard.dim(ia, -1) < 10)):
        var values = _eigenvalues(r.guard, r.guard.values(ia, call.in_ids[ia]))
        var flag = _meeting(r.guard, values, values, True, r.guard.dim(ia, -1))
        r.refuse_if(flag, String("two eigenvalues of a multiply to 1 to float32's precision, where the equation has no single ")
                    + "solution")
    return True


# ---------------------------------------------------------------- the banded, Toeplitz and circulant systems

def _band_products(mut p: RuleProgram, left: Int, right: Int, rows: Int, above: Int) raises -> Int:
    """(..., rows, n): word (r, j) is the sum over the columns c of left[j + r - above, c] right[j, c], 0 where the first
    place is none, of left and right (..., n, K). By blocks of `rows` places j: the places j + r - above that a block needs
    are 2 rows - 1 neighbours, so its sums are one product of (rows x K) by (K x (2 rows - 1)), and nothing here holds
    more than a few times the bands (rows x n) and the right-hand sides (n x K); a table of every band and column would hold
    rows x K x n."""
    var lead = p.lead(left, 2)
    var n = p.dim(left, -2)
    var columns = p.dim(left, -1)
    var axis = len(lead)
    var blocks = (n + rows - 1) // rows
    # place x of block t is left[t rows + x - above]; one block more than there are, for the last one's neighbours
    var padded = p.pad(left, -2, above, (blocks + 1) * rows - above - n)
    var pieces = p.reshape(padded, _with(_with(lead, blocks + 1), rows, columns))
    var near = p.narrow(pieces, axis, 0, blocks)
    if rows > 1:
        var next = p.narrow(p.narrow(pieces, axis, 1, blocks), axis + 1, 0, rows - 1)
        near = p.join([near, next], axis + 1)
    var weights = p.reshape(p.pad(right, -2, 0, blocks * rows - n), _with(_with(lead, blocks), rows, columns))
    var product = p.matmul(weights, p.transpose(near))
    # place i of a block and band r are at x = i + r
    var lines = p.reshape(_sheared(p, product, 0, rows), _with(lead, blocks * rows, rows))
    return p.transpose(p.narrow(lines, -2, 0, n))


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
        var solved = z
        if _stack_count(call.in_shapes[ia]) == 1 and _stack_count(r.backward.shapes[z]) > 1:
            # one banded matrix and a stack of right-hand sides: the columns of them all are one matrix's
            solved = r.backward.transpose(_columns_together(r.backward, z))
            x = r.backward.transpose(_columns_together(r.backward, x))
        var product: Int
        if symmetric:
            var place = 0 if lower else rows - 1
            var one = _band_products(r.backward, solved, x, rows, place)
            var two = _band_products(r.backward, x, solved, rows, place)
            product = r.backward.add(one, two)
            # the main diagonal's entries stand for one each
            product = r.backward.ends(product, -2, Float32(0.5) if lower else Float32(1.0), Float32(1), Float32(1.0) if lower else Float32(0.5))
        else:
            product = _band_products(r.backward, solved, x, rows, above)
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
    # LEAST SQUARES OF A SINGULAR MATRIX. x is, frequency by frequency, b / c where |c| is above the tolerance and 0 where it
    # is not; no frequency meets another, so the two sums above are its derivative at a singular matrix too: a frequency
    # that is cut is 0 in z and in x, and a small step leaves it cut. It jumps where the tolerance is 0 and c is 0:
    if least and limit < 0:
        # (the function's own tolerance is 0 for a c of zeros only)
        var given = r.guard.permute(r.guard.values(ic, call.in_ids[ic]), _axis_to_end(c_shape.ndim, c_axis))
        var top = r.guard.largest(r.guard.abs(given), [c_shape.ndim - 1])
        var none = r.guard.compare(RULE_EQ, top, r.guard.number(top, Float32(0)))
        r.refuse_if(none, String("c is 0, where the least-squares solution jumps"))
    elif least and call.values[limit].number <= 0.0:
        # a tolerance of 0: the matrix's eigenvalues, the transform of c, one short transform beside the call's
        var given = r.guard.permute(r.guard.values(ic, call.in_ids[ic]), _axis_to_end(c_shape.ndim, c_axis))
        var half = r.guard.dims(given)
        half[len(half) - 1] = n // 2 + 1
        var w = r.guard.call(String("fft.rfft"), [given], rule_mark(String("x"), 0), _with(half, 2))
        var none = r.guard.compare(RULE_EQ, r.guard.largest(r.guard.abs(w), [r.guard.rank(w) - 1]),
                                   r.guard.number(w, Float32(0)))
        r.refuse_if(none, String("the circulant matrix is singular and the tolerance is 0, where the least-squares solution ")
                    + "jumps")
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
        if call.in_shapes[i].count() == 0:
            return False  # (a tensor of a program holds an element)
        if r.wants(i):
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
