# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE CANONICAL FORMS OF A MATRIX (lane w1248, 2026-12-31): eigenvalues and vectors of a general matrix, the
Schur, QZ, Hessenberg, LDL and cosine-sine forms, the conversions between a real and a complex form, the condition number of
the exponential, a sketch, and the products of rounded operands. Each is its function's own formula
(autograd/function_rule_state.mojo), its first derivative written from the equations that define the form; the numbers of the
form itself are the call's, held. ' is the conjugate transpose, d the change of an argument about its value.

  eig, eigvals       (A - w B) x = 0. With p the left null vector, p (A - w B) = 0:  dw = p (dA - w dB) x / (p B x).
                     p and x are read off the inverse of A - w B bordered by a column and a row (Keller), which is regular exactly
                     where w is simple. The unit x moves by the same system bordered by B x and x', so that x' dx = 0, and then by
                     the phase that keeps its largest entry real, the function's own rule. A left vector is a right one of the
                     transposed matrices with the conjugate eigenvalue
  schur              A = Z T Z'. With M = Z' dA Z and W = Z' dZ (antisymmetric): dT = M + T W - W T. T keeps its zeros below the
                     diagonal, and in a 2 x 2 block its two diagonal entries stay equal: as many linear equations as W has numbers.
                     output='complex' is the real form followed by the unitary step of each block, as the function makes it
  qz, ordqz          A = Q S Z', B = Q R Z': dS = Q' dA Z - U S + S W, dR = Q' dB Z - U R + R W with U = Q' dQ, W = Z' dZ. R stays
                     triangular, S keeps its zeros, and in a 2 x 2 block R stays diagonal
  hessenberg         A = Q H Q', Q's first column fixed: M = Q' dA Q and dH = M + H W - W H gives W column by column, each from the
                     entries of dH that stay 0 (the implicit Q theorem)
  rsf2csf            the real Schur form of T, then the unitary step of each block
  cdf2rdf            each number's place: linear
  ldl                P A P' = L D L': N = L^-1 (P dA P') L^-', dD the blocks of N, dL = L (what N has below the blocks) D^-1
  cossin             for X that stays orthogonal, N = u' dX vh': the cosines and sines move by N's entries at their places, and
                     theta by d theta = cos d(sin) - sin d(cos). u and vh turn by the numbers below the diagonal of cs' N
                     (`_cossin_turned`)
  expm_cond          |K| |A| / |e^A| with |K| = u' K v, K the matrix of the Frechet derivative and u, v its first singular pair, held:
                     u' K v is one entry sum of e^[[A, V], [0, A]]
  clarkson_woodruff_transform   linear: S A, S read by columns off the sketches of the identity's
  matmul_fp64, matmul_bf16, matmul_fp8, matmul_fp16, matmul_fp4, matmul_int8, matmul_int15, matmul_int4, matmul_mxfp8, matmul_mxfp4   dP = dA op(B) + op(A) dB with the operands as the product read them,
                     rounded. A rounding passes its gradient on as it is, as a cast does (PyTorch's rule for one: the steps of a
                     rounding have slope 0, and a training step through them would be none). Codes are whole numbers: no gradient

THE ROUNDED PRODUCTS' GRADIENT IS A CONVENTION, the straight-through one, and no derivative of what the function computes: that is a
staircase, of slope 0 between its steps.

WHERE THERE IS NO DERIVATIVE, refused in words by the guard: a repeated eigenvalue (or two blocks that share one), a block [[a, b],
[-b, a]] of a Schur form (every rotation keeps it, so Z is not the only one), a subdiagonal entry of H that is 0, a singular D, a
condition number whose two largest singular values are equal, factors of a cosine-sine form with two equal angles.
WHAT IS HELD AS THE CALL CHOSE IT, as the eigenvectors of linalg.eigh are: the sign or the phase of a vector (of an eigenvector whose
largest entry is not the only one of its size, and of a reflector whose column was 0 already, the other choice is as near), the pivots
of ldl, and of equal angles which stands first: cs then has the gradient at the factors the call answered, as linalg.svd's values.
NOT SERVED: a stack of matrices; the homogeneous pairs of eig with b, and alpha and beta of a complex pair in ordqz (the scale of a
pair is the iteration's own: their quotient has the rule of linalg.eigvals); the factors of qz with output='complex' (their phases are the
iteration's own).

THE COST. The systems of schur, qz and ordqz hold n (n - 1) / 2 unknowns (twice that for a pair), so the rule is for a matrix of order
64 at most, whose system is of 2,016 (4,032) equations: 16 million words (65 million). expm_cond's holds what the function's does.

CARE: once per node, output and set of shapes; the loops are over a call's words and a small matrix's columns. State: none. Unsafe
memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_LE, RULE_LT, RULE_NE, rule_mark
from autograd.function_rule_state import RuleStatement, stated_beside, stated_checked, STATED_WHOLE
from autograd.function_rule_steps import _add_at, _counting, _index
from autograd.rule_text import rule_row, rule_value_text
from core.native_json_value import JsonDoc, json_member, json_parse

comptime FORMS_FIRST = 23100
comptime FORMS_LAST = FORMS_FIRST + 10
comptime _EIGEN = FORMS_FIRST
comptime _SCHUR = FORMS_FIRST + 1
comptime _QZ = FORMS_FIRST + 2
comptime _HESSENBERG = FORMS_FIRST + 3
comptime _TO_COMPLEX = FORMS_FIRST + 4
comptime _TO_REAL = FORMS_FIRST + 5
comptime _LDL = FORMS_FIRST + 6
comptime _COSSIN = FORMS_FIRST + 7
comptime _EXPM_COND = FORMS_FIRST + 8
comptime _SKETCH = FORMS_FIRST + 9
comptime _PRODUCT = FORMS_FIRST + 10

#: one line a rule, in the order of their numbers
comptime FORM_NAMES: StaticString = """
linalg.eig,linalg.eigvals
linalg.schur
linalg.qz,linalg.ordqz
linalg.hessenberg
linalg.rsf2csf
linalg.cdf2rdf
linalg.ldl
linalg.cossin
linalg.expm_cond
linalg.clarkson_woodruff_transform
linalg.matmul_fp64,linalg.matmul_bf16,linalg.matmul_fp8,linalg.matmul_fp16,linalg.matmul_fp4,linalg.matmul_int8,linalg.matmul_int15,linalg.matmul_int4,linalg.matmul_mxfp8,linalg.matmul_mxfp4
"""

#: the largest order of a matrix whose Schur or QZ form has a rule (module note THE COST)
comptime _MOST_ORDER = 64
#: the columns of the identity that one sketch of `_sketched` takes
comptime _SKETCH_COLUMNS = 256


def fn_forms_find(name: String) raises -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var row = String("")
    var line = rule_row(FORM_NAMES, name, row)
    return -1 if line < 0 else FORMS_FIRST + line - 1  # (line 0 is the empty one before the first row)


def fn_forms_pairs(rule: Int) -> Bool:
    """Whether the rule serves complex arrays held as float pairs."""
    return rule == _TO_REAL


def fn_forms_words(name: String) raises -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    var rule = fn_forms_find(name)
    if rule < 0:
        return String("")
    if name == "linalg.eig":
        return String(". Its rule serves a and b: the eigenvalues and the unit vectors of one matrix, or of one pair (whose "
                      + "homogeneous alpha and beta have a scale of the iteration's own). With dtype='float64' it has no gradient: a Session's "
                      + "gradients are float32")
    if name == "linalg.eigvals":
        return String(". Its rule serves a and b: the eigenvalues of one matrix, or of one pair (whose homogeneous alpha and beta "
                      + "have a scale of the iteration's own). With dtype='float64' it has no gradient: a Session's gradients are float32")
    if rule == _SCHUR:
        return String(". Its rule serves a: T and Z of one real matrix of order 64 at most; sdim is a whole number")
    if rule == _QZ:
        return String(". Its rule serves A and B: the real form (output='real') of one pair of order 64 at most, and alpha and beta "
                      + "where every eigenvalue is real")
    if rule == _HESSENBERG:
        return String(". Its rule serves a: H and Q of one real matrix")
    if rule == _TO_COMPLEX:
        return String(". Its rule serves T and Z, one real matrix each, of order 64 at most")
    if rule == _TO_REAL:
        return String(". Its rule serves w and v of one matrix")
    if rule == _LDL:
        return String(". Its rule serves A: lu and d of one real matrix, at the pivots the call chose; perm is whole numbers")
    if rule == _COSSIN:
        return String(". Its rule serves X, X12, X21 and X22: cs (with separate=True the angles), u and vh of one real matrix; the factors "
                      + "where no identity block of cs is of order 2 or more (its vectors are then not the only ones), of order 64 at most")
    if rule == _EXPM_COND:
        return String(". Its rule serves A, one real matrix")
    if rule == _SKETCH:
        return String(". Its rule serves input_matrix, one real matrix")
    if name == "linalg.matmul_bf16":
        return String(". Its rule serves the operand given as float32 numbers; bfloat16 bits are whole numbers")
    return String(". Its rule serves a and b, given as numbers, and passes their rounding through (the straight-through convention); "
                  + "codes are whole numbers")


def fn_forms_outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs a statement reads."""
    if call.out_shape.ndim < 2:
        if rule == _QZ and call.out_shape.ndim >= 1:  # (alpha or beta: S, R, Q and Z)
            _qz_outputs(call, call.out_shape.d[0], outputs, dims)
        return
    var n = call.out_shape.d[0]
    if rule == _EIGEN and call.output > 0:
        outputs.append(0)
        if call.truth("homogeneous_eigvals", False):
            dims.append([2, n, 2])
        else:
            dims.append([n, 2])
    elif rule == _SCHUR and call.output < 2 and not call.complex:
        outputs.append(1 - call.output)
        dims.append([n, n])
    elif rule == _QZ:
        _qz_outputs(call, n, outputs, dims)
    elif rule == _LDL and call.output < 2 and not call.complex:
        outputs.append(1 - call.output)
        dims.append([n, n])
        outputs.append(STATED_WHOLE + 2)
        dims.append([n])


def _qz_places(call: RuleCall) -> List[Int]:
    """The outputs S, R, Q and Z of qz or of ordqz, which has alpha and beta between them."""
    if call.name == "linalg.ordqz":
        return [0, 1, 4, 5]
    return [0, 1, 2, 3]


def _qz_outputs(call: RuleCall, n: Int, mut outputs: List[Int], mut dims: List[List[Int]]):
    var places = _qz_places(call)
    for k in range(4):  # small-loop(the four factors)
        outputs.append(places[k])
        dims.append([n, n])


def fn_forms_state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if rule == _EIGEN:
        return _eigen(call, s)
    if rule == _SCHUR:
        return _schur(call, s)
    if rule == _QZ:
        return _qz(call, s)
    if rule == _TO_COMPLEX:
        return _to_complex(call, s)
    if call.complex:
        return -1
    if rule == _HESSENBERG:
        return _hessenberg(call, s)
    if rule == _TO_REAL:
        return _to_real(call, s)
    if rule == _LDL:
        return _ldl(call, s)
    if rule == _COSSIN:
        return _cossin(call, s)
    if rule == _EXPM_COND:
        return _expm_cond(call, s)
    if rule == _SKETCH:
        return _sketched(call, s)
    return _product(call, s)


# ================================================================================================ steps
def _square(s: RuleStatement, v: Int) -> Bool:
    """v is one square matrix with a row."""
    return v >= 0 and s.p.rank(v) == 2 and s.p.dim(v, 0) == s.p.dim(v, 1) and s.p.dim(v, 0) > 0


def _change(mut s: RuleStatement, v: Int) raises -> Int:
    """v less its own value: 0, with v's derivative."""
    var still = s.hold(v)
    return s.p.sub(v, still)


def _inverted(mut s: RuleStatement, a: Int, words: String) raises -> Int:
    """The inverse of the still matrix a (or of each of a stack), refused in `words` where float32 does not hold one."""
    var made = s.p.call(String("linalg.inv"), [a], rule_mark(String("a"), 0), s.p.dims(a))
    if s.side == 1:
        var near = s.p.matmul(a, made)
        var unit = s.p.pattern(s.p.dim(a, -1), RULE_EQ)
        var apart = s.p.abs(s.p.sub(near, unit))
        var good = s.p.compare(RULE_LE, apart, s.p.number(apart, Float32(0.01)))  # (a NaN is not good)
        var bad = s.p.compare(RULE_EQ, good, s.p.number(good, Float32(0)))
        s.refuse(bad, words)
    return made


def _on_diagonal(mut s: RuleStatement, line: Int) raises -> Int:
    """The matrix with `line` (n,) on its diagonal."""
    var n = s.p.dim(line, 0)
    return s.p.mul(s.p.pattern(n, RULE_EQ), s.p.reshape(line, [1, n]))


def _diagonal_of(mut s: RuleStatement, a: Int, row: Int, column: Int, count: Int) raises -> Int:
    """a[row + i, column + i], i below `count`."""
    var line = _counting(s.p, count)
    var rows = line
    var columns = line
    if row > 0:
        rows = s.p.add(line, s.p.full([1], Float32(row)))
    if column > 0:
        columns = s.p.add(line, s.p.full([1], Float32(column)))
    return _index(s.p, a, [rows, columns], [count])


def _against_zero(mut s: RuleStatement, a: Int, kind: Int) raises -> Int:
    """1 where a RULE_* 0 holds, else 0."""
    return s.p.compare(kind, a, s.p.number(a, Float32(0)))


# ================================================================================================ eigenvalues of a general matrix
struct _Pairs(Copyable, Movable):
    """The inverses of the bordered matrices of every eigenvalue, (n, 2 n + 2, 2 n + 2): a complex matrix (re, im) of order n + 1 as
    [[re, -im], [im, re]] with its two borders last."""
    var made: Int
    var n: Int

    def __init__(out self, made: Int, n: Int):
        self.made = made
        self.n = n


def _bordered(mut s: RuleStatement, a: Int, b: Int, wr: Int, wi: Int, ur: Int, ui: Int, vr: Int, vi: Int) raises -> _Pairs:
    """The inverse of [[a - w b, u], [v', 0]] for each eigenvalue: a, b (n, n) and w = wr + i wi (n,), the column u and the row v' a line
    an eigenvalue, (n, n), all still."""
    var n = s.p.dim(a, 0)
    var b_one = s.p.reshape(b, [1, n, n])
    var a_one = s.p.reshape(a, [1, n, n])
    var re = s.p.sub(a_one, s.p.mul(s.p.reshape(wr, [n, 1, 1]), b_one))
    var im = s.p.mul(s.p.reshape(wi, [n, 1, 1]), b_one)  # (minus the imaginary part of a - w b)
    var im_less = s.p.scale(im, Float32(-1))
    var down: List[Int] = [n, n, 1]
    var across: List[Int] = [n, 1, n]
    var u_re = s.p.reshape(ur, down)
    var u_im = s.p.reshape(ui, down)
    var v_re = s.p.reshape(vr, across)
    var v_im = s.p.reshape(vi, across)
    var none = s.p.full([n, 1, 1], Float32(0))
    var first = s.p.join([re, im, u_re, s.p.scale(u_im, Float32(-1))], 2)
    var second = s.p.join([im_less, re, u_im, u_re], 2)
    var third = s.p.join([v_re, s.p.scale(v_im, Float32(-1)), none, none], 2)
    var fourth = s.p.join([v_im, v_re, none, none], 2)
    var whole = s.p.join([first, second, third, fourth], 1)
    var made = _inverted(s, whole, String("an eigenvalue is repeated to float32's precision, and has no derivative there"))
    return _Pairs(made, n)


def _along(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """The sum of a b along each row, (n, 1)."""
    return s.p.sum(s.p.mul(a, b), [1])


def _eigen(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.text("dtype", "") == "float64":  # (lane S10e: a Session's gradients are float32)
        return -1
    var a = s.arg(String("a"))
    var b = s.arg(String("b"))
    var paired = call.truth("homogeneous_eigvals", False)  # (w above a row of ones; of two matrices alpha above beta)
    if not _square(s, a) or (b >= 0 and (paired or not _square(s, b))):
        return -1
    if (b >= 0 and s.p.dim(b, 0) != s.p.dim(a, 0)) or (b < 0 and call.at("b") >= 0) or call.output > 2:
        return -1
    var n = s.p.dim(a, 0)
    var step_a = _change(s, a)
    var step_b = -1
    var still_a = s.hold(a)
    var still_b: Int
    if b >= 0:
        step_b = _change(s, b)
        still_b = s.hold(b)
    else:
        still_b = s.p.pattern(n, RULE_EQ)
    if call.output > 0:
        return _eigenvectors(call, s, still_a, still_b, step_a, step_b)
    if not call.complex or call.out_shape.ndim != (3 if paired else 2):
        return -1
    var answer = s.p.reshape(s.p.narrow(s.answer, 0, 0, 1), [n, 2]) if paired else s.answer
    var wr = s.p.pair_part(answer, 0)
    var wi = s.p.pair_part(answer, 1)
    # a border that no eigenvector is likely to be orthogonal to
    var line = _counting(s.p, n)
    var u = s.formula(String("1.5+sin(1+2*i+0.3*i*i)"), [String("i")], [line])
    var v = s.formula(String("1.5+cos(2+3*i+0.7*i*i)"), [String("i")], [line])
    var ones = s.p.full([n, 1], Float32(1))
    var u_lines = s.p.mul(ones, s.p.reshape(u, [1, n]))
    var v_lines = s.p.mul(ones, s.p.reshape(v, [1, n]))
    var none = s.p.full([n, n], Float32(0))
    var pairs = _bordered(s, still_a, still_b, wr, wi, u_lines, none, v_lines, none)
    # the last column holds x, the last row p
    var column = s.p.reshape(s.p.narrow(pairs.made, 2, 2 * n, 1), [n, 2 * n + 2])
    var x_re = s.p.narrow(column, 1, 0, n)
    var x_im = s.p.narrow(column, 1, n, n)
    var row = s.p.reshape(s.p.narrow(pairs.made, 1, 2 * n, 1), [n, 2 * n + 2])
    var p_re = s.p.narrow(row, 1, 0, n)
    var p_im = s.p.scale(s.p.narrow(row, 1, n, n), Float32(-1))
    var over = _between(s, p_re, p_im, still_b, x_re, x_im)
    var move = _between(s, p_re, p_im, step_a, x_re, x_im)
    if step_b >= 0:
        var less = _between(s, p_re, p_im, step_b, x_re, x_im)
        move = s.p.sub(move, s.p.pair_of(_complex_part(s, wr, wi, less, 0), _complex_part(s, wr, wi, less, 1)))
    # move / over
    var c = s.p.pair_part(over, 0)
    var d = s.p.pair_part(over, 1)
    var size = s.p.add(s.p.mul(c, c), s.p.mul(d, d))
    var m_re = s.p.pair_part(move, 0)
    var m_im = s.p.pair_part(move, 1)
    var q_re = s.p.div(s.p.add(s.p.mul(m_re, c), s.p.mul(m_im, d)), size)
    var q_im = s.p.div(s.p.sub(s.p.mul(m_im, c), s.p.mul(m_re, d)), size)
    var moved = s.p.pair_of(q_re, q_im)
    if paired:  # (the ones stand still)
        moved = s.p.pad(s.p.reshape(moved, [1, n, 2]), 0, 0, 1)
    return s.p.add(s.hold(s.answer), moved)


def _complex_part(mut s: RuleStatement, wr: Int, wi: Int, z: Int, which: Int) raises -> Int:
    """The real (0) or imaginary (1) part of w z, z as pairs (n, 2)."""
    var re = s.p.pair_part(z, 0)
    var im = s.p.pair_part(z, 1)
    if which == 0:
        return s.p.sub(s.p.mul(wr, re), s.p.mul(wi, im))
    return s.p.add(s.p.mul(wr, im), s.p.mul(wi, re))


def _between(mut s: RuleStatement, p_re: Int, p_im: Int, m: Int, x_re: Int, x_im: Int) raises -> Int:
    """p_i m x_i of a real matrix m and the lines p_i, x_i, as pairs (n, 2)."""
    var t_re = s.p.matmul(p_re, m)
    var t_im = s.p.matmul(p_im, m)
    var re = s.p.sub(_along(s, t_re, x_re), _along(s, t_im, x_im))
    var im = s.p.add(_along(s, t_re, x_im), _along(s, t_im, x_re))
    return s.p.join([re, im], 1)


def _eigenvectors(call: RuleCall, mut s: RuleStatement, still_a: Int, still_b: Int, step_a: Int, step_b: Int) raises -> Int:
    if len(s.others) != 1 or call.out_shape.ndim != (3 if call.complex else 2):
        return -1
    var n = s.p.dim(still_a, 0)
    var left = call.output == 1
    var values = s.others[0]
    if s.p.rank(values) == 3:  # (homogeneous_eigvals: above a row of ones)
        values = s.p.reshape(s.p.narrow(values, 0, 0, 1), [n, 2])
    var wr = s.p.pair_part(values, 0)
    var wi = s.p.pair_part(values, 1)
    var a = still_a
    var b = still_b
    var da = step_a
    var db = step_b
    if left:  # a^T x = conj(w) b^T x
        a = s.p.transpose(a)
        b = s.p.transpose(b)
        da = s.p.transpose(da)
        wi = s.p.scale(wi, Float32(-1))
        if db >= 0:
            db = s.p.transpose(db)
    # the vectors, a line each
    var x_re: Int
    var x_im: Int
    if call.complex:
        x_re = s.p.transpose(s.p.pair_part(s.answer, 0))
        x_im = s.p.transpose(s.p.pair_part(s.answer, 1))
    else:
        x_re = s.p.transpose(s.answer)
        x_im = s.p.full([n, n], Float32(0))
    var b_turned = s.p.transpose(b)
    var pairs = _bordered(s, a, b, wr, wi, s.p.matmul(x_re, b_turned), s.p.matmul(x_im, b_turned), x_re,
                          s.p.scale(x_im, Float32(-1)))
    # -(da - w db) x
    var da_turned = s.p.transpose(da)
    var r_re = s.p.scale(s.p.matmul(x_re, da_turned), Float32(-1))
    var r_im = s.p.scale(s.p.matmul(x_im, da_turned), Float32(-1))
    if db >= 0:
        var db_turned = s.p.transpose(db)
        var t_re = s.p.matmul(x_re, db_turned)
        var t_im = s.p.matmul(x_im, db_turned)
        var by_re = s.p.reshape(wr, [n, 1])
        var by_im = s.p.reshape(wi, [n, 1])
        r_re = s.p.add(r_re, s.p.sub(s.p.mul(by_re, t_re), s.p.mul(by_im, t_im)))
        r_im = s.p.add(r_im, s.p.add(s.p.mul(by_re, t_im), s.p.mul(by_im, t_re)))
    var right = s.p.join([r_re, r_im, s.p.full([n, 2], Float32(0))], 1)
    var solved = s.p.reshape(s.p.matmul(pairs.made, s.p.reshape(right, [n, 2 * n + 2, 1])), [n, 2 * n + 2])
    var d_re = s.p.narrow(solved, 1, 0, n)
    var known = s.hold(s.answer)
    if not call.complex:
        return s.p.add(known, s.p.transpose(d_re))
    var d_im = s.p.narrow(solved, 1, n, n)
    # the entry of largest magnitude stays real: dx - i t x with t = Im(dx) / x there
    # (audit w1248a: of entries of one size, (1, -i) for one, the first that IS real, as the function takes the first on a tie: the
    # sum over every tied entry turned the vector by another entry's change)
    var sizes = s.p.add(s.p.mul(x_re, x_re), s.p.mul(x_im, x_im))
    var names: List[String] = [String("s"), String("m"), String("i"), String("k")]
    var place = s.p.reshape(_counting(s.p, n), [1, n])
    var chosen = s.formula(String("ge(s,0.999999*m)*eq(i,0)*(") + String(n) + "-k)", names,
                           [sizes, s.p.largest(sizes, [1]), x_im, place])
    var top = s.p.compare(RULE_EQ, chosen, s.p.largest(chosen, [1]))
    var turn = s.p.div(_along(s, top, d_im), _along(s, top, x_re))
    var e_re = s.p.add(d_re, s.p.mul(turn, x_im))
    var e_im = s.p.sub(d_im, s.p.mul(turn, x_re))
    return s.p.add(known, s.p.pair_of(s.p.transpose(e_re), s.p.transpose(e_im)))


# ================================================================================================ Schur forms
struct _Lower(Copyable, Movable):
    """The places (i, j) below the diagonal of a matrix of order n, column by column: `count` of them, as lines of float values."""
    var rows: Int
    var columns: Int
    var count: Int

    def __init__(out self, rows: Int, columns: Int, count: Int):
        self.rows = rows
        self.columns = columns
        self.count = count


def _lower_places(mut s: RuleStatement, n: Int) raises -> _Lower:
    """n above 1."""
    var rows = List[Int]()
    var columns = List[Int]()
    for j in range(n - 1):  # small-loop(a small matrix's columns)
        var line = _counting(s.p, n - 1 - j)
        rows.append(s.p.add(line, s.p.full([1], Float32(j + 1))))
        columns.append(s.p.full([n - 1 - j], Float32(j)))
    return _Lower(s.p.join(rows, 0), s.p.join(columns, 0), n * (n - 1) // 2)


def _by_right(mut s: RuleStatement, t: Int, i: Int, j: Int, at: _Lower) raises -> Int:
    """The matrix of w -> (t W)[i, j], W antisymmetric with the numbers w at `at` below its diagonal; i, j lines of places."""
    var count = at.count
    var dims: List[Int] = [count, count]
    var i_down = s.p.reshape(i, [count, 1])
    var j_down = s.p.reshape(j, [count, 1])
    var a = s.p.reshape(at.rows, [1, count])
    var b = s.p.reshape(at.columns, [1, count])
    var first = s.p.mul(_index(s.p, t, [i_down, a], dims), s.p.compare(RULE_EQ, j_down, b))
    var second = s.p.mul(_index(s.p, t, [i_down, b], dims), s.p.compare(RULE_EQ, j_down, a))
    return s.p.sub(first, second)


def _by_left(mut s: RuleStatement, t: Int, i: Int, j: Int, at: _Lower) raises -> Int:
    """The matrix of w -> -(W t)[i, j]."""
    var count = at.count
    var dims: List[Int] = [count, count]
    var i_down = s.p.reshape(i, [count, 1])
    var j_down = s.p.reshape(j, [count, 1])
    var a = s.p.reshape(at.rows, [1, count])
    var b = s.p.reshape(at.columns, [1, count])
    var first = s.p.mul(_index(s.p, t, [a, j_down], dims), s.p.compare(RULE_EQ, i_down, b))
    var second = s.p.mul(_index(s.p, t, [b, j_down], dims), s.p.compare(RULE_EQ, i_down, a))
    return s.p.sub(first, second)


def _line_of(mut s: RuleStatement, m: Int, i: Int, j: Int, count: Int) raises -> Int:
    """m[i, j] for the lines of places i and j."""
    return _index(s.p, m, [i, j], [count])


def _antisymmetric(mut s: RuleStatement, w: Int, at: _Lower, n: Int) raises -> Int:
    """W with the numbers w at `at` below its diagonal."""
    var lower = _add_at(s.p, [n, n], [at.rows, at.columns], [at.count], w)
    return s.p.sub(lower, s.p.transpose(lower))


def _in_block(mut s: RuleStatement, t: Int, at: _Lower) raises -> Int:
    """1 at the places right below the diagonal where t is not 0: a 2 x 2 block's."""
    var beside = s.p.compare(RULE_EQ, at.rows, s.p.add(at.columns, s.p.full([1], Float32(1))))
    var there = _against_zero(s, _line_of(s, t, at.rows, at.columns, at.count), RULE_NE)
    return s.p.mul(beside, there)


def _kept_zeros(mut s: RuleStatement, t: Int) raises -> Int:
    """1 on and above the diagonal and where t is not 0."""
    var upper = s.p.pattern(s.p.dim(t, 0), RULE_LE)
    var there = _against_zero(s, t, RULE_NE)
    return s.p._binary(_MAXIMUM, upper, there)


comptime _MAXIMUM = 67  # (the session's operation: autograd/ops_api.mojo OPS_MAXIMUM)
comptime _BLOCK_WORDS = "two eigenvalues are equal to float32's precision, or a 2 x 2 block [[a, b], [-b, a]] is kept by every rotation, and the form has no derivative there (linalg.eigvals has one for a simple eigenvalue)"


def _schur_moves(mut s: RuleStatement, step: Int, t: Int, z: Int, mut moved_t: Int, mut moved_z: Int) raises:
    """dT and dZ of the real Schur form step's matrix has, T = t and Z = z, both still."""
    var n = s.p.dim(t, 0)
    var turned = s.p.transpose(z)
    var m = s.p.matmul(s.p.matmul(turned, step), z)
    if n == 1:
        moved_t = m
        moved_z = s.p.scale(m, Float32(0))
        return
    var at = _lower_places(s, n)
    var i = at.rows
    var j = at.columns
    var plain = s.p.add(_by_right(s, t, i, j, at), _by_left(s, t, i, j, at))
    var one = s.p.add(_by_right(s, t, j, j, at), _by_left(s, t, j, j, at))
    var two = s.p.add(_by_right(s, t, i, i, at), _by_left(s, t, i, i, at))
    var block = _in_block(s, t, at)
    var system = s.p.pick(s.p.reshape(block, [at.count, 1]), s.p.sub(one, two), plain)
    var zero = _line_of(s, m, i, j, at.count)
    var apart = s.p.sub(_line_of(s, m, j, j, at.count), _line_of(s, m, i, i, at.count))
    var right = s.p.scale(s.p.pick(block, apart, zero), Float32(-1))
    var over = _inverted(s, system, String(_BLOCK_WORDS))
    var w = s.p.line(s.p.matmul(over, s.p.reshape(right, [at.count, 1])))
    var turn = _antisymmetric(s, w, at, n)
    var whole = s.p.add(m, s.p.sub(s.p.matmul(t, turn), s.p.matmul(turn, t)))
    moved_t = s.p.mul(whole, _kept_zeros(s, t))
    moved_z = s.p.matmul(z, turn)


def _block_steps(mut s: RuleStatement, t: Int, z: Int, which: Int) raises -> Int:
    """The complex form of the real one (t, z), as pairs: T (`which` 0) or Z (1). Block [[a, b], [c, a]] by [[p, i q], [i q, p]],
    p^2 = |b| / (|b| + |c|), q^2 = |c| / (|b| + |c|), q in b's sign (decomposition/schur_order_cells.mojo)."""
    var n = s.p.dim(t, 0)
    var re: Int
    var im: Int
    if n == 1:
        re = s.p.pattern(1, RULE_EQ)
        im = s.p.full([1, 1], Float32(0))
    else:
        var c = _diagonal_of(s, t, 1, 0, n - 1)
        var b = _diagonal_of(s, t, 0, 1, n - 1)
        var there = s.hold(_against_zero(s, c, RULE_NE))
        var names: List[String] = [String("m"), String("b"), String("c")]
        # (outside a block the two are 1: no quotient of zeros is formed)
        var p = s.formula(String("m*(sqrt(abs(where(m,b,1))/(abs(where(m,b,1))+abs(where(m,c,1))))-1)"), names, [there, b, c])
        var q = s.formula(String("m*sign(where(m,b,1))*sqrt(abs(where(m,c,1))/(abs(where(m,b,1))+abs(where(m,c,1))))"), names,
                          [there, b, c])
        var line = s.p.add(s.p.pad(p, 0, 0, 1), s.p.pad(p, 0, 1, 0))
        re = s.p.add(s.p.pattern(n, RULE_EQ), _on_diagonal(s, line))
        var below = s.p.pad(s.p.pad(_on_diagonal(s, q), 0, 1, 0), 1, 0, 1)
        im = s.p.add(below, s.p.transpose(below))
    if which == 1:
        return s.p.pair_of(s.p.matmul(z, re), s.p.matmul(z, im))
    var t_re = s.p.matmul(t, re)
    var t_im = s.p.matmul(t, im)
    var made_re = s.p.add(s.p.matmul(re, t_re), s.p.matmul(im, t_im))
    var made_im = s.p.sub(s.p.matmul(re, t_im), s.p.matmul(im, t_re))
    var upper = s.p.pattern(n, RULE_LE)
    return s.p.pair_of(s.p.mul(made_re, upper), s.p.mul(made_im, upper))


def _schur(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("a"))
    if not _square(s, a) or s.p.dim(a, 0) > _MOST_ORDER or call.output > 1:
        return -1
    var n = s.p.dim(a, 0)
    var t: Int
    var z: Int
    if call.complex:
        var members = rule_mark(String("a"), 0)
        if call.at("sort") >= 0:
            var fine = True
            members += String(", \"sort\": ") + rule_value_text(call.values[call.at("sort")], fine)
        t = s.p.call(String("linalg.schur"), [s.hold(a)], members, [n, n])
        z = s.p.output(t, 1, [n, n])
    else:
        if len(s.others) != 1:
            return -1
        t = s.answer if call.output == 0 else s.others[0]
        z = s.others[0] if call.output == 0 else s.answer
    t = s.hold(t)
    z = s.hold(z)
    var moved_t = -1
    var moved_z = -1
    _schur_moves(s, _change(s, a), t, z, moved_t, moved_z)
    var live_t = s.p.add(t, moved_t)
    var live_z = s.p.add(z, moved_z)
    if call.complex:
        var made = _block_steps(s, live_t, live_z, call.output)
        stated_checked(s, made, s.answer)
        return made
    return live_t if call.output == 0 else live_z


def _to_complex(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var given = s.arg(String("T"))
    var z = s.arg(String("Z"))
    if not _square(s, given) or not _square(s, z) or call.output > 1 or s.p.dim(given, 0) != s.p.dim(z, 0):
        return -1
    var n = s.p.dim(given, 0)
    if n > _MOST_ORDER:
        return -1
    # T's own real form: T itself, turned by nothing, and how the two move
    var t = s.hold(given)
    var unit = s.p.pattern(n, RULE_EQ)
    var moved_t = -1
    var moved_z = -1
    _schur_moves(s, _change(s, given), t, unit, moved_t, moved_z)
    var live_t = s.p.add(t, moved_t)
    var live_z = s.p.matmul(z, s.p.add(unit, moved_z))
    var made = _block_steps(s, live_t, live_z, call.output)
    stated_checked(s, made, s.answer)
    return stated_beside(s, made)  # (T does not move with Z, and its gradient there is said to be 0)


def _qz(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    var b = s.arg(String("B"))
    if not _square(s, a) or not _square(s, b) or s.p.dim(a, 0) != s.p.dim(b, 0) or len(s.others) != 4:
        return -1
    var n = s.p.dim(a, 0)
    var word = call.text("output", String("real"))
    if n > _MOST_ORDER or (word != "real" and word != "r"):
        return -1
    var ordered = call.name == "linalg.ordqz"
    var eigenvalue = ordered and (call.output == 2 or call.output == 3)
    if call.complex and not eigenvalue:
        return -1
    var one = s.hold(s.others[0])
    var two = s.hold(s.others[1])
    var q = s.hold(s.others[2])
    var z = s.hold(s.others[3])
    var q_turned = s.p.transpose(q)
    var f = s.p.matmul(s.p.matmul(q_turned, _change(s, a)), z)
    var g = s.p.matmul(s.p.matmul(q_turned, _change(s, b)), z)
    var moved_one = f
    var moved_two = g
    var moved_q = s.p.scale(f, Float32(0))
    var moved_z = moved_q
    if n > 1:
        var at = _lower_places(s, n)
        var i = at.rows
        var j = at.columns
        var block = _in_block(s, one, at)
        var down = s.p.reshape(block, [at.count, 1])
        # the numbers of U, then of W: what stays 0 of S (in a block: of R above the diagonal), then of R
        var first = s.p.join([s.p.pick(down, _by_left(s, two, j, i, at), _by_left(s, one, i, j, at)),
                              s.p.pick(down, _by_right(s, two, j, i, at), _by_right(s, one, i, j, at))], 1)
        var second = s.p.join([_by_left(s, two, i, j, at), _by_right(s, two, i, j, at)], 1)
        var system = s.p.join([first, second], 0)
        var top = s.p.pick(block, _line_of(s, g, j, i, at.count), _line_of(s, f, i, j, at.count))
        var right = s.p.scale(s.p.join([top, _line_of(s, g, i, j, at.count)], 0), Float32(-1))
        var over = _inverted(s, system, String(_BLOCK_WORDS))
        var w = s.p.line(s.p.matmul(over, s.p.reshape(right, [2 * at.count, 1])))
        var by_q = _antisymmetric(s, s.p.narrow(w, 0, 0, at.count), at, n)
        var by_z = _antisymmetric(s, s.p.narrow(w, 0, at.count, at.count), at, n)
        moved_one = s.p.add(f, s.p.sub(s.p.matmul(one, by_z), s.p.matmul(by_q, one)))
        moved_two = s.p.add(g, s.p.sub(s.p.matmul(two, by_z), s.p.matmul(by_q, two)))
        moved_one = s.p.mul(moved_one, _kept_zeros(s, one))
        moved_two = s.p.mul(moved_two, s.p.pattern(n, RULE_LE))
        moved_q = s.p.matmul(q, by_q)
        moved_z = s.p.matmul(z, by_z)
    var known = s.hold(s.answer)
    if eigenvalue:
        var line = _diagonal_of(s, moved_one if call.output == 2 else moved_two, 0, 0, n)
        # (in a block the pair's numbers are no entries of S and R)
        var beside = s.p.abs(s.p.mul(one, s.p.pattern(n, RULE_GT)))
        s.refuse(_against_zero(s, beside, RULE_NE), String("a pair of eigenvalues is complex, and the scale of its alpha and beta is the ")
                 + "iteration's own: AA, BB and the eigenvalues of linalg.eigvals have a derivative there")
        if call.complex:
            line = s.p.pair_of(line, s.p.full([n], Float32(0)))
        return s.p.add(known, line)
    if call.output == 0:
        return s.p.add(known, moved_one)
    if call.output == 1:
        return s.p.add(known, moved_two)
    return s.p.add(known, moved_q if call.output == (4 if ordered else 2) else moved_z)


# ================================================================================================ the Hessenberg form
def _hessenberg(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("a"))
    if not _square(s, a) or call.output > 1:
        return -1
    var n = s.p.dim(a, 0)
    var still = s.hold(a)
    var h = s.p.call(String("linalg.hessenberg"), [still], rule_mark(String("a"), 0) + ", \"calc_q\": true", [n, n])
    var q = s.p.output(h, 1, [n, n])
    var m = s.p.matmul(s.p.matmul(s.p.transpose(q), _change(s, a)), q)
    # W's first column is 0; column j + 1 below its diagonal from the entries (i, j) of dH, i above j + 1, that stay 0
    var turn = s.p.scale(m, Float32(0))
    for j in range(n - 2):  # small-loop(a small matrix's columns)
        var left = n - 2 - j
        var h_rows = s.p.narrow(h, 0, j + 2, left)
        var turn_rows = s.p.narrow(turn, 0, j + 2, left)
        var column = s.p.narrow(s.p.narrow(m, 0, j + 2, left), 1, j, 1)
        column = s.p.add(column, s.p.matmul(h_rows, s.p.narrow(turn, 1, j, 1)))
        column = s.p.sub(column, s.p.matmul(turn_rows, s.p.narrow(h, 1, j, 1)))
        var under = s.p.narrow(s.p.narrow(h, 0, j + 1, 1), 1, j, 1)
        var part = s.p.div(column, under)
        var placed = s.p.pad(s.p.pad(part, 0, j + 2, 0), 1, j + 1, n - 2 - j)
        turn = s.p.add(turn, s.p.sub(placed, s.p.transpose(placed)))
    if n > 2:
        var block = s.p.narrow(s.p.narrow(h, 0, 1, n - 2), 1, 0, n - 2)
        var under = s.p.sum(s.p.mul(block, s.p.pattern(n - 2, RULE_EQ)), [1])
        s.refuse(_against_zero(s, under, RULE_EQ), String("an entry under the diagonal of H is 0: Q is then not the only one"))
    if call.output == 1:
        return s.p.add(s.hold(s.answer), s.p.matmul(q, turn))
    var move = s.p.add(m, s.p.sub(s.p.matmul(h, turn), s.p.matmul(turn, h)))
    var kept = s.p.pad(s.p.pad(s.p.pattern(n + 1, RULE_LE), 0, 0, -1), 1, -1, 0)  # (row <= column + 1)
    return s.p.add(s.hold(s.answer), s.p.mul(move, kept))


# ================================================================================================ cdf2rdf
def _to_real(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The partner of a complex eigenvalue stands beside it in w as linalg.eig answers them, but may stand anywhere: it is the place
    of the row of wr where the imaginary part is."""
    var w_at = call.array(String("w"))
    var v_at = call.array(String("v"))
    if w_at < 0 or v_at < 0 or call.output > 1 or call.out_shape.ndim != 2:
        return -1
    var n = call.out_shape.d[0]
    var w = s.arg(String("w"))
    var v = s.arg(String("v"))
    if call.in_shapes[w_at].ndim != (2 if call.in_complex[w_at] else 1) or call.in_shapes[v_at].ndim != (3 if call.in_complex[v_at] else 2):
        return -1
    var none = s.p.full([n], Float32(0))
    var w_re = s.p.pair_part(w, 0) if call.in_complex[w_at] else w
    var w_im = s.p.pair_part(w, 1) if call.in_complex[w_at] else none
    # 1 at (i, partner of i) for a complex i: read off wr
    var wr: Int
    if call.output == 0:
        wr = s.answer
    else:
        var members = rule_mark(String("w"), 0, call.in_complex[w_at]) + ", " + rule_mark(String("v"), 1, call.in_complex[v_at])
        wr = s.p.call(String("linalg.cdf2rdf"), [s.hold(w), s.hold(v)], members, [n, n])
    var off = s.p.pattern(n, RULE_NE)
    var pairs = s.p.mul(off, _against_zero(s, wr, RULE_NE))
    if call.output == 0:
        var made = s.p.add(_on_diagonal(s, w_re), s.p.mul(pairs, s.p.reshape(w_im, [n, 1])))
        return stated_beside(s, made)
    var v_re = s.p.pair_part(v, 0) if call.in_complex[v_at] else v
    var v_im = s.p.pair_part(v, 1) if call.in_complex[v_at] else s.p.full([n, n], Float32(0))
    var above = s.p.mul(pairs, s.p.pattern(n, RULE_LT))  # (j, k): j the pair's first column, k its second
    var alone = s.p.sub(s.p.full([1, n], Float32(1)), s.p.sum(pairs, [0]))
    # column j: (Im v_k - Im v_j) / 2; column k: (Re v_j + Re v_k) / 2; a real eigenvalue's: Re v
    var first = s.p.sum(above, [1])   # (n, 1): 1 for a j
    var second = s.p.sum(above, [0])  # (1, n): 1 for a k
    var to_first = s.p.transpose(above)  # v @ this: column j of the answer reads column k
    var one = s.p.sub(s.p.matmul(v_im, to_first), s.p.mul(v_im, s.p.transpose(first)))
    var two = s.p.add(s.p.matmul(v_re, above), s.p.mul(v_re, second))
    var made = s.p.add(s.p.mul(v_re, alone), s.p.scale(s.p.add(one, two), Float32(0.5)))
    return stated_beside(s, made)


# ================================================================================================ LDL
def _ldl(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    if not _square(s, a) or call.output > 1 or len(s.others) != 2:
        return -1
    var n = s.p.dim(a, 0)
    var lower = call.truth("lower", True)
    # the matrix of the triangle that is read
    var part = s.p.mul(a, s.p.pattern(n, RULE_GE if lower else RULE_LE))
    var beside = s.p.mul(a, s.p.pattern(n, RULE_GT if lower else RULE_LT))
    var whole = s.p.add(part, s.p.transpose(beside))
    var order = s.others[1]
    var factor = s.answer if call.output == 0 else s.others[0]
    var d = s.others[0] if call.output == 0 else s.answer
    var known = s.hold(s.answer)
    var l = _index(s.p, factor, [order], [n])
    var step = _index(s.p, _change(s, whole), [s.p.reshape(order, [n, 1]), s.p.reshape(order, [1, n])], [n, n])
    var over = _inverted(s, l, String("the factor is not finite"))
    var m = s.p.matmul(s.p.matmul(over, step), s.p.transpose(over))
    var block = s.p._binary(_MAXIMUM, s.p.pattern(n, RULE_EQ), _against_zero(s, d, RULE_NE))
    if call.output == 1:
        return s.p.add(known, s.p.mul(m, block))
    var outside = s.p.compare(RULE_EQ, block, s.p.number(block, Float32(0)))
    var side = s.p.mul(outside, s.p.pattern(n, RULE_GT if lower else RULE_LT))
    var under = _inverted(s, d, String("d is singular, and the factor's columns there are not the only ones"))
    var moved = s.p.matmul(l, s.p.matmul(s.p.mul(m, side), under))
    return s.p.add(known, _add_at(s.p, [n, n], [order], [n], moved))


# ================================================================================================ the cosine-sine form
def _cossin_factor(output: Int, separate: Bool) -> Bool:
    """Whether `output` is a factor: u (0) or vh (2), or with separate=True their blocks, U1 (3), U2 (6), V1 (5) and V2 (8)
    (autograd/function_node.mojo `fn_outputs` THE NUMBERS)."""
    if separate:
        return output == 3 or output == 6 or output == 5 or output == 8
    return output == 0 or output == 2


def _blocks_lower(mut s: RuleStatement, first: Int, m: Int) raises -> _Lower:
    """The places below the diagonal of the two diagonal blocks, of orders `first` and m - `first`, of a matrix of order m; `count` 0:
    none, and its lines are no values."""
    var rows = List[Int]()
    var columns = List[Int]()
    var count = 0
    for j in range(m - 1):  # small-loop(a small matrix's columns)
        var left = (first if j < first else m) - 1 - j
        if left < 1:
            continue
        rows.append(s.p.add(_counting(s.p, left), s.p.full([1], Float32(j + 1))))
        columns.append(s.p.full([left], Float32(j)))
        count += left
    if count == 0:
        return _Lower(-1, -1, 0)
    return _Lower(s.p.join(rows, 0), s.p.join(columns, 0), count)


def _cossin_turned(call: RuleCall, mut s: RuleStatement, u: Int, cs: Int, vh: Int, move: Int, m: Int, p: Int, q: Int) raises -> Int:
    """The factor asked for, and how it turns (lane w1248a). With U = u' du and V = dvh vh', antisymmetric and of u's and vh's blocks,
    N = u' dX vh' = U C + dC + C V, so C' N = C' U C + V + C' dC, antisymmetric for an X that stays orthogonal (of another change its
    antisymmetric part is taken: the nearest one that does). C' dC is one number at the column of each cosine's sine. The numbers below
    the diagonal are m (m - 1) / 2 equations, as many as U, V and the angles have numbers exactly where no identity block of the form
    is of order 2 or more: one that is can be turned with nothing else moving, and its vectors have no derivative."""
    var r = min(min(p, m - p), min(q, m - q))
    var by_u = _blocks_lower(s, p, m)
    var by_v = _blocks_lower(s, q, m)
    var count = m * (m - 1) // 2
    if m > _MOST_ORDER or by_u.count + by_v.count + r != count:
        return -1
    var at = _lower_places(s, m)
    var i_down = s.p.reshape(at.rows, [count, 1])
    var j_down = s.p.reshape(at.columns, [count, 1])
    # the numbers of V, then those of the angles: each is itself one entry
    var line = _counting(s.p, r)
    var rows = s.p.add(line, s.p.full([1], Float32(q + min(m - p, m - q) - r)))
    var columns = s.p.add(line, s.p.full([1], Float32(min(p, q) - r)))
    if by_v.count > 0:
        rows = s.p.join([by_v.rows, rows], 0)
        columns = s.p.join([by_v.columns, columns], 0)
    var plain = by_v.count + r
    var system = s.p.mul(s.p.compare(RULE_EQ, i_down, s.p.reshape(rows, [1, plain])),
                         s.p.compare(RULE_EQ, j_down, s.p.reshape(columns, [1, plain])))
    if by_u.count > 0:
        var a = s.p.reshape(by_u.rows, [1, by_u.count])
        var b = s.p.reshape(by_u.columns, [1, by_u.count])
        var dims: List[Int] = [count, by_u.count]
        var one = s.p.mul(_index(s.p, cs, [a, i_down], dims), _index(s.p, cs, [b, j_down], dims))
        var two = s.p.mul(_index(s.p, cs, [b, i_down], dims), _index(s.p, cs, [a, j_down], dims))
        system = s.p.join([system, s.p.sub(one, two)], 1)
    var over = _inverted(s, system, String("two of the angles are equal to float32's precision, and the factors have no derivative there"))
    var full = s.p.matmul(s.p.transpose(cs), move)
    var half = s.p.scale(s.p.sub(full, s.p.transpose(full)), Float32(0.5))
    var right = s.p.reshape(_line_of(s, half, at.rows, at.columns, count), [count, 1])
    var w = s.p.line(s.p.matmul(over, right))
    var known = s.hold(s.answer)
    var of_u = call.output == 0 or call.output == 3 or call.output == 6
    var places = by_u.copy() if of_u else by_v.copy()
    if places.count == 0:  # (blocks of order 1: a sign, which does not move)
        return stated_beside(s, known)
    var turn = _antisymmetric(s, s.p.narrow(w, 0, plain if of_u else 0, places.count), places, m)
    var moved = s.p.matmul(u, turn) if of_u else s.p.matmul(turn, vh)
    if call.output == 0 or call.output == 2:
        return s.p.add(known, moved)
    var first = p if of_u else q
    var begins = 0 if call.output == 3 or call.output == 5 else first
    var order = first if begins == 0 else m - first
    # (a block of order 1 beside a larger one is a sign: its part of `moved` is 0, and moves with X by nothing)
    return stated_beside(s, s.p.add(known, s.p.narrow(s.p.narrow(moved, 0, begins, order), 1, begins, order)))


def _cossin(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var separate = call.truth("separate", False)
    if x < 0 or s.p.rank(x) != 2 or not (call.output == 1 or _cossin_factor(call.output, separate)):
        return -1
    var p = call.whole("p", 0)
    var q = call.whole("q", 0)
    if s.arg(String("X12")) >= 0:
        var x12 = s.arg(String("X12"))
        var x21 = s.arg(String("X21"))
        var x22 = s.arg(String("X22"))
        if x21 < 0 or x22 < 0 or s.p.rank(x12) != 2 or s.p.rank(x21) != 2 or s.p.rank(x22) != 2:
            return -1
        p = s.p.dim(x, 0)
        q = s.p.dim(x, 1)
        x = s.p.join([s.p.join([x, x12], 1), s.p.join([x21, x22], 1)], 0)
    p = max(p, 1)  # (one of the two alone leaves 1 for the other)
    q = max(q, 1)
    var m = s.p.dim(x, 0)
    if s.p.dim(x, 1) != m or p >= m or q >= m:
        return -1
    var turned_sign = call.truth("swap_sign", False)
    var members = rule_mark(String("X"), 0) + ", \"p\": " + String(p) + ", \"q\": " + String(q)
    if turned_sign:
        members += ", \"swap_sign\": true"
    var u = s.p.call(String("linalg.cossin"), [s.hold(x)], members, [m, m])
    var cs = s.p.output(u, 1, [m, m])
    var vh = s.p.output(u, 2, [m, m])
    var move = s.p.matmul(s.p.matmul(s.p.transpose(u), _change(s, x)), s.p.transpose(vh))
    var known = s.hold(s.answer)
    if call.output != 1:
        return _cossin_turned(call, s, u, cs, vh, move, m, p, q)
    if not separate:
        return s.p.add(known, s.p.mul(move, _against_zero(s, cs, RULE_NE)))
    var r = min(min(p, m - p), min(q, m - q))
    var first = min(p, q) - r            # the identity block before the cosines
    var low = p + min(m - p, m - q) - r  # the row of the first sine below them
    var cosine = _diagonal_of(s, cs, first, first, r)
    var sine = _diagonal_of(s, cs, low, first, r)
    var side = Float32(-1) if turned_sign else Float32(1)
    var by_sine = s.p.mul(cosine, _diagonal_of(s, move, low, first, r))
    var by_cosine = s.p.mul(sine, _diagonal_of(s, move, first, first, r))
    return s.p.add(known, s.p.scale(s.p.sub(by_sine, by_cosine), side))


# ================================================================================================ the condition of the exponential
def _expm_cond(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    if not _square(s, a) or call.output != 0:
        return -1
    var n = s.p.dim(a, 0)
    var count = n * n
    var still = s.hold(a)
    # every direction's derivative, a row each: the matrix K turned
    var ones = s.p.full([count, 1, 1], Float32(1))
    var each = s.p.mul(ones, s.p.reshape(still, [1, n, n]))
    var directions = s.p.reshape(s.p.pattern(count, RULE_EQ), [count, n, n])
    var none = s.p.full([count, n, n], Float32(0))
    var top = s.p.join([each, directions], 2)
    var low = s.p.join([none, each], 2)
    var both = s.p.call(String("linalg.expm"), [s.p.join([top, low], 1)], rule_mark(String("A"), 0), [count, 2 * n, 2 * n])
    var corner = s.p.narrow(s.p.narrow(both, 1, 0, n), 2, n, n)
    var table = s.p.reshape(corner, [count, count])
    var left = s.p.call(String("linalg.svd"), [table], rule_mark(String("a"), 0) + ", \"full_matrices\": false", [count, count])
    var sizes = s.p.output(left, 1, [count])
    var right = s.p.output(left, 2, [count, count])
    var v = s.p.reshape(s.p.narrow(left, 1, 0, 1), [n, n])   # the direction
    var u = s.p.reshape(s.p.narrow(right, 0, 0, 1), [n, n])  # what it gives
    if count > 1:
        var pair = s.p.narrow(sizes, 0, 0, 2)
        var close = s.formula(String("le(a-b,0.00001*a)"), [String("a"), String("b")],
                              [s.p.narrow(pair, 0, 0, 1), s.p.narrow(pair, 0, 1, 1)])
        s.refuse(close, String("the two largest singular values of the derivative are equal, and their maximum has no derivative"))
    # the derivative along v in A, and the value of the quotient
    var above = s.p.join([a, v], 1)
    var below = s.p.join([s.p.full([n, n], Float32(0)), a], 1)
    var whole = s.call(String("linalg.expm"), [String("A")], [s.p.join([above, below], 0)], [2 * n, 2 * n])
    var along = s.p.narrow(s.p.narrow(whole, 0, 0, n), 1, n, n)
    var power = s.p.narrow(s.p.narrow(whole, 0, 0, n), 1, 0, n)
    var most = s.total(s.p.mul(u, along))
    var size = s.p.sqrt(s.total(s.p.mul(a, a)))
    var under = s.p.sqrt(s.total(s.p.mul(power, power)))
    var made = s.p.div(s.p.mul(most, size), under)
    stated_checked(s, made, s.answer)
    return made


# ================================================================================================ a sketch
def _sketched(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("input_matrix"))
    if a < 0 or s.p.rank(a) != 2 or call.output != 0 or call.out_shape.ndim != 2:
        return -1
    var n = s.p.dim(a, 0)
    var rows = call.out_shape.d[0]
    var members = rule_mark(String("input_matrix"), 0) + ", \"sketch_size\": " + String(rows)
    if call.at("rng") >= 0:
        members += String(", \"rng\": ") + String(call.whole("rng", 0))
    var made = -1
    var start = 0
    while start < n:  # driver-loop: over the blocks of the identity's columns (program building, once per binding)
        var width = min(_SKETCH_COLUMNS, n - start)
        var unit = s.p.pad(s.p.pattern(width, RULE_EQ), 0, start, n - start - width)
        var table = s.p.call(String("linalg.clarkson_woodruff_transform"), [unit], members, [rows, width])
        var part = s.p.matmul(table, s.p.narrow(a, 0, start, width))
        made = part if made < 0 else s.p.add(made, part)
        start += width
    return made


# ================================================================================================ products of rounded operands
def _typed(call: RuleCall, name: String) raises -> Bool:
    """Whether the call wrote array `name` with an element type of its own ({"@array": .., "@dtype": ..}): codes, not numbers."""
    if call.arguments.byte_length() == 0:
        return False
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=call.arguments.byte_length())
    raw.extend(call.arguments.as_bytes())
    var at = json_member(doc, json_parse(doc, raw), name)
    return at >= 0 and json_member(doc, at, String("@dtype")) >= 0


def _halves(mut s: RuleStatement, x: Int) raises -> Int:
    """The two signed 4-bit integers of each byte of the matrix x, the low four bits first: twice its columns."""
    var rows = s.p.dim(x, 0)
    var bytes = s.p.dim(x, 1)
    var each: List[Int] = [rows, bytes, 1]
    var low = s.formula(String("L=b-16*floor(b/16); L-16*ge(L,8)"), [String("b")], [x])
    var high = s.formula(String("H=floor(b/16); H-16*ge(H,8)"), [String("b")], [x])
    var both = s.p.join([s.p.reshape(low, each), s.p.reshape(high, each)], 2)
    return s.p.reshape(both, [rows, 2 * bytes])


def _elements(mut s: RuleStatement, x: Int, e5m2: Bool) raises -> Int:
    """The 8-bit elements of the codes x at a scale of 1. (A NaN is the logarithm of a number below 0.)"""
    if e5m2:
        return s.formula(String("S=floor(b/128); V=b-128*S; E=floor(V/4); M=V-4*E; where(ge(V,125),log(-1-b),"
                                + "(1-2*S)*where(ge(V,124),pow(2,V+100),where(gt(E,0),pow(2,E-15)*(1+M/4),M/65536)))"),
                         [String("b")], [x])
    return s.formula(String("S=floor(b/128); V=b-128*S; E=floor(V/8); M=V-8*E; where(ge(V,127),log(-1-b),"
                            + "(1-2*S)*where(gt(E,0),pow(2,E-7)*(1+M/8),M/512))"), [String("b")], [x])


def _blocks_decoded(call: RuleCall, mut s: RuleStatement, side: String, x: Int, scales: Int) raises -> Int:
    """The numbers of block-scaled rows (linalg.from_mxfp8's and from_mxfp4's): each element times the scale of its 32. The scale
    2**(z - 127) is applied in two halves, for neither of its ends is a float32's normal power."""
    var made: Int
    if call.name == "linalg.matmul_mxfp4":
        # (the four bits read as a signed integer, and back)
        made = s.formula(String("N=c+16*lt(c,0); S=floor(N/8); E=floor((N-8*S)/2); M=N-8*S-2*E; "
                                + "(1-2*S)*where(gt(E,0),pow(2,E-1)*(1+M/2),M/2)"), [String("c")], [_halves(s, x)])
    else:
        made = _elements(s, x, call.text(String("element_") + side, String("e4m3")) == "e5m2")
    var rows = s.p.dim(x, 0)
    var width = s.p.dim(made, 1)
    var across = s.p.dim(scales, 1)
    var each: List[Int] = [rows, across, 32]
    var one: List[Int] = [rows, across, 1]
    var whole: List[Int] = [rows, 32 * across]
    var blocks = s.p.reshape(s.p.fit(made, 1, 32 * across), each)
    var scaled = s.formula(String("H=floor(z/2); where(ge(z,255),log(-1-z),c*pow(2,H-64)*pow(2,z-H-63))"),
                           [String("c"), String("z")], [blocks, s.p.reshape(scales, one)])
    return s.p.narrow(s.p.reshape(scaled, whole), 1, 0, width)


def _by_rows(name: String) -> Bool:
    """Whether the product is a @ b.T, both operands read by rows."""
    return name.startswith("linalg.matmul_int") or name.startswith("linalg.matmul_mx")


def _decoded(call: RuleCall, mut s: RuleStatement, side: String, at: Int) raises -> Int:
    """The numbers that operand `side`, input `at`, holds as CODES, as it is stored; -1: it holds numbers, which the product rounds
    itself. Codes reach a rule as whole numbers, which no product takes back for codes, so they are read here by their format's own
    definition: a sign, an exponent and a fraction, or a whole number times its row's power of two."""
    var x = s.arg(side)
    if call.name.startswith("linalg.matmul_mx"):
        var scales = s.arg(String("scales_") + side)
        return -1 if scales < 0 else _blocks_decoded(call, s, side, x, scales)
    if call.name.startswith("linalg.matmul_int"):
        var exponents = s.arg(String("exponents_") + side)
        if exponents < 0:
            return -1
        var low = s.arg(String("lo_") + side)
        var codes = x if low < 0 else s.p.add(s.p.scale(x, Float32(128)), low)
        if call.name == "linalg.matmul_int4":
            codes = _halves(s, x)
        return s.formula(String("c*pow(2,e)"), [String("c"), String("e")], [codes, s.p.reshape(exponents, [s.p.dim(x, 0), 1])])
    if call.name == "linalg.matmul_bf16":
        if not call.in_ids[at]:
            return x  # (float32 numbers, which the product reads as they are; bits the call itself wrote are its numbers here)
        return s.formula(String("S=floor(b/32768); E=floor((b-32768*S)/128); M=b-32768*S-128*E; "
                                + "(1-2*S)*where(gt(E,0),pow(2,E-127)*(1+M/128),pow(2,-133)*M)"), [String("b")], [x])
    if call.name != "linalg.matmul_fp8" or not (call.in_ids[at] or _typed(call, side)):
        return -1
    if call.whole(String("scale_") + side, 127) == 255:  # (the NaN scale: every number is one)
        return s.formula(String("log(-1-b)"), [String("b")], [x])
    var made = _elements(s, x, call.text(String("element_") + side, String("e4m3")) == "e5m2")
    # the one scale byte s of the array: 2**(s - 127)
    var steps = call.whole(String("scale_") + side, 127) - 127
    var factor = Float64(1)
    for _ in range(abs(steps)):  # small-loop(a scale byte)
        factor *= 2.0 if steps > 0 else 0.5
    return s.p.scale(made, Float32(factor))


def _operand(call: RuleCall, mut s: RuleStatement, side: String, at: Int, turned: Bool, unit: Int, rows: Int, columns: Int) raises -> Int:
    """op(operand `side`) as the product read it, (rows, columns), still."""
    var codes = _decoded(call, s, side, at)
    if codes >= 0:
        if _by_rows(call.name):  # (a row of an odd count of numbers ends half a byte before its 4-bit codes)
            codes = s.p.narrow(codes, 1, 0, columns if side == "a" else rows)
        return s.hold(s.p.transpose(codes) if turned else codes)
    # the identity times it, whose every entry the rounding keeps
    var held = s.hold(s.arg(side))
    var args: List[Int] = [unit, held]
    if side == "a":
        args[0] = held
        args[1] = unit
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    if turned and not _by_rows(call.name):
        members += String(", \"transpose_") + side + "\": true"
    if call.name == "linalg.matmul_mxfp8":  # (the element this operand is rounded to; either holds the identity's 1)
        members += String(", \"element_") + side + "\": \"" + call.text(String("element_") + side, String("e4m3")) + "\""
    return s.hold(s.p.call(call.name, args, members, [rows, columns]))


def _product(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a_at = call.array(String("a"))
    var b_at = call.array(String("b"))
    if a_at < 0 or b_at < 0 or call.output != 0 or call.out_shape.ndim != 2:
        return -1
    if call.in_shapes[a_at].ndim != 2 or call.in_shapes[b_at].ndim != 2:
        return -1
    var turned_a = call.truth("transpose_a", False)
    var turned_b = call.truth("transpose_b", False)
    var m = call.out_shape.d[0]
    var n = call.out_shape.d[1]
    var inner = call.in_shapes[a_at].d[0 if turned_a else 1]
    if (s.arg(String("exponents_a")) >= 0 and call.name == "linalg.matmul_int4") or s.arg(String("scales_a")) >= 0:
        inner = call.in_shapes[b_at].d[1]  # (a is codes, it may be two a byte: b, whose gradient is asked, is numbers)
    var unit = s.p.pattern(inner, RULE_EQ)
    var made = s.hold(s.answer)
    if _by_rows(call.name):
        turned_b = True
    if s.wants(String("a")):
        var held_b = _operand(call, s, String("b"), b_at, turned_b, unit, inner, n)
        var step = _change(s, s.arg(String("a")))
        made = s.p.add(made, s.p.matmul(s.p.transpose(step) if turned_a else step, held_b))
    if s.wants(String("b")):
        var held_a = _operand(call, s, String("a"), a_at, turned_a, unit, m, inner)
        var step = _change(s, s.arg(String("b")))
        made = s.p.add(made, s.p.matmul(held_a, s.p.transpose(step) if turned_b else step))
    return made
