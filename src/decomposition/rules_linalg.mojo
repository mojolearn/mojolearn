# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE LINEAR ALGEBRA FUNCTIONS (lane w882, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d), T4 group r3): each is the adjoint of the function's differential, written with session operations and, where a
factorization is needed, with the library's own linalg function as a node (no second factorization body). The gradient
of an output y is G (the shape of y); ' is the transpose of the last two axes; a stack (..., M, N) is differentiated
matrix by matrix, and what was broadcast is summed back to its input.

  solve(a, b)       y = a^-1 b: Z = a^-T G: dB = Z, dA = -Z y'; transposed: Z = a^-1 G, dA = -y Z'. An a of ONE element
                    divides b whatever b's rows are: dB = G / a, dA = -sum of (G / a) y
  inv(a)            Y = a^-1: dA = -Y' G Y'
  det(a)            dA = G C, C the cofactors of a (THE DETERMINANT, below)     refused where a cofactor is not finite
  slogdet(a)        logabsdet: dA = G a^-T; sign is constant: 0             both refused where a is singular
  cholesky(a)       a = L L': P = the lower triangle of L' G with half its diagonal, S = L^-T P L^-1
  eigh, eigvalsh    a = V diag(w) V': of w: S = V diag(G) V'; of V: S = V (F o V'G) V', F_ij = 1 / (w_j - w_i) off the
                    diagonal, 0 on it                        of V: refused where two eigenvalues are equal
                    with a subset, w and V are its columns; of V: S = E (F o E'G) V' with E every eigenvector and F_ij =
                    1 / (w_j - e_i), 0 where e_i is w_j itself       refused where another eigenvalue equals one of w
  svd, svdvals      a = U diag(s) Vh, K = min(M, N): of s: U diag(G) Vh; of U: (U (F o (U'G - G'U)) diag(s) +
                    (I - U U') G diag(1/s)) Vh; of Vh: U (diag(s) (F o (Vh G' - G Vh')) Vh + diag(1/s) G (I - Vh'Vh)),
                    F_ij = 1 / (s_j^2 - s_i^2) off the diagonal   of U and Vh: refused where two singular values are
                    equal, and where one is 0: for U when M > N, for Vh always (its rows' signs follow U's columns, and
                    turn where a singular value passes 0)
  lstsq(a, b)       full rank, P = a^+: x: dB = P'G, dA = -P'G x' + r (P P'G)' (M > N) + P'x (G - P a G)' (N > M);
                    residues: dB = 2 r G, dA = -2 r G x'; s as svdvals; rank is a count       refused below full rank
  norm(a)           2-norm, Frobenius: a G / norm, refused at 0. Of a matrix: 'nuc': U Vh G, refused below full rank;
                    2 and -2: u v' G of that singular value, refused where it is 0; 1, -1, inf, -inf: sign(a) G in the
                    column or row whose sum is the norm, refused where the norm is 0. Of a vector: 1: sign(a) G; inf,
                    -inf: sign(a) G at the entry whose size is the norm, refused as the sums are; any other order p but
                    0: sign(a) (|a| / norm)^(p - 1) G, refused where the norm is 0 and, for p < 1, at an entry of 0 (its
                    derivative is infinite); 0 counts entries and has no rule.
                    A TIE IS SHARED (lane w1026; before, it was refused here and served by
                    linalg.cond): c columns, rows or entries that reach the norm take G / c each, and c singular
                    values equal to float32 take U_t V_t' G / c over their vectors, the same for every basis of them:
                    torch.amax's and jax.numpy.max's rule, the derivative of every loss that weighs the tied ones equally

THE DETERMINANT (lane w921). det is a polynomial of a's entries, so its derivative exists at every matrix: d det / d a_ij is
the cofactor C_ij, and C = adj(a)'. At rank N - 1 C is (the product of the singular values that are not 0) times u v' of the
one that is, and at a lower rank it is 0. One quantity, computed three ways by what is known when the rule is bound:
  N <= 3            the cofactors as they are defined, products of entries: no factorization and no inverse, the same at
                    singular, nearly singular and regular matrices
  N >= 4, regular   C = det(a) a^-T (every determinant of the stack is a normal float32 number: `fn_det_extent`)
  N >= 4, else      a = U diag(s) Vh, so C = det(U Vh) U diag(p) Vh with p_i the product of the other singular values: no
                    division, so it holds at every rank, and where the determinant itself leaves float32's range
The factorization and the determinant of U Vh are linalg.svd and linalg.det as nodes.

AT A CORNER THAT IS SERVED the answer is a limit, not a derivative of both sides. Repeated eigenvalues or singular values
in w or s, and a singular value of 0 in s: the gradient at the vectors the factorization answered, the limit along matrices
with those vectors and values that differ; it is the derivative of every loss that weighs the equal ones equally (a trace, a
sum). An entry of 0 in a sum of |a|: 0, halfway between its two sides, as the session's own abs. A vector whose sign is
fixed by its largest entry: the side on which that entry stays the largest.

ONE TRIANGLE. cholesky, eigh, eigvalsh, and solve and inv with a structured assume_a read a part of a. The gradient is that
of the function as it is: an entry that is not read has gradient 0, and an entry of a symmetric matrix's named triangle
stands for two (S + S' there, S on the diagonal), so it agrees with differences of the function's own answers.

EQUAL means equal to float32: values closer than max(M, N) times float32's epsilon times the largest one, which is the error
of the factorization that made them. The refusal is raised before a backward writes a gradient (function_rule_kit.mojo,
THE GUARD). NO RULE (the node refuses by name; `fn_linalg_words` says what is served): eigh and eigvalsh with b; svd with
hermitian=True, or the vectors full_matrices adds to a matrix that is not square (they are any basis of a null space); the
vector norm of order 0.

WIDTHS. Every function here computes in float32, so its rule loses nothing by running in float32 (det multiplies a float64
product of float32 pivots: its rule reads that product rounded once). An integer argument is read as its values.

WHERE IT LIVES (lane w1110, 2026-12-30; AGENTS.md "Where a body lives"). This module was autograd/function_rules_linalg.mojo
(`git mv`): it lives with the functions it differentiates and is answered by their rows, decomposition/rule_rows_linalg.mojo,
in the units that hold them (decomposition, linalgfn). No unit that holds a session compiles it.

CARE: once per node and set of shapes (`fn_det_extent`: once per determinant node that carries a gradient). State: none.
Unsafe memory operations: none."""
from std.memory import bitcast
from autograd.rankn import ShapeN, rn_broadcast
from autograd.function_node_words import FnOut  # lane w1110: where an output of a call lies (was function_node's FnRecord)
from autograd.function_rule_kit import (
    RuleProgram, RuleCall, RuleBuild, rule_mark, rule_axes_text, RULE_EPS, RULE_EQ, RULE_GT, RULE_GE, RULE_LE, RULE_NE,
)
from core.result_store import result_at
from training.checkpoint import _get_u64

#: the rules' numbers in the table of autograd/function_rules.mojo: 8820 .. 8839
comptime FN_RULE_LINALG_FIRST = 8820
comptime _SOLVE = 8820
comptime _INV = 8821
comptime FN_RULE_DET = 8822
comptime _SLOGDET = 8823
comptime _CHOLESKY = 8824
comptime _EIGH = 8825
comptime _EIGVALSH = 8826
comptime _SVD = 8827
comptime _SVDVALS = 8828
comptime _LSTSQ = 8829
comptime _NORM = 8830

#: the range of the normal float32 numbers, as `fn_det_extent` reads a float64 determinant
comptime _F32_LEAST = Float64(1.1754943508222875e-38)
comptime _F32_MOST = Float64(3.4028234663852886e38)

#: the part of a matrix a function reads
comptime _GENERAL = 0
comptime _DIAGONAL = 1
comptime _UPPER = 2
comptime _LOWER = 3
comptime RULE_SYMMETRIC = 4
comptime _TRIDIAGONAL = 5


def fn_linalg_find(name: String) -> Int:
    """The rule of linalg function `name`, -1 for none. Once per function node per session."""
    if not name.startswith("linalg."):
        return -1
    if name == "linalg.solve":
        return _SOLVE
    if name == "linalg.inv":
        return _INV
    if name == "linalg.det":
        return FN_RULE_DET
    if name == "linalg.slogdet":
        return _SLOGDET
    if name == "linalg.cholesky":
        return _CHOLESKY
    if name == "linalg.eigh":
        return _EIGH
    if name == "linalg.eigvalsh":
        return _EIGVALSH
    if name == "linalg.svd":
        return _SVD
    if name == "linalg.svdvals":
        return _SVDVALS
    if name == "linalg.lstsq":
        return _LSTSQ
    if name == "linalg.norm":
        return _NORM
    return -1


def fn_linalg_words(name: String) -> String:
    """What the rule of linalg function `name` serves, for the refusal of what it does not; empty: every argument, or a
    function without a rule. Error path only."""
    if name == "linalg.eigh" or name == "linalg.eigvalsh":
        return String(". Its rule serves the gradient with respect to a of the standard problem (no b), with either subset")
    if name == "linalg.svd":
        return (String(". Its rule serves s, and U and Vh with full_matrices=False or a square a; not hermitian=True, nor the ")
                + "vectors full_matrices=True adds, which are any basis of a null space")
    if name == "linalg.lstsq":
        return String(". Its rule serves x, residues and s, with respect to a and b (b of one dimension or more)")
    if name == "linalg.norm":
        return (String(". Its rule serves ord None, 'fro', 'nuc', 1, -1, 2, -2, inf and -inf of a matrix, and every order of a ")
                + "vector but 0, which counts entries")
    return String("")


def fn_det_extent(out_names: List[String], outs: List[FnOut]) raises -> Int:
    """Which form of the cofactors the determinant node takes whose call answered the outputs `out_names`, each where
    `outs` says (the session's record of the call, read in place through the rule door: lane w1110; before, the record
    itself, autograd/function_node.mojo FnRecord, which this module no longer imports) (module note, THE DETERMINANT): 0 when every
    determinant it answered is a normal float32 number, so det(a) a^-T holds; 1 when one is 0 (the factor met a pivot of
    0), outside float32's range or not a number. Part of the binding's signature, as a solver's extent
    (autograd/ops_api.mojo `_function_graph`). The determinants are the call's own host answer: nothing is computed or
    downloaded for this. Once per determinant node that carries a gradient, one compare per matrix of its stack."""
    for k in range(len(out_names)):  # small-loop(the call's one output)
        if out_names[k] != "det" or k >= len(outs) or outs[k].result == 0:
            continue
        ref field = result_at(outs[k].result)[].arrays[outs[k].field]
        var count = field.count()
        if field.on_device() or len(field.data) < 8 * count:
            return 1
        for i in range(count):  # driver-loop: over the stack's matrices (one float64 word each)
            var size = abs(bitcast[DType.float64](_get_u64(field.data, 8 * i)))
            if not (size >= _F32_LEAST and size <= _F32_MOST):
                return 1
        return 0
    return 1


def fn_linalg_rule(rule: Int, call: RuleCall, mut r: RuleBuild, extent: Int = 1) raises -> Bool:
    """The programs of `rule` for this node into `r`; False: no rule for these arguments (module note). `extent`:
    `fn_det_extent`'s word for a determinant; 1, the form that holds at every matrix, when the caller has none."""
    if rule == _SOLVE:
        return _solve(call, r)
    if rule == _LSTSQ:
        return _lstsq(call, r)
    # the functions of one matrix `a` (eigh's `b` has no rule)
    if len(call.array_keys) != 1 or call.array("a") != 0 or call.in_ids[0]:
        return False
    if rule == _NORM:
        return _norm(call, r)
    if call.in_shapes[0].ndim < 2:
        return False
    if rule == _INV:
        return _inv(call, r)
    if rule == FN_RULE_DET or rule == _SLOGDET:
        return _det(call, r, rule == _SLOGDET, extent)
    if rule == _CHOLESKY:
        return rule_cholesky(call, r)
    if rule == _EIGH or rule == _EIGVALSH:
        return _eigh(call, r, rule == _EIGH and not call.truth("eigvals_only", False))
    return _svd(call, r, rule == _SVD and call.truth("compute_uv", True))


# ---------------------------------------------------------------- shared steps
# (the `rule_*` ones are this module's interface: decomposition/rules_linalg2.mojo is written with them too)
# (an ids operand read as its values is the kit's: autograd/function_rule_kit.mojo RuleProgram.values)

def rule_extents(lead: List[Int], a: Int, b: Int = -1) -> List[Int]:
    """The extents of a stack's member: lead + (a,) or lead + (a, b)."""
    var dims = lead.copy()
    dims.append(a)
    if b >= 0:
        dims.append(b)
    return dims^


def rule_lead_of(shape: ShapeN, core: Int) -> List[Int]:
    """The extents of `shape` before its last `core` axes."""
    var dims = List[Int]()
    for k in range(shape.ndim - core):  # small-loop(the tensor's axes: at most 8)
        dims.append(shape.d[k])
    return dims^


def rule_stack_count(shape: ShapeN) -> Int:
    """How many matrices a stack (..., M, N) holds."""
    var count = 1
    for k in range(shape.ndim - 2):  # small-loop(the stack's axes: at most 6)
        count *= shape.d[k]
    return count


def rule_columns_together(mut p: RuleProgram, v: Int) raises -> Int:
    """The columns of every matrix of the stack v (..., M, K) as the rows of one matrix (stack K, M)."""
    var turned = p.transpose(v)
    return p.reshape(turned, [rule_stack_count(p.shapes[v]) * p.dim(v, -1), p.dim(v, -2)])


def rule_outer(mut p: RuleProgram, u: Int, v: Int, target: ShapeN) raises -> Int:
    """u v' of the stacks u (..., M, K) and v (..., N, K), for the gradient of an input of shape `target`. One matrix that a
    whole stack was solved with (multiplied by) takes the sum over the stack as ONE product of all their columns: a
    product a member would hold a matrix a member, more than the call itself. (Moved here with the three steps above
    from autograd/function_rules_linalg2.mojo `_outer`, lane w1026: `_solve` below takes it too.)"""
    if rule_stack_count(target) == 1 and rule_stack_count(p.shapes[u]) > 1 and p.shapes[u].count() > 0:
        var left = rule_columns_together(p, u)
        var right = rule_columns_together(p, v)
        var total = p.matmul(p.transpose(left), right)
        return p.reshape(total, rule_extents(rule_lead_of(target, 2), p.dim(u, -2), p.dim(v, -2)))
    return p.matmul(u, p.transpose(v))


def rule_column(mut p: RuleProgram, v: Int, vector: Bool) raises -> Int:
    """A right-hand side as a matrix: a 1-D one is one column."""
    if not vector:
        return v
    var dims = p.dims(v)
    dims.append(1)
    return p.reshape(v, dims)


def _structure(call: RuleCall) -> Int:
    """The part of `a` that assume_a names (linalg.solve's and linalg.inv's words)."""
    var word = call.text("assume_a", String("general"))
    if word == "diagonal":
        return _DIAGONAL
    if word == "upper triangular":
        return _UPPER
    if word == "lower triangular":
        return _LOWER
    if word == "tridiagonal":
        return _TRIDIAGONAL
    if (word == "pos" or word == "positive definite" or word == "sym" or word == "symmetric" or word == "her"
            or word == "hermitian"):
        return RULE_SYMMETRIC
    return _GENERAL


def rule_read_part(mut p: RuleProgram, s: Int, structure: Int, lower: Bool) raises -> Int:
    """The gradient `s` of a whole matrix as the gradient of the entries the function reads (module note, ONE
    TRIANGLE)."""
    if structure == _GENERAL:
        return s
    var n = p.dim(s, -1)
    if structure == _DIAGONAL:
        var on = p.pattern(n, RULE_EQ)
        return p.mul(s, on)
    if structure == _UPPER or structure == _LOWER:
        var kept = p.pattern(n, RULE_LE if structure == _UPPER else RULE_GE)
        return p.mul(s, kept)
    if structure == _TRIDIAGONAL:
        var near = p.band(n, 1)
        return p.mul(s, near)
    var both = p.add(s, p.transpose(s))
    var kept = p.pattern(n, RULE_GE if lower else RULE_LE)
    var on = p.pattern(n, RULE_EQ)
    var triangle = p.mul(both, kept)
    var once = p.mul(s, on)
    return p.sub(triangle, once)


def rule_truth_text(value: Bool) -> String:
    """A bool as JSON."""
    return String("true") if value else String("false")


def rule_thin_svd(mut p: RuleProgram, a: Int) raises -> List[Int]:
    """[U (..., M, K), s (..., K), Vh (..., K, N)] of value a: linalg.svd as a node."""
    var lead = p.lead(a, 2)
    var m = p.dim(a, -2)
    var n = p.dim(a, -1)
    var k = min(m, n)
    var u = p.call(String("linalg.svd"), [a], rule_mark(String("a"), 0) + ", \"full_matrices\": false", rule_extents(lead, m, k))
    var s = p.output(u, 1, rule_extents(lead, k))
    var vh = p.output(u, 2, rule_extents(lead, k, n))
    var parts: List[Int] = [u, s, vh]
    return parts^


def _near(mut p: RuleProgram, gap: Int, values: Int, size: Int) raises -> Int:
    """1.0 where `gap` (..., R, C) is within the error of the factorization that made `values` (..., K): size times
    float32's epsilon times the largest of them."""
    var sizes = p.abs(values)
    var top = p.largest(sizes, [p.rank(values) - 1])
    var bound = p.scale(top, Float32(size) * RULE_EPS)
    var per_matrix = p.reshape(bound, rule_extents(p.lead(values, 1), 1, 1))
    return p.compare(RULE_LE, gap, per_matrix)


def _equal_pairs(mut p: RuleProgram, values: Int, size: Int) raises -> Int:
    """(..., K, K): 1.0 where two different ones of `values` (..., K) are equal to float32."""
    var lead = p.lead(values, 1)
    var k = p.dim(values, -1)
    var column = p.reshape(values, rule_extents(lead, 1, k))
    var row = p.reshape(values, rule_extents(lead, k, 1))
    var difference = p.sub(column, row)
    var gap = p.abs(difference)
    var near = _near(p, gap, values, size)
    var off = p.pattern(k, RULE_NE)
    return p.mul(near, off)


def rule_zero_values(mut p: RuleProgram, values: Int, size: Int) raises -> Int:
    """(..., 1, K): 1.0 where one of the singular `values` (..., K) is 0 to float32."""
    var line = p.reshape(values, rule_extents(p.lead(values, 1), 1, p.dim(values, -1)))
    return _near(p, line, values, size)


def rule_either(mut p: RuleProgram, a: Int, b: Int) raises -> Int:
    """Both flags in one line of values."""
    var flat_a = p.line(a)
    var flat_b = p.line(b)
    return p.join([flat_a, flat_b], 0)


def _inverse_gaps(mut p: RuleProgram, values: Int, squares: Bool) raises -> Int:
    """F (..., K, K): 1 / (v_j - v_i) (of the squares: 1 / ((v_j - v_i) (v_j + v_i))) off the diagonal, 0 on it."""
    var lead = p.lead(values, 1)
    var k = p.dim(values, -1)
    var column = p.reshape(values, rule_extents(lead, 1, k))
    var row = p.reshape(values, rule_extents(lead, k, 1))
    var gap = p.sub(column, row)
    if squares:
        gap = p.mul(gap, p.add(column, row))
    var on = p.pattern(k, RULE_EQ)
    var off = p.pattern(k, RULE_NE)
    # (the diagonal's 0 becomes 1 before the division, and the quotient there is dropped after it)
    var divisor = p.pick(on, on, gap)
    var inverse = p.reciprocal(divisor)
    return p.mul(inverse, off)


# ---------------------------------------------------------------- the rules

def _solve(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var ia = call.array("a")
    var ib = call.array("b")
    if len(call.array_keys) != 2 or ia < 0 or ib < 0:
        return False
    if call.in_shapes[ia].count() == 1:
        return _divide(call, r, ia, ib)
    if call.in_shapes[ia].ndim < 2 or call.in_shapes[ib].ndim < 1:
        return False
    var vector = call.in_shapes[ib].ndim == 1
    var transposed = call.truth("transposed", False)
    var lower = call.truth("lower", False)
    var a = r.keep_input(ia)
    var y = r.keep_answer() if r.wants(ia) else -1
    var g = r.gradient()
    var right = rule_column(r.backward, g, vector)
    var members = (rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1) + ", \"transposed\": "
                   + rule_truth_text(not transposed) + ", \"lower\": " + rule_truth_text(lower))
    if call.is_text("assume_a"):
        members += ", \"assume_a\": \"" + call.text("assume_a", String("")) + "\""
    var shape = r.backward.dims(right)
    var z = r.backward.call(String("linalg.solve"), [a, right], members, shape)
    if r.wants(ia):
        var x = rule_column(r.backward, y, vector)
        # Z y' (transposed: y Z'). One matrix a with a stack of right-hand sides takes the sum over the stack as one
        # product of all their columns (`rule_outer`, lane w1026): before, a product a member was made and then summed, a
        # matrix of a's size for each right-hand side
        var product = rule_outer(r.backward, x if transposed else z, z if transposed else x, call.in_shapes[ia])
        var whole = r.backward.scale(product, Float32(-1))
        var part = rule_read_part(r.backward, whole, _structure(call), lower)
        r.give(ia, part)
    if r.wants(ib):
        var answer_shape = r.backward.dims(g)
        var db = r.backward.reshape(z, answer_shape)
        r.give(ib, db)
    return True


def _divide(call: RuleCall, mut r: RuleBuild, ia: Int, ib: Int) raises -> Bool:
    """linalg.solve with an a of one element: y = b / a for a b of any shape (SciPy's rule; assume_a, lower and transposed
    are not read there). Every value of b is one right-hand side, so a takes the sum over all of them, and b need not have
    a's one row."""
    var a = r.keep_input(ia)
    var y = r.keep_answer() if r.wants(ia) else -1
    var g = r.gradient()
    var values = r.backward.values(a, call.in_ids[ia])
    var divisor = r.backward.reshape(values, List[Int](length=r.backward.rank(g), fill=1))
    var z = r.backward.div(g, divisor)
    if r.wants(ia):
        var product = r.backward.mul(z, y)
        var flat = r.backward.line(product)
        var total = r.backward.sum(flat, [0])
        var less = r.backward.scale(total, Float32(-1))
        var da = r.backward.reshape(less, call.in_shapes[ia].dims())
        r.give(ia, da)
    r.give(ib, z)
    return True


def _inv(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var y = r.keep_answer()
    var g = r.gradient()
    var turned = r.backward.transpose(y)
    var left = r.backward.matmul(turned, g)
    var product = r.backward.matmul(left, turned)
    var whole = r.backward.scale(product, Float32(-1))
    var part = rule_read_part(r.backward, whole, _structure(call), call.truth("lower", False))
    r.give(0, part)
    return True


def _small_cofactors(mut p: RuleProgram, a: Int, n: Int) raises -> Int:
    """The cofactors of the n x n matrices `a`, n of 1, 2 or 3, as they are defined."""
    if n == 1:
        var shape = p.dims(a)
        return p.full(shape, Float32(1))
    if n == 2:
        # [[a, b], [c, d]] read backwards is [[d, c], [b, a]], and the two entries off the diagonal change sign
        var last = p.rank(a) - 1
        var axes: List[Int] = [last - 1, last]
        var turned = p.flip(a, axes)
        var on = p.pattern(2, RULE_EQ)
        var twice = p.scale(on, Float32(2))
        var one = p.number(on, Float32(1))
        var signs = p.sub(twice, one)
        return p.mul(turned, signs)
    # C_ij = a_(i+1, j+1) a_(i+2, j+2) - a_(i+1, j+2) a_(i+2, j+1), the places counted round the matrix (the signs of the
    # definition come with the turn): read off a matrix of five rows and columns that repeats the first two
    var top = p.narrow(a, -2, 0, 2)
    var rows = p.join([a, top], -2)
    var left = p.narrow(rows, -1, 0, 2)
    var wide = p.join([rows, left], -1)
    var near = p.narrow(wide, -2, 1, 3)
    var far = p.narrow(wide, -2, 2, 3)
    var near_1 = p.narrow(near, -1, 1, 3)
    var far_2 = p.narrow(far, -1, 2, 3)
    var near_2 = p.narrow(near, -1, 2, 3)
    var far_1 = p.narrow(far, -1, 1, 3)
    var first = p.mul(near_1, far_2)
    var second = p.mul(near_2, far_1)
    return p.sub(first, second)


def _other_products(mut p: RuleProgram, values: Int) raises -> Int:
    """(..., 1, K): at place i the product of the other ones of `values` (..., K). Row i of a (K, K) matrix holds them all
    with 1 for the i-th, and its halves are multiplied together until one column is left: no division, so a value of 0
    is a value like any other."""
    var lead = p.lead(values, 1)
    var k = p.dim(values, -1)
    var line = p.reshape(values, rule_extents(lead, 1, k))
    var on = p.pattern(k, RULE_EQ)
    var left = p.pick(on, on, line)
    var width = k
    while width > 1:  # small-loop(the halvings of K)
        var half = width // 2
        var first = p.narrow(left, -1, 0, half)
        var second = p.narrow(left, -1, half, half)
        var product = p.mul(first, second)
        if width % 2 == 1:
            var last = p.narrow(left, -1, width - 1, 1)
            product = p.join([product, last], -1)
        left = product
        width -= half
    return p.reshape(left, rule_extents(lead, 1, k))


def _not_finite(mut p: RuleProgram, v: Int) raises -> Int:
    """1.0 for each value of `v` that is an infinity or not a number."""
    var itself = p.sub(v, v)
    var none = p.number(v, Float32(0))
    return p.compare(RULE_NE, itself, none)


def _det_cofactors(call: RuleCall, mut r: RuleBuild, n: Int) raises -> Bool:
    """dA = G C with the cofactors C taken without the inverse, at any matrix (module note, THE DETERMINANT)."""
    var a = r.keep_input(0)
    var g = r.gradient()
    var words = String("a cofactor of the matrix is not finite in float32, and the cofactors are the derivative")
    var one_each = rule_extents(r.backward.lead(a, 2), 1, 1)
    if n <= 3:
        var cofactors = _small_cofactors(r.backward, a, n)
        var weight = r.backward.reshape(g, one_each)
        var da = r.backward.mul(cofactors, weight)
        r.give(0, da)
        if n > 1:
            var made = _small_cofactors(r.guard, 0, n)
            var flag = _not_finite(r.guard, made)
            r.refuse_if(flag, words)
        return True
    var parts = rule_thin_svd(r.backward, a)
    var turn = r.backward.matmul(parts[0], parts[2])
    # det(U Vh) is 1 or -1 up to its rounding
    var turn_det = r.backward.call(String("linalg.det"), [turn], rule_mark(String("a"), 0), call.out_shape.dims())
    var side = r.backward.sign(turn_det)
    var signed = r.backward.mul(g, side)
    var weight = r.backward.reshape(signed, one_each)
    var products = _other_products(r.backward, parts[1])
    var scaled = r.backward.mul(parts[0], products)
    var cofactors = r.backward.matmul(scaled, parts[2])
    var da = r.backward.mul(cofactors, weight)
    r.give(0, da)
    # the guard: an entry of a that is not finite (read as 0 by the singular values, which refuse it), or a product that is not
    var bad_entry = _not_finite(r.guard, 0)
    var none = r.guard.number(0, Float32(0))
    var clean = r.guard.pick(bad_entry, none, 0)
    var per_matrix = rule_extents(r.guard.lead(0, 2), n)
    var values = r.guard.call(String("linalg.svdvals"), [clean], rule_mark(String("a"), 0), per_matrix)
    var checked = _other_products(r.guard, values)
    var bad_product = _not_finite(r.guard, checked)
    var flag = rule_either(r.guard, bad_entry, bad_product)
    r.refuse_if(flag, words)
    return True


def _det(call: RuleCall, mut r: RuleBuild, log_form: Bool, extent: Int) raises -> Bool:
    if log_form and call.output == 0:
        _ = r.gradient()  # the sign is constant wherever the derivative exists: gradient 0
        r.refuse_answer(True, String("the matrix is singular, where the sign of the determinant jumps"))
        return True
    var n = call.in_shapes[0].d[call.in_shapes[0].ndim - 1]
    if not log_form and n > 0 and (n <= 3 or extent != 0):
        return _det_cofactors(call, r, n)
    var a = r.keep_input(0)
    var y = -1 if log_form else r.keep_answer()
    var g = r.gradient()
    var shape = r.backward.dims(a)
    var inverse = r.backward.call(String("linalg.inv"), [a], rule_mark(String("a"), 0), shape)
    var turned = r.backward.transpose(inverse)
    var one_each = rule_extents(r.backward.lead(a, 2), 1, 1)
    var weight = r.backward.reshape(g, one_each)
    if not log_form:
        var values = r.backward.reshape(y, one_each)
        weight = r.backward.mul(weight, values)
    var da = r.backward.mul(turned, weight)
    r.give(0, da)
    # a singular matrix answers the logarithm -infinity. A determinant needs no guard here: `fn_det_extent` has seen that
    # every one is a normal number (or the matrix is empty)
    if log_form:
        r.refuse_answer(False, String("the matrix is singular, where the logarithm of its determinant is -infinity"))
    return True


def rule_cholesky(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var lower = call.truth("lower", False)
    var factor = r.keep_answer()
    var g = r.gradient()
    if not lower:
        # U = L'
        factor = r.backward.transpose(factor)
        g = r.backward.transpose(g)
    var n = r.backward.dim(factor, -1)
    var turned = r.backward.transpose(factor)
    var product = r.backward.matmul(turned, g)
    var kept = r.backward.pattern(n, RULE_GE)
    var on = r.backward.pattern(n, RULE_EQ)
    var half = r.backward.scale(on, Float32(-0.5))
    var weights = r.backward.add(kept, half)
    var middle = r.backward.mul(product, weights)
    # S = L^-T P L^-1, read through its transpose: S' = L^-T (L^-T P)'
    var members = (rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1) + ", \"trans\": 1, \"lower\": true")
    var shape = r.backward.dims(middle)
    var left = r.backward.call(String("linalg.solve_triangular"), [factor, middle], members, shape)
    var left_turned = r.backward.transpose(left)
    var s = r.backward.call(String("linalg.solve_triangular"), [factor, left_turned], members, shape)
    var part = rule_read_part(r.backward, s, RULE_SYMMETRIC, lower)
    r.give(0, part)
    return True


def rule_float_text(v: Float64) -> String:
    """A number as the JSON text of a function node's arguments (an infinity in Python's spelling, which the core's
    reader takes)."""
    if v - v != 0.0 and v == v:
        return String("Infinity") if v > 0.0 else String("-Infinity")
    return String(v)


def _subset_text(call: RuleCall) -> String:
    """The members that hand eigh's own subset to an eigh a rule calls (nothing when the node named none)."""
    var text = String("")
    var by_index = call.whole_list("subset_by_index")
    if len(by_index) > 0:
        text += ", \"subset_by_index\": " + rule_axes_text(by_index)
    var at = call.at("subset_by_value")
    if at >= 0:
        text += ", \"subset_by_value\": ["
        for k in range(len(call.values[at].numbers)):  # small-loop(the interval's two bounds)
            if k > 0:
                text += ", "
            text += rule_float_text(call.values[at].numbers[k])
        text += "]"
    return text^


def _eigh(call: RuleCall, mut r: RuleBuild, vectors: Bool) raises -> Bool:
    """Outputs: 0 the eigenvalues w (..., M), 1 the eigenvectors v (..., N, M)."""
    var subset = _subset_text(call)
    var lower = call.truth("lower", True)
    var members = rule_mark(String("a"), 0) + ", \"lower\": " + rule_truth_text(lower)
    var lead = List[Int]()
    var r_a = call.in_shapes[0].ndim
    for k in range(r_a - 2):  # small-loop(the stack's axes: at most 6)
        lead.append(call.in_shapes[0].d[k])
    var n = call.in_shapes[0].d[r_a - 1]
    if call.output == 0:
        var m = call.out_shape.d[call.out_shape.ndim - 1]
        var v = -1
        var a = -1
        if vectors:
            v = r.keep_output(1, rule_extents(lead, n, m))
        else:
            a = r.keep_input(0)
        var g = r.gradient()
        if not vectors:
            # the same call with its vectors: those of the values this node answered, a subset's too
            var w = r.backward.call(String("linalg.eigh"), [a], members + subset, rule_extents(lead, m))
            v = r.backward.output(w, 1, rule_extents(lead, n, m))
        var weight = r.backward.reshape(g, rule_extents(lead, 1, m))
        var scaled = r.backward.mul(v, weight)
        var turned = r.backward.transpose(v)
        var s = r.backward.matmul(scaled, turned)
        var part = rule_read_part(r.backward, s, RULE_SYMMETRIC, lower)
        r.give(0, part)
        return True
    if call.output != 1:
        return False
    if subset.byte_length() > 0:
        _subset_vectors(call, r, lead, n, members, lower)
        return True
    var v = r.keep_answer()
    var w = r.keep_output(0, rule_extents(lead, n))
    var g = r.gradient()
    var turned = r.backward.transpose(v)
    var inner = r.backward.matmul(turned, g)
    var gaps = _inverse_gaps(r.backward, w, False)
    var weighted = r.backward.mul(inner, gaps)
    var left = r.backward.matmul(v, weighted)
    var s = r.backward.matmul(left, turned)
    var part = rule_read_part(r.backward, s, RULE_SYMMETRIC, lower)
    r.give(0, part)
    var values = r.guard.output(r.n, 0, rule_extents(lead, n))
    var flag = _equal_pairs(r.guard, values, n)
    r.refuse_if(flag, String("two eigenvalues are equal to float32's precision, where the eigenvectors have no derivative"))
    return True


def _gaps_from(mut p: RuleProgram, every: Int, chosen: Int) raises -> Int:
    """(..., N, M): chosen_j - every_i, of `every` (..., N) and `chosen` (..., M)."""
    var lead = p.lead(every, 1)
    var column = p.reshape(chosen, rule_extents(lead, 1, p.dim(chosen, -1)))
    var row = p.reshape(every, rule_extents(lead, p.dim(every, -1), 1))
    return p.sub(column, row)


def _subset_vectors(call: RuleCall, mut r: RuleBuild, lead: List[Int], n: Int, members: String, lower: Bool) raises:
    """The vectors of a subset of the eigenvalues: each turns towards EVERY other eigenvector, those outside the subset
    too, so the rule asks linalg.eigh for all of them (module note: S = E (F o E'G) V')."""
    var m = call.out_shape.d[call.out_shape.ndim - 1]
    var v = r.keep_answer()
    var w = r.keep_output(0, rule_extents(lead, m))
    var a = r.keep_input(0)
    var g = r.gradient()
    var every = r.backward.call(String("linalg.eigh"), [a], members, rule_extents(lead, n))
    var basis = r.backward.output(every, 1, rule_extents(lead, n, n))
    var gap = _gaps_from(r.backward, every, w)
    # a chosen value is within the tolerance of itself alone (the guard has seen it), and its own place takes 0
    var size = r.backward.abs(gap)
    var itself = _near(r.backward, size, every, n)
    var divisor = r.backward.pick(itself, itself, gap)
    var inverse = r.backward.reciprocal(divisor)
    var zero = r.backward.number(itself, Float32(0))
    var off = r.backward.compare(RULE_EQ, itself, zero)
    var gaps = r.backward.mul(inverse, off)
    var basis_turned = r.backward.transpose(basis)
    var inner = r.backward.matmul(basis_turned, g)
    var weighted = r.backward.mul(inner, gaps)
    var left = r.backward.matmul(basis, weighted)
    var v_turned = r.backward.transpose(v)
    var s = r.backward.matmul(left, v_turned)
    var part = rule_read_part(r.backward, s, RULE_SYMMETRIC, lower)
    r.give(0, part)
    var values = r.guard.call(String("linalg.eigvalsh"), [0], members, rule_extents(lead, n))
    var chosen = r.guard.output(r.n, 0, rule_extents(lead, m))
    var distance = _gaps_from(r.guard, values, chosen)
    var sizes = r.guard.abs(distance)
    var near = _near(r.guard, sizes, values, n)
    var counts = r.guard.sum(near, [r.guard.rank(near) - 2])
    var one = r.guard.number(counts, Float32(1))
    var flag = r.guard.compare(RULE_GT, counts, one)
    r.refuse_if(flag, String("an eigenvalue of the subset equals another eigenvalue to float32's precision, where its ")
                + "eigenvector has no derivative")


def _svd(call: RuleCall, mut r: RuleBuild, vectors: Bool) raises -> Bool:
    """Outputs of svd: 0 U, 1 s, 2 Vh; of svdvals: 0 the values."""
    if call.truth("hermitian", False):
        return False
    var full = call.truth("full_matrices", True)
    var r_a = call.in_shapes[0].ndim
    var lead = List[Int]()
    for k in range(r_a - 2):  # small-loop(the stack's axes: at most 6)
        lead.append(call.in_shapes[0].d[k])
    var m = call.in_shapes[0].d[r_a - 2]
    var n = call.in_shapes[0].d[r_a - 1]
    var k = min(m, n)
    var u_shape = rule_extents(lead, m, m if full else k)
    var vh_shape = rule_extents(lead, n if full else k, n)
    if not vectors or call.output == 1:
        # the singular values
        var u = -1
        var vh = -1
        var a = -1
        if vectors:
            u = r.keep_output(0, u_shape)
            vh = r.keep_output(2, vh_shape)
        else:
            a = r.keep_input(0)
        var g = r.gradient()
        if vectors:
            u = r.backward.narrow(u, -1, 0, k)
            vh = r.backward.narrow(vh, -2, 0, k)
        else:
            var parts = rule_thin_svd(r.backward, a)
            u = parts[0]
            vh = parts[2]
        var da = rule_weighted_product(r.backward, u, g, vh)
        r.give(0, da)
        return True
    if call.output != 0 and call.output != 2:
        return False
    var of_u = call.output == 0
    # what full_matrices adds beyond K is any basis of the rest: no derivative
    if full and ((of_u and m > n) or (not of_u and n > m)):
        return False
    var y = r.keep_answer()
    var s = r.keep_output(1, rule_extents(lead, k))
    var other = r.keep_output(2 if of_u else 0, vh_shape if of_u else u_shape)
    var g = r.gradient()
    var gaps = _inverse_gaps(r.backward, s, True)
    var da: Int
    if of_u:
        var vh = r.backward.narrow(other, -2, 0, k)
        var y_turned = r.backward.transpose(y)
        var inner = r.backward.matmul(y_turned, g)                     # U'G
        var skew = r.backward.sub(inner, r.backward.transpose(inner))  # U'G - G'U
        var weighted = r.backward.mul(skew, gaps)
        var line = r.backward.reshape(s, rule_extents(lead, 1, k))
        var core = r.backward.mul(r.backward.matmul(y, weighted), line)
        if m > k:
            var inside = r.backward.matmul(y, inner)
            var outside = r.backward.sub(g, inside)
            var rest = r.backward.div(outside, line)
            core = r.backward.add(core, rest)
        da = r.backward.matmul(core, vh)
    else:
        var u = r.backward.narrow(other, -1, 0, k)
        var g_turned = r.backward.transpose(g)
        var inner = r.backward.matmul(y, g_turned)                     # Vh G'
        var inner_turned = r.backward.transpose(inner)                 # G Vh'
        var skew = r.backward.sub(inner, inner_turned)
        var weighted = r.backward.mul(skew, gaps)
        var line = r.backward.reshape(s, rule_extents(lead, k, 1))
        var core = r.backward.mul(r.backward.matmul(weighted, y), line)
        if n > k:
            var inside = r.backward.matmul(inner_turned, y)
            var outside = r.backward.sub(g, inside)
            var rest = r.backward.div(outside, line)
            core = r.backward.add(core, rest)
        da = r.backward.matmul(u, core)
    r.give(0, da)
    var values = r.guard.output(r.n, 1, rule_extents(lead, k))
    var flag = _equal_pairs(r.guard, values, max(m, n))
    if not of_u or m > k:  # (Vh: a row's sign turns where its singular value passes 0; module note)
        var none = rule_zero_values(r.guard, values, max(m, n))
        flag = rule_either(r.guard, flag, none)
    r.refuse_if(flag, String("two singular values are equal, or one is 0, to float32's precision, where the singular ")
                + "vectors have no derivative")
    return True


def rule_weighted_product(mut p: RuleProgram, u: Int, weights: Int, vh: Int) raises -> Int:
    """U diag(weights) Vh."""
    var line = p.reshape(weights, rule_extents(p.lead(u, 2), 1, p.dim(u, -1)))
    var scaled = p.mul(u, line)
    return p.matmul(scaled, vh)


def _lstsq(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Outputs: 0 x, 1 residues, 2 rank, 3 s."""
    var ia = call.array("a")
    var ib = call.array("b")
    if len(call.array_keys) != 2 or ia < 0 or ib < 0 or call.in_shapes[ia].ndim < 2 or call.in_shapes[ib].ndim < 1:
        return False
    if call.output == 3:
        var a = r.keep_input(ia)
        var g = r.gradient()
        var parts = rule_thin_svd(r.backward, a)
        var ds = rule_weighted_product(r.backward, parts[0], g, parts[2])
        r.give(ia, ds)
        return True
    if call.output != 0 and call.output != 1:
        return False
    var r_a = call.in_shapes[ia].ndim
    var r_b = call.in_shapes[ib].ndim
    var m = call.in_shapes[ia].d[r_a - 2]
    var n = call.in_shapes[ia].d[r_a - 1]
    var vector = r_b == 1
    # the stack: a's and b's leading extents, broadcast
    var lead_a = List[Int]()
    for k in range(r_a - 2):  # small-loop(the stack's axes: at most 6)
        lead_a.append(call.in_shapes[ia].d[k])
    var lead_b = List[Int]()
    for k in range(r_b - 2):  # small-loop(the stack's axes: at most 6)
        lead_b.append(call.in_shapes[ib].d[k])
    var lead = rn_broadcast(ShapeN.of(lead_a), ShapeN.of(lead_b)).dims()
    var columns = 1 if vector else call.in_shapes[ib].d[r_b - 1]
    var a = r.keep_input(ia)
    var b = -1
    if m > n:
        b = r.keep_input(ib)
    var x = r.keep_answer() if call.output == 0 else r.keep_output(0, rule_extents(lead, n) if vector else rule_extents(lead, n, columns))
    var g = r.gradient()
    a = r.backward.values(a, call.in_ids[ia])
    if m > n:
        b = r.backward.values(b, call.in_ids[ib])
    var xm = rule_column(r.backward, x, vector)
    var x_turned = r.backward.transpose(xm)
    var rest = -1
    if m > n:
        var bm = rule_column(r.backward, b, vector)
        rest = r.backward.sub(bm, r.backward.matmul(a, xm))
    var da: Int
    var db: Int
    if call.output == 1:
        # the sum of squares of each column of r = b - a x; r is orthogonal to a's columns, so x's own change adds nothing
        var line = r.backward.reshape(g, rule_extents(lead, 1, columns))
        var twice = r.backward.scale(line, Float32(2))
        db = r.backward.mul(rest, twice)
        var product = r.backward.matmul(db, x_turned)
        da = r.backward.scale(product, Float32(-1))
    else:
        var gm = rule_column(r.backward, g, vector)
        var inverse_shape = rule_extents(r.backward.lead(a, 2), n, m)
        # every singular value counts: the guard has seen the rank is full
        var inverse = r.backward.call(String("linalg.pinv"), [a], rule_mark(String("a"), 0) + ", \"atol\": 0, \"rtol\": 0",
                                      inverse_shape)
        var inverse_turned = r.backward.transpose(inverse)
        db = r.backward.matmul(inverse_turned, gm)
        var product = r.backward.matmul(db, x_turned)
        da = r.backward.scale(product, Float32(-1))
        if m > n:
            var z = r.backward.matmul(inverse, db)
            var z_turned = r.backward.transpose(z)
            var term = r.backward.matmul(rest, z_turned)
            da = r.backward.add(da, term)
        if n > m:
            var inside = r.backward.matmul(inverse, r.backward.matmul(a, gm))
            var outside = r.backward.sub(gm, inside)
            var outside_turned = r.backward.transpose(outside)
            var left = r.backward.matmul(inverse_turned, xm)
            var term = r.backward.matmul(left, outside_turned)
            da = r.backward.add(da, term)
    r.give(ia, da)
    if r.wants(ib):
        if vector:
            db = r.backward.reshape(db, rule_extents(r.backward.lead(db, 2), m))
        r.give(ib, db)
    # the rank the call itself found, one count per matrix of the stack, read as numbers
    var ranks = r.guard.output(r.n, 2, lead)
    ranks = r.guard.line(ranks)
    var counts = r.guard.values(ranks, True)
    var wanted = r.guard.number(counts, Float32(min(m, n)))
    var flag = r.guard.compare(RULE_NE, counts, wanted)
    r.refuse_if(flag, String("the matrix has less than full rank, where the least-squares solution has no derivative"))
    return True


def _extremes(mut p: RuleProgram, sizes: Int, among: Int, least: Bool) raises -> Int:
    """1.0 at the places of axis `among` whose value of `sizes` is the largest (least) along it."""
    var ranked = p.scale(sizes, Float32(-1) if least else Float32(1))
    var top = p.largest(ranked, [among])
    return p.compare(RULE_EQ, ranked, top)


def rule_extreme_lines(mut p: RuleProgram, a: Int, added: Int, among: Int, least: Bool) raises -> Int:
    """1.0 for the columns (rows) whose sum of |a| over axis `added` is the largest (least) along axis `among`; axis
    `added` of -1: for the entries whose |a| is."""
    var sizes = p.abs(a)
    if added >= 0:
        sizes = p.sum(sizes, [added])
    return _extremes(p, sizes, among, least)


def rule_shared_lines(mut p: RuleProgram, a: Int, added: Int, among: Int, least: Bool) raises -> Int:
    """`rule_extreme_lines` with a TIE SHARED: each of the c lines (entries) that reach the extreme takes 1 / c of it, as
    torch.amax, torch.amin and jax.numpy.max share theirs, and as linalg.cond's rule does (a chebyshev DISTANCE
    follows torch.cdist, which shares nothing: PROVENANCE.md). The sum of the shares along `among` is 1, so the
    gradient is that of every loss that weighs the tied lines equally."""
    var chosen = rule_extreme_lines(p, a, added, among, least)
    return p.div(chosen, p.sum(chosen, [among]))


def _vector_norm(call: RuleCall, mut r: RuleBuild, order: Float64, axis: Int, kept: List[Int]) raises -> Bool:
    """The vector norms along one axis but the 2-norm (module note); `kept` the answer's shape with that axis as 1."""
    if order != order or order == 0.0:
        return False
    var a = r.keep_input(0)
    if order == 1.0:
        var g = r.gradient()
        var per_slice = r.backward.reshape(g, kept)
        var da = r.backward.mul(r.backward.sign(a), per_slice)
        r.give(0, da)
        return True
    if order - order != 0.0:
        var g = r.gradient()
        var chosen = rule_shared_lines(r.backward, a, -1, axis, order < 0.0)
        var signs = r.backward.sign(a)
        var per_slice = r.backward.reshape(g, kept)
        var da = r.backward.mul(r.backward.mul(signs, chosen), per_slice)
        r.give(0, da)
        r.refuse_answer(True, String("the norm is 0, where it has no derivative"))
        return True
    var y = r.keep_answer()
    var g = r.gradient()
    var norms = r.backward.reshape(y, kept)
    var share = r.backward.div(r.backward.abs(a), norms)
    var size = r.backward.power(share, Float32(order - 1.0))
    var signed = r.backward.mul(r.backward.sign(a), size)
    var per_slice = r.backward.reshape(g, kept)
    var da = r.backward.mul(signed, per_slice)
    r.give(0, da)
    if order > 1.0:
        r.refuse_answer(True, String("the norm is 0, where it has no derivative"))
        return True
    var entries = r.guard.line(0)
    var zero = r.guard.number(entries, Float32(0))
    var at_zero = r.guard.compare(RULE_EQ, entries, zero)
    var none = r.bad_answer(True)
    var flag = rule_either(r.guard, at_zero, none)
    r.refuse_if(flag, String("an entry is 0, where a norm of an order below 1 has an infinite derivative"))
    return True


def _norm(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var rank = call.in_shapes[0].ndim
    if rank < 1:
        return False
    var has_ord = call.at("ord") >= 0
    var axes = call.whole_list("axis")
    for k in range(len(axes)):  # small-loop(one or two axes)
        if axes[k] < 0:
            axes[k] += rank
        if axes[k] < 0 or axes[k] >= rank:
            return False
    if len(axes) == 0:
        if has_ord and rank > 2:
            return False
        for k in range(rank):  # small-loop(the tensor's axes: at most 8)
            axes.append(k)
    elif len(axes) > 2 or (len(axes) == 2 and axes[0] == axes[1]):
        return False
    var word = call.text("ord", String(""))
    var order = call.real("ord", 2.0)
    var kept = call.in_shapes[0].dims()
    for k in range(len(axes)):  # small-loop(the reduced axes: at most 8)
        kept[axes[k]] = 1
    if not has_ord or word == "fro" or word == "f" or (len(axes) == 1 and word == "" and order == 2.0):
        # the root of a sum of squares
        var a = r.keep_input(0)
        var y = r.keep_answer()
        var g = r.gradient()
        var weight = r.backward.reshape(g, kept)
        var norms = r.backward.reshape(y, kept)
        var per_slice = r.backward.div(weight, norms)
        var da = r.backward.mul(a, per_slice)
        r.give(0, da)
        r.refuse_answer(True, String("the norm is 0, where it has no derivative"))
        return True
    if len(axes) == 1 and word == "":
        return _vector_norm(call, r, order, axes[0], kept)
    if len(axes) != 2:
        return False
    if word == "" and (order == 1.0 or order == -1.0 or order - order != 0.0):
        # the largest (least) sum of |a| over the rows of a column (order 1) or the columns of a row (infinity)
        if order != order:
            return False
        var by_column = order == 1.0 or order == -1.0
        var added = axes[0] if by_column else axes[1]
        var among = axes[1] if by_column else axes[0]
        var a = r.keep_input(0)
        var g = r.gradient()
        var chosen = rule_shared_lines(r.backward, a, added, among, order < 0.0)
        var signs = r.backward.sign(a)
        var per_slice = r.backward.reshape(g, kept)
        var da = r.backward.mul(r.backward.mul(signs, chosen), per_slice)
        r.give(0, da)
        r.refuse_answer(True, String("the norm is 0, where it has no derivative"))
        return True
    if word != "nuc" and not (word == "" and (order == 2.0 or order == -2.0)):
        return False
    # the singular values of the matrices over the two axes, which go last
    var order_in = List[Int]()
    for k in range(rank):  # small-loop(the tensor's axes: at most 8)
        if k != axes[0] and k != axes[1]:
            order_in.append(k)
    order_in.append(axes[0])
    order_in.append(axes[1])
    var order_back = List[Int](length=rank, fill=0)
    for k in range(rank):  # small-loop(the tensor's axes: at most 8)
        order_back[order_in[k]] = k
    var rows = call.in_shapes[0].d[axes[0]]
    var columns = call.in_shapes[0].d[axes[1]]
    var count = min(rows, columns)
    var at = 0 if order > 0.0 else count - 1  # which singular value the norm is ('nuc': all of them)
    var a = r.keep_input(0)
    var g = r.gradient()
    var matrices = r.backward.permute(a, order_in)
    var parts = rule_thin_svd(r.backward, matrices)
    var u = parts[0]
    var vh = parts[2]
    var product: Int
    if word == "nuc":
        product = r.backward.matmul(u, vh)
    else:
        # the singular value that is the norm, and every one equal to it to float32 (module note, EQUAL): each of the c of
        # them takes 1 / c, so the gradient is U_t V_t' / c over their vectors, which is the same whatever basis of that
        # space the factorization answered (lane w1026: a repeated value was refused; torch.amax and jax.numpy.max share)
        var lead = r.backward.lead(matrices, 2)
        var norm_value = r.backward.narrow(parts[1], -1, at, 1)
        var gap = r.backward.abs(r.backward.sub(parts[1], norm_value))
        var tied = _near(r.backward, r.backward.reshape(gap, rule_extents(lead, 1, count)), parts[1], max(rows, columns))
        var shares = r.backward.div(tied, r.backward.sum(tied, [r.backward.rank(tied) - 1]))
        product = rule_weighted_product(r.backward, u, shares, vh)
    var per_matrix = r.backward.reshape(g, rule_extents(r.backward.lead(matrices, 2), 1, 1))
    var weighted = r.backward.mul(product, per_matrix)
    var da = r.backward.permute(weighted, order_back)
    r.give(0, da)
    var lead = r.backward.lead(matrices, 2)
    var stacked = r.guard.permute(0, order_in)
    var values = r.guard.call(String("linalg.svdvals"), [stacked], rule_mark(String("a"), 0), rule_extents(lead, count))
    var none = rule_zero_values(r.guard, values, max(rows, columns))
    if word == "nuc":
        r.refuse_if(none, String("the matrix has a singular value of 0 to float32's precision, where the nuclear norm has ")
                    + "no derivative")
        return True
    var flag = r.guard.narrow(none, -1, at, 1)
    r.refuse_if(flag, String("the singular value that is the norm is 0 to float32's precision, where it has no derivative"))
    return True
