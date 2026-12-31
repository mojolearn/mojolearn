# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF linalg.interpolative (lane w1236, 2026-12-31) inside a recorded program, each its function's own formula
(autograd/function_rule_state.mojo), with the rows of the family for the rule door (autograd/rule_door.mojo).

AT FIXED COLUMNS. Which columns a decomposition takes, and how many, are whole numbers: they stay as the call found them, and no
gradient passes through them. With A1 the k columns chosen, A2 the others, ' the conjugate transpose and A1^+ = (A1' A1)^-1 A1':

  interp_decomp                proj = A1^+ A2 moves with A as least squares do. With E = A2 - A1 proj:
                               d proj = A1^+ (dA2 - dA1 proj) + (A1' A1)^-1 dA1' E, and (A1' A1)^-1 = A1^+ A1^+'
  reconstruct_matrix_from_id   [B, B proj], its columns where idx puts them
  reconstruct_interp_matrix    [I, proj], the same
  reconstruct_skel_matrix      the columns of A that idx names
  id_to_svd                    S alone: ds_i = Re u_i' dA v_i with A the matrix [B, B proj]
  svd                          S alone, the values of M = H A, H = A1 A1^+ the projection on the columns chosen. u_i lies in them, so
                               u_i' H = u_i' and u_i' dH = (A1^+ u_i)' dA1' (1 - H); (1 - H) A v_i = A v_i - s_i u_i = r_i, and
                               ds_i = Re u_i' dA v_i + Re (A1^+ u_i)' dA1' r_i.
                               The function answers no order of the columns: interp_decomp with the call's own arguments finds the
                               same one again (every draw is the seed's). At the full rank, min(M, N), r is 0: no second term
  estimate_spectral_norm       d norm = Re u' dA v with the first singular pair of A (of A - B: _diff), where the iterations have
                               reached the norm to 0.2 percent; else refused: an estimate on its way is a function of its start

A composition of the first with the second is the approximation of A by k of its columns, and its gradient is the derivative of that
approximation. The random numbers of a sketch only choose columns, so they enter no formula.

COMPLEX MATRICES (lane w1236a) are float pairs, a last axis of 2, and the formulas are the same ones: a statement is a formula of
the two parts, so its gradient is dL/d re + i dL/d im, PyTorch's. A real array beside a complex one takes an imaginary part of
zeros, and its gradient is the real part. linalg.pinv and linalg.svd are real: A1^+ is read off the pseudo-inverse of
[[re, -im], [im, re]], whose first M columns are its two parts, one above the other; the first singular pair is this module's own
svd's at full rank, read from A itself.

REFUSED: columns that depend on each other (the coefficients are then not the only ones), and, in words, U and V (a phase of each
pair is the algorithm's, and linalg.svd has a rule) and a linear operator in A's place.

CARE: once per node, output and set of shapes; the loops are over a call's arguments. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_PAIRS
from autograd.function_rule_kit import RuleCall, RULE_EQ, rule_mark
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_checked
from autograd.function_rule_steps import _add_at, _index
from autograd.rule_door import RULE_T_PAIRS, RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.rule_text import rule_value_text

comptime INTERPOLATIVE_FIRST = 22100
comptime _DECOMP = INTERPOLATIVE_FIRST
comptime _MATRIX = INTERPOLATIVE_FIRST + 1
comptime _INTERP = INTERPOLATIVE_FIRST + 2
comptime _SKEL = INTERPOLATIVE_FIRST + 3
comptime _TO_SVD = INTERPOLATIVE_FIRST + 4
comptime _SVD = INTERPOLATIVE_FIRST + 5
comptime _NORM = INTERPOLATIVE_FIRST + 6
comptime _NORM_DIFF = INTERPOLATIVE_FIRST + 7

comptime _PATH: StaticString = "linalg.interpolative."


# ---------------------------------------------------------------- real matrices (m, n) and complex ones (m, n, 2)


def _pairs(call: RuleCall) -> Bool:
    """One of the call's matrices is complex."""
    for i in range(len(call.in_complex)):  # small-loop(the node's inputs)
        if call.in_complex[i]:
            return True
    return False


def _shape_of(call: RuleCall, name: String, mut rows: Int, mut cols: Int) -> Bool:
    """The extents of matrix argument `name`; False: it is none (not given, or a linear operator's words)."""
    var i = call.array(name)
    if i < 0 or call.in_shapes[i].ndim != (3 if call.in_complex[i] else 2):
        return False
    rows = call.in_shapes[i].d[0]
    cols = call.in_shapes[i].d[1]
    return True


def _dims(rows: Int, cols: Int, pairs: Bool) -> List[Int]:
    var dims: List[Int] = [rows, cols]
    if pairs:
        dims.append(2)
    return dims^


def _matrix(call: RuleCall, mut s: RuleStatement, name: String, pairs: Bool) raises -> Int:
    """Matrix argument `name`, a real one with an imaginary part of zeros where `pairs`; -1: it is none."""
    var rows = 0
    var cols = 0
    if not _shape_of(call, name, rows, cols):
        return -1
    var v = s.arg(name)
    if pairs and not call.in_complex[call.array(name)]:
        var none = s.p.full(_dims(rows, cols, False), Float32(0))
        return s.p.pair_of(v, none)
    return v


def _turned(mut s: RuleStatement, a: Int, pairs: Bool) raises -> Int:
    """The transpose of a, not conjugated."""
    if pairs:
        return s.p.permute(a, [1, 0, 2])
    return s.p.transpose(a)


def _times(mut s: RuleStatement, a: Int, b: Int, pairs: Bool) raises -> Int:
    if pairs:
        return s.p.pair_matmul(a, b)
    return s.p.matmul(a, b)


def _down(mut s: RuleStatement, a: Int, pairs: Bool) raises -> Int:
    """The sum of a (m, k) down its columns, of a complex one over both parts: (k,)."""
    var k = s.p.dim(a, 1)
    var axes: List[Int] = [0]
    if pairs:
        axes.append(2)
    var total = s.p.sum(a, axes)
    return s.p.reshape(total, [k])


def _taken(mut s: RuleStatement, turned: Int, order: Int, first: Int, count: Int) raises -> Int:
    """Rows order[first .. first + count - 1] of `turned`."""
    var places = s.p.narrow(order, 0, first, count)
    return _index(s.p, turned, [places], [count])


def _put(mut s: RuleStatement, whole: Int, order: Int, pairs: Bool) raises -> Int:
    """The transpose of the matrix whose column order[t] is column t of `whole`."""
    var turned = _turned(s, whole, pairs)
    var n = s.p.dim(turned, 0)
    var made = _add_at(s.p, s.p.dims(turned), [order], [n], turned)
    return made


def _inverse(mut s: RuleStatement, a: Int, pairs: Bool) raises -> Int:
    """a^+ (k, m) of an a (m, k) that no gradient passes, as such a number."""
    var m = s.p.dim(a, 0)
    var k = s.p.dim(a, 1)
    if not pairs:
        var made = s.call(String("linalg.pinv"), [String("a")], [a], [k, m])
        return s.hold(made)
    var re = s.p.pair_part(a, 0)
    var im = s.p.pair_part(a, 1)
    var less = s.p.scale(im, Float32(-1))
    var top = s.p.join([re, less], 1)
    var low = s.p.join([im, re], 1)
    var form = s.p.join([top, low], 0)
    var whole = s.call(String("linalg.pinv"), [String("a")], [form], [2 * k, 2 * m])
    var left = s.p.narrow(whole, 1, 0, m)
    var first = s.p.narrow(left, 0, 0, k)
    var second = s.p.narrow(left, 0, k, k)
    var both = s.p.pair_of(first, second)
    return s.hold(both)


# ---------------------------------------------------------------- the formulas


def _coefficients(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var pairs = _pairs(call)
    var a = _matrix(call, s, String("A"), pairs)
    if a < 0 or call.output != 2 or len(s.others) != 1 or call.out_shape.ndim != (3 if pairs else 2):
        return -1
    var k = call.out_shape.d[0]
    var width = call.out_shape.d[1]
    if k < 1 or width < 1 or k + width != s.p.dim(a, 1):
        return -1
    var order = s.others[0]
    var turned = _turned(s, a, pairs)
    var one = _turned(s, _taken(s, turned, order, 0, k), pairs)
    var two = _turned(s, _taken(s, turned, order, k, width), pairs)
    var known = s.hold(s.answer)
    var still = s.hold(one)
    var back = _inverse(s, still, pairs)
    var rest = s.p.sub(two, _times(s, one, known, pairs))
    var first = _times(s, back, rest, pairs)
    var left = s.hold(rest)
    var across = _times(s, s.p.adjoint(one, pairs), left, pairs)
    var weight = _times(s, s.p.adjoint(back, pairs), across, pairs)
    var second = _times(s, back, weight, pairs)
    var made = s.p.add(known, s.p.add(first, second))
    stated_checked(s, made, s.answer)
    # A1^+ A1 is the identity where the columns are independent, and a projection of a smaller rank where they are not
    var near = _times(s, back, still, pairs)
    var eye = s.p.pattern(k, RULE_EQ)
    if pairs:
        var none = s.p.full([k, k], Float32(0))
        eye = s.p.pair_of(eye, none)
    var unit = s.p.sub(near, eye)
    var off = s.formula(String("1-le(abs(d),0.01)"), [String("d")], [unit])
    s.refuse(off, String("the columns chosen depend on each other"))
    return made


def _joined(mut s: RuleStatement, b: Int, proj: Int, pairs: Bool) raises -> Int:
    """[B, B proj]; B alone where proj has no column."""
    if s.p.dim(proj, 1) == 0:
        return b
    var others = _times(s, b, proj, pairs)
    return s.p.join([b, others], 1)


def _fits(s: RuleStatement, b: Int, proj: Int, order: Int) -> Bool:
    return (b >= 0 and proj >= 0 and order >= 0 and s.p.rank(order) == 1
            and s.p.dim(b, 1) == s.p.dim(proj, 0) and s.p.dim(order, 0) == s.p.dim(proj, 0) + s.p.dim(proj, 1))


def _values(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var pairs = _pairs(call)
    var b = _matrix(call, s, String("B"), pairs)
    var proj = _matrix(call, s, String("proj"), pairs)
    var order = s.arg(String("idx"))
    if call.output != 1 or not _fits(s, b, proj, order) or len(s.others) != 2:
        return -1
    var turned = _put(s, _joined(s, b, proj, pairs), order, pairs)  # A without its conjugate, turned: (n, m)
    var step = s.p.sub(turned, s.hold(turned))
    if pairs:
        step = s.p.conjugate(step)
    var across = _times(s, step, s.others[0], pairs)  # dA' U, (n, k)
    var move = _down(s, s.p.mul(across, s.others[1]), pairs)
    return s.p.add(s.hold(s.answer), move)


def _chosen_again(call: RuleCall, mut s: RuleStatement, a: Int, n: Int, pairs: Bool) raises -> Int:
    """The order of the columns that `svd`'s decomposition of the still matrix a took, as float values: interp_decomp with the
    call's own arguments."""
    var members = rule_mark(String("A"), 0, pairs)
    var names: List[String] = [String("eps_or_k"), String("rand"), String("rng")]
    for j in range(len(names)):  # small-loop(the arguments that choose the columns)
        var at = call.at(names[j])
        if at >= 0:
            var fine = True
            members += String(", \"") + names[j] + "\": " + rule_value_text(call.values[at], fine)
    if call.real(String("eps_or_k"), 0.0) >= 1.0:  # (a rank: its first answer is idx)
        return s.p.values(s.p.call(String(_PATH) + "interp_decomp", [a], members, [n]), True)
    var found = s.p.call(String(_PATH) + "interp_decomp", [a], members, List[Int]())  # (a precision: k, then idx)
    return s.p.values(s.p.output(found, 1, [n]), True)


def _low_rank_values(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var pairs = _pairs(call)
    var a = _matrix(call, s, String("A"), pairs)
    if a < 0 or call.output != 1 or len(s.others) != 2:
        return -1
    var m = s.p.dim(a, 0)
    var n = s.p.dim(a, 1)
    var k = s.p.dim(s.others[0], 1)
    var still = s.hold(a)
    var step = s.p.sub(a, still)
    var known = s.hold(s.answer)
    var across_step = _times(s, step, s.others[1], pairs)  # (first: `s` is written by the call)
    var move = _down(s, s.p.mul(s.others[0], across_step), pairs)
    if k < min(m, n):
        # r = A V - U S, (m, k): what the rank leaves out; against dA1 (A1^+ U)
        var wide: List[Int] = [1, k]
        if pairs:
            wide.append(1)
        var scaled = s.p.mul(s.others[0], s.p.reshape(known, wide))
        var rest = s.p.sub(_times(s, still, s.others[1], pairs), scaled)
        var order = _chosen_again(call, s, still, n, pairs)
        var one = _turned(s, _taken(s, _turned(s, still, pairs), order, 0, k), pairs)
        var weight = _times(s, _inverse(s, one, pairs), s.others[0], pairs)
        var moved = _turned(s, _taken(s, _turned(s, step, pairs), order, 0, k), pairs)
        var second = _down(s, s.p.mul(rest, _times(s, moved, weight, pairs)), pairs)
        move = s.p.add(move, second)
    return s.p.add(known, move)


def _norm(call: RuleCall, mut s: RuleStatement, difference: Bool) raises -> Int:
    var pairs = _pairs(call)
    var whole = _matrix(call, s, String("A"), pairs)
    if whole < 0 or call.output != 0:
        return -1
    if difference:
        var b = _matrix(call, s, String("B"), pairs)
        if b < 0:
            return -1
        whole = s.p.sub(whole, b)
    var still = s.hold(whole)
    var m = s.p.dim(whole, 0)
    var n = s.p.dim(whole, 1)
    var k = min(m, n)
    var u: Int
    var line: Int  # v', (1, n)
    if pairs:
        u = s.p.call(String(_PATH) + "svd", [still], rule_mark(String("A"), 0, True) + ", \"eps_or_k\": " + String(k)
                     + ", \"rand\": false", [m, k, 2])
        var v = s.p.output(u, 2, [n, k, 2])
        line = s.p.adjoint(s.p.narrow(v, 1, 0, 1), True)
    else:
        u = s.p.call(String("linalg.svd"), [still], rule_mark(String("a"), 0) + ", \"full_matrices\": false", [m, k])
        var vh = s.p.output(u, 2, [k, n])
        line = s.p.narrow(vh, 0, 0, 1)
    var values = s.p.output(u, 1, [k])
    var slope = s.hold(_times(s, s.p.narrow(u, 1, 0, 1), line, pairs))
    var step = s.p.sub(whole, still)
    var move = s.total(s.p.mul(slope, step))
    var known = s.hold(s.p.reshape(s.answer, [1]))
    var made = s.p.add(known, move)
    var top = s.p.narrow(values, 0, 0, 1)
    var off = s.formula(String("1-le(abs(a-b),0.002*abs(b)+0.00001)"), [String("a"), String("b")], [known, top])
    s.refuse(off, String("the iterations have not reached the norm: ask for more of them (its), or take the first of "
                         + "linalg.svdvals(A), which has a rule for a real matrix"))
    return made


struct InterpolativeRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith(String(_PATH)):
            return -1
        if name == String(_PATH) + "interp_decomp":
            return _DECOMP
        if name == String(_PATH) + "reconstruct_matrix_from_id":
            return _MATRIX
        if name == String(_PATH) + "reconstruct_interp_matrix":
            return _INTERP
        if name == String(_PATH) + "reconstruct_skel_matrix":
            return _SKEL
        if name == String(_PATH) + "id_to_svd":
            return _TO_SVD
        if name == String(_PATH) + "svd":
            return _SVD
        if name == String(_PATH) + "estimate_spectral_norm":
            return _NORM
        return _NORM_DIFF if name == String(_PATH) + "estimate_spectral_norm_diff" else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= _DECOMP and rule <= _NORM_DIFF

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith(String(_PATH)):
            return String("")
        if name.endswith(".interp_decomp"):
            return String(". Its rule serves proj in the matrix A, at the rank and the columns the call chose; k and idx are "
                          + "whole numbers, which have no derivative, and a LinearOperator shows no entries to take one in")
        if name.endswith(".id_to_svd"):
            return String(". Its rule serves S in B and proj; for the vectors take linalg.svd of "
                          + "reconstruct_matrix_from_id(B, idx, proj)")
        if name.endswith(".svd"):
            return String(". Its rule serves S in the matrix A, at the columns the call chose; for the vectors take linalg.svd, and a "
                          + "LinearOperator shows no entries to take a derivative in")
        if name.endswith(".estimate_rank"):
            return String(". A rank is a whole number, which has no derivative")
        if name.find(".estimate_spectral_norm") >= 0:
            return String(". Its rule serves matrices, where the iterations have reached the norm; a LinearOperator shows no entries "
                          + "to take a derivative in")
        return String(". Its rule serves the matrices, at the columns idx names")

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_PAIRS

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        return FN_EXTENT_PAIRS

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return True

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        var pairs = _pairs(call)
        var m = 0
        var n = 0
        if rule == _DECOMP and call.output == 2 and call.out_shape.ndim == (3 if pairs else 2):
            outputs.append(STATED_WHOLE + 1)  # idx
            dims.append([call.out_shape.d[0] + call.out_shape.d[1]])
        if rule == _TO_SVD and call.output == 1:
            var k = 0
            var order = call.array(String("idx"))
            if not _shape_of(call, String("B"), m, k) or order < 0 or call.in_shapes[order].ndim != 1:
                return
            outputs.append(0)
            dims.append(_dims(m, k, pairs))
            outputs.append(2)
            dims.append(_dims(call.in_shapes[order].d[0], k, pairs))
        if rule == _SVD and call.output == 1 and call.out_shape.ndim == 1:
            if not _shape_of(call, String("A"), m, n):
                return
            outputs.append(0)
            dims.append(_dims(m, call.out_shape.d[0], pairs))
            outputs.append(2)
            dims.append(_dims(n, call.out_shape.d[0], pairs))

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == _DECOMP:
            return _coefficients(call, s)
        if rule == _TO_SVD:
            return _values(call, s)
        if rule == _SVD:
            return _low_rank_values(call, s)
        if rule == _NORM or rule == _NORM_DIFF:
            return _norm(call, s, rule == _NORM_DIFF)
        if call.output != 0:
            return -1
        var pairs = _pairs(call)
        var order = s.arg(String("idx"))
        if order < 0 or s.p.rank(order) != 1:
            return -1
        if rule == _SKEL:
            var a = _matrix(call, s, String("A"), pairs)
            if a < 0 or call.out_shape.ndim != (3 if pairs else 2) or call.out_shape.d[1] < 1:
                return -1
            return _turned(s, _taken(s, _turned(s, a, pairs), order, 0, call.out_shape.d[1]), pairs)
        var proj = _matrix(call, s, String("proj"), pairs)
        if rule == _INTERP:
            if proj < 0:
                return -1
            # (the ones of the identity are constants, which a statement leaves out: only its derivative is read)
            var line = s.p.pad(proj, 1, s.p.dim(proj, 0), 0)
            return _turned(s, _put(s, line, order, pairs), pairs)
        var b = _matrix(call, s, String("B"), pairs)
        if not _fits(s, b, proj, order):
            return -1
        return _turned(s, _put(s, _joined(s, b, proj, pairs), order, pairs), pairs)


def rule_rows_interpolative(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of linalg.interpolative's rules to one question of the rule door (module note)."""
    return rule_rows_of[InterpolativeRules](operation, ask, made)
