# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF linalg.interpolative (lane w1236, 2026-12-31) inside a recorded program, each its function's own formula
(autograd/function_rule_state.mojo), with the rows of the family for the rule door (autograd/rule_door.mojo).

AT FIXED COLUMNS. Which columns a decomposition takes, and how many, are whole numbers: they stay as the call found them, and no
gradient passes through them. With A1 the k columns chosen and A2 the others:

  interp_decomp                proj = A1^+ A2 moves with A as least squares do. With E = A2 - A1 proj:
                               d proj = A1^+ (dA2 - dA1 proj) + (A1' A1)^-1 dA1' E, and (A1' A1)^-1 = A1^+ A1^+'
  reconstruct_matrix_from_id   [B, B proj], its columns where idx puts them
  reconstruct_interp_matrix    [I, proj], the same
  reconstruct_skel_matrix      the columns of A that idx names
  id_to_svd                    S alone: ds_i = u_i' dA v_i with A the matrix [B, B proj]

A composition of the first with the second is the approximation of A by k of its columns, and its gradient is the derivative of that
approximation. The random numbers of a sketch only choose columns, so they enter no formula.

REFUSED: columns that depend on each other (the coefficients are then not the only ones), and, in words, U and V, svd, the
estimates and a linear operator in A's place.

CARE: once per node, output and set of shapes; the loops are over a call's arguments. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement, STATED_WHOLE, stated_checked
from autograd.function_rule_steps import _add_at, _index
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of

comptime INTERPOLATIVE_FIRST = 22100
comptime _DECOMP = INTERPOLATIVE_FIRST
comptime _MATRIX = INTERPOLATIVE_FIRST + 1
comptime _INTERP = INTERPOLATIVE_FIRST + 2
comptime _SKEL = INTERPOLATIVE_FIRST + 3
comptime _TO_SVD = INTERPOLATIVE_FIRST + 4

comptime _PATH: StaticString = "linalg.interpolative."


def _is_matrix(s: RuleStatement, v: Int) -> Bool:
    return v >= 0 and s.p.rank(v) == 2


def _taken(mut s: RuleStatement, turned: Int, order: Int, first: Int, count: Int) raises -> Int:
    """Rows order[first .. first + count - 1] of `turned`."""
    var places = s.p.narrow(order, 0, first, count)
    return _index(s.p, turned, [places], [count])


def _put(mut s: RuleStatement, whole: Int, order: Int) raises -> Int:
    """The transpose of the matrix whose column order[t] is column t of `whole`."""
    var turned = s.p.transpose(whole)
    var n = s.p.dim(turned, 0)
    var made = _add_at(s.p, s.p.dims(turned), [order], [n], turned)
    return made


def _coefficients(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String("A"))
    if not _is_matrix(s, a) or call.output != 2 or len(s.others) != 1 or call.out_shape.ndim != 2:
        return -1
    var m = s.p.dim(a, 0)
    var k = call.out_shape.d[0]
    var width = call.out_shape.d[1]
    if k < 1 or width < 1 or k + width != s.p.dim(a, 1):
        return -1
    var order = s.others[0]
    var turned = s.p.transpose(a)
    var one = s.p.transpose(_taken(s, turned, order, 0, k))
    var two = s.p.transpose(_taken(s, turned, order, k, width))
    var known = s.hold(s.answer)
    var still = s.hold(one)
    var back = s.hold(s.call(String("linalg.pinv"), [String("a")], [still], [k, m]))
    var rest = s.p.sub(two, s.p.matmul(one, known))
    var first = s.p.matmul(back, rest)
    var left = s.hold(rest)
    var across = s.p.matmul(s.p.transpose(one), left)
    var second = s.p.matmul(back, s.p.matmul(s.p.transpose(back), across))
    var made = s.p.add(known, s.p.add(first, second))
    stated_checked(s, made, s.answer)
    # A1^+ A1 is the identity where the columns are independent, and a projection of a smaller rank where they are not
    var unit = s.p.sub(s.p.matmul(back, still), s.p.pattern(k, RULE_EQ))
    var off = s.formula(String("1-le(abs(d),0.01)"), [String("d")], [unit])
    s.refuse(off, String("the columns chosen depend on each other"))
    return made


def _joined(mut s: RuleStatement, b: Int, proj: Int) raises -> Int:
    """[B, B proj]."""
    return s.p.join([b, s.p.matmul(b, proj)], 1)


def _fits(s: RuleStatement, b: Int, proj: Int, order: Int) -> Bool:
    return (_is_matrix(s, b) and _is_matrix(s, proj) and order >= 0 and s.p.rank(order) == 1
            and s.p.dim(b, 1) == s.p.dim(proj, 0) and s.p.dim(order, 0) == s.p.dim(proj, 0) + s.p.dim(proj, 1))


def _values(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var b = s.arg(String("B"))
    var proj = s.arg(String("proj"))
    var order = s.arg(String("idx"))
    if call.output != 1 or not _fits(s, b, proj, order) or len(s.others) != 2:
        return -1
    var turned = _put(s, _joined(s, b, proj), order)  # A', (n, m)
    var step = s.p.sub(turned, s.hold(turned))
    var across = s.p.matmul(step, s.others[0])  # dA' U, (n, k)
    var move = s.p.sum(s.p.mul(across, s.others[1]), [0])
    return s.p.add(s.hold(s.answer), s.p.reshape(move, [s.p.dim(b, 1)]))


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
        return _TO_SVD if name == String(_PATH) + "id_to_svd" else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= _DECOMP and rule <= _TO_SVD

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith(String(_PATH)):
            return String("")
        if name.endswith(".interp_decomp"):
            return String(". Its rule serves proj in a real matrix A, at the rank and the columns the call chose; k and idx are "
                          + "whole numbers, which have no derivative, and a LinearOperator shows no entries to take one in")
        if name.endswith(".id_to_svd"):
            return String(". Its rule serves S in B and proj, real ones; for the vectors take linalg.svd of "
                          + "reconstruct_matrix_from_id(B, idx, proj)")
        if name.endswith(".svd"):
            return String(". It answers no columns to hold fixed: compose interp_decomp, reconstruct_skel_matrix and id_to_svd, "
                          + "whose S has a rule in the matrix")
        if name.endswith(".estimate_rank"):
            return String(". A rank is a whole number, which has no derivative")
        if name.find(".estimate_spectral_norm") >= 0:
            return String(". An estimate that stops after a number of iterations is not the norm: take the first of "
                          + "linalg.svdvals(A), which has a rule")
        return String(". Its rule serves real matrices, at the columns idx names")

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return True

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == _DECOMP and call.output == 2 and call.out_shape.ndim == 2:
            outputs.append(STATED_WHOLE + 1)  # idx
            dims.append([call.out_shape.d[0] + call.out_shape.d[1]])
        if rule == _TO_SVD and call.output == 1:
            var b = call.array(String("B"))
            var order = call.array(String("idx"))
            if b < 0 or order < 0 or call.in_shapes[b].ndim != 2 or call.in_shapes[order].ndim != 1:
                return
            var k = call.in_shapes[b].d[1]
            outputs.append(0)
            dims.append([call.in_shapes[b].d[0], k])
            outputs.append(2)
            dims.append([call.in_shapes[order].d[0], k])

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule == _DECOMP:
            return _coefficients(call, s)
        if rule == _TO_SVD:
            return _values(call, s)
        if call.output != 0:
            return -1
        var order = s.arg(String("idx"))
        if order < 0 or s.p.rank(order) != 1:
            return -1
        if rule == _SKEL:
            var a = s.arg(String("A"))
            if not _is_matrix(s, a) or call.out_shape.ndim != 2 or call.out_shape.d[1] < 1:
                return -1
            var turned = s.p.transpose(a)
            return s.p.transpose(_taken(s, turned, order, 0, call.out_shape.d[1]))
        var proj = s.arg(String("proj"))
        if rule == _INTERP:
            if not _is_matrix(s, proj):
                return -1
            # (the ones of the identity are constants, which a statement leaves out: only its derivative is read)
            var line = s.p.pad(proj, 1, s.p.dim(proj, 0), 0)
            return s.p.transpose(_put(s, line, order))
        var b = s.arg(String("B"))
        if not _fits(s, b, proj, order):
            return -1
        return s.p.transpose(_put(s, _joined(s, b, proj), order))


def rule_rows_interpolative(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of linalg.interpolative's rules to one question of the rule door (module note)."""
    return rule_rows_of[InterpolativeRules](operation, ask, made)
