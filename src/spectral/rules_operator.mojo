# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF sparse.linalg WITH A LINEAR OPERATOR (lane w1188, 2026-12-30), written with
autograd/function_rule_kit.mojo: the solvers and eigensolvers whose A is a LinearOperator, and the operators' own products.

WHAT A GRADIENT IS TAKEN IN: a right side or a vector, and args, the numbers of the operator's programs. The operator itself is
words of the call (a uint32 array, constant), so the calls of a rule hand it on as the call wrote it; its transpose is made of
its words here, once a binding.

EVERY RULE NEEDS THE OPERATOR ONLY THROUGH THREE CALLS, none of which forms a matrix: its product, a solve with its transpose,
and G(x, y) = d (sum y (A(args) x)) / d args (sparse.linalg.operator_args_gradient: operators/pull.mojo). With g the incoming
gradient:

  operator_apply           y = A x       x: A' g                       args: G(x, g)
  operator_apply_adjoint   y = A' x      x: A g                        args: G(g, x)
  cg, minres               A x = b       b: l = A^-1 g                 args: -G(x, l)
  bicgstab, gmres, bicg,   A x = b       b: l = A'^-1 g                args: -G(x, l)
  cgs, tfqmr, qmr, lgmres, gcrotmk       (from dA x + A dx = db: g' dx = l' (db - dA x))
  lsqr, lsmr               x = B+ c, B = A, or [A; d I] with damp d; r = b - A x
                           b: l, the solution of A' l = g (with the same damp)
                           args: -G(x, l) + G(m, r), m = A+ l           (from dx = M^-1 (dA' r - A' dA x), M = A'A + d^2 I)
                           h = g - A+ A g is what no row sees (0 where the columns do not depend on one another): with damp m
                           gains h / d^2 and x0 has d^2 m; without it, for more unknowns than rows, args gains G(h, n),
                           A' n = x - x0, and x0 has the gradient h
  eigsh, lobpcg            the values    args: G(V, V diag g)          (dw_i = v_i' dA v_i)
  svds                     the values    args: G(V, U diag g)          (ds_i = u_i' dA v_i)
  eigs                     the values    args: Re of G(V, L (L'V)^-T diag conj g), L the vectors of A' (dw = the diagonal of
                           (L'V)^-1 L' dA V, whatever scale and order L's columns have)
  funm_multiply_krylov     f(t A) b      b: f(t A') g                  (expm_multiply at one time likewise, B: exp(t A') g)

THE CONDITIONS, refused in words before a gradient is written: a solver that did not converge, two equal eigenvalues or singular
values among those answered, columns of A that depend on one another (args and x0 of lsqr and lsmr without damp). A backward's own solve
that stops short answers no number, never a wrong one. REFUSED: the vectors of an eigenproblem, a generalized problem, args of
funm_multiply_krylov.

IDENTITY. The session's operations and the library's functions in one order: the same bits on every column.
CARE: once per node, output and set of shapes; the loops are over a call's arguments and, once a binding, over the operator's words.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, rule_mark, RULE_EQ, RULE_LT
from autograd.function_rule_parts import SPARSE_FIRST, SPARSE_NUMBERS, sparse_marker, sparse_turned
from autograd.function_rule_steps import _counting, _formula
from autograd.rule_family import RuleFamily
from autograd.rule_text import rule_value_text
from core.c_array_block import C_SPARSE_COO
from core.member_dtypes import MEMBER_U32
from core.native_json_value import (
    JSON_NULL, JsonDoc, json_count, json_item, json_kind, json_member, json_number_int, json_parse,
)
from operators.words import OperatorView, operator_admit, operator_args_count, operator_turned

#: the rule of the operators' own functions; a solver's is sparse.linalg's (SPARSE_FIRST), which is asked again here where its A
#: is an operator (spectral/rule_rows_sparse.mojo)
comptime OPERATOR_RULE = SPARSE_FIRST + 1

#: the settings of a call that its rule's own solve takes over (the absolute tolerance is not one: it has b's scale)
comptime _SETTINGS: StaticString = "rtol,maxiter,restart,shift,inner_m,outer_k,m,k,truncate,f,assume_a,t,restart_every_m,max_restarts,which,ncv,tol,rng"


def _document(arguments: String, mut doc: JsonDoc) raises -> Int:
    var raw = List[UInt8](capacity=arguments.byte_length())
    raw.extend(arguments.as_bytes())
    return json_parse(doc, raw)


def _is_operator(doc: JsonDoc, node: Int) raises -> Bool:
    """Whether an argument of a call is an operator's words: a uint32 array of one axis of the call's own."""
    if json_member(doc, node, "@array") < 0:
        return False
    var code = json_member(doc, node, "@dtype")
    var shape = json_member(doc, node, "@shape")
    return code >= 0 and shape >= 0 and json_number_int(doc, code) == MEMBER_U32 and json_count(doc, shape) == 1


def _has(doc: JsonDoc, root: Int, key: String) -> Bool:
    """Whether the call gives argument `key` something other than None."""
    var node = json_member(doc, root, key)
    return node >= 0 and json_kind(doc, node) != JSON_NULL


def operator_given(arguments: String) raises -> Bool:
    """Whether the matrix A of a call of sparse.linalg is a LinearOperator. Once per binding."""
    if arguments.byte_length() == 0:
        return False
    var doc = JsonDoc()
    var root = _document(arguments, doc)
    return _is_operator(doc, json_member(doc, root, "A"))


def _written(words: List[UInt32]) -> String:
    """An operator's words as the argument of a call."""
    var text = String("{\"@array\": [")
    for k in range(len(words)):  # small-loop(the operator's words, once a binding)
        text += (String(", ") if k > 0 else String("")) + String(Int(words[k]))
    return text + "], \"@dtype\": " + String(MEMBER_U32) + ", \"@shape\": [" + String(len(words)) + "]}"


struct _Operator(Movable):
    """The operator an argument of the call gives: its marker, its transpose's, its shape."""
    var given: Bool
    var itself: String
    var turned: String
    var rows: Int
    var cols: Int
    var numbers: Int  # how many args has

    def __init__(out self, doc: JsonDoc, node: Int, who: String, what: String) raises:
        self.given = _is_operator(doc, node)
        self.itself = String("")
        self.turned = String("")
        self.rows = 0
        self.cols = 0
        self.numbers = 0
        if not self.given:
            return
        var items = json_member(doc, node, "@array")
        var count = json_count(doc, items)
        var words = List[UInt32](capacity=count)
        for k in range(count):  # small-loop(the operator's words, once a binding)
            words.append(UInt32(json_number_int(doc, json_item(doc, items, k))))
        var view = operator_admit(Int(words.unsafe_ptr()), count, who, what)
        self.rows = view.rows
        self.cols = view.cols
        self.numbers = operator_args_count(view)
        self.itself = _written(words)
        self.turned = _written(operator_turned(view))
        _ = len(words)  # read through its address above


struct _Side(Movable):
    """What the calls of a rule's backward name: the operator, and args where the call gave it as an array."""
    var a: _Operator
    var args: Int  # the backward's value, -1: none

    def __init__(out self, var a: _Operator, args: Int):
        self.a = a^
        self.args = args

    def members(self, key: String, turned: Bool, mut feeds: List[Int]) -> String:
        """The operator (its transpose) as argument `key`, and args, put behind the operands `feeds`."""
        var words = String("\"") + key + "\": " + (self.a.turned if turned else self.a.itself)
        if self.args >= 0:
            feeds.append(self.args)
            words += String(", ") + rule_mark(String("args"), len(feeds) - 1)
        return words^

    def times(self, mut p: RuleProgram, x: Int, turned: Bool) raises -> Int:
        """A x, or A' x."""
        var feeds: List[Int] = [x]
        var words = rule_mark(String("x"), 0) + ", " + self.members(String("operator"), turned, feeds)
        var dims = p.dims(x)
        dims[0] = self.a.cols if turned else self.a.rows
        return p.call(String("sparse.linalg.operator_apply"), feeds, words, dims)

    def pulled(self, mut p: RuleProgram, x: Int, y: Int) raises -> Int:
        """G(x, y)."""
        var feeds: List[Int] = [x, y]
        var words = rule_mark(String("x"), 0) + ", " + rule_mark(String("y"), 1) + ", " + self.members(String("operator"), False, feeds)
        return p.call(String("sparse.linalg.operator_args_gradient"), feeds, words, [self.a.numbers])

    def least(self, mut p: RuleProgram, name: String, v: Int, turned: Bool, damp: Float64) raises -> Int:
        """The least-squares solution of least norm of A y = v (`turned`: of A' y = v) by the call's own solver; no number where
        it stops short of one (3 and 6: the condition's limit, 7: the iterations')."""
        var feeds: List[Int] = [v]
        var words = rule_mark(String("b"), 0) + ", " + self.members(String("A"), turned, feeds)
        var limit = String("iter_lim") if name.endswith(".lsqr") else String("maxiter")
        words += String(", \"atol\": 1e-07, \"btol\": 1e-07, \"conlim\": 0.0, \"") + limit + "\": "
        words += String(4 * (self.a.rows + self.a.cols) + 16)
        if damp != 0.0:
            words += String(", \"damp\": ") + String(damp)
        var made = p.call(name, feeds, words, [self.a.rows if turned else self.a.cols])
        return _reached(p, made, String("eq(i,3)+eq(i,6)+eq(i,7)"))


def _reached(mut p: RuleProgram, solved: Int, fails: String) raises -> Int:
    """The answer of a solve of the backward, no number where its status `i` says it stopped short (`fails` not 0)."""
    var status = p.output(solved, 1, List[Int]())
    var word = p.reshape(p.values(status, True), [1])
    var bad = _formula(p, fails, [String("i")], [word], List[String]())[0]
    var good = p.sub(p.number(bad, Float32(1)), bad)
    return p.div(solved, good)


def _settings(call: RuleCall) raises -> String:
    """The call's own settings (`_SETTINGS`) as members."""
    var words = String("")
    var row = String(",") + String(_SETTINGS) + ","
    for k in range(len(call.keys)):  # small-loop(the call's named values)
        if call.at(call.keys[k]) < 0 or row.find(String(",") + call.keys[k] + ",") < 0:
            continue
        var fine = True
        var text = rule_value_text(call.values[k], fine)
        if fine and text.byte_length() > 0:
            words += String(", \"") + call.keys[k] + "\": " + text
    return words^


struct _Preconditioner(Movable):
    """A matrix argument beside A (M; qmr's M1 and M2) as the backward's solve takes it: an operator's words, or the arrays the
    node holds, kept for the backward."""
    var words: _Operator
    var kept: List[Int]
    var layout: Int
    var rows: Int
    var cols: Int

    def __init__(out self, call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, key: String) raises:
        self.words = _Operator(doc, json_member(doc, root, key), String("LinearOperator"), key)
        self.kept = List[Int]()
        self.layout = -1
        self.rows = 0
        self.cols = 0
        if self.words.given:
            return
        var told = call.at(SPARSE_NUMBERS)
        var place = 0
        for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
            ref name = call.array_keys[k]
            if name == key:
                self.kept.append(r.keep_input(call.array_inputs[k]))
                return
            if name.endswith(".data"):
                if name == key + ".data" and told >= 0:
                    ref numbers = call.values[told].numbers
                    self.layout = Int(numbers[3 * place])
                    self.rows = Int(numbers[3 * place + 1])
                    self.cols = Int(numbers[3 * place + 2])
                    for j in range(3):  # small-loop(a sparse matrix' three arrays)
                        self.kept.append(r.keep_input(call.array_inputs[k + j]))
                    return
                place += 1

    def member(self, mut p: RuleProgram, key: String, turned: Bool, mut feeds: List[Int]) raises -> String:
        """It (its transpose) as argument `key`, with the comma before it; "" where the call gave none."""
        var words = String(", \"") + key + "\": "
        if self.words.given:
            return words + (self.words.turned if turned else self.words.itself)
        if len(self.kept) == 0:
            return String("")
        var first = len(feeds)
        if len(self.kept) == 1:
            feeds.append(p.transpose(self.kept[0]) if turned else self.kept[0])
            return words + "{\"@input\": " + String(first) + "}"
        var swapped = turned and self.layout == C_SPARSE_COO
        feeds.append(self.kept[0])
        feeds.append(self.kept[2] if swapped else self.kept[1])
        feeds.append(self.kept[1] if swapped else self.kept[2])
        if turned:
            return words + sparse_marker(sparse_turned(self.layout), self.cols, self.rows, first)
        return words + sparse_marker(self.layout, self.rows, self.cols, first)


# ================================================================================================ the rules
def _products(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """operator_apply, operator_apply_adjoint."""
    var turned = call.name.endswith("_adjoint")
    var a = _Operator(doc, json_member(doc, root, "operator"), String("LinearOperator"), String("operator"))
    var x_at = call.array("x")
    var args_at = call.array("args")
    if not a.given or x_at < 0:
        return False
    var x = r.keep_input(x_at) if r.wants(args_at) else -1
    var args = r.keep_input(args_at) if args_at >= 0 else -1
    var side = _Side(a^, args)
    var g = r.gradient()
    if r.wants(x_at):
        var back = side.times(r.backward, g, not turned)
        r.give(x_at, back)
    if r.wants(args_at):
        var pulled = side.pulled(r.backward, g if turned else x, x if turned else g)
        r.give(args_at, pulled)
    return True


def _refuse_status(mut r: RuleBuild, fails: String) raises -> Int:
    """The guard's flag of a solver's own status (its output 1)."""
    var status = r.guard.output(r.n, 1, List[Int]())
    var word = r.guard.reshape(r.guard.values(status, True), [1])
    return _formula(r.guard, fails, [String("i")], [word], List[String]())[0]


def _system(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """The solvers of a square system."""
    var b_at = call.array("b")
    var args_at = call.array("args")
    var a = _Operator(doc, json_member(doc, root, "A"), String("LinearOperator"), String("A"))
    if call.output != 0 or b_at < 0:
        return False
    var symmetric = call.name.endswith(".cg") or call.name.endswith(".minres")
    var two = call.name.endswith(".qmr")
    var x = r.keep_answer() if r.wants(args_at) else -1
    var args = r.keep_input(args_at) if args_at >= 0 else -1
    var one = _Preconditioner(call, r, doc, root, String("M1") if two else String("M"))
    var other = _Preconditioner(call, r, doc, root, String("M2"))
    var side = _Side(a^, args)
    var g = r.gradient()
    ref p = r.backward
    var feeds: List[Int] = [g]
    var words = rule_mark(String("b"), 0) + ", " + side.members(String("A"), not symmetric, feeds) + _settings(call)
    if two:  # (M1 M2 turned is M2' M1')
        words += one.member(p, String("M2"), True, feeds)
        words += other.member(p, String("M1"), True, feeds)
    else:
        words += one.member(p, String("M"), not symmetric, feeds)
    var solved = p.call(call.name, feeds, words, [side.a.rows])
    var prices = _reached(p, solved, String("1-eq(i,0)"))
    var pulled = -1
    if x >= 0:
        pulled = p.scale(side.pulled(p, x, prices), Float32(-1))
    if r.wants(b_at):
        var back = r.backward.reshape(prices, call.in_shapes[b_at].dims())
        r.give(b_at, back)
    if pulled >= 0:
        r.give(args_at, pulled)
    var flag = _refuse_status(r, String("1-eq(i,0)"))
    r.refuse_if(flag, String("the solver did not converge"))
    return True


#: whether two numbers part by more than a converged solve of `_probe`'s vector leaves
comptime _APART: StaticString = "gt(abs(p-q),0.003)"


def _probe(mut p: RuleProgram, n: Int) raises -> Int:
    """The fixed vector of n numbers a full rank is asked with (spectral/rules_sparse.mojo)."""
    var place = _counting(p, n)
    return _formula(p, String("1.5+sin(1.7*k*k+0.6)"), [String("k")], [place], List[String]())[0]


def _least_squares(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """lsqr and lsmr (module note)."""
    var b_at = call.array("b")
    var args_at = call.array("args")
    var start_at = call.array("x0")
    var a = _Operator(doc, json_member(doc, root, "A"), String("LinearOperator"), String("A"))
    if call.output != 0 or b_at < 0:
        return False
    var damp = call.real("damp", 0.0)
    var m = a.rows
    var n = a.cols
    var moves = r.wants(args_at)
    var from_start = r.wants(start_at) and (damp != 0.0 or m < n)
    var x = r.keep_answer() if moves else -1
    var b = r.keep_input(b_at) if moves else -1
    var start = r.keep_input(start_at) if moves and start_at >= 0 and damp == 0.0 and m < n else -1
    var args = r.keep_input(args_at) if args_at >= 0 else -1
    var side = _Side(a^, args)
    var g = r.gradient()
    ref p = r.backward
    var prices = side.least(p, call.name, g, True, damp)  # l
    var unseen = -1  # h
    if (moves or from_start) and (m < n or damp != 0.0):
        var seen = side.least(p, call.name, side.times(p, g, False), False, 0.0)
        unseen = p.sub(g, seen)
        if m >= n:
            # columns that do not depend on one another leave h = 0, and what the solve's rounding leaves of it would be divided
            # by d^2: h is taken where the same solve does not give a fixed vector back, the guard's own question below
            var probe = _probe(p, n)
            var back = side.least(p, call.name, side.times(p, probe, False), False, 0.0)
            var off = _formula(p, String(_APART), [String("p"), String("q")], [probe, back], List[String]())[0]
            var dependent = p.reshape(p.worst(off), [1])
            unseen = p.mul(unseen, dependent)
    var weights = -1  # m of the note
    if moves or (from_start and damp != 0.0):
        weights = side.least(p, call.name, prices, False, 0.0)
        if damp != 0.0 and unseen >= 0:
            weights = p.add(weights, p.scale(unseen, Float32(1.0 / (damp * damp))))
    var pulled = -1
    if moves:
        var rest = p.sub(p.line(b), side.times(p, x, False))
        pulled = p.sub(side.pulled(p, weights, rest), side.pulled(p, x, prices))
        if damp == 0.0 and unseen >= 0:
            var beyond = p.sub(x, p.line(start)) if start >= 0 else x
            var held = side.least(p, call.name, beyond, True, 0.0)
            pulled = p.add(pulled, side.pulled(p, unseen, held))
    var moved_start = -1
    if from_start:
        moved_start = p.scale(weights, Float32(damp * damp)) if damp != 0.0 else unseen
    if r.wants(b_at):
        var back = r.backward.reshape(prices, call.in_shapes[b_at].dims())
        r.give(b_at, back)
    if pulled >= 0:
        r.give(args_at, pulled)
    if moved_start >= 0:
        var shaped = r.backward.reshape(moved_start, call.in_shapes[start_at].dims())
        r.give(start_at, shaped)
    var flag = _refuse_status(r, String("eq(i,3)+eq(i,6)+eq(i,7)"))
    var words = String("the solver stopped before a solution")
    if damp == 0.0 and (moves or (r.wants(start_at) and n <= m)):
        # A FULL RANK, asked of the solver itself, as spectral/rules_sparse.mojo `_least` asks it (x0's gradient is the 0 written
        # for a tall A only where no part of x0 is left in the answer)
        var again = _Side(_Operator(doc, json_member(doc, root, "A"), String("LinearOperator"), String("A")), args_at)
        ref q = r.guard
        var tall = n <= m
        var probe = _probe(q, min(m, n))
        var back = again.least(q, call.name, again.times(q, probe, not tall), not tall, 0.0)
        var off = _formula(q, String(_APART), [String("p"), String("q")], [probe, back], List[String]())[0]
        flag = q.add(q.reshape(q.worst(flag), [1]), q.reshape(q.worst(off), [1]))
        words += ", or the columns of A (or, where it has more of them than rows, its rows) depend on one another"
    r.refuse_if(flag, words)
    return True


def _unserved(mut r: RuleBuild, words: String) -> Bool:
    """The rule gives nothing for these arguments whatever their numbers, and says why (autograd/function_rule_kit.mojo
    `rule_built`): asked only where args require a gradient."""
    r.guard_text = words.copy()
    return True


def _values(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int) raises -> Bool:
    """The values of eigsh, lobpcg, svds and eigs in args."""
    var args_at = call.array("args")
    var singular = call.name.endswith(".svds")
    var general = call.name.endswith(".eigs")
    if not r.wants(args_at):
        return False
    if call.output != (1 if singular else 0) or call.out_shape.ndim < 1:
        return _unserved(r, String("with a LinearOperator the rule serves the ") + ("singular values" if singular else "eigenvalues")
            + ", not the vectors")
    if (_has(doc, root, "B") or _has(doc, root, "Y") or (_has(doc, root, "M") and not call.name.endswith(".lobpcg"))):
        return _unserved(r, String("with a LinearOperator the rule serves the standard problem A x = w x, without ")
            + ("B or Y" if call.name.endswith(".lobpcg") else "M"))
    if general and _has(doc, root, "sigma"):
        return _unserved(r, String("with a LinearOperator the rule of eigs serves a call without sigma"))
    if singular:
        if call.is_text("return_singular_vectors") or not call.truth("return_singular_vectors", True):
            return _unserved(r, String("the rule reads both sides' vectors: call svds with return_singular_vectors=True"))
    elif not call.name.endswith(".lobpcg") and not call.truth("return_eigenvectors", True):
        return _unserved(r, String("the rule reads the vectors: call it with return_eigenvectors=True"))
    var a = _Operator(doc, json_member(doc, root, "A"), String("LinearOperator"), String("A"))
    var k = call.out_shape.d[0]
    var n = a.cols
    var v = -1
    var u = -1
    if general:
        v = r.keep_output(1, [n, k, 2])
    elif singular:
        u = r.keep_output(0, [a.rows, k])
        v = r.keep_output(2, [k, n])
    else:
        v = r.keep_output(1, [n, k])
    var side = _Side(a^, r.keep_input(args_at))
    var g = r.gradient()
    ref p = r.backward
    var made: Int
    if general:
        made = _general_values(call, side, p, v, g, n, k)
    else:
        var right = p.transpose(v) if singular else v
        var left = p.mul(u if singular else v, p.reshape(g, [1, k]))
        made = side.pulled(p, right, left)
    r.give(args_at, made)
    if k > 1:
        ref q = r.guard
        var wide = 2 if general else 1
        var line = q.reshape(r.n, [k, wide])
        var same = q.compare(RULE_EQ, q.reshape(line, [k, 1, wide]), q.reshape(line, [1, k, wide]))
        var all_same = q.sum(same, [2])
        var hit = q.compare(RULE_EQ, all_same, q.number(all_same, Float32(wide)))
        var pairs = q.mul(q.reshape(hit, [k, k]), q.pattern(k, RULE_LT))
        r.refuse_if(pairs, String("two of the values answered are equal, and their vectors are any basis"))
    return True


def _general_values(call: RuleCall, side: _Side, mut p: RuleProgram, v: Int, g: Int, n: Int, k: Int) raises -> Int:
    """eigs: Re of G over the pairs of real vectors (module note)."""
    var feeds = List[Int]()
    var words = side.members(String("A"), True, feeds) + _settings(call)
    var called = p.call(call.name, feeds, words, [k, 2])
    var l = p.output(called, 1, [n, k, 2])
    var l_re = p.reshape(p.narrow(l, 2, 0, 1), [n, k])
    var l_im = p.reshape(p.narrow(l, 2, 1, 1), [n, k])
    var v_re = p.reshape(p.narrow(v, 2, 0, 1), [n, k])
    var v_im = p.reshape(p.narrow(v, 2, 1, 1), [n, k])
    var g_re = p.reshape(p.narrow(g, 1, 0, 1), [1, k])
    var g_im = p.reshape(p.narrow(g, 1, 1, 1), [1, k])
    var left_re = p.transpose(l_re)
    var left_im = p.transpose(l_im)
    # (L' V) Z = L' as one real system of twice the order
    var met_re = p.sub(p.matmul(left_re, v_re), p.matmul(left_im, v_im))
    var met_im = p.add(p.matmul(left_re, v_im), p.matmul(left_im, v_re))
    var above = p.join([met_re, p.scale(met_im, Float32(-1))], 1)
    var below = p.join([met_im, met_re], 1)
    var system = p.join([above, below], 0)
    var right = p.join([left_re, left_im], 0)
    var solved = p.call(String("linalg.solve"), [system, right], rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1), [2 * k, n])
    var z_re = p.transpose(p.narrow(solved, 0, 0, k))
    var z_im = p.transpose(p.narrow(solved, 0, k, k))
    var y_re = p.add(p.mul(z_re, g_re), p.mul(z_im, g_im))
    var y_im = p.sub(p.mul(z_im, g_re), p.mul(z_re, g_im))
    return side.pulled(p, p.join([v_re, v_im], 1), p.join([y_re, p.scale(y_im, Float32(-1))], 1))


def _function_action(call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, key: String) raises -> Bool:
    """funm_multiply_krylov in b, and expm_multiply in B at one time: the same function of the transpose."""
    var b_at = call.array(key)
    var args_at = call.array("args")
    if r.wants(args_at):
        return _unserved(r, String("the rule serves b, not args, the numbers of the operator's programs"))
    if call.output != 0 or not r.wants(b_at) or _has(doc, root, "start") or call.out_shape.count() != call.in_shapes[b_at].count():
        return False
    var a = _Operator(doc, json_member(doc, root, "A"), String("LinearOperator"), String("A"))
    var args = r.keep_input(args_at) if args_at >= 0 else -1
    var side = _Side(a^, args)
    var g = r.gradient()
    var feeds: List[Int] = [g]
    var words = rule_mark(key, 0) + ", " + side.members(String("A"), True, feeds) + _settings(call)
    var made = r.backward.call(call.name, feeds, words, call.out_shape.dims())
    var back = r.backward.reshape(made, call.in_shapes[b_at].dims())
    r.give(b_at, back)
    return True


struct OperatorRules(RuleFamily):
    """sparse.linalg's rules where the matrix is an operator (module note)."""

    @staticmethod
    def find(name: String) raises -> Int:
        if name == "sparse.linalg.operator_apply" or name == "sparse.linalg.operator_apply_adjoint":
            return OPERATOR_RULE
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == OPERATOR_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if name == "sparse.linalg.operator_args_gradient":
            return String(". It is a derivative itself, and its own is not written")
        if name.startswith("sparse.linalg.") and name.find("operator") >= 0:
            return String(". It makes an operator, which is words and no numbers: give the numbers of its programs as args of the solve or the product")
        return String("")

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        var none = List[String]()
        if call.name.find(".operator_") >= 0:
            return none^
        # (a converged solve does not depend on where it started nor on its preconditioner; an eigenvalue not on its first vector)
        return [String("x0"), String("M"), String("M.data"), String("M1"), String("M1.data"), String("M2"), String("M2.data"),
                String("v0"), String("X"), String("OPinv"), String("OPinv.data")]

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        var doc = JsonDoc()
        var root = _document(arguments, doc)
        ref name = call.name
        if rule == OPERATOR_RULE:
            return _products(call, r, doc, root)
        if name.endswith(".lsqr") or name.endswith(".lsmr"):
            return _least_squares(call, r, doc, root)
        if name.endswith(".eigsh") or name.endswith(".eigs") or name.endswith(".lobpcg") or name.endswith(".svds"):
            return _values(call, r, doc, root)
        if name.endswith(".funm_multiply_krylov"):
            return _function_action(call, r, doc, root, String("b"))
        if name.endswith(".expm_multiply"):
            return _function_action(call, r, doc, root, String("B"))
        if (name.endswith(".cg") or name.endswith(".bicgstab") or name.endswith(".gmres") or name.endswith(".minres")
                or name.endswith(".bicg") or name.endswith(".cgs") or name.endswith(".tfqmr") or name.endswith(".qmr")
                or name.endswith(".lgmres") or name.endswith(".gcrotmk")):
            return _system(call, r, doc, root)
        return False
