# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Second derivatives: what vjp, jvp and hvp write and compute, and a rule's repeated values (lane w1194;
autograd/asked_gradients.mojo, autograd/rule_duplicates.mojo).

The check holds in the default build (the gradients of the asked tensors alone) and in one with the off switch
-D MOJOLEARN_GRAPH_ASKED_GRADIENTS_ONLY_OFF=1:

  the values, either build   f(a, b) = sum(a a b) at a = (1, 2), b = (3, 5), by hand: df/da = 2 a b = (6, 20),
                             df/db = a a = (1, 4); H v over a alone along (0.5, 1): 2 b v = (3, 10); over a and b along
                             (0.5, 1), (1, -1): (2 b va + 2 a vb, 2 a va) = ((5, 6), (1, 4)); the derivative of a a b along
                             a's tangent (1, 1): (6, 20); a recorded vjp into a, summed and differentiated: 2 b = (6, 10)
                             for a and 2 a = (2, 4) for b, which the product was not asked about
  the stored gradients       a backward, then each of the three calls, then a second backward: the first one's gradients
                             after every call, twice them after the second backward
  the launches               a second derivative of a two-layer network over its first weight, with every other parameter
                             trainable and with none: the same words in every build. By default the two make the same
                             number of launches; with the off switch the first makes more
  a rule's program           two exponentials of one value, two equal constants: each once, the words unchanged; scales by
                             0 and -0 stay two; a program with an operation that may write its operand is left as it is;
                             two equal values on the two sides of a call that writes in place stay two, and two around
                             a call that writes nothing are one (lane w1251)
"""
from autograd.asked_gradients import ASKED_GRADIENTS_ONLY
from autograd.function_rules_build import rule_input, rule_node, rule_output
from autograd.ops_api import OpsSession
from autograd.program import OpsProgram, PROGRAM_PARAM_STATE
from autograd.program_derive import program_grad  # (audit w1457a: a derived program's numbers)
from autograd.rankn import ShapeN
from autograd.rule_duplicates import rule_values_once, RULE_CALLS_DECLARED
from autograd.number_fold import numbers_folded
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from std.testing import TestSuite
from checks.native_tests.core_ops_common import dims2
from checks.native_tests.ops_higher_common import gradient, op1, op2, same_words, tensor, total, values
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, check_cases, check_cases_serial, require

comptime _CASES = 3

comptime _MATMUL = 1
comptime _ADD = 2
comptime _SUB = 3
comptime _MUL = 4
comptime _DIV = 5
comptime _RELU = 6
comptime _TANH = 8
comptime _EXP = 9
comptime _SCALE = 12
comptime _SUM = 15
comptime _FULL = 30
comptime _EMBEDDING = 32
comptime _ABS = 57
comptime _MINIMUM = 66
comptime _MAXIMUM = 67
comptime _FUNCTION = 310  # autograd/function_node_words.mojo OPS_FUNCTION


def _are(got: List[Float32], first: Float32, second: Float32, what: String) raises:
    require(len(got) == 2 and got[0] == first and got[1] == second, what + ": (" + String(got[0]) + ", " + String(got[1])
            + "), by hand (" + String(first) + ", " + String(second) + ")")


def _by_hand[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises:
    var d = dims2(1, 2)
    var av: List[Float32] = [1.0, 2.0]
    var bv: List[Float32] = [3.0, 5.0]
    var one: List[Float32] = [1.0, 1.0]
    var va: List[Float32] = [0.5, 1.0]
    var vb: List[Float32] = [1.0, -1.0]
    var a = tensor(s, av, d, True)
    var b = tensor(s, bv, d, True)
    var y = op2(s, _MUL, op2(s, _MUL, a, a), b)
    var l = total(s, y)
    var ones = tensor(s, one, d)
    var along_a = tensor(s, va, d)
    var along_b = tensor(s, vb, d)
    s.backward(l, True)
    _are(gradient(s, a, d), 6.0, 20.0, "df/da")
    _are(gradient(s, b, d), 1.0, 4.0, "df/db")
    var only_a: List[Int] = [a]
    var both: List[Int] = [a, b]
    var h1 = s.hvp(l, only_a, [along_a])
    _are(values(s, h1[0], d), 3.0, 10.0, "H v over a")
    _are(gradient(s, a, d), 6.0, 20.0, "a's stored gradient after hvp")
    _are(gradient(s, b, d), 1.0, 4.0, "b's stored gradient after hvp")
    var h2 = s.hvp(l, both, [along_a, along_b])
    _are(values(s, h2[0], d), 5.0, 6.0, "H v over a and b, a's block")
    _are(values(s, h2[1], d), 1.0, 4.0, "H v over a and b, b's block")
    _are(gradient(s, a, d), 6.0, 20.0, "a's stored gradient after hvp over both")
    var j = s.jvp(y, only_a, [ones])
    _are(values(s, j, d), 6.0, 20.0, "J u")
    _are(gradient(s, b, d), 1.0, 4.0, "b's stored gradient after jvp")
    var g = s.vjp(y, only_a, along_b, False)
    _are(values(s, g[0], d), 6.0, -20.0, "J^T v")
    _are(gradient(s, a, d), 6.0, 20.0, "a's stored gradient after vjp")
    _are(gradient(s, b, d), 1.0, 4.0, "b's stored gradient after vjp")
    var recorded = s.vjp(y, only_a, ones, True)
    _are(values(s, recorded[0], d), 6.0, 20.0, "a recorded J^T v")
    _are(gradient(s, a, d), 6.0, 20.0, "a's stored gradient after a recorded vjp")
    s.backward(l, True)
    _are(gradient(s, a, d), 12.0, 40.0, "a's gradient after a second backward")
    _are(gradient(s, b, d), 2.0, 8.0, "b's gradient after a second backward")
    s.backward(total(s, recorded[0]), False)
    _are(gradient(s, a, d), 6.0, 10.0, "the derivative of the recorded product in a")
    _are(gradient(s, b, d), 2.0, 4.0, "the derivative of the recorded product in b")
    # A computed tensor the gradient does not depend on (lane w1201; before lane w1194 it raised "no gradient"). The same
    # f through m = a a: l2 = sum(m b), H v over a and m along (0.5, 1) and (1, -1). BY HAND: the gradients are
    # g_a = a b + a b (m's two edges) and g_m = b; d = sum(g_a va) + sum(g_m vm) reads a and b, never m: its derivative in a
    # is b va + b va = (1.5 + 1.5, 5 + 5) = (3, 10), in m zero.
    var m = op2(s, _MUL, a, a)
    var l2 = total(s, op2(s, _MUL, m, b))
    var mixed: List[Int] = [a, m]
    var h3 = s.hvp(l2, mixed, [along_a, along_b])
    _are(values(s, h3[0], d), 3.0, 10.0, "H v over a and a computed tensor, a's block")
    _are(values(s, h3[1], d), 0.0, 0.0, "H v over a computed tensor the gradient does not depend on")
    _are(gradient(s, a, d), 6.0, 10.0, "a's stored gradient after hvp over a computed tensor")


def _network[E: Exec & Movable & Deinitable](mut s: OpsSession[E], others: Bool, mut launches: Int) raises -> List[Float32]:
    """H v of sum(tanh(tanh(x w1 + b1) w2)) over w1; `others`: b1 and w2 are trainable too."""
    var xv: List[Float32] = [0.5, -1.25, 0.75, 1.5, -0.25, 0.3]
    var w1v: List[Float32] = [0.4, -0.7, 0.9, 0.2, 1.1, -0.35]
    var b1v: List[Float32] = [0.1, -0.2, 0.05]
    var w2v: List[Float32] = [0.8, -0.6, 0.45, 0.3, -1.2, 0.7]
    var vv: List[Float32] = [1.0, 0.5, -0.25, -1.5, 0.75, 2.0]
    var x = tensor(s, xv, dims2(3, 2))
    var w1 = tensor(s, w1v, dims2(2, 3), True)
    var b1 = tensor(s, b1v, dims2(1, 3), others)
    var w2 = tensor(s, w2v, dims2(3, 2), others)
    var v = tensor(s, vv, dims2(2, 3))
    var h = op1(s, _TANH, op2(s, _ADD, op2(s, _MATMUL, x, w1), b1))
    var l = total(s, op1(s, _TANH, op2(s, _MATMUL, h, w2)))
    var asked: List[Int] = [w1]
    s.ex.execution_profile_begin()
    var hv = s.hvp(l, asked, [v])
    var counted = s.ex.execution_profile_end()
    launches = 0
    for k in range(len(counted.calls)):  # small-loop(the call's operation codes)
        launches += counted.calls[k]
    return values(s, hv[0], dims2(2, 3))


def _repeated() raises -> OpsProgram:
    """t = ((exp(x) exp(x)) 2) 2 + (0 x + -0 x), each repeated value stated twice: eleven nodes."""
    var p = OpsProgram()
    var none = List[Int]()
    var no_floats = List[Float32]()
    var line: List[Int] = [1, 1]
    rule_input(p, ShapeN.matrix(1, 3), False)
    var e1 = rule_node(p, _EXP, [0], none, no_floats)
    var e2 = rule_node(p, _EXP, [0], none, no_floats)
    var m = rule_node(p, _MUL, [e1, e2], none, no_floats)
    var c1 = rule_node(p, _FULL, none, line, [Float32(2)])
    var c2 = rule_node(p, _FULL, none, line, [Float32(2)])
    var n = rule_node(p, _MUL, [m, c1], none, no_floats)
    var o = rule_node(p, _MUL, [n, c2], none, no_floats)
    var z1 = rule_node(p, _SCALE, [0], none, [Float32(0.0)])
    var z2 = rule_node(p, _SCALE, [0], none, [Float32(-0.0)])
    var z = rule_node(p, _ADD, [z1, z2], none, no_floats)
    var t = rule_node(p, _ADD, [o, z], none, no_floats)
    rule_output(p, t, ShapeN.matrix(1, 3))
    return p^


def _run[E: Exec & Movable & Deinitable](mut s: OpsSession[E], p: OpsProgram) raises -> List[Float32]:
    """The program's one output on x = (0.5, -1.25, 2)."""
    var xv: List[Float32] = [0.5, -1.25, 2.0]
    var refs = List[Int]()
    refs.append(tensor(s, xv, dims2(1, 3)))
    for k in range(p.n_nodes()):  # small-loop(a program of eleven nodes)
        var hs = List[Int]()
        for i in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(one node's operands)
            hs.append(refs[p.args[i]])
        var ints = List[Int]()
        for i in range(p.i_at[k], p.i_at[k + 1]):  # small-loop(one node's words)
            ints.append(p.ints[i])
        var fs = List[Float32]()
        for i in range(p.f_at[k], p.f_at[k + 1]):  # small-loop(one node's words)
            fs.append(p.fs[i])
        refs.append(s.op(p.code[k], hs, ints, fs))
    return values(s, refs[p.outs[0]], dims2(1, 3))


def _rule_program[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises:
    var p = _repeated()
    require(p.n_nodes() == 11, "the program as stated holds " + String(p.n_nodes()) + " nodes")
    var before = _run(s, p)
    var gone = rule_values_once(p)
    # by hand: one exponential of the two and one constant of the two; 0 and -0 are two argument words
    require(gone == 2 and p.n_nodes() == 9, "repeated values: " + String(gone) + " went, 2 by hand")
    same_words(_run(s, p), before, "the program with each value once")
    require(rule_values_once(p) == 0, "a program without a repeated value changed")
    # a minimum of the two exponentials: they stay two storages, so the constant alone goes (the minimum itself is one node)
    var r = _repeated()
    _ = rule_node(r, _MINIMUM, [1, 2], List[Int](), List[Float32]())
    require(rule_values_once(r) == 1 and r.n_nodes() == 11, "an operation that read two storages reads one twice")
    # an embedding with max_norm (two floats) rescales its table in place: nothing of its program is touched
    var q = _repeated()
    var writes: List[Float32] = [1.0, 2.0]
    _ = rule_node(q, _EMBEDDING, [0, 0], List[Int](), writes)
    require(rule_values_once(q) == 0 and q.n_nodes() == 12, "a program that may write a value was rewritten")
    # lane w1251, A CALL IN A RULE'S PROGRAM (host words: no function is called). v = F(x), a call that marks nothing and
    # may answer x itself; e1 = exp(v); G(x) writes x in place; e2 = exp(v); t = e1 + e2. BY HAND: e1 and e2 stand on the
    # two sides of the write and stay two: nothing goes (before that lane they were made one: v is no view of x by the
    # operations' table, so the walk before the merge did not see that the write reaches it)
    var none = List[Int]()
    var no_floats = List[Float32]()
    var hole = OpsProgram()
    rule_input(hole, ShapeN.matrix(1, 3), False)
    var v = rule_node(hole, _FUNCTION, [0], _call_words(String("{\"x\": {\"@input\": 0}}")), no_floats)
    var e1 = rule_node(hole, _EXP, [v], none, no_floats)
    _ = rule_node(hole, _FUNCTION, [0], _call_words(String("{\"x\": {\"@input\": 0, \"@inplace\": true}}")), no_floats)
    var e2 = rule_node(hole, _EXP, [v], none, no_floats)
    rule_output(hole, rule_node(hole, _ADD, [e1, e2], none, no_floats), ShapeN.matrix(1, 3))
    require(rule_values_once(hole) == 0 and hole.n_nodes() == 5,
            "two equal values on the two sides of a call that writes in place were made one")
    # a1 = exp(x); c = F(x), a call that marks nothing; a2 = exp(x); t = (a1 + a2) + c. BY HAND: such a call writes no
    # operand (its own words say so), so a1 and a2 are one value: one node goes, in a build that reads a call's words
    # (the default); with -D MOJOLEARN_GRAPH_FUNCTION_DECLARED_OFF=1 every call is a writer and nothing goes
    var around = OpsProgram()
    rule_input(around, ShapeN.matrix(1, 3), False)
    var a1 = rule_node(around, _EXP, [0], none, no_floats)
    var c = rule_node(around, _FUNCTION, [0], _call_words(String("{\"x\": {\"@input\": 0}}")), no_floats)
    var a2 = rule_node(around, _EXP, [0], none, no_floats)
    var both = rule_node(around, _ADD, [a1, a2], none, no_floats)
    rule_output(around, rule_node(around, _ADD, [both, c], none, no_floats), ShapeN.matrix(1, 3))
    var want = 1 if RULE_CALLS_DECLARED else 0
    require(rule_values_once(around) == want and around.n_nodes() == 5 - want,
            "two equal values around a call that writes nothing: " + String(5 - around.n_nodes()) + " went, "
            + String(want) + " by hand")
    # lane w1453 (lane S13a's tasks 1 and 2), A PROGRAM WITH A PARAMETER AND WITH KEPT NUMBERS (host words: nothing is
    # run). One input x and one weight parameter w (reference -1):
    #   m1 = x * w; m2 = x * w              the same product twice: one goes, and the kept one still reads -1
    #   s1 = 0.1 x, its number 0.1 kept     (float word 0)
    #   s2 = 0.1 x, its number 0.1 kept     (float word 1): s1 again, word and number: it goes
    #   s3 = float32's 0.1 times x          (float word 2, no number kept): the same WORD as s1 and another number: it stays
    #   t = ((m1 + m2) + (s1 + s2)) + s3
    # BY HAND: nine nodes, two go (m2, s2); the seven left hold two float words, s1's at 0 with its number beside it and
    # s3's at 1 with none.
    var held = OpsProgram()
    rule_input(held, ShapeN.matrix(1, 3), False)
    held.params.append(0)
    held.param_shapes.append(ShapeN.matrix(1, 3))
    var m1 = rule_node(held, _MUL, [0, -1], none, no_floats)
    var m2 = rule_node(held, _MUL, [0, -1], none, no_floats)
    var s1 = rule_node(held, _SCALE, [0], none, [Float32(0.1)])
    var s2 = rule_node(held, _SCALE, [0], none, [Float32(0.1)])
    var s3 = rule_node(held, _SCALE, [0], none, [Float32(0.1)])
    held.literals.keep(0, Float32(0.1), Float64(0.1))
    held.literals.keep(1, Float32(0.1), Float64(0.1))
    var sum_m = rule_node(held, _ADD, [m1, m2], none, no_floats)
    var sum_s = rule_node(held, _ADD, [s1, s2], none, no_floats)
    var sum_ms = rule_node(held, _ADD, [sum_m, sum_s], none, no_floats)
    rule_output(held, rule_node(held, _ADD, [sum_ms, s3], none, no_floats), ShapeN.matrix(1, 3))
    var went = rule_values_once(held)
    require(went == 2 and held.n_nodes() == 7, "a program with a parameter and kept numbers: " + String(went) + " went, 2 by hand")
    require(len(held.params) == 1 and held.args[held.a_at[0] + 1] == -1, "the merged program lost its parameter or its reference")
    require(len(held.literals.at) == 1 and held.literals.at[0] == 0 and held.literals.value[0] == Float64(0.1),
            "the kept node's number does not stand at its float word")
    require(len(held.fs) == 2, "the word without a number was made one with the word that has one")
    # lane w1456 (lane S10c's doubt), THE NUMBER BESIDE A CONSTANT (autograd/program_literals.mojo: number j of the
    # parameters has the index -1 - j) stays with its parameter through the merge. One input x, one weight w whose second
    # number was written as the float64 0.1 (index -2):
    #   m1 = x * w; m2 = x * w      the same product twice: one goes
    #   s = 0.2 x, its number kept  (float word 0)
    #   t = (m1 + m2) + s
    # BY HAND: five nodes, one goes; the merged program keeps two numbers, the constant's first (-2: 0.1), then the
    # node's (0: 0.2). Before lane w1456 the merge passed the constant's by and kept one.
    var weighed = OpsProgram()
    rule_input(weighed, ShapeN.matrix(1, 3), False)
    weighed.params.append(0)
    weighed.param_shapes.append(ShapeN.matrix(1, 3))
    weighed.literals.at.append(-2)
    weighed.literals.value.append(Float64(0.1))
    var w1 = rule_node(weighed, _MUL, [0, -1], none, no_floats)
    var w2 = rule_node(weighed, _MUL, [0, -1], none, no_floats)
    var w3 = rule_node(weighed, _SCALE, [0], none, [Float32(0.2)])
    weighed.literals.keep(0, Float32(0.2), Float64(0.2))
    var w4 = rule_node(weighed, _ADD, [w1, w2], none, no_floats)
    rule_output(weighed, rule_node(weighed, _ADD, [w4, w3], none, no_floats), ShapeN.matrix(1, 3))
    require(rule_values_once(weighed) == 1 and weighed.n_nodes() == 4, "a program with a constant's kept number: not 1 node went")
    require(len(weighed.literals.at) == 2 and weighed.literals.at[0] == -2 and weighed.literals.value[0] == Float64(0.1),
            "the merged program lost the number beside its constant")
    require(weighed.literals.at[1] == 0 and weighed.literals.value[1] == Float64(0.2),
            "the merged program's node lost its number behind the constant's")
    # a STATE parameter (a step writes it in place): the program is left as it is
    var stepped = OpsProgram()
    rule_input(stepped, ShapeN.matrix(1, 3), False)
    stepped.params.append(0)
    stepped.param_shapes.append(ShapeN.matrix(1, 3))
    stepped.param_kinds.append(PROGRAM_PARAM_STATE)
    var q1 = rule_node(stepped, _MUL, [0, -1], none, no_floats)
    var q2 = rule_node(stepped, _MUL, [0, -1], none, no_floats)
    rule_output(stepped, rule_node(stepped, _ADD, [q1, q2], none, no_floats), ShapeN.matrix(1, 3))
    require(rule_values_once(stepped) == 0 and stepped.n_nodes() == 3, "a program with a state parameter was rewritten")


def _numbers_fold() raises:
    """lane w1453 (lane S13a's task 3): THE FOLD OF AN OPERATION OF CONSTANTS (autograd/number_fold.mojo), its decisions by
    hand. Host words: nothing is run.
      a = full((1, 1), 1.5); b = full((1, 3), 0.25)
      s = a + b            1.75 of shape (1, 3): FOLDS, and a and b may go
      t = 2 s              3.5: FOLDS (a folded node is a constant for its reader), and s may go
      e = exp(t)           a kernel's own body: stays
      m = max(+0, -0)      a tie of zeros: stays
      u = x * t            an input: stays
    Then the number beside a word: 0.1 + 0.2, both kept as float64, is float32's 0.3 and the float64 sum beside it. And a
    value the caller keeps off is not folded."""
    var none = List[Int]()
    var no_floats = List[Float32]()
    var one: List[Int] = [1, 1]
    var row: List[Int] = [1, 3]
    var p = OpsProgram()
    rule_input(p, ShapeN.matrix(1, 3), False)
    var a = rule_node(p, _FULL, none, one, [Float32(1.5)])
    var b = rule_node(p, _FULL, none, row, [Float32(0.25)])
    var s = rule_node(p, _ADD, [a, b], none, no_floats)
    var t = rule_node(p, _SCALE, [s], none, [Float32(2.0)])
    var e = rule_node(p, _EXP, [t], none, no_floats)
    var z1 = rule_node(p, _FULL, none, one, [Float32(0.0)])
    var z2 = rule_node(p, _FULL, none, one, [Float32(-0.0)])
    var m = rule_node(p, _MAXIMUM, [z1, z2], none, no_floats)
    var u = rule_node(p, _MUL, [0, t], none, no_floats)
    var w = rule_node(p, _ADD, [e, m], none, no_floats)
    rule_output(p, rule_node(p, _ADD, [u, w], none, no_floats), ShapeN.matrix(1, 3))
    var count = p.n_nodes()
    var removable = List[Bool](length=count, fill=False)
    var folded = numbers_folded(p, List[Bool](), removable)
    require(folded == 2 and p.n_nodes() == count, "operations of constants: " + String(folded) + " folded, 2 by hand")
    require(p.code[2] == _FULL and p.fs[p.f_at[2]] == Float32(1.75) and p.i_at[3] - p.i_at[2] == 2
            and p.ints[p.i_at[2] + 1] == 3, "1.5 + 0.25 is not the constant 1.75 of shape (1, 3)")
    require(p.code[3] == _FULL and p.fs[p.f_at[3]] == Float32(3.5), "2 * 1.75 is not the constant 3.5")
    require(p.code[4] == _EXP and p.code[7] == _MAXIMUM and p.code[8] == _MUL,
            "an exponential, a tie of zeros or a product with an input was folded")
    require(removable[0] and removable[1] and removable[2] and not removable[3] and not removable[5],
            "the constants a folded node read are not the ones marked")
    require(numbers_folded(p, List[Bool](), removable) == 0, "a program with nothing left to fold changed")
    # the number beside a word
    var q = OpsProgram()
    rule_input(q, ShapeN.matrix(1, 1), False)
    var c1 = rule_node(q, _FULL, none, one, [Float32(0.1)])
    var c2 = rule_node(q, _FULL, none, one, [Float32(0.2)])
    q.literals.keep(0, Float32(0.1), Float64(0.1))
    q.literals.keep(1, Float32(0.2), Float64(0.2))
    var c3 = rule_node(q, _ADD, [c1, c2], none, no_floats)
    rule_output(q, rule_node(q, _MUL, [0, c3], none, no_floats), ShapeN.matrix(1, 1))
    var none_marked = List[Bool]()
    require(numbers_folded(q, List[Bool](), none_marked) == 1 and q.code[2] == _FULL, "0.1 + 0.2 was not folded")
    require(q.fs[q.f_at[2]] == Float32(0.1) + Float32(0.2), "the folded word is not float32's sum")
    require(len(q.literals.at) == 3 and q.literals.at[2] == 2 and q.literals.value[2] == Float64(0.1) + Float64(0.2),
            "the folded node's number is not the float64 sum at its float word")
    # lane w1456 (lane S10c's doubt): the number beside a CONSTANT (index -1: the first number of the parameters) is carried
    # through a fold. c = 1 + 2 folds; y = x * (c * w), w a weight whose number was written as the float64 0.3. BY HAND:
    # one fold, and the folded program keeps the one number, at -1 (the folded word 3 is float32's own: no number beside it)
    var v = OpsProgram()
    rule_input(v, ShapeN.matrix(1, 1), False)
    v.params.append(0)
    v.param_shapes.append(ShapeN.matrix(1, 1))
    v.literals.at.append(-1)
    v.literals.value.append(Float64(0.3))
    var v1 = rule_node(v, _FULL, none, one, [Float32(1.0)])
    var v2 = rule_node(v, _FULL, none, one, [Float32(2.0)])
    var v3 = rule_node(v, _ADD, [v1, v2], none, no_floats)
    var v4 = rule_node(v, _MUL, [v3, -1], none, no_floats)
    rule_output(v, rule_node(v, _MUL, [0, v4], none, no_floats), ShapeN.matrix(1, 1))
    require(numbers_folded(v, List[Bool](), none_marked) == 1 and v.code[2] == _FULL, "1 + 2 beside a constant was not folded")
    require(len(v.literals.at) == 1 and v.literals.at[0] == -1 and v.literals.value[0] == Float64(0.3),
            "the folded program lost the number beside its constant")
    # audit w1457a, THE NUMBER BESIDE A CONSTANT IN A DERIVED PROGRAM (autograd/program_derive.mojo `_written`, then the prune
    # every derived program ends with, autograd/program_vmap.mojo `_pruned`). f(x) = sum(x * w), w a weight whose second
    # number was written as the float64 0.1 (index -2). BY HAND: the gradient is w itself, so the derived program keeps the
    # one number at -2 (its seed, 1, is float32's own: no number beside it). Here and not in verify: a 64-bit evaluation
    # takes a program of one output, the gradient of a program of one number, and the one public writer of a constant's
    # float64 numbers (pde.method_of_lines) writes a rate for each of three nodes or more
    var source = OpsProgram()
    rule_input(source, ShapeN.matrix(1, 3), False)
    source.params.append(0)
    source.param_shapes.append(ShapeN.matrix(1, 3))
    source.literals.at.append(-2)
    source.literals.value.append(Float64(0.1))
    var every: List[Int] = [-1]
    var weighed = rule_node(source, _MUL, [0, -1], none, no_floats)
    rule_output(source, rule_node(source, _SUM, [weighed], every, no_floats), ShapeN.matrix(1, 1))
    var asked_input: List[Int] = [0]
    var derived = program_grad(source, asked_input, String("asked_gradients"))
    require(len(derived.params) == 1 and len(derived.literals.at) == 1 and derived.literals.at[0] == -2
            and derived.literals.value[0] == Float64(0.1), "the derived program lost the number beside its constant")
    # a value the caller keeps off (one an operation of the program may write in place): as it was
    var r = OpsProgram()
    rule_input(r, ShapeN.matrix(1, 1), False)
    var k1 = rule_node(r, _FULL, none, one, [Float32(1.0)])
    var k2 = rule_node(r, _FULL, none, one, [Float32(2.0)])
    rule_output(r, rule_node(r, _ADD, [k1, k2], none, no_floats), ShapeN.matrix(1, 1))
    var off: List[Bool] = [False, True, False, False]
    require(numbers_folded(r, off, none_marked) == 0 and r.code[2] == _ADD, "an operation of a kept-off constant was folded")
    # lane w1463 (lane w1470's task T1), THE FLUSH: the fold computes what a kernel computes, which loads and stores
    # through the denormal seam (autograd/number_fold.mojo THE FLUSH). 1e-40 is a subnormal float32:
    #   d = full(1e-5) / full(1e-40)     the run loads 1e-40 as 0 and answers infinity; the IEEE operation of the words
    #                                    is 1e35. BY HAND: the fold's word is infinity, the number beside it 1e35 does
    #                                    not round to it: the node STAYS a division (before lane w1463: folded to 1e35)
    #   m = full(1e-30) * full(1e-10)    the product, 1e-40, is stored as 0: the fold's word is 0, its number 1e-40: STAYS
    #                                    a product (before: folded to the subnormal 1e-40)
    #   g = max(full(1e-40), full(1))    1 whichever way the subnormal is read: FOLDS to 1
    # one fold of three by hand, and the two operations still stand
    var f = OpsProgram()
    rule_input(f, ShapeN.matrix(1, 1), False)
    var f1 = rule_node(f, _FULL, none, one, [Float32(1e-5)])
    var f2 = rule_node(f, _FULL, none, one, [Float32(1e-40)])
    var f3 = rule_node(f, _DIV, [f1, f2], none, no_floats)
    var f4 = rule_node(f, _FULL, none, one, [Float32(1e-30)])
    var f5 = rule_node(f, _FULL, none, one, [Float32(1e-10)])
    var f6 = rule_node(f, _MUL, [f4, f5], none, no_floats)
    var f7 = rule_node(f, _FULL, none, one, [Float32(1.0)])
    var f8 = rule_node(f, _MAXIMUM, [f2, f7], none, no_floats)
    var f9 = rule_node(f, _ADD, [f3, f6], none, no_floats)
    var f10 = rule_node(f, _ADD, [f9, f8], none, no_floats)
    rule_output(f, rule_node(f, _MUL, [0, f10], none, no_floats), ShapeN.matrix(1, 1))
    var flushed = numbers_folded(f, List[Bool](), none_marked)
    require(flushed == 1, "operations of a subnormal constant: " + String(flushed) + " folded, 1 by hand")
    require(f.code[2] == _DIV, "1e-5 / 1e-40 was folded: the run loads the subnormal as 0 and answers infinity")
    require(f.code[5] == _MUL, "1e-30 * 1e-10 was folded: the run stores the subnormal product as 0")
    require(f.code[7] == _FULL and f.fs[f.f_at[7]] == Float32(1.0), "max(1e-40, 1) is not the constant 1")
    # audit w1463a: every other operation the pass folds, at a subnormal operand or answer, and the divisions by zero. BY
    # HAND, two folds of ten:
    #   node 2   1e-40 + 1                 the run loads 0 and answers 1; the number beside it, 1e-40 + 1, is 1: FOLDS
    #   node 5   1.5e-38 - 1.25e-38        two normal words whose difference, 2.5e-39, is stored as 0: STAYS
    #   node 6   1e-40 scaled by 2         loaded as 0, its number 2e-40: STAYS
    #   node 7   1 scaled by 1e-40         the factor is the kernel's argument, no loaded word: STAYS
    #   node 8   min(1e-40, 1)             the run answers 0, its number is 1e-40: STAYS
    #   node 9   abs(1e-40), node 10 relu(1e-40)   the run answers 0: STAY
    #   node 12  1 / 0                     infinity in both widths: FOLDS
    #   node 13  0 / 0                     no number: STAYS
    #   node 15  0 + 1, the 0 written as the float64 1e-310, which the 64-bit evaluation alone computes with: STAYS
    var h = OpsProgram()
    rule_input(h, ShapeN.matrix(1, 1), False)
    var h0 = rule_node(h, _FULL, none, one, [Float32(1e-40)])
    var h1 = rule_node(h, _FULL, none, one, [Float32(1.0)])
    var h2 = rule_node(h, _ADD, [h0, h1], none, no_floats)
    var h3 = rule_node(h, _FULL, none, one, [Float32(1.5e-38)])
    var h4 = rule_node(h, _FULL, none, one, [Float32(1.25e-38)])
    _ = rule_node(h, _SUB, [h3, h4], none, no_floats)
    _ = rule_node(h, _SCALE, [h0], none, [Float32(2.0)])
    _ = rule_node(h, _SCALE, [h1], none, [Float32(1e-40)])
    _ = rule_node(h, _MINIMUM, [h0, h1], none, no_floats)
    _ = rule_node(h, _ABS, [h0], none, no_floats)
    _ = rule_node(h, _RELU, [h0], none, no_floats)
    var h11 = rule_node(h, _FULL, none, one, [Float32(0.0)])
    _ = rule_node(h, _DIV, [h1, h11], none, no_floats)
    _ = rule_node(h, _DIV, [h11, h11], none, no_floats)
    var h14 = rule_node(h, _FULL, none, one, [Float32(0.0)])
    h.literals.keep(7, Float32(0.0), Float64(1e-310))  # (the eighth float word of the program)
    _ = rule_node(h, _ADD, [h14, h1], none, no_floats)
    rule_output(h, rule_node(h, _MUL, [0, h2], none, no_floats), ShapeN.matrix(1, 1))
    var edged = numbers_folded(h, List[Bool](), none_marked)
    require(edged == 2, "operations at the edge of float32: " + String(edged) + " folded, 2 by hand")
    require(h.code[2] == _FULL and h.fs[h.f_at[2]] == Float32(1.0), "1e-40 + 1 is not the constant 1")
    require(h.code[5] == _SUB and h.code[6] == _SCALE and h.code[7] == _SCALE and h.code[8] == _MINIMUM
            and h.code[9] == _ABS and h.code[10] == _RELU, "an operation whose run answers a flushed 0 was folded")
    require(h.code[12] == _FULL and h.fs[h.f_at[12]] > Float32(3.4e38), "1 / 0 is not the constant infinity")
    require(h.code[13] == _DIV and h.code[15] == _ADD, "0 / 0, or a sum of a subnormal float64 number, was folded")


def _call_words(arguments: String) -> List[Int]:
    """The words of a function node of the path "f" with these arguments (autograd/function_node_words.mojo `fn_words_of`:
    [format 1, key low, key high, the path's byte count, its bytes, the arguments' byte count, their bytes]; the key is
    not read by what is checked here)."""
    var words: List[Int] = [1, 0, 0, 1, 102]
    var text = arguments.as_bytes()
    words.append(len(text))
    for i in range(len(text)):  # small-loop(one node's argument bytes)
        words.append(Int(text[i]))
    return words^


def run_asked_case[E: Exec & Movable & Deinitable](mut s: OpsSession[E], mut other: OpsSession[E], which: Int) raises:
    if which == 0:
        _by_hand(s)
    elif which == 1:
        var trained = 0
        var alone = 0
        var a = _network(s, True, trained)
        var b = _network(other, False, alone)
        same_words(a, b, "H v over one weight, with and without other trainable parameters")
        comptime if ASKED_GRADIENTS_ONLY:
            require(trained == alone, "H v over one weight made " + String(trained) + " launches beside trainable"
                    + " parameters it was not asked about and " + String(alone) + " beside constants")
        else:
            require(trained > alone, "with the off switch the parameters not asked about are differentiated: "
                    + String(trained) + " launches against " + String(alone))
    else:
        _rule_program(s)
        _numbers_fold()  # (lane w1453: host words, beside the rule's program whose pass it stands with)


# The host column: each case on its own host sessions, the cases across host cores. The device column: DeviceExec shares
# sequence_ctx() and its pool, so the cases run one after another (as autograd_chain_fusion's).
def test_asked_gradients() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var s = OpsSession[HostExec](HostExec(), True)
            var other = OpsSession[HostExec](HostExec(), True)
            try:
                run_asked_case(s, other, which)
            finally:
                s.close()
                other.close()
        check_cases("asked_gradients", _CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var s = OpsSession[DeviceExec](DeviceExec(), True)
            var other = OpsSession[DeviceExec](DeviceExec(), True)
            try:
                run_asked_case(s, other, which)
            finally:
                s.close()
                other.close()
        check_cases_serial("asked_gradients", _CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
