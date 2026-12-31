# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A chain of elementwise steps a gradient flows through: one forward launch, one backward launch an operand, THE SAME
WORDS as its steps one by one (lane w1199; ~/mojolearn-evidence/w1199/proofs.md; autograd/chain_api.mojo THE BACKWARD).

The experiment is a build define, default off (AGENTS.md "Experiments"); it needs the chain's own:
  -D MOJOLEARN_GRAPH_CHAIN_FUSION=1 -D MOJOLEARN_GRAPH_CHAIN_BACKWARD=1
A verify lane cannot ask for a build define, so the check is here, in a program compiled with or without them:
`tools/ops/native_testsuite.sh one <column> -D MOJOLEARN_GRAPH_CHAIN_FUSION=1 -D MOJOLEARN_GRAPH_CHAIN_BACKWARD=1
autograd_chain_backward`. It holds in EVERY build and says which it is.

Each case is run twice, in two recording sessions: its operations ONE BY ONE (the unfused reference: an eager session
never fuses), and as ONE chain node handed to the session with the words the graph passes write for a training step
(operation 315, word [0] = the steps + CHAIN_THROUGH). After s = sum(y u) (u a constant: the upstream of y is u) and
one backward:
  every build      y and the gradient of every operand are the reference's, word for word (signed zeros included);
                   cases 0 and 2 are also held to values worked by hand
  with the defines the chain makes `forward` fewer forward launches and `backward` fewer backward launches than the
                   reference (the differences are stated, not the totals: a seed's fill and the sum's own launches are
                   on both sides); without them, none fewer (the node runs its steps)

The cases:
  0  y = relu(2 x + c) on (2, 2), c a row, x and c trained. BY HAND at x = ((1, -2), (3, 0.25)), c = (0.5, -0.5),
     u = ((1, 2), (3, 4)): 2 x + c = ((2.5, -4.5), (6.5, 0)), y = ((2.5, 0), (6.5, 0)); relu passes u where y > 0:
     ((1, 0), (3, 0)); dc = its column sums (4, 0); dx = 2 of it = ((2, 0), (6, 0)). Launches: forward 3 for 1; backward:
     the reference's relu, c's fold and the scale (the add's first operand borrows) are 3, the chain's x and c are 2.
  1  y = tanh((x m) / d) on (1, 3), x and m trained (two operands of the output's shape, one read by a product beside
     the register). Forward 3 for 1; backward: tanh, the quotient, the product's two edges are 4, the chain's 2.
  2  y = 0.5 (c - x)(c - x), c one number, x a row of three, both trained: the chain is led by its other operand, a step
     reads the register twice, and c's gradient is a fold over every word. BY HAND at c = 10, x = (4, 12, 10),
     u = (1, 2, 3): a = (6, -2, 0), y = (18, 2, 0); the scale's VJP (0.5, 1, 1.5); the square's two edges added:
     (3 + 3, -2 - 2, 0 + 0) = (6, -4, 0); dx = -(6, -4, 0) = (-6, 4, -0.0); dc = ((0 + 6) - 4) + 0 = 2. Forward 3 for 1;
     backward: the scale, the square's first edge, its second and the addition of the two, c's fold, x's edge are 6,
     the chain's 2.
  3  y = tanh(silu(x r + o)) on (87, 6): 522 words (a device's four-element form, the last two words on the scalar
     body), r a row (its gradient a fold of 87 terms a column: two leaves and the last level), o one number (a fold of
     522 terms: nine leaves and the last level), x, r and o trained; an import-family map on the way. Forward 4 for 1;
     backward: tanh, silu, o's two, x's one, r's two are 7 (the add's first operand borrows), the chain's 1 + 2 + 2.
  4  y = relu((x + c) c), x and c trained and of one shape: c is read by two steps, whose two terms the tape adds one
     by one, so the node runs its steps in every build: no launch fewer.
"""
from autograd.chain_rule import CHAIN_BACKWARD  # lane w1251
from autograd.ops_api import OpsSession
from sequence.exec_trait import Exec
from checks.native_tests.ops_higher_common import tensor, op1, op2, scale, total, values, gradient, same_words
from checks.native_tests.core_ops_common import dims2, opi, uniform
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, check_cases_serial, require


comptime CHAIN_BACKWARD_CASES = 5
#: the chain's one launch records a node and its backward is one launch an operand
#: (lane w1251: the default now, where the build holds the chain's kernels: the product's own switch,
#: autograd/chain_rule.mojo CHAIN_BACKWARD, never a raw define; "the chain backward's defines" in the reports below reads
#: "the chain's backward". Without it, an Apple GPU build or -D MOJOLEARN_GRAPH_CHAIN_BACKWARD_OFF=1, the node runs its
#: steps, each with its own backward: the reference's launches)
comptime _THROUGH = CHAIN_BACKWARD

comptime _ADD = 2
comptime _SUB = 3
comptime _MUL = 4
comptime _DIV = 5
comptime _RELU = 6
comptime _TANH = 8
comptime _SCALE = 12
comptime _SILU = 51
comptime _CHAIN = 315
comptime _REG = -1
comptime _NONE = -2
comptime _MARK = 16  # autograd/op_declared.mojo CHAIN_THROUGH


@fieldwise_init
struct ChainRun(Movable):
    #: the answer's words, then every trained operand's gradient words, in the case's order
    var words: List[Float32]
    var forward: Int
    var backward: Int


def _launches[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises -> Int:
    var counted = s.ex.execution_profile_end()
    var launches = 0
    for k in range(len(counted.calls)):
        launches += counted.calls[k]
    return launches


def _step(mut ints: List[Int], code: Int, a0: Int, a1: Int, floats: Int):
    """One step's words (autograd/op_declared.mojo THE CHAIN'S WORDS): no recorded integer, `floats` recorded floats."""
    ints.append(code)
    ints.append(a0)
    ints.append(a1)
    ints.append(0)
    ints.append(floats)


def _put2(mut handles: List[Int], a: Int, b: Int):
    handles.append(a)
    handles.append(b)


def _append(mut words: List[Float32], more: List[Float32]):
    for i in range(len(more)):
        words.append(more[i])


def _run[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int, fused: Bool) raises -> ChainRun:
    """Case `which` on a recording session: its operations one by one, or (`fused`) as one chain node."""
    var d = dims2(2, 2)
    var operands = List[Int]()
    var trained = List[Int]()
    var trained_dims = List[List[Int]]()
    var ints = List[Int]()
    var fs = List[Float32]()
    var y = 0
    if which == 0:
        var xv: List[Float32] = [1.0, -2.0, 3.0, 0.25]
        var cv: List[Float32] = [0.5, -0.5]
        var x = tensor(s, xv, d, True)
        var c = tensor(s, cv, dims2(1, 2), True)
        _put2(operands, x, c)
        _put2(trained, x, c)
        trained_dims.append(dims2(2, 2))
        trained_dims.append(dims2(1, 2))
        ints.append(3 + _MARK)
        _step(ints, _SCALE, _REG, _NONE, 1)
        _step(ints, _ADD, _REG, 1, 0)
        _step(ints, _RELU, _REG, _NONE, 0)
        fs.append(Float32(2.0))
        s.ex.execution_profile_begin()
        if fused:
            y = opi(s, _CHAIN, operands, ints, fs)
        else:
            y = op1(s, _RELU, op2(s, _ADD, scale(s, x, 2.0), c))
    elif which == 1:
        d = dims2(1, 3)
        var xv: List[Float32] = [1.0, 2.0, -3.0]
        var mv: List[Float32] = [0.5, 0.25, 1.0]
        var dv: List[Float32] = [2.0, 1.0, 4.0]
        var x = tensor(s, xv, d, True)
        var m = tensor(s, mv, d, True)
        var q = tensor(s, dv, d)
        _put2(operands, x, m)
        operands.append(q)
        _put2(trained, x, m)
        trained_dims.append(dims2(1, 3))
        trained_dims.append(dims2(1, 3))
        ints.append(3 + _MARK)
        _step(ints, _MUL, _REG, 1, 0)
        _step(ints, _DIV, _REG, 2, 0)
        _step(ints, _TANH, _REG, _NONE, 0)
        s.ex.execution_profile_begin()
        if fused:
            y = opi(s, _CHAIN, operands, ints, fs)
        else:
            y = op1(s, _TANH, op2(s, _DIV, op2(s, _MUL, x, m), q))
    elif which == 2:
        d = dims2(1, 3)
        var cv: List[Float32] = [10.0]
        var xv: List[Float32] = [4.0, 12.0, 10.0]
        var c = tensor(s, cv, dims2(1, 1), True)
        var x = tensor(s, xv, d, True)
        _put2(operands, c, x)
        _put2(trained, x, c)
        trained_dims.append(dims2(1, 3))
        trained_dims.append(dims2(1, 1))
        ints.append(3 + _MARK)
        _step(ints, _SUB, _REG, 1, 0)
        _step(ints, _MUL, _REG, _REG, 0)
        _step(ints, _SCALE, _REG, _NONE, 1)
        fs.append(Float32(0.5))
        s.ex.execution_profile_begin()
        if fused:
            y = opi(s, _CHAIN, operands, ints, fs)
        else:
            var a = op2(s, _SUB, c, x)
            y = scale(s, op2(s, _MUL, a, a), 0.5)
    elif which == 3:
        d = dims2(87, 6)
        var x = tensor(s, uniform(522, 31, -2.0, 2.0), d, True)
        var r = tensor(s, uniform(6, 32, -1.5, 1.5), dims2(1, 6), True)
        var ov: List[Float32] = [0.375]
        var o = tensor(s, ov, dims2(1, 1), True)
        _put2(operands, x, r)
        operands.append(o)
        _put2(trained, x, r)
        trained.append(o)
        trained_dims.append(dims2(87, 6))
        trained_dims.append(dims2(1, 6))
        trained_dims.append(dims2(1, 1))
        ints.append(4 + _MARK)
        _step(ints, _MUL, _REG, 1, 0)
        _step(ints, _ADD, _REG, 2, 0)
        _step(ints, _SILU, _REG, _NONE, 0)
        _step(ints, _TANH, _REG, _NONE, 0)
        s.ex.execution_profile_begin()
        if fused:
            y = opi(s, _CHAIN, operands, ints, fs)
        else:
            y = op1(s, _TANH, op1(s, _SILU, op2(s, _ADD, op2(s, _MUL, x, r), o)))
    else:
        var xv: List[Float32] = [1.0, -2.0, 3.0, 0.25]
        var cv: List[Float32] = [0.5, -0.5, 2.0, -4.0]
        var x = tensor(s, xv, d, True)
        var c = tensor(s, cv, d, True)
        _put2(operands, x, c)
        _put2(trained, x, c)
        trained_dims.append(dims2(2, 2))
        trained_dims.append(dims2(2, 2))
        ints.append(3 + _MARK)
        _step(ints, _ADD, _REG, 1, 0)
        _step(ints, _MUL, _REG, 1, 0)
        _step(ints, _RELU, _REG, _NONE, 0)
        s.ex.execution_profile_begin()
        if fused:
            y = opi(s, _CHAIN, operands, ints, fs)
        else:
            y = op1(s, _RELU, op2(s, _MUL, op2(s, _ADD, x, c), c))
    var forward = _launches(s)
    # the upstream of y: u = 1, 2, 3, .. (exact), through s = sum(y u)
    var count = d[0] * d[1]
    var uv = List[Float32](length=count, fill=Float32(0))
    for i in range(count):
        uv[i] = Float32(i % 7 + 1)
    var u = tensor(s, uv, d)
    var root = total(s, op2(s, _MUL, y, u))
    s.ex.execution_profile_begin()
    s.backward(root, False)
    var backward = _launches(s)
    var words = values(s, y, d)
    for j in range(len(trained)):
        _append(words, gradient(s, trained[j], trained_dims[j]))
    return ChainRun(words^, forward, backward)


def _by_hand(which: Int) -> List[Float32]:
    """The answer and the gradients of cases 0 and 2 (the file's note); empty for a case held to the reference alone."""
    if which == 0:
        var a: List[Float32] = [2.5, 0.0, 6.5, 0.0, 2.0, 0.0, 6.0, 0.0, 4.0, 0.0]
        return a^
    if which == 2:
        var b: List[Float32] = [18.0, 2.0, 0.0, -6.0, 4.0, 0.0, 2.0]
        var zero = Float32(0.0)
        b[5] = -zero  # (the negative zero, made at run time: a literal's sign of zero is not relied on)
        return b^
    return List[Float32]()


def _fewer(which: Int) -> Tuple[Int, Int]:
    """(forward, backward) launches the chain saves against the reference, in a build with the defines (the file's
    note, case by case)."""
    if which == 0:
        return (2, 1)
    if which == 1:
        return (2, 2)
    if which == 2:
        return (2, 4)
    if which == 3:
        return (3, 2)
    return (0, 0)


def chain_backward_case[E: Exec & Movable & Deinitable](mut reference: OpsSession[E], mut chain: OpsSession[E], which: Int) raises:
    require(which >= 0 and which < CHAIN_BACKWARD_CASES, "unknown chain backward case")
    var label = "chain backward case " + String(which)
    var steps = _run(reference, which, False)
    var fused = _run(chain, which, True)
    same_words(fused.words, steps.words, label + ": the chain's answer or a gradient differs from its steps'")
    var hand = _by_hand(which)
    if len(hand) > 0:
        same_words(steps.words, hand, label + ": the steps' answer or a gradient differs from the values by hand")
    var fewer = _fewer(which)
    var want_forward = steps.forward - (fewer[0] if _THROUGH else 0)
    var want_backward = steps.backward - (fewer[1] if _THROUGH else 0)
    var build = " (built with the chain backward's defines)" if _THROUGH else " (built without the chain backward's defines)"
    require(fused.forward == want_forward, label + ": the chain's forward made " + String(fused.forward)
            + " launches, expected " + String(want_forward) + " (its steps make " + String(steps.forward) + ")" + build)
    require(fused.backward == want_backward, label + ": the chain's backward made " + String(fused.backward)
            + " launches, expected " + String(want_backward) + " (its steps make " + String(steps.backward) + ")" + build)


# The host column: each case on its own two host sessions, the cases across host cores. The device column: DeviceExec
# shares sequence_ctx() and its pool, so the cases run one after another (as autograd_chain_fusion's).
def test_chain_backward() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var reference = OpsSession[HostExec](HostExec(), True)
            var chain = OpsSession[HostExec](HostExec(), True)
            try:
                chain_backward_case(reference, chain, which)
            except error:
                reference.close()
                chain.close()
                raise error
            reference.close()
            chain.close()
        check_cases("chain_backward", CHAIN_BACKWARD_CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var reference = OpsSession[DeviceExec](DeviceExec(), True)
            var chain = OpsSession[DeviceExec](DeviceExec(), True)
            try:
                chain_backward_case(reference, chain, which)
            except error:
                reference.close()
                chain.close()
                raise error
            reference.close()
            chain.close()
        check_cases_serial("chain_backward", CHAIN_BACKWARD_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
