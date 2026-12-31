# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The import family's pairs (maximum, minimum, pow of two tensors, the comparisons, logical and / or) as steps of a
chain: THE SAME WORDS as the operations one by one (lane w1199; ~/mojolearn-evidence/w1199/proofs.md section 7;
autograd/import_ops.mojo THE CHAIN, bit 15 of a step word).

The experiment is a build define, default off (AGENTS.md "Experiments"); it acts where chains are formed:
  -D MOJOLEARN_GRAPH_CHAIN_FUSION=1 -D MOJOLEARN_GRAPH_CHAIN_PAIRS=1
`tools/ops/native_testsuite.sh one <column> -D MOJOLEARN_GRAPH_CHAIN_FUSION=1 -D MOJOLEARN_GRAPH_CHAIN_PAIRS=1
autograd_chain_pairs`. The check holds in EVERY build and says which it is: each case's operations ONE BY ONE give the
values by hand (cases 0 and 1) in every build; with the pairs' define the same case as ONE chain node (operation 315)
gives the reference's words, word for word, with the stated launches fewer where the chain's define is set too;
without the pairs' define the session REFUSES such a node by name (a chain holds none of these operations).

  0  y = minimum(relu(maximum(x, c)), m) on (2, 4): c the one number 0.25, m the row (3, 3, 3, 0.1),
     x = (1, -2, NaN, -0.0, a subnormal, 5, 0.5, -7). BY HAND: maximum: (1, 0.25, NaN, 0.25, 0.25, 5, 0.5, 0.25) (the
     negative zero and the subnormal, which is flushed to zero, lose to 0.25; a NaN operand gives the NaN); relu:
     the NaN is not above zero: 0; minimum with the row, column by column: (1, 0.25, 0, 0.1, 0.25, 3, 0.5, 0.1).
     Forward: 3 launches for 1.
  1  y = 2 ((x > c) and m) on (2, 4): x = (1, -2, 3, 0, 0.5, 5, -1, 2), c the one number 0.75, m the row (1, 0, 3, 2).
     BY HAND: x > c: (1, 0, 1, 0, 0, 1, 0, 1); and m (nonzero in columns 0, 2, 3): (1, 0, 1, 0, 0, 0, 0, 1); times 2.
     Forward: 3 launches for 1.
  2  y = 0.5 pow(x, e) on (1, 4), x and e TRAINED and of one shape, on a recording session; the node carries the mark
     of a training step; then s = sum(y u) and one backward: y and both gradients are the reference's words. With the
     chain backward's define too: forward 2 launches for 1, backward the scale and the power's two edges (3) for 2.
"""
from std.memory import bitcast
from autograd.chain_rule import CHAIN_KERNEL, CHAIN_BACKWARD  # lane w1251
from autograd.op_declared import CHAIN_IMPORT_PAIRS  # lane w1251
from autograd.ops_api import OpsSession
from sequence.exec_trait import Exec
from checks.native_tests.ops_higher_common import tensor, op1, op2, scale, total, values, gradient, same_words
from checks.native_tests.core_ops_common import dims2, opi
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, check_cases_serial, require


comptime CHAIN_PAIRS_CASES = 3
# Lane w1251: the pairs, the chain and its backward are the DEFAULT now; the flags are the product's own switches, never a
# raw define. "the chain's define is set" above reads "the build holds the chain's kernels" (autograd/chain_rule.mojo
# CHAIN_KERNEL: every target but an Apple GPU build's; there, and with -D MOJOLEARN_GRAPH_CHAIN_KERNEL_OFF=1, the node
# runs its steps and saves no launch); "the pairs' define" reads autograd/op_declared.mojo CHAIN_IMPORT_PAIRS (ended by
# -D MOJOLEARN_GRAPH_CHAIN_PAIRS_OFF=1), "the chain backward's define" autograd/chain_rule.mojo CHAIN_BACKWARD
comptime _CHAINS = CHAIN_KERNEL
comptime _PAIRS = CHAIN_IMPORT_PAIRS
comptime _THROUGH = CHAIN_BACKWARD

comptime _MUL = 4
comptime _RELU = 6
comptime _SCALE = 12
comptime _POW = 65
comptime _MINIMUM = 66
comptime _MAXIMUM = 67
comptime _COMPARE = 69
comptime _LOGICAL = 70
comptime _CHAIN = 315
comptime _REG = -1
comptime _NONE = -2
comptime _MARK = 16  # autograd/op_declared.mojo CHAIN_THROUGH


@fieldwise_init
struct PairsRun(Movable):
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
    """A step's words with no recorded integer (autograd/op_declared.mojo THE CHAIN'S WORDS)."""
    ints.append(code)
    ints.append(a0)
    ints.append(a1)
    ints.append(0)
    ints.append(floats)


def _step_kind(mut ints: List[Int], code: Int, a0: Int, a1: Int, kind: Int):
    """A step's words with one recorded integer (a comparison's or a logical pair's kind) and no float."""
    ints.append(code)
    ints.append(a0)
    ints.append(a1)
    ints.append(1)
    ints.append(kind)
    ints.append(0)


def _op_kind[E: Exec & Movable & Deinitable](mut s: OpsSession[E], code: Int, a: Int, b: Int, kind: Int) raises -> Int:
    var hs: List[Int] = [a, b]
    var ints: List[Int] = [kind]
    return opi(s, code, hs, ints, List[Float32]())


def _run[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int, fused: Bool) raises -> PairsRun:
    """Case `which`: its operations one by one, or (`fused`) as one chain node."""
    var d = dims2(2, 4)
    var operands = List[Int]()
    var ints = List[Int]()
    var fs = List[Float32]()
    var y = 0
    var x = 0
    var e = 0
    if which == 0:
        var zero = Float32(0.0)
        var xv: List[Float32] = [1.0, -2.0, 0.0, 0.0, 0.0, 5.0, 0.5, -7.0]
        xv[2] = zero / zero
        xv[3] = -zero
        xv[4] = bitcast[DType.float32](UInt32(71362))  # a subnormal (about 1e-40)
        var cv: List[Float32] = [0.25]
        var mv: List[Float32] = [3.0, 3.0, 3.0, 0.1]
        x = tensor(s, xv, d)
        var c = tensor(s, cv, dims2(1, 1))
        var m = tensor(s, mv, dims2(1, 4))
        operands.append(x)
        operands.append(c)
        operands.append(m)
        ints.append(3)
        _step(ints, _MAXIMUM, _REG, 1, 0)
        _step(ints, _RELU, _REG, _NONE, 0)
        _step(ints, _MINIMUM, _REG, 2, 0)
        s.ex.execution_profile_begin()
        if fused:
            y = opi(s, _CHAIN, operands, ints, fs)
        else:
            y = op2(s, _MINIMUM, op1(s, _RELU, op2(s, _MAXIMUM, x, c)), m)
    elif which == 1:
        var xv: List[Float32] = [1.0, -2.0, 3.0, 0.0, 0.5, 5.0, -1.0, 2.0]
        var cv: List[Float32] = [0.75]
        var mv: List[Float32] = [1.0, 0.0, 3.0, 2.0]
        x = tensor(s, xv, d)
        var c = tensor(s, cv, dims2(1, 1))
        var m = tensor(s, mv, dims2(1, 4))
        operands.append(x)
        operands.append(c)
        operands.append(m)
        ints.append(3)
        _step_kind(ints, _COMPARE, _REG, 1, 1)
        _step_kind(ints, _LOGICAL, _REG, 2, 1)
        _step(ints, _SCALE, _REG, _NONE, 1)
        fs.append(Float32(2.0))
        s.ex.execution_profile_begin()
        if fused:
            y = opi(s, _CHAIN, operands, ints, fs)
        else:
            y = scale(s, _op_kind(s, _LOGICAL, _op_kind(s, _COMPARE, x, c, 1), m, 1), 2.0)
    else:
        d = dims2(1, 4)
        var xv: List[Float32] = [1.0, 2.0, 3.0, 0.5]
        var ev: List[Float32] = [2.0, 3.0, 0.5, 2.0]
        x = tensor(s, xv, d, True)
        e = tensor(s, ev, d, True)
        operands.append(x)
        operands.append(e)
        ints.append(2 + _MARK)
        _step(ints, _POW, _REG, 1, 0)
        _step(ints, _SCALE, _REG, _NONE, 1)
        fs.append(Float32(0.5))
        s.ex.execution_profile_begin()
        if fused:
            y = opi(s, _CHAIN, operands, ints, fs)
        else:
            y = scale(s, op2(s, _POW, x, e), 0.5)
    var forward = _launches(s)
    var backward = 0
    var words = values(s, y, d)
    if which == 2:
        var uv: List[Float32] = [1.0, 2.0, 3.0, 4.0]
        var root = total(s, op2(s, _MUL, y, tensor(s, uv, d)))
        s.ex.execution_profile_begin()
        s.backward(root, False)
        backward = _launches(s)
        var dx = gradient(s, x, d)
        var de = gradient(s, e, d)
        for i in range(4):
            words.append(dx[i])
        for i in range(4):
            words.append(de[i])
    return PairsRun(words^, forward, backward)


def _by_hand(which: Int) -> List[Float32]:
    """The answers of cases 0 and 1 (the file's note); empty for case 2, held to the reference alone."""
    if which == 0:
        var a: List[Float32] = [1.0, 0.25, 0.0, 0.1, 0.25, 3.0, 0.5, 0.1]
        return a^
    if which == 1:
        var b: List[Float32] = [2.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0]
        return b^
    return List[Float32]()


def chain_pairs_case[E: Exec & Movable & Deinitable](mut reference: OpsSession[E], mut chain: OpsSession[E], which: Int) raises:
    require(which >= 0 and which < CHAIN_PAIRS_CASES, "unknown chain pairs case")
    var label = "chain pairs case " + String(which)
    var steps = _run(reference, which, False)
    var hand = _by_hand(which)
    if len(hand) > 0:
        same_words(steps.words, hand, label + ": the steps' answer differs from the values by hand")
    comptime if _PAIRS:
        var fused = _run(chain, which, True)
        same_words(fused.words, steps.words, label + ": the chain's answer or a gradient differs from its steps'")
        var fewer_forward = 0
        var fewer_backward = 0
        if which == 2:
            fewer_forward = 1 if _THROUGH else 0
            fewer_backward = 1 if _THROUGH else 0
        else:
            fewer_forward = 2 if _CHAINS else 0
        require(fused.forward == steps.forward - fewer_forward, label + ": the chain's forward made "
                + String(fused.forward) + " launches, expected " + String(steps.forward - fewer_forward)
                + " (its steps make " + String(steps.forward) + ")")
        require(fused.backward == steps.backward - fewer_backward, label + ": the chain's backward made "
                + String(fused.backward) + " launches, expected " + String(steps.backward - fewer_backward)
                + " (its steps make " + String(steps.backward) + ")")
    else:
        # without the pairs' define a chain holds none of these operations: the node is refused by name
        var refused = False
        try:
            _ = _run(chain, which, True)
        except problem:
            refused = True
        require(refused, label + ": a chain of the import family's pairs was taken in a build without their define")


# The host column: each case on its own two host sessions, the cases across host cores. The device column: DeviceExec
# shares sequence_ctx() and its pool, so the cases run one after another (as autograd_chain_fusion's).
def test_chain_pairs() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var reference = OpsSession[HostExec](HostExec(), which == 2)
            var chain = OpsSession[HostExec](HostExec(), which == 2)
            try:
                chain_pairs_case(reference, chain, which)
            except error:
                reference.close()
                chain.close()
                raise error
            reference.close()
            chain.close()
        check_cases("chain_pairs", CHAIN_PAIRS_CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var reference = OpsSession[DeviceExec](DeviceExec(), which == 2)
            var chain = OpsSession[DeviceExec](DeviceExec(), which == 2)
            try:
                chain_pairs_case(reference, chain, which)
            except error:
                reference.close()
                chain.close()
                raise error
            reference.close()
            chain.close()
        check_cases_serial("chain_pairs", CHAIN_PAIRS_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
