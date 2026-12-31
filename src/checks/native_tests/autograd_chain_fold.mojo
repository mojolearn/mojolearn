# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A chain of elementwise steps that ends in a sum or a mean: the reduction's own launches compute the chain's words,
THE SAME WORD as the chain followed by the reduction (lane w1199; ~/mojolearn-evidence/w1199/proofs.md section 6;
autograd/chain_ops.mojo A CHAIN INTO A REDUCTION).

The experiment is a build define, default off (AGENTS.md "Experiments"); it needs the chain's own:
  -D MOJOLEARN_GRAPH_CHAIN_FUSION=1 -D MOJOLEARN_GRAPH_CHAIN_FOLD=1
A verify lane cannot ask for a build define, so the check is here, compiled with or without them:
`tools/ops/native_testsuite.sh one <column> -D MOJOLEARN_GRAPH_CHAIN_FUSION=1 -D MOJOLEARN_GRAPH_CHAIN_FOLD=1
autograd_chain_fold`. It holds in EVERY build and says which it is.

Each case is run twice, in two sessions: its operations ONE BY ONE (the unfused reference), and as ONE chain node whose
last step is the reduction (operation 315, as the graph passes write it). Every build: the answer is the reference's,
word for word, and cases 0, 1, 3 and 4 are held to values by hand. The launches the node saves against the reference
are stated as differences (the fold's tree is on both sides).

x is (10, 20), x[i] = i - 100 (i = 20 r + c). The chain of cases 0, 1, 2 and 4: relu(2 x + o), o the one number -1:
word i is 2 i - 201 where that is positive (i >= 101), else 0.
  0  its sum over every word (the rank-N sum, default keepdims, no axis): 200 terms, four leaves and the last level.
     BY HAND: the odd numbers 1, 3, .., 197 (i = 101 .. 199): 99 of them, 99 squared = 9801; every partial sum is a
     whole number below 2^24, so the fold's order cannot round. Launches: the reference's three steps and the fold's two
     are 5; the chain's fold is 2 (its leaves compute the words): 3 fewer with both defines; with the chain's define
     alone the chain is one launch and the tape reduces it: 2 fewer.
  1  its sum down the rows (sum with axis 0): a (1, 20) answer, one leaf of 10 terms a column. BY HAND, column c: rows 6
     to 9 give 40 r + 2 c - 201 (always positive): 1200 + 8 c - 804; row 5 gives 2 c - 1 where c >= 1; rows 0 to 4
     nothing: 396 for c = 0, 395 + 10 c otherwise (they add up to 9801). Launches as case 0 (the fold is one launch).
  2  its mean along the columns (mean with axis 1): a (10, 1) answer, one leaf of 20 terms a row, the factor 1 / 20 of
     `identical_div`. Held to the reference's words. Launches as case 1.
  3  sum(0.25 (4 (0.5 (2 x)))): four steps that carry a float each, so no float slot is free for the fold's factor:
     the chain is one launch and the tape reduces it, in a build with the chain's define (the fold's is not asked).
     BY HAND: each word is x[i] exactly; the sum of i - 100 over 200 words is 19900 - 20000 = -100. 3 launches fewer.
  4  case 0's node on a RECORDING session with x trained (the node carries the mark of a training step): a gradient
     flows, so the chain is recorded (with the backward's define) and the tape's own sum reduces it; then one backward.
     BY HAND: the sum 9801; ds/dx = 2 where 2 i - 201 > 0, else 0. 2 forward launches fewer with the chain's and the
     backward's defines, none otherwise.
"""
from autograd.chain_rule import CHAIN_KERNEL, CHAIN_BACKWARD  # lane w1251
from autograd.chain_api import CHAIN_FOLD  # lane w1251
from autograd.ops_api import OpsSession
from sequence.exec_trait import Exec
from checks.native_tests.ops_higher_common import tensor, op1, op2, scale, total, values, gradient, same_words
from checks.native_tests.core_ops_common import dims2, opi
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, check_cases_serial, require


comptime CHAIN_FOLD_CASES = 5
# Lane w1251: the chain, its reduction and its backward are the DEFAULT now where the build holds the chain's kernels;
# the flags are the product's own switches (autograd/chain_rule.mojo CHAIN_KERNEL, CHAIN_BACKWARD; autograd/chain_api.mojo
# CHAIN_FOLD), never a raw define. "the chain's define" above and in the report reads "the chain's kernels", "the
# fold's" reads CHAIN_FOLD; a build without the kernels runs the node's steps and saves no launch
comptime _CHAINS = CHAIN_KERNEL
comptime _FOLDS = CHAIN_FOLD
comptime _THROUGH = CHAIN_BACKWARD

comptime _ADD = 2
comptime _RELU = 6
comptime _SCALE = 12
comptime _SUM = 15
comptime _MEAN = 16
comptime _SUM_N = 35
comptime _CHAIN = 315
comptime _REG = -1
comptime _NONE = -2
comptime _MARK = 16  # autograd/op_declared.mojo CHAIN_THROUGH


@fieldwise_init
struct FoldRun(Movable):
    #: the answer's words, then (case 4) x's gradient words
    var words: List[Float32]
    var forward: Int


def _launches[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises -> Int:
    var counted = s.ex.execution_profile_end()
    var launches = 0
    for k in range(len(counted.calls)):
        launches += counted.calls[k]
    return launches


def _step(mut ints: List[Int], code: Int, a0: Int, a1: Int, floats: Int):
    """An elementwise step's words (autograd/op_declared.mojo THE CHAIN'S WORDS): no recorded integer."""
    ints.append(code)
    ints.append(a0)
    ints.append(a1)
    ints.append(0)
    ints.append(floats)


def _fold(mut ints: List[Int], code: Int, word: Int):
    """The reduction's words: the step before it, one recorded integer (`word`), no float."""
    ints.append(code)
    ints.append(_REG)
    ints.append(_NONE)
    ints.append(1)
    ints.append(word)
    ints.append(0)


def _answer_dims(which: Int) -> List[Int]:
    if which == 1:
        return dims2(1, 20)
    if which == 2:
        return dims2(10, 1)
    return dims2(1, 1)


def _run[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int, fused: Bool) raises -> FoldRun:
    """Case `which`: its operations one by one, or (`fused`) as one chain node that ends in the reduction."""
    var d = dims2(10, 20)
    var xv = List[Float32](length=200, fill=Float32(0))
    for i in range(200):
        xv[i] = Float32(i - 100)
    var x = tensor(s, xv, d, which == 4)
    var ov: List[Float32] = [-1.0]
    var o = tensor(s, ov, dims2(1, 1))
    var operands = List[Int]()
    operands.append(x)
    var ints = List[Int]()
    var fs = List[Float32]()
    var code = _SUM_N
    var word = -1
    if which == 1:
        code = _SUM
        word = 0
    elif which == 2:
        code = _MEAN
        word = 1
    var y = 0
    if which == 3:
        ints.append(5)
        for _ in range(4):
            _step(ints, _SCALE, _REG, _NONE, 1)
        _fold(ints, _SUM_N, -1)
        fs.append(Float32(2.0))
        fs.append(Float32(0.5))
        fs.append(Float32(4.0))
        fs.append(Float32(0.25))
        s.ex.execution_profile_begin()
        if fused:
            y = opi(s, _CHAIN, operands, ints, fs)
        else:
            y = total(s, scale(s, scale(s, scale(s, scale(s, x, 2.0), 0.5), 4.0), 0.25))
    else:
        operands.append(o)
        ints.append(4 + (_MARK if which == 4 else 0))
        _step(ints, _SCALE, _REG, _NONE, 1)
        _step(ints, _ADD, _REG, 1, 0)
        _step(ints, _RELU, _REG, _NONE, 0)
        _fold(ints, code, word)
        fs.append(Float32(2.0))
        s.ex.execution_profile_begin()
        if fused:
            y = opi(s, _CHAIN, operands, ints, fs)
        else:
            var chain = op1(s, _RELU, op2(s, _ADD, scale(s, x, 2.0), o))
            var one: List[Int] = [chain]
            var words: List[Int] = [word]
            y = opi(s, code, one, words, List[Float32]())
    var forward = _launches(s)
    var answer = values(s, y, _answer_dims(which))
    if which == 4:
        s.backward(y, False)
        var dx = gradient(s, x, d)
        for i in range(len(dx)):
            answer.append(dx[i])
    return FoldRun(answer^, forward)


def _by_hand(which: Int) -> List[Float32]:
    """The answers by hand (the file's note); empty for case 2, held to the reference alone."""
    var hand = List[Float32]()
    if which == 0 or which == 4:
        hand.append(Float32(9801.0))
    if which == 1:
        hand.append(Float32(396.0))
        for c in range(1, 20):
            hand.append(Float32(395 + 10 * c))
    if which == 3:
        hand.append(Float32(-100.0))
    if which == 4:
        for i in range(200):
            hand.append(Float32(2.0) if i >= 101 else Float32(0.0))
    return hand^


def _fewer(which: Int) -> Int:
    """The forward launches the node saves against the reference in this build (the file's note)."""
    if which == 3:
        return 3 if _CHAINS else 0
    if which == 4:
        return 2 if _THROUGH else 0
    if _FOLDS:
        return 3
    return 2 if _CHAINS else 0


def chain_fold_case[E: Exec & Movable & Deinitable](mut reference: OpsSession[E], mut chain: OpsSession[E], which: Int) raises:
    require(which >= 0 and which < CHAIN_FOLD_CASES, "unknown chain fold case")
    var label = "chain fold case " + String(which)
    var steps = _run(reference, which, False)
    var fused = _run(chain, which, True)
    same_words(fused.words, steps.words, label + ": the chain's answer differs from its steps'")
    var hand = _by_hand(which)
    if len(hand) > 0:
        same_words(steps.words, hand, label + ": the steps' answer differs from the values by hand")
    var want = steps.forward - _fewer(which)
    require(fused.forward == want, label + ": the chain made " + String(fused.forward) + " launches, expected "
            + String(want) + " (its steps make " + String(steps.forward) + "; built "
            + ("with" if _CHAINS else "without") + " the chain's define, " + ("with" if _FOLDS else "without")
            + " the fold's)")


# The host column: each case on its own two host sessions, the cases across host cores. The device column: DeviceExec
# shares sequence_ctx() and its pool, so the cases run one after another (as autograd_chain_fusion's).
def test_chain_fold() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var reference = OpsSession[HostExec](HostExec(), which == 4)
            var chain = OpsSession[HostExec](HostExec(), which == 4)
            try:
                chain_fold_case(reference, chain, which)
            except error:
                reference.close()
                chain.close()
                raise error
            reference.close()
            chain.close()
        check_cases("chain_fold", CHAIN_FOLD_CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var reference = OpsSession[DeviceExec](DeviceExec(), which == 4)
            var chain = OpsSession[DeviceExec](DeviceExec(), which == 4)
            try:
                chain_fold_case(reference, chain, which)
            except error:
                reference.close()
                chain.close()
                raise error
            reference.close()
            chain.close()
        check_cases_serial("chain_fold", CHAIN_FOLD_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
