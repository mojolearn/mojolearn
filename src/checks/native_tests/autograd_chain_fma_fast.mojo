# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`fast` alone: a multiply and the add after it, inside a chain, as one fused multiply-add (lane w1199;
autograd/chain_ops_fast.mojo; -D MOJOLEARN_GRAPH_FAST_FMA_CHAIN=1 with the chain's define, in a `fast` build).

`fast` needs no identical anything, and a verify lane cannot ask for a build define or a mode: the check is here, and
holds in EVERY build.

THE NUMBERS, by hand. x = w = 1 + 2^-12 (exact in float32). The product is 1 + 2^-11 + 2^-24: one bit past float32's 24,
a tie, rounded to even: 1 + 2^-11. With b = -(1 + 2^-11): the rounded product plus b is 0; the fused multiply-add
rounds once, x w + b = 2^-24 exactly. So the two forms differ in every bit, and each is exact.
  product then sum (two roundings)   0
  x w + b fused                      2^-24
  x w - c fused, c = 1 + 2^-11       2^-24
  c - x w fused                      -2^-24

test_fma_body (every build; the host calls the fast module's own functions on host memory, as a kernel's thread would):
  `chain_fma_mark` marks a multiply followed by an add or a subtract of an operand, and no other pair (a multiply
  followed by a map; an add of the register to itself); `chain_word_fma` then answers the three fused values above,
  and the unmarked chain's word where nothing was marked.
test_fma_chain (every build; the chain node through a session, operation 315):
  an `identical` build: the chain's word is 0 (the pinned product, then the sum): the node's and the steps', equal;
  a `fast` build with the chain's define and the switch: 2^-24, 2^-24, -2^-24 (the one launch is the fast module's);
  any other `fast` build: each word is one of the two (a `fast` product may or may not be contracted by the
  compiler: `fast` promises no bits).
"""
from std.sys.compile import is_defined
from autograd.ops_api import OpsSession
from autograd.ops import ADD, SUBTRACT, MULTIPLY, RELU
from autograd.import_ops import chain_step_word, chain_word, CHAIN_TAPE, CHAIN_PAIR, CHAIN_PAIR_REVERSED, CHAIN_AT_SAME
from autograd.chain_ops_fast import chain_fma_mark, chain_word_fma
from checks.mode_policy import FAST_BUILD
from autograd.chain_rule import CHAIN_KERNEL  # lane w1251
from sequence.exec_trait import Exec
from sequence.ops import Args, FP
from checks.native_tests.ops_higher_common import tensor, values
from checks.native_tests.core_ops_common import dims2, opi
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, check_cases_serial, require


comptime CHAIN_FMA_CASES = 3
#: the one launch of a chain is the fast module's
#: (lane w1251: the default in a `fast` build that holds the chain's kernels, autograd/chain_rule.mojo CHAIN_KERNEL;
#: -D MOJOLEARN_GRAPH_FAST_FMA_CHAIN_OFF=1 ends it: autograd/chain_ops_fast.mojo GRAPH_FAST_FMA_CHAIN reads that define.
#: "with the chain's define and the switch" in the note reads "in a `fast` build that holds the kernels")
comptime _FUSED = (FAST_BUILD and CHAIN_KERNEL and not is_defined["MOJOLEARN_GRAPH_FAST_FMA_CHAIN_OFF"]())

comptime _SUB = 3
comptime _ADD_OP = 2
comptime _MUL_OP = 4
comptime _CHAIN = 315
comptime _REG = -1


def _x() -> Float32:
    return Float32(1.000244140625)  # 1 + 2^-12


def _c() -> Float32:
    return Float32(1.00048828125)  # 1 + 2^-11


def _tiny() -> Float32:
    return Float32(5.9604644775390625e-08)  # 2^-24


def _table(xs: List[Float32], ws: List[Float32], bs: List[Float32], second: Int) -> Args:
    """A chain launch's words for two steps over host memory: multiply(register, p2), then step word `second`."""
    var a = Args()
    a.p1 = FP(unsafe_from_address=Int(xs.unsafe_ptr()))
    a.p2 = FP(unsafe_from_address=Int(ws.unsafe_ptr()))
    a.p3 = FP(unsafe_from_address=Int(bs.unsafe_ptr()))
    a.i0 = 2
    a.i1 = 1
    a.i2 = len(xs)
    a.i3 = chain_step_word(CHAIN_PAIR, MULTIPLY, 2, CHAIN_AT_SAME, 0)
    a.i4 = second
    return a


def test_fma_body() raises:
    var xs: List[Float32] = [_x(), _x()]
    var ws: List[Float32] = [_x(), _x()]
    var minus: List[Float32] = [-_c(), -_c()]
    var plus: List[Float32] = [_c(), _c()]
    # x w + b
    var a = _table(xs, ws, minus, chain_step_word(CHAIN_PAIR, ADD, 3, CHAIN_AT_SAME, 0))
    require(chain_fma_mark(a), "fma body: a multiply followed by an add of an operand was not marked")
    require(chain_word_fma(a, 0) == _tiny() and chain_word_fma(a, 1) == _tiny(),
            "fma body: x w + b is not 2^-24 (got " + String(chain_word_fma(a, 0)) + ")")
    # x w - c
    var s = _table(xs, ws, plus, chain_step_word(CHAIN_PAIR, SUBTRACT, 3, CHAIN_AT_SAME, 0))
    require(chain_fma_mark(s), "fma body: a multiply followed by a subtraction of an operand was not marked")
    require(chain_word_fma(s, 1) == _tiny(), "fma body: x w - c is not 2^-24 (got " + String(chain_word_fma(s, 1)) + ")")
    # c - x w
    var r = _table(xs, ws, plus, chain_step_word(CHAIN_PAIR_REVERSED, SUBTRACT, 3, CHAIN_AT_SAME, 0))
    require(chain_fma_mark(r), "fma body: an operand minus a product was not marked")
    require(chain_word_fma(r, 0) == -_tiny(), "fma body: c - x w is not -2^-24 (got " + String(chain_word_fma(r, 0)) + ")")
    # no pair to fuse: a multiply followed by a map; a product added to itself. The unmarked chain's own word.
    var m = _table(xs, ws, minus, chain_step_word(CHAIN_TAPE, RELU, 0, CHAIN_AT_SAME, 0))
    require(not chain_fma_mark(m), "fma body: a multiply followed by a map was marked")
    require(chain_word_fma(m, 0) == chain_word(m, 0), "fma body: an unmarked chain's word differs from the chain's")
    var twice = _table(xs, ws, minus, chain_step_word(CHAIN_PAIR, ADD, 0, CHAIN_AT_SAME, 0))
    require(not chain_fma_mark(twice), "fma body: a product added to itself was marked")
    _ = len(xs)
    _ = len(ws)
    _ = len(minus)
    _ = len(plus)


def _one_of(got: Float32, first: Float32, second: Float32) -> Bool:
    return got == first or got == second


def run_fma_chain_case[E: Exec & Movable & Deinitable](mut s: OpsSession[E], which: Int) raises:
    """The chain node x w (+ b | - c | c -) through a session (the file's note): case 0 the add, 1 the subtraction,
    2 the operand minus the product."""
    require(which >= 0 and which < CHAIN_FMA_CASES, "unknown fma chain case")
    var label = "fma chain case " + String(which)
    var d = dims2(1, 2)
    var xv: List[Float32] = [_x(), _x()]
    var cv: List[Float32] = [_c(), _c()]
    if which == 0:
        cv[0] = -_c()
        cv[1] = -_c()
    var x = tensor(s, xv, d)
    var w = tensor(s, xv, d)
    var c = tensor(s, cv, d)
    var operands: List[Int] = [x, w, c]
    var ints = List[Int]()
    ints.append(2)
    ints.append(_MUL_OP)
    ints.append(_REG)
    ints.append(1)
    ints.append(0)
    ints.append(0)
    ints.append(_ADD_OP if which == 0 else _SUB)
    if which == 2:
        ints.append(2)
        ints.append(_REG)
    else:
        ints.append(_REG)
        ints.append(2)
    ints.append(0)
    ints.append(0)
    var y = values(s, opi(s, _CHAIN, operands, ints, List[Float32]()), d)
    var fused = -_tiny() if which == 2 else _tiny()
    for i in range(2):
        comptime if _FUSED:
            require(y[i] == fused, label + ": the fused chain's word is " + String(y[i]) + ", expected " + String(fused))
        elif FAST_BUILD:
            require(_one_of(y[i], Float32(0.0), fused), label + ": the word " + String(y[i]) + " is neither form's")
        else:
            require(y[i] == Float32(0.0), label + ": an identical build's chain rounds the product first: expected 0, got "
                    + String(y[i]))


def test_fma_chain() raises:
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var s = OpsSession[HostExec](HostExec(), False)
            try:
                run_fma_chain_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases("fma_chain", CHAIN_FMA_CASES, host_case)
    else:
        def device_case(which: Int) raises:
            var s = OpsSession[DeviceExec](DeviceExec(), False)
            try:
                run_fma_chain_case(s, which)
            except error:
                s.close()
                raise error
            s.close()
        check_cases_serial("fma_chain", CHAIN_FMA_CASES, device_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
