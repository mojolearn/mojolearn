# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The `fast` transformations of lane w1195, called directly: their bodies are compiled into this program whatever the
build's defines are (a check program may import a fast-only file). A few dozen words; nothing to split.

  test_wide_fold            autograd/fold_ops_fast.mojo: the terms 1, 2, .. n at stride 3 sum to n (n + 1) / 2, exactly (whole
                            numbers far below 2^24), for every n from 0 to 70 (a leaf is 64), in all three forms; the words
                            between the terms are 4096, so a wrong position shows
  test_marks                autograd/program_optimize_fast.mojo `fast_half_products`: a program whose every node is marked or
                            left for a reason written beside it
  test_size_rule            autograd/program_half_fast.mojo `half_product_takes` at its two edges
  test_half_product         (device) a marked product under the size rule answers nothing, in every build; and, in a `fast`
                            build with -D MOJOLEARN_GRAPH_FAST_PRECISION=1 on NVIDIA, the half product by hand

The fold inside a session, a device's staged leaves included, is autograd_fold_cpu / autograd_fold_gpu in a `fast` build
with -D MOJOLEARN_NEURAL_FAST_FOLD_WIDE=1. Fault arms: autograd/sabotage/w1195_fold_drops_a_sum.patch (test_wide_fold) and
w1195_half_read_by_a_sum.patch (test_marks)."""
from std.testing import TestSuite
from autograd.fold_ops_fast import fold_chain_wide, terms_chain_wide, vjp_chain_wide
from autograd.program import OpsProgram
from autograd.program_half_fast import HALF_PRODUCTS, _half_launches, half_product, half_product_takes
from autograd.program_optimize_fast import fast_half_products
from autograd.tape import Tape
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from sequence.exec_device import DeviceExec
from sequence.ops import Args, FP, ld

comptime _MATMUL = 1
comptime _RELU = 6
comptime _SUM = 15
comptime _LINEAR = 19
comptime _FUNCTION = 310


def _twice(a: Args, i: Int) -> Float32:
    return Float32(2) * ld(a.p0, i)


def _thrice_at(i: Int, a: Args) -> Float32:
    return Float32(3) * ld(a.p0, i)


def test_wide_fold() raises:
    var words = List[Float32](length=2 + 3 * 70, fill=Float32(4096))
    for k in range(70):  # small-loop(the terms)
        words[2 + 3 * k] = Float32(k + 1)
    var a = Args()
    a.p0 = FP(unsafe_from_address=Int(words.unsafe_ptr()))
    for n in range(71):  # small-loop(the lengths: a few additions each)
        var want = Float32(n * (n + 1) // 2)
        var at = " of " + String(n) + " terms"
        var plain = fold_chain_wide(a.p0, 2, 3, n)
        require(plain == want, "the wide fold" + at + " is " + String(plain) + ", expected " + String(want))
        var twice = terms_chain_wide[_twice](a, 2, 3, n)
        require(twice == Float32(2) * want, "the wide fold of computed terms" + at + " is " + String(twice))
        var thrice = vjp_chain_wide[_thrice_at](a, 2, 3, n)
        require(thrice == Float32(3) * want, "the wide fold of a gradient's terms" + at + " is " + String(thrice))
    _ = len(words)


def _node(mut p: OpsProgram, code: Int, args: List[Int], ints: List[Int]):
    p.code.append(code)
    for r in args:
        p.args.append(r)
    for w in ints:
        p.ints.append(w)
    p.end_node()


def test_marks() raises:
    # value 0 is the input; references -1, -2, -3 the parameters w1, w2 and a bias; node k answers value k + 1
    var none = List[Int]()
    var p = OpsProgram()
    p.n_in = 1
    p.params = [101, 102, 103]
    _node(p, _MATMUL, [0, -1], none)          # 0: read by a relu alone: MARKED
    _node(p, _RELU, [1], none)                # 1
    _node(p, _MATMUL, [2, -2], none)          # 2: read by a sum
    _node(p, _LINEAR, [2, -2, -3], [1])       # 3: applies its own relu, an output of the program: MARKED
    _node(p, _LINEAR, [2, -2], [0, 1])        # 4: no activation, read as a factor of node 5: MARKED
    _node(p, _LINEAR, [5, -2], [0])           # 5: no activation, an output of the program
    _node(p, _MATMUL, [2, -2], none)          # 6: read as the bias of node 7
    _node(p, _LINEAR, [2, -2, 7], [4])        # 7: applies a softmax
    _node(p, _SUM, [3], [-1])                 # 8
    _node(p, _MATMUL, [2, -2], none)          # 9: held (a gradient flows through it)
    _node(p, _RELU, [10], none)               # 10
    _node(p, _FUNCTION, [2], none)            # 11
    _node(p, _MATMUL, [12, -2], none)         # 12: its input is a public function's answer
    _node(p, _RELU, [13], none)               # 13
    p.outs = [4, 6, 8, 9, 11, 14]
    var held = List[Bool](length=p.n_values() + 3, fill=False)
    held[10] = True
    var marked = fast_half_products(p, held)
    require(marked == 3, "the pass marks " + String(marked) + " products, expected 3")
    var ints: List[Int] = [16, 1, 0, 16, 0, 1, 16, 0, 4, -1]
    var starts: List[Int] = [0, 1, 1, 1, 4, 7, 8, 8, 9, 10, 10, 10, 10, 10, 10]
    require(len(p.ints) == len(ints), "the marked program holds " + String(len(p.ints)) + " integer words, expected 10")
    for i in range(len(ints)):  # small-loop(ten words)
        require(p.ints[i] == ints[i], "integer word " + String(i) + " is " + String(p.ints[i]))
    require(len(p.i_at) == len(starts), "the marked program holds " + String(len(p.i_at)) + " starts, expected 15")
    for i in range(len(starts)):  # small-loop(fifteen words)
        require(p.i_at[i] == starts[i], "node " + String(i) + "'s integers start at " + String(p.i_at[i]))
    require(fast_half_products(p, held) == 0, "a second pass marks a marked program again")


def test_size_rule() raises:
    # m n = 1536 (m + n) at m = n = 3072; 4096 x 4096 x 128 = 2^31
    require(half_product_takes(3072, 3072, 256), "3072 x 3072 over 256 terms is not taken")
    require(not half_product_takes(3072, 3071, 256), "a product under the edge rule is taken")
    require(half_product_takes(4096, 4096, 128), "2^31 multiply-adds are not taken")
    require(not half_product_takes(4096, 4096, 127), "a product under the work rule is taken")
    require(not half_product_takes(0, 4096, 4096), "an empty product is taken")


def test_half_product() raises:
    comptime if not CPU_COLUMN_BUILD:
        var ex = DeviceExec()
        # BY HAND. 257 has nine significant bits: bfloat16 keeps eight, and of 256 and 258 the even one is 256
        var a: List[Float32] = [1.0, 2.0, 3.0, 257.0, 0.0, 0.0]
        var b: List[Float32] = [1.0, 0.0, 0.0, 1.0, 2.0, 1.0]
        var b_turned: List[Float32] = [1.0, 0.0, 2.0, 0.0, 1.0, 1.0]
        var tape = Tape()
        var x = tape.tensor(ex, a, 2, 3)
        var w = tape.tensor(ex, b, 3, 2)
        var mark: List[Int] = [16]
        var small = half_product(tape, ex, [x, w], _MATMUL, mark)
        require(not small, "a product under the size rule ran in half precision")
        comptime if HALF_PRODUCTS:
            var turned = tape.tensor(ex, b_turned, 2, 3)
            var want: List[Float32] = [7.0, 5.0, 256.0, 0.0]
            for form in range(2):  # small-loop(the weight's two layouts)
                var dst = ex.alloc(4)
                var left = tape.value_of(ex, x)
                var right = tape.value_of(ex, w) if form == 0 else tape.value_of(ex, turned)
                _half_launches(ex, dst, left, right, 2, 2, 3, form == 1)
                var got = List[Float32](length=4, fill=Float32(-1))
                ex.download(FP(unsafe_from_address=Int(got.unsafe_ptr())), dst, 4)
                for i in range(4):  # small-loop(four words)
                    require(got[i] == want[i], "layout " + String(form) + ", word " + String(i) + " of the half product is "
                            + String(got[i]) + ", expected " + String(want[i]))
                ex.free(dst)
        tape.release(ex)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
