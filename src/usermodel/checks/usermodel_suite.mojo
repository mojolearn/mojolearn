# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of the user-model language (lane nf-usermodels, 2026-12-01). Suite bodies only (`run_checks`);
the TestSuite entry is usermodel/checks/usermodel_check.mojo. No external oracle: closed forms worked here.

    the Gaussian      -1/2 |x - m|^2 at x = (1, 2), m = (0.5, -1): -4.625, gradient (-0.5, -3), every word exact
    broadcasting      sum(sum(A * x, axis=1)) with A (2, 3) and x (3,): 26.5, gradient the column sums (5, 7, 9)
    matmul            the Bernoulli log likelihood sum(y z - softplus(z)), z = X w (X 3 x 2, w reshaped to (2, 1)),
                      against the float64 closed form and its gradient X'(y - sigmoid(z))
    the mean          mean(exp(t) over a (1, 4) row) times 1 / 4 exactly; gradient exp(t_j) / 4
    the fold          sum(x) of one to nine words, bit for bit the stated fold (word k to partial k mod 4, then
                      (p0 + p1) + (p2 + p3)), on words whose sum shows a word in another partial
    the fold of a     the same words as the terms of a matrix product (X a row, w ones), against the partial chosen by
    product           each term's index, the form before the partials took turns; 5, 6 and 9 terms by hand
    the numbers      0.1, 0.7 and a mean's 1/3 are float64's in the plan of a 64-bit evaluation, and the float32 plan is
                      the same with and without them
    the same words    two evaluations of one plan give the same bits (the scratch is rewritten, not accumulated)
    slices            a slice, a slice with a step, a concatenation along either axis and a padding: values and gradients by hand;
                      the stages of a slice across two threads' words, and of one that begins before a stage and ends in it; the
                      adjoint form of a rotation; the point plan of slices
    refusals          an operation outside the language, a three-dimensional input, five inputs, two outputs
"""
from std.math import exp, log
from std.memory import bitcast
from checks.native_tests.testsuite_cases import require
from autograd.program_literals import ProgramLiterals
from usermodel.arith import ufp
from usermodel.lower import UmRecord, um_derived_record, um_lower_record, um_lower_record_wide, um_plan_header, um_widen_plan
from usermodel.eval import um_outputs, um_value, um_value_grad, um_scratch_words
from usermodel.point import um_point_forward, um_point_load, um_point_plan, um_point_tangent
from usermodel.stages import um_stages
from usermodel.words import UH_CONST, UH_INST, UI_F, UI_WORDS


struct Rec(Movable):
    """A program record being written (autograd/program.mojo `program_words`, version 1)."""
    var xi: List[Int64]
    var xf: List[Float32]

    def __init__(out self):
        self.xi = List[Int64]()
        self.xf = List[Float32]()
        self.xi.append(Int64(1))

    def put(mut self, v: Int):
        self.xi.append(Int64(v))

    def shape1(mut self, n: Int):
        self.put(1)
        self.put(n)

    def shape2(mut self, r: Int, c: Int):
        self.put(2)
        self.put(r)
        self.put(c)

    def node(mut self, code: Int, refs: List[Int], ints: List[Int], fs: List[Float32]):
        self.put(code)
        self.put(len(refs))
        for k in range(len(refs)):
            self.put(refs[k])
        self.put(len(ints))
        for k in range(len(ints)):
            self.put(ints[k])
        self.put(len(fs))
        for k in range(len(fs)):
            self.xf.append(fs[k])


def _near(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def gauss_record() -> Rec:
    """inputs [x (2,)], parameters [m (2,)]: -1/2 sum((x - m)^2)."""
    var r = Rec()
    r.put(1)
    r.shape1(2)
    r.put(1)
    r.shape1(2)
    r.put(4)
    var none = List[Int]()
    var nf = List[Float32]()
    var a0: List[Int] = [0, -1]
    r.node(3, a0, none, nf)              # node 0 (ref 1): sub(x, m)
    var a1: List[Int] = [1, 1]
    r.node(4, a1, none, nf)              # node 1 (ref 2): mul
    var a2: List[Int] = [2]
    var ax: List[Int] = [-1]
    r.node(15, a2, ax, nf)               # node 2 (ref 3): sum, every element
    var a3: List[Int] = [3]
    var half: List[Float32] = [-0.5]
    r.node(12, a3, none, half)           # node 3 (ref 4): scale -0.5
    r.put(1)
    r.put(4)
    r.shape2(1, 1)
    return r^


def check_gauss() raises:
    var r = gauss_record()
    var m: List[Float32] = [0.5, -1.0]
    var plan = um_lower_record(r.xi, r.xf, m, "gauss")
    var scr = List[Float32](length=um_scratch_words(ufp(Int(plan.unsafe_ptr()))), fill=Float32(0.0))
    var x: List[Float32] = [1.0, 2.0]
    var g = List[Float32](length=2, fill=Float32(0.0))
    var v = um_value_grad(ufp(Int(plan.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(x.unsafe_ptr())),
                          ufp(Int(g.unsafe_ptr())))
    require(v == Float32(-4.625), "gauss: value " + String(v))
    require(g[0] == Float32(-0.5) and g[1] == Float32(-3.0), "gauss: gradient " + String(g[0]) + ", " + String(g[1]))
    var v2 = um_value(ufp(Int(plan.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(x.unsafe_ptr())))
    _ = plan^
    _ = scr^
    _ = x^
    require(bitcast[DType.uint32](v2) == bitcast[DType.uint32](v), "gauss: the value alone gives the same word")


def check_broadcast() raises:
    var r = Rec()
    r.put(1)
    r.shape1(3)
    r.put(1)
    r.shape2(2, 3)
    r.put(3)
    var none = List[Int]()
    var nf = List[Float32]()
    var a0: List[Int] = [-1, 0]
    r.node(4, a0, none, nf)              # node 0 (ref 1): A * x, x read as a row
    var a1: List[Int] = [1]
    var rows: List[Int] = [1]
    r.node(15, a1, rows, nf)             # node 1 (ref 2): the rows' sums (2, 1)
    var a2: List[Int] = [2]
    var every: List[Int] = [-1]
    r.node(35, a2, every, nf)            # node 2 (ref 3): sum_n over every element
    r.put(1)
    r.put(3)
    r.shape1(1)
    var A: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var plan = um_lower_record(r.xi, r.xf, A, "broadcast")
    var scr = List[Float32](length=um_scratch_words(ufp(Int(plan.unsafe_ptr()))), fill=Float32(0.0))
    var x: List[Float32] = [1.0, 0.5, 2.0]
    var g = List[Float32](length=3, fill=Float32(0.0))
    var v = um_value_grad(ufp(Int(plan.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(x.unsafe_ptr())),
                          ufp(Int(g.unsafe_ptr())))
    _ = plan^
    _ = scr^
    _ = x^
    require(v == Float32(26.5), "broadcast: value " + String(v))
    require(g[0] == Float32(5.0) and g[1] == Float32(7.0) and g[2] == Float32(9.0), "broadcast: gradient")


def logistic_record() -> Rec:
    """inputs [w (2,)], parameters [X (3, 2), y (3, 1)]: sum(y z - softplus(z)), z = X reshape(w, (2, 1))."""
    var r = Rec()
    r.put(1)
    r.shape1(2)
    r.put(2)
    r.shape2(3, 2)
    r.shape2(3, 1)
    r.put(6)
    var none = List[Int]()
    var nf = List[Float32]()
    var a0: List[Int] = [0]
    var col: List[Int] = [2, 1]
    r.node(14, a0, col, nf)              # node 0 (ref 1): reshape to (2, 1)
    var a1: List[Int] = [-1, 1]
    r.node(1, a1, none, nf)              # node 1 (ref 2): z = X w
    var a2: List[Int] = [-2, 2]
    r.node(4, a2, none, nf)              # node 2 (ref 3): y z
    var a3: List[Int] = [2]
    r.node(50, a3, none, nf)             # node 3 (ref 4): softplus(z)
    var a4: List[Int] = [3, 4]
    r.node(3, a4, none, nf)              # node 4 (ref 5): y z - softplus(z)
    var a5: List[Int] = [5]
    var every: List[Int] = [-1]
    r.node(15, a5, every, nf)            # node 5 (ref 6): the sum
    r.put(1)
    r.put(6)
    r.shape2(1, 1)
    return r^


def check_matmul() raises:
    var r = logistic_record()
    var data: List[Float32] = [1.0, 0.5, -1.0, 2.0, 0.25, -0.75, 1.0, 0.0, 1.0]  # X (3 x 2), then y (3)
    var plan = um_lower_record(r.xi, r.xf, data, "logistic")
    var scr = List[Float32](length=um_scratch_words(ufp(Int(plan.unsafe_ptr()))), fill=Float32(0.0))
    var w: List[Float32] = [0.3, -0.7]
    var g = List[Float32](length=2, fill=Float32(0.0))
    var v = um_value_grad(ufp(Int(plan.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(w.unsafe_ptr())),
                          ufp(Int(g.unsafe_ptr())))
    var ll = 0.0
    var g0 = 0.0
    var g1 = 0.0
    for i in range(3):
        var z = Float64(data[2 * i]) * 0.3 + Float64(data[2 * i + 1]) * -0.7
        var y = Float64(data[6 + i])
        ll += y * z - log(1.0 + exp(z))
        var resid = y - 1.0 / (1.0 + exp(-z))
        g0 += resid * Float64(data[2 * i])
        g1 += resid * Float64(data[2 * i + 1])
    require(_near(Float64(v), ll, 1e-5), "logistic: value " + String(v) + " vs " + String(ll))
    require(_near(Float64(g[0]), g0, 1e-5) and _near(Float64(g[1]), g1, 1e-5), "logistic: gradient")
    var g2 = List[Float32](length=2, fill=Float32(0.0))
    var v2 = um_value_grad(ufp(Int(plan.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(w.unsafe_ptr())),
                           ufp(Int(g2.unsafe_ptr())))
    _ = plan^
    _ = scr^
    _ = w^
    require(bitcast[DType.uint32](v2) == bitcast[DType.uint32](v) and bitcast[DType.uint32](g2[0])
            == bitcast[DType.uint32](g[0]) and bitcast[DType.uint32](g2[1]) == bitcast[DType.uint32](g[1]),
            "logistic: a second evaluation gives the same words")


def check_mean() raises:
    var r = Rec()
    r.put(1)
    r.shape2(1, 4)
    r.put(0)
    r.put(2)
    var none = List[Int]()
    var nf = List[Float32]()
    var a0: List[Int] = [0]
    r.node(9, a0, none, nf)              # node 0 (ref 1): exp
    var a1: List[Int] = [1]
    var every: List[Int] = [-1]
    r.node(16, a1, every, nf)            # node 1 (ref 2): mean
    r.put(1)
    r.put(2)
    r.shape2(1, 1)
    var empty = List[Float32]()
    var plan = um_lower_record(r.xi, r.xf, empty, "mean")
    var scr = List[Float32](length=um_scratch_words(ufp(Int(plan.unsafe_ptr()))), fill=Float32(0.0))
    var t: List[Float32] = [0.0, 0.0, 0.0, 0.0]
    var g = List[Float32](length=4, fill=Float32(0.0))
    var v = um_value_grad(ufp(Int(plan.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(t.unsafe_ptr())),
                          ufp(Int(g.unsafe_ptr())))
    _ = plan^
    _ = scr^
    _ = t^
    require(v == Float32(1.0), "mean: exp(0) averaged is 1, got " + String(v))
    for j in range(4):
        require(g[j] == Float32(0.25), "mean: gradient word " + String(j))


def check_fold_order() raises:
    """sum(x) over n = 1 .. 9 words, each against the stated fold worked here word by word (lane w1382: usermodel/eval.mojo
    `_reduce_one`'s partials take turns): word k goes to partial k mod 4, and the four are joined (p0 + p1) + (p2 + p3).
    The words are chosen so that a word added to another partial, or two partials in each other's place at the fold,
    gives another float32 sum: 1e8 and -1e8 cancel only as the first pair, and a 1 or a 0.25 beside 1e8 is lost."""
    var words: List[Float32] = [100000000.0, -100000000.0, 1.0, 1.0, 16.0, 16.0, 0.25, 0.25, 16.0]
    var nf = List[Float32]()
    var empty = List[Float32]()
    for n in range(1, 10):  # small-loop(nine sums of one to nine words)
        var r = Rec()
        r.put(1)
        r.shape1(n)
        r.put(0)
        r.put(1)
        var a0: List[Int] = [0]
        var every: List[Int] = [-1]
        r.node(15, a0, every, nf)            # node 0 (ref 1): sum, every element
        r.put(1)
        r.put(1)
        r.shape2(1, 1)
        var plan = um_lower_record(r.xi, r.xf, empty, "fold")
        var scr = List[Float32](length=um_scratch_words(ufp(Int(plan.unsafe_ptr()))), fill=Float32(0.0))
        var x = List[Float32](capacity=n)
        for k in range(n):  # small-loop(the sum's words)
            x.append(words[k])
        var v = um_value(ufp(Int(plan.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(x.unsafe_ptr())))
        _ = plan^
        _ = scr^
        _ = x^
        var p = List[Float32](length=4, fill=Float32(0.0))
        for k in range(n):  # small-loop(the sum's words, each to its partial)
            p[k % 4] = p[k % 4] + words[k]
        var stated = (p[0] + p[1]) + (p[2] + p[3])
        require(bitcast[DType.uint32](v) == bitcast[DType.uint32](stated),
                "fold: the sum of " + String(n) + " words is " + String(v) + ", the stated fold gives " + String(stated))


def check_dot_fold_order() raises:
    """The same fold in a matrix product (audit w1389: usermodel/eval.mojo `_dot_one`'s partials take turns as
    `_reduce_one`'s do, and `check_fold_order` reaches the sum alone): z = X w with X a (1, n) row of the words above
    and w a column of n ones, so product k is word k exactly, for n = 1 .. 9; then sum(z) of its one element, which
    adds +0. Each against the fold of the OLD form, worked here word by word: word k added to partial k mod 4, the
    partial chosen by the word's index, then (p0 + p1) + (p2 + p3). By hand, in float32 (1e8's neighbours are 8
    apart): n = 5 gives (1e8 + 16, -1e8, 1, 1) and 16 + 2 = 18, where partials left one place round give 16; n = 6
    gives 32 + 2 = 34 whichever pair is first (an exchange of the two pairs changes no bit: the sum of two numbers
    has no order); n = 9 gives (1e8 + 32, -1e8 + 16, 1.25, 1.25) and 48 + 2.5 = 50.5, left round 48."""
    var words: List[Float32] = [100000000.0, -100000000.0, 1.0, 1.0, 16.0, 16.0, 0.25, 0.25, 16.0]
    var nf = List[Float32]()
    var none = List[Int]()
    for n in range(1, 10):  # small-loop(nine products of one to nine terms)
        var r = Rec()
        r.put(1)
        r.shape1(n)
        r.put(1)
        r.shape2(1, n)
        r.put(3)
        var a0: List[Int] = [0]
        var col: List[Int] = [n, 1]
        r.node(14, a0, col, nf)              # node 0 (ref 1): w reshaped to (n, 1)
        var a1: List[Int] = [-1, 1]
        r.node(1, a1, none, nf)              # node 1 (ref 2): z = X w, (1, 1)
        var a2: List[Int] = [2]
        var every: List[Int] = [-1]
        r.node(15, a2, every, nf)            # node 2 (ref 3): the sum of its one element
        r.put(1)
        r.put(3)
        r.shape2(1, 1)
        var row = List[Float32](capacity=n)
        var w = List[Float32](capacity=n)
        for k in range(n):  # small-loop(the product's terms)
            row.append(words[k])
            w.append(Float32(1.0))
        var plan = um_lower_record(r.xi, r.xf, row, "dot fold")
        var scr = List[Float32](length=um_scratch_words(ufp(Int(plan.unsafe_ptr()))), fill=Float32(0.0))
        var v = um_value(ufp(Int(plan.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(w.unsafe_ptr())))
        _ = plan^
        _ = scr^
        _ = w^
        var p = List[Float32](length=4, fill=Float32(0.0))
        for k in range(n):  # small-loop(the terms, each to the partial its index chooses: the old form)
            var which = k - (k // 4) * 4
            if which == 0:
                p[0] = p[0] + words[k]
            elif which == 1:
                p[1] = p[1] + words[k]
            elif which == 2:
                p[2] = p[2] + words[k]
            else:
                p[3] = p[3] + words[k]
        var stated = ((p[0] + p[1]) + (p[2] + p[3])) + Float32(0.0)
        require(bitcast[DType.uint32](v) == bitcast[DType.uint32](stated),
                "dot fold: the product of " + String(n) + " terms is " + String(v) + ", the stated fold gives "
                + String(stated))
        if n == 5:
            require(stated == Float32(18.0), "dot fold: five terms by hand are 18, the old form gives " + String(stated))
        if n == 6:
            require(stated == Float32(34.0), "dot fold: six terms by hand are 34, the old form gives " + String(stated))
        if n == 9:
            require(stated == Float32(50.5), "dot fold: nine terms by hand are 50.5, the old form gives " + String(stated))


def check_numbers() raises:
    """mean(0.1 x + 0.7) over three values: the plan of a 64-bit evaluation holds the float64 nearest 0.1, 0.7 and 1/3,
    and the float32 plan is the same with and without them."""
    var r = Rec()
    r.put(1)
    r.shape1(3)
    r.put(0)
    r.put(4)
    var none = List[Int]()
    var nf = List[Float32]()
    var a0: List[Int] = [0]
    var tenth: List[Float32] = [0.1]
    r.node(12, a0, none, tenth)          # node 0 (ref 1): scale 0.1
    var three: List[Int] = [3]
    var seven: List[Float32] = [0.7]
    r.node(30, none, three, seven)       # node 1 (ref 2): full((3,), 0.7)
    var a2: List[Int] = [1, 2]
    r.node(2, a2, none, nf)              # node 2 (ref 3): add
    var a3: List[Int] = [3]
    var every: List[Int] = [-1]
    r.node(16, a3, every, nf)            # node 3 (ref 4): mean
    r.put(1)
    r.put(4)
    r.shape2(1, 1)
    var empty = List[Float32]()
    var plain = um_lower_record(r.xi, r.xf, empty, "numbers")
    var literals = ProgramLiterals()
    literals.keep(0, r.xf[0], 0.1)
    literals.keep(1, r.xf[1], 0.7)
    require(len(literals.at) == 2, "numbers: float32 holds neither 0.1 nor 0.7")
    literals.put(r.xi)
    var wide = ProgramLiterals()
    var plan = um_lower_record_wide(r.xi, r.xf, empty, "numbers", ProgramLiterals(), wide)
    require(len(plan) == len(plain), "numbers: the float32 plan's length")
    for e in range(len(plan)):  # small-loop(the plan's words)
        require(bitcast[DType.uint32](plan[e]) == bitcast[DType.uint32](plain[e]), "numbers: float32 word " + String(e))
    var words = um_widen_plan(plan, wide)
    var at = um_plan_header(plan, UH_INST)
    var consts = um_plan_header(plan, UH_CONST)
    require(words[at + UI_F] == bitcast[DType.uint64](Float64(0.1)), "numbers: 0.1 in 64 bits")
    for e in range(3):
        require(words[consts + e] == bitcast[DType.uint64](Float64(0.7)), "numbers: 0.7 in 64 bits, word " + String(e))
    require(words[at + 3 * UI_WORDS + UI_F] == bitcast[DType.uint64](Float64(1.0) / Float64(3.0)),
            "numbers: 1/3 in 64 bits")
    # a number that is not its word's
    r.xi[len(r.xi) - 1] = bitcast[DType.int64](Float64(0.8))
    require(_refused(r.xi, r.xf, empty, "not its float word's"), "refusal: 0.8 behind the word of 0.7")


def check_slices() raises:
    """sum(w p) with p = pad(concat(x[1:4], x[::2]), 1 before, 1 after, 0.5), x = (1, .., 5), w = (1, .., 8): p = (0.5, 2, 3, 4, 1, 3, 5,
    0.5), so the value is 0.5 + 4 + 9 + 16 + 5 + 18 + 35 + 4 = 91.5; x_0 is read at w's 5, x_1 at 2, x_2 at 3 and 6, x_3 at 4, x_4 at 7."""
    var none = List[Int]()
    var nf = List[Float32]()
    var r = Rec()
    r.put(1)
    r.shape1(5)
    r.put(1)
    r.shape1(8)
    r.put(6)
    var of_x: List[Int] = [0]
    var middle: List[Int] = [0, 0, 2, 1, 3, 1]
    r.node(40, of_x, middle, nf)         # node 0 (ref 1): x[1:4], x's own words
    var every_other: List[Int] = [0, 0, 2, 0, 3, 2]
    r.node(40, of_x, every_other, nf)    # node 1 (ref 2): x[::2]
    var both: List[Int] = [1, 2]
    var first_axis: List[Int] = [0]
    r.node(39, both, first_axis, nf)     # node 2 (ref 3): concat
    var of_c: List[Int] = [3]
    var around: List[Int] = [1, 1]
    var half: List[Float32] = [0.5]
    r.node(73, of_c, around, half)       # node 3 (ref 4): pad
    var with_w: List[Int] = [4, -1]
    r.node(4, with_w, none, nf)          # node 4 (ref 5): mul
    var of_m: List[Int] = [5]
    var all: List[Int] = [-1]
    r.node(15, of_m, all, nf)            # node 5 (ref 6): the sum
    r.put(1)
    r.put(6)
    r.shape2(1, 1)
    var w: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    var plan = um_lower_record(r.xi, r.xf, w, "slices")
    var scr = List[Float32](length=um_scratch_words(ufp(Int(plan.unsafe_ptr()))), fill=Float32(0.0))
    var x: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0]
    var g = List[Float32](length=5, fill=Float32(0.0))
    var v = um_value_grad(ufp(Int(plan.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(x.unsafe_ptr())),
                          ufp(Int(g.unsafe_ptr())))
    _ = plan^
    _ = scr^
    _ = x^
    require(v == Float32(91.5), "slices: value " + String(v))
    require(g[0] == Float32(5.0) and g[1] == Float32(2.0) and g[2] == Float32(9.0) and g[3] == Float32(4.0)
            and g[4] == Float32(7.0), "slices: gradient")
    # past the end
    var past = Rec()
    past.put(1)
    past.shape1(5)
    past.put(0)
    past.put(1)
    var too_far: List[Int] = [0, 0, 2, 3, 3, 1]
    past.node(40, of_x, too_far, nf)
    past.put(1)
    past.put(1)
    past.shape1(3)
    require(_refused(past.xi, past.xf, nf, "a slice past the 5 positions"), "refusal: a slice past the end")


def check_columns_joined() raises:
    """sum(M concat(X, X[:, :1], axis=1)) with X = [[1, 2], [3, 4]] and M = [[1, 2, 3], [4, 5, 6]]: 1 + 4 + 3 + 12 + 20 + 18 = 58; the gradient
    [[1 + 3, 2], [4 + 6, 5]]. Joined the wrong way round, the matrix would be [[1, 2, 3], [4, 1, 3]] and the value 50."""
    var none = List[Int]()
    var nf = List[Float32]()
    var r = Rec()
    r.put(1)
    r.shape2(2, 2)
    r.put(1)
    r.shape2(2, 3)
    r.put(4)
    var of_x: List[Int] = [0]
    var column: List[Int] = [1, 0, 2, 0, 1, 1]
    r.node(40, of_x, column, nf)         # node 0 (ref 1): X[:, :1]
    var both: List[Int] = [0, 1]
    var second_axis: List[Int] = [1]
    r.node(39, both, second_axis, nf)    # node 1 (ref 2): concat along the columns
    var with_m: List[Int] = [-1, 2]
    r.node(4, with_m, none, nf)          # node 2 (ref 3): mul
    var of_p: List[Int] = [3]
    var all: List[Int] = [-1]
    r.node(15, of_p, all, nf)            # node 3 (ref 4): the sum
    r.put(1)
    r.put(4)
    r.shape2(1, 1)
    var m: List[Float32] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    var plan = um_lower_record(r.xi, r.xf, m, "columns")
    var scr = List[Float32](length=um_scratch_words(ufp(Int(plan.unsafe_ptr()))), fill=Float32(0.0))
    var x: List[Float32] = [1.0, 2.0, 3.0, 4.0]
    var g = List[Float32](length=4, fill=Float32(0.0))
    var v = um_value_grad(ufp(Int(plan.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(x.unsafe_ptr())),
                          ufp(Int(g.unsafe_ptr())))
    _ = plan^
    _ = scr^
    _ = x^
    require(v == Float32(58.0), "columns: value " + String(v))
    require(g[0] == Float32(4.0) and g[1] == Float32(2.0) and g[2] == Float32(10.0) and g[3] == Float32(5.0),
            "columns: gradient")


def check_slice_stages() raises:
    """2 concat(x, x)[2:6], x of four values, in launches: the two copies are one stage, and the slice reads what two of its threads wrote,
    thread e the words of thread (e + 2) mod 4, so the scaling is a stage of its own."""
    var nf = List[Float32]()
    var r = Rec()
    r.put(1)
    r.shape1(4)
    r.put(0)
    r.put(3)
    var twice: List[Int] = [0, 0]
    var first_axis: List[Int] = [0]
    r.node(39, twice, first_axis, nf)    # node 0 (ref 1): concat
    var of_c: List[Int] = [1]
    var across: List[Int] = [0, 0, 2, 2, 4, 1]
    r.node(40, of_c, across, nf)         # node 1 (ref 2): the slice, no instruction
    var of_s: List[Int] = [2]
    var none = List[Int]()
    var two: List[Float32] = [2.0]
    r.node(12, of_s, none, two)          # node 2 (ref 3): scale
    r.put(1)
    r.put(3)
    r.shape1(4)
    var plan = um_lower_record(r.xi, r.xf, nf, "stages")
    var stages = um_stages[DType.float32](plan, 0)
    require(len(stages) == 2, "stages: " + String(len(stages)) + " of two copies and a slice across them, not 2")
    require(stages[0].count == 2 and stages[1].first == 2 and stages[1].count == 1, "stages: the copies, then the scaling")


def check_slice_before_stage() raises:
    """2 concat(x[:1], x)[0:4], x of four values, the left neighbours of a grid: the slice begins in the copy of x[:1], a stage of one element, and
    ends in the copy of x, whose element e - 1 the scaling's thread e reads. So the scaling waits for that copy: three stages."""
    var nf = List[Float32]()
    var r = Rec()
    r.put(1)
    r.shape1(4)
    r.put(0)
    r.put(4)
    var of_x: List[Int] = [0]
    var first: List[Int] = [0, 0, 2, 0, 1, 1]
    r.node(40, of_x, first, nf)          # node 0 (ref 1): x[:1], no instruction
    var both: List[Int] = [1, 0]
    var first_axis: List[Int] = [0]
    r.node(39, both, first_axis, nf)     # node 1 (ref 2): concat
    var of_c: List[Int] = [2]
    var left: List[Int] = [0, 0, 2, 0, 4, 1]
    r.node(40, of_c, left, nf)           # node 2 (ref 3): the slice, no instruction
    var of_s: List[Int] = [3]
    var none = List[Int]()
    var two: List[Float32] = [2.0]
    r.node(12, of_s, none, two)          # node 3 (ref 4): scale
    r.put(1)
    r.put(4)
    r.shape1(4)
    var plan = um_lower_record(r.xi, r.xf, nf, "stages")
    var stages = um_stages[DType.float32](plan, 0)
    require(len(stages) == 3 and stages[2].first == 2, "stages: " + String(len(stages)) + " of two copies and a slice that ends in the second, not 3")


def check_slice_adjoint() raises:
    """The adjoint form of f(t, y) = concat(y[1:], y[:1]) + 2 concat(y[::2], y[1:2]) at y = (1, 2, 3), a = (10, 20, 30): f = (2, 3, 1) + 2 (1, 3, 2) =
    (4, 9, 5). The first part takes y_0 to f_2, y_1 to f_0 and y_2 to f_1, the second y_0 to f_0, y_2 to f_1 and y_1 to f_2, so (df/dy)^T a =
    (30 + 20, 10 + 60, 20 + 40) = (50, 70, 60), and the form answers f and its negative."""
    var none = List[Int]()
    var nf = List[Float32]()
    var r = Rec()
    r.put(2)
    r.shape1(1)
    r.shape1(3)
    r.put(0)
    r.put(8)
    var of_y: List[Int] = [1]
    var first_axis: List[Int] = [0]
    var s0: List[Int] = [0, 0, 2, 1, 2, 1]
    r.node(40, of_y, s0, nf)             # node 0 (ref 2): y[1:]
    var s1: List[Int] = [0, 0, 2, 0, 1, 1]
    r.node(40, of_y, s1, nf)             # node 1 (ref 3): y[:1]
    var c0: List[Int] = [2, 3]
    r.node(39, c0, first_axis, nf)       # node 2 (ref 4)
    var s2: List[Int] = [0, 0, 2, 0, 2, 2]
    r.node(40, of_y, s2, nf)             # node 3 (ref 5): y[::2]
    var s3: List[Int] = [0, 0, 2, 1, 1, 1]
    r.node(40, of_y, s3, nf)             # node 4 (ref 6): y[1:2]
    var c1: List[Int] = [5, 6]
    r.node(39, c1, first_axis, nf)       # node 5 (ref 7)
    var of_c: List[Int] = [7]
    var two: List[Float32] = [2.0]
    r.node(12, of_c, none, two)          # node 6 (ref 8): scale
    var sums: List[Int] = [4, 8]
    r.node(2, sums, none, nf)            # node 7 (ref 9): add
    r.put(1)
    r.put(9)
    r.shape1(3)
    var record = um_derived_record(UmRecord(r.xi.copy(), r.xf.copy(), List[Float32](), ProgramLiterals(), String("rotation")), String("adjoint"))
    require(len(record.params) == 0, "adjoint: the form holds no matrix")
    var wide = ProgramLiterals()
    var plan = record.lowered(List[Int](), wide)
    var scr = List[Float32](length=um_scratch_words(ufp(Int(plan.unsafe_ptr()))), fill=Float32(0.0))
    var z: List[Float32] = [0.0, 1.0, 2.0, 3.0, 10.0, 20.0, 30.0]  # t, then [y | a]
    var y = List[Float32](length=6, fill=Float32(0.0))
    um_outputs(ufp(Int(plan.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(z.unsafe_ptr())), ufp(Int(y.unsafe_ptr())))
    _ = plan^
    _ = scr^
    _ = z^
    var stated: List[Float32] = [4.0, 9.0, 5.0, -50.0, -70.0, -60.0]
    for k in range(6):  # small-loop(the form's answer)
        require(y[k] == stated[k], "adjoint: word " + String(k) + " is " + String(y[k]) + ", not " + String(stated[k]))


def check_slice_points() raises:
    """The point plan (usermodel/point.mojo) of r = concat(x[1:2], x[:1]) @ A + b, x of two values, three residuals: the slices and their
    concatenation are whole values, which a thread has all of. x = (3, 5), A = [[1, 0, 2], [0, 1, 1]], b = (1, 1, 1): (5, 3) @ A = (5, 3, 13), r =
    (6, 4, 14); d r / d x_0 is A's second row. A sum over a concatenation that ends in the residuals has no such plan."""
    var none = List[Int]()
    var nf = List[Float32]()
    var r = Rec()
    r.put(1)
    r.shape1(2)
    r.put(2)
    r.shape2(2, 3)
    r.shape2(1, 3)
    r.put(6)
    var of_x: List[Int] = [0]
    var second: List[Int] = [0, 0, 2, 1, 1, 1]
    r.node(40, of_x, second, nf)         # node 0 (ref 1): x[1:2]
    var first: List[Int] = [0, 0, 2, 0, 1, 1]
    r.node(40, of_x, first, nf)          # node 1 (ref 2): x[:1]
    var both: List[Int] = [1, 2]
    var first_axis: List[Int] = [0]
    r.node(39, both, first_axis, nf)     # node 2 (ref 3)
    var of_c: List[Int] = [3]
    var row: List[Int] = [1, 2]
    r.node(14, of_c, row, nf)            # node 3 (ref 4): a row
    var with_a: List[Int] = [4, -1]
    r.node(1, with_a, none, nf)          # node 4 (ref 5): @ A
    var with_b: List[Int] = [5, -2]
    r.node(2, with_b, none, nf)          # node 5 (ref 6): + b
    r.put(1)
    r.put(6)
    r.shape2(1, 3)
    var data: List[Float32] = [1.0, 0.0, 2.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    var plan = um_lower_record(r.xi, r.xf, data, "points")
    var made = um_point_plan(plan)
    require(made.ok, "points: " + made.why)
    var scratch = made.scratch
    var words = made.take()
    var scr = List[Float32](length=2 * scratch, fill=Float32(0.0))
    var x: List[Float32] = [3.0, 5.0]
    var values: List[Float32] = [6.0, 4.0, 14.0]
    var slopes: List[Float32] = [0.0, 1.0, 1.0]
    for e in range(3):  # small-loop(the residuals)
        um_point_load(ufp(Int(words.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(x.unsafe_ptr())))
        var v = um_point_forward(ufp(Int(words.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), e)
        var d = um_point_tangent(ufp(Int(words.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())), ufp(Int(scr.unsafe_ptr())).unsafe_offset(scratch), e, 0)
        require(v == values[e] and d == slopes[e], "points: residual " + String(e) + " is " + String(v) + " with the slope " + String(d))
    _ = words^
    _ = scr^
    _ = x^
    # r = b + sum(concat(x[:1], b + x[:1])): the sum reads the three residuals' words behind one of the unknowns'
    var q = Rec()
    q.put(1)
    q.shape1(1)
    q.put(1)
    q.shape1(3)
    q.put(4)
    var shifted: List[Int] = [-1, 0]
    var joined: List[Int] = [0, 1]
    q.node(2, shifted, none, nf)         # node 0 (ref 1): b + x, a word a residual
    q.node(39, joined, first_axis, nf)   # node 1 (ref 2): concat(x, b + x): four words
    var of_j: List[Int] = [2]
    var all: List[Int] = [-1]
    q.node(15, of_j, all, nf)            # node 2 (ref 3): the sum
    var last: List[Int] = [-1, 3]
    q.node(2, last, none, nf)            # node 3 (ref 4)
    q.put(1)
    q.put(4)
    q.shape1(3)
    var b: List[Float32] = [1.0, 2.0, 3.0]
    require(not um_point_plan(um_lower_record(q.xi, q.xf, b, "points")).ok, "points: a sum across the residuals has no point plan")


def _refused(xi: List[Int64], xf: List[Float32], params: List[Float32], words: String) -> Bool:
    try:
        _ = um_lower_record(xi, xf, params, "refusal")
    except error:
        return String(error).find(words) >= 0
    return False


def check_refusals() raises:
    var none = List[Int]()
    var nf = List[Float32]()
    var empty = List[Float32]()
    # softmax (17) is not in the language
    var r = Rec()
    r.put(1)
    r.shape1(3)
    r.put(0)
    r.put(1)
    var a0: List[Int] = [0]
    r.node(17, a0, none, nf)
    r.put(1)
    r.put(1)
    r.shape1(3)
    require(_refused(r.xi, r.xf, empty, "not in the user-model language"), "refusal: softmax")
    # a three-dimensional input
    var r3 = Rec()
    r3.put(1)
    r3.put(3)
    r3.put(2)
    r3.put(2)
    r3.put(2)
    require(_refused(r3.xi, r3.xf, empty, "one or two"), "refusal: a three-dimensional input")
    # no input
    var r0 = Rec()
    r0.put(0)
    require(_refused(r0.xi, r0.xf, empty, "at least one input"), "refusal: no input")
    # two outputs
    var r2 = Rec()
    r2.put(1)
    r2.shape1(1)
    r2.put(0)
    r2.put(0)
    r2.put(2)
    require(_refused(r2.xi, r2.xf, empty, "exactly one output"), "refusal: two outputs")


def run_checks() raises:
    check_gauss()
    check_broadcast()
    check_matmul()
    check_mean()
    check_fold_order()
    check_dot_fold_order()
    check_numbers()
    check_slices()
    check_columns_joined()
    check_slice_stages()
    check_slice_before_stage()
    check_slice_adjoint()
    check_slice_points()
    check_refusals()
    print("usermodel language: all checks passed")
