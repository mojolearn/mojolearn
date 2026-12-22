# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""mojolearn.nn.init's distributions follow torch.nn.init (lane w682, task I of docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md;
training/nn_init_run.mojo, the gains and fans training/generator_draw_run.mojo).

PyTorch 2.14.1 torch/nn/init.py (read, never run): kaiming_uniform_ draws U(-b, b), b = sqrt(3) gain / sqrt(fan), gain =
calculate_gain(nonlinearity, a), fan = fan_in (size(1) times the receptive field) or fan_out (size(0) times it);
xavier_uniform_ U(-a, a), a = sqrt(3) gain sqrt(2 / (fan_in + fan_out)); kaiming_normal_ N(0, std^2), std = gain / sqrt(fan);
trunc_normal_ values in [a, b]; orthogonal_ a (semi-)orthogonal matrix times gain; sparse_ ceil(sparsity rows) zeros in
every column. The draws are this library's (seeded Philox words, the same on every column), PyTorch's are other numbers
of the same distributions, so the check judges the distributions, with tolerances derived from the sample size:
  - U(-b, b) over n draws: every |w| <= b (the float32 bound the draw is given); the largest |w| >= b (1 - 10 / n) (n
    draws all miss the top 10 / n of the range with probability below e^-10); the mean within 5 standard errors of 0
    (b / sqrt(3 n)); the variance within 5 standard errors of b^2 / 3 (relative standard error sqrt(4 / (5 n)));
  - N(0, s^2) over n draws: the mean within 5 s / sqrt(n) of 0, the variance within 5 s^2 sqrt(2 / n) of s^2;
  - orthogonal_: the Gram matrix of Q's orthonormal side within 8 m k eps32 of the identity (Householder QR's
    orthogonality error is O(m k eps) for an m x k factor; 8 is the margin), times gain^2;
  - sparse_: exactly ceil(sparsity rows) zeros per column (the keys' ranks are a strict order).
Cases (independent, across the host cores on the CPU column; one at a time on a GPU column, which shares one context):
  0 kaiming_uniform_ defaults on (64, 32): b = sqrt(6 / 32);  1 kaiming_uniform_ mode 'fan_out' on (16, 8, 3, 3):
  fan_out 144 (fan_in 72), b = sqrt(6 / 144);  2 xavier_uniform_ gain 2 on (32, 48): a = 2 sqrt(6 / 80);
  3 kaiming_normal_ 'relu' on (128, 64): std sqrt(2 / 64);  4 trunc_normal_ mean 0.5, std 2 on [-1, 1];  5 orthogonal_
  of (3, 2), (2, 3) gain 2 and (16, 8);  6 sparse_ of (10, 7) at sparsity 0.25 (3 zeros a column), 0 and 1;
  7 calculate_gain for every nonlinearity and the fans of three shapes, the fans' refusal of a 1-D tensor;
  8 uniform_ from (seed 0, stream 0): the four words Generator(0).uniform(4) draws (checks/oracle_fixtures/generator/
  Generator.oracle uniform_unit: 3ecc4fd0 3f6169c5 3f3c57ac 3f1b00db), the one stream of both forms.
The arms core/sabotage/w682_init_fan_out_for_fan_in.patch (case 1), w682_init_kaiming_slope_sqrt5.patch (case 0) and
w682_init_gain_dropped.patch (cases 0 and 3) must fail it (tools/identity_lanes/native_faults.checks block w682).
"""
from std.math import sqrt
from std.memory import bitcast
from std.testing import TestSuite
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from training.generator_member import generator_primitive_entry
from training.generator_draw_run import (
    generator_gain, generator_fans, GENERATOR_FAN_IN, GENERATOR_FAN_OUT, GENERATOR_NL_LINEAR, GENERATOR_NL_CONV1D,
    GENERATOR_NL_CONV2D, GENERATOR_NL_CONV3D, GENERATOR_NL_CONV_TRANSPOSE1D, GENERATOR_NL_CONV_TRANSPOSE2D,
    GENERATOR_NL_CONV_TRANSPOSE3D, GENERATOR_NL_SIGMOID, GENERATOR_NL_TANH, GENERATOR_NL_RELU,
    GENERATOR_NL_LEAKY_RELU, GENERATOR_NL_SELU,
)
from training.nn_init_run import (
    NnInitStream, nn_init_uniform, nn_init_kaiming, nn_init_xavier, nn_init_trunc_normal, nn_init_orthogonal,
    nn_init_sparse,
)
from checks.native_tests.testsuite_cases import check_cases, check_cases_serial, require

comptime _CASES = 9
comptime _EPS32 = 1.1920928955078125e-07


def _stream(seed: Int) -> NnInitStream:
    """A fixed stream (seed, stream 0): the check's own, no Generator."""
    return NnInitStream(0, True, UInt64(seed), 0)


def _count(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(the shape's axes)
        n *= dims[k]
    return n


def _uniform_check(what: String, w: List[Float32], b: Float64) raises:
    """U(-b, b) over w (module note); `b` the float32 bound the draw was given."""
    var n = len(w)
    var top = 0.0
    var total = 0.0
    var squares = 0.0
    for k in range(n):  # small-loop(the draws: check data)
        var v = Float64(w[k])
        # one float32 ulp of slack: the check's bound and the body's are the same real number reached by two orders
        # of binary64 operations (sqrt(6 / fan) here, sqrt(3) gain / sqrt(fan) there), each rounded to float32
        require(abs(v) <= b * (1.0 + 2.0 * _EPS32), what + ": |w| = " + String(abs(v)) + " beyond the bound "
            + String(b))
        top = max(top, abs(v))
        total += v
        squares += v * v
    var mean = total / Float64(n)
    var var_ = squares / Float64(n) - mean * mean
    require(top >= b * (1.0 - 10.0 / Float64(n)), what + ": the largest |w| " + String(top) + " is below the bound "
        + String(b) + " by more than 10 / n of it")
    require(abs(mean) <= 5.0 * b / sqrt(3.0 * Float64(n)), what + ": the mean " + String(mean) + " is not 0")
    var want = b * b / 3.0
    require(abs(var_ / want - 1.0) <= 5.0 * sqrt(0.8 / Float64(n)), what + ": the variance " + String(var_)
        + " is not b^2 / 3 = " + String(want))


def _normal_check(what: String, w: List[Float32], s: Float64) raises:
    """N(0, s^2) over w (module note)."""
    var n = len(w)
    var total = 0.0
    var squares = 0.0
    for k in range(n):  # small-loop(the draws: check data)
        var v = Float64(w[k])
        total += v
        squares += v * v
    var mean = total / Float64(n)
    var var_ = squares / Float64(n) - mean * mean
    require(abs(mean) <= 5.0 * s / sqrt(Float64(n)), what + ": the mean " + String(mean) + " is not 0")
    require(abs(var_ - s * s) <= 5.0 * s * s * sqrt(2.0 / Float64(n)), what + ": the variance " + String(var_)
        + " is not " + String(s * s))


def _bound32(b: Float64) -> Float64:
    return Float64(Float32(b))


def _orth_check(what: String, rows: Int, cols: Int, gain: Float64, seed: Int) raises:
    """orthogonal_ of (rows, cols): the Gram matrix of the orthonormal side (columns when rows >= cols, rows
    otherwise) is gain^2 I within 8 m k eps32 gain^2 (module note)."""
    var w = List[Float32](length=rows * cols, fill=Float32(0.0))
    var dims: List[Int] = [rows, cols]
    var rng = _stream(seed)
    nn_init_orthogonal(Int(w.unsafe_ptr()), dims, gain, rng)
    var tall = rows >= cols
    var k = cols if tall else rows
    var m = rows if tall else cols
    var tol = 8.0 * Float64(m) * Float64(k) * _EPS32 * gain * gain
    for i in range(k):  # small-loop(the Gram matrix's rows: check data)
        for j in range(k):  # small-loop(its columns)
            var dot = 0.0
            for t in range(m):  # small-loop(one inner product)
                var x = Float64(w[t * cols + i]) if tall else Float64(w[i * cols + t])
                var y = Float64(w[t * cols + j]) if tall else Float64(w[j * cols + t])
                dot += x * y
            var want = gain * gain if i == j else 0.0
            require(abs(dot - want) <= tol, what + ": Gram[" + String(i) + ", " + String(j) + "] = " + String(dot)
                + ", not " + String(want) + " within " + String(tol))


def _sparse_check(what: String, rows: Int, cols: Int, sparsity: Float64, want: Int, seed: Int) raises:
    var w = List[Float32](length=rows * cols, fill=Float32(1.0))
    var dims: List[Int] = [rows, cols]
    var rng = _stream(seed)
    nn_init_sparse(generator_primitive_entry(), Int(w.unsafe_ptr()), dims, sparsity, 1.0, rng)
    for c in range(cols):  # small-loop(the columns: check data)
        var zeros = 0
        for r in range(rows):  # small-loop(one column)
            if w[r * cols + c] == Float32(0.0):
                zeros += 1
        require(zeros == want, what + ": column " + String(c) + " holds " + String(zeros) + " zeros, not "
            + String(want))


def _case(unit: Int) raises:
    var prim = generator_primitive_entry()
    if unit == 0:
        var dims: List[Int] = [64, 32]
        var w = List[Float32](length=_count(dims), fill=Float32(0.0))
        var rng = _stream(11)
        nn_init_kaiming(prim, Int(w.unsafe_ptr()), dims, True, 0.0, GENERATOR_FAN_IN, GENERATOR_NL_LEAKY_RELU, True,
                        rng)
        _uniform_check("kaiming_uniform_ (64, 32) defaults", w, _bound32(sqrt(6.0 / 32.0)))
    elif unit == 1:
        var dims: List[Int] = [16, 8, 3, 3]
        var w = List[Float32](length=_count(dims), fill=Float32(0.0))
        var rng = _stream(12)
        nn_init_kaiming(prim, Int(w.unsafe_ptr()), dims, True, 0.0, GENERATOR_FAN_OUT, GENERATOR_NL_LEAKY_RELU, True,
                        rng)
        _uniform_check("kaiming_uniform_ (16, 8, 3, 3) fan_out", w, _bound32(sqrt(6.0 / 144.0)))
    elif unit == 2:
        var dims: List[Int] = [32, 48]
        var w = List[Float32](length=_count(dims), fill=Float32(0.0))
        var rng = _stream(13)
        nn_init_xavier(prim, Int(w.unsafe_ptr()), dims, 2.0, True, rng)
        _uniform_check("xavier_uniform_ (32, 48) gain 2", w, _bound32(2.0 * sqrt(6.0 / 80.0)))
    elif unit == 3:
        var dims: List[Int] = [128, 64]
        var w = List[Float32](length=_count(dims), fill=Float32(0.0))
        var rng = _stream(14)
        nn_init_kaiming(prim, Int(w.unsafe_ptr()), dims, True, 0.0, GENERATOR_FAN_IN, GENERATOR_NL_RELU, False, rng)
        _normal_check("kaiming_normal_ (128, 64) relu", w, sqrt(2.0 / 64.0))
    elif unit == 4:
        var w = List[Float32](length=4096, fill=Float32(0.0))
        var rng = _stream(15)
        nn_init_trunc_normal(Int(w.unsafe_ptr()), 4096, 0.5, 2.0, -1.0, 1.0, rng)
        var low = 1.0
        var high = -1.0
        for k in range(len(w)):  # small-loop(the draws: check data)
            var v = Float64(w[k])
            require(v >= -1.0 and v <= 1.0, "trunc_normal_: " + String(v) + " outside [-1, 1]")
            low = min(low, v)
            high = max(high, v)
        require(low <= -0.99 and high >= 0.99, "trunc_normal_: the draws do not reach both ends of [-1, 1] ("
            + String(low) + ", " + String(high) + ")")
    elif unit == 5:
        _orth_check("orthogonal_ (3, 2)", 3, 2, 1.0, 16)
        _orth_check("orthogonal_ (2, 3) gain 2", 2, 3, 2.0, 17)
        _orth_check("orthogonal_ (16, 8)", 16, 8, 1.0, 18)
    elif unit == 6:
        _sparse_check("sparse_ (10, 7) at 0.25", 10, 7, 0.25, 3, 19)
        _sparse_check("sparse_ (10, 7) at 0", 10, 7, 0.0, 0, 20)
        _sparse_check("sparse_ (10, 7) at 1", 10, 7, 1.0, 10, 21)
    elif unit == 7:
        var ones: List[Int] = [GENERATOR_NL_LINEAR, GENERATOR_NL_CONV1D, GENERATOR_NL_CONV2D, GENERATOR_NL_CONV3D,
                               GENERATOR_NL_CONV_TRANSPOSE1D, GENERATOR_NL_CONV_TRANSPOSE2D,
                               GENERATOR_NL_CONV_TRANSPOSE3D, GENERATOR_NL_SIGMOID]
        for k in range(len(ones)):  # small-loop(the gain-1 nonlinearities)
            require(generator_gain(ones[k], False, 0.0) == 1.0, "calculate_gain code " + String(ones[k]) + " is not 1")
        require(generator_gain(GENERATOR_NL_TANH, False, 0.0) == 5.0 / 3.0, "calculate_gain('tanh') is not 5 / 3")
        require(generator_gain(GENERATOR_NL_RELU, False, 0.0) == sqrt(2.0), "calculate_gain('relu') is not sqrt 2")
        require(generator_gain(GENERATOR_NL_SELU, False, 0.0) == 0.75, "calculate_gain('selu') is not 3 / 4")
        require(generator_gain(GENERATOR_NL_LEAKY_RELU, True, 1.0) == 1.0, "calculate_gain('leaky_relu', 1) is not 1")
        require(abs(generator_gain(GENERATOR_NL_LEAKY_RELU, False, 0.0) - 1.4141428569978353) <= 1e-15,
                "calculate_gain('leaky_relu') is not sqrt(2 / 1.0001)")
        var fan_in = 0
        var fan_out = 0
        var a: List[Int] = [3, 5]
        generator_fans(a, fan_in, fan_out)
        require(fan_in == 5 and fan_out == 3, "the fans of (3, 5) are not (5, 3)")
        var b: List[Int] = [4, 2, 3]
        generator_fans(b, fan_in, fan_out)
        require(fan_in == 6 and fan_out == 12, "the fans of (4, 2, 3) are not (6, 12)")
        var c: List[Int] = [16, 8, 3, 3]
        generator_fans(c, fan_in, fan_out)
        require(fan_in == 72 and fan_out == 144, "the fans of (16, 8, 3, 3) are not (72, 144)")
        var refused = False
        try:
            var d: List[Int] = [4]
            generator_fans(d, fan_in, fan_out)
        except e:
            refused = String(e) == ("ValueError: Fan in and fan out can not be computed for tensor with fewer than 2 "
                                    + "dimensions")
        require(refused, "the fans of a 1-D tensor are not refused in torch's words")
    else:
        var w = List[Float32](length=4, fill=Float32(0.0))
        var rng = _stream(0)
        nn_init_uniform(prim, Int(w.unsafe_ptr()), 4, 0.0, 1.0, rng)
        var words: List[UInt32] = [UInt32(0x3ECC4FD0), UInt32(0x3F6169C5), UInt32(0x3F3C57AC), UInt32(0x3F1B00DB)]
        for k in range(4):  # small-loop(the four pinned words)
            require(bitcast[DType.uint32](w[k]) == words[k], "uniform_ from (seed 0, stream 0): word " + String(k)
                + " is not Generator.oracle uniform_unit's")


def test_nn_init_follows_pytorch() raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        check_cases("nn_init_check", _CASES, _case)
    else:
        check_cases_serial("nn_init_check", _CASES, _case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
