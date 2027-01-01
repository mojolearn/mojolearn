# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential's seeded initialisation follows PyTorch's modules (lane w640, task S5 of
docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md; autograd/model.mojo `model_init_params`).

PyTorch 2.14.1 (read, never run): nn.Linear.reset_parameters draws the weight with kaiming_uniform_(a=sqrt(5)), which is
U(-b, b) with b = gain sqrt(3 / fan_in), gain = sqrt(2 / (1 + a^2)) = sqrt(1 / 3), so b = 1 / sqrt(fan_in), and the bias
U(-1 / sqrt(fan_in), 1 / sqrt(fan_in)) (torch/nn/modules/linear.py:117-128); _ConvNd.reset_parameters the same with
fan_in = in_channels / groups times the window (conv.py:182-195); nn.Embedding.reset_parameters normal_(weight), N(0, 1)
(sparse.py:167). The draws are ours (seeded Philox words, the same on every column); PyTorch's generator draws other
numbers from the same distributions, so the check judges the distributions:
  - uniform U(-b, b) over n draws: every |w| <= b; the largest |w| >= b (1 - 10 / n) (the chance that n draws all miss
    the top 10 / n of the range is below e^-10); the mean within 5 standard errors of 0 (b / sqrt(3 n)); the variance
    within 5 standard errors of b^2 / 3 (relative standard error sqrt(4 / (5 n)));
  - normal N(0, 1) over n draws: the mean within 5 / sqrt(n) of 0, the variance within 5 sqrt(2 / n) of 1, and some
    |w| > 3 (a uniform of any bound below 3 has none).
Cases (each an independent model, run across the host cores): 0 Linear(64, 256) with bias (b = 1/8; Glorot's
sqrt(6 / 320) = 0.137 exceeds it); 1 conv2d of 32 channels, 3 x 3, over one channel (b = 1/3; Glorot's
sqrt(6 / 297) = 0.142 never reaches its top); 2 conv1d of 8 channels, width 5, groups 2, over 4 channels (fan_in = 2 x 5,
b = 1 / sqrt(10)); 3 an embedding of 512 rows of 32 (N(0, 1); Glorot's uniform has a variance of 0.004). The arms
core/sabotage/w640_init_glorot_linear.patch and w640_init_glorot_embedding.patch restore the old bounds and must fail
cases 0 and 3 (tools/identity_lanes/native_faults.checks block coverage-c-w640).
"""
from std.math import sqrt
from std.testing import TestSuite
from sequence.exec import HostExec
from sequence.ops import FP
from autograd.model import model_init_params
from autograd.model_description import ModelSpec, parse_model
from autograd.model_execution import model_float_words
from autograd.model_blocks import LAYER_EMBEDDING
from checks.native_tests.training_sequential_common import SeqModel, L_LINEAR, L_FLATTEN, L_CONV2D
from checks.native_tests.testsuite_cases import check_cases, require

comptime _L_CONV1D = 15  # autograd/model.mojo LAYER_CONV1D
comptime _CASES = 4


def _init(spec: ModelSpec) raises -> List[Float32]:
    """The model's seeded initial parameters (seed 7) on the host."""
    var ex = HostExec()
    var n = spec.n_params
    var p = ex.alloc(n)
    model_init_params(ex, spec, p, UInt64(7))
    var out = List[Float32](length=n, fill=0)
    ex.sync()
    ex.download(FP(unsafe_from_address=Int(out.unsafe_ptr())), p, n)
    ex.free(p)
    return out^


def _uniform_check(what: String, w: List[Float32], first: Int, n: Int, b: Float64) raises:
    """U(-b, b) over w[first .. first + n] (module note)."""
    var top = 0.0
    var total = 0.0
    var squares = 0.0
    for k in range(first, first + n):  # small-loop(the tensor's draws: check data)
        var v = Float64(w[k])
        require(abs(v) <= b, what + ": |w| = " + String(abs(v)) + " beyond the bound " + String(b))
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


def _normal_check(what: String, w: List[Float32], first: Int, n: Int) raises:
    """N(0, 1) over w[first .. first + n] (module note)."""
    var top = 0.0
    var total = 0.0
    var squares = 0.0
    for k in range(first, first + n):  # small-loop(the tensor's draws: check data)
        var v = Float64(w[k])
        top = max(top, abs(v))
        total += v
        squares += v * v
    var mean = total / Float64(n)
    var var_ = squares / Float64(n) - mean * mean
    require(abs(mean) <= 5.0 / sqrt(Float64(n)), what + ": the mean " + String(mean) + " is not 0")
    require(abs(var_ - 1.0) <= 5.0 * sqrt(2.0 / Float64(n)), what + ": the variance " + String(var_) + " is not 1")
    require(top > 3.0, what + ": no |w| above 3 in " + String(n) + " standard normal draws")


def _case(unit: Int) raises:
    var m = SeqModel()
    if unit == 0:
        # Linear(64, 256) with bias: weight 256 x 64 then bias 256, one bound 1 / sqrt(64)
        m.layer(L_LINEAR, 256, 1)
        var w = _init(m.spec(64))
        _uniform_check("linear weight", w, 0, 256 * 64, 0.125)
        _uniform_check("linear bias", w, 256 * 64, 256, 0.125)
    elif unit == 1:
        # conv2d(32, 3) over (1, 6, 6), bias: fan_in = 1 x 3 x 3
        m.sample = [1, 6, 6]
        m.layer(L_CONV2D, 32, 3, 1, 0, 1, 1)
        m.layer(L_FLATTEN)
        m.layer(L_LINEAR, 1, 1)
        var w = _init(m.spec(36))
        _uniform_check("conv2d weight", w, 0, 32 * 9, 1.0 / 3.0)
        _uniform_check("conv2d bias", w, 32 * 9, 32, 1.0 / 3.0)
    elif unit == 2:
        # conv1d(8, 5, groups=2) over (4, 12), bias: fan_in = (4 / 2) x 5
        m.sample = [4, 12]
        m.layer(_L_CONV1D, 8, 5, 1, 0, 1, 2)
        m.layer(L_FLATTEN)
        m.layer(L_LINEAR, 1, 1)
        var w = _init(m.spec(48))
        _uniform_check("conv1d weight", w, 0, 8 * 2 * 5, 1.0 / sqrt(10.0))
    else:
        # embedding(512, 32) over 4 token ids: N(0, 1)
        m.sample = [4]
        m.layer(LAYER_EMBEDDING, 512, 32)
        m.layer(L_FLATTEN)
        m.layer(L_LINEAR, 1, 1)
        var w = _init(m.spec(4))
        _normal_check("embedding weight", w, 0, 512 * 32)


def test_sequential_init_follows_pytorch() raises:
    check_cases("sequential_init_torch", _CASES, _case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
