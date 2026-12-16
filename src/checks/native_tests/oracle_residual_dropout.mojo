# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`training.residual_dropout` and `training.residual_dropout_backward` against hand-computed relations (lane
oracle-G2c, 2026-12-04). No library ships this layer; its documented contract is residual + dropout(values) with
scale 1 / (1 - p) and the mask drawn at Philox coordinates (seed, stream, offset + flat index), and the backward
regenerates the same mask.

The host column's body (training/residual_dropout_host.mojo `residual_dropout_host`, what the CPU door calls) on
n = 4099 values (a prime: no lane or tile multiple), p 0.3, seed words (0x9E3779B9, 0x7F4A7C15), stream 5, offset 11:
  - backward of ones gives d_values in {0, scale} only, scale = 1 / (1 - p) rounded to float32, and d_residual the
    upstream gradient's words;
  - the keep fraction is 1 - p within 4 binomial standard deviations (a mask that ignored p, or kept with p, fails);
  - forward(values, residual), cell for cell: a kept cell (d_values(ones) = scale) is residual plus the unfused
    float32 product values * scale, a dropped cell is residual;
  - backward(g) is g * scale on the kept cells and 0 elsewhere (the same mask for any gradient);
  - the mask at offset 11 + k equals the mask at offset 11 shifted by k (the coordinate is offset + index);
  - another stream gives another mask; p 0 keeps every cell with scale 1 (forward = residual + values).
Independent configurations run across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_residual_dropout.mojo
"""
# oracle-invariant: mojolearn.training.residual_dropout mojolearn.training.residual_dropout_backward
from std.memory import bitcast
from std.math import sqrt
from checks.numerics import identical_mul
from core.hostptr import f32_ptr
from training.residual_dropout_host import residual_dropout_host
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require

comptime _N = 4099
comptime _SEED_LO = 0x9E3779B9
comptime _SEED_HI = 0x7F4A7C15
comptime _STREAM = 5
comptime _OFFSET = 11
comptime _CASES = 2


def _fill(n: Int, a: Float32, b: Float32) -> List[Float32]:
    """A deterministic non-constant ramp: a + b * ((7 i) mod 97 - 48) / 48."""
    var out = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # driver-loop: over fixture cells (a fill)
        out[i] = a + b * Float32((7 * i) % 97 - 48) / Float32(48)
    return out^


def _forward(values: List[Float32], residual: List[Float32], n: Int, p: Float32, stream: Int,
             offset: Int) raises -> List[Float32]:
    var y = List[Float32](length=n, fill=Float32(-7))
    var yp = f32_ptr(Int(y.unsafe_ptr()))
    _ = residual_dropout_host[False](yp, yp, f32_ptr(Int(values.unsafe_ptr())), f32_ptr(Int(residual.unsafe_ptr())),
                                     n, offset, p, _SEED_LO, _SEED_HI, stream)
    _ = values
    _ = residual
    return y^


def _backward(g: List[Float32], n: Int, p: Float32, stream: Int, offset: Int) raises -> List[List[Float32]]:
    var dv = List[Float32](length=n, fill=Float32(-7))
    var dr = List[Float32](length=n, fill=Float32(-7))
    var gp = f32_ptr(Int(g.unsafe_ptr()))
    _ = residual_dropout_host[True](f32_ptr(Int(dv.unsafe_ptr())), f32_ptr(Int(dr.unsafe_ptr())), gp, gp,
                                    n, offset, p, _SEED_LO, _SEED_HI, stream)
    _ = g
    var out = List[List[Float32]]()
    out.append(dv^)
    out.append(dr^)
    return out^


def _same(a: Float32, b: Float32) -> Bool:
    return bitcast[DType.uint32](a) == bitcast[DType.uint32](b)


def _dropout_case(unit: Int) raises:
    var p = Float32(0.3) if unit == 0 else Float32(0.0)
    var tag = "p " + String(p)
    var scale = Float32(1) / (Float32(1) - p)
    var ones = List[Float32](length=_N, fill=Float32(1))
    var back = _backward(ones, _N, p, _STREAM, _OFFSET)
    var kept = 0
    for i in range(_N):  # driver-loop: over cells
        var d = back[0][i]
        require(_same(d, scale) or _same(d, Float32(0)), tag + ": d_values[" + String(i) + "] = " + String(d)
                + " is neither 0 nor the scale " + String(scale))
        require(_same(back[1][i], Float32(1)), tag + ": d_residual[" + String(i) + "] is not the upstream gradient")
        if _same(d, scale):
            kept += 1
    var mean = Float64(_N) * Float64(1 - p)
    var sd = sqrt(Float64(_N) * Float64(p) * Float64(1 - p))
    require(Float64(kept) >= mean - 4 * sd - 0.5 and Float64(kept) <= mean + 4 * sd + 0.5,
            tag + ": kept " + String(kept) + " of " + String(_N) + ", expected " + String(mean) + " +- 4 x "
            + String(sd))
    if p == Float32(0):
        require(kept == _N, tag + ": p 0 dropped a cell")

    var values = _fill(_N, Float32(0.25), Float32(2))
    var residual = _fill(_N, Float32(-1), Float32(0.5))
    var y = _forward(values, residual, _N, p, _STREAM, _OFFSET)
    var g = _fill(_N, Float32(0.5), Float32(3))
    var bg = _backward(g, _N, p, _STREAM, _OFFSET)
    for i in range(_N):  # driver-loop: over cells
        var keep = _same(back[0][i], scale)
        var want = residual[i] + identical_mul(values[i], scale) if keep else residual[i]
        require(_same(y[i], want), tag + ": forward[" + String(i) + "] = " + String(y[i]) + ", hand value "
                + String(want))
        var dwant = identical_mul(g[i], scale) if keep else Float32(0)
        require(_same(bg[0][i], dwant), tag + ": backward d_values[" + String(i) + "] = " + String(bg[0][i])
                + ", hand value " + String(dwant))
        require(_same(bg[1][i], g[i]), tag + ": backward d_residual[" + String(i) + "] is not the gradient")

    if p > Float32(0):
        var shift = 37
        var shifted = _backward(ones, _N - shift, p, _STREAM, _OFFSET + shift)
        for i in range(_N - shift):  # driver-loop: over cells
            require(_same(shifted[0][i], back[0][i + shift]), tag + ": the mask at offset + " + String(shift)
                    + " is not the mask shifted (cell " + String(i) + ")")
        var other = _backward(ones, _N, p, _STREAM + 1, _OFFSET)
        var differ = 0
        for i in range(_N):  # driver-loop: over cells
            if not _same(other[0][i], back[0][i]):
                differ += 1
        require(differ > 0, tag + ": another stream gave the same mask")
    _ = ones^
    _ = values^
    _ = residual^
    _ = g^


def test_residual_dropout_relations() raises:
    check_cases("residual dropout relations", _CASES, _dropout_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
