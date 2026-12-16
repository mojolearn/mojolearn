# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`fast` transcendentals for the neural kernels on NVIDIA and AMD: the hardware's approximate exp2 and reciprocal
(lane fast-4-neural, 2026-12-03; Andrew 2026-12-03: "make it faster by using ... something else identical can't use";
2026-12-02: no A/B, what is known faster is THE fast path).

`identical` can never use these: `ex2.approx` and `rcp.approx` (NVIDIA) and `v_exp_f32` / `v_rcp_f32` (AMD) are
implementation-defined, differ between vendors and can differ between drivers (docs/NVIDIA_PTX_IDENTITY.md, item 3),
so the identical kernels call the owned portable library (`checks/numerics.mojo` portable_expf). In a `fast` build
the shared seams resolve the VENDOR_MATH row to the stdlib's `exp`, a range-reduced library routine; here exp is ONE
hardware instruction after one multiply:

    fast_exp(x)      NVIDIA  ex2.approx.ftz.f32 (x * log2 e)   AMD  v_exp_f32 (x * log2 e)   else std exp
    fast_rcp(x)      NVIDIA  rcp.approx.ftz.f32 x              AMD  v_rcp_f32 x              else 1 / x
    fast_sigmoid(x)  fast_rcp(1 + fast_exp(-x))

ERROR (the quality argument). ex2.approx.ftz.f32: relative error about 2^-22 (PTX ISA); v_exp_f32: about 1 ULP.
rcp.approx.ftz.f32: about 2^-23 (1 ULP); v_rcp_f32: 1 ULP. The product x * log2 e adds one FP32 rounding, a relative
error of about 2^-24 |x| in the result: under 6e-6 for |x| <= 88 (beyond that exp has over- or underflowed). Every
consumer accumulates in FP32 and feeds a softmax, a decay or a gate whose inputs already carry the TF32 operand
rounding of the fast matrix-unit products (2^-11, measured quality-equal on the board: checks/mode_policy.mojo
PROMOTED 2026-11-20), so the added error is three or more orders of magnitude under what the fast build already
carries and under every estimator's loss tolerance. Subnormal results flush to zero (`.ftz`), as the identical seams
already flush (`ftz`). No NaN for a finite input: exp2 of a large input is +inf, of a very negative one +0, and
1 / (1 + inf) = 0, the sigmoid's limit.

Compiled only inside fast-only bodies (every caller sits behind `FAST_BUILD` / `NEURAL_FAST_NVAMD`); an identical
build never instantiates a function here. A leaf: imports only std and the inline-assembly helper.
"""
from std.math import exp as _std_exp
from std.sys._assembly import inlined_assembly
from std.sys.info import is_amd_gpu, is_nvidia_gpu

comptime FAST_LOG2E = Float32(1.4426950408889634)


@always_inline
def fast_exp2(x: Float32) -> Float32:
    """2^x on the vendor's exp2 unit (module docstring); the stdlib form elsewhere."""
    comptime if is_nvidia_gpu():
        return inlined_assembly[
            "ex2.approx.ftz.f32 $0, $1;", Float32, constraints="=f,f", has_side_effect=False
        ](x)
    elif is_amd_gpu():
        return inlined_assembly[
            "v_exp_f32 $0, $1", Float32, constraints="=v,v", has_side_effect=False
        ](x)
    else:
        return _std_exp(x * Float32(0.6931471805599453))


@always_inline
def fast_exp(x: Float32) -> Float32:
    """e^x = 2^(x log2 e) on the vendor's exp2 unit; the stdlib exp elsewhere."""
    comptime if is_nvidia_gpu() or is_amd_gpu():
        return fast_exp2(x * FAST_LOG2E)
    else:
        return _std_exp(x)


@always_inline
def fast_rcp(x: Float32) -> Float32:
    """1 / x on the vendor's reciprocal unit; the division elsewhere."""
    comptime if is_nvidia_gpu():
        return inlined_assembly[
            "rcp.approx.ftz.f32 $0, $1;", Float32, constraints="=f,f", has_side_effect=False
        ](x)
    elif is_amd_gpu():
        return inlined_assembly[
            "v_rcp_f32 $0, $1", Float32, constraints="=v,v", has_side_effect=False
        ](x)
    else:
        return Float32(1.0) / x


@always_inline
def fast_sigmoid(x: Float32) -> Float32:
    """1 / (1 + e^-x): one exp2 and one reciprocal instruction on NVIDIA and AMD."""
    return fast_rcp(Float32(1.0) + fast_exp(-x))
