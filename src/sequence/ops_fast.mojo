# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE `fast` BODIES OF THE SEQUENCE LANE'S GEMM REDUCTION AND RECURRENT-CELL MATH (lane fast-neural, 2026-12-02).

Compiled into a build only where it does NOT promise identical bits (`checks/mode_policy.mojo` `FAST_BUILD`, lane
fast-guard-fix: every fast build form, i.e. the shipped `fast` set on NVIDIA, AMD and Apple, built with no numeric
define, and the fast-rows measurement set, whose `GLOBAL_NUMERIC_MODE` is NUMERIC_IDENTICAL because it compiles the
identical kernels with the contract off). `sequence/ops.mojo` reaches these through one
comptime dispatch at the top of `gemm_dot`, `sigm` and `tanh_`; their identical bodies are unchanged and are what every
identical build compiles. THE fast path, by reasoning (Andrew, 2026-12-02: no A/B, no define):

  gemm_dot_fast   acc0 + sum_k a_k b_k folded into FOUR independent FP32 accumulators (term k into k mod 4), then
                  (c0 + c1) + (c2 + c3). The identical body is one dependent fused-multiply-add chain: each term
                  waits out the previous FMA's latency (about 4 cycles), and the recurrent cells (op_cell_fwd_h:
                  G gate folds over K = H; op_cell_bwd_h: K = G H; the scans) run that chain once per time step on
                  the serial critical path of LSTM / GRU / RNN training and inference. Four chains overlap; the loads
                  are the same, staged GEMM_STAGE (16 + 16 floats, the register budget the recurrent bodies were tuned
                  to on AMD) at a time. The same products and the same sum in FP32 in another association: the bits
                  move, the precision class does not (each partial is a K/4-term FP32 sum, as accurate or better).
                  The FMA is the hardware fused form (one rounding), no ftz pin on the accumulators beyond the
                  identical body's flushed loads.
  sigmoid_fast    1 / (1 + exp(-x)), in place of the portable software sigmoid: on NVIDIA and AMD the hardware exp2
                  and reciprocal (core/neural_fast_math.mojo, fast-4-neural), elsewhere the stdlib exp.
  tanh_fast       std.math.tanh, in place of the portable software tanh. Both are the narrowing of the mode policy's
                  VENDOR_MATH row to the recurrent cells' five transcendentals a step (LSTM; GRU three; RNN one).

Same algorithm, same stopping rule, FP32 throughout. Quality to watch on the board (no gate): accuracy / log loss and
r2 of lstm, gru and rnn rows.

Self-contained on purpose: this module imports only leaves (checks.numerics, core.f32_pointer, core.neural_fast_math,
std), never
sequence/ops.mojo, so the dispatch adds no import cycle.
"""
from std.math import fma as _std_fma, sqrt, tanh as _std_tanh
from checks.numerics import ftz
from autograd.neural_fast_math import fast_sigmoid
from core.f32_pointer import FP

#: The staging width of the identical body (sequence/ops.mojo GEMM_STAGE); kept equal so the fast body has the same
#: register footprint as the one the recurrent cells were tuned to.
comptime FAST_GEMM_STAGE = 16


@always_inline
def _ld(p: FP, i: Int) -> Float32:
    return ftz(p.unsafe_load(i))


@always_inline
def _fma(a: Float32, b: Float32, c: Float32) -> Float32:
    return _std_fma(a, b, c)


@always_inline
def gemm_dot_fast(
    pa: FP, abase: Int, sak: Int, pb: FP, bbase: Int, sbk: Int, K: Int, acc0: Float32
) -> Float32:
    """acc0 + sum_k pa[abase + k sak] pb[k sbk + bbase] in four independent FP32 accumulators (module docstring)."""
    var c0 = acc0
    var c1 = Float32(0.0)
    var c2 = Float32(0.0)
    var c3 = Float32(0.0)
    var k = 0
    while k + FAST_GEMM_STAGE <= K:
        var va = SIMD[DType.float32, FAST_GEMM_STAGE]()
        var vb = SIMD[DType.float32, FAST_GEMM_STAGE]()
        comptime for i in range(FAST_GEMM_STAGE):
            va[i] = _ld(pa, abase + (k + i) * sak)
            vb[i] = _ld(pb, (k + i) * sbk + bbase)
        comptime for j in range(FAST_GEMM_STAGE // 4):
            comptime i = j * 4
            c0 = _fma(va[i], vb[i], c0)
            c1 = _fma(va[i + 1], vb[i + 1], c1)
            c2 = _fma(va[i + 2], vb[i + 2], c2)
            c3 = _fma(va[i + 3], vb[i + 3], c3)
        k += FAST_GEMM_STAGE
    while k + 4 <= K:
        c0 = _fma(_ld(pa, abase + k * sak), _ld(pb, k * sbk + bbase), c0)
        c1 = _fma(_ld(pa, abase + (k + 1) * sak), _ld(pb, (k + 1) * sbk + bbase), c1)
        c2 = _fma(_ld(pa, abase + (k + 2) * sak), _ld(pb, (k + 2) * sbk + bbase), c2)
        c3 = _fma(_ld(pa, abase + (k + 3) * sak), _ld(pb, (k + 3) * sbk + bbase), c3)
        k += 4
    while k < K:
        c0 = _fma(_ld(pa, abase + k * sak), _ld(pb, k * sbk + bbase), c0)
        k += 1
    return ftz((c0 + c1) + (c2 + c3))


@always_inline
def sigmoid_fast(x: Float32) -> Float32:
    """The logistic, 1 / (1 + e^-x). On NVIDIA and AMD one exp2 and one reciprocal instruction (`fast_sigmoid`,
    core/neural_fast_math.mojo, lane fast-4-neural 2026-12-03: relative error about 2^-22, gates feed FP32 cell
    states); on Apple and the host the stdlib exp and an IEEE division, as before. e^-x overflows to +inf for
    x < -88.7 and the result is +0.0, the limit; no NaN for a finite x."""
    return ftz(fast_sigmoid(x))


@always_inline
def tanh_fast(x: Float32) -> Float32:
    """std.math.tanh, the stdlib's device path."""
    return ftz(_std_tanh(x))


# AMSGrad for Adam / AdamW: the element update of torch.optim.Adam(amsgrad=True) / AdamW(amsgrad=True) (torch/optim/
# adam.py `_single_tensor_adam`), one thread per element, in plain float32 arithmetic (no pinned rounding), with the bias
# corrections formed on the host in float64 as torch forms them from its Python step count.
#
#     g      = -grad if maximize else grad
#     AdamW:   p = p * (1 - lr * weight_decay)
#     Adam:    g = g + weight_decay * p            (weight_decay != 0)
#     m      = m + (1 - beta1) (g - m)              exp_avg.lerp_(g, 1 - beta1)
#     v      = beta2 v + (1 - beta2) g g            exp_avg_sq.mul_(b2).addcmul_
#     v_max  = maximum(v_max, v)                    NaN propagates (torch.maximum)
#     denom  = sqrt(v_max) / sqrt(1 - beta2^t) + eps
#     p      = p - (lr / (1 - beta1^t)) m / denom
#
# sequence/opt_torch_body.mojo `amsgrad_update` and `amsgrad_step_scalars` take these two in a `fast` library.


@always_inline
def amsgrad_element(
    p_in: Float32,
    g_in: Float32,
    m_in: Float32,
    v_in: Float32,
    vmax_in: Float32,
    is_adamw: Bool,
    maximize: Bool,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    lr: Float32,
    step_size: Float32,
    bc2_sqrt: Float32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """The one body of the element update above: (p, m, v, v_max)."""
    var p = p_in
    var g = g_in
    if maximize:
        g = -g
    if is_adamw:
        p = p * (Float32(1.0) - lr * weight_decay)
    elif weight_decay != Float32(0.0):
        g = g + weight_decay * p
    var m = m_in + (Float32(1.0) - beta1) * (g - m_in)
    var v = v_in * beta2 + (Float32(1.0) - beta2) * g * g
    var vmax = vmax_in
    if v > vmax or v != v:
        vmax = v
    var denom = sqrt(vmax) / bc2_sqrt + eps
    p = p - step_size * (m / denom)
    return (p, m, v, vmax)


def amsgrad_scalars(lr: Float64, beta1: Float64, beta2: Float64, t: Int) -> Tuple[Float32, Float32]:
    """(step_size, sqrt(bias_correction2)) of step `t`, in float64 as torch's
    Python step count forms them, then float32 for the kernel."""
    var bc1 = 1.0 - beta1**Float64(t)
    var bc2 = 1.0 - beta2**Float64(t)
    return (Float32(lr / bc1), Float32(sqrt(bc2)))
