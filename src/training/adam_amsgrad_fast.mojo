# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AMSGrad for Adam / AdamW in a `fast` library (lane fast-kernels2,
2026-12-07): the element update of `torch.optim.Adam(amsgrad=True)` /
`torch.optim.AdamW(amsgrad=True)` (torch/optim/adam.py `_single_tensor_adam`),
one thread per element, in plain float32 arithmetic (a `fast` kernel: no
pinned rounding), with the bias corrections formed on the host in float64 as
torch forms them from its Python step count.

    g      = -grad if maximize else grad
    AdamW:   p = p * (1 - lr * weight_decay)
    Adam:    g = g + weight_decay * p            (weight_decay != 0)
    m      = m + (1 - beta1) (g - m)              exp_avg.lerp_(g, 1 - beta1)
    v      = beta2 v + (1 - beta2) g g            exp_avg_sq.mul_(b2).addcmul_
    v_max  = maximum(v_max, v)                    NaN propagates (torch.maximum)
    denom  = sqrt(v_max) / sqrt(1 - beta2^t) + eps
    p      = p - (lr / (1 - beta1^t)) m / denom

The identical library refuses amsgrad (training/optim_member.mojo `_new`,
its old words); nothing here is compiled into an existing route: the
optimizer table's step entry takes this kernel only for a request with
`amsgrad` set (training/amsgrad_step_fast.mojo `amsgrad_public_step`), and a
bound optimizer's step only for a block of that form
(sequence/model_live_amsgrad_fast.mojo)."""

from max.gpu import block_dim, block_idx, thread_idx
from std.math import sqrt

comptime AMSGRAD_TPB = 256


def amsgrad_grid_for(n: Int) -> Int:
    """Blocks covering `n` elements (never 0)."""
    return max((n + AMSGRAD_TPB - 1) // AMSGRAD_TPB, 1)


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


def adam_amsgrad_kernel(
    param: MutPointer[Float32, MutAnyOrigin],
    grad: MutPointer[Float32, MutAnyOrigin],
    m_state: MutPointer[Float32, MutAnyOrigin],
    v_state: MutPointer[Float32, MutAnyOrigin],
    vmax_state: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    is_adamw_in: Int32,
    maximize_in: Int32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    weight_decay: Float32,
    lr: Float32,
    step_size: Float32,
    bc2_sqrt: Float32,
):
    """One thread per element: `amsgrad_element`, every state word written
    back in place."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var r = amsgrad_element(
        param.unsafe_load(i), grad.unsafe_load(i), m_state.unsafe_load(i),
        v_state.unsafe_load(i), vmax_state.unsafe_load(i), is_adamw_in != 0,
        maximize_in != 0, beta1, beta2, eps, weight_decay, lr, step_size,
        bc2_sqrt,
    )
    param.unsafe_store(i, r[0])
    m_state.unsafe_store(i, r[1])
    v_state.unsafe_store(i, r[2])
    vmax_state.unsafe_store(i, r[3])


def amsgrad_scalars(lr: Float64, beta1: Float64, beta2: Float64, t: Int) -> Tuple[Float32, Float32]:
    """(step_size, sqrt(bias_correction2)) of step `t`, in float64 as torch's
    Python step count forms them, then float32 for the kernel."""
    var bc1 = 1.0 - beta1**Float64(t)
    var bc2 = 1.0 - beta2**Float64(t)
    return (Float32(lr / bc1), Float32(sqrt(bc2)))
