# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device kernel of Adam / AdamW with amsgrad=True: one thread a parameter value, the element of
training/amsgrad_scalars.mojo. The step over arrays (training/amsgrad_step.mojo) and a bound optimizer's step
(sequence/model_live_amsgrad.mojo) launch it."""
from max.gpu import block_dim, block_idx, thread_idx
from core.nan_canon import nan_canon_value_f32
from training.amsgrad_scalars import amsgrad_update

comptime AMSGRAD_TPB = 256


def amsgrad_grid_for(n: Int) -> Int:
    """Blocks covering `n` elements (never 0)."""
    return max((n + AMSGRAD_TPB - 1) // AMSGRAD_TPB, 1)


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
    """One thread per element: `amsgrad_update`, every state word written back in place. A parameter that became NaN is the
    one NaN word, as Adam's kernel stores it."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var r = amsgrad_update(
        param.unsafe_load(i), grad.unsafe_load(i), m_state.unsafe_load(i), v_state.unsafe_load(i),
        vmax_state.unsafe_load(i), is_adamw_in != 0, maximize_in != 0, beta1, beta2, eps, weight_decay, lr, step_size,
        bc2_sqrt,
    )
    param.unsafe_store(i, nan_canon_value_f32(r[0]))
    m_state.unsafe_store(i, r[1])
    v_state.unsafe_store(i, r[2])
    vmax_state.unsafe_store(i, r[3])
