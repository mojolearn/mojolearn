# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device kernel of Adam / AdamW with amsgrad=True: one thread a parameter value, the element of
sequence/opt_torch_body.mojo `amsgrad_update`. The step over arrays (training/amsgrad_step.mojo) and a bound optimizer's step
(sequence/model_live_amsgrad.mojo) launch it."""
from max.gpu import block_dim, block_idx, thread_idx
from core.nan_canon import nan_canon_value_f32
from core.step_words import StepWords
from sequence.opt_torch_body import amsgrad_update

comptime _Words = StepWords[DType.float32]  # a word by its place: the raw pointer is touched there alone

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
    decay_mul: Float32,
    c1: Float32,
    c2: Float32,
):
    """One thread per element: `amsgrad_update`, every state word written back in place. A parameter that became NaN is the
    one NaN word, as Adam's kernel stores it. `decay_mul`, `c1`, `c2`: sequence/opt_torch_body.mojo
    `amsgrad_element_scalars`, made once a launch on the host as Adam's kernel is handed its own (a thread formed them
    itself before: three subtractions and a product an element)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var p = _Words(param)
    var m = _Words(m_state)
    var v = _Words(v_state)
    var x = _Words(vmax_state)
    var r = amsgrad_update(
        p.load(i), _Words(grad).load(i), m.load(i), v.load(i), x.load(i), is_adamw_in != 0, maximize_in != 0, beta1, beta2,
        eps, weight_decay, lr, step_size, bc2_sqrt, decay_mul, c1, c2,
    )
    p.store(i, nan_canon_value_f32(r[0]))
    m.store(i, r[1])
    v.store(i, r[2])
    x.store(i, r[3])
