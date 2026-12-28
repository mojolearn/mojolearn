# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Adam / AdamW with amsgrad=True (lane w1047a, 2026-12-28): the two host scalars of a step and the element update, one
place for every form of the step (over arrays: training/amsgrad_step.mojo and training/host/amsgrad_host.mojo; bound to a
model: sequence/model_live_amsgrad.mojo and sequence/model_live_host.mojo).

THE UPDATE is torch.optim.Adam's (torch 2.11 torch/optim/adam.py `_single_tensor_adam`): Adam's own statements with
v_max = maximum(v_max, v) under the square root (sequence/opt_torch_body.mojo `torch_amsgrad_step`). One more float32 of
state a parameter value, torch's max_exp_avg_sq.

An `identical` library, on every column, runs `torch_amsgrad_step`; a `fast` one training/adam_amsgrad_fast.mojo's plain
float32 element."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_mul
from sequence.opt_torch_body import OneElement, torch_adam_scalars, torch_amsgrad_step
from training.maximize import maximize_negate


def amsgrad_step_scalars(lr: Float64, beta1: Float64, beta2: Float64, t: Int) -> Tuple[Float32, Float32]:
    """(lr / (1 - beta1^t), sqrt(1 - beta2^t)) of the one-based step t: Adam's own scalars (`torch_adam_scalars`). Once a
    step."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from training.adam_amsgrad_fast import amsgrad_scalars
        return amsgrad_scalars(lr, beta1, beta2, t)
    else:
        var s = torch_adam_scalars(Float32(lr), Float32(beta1), Float32(beta2), t)
        return (s[4], s[5])


@always_inline
def amsgrad_update(
    p: Float32, g: Float32, m: Float32, v: Float32, vmax: Float32, adamw: Bool, maximize: Bool, beta1: Float32,
    beta2: Float32, eps: Float32, weight_decay: Float32, lr: Float32, step_size: Float32, rt_bc2: Float32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """(p', m', v', v_max') of one element."""
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        from training.adam_amsgrad_fast import amsgrad_element
        return amsgrad_element(p, g, m, v, vmax, adamw, maximize, beta1, beta2, eps, weight_decay, lr, step_size, rt_bc2)
    else:
        var r = torch_amsgrad_step(
            OneElement[False](p), OneElement[False](maximize_negate(g) if maximize else g), OneElement[False](m),
            OneElement[False](v), OneElement[False](vmax), adamw, weight_decay,
            ftz(Float32(1.0) - ftz(identical_mul(lr, weight_decay))), beta1, ftz(Float32(1.0) - beta1), beta2,
            ftz(Float32(1.0) - beta2), rt_bc2, eps, step_size)
        return (r[0].v, r[1].v, r[2].v, r[3].v)
