# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The update of a bound Adam / AdamW with amsgrad=True (LIVE_FORM_AMSGRAD) in a GPU library (lane w703c; both modes since
lane w1047a): sequence/model_live_device.mojo `_step_locked` takes it in place of `live_update`. The gradient's intake, the
clip, the unscale, the state's moves and the packing are every bound optimizer's. The CPU column's is
sequence/model_live_host.mojo `_amsgrad_update`.

One launch a parameter group of training/amsgrad_kernel.mojo's kernel, on the model's own parameters, the step's
gradient and the block's three state slots: exp_avg (S1), exp_avg_sq (S2) and max_exp_avg_sq (S3), each of the block's N
floats. Nothing is allocated, read back or waited for here."""
from max.gpu.host import DeviceContext
from sequence.model_live_step import LiveBufs, LiveRequest
from sequence.module_params_words import LS_R_HI, LS_R_KIND, LS_R_LO, LS_R_NEGATE
from sequence.ops import FP, OPT_ADAMW
from sequence.opt_torch_body import amsgrad_element_scalars
from training.amsgrad_kernel import AMSGRAD_TPB, adam_amsgrad_kernel, amsgrad_grid_for


def live_update_amsgrad(ctx: DeviceContext, req: LiveRequest, b: LiveBufs) raises:
    """Every update range (a parameter group), its scalars as training/optim_member.mojo `_live_torch_ranges` puts them:
    lr, beta1, beta2, eps, weight_decay, lr / (1 - beta1^t), sqrt(1 - beta2^t)."""
    for r in range(req.ranges()):  # driver-loop: over the update ranges (one, or one a parameter group)
        var lo = req.range_word(r, LS_R_LO)
        var n = req.range_word(r, LS_R_HI) - lo
        if n <= 0:
            continue
        # the element's three host scalars (1 - lr weight_decay, 1 - beta1, 1 - beta2), once a range a step
        var es = amsgrad_element_scalars(
            req.range_real(r, 0), req.range_real(r, 4), req.range_real(r, 1), req.range_real(r, 2))
        ctx.enqueue_function[adam_amsgrad_kernel](
            FP(unsafe_from_address=b.P + 4 * lo), FP(unsafe_from_address=b.G + 4 * lo),
            FP(unsafe_from_address=b.S1 + 4 * lo), FP(unsafe_from_address=b.S2 + 4 * lo),
            FP(unsafe_from_address=b.S3 + 4 * lo), Int32(n),
            Int32(1 if req.range_word(r, LS_R_KIND) == OPT_ADAMW else 0),
            Int32(1 if req.range_word(r, LS_R_NEGATE) != 0 else 0), req.range_real(r, 1), req.range_real(r, 2),
            req.range_real(r, 3), req.range_real(r, 4), req.range_real(r, 0), req.range_real(r, 5),
            req.range_real(r, 6), es[0], es[1], es[2],
            grid_dim=(amsgrad_grid_for(n), 1, 1), block_dim=(AMSGRAD_TPB, 1, 1),
        )
