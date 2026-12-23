# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GradScaler's unscale_ OF A GRADIENT WHERE IT LIES (lane w703b: `live_unscale` of sequence/model_live_step.mojo, moved
here unchanged): the one launch of a standalone optimizer's device gradient, over a model's own parameters
(sequence/model_live_device.mojo) and over the caller's arrays (sequence/opt_public.mojo `seq_grads_unscale_on`,
SO_UNSCALE). A leaf, so the optimizer table's unit does not compile the bound step for it. The element body is
autograd/amp_ops.mojo op_amp_unscale, the host scaler's (autograd/amp_scaler.mojo `_unscale_words`)."""
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_FILL
from autograd.amp_ops import OP_AMP_UNSCALE, AMP_CELL_FOUND


def grad_unscale[E: Exec](mut ex: E, G: Int, n: Int, cell: Int, inv: Float32, clear: Bool) raises:
    """The n words at device address G times `inv` (the host's 1 / scale: op_amp_unscale's i1 1), in place, and the flag
    word of the cell (AMP_CELL_WORDS floats) at `cell` set by a non-finite one. With `clear` the flag is cleared first
    (the first of several gradients: the flag is the OR over them, as the host scaler's over its tensors; a caller
    whose cell is freshly zeroed passes False). One launch, two with `clear`; nothing is read back or waited for here."""
    if clear:
        var f = Args()
        f.p0 = FP(unsafe_from_address=cell + 4 * AMP_CELL_FOUND)
        f.f0 = Float32(0.0)
        ex.launch[OP_FILL](f, 1)
    var a = Args()
    a.p0 = FP(unsafe_from_address=G)
    a.p1 = FP(unsafe_from_address=cell)
    a.f0 = inv
    a.i1 = 1
    ex.launch[OP_AMP_UNSCALE](a, n)
