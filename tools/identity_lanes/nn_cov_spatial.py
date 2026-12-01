# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE cov-neural (sub-lane covn-spatial, 2026-12-01): the 2-D pads with a gradient. sequence-nnconv-pads puts every
# 2-D pad ahead of the model's first parameter, so no gradient is asked of them and their backward bodies never run
# there. Here a 1x1 conv2d comes first, so each 2-D pad's VJP (reflection and replication: autograd/nn_conv_ops.mojo
# op_nnc_pad_vjp; constant and zero: autograd/import_ops.mojo op_imp_pad_vjp) feeds that convolution's parameters.
# One seeded training step of one full unshuffled batch through the tape (sequence.py's `_composed`, resolved when
# the lane runs), digesting the loss, the updated parameters and the predictions on the training and held-out rows.
# Executed by tools/identity_break.py in its own namespace like every fragment (see sequence.py's header).


@lane("sequence-composed-pads2d-grad")
def _(ml, X, yc, yr, Xh=None):
    """Every 2-D pad behind a parameter over (2, 4, 5) samples: conv2d(2, 1), reflection_pad2d(1),
    replication_pad2d((1, 0, 2, 1)), constant_pad2d(1, 0.5), zero_pad2d((-1, 0, 0, -1)), conv2d(2, 3), flatten,
    linear(1)."""
    return _composed(ml, (2, 4, 5), lambda m: m.conv2d(2, 1).reflection_pad2d(1).replication_pad2d((1, 0, 2, 1))
                     .constant_pad2d(1, 0.5).zero_pad2d((-1, 0, 0, -1)).conv2d(2, 3).flatten().linear(1), 15)


_batch_decl("n/a:training-step (one seeded training step of a composed model through the tape; its forward "
            "outputs are train parts, digested whole)", "sequence-composed-pads2d-grad")
