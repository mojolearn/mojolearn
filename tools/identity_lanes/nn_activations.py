# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE nn-activations' IDENTITY LANE (2026-11-23): a model composed from the activation layers and the identity
# layer (Sequential.leaky_relu, elu, prelu, mish, identity, hardswish, hardsigmoid), one seeded training step of
# one full unshuffled batch through the tape (sequence.py's `_composed`, resolved when the lane runs), digesting
# the loss, the updated parameters (PReLU's slopes included) and the predictions on the training and held-out
# rows. Executed by tools/identity_break.py in its own namespace like every fragment (see sequence.py's header).


@lane("sequence-composed-activations")
def _(ml, X, yc, yr, Xh=None):
    """Every activation layer in one model over (4, 8) samples: linear(8), leaky_relu(0.1), elu, prelu per
    channel (4), mish, identity, hardswish, linear(8), hardsigmoid, shared prelu, flatten, linear(1)."""
    return _composed(ml, (4, 8), lambda m: m.linear(8).leaky_relu(0.1).elu().prelu(4).mish().identity()
                     .hardswish().linear(8).hardsigmoid().prelu().flatten().linear(1), 6)


_batch_decl("n/a:training-step (one seeded training step of a composed model through the tape; its forward "
            "outputs are train parts, digested whole)", "sequence-composed-activations")


# LANE post090-neural-1 (2026-12-01): the parameter-free activation layers of autograd/nn_extra.mojo (codes 83..94),
# the same one seeded training step. Every layer follows a linear layer whose seeded outputs have both signs, so
# each activation's two sides (and the shrinks' dead zone, hardtanh's and relu6's bounds) are reached.
@lane("sequence-composed-activations-2")
def _(ml, X, yc, yr, Xh=None):
    """Every layer of the family in one model over (4, 8) samples: linear(8), relu6, linear(8), hardtanh(-0.5,
    0.5), selu, linear(8), celu(0.5), softsign, linear(8), tanhshrink, logsigmoid, linear(8), hardshrink(0.1),
    linear(8), softshrink(0.1), threshold(0.05, -0.25), linear(8), softmin along the channels, glu (8 -> 4),
    flatten, linear(1)."""
    return _composed(ml, (4, 8), lambda m: m.linear(8).relu6().linear(8).hardtanh(-0.5, 0.5).selu().linear(8)
                     .celu(0.5).softsign().linear(8).tanhshrink().logsigmoid().linear(8).hardshrink(0.1)
                     .linear(8).softshrink(0.1).threshold(0.05, -0.25).linear(8).softmin(1).glu()
                     .flatten().linear(1), 6)


_batch_decl("n/a:training-step (one seeded training step of a composed model through the tape; its forward "
            "outputs are train parts, digested whole)", "sequence-composed-activations-2")
