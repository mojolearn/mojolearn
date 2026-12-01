# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE cov-neural (sub-lane covn-act, 2026-12-01): the tape's own activation layers (Sequential.relu, sigmoid,
# tanh, softmax), gelu and multiply in one composed model with one seeded training step of one full unshuffled
# batch through the tape (sequence.py's `_composed`, resolved when the lane runs), digesting the loss, the
# updated parameters and the predictions on the training and held-out rows. Each of relu, sigmoid, tanh and
# softmax sits behind an identity layer, so no Linear takes it into its GEMM epilogue (autograd/model.mojo
# _absorbed_activation reads only the layer right after the Linear): the forward runs the tape's own unary and
# row-softmax bodies (autograd/ops.mojo _unary, autograd/row_ops.mojo row_softmax_fwd) and the backward their
# VJPs (_unary_vjp_value, row_softmax_vjp_out), the code the sabotage arms of
# autograd/checks/sabotage/cov_neural_act.tsv fault. Executed by tools/identity_break.py in its own namespace
# like every fragment (see sequence.py's header).


@lane("sequence-composed-cov-act")
def _(ml, X, yc, yr, Xh=None):
    """The tape activations unfused over (4, 8) samples: linear(8), identity, relu, linear(8), identity,
    sigmoid, linear(8), identity, tanh, multiply by the sigmoid output (layer 5), gelu, linear(8), identity,
    softmax along the last axis (8 columns), flatten, linear(1)."""
    return _composed(ml, (4, 8), lambda m: m.linear(8).identity().relu().linear(8).identity().sigmoid()
                     .linear(8).identity().tanh().multiply(5).gelu().linear(8).identity().softmax()
                     .flatten().linear(1), 9)


_batch_decl("n/a:training-step (one seeded training step of a composed model through the tape; its forward "
            "outputs are train parts, digested whole)", "sequence-composed-cov-act")
