# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE p090n-kinds2's IDENTITY LANE (2026-12-01): MoEBlock's block as the Sequential layer kind `moe` (code 99,
# autograd/nn_moe.mojo), trained ONE seeded step inside a model (one full unshuffled batch), digesting the loss, the
# updated parameters and the predictions on the training and held-out rows. The layer runs MoEBlock's own route,
# hidden and out kernels and its tape backward (autograd/route_ops.mojo MoeRules), so this lane is what proves those
# kernels trained inside a model. Executed by tools/identity_break.py in its own namespace like every fragment (see
# sequence.py's header); `_composed` and `_batch_decl` resolve when the lane runs.


@lane("sequence-composed-moe")
def _(ml, X, yc, yr, Xh=None):
    """A mixture-of-experts layer over (8, 16) samples (every position a token): moe(32, num_experts=4, top_k=2),
    flatten, linear(1), one seeded step."""
    return _composed(ml, (8, 16), lambda m: m.moe(32, num_experts=4, top_k=2).flatten().linear(1), 0)


_batch_decl("n/a:training-step (one seeded training step of a composed model through the tape; its forward "
            "outputs are train parts, digested whole)", "sequence-composed-moe")
