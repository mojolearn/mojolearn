# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE p090n-blocks' IDENTITY LANES (2026-12-01): the fused blocks as Sequential layer kinds (autograd/nn_block_kinds.mojo,
# codes 95..98) and the tied lm_head, each trained ONE seeded step inside a model (one full unshuffled batch), digesting
# the loss, the updated parameters and the predictions on the training and held-out rows. The block kinds run the
# blocks' own fused kernels through their recorded step-op runs, so these lanes are what proves those kernels trained
# inside a model (docs/plans/BESPOKE_NETS_2026-12-01.md step 4, condition 1). Executed by tools/identity_break.py in its
# own namespace like every fragment (see sequence.py's header); `_composed`, `_ids`, `_h` and `_fit` resolve when the
# lane runs.


@lane("sequence-composed-blocks")
def _(ml, X, yc, yr, Xh=None):
    """A small language model from the block kinds over (8,) token-id samples (vocabulary 32): embedding(32, 32),
    mamba3_block, transformer_block(2 heads, 1 kv head, intermediate 64), rms_norm, lm_head tied to the
    embedding, one seeded AdamW step of token_cross_entropy on 16 rows. Parts: the loss curve, the parameters (the
    tied table's gradient is the sum of its two uses), the logits of the training and held-out rows."""
    ids = (_ids(X, 16, 9) % 32).astype(np.int32)
    x = np.ascontiguousarray(ids[:, :8], dtype=np.float32)
    held = (_ids(X if Xh is None else Xh, 16, 9) % 32).astype(np.int32)
    xh = np.ascontiguousarray(held[:, :8], dtype=np.float32)
    targets = np.ascontiguousarray(ids[:, 1:], dtype=np.int32)
    m = ml.Sequential(numeric_mode="identical", input_shape=(8,))
    m = (m.embedding(32, 32).mamba3_block().transformer_block(2, 64, n_kv_heads=1).rms_norm().lm_head(tie=0)
         .compile(loss="token_cross_entropy", optimizer="adamw", lr=0.01))
    m = m.fit(x, targets, epochs=1, batch_size=16, shuffle=False, seed=0)
    return _fit(dict(lm=_h(np.asarray(m.loss_curve_, dtype=np.float32), np.asarray(m.params_),
                           np.asarray(m.predict(x)), np.asarray(m.predict(xh)))))


@lane("sequence-composed-mamba1-block")
def _(ml, X, yc, yr, Xh=None):
    """A Mamba-1 block layer over (8, 16) samples: mamba1_block, flatten, linear(1), one seeded step."""
    return _composed(ml, (8, 16), lambda m: m.mamba1_block().flatten().linear(1), 0)


@lane("sequence-composed-mamba2-block")
def _(ml, X, yc, yr, Xh=None):
    """A Mamba-2 block layer over (8, 32) samples (d_model 32, the block's smallest), dt clamped to (0.001, 0.1):
    mamba2_block, flatten, linear(1), one seeded step."""
    return _composed(ml, (8, 32), lambda m: m.mamba2_block(dt_limit=(0.001, 0.1)).flatten().linear(1), 0)


_batch_decl("n/a:training-step (one seeded training step of a composed model through the tape; its forward "
            "outputs are train parts, digested whole)", "sequence-composed-blocks", "sequence-composed-mamba1-block",
            "sequence-composed-mamba2-block")
