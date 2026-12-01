# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE p090n-bytelm's IDENTITY LANE (2026-12-01): mojolearn.LanguageModel, the decoder language model of
# LanguageModelConfig built as a compiled Sequential (bindings/sequential_language_model_unpack.mojo: embedding,
# transformer_block per layer over the fused Llama block kernels, lm_head, token_cross_entropy + AdamW), started from
# the trainer's registry parameters through the layout map, then ONE seeded train_step, Sequential.evaluate and
# Sequential.next_tokens (ragged lengths) on held-out rows. Executed by tools/identity_break.py in its own namespace
# like every fragment (see sequence.py's header); `_ids`, `_h` and `_fit` resolve when the lane runs.


@lane("sequence-language-model")
def _(ml, X, yc, yr, Xh=None):
    """LanguageModel(LanguageModelConfig(length 8, d_model 16, 2 heads, 1 key/value head, head_dim 8,
    intermediate 32, 1 layer, vocabulary 32)) from a fixed registry vector; one train_step of 16 rows of the
    fixture's token stream; evaluate and next_tokens (lengths 1 .. 8) on 16 held-out rows; and a twin built with
    ignore_index=-100 taking one step with every third target ignored (lanes p090n-bytelm2, p090n-sambafix). Parts:
    the steps' and the held-out loss, both models' parameters after their step, the next tokens and the held-out
    logits."""
    config = ml.LanguageModelConfig(batch=16, length=8, d_model=16, n_heads=2, n_kv=1, head_dim=8, intermediate=32,
                                    n_layers=1, vocab_size=32)
    ids = (_ids(X, 16, 9) % 32).astype(np.int32)
    held = (_ids(X if Xh is None else Xh, 16, 9) % 32).astype(np.int32)
    # the registry vector: a fixed pattern in [-1/16, 1/16] (exact binary fractions), the trainer's input form
    weights = ((np.arange(config.n_total, dtype=np.int64) % 17) - 8).astype(np.float32) * np.float32(0.0078125)
    m = ml.LanguageModel(config, parameters=weights, lr=0.01, numeric_mode="identical")
    loss = m.train_step(ids[:, :8], ids[:, 1:])
    # lanes p090n-bytelm2 / p090n-sambafix: the masked form of the fused head (autograd/lm_head_ignore.mojo, its
    # loss and its VJP) runs only for a model given ignore_index: a twin from the same vector takes one step with
    # every third target ignored (-100)
    masked = ids[:, 1:].copy()
    masked[:, ::3] = -100
    mi = ml.LanguageModel(config, parameters=weights, lr=0.01, numeric_mode="identical", ignore_index=-100)
    masked_loss = mi.train_step(ids[:, :8], masked)
    held_loss = m.evaluate(held[:, :8], held[:, 1:])
    lengths = (np.arange(16, dtype=np.int64) % 8) + 1
    tokens = m.next_tokens(held[:, :8], lengths=lengths)
    return _fit(dict(lm=_h(np.asarray([loss, masked_loss, held_loss], dtype=np.float32), np.asarray(m.params_),
                           np.asarray(mi.params_), np.asarray(tokens, dtype=np.int32),
                           np.asarray(m.predict(held[:, :8])))))


_batch_decl("n/a:training-step (one seeded training step of the language model recipe through the tape; its "
            "evaluation and next tokens are parts, digested whole)", "sequence-language-model")
