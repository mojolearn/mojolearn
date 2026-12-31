# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Train a one-block transformer language model to continue a counting sequence."""
import numpy as np
import mojolearn as ml

VOCABULARY, STEPS = 10, 8
rng = np.random.default_rng(0)
start = rng.integers(0, VOCABULARY, size=(256, 1))
ids = (start + np.arange(STEPS + 1)) % VOCABULARY            # 7 8 9 0 1 ...
X = ids[:, :STEPS].astype(np.float32)                        # the tokens
targets = ids[:, 1:].astype(np.int64)                        # the token after each

model = (ml.nn.Sequential(input_shape=(STEPS,))
         .embedding(VOCABULARY, 16)
         .transformer_block(2, 32)                           # two heads, a gated MLP of width 32
         .rms_norm()
         .lm_head(tie=0)                                     # the output head shares layer 0's table
         .configure(ml.nn.TokenCrossEntropyLoss(), ml.optim.AdamW(lr=1e-2)))
model.fit(X, targets, epochs=30, batch_size=32, seed=0)

curve = np.asarray(model.loss_curve_)
following = np.asarray(model.next_tokens(X[:20])).ravel()
print("loss", round(float(curve[0]), 3), "->", round(float(curve[-1]), 3), "next tokens", following[:5].tolist())
assert curve[-1] < 0.5
assert np.mean(following == targets[:20, -1]) > 0.9
