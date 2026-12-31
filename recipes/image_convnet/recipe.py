# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Classify small images with a convolution, a pooling and a linear layer."""
import numpy as np
import mojolearn as ml

rng = np.random.default_rng(0)
labels = rng.integers(0, 2, size=128).astype(np.int64)
images = 0.3 * rng.standard_normal((128, 1, 8, 8)).astype(np.float32)   # (samples, channels, height, width)
images[labels == 0, :, :4, :] += 1.0                                    # class 0: the top half is bright
images[labels == 1, :, 4:, :] += 1.0                                    # class 1: the bottom half

model = (ml.nn.Sequential(input_shape=(1, 8, 8))
         .conv2d(4, 3, padding=1).relu()      # four 3 x 3 filters: (4, 8, 8) an image
         .max_pool2d(2)                       # (4, 4, 4)
         .flatten()
         .linear(2)
         .configure(ml.nn.CrossEntropyLoss(), ml.optim.Adam(lr=0.01)))
model.fit(images[:96], labels[:96], epochs=20, batch_size=16, seed=0)
accuracy = float(np.mean(np.asarray(model.predict(images[96:])) == labels[96:]))

print("test accuracy", round(accuracy, 3))
assert accuracy > 0.9
