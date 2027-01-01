# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A dense layer of 64 inputs and 64 outputs kept as a tensor train of three small cores."""
import numpy as np
import mojolearn as ml

side = 64
place = np.arange(side)
weight = np.cos(0.1 * (place[:, None] - place[None, :])).astype(np.float32)   # a layer that smooths one wave

# a row number is three digits base 4, a column number three more: each core has a digit of both.
# the cosine of a sum of digits needs ranks of 2, by the addition theorem
cores = ml.tensor.tensor_train_matrix(weight.reshape(4, 4, 4, 4, 4, 4), rank=[1, 2, 2, 1])
again = np.asarray(ml.tensor.tt_matrix_to_tensor(cores)).reshape(side, side)

numbers = sum(np.asarray(core).size for core in cores)
inputs = np.sin(0.1 * place).astype(np.float32)
error = float(np.abs(again @ inputs - weight @ inputs).max())
print("numbers kept", numbers, "of", weight.size)
print("largest error of an output", error)
assert numbers == 128                                                         # 16 * 2 + 2 * 16 * 2 + 2 * 16
assert error < 1e-3
