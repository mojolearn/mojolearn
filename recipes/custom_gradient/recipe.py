# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Give an operation a gradient of your own: rounding forward, the identity backward (straight-through)."""
import numpy as np
from mojolearn import ops

zeros = np.zeros(2, np.float32)
with ops.Session() as c:
    x = c.tensor(zeros)
    forward = c.capture(inputs=[x], outputs=[c.round(x)])
    incoming = c.tensor(zeros)                                    # the gradient of the output
    backward = c.capture(inputs=[incoming], outputs=[c.scale(incoming, 1.0)])

    with ops.Session(record=True) as s:
        quantize = s.custom_op(forward, backward)
        w = s.tensor(np.array([0.2, 1.7], np.float32), requires_grad=True)
        target = s.tensor(np.array([1.0, 1.0], np.float32))
        (rounded,) = s.custom(quantize, w)                        # one tensor an output: 0 and 2
        s.backward(s.sum(s.square(s.sub(rounded, target))))
        values, gradient = s.numpy(rounded), s.grad(w)

print("rounded", values.tolist(), "gradient", gradient.tolist())
assert np.array_equal(values, [0.0, 2.0])
assert np.array_equal(gradient, [-2.0, 2.0])                      # 2 (rounded - target), passed straight through
