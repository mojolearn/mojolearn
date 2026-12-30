# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE OF THE FOURIER TRANSFORMS, stated once (lane w1119, 2026-12-30; AGENTS.md "Where a body lives": a derivative
rule lives with its operation, in that operation's family). The one derivation behind every gradient of a transform: of
scipy.fft's functions as nodes (signal/rules_linear.mojo, rules_signal2.mojo) and of the session's own fft, ifft, rfft, irfft and
afno2d and the AFNO2D layer (the tape, which is handed these numbers by the rule door, autograd/rule_door.mojo RULE_OP_TAPE, and
knows no derivative of a transform: autograd/spectral_api.mojo `spx_adjoint_steps` runs what they say).

THE MATHEMATICS. A transform is a sequence of passes, one an axis, each y = A x linear in x over pairs (re, im). The gradient of
a real loss is x_bar = A^H y_bar (the gradient of a pair is (dL/dre, dL/dim), PyTorch's convention), so the passes run back in the
reverse order, and the adjoint of ONE PASS of length n and scale s is again a pass of length n and scale s:

  a complex pass            the opposite direction
  rfft's pass               real in, n // 2 + 1 terms kept. A^H y is the real part of the inverse sum over the kept terms alone,
                            while the inverse real transform counts each interior term twice (it and its mirror image): the
                            interior terms are halved BEFORE it; the zero and Nyquist terms are counted once
  irfft's pass              n real points out of n // 2 + 1 terms, each interior term counted twice by the forward: rfft's pass,
                            the interior terms doubled AFTER it

and what the forward cropped or padded is padded or cropped back.

THE NUMBERS, three a pass: 1 where the adjoint runs in the opposite direction (0: the same), the weight of the interior terms
before it, and the weight after it. In the order: a complex pass, rfft's, irfft's.

State: none; no launch, no loop over data."""


def fft_adjoint_words() -> List[Float32]:
    """The nine numbers of the module note. Once per tape that records a transform."""
    var words: List[Float32] = [
        1.0, 1.0, 1.0,  # a complex pass
        1.0, 0.5, 1.0,  # rfft's pass
        1.0, 1.0, 2.0,  # irfft's pass
    ]
    return words^


def fft_adjoint_pass(kind: Int) -> List[Float32]:
    """The three numbers of one pass of transform `kind` (0 fft, 1 ifft, 2 rfft, 3 irfft: autograd/spectral_api.mojo SPX_*), what
    a rule's program gives the node of its adjoint (session codes 265 .. 268). Once per node of a rule bound."""
    var words = fft_adjoint_words()
    var at = 0 if kind < 2 else 3 * (kind - 1)
    var one: List[Float32] = [words[at], words[at + 1], words[at + 2]]
    return one^
