# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE SOFTMAX LINE PUBLISHED AS FLOAT64 WORDS FROM FLOAT32 ARITHMETIC (lane w886, 2026-12-25: x_prep/proba64.mojo and
x_neighbors/proba64_nc.mojo held the same statements, each for its own classifiers; why the words are float64 and what was
measured: x_prep/proba64.mojo). The first maximum's complement c = sum of the other exponentials over the whole sum is kept
apart: the maximum's probability is 1 - c built exactly from c's bits (no binary64 arithmetic, which Apple GPUs lack), every
other one, and a maximum's below 1/2, the exact widening of its float32 value. A line whose maximum is -inf is uniform.
The sum ascends over the line. The `fast` classifiers' probabilities only; `identical` publishes core/lse_line.mojo's
float32 softmax. No state, no launch: it inlines into every caller."""
from checks.f64_words import widen_bits, one_minus_bits, put64
from checks.numerics import ftz, identical_div, identical_exp
from core.lse_line import lse_line_best, lse_load, lse_neg_inf


@always_inline
def softmax64_line(x: MutPointer[Float32, MutAnyOrigin], base: Int, dst: MutPointer[Float32, MutAnyOrigin], at: Int,
                   n: Int):
    """The softmax of the n scores at x[base] into the 2 n float32 words at dst[at]: (low, high) per value."""
    var best = lse_line_best(x, base, 1, n)
    var m = lse_load(x, base, 1, best)
    if m == lse_neg_inf():
        var share = widen_bits(ftz(identical_div(Float32(1), Float32(n))))
        for k in range(n):  # native data loop (over the line's classes)
            put64(dst, at + 2 * k, share)
        return
    var tail = Float32(0)
    for k in range(n):  # native data loop (as above, ascending)
        if k != best:
            tail = ftz(tail + ftz(identical_exp(ftz(lse_load(x, base, 1, k) - m))))
    var whole = ftz(Float32(1) + tail)
    for k in range(n):  # native data loop (as above)
        if k != best:
            var e = ftz(identical_exp(ftz(lse_load(x, base, 1, k) - m)))
            put64(dst, at + 2 * k, widen_bits(ftz(identical_div(e, whole))))
    var rest = ftz(identical_div(tail, whole))
    if rest <= Float32(0.5):
        put64(dst, at + 2 * best, one_minus_bits(rest))
    else:
        put64(dst, at + 2 * best, widen_bits(ftz(identical_div(Float32(1), whole))))
