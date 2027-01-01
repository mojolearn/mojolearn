# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NODES OF THE TANH-SINH RULE THE MEANS OVER PROBABILITIES TAKE (out of core/contin_laws_integral.mojo unchanged, lane w1434,
2027-01-01). A leaf: the rule is no law's, and a file that writes a list of steps over its nodes (core/dist_law_run.mojo) is not
rebuilt by an edit of an integral law. An inlined body, no state."""
from std.memory import bitcast
from core.d64_words import D64_ONE, dabs, dadd, ddiv, dexp, dfrom_int, dmul, dneg, dsub

comptime _SIXTEENTH = bitcast[DType.uint64](Float64(0.0625))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))

#: the tanh-sinh rule's nodes t = j / 16 (core/contin_laws_moments.mojo's module note states its error)
comptime QUANTILE_LOW = 97
comptime QUANTILE_HIGH = 52


@always_inline
def quantile_node(j: Int) -> SIMD[DType.uint64, 2]:
    """Node j of the tanh-sinh rule on [0, 1]: s, to its own digits below 1/2, and its weight (to be divided by their sum). 1 - s
    is node -j's s."""
    var e = dexp(dmul(_SIXTEENTH, dfrom_int(j)))
    var back = ddiv(D64_ONE, e)
    var fall = dexp(dneg(dmul(_HALF_PI, dabs(dsub(e, back)))))
    var near = ddiv(D64_ONE, dadd(D64_ONE, fall))
    var rest = dmul(fall, near)
    return SIMD[DType.uint64, 2](rest if j < 0 else near, dmul(dadd(e, back), dmul(near, rest)))
