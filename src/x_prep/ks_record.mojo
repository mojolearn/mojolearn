# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TWO-SAMPLE KS TEST'S WORDS (out of x_prep/scorecard.mojo unchanged, lane w962, 2026-12-27): the alternatives, the methods,
and what a test's record holds. x_prep/scorecard.mojo `sc_ks_unit` writes a record; the stage that turns the statistic of an
asymptotic two-sided test into its p-value (x_prep/ks_tail.mojo) reads it. That stage reads a law and is compiled where the laws
are, never beside the scorecard, so the words the two share stand here. A leaf: no imports, no state."""

comptime SC_KS_TWO_SIDED = 0
comptime SC_KS_LESS = 1
comptime SC_KS_GREATER = 2
comptime SC_KS_AUTO = 0
comptime SC_KS_EXACT = 1
comptime SC_KS_ASYMP = 2
#: the largest sample SC_KS_AUTO answers exactly
comptime SC_KS_AUTO_MAX_N = 10000
#: per column: [sign, method word, n1, n2, k high, k low] (k = the statistic's exact numerator max |i n2 - j n1|,
#: below 2^62, in two 31-bit words: the p-value stages' input; lane gbdt-gaps-1)
comptime SC_KS_OI = 6
#: per column: [statistic, p-value, location, 0]
comptime SC_KS_OF = 4


@always_inline
def sc_ks_k(oi: MutPointer[Int32, MutAnyOrigin]) -> Int:
    """The statistic's exact numerator k from its two 31-bit words (oi[4] high, oi[5] low)."""
    return (Int(oi[unsafe_offset=4]) << 31) | Int(oi[unsafe_offset=5])


def sc_ks_tail_asked(n1: Int, n2: Int, alternative: Int, method: Int) -> Bool:
    """Whether a call of tests of at most n1 and n2 values can hold an asymptotic two-sided one, whose p-value the stage of
    x_prep/ks_tail.mojo forms (once a call; a labelled call's n1 is its rows and n2 0, which bounds both samples)."""
    return alternative == SC_KS_TWO_SIDED and (
        method == SC_KS_ASYMP or (method == SC_KS_AUTO and max(n1, n2) > SC_KS_AUTO_MAX_N))
