# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LIBRARY GENERATOR'S DRAWS IN FLOAT64 (lane S10b): the words are randstreams/stream.mojo's, two of them a draw.

  unit     u = (2 k + 1) 2^-53, k the 52 bits of the two words' upper 26 each, the first word's above: exact, in (0, 1), and u and 1 - u
           are as likely as each other
  normal   the standard normal's quantile at u (core/special_d64.mojo `sd_ndtri`, Wichura's AS 241): monotone in u, within 8.2 of 0

These are other numbers than the float32 draws of the same words, of the same law. One body on every column, 64-bit words in and out; a
pure function; no state."""
from core.d64_words import D64, dfrom_int, dmul
from core.special_d64 import sd_ndtri

comptime _ULP = UInt64(0x3CA0000000000000)  # 2^-53


@always_inline
def rs_unit64_words(w0: UInt32, w1: UInt32) -> D64:
    """The uniform of two words, in (0, 1) (module note)."""
    var k = (Int(w0 >> 6) << 26) | Int(w1 >> 6)
    return dmul(dfrom_int(2 * k + 1), _ULP)


@always_inline
def rs_normal64_words(w0: UInt32, w1: UInt32) -> D64:
    """The standard normal of two words (module note)."""
    return sd_ndtri(rs_unit64_words(w0, w1))
