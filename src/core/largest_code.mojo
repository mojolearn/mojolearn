# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLASS A ROW OF SCORES NAMES, the one body: what a classifier's predict reads off the float32 words of its
decision_function or its predict_proba (core/member_abi.mojo MEMBER_CODES_OF_DECISION, MEMBER_CODES_OF_PROBA). Read by a
metric program's unit (x_metrics/split.mojo `largest_code_unit`) and by the labels of a prediction that stay on the device
(x_prep/answer_labels_device.mojo). A leaf without device imports; no state."""
from core.sort_key_words import order_key_of_bits


@always_inline
def largest_code_of_row(row: MutPointer[UInt32, MutAnyOrigin], width: Int) -> Int:
    """The class the `width` float32 words at `row`, read as their bits, name. Width 1: 1 for a number above zero, else 0.
    Wider: the first of the largest; a NaN is never larger, and nothing is larger than a NaN met first. Decided on the bits,
    so a subnormal counts on an Apple GPU too."""
    var first = row[unsafe_offset=0]
    var nan = first & UInt32(0x7FFFFFFF) > UInt32(0x7F800000)
    if width == 1:
        return 1 if not nan and order_key_of_bits(first) > UInt32(0x80000000) else 0
    var best = 0
    var most = order_key_of_bits(first)
    for c in range(1, width):
        var word = row[unsafe_offset=c]
        var key = order_key_of_bits(word)
        if not nan and word & UInt32(0x7FFFFFFF) <= UInt32(0x7F800000) and key > most:
            best = c
            most = key
    return best
