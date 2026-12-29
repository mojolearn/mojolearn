# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A member's NEW words made as long as its layout reads: the words the schema packed kept, the trailing ones it does not pack
(reserved and image words, or the fixed words a tail follows) 0 until written. A leaf, no import, no state."""


def member_words_least(mut words: List[Float64], count: Int):
    """`words` at least `count` long."""
    while len(words) < count:  # small-loop(at most a handful of trailing NEW words, once per construction)
        words.append(0.0)
