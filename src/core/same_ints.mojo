# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Whether two lists of whole numbers are alike: two shapes, two layers' words, two paths. A leaf, no import, no state."""


def same_ints(a: List[Int], b: List[Int]) -> Bool:
    """As many numbers, and each the other's."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a shape's axes, or a few words)
        if a[i] != b[i]:
            return False
    return True
