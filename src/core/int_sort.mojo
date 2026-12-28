# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The insertion sort of a short list of whole numbers. A leaf, no state."""


def sort_ints(mut v: List[Int]):
    """Ascending, in place (insertion sort: a ring's few bonds; a forest's tree ids, once per import): linear on
    numbers already ascending (every ONNX writer we know, ours included, writes tree t as id t), quadratic only for a
    list out of order."""
    for i in range(1, len(v)):  # small-loop(a ring's bonds or the tree ids)
        var x = v[i]
        var j = i - 1
        while j >= 0 and v[j] > x:  # small-loop(a ring's bonds or the tree ids)
            v[j + 1] = v[j]
            j -= 1
        v[j + 1] = x
