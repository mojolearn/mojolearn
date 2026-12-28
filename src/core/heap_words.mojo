# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The heap sort of plain words in place, inside one thread's or one task's own unit: the one body of STL's and CVaR's
medians and tails (float32), the posterior diagnostics' keys and the scorecard's keys (uint64). O(n log n), no scratch.
The sorted sequence of values is unique, so every column writes the same words. A leaf, no import, no state."""


@always_inline
def heap_sift[dt: DType](v: MutPointer[Scalar[dt], MutAnyOrigin], root_in: Int, count: Int):
    """Sift-down of v[root_in] within v[0 : count] (a max-heap)."""
    var root = root_in
    while True:  # small-loop(down one heap path: at most log2 count levels)
        var child = 2 * root + 1
        if child >= count:
            return
        if child + 1 < count and v[unsafe_offset=child] < v[unsafe_offset=child + 1]:
            child += 1
        if v[unsafe_offset=root] < v[unsafe_offset=child]:
            var t = v[unsafe_offset=root]
            v[unsafe_offset=root] = v[unsafe_offset=child]
            v[unsafe_offset=child] = t
            root = child
        else:
            return


@always_inline
def heap_sort_ascending[dt: DType](v: MutPointer[Scalar[dt], MutAnyOrigin], count: Int):
    """v[0 : count] ascending, in place (finite words, or whole numbers). Serial by nature: it runs inside one unit."""
    if count < 2:
        return
    var start = count // 2 - 1
    while start >= 0:  # small-loop(over the heap's inner nodes, once)
        heap_sift(v, start, count)
        start -= 1
    var end = count - 1
    while end > 0:  # small-loop(over the sorted tail, once per word)
        var t = v[unsafe_offset=0]
        v[unsafe_offset=0] = v[unsafe_offset=end]
        v[unsafe_offset=end] = t
        heap_sift(v, 0, end)
        end -= 1
