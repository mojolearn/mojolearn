# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The heap sort of plain words in place, inside one thread's or one task's own unit: the one body of STL's and CVaR's
medians and tails (float32), the posterior diagnostics' keys and the scorecard's keys (uint64). O(n log n), no scratch.
The sorted sequence of values is unique, so every column writes the same words. A leaf, no import, no state.

THE FORM (audit w1029a): the element type is an EXPLICIT compile-time parameter, named at every call
(`heap_sort_ascending[DType.float32](p, n)`, as core/admitted_weights.mojo `admitted_fill[DType.float32]` is called), and
the pointer's origin is an inferred one (core/hostptr.mojo `copy_f32`'s form), so a kernel's any-origin pointer and a
host pass's untracked one both reach this body with no cast and nothing left for the compiler to guess. Both are
resolved at compile time: each caller holds the statements its own copy held, inlined.

THE ORDER OF THE COMPARES is the four copies' own (the larger child first, then the root against it); STL's copy asked
the root against the left child first, which takes the same exchanges for every input without a NaN (worked through in
~/mojolearn-evidence/w1029/audit_costs.tsv), so two equal words (a -0.0 beside a +0.0) land where they did."""


@always_inline
def heap_sift[origin: MutOrigin, //, dt: DType](v: MutPointer[Scalar[dt], origin], root_in: Int, count: Int):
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
def heap_sort_ascending[origin: MutOrigin, //, dt: DType](v: MutPointer[Scalar[dt], origin], count: Int):
    """v[0 : count] ascending, in place (finite words, or whole numbers). Serial by nature: it runs inside one unit."""
    if count < 2:
        return
    var start = count // 2 - 1
    while start >= 0:  # small-loop(over the heap's inner nodes, once)
        heap_sift[dt](v, start, count)
        start -= 1
    var end = count - 1
    while end > 0:  # small-loop(over the sorted tail, once per word)
        var t = v[unsafe_offset=0]
        v[unsafe_offset=0] = v[unsafe_offset=end]
        v[unsafe_offset=end] = t
        heap_sift[dt](v, 0, end)
        end -= 1
