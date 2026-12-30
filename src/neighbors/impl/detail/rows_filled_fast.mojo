# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FAST: no search answers its empty place. The searches that select while they compute (fused_l2_knn.mojo on NVIDIA,
fast_mma_knn.mojo and fast_topk_knn.mojo on Apple) admit a row by a compare that a distance past float32's range, or one that
is a NaN, does not pass, so a query with fewer than k rows in range kept the queue's empty place, the row number 0xFFFFFFFF.
Such rows are all equally far, after every distance in range: the places left go to the lowest row numbers the answer does not
hold yet, in order, at the distance +inf. The order of nan_last_fast.mojo's selectors, where every distance is present.

WHERE. Inside the kernel that writes a query's answer, at that write: no launch, wait or pass of its own. Each caller compares
one value it already holds in a register, once a query, and calls `rows_filled` (or a warp's form, warp_rows_filled_fast.mojo)
only when a place is empty (k is at most the fitted rows: the search refuses more, so a row is always left to take).

The two Apple arms' own compares are here too: `candidate_admitted` and `place_written`. A leaf."""
from std.math import inf

comptime _NO_ROW = UInt32(0xFFFFFFFF)


@always_inline
def candidate_admitted(cd: Float32, worst: Float32, most: Float32) -> Bool:
    """Whether a candidate (its squared distance less the query's norm) enters a list whose threshold is `worst`: not a NaN,
    and not -inf, a product past float32's range, which is no distance. The second compare is an admitted candidate's alone."""
    return cd <= worst and cd > -most


@always_inline
def place_written(dist: MutPointer[Float32, MutAnyOrigin], ids: MutPointer[UInt32, MutAnyOrigin], at: Int, v: Float32,
                  row: UInt32, most: Float32):
    """One place of a slice's list. A sum `v` not below `most`, the query's norm being past float32's range, is an empty
    place."""
    var held = v < most
    dist[unsafe_offset=at] = max(v, Float32(0)) if held else most
    ids[unsafe_offset=at] = row if held else _NO_ROW


@always_inline
def rows_filled(dist: MutPointer[Float32, MutAnyOrigin], ids: MutPointer[UInt32, MutAnyOrigin], base: Int, k: Int):
    """The answer at [base, base + k), just written by the calling thread, its empty places last."""
    var real = k
    while real > 0 and ids.unsafe_load(base + real - 1) == _NO_ROW:
        real -= 1
    var row = UInt32(0)
    for p in range(real, k):
        var held = True
        while held:
            held = False
            for t in range(real):
                if ids.unsafe_load(base + t) == row:
                    held = True
            if held:
                row += 1
        ids.unsafe_store(base + p, row)
        dist.unsafe_store(base + p, inf[DType.float32]())
        row += 1
