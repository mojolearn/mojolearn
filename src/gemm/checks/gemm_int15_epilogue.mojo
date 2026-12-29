# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The epilogue of `mojolearn.identical.gemm.int15i64.v1` as ONE device
function a kernel calls at its store: the three exact Int32 sums of a cell
(`HH`, `HL + LH`, `LL`) to the cell's float32.

Lane lane/lowbit-int15, 2026-09-29, the epilogue fold (maintainer's
approval of the five-point interface, same day). Contract clauses W-5 (the
recombination in Int64), W-6 (the pinned Int64 to float32 seam) and W-7
(the scale `2^(ea[i] + eb[j])`); the seams are `checks/numerics_int15.mojo`'s,
called with the arguments every other plan calls them with.

TWO CALLERS, ONE FUNCTION.
  FUSED      lane/lowbit-mma-speed's sums kernel with `FUSED = True` calls it
             where it would store the three sums, so the product is one
             launch and no sums reach device memory.
  TWO LAUNCH `gemm_int15_tuned.mojo::int15_sums_epilogue_kernel` calls it on
             the sums the kernel with `FUSED = False` stored. Kept as a gate
             arm: fused and two-launch must print one digest.

This file imports only the seams, so the sums kernel's file can import it
without a cycle.
"""

from checks.numerics_int15 import dequant_int15_pinned, int15_recombine


@always_inline
def int15_store_cell(
    c: MutPointer[Float32, MutAnyOrigin],
    ea: MutPointer[Int32, MutAnyOrigin],
    eb: MutPointer[Int32, MutAnyOrigin],
    hh_in: Int32,
    mid: Int32,
    ll: Int32,
    i: Int,
    j: Int,
    m: Int,
    n: Int,
):
    """Cell `(i, j)` of the `m x n` output `c` (row-major) from its three
    sums: `ftz(f32_pinned(HH 2^14 + mid 2^7 + LL) * 2^(ea[i] + eb[j]))`.
    Masked to the output: a thread outside it stores nothing."""
    if i >= m or j >= n:
        return
    var hh = hh_in
    var jb = j
    var out = dequant_int15_pinned(
        int15_recombine(hh, mid, ll), Int(ea.unsafe_load(i)) + Int(eb.unsafe_load(jb))
    )
    c.unsafe_store(i * n + j, out)
