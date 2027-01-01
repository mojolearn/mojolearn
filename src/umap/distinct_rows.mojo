# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP(unique=True): the first row equal to each row. Every row is held against the ones before it, one compare for almost
every pair (the first coordinate that differs ends it), so the pass is never dearer than the exact neighbor search it comes
before; with neighbors='ivf', whose search is not one of all pairs, it is the fit's one pass over them, of one compare a pair.
One body for the host column and the devices. Two coordinates are equal as numbers: 0 and -0 are, a NaN is not.

MeanShift's `first_equal_cell` (x_cluster/post_bodies.mojo) asks the same of its few centers, under a mask, unflushed and in
one launch. This one flushes, as every read of X here does, and runs in blocks of rows, which a large X needs.

A leaf: no device import, no state."""
from checks.numerics import ftz

comptime DR_FP = MutPointer[Float32, MutAnyOrigin]
comptime DR_IP = MutPointer[Int32, MutAnyOrigin]


@always_inline
def dr_row_first(x: DR_FP, i: Int, d: Int, first: Int, last: Int, dst: DR_IP):
    """Row i against the rows `first` to `last` below it, taken in ascending order over the calls of one pass: dst[i], which
    holds i until an equal row is found, then holds the first one."""
    if dst.unsafe_load(i) != Int32(i):
        return
    var row = i * d
    for j in range(first, min(last, i)):  # native data loop (the rows before, in one row's thread)
        var f = 0
        while f < d and ftz(x.unsafe_load(row + f)) == ftz(x.unsafe_load(j * d + f)):
            f += 1
        if f == d:
            dst.unsafe_store(i, Int32(j))
            return
