# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP(unique=True): the first row equal to each row, one body for the host column and the devices. Every row gets a hash of
its coordinates (`dr_row_key`), the rows are sorted by it, a row number after another within one hash, and a row is held
against the rows of its own hash alone, from the first of them on (`dr_row_first`). Equal rows share their hash, so the
answer is the one of every pair compared; rows that are not equal share one only by chance (n^2 / 2^33 pairs of n rows), and
the compare tells them apart. n d work, a sort and, for a row, a search of log2 n steps and as a rule one compare.
Two coordinates are equal as numbers: 0 and -0 are, a NaN is not.

MeanShift's `first_equal_cell` (x_cluster/post_bodies.mojo) asks the same of its centers, under a mask and unflushed, by
comparing every pair: its own passes compare every pair too.

A leaf: no device import, no state."""
from std.memory import bitcast
from checks.numerics import ftz
from umap.spectral_components_math import sc_mix32

comptime DR_FP = MutPointer[Float32, MutAnyOrigin]
comptime DR_IP = MutPointer[Int32, MutAnyOrigin]
comptime DR_UP = MutPointer[UInt32, MutAnyOrigin]


@always_inline
def dr_row_key(x: DR_FP, i: Int, d: Int) -> UInt32:
    """Row i's hash: 0 and -0 alike, a subnormal as the 0 it is read as. Integer arithmetic, one answer on every column."""
    var h = UInt32(d)
    for f in range(d):  # native data loop (one row's coordinates)
        var v = ftz(x.unsafe_load(i * d + f))
        var word = bitcast[DType.uint32](v) if v != Float32(0) else UInt32(0)
        h = sc_mix32(h ^ word) + UInt32(0x9E3779B9)
    return h


@always_inline
def dr_row_first(x: DR_FP, d: Int, keys: DR_UP, order: DR_UP, at: Int, dst: DR_IP):
    """The row at place `at` of the sorted hashes `keys`, `order` the rows in that order (ascending within one hash): dst of
    that row becomes the first row equal to it, itself when there is none before it."""
    var key = keys.unsafe_load(at)
    var low = 0
    var high = at
    while low < high:  # (the first place of this hash)
        var middle = (low + high) // 2
        if keys.unsafe_load(middle) < key:
            low = middle + 1
        else:
            high = middle
    var row = Int(order.unsafe_load(at))
    var found = row
    for q in range(low, at):  # native data loop (the rows of one hash; the first is equal but for a chance hash)
        var other = Int(order.unsafe_load(q))
        var f = 0
        while f < d and ftz(x.unsafe_load(row * d + f)) == ftz(x.unsafe_load(other * d + f)):
            f += 1
        if f == d:
            found = other
            break
    dst.unsafe_store(row, Int32(found))
