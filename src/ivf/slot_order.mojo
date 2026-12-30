# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The order of a query's answers, read by the device search and by the CPU column. A leaf, no state."""
from neighbors.pair_order import pair_in_order  # the k-NN search's compare: a distance that is a NaN last


def sort_slots_by_distance_then_index(
    mut dist: List[Float32], mut idx: List[UInt32], base: Int, k: Int
):
    """Insertion sort of `k` slots on the TOTAL order `(distance, index)`.

    IT IS A CORRECTNESS REQUIREMENT AND NOT A COURTESY, twice over.
    (1) Under `FAST` the implemented selector does not sort at all -- RAFT's
    radix select returns the right `k` in an unspecified order -- so
    without this the card's `ivf.out_*` stages and the returned arrays
    would carry an atomic arrival order. (2) scikit-learn's `kneighbors`
    returns neighbours ascending, so a drop-in has to.

    Under `IDENTICAL` the selector already emits this exact order
    (DEVIATION 501's rank pass), so this pass is a no-op there -- and it is
    still run, because a sort that is a no-op is cheaper than a mode-
    dependent output contract.
    """
    for a in range(1, k):
        var dv = dist[base + a]
        var iv = idx[base + a]
        var b = a - 1
        while b >= 0:
            var db = dist[base + b]
            var ib = idx[base + b]
            if pair_in_order(db, ib, dv, iv):
                break
            dist[base + b + 1] = db
            idx[base + b + 1] = ib
            b -= 1
        dist[base + b + 1] = dv
        idx[base + b + 1] = iv
