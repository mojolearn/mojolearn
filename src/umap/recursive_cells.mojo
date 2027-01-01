# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP's init='recursive', the statements both columns run (umap/recursive_device.mojo, umap/host/recursive_host.mojo).
umap-learn's documentation says what the start is: the fuzzy graph is coarsened with label propagation, again and again,
the coarse graph is laid out and the result expanded. How is not said there; this is ours, written from that sentence:

  THE PARTS of a level. One row in `ratio` is a seed, chosen by the hash of (random_state, level, row). In rounds, every
      row without a part takes the part of its neighbor of greatest weight that has one (the first of equals), all rows
      from the same snapshot, until no row changes or REC_ROUNDS have run. A neighbor under half the weight of the row's
      heaviest gives it none, so that a part does not cross a light edge ahead of the heavy ones' parts. A row left
      without one is a part of its own.
  THE COARSE GRAPH. Its rows are the parts, in the order of their seeds. The weight between two parts is the sum of the
      weights of the edges between them ('fuzzy_union'), or that sum S over each part's whole strength D, the mean of the two:
      (S / D_a + S / D_b) / 2 ('transition'). Edges inside a part are gone.
  THE LEVELS. At least one, then more while a level has over REC_FLOOR rows; a level that would have too few rows for the
      spectral start, no edge, or no fewer rows than the one below is not made. The next one is made of the weights the
      coarse layout reads, or of the sums (coarsen_on_layout_weights=False). Without any the start is the spectral one.
  THE START. The coarsest graph's spectral start is laid out by the fit's own optimizer and settings over that graph; every
      row then stands at its part's place, with the spectral start's noise, laid into [0, 10] by component; that is the start
      of the next finer graph's layout, and at last the fit's.

THE BITS. A sum of weights is a sum of integers (`rec_units`: 2^-31 of the graph's greatest weight), so no order enters it
and the coarse graph is symmetric to the bit. A leaf: no device import, no state."""
from checks.numerics import ftz, identical_div, identical_mul
from core.soft_f64 import sf64_from_int, sf64_to_f32
from umap.sparse_graph_cells import UG_F32P, UG_I32P, UG_U32P
from umap.spectral_components_math import sc_hash

#: THE NUMBERS BELOW ARE OURS, reasoned from the algorithm and not measured; umap-learn documents none of them.
#: A level of more rows than this is coarsened again. What a level buys is a smaller graph for the spectral start; below some
#: hundreds of rows that start's sparse products are a handful of blocks a launch, and a level's own launches (the rounds,
#: three scans, two sorts) cost more than they save.
comptime REC_FLOOR = 256
#: The rounds of a level's propagation: a row farther from every seed than that is a part of its own. In the sparsest
#: connected graph, a chain, a row has no seed within 32 rows on either side with the chance (1 - 1/ratio)^65, under 10^-8
#: at the largest ratio, 4; more neighbors make it smaller.
comptime REC_ROUNDS = 32
#: The ratio runs from 2, the least that coarsens by seeds, to 4 (two bits of the settings' word), umap-learn's default: a row
#: of 15 neighbors, the fit's own default, then has one of them or itself for a seed in 99 rows of 100 ((3/4)^16 = 0.01), so a
#: part is a row and its neighborhood. Of a greater ratio the parts are chains of several rounds, which cross clusters.
comptime REC_STREAM = UInt32(0x5C1A0003)
#: a row without a part
comptime REC_NONE = UInt32(0xFFFFFFFF)

#: THE SETTINGS' WORD (UMAPParams.recursive; 0: another start): asked, the ratio less 2 in two bits, 'fuzzy_union',
#: coarsen_on_layout_weights=False
comptime REC_ASKED = 1
comptime REC_RATIO_SHIFT = 1
comptime REC_UNION = 8
comptime REC_SUMS = 16


def rec_word(ratio: Int, union: Bool, on_layout: Bool) -> Int:
    return REC_ASKED | ((ratio - 2) << REC_RATIO_SHIFT) | (REC_UNION if union else 0) | (0 if on_layout else REC_SUMS)


def rec_ratio(word: Int) -> Int:
    return 2 + ((word >> REC_RATIO_SHIFT) & 3)


@always_inline
def rec_seed(row: Int, level: Int, ratio: Int, seed_lo: UInt32, seed_hi: UInt32) -> Bool:
    """Whether `row` begins a part of its level."""
    return sc_hash(seed_lo, seed_hi, REC_STREAM, UInt32(row), UInt32(level)) % UInt32(ratio) == UInt32(0)


@always_inline
def rec_joined(off: UG_I32P, col: UG_U32P, val: UG_F32P, label: UG_U32P, row: Int) -> UInt32:
    """The part of `row` after a round: its own, else its heaviest neighbor's that has one, else none; none also while that
    neighbor weighs under half of the row's heaviest, whose part is waited for."""
    var held = label.unsafe_load(row)
    if held != REC_NONE:
        return held
    var most = Float32(0.0)
    var greatest = Float32(0.0)
    for e in range(Int(off.unsafe_load(row)), Int(off.unsafe_load(row + 1))):
        var weight = val.unsafe_load(e)
        if weight > greatest:
            greatest = weight
        if weight > most:
            var other = label.unsafe_load(Int(col.unsafe_load(e)))
            if other != REC_NONE:
                most = weight
                held = other
    if most + most < greatest:
        return REC_NONE
    return held


@always_inline
def rec_units(weight: Float32, greatest: Float32) -> UInt64:
    """An edge's weight in 2^-31 of the graph's greatest."""
    if not (weight > Float32(0.0)):
        return UInt64(0)
    var share = ftz(identical_div(weight, greatest))
    return UInt64(Int(identical_mul(share, Float32(2147483648.0))))


@always_inline
def rec_weight(units: UInt64) -> Float32:
    """A sum of units as a number (`sf64_from_int` holds 53 bits; what a longer sum drops is far below a float32's last)."""
    if (units >> UInt64(53)) != UInt64(0):
        return identical_mul(sf64_to_f32(sf64_from_int(Int(units >> UInt64(11)))), Float32(9.5367431640625e-07))
    return identical_mul(sf64_to_f32(sf64_from_int(Int(units))), Float32(4.656612873077393e-10))


@always_inline
def rec_transition(between: Float32, one: Float32, other: Float32) -> Float32:
    """The mean of the weight between two parts over each one's strength: the same word from either side."""
    var there = ftz(identical_div(between, one))
    var back = ftz(identical_div(between, other))
    return ftz(identical_mul(ftz(there + back), Float32(0.5)))
