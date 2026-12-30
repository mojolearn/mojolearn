# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ROWS A TREE OF A FITTED FOREST WAS GROWN ON (lane w1107, 2026-12-29): scikit-learn's estimators_samples_, drawn again
from the seed at the read with the bodies the out-of-bag pass draws by (ensemble/forest_auxiliary_units.mojo THE EXTRATREES
OUT-OF-BAG PASS: the same words as the builders' draws on every column), in draw order, a repeated row repeated.

WHAT A FIT KEEPS FOR IT: nothing when it had no row weights and each tree draws as many rows as there are: the root of a tree
holds that count already (`forest_rows_of`). A fit with row weights (its node counts are weight units) or with fewer draws
than rows keeps two words at the end of the state's scalars, FOREST_ROWS_MARK and its row count, negative when the row
weights chose the rows of a RandomForest's bootstrap (the weights are not kept, so those draws cannot be made again). They
stand among the export's metadata words, so a model file, a copy and a set_params carry them. A forest made from its arrays
has no such attribute: its metadata names no fit. COST: the draws once per read, tree by tree. No state."""
from core.philox import uniform_int_host, RNG_STRIDE
from ensemble.host.rf_oracle import host_sampled_rows, n_sampled_rows_host
from extratrees.checks.pcg_rng import row_sample_seed

#: the word before the row count: the export's metadata words are counts, codes and masks, never negative
comptime FOREST_ROWS_MARK = -52.0


def forest_rows_keep(mut scalars: List[Float64], rows: Int, steered: Bool):
    """The fit's row count at the end of `scalars` ([.., n_meta at 5, the metadata]), `steered` as the module note says."""
    if len(scalars) < 6:
        return
    scalars.append(FOREST_ROWS_MARK)
    scalars.append(Float64(-rows if steered else rows))
    scalars[5] += 2.0


def forest_rows_kept(scalars: List[Float64]) -> Int:
    """The kept word: the row count, negative for steered draws, 0 when the state holds none."""
    var words = len(scalars)
    if words < 8 or scalars[words - 2] != FOREST_ROWS_MARK:
        return 0
    return Int(scalars[words - 1])


def forest_rows_of(scalars: List[Float64], offsets: List[Int32], counts: List[Int32]) -> Int:
    """The fit's row count: the kept word, else the row count of the last tree's root (the newest trees', after a warm
    start). 0 when neither says it: no node counts, or metadata without the fit's tree count (word 6; a forest made
    from its arrays holds zeros or none)."""
    var kept = forest_rows_kept(scalars)
    if kept != 0:
        return kept
    var trees = len(offsets) - 1
    if trees < 1 or len(scalars) < 7 or Int(scalars[5]) < 1 or Int(scalars[6]) != trees:
        return 0
    var root = Int(offsets[trees - 1])
    if root < 0 or root >= len(counts):
        return 0
    return Int(counts[root])


def forest_draws_all(rows: Int, extra: Bool, count: Int, fraction: Float64) -> Bool:
    """Whether a bootstrap tree draws exactly `rows` rows (`forest_tree_rows`' count and fraction)."""
    if extra:
        return count <= 0 or count == rows
    return n_sampled_rows_host(True, Float32(fraction), rows) == rows


def forest_rows_drop(mut scalars: List[Float64]):
    """`scalars` without the two kept words, as the export wrote them (a tree handed out on its own)."""
    if forest_rows_kept(scalars) != 0:
        _ = scalars.pop()
        _ = scalars.pop()
        scalars[5] -= 2.0


def forest_tree_rows(seed: UInt64, tree: Int, rows: Int, bootstrap: Bool, extra: Bool, count: Int,
                     fraction: Float64) raises -> List[Int32]:
    """Tree `tree`'s rows: every one without `bootstrap`; else its draws, `count` of them (0: `rows`) for the ExtraTrees
    layout (`extra`), the count of the `fraction` for the RandomForest's."""
    if not bootstrap:
        var every = List[Int32](capacity=rows)
        for i in range(rows):  # native data loop (one tree's rows, once per read)
            every.append(Int32(i))
        return every^
    if extra:
        return uniform_int_host(UInt64(Int(row_sample_seed(seed, Int32(tree)))), UInt64(0), RNG_STRIDE,
                                rows if count <= 0 else count, Int32(0), Int32(rows))
    return host_sampled_rows(seed, tree, True, rows, n_sampled_rows_host(True, Float32(fraction), rows))
