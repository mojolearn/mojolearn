# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`fast` only (audit w1070a, 2026-12-28; AGENTS.md "Separate `fast` at the first divergence"): which rounds of a
non-symmetric tree run the full partition-stats sweep.

Reached only from `fit_non_symmetric_tree` (greedy_search_helper_depthwise.mojo) under
`comptime if GLOBAL_NUMERIC_MODE == NUMERIC_FAST`, so no identical build instantiates anything here: an identical build sweeps
every round, as it always did.

The rule was written in that shared file (DEVIATION 1901: a `fast` build sweeps in the first round and afterwards
takes a child's sums from its parent's winning histogram cell). Lane w1070 added a second `fast` statement beside it,
for a fit with category-set columns; both are here now, and the shared file keeps the dispatch.

GPU-free: host arithmetic on two words, once per tree."""


def fast_part_sweep_every_round(sets_fit: Bool) -> Bool:
    """Whether a `fast` build sweeps the partitions in EVERY round of this tree, and not in the first one alone
    (DEVIATION 1901): a fit with category-set columns does. A set split sends a set of categories left, so its
    children's sums are no one histogram cell's and its complement's: they are not propagated, they come from the
    sweep, as in an identical build. Every other `fast` fit keeps the first-round sweep."""
    return sets_fit
