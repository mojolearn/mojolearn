# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The records of lane trees-hist-ideas (2026-10-07): four IDENTICAL GBDT
histogram ideas, all deleted. Each changed WHERE an integer landed or HOW
MANY integer atomics carried it, never which integer. The file holds their
tombstones and no code.
"""

# Idea 1: grad+hess of one point in ONE 64-bit shared atomic (NVIDIA/AMD;
# Apple has no 64-bit atomics and keeps the two Int32 atomics). Range proof
# in `hist_2_one_byte_8bit.h8_add_point`.
# TOMBSTONE: MOJOLEARN_TREES_HIST_PACKED_GH (DELETE-ARM, opt-in, no A/B recorded, rule a) deleted 2026-11-15 by lane/expdel2-45-trees; code recoverable at e312bd1c25.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_HIST_PACKED_GH.patch
# (Sweep 2026-11-15: the unread HIST_PACKED_GH constant was removed.)
# RESTORED 2026-11-15 by lane/restore-run-arms-trees: RUN #10 of plan DELETED_ARMS_WORTH_RUNNING_2026-11-15 (git history) (opt-in, default off; A/B owed on NVIDIA L40S).
# TOMBSTONE: MOJOLEARN_TREES_HIST_PACKED_GH (LOSER: NV L40S 39 cells, median 1.00, 0.92..1.71, depthwise istella fit 6337 -> 10814 ms) deleted 2026-11-24 by lane/ab-outcome-1; code recoverable at d81b6ba708.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TREES_HIST_PACKED_GH.ab-outcome-1.patch

# Idea 2: wave-aggregated atomics. When every lane of a hardware wave holds
# the same (feature, bin) cell, the wave sums its addends with one shuffle
# reduction and ONE lane issues the atomic. See `h8_add_point_wave`.
# TOMBSTONE: MOJOLEARN_TREES_HIST_WARP_AGG (DELETE-ARM, opt-in, no A/B recorded, rule a) deleted 2026-11-15 by lane/expdel2-45-trees; code recoverable at 1082bcb01c.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_HIST_WARP_AGG.patch
# (Sweep 2026-11-15: the unread HIST_WARP_AGG constant was removed.)
# RESTORED 2026-11-15 by lane/restore-run-arms-trees: RUN #9 of plan DELETED_ARMS_WORTH_RUNNING_2026-11-15 (git history) (opt-in, default off; A/B owed on NVIDIA L40S).
# TOMBSTONE: MOJOLEARN_TREES_HIST_WARP_AGG (NOISE/LOSER: NV L40S 39 cells, median 1.00, 0.96..1.10, lossguide istella fit 12145 -> 13360 ms) deleted 2026-11-24 by lane/ab-outcome-1; code recoverable at d81b6ba708.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_TREES_HIST_WARP_AGG.ab-outcome-1.patch

# Tried 2026-10-08 (MOJOLEARN_TREES_HIST_MULTISTAT = 4 | 8, run ge123e6f9): MultiClass one-byte histograms, one cindex
# walk per 4 or 8 stat planes (launch_hist2_8bit_wide[NS, 1]); NV/AMD gbdt-multiclass istella 1.04x/1.41x (4), 0.99x/1.31x (8),
# taxi 1.07x/1.11x (4), 1.11x/1.14x (8) SLOWER; accuracy and mlogloss SAME -> deleted. Recoverable at main 42d1e42c6.
# (Idea 3; the wide kernel stays for idea 4.)

# Idea 4: cost-chosen feature-parallel vs row-parallel histogram grid for
# the SymmetricTree greedy searcher (kernel/hist_2_one_byte_8bit_wide.mojo).
# TOMBSTONE: MOJOLEARN_TREES_HIST_SYM_FEATURE_PARALLEL (opt-in arm, undecided in grid ge123e6f9: 0.988x to 1.012x, partial) deleted 2026-12-30 by lane/w1140; code recoverable at 817c7d385c.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_HIST_SYM_FEATURE_PARALLEL.patch; record in docs/TOMBSTONES.md.
