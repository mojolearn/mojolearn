# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RandomForest builder `fast` pass (lane fast-trees, 2026-12-02): the `fast` NVIDIA/AMD defaults, by
reasoning (Andrew 2026-12-02, no A/B).

Each truth is True exactly in a `fast` build on the named vendor (no define), so every `identical` build reads False and keeps its switches' values: identical code, bits and bytes do not
move. They port to `fast` NVIDIA/AMD the histogram and split-search schedules that `identical` NVIDIA/AMD (and Apple
`fast`) already take, which `fast` off Apple never compiled in. The forest's arithmetic is unchanged (integer /
fixed-point bins, the same `Split.update` total order), so the same forests; quality: the forest's held-out
accuracy (classifier) or R^2 (regressor) as the `fast` board reports it.

Rows: docs/apple-fast/EXPERIMENTS.md (fast default by reasoning).
NOT COMPILED.
"""

from core.accelerator_target import TARGET_HAS_AMD_GPU, TARGET_HAS_APPLE_GPU
from checks.mode_policy import FAST_BUILD

comptime _FAST_OFF_APPLE = FAST_BUILD and not TARGET_HAS_APPLE_GPU

#: `HIST_SIMD_AGG_DEFAULT` (`IDN_RF_HIST_SIMD_AGG`, fam-forests 2026-10-04, IDENTICAL NVIDIA/AMD; Apple both
#: modes): in the column-tile histogram the lanes of a warp whose bin equals lane 0's add with one warp sum
#: and lane 0 issues ONE shared atomic for them. A skewed column (most rows in one bin) otherwise serializes
#: most of a warp on one shared address. Unweighted bins only (integer fields): the same per-bin totals.
comptime FAST_RF_HIST_SIMD_AGG = _FAST_OFF_APPLE

#: The four-column histogram tile on AMD (`USE4`: NVIDIA and Apple in both modes, AMD under IDENTICAL only):
#: one row/label gather shared by four sampled columns per block instead of one column per block. Same
#: histogram cells (integer atomics). AMD only; NVIDIA `fast` already takes it.
comptime FAST_RF_HIST_COLUMNS4_AMD = (
    FAST_BUILD
    and TARGET_HAS_AMD_GPU
)

#: `FBS_WARP_DEFAULT` with its candidate slots (`HIST_SPLIT_CANDIDATES_DEFAULT`), the Apple FAST pair: the
#: split search gives each (node, column) ONE warp (`FBS_WARP_CELLS` cells per block) instead of a 128-thread
#: block with a barrier-bound scan, and each cell writes its winner to its own slot, folded per node by
#: `merge_split_candidates_kernel` (`Split.update`, a total order) instead of every cell spinning on the
#: node's device mutex. Same winner. Apple FAST: 5 trees 1M x 220 regression split time 5.1 -> 3.6 s.
#: Written over `WARP_SIZE` (32 NVIDIA, 64 AMD; block = FBS_WARP_CELLS * WARP_SIZE).
comptime FAST_RF_FBS_WARP = _FAST_OFF_APPLE

# ---- lane fast-2-trees (2026-12-02, wave D second pass) ----

#: `IDN_RF_COLS40` (builder.mojo, fam-forests 2026-10-04, IDENTICAL NVIDIA/AMD; Apple both modes): 40 sampled
#: columns per histogram + split pass instead of 10. A wide forest (220 of 220 columns sampled) ran 22 passes
#: per sampling round and runs 6; the width only regroups (node, column) blocks into launches, every histogram
#: cell and candidate is the same integer. `fast` NVIDIA/AMD ran 10. Workspace as identical's (4x the
#: 10-column one, bounded per forest by `blk_cols_for`).
comptime FAST_RF_COLS40 = _FAST_OFF_APPLE

#: `IDN_RF_FUSED_PARTITION` (builder.mojo, fam2-forests 2026-10-04, IDENTICAL every vendor): the partition rides
#: the SAME drain as round zero's split search (`finalize_pure_splits_kernel` turns a pure slot into a leaf on
#: the device, the partition reads the slots where they are). `fast` ran two host round trips per batch
#: (download the candidates, re-upload, partition, download again). No arithmetic or order inside a node
#: changes: the same forests.
comptime FAST_RF_FUSED_PARTITION = _FAST_OFF_APPLE
