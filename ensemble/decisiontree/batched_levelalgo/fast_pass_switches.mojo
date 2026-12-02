# SPDX-License-Identifier: Apache-2.0
"""RandomForest builder `fast` pass (lane fast-trees, 2026-12-02): fast-only candidates, all default OFF.

Each truth is False unless the build is `fast` on the named vendor AND its `-D MOJOLEARN_RF_FAST_<NAME>` is
given, so every `identical` build reads False and keeps its switches' values: identical code, bits and bytes do not
move. They port to `fast` NVIDIA/AMD the histogram and split-search schedules that `identical` NVIDIA/AMD (and Apple
`fast`) already take, which `fast` off Apple never compiled in. The forest's arithmetic is unchanged (integer /
fixed-point bins, the same `Split.update` total order), so the same forests; quality metric for each A/B: the
forest's held-out accuracy (classifier) or R^2 (regressor) beside the time.

Rows: docs/apple-fast/EXPERIMENTS.md and docs/plans/FAST_PASS_AB_QUEUE_2026-12-02.tsv (A/B owed).
NOT COMPILED — NOT MEASURED.
"""

from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_AMD_GPU, TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

comptime _FAST_OFF_APPLE = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and not TARGET_HAS_APPLE_GPU

#: `HIST_SIMD_AGG_DEFAULT` (`IDN_RF_HIST_SIMD_AGG`, fam-forests 2026-10-04, IDENTICAL NVIDIA/AMD; Apple both
#: modes): in the column-tile histogram the lanes of a warp whose bin equals lane 0's add with one warp sum
#: and lane 0 issues ONE shared atomic for them. A skewed column (most rows in one bin) otherwise serializes
#: most of a warp on one shared address. Unweighted bins only (integer fields): the same per-bin totals.
comptime FAST_RF_HIST_SIMD_AGG = _FAST_OFF_APPLE and is_defined["MOJOLEARN_RF_FAST_HIST_SIMD_AGG"]()

#: The four-column histogram tile on AMD (`USE4`: NVIDIA and Apple in both modes, AMD under IDENTICAL only):
#: one row/label gather shared by four sampled columns per block instead of one column per block. Same
#: histogram cells (integer atomics). AMD only; NVIDIA `fast` already takes it.
comptime FAST_RF_HIST_COLUMNS4_AMD = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_AMD_GPU
    and is_defined["MOJOLEARN_RF_FAST_HIST_COLUMNS4_AMD"]()
)

#: `FBS_WARP_DEFAULT` with its candidate slots (`HIST_SPLIT_CANDIDATES_DEFAULT`), the Apple FAST pair: the
#: split search gives each (node, column) ONE warp (`FBS_WARP_CELLS` cells per block) instead of a 128-thread
#: block with a barrier-bound scan, and each cell writes its winner to its own slot, folded per node by
#: `merge_split_candidates_kernel` (`Split.update`, a total order) instead of every cell spinning on the
#: node's device mutex. Same winner. Apple FAST: 5 trees 1M x 220 regression split time 5.1 -> 3.6 s.
#: Written over `WARP_SIZE` (32 NVIDIA, 64 AMD; block = FBS_WARP_CELLS * WARP_SIZE).
comptime FAST_RF_FBS_WARP = _FAST_OFF_APPLE and is_defined["MOJOLEARN_RF_FAST_FBS_WARP"]()
