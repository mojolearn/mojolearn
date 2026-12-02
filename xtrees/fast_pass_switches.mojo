# SPDX-License-Identifier: Apache-2.0
"""xtrees `fast` pass (lane fast-2-trees, 2026-12-02): the `fast` defaults, by reasoning (Andrew 2026-12-02,
no A/B).

Each truth is True exactly in a `fast` build (`FAST_BUILD`, checks/mode_policy.mojo) and False in every
identical build, so identical switches keep their values: identical code, bits and bytes do not move. Each
opens to `fast` a route that `identical` already takes on every vendor and `fast` took on Apple only.

Rows: docs/apple-fast/EXPERIMENTS.md "Fast pass 2: trees". NOT COMPILED.
"""

from checks.mode_policy import FAST_BUILD
from core.accelerator_target import TARGET_HAS_APPLE_GPU

#: `SHAP_TABLE` / `SHAP_TREE_TAB` (shap_device.mojo; IDENTICAL every vendor, Apple FAST M3 ab-tshap-table
#: taxi 21.4 -> 11.8 ms, istella 71.6 -> 25.1 ms, then the decision-word row unit -21% / -18%, additivity
#: error and digest equal): TreeSHAP over a per-leaf pattern table (one path walk and n table reads per leaf)
#: instead of the path rebuild and unwound sums per leaf (cubic in the path length). Same terms, same cells,
#: same order. `fast` NVIDIA/AMD ran the per-row units. Every `fast` GPU (Apple already took it).
comptime FAST_SHAP_TABLE = FAST_BUILD

# ---- lane fast-3-trees (2026-12-02, wave E) ----

#: DART's leaf Newton sums on `fast` NVIDIA/AMD (xtrees/dart_leaf_sum_fast.mojo): ONE pass over the rows
#: (or the round's bag list), each row adding its g and h into its (chunk, leaf) cell with relaxed float32
#: atomics, after one zero fill of the cells. The chunked scan it replaces (`dart_leaf_sum_unit`, the units the
#: host column and identical keep) ran one unit per (chunk, node), each re-reading its whole 8192-row chunk:
#: (2 num_leaves - 1) reads of every row per class tree. Same cells, same chunk fold in `dart_newton_unit`,
#: FP32 accumulation; only the in-chunk add order (`fast` bits) moves. Off Apple: Apple keeps the M3-measured
#: round (EXP:104) as it is.
comptime FAST_DART_LEAF_ATOMIC = FAST_BUILD and not TARGET_HAS_APPLE_GPU
