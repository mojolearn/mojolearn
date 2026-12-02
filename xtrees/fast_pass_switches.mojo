# SPDX-License-Identifier: Apache-2.0
"""xtrees `fast` pass (lane fast-2-trees, 2026-12-02): the `fast` defaults, by reasoning (Andrew 2026-12-02,
no A/B).

Each truth is True exactly in a `fast` build (`FAST_BUILD`, checks/mode_policy.mojo) and False in every
identical build, so identical switches keep their values: identical code, bits and bytes do not move. Each
opens to `fast` a route that `identical` already takes on every vendor and `fast` took on Apple only.

Rows: docs/apple-fast/EXPERIMENTS.md "Fast pass 2: trees". NOT COMPILED.
"""

from checks.mode_policy import FAST_BUILD

#: `SHAP_TABLE` / `SHAP_TREE_TAB` (shap_device.mojo; IDENTICAL every vendor, Apple FAST M3 ab-tshap-table
#: taxi 21.4 -> 11.8 ms, istella 71.6 -> 25.1 ms, then the decision-word row unit -21% / -18%, additivity
#: error and digest equal): TreeSHAP over a per-leaf pattern table (one path walk and n table reads per leaf)
#: instead of the path rebuild and unwound sums per leaf (cubic in the path length). Same terms, same cells,
#: same order. `fast` NVIDIA/AMD ran the per-row units. Every `fast` GPU (Apple already took it).
comptime FAST_SHAP_TABLE = FAST_BUILD
