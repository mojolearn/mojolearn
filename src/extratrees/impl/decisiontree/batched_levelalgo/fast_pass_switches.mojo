# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ExtraTrees builder `fast` pass (lane fast-trees, 2026-12-02): the `fast` NVIDIA/AMD default, by reasoning
(Andrew 2026-12-02, no A/B).

True exactly in a `fast` build off Apple (no define), so every `identical` build reads False and keeps `ET_RANGE_TILED` / `ET_SCORE_TILED` as they were (identical code, bits and bytes
unchanged). Row: docs/apple-fast/EXPERIMENTS.md (fast default by reasoning).
NOT COMPILED.
"""

from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.mode_policy import FAST_BUILD

#: The two tiled search kernels (`node_feature_range_tiled_kernel`, `node_feature_score_reg_tiled_kernel`) over a
#: row-major X, which Apple (both modes) and IDENTICAL NVIDIA/AMD (`IDN_ET_TILED_SEARCH`) take and `fast`
#: NVIDIA/AMD did not: a fit that samples at least half its features (`ensure_row_major`'s `2k >= n_cols` gate,
#: the regressors at max_features 1.0) reads each row id and label once per `ET_FEATURE_TILE` features instead of
#: once per feature. Apple M4 1M rows, 100 trees: taxireg 20.7 -> 6.4 s, Istella-S regression 182.6 -> 87.6 s,
#: model hashes unchanged. Same thresholds and scores (a range fold and integer counts / label sums), so the
#: same forest; quality: held-out R^2 unchanged. Cost: one row-major copy of X per fit.
#: (Not the deleted `MOJOLEARN_ET_RANGE_TILED` / `MOJOLEARN_ET_SCORE_TILED` force knobs, which were removed
#: unmeasured on 2026-11-15 and stay refused; this is the pair together, the `fast` default.)
comptime FAST_ET_TILED_SEARCH = (
    FAST_BUILD
    and not TARGET_HAS_APPLE_GPU
)
