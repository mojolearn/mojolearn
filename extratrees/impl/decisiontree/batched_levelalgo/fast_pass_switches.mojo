# SPDX-License-Identifier: Apache-2.0
"""ExtraTrees builder `fast` pass (lane fast-trees, 2026-12-02): fast-only candidate, default OFF.

False unless the build is `fast` off Apple AND `-D MOJOLEARN_ET_FAST_TILED_SEARCH` is given, so every `identical`
build reads False and keeps `ET_RANGE_TILED` / `ET_SCORE_TILED` as they were (identical code, bits and bytes
unchanged). Row: docs/apple-fast/EXPERIMENTS.md, docs/plans/FAST_PASS_AB_QUEUE_2026-12-02.tsv (A/B owed).
NOT COMPILED — NOT MEASURED.
"""

from std.sys.compile import is_defined
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

#: The two tiled search kernels (`node_feature_range_tiled_kernel`, `node_feature_score_reg_tiled_kernel`) over a
#: row-major X, which Apple (both modes) and IDENTICAL NVIDIA/AMD (`IDN_ET_TILED_SEARCH`) take and `fast`
#: NVIDIA/AMD did not: a fit that samples at least half its features (`ensure_row_major`'s `2k >= n_cols` gate,
#: the regressors at max_features 1.0) reads each row id and label once per `ET_FEATURE_TILE` features instead of
#: once per feature. Apple M4 1M rows, 100 trees: taxireg 20.7 -> 6.4 s, Istella-S regression 182.6 -> 87.6 s,
#: model hashes unchanged. Same thresholds and scores (a range fold and integer counts / label sums), so the
#: same forest; quality metric: held-out R^2 beside the time. Cost: one row-major copy of X per fit.
#: (Not the deleted `MOJOLEARN_ET_RANGE_TILED` / `MOJOLEARN_ET_SCORE_TILED` force knobs, which were removed
#: unmeasured on 2026-11-15 and stay refused; this arm is the pair together, `fast` only.)
comptime FAST_ET_TILED_SEARCH = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and not TARGET_HAS_APPLE_GPU
    and is_defined["MOJOLEARN_ET_FAST_TILED_SEARCH"]()
)
