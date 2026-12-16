# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The build gate of the fused top-k k-NN arm (`fast_topk_knn.mojo`).

A leaf every build reads: the dispatch in `knn_brute_force.mojo` tests the
constant at compile time and names the arm's module only inside the taken
branch, so an identical build never reads `fast_topk_knn.mojo`.
"""

from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

# TOMBSTONE: MOJOLEARN_KNN_FAST_TOPK_OFF (old path beside the Apple FAST default, no A/B row) deleted 2026-11-15 by lane/expdel2-12-cluster; code recoverable at 22513d08dc.
# Restore: git apply experiments/removed/MOJOLEARN_KNN_FAST_TOPK_OFF.patch; record in docs/TOMBSTONES.md.
comptime FAST_TOPK_KNN_ENABLED = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
