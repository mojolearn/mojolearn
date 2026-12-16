# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The build gate of BisectingKMeans' FAST zero-copy entry (`x_cluster/bisect_fast.mojo`).

A leaf every build reads: `x_cluster/device_execution.mojo` tests the constant
at compile time and names the fast module only inside the taken branch, so an
identical build never reads `bisect_fast.mojo`.
"""
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

# TOMBSTONE: MOJOLEARN_BISECT_FAST_ZEROCOPY_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at a8d747b743.
# Restore: git apply experiments/removed/MOJOLEARN_BISECT_FAST_ZEROCOPY_OFF.patch; record in docs/TOMBSTONES.md.
comptime BISECT_FAST_ZEROCOPY = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
)  # FAST + Apple default since the M3 A/B clus3-bisect-zc-istella (n=1):
# bisecting-kmeans istella 2033 -> 848 ms (-58.3%), silhouette .1183 identical
