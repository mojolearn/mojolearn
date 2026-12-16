# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The build gate of MeanShift's FAST (seed, row chunk) grid (`x_cluster/meanshift_fast.mojo`).

A leaf every build reads: `x_cluster/device_ops.mojo` tests the constant at
compile time and names the fast module only inside the taken branch, so an
identical build never reads `meanshift_fast.mojo`.
"""
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.classical_fast_nvamd import CF_MEANSHIFT_FAST_GRID
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

# Default in FAST on Apple since the M3 A/B (lane/apple-fast-cluster aaef7b261,
# n=1, Istella): meanshift 52.1 -> 34.9 ms, n_clusters 12 and silhouette
# .4035 unchanged.
# TOMBSTONE: MOJOLEARN_X_CLUSTER_FAST_MEANSHIFT_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at 2255b408f8.
# Restore: git apply experiments/removed/MOJOLEARN_X_CLUSTER_FAST_MEANSHIFT_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_MEANSHIFT_FAST_GRID` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime MEANSHIFT_FAST_GRID = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_MEANSHIFT_FAST_GRID
