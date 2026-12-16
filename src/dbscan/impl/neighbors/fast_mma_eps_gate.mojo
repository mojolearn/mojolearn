# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The build gate of DBSCAN's FAST matrix-unit epsilon neighborhood (`fast_mma_eps.mojo`).

A leaf every build reads: `epsilon_neighborhood.mojo` tests the constant at
compile time and names the fast module only inside the taken branch, so an
identical build never reads `fast_mma_eps.mojo`.
"""

from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

# TOMBSTONE: MOJOLEARN_DBSCAN_FAST_MMA_OFF (old path beside the Apple FAST default, no A/B row) deleted 2026-11-15 by lane/expdel2-10-cluster; code recoverable at 099ec7d1ef.
# Restore: git apply experiments/removed/MOJOLEARN_DBSCAN_FAST_MMA_OFF.patch; record in docs/TOMBSTONES.md.
comptime FAST_MMA_EPS_ENABLED = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
