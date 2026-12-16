# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The build gate of MiniBatchKMeans' FAST device step groups (`x_cluster/minibatch_fast.mojo`).

A leaf every build reads (the host column too: it imports no device module):
the driver (`x_cluster/minibatch.mojo`), the zero-copy entry
(`x_cluster/minibatch_ptr.mojo`) and the device ops test the constant at
compile time; `x_cluster/device_ops.mojo` names the fast module only inside
the taken branch, so an identical build never reads `minibatch_fast.mojo`.
"""
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.classical_fast_nvamd import CF_MINIBATCH_DEV
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

# Default in FAST on Apple since the M3 A/B (lane/apple-fast-cluster aaef7b261,
# n=1, Istella): minibatch-kmeans 388 -> 352 ms, silhouette .1167 -> .1182.
# TOMBSTONE: MOJOLEARN_X_CLUSTER_FAST_MINIBATCH_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at 336732d51d.
# Restore: git apply experiments/removed/MOJOLEARN_X_CLUSTER_FAST_MINIBATCH_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-classical (2026-12-02): `or CF_MINIBATCH_DEV` opens the resident step groups on the NVIDIA and AMD
# fast set by default (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
# The zero-copy input (MBK_ZEROCOPY, x_cluster/minibatch_ptr.mojo) keeps its own Apple term: unified memory only.
comptime MINIBATCH_FAST_DEV = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_MINIBATCH_DEV
