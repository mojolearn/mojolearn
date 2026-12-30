# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The chi2 samplers' FAST + Apple route words and their flag word (lane untangle2-map, 2026-12-09): moved unchanged
out of x_neighbors/kfeat_dev.mojo, which imports every name back (its importers keep reading them there). A leaf of
the nbr stack (tools/ops/layering.json): it imports only core/ and checks/, so the cluster unit's XNeighbors route
words (cluster/member_route_rows_fam2d.mojo `fam2d_route_words`, once per construction) read the flag word without
linking the device kernels of kfeat_dev.mojo. Words only; no state."""
from core.classical_fast_nvamd import CF_KFEAT_FAST_APPLE
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST


# lane fast-2-classical (2026-12-02): `or CF_KFEAT_FAST_APPLE` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime _KFEAT_FAST_APPLE = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_KFEAT_FAST_APPLE
# ACHI2_DEVSCAN: DEFAULT, size-gated at XN_ACHI2_DEVSCAN_MIN;
# istella 11.2 -> 4.4 ms, w2-w3kf-xn-q PASS (M3, ea6b2035e).
# TOMBSTONE: MOJOLEARN_XN_FAST_ACHI2_DEVSCAN_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at 327ba1435e.
# Restore: git apply experiments/removed/MOJOLEARN_XN_FAST_ACHI2_DEVSCAN_OFF.patch; record in docs/TOMBSTONES.md.
comptime XN_FAST_ACHI2_DEVSCAN = _KFEAT_FAST_APPLE
# TOMBSTONE: MOJOLEARN_XN_FAST_SCHI2_MOJO_MT_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at 0d5b3201e0.
# Restore: git apply experiments/removed/MOJOLEARN_XN_FAST_SCHI2_MOJO_MT_OFF.patch; record in docs/TOMBSTONES.md.
comptime XN_FAST_SCHI2_MOJO_MT = _KFEAT_FAST_APPLE
# SCHI2_LAZYW: DEFAULT (with SCHI2_MOJO_MT):
# skewed-chi2 taxi 1.8 -> 0.4 ms, istella 2.1 -> 0.9 ms, w2-w3kf-xn-q PASS
# (M3, ea6b2035e). Its transform half (`kfeat_schi2_transform`) is the live route; every fit is the device draw.
# TOMBSTONE: MOJOLEARN_XN_FAST_SCHI2_LAZYW_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-01-cluster; code recoverable at 4cb9cbfa18.
# Restore: git apply experiments/removed/MOJOLEARN_XN_FAST_SCHI2_LAZYW_OFF.patch; record in docs/TOMBSTONES.md.
comptime XN_FAST_SCHI2_LAZYW = XN_FAST_SCHI2_MOJO_MT
comptime XN_KFEAT_ANY = XN_FAST_ACHI2_DEVSCAN or XN_FAST_SCHI2_MOJO_MT


def kfeat_flags() -> Int:
    """bit 1 ACHI2_DEVSCAN, bit 2 SCHI2_MOJO_MT, bit 4 SCHI2_LAZYW (0 on
    every other build)."""
    var f = 0
    comptime if XN_FAST_ACHI2_DEVSCAN:
        f |= 1
    comptime if XN_FAST_SCHI2_MOJO_MT:
        f |= 2
    comptime if XN_FAST_SCHI2_LAZYW:
        f |= 4
    return f
