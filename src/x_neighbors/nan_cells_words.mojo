# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device NaN-cells op's route words and the KNNImputer fit's lean flag (lane untangle2-map, 2026-12-09): moved
unchanged out of x_neighbors/nan_cells_device.mojo, which imports every name back (its importers keep reading them
there). A leaf of the nbr stack (tools/ops/layering.json): it imports only core/ and checks/, so the cluster unit's
XNeighbors route words (cluster/member_route_rows_fam2d.mojo `fam2d_route_words`, once per construction) read the
lean flag without linking the device kernels of nan_cells_device.mojo. Words only; no state."""
from core.classical_fast_nvamd import CF_NC_FIT_LEAN_IDN, CF_NC_COLMISS_ONLY
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL
from core.accelerator_target import TARGET_HAS_APPLE_GPU


# lane/apple-fast-gap-manprep (2026-10-03): KNNImputer.fit needs only the
# column counts; the cell list (four scan kernels, a sync and the list's
# download) is the transform's. With colmiss_only=1 the op runs the column
# count kernel alone and stores their sum as the total (integer adds, the
# same count). FAST + Apple default since the M3 A/B gmp-imp-taxi (with
# TIE_MEAN); the full pass stays the path of every other build.
# TOMBSTONE: MOJOLEARN_XN_FAST_NAN_COLMISS_ONLY_OFF (old path, superseded by the FAST+Apple default) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at 51fa31eeda.
# Restore: git apply experiments/removed/MOJOLEARN_XN_FAST_NAN_COLMISS_ONLY_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_NC_COLMISS_ONLY` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime NC_COLMISS_ONLY = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_NC_COLMISS_ONLY


# FAST Apple default.
# M3 w2-knn-lean-gpu-taxi-r1: 2.2 -> 0.8 ms; knn-lean-gpu-v2 quality
# PASS: 31 arrays exact (transforms/flags/counts/total/empty refusal,
# wide all-missing/all-present and pool reuse). Measured sourcef9c5887a8.
# Both column counts and total use parallel GPU integer atomics; host does
# no count reduction. Synchronize before return/pool reuse. See EXPERIMENTS.
# TOMBSTONE: MOJOLEARN_XN_FAST_NAN_FIT_LEAN_GPU_OFF (old path: the host count reduction of the FAST Apple KNNImputer fit; EXP:1049 DEFAULT) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at d91ea2daf9.
# Restore: git apply experiments/removed/MOJOLEARN_XN_FAST_NAN_FIT_LEAN_GPU_OFF.patch; record in docs/TOMBSTONES.md.
comptime _NC_FIT_LEAN_FAST = NC_COLMISS_ONLY

# lane/neighbors-small-ports (2026-10-11, idea D3): -D MOJOLEARN_IDN_NC_FIT_LEAN admits
# the same lean fit on IDENTICAL (default off, OPEN). Structural reason: KNNImputer.fit
# needs only the per-column NaN counts and their total; today's IDENTICAL fit runs the
# full n x d cell compaction (five kernels, a host sync and the cell list's D2H). The
# lean op's outputs are integer counts summed by atomics (order-free), so the words
# equal the full pass on NVIDIA, AMD and the host binding alike. Not keyed on any
# shape. Expected knn-imputer istella NV 83 -> ~15 ms, AMD 25 -> ~6 ms.
#: PROMOTED to the IDENTICAL default 2026-10-11 (lane/w2-decide-algos, same-box A/B on main c8ef6c66d,
#: one run per arm, NV L40S / AMD MI325X, digests NV==AMD): knn-imputer istella 0.093 (NV 0.099, AMD
#: 0.087); nearest-centroid 1.00/1.05 untouched; same bits; runs v0105/a1687 vs A v0104/a1686,
#: v0103/a1685 vs A v0102/a1684.
# TOMBSTONE: MOJOLEARN_IDN_NC_FIT_LEAN_OFF (old path: the full cell compaction in the IDENTICAL KNNImputer fit; EXP:2049 KEEP, promoted 2026-10-11 on NVIDIA and AMD) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 5ff291e065.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_NC_FIT_LEAN_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_NC_FIT_LEAN_IDN` gives the NVIDIA and AMD fast set this route too (it is faster
# than what fast ran; fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime _NC_FIT_LEAN_IDN = (GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL) or CF_NC_FIT_LEAN_IDN
comptime NC_FIT_LEAN = _NC_FIT_LEAN_FAST or _NC_FIT_LEAN_IDN


def nc_fit_lean() -> Int:
    """1 when this binary's fit-time count op ignores the cell list (the
    Python layer then passes a one-slot one)."""
    comptime if NC_FIT_LEAN:
        return 1
    return 0
