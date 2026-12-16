# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""lane/apple-fast-kapprox: the KernelPCA resident switch (GPU binding).

FAST + Apple default for the validated RBF top-k route. Any other vendor or numeric mode
answers 0, and the Python layer asks the binding's constant before taking
that path, so IDENTICAL runs main's code. The chi2 samplers' device ops
(`-D MOJOLEARN_KAPPROX_DEVICE`) and SparseRandomProjection's one-launch draw
(`-D MOJOLEARN_SPARSE_RP_DEVICE`) were DROPPED-quality; their code is on
lane/apple-fast-kapprox @ 10d5a7970.
"""
from core.classical_fast_nvamd import CF_XN_KPCA_RESIDENT
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST


#: KernelPCA.fit resident on x_decomp's kit (one upload of X; the kernel
#: matrix, its centering and the top-k solve never leave the device):
#: KEEP, 2026-10-04, w2-w4d-kpca-{taxi,istella}, measured 34b4f6c72:
#: taxi 850.7 -> 127.5 ms; istella 919.5 -> 201.0 ms. w2-w4d-kpca-q
#: PASS: eigenvalue relative differences < 9.88e-7, subspace angles < 3.79e-6.
#: First read 0.1 ms in both arms; only internal kernel storage is resident.
#: Python limits the default to the measured RBF / auto top-k route.
#: FAST + Apple only. See docs/apple-fast/EXPERIMENTS.md (KPCA_RESIDENT).
# TOMBSTONE: MOJOLEARN_KPCA_RESIDENT_OFF (old path; the resident route is the measured FAST+Apple default) deleted 2026-11-15 by lane/expdel2-09-base; code recoverable at 8c0f2452a2.
# Restore: git apply experiments/removed/MOJOLEARN_KPCA_RESIDENT_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_XN_KPCA_RESIDENT` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime XN_KPCA_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_XN_KPCA_RESIDENT


def kpca_resident() -> Int:
    """1 when KernelPCA.fit takes the resident kit route. The binding
    (`bindings/_mojolearn_x_neighbors.mojo`) hands it to Python."""
    comptime if XN_KPCA_RESIDENT:
        return 1
    return 0
