# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The switch of the resident RBFSampler fit_transform (kernel_methods/rbf_resident.mojo, fast-only), in a leaf
every build reads: kernel_methods/native_descriptor_dispatch.mojo tests it and publishes it in its flag word
without reading the fast-only module. No kernel and no launch. False in every identical build: its terms are
`GLOBAL_NUMERIC_MODE == NUMERIC_FAST` and CF_RBF_RESIDENT (core/classical_fast_nvamd.mojo, which has the term
`FAST_BUILD`). The TOMBSTONE lines of its deleted `_OFF` define stay in kernel_methods/rbf_resident.mojo."""
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.classical_fast_nvamd import CF_RBF_RESIDENT
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

# KM_FAST_RBF_RESIDENT, DEFAULT in FAST + Apple (lane/apple-fast-w2-kfeat):
# M3, one run per arm: rbf-sampler istella 93.4 -> 76.3 ms; w2-kfeat-rbf-q-r1
# PASS (byte-identical outputs). Main's two-call fit + transform stays the
# path of every other build.
# lane fast-classical (2026-12-02): `or CF_RBF_RESIDENT` opens it (and STAGED / PIPE, which follow it) on the
# NVIDIA and AMD fast set by default (fast default by
# reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo). The GEMM there is `_fast_vendor_gemm`, as on every column.
comptime KM_FAST_RBF_RESIDENT = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_RBF_RESIDENT
