# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The switch of the resampling family's `fast` routes (resample/fast_apple.mojo), moved unchanged out of that
fast-only module so that resample/estimator.mojo, which every build reads, can test it without importing the
fast-only module. resample/fast_apple.mojo reads it from here too."""

from core.classical_fast_nvamd import CF_RESAMPLE_FAST_APPLE
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

#: FAST on Apple only. IDENTICAL (and every other vendor) compiles the old
#: code in `resample/estimator.mojo`; nothing below is instantiated there.
#: Each switch is a build-time define on top of this (estimator.mojo,
#: `RESAMPLE_FAST_*`).
# lane fast-2-classical (2026-12-02): `or CF_RESAMPLE_FAST_APPLE` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime RESAMPLE_FAST_APPLE = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
) or CF_RESAMPLE_FAST_APPLE
