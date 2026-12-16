# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The switch of the `fast` HuberRegressor fit (x_linear/huber_fast.mojo), moved unchanged out of that
fast-only module so that x_linear/device.mojo, which every build reads, can test it without importing the
fast-only module. The switch's history and tombstones stay in x_linear/huber_fast.mojo."""

from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.classical_fast_nvamd import CF_HUBER_LBFGS
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

# lane fast-classical (2026-12-02): `or CF_HUBER_LBFGS` opens it on the NVIDIA and AMD fast set by default
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime HUBER_DEVICE_LBFGS = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_HUBER_LBFGS
