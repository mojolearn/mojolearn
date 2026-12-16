# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The MultiOutputRegressor(Ridge) route switch `MULTIOUT_RIDGE` (lane untangle-series-stats, 2026-12-09): moved
unchanged out of glm/impl/ridge_multi.mojo, which imports it back. A layering leaf of the classical family
(tools/ops/layering.json): it imports only the floor and checks/, so the meta estimator's vote admission
(ensemble/meta_admit_vote.mojo) reads the compile-time switch without linking the ridge multi kernels. No state, no
run-time cost (a comptime Bool).
"""
from core.classical_fast_nvamd import CF_MULTIOUT_RIDGE
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

#: the route: FAST + Apple, the default since the M3 A/B (lane/apple-fast-meta
#: 18b4150df, taxi MultiOutputRegressor(Ridge) 163.0 -> 53.2 ms, r2 .604241 ->
#: .604240; EXP:244 KEPT 24ed76679).
# TOMBSTONE: MOJOLEARN_MULTIOUT_RIDGE_OFF (old path of the FAST Apple default, EXP:244; promoted on Apple M3 only, FAST is Apple only so no NVIDIA/AMD A/B is owed) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at 7866bd9303.
# Restore: git apply experiments/removed/MOJOLEARN_MULTIOUT_RIDGE_OFF.patch; record in docs/TOMBSTONES.md.
# lane fast-2-classical (2026-12-02): `or CF_MULTIOUT_RIDGE` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime MULTIOUT_RIDGE = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_MULTIOUT_RIDGE
