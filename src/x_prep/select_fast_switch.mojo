# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The switches of the `fast` f_regression / f_classif tiles (x_prep/select_fast.mojo) and the two op codes its
callers test, moved unchanged out of that fast-only module so that x_prep/device.mojo, which every build reads,
can test them without importing the fast-only module. x_prep/select_fast.mojo reads them from here too; the
switches' history and tombstones stay there."""

from core.classical_fast_nvamd import CF_SELECT_FAST_APPLE
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST

# lane fast-2-classical (2026-12-02): `or CF_SELECT_FAST_APPLE` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime SELECT_FAST_APPLE = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_SELECT_FAST_APPLE
comptime SELECT_FREG = SELECT_FAST_APPLE
comptime SELECT_FCLS = SELECT_FAST_APPLE

#: what a tile leaves in a column's p-value for the stage behind it to form (x_prep/score_tail.mojo; no p-value is negative)
comptime SCORE_TAIL_ASKED = Float32(-1)

#: the ops (bindings/mojolearn/_expansion_prep.py `_OPS`)
comptime OP_F_CLASSIF = 63
comptime OP_F_REGRESSION = 64
