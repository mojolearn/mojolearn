# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The switches of the `fast` row-tiled folds (x_prep/fastpt.mojo) and the op word its caller tests, moved unchanged out of that
fast-only module (audit w956a, 2026-12-27; x_prep/select_fast_switch.mojo's form) so that x_prep/device.mojo and
metricsfn/member_route_rows_fam2f.mojo, which every build reads, test them without importing it. x_prep/fastpt.mojo reads them
from here too; the switches' history and tombstones stay there."""
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from x_prep.pt_center import PT_SCORE_STABLE

comptime _FAST_APPLE = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
comptime PT_SCORE = _FAST_APPLE and PT_SCORE_STABLE
comptime PT_COLBATCH = _FAST_APPLE and PT_SCORE
#: SI_ONEPASS: FAST + Apple DEFAULT since lane/apple-fast-batchv (2026-10-03; x_prep/fastpt.mojo has the A/B)
comptime SI_ONEPASS = _FAST_APPLE
#: the bits `x_prep_ptimpute_flags` exports (registered only when nonzero): the member's layer shrinks the buffers the device no
#: longer touches by them
comptime PTIMPUTE_FLAGS = ((1 if PT_COLBATCH else 0)
                           + (8 if SI_ONEPASS else 0) + (32 if PT_SCORE_STABLE else 0))

comptime OP_PT_MAP = 105
