# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The forests' non-finite refusal, one string for the GPU bindings
(`ensemble/device_layout.mojo`'s device scan) and the CPU-only install
(`ensemble/host/rf_oracle.mojo`'s host scan). No code: importing it pulls
neither host threads nor device code into the importer. (The refusal of a NaN alone, RF_NAN_REFUSAL, is gone: every
tree builder takes a NaN as a missing value, ensemble/missing_side.mojo.)"""

comptime RF_NONFINITE_REFUSAL = (
    "X contains NaN or infinity; the forest has no missing-value arm"
)
"""The forest data session's refusal (NaN or infinity), host and GPU
bindings alike: the text of ensemble/device_finite.mojo
FOREST_NONFINITE_REFUSAL and of the public doors' TREES_NONFINITE
(bindings/trees_public_inputs_door.mojo), which the doors match on."""
