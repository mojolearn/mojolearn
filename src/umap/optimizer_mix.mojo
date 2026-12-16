# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The counter mixer of UMAP's FAST Jacobi optimizer (`_mix`), cut unchanged
from `umap/optimizer_fast.mojo`.

A leaf every build may read: the fast-only optimizer imports it, and so does
the fixture-RNG gate (`checks/fixture_rng_gate.mojo`), which runs in every
build and therefore cannot name a fast-only module at module level.
"""


def _mix(value: UInt64) -> UInt64:
    var z = value + UInt64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)
