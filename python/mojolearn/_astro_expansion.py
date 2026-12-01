# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# REGISTRATION (lane nf-orbit): the integrator renames this file to python/mojolearn/_expansion_astro.py (the lane may
# create only python/mojolearn/_astro_* files; astro/REGISTRATION.md).
"""THE ASTRO LANE'S DOOR.

Owned by the `astro` expansion lane (`host_surface.EXPANSION_LANES`, fragment `_surface_astro.py`; lane nf-orbit,
2026-12-01). Every expansion lane has a door: the saved-model route merge (`_classical_host._merge_expansion_doors`),
the release smoke and the lane selector import `_expansion_<lane>` for each lane. The lane's public functions live in
`mojolearn.astro`, so `__all__` is empty; it carries no saved-model formats and no host binding of its own.
"""
__all__ = ()
