# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PHARMACOMETRICS LANE'S DOOR (lane final-py, 2026-11-29).

Owned by the `pmx` expansion lane (`host_surface.EXPANSION_LANES`, fragment `_surface_pmx.py`; lanes nlme-sim-1,
pkpd-unify-1). Every expansion lane has a door: the saved-model route merge
(`_classical_host._merge_expansion_doors`), the release smoke and the lane selector import `_expansion_<lane>` for
each lane, so a lane without this file stopped `_classical_host.load_all()` with ModuleNotFoundError. The lane's
public names live in `mojolearn.pharmacometrics`, so `__all__` is empty; it carries no saved-model formats.
"""

__all__ = ()
