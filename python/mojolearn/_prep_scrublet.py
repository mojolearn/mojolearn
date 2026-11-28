# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Scrublet's connections (lane sc-scrublet-1, 2026-11-28).

`Scrublet` is defined in `_prep_stateless` (the native kind "sc_scrublet" of the stateless prep owner). Its fit
calls, natively and with the GIL released, two tables other images publish when they are imported: the PCA
owned-fit table (`_mojolearn_decomp`, or its CPU column) and the neighbors table's exact search (`_mojolearn`, or
its CPU column), with the key of the estimator's x_prep image (bindings/prep_scrublet_run.mojo). This module
connects those bindings at import, so they are loaded before the first fit; the public name is read through it
(`_expansion_prep._EXPORTS`), and no other prep class's import loads them.
"""
from ._prep_stateless import Scrublet
from . import _native_family_bridge

# glue: import-time connection of the bindings whose native tables the fit reads
_native_family_bridge.connect_bindings("_mojolearn_decomp", "_mojolearn")

__all__ = ["Scrublet"]
