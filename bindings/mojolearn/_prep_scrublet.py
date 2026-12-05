# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Scrublet's public name (lane sc-scrublet-1, 2026-11-28).

`Scrublet` is defined in `_prep_stateless` (the native kind "sc_scrublet" of the stateless prep owner). Its fit
calls, natively and with the GIL released, the PCA and neighbors tables other families' images publish; the shared
module `_scrublet_tables` connects those bindings at import, so they are loaded before the first fit. The public
name is read through this module (`_expansion_prep._EXPORTS`), and no other prep class's import loads them.
"""
from ._prep_stateless import Scrublet
from . import _scrublet_tables  # noqa: F401 - connects the PCA and neighbors bindings the fit reads, once

__all__ = ["Scrublet"]
