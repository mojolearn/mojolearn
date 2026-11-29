# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The bindings whose native tables Scrublet's fit reads, connected once at import.

The PCA owned-fit table (`_mojolearn_decomp`, or its CPU column) and the neighbors table's exact search
(`_mojolearn`, or its CPU column) are published by other families' images. This module names them and imports
nothing of the prep family, so it can be tracked as shared while `_prep_scrublet` (which imports the class from
`_prep_stateless`) stays in the prep family.
"""
from . import _native_family_bridge

# glue: import-time connection of the bindings whose native tables the fit reads
_native_family_bridge.connect_bindings("_mojolearn_decomp", "_mojolearn")
