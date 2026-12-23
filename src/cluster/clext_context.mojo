# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The name of the process context that NeighborhoodComponentsAnalysis (cluster/nca_device.mojo) and the space trees
(cluster/space_tree_device.mojo) share: one word, apart from both, so that a unit that asks a tree does not compile the
other's objective and its L-BFGS. The name is fixed; no state here."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

comptime NCA_DEVCTX_SLOT = (
    "MojolearnNcaContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnNcaContextFastV1"
)
