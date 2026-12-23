# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NAME OF THE STRUCTURED SOLVES' DEVICE CONTEXT (lane w785), a leaf: decomposition/tridiag_fn_run.mojo's launches and
those of every module that shares its context (interpolate/run.mojo) run on it, and an entry of another family that is lent
memory of such a run (x_neighbors/spatial_dev.mojo) runs that one call on it too: a buffer made under one name is read
under the same name (core/neural_context.mojo). No state."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL

comptime STRUCTURED_CTX_SLOT = ("MojolearnLinalgTridiagContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                                else "MojolearnLinalgTridiagContextFastV1")
