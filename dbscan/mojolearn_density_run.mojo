# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN pieces of `bindings/_mojolearn_density.mojo` (DBSCAN, KernelDensity and
the labeled-reference queries of DBSCAN and AgglomerativeClustering, release
family cluster): the device context slot. Typed Mojo only, no Python import
(tools/python_free_dirs.sh).

Lane binding-split-2 (2026-11-28): the slot is the estimators binding's
(glm/mojolearn_estimators_run.mojo `_DEVCTX_SLOT`), by the same string: one
named SharedSlot per process whichever binary creates it
(core/neural_context.mojo), so these entries launch on the context they
launched on in that binding, and this binding does not compile the linear
closure to read one constant."""
from checks.numerics import GLOBAL_NUMERIC_MODE as _DEVCTX_MODE, NUMERIC_IDENTICAL as _DEVCTX_IDENTICAL

comptime _DEVCTX_SLOT = "MojolearnEstimatorsContextIdenticalV3" if _DEVCTX_MODE == _DEVCTX_IDENTICAL else "MojolearnEstimatorsContextFastV3"
