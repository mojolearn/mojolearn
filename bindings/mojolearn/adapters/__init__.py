# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Verification: run_torch and the data-format front-ends (bindings/mojolearn/adapters/) are the SAME API in
# another format: front-ends over the kernels the Python API calls,
# computing nothing of their own. They get NO identity lanes, NO verifier rows and NO sabotage arms
# (Andrew, 2026-10-24; AGENTS.md "Framework adapters are the same API in another format"). Their
# qualification is the installed-wheel smoke on each vendor (tools/adapter_wheel_smoke.py, run by
# the release gate).
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1; mojolearn.adapters.torch
# is now an ImportError naming the replacement; code recoverable at 1c4c1c3b4b.
# Restore: git apply experiments/removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md).
# TOMBSTONE: mojolearn_train (removed API: the MAX operations) deleted 2026-11-30 by lane torch-op-retire-1;
# mojolearn.adapters.max is now an ImportError naming the replacement; code recoverable at 7cdd03cf00.
# Restore: git apply experiments/removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md).
"""Optional framework and data-format adapters.

``mojolearn.import_model(path).run_torch`` executes an exported graph with
PyTorch tensors. ``mojolearn.adapters.max`` converts MAX buffers to arrays and
results back to MAX buffers. ``mojolearn.adapters.anndata`` and
``mojolearn.adapters.mudata`` run estimators on AnnData and MuData objects, and
``mojolearn.adapters.medimage`` reads and writes NIfTI and DICOM images.

Importing ``mojolearn`` never imports PyTorch, MAX or a data-format package:
each adapter loads only when its module is imported, and refuses with an install
hint when its package is missing (for example ``pip install "mojolearn[anndata]"``
or ``pip install max``).
"""

__all__ = []
