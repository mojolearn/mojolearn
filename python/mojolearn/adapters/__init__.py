# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# Verification: run_torch and the MAX adapter (adapters/, python/mojolearn/adapters/, the wheels'
# _adapters/) are the SAME API in another format: front-ends over the kernels the Python API calls,
# computing nothing of their own. They get NO identity lanes, NO verifier rows and NO sabotage arms
# (Andrew, 2026-10-24; AGENTS.md "Framework adapters are the same API in another format"). Their
# qualification is the installed-wheel smoke on each vendor (tools/adapter_wheel_smoke.py, run by
# the release gate).
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1; mojolearn.adapters.torch
# is now an ImportError naming the replacement; code recoverable at 1c4c1c3b4b.
# Restore: ~/mojolearn-evidence/experiments-removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md).
"""Optional framework and data-format adapters.

``mojolearn.import_model(path).run_torch`` executes an exported graph with
PyTorch tensors. ``mojolearn.adapters.max`` gives a MAX graph whole-model
training as the ``mojolearn_train`` and ``mojolearn_train_resume``
operations; its files ship in the mojolearn GPU wheels.

Importing ``mojolearn`` never imports PyTorch or MAX: each adapter loads only
when its module is imported, and refuses with an install hint when its
framework is missing (``pip install "mojolearn[torch]"``,
``pip install "mojolearn[max]"``).
"""

__all__ = []
