# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Removed: the registered PyTorch training operator.

``torch.ops.mojolearn.train`` and this module's ``ops``, ``library_path`` and ``native_library_path`` were removed.
Train a model with ``mojolearn.nn.Sequential(...).configure(...).fit(x, y)`` and continue a fit with
``fit(..., resume=True)``. PyTorch tensors in host memory are accepted by every estimator and by an imported model's
``run`` as they are (read through their detached view, without a copy).
"""
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1; code recoverable at
# 1c4c1c3b4b. Restore: ~/mojolearn-evidence/experiments-removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md
# "torch.ops.mojolearn.train").
# lane old-python-core (2026-12-08): the old package's refusal module (bindings/mojolearn/adapters/torch.py, last held
# at 78147d0095) moved here, so an old `from mojolearn.adapters import torch` fails by name. Lane forms-c:
# ImportedProgram.run_torch takes CUDA / ROCm tensors on the library's GPU as the caller's device arrays
# (capi MOJOLEARN_LAYOUT_DEVICE; runtime `_torch_run`), as the old door's GPU-0 device buffers did.

raise ImportError(
    "mojolearn.adapters.torch was removed: the registered operator torch.ops.mojolearn.train is retired. "
    "Train with mojolearn.nn.Sequential(...).configure(...).fit(x, y) and continue a fit with fit(..., resume=True); "
    "host PyTorch tensors are accepted as they are by every estimator and by mojolearn.import_model(path).run().",
    name="mojolearn.adapters.torch")
