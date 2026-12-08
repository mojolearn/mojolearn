# SPDX-License-Identifier: Apache-2.0
"""Removed: the registered PyTorch training operator.

``torch.ops.mojolearn.train`` and this module's ``ops``, ``library_path`` and ``native_library_path`` were removed.
Train a model with ``mojolearn.Sequential(...).compile(...).fit(x, y)`` and continue a fit with
``fit(..., resume=True)``. PyTorch tensors in host memory are accepted by every estimator and by an imported model's
``run`` as they are (read through their detached view, without a copy).
"""
# TOMBSTONE: torch.ops.mojolearn.train (removed API) deleted 2026-11-30 by lane torch-op-retire-1; code recoverable at
# 1c4c1c3b4b. Restore: ~/mojolearn-evidence/experiments-removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md
# "torch.ops.mojolearn.train").
# lane old-python-core (2026-12-08): the old package's refusal module (bindings/mojolearn/adapters/torch.py, last held
# at 78147d0095) moved here, so an old `from mojolearn.adapters import torch` fails by name. The old
# ImportedProgram.run_torch (device tensors on GPU 0 as device buffers) is not served: the C library takes no device
# pointer from a caller yet (RESULT of lane old-python-core); a device tensor is refused in words by the runtime.

raise ImportError(
    "mojolearn.adapters.torch was removed: the registered operator torch.ops.mojolearn.train is retired. "
    "Train with mojolearn.Sequential(...).compile(...).fit(x, y) and continue a fit with fit(..., resume=True); "
    "host PyTorch tensors are accepted as they are by every estimator and by mojolearn.import_model(path).run().",
    name="mojolearn.adapters.torch")
