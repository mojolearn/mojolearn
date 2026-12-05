# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Removed: the registered PyTorch training operator.

``torch.ops.mojolearn.train`` and this module's ``ops``, ``library_path``
and ``native_library_path`` were removed. Train a model with
``mojolearn.Sequential(...).compile(...).fit(x, y)`` and continue a fit with
``fit(..., resume=True)``. Run an exported model on PyTorch tensors with
``mojolearn.import_model(path).run_torch(*tensors)``.
"""
# TOMBSTONE: torch.ops.mojolearn.train (removed API: the registered PyTorch operator, its C++ registration
# mojolearn_torch.so and this module's ops / library_path / native_library_path) deleted 2026-11-30 by lane
# torch-op-retire-1 (Andrew, 2026-11-30); code recoverable at 1c4c1c3b4b.
# Restore: git apply experiments/removed/torch_ops_mojolearn_train.patch (docs/TOMBSTONES.md
# "torch.ops.mojolearn.train").
# Importing the module refuses with the replacement, so an old `from mojolearn.adapters import torch` fails by name
# instead of with an AttributeError later. (mojolearn.adapters.max is now the MAX format converter, max-converter-1.)

raise ImportError(
    "mojolearn.adapters.torch was removed: the registered operator torch.ops.mojolearn.train is retired. "
    "Train with mojolearn.Sequential(...).compile(...).fit(x, y) and continue a fit with fit(..., resume=True); "
    "run an exported model on PyTorch tensors with mojolearn.import_model(path).run_torch(*tensors).",
    name="mojolearn.adapters.torch")
