# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Removed: the MAX training operations.

The MAX custom operations ``mojolearn_train`` and ``mojolearn_train_resume``
and this module's ``custom_extensions``, ``native_library_path`` and
``parameters`` were removed. Train a model with
``mojolearn.Sequential(...).compile(...).fit(x, y)`` and continue a fit with
``fit(..., resume=True)``. Pass MAX data in and out as arrays:
``buffer.to_numpy()`` into the call, ``max.driver.Buffer.from_dlpack(result)``
out of it.
"""
# TOMBSTONE: mojolearn_train (removed API: the MAX operations mojolearn_train / mojolearn_train_resume, the package
# mojolearn_ops.mojoc, the C ABI library libmojolearn_adapter.so and this module's custom_extensions /
# native_library_path / parameters) deleted 2026-11-30 by lane torch-op-retire-1 (Andrew, 2026-11-30); code
# recoverable at 6a373929e3.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/max_ops_mojolearn_train.patch (docs/TOMBSTONES.md
# "mojolearn_train").
# Importing the module refuses with the replacement, so an old `from mojolearn.adapters import max` fails by name.
# Kept from adapters/max_ops/__init__.mojo and adapters/native/operation.mojo (deleted with the MAX operations; the
# record is permanent, AGENTS.md "Deleting an experiment"):
# TOMBSTONE: torch.ops.mojolearn.operation, the MAX ops mojolearn_matmul / mojolearn_relu / mojolearn_operation0..3 and the
# native mojolearn_adapter_operation* entries over run_operation (removed API: whole-model only) deleted 2026-10-24 by
# 761a927d6 and the commits after it on lane/adapters-whole-model-20261024; code recoverable at 761a927d6^ (= b022e2ea5).
# Restore: no patch (removed API, not an experiment define); check the files out of b022e2ea5 (docs/TOMBSTONES.md,
# "Framework adapter per-operation surfaces").

raise ImportError(
    "mojolearn.adapters.max was removed: the MAX operations mojolearn_train and mojolearn_train_resume are retired. "
    "Train with mojolearn.Sequential(...).compile(...).fit(x, y) and continue a fit with fit(..., resume=True); "
    "pass MAX data as arrays (buffer.to_numpy() in, max.driver.Buffer.from_dlpack(result) out).",
    name="mojolearn.adapters.max")
