# SPDX-License-Identifier: Apache-2.0
"""Front-ends that take another framework's objects and hand their arrays to the same Mojolearn estimators.

Each is imported by name and needs its framework installed; importing ``mojolearn`` imports none of them:

- ``adapters.anndata``: AnnData objects with Scanpy's and Squidpy's function and slot names (``pp``, ``tl``, ``gr``).
- ``adapters.mudata``: MuData objects, one modality at a time or on the joint slots.
- ``adapters.max``: MAX ``Buffer`` objects in and out, without a copy where the memory allows it.
- ``adapters.torch``: names the Torch entry points (tensors are accepted by every estimator directly).

They compute nothing: every default, keyword mapping and refusal text comes from the core's tables.
"""
# lane old-python-core (2026-12-08): the old package's mojolearn.adapters (bindings/mojolearn/adapters/, last held at
# 78147d0095) moved here as front-ends over the generated package; the AnnData / MuData words are read from
# _generated_adapters.FRAMEWORK_ADAPTERS (core/schema/adapters/*.json), never typed here.
__all__ = []
