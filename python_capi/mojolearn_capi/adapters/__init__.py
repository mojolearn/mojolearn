# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Front-ends that take another framework's objects and hand their arrays to the same Mojolearn estimators.

Each is imported by name and needs its framework installed; importing ``mojolearn`` imports none of them:

- ``adapters.anndata``: AnnData objects with Scanpy's and Squidpy's function and slot names (``pp``, ``tl``, ``gr``).
- ``adapters.mudata``: MuData objects, one modality at a time or on the joint slots.
- ``adapters.max``: MAX ``Buffer`` objects in and out: a host buffer read where it lies, a GPU buffer copied to the
  host once by MAX for an estimator, and copied once on the device (no host trip) for an imported program's run.
- ``adapters.torch``: names the Torch entry points (tensors are accepted by every estimator directly).

They compute and decide nothing: every default, keyword mapping, input choice, refusal and output key comes from
the core (its tables, and for AnnData / MuData the core's plan of each call, ``mojolearn.adapters.single_cell``).
"""
# lane old-python-core (2026-12-08): the old package's mojolearn.adapters (bindings/mojolearn/adapters/, last held at
# 78147d0095) moved here as front-ends over the generated package; the AnnData / MuData words are read from
# _generated_adapters.FRAMEWORK_ADAPTERS (core/schema/adapters/*.json), never typed here.
__all__ = []
