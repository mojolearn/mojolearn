# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN half of `bindings/msel_device.mojo` (wave 8 run split): the parallel
forest's device offset rebase (called by the GPU base image's parallel table).
Typed Mojo only: no Python import.

Lane untangle2-meta (2026-12-09): `pca_fit_fold_run` and `_mdx_f32_ptr` (no caller in the tree: the PCA fold fit is
x_decomp/pca_native_fold.mojo's direct call of decomposition/pca_fold.mojo `pca_fit_fold`) deleted with the import
of decomposition/pca_fold.mojo they alone needed; code recoverable at 80105c0e6e. This module is now a model_selection
leaf (the parallel family's one call per merge)."""
from model_selection.msel_device import device_rebase_offsets_i32
from core.neural_context import process_ctx
from model_selection.msel_device_x import MSEL_CONTEXT_SLOT

comptime _MSEL_SLOT = MSEL_CONTEXT_SLOT


def msel_rebase_offsets_i32_device_run(ra: Int, nr: Int, la: Int, p: Int, no: Int, d: Int) raises:
    """The parallel forest's merged int32 tree offsets, on the device. The
    GPU base image's parallel table entry (bindings/parallel_base_entry_device.mojo)
    calls it with the GIL released by its caller; the Python door
    `msel_rebase_offsets_i32` had no caller left once the parallel forest
    merge read the table (lane calltable-parallel-archive, 2026-11-11)."""
    if p < 1 or nr < 1 or no < 1 or ra == 0 or la == 0 or d == 0:
        raise Error("msel_rebase_offsets_i32: bad sizes")
    # the part lengths are k scalars (one per device shard): checked here
    var lens = MutPointer[Int64, MutAnyOrigin](unsafe_from_address=la)
    var total = 0
    var outs = 1
    for s in range(p):  # small-loop(p: one length per device shard): shard bookkeeping, not data
        var l = Int(lens.unsafe_load(s))
        if l < 1:
            raise Error("msel_rebase_offsets_i32: every part holds its leading offset")
        total += l
        outs += l - 1
    if total != nr or outs != no:
        raise Error("msel_rebase_offsets_i32: part lengths disagree with the sizes")
    var ctx = process_ctx[_MSEL_SLOT]()
    if not device_rebase_offsets_i32(ctx, ra, nr, la, p, no, d):
        raise Error("msel_rebase_offsets_i32: a merged offset leaves int32")
