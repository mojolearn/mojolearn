# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The histogram scan and sibling subtraction, one body each for the device kernels
(kernel/histogram_utils.mojo `scan_histograms_kernel`, `substract_histograms_kernel`) and the host column
(gbdt/host/gbdt_oracle.mojo `_scan_histograms`, `_subtract_histograms`; lane one-body, 2026-12-02). No GPU import:
the CPU bindings import this file."""
from checks.numerics import ftz


@always_inline
def hist_scan_run(histogram: MutPointer[Float32, MutAnyOrigin], base: Int, folds: Int):
    """One (feature, leaf, stat)'s running prefix in place over its `folds` cells from `base`, ascending from +0.0.
    IDENTITY_PATHS ROW 10: the running prefix is both an intermediate and a stored seam (the score kernel reads every
    cell), flushed so a denormal crossing cannot split the vendors."""
    var running = Float32(0.0)
    for i in range(folds):  # one feature's folds, serial by nature (a prefix)
        running = ftz(running + histogram.unsafe_load(base + i))
        histogram.unsafe_store(base + i, running)


@always_inline
def hist_subtract_cell(histogram: MutPointer[Float32, MutAnyOrigin], from_off: Int, what_off: Int, weight_plane: Bool):
    """The larger sibling's cell in place: ftz(from - what), the weight plane (stat 0) clamped at 0.0 (theirs, and
    load-bearing: cancellation can drive a derived count slightly negative)."""
    var new_val = ftz(histogram.unsafe_load(from_off) - histogram.unsafe_load(what_off))
    if weight_plane:
        new_val = max(new_val, Float32(0.0))
    histogram.unsafe_store(from_off, new_val)
