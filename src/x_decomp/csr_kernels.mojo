# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The kernel of a CSR matrix times a dense one (x_decomp/csr_cells.mojo `csr_dot_cell`, one thread an output),
moved unchanged from x_decomp/csr_device.mojo. A leaf: the decomposition family's device module and the quasi-Newton
solver's sparse operand (glm/impl/qn/sparse_x.mojo) launch the same one, and the solver's library does not import the
decomposition family's pool for it."""
from core.launch_words import launch_tid
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.csr_cells import csr_dot_cell


def csr_mm_kernel(ptr: I32Ptr, idx: I32Ptr, val: F32Ptr, q: F32Ptr, dst: F32Ptr, rows32: Int32, l32: Int32):
    # kernel sizes cross as Int32 (Int is not DevicePassable; the form of x_decomp/device.mojo's kernels)
    var rows = Int(rows32)
    var l = Int(l32)
    var t = launch_tid()
    if t < rows * l:
        var r = t // l
        var j = t - r * l
        dst.unsafe_store(t, csr_dot_cell(ptr, idx, val, q, r, j, l))
