# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What the decomposition tables admit of a request before a run, once an array: a float32 address that is never null,
a dimension that fits the kernels' 32-bit words. A leaf."""
from x_decomp.cells import F32Ptr


def xd_f32(address: Int) raises -> F32Ptr:
    """A host float32 buffer, never null."""
    if address == 0:
        raise Error("x_decomp: null float32 buffer address")
    return F32Ptr(unsafe_from_address=address)


def xd_dimension(value: Int) raises:
    if value < 0 or value > 2147483647:
        raise Error("x_decomp: dimension out of range")
