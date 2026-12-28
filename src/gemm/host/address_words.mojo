# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""An operand's words from its address, refused when it is null: one body for the CPU column's typed products
(f64_host.mojo, mx_host.mojo, operand_host.mojo; lane w1078, 2026-12-28). Once an operand of a call. A leaf, no state."""


@always_inline
def gemm_words_at[T: DType](address: Int) raises -> MutPointer[Scalar[T], MutUntrackedOrigin]:
    if address == 0:
        raise Error("mojolearn: null buffer address")
    return MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=address)
