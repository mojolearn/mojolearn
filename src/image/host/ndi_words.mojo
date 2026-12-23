# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ndimage's host loops' ONE way from an owned list to the words their tasks share (lane w753a, 2026-12-23). The bodies
take pointers because the kernels run the same ones, and a pass' tasks write one list by ranges of their own, which a
span borrowed for writing cannot be split into. Every caller names its list again after the last pass that reads it."""


@always_inline
def ndi_words[T: DType](held: List[Scalar[T]]) -> MutPointer[Scalar[T], MutAnyOrigin]:
    return held.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
