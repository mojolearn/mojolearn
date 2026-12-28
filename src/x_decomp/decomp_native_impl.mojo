# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed marshaling for the native decomposition owners
(x_decomp/mcd_run.mojo): the exact dtype casts of a host selection's 0 / 1
membership and of a +-1 label column, and the pivots' range check."""


def decomp_i32_to_f32(src: MutPointer[Int32, MutUntrackedOrigin], dst: MutPointer[Float32, MutUntrackedOrigin], n: Int):
    # one exact cast per mask entry (0 / 1)
    for i in range(n):
        dst[unsafe_offset=i] = src[unsafe_offset=i].cast[DType.float32]()


def decomp_f32_to_i32(src: MutPointer[Float32, MutUntrackedOrigin], dst: MutPointer[Int32, MutUntrackedOrigin], n: Int):
    # native output marshaling: one exact cast per label (+1.0 / -1.0)
    for i in range(n):
        dst[unsafe_offset=i] = src[unsafe_offset=i].cast[DType.int32]()


def decomp_piv_valid(src: MutPointer[Int32, MutUntrackedOrigin], n: Int) -> Bool:
    # native input validation: one row index in [0, n) per pivot
    for i in range(n):
        if src[unsafe_offset=i] < 0 or Int(src[unsafe_offset=i]) >= n:
            return False
    return True
