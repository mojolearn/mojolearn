# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""IN WHICH ELEMENT TYPES AN ESTIMATOR'S METHOD IS LENT AN ARRAY WHERE IT LIES ON THE DEVICE (lane w1452). The state says what
its operation reads there, one word of bits (`asked`: capi/mojolearn_core_capi.mojo `_member_reads_inside`); these functions turn
the word into element types, a bit 1 << MEMBER_* each, 0: the array is read on the host. TWO CALLERS, ONE RULE: a Session, of
its tensors (autograd/ops_api.mojo `_member_reads`, whose statements these were), and the C entry, of a caller's own DLPack
tensors (capi/mojolearn_core_capi.mojo `_callers_placed`). A leaf; a few compares a question; no state."""
from core.member_dtypes import MEMBER_C64, MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.member_families import MEMBER_FAMILY_FFT


def member_lend_x_dtypes(family: Int, asked: Int, axes: Int, rounds: Bool = True) -> Int:
    """Of X, of `axes` axes. `rounds`: the argument is X itself, whose int32 and float64 numbers the call makes float32 rows on
    the device where bit 128 stands, rounded once as the host's cast rounds them."""
    if axes < 1 or (asked & 1) == 0:
        return 0
    if family == MEMBER_FAMILY_FFT:
        return (1 << MEMBER_F32) | (1 << MEMBER_C64)
    # (bits 512 and 16: a Prophet model's times, a vector read in any of its three widths; lane w1180)
    if (axes == 1 and (asked & (512 | 16)) == (512 | 16)) or ((asked & 128) != 0 and rounds):
        return (1 << MEMBER_F32) | (1 << MEMBER_F64) | (1 << MEMBER_I32)
    return (1 << MEMBER_F32) | (1 << MEMBER_F64) if (asked & 16) != 0 else 1 << MEMBER_F32


def member_lend_y_dtypes(asked: Int, one_column: Bool) -> Int:
    """Of a y that the operation reads beside its X, or alone: float32 and int32 (a second operand, bit 256: numbers,
    float32), and where bit 16 stands one column of float64."""
    var narrow = (1 << MEMBER_F32) | (0 if (asked & 256) != 0 else 1 << MEMBER_I32)
    return narrow | (1 << MEMBER_F64) if (asked & 16) != 0 and one_column else narrow


def member_lend_block_dtypes(name: String, axes: Int) -> Int:
    """Of the array `name` of a method whose rows and targets are its array block's (bit 64: the conformal wrappers, the
    explainers): a matrix of rows, a vector of targets; any other array is read on the host."""
    if name == "X" or name == "X_train" or name == "X_conformalize":
        return 1 << MEMBER_F32 if axes == 2 else 0
    if name == "y" or name == "y_train" or name == "y_conformalize":
        return (1 << MEMBER_F32) | (1 << MEMBER_I32) if axes == 1 else 0
    return 0
