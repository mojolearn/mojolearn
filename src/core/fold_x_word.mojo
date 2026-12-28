# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FOLD X WORD's numbering (core/fold_x_device.mojo), with no device import (lane vdf-scope-cluster3).

A member that hands its kernel entry a fold slot as a negative X address word needs only this numbering; the
device copy (`fold_x_fill`) and the store stay in core/fold_x_device.mojo. Kept apart so a member file shared by a
device image and its CPU-only host image (core/xneighbors_member.mojo, core/xcluster_member.mojo, through
core/member_fold_x.mojo) imports no max.gpu module for it.
"""

#: `fold_x_slot` of a host address word.
comptime FOLD_X_NONE = -1


#: how an executor writes an answer into a slot (lane w1041; core/fold_x_wide.mojo `fold_x_leave`, sequence/exec_trait.mojo
#: `leave`): four-byte words as they are (codes, labels, raw words); float32, a NaN the canonical word; float64 (two
#: words each) rounded once to float32; int64 (two words each) as int32
comptime LEAVE_WORDS = 0
comptime LEAVE_CANON = 1
comptime LEAVE_ROUNDED = 2
comptime LEAVE_INTS = 3


def fold_x_word(slot: Int) -> Int:
    """The X address word naming store slot `slot` (negative)."""
    return -(slot + 1)


def fold_x_slot(x_word: Int) -> Int:
    """The store slot a negative X address word names, else FOLD_X_NONE."""
    if x_word < 0:
        return -x_word - 1
    return FOLD_X_NONE
