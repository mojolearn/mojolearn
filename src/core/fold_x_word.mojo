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

#: what `fold_x_wide_word` lowers a slot's word by: more slots than a process makes
comptime FOLD_X_WIDE = 1 << 40


#: how an executor writes an answer into a slot (lane w1041; core/fold_x_wide.mojo `fold_x_leave`, sequence/exec_trait.mojo
#: `leave`): float32 words as they are; float32, a NaN the canonical word; float64 (two words each) rounded once to
#: float32
comptime LEAVE_WORDS = 0
comptime LEAVE_CANON = 1
comptime LEAVE_ROUNDED = 2


def fold_x_word(slot: Int) -> Int:
    """The X address word naming store slot `slot` (negative)."""
    return -(slot + 1)


def fold_x_slot(x_word: Int) -> Int:
    """The store slot a negative X address word names, else FOLD_X_NONE."""
    if x_word < 0:
        return (-x_word - 1) & (FOLD_X_WIDE - 1)
    return FOLD_X_NONE


def fold_x_wide_word(slot: Int) -> Int:
    """The address word naming a slot of FLOAT64 words (lane w1132c), two of the store's words each, low word first: below
    every `fold_x_word`. `fold_x_slot` reads both; only an entry that computes in float64 is given one
    (core/fold_x_wide.mojo, the one reader and writer of its words)."""
    return -(slot + 1) - FOLD_X_WIDE


def fold_x_is_wide(x_word: Int) -> Bool:
    return x_word < -FOLD_X_WIDE
