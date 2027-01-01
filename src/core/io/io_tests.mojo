# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The tests of a slot's numbers that a few families make beside the finite one: below another column, an infinity, a
negative word."""
from core.device_route import DeviceRoute
from core.member_dtypes import MEMBER_F64
from core.abi.abi_core import MemberMatrix
from core.prep_entry_table import xp_transport_call
from core.store_entry_table import xp_store_ref
from core.xp_dev_tests import XP_DEV_BELOW, XP_DEV_INFINITE, XP_DEV_MARKS


def member_handoff_below(route: DeviceRoute, view: MemberMatrix, values: Int, strict: Bool) raises -> Bool:
    """Whether an element of the hand-off VIEW, a column of finite float32 or float64 words, is below its float64 word at the
    host address `values` (0: below 0), or, not `strict`, equal to it: tested on the device (XP_DEV_BELOW; lane w1132c).
    A survival fit's durations against 0 and against the entry times; one flag comes home."""
    var at: List[Int] = [values]
    return xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_BELOW, at,
                             [view.data, view.rows * view.cols, 1 if (view.dtype & 255) == MEMBER_F64 else 0,
                              1 if strict else 0]) != 0


def member_handoff_infinite(route: DeviceRoute, view: MemberMatrix) raises -> Bool:
    """Whether a float32 word of the hand-off VIEW is an infinity, tested on the device (XP_DEV_INFINITE; audit w1107a):
    asked by a kind that takes a NaN as a missing value, of an X that `member_handoff_finite` found not finite."""
    var store = xp_store_ref(route.mode, route.vendor)
    return xp_transport_call(store, XP_DEV_INFINITE, List[Int](), [view.data, view.rows * view.cols]) != 0


#: `member_handoff_marks`' bits (core/input_device.mojo DEVICE_MARK_*, restated: this module imports no device code)
comptime HANDED_NEGATIVE = 1
comptime HANDED_NONFINITE = 2


def member_handoff_marks(route: DeviceRoute, view: MemberMatrix) raises -> Int:
    """What the float32 words of the hand-off VIEW hold, tested on the device in one pass (XP_DEV_MARKS), for the kernels
    that read nonnegative words only: HANDED_NEGATIVE for a finite word below zero, HANDED_NONFINITE for a NaN or an
    infinity, both, or 0."""
    var store = xp_store_ref(route.mode, route.vendor)
    return xp_transport_call(store, XP_DEV_MARKS, List[Int](), [view.data, view.rows * view.cols])
