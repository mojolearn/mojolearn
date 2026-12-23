# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w749). No import, no state: one
constant, imported by its producers (a member that computes a data-sized part on the CPU inside a GPU library) and by
core/member_notice_text.mojo (its category and words) only."""

#: A member computed a data-sized part on the CPU inside a GPU library (core/host_ran.mojo, the one form of words of
#: every family: "mojolearn <estimator>: <part> ran on the CPU for this GPU request: <why>"). a: the part
#: (core/host_ran.mojo HOST_RAN_PART_*); b unused. Never raised by the CPU library (its producers add it under
#: `comptime if HOST_RAN_REPORTS:`). One notice per fit or call, whatever the rows. A UserWarning.
#: (43 to 49 are left to the lanes written beside this one.)
comptime MEMBER_NOTICE_HOST_RAN = 50
