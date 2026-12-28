# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w1052, 2026-12-28). No import, no state: one
constant, imported by its producer (metrics/msel_scorer_run.mojo) and by core/member_notice_text.mojo (its category and
words) only. Operand a: how many curves of an average_precision scorer had no positive row, one warning each."""

comptime MEMBER_NOTICE_NO_POSITIVE = 63  # 61 and 62 are MEMBER_NOTICE_MCD_RANK and MEMBER_NOTICE_MCD_ROSE
