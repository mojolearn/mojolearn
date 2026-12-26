# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW A GIVEN CATEGORY OR DROP VALUE OF AN ENCODER WAS WRITTEN (lane w938). x_prep/prep_schema_hooks.mojo writes each as
the words `[flag, value, m, the m codepoints of its str()]` and x_prep/prep_member.mojo reads them; the flags are here,
apart, so the front's hooks compile no encoder. Words only."""

#: a number, its float() in `value`
comptime ENC_GIVEN_NUMBER = 0
#: a missing value: a float NaN, or None
comptime ENC_GIVEN_MISSING = 1
#: a text that is no number
comptime ENC_GIVEN_TEXT = 2
#: a text float() reads as a number, in `value`: a column of numbers takes it as that number, a column of texts as text
comptime ENC_GIVEN_TEXT_NUMBER = 3
