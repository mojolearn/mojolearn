# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One word position, read by the member that takes the label 1's word (x_linear/xlinear_member.mojo) and written by
core/member_label_one.mojo, which explains it: a leaf, so the member's unit compiles none of the plan and label types."""

#: the fit option word of a nested RidgeClassifierCV that holds the label 1's word; word 0 is its `scoring`
comptime MEMBER_LABEL_ONE_WORD = 1
