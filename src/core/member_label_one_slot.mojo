# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Two word positions, read by the member that takes the label words (x_linear/xlinear_member.mojo) and written by
core/member_label_one.mojo, which explains them: a leaf, so the member's unit compiles none of the plan and label types."""

#: the first fit option word of a RidgeClassifierCV that holds the label words; word 0 is its `scoring`
comptime MEMBER_LABEL_ONE_WORD = 1
#: and of a LogisticRegressionCV (lane w999), whose own words are 0 to 4 (its `intercept_scaling` 3, its `random_state` 4)
comptime MEMBER_LABEL_ONE_WORD_LCV = 5
#: its `scoring`
comptime MEMBER_SCORING_WORD_LCV = 2
#: the word of a fitted LogisticRegressionCV's MEMBER_BLOCK_SCALARS that holds its `scoring`'s code (0: none), which its
#: `score` runs (core/member_score_labels.mojo `member_final_scorer`)
comptime MEMBER_LCV_SCORING_SCALAR = 5
