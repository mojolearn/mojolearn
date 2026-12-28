# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w1001, 2026-12-28). No import, no state: one
constant, imported by its producer (model_selection/msel_search_run.mojo) and by core/member_notice_text.mojo (its category
and words) only."""

#: A search fitted with sample_weight one of whose scorers takes none: scikit-learn's UserWarning "The scoring .. does not
#: support sample_weight, .." (sklearn/model_selection/_search.py `_check_scorers_accept_sample_weight`, scikit-learn
#: 1.9.1). a, b unused.
comptime MEMBER_NOTICE_SCORE_UNWEIGHTED = 54
