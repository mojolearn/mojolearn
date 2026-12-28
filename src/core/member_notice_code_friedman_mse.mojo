# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w1048, 2026-12-28). No import, no
state: one constant, imported by its producer (ensemble/forest_member_run.mojo `_fit`) and by
core/member_notice_text.mojo (its category and words) only."""

#: A tree or forest regressor fitted with criterion='friedman_mse' (DecisionTreeRegressor, ExtraTreeRegressor,
#: RandomForestRegressor, ExtraTreesRegressor): scikit-learn 1.9 deprecates the word and computes squared_error's
#: splits ("both were always equivalent"); the fit is squared_error's and this is scikit-learn's FutureWarning
#: (sklearn/tree/_classes.py DecisionTreeRegressor.__init__, sklearn/ensemble/_forest.py; scikit-learn raises it at
#: construction, this library at the fit, where a state's notices are made). a, b unused.
comptime MEMBER_NOTICE_FRIEDMAN_MSE = 70
