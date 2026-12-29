# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w1090h). No import, no state: one
constant, imported by its producers (glm/linear_member.mojo, x_linear/xlinear_member.mojo) and by
core/member_notice_text.mojo (its category and words) only."""

#: Ridge, RidgeClassifier or LinearRegression was given X, y or sample_weight on the device (a Session's tensors: device
#: slots) and its fit ran a solver that takes them from host memory (glm/ridge_named_run.mojo: 'lsqr', whose matrix the
#: sparse.linalg entry reads as a host array; 'svd' on a build whose decomposition table factors on the host): the arrays
#: were copied to the host once, counted, and the fit says so. a: whose fit (core/ridge_home_words.mojo RIDGE_HOME_*);
#: b: the solver's code (glm/ridge_named_run.mojo RIDGE_SOLVER_*: 2 'svd', 4 'lsqr', 5 'sparse_cg'). One notice a fit;
#: never raised for host arrays, so never by the CPU library. A UserWarning.
comptime MEMBER_NOTICE_RIDGE_HOME = 73  # 72 is MEMBER_NOTICE_RIDGE_SINGULAR: two lanes took 72 the same day; the merge moved this one
