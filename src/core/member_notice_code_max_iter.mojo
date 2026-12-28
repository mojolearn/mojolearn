# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; audit w736a). No import, no state: one
constant, imported by its producer (decomposition/xdecomp_member.mojo `_export_notices`) and by
core/member_notice_text.mojo (its category and words) only."""

#: An NMF or MiniBatchNMF fit whose max_iter ended it with tol > 0: scikit-learn's ConvergenceWarning (a UserWarning
#: subclass there) "Maximum number of iterations ... reached. Increase it to improve convergence."
#: (sklearn/decomposition/_nmf.py, scikit-learn 1.9.1). a: max_iter. b: 0, or 1 where the count is fixed and no
#: parameter of the class (Xdawn's covariance estimates, signal/csp.mojo XD_STEPS).
comptime MEMBER_NOTICE_MAX_ITER_REACHED = 41
