# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF MEMBER_NOTICE_RIDGE_HOME (core/member_notice_code_ridge_home.mojo; lane w1090h), a leaf: no import, no
state. Its operand a's values, read by the two producers, and the sentence, read by core/member_notice_text.mojo."""

#: operand a: the estimator whose fit it was
comptime RIDGE_HOME_RIDGE = 0
comptime RIDGE_HOME_CLASSIFIER = 1
#: LinearRegression on several targets (its least squares is the 'svd' body without a penalty)
comptime RIDGE_HOME_LINEAR = 2


def ridge_home_text(whose: Int, solver: Int) -> String:
    """The notice's words (`solver`: glm/ridge_named_run.mojo RIDGE_SOLVER_*, 2 'svd', 4 'lsqr', 5 'sparse_cg'). Once per
    notice read."""
    if whose == RIDGE_HOME_LINEAR:
        return ("mojolearn LinearRegression: a fit of several targets takes X, y and sample_weight from host memory on "
                + "this device: what lay on the device was copied to the host once for this fit")
    var word = String("svd")
    var tail = String("solver='auto' and 'cholesky' read them where they lie")
    if solver == 4:
        word = String("lsqr")
        tail = String("the other solvers read them where they lie")
    elif solver == 5:
        word = String("sparse_cg")
    var name = String("RidgeClassifier") if whose == RIDGE_HOME_CLASSIFIER else String("Ridge")
    return ("mojolearn " + name + ": solver='" + word + "' takes X, y and sample_weight from host memory: what lay on the "
            + "device was copied to the host once for this fit; " + tail)
