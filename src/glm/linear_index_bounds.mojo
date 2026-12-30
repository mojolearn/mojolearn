# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sizes the linear models' launches count in Int32, refused in words before a fit or a query allocates anything. A
leaf, no import, no state; once a public call, on every column.

A launch takes three counts as Int32 words: the rows of X, its columns, and the coefficients of all the outputs together
(the solvers' vectors: glm/impl/qn/glm_base.mojo `GLMDims.n_param`, x_linear's problems x (columns + 1)). One past
2^31 - 1 becomes a negative count, and the kernel's loop ends before its first element: an answer of unwritten words.
Rows x outputs and columns x columns are no such count: the kernels form both in 64 bits."""

#: The most an Int32 count holds.
comptime LINEAR_INDEX_MOST = 2147483647


def linear_rows_bound(estimator: String, rows: Int) raises:
    """What a query asks of X's rows (the fitted coefficients were asked at the fit)."""
    if rows > LINEAR_INDEX_MOST:
        raise Error("ValueError: " + estimator + ": X has " + String(rows) + " rows, more than the 2147483647 a linear "
            + "model indexes")


def linear_index_bounds(estimator: String, rows: Int, width: Int, outputs: Int) raises:
    """What a fit asks: X's rows, and `outputs` coefficient rows of `width` words (X's columns and the intercept)."""
    linear_rows_bound(estimator, rows)
    if outputs > 0 and width > LINEAR_INDEX_MOST // outputs:
        raise Error("ValueError: " + estimator + ": " + String(outputs) + " x " + String(width) + " coefficients (one a "
            + "feature and the intercept, for each output) are more than the 2147483647 a linear model indexes")
