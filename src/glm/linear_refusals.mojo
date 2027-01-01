# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What the linear family's members refuse of a call in one set of words, beside core/member_refusals.mojo's: class
codes that are not one int32 column, and the sizes the family's launches count in Int32, refused before a fit or a query
allocates anything. Once a public call, on every column; no state.

A launch takes three counts as Int32 words: the rows of X, its columns, and the coefficients of all the outputs together
(the solvers' vectors: glm/impl/qn/glm_base.mojo `GLMDims.n_param`, x_linear's problems x (columns + 1)). One past
2^31 - 1 becomes a negative count, and the kernel's loop ends before its first element: an answer of unwritten words.
Rows x outputs and columns x columns are no such count: the kernels form both in 64 bits."""
from core.member_dtypes import MEMBER_I32
from core.abi.abi_core import MemberMatrix

#: The most an Int32 count holds.
comptime LINEAR_INDEX_MOST = 2147483647


def linear_codes_view(view: MemberMatrix, rows: Int, what: String, estimator: String) raises:
    """A classifier's class codes: one dense host int32 column with a word a row of X."""
    if not view.dense_host(MEMBER_I32) or view.cols != 1 or view.rows != rows:
        raise Error("TypeError: a " + estimator + " member reads " + what
            + " as int32 class codes, one per row of X (a dense host view)")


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
