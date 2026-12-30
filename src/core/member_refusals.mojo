# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What the member files of many families refuse of a call, in one set of words: a row or column selection where the
member reads whole views, a view that is not dense float32 on the host, a method called before `fit`. Once a call; no
state."""
from core.host_finite_scan import host_all_finite_f32
from core.member_abi import MEMBER_F32, MEMBER_I32, MemberCall, MemberMatrix


def member_whole_views(call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads whole host views (no row or column index)")


def member_dense_f32(view: MemberMatrix, what: String, estimator: String) raises:
    if not view.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + estimator + " member reads " + what + " as a dense host float32 view")


def member_codes_i32(view: MemberMatrix, rows: Int, what: String, estimator: String) raises:
    """A classifier's class codes: one dense host int32 column with a word a row of X."""
    if not view.dense_host(MEMBER_I32) or view.cols != 1 or view.rows != rows:
        raise Error("TypeError: a " + estimator + " member reads " + what
            + " as int32 class codes, one per row of X (a dense host view)")


def member_weight_rows(weights: MemberMatrix, rows: Int, estimator: String) raises:
    """Given sample weights are one dense host float32 column with a word a row of X."""
    member_dense_f32(weights, "sample_weight", estimator)
    if weights.rows != rows or weights.cols != 1:
        raise Error("ValueError: sample_weight and X have different numbers of rows")


def member_score_weights(call: MutPointer[MemberCall, MutUntrackedOrigin], estimator: String) raises -> Int:
    """The address of a SCORE's sample weights, one float32 a row of X, for the library's accuracy or R^2 body
    (core/seam_metrics.mojo); 0: none given (lane w1047). Finite, by one parallel scan of a weighted score: the door admits
    the weights of a family whose fit takes them, and a score takes them where the fit does not."""
    if call[].weights.rows <= 0:
        return 0
    member_weight_rows(call[].weights, call[].x.rows, estimator)
    if not host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].weights.data), call[].weights.rows):
        raise Error("ValueError: Input sample_weight contains NaN or infinity.")
    return call[].weights.data


def member_not_fitted(estimator: String) raises:
    raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate "
        + "arguments before using this estimator.")
