# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The layout of a forecaster's regressors, whatever rank the caller gave them in: read by ARIMA's member
(tsa/forecast_member.mojo) and by the split of its series over several devices (parallel/parallel_devices_shard.mojo).
A leaf: a view in, a view out, no copy."""
from core.abi.abi_core import MemberMatrix


def forecast_exog_rows(x: MemberMatrix, rows: Int, series: Int) -> MemberMatrix:
    """The regressors as `rows` (series x steps) rows of n_exog columns. The caller's forms arrive as rows x cols
    (core/member_call_forms.mojo `member_call_exog`): (n,) as n x 1 and (n, e) as given (both already `rows` rows:
    kept); (series, n) and (series, n, e) (the latter in the X_STEPS form, series x (n * e)) have `series` leading rows
    and are re-read in place as `rows` rows of the element count over `rows`, never copied. The leading-axis test keeps
    the refusals of a wrong shape (a (2n, 1) regressor of n observations would be laid out as n x 2 by the element
    count alone). Anything else, or a strided view, is left as given: the caller's rows check refuses it in its words.
    Once per fit or predict given regressors; nothing otherwise."""
    var out = x.copy()
    if x.rows <= 0 or rows <= 0 or x.rows == rows or x.rows != series or x.stride != x.cols or x.offset != 0:
        return out^
    var total = x.rows * (x.cols if x.cols > 0 else 1)
    if total % rows != 0:
        return out^
    out.rows = rows
    out.cols = total // rows
    out.stride = out.cols
    return out^
