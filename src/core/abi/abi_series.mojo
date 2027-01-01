# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The flags of a forecaster's calls: series-major views, a fit whose checks are made, a prediction over a span."""

#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_PREDICT of a MEMBER_CAN_FORECAST
#: kind (lane typed-core-L7, wave 4): SERIES-MAJOR views. FIT: `y` is
#: series x observations, kept BORROWED (the caller pins it for the state's
#: life, as its public `_y`); PREDICT: `dst` is series x horizon. 0 (the
#: default): observations x series, copied at FIT, as before.
#: IMPORT (wave 4b): the series-major data blocks (a forecaster's series,
#: regressors, parameters) are BORROWED, not copied (the caller pins them
#: for the state's life); with MEMBER_IMPORT_DONE, `call.classes` 1 says the
#: caller froze them read-only (a device-resident copy may be made once),
#: 0 that they may change (every PREDICT reads them in place).
comptime MEMBER_SERIES_MAJOR = 32
#: `call.flags` of MEMBER_OP_FIT (lane typed-core-L7, wave 4b): the caller's
#: own public fit already ran the kind's fit-time data checks on `y` (a
#: forecaster: length, positivity scan, tiny data, parameter count) and
#: kept their result, so the member runs none of them again; a forecaster
#: takes the season letter that fit kept in `call.classes` (0 N, 1 A, 2 M).
#: 0 (the default): the member runs its checks, as before.
comptime MEMBER_FIT_CHECKED = 4096
#: `call.flags` of MEMBER_OP_PREDICT of a MEMBER_CAN_FORECAST kind, with
#: MEMBER_SERIES_MAJOR (lane typed-core-L7, wave 4b): a SPAN predict, the
#: estimator's `predict(start, end)` (in-sample and beyond) through its
#: predict kernels: `call.classes` is start, `dst` is series x (end - start);
#: future regressors, when end passes the fitted length, in `x` as
#: (series * (end - observations)) x n_exog. 0 (the default): PREDICT is
#: the forecast form, as before.
comptime MEMBER_PREDICT_SPAN = 8192
