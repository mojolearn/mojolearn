# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ForecastX's series-split words (lane untangle-nn, 2026-12-09): the raw Holt-Winters block codes and the series-fit
flag, moved UNCHANGED out of sequence/forecast_x_member.mojo (which imports them back), so the multi-device drivers
of the estimator's `devices` (parallel/parallel_devices_shard.mojo; the deleted parallel_fn_entry.mojo and
parallel_classical_fn_entry.mojo before lane w520-d2) name them without compiling the member.
A leaf: comptime words over core/member_abi.mojo only."""
from core.abi.abi_core import MEMBER_BLOCK_FAMILY

#: THE SERIES IMPORT (lane p1b2, 2026-12-07; parallel_forecasting's series split, core/parallel_fn_entry.mojo
#: `_series_twin`): ExponentialSmoothing's RAW fitted blocks, by name, EXPORT and IMPORT: the packed time-major
#: components and in-sample head ((3 * (n - seasonal_periods) + 2 * seasonal_periods) x ts_num float32, the fit's
#: `comps`, holtwinters_params.mojo `hw_packed_len`), the statistics (4 x ts_num float32:
#: sse, alpha, beta, gamma) and the flags (2 x ts_num int32: n_iter, criterion). An IMPORT of SCALARS, FAMILY (the
#: series, ts_num x n) and these three, the last with MEMBER_IMPORT_DONE, makes a FITTED state of those series (a
#: driver's device copy of a range of the batch: the old door's stored generation shard); every predict / forecast /
#: score of it is the plain one's for its series. Not the public save form (lane S1's, which the walk by index
#: answers).
comptime FX_BLOCK_HW_COMPS = MEMBER_BLOCK_FAMILY + 20
comptime FX_BLOCK_HW_STATS = MEMBER_BLOCK_FAMILY + 21
comptime FX_BLOCK_HW_FLAGS = MEMBER_BLOCK_FAMILY + 22
#: THE SERIES FIT (lane p1b2; parallel_classical.fit_exponential_smoothing's series split, core/parallel_classical_fn
#: _entry.mojo `_fit_es`): a FIT with this family-local flag (bit 2^48, read by this member only: core/member_abi.mojo
#: THE FIT FLAG TABLE) fits the series `call.y` holds (rows: that many series, a range of the batch) instead of the
#: constructor's ts_num (the old door's `ExponentialSmoothing(data[lo:hi], ts_num=hi - lo, **params)` worker). Every
#: series is fitted alone, so a range's fit is the batch fit's for those series. 0 (every other caller): ts_num.
comptime FX_FIT_SERIES_GIVEN = 281474976710656  # 2^48
#: THE SERIES STAY ON THEIR DEVICES (lane w1142; holtwinters/series_parts_device.mojo). A series fit with this flag beside
#: FX_FIT_SERIES_GIVEN (bit 2^50, read by this member only) leaves its components on its device, as the state's resident
#: copy: `FX_BLOCK_HW_RESIDENT`, EXPORT their handle (int64 1 x 1), IMPORT after SCALARS a handle the state then owns, with
#: MEMBER_IMPORT_DONE a fitted state that answers predict and forecast and holds nothing else. A PREDICT with the same bit
#: leaves its answer there too: `dst` is a hand-off view of the answer's shape that names no slot, and `call.value` gets the
#: answer's handle.
comptime FX_SERIES_THERE = 1125899906842624  # 2^50
comptime FX_BLOCK_HW_RESIDENT = MEMBER_BLOCK_FAMILY + 35
