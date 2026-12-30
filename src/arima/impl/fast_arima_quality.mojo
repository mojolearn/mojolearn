# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The records of lane apple-fast-arima-quality (2026-10-05): three AutoARIMA
quality rules of statsforecast's `auto_arima_f`, each an opt-in arm of the
FAST + Apple search, all deleted unmeasured. The file holds their tombstones
and no code.

On taxi-hourly our forecast_rmse was 75.71 against statsforecast's 68.21; the
comparison found these algorithm gaps:

  ARIMA_FAST_CONST_BOTH: statsforecast's `search_arima` fits every (p, q)
    with and without the constant; ours fixes the constant by
    `fit_intercept="auto"`.
  ARIMA_FAST_ROOT_CHECK: statsforecast's `myarima` (like R's auto.arima)
    sets a candidate's ic to +inf when its AR or MA polynomial has a root of
    modulus < 1.01.
  ARIMA_FAST_KPSS_D: our d comes from cuML's KPSS rule (`select_d`);
    statsforecast's `ndiffs` takes lags floor(3 sqrt(n) / 13), statsmodels'
    `kpss(x, "c")` and its `is_constant` stops.
"""
# TOMBSTONE: MOJOLEARN_ARIMA_FAST_CONST_BOTH (opt-in FAST arm, READY-AB, merged unmeasured, no A/B recorded) deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at f1218d6715.
# Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_CONST_BOTH.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_ARIMA_FAST_KPSS_D (opt-in FAST arm, READY-AB merged unmeasured, no A/B recorded) deleted 2026-11-15 by lane/expdel2-37-series with ndiffs_kpss_kernel and its KPSS helpers; code recoverable at 2044a9635d.
# Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_KPSS_D.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_ARIMA_FAST_ROOT_CHECK (opt-in FAST arm, READY-AB merged unmeasured, no A/B recorded) deleted 2026-12-30 by lane/w1140 with root_check_kernel, the search-mode word and the ndiffs operation that only refused; code recoverable at 817c7d385c.
# Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_ROOT_CHECK.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_ARIMA_FAST_KPSS_D (opt-in FAST arm, READY-AB merged unmeasured, no A/B recorded) deleted 2026-11-15 by lane/expdel2-37-series with ndiffs_kpss_kernel and its KPSS helpers; code recoverable at 2044a9635d.
# Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_KPSS_D.patch; record in docs/TOMBSTONES.md.
