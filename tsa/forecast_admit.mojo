# SPDX-License-Identifier: Apache-2.0
"""THE ARIMA FAMILY'S INPUT ADMISSION IN CORE (lane fam1-g, 2026-12-06): the series check the public ARIMA door
makes before the member call (bindings/tsa_arima_native_door.mojo:82-86 `_series_major`), with the door's words,
so a C, R or Mojo caller reaching the member (tsa/forecast_member.mojo FIT) is refused as a Python caller is. The
door keeps its own copy until the generated Python adapter replaces it (AGENTS.md "The order"); its check runs
first, so the Python surface is unchanged. Non-finite values are the fit kernel's refusal on every path already.

  forecast_admit_series(series, observations)
      a fit's y holds at least one series of at least one observation.

Cost: two integer compares once per FIT, outside every loop. Python-free.
"""

comptime FORECAST_ADMIT_SERIES_TEXT: StaticString = (
    "ValueError: mojolearn ARIMA: y must be nonempty 1-D or 2-D (batch_size, n_obs)"
)


def forecast_admit_series(series: Int, observations: Int) raises:
    """An empty y, in the door's words."""
    if series < 1 or observations < 1:
        raise Error(FORECAST_ADMIT_SERIES_TEXT)
