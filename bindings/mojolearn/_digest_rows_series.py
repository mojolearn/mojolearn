# SPDX-License-Identifier: Apache-2.0
"""The forecasters' rows of the digest field tables (`_digest_fields`, which
holds the mechanism and says what each table means). Entered once, at the
import of the first forecaster module (`_x_sequence_theta`, `_croston`, `_ets`,
`_garch`, `_prophet`, `_autoarima`); moved verbatim from `_digest_fields.py`
(lane py-tables-1, 2026-11-28)."""
from . import _digest_fields

EXTRA_BY_NAME = {
    # forecasting (bindings/xseq_forecast_native_door.mojo, xseq_prophet_native_door.mojo,
    # tsa_autoarima_native_door.mojo): the training series a forecast extends. `_fitted_h` and `_last` are
    # per-horizon caches a later predict fills: not fitted state.
    "AutoTheta": ("_one", "_y"),
    "_Croston": ("_one", "_y"),
    "ETS": ("_one", "_y", "_season"),
    "GARCH": ("_one", "_y", "_fc"),
    "ProphetForecaster": ("_one", "_nh", "_K"),
    "AutoARIMA": ("_fitted",),
}

#: the answer-call records of the forecasters (`_digest_fields.CALL_RECORDS_BY_NAME`): ProphetForecaster.predict
#: publishes `trend_`, the trend at the times of its last call (bindings/xseq_prophet_native_door.mojo
#: `prophet_predict`), so `digest_` moved across one predict (L40S smoke of round 12, generic-digest-sequence; lane
#: smoke4-recipes-1, 2026-12-01). ExponentialSmoothing keeps its fitted `trend_` component in both digests.
CALL_RECORDS_BY_NAME = {
    "ProphetForecaster": ("trend_",),
}

_digest_fields.rows(EXTRA_BY_NAME=EXTRA_BY_NAME, CALL_RECORDS_BY_NAME=CALL_RECORDS_BY_NAME)
