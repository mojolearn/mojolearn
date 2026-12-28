# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A DISTRIBUTION'S OWN FIT, ASKED BY ANOTHER FUNCTION (lane w961a, 2026-12-27): goodness_of_fit (x_prep/stats_goodness_entry.mojo)
fits its data by the estimate `stats.<distribution>.fit` makes, x_prep/stats_fit_entry.mojo `law_fit_row`. In the single library
the function here is that call.

SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/x_prep/seam_law_fit.mojo over this file: the same name, asked of
the unit statfit (capi/split/unit_statfit.mojo), so the unit of the statistics' tests compiles no fit and an edit of a law's
estimate does not rebuild it.

COST (Care): once per goodness_of_fit call that fits its data (it is one whole fit). No state."""
from x_prep.stats_fit_entry import law_fit_row


@always_inline
def seam_law_fit(d: Int, data: Int, n: Int, asked: Int, row: Int) raises:
    """`law_fit_row` over the caller's words."""
    law_fit_row(d, data, n, asked, row)
