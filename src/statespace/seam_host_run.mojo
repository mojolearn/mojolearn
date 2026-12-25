# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATE-SPACE HOST RUN, ASKED BY ITS REQUEST (lane w860, 2026-12-25): statespace/host.mojo `ss_run_host` runs one request
through statespace/host_run.mojo, one instance a dimension bucket (4, 8 or 16). In the single library the function here is that
choice, as ss_run_host made it.

SPLIT BUILD: tools/ops/capi_units.json stages capi/split/front/statespace/seam_host_run.mojo over this file: the same name, one
call of the unit that compiles the bucket (kalman: 4 and 8; kalmanwide and kalmanfit: 16, by operation), so the series unit
compiles none of the filters, whose reduction trees unrolled three times were most of its compile.

COST (Care): once per request; a request is a whole batch of filters."""
from statespace.host_run import SS_PART_ALL, ss_host_run
from statespace.request import KalmanRequest


@always_inline
def seam_ss_host_run(r: KalmanRequest, bucket: Int, structural: Bool) raises:
    """`ss_host_run` at the request's dimension bucket `bucket`. `structural`: its operation is the structural models' fit or
    forecast (what the split form chooses the unit by; every operation is in one instance here)."""
    if bucket == 4:
        ss_host_run[4, SS_PART_ALL](r)
    elif bucket == 8:
        ss_host_run[8, SS_PART_ALL](r)
    else:
        ss_host_run[16, SS_PART_ALL](r)
