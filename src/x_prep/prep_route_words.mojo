# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The x_prep route words a Prep / Select member's admit reads from its image (PREP_ROUTE_*), moved unchanged out of
x_prep/prep_x_record.mojo by the audit of lane untangle2-map (2026-12-09, section I), which imports them back (its
importers keep reading them there). A words leaf of the prep stack (tools/ops/layering.json): no imports, so the
prepsel unit's route rows (metricsfn/member_route_rows_fam2f.mojo, once per construction) read them without linking
the prep record's run. Words only; no state."""

comptime PREP_ROUTE_OUT = 1
comptime PREP_ROUTE_SCRATCH = 2
comptime PREP_ROUTE_RANGES = 4
comptime PREP_ROUTE_DEV_PUT = 8
#: The image exports the device row gather (`x_prep_dev_take_rows`).
comptime PREP_ROUTE_TAKE_ROWS = 16
#: The image ships MaxAbsScaler's direct fit (XP_MAXABS_FIT_DIRECT, PREP3_MAXABS; the door's
#: SCALER_CAP_MAXABS_DIRECT): a fit over a whole host X runs it (lane pyout-w4-L6).
comptime PREP_ROUTE_MAXABS_DIRECT = 32
