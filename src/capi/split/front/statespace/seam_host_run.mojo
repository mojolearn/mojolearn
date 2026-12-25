# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""statespace/seam_host_run.mojo IN A SPLIT BUILD (lane w860, 2026-12-25; staged over it by tools/ops/capi_split.py, overlay
"statespace/seam_host_run.mojo", for the front and every unit): the same name, one call of the unit that compiles the request's
dimension bucket and operation (capi/split/unit_kalman.mojo, unit_kalmanwide.mojo and unit_kalmanfit.mojo answer
SEAM_STATESPACE_HOST with statespace/host_run.mojo's run). Once per request. The request (statespace/request.mojo
`KalmanRequest`: its type is the caller's, named here by no import of the family) crosses by address, a value the caller holds
past the call; the arrays it names are the caller's host arrays. Imports no statespace module."""
from core.seam_ids_series import SEAM_STATESPACE_HOST
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_KALMAN, SPLIT_UNIT_KALMANFIT, SPLIT_UNIT_KALMANWIDE


def seam_ss_host_run[R: AnyType](r: R, bucket: Int, structural: Bool) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=r))]
    var ints = List[Int]()
    if bucket <= 8:
        _ = split_unit_seam(SPLIT_UNIT_KALMAN, SEAM_STATESPACE_HOST, addresses, ints^)
    elif structural:
        _ = split_unit_seam(SPLIT_UNIT_KALMANFIT, SEAM_STATESPACE_HOST, addresses, ints^)
    else:
        _ = split_unit_seam(SPLIT_UNIT_KALMANWIDE, SEAM_STATESPACE_HOST, addresses, ints^)
    _ = r  # read through its address by the call above
