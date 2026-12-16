# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU column's entry of the time-varying survival functions (lane NEW-BIOMED, 2026-12-06): the table
`mojolearn.survival.timevarying.v1` of survival/cox_tv_entry.mojo (the same operations and request words).

  0     to_long_format: start = 0 and stop = the duration of every row, a pure relabelling of the caller's column
        with no arithmetic, the host copy of survival/cox_tv_long.mojo on every column (by design: a device round
        trip of a copy only adds two transfers)
  1     add_covariate_to_timeline: on the device (lane gpu-gaps, 2026-12-08: survival/cox_tv_long_device.mojo, the
        host column's bodies over binary64 words: the delayed times and the cumulative sums are arithmetic over
        the change rows); it ran the host code of survival/cox_tv_long.mojo on this column before
  2, 3  schoenfeld_residuals, proportional_hazard_test: on the device (lane gpu-gaps, 2026-12-08:
        survival/cox_tv_diag_device.mojo over the shared device Cox step, the host column's bodies; they were
        refused here naming the CPU library)
  4     survival_along_path: one subject per device thread (survival/cox_tv_device.mojo `tv_path_device`)
  5     concordance_index_time_varying: one row per device thread, integer counts summed on the device
        (survival/cox_tv_device.mojo `cox_tv_concordance_device`, the scores as a one-column linear predictor)
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from survival.common import F64P
from survival.cox_tv_entry import (
    SURVIVAL_TV_ADDRESSES, SURVIVAL_TV_INTS, SURVIVAL_TV_FLOATS, SURVIVAL_TV_OP_LONG, SURVIVAL_TV_OP_TIMELINE,
    SURVIVAL_TV_OP_SCHOENFELD, SURVIVAL_TV_OP_PH_TEST, SURVIVAL_TV_OP_PATH, SURVIVAL_TV_OP_CONCORDANCE,
    survival_tv_timeline_admit, survival_tv_path_check, survival_tv_path_codes, tv_concordance_table, tv_ties,
)
from survival.cox_tv_long_device import covariate_timeline_device
from survival.cox_tv_long import to_long_format_columns
from survival.cox_tv_diag import tv_path_bounds, COX_PH_IDENTITY, COX_PH_KM
from survival.cox_tv_diag_device import cox_tv_diag_device
from survival.cox_tv import par_copy64
from survival.cox_tv_device import tv_path_device, cox_tv_concordance_device

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def _f(a: _IntP, slot: Int) -> F64P:
    return F64P(unsafe_from_address=a[slot])


def survival_tv_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                          context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != SURVIVAL_TV_ADDRESSES or np != SURVIVAL_TV_INTS or nf != SURVIVAL_TV_FLOATS or not aa or not pp
                or not ff or not result):
            raise Error("RuntimeError: survival time-varying entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = F64P(unsafe_from_address=ff)
        var word = 0
        if operation == SURVIVAL_TV_OP_LONG:
            to_long_format_columns(_f(a, 0), q[0], _f(a, 1), _f(a, 2))
        elif operation == SURVIVAL_TV_OP_TIMELINE:
            # lane gpu-gaps: on the device (survival/cox_tv_long_device.mojo, the host column's bodies over words);
            # was the host code of survival/cox_tv_long.mojo on this column
            survival_tv_timeline_admit(q)
            word = covariate_timeline_device(a[0], q[0], q[1], q[4], q[5], q[6], q[7], a[1], a[2], a[3], q[2], q[3],
                                             q[8] != 0, f[0], q[11], a[4], a[5], a[6] if q[9] != 0 else 0)
        elif operation == SURVIVAL_TV_OP_SCHOENFELD:
            # lane gpu-gaps: on the device (survival/cox_tv_diag_device.mojo); was refused naming the CPU library
            word = cox_tv_diag_device(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], q[0], q[1],
                                      tv_ties(q[2]), False, 0, 0, a[12], a[13], a[10], a[11], 0, 0)
        elif operation == SURVIVAL_TV_OP_PH_TEST:
            if q[3] < COX_PH_IDENTITY or q[3] > COX_PH_KM:
                raise Error("ValueError: time_transform must be 'rank', 'km', 'identity' or 'log'")
            _ = cox_tv_diag_device(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], q[0], q[1],
                                   tv_ties(q[2]), True, q[3], a[10], 0, 0, 0, 0, a[11], a[12])
        elif operation == SURVIVAL_TV_OP_PATH:
            var r = q[0]
            var bounds = tv_path_bounds(_f(a, 0), _f(a, 1), r)
            var subjects = len(bounds) - 1
            survival_tv_path_check(q, subjects)
            var codes = List[Int32](length=1, fill=Int32(0))
            var has_strata = a[4] != 0
            if has_strata:
                codes = survival_tv_path_codes(_f(a, 4), r, q[3])
            tv_path_device(bounds, a[1], a[2], a[3], Int(codes.unsafe_ptr()), has_strata, r, a[5], a[6], q[1], a[7],
                           a[8], q[2], q[3], a[9], q[4], a[10], a[11])
            _ = len(codes)
            word = subjects
        elif operation == SURVIVAL_TV_OP_CONCORDANCE:
            var n = q[0]
            var t = tv_concordance_table(a, n)
            t.p = 1
            t.x = List[Float64](length=max(n, 1), fill=0.0)
            par_copy64(F64P(unsafe_from_address=Int(t.x.unsafe_ptr())), _f(a, 3), n)
            var zero = List[Float64](length=1, fill=0.0)
            var one = List[Float64](length=1, fill=1.0)
            _f(a, 5)[0] = cox_tv_concordance_device(t, zero, one)
        else:
            raise Error("RuntimeError: unknown survival time-varying operation " + String(operation))
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
