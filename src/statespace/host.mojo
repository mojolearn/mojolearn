# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of a state-space request on the host column (lane nf-kalman, 2026-12-01): the bodies of
statespace/kalman.mojo, statespace/nonlinear.mojo and statespace/structural.mojo, one host task per block of filters,
each task with its own workspace (statespace/host_run.mojo, reached through statespace/seam_host_run.mojo). The device
column (statespace/device.mojo) runs the same bodies one thread per filter and writes the same words.

The sabotage arm (-D MOJOLEARN_HOST_SABOTAGE=1) negates the first word of the first output on this column only
(`SS_HOST_SABOTAGE`).

Module state: none.
"""
from std.sys.compile import is_defined
from core.hostptr import i32_ptr
from statespace.arith import ss_ptr
from statespace.request import KalmanRequest, SS_OP_LOGLIK, SS_OP_UC_FIT, SS_OP_UC_FORECAST, SS_OP_UC_PREDICT, ss_status_raise
from statespace.seam_host_run import seam_ss_host_run

comptime SS_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def ss_run_host(r: KalmanRequest) raises:
    """RUN on the host column; raises the lowest filter's refusal after every filter ran."""
    seam_ss_host_run(r, r.nb, r.op == SS_OP_UC_FIT or r.op == SS_OP_UC_FORECAST or r.op == SS_OP_UC_PREDICT)
    ss_status_raise(i32_ptr(r.out_status), r.nf)
    comptime if SS_HOST_SABOTAGE:
        var target = r.out_mean
        if r.op == SS_OP_LOGLIK:
            target = r.out_ll
        elif r.op == SS_OP_UC_FIT:
            target = r.out_extra
        var first = ss_ptr(target)
        first[unsafe_offset=0] = -first[unsafe_offset=0]
