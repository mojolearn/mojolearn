# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of a state-space request on the host column (lane nf-kalman, 2026-12-01): the bodies of
statespace/kalman.mojo, statespace/nonlinear.mojo and statespace/structural.mojo, one host task per block of filters,
each task with its own workspace (statespace/host_run.mojo, reached through statespace/seam_host_run.mojo). The device
column (statespace/device.mojo) runs the same bodies one thread per filter and writes the same words.

Module state: none.
"""
from core.hostptr import i32_ptr
from statespace.request import (
    KalmanRequest, SS_OP_UC_FIT, SS_OP_UC_FORECAST, SS_OP_UC_PREDICT, SS_OP_UC_COV, ss_status_raise,
)
from statespace.seam_host_run import seam_ss_host_run


def ss_run_host(r: KalmanRequest) raises:
    """RUN on the host column; raises the lowest filter's refusal after every filter ran."""
    seam_ss_host_run(r, r.nb, r.op == SS_OP_UC_FIT or r.op == SS_OP_UC_FORECAST or r.op == SS_OP_UC_PREDICT
                     or r.op == SS_OP_UC_COV)
    ss_status_raise(i32_ptr(r.out_status), r.nf)
