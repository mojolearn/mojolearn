# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BayesianRidge's `sigma_` from its fitted factor: the property's one RUN, called by the linear member
(x_linear/xlinear_member.mojo) and by RFE's importance of a nested BayesianRidge (x_prep/prep_select_run.mojo). A leaf of
its own, so the preprocessing family compiles this body and none of the linear door (moved unchanged from
x_linear/door_run.mojo, lane w718)."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from x_decomp.ops import FP
from x_linear.bayes import bayes_sigma_cell


def xl_bayes_sigma_run(v: Int, ev: Int, d: Int, alpha: Float64, lam: Float64, dst: Int):
    """BayesianRidge's public sigma_ (d x d float32 at `dst`) from its factor,
    on its first read (x_linear/bayes.mojo `bayes_sigma_cell`): the d*d
    cells split across the host's workers, each its own chain."""
    var vp = FP(unsafe_from_address=v)
    var ep = FP(unsafe_from_address=ev)
    var out = FP(unsafe_from_address=dst)
    var cells = d * d
    var a32 = Float32(alpha)
    var l32 = Float32(lam)
    var tasks = host_predict_task_count_work(cells, cells * max(d, 1))
    var chunk = host_predict_chunk(cells, tasks)

    def task(worker: Int) {imm vp, imm ep, imm out, imm d, imm cells, imm a32, imm l32, imm chunk}:
        for c in range(worker * chunk, min(cells, (worker + 1) * chunk)):
            out[unsafe_offset=c] = bayes_sigma_cell(vp, ep, d, a32, l32, c)

    host_parallelize(task, tasks)
