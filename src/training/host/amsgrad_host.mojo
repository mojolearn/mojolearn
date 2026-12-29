# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Adam / AdamW with amsgrad=True on the CPU column (lane w1047a, 2026-12-28): the update of n parameter values and their
three state words in place, split over the host's cores, HOST_FW lanes at a time inside a task (the schedule of
training/optimizer_host_rows.mojo `adam_host_rows`). Every value is sequence/opt_torch_body.mojo `torch_amsgrad_step`'s, the
device kernel's statements, so the split and the lanes move no bit. No allocation."""
from std.math import min
from std.memory import bitcast
from core.f32_pointer import FP
from core.host_lanes import F32V, HOST_FW, U32V, host_row_tasks, lanes_are_identical
from core.host_parallel import host_parallelize
from core.nan_canon import NAN_CANON_ON, nan_canon_value_f32, nan_f32
from sequence.opt_torch_body import amsgrad_element_scalars, amsgrad_update, torch_amsgrad_step
from training.optimizer_host_rows import ADAM_ELEMENT_WORK, HostLanes
from core.step_words import StepWords

comptime _Words = StepWords[DType.float32]  # a word by its place: the raw pointer is touched there alone


def amsgrad_host_rows(
    p: FP, g: FP, m: FP, v: FP, vmax: FP, n: Int, adamw: Bool, maximize: Bool, beta1: Float32, beta2: Float32,
    eps: Float32, weight_decay: Float32, lr: Float32, step_size: Float32, rt_bc2: Float32,
):
    """One step of the n values at p from the gradient at g; m, v and vmax are exp_avg, exp_avg_sq and max_exp_avg_sq.
    `step_size` and `rt_bc2`: `amsgrad_step_scalars`. The gradient is read only."""
    var tasks = host_row_tasks(n, ADAM_ELEMENT_WORK)
    var chunk = (n + tasks - 1) // tasks
    chunk = ((chunk + HOST_FW - 1) // HOST_FW) * HOST_FW
    # the three scalars once a call, for the lanes and for the tail's elements alike (the tail formed them an element)
    var es = amsgrad_element_scalars(lr, weight_decay, beta1, beta2)
    var decay_mul = es[0]
    var c1 = es[1]
    var c2 = es[2]

    var pw = _Words(p)
    var gw = _Words(g)
    var mw = _Words(m)
    var vw = _Words(v)
    var xw = _Words(vmax)

    def _elements(task: Int) {imm pw, imm gw, imm mw, imm vw, imm xw, imm n, imm chunk, imm adamw, imm maximize, imm beta1,
                              imm beta2, imm eps, imm weight_decay, imm lr, imm step_size, imm rt_bc2, imm decay_mul, imm c1,
                              imm c2}:
        var i = task * chunk
        var hi = min((task + 1) * chunk, n)
        comptime if lanes_are_identical:
            while i + HOST_FW <= hi:
                var grad = gw.lanes[HOST_FW](i)
                if maximize:
                    grad = bitcast[DType.float32](bitcast[DType.uint32](grad) ^ U32V(0x80000000))
                var r = torch_amsgrad_step(
                    HostLanes(pw.lanes[HOST_FW](i)), HostLanes(grad), HostLanes(mw.lanes[HOST_FW](i)),
                    HostLanes(vw.lanes[HOST_FW](i)), HostLanes(xw.lanes[HOST_FW](i)), adamw, weight_decay,
                    decay_mul, beta1, c1, beta2, c2, rt_bc2, eps, step_size)
                var stepped = r[0].v
                comptime if NAN_CANON_ON:
                    stepped = stepped.ne(stepped).select(F32V(nan_f32()), stepped)
                pw.put_lanes(i, stepped)
                mw.put_lanes(i, r[1].v)
                vw.put_lanes(i, r[2].v)
                xw.put_lanes(i, r[3].v)
                i += HOST_FW
        while i < hi:
            var e = amsgrad_update(
                pw.load(i), gw.load(i), mw.load(i), vw.load(i), xw.load(i), adamw, maximize, beta1, beta2, eps,
                weight_decay, lr, step_size, rt_bc2, decay_mul, c1, c2)
            pw.store(i, nan_canon_value_f32(e[0]))
            mw.store(i, e[1])
            vw.store(i, e[2])
            xw.store(i, e[3])
            i += 1

    if tasks <= 1:
        _elements(0)
    else:
        host_parallelize(_elements, tasks)
