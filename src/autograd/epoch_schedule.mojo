# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE THREE SCHEDULES OF A RATE BY THE EPOCH, and the one body of their rate (lane w1421: out of autograd/model.mojo, whose
whole training loop every unit that holds an operation session compiled for this one function). The schedules after them are
autograd/nn_optim.mojo's. No state."""
from checks.numerics import identical_pow64

comptime SCHED_CONSTANT = 0
comptime SCHED_STEP = 1          # lr * gamma^(epoch // step)
comptime SCHED_EXPONENTIAL = 2   # lr * gamma^epoch


def epoch_lr(lr: Float32, sched: Int, sched_step: Int, gamma: Float32, epoch: Int) -> Float32:
    """The learning rate of zero-based epoch `epoch` under schedule `sched`
    (SCHED_CONSTANT, SCHED_STEP: lr gamma^(epoch // sched_step),
    SCHED_EXPONENTIAL: lr gamma^epoch). A per-epoch host scalar computed in
    Mojo; model_fit and the operation session's optimizers
    (autograd/ops_api.mojo) both take it from here, so the same schedule
    gives the same word."""
    if sched == SCHED_CONSTANT:
        return lr
    var k = epoch // sched_step if sched == SCHED_STEP else epoch
    if k == 0:
        return lr
    return Float32(Float64(lr) * identical_pow64(Float64(gamma), Float64(k)))
