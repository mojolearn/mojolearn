# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The block barrier that also orders DEVICE memory, one body for every kernel whose threads share values through a
device buffer: the linear family's teams (x_linear/team.mojo), the launch witness (x_linear/witness.mojo), the
recurrent and forecasting kernels (sequence/, autograd/kernels/) and the scorecard (x_prep/scorecard_device.mojo).

Moved here unchanged from x_linear/team.mojo (lane w814, 2026-12-24), so that the neural libraries do not compile the
linear family's `Team` for one function; that file imports it back for the linear importers. A leaf, no state.
"""
from std.sys import llvm_intrinsic
from std.sys.info import is_apple_gpu
from max.gpu.sync import barrier


@always_inline
def team_barrier():
    """A block barrier that also orders DEVICE memory. A team shares its
    values through DEVICE memory (the fit's fw/res/iw buffers and the team
    scratch, broadcast slots included), never threadgroup memory. On NVIDIA `barrier()` is
    `bar.sync`, which orders global memory within the block, and on AMD it is
    `s_barrier` between workgroup-scope release/acquire fences, which cover
    global memory too. On Apple `barrier()` lowers to
    `air.wg.barrier(2, 1)`, Metal's `threadgroup_barrier(mem_threadgroup)`:
    it orders THREADGROUP memory only, so a thread could read a device word
    another thread stored before the barrier as its old value. The Metal
    column of every x_linear team fit disagreed with the CPU, CUDA and pass-1
    columns at 89aec9ed1 (x-lasso-lars, x-lasso-lars-pos, x-logistic-cv,
    x-bayes-ridge, ...). Here Apple gets `air.wg.barrier(3, 1)`,
    `threadgroup_barrier(mem_device | mem_threadgroup)`."""
    comptime if is_apple_gpu():
        # Match the stdlib intrinsic declaration; retain both memory fences.
        llvm_intrinsic["llvm.air.wg.barrier", NoneType](Int32(3), Int32(1))
    else:
        barrier()
