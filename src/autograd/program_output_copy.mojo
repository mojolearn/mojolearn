# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Private Program.execute result publication. Destinations are freshly allocated
# HostArray storage, pinned by the caller until this synchronous copy returns.
#
# Lane w1122 (2026-12-30; the planner's inventory, A2): ONE WAIT FOR ALL OF A RUN'S OUTPUTS. `program_outputs_copy`
# takes every output of the run and waits once; `program_output_copy`, which took one output and waited for it, is
# deleted with its two helpers (its one caller, autograd/program_entries.mojo `program_execute_run`, hands the outputs
# over together). Nothing orders one output's copy after another output's wait: the copies are queued behind the
# kernels that write them, and one drain lands them all. The words are the ones the single copies wrote. What changed
# beside the count of waits: a device failure is raised after every output's host array was made (it was raised
# before the next output's array was made); the caller's arrays are private until the run returns, on either order.
from sequence.exec_trait import Exec
from sequence.exec_device import DeviceExec, SEQ_PIPE_DOWN, SEQ_PIPE_CH
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from sequence.ops import FP


def program_outputs_copy[E: Exec, DEVICE: Bool](mut ex: E, dsts: List[FP], srcs: List[FP], counts: List[Int]) raises:
    """`counts[k]` float32 words of the executor buffer `srcs[k]` into the host memory `dsts[k]`, for every output k of
    one run (a count of 0: nothing is copied). Once per run: a driver loop over the run's outputs."""
    # KIND is already fixed by the owning registry. rebind is a supported
    # compile-time exact-type assertion, not an unchecked layout conversion.
    # A generic overload otherwise resolves to Exec.download before E becomes
    # concrete, silently retaining the bounce copy (retained compile evidence).
    comptime if DEVICE:
        _program_device_outputs_policy(rebind[DeviceExec](ex), dsts, srcs, counts)
    else:
        for k in range(len(dsts)):  # driver-loop: over a run's outputs (a host copy each, no wait)
            ex.download(dsts[k], srcs[k], counts[k])


def _program_device_outputs_policy(
    mut ex: DeviceExec, dsts: List[FP], srcs: List[FP], counts: List[Int],
) raises:
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        for k in range(len(dsts)):  # driver-loop: over a run's outputs (`fast`: the executor's own download, as before)
            ex.download(dsts[k], srcs[k], counts[k])
        return
    _program_device_outputs_copy(ex, dsts, srcs, counts)


def _program_device_outputs_copy(
    mut ex: DeviceExec, dsts: List[FP], srcs: List[FP], counts: List[Int],
) raises:
    # This boundary's destinations are private and cannot be observed until the
    # operation returns. Copy directly into them, removing the temporary HostBuffer
    # and its CPU memcpy. Every copy is queued, then ONE drain (lane w1122; before,
    # a drain an output). A source view is released once its copy is queued, as
    # DeviceExec.download_async releases its own.
    var started = ex.execution_profile.clock()
    var queued = False
    try:
        for k in range(len(dsts)):  # driver-loop: over a run's outputs (one queued copy each)
            var n = counts[k]
            if n <= 0:
                continue
            comptime if SEQ_PIPE_DOWN:
                # Preserve the executor's already-selected large pipelined transfer
                # policy and its chunk completion/error order. This is its existing
                # byte-capacity rule, not a new model/benchmark-size route. The
                # pipeline runs at the one drain below (DeviceExec.sync).
                if ex.pooled and n >= 2 * SEQ_PIPE_CH:
                    ex.download_async(dsts[k], srcs[k], n)
                    queued = True
                    continue
            var found = ex._find(srcs[k], n)
            var view = ex._sub(found[0], found[1], n)
            ex.ctx.enqueue_copy(dst_ptr=dsts[k], src_buf=view)
            ex.execution_profile.copied(1, n * 4)
            _ = view^
            queued = True
        if queued:
            ex.sync()
    except problem:
        # The destination owners stay pinned through a partial enqueue/drain
        # failure (the caller holds them until this returns); drain what was
        # queued, then preserve the original copy error.
        try:
            ex.sync()
        except:
            pass
        raise problem^
    ex.execution_profile.copy_timed(1, started)
