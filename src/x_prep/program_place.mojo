# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHICH DEVICE AN x_prep PROGRAM RUNS ON (lane w1142): the calling thread's own (core/device_plan.mojo), when every slot its
ranges name lies there; the session's, device 0, when one lies elsewhere or the thread is bound to no other device. Before,
every program ran on device 0, so a scaler's fit over several devices with sample weights or a NaN in X ran the statistics of
every column block there, one after the other under device 0's lock, whatever devices it named.

Read by the program runner (x_prep/device.mojo) for its context and by the published entry (x_prep/transport_device.mojo) for
the lock of the same device. On a thread bound to no device but 0 it is one read of the plan's root."""
from max.gpu.host import DeviceContext

from core.device_plan import device_plan_root
from core.neural_context import process_ctx
from core.session_queue import PREPROCESSING_CTX_SLOT
from x_prep.arena_io import ArenaIP, IN_INTS, OUT_INTS
from x_prep.store_slot import X_PREP_STORE, x_prep_ctx


def program_on_plan_device(ins_addr: Int, nins: Int, outs_addr: Int, nouts: Int) raises -> Bool:
    """Whether a program with these ranges (x_prep/arena_io.mojo's lists; none: no slot) runs on the calling thread's device,
    which is not device 0. Once a program."""
    var root = device_plan_root()
    if root <= 0:
        return False
    var store = X_PREP_STORE.get_or_create_ptr()
    if nins > 0 and ins_addr != 0:
        var ins = ArenaIP(unsafe_from_address=ins_addr)
        for k in range(nins):  # small-loop(the program's input ranges)
            var slot = Int(ins.unsafe_load(IN_INTS * k + 2))
            if slot >= 0 and Int(store[]._held(slot, 0).context().id()) != root:
                return False
    if nouts > 0 and outs_addr != 0:
        var outs = ArenaIP(unsafe_from_address=outs_addr)
        for k in range(nouts):  # small-loop(the program's output ranges)
            var word = Int(outs.unsafe_load(OUT_INTS * k + 2))
            if word <= -2 and Int(store[]._held(-word - 2, 0).context().id()) != root:
                return False
    return True


def program_ctx(ins_addr: Int, nins: Int, outs_addr: Int, nouts: Int) raises -> DeviceContext:
    """The context the program runs on (module note): the preprocessing one of the thread's device, whose kernels fill and read
    the slots there, or the session's."""
    if program_on_plan_device(ins_addr, nins, outs_addr, nouts):
        return process_ctx[PREPROCESSING_CTX_SLOT]()
    return x_prep_ctx()
