# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The context the x_prep programs run on, which is the session's one, and
their resident input store, the process slot every `resident()` scope and
`DeviceRows` gather reads.

Out of `x_prep/device.mojo` (lane vdf-xm-kernels, 2026-11-24) so a binding
that only READS a resident slot in place (`metrics/slot_inputs.mojo`)
imports them without the x_prep program runner. `x_prep/device.mojo`
imports them from here.
"""
from max.gpu.host import DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_store import DeviceStore
from core.session_context import sequence_ctx
from core.shared_slot import SharedSlot


def x_prep_ctx() raises -> DeviceContext:
    """The session's one context (core/session_context.mojo): a program reads a session's tensor where it lies. One published
    read and one copy a call."""
    # lane w905a: a slot of this image's own, whose one value was a copy of the session's context, is deleted
    return sequence_ctx()


#: The binding's resident input store (core/device_store.mojo; lane
#: py-shared): `x_prep_dev_put` / `_free` / `_live`, one per tier.
# V2 (lane linalg-owner, 2026-11-22): DeviceStore gained its lock word
comptime _STORE_NAME = "MojolearnXPrepStoreIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXPrepStoreFastV3"
comptime X_PREP_STORE = SharedSlot[DeviceStore, _STORE_NAME, 3]
