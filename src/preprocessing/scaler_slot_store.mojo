# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The preprocessing image's member device store, one a process and mode: its name and its version, stated once. Its
operations are x_prep/prep_member_store.mojo; a scaler's column blocks (preprocessing/column_blocks_device.mojo) and the slots
an x_prep program hands over (preprocessing/scaler_slot_runs.mojo) are filed in the same store. A leaf: no kernel, no
operation."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.device_store import DeviceStore
from core.shared_slot import SharedSlot

# Name V<n> and version made equal (lane fix-slots, 2026-12-06): the layout is unchanged; the lower of the two moved up.
comptime _PREP_STORE_NAME = (
    "MojolearnPrepMemberStoreIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnPrepMemberStoreFastV3"
)
comptime PREP_MEMBER_STORE = SharedSlot[DeviceStore, _PREP_STORE_NAME, 3]
