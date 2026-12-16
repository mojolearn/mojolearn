# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FRONT'S CALLS INTO THE NEURAL FAMILIES (lane split-build round 2, 2026-12-08): the few places the core's shared
code (core/member_state_ops.mojo, core/archive_member_entry.mojo) calls a neural member's
own body. In the single library they are these direct calls, inlined (@always_inline: the same code as before the
move, no call added). A split build stages capi/split/front/core/seam_neural.mojo over this file: the same names, each
call made through the neural unit's entry (core/split_unit.mojo SPLIT_OP_SEAM), so the front compiles no neural code.

Each is called ONCE per construction (settings, device words), per model save or per model load; none is on a
fit's, a predict's or a step's path.
"""
from core.archive_member_common import ArchiveLoad
from core.device_route import DeviceRoute
from core.member_families import MEMBER_FAMILY_NN_SCVI
from core.member_late_entry import member_late_publish
from core.member_schema_types import SchemaValue
from scvi.scvi_member import scvi_member_settings, scvi_member_device_set, scvi_member_file_bytes, scvi_member_v2
from scvi.scvi_archive import scvi_archive_load
from sequence.sequential_member import sequential_model_bytes
# (NN_OPTIM's device word is core/seam_nn_optim.mojo: core/member_host_door.mojo imports it, and this module's members
# reach the host door: one module each keeps the import graph free of a cycle)


@always_inline
def seam_scvi_publish_late() raises:
    """NnScvi's member entry, late-bound (core/member_late_entry.mojo). A split build publishes it at the neural
    unit's HELLO instead (capi/split/unit_neural.mojo), before any route of the unit."""
    member_late_publish(MEMBER_FAMILY_NN_SCVI, scvi_member_v2)


@always_inline
def seam_scvi_settings(state: Int, mut keys: List[String], mut values: List[SchemaValue]) raises:
    """autograd/scvi_member.mojo `scvi_member_settings` (once per SCVI load)."""
    scvi_member_settings(state, keys, values)


@always_inline
def seam_scvi_device_set(state: Int, device: String) raises:
    """autograd/scvi_member.mojo `scvi_member_device_set` (once per construction)."""
    scvi_member_device_set(state, device)


@always_inline
def seam_scvi_file_bytes(state: Int) raises -> List[UInt8]:
    """autograd/scvi_member.mojo `scvi_member_file_bytes` (once per model save)."""
    return scvi_member_file_bytes(state)


@always_inline
def seam_scvi_archive_load(bytes: Int, length: Int, family_block: Int) raises -> ArchiveLoad:
    """autograd/scvi_archive.mojo `scvi_archive_load` (once per model load)."""
    return scvi_archive_load(bytes, length, family_block)


@always_inline
def seam_sequential_model_bytes(route: DeviceRoute, state: Int) raises -> List[UInt8]:
    """sequence/sequential_member.mojo `sequential_model_bytes` (once per model save)."""
    return sequential_model_bytes(route, state)
