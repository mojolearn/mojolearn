# SPDX-License-Identifier: Apache-2.0
"""x_prep/seam_prep.mojo IN A SPLIT BUILD (sub-lane split-stack-prep, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py for the front and every unit): the same names, each asking the prep unit
(capi/split/unit_prep.mojo, core/split_unit.mojo SPLIT_OP_SEAM) for the entry's C pointer, or for the one whole
answer. Imports no prep-stack operation, so no family unit and not the front compiles one.

COST (the single form's WHEN): an entry is asked of the unit once per entry per process (`SplitPrepEntries`, one
acquire load afterwards, whether the caller is a route row, a function plan, a score call or a META operation); a
whole answer (R^2 value, Scaler direct word, Scrublet publication) is one unit call with two small request lists per
call of it. The pointer an entry answers is kept in the caller's plan; every later call is the same indirect call as
the single library's, now into the prep unit's code.
"""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTIONS, SPLIT_SECTION
from core.split_unit_map import SPLIT_UNIT_PREP
from core.seam_ids_prep import (
    SEAM_PREP_ENTRY, SEAM_PREP_SCALER_DIRECT, SEAM_PREP_R2_VALUE, SEAM_PREP_R2_WEIGHTED_VALUE,
    SEAM_PREP_SCRUBLET_PUBLISH,
    PREP_ENTRY_XP_TRANSPORT_HOST, PREP_ENTRY_XP_TRANSPORT_DEVICE, PREP_ENTRY_METRICS_PROGRAM_HOST,
    PREP_ENTRY_METRICS_PROGRAM_DEVICE, PREP_ENTRY_METRICS_R2_HOST, PREP_ENTRY_METRICS_R2_DEVICE,
    PREP_ENTRY_METRICS_CLUSTER_HOST, PREP_ENTRY_METRICS_CLUSTER_DEVICE, PREP_ENTRY_SCORECARD_OPS_HOST,
    PREP_ENTRY_SCORECARD_OPS_DEVICE, PREP_ENTRY_SCALER_NATIVE_HOST, PREP_ENTRY_SCALER_NATIVE_DEVICE,
    PREP_ENTRY_PREP_PROGRAM_HOST, PREP_ENTRY_PREP_PROGRAM_DEVICE, PREP_ENTRY_PREP_MEMBER_STORE,
    PREP_ENTRY_COUNT, prep_entry_of,
)


struct SplitPrepEntries(Defaultable, Movable):
    """audit-round3 (2026-12-09): the prep unit's entry addresses, asked of the unit ONCE per entry per library
    section and kept for the process (a unit is never closed: core/split_unit.mojo): `entries[section *
    PREP_ENTRY_COUNT + which]`, 0 until asked. Several of these entries are asked per public call, not per route
    (covariance/fn_entry.mojo `cov_fn_plan`, every covariance function call; metricsfn/member_score.mojo, every score
    call; ensemble/member_route_rows_meta.mojo `meta_route_entries`, three per META / model-selection operation): with
    this table each is one acquire load after its first ask, not a unit call with two request lists. Two first askers
    racing store the same address."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * PREP_ENTRY_COUNT, fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitPrepEntries, "MojolearnSplitPrepEntriesV1", 1]


def _prep_entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` of the prep unit of this library's column (its address is the seam's result word), asked of the
    unit at its first use on this section and kept (`SplitPrepEntries`)."""
    if which < 0 or which >= PREP_ENTRY_COUNT:
        raise Error("RuntimeError: mojolearn core: no prep unit entry " + String(which))
    var slot = _ENTRIES.get_or_create_ptr()
    var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()) + (
        SPLIT_SECTION * PREP_ENTRY_COUNT + which)
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if address == 0:
        var addresses = List[Int]()
        var ints: List[Int] = [which]
        address = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_ENTRY, addresses, ints^)
        if address == 0:
            raise Error("RuntimeError: mojolearn core: the prep unit answered no entry " + String(which))
        Atomic.store[ordering=Ordering.RELEASE](word, Int64(address))
    return prep_entry_of(address)


def seam_xp_transport_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_XP_TRANSPORT_HOST)


def seam_xp_transport_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_XP_TRANSPORT_DEVICE)


def seam_scorecard_ops_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_SCORECARD_OPS_HOST)


def seam_scorecard_ops_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_SCORECARD_OPS_DEVICE)


def seam_prep_program_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_PREP_PROGRAM_HOST)


def seam_prep_program_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_PREP_PROGRAM_DEVICE)


def seam_scrublet_ops_publish() raises:
    var addresses = List[Int]()
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_SCRUBLET_PUBLISH, addresses, ints^)


def seam_metrics_program_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_METRICS_PROGRAM_HOST)


def seam_metrics_program_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_METRICS_PROGRAM_DEVICE)


def seam_metrics_r2_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_METRICS_R2_HOST)


def seam_metrics_r2_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_METRICS_R2_DEVICE)


def seam_metrics_cluster_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_METRICS_CLUSTER_HOST)


def seam_metrics_cluster_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_METRICS_CLUSTER_DEVICE)


def seam_metrics_r2_value(y_addr: Int, yh_addr: Int, n: Int) raises -> Float32:
    var value = Float32(0.0)
    var addresses: List[Int] = [Int(UnsafePointer(to=value))]
    var ints: List[Int] = [y_addr, yh_addr, n]
    _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_R2_VALUE, addresses, ints^)
    _ = addresses
    return value


def seam_metrics_r2_weighted_value(y_addr: Int, yh_addr: Int, w_addr: Int, n: Int) raises -> Float32:
    var value = Float32(0.0)
    var addresses: List[Int] = [Int(UnsafePointer(to=value))]
    var ints: List[Int] = [y_addr, yh_addr, w_addr, n]
    _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_R2_WEIGHTED_VALUE, addresses, ints^)
    _ = addresses
    return value


def seam_scaler_native_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_SCALER_NATIVE_HOST)


def seam_scaler_native_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_SCALER_NATIVE_DEVICE)


def seam_scaler_host_direct() raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [0]
    return split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_SCALER_DIRECT, addresses, ints^)


def seam_scaler_device_direct() raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [1]
    return split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_SCALER_DIRECT, addresses, ints^)


def seam_prep_member_store() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_PREP_MEMBER_STORE)
