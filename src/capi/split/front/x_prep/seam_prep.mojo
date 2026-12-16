# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_prep/seam_prep.mojo IN A SPLIT BUILD (sub-lane split-stack-prep, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py for the front and every unit): the same names, each asking the prep unit
(capi/split/unit_prep.mojo, core/split_unit.mojo SPLIT_OP_SEAM) for the entry's C pointer, or for the one whole
answer. Imports no prep-stack operation, so no family unit and not the front compiles one.

COST (the single form's WHEN): an entry is asked of the unit once per entry per process (`SplitPrepEntries`, one
acquire load afterwards, whether the caller is a route row, a function plan, a score call or a META operation); the
Scaler direct words and the Scrublet publication are asked once per section and kept likewise (audit2-seams); an R^2
value is one indirect call through the kept R^2 host entry (no unit request). The pointer an entry answers is kept
in the caller's plan; every later call is the same indirect call as
the single library's, now into the prep unit's code.
"""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.shared_slot import SharedSlot
from core.seam_ids_prep import PREP_METRICS_OP_R2, PREP_METRICS_OP_R2_WEIGHTED  # = MR_R2 / MR_R2_WEIGHTED (asserted in unit_prep)
from core.split_unit import split_unit_seam, SPLIT_SECTIONS, SPLIT_SECTION
from core.split_unit_names import SPLIT_UNIT_PREP
from core.seam_ids_prep import (
    SEAM_PREP_ENTRY, SEAM_PREP_SCALER_DIRECT,
    SEAM_PREP_SCRUBLET_PUBLISH,
    PREP_ENTRY_XP_TRANSPORT_HOST, PREP_ENTRY_XP_TRANSPORT_DEVICE, PREP_ENTRY_METRICS_PROGRAM_HOST,
    PREP_ENTRY_METRICS_PROGRAM_DEVICE, PREP_ENTRY_METRICS_R2_HOST, PREP_ENTRY_METRICS_R2_DEVICE,
    PREP_ENTRY_METRICS_CLUSTER_HOST, PREP_ENTRY_METRICS_CLUSTER_DEVICE, PREP_ENTRY_SCORECARD_OPS_HOST,
    PREP_ENTRY_SCORECARD_OPS_DEVICE, PREP_ENTRY_SCALER_NATIVE_HOST, PREP_ENTRY_SCALER_NATIVE_DEVICE,
    PREP_ENTRY_PREP_PROGRAM_HOST, PREP_ENTRY_PREP_PROGRAM_DEVICE, PREP_ENTRY_PREP_MEMBER_STORE,
    PREP_ENTRY_COUNT, prep_entry_of,
)


#: the per-section words after the entries (SplitPrepEntries note)
comptime _WORDS = 3
comptime _WORD_SCALER_HOST = 0
comptime _WORD_SCALER_DEVICE = 1
comptime _WORD_SCRUBLET = 2


struct SplitPrepEntries(Defaultable, Movable):
    """audit-round3 (2026-12-09): the prep unit's entry addresses, asked of the unit ONCE per entry per library
    section and kept for the process (a unit is never closed: core/split_unit.mojo): `entries[section *
    PREP_ENTRY_COUNT + which]`, 0 until asked. Several of these entries are asked per public call, not per route
    (covariance/fn_entry.mojo `cov_fn_plan`, every covariance function call; metricsfn/member_score.mojo, every score
    call; ensemble/member_route_rows_meta.mojo `meta_route_entries`, three per META / model-selection operation): with
    this table each is one acquire load after its first ask, not a unit call with two request lists. Two first askers
    racing store the same address.
    audit2-seams (2026-12-09; V2): after the entries, `_WORDS` words per section, `entries[SPLIT_SECTIONS *
    PREP_ENTRY_COUNT + section * _WORDS + k]`: k 0 / 1 the Scaler host / device direct word as (word << 1) | 1, k 2 the
    Scrublet table's publication done (1); 0: not asked. Each is a compile-time answer of the prep unit (or a
    publication that is a no-op once made), so a Scaler route or a Scrublet construction reads one word instead of a
    prep-unit call with two request lists."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * (PREP_ENTRY_COUNT + _WORDS), fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitPrepEntries, "MojolearnSplitPrepEntriesV2", 2]
comptime _WordPtr = MutPointer[Int64, MutUntrackedOrigin]


def _word_at(k: Int) raises -> _WordPtr:
    """The section's word `k` after the entries (SplitPrepEntries note)."""
    var slot = _ENTRIES.get_or_create_ptr()
    return rebind[_WordPtr](slot[].entries.unsafe_ptr()) + (
        SPLIT_SECTIONS * PREP_ENTRY_COUNT + SPLIT_SECTION * _WORDS + k)


def _scaler_direct(device: Int) raises -> Int:
    """The prep unit's Scaler direct word for `device` (0 host, 1 device), asked once per section and kept."""
    var word = _word_at(_WORD_SCALER_DEVICE if device != 0 else _WORD_SCALER_HOST)
    var kept = Int(Atomic.load[ordering=Ordering.ACQUIRE](word))
    if kept != 0:
        return kept >> 1
    var addresses = List[Int]()
    var ints: List[Int] = [device]
    var answer = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_SCALER_DIRECT, addresses, ints^)
    Atomic.store[ordering=Ordering.RELEASE](word, Int64((answer << 1) | 1))
    return answer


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
    # audit2-seams: the publication is made once per section (the unit's body publishes unless published, into the
    # process-wide table); afterwards one acquire load (was a prep-unit call per Scrublet construction)
    var done = _word_at(_WORD_SCRUBLET)
    if Atomic.load[ordering=Ordering.ACQUIRE](done) != 0:
        return
    var addresses = List[Int]()
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_SCRUBLET_PUBLISH, addresses, ints^)
    Atomic.store[ordering=Ordering.RELEASE](done, Int64(1))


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
    # audit2-seams (relayed by audit2-classical, 2026-12-09): every estimator score crossed twice (front -> metricsfn
    # unit -> prep unit by a request-list seam). Now the R^2 host entry the prep unit answered once (SplitPrepEntries)
    # is called directly, op MR_R2: the same body `_r2_value`, its Float32 written widened to Float64 and narrowed back
    # here (exact: bits unchanged)
    var value = Float64(0.0)
    var addresses: List[Int] = [y_addr, yh_addr, Int(UnsafePointer(to=value))]
    var ints: List[Int] = [n]
    _ = native_descriptor_call(_prep_entry(PREP_ENTRY_METRICS_R2_HOST), PREP_METRICS_OP_R2, addresses, ints, List[Float64]())
    var answer = value
    return Float32(answer)


def seam_metrics_r2_weighted_value(y_addr: Int, yh_addr: Int, w_addr: Int, n: Int) raises -> Float32:
    # audit2-seams: as `seam_metrics_r2_value`, op MR_R2_WEIGHTED (the body `_r2_weighted_value`)
    var value = Float64(0.0)
    var addresses: List[Int] = [y_addr, yh_addr, w_addr, Int(UnsafePointer(to=value))]
    var ints: List[Int] = [n]
    _ = native_descriptor_call(_prep_entry(PREP_ENTRY_METRICS_R2_HOST), PREP_METRICS_OP_R2_WEIGHTED, addresses, ints,
                               List[Float64]())
    var answer = value
    return Float32(answer)


def seam_scaler_native_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_SCALER_NATIVE_HOST)


def seam_scaler_native_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_SCALER_NATIVE_DEVICE)


def seam_scaler_host_direct() raises -> Int:
    return _scaler_direct(0)


def seam_scaler_device_direct() raises -> Int:
    return _scaler_direct(1)


def seam_prep_member_store() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_PREP_MEMBER_STORE)
