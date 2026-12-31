# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Counts of the host-to-device copies of FITTED operands, per family, for the
check "a second identical call uploads nothing"
(checks/native_tests/resident_second_call.mojo; lane fx-missing-checks,
2026-11-19).

THE FAMILIES' COUNTS ARE COMPILED ONLY UNDER `-D MOJOLEARN_RESIDENT_UPLOAD_COUNT=1`,
the define of the native checks' GPU build (pixi `check-native-gpu`,
tools/ops/native_checks_gpu_job.sh). In every other build, the wheels
included, `resident_upload_note` is an empty inline function and the readers
return 0: no counter, no slot, no lock, no instruction at the call site.

THE DEVICE HAND-OFF's two counts (RUC_HANDOFF, RUC_HANDOFF_SLOTS) are the
exception: they are counted in EVERY build (`handoff_crossing_note`,
`handoff_slot_note`; read by `handoff_crossings`, `handoff_slots`), so the
check "no host crossing between device steps" (checks/native_tests/
w25_pipeline.mojo) reads them in the unit front too, where the Pipeline's
steps run in the built library units, which never take the define (lane
w80-handoff-count, 2026-12-14); RUC_DEVICE_ANSWERS likewise (`device_answers_note`, `device_answers_alive`). The slot is the process-wide SharedSlot below,
one value for the front, every unit and a check program that opens them
(core/split_unit.mojo ONE PROCESS-WIDE STATE), so a unit's note is the
program's count. The crossings, and the blocks handed on in host memory, are in
the device lock's table (its slot is process-wide too), one count a device,
because one operation holds a device at a time (lane w1073; core/
device_work_lock.mojo). Cost: one slot lookup and one atomic add per hand-off made by
the helper (core/member_device_io.mojo), which is once per carrier step and
operation (a slot made, or a block moved across the bus), never per row; the
slot is created at the first hand-off, so a product process that makes none
(the host column) never creates it.

A family calls `resident_upload_note(RUC_<FAMILY>, cells)` at the one place
where a fitted operand (training rows, centers, an index, knots, a weight
block, a registry, optimizer state) is copied from host memory to the device:
the miss path of its resident store, or its handle's constructor. A query
upload is never noted. The check reads the totals around a call.

Each note is two atomic integer adds on the calling thread. The families'
upload sites are driver code that runs once per public call; the slot is
shared by every module in the process (core/shared_slot.mojo), and two calls
noting the same family from two threads both count (lane arena-session,
2026-11-23: the adds were plain `+=`, which could lose one).
"""
from std.atomic import Atomic, Ordering
from std.sys.compile import is_defined
from core.device_work_lock import DEVICE_WORK_CROSSINGS, DEVICE_WORK_HOST_BLOCKS, device_work_count, device_work_count_add
from core.device_work_lock import device_work_counts, device_work_count_add_at, device_work_count_at  # lane w1086a2
from core.shared_slot import SharedSlot

comptime RESIDENT_UPLOAD_COUNT = is_defined["MOJOLEARN_RESIDENT_UPLOAD_COUNT"]()

#: The families (an index into the two lists below).
comptime RUC_KDE = 0
comptime RUC_KNN_INDEX = 1
comptime RUC_KMEANS_CENTERS = 2
comptime RUC_OPTIMIZER_STATE = 3
comptime RUC_X_LINEAR = 4
comptime RUC_ISOTONIC = 5
comptime RUC_DECOMP_KIT = 6
#: THE DEVICE HAND-OFF's crossings (lane w29-device-io, core/member_device_io.mojo): a block between two members of
#: one carrier (a Pipeline step's output, a union's part) moved host to device or device to host by the carrier's
#: helper (`member_handoff_put` / `member_handoff_read`), never a fitted operand. The check of "no host step between
#: device steps" (checks/native_tests/w25_pipeline.mojo, every build and form) reads it around a call. Counted in
#: every build (`handoff_crossing_note`, module note), in the record of the device whose holder made it (lane w1073).
comptime RUC_HANDOFF = DEVICE_WORK_CROSSINGS
#: The device answers alive (lane w1332): one more where core/device_result.mojo allocates a RESULT's device words, one less
#: where it frees them, in every build (a field over a store's slot, core/member_device_io.mojo, is the store's to count).
#: The verify reads it around a refused call of a session (core/verify_run.mojo `_lane_call`): a call refused after its run holds none of its answers.
comptime RUC_DEVICE_ANSWERS = 7
#: The hand-off slots a carrier made for a step's device output (`member_handoff_new`): the same check reads it to
#: know the device route was taken (a chain whose every block stayed on the host also crosses nothing).
comptime RUC_HANDOFF_SLOTS = 8
#: The blocks a chain on a GPU route handed from one estimator to the next in HOST memory (audit w1042a;
#: core/member_chain.mojo): the one that made it brought it home, the next one uploads it. Counted where the block is made,
#: once a block, never on a CPU route. A Pipeline's `execution_` reads this and RUC_HANDOFF around its fit
#: (ensemble/meta_pipeline_run.mojo `pipe_fit`).
comptime RUC_HANDOFF_BLOCKS = DEVICE_WORK_HOST_BLOCKS
#: (the lists below: the families, RUC_DEVICE_ANSWERS and RUC_HANDOFF_SLOTS)
comptime RUC_FAMILIES = 9


struct _ResidentUploadCounts(Defaultable, Movable):
    #: one Int64 word per family each, changed only by atomic adds
    var copies: List[Int64]
    var cells: List[Int64]

    def __init__(out self):
        self.copies = List[Int64](length=RUC_FAMILIES, fill=Int64(0))
        self.cells = List[Int64](length=RUC_FAMILIES, fill=Int64(0))


@always_inline
def _ruc_word(mut words: List[Int64], family: Int) -> MutPointer[Int64, MutUntrackedOrigin]:
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr())).unsafe_offset(family)


# Without the define only the hand-off's notes below create the slot (the
# struct and the name are the same in every build, so a check program built
# with the define and units built without it meet one value).
comptime _RUC_SLOT = SharedSlot[_ResidentUploadCounts, "MojolearnResidentUploadCountsV2"]


@always_inline
def resident_upload_note(family: Int, cells: Int) raises:
    """One host-to-device copy of `cells` fitted words of `family`."""
    comptime if RESIDENT_UPLOAD_COUNT:
        var slot = _RUC_SLOT.get_or_create_ptr()
        _ = Atomic[Int64].fetch_add(_ruc_word(slot[].copies, family), Int64(1))
        _ = Atomic[Int64].fetch_add(_ruc_word(slot[].cells, family), Int64(cells))
    return


def resident_upload_copies(family: Int) raises -> Int:
    """The family's fitted copies since process start (0 without the define)."""
    comptime if RESIDENT_UPLOAD_COUNT:
        var slot = _RUC_SLOT.get_or_create_ptr()
        return Int(Atomic.load[ordering=Ordering.ACQUIRE](_ruc_word(slot[].copies, family)))
    return 0


@always_inline
def handoff_crossing_note() raises:
    """One block moved host to device or device to host by the hand-off helper: a count of the device's holder
    (core/device_work_lock.mojo THE COUNTS OF A DEVICE'S HOLDER)."""
    device_work_count_add[RUC_HANDOFF]()


@always_inline
def handoff_slot_note() raises:
    """One hand-off slot made for a step's device output (RUC_HANDOFF_SLOTS)."""
    var slot = _RUC_SLOT.get_or_create_ptr()
    _ = Atomic[Int64].fetch_add(_ruc_word(slot[].copies, RUC_HANDOFF_SLOTS), Int64(1))


def device_answers_note(step: Int):
    """One device answer made (`step` 1) or freed (-1): one slot lookup and one atomic add beside the allocation. Never raises:
    a free runs where nothing may (a slot that cannot be made counts nothing)."""
    try:
        var slot = _RUC_SLOT.get_or_create_ptr()
        _ = Atomic[Int64].fetch_add(_ruc_word(slot[].copies, RUC_DEVICE_ANSWERS), Int64(step))
    except:
        pass


def device_answers_alive() raises -> Int:
    """The device answers that have an owner now, every unit of the process included."""
    var slot = _RUC_SLOT.get_or_create_ptr()
    return Int(Atomic.load[ordering=Ordering.ACQUIRE](_ruc_word(slot[].copies, RUC_DEVICE_ANSWERS)))


def handoff_counts() -> Int:
    """The address a state keeps to count and read with no named-slot read (core/device_work_lock.mojo
    `device_work_counts`): resolved once where a chain's state is made. Never raises."""
    return device_work_counts()


@always_inline
def handoff_host_block_note_at(counts: Int) raises:
    """One block a chain on a GPU route handed on in host memory: a count of the device's holder too, at the address the
    chain kept (`handoff_counts`: one load and one atomic add; 0: the table is looked up by its name, as every such
    block's count was before lane w1086a2)."""
    device_work_count_add_at[RUC_HANDOFF_BLOCKS](counts)


def handoff_crossings_at(counts: Int) raises -> Int:
    """`handoff_crossings` by a state that kept `handoff_counts`."""
    return device_work_count_at[RUC_HANDOFF](counts)


def handoff_host_blocks_at(counts: Int) raises -> Int:
    """The blocks chains on a GPU route handed on in host memory, counted and read as `handoff_crossings`, by a state
    that kept `handoff_counts`."""
    return device_work_count_at[RUC_HANDOFF_BLOCKS](counts)


def handoff_crossings() raises -> Int:
    """The hand-off helper's host <-> device crossings of the calling thread's device since process start, every unit of
    the process included. The difference of two reads inside one operation is that operation's own (it holds the device)."""
    return device_work_count[RUC_HANDOFF]()


def handoff_slots() raises -> Int:
    """The hand-off slots made since process start, every unit of the process included."""
    var slot = _RUC_SLOT.get_or_create_ptr()
    return Int(Atomic.load[ordering=Ordering.ACQUIRE](_ruc_word(slot[].copies, RUC_HANDOFF_SLOTS)))

