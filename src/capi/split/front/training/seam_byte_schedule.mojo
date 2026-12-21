# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""training/seam_byte_schedule.mojo IN A SPLIT BUILD (lane w57-trainer, 2026-12-13; the release: lane w58-finish;
staged over it by tools/ops/capi_split.py, overlay "training/seam_byte_schedule.mojo", for the front and every unit):
the same names, each one call of the training stack unit (capi/split/unit_nntrain.mojo answers SEAM_NNRT_ENTRY with
the code address of its own `byte_lm_schedule_v1` / `byte_lm_schedule_cell_v1`, as it answers its route entries, and
SEAM_NNRT_BYTE_SCHEDULE_RELEASE with that of `byte_lm_schedule_session_release_v1`, whose type is not a descriptor
entry's; the nnrt unit held them until the neural runtime was cut into four units, 2026-12-15). Once per
LanguageModelTrainer(devices=) training cell's construction each (lane w540-p4: was the retired multi-device byte LM trainer class's;
the single form's note): the trainer keeps the schedule and
release entries, so no step, export or free asks again. Imports no family or stack module; the entries point into the
stack unit's code, which is never closed."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_NNTRAIN
from core.seam_ids_nnrt import (
    SEAM_NNRT_ENTRY, SEAM_NNRT_BYTE_SCHEDULE_RELEASE, NNRT_ENTRY_BYTE_LM_SCHEDULE, NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL,
)
from core.byte_lm_schedule_cell_words import ByteScheduleRelease


def _stack_entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_nnrt.mojo NNRT_ENTRY_*) of the stack unit on this library's column, as the thin C
    function type (capi/split/front/ensemble/seam_meta_iterimp.mojo `seam_ensemble_member_entry`'s form)."""
    var word = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=word))]
    var ints: List[Int] = [which]
    _ = split_unit_seam(SPLIT_UNIT_NNTRAIN, SEAM_NNRT_ENTRY, addresses, ints^)
    if word == 0:
        raise Error("RuntimeError: mojolearn core: the training stack unit has no entry " + String(which))
    var entry = UnsafePointer(to=word).bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def byte_schedule_entry() raises -> NativeDescriptorCall:
    return _stack_entry(NNRT_ENTRY_BYTE_LM_SCHEDULE)


def byte_schedule_cell_entry() raises -> NativeDescriptorCall:
    return _stack_entry(NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL)


def byte_schedule_release_entry() raises -> ByteScheduleRelease:
    """The stack unit's `byte_lm_schedule_session_release_v1` (the session's destruction, which cannot raise), by its
    code address: the same read as `_stack_entry`, at the release entry's own function type."""
    var word = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=word))]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_NNTRAIN, SEAM_NNRT_BYTE_SCHEDULE_RELEASE, addresses, ints^)
    if word == 0:
        raise Error("RuntimeError: mojolearn core: the training stack unit has no schedule session release entry")
    var entry = UnsafePointer(to=word).bitcast[ByteScheduleRelease]()[]
    _ = word
    return entry
