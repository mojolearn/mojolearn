# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COOPERATIVE BYTE-LM SCHEDULE'S THREE ENTRIES (lane w57-trainer, 2026-12-13; the release: lane w58-finish): what
training/cross_vendor_trainer_member.mojo (the training cell of LanguageModelTrainer(devices=), the meta unit's; lane
w540-p4: was the class the retired multi-device byte LM trainer class) needs
of the cooperative multi-GPU byte-LM sessions (training/byte_lm_door_run.mojo: the replica, model-pool and offload
sessions over training/byte_lm.mojo), and nothing else of them:

  byte_schedule_entry()          the schedule descriptor table `byte_lm_schedule_v1` (15 operations: OPEN, STEP, EXPORT, ...)
  byte_schedule_cell_entry()     `byte_lm_schedule_cell_v1`: the session's heap cell, NEW
  byte_schedule_release_entry()  `byte_lm_schedule_session_release_v1`: the session's destruction, which cannot raise
                                 (type, words and the ownership contract: core/byte_lm_schedule_cell_words.mojo)

In the single library each is the direct name, inlined (@always_inline: the same function pointer the trainer named
before, no call added). A split build stages capi/split/front/training/seam_byte_schedule.mojo over this file: the same
names, each asking the training stack unit (capi/split/unit_nntrain.mojo, SEAM_NNRT_ENTRY and
SEAM_NNRT_BYTE_SCHEDULE_RELEASE; the nnrt unit until 2026-12-15) for the entry's address, so the meta unit compiles none
of the sessions (hubs.tsv at 684438c419: this edge put 214 files / 96,455 lines into it; the stack unit already
compiles the GPU byte LM they run on).

COST. All three are asked ONCE per trainer construction (`cross_trainer_new`, GPU column only): the schedule entry is
kept in the trainer's `NeuralDescriptorRecord` (as before: every OPEN, STEP, EXPORT and CLOSE is one indirect call
through that record, exactly as it was), the cell entry is called once there for NEW, the release entry is kept in the
trainer's cell for its one free. Nothing is asked per step, per shard, per batch or per token.
"""
from core.native_descriptor_abi import NativeDescriptorCall
# the seam words: imported here so a split build's stage (tools/ops/capi_split.py: the closure of the single forms)
# carries the module the split form and the stack unit read
from core.seam_ids_nnrt import (
    SEAM_NNRT_ENTRY, SEAM_NNRT_BYTE_SCHEDULE_RELEASE, NNRT_ENTRY_BYTE_LM_SCHEDULE, NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL,
)
from core.byte_lm_schedule_cell_words import ByteScheduleRelease
from training.byte_lm_door_run import (
    byte_lm_schedule_v1, byte_lm_schedule_cell_v1, byte_lm_schedule_session_release_v1,
)


@always_inline
def byte_schedule_entry() raises -> NativeDescriptorCall:
    """The byte-LM schedule descriptor table (one entry for both columns)."""
    return byte_lm_schedule_v1


@always_inline
def byte_schedule_cell_entry() raises -> NativeDescriptorCall:
    """The schedule session's cell entry (one entry for both columns)."""
    return byte_lm_schedule_cell_v1


@always_inline
def byte_schedule_release_entry() raises -> ByteScheduleRelease:
    """The schedule session's destruction (one entry for both columns). `raises` only because the split form's ask
    can refuse; the entry itself cannot."""
    return byte_lm_schedule_session_release_v1
