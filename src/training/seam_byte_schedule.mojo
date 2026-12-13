# SPDX-License-Identifier: Apache-2.0
"""THE COOPERATIVE BYTE-LM SCHEDULE'S TWO ENTRIES (lane w57-trainer, 2026-12-13): what
training/cross_vendor_trainer_member.mojo (ParallelByteLanguageModelTrainer, the meta unit's CrossVendor family) needs
of the cooperative multi-GPU byte-LM sessions (training/byte_lm_door_run.mojo: the replica, model-pool and offload
sessions over training/byte_lm.mojo), and nothing else of them:

  byte_schedule_entry()       the schedule descriptor table `byte_lm_schedule_v1` (15 operations: OPEN, STEP, EXPORT, ...)
  byte_schedule_cell_entry()  `byte_lm_schedule_cell_v1`: the session's heap cell, NEW and FREE
                              (training/byte_lm_schedule_cell_words.mojo)

In the single library each is the direct name, inlined (@always_inline: the same function pointer the trainer named
before, no call added). A split build stages capi/split/front/training/seam_byte_schedule.mojo over this file: the same
names, each asking the neural stack unit (capi/split/unit_nnrt.mojo, SEAM_NNRT_ENTRY) for the entry's address, so the
meta unit compiles none of the sessions (hubs.tsv at 684438c419: this edge put 214 files / 96,455 lines into it; the
stack unit already compiles the GPU byte LM they run on).

COST. Both are asked ONCE per trainer construction (`cross_trainer_new`, GPU column only) and kept: the schedule entry
in the trainer's `NeuralDescriptorRecord` (as before: every OPEN, STEP, EXPORT and CLOSE is one indirect call through
that record, exactly as it was), the cell entry in the trainer's cell for its one FREE. Nothing is asked per step, per
shard, per batch or per token.
"""
from core.native_descriptor_abi import NativeDescriptorCall
# the seam words: imported here so a split build's stage (tools/ops/capi_split.py: the closure of the single forms)
# carries the module the split form and the stack unit read
from core.seam_ids_nnrt import SEAM_NNRT_ENTRY, NNRT_ENTRY_BYTE_LM_SCHEDULE, NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL
from training.byte_lm_door_run import byte_lm_schedule_v1, byte_lm_schedule_cell_v1


@always_inline
def byte_schedule_entry() raises -> NativeDescriptorCall:
    """The byte-LM schedule descriptor table (one entry for both columns)."""
    return byte_lm_schedule_v1


@always_inline
def byte_schedule_cell_entry() raises -> NativeDescriptorCall:
    """The schedule session's cell entry (one entry for both columns)."""
    return byte_lm_schedule_cell_v1
