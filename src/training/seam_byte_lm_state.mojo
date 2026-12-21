# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A LANGUAGE MODEL TRAINER'S TYPED STATE, READ BY ANOTHER FAMILY (lane w57-trainer, 2026-12-13): what
training/cross_vendor_trainer_member.mojo `cross_lm_state_copy` (the training cell of a LanguageModelTrainer made with
devices, lane w540-p4: was a the retired multi-device byte LM trainer class; or a cross_vendor.Worker built from a
LanguageModelTrainer) needs of the LmByte member
(training/byte_lm_member.mojo): the detached copy of one trainer state, `byte_lm_trainer_state_copy`.

In the single library this is the direct call, inlined (@always_inline). A split build stages
capi/split/front/training/seam_byte_lm_state.mojo over this file: the same name, one call of the lmbyte unit
(capi/split/unit_lmbyte.mojo answers SEAM_BYTE_LM_STATE_COPY with the same direct call on the caller's value by
address), so the meta unit compiles none of the LmByte member (hubs.tsv at 684438c419: 50 files / 19,592 lines reached
only through that import, the host byte-LM execution among them).

`data_at` is the address of a `ByteCoreData` the caller owns (any value: it is replaced whole). The address form keeps
the split form free of this family's types (tools/ops/layering.json rule d).

COST: once per construction of a trainer from a trainer state (the copy itself downloads or copies the whole model
state once, as before). Never per step.
"""
from core.seam_ids_w57 import SEAM_BYTE_LM_STATE_COPY  # staged with the single form's closure (the split form's word)
from training.byte_lm_trainer_core import ByteCoreData
from training.byte_lm_member import byte_lm_trainer_state_copy, byte_lm_parallel_cell_of


@always_inline
def byte_lm_state_copy_into(state: Int, data_at: Int) raises:
    """The detached typed state of LmByte trainer state `state`, assigned to the caller's ByteCoreData at `data_at`."""
    MutPointer[ByteCoreData, MutUntrackedOrigin](unsafe_from_address=data_at)[] = byte_lm_trainer_state_copy(state)


@always_inline
def byte_lm_parallel_cell(state: Int) raises -> Int:
    """(lane w540-p4, NO_DUPLICATES P4) The training cell of LmByte trainer state `state` made with `devices`
    (training/byte_lm_member.mojo `byte_lm_parallel_cell_of`; refused in words for a trainer made without devices): what
    a cross_vendor.Worker's `trainer` and state_hash(trainer=) read (was a the retired multi-device byte LM trainer class state's
    cell). Once per Worker construction or run and per state_hash call. Split form: core/seam_ids_w57.mojo
    SEAM_BYTE_LM_PARALLEL_CELL."""
    return byte_lm_parallel_cell_of(state)
