# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A LANGUAGE MODEL TRAINER'S TYPED STATE, READ BY ANOTHER FAMILY (lane w57-trainer, 2026-12-13): what
training/cross_vendor_trainer_member.mojo `cross_lm_state_copy` (the CrossVendor family: a
ParallelByteLanguageModelTrainer or a cross_vendor.Worker built from a LanguageModelTrainer) needs of the LmByte member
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
from training.byte_lm_member import byte_lm_trainer_state_copy


@always_inline
def byte_lm_state_copy_into(state: Int, data_at: Int) raises:
    """The detached typed state of LmByte trainer state `state`, assigned to the caller's ByteCoreData at `data_at`."""
    MutPointer[ByteCoreData, MutUntrackedOrigin](unsafe_from_address=data_at)[] = byte_lm_trainer_state_copy(state)
