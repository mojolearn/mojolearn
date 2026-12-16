# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE w57-trainer (wave 57, 2026-12-13), in its range 740-749 (720-739 is lane w55-layers',
core/seam_ids_layers.mojo): the ids a unit answers under core/split_unit.mojo SPLIT_OP_SEAM for that lane's cuts of
the byte-LM imports. A leaf: no imports, so a single form, its split form and the answering unit root name the same
word. Words only.

THE RULE: each is asked ONCE per construction of the asking state; nothing here is asked per call, step, shard, batch
or token."""

# ---- training/seam_byte_lm_state.mojo (the lmbyte unit)
#: `byte_lm_state_copy_into`: addresses [the caller's ByteCoreData (assigned)]; ints after the id [the LmByte trainer's
#: state word]; no answer word. The unit copies its LanguageModelTrainer state's typed state
#: (training/byte_lm_member.mojo `byte_lm_trainer_state_copy`). Once per ParallelByteLanguageModelTrainer or
#: cross_vendor.Worker built from a LanguageModelTrainer state.
comptime SEAM_BYTE_LM_STATE_COPY = 740
