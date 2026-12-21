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
#: (training/byte_lm_member.mojo `byte_lm_trainer_state_copy`). Once per LanguageModelTrainer(devices=) training cell
#: (lane w540-p4: was per the retired multi-device byte LM trainer class) or cross_vendor.Worker built from a LanguageModelTrainer
#: state.
comptime SEAM_BYTE_LM_STATE_COPY = 740

# ---- lane w540-p4 (NO_DUPLICATES P4, 2026-12-20): LanguageModelTrainer(devices=) in this lane's range
#: training/seam_byte_parallel.mojo `byte_parallel_call` (the meta unit): no addresses; ints after the id [the
#: operation word, then its words: core/byte_parallel_words.mojo]; the answer word is the operation's. The training
#: cell of a LanguageModelTrainer made with devices lives in the meta unit (training/cross_vendor_trainer_member.mojo,
#: was the retired multi-device byte LM trainer class's); the LmByte member reaches it through this seam. NEW once per construction
#: (and per load_state_dict / load_parameters, which rebuild it); STEP and the exports once per call WITH devices
#: (a call without devices never reaches it).
comptime SEAM_BYTE_PARALLEL = 741
#: training/seam_byte_lm_state.mojo `byte_lm_parallel_cell` (the lmbyte unit): no addresses; ints after the id [the
#: LmByte trainer's state word]; the answer word is the address of its training cell (refused in words when the trainer
#: was made without devices). Once per cross_vendor.Worker construction or run and per state_hash(trainer=).
comptime SEAM_BYTE_LM_PARALLEL_CELL = 742
