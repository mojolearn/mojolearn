# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF LanguageModelTrainer(devices=) BETWEEN THE LmByte MEMBER AND ITS TRAINING CELL (lane w540-p4,
NO_DUPLICATES P4, 2026-12-20; the class the retired multi-device byte LM trainer class became the base trainer's `devices`). A leaf:
no imports, so the LmByte member (training/byte_lm_member.mojo), the seam (training/seam_byte_parallel.mojo and its
split form) and the cell's entry (training/byte_parallel_entry.mojo, the meta unit's) name the same words.

THE LATE KEY. In the single library the cell's entry is published under BYTE_PARALLEL_LATE_KEY
(core/member_late_entry.mojo) by core/member_state_ops.mojo before an LmByte construction (core/seam_meta_state.mojo
`seam_meta_publish_late`), so the LmByte member, which the cell's module imports (through
training/seam_byte_lm_state.mojo), never imports the cell: no module cycle. A split build asks the meta unit
(core/seam_ids_w57.mojo SEAM_BYTE_PARALLEL).

THE OPERATIONS (the first int word; then the operation's words, all ints, addresses as ints):
  BP_NEW        state word, logical_shards, pool given (0 / 1), pool value (0 / 1), schedule, device count, the
                devices                                                         -> the cell's address
  BP_FREE       cell                                                            -> 0 (never raises)
  BP_STEP       cell, ids address, losses address (float64, logical_shards)    -> the committed step
  BP_STATE      cell, parameters, m, v, flags (the caller's buffers), the address of a List[UInt8] the metadata text
                is assigned to                                                  -> 0
  BP_GRADIENTS  cell, dst (float32[n_total])                                    -> 0
  BP_QUERY      cell, MemberCall address, query (the cell's own admit methods, 41 and 44 .. 55)   -> 0
  BP_INFO       cell, which (0 logical_shards, 1 a shard's batch, 2 committed step, 3 n_total, 4 schedule,
                5 closed or lost)                                               -> the word
  BP_GATHER     cell, MemberCall address (train_step_from's batches and steps)  -> the staged ids' address
"""

comptime BYTE_PARALLEL_LATE_KEY = -1005

comptime BP_NEW = 0
comptime BP_FREE = 1
comptime BP_STEP = 2
comptime BP_STATE = 3
comptime BP_GRADIENTS = 4
comptime BP_QUERY = 5
comptime BP_INFO = 6
comptime BP_GATHER = 7

comptime BP_INFO_SHARDS = 0
comptime BP_INFO_BATCH = 1
comptime BP_INFO_STEP = 2
comptime BP_INFO_TOTAL = 3
comptime BP_INFO_SCHEDULE = 4
comptime BP_INFO_CLOSED = 5
