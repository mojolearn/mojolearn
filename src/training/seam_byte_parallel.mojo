# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LmByte MEMBER'S CALLS INTO THE TRAINING CELL OF LanguageModelTrainer(devices=) (lane w540-p4, NO_DUPLICATES P4,
2026-12-20). The cell (training/cross_vendor_trainer_member.mojo, the meta unit's code) imports the LmByte member back
through training/seam_byte_lm_state.mojo, so the member cannot import it: in the single library this module calls the
entry published under core/byte_parallel_words.mojo BYTE_PARALLEL_LATE_KEY (training/byte_parallel_entry.mojo
`byte_parallel_v1`, published by core/member_state_ops.mojo before every LmByte construction: one late-entry read
under the slot's lock per call WITH devices). A split build stages capi/split/front/training/seam_byte_parallel.mojo
over this file: the same name, one call of the meta unit (core/seam_ids_w57.mojo SEAM_BYTE_PARALLEL).

`words`: the operation and its words (core/byte_parallel_words.mojo), all ints. A trainer made without devices never
calls this (its calls pay one compare of its cell's `parallel` word)."""
from core.member_late_entry import member_late_entry
from core.entry_table import EntryRef, entry_ref_call
from core.byte_parallel_words import BYTE_PARALLEL_LATE_KEY


def byte_parallel_call(words: List[Int]) raises -> Int:
    var entry = EntryRef(member_late_entry(BYTE_PARALLEL_LATE_KEY, String("LanguageModelTrainer devices training")), 0)
    var answer = entry_ref_call(entry, 0, 0, 0, Int(words.unsafe_ptr()), len(words), 0, 0)
    _ = len(words)  # read through its address by the entry (AGENTS.md part 6)
    return answer
