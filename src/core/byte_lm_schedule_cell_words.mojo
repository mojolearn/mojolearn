# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCHEDULE SESSION CELL'S WORDS (lane w57-trainer, 2026-12-13; the release entry: lane w58-finish): what the
owner of a byte-LM schedule session (`ByteScheduleSession`, training/byte_lm_door_run.mojo) needs to make one and to
destroy it on the heap of the library that compiles the cooperative sessions. Constants and one function type, no
import: the entries (training/byte_lm_door_run.mojo) and their one caller (training/cross_vendor_trainer_member.mojo,
which compiles none of the sessions) both read them.

  `byte_lm_schedule_cell_v1` (a descriptor entry: it can refuse, and reports through the sink)
    NEW   ints [schedule kind]   result: the address of a new, lazy session (no device work until OPEN)

  `byte_lm_schedule_session_release_v1` (`ByteScheduleRelease`: one address in, nothing out, CANNOT refuse or raise)
    destroys the session at the address and frees its heap cell; address 0 does nothing.

OWNERSHIP (the whole contract; nothing else may free a session):
  - A session has exactly one owner: the `CrossTrainerCell` whose construction asked NEW for it
    (`cross_trainer_new`), which keeps the address in `schedule_session` and the release entry in
    `schedule_release`, both set once and never rewritten.
  - Every other holder borrows the address for the length of one call (the schedule table's OPEN, STEP, EXPORT,
    CLOSE ... through the trainer's descriptor record) and keeps nothing.
  - Only the owner releases it, exactly once: in `cross_trainer_free`, after the quiet close, with the device's
    work lock held (the session's destruction frees device buffers and contexts), and before the owner's own cell
    is destroyed, so the address cannot be read or released again.
  - The release runs in the library that made the session (the same library's allocator pairs `alloc` with `free`).
"""

comptime BYTE_SCHEDULE_CELL_NEW = 0
comptime BYTE_SCHEDULE_CELL_OPERATIONS = 1

#: the release entry's type: the session's address; no status, no error sink (there is nothing it can report)
comptime ByteScheduleRelease = def(Int) thin abi("C") -> NoneType
