# SPDX-License-Identifier: Apache-2.0
"""THE SCHEDULE SESSION CELL'S WORDS (lane w57-trainer, 2026-12-13): the operation codes of
training/byte_lm_door_run.mojo `byte_lm_schedule_cell_v1`, the entry that makes and frees a byte-LM schedule session
(`ByteScheduleSession`) on the heap of the library that compiles the cooperative sessions. Constants only, no import:
the entry (training/byte_lm_door_run.mojo) and its one caller (training/cross_vendor_trainer_member.mojo, which
compiles none of the sessions) both read them.

  NEW   ints [schedule kind]              result: the address of a new, lazy session (no device work until OPEN)
  FREE  addresses [the session's address] result: 0; the session is destroyed and its heap cell freed (address 0: none)
"""

comptime BYTE_SCHEDULE_CELL_NEW = 0
comptime BYTE_SCHEDULE_CELL_FREE = 1
comptime BYTE_SCHEDULE_CELL_OPERATIONS = 2
