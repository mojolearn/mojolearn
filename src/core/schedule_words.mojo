# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LEARNING-RATE SCHEDULE WORDS THE SHARED STATE OPERATIONS READ (lane split-seams-b, 2026-12-08): a schedule
config's kind name to its number (`optimizer_schedule_config_kind`, from training/optimizer_schedule_plan.mojo) and the
bits of a None item of a number tuple (`SCHEMA_NONE_NAN_BITS`, from training/optim_schema.mojo), moved here unchanged
so that core/member_state_ops.mojo's from_config record imports no training module. Both owners import them back.
Words and compares only; once per construction."""

#: leftovers3: the bits of a None item of a number tuple as every runtime sends it (parity-WIRING W-LO9): a quiet NaN
#: whose low word spells "NONE" (0x4E4F4E45), so a caller's own NaN (0x7FF8000000000000 from Python) stays a NaN
comptime SCHEMA_NONE_NAN_BITS = UInt64(0x7FF800004E4F4E45)


def optimizer_schedule_config_kind(name: String) raises -> Int:
    if name == "constant":
        return 0
    if name == "linear":
        return 1
    if name == "cosine":
        return 2
    raise Error("KeyError: unknown native schedule kind")
