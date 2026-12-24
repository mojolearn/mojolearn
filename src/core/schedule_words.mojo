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

#: a schedule's `base_lrs` export block, MEMBER_BLOCK_FAMILY + this (each group's initial_lr, float64): written by
#: training/schedule_member.mojo, read by sequence/sequence_schedule_schema.mojo `schedule_base_lr`
comptime SCHEDULE_BASE_LRS_AT = 11

#: a schedule's load_state_dict (its PREDICT query), and the two blocks, MEMBER_BLOCK_FAMILY + these, of its settings now
#: under its constructor's parameter names (training/schedule_member.mojo `_params_out`; the names are asked first):
#: core/member_state_ops.mojo `member_state_schedule_loaded` writes them into the state's named values after the load, so
#: get_params, the attributes, set_params and a clone answer the settings the schedule steps with (lane w800)
comptime SCHEDULE_Q_LOAD_STATE_DICT = 8
comptime SCHEDULE_PARAM_NAMES_AT = 14
comptime SCHEDULE_PARAM_WORDS_AT = 15

# (lane w662: `optimizer_schedule_config_kind`, a schedule config's kind name for from_config, deleted with
# from_config and its record; recoverable at 39dcd3ae75)
