# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FRONT'S CALLS INTO THE LANGUAGE-MODEL FAMILIES (lane split-build round 2, 2026-12-08): the places the core's
shared code (core/member_state_ops.mojo, core/archive_member_entry.mojo, core/member_digest.mojo) calls a tokenizer or
byte-LM body. In the single library these are the direct calls, inlined (the same code as before the move). A split
build stages capi/split/front/core/seam_language.mojo over this file: the same names, each call through the language
unit's entry (core/split_unit.mojo SPLIT_OP_SEAM).

Each is called once per state output's adoption (tok_state_mint), per model save or load, or per digest_ read; none is
on a fit's, a generation's or a step's path.
"""
from core.device_route import DeviceRoute
from training.byte_lm_member import byte_lm_model_save, byte_lm_trainer_from_checkpoint_bytes, byte_lm_member_digest
from core.byte_lm_format import byte_lm_model_format_is  # model-free: the split front calls it directly too# (the tokenizer's adoption is core/seam_lm_tok.mojo: each importer keeps exactly the module edges it had)


@always_inline
def seam_byte_lm_model_save(state: Int) raises -> List[UInt8]:
    """training/byte_lm_member.mojo `byte_lm_model_save` (once per model save)."""
    return byte_lm_model_save(state)


@always_inline
def seam_byte_lm_model_format_is(bytes: Int, length: Int) raises -> Bool:
    """training/byte_lm_member.mojo `byte_lm_model_format_is` (once per model load or format question)."""
    return byte_lm_model_format_is(bytes, length)


@always_inline
def seam_byte_lm_trainer_from_checkpoint_bytes(bytes: Int, length: Int, resident: Int, route: DeviceRoute) raises -> Int:
    """training/byte_lm_member.mojo `byte_lm_trainer_from_checkpoint_bytes` (once per model load)."""
    return byte_lm_trainer_from_checkpoint_bytes(bytes, length, resident, route)


@always_inline
def seam_byte_lm_member_digest(state: Int, training: Bool) raises -> String:
    """training/byte_lm_member.mojo `byte_lm_member_digest` (once per digest_ read)."""
    return byte_lm_member_digest(state, training)
