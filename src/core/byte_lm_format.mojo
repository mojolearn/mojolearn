# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The byte-LM JSON checkpoint's format test, in a module with no model code (moved unchanged from
training/byte_lm_member.mojo by lane split-build round 2, 2026-12-08): the front's model-format question
(core/archive_member_entry.mojo) asks it for every model file, so a split front answers it without opening the
language unit. training/byte_lm_member.mojo and training/byte_lm_checkpoint_codec.mojo import it from here.

In core/ since lane untangle-front (2026-12-09; git mv from training/, unchanged): the front's split form
(capi/split/front/core/seam_language.mojo) imports it, and a split form imports no family module (layering rule d).
Words only (a constant and a byte test), so the front answers the format question for every model file without
loading the lmbyte unit; a seam would load that unit once per model file read, a leaf is not allowed to a split form."""

#: The checkpoint's schema name (training/byte_lm_checkpoint_codec.mojo BYTE_JSON_SCHEMA is this value).
comptime BYTE_LM_JSON_SCHEMA = "mojolearn.small-byte-lm-json-checkpoint.v1"

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def byte_lm_model_format_is(bytes: Int, length: Int) -> Bool:
    """Whether model file bytes are a byte-LM JSON checkpoint (`mojolearn_model_format` / `_load` dispatch): the
    canonical envelope starts `{"payload":` and names its schema at its end."""
    var prefix = String("{\"payload\":")
    var view = prefix.as_bytes()
    if length < len(view) + 10:
        return False
    var src = _U8P(unsafe_from_address=bytes)
    for i in range(len(view)):  # small-loop(the envelope's first bytes)
        if src[unsafe_offset=i] != view[i]:
            return False
    var tail = String(BYTE_LM_JSON_SCHEMA).as_bytes()
    var end = length - 1 if Int(src[unsafe_offset=length - 1]) == 10 else length
    var start = end - 2 - len(tail)
    if start < 0:
        return False
    for i in range(len(tail)):  # small-loop(the schema's bytes)
        if src[unsafe_offset=start + i] != tail[i]:
            return False
    return True
