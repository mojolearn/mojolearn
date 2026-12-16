# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCHEMA TABLE'S CALL INTO THE BYTE LANGUAGE MODEL (lane split-build round 3, 2026-12-08): ByteLanguageModelConfig's
schema finish (core/schema/lm_byte.json names this entry, so core/member_schema_table.mojo imports no byte-LM module).
In the single library this is the direct call, inlined: the same module edge the table had before. A split build stages
capi/split/front/core/seam_lm_finish.mojo over this file: the same name through the lmbyte unit's entry. Once per
construction of a ByteLanguageModelConfig; never on a fit's or a step's path."""
from training.byte_lm_schema import byte_lm_config_finish


@always_inline
def seam_byte_lm_config_finish(kind: Int, mut words: List[Float64]) raises:
    """training/byte_lm_schema.mojo `byte_lm_config_finish`."""
    byte_lm_config_finish(kind, words)
