# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential's model-file block word, in a module with no model code (lane split-build, 2026-12-08): the front's
archive (core/archive_member_entry.mojo) names it without compiling sequence/sequential_member.mojo, which defines it
by importing it from here (unchanged value)."""
from core.abi.abi_core import MEMBER_BLOCK_FAMILY

#: the IMPORT block of a model file's bytes (mojolearn_model_load)
comptime SEQ_BLOCK_CHECKPOINT = MEMBER_BLOCK_FAMILY + 32
#: the two blocks of a model that holds no parameters yet (lane w800): its layers, loss, optimizer and dtype as float64
#: words, then its names as texts (sequence/sequential_member.mojo THE DECLARED MODEL). The first, asked with
#: MEMBER_SAVED_ASK, answers in `out_cols` 2 when the state is such a model, else 0
comptime SEQ_BLOCK_DECLARED = MEMBER_BLOCK_FAMILY + 33
comptime SEQ_BLOCK_DECLARED_TEXTS = MEMBER_BLOCK_FAMILY + 34
