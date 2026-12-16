# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Sequential's model-file block word, in a module with no model code (lane split-build, 2026-12-08): the front's
archive (core/archive_member_entry.mojo) names it without compiling sequence/sequential_member.mojo, which defines it
by importing it from here (unchanged value)."""
from core.member_abi import MEMBER_BLOCK_FAMILY

#: the IMPORT block of a model file's bytes (mojolearn_model_load)
comptime SEQ_BLOCK_CHECKPOINT = MEMBER_BLOCK_FAMILY + 32
