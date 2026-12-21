# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PARTICLE FILTER'S WORD LAYOUT (lane w5-verify, 2026-12-12), defined once for its two readers: the filter's
schema hook that packs it (seqmc/seqmc_schema.mojo `seqmc_pf_model_hook`, which takes these names from here) and the
fitted digest that hashes it (core/member_digest.mojo `_settings`). No import: the core's digest reads it without
compiling the SEQMC family in.

The filter's own words end at SEQMC_PF_WORDS; word SEQMC_PF_MODEL_KIND_WORD is the model's kind, word
SEQMC_PF_MODEL_COUNT_WORD its word count, then the model's words; a UserStateSpace (kind SEQMC_KIND_USER) adds its two
program paths after them (two byte counts, then the bytes eight per word)."""

comptime SEQMC_KIND_USER = 7
#: task T17 (2026-12-22): word 6 is store_history (1 keeps every step's ancestors); the model's kind and count moved
#: from words 6 and 7 to 7 and 8, so the filter's own words end at 9 (core/schema/seqmc.json ParticleFilter "words")
comptime SEQMC_PF_STORE_HISTORY_WORD = 6
comptime SEQMC_PF_MODEL_KIND_WORD = 7
comptime SEQMC_PF_MODEL_COUNT_WORD = 8
comptime SEQMC_PF_WORDS = 9


def seqmc_pf_settings_end(words: List[Float64]) -> Int:
    """How many leading words of a packed ParticleFilter are its settings: all of them, less a UserStateSpace's two
    program PATHS (their byte counts and bytes). A path names where a program was saved, not what it computes: the
    same programs saved under two directories (the verify's scratch directory carries the process id; every host has
    its own temporary root) gave two digests of one model. What the programs compute is hashed by the filter's fitted
    attributes (logLt_, means_, X_, lw_). Once per digest; reads two words."""
    var n = len(words)
    if n <= SEQMC_PF_WORDS or Int(words[SEQMC_PF_MODEL_KIND_WORD]) != SEQMC_KIND_USER:
        return n
    return min(n, SEQMC_PF_WORDS + Int(words[SEQMC_PF_MODEL_COUNT_WORD]))
