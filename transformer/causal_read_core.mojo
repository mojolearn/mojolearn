# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DECODE PROGRAM READ'S WORDS, ONE BODY (lane lm3c, 2026-12-07): how many forwards a read of the decode program
may run, and what its result words mean, for the Python door (bindings/causal_lm_public_door.mojo `_read_program`)
and the C library (transformer/causal_lm_core.mojo `_read_program`) alike. Both build the same read descriptor (the
door from its Python owner's words, the core from its typed records) and call the same program
(transformer/causal_program_entry.mojo); these two functions are the decisions around the call. Once per read.
"""


def causal_program_forwards(capacity: Int, positions: Int, length: Int, state_capacity: Int, limited: Bool,
                            max_positions: Int) -> Int:
    """The forwards the read may run: forward f (from 1) ends at positions + length + f - 1, so at most this many fit
    the state's capacity and the position limit (the next one is refused after the read)."""
    var limit = state_capacity
    if limited:
        limit = min(limit, max_positions)
    return min(capacity, limit - positions - length + 1)


def causal_program_failure(bad: Int, alive: Bool, wrote: Int, capacity: Int, n: Int, limited: Bool, positions: Int,
                           length: Int, forwards: Int, max_positions: Int) -> String:
    """The refusal a finished read raises ("" none): a non-finite logit, or a read cut short by the capacity or the
    position limit."""
    if bad >= 0:
        return "generation: non-finite logit at token " + String(bad)
    if alive and wrote < capacity and n < capacity:
        if limited and positions + length + forwards > max_positions:
            return String("CausalLM: max_tokens or sequence exceeds max_positions")
        return String("CausalLM: sequence exceeds allocated state capacity")
    return String("")
