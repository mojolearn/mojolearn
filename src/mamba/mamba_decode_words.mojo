# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF A GPU COLUMN'S RESIDENT MAMBA DECODE SESSIONS (lane w1083, 2026-12-28). Constants only, no import: read
by the entries that hold the sessions (mamba/native_decode_dispatch.mojo, unit nnblocks) and by the NN_BLOCK member that
calls them (mamba/nn_block_member.mojo), so the member compiles none of the sessions' bodies.

A STEP AND AN N-TOKEN RUN HAVE NO WORD (audit w1083a): each kind has an entry of its own for either
(`mamba{1,2,3}_decode_step_v1`, `mamba{1,2,3}_decode_run_v1`), taken once at a session's open and held, so a step tests no
kind and no code. Their envelope is the Transformer session's pinned call's
(transformer/causal_lm_entry_table_sessions.mojo CAUSAL_SESSION_DECODE_PINNED): addresses [x, y], (B, d_model) or
(B, N, d_model); integers [the session's address, -, N, -]; the answer 0. The session keeps its own counters; EXPORT
answers them.

The other operations are `kind * MAMBA_DECODE_SPAN + code` of `mamba_decode_sessions_v1`: kind 0 Mamba1, 1 Mamba2,
2 Mamba3 (the block kinds of the member). Integers [0] are the session's address, as OPEN answered it, in every code but
OPEN.

  code    addresses                                                    integers                       floats  answer
  EXPORT  the state's pieces, written                                  [session]                      -       the counter word
  LOAD    the state's pieces, read                                     [session, buffered, pending]   -       0
  OPEN    the weights in the block's order, then the state's pieces    [B, d_model, buffered,         Mamba2: the session's address
                                                                       pending]                       dt_limit
  CLOSE   -                                                            [session]                      -       0; the address is gone

THE COUNTER WORD: 2 * buffered tokens + pending (Mamba2: pending 0; Mamba1: 0)."""

comptime MAMBA_DECODE_EXPORT = 0
comptime MAMBA_DECODE_LOAD = 1
#: OPEN and CLOSE make and free a session; the codes below them run one that is open.
comptime MAMBA_DECODE_OPEN = 2
comptime MAMBA_DECODE_CLOSE = 3
comptime MAMBA_DECODE_SPAN = 8
