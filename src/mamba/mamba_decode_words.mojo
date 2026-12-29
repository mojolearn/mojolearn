# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF A GPU COLUMN'S RESIDENT MAMBA DECODE SESSIONS (lane w1083, 2026-12-28). Constants only, no import: read
by the entry that holds the sessions (mamba/native_decode_dispatch.mojo `mamba_decode_sessions_v1`, unit nnblocks) and by
the NN_BLOCK member that calls it (mamba/nn_block_member.mojo), so the member compiles none of the sessions' bodies.

An operation is `kind * MAMBA_DECODE_SPAN + code`: kind 0 Mamba1, 1 Mamba2, 2 Mamba3 (the block kinds of the member).
Integers [0] are the session's address, as OPEN answered it, in every code but OPEN.

  code    addresses                                                    integers                       floats  answer
  STEP    x, y (B x d_model); Mamba2: h_last; Mamba3: h_last, k_last,  [session]                      -       the counter word
          v_last, theta_last
  RUN     the same, x and y (B, N, d_model)                            [session, N]                   -       the counter word
  OPEN    the weights in the block's order, then the state's pieces    [B, d_model, buffered,         Mamba2: the session's address
                                                                       pending]                       dt_limit
  CLOSE   -                                                            [session]                      -       0; the address is gone
  EXPORT  the state's pieces, written                                  [session]                      -       the counter word
  LOAD    the state's pieces, read                                     [session, buffered, pending]   -       0

THE COUNTER WORD: 2 * buffered tokens + pending (Mamba2: pending 0; Mamba1: 0)."""

comptime MAMBA_DECODE_STEP = 0
comptime MAMBA_DECODE_RUN = 1
comptime MAMBA_DECODE_EXPORT = 2
comptime MAMBA_DECODE_LOAD = 3
#: OPEN and the codes above it make or free a session: a step tells them apart with one compare.
comptime MAMBA_DECODE_OPEN = 4
comptime MAMBA_DECODE_CLOSE = 5
comptime MAMBA_DECODE_SPAN = 8
