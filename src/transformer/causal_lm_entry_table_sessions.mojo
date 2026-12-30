# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CausalLM session operations: GPU session state behind native registry handles. Words only.

The resident generation sessions (one `TransformerDecodeSession` per layer and the model's `CausalLMSession`) and the
decode program (`CausalLMProgram`) are owned by `core/state_registry.mojo` registries (generation-checked handles, Arc
leases). A caller holds only handle words and reaches every session operation through one descriptor entry:

  transformer/causal_session_entry.mojo `causal_sessions_transformer_v1`  every operation
  mamba/causal_session_entry.mojo `causal_sessions_mamba_v1`              the decode program, warp and search
                                                                          operations only

Both share this operation numbering. A handle word is `generation << 32 | index` (never 0: generations start at 1); 0
means "no handle". GPU columns only: the CPU column owns no resident session. (The per-image slots these entries were
published in are gone: docs/TOMBSTONES.md NEURAL_ENTRY_TABLES.)
"""
from core.state_registry import StateHandle

comptime CAUSAL_SESSIONS_OPERATIONS = 20

# Operation codes. Words are [handle, scalars...] unless stated.
comptime CAUSAL_SESSION_DECODE_CREATE = 0     # no words -> handle
comptime CAUSAL_SESSION_DECODE_OPEN = 1       # a: 11 (+ options tail); words [h, 9 scalars (+ tail)] -> cached
comptime CAUSAL_SESSION_DECODE_OPEN15 = 2     # a: 11 + tail + 21 planes; words [h, 9 + tail] -> cached
comptime CAUSAL_SESSION_DECODE_EXPORT = 3     # a: [k, v]; words [h] -> cached
comptime CAUSAL_SESSION_DECODE_LOAD = 4       # a: [k, v]; words [h, cached] -> cached
comptime CAUSAL_SESSION_DECODE_CLOSE = 5      # words [h]: close and release the handle
comptime CAUSAL_SESSION_LM_CREATE = 6         # no words -> handle
comptime CAUSAL_SESSION_LM_OPEN = 7           # a: [embed, norm, head]; words [h, B, V, D]; floats [eps]
comptime CAUSAL_SESSION_LM_OPEN15 = 8         # a: [embed, norm, hi, lo, exponents]; words [h, B, V, D]; floats [eps]
# 9: retired 2026-12-16 (LM_RUN, the fixed-length greedy resident run: no product caller); refused as unknown.
comptime CAUSAL_SESSION_LM_FORWARD = 10       # a: [ids, logits]; words [h, n, layer handles..., L]
comptime CAUSAL_SESSION_LM_CLOSE = 11         # words [h]: close and release the handle
comptime CAUSAL_SESSION_PROGRAM_READ = 12     # a: read descriptor; words [h or 0, out, capacity, p...]; floats f -> handle
comptime CAUSAL_SESSION_PROGRAM_RELEASE = 13  # words [h]
# A decode session's per-token step, its resident N-token decode and its L-token forward. The position is the caller's
# belief, refused on a mismatch. A caller resolves its session ONCE, at open (PIN: a lease on the session, held until
# UNPIN), and every step / decode / forward runs on the pinned session (PINNED): no registry lookup or lock, no native
# List built per token.
comptime CAUSAL_SESSION_DECODE_PIN = 14       # words [h] -> pin word (a lease on the session)
comptime CAUSAL_SESSION_DECODE_UNPIN = 15     # words [pin]: drop the lease
comptime CAUSAL_SESSION_DECODE_PINNED = 16    # a: [x, y]; words [pin, kind, count, cached] -> cached
# lane w1047: generate's processed scores of a sampled call (autograd/generation_ops.mojo `lm_warp_run`); both entries
comptime CAUSAL_SESSION_WARP = 17             # a: [logits, dst] (host, rows x V); words [rows, V, top_k]; floats [temperature, top_p]. With generation rules: a [.., the rules' table], words [.., its words, the rows of a step, greedy], floats the CUT_* words
# lane w1088b: beam search beside the decode program (autograd/generation_beam_ops.mojo); both entries
comptime CAUSAL_SESSION_SEARCH_SCORES = 18    # a: [logits, dst, the rules' table]; words [rows, V, top_k, table words, end ids, greedy]; floats the CUT_* words
comptime CAUSAL_SESSION_SEARCH_STEP = 19      # a: [logits, the rows state's words, next, state arrays...]; words [logits, state words, the step's integers..., each array's floats...]; floats the CUT_* words
#: `kind` of CAUSAL_SESSION_DECODE_PINNED (count is unused by a step).
comptime CAUSAL_DECODE_PINNED_STEP = 0        # x, y: B * d_model
comptime CAUSAL_DECODE_PINNED_RUN = 1         # x, y: B * N * d_model, count N
comptime CAUSAL_DECODE_PINNED_FORWARD = 2     # x, y: B * L * d_model, count L


def causal_session_handle_word(handle: StateHandle) raises -> Int:
    """One plain word for a registry handle (index low, generation high)."""
    if handle.index < 0 or handle.index > 0x7FFFFFFF or handle.generation == 0 or handle.generation > UInt64(0x7FFFFFFF):
        raise Error("native CausalLM sessions: handle out of range")
    return (Int(handle.generation) << 32) | handle.index


def causal_session_handle_of(word: Int) raises -> StateHandle:
    if word <= 0:
        raise Error("native CausalLM sessions: no session handle")
    return StateHandle(word & 0xFFFFFFFF, UInt64(word >> 32))
