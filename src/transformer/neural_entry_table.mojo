# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The operation codes and word layouts of the Transformer and Mamba block entries. Words only.

  the Transformer block  transformer/native_block_dispatch.mojo `transformer_block_v1` on a GPU column (forward and
                         backward); on the CPU column transformer/host/native_block_dispatch.mojo
                         `transformer_host_block_v1` (ops 4, 5, 33) and, for a fixed15_v1 block's forward and the
                         attention maps, training/neural_host_dispatch.mojo family 2 (ops 34, 37)
  the Mamba block        mamba/native_block_dispatch.mojo `mamba_block_v1`, mamba/host/native_block_dispatch.mojo
                         `mamba_host_block_v1`

A caller holds the entry its unit resolved (autograd/seam_nnrt_entries.mojo) and calls it with plain spans. The
operation codes are the dispatches' own (documented beside each): Transformer 0/1 reserve/release a session, 2/3 session
forward/backward, 4/5 ephemeral forward/backward; Mamba 0/1 reserve/release, 2/3/4 Mamba1/2/3 backward, 7 session
backward. (The slots per tier and vendor, their publication and lookup, and the Embedding images' operation codes went
with the images: docs/TOMBSTONES.md NEURAL_ENTRY_TABLES.)
"""

# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (family 3, NEURAL_TABLE_MLP_PROGRAM: its ABI name, operation count, publish and read branches.)

# The operation counts each dispatch admits. The block table gained op 36, NEURAL_BLOCK_SESSION_CREATE (lane
# transformer-session-native, 2026-11-12), and op 37, NEURAL_BLOCK_ATTENTION_MAPS (lane w1065).
comptime NEURAL_BLOCK_OPERATIONS = 38
#: lane w80-xfmr: a bit OR-ed onto a HOST Transformer forward / backward
#: operation code (transformer/host/native_block_dispatch.mojo
#: `transformer_host_block_v1` ops 4, 5, 33; training/neural_host_dispatch.mojo
#: family 2 ops 34, 37). It says the caller ran the non-finite refusal of
#: the weight bytes at these addresses once, at their load
#: (mamba/nn_block_member.mojo `_host_admit`, the CPU column's form of the GPU
#: block session's scan at its first use after the weights change), so the
#: entry refuses their shapes and presence only and makes no pass over their
#: values per call. Stripped before the operation's range check; not a code
#: of either table (above every count).
comptime HOST_WEIGHTS_ADMITTED_OP_BIT = 64
# The Mamba table gained ops 44..46 (create, info, capabilities of the Mamba-3
# prefill session registry; lane mamba3-prefill-handle, 2026-11-12).
comptime NEURAL_MAMBA_OPERATIONS = 47

# Transformer block operation codes (transformer/native_block_dispatch.mojo).
comptime NEURAL_BLOCK_RESERVE = 0
comptime NEURAL_BLOCK_RELEASE = 1
comptime NEURAL_BLOCK_SESSION_FORWARD_FRESH = 2
comptime NEURAL_BLOCK_SESSION_BACKWARD = 3
comptime NEURAL_BLOCK_FORWARD_FRESH = 4
comptime NEURAL_BLOCK_BACKWARD = 5
# The block session is a native registry handle of the GPU Transformer entry
# (lane transformer-session-native, 2026-11-12; transformer/transformer_block_session.mojo):
# every session operation's first word is the handle word, never an address.
comptime NEURAL_BLOCK_SESSION_FORWARD = 11
"""a: 13 (+ options tail); words [h, 10 scalars (+ tail)] -> cached tokens."""
comptime NEURAL_BLOCK_SESSION_CLOSE = 13
"""words [h]: close the session and release its handle (a busy session refuses
and keeps the handle)."""
comptime NEURAL_BLOCK_SESSION_FORWARD_INT15 = 35
"""a: INT15_ENTRY_ADDRS; words [h, 10 scalars, the options tail, the parts mask] -> cached tokens."""
comptime NEURAL_BLOCK_SESSION_CREATE = 36
"""No arguments -> a new session's handle word (creation does no device work)."""
comptime NEURAL_BLOCK_ATTENTION_MAPS = 37
"""The attention weights of consecutive Transformer layers over whole
sequences from position 0 (no session, no carried cache). a: [x (B T d_model
float32), y (the last layer's output, 0: not wanted), maps (B T T float32 per
head, the heads of the layers one after another), the layers' addresses, the
layers' words]; words [B, T, layers, device (-1: the process's)]. A layer's
addresses are ATTENTION_MAPS_ADDRS Ints (0 for x, the nine weights, three
zeros for k, v and y, the eleven optional tensors, the seven plane triples)
and its words ATTENTION_MAPS_WORDS Ints (b, l, d_model, n_heads, n_kv_heads,
head_dim, intermediate, capacity, cached, window, the 17 option words, the
parts mask, 0 for fp32_v1). -> the layers run. A host column serves it in the
neural host table (training/neural_host_dispatch.mojo family 2)."""
comptime ATTENTION_MAPS_ADDRS = 45
comptime ATTENTION_MAPS_WORDS = 28
# Mamba block operation codes (mamba/native_block_dispatch.mojo).
comptime NEURAL_MAMBA_RESERVE = 0
comptime NEURAL_MAMBA_RELEASE = 1
comptime NEURAL_MAMBA1_BACKWARD = 2
comptime NEURAL_MAMBA2_BACKWARD = 3
comptime NEURAL_MAMBA3_BACKWARD = 4
comptime NEURAL_MAMBA3_FRESH_FORWARD = 5
# The Mamba-3 prefill session is a native registry handle of its training
# entry (lane mamba3-prefill-handle, 2026-11-12; mamba/mamba3_prefill_session.mojo):
# every session operation's first word is the handle word, never an address.
comptime NEURAL_MAMBA3_SESSION_FORWARD = 6
"""a: 15 [x, nine weights, y, four reports]; words [h, B, L, d] (GPU column only)."""
comptime NEURAL_MAMBA3_SESSION_BACKWARD = 7
# TOMBSTONE: MOJOLEARN_NN40_OWNED_WEIGHTS (leftover: NEURAL_MAMBA3_OWNED_FORWARD 8, _BACKWARD 9, _INSTALL 15, _STATE 16, _EXPORT 17 and MAMBA3_CAP_OWNED_WEIGHTS 4; the codes stay unused) deleted 2026-11-25 by lane/owned-weights-deletion; code recoverable at 097a876282.
comptime NEURAL_MAMBA3_SESSION_CLOSE = 18
"""words [h]: close the session and release its handle (a busy session
refuses and keeps the handle). No reserve."""
comptime NEURAL_MAMBA3_SESSION_CREATE = 44
"""No arguments -> a new session's handle word (no device work)."""
comptime NEURAL_MAMBA3_SESSION_INFO = 45
"""a: [address of six Int words]; words [h]: weight_uploads, weight_recopies,
weight_reuses, backward_reuses, backward_recomputes, stages_held. No reserve
(a busy host session refuses, as its former Python entry did)."""
comptime NEURAL_MAMBA3_SESSION_CAPS = 46
"""No arguments -> capability bits of the entry (fixed per build):"""
comptime MAMBA3_CAP_SESSION_PREFILL = 1
"""the non-owned session forward/backward (ops 6/7; a GPU column)."""
comptime MAMBA3_CAP_REPORTS_OPTIONAL = 2
"""op 6 admits a null report address (IDN_MAMBA3_REPORTS_ON_REQUEST)."""
comptime MAMBA3_CAP_HELD_FORWARD = 8
"""op 6 takes a trailing word 1: reserve, run and release in one call
(lane fix-mamba-forward-doors; every entry with prefill sessions)."""

# TOMBSTONE: MOJOLEARN_IDN_MAMBA3_FORWARD_DOOR_OLD (old path, no A/B recorded beside the default) deleted 2026-11-15 by lane/expdel2-04-base; code recoverable at 39aa5d2695.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_MAMBA3_FORWARD_DOOR_OLD.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_IDN_MAMBA3_FORWARD_DOOR_OLD (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-mamba; code recoverable at 4d76a9e16e. (a caps table call per forward and reserve / run / release as three table calls, around the same session and _m3_prefill_run body)
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_IDN_MAMBA3_FORWARD_DOOR_OLD.ab-prep.patch; record in docs/TOMBSTONES.md.
