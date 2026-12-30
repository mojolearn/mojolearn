# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CAUSALLM FORWARD ROUTES (their walks are in transformer/causal_lm_core.mojo).

  CAUSAL_CORE_ROUTE_PLACED    a model whose layers are placed on several devices: the layer walk on each layer's owner,
                              one process, the owner's device plan or block session per layer.
  CAUSAL_CORE_ROUTE_RESIDENT  the session program (`causal_resident_*` below): one decode session per layer and the
                              model session, opened once per (batch, capacity), the weights uploaded at the open, kept
                              by the model under its lease; per forward the state's caches loaded, one grouped
                              LM_FORWARD, the caches exported.
  CAUSAL_CORE_ROUTE_LOCAL     the layer walk of `CausalForwardPlan`: the embedding, every layer's carried-state entry
                              (host op 33 / 34, block session op 11 / 35, Mamba state ops 0 / 2), the final norm and the
                              head, the layer requests kept across calls and only their token words rewritten, two kept
                              workspaces.

THE RULE (`causal_core_route_rule`), on typed words (transformer/causal_owner.mojo `causal_resident_candidate`): a
placed model is placed; else a Transformer stack with a final norm on a GPU column whose head the resident session
takes (a packed int15 head only on CUDA) is resident; else local. Resolved ONCE per model build and placement (the
model record's `route` word), never per call.

CARE: per forward on a kept resident set: no allocation, no upload of a weight, no lookup (the group words and the
load / export lists live in the set and are rewritten in place); the caches are loaded and exported per forward, and
once per READ on a decode.
"""
# TOMBSTONE: NativeGenerationProgress / native_generation_read (REFACTORED: the engine's token x layer loop; CausalLM reads run as the decode program, transformer/causal_lm_program.mojo) deleted 2026-11-09 by lane/x45c-causal-generate-program-decode; code recoverable at 5b5490960d.
# The engine keeps CausalLM.forward's one-pass layer walk (NativeGenerationModel.forward_to).
# Restore: git apply experiments/removed/CAUSAL_GENERATE_RESIDENT_READS.patch; record in docs/TOMBSTONES.md.
# (The marker was in transformer/native_generation_engine.mojo, whose NativeGenerationModel went on 2026-12-30: the one
# walk is `CausalForwardPlan`'s.)
from core.entry_table import EntryRef
from transformer.causal_owner import CausalModelWords, causal_resident_candidate
from transformer.causal_lm_entry_table_sessions import (
    CAUSAL_SESSION_DECODE_OPEN, CAUSAL_SESSION_DECODE_OPEN15, CAUSAL_SESSION_DECODE_EXPORT, CAUSAL_SESSION_DECODE_LOAD,
    CAUSAL_SESSION_LM_OPEN, CAUSAL_SESSION_LM_OPEN15,
)
from transformer.causal_host_decode_run import CausalHostDecodeCalls

#: The core model's forward route (`CausalCoreModel.route`), resolved once per build / placement.
comptime CAUSAL_CORE_ROUTE_LOCAL = 0
comptime CAUSAL_CORE_ROUTE_RESIDENT = 1
comptime CAUSAL_CORE_ROUTE_PLACED = 2


def causal_core_route_rule(words: CausalModelWords) -> Int:
    """THE ROUTE RULE on the model's typed words: placed first, then the resident program, then the layer walk.
    `words.parallel`: the layers are placed on several devices; `words.resident` / `words.resident_cuda`: a GPU column
    with the transformer sessions, and its vendor CUDA."""
    if words.parallel:
        return CAUSAL_CORE_ROUTE_PLACED
    if causal_resident_candidate(words):
        return CAUSAL_CORE_ROUTE_RESIDENT
    return CAUSAL_CORE_ROUTE_LOCAL


def causal_resident_group_words(primary: Int, layers: List[Int], scalars: List[Int]) -> List[Int]:
    """The grouped call's words: [model session, n, layer handles..., scalars...] (LM_FORWARD). A caller that
    keeps them rewrites the trailing scalars in place."""
    var words = List[Int](capacity=2 + len(layers) + len(scalars))
    words.append(primary)
    words.append(len(layers))
    for i in range(len(layers)):  # driver-loop: over layer decode sessions
        words.append(layers[i])
    for i in range(len(scalars)):  # driver-loop: admitted session scalar span
        words.append(scalars[i])
    return words^


def causal_resident_open_layer[C: CausalHostDecodeCalls](entry: EntryRef, handle: Int, a: List[Int], p: List[Int],
                                                         layer15: Bool) raises:
    """Open one layer decode session on its weights and the state's caches (the door's `_resident_open_all` per
    layer). `a` is the layer's argument layout (`_transformer_arg_words`: x, the nine weights (0 for a projection on
    planes), k, v, y, the eleven optional weights, and on planes the seven plane triples); `p` its words
    (`_transformer_param_words`: b, l, d, heads, kv heads, head dim, intermediate, capacity, cached, window, the 17
    option words, and on planes the parts mask). The open takes `a` without x and y, `p` without l."""
    var open_a = List[Int](capacity=len(a))
    for j in range(1, 12):  # driver-loop: over layer argument spans
        open_a.append(a[j])
    for j in range(13, len(a)):  # driver-loop: over layer argument spans
        open_a.append(a[j])
    var open_p = List[Int](capacity=len(p) + 1)
    open_p.append(handle)
    for j in range(len(p)):  # driver-loop: over layer shape parameters
        if j != 1:
            open_p.append(p[j])
    _ = C.table_call(entry, CAUSAL_SESSION_DECODE_OPEN15 if layer15 else CAUSAL_SESSION_DECODE_OPEN, open_a, open_p,
                     List[Float64]())


def causal_resident_open_head[C: CausalHostDecodeCalls](entry: EntryRef, primary: Int, top: List[Int], b: Int, v: Int,
                                                        d: Int, norm_eps: Float64, int15: Bool) raises:
    """Open the model session: `top` is [embedding, norm (0: none), head (0: tied to the embedding)] or, for the int15
    head, [embedding, norm, hi, lo, exponents]; words [primary, B, V, D], floats [eps]."""
    var words: List[Int] = [primary, b, v, d]
    var floats: List[Float64] = [norm_eps]
    _ = C.table_call(entry, CAUSAL_SESSION_LM_OPEN15 if int15 else CAUSAL_SESSION_LM_OPEN, top, words, floats)


def causal_resident_load[C: CausalHostDecodeCalls](entry: EntryRef, handle: Int, k: Int, v: Int, cached: Int,
                                                   mut a: List[Int], mut w: List[Int]) raises:
    """A kept layer session takes a state's caches (DECODE_LOAD: a [k, v], words [handle, cached]). `a` and `w` are
    the caller's lists, cleared and refilled (a caller that keeps them allocates nothing per call)."""
    a.clear()
    a.append(k)
    a.append(v)
    w.clear()
    w.append(handle)
    w.append(cached)
    _ = C.table_call(entry, CAUSAL_SESSION_DECODE_LOAD, a, w, List[Float64]())


def causal_resident_export[C: CausalHostDecodeCalls](entry: EntryRef, handle: Int, k: Int, v: Int,
                                                     mut a: List[Int], mut w: List[Int]) raises:
    """A layer session's device caches into the state's host caches (DECODE_EXPORT: a [k, v], words [handle])."""
    a.clear()
    a.append(k)
    a.append(v)
    w.clear()
    w.append(handle)
    _ = C.table_call(entry, CAUSAL_SESSION_DECODE_EXPORT, a, w, List[Float64]())
