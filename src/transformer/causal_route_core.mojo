# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CAUSALLM FORWARD ROUTES IN CORE, ONE BODY WITH THE PYTHON DOOR (lane causal-routes, 2026-12-07).

The Python door's CausalLM forward has four routes (bindings/causal_lm_public_door.mojo `_run` / `_run_prepared`):

  door route                                   core (transformer/causal_lm_core.mojo)
  parallel: the ParallelCausalLM worker door   CAUSAL_CORE_ROUTE_PLACED: the layer walk on each layer's owner (lane
    (`parallel_call.run`, one process per        P1c2: one process, the owner's device plan / block session per layer;
    device)                                      the door's workers exist only because Python holds one device per
                                                 process)
  resident: the transformer image's resident   CAUSAL_CORE_ROUTE_RESIDENT: the SAME session program (`causal_resident_*`
    session program (`_resident_forward`:        below: one body, the door calls them too): one decode session per layer
    LM_CREATE / DECODE_OPEN / LM_OPEN once,      and the model session, opened once per (batch, capacity), the weights
    per forward DECODE_LOAD, LM_FORWARD,         uploaded at the open, kept by the model under its lease; per forward
    DECODE_EXPORT)                               the state's caches loaded, one grouped LM_FORWARD, the caches exported
  engine: `NativeGenerationModel.forward_to`   CAUSAL_CORE_ROUTE_LOCAL: the engine's walk with the engine's plumbing
    (transformer/native_generation_engine.mojo: (causal_lm_core.mojo `CausalForwardPlan`): the embedding, every layer's
    embedding, each layer's carried-state entry  carried-state entry (host op 33 / 34, block session op 11 / 35, Mamba
    with kept descriptors, the final norm, the   state ops 0 / 2), the final norm and the head, the layer requests kept
    head)                                        across calls and only their token words rewritten, two kept workspaces
  per-layer: `_run_snapshot` (the same layer   the same route: the engine and the per-layer route call the same entries
    entries, one request built per layer)        in the same order (the engine's admission picks op 33/34/11/35 and
                                                 Mamba ops 0/2 exactly as `_causal_layer_run_owned`); the core keeps
                                                 the engine's plumbing for both

THE RULE (`causal_core_route_rule`) is the door's, on the same typed words (core/causal_owner.mojo
`causal_resident_candidate`, which the door's `_resident_forward_ok` and `_read_typed` call): a ParallelCausalLM is
placed; else a Transformer stack with a final norm on a GPU column whose head the resident session takes (a packed
int15 head only on CUDA) is resident; else local. The door's state half of the resident check (no layer state held by
a decode session, profile metadata matching the image) always holds for a core state (its layers are the model's own
records, never held by a session; the profile is the model's). Resolved ONCE per model build and placement (the
model record's `route` word), never per call.

CARE: per forward on a kept resident set: no allocation, no upload of a weight, no lookup (the group words and the
load / export lists live in the set and are rewritten in place); the caches are loaded and exported per forward as the
door's plain forward does, and once per READ (the door's read plan's deferred export) on a decode.
"""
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
    """THE DOOR'S ROUTE RULE on the model's typed words (`_run_prepared`: the parallel door first, then the resident
    program, then the engine / per-layer walk). `words.parallel`: a ParallelCausalLM; `words.resident` /
    `words.resident_cuda`: a GPU column with the transformer session image, and its vendor CUDA."""
    if words.parallel:
        return CAUSAL_CORE_ROUTE_PLACED
    if causal_resident_candidate(words):
        return CAUSAL_CORE_ROUTE_RESIDENT
    return CAUSAL_CORE_ROUTE_LOCAL


def causal_resident_layer[C: CausalHostDecodeCalls](entry: EntryRef, handle: Int, operation: Int,
                                                    addresses: List[Int], scalars: List[Int]) raises -> Int:
    """One layer decode session's operation: words [handle, scalars...] (the door's `_resident_layer_call`)."""
    var words = List[Int](capacity=1 + len(scalars))
    words.append(handle)
    for i in range(len(scalars)):  # driver-loop: admitted session scalar span
        words.append(scalars[i])
    return C.table_call(entry, operation, addresses, words, List[Float64]())


def causal_resident_group_words(primary: Int, layers: List[Int], scalars: List[Int]) -> List[Int]:
    """The grouped call's words: [model session, n, layer handles..., scalars...] (LM_RUN, LM_FORWARD). A caller that
    keeps them rewrites the trailing scalars in place."""
    var words = List[Int](capacity=2 + len(layers) + len(scalars))
    words.append(primary)
    words.append(len(layers))
    for i in range(len(layers)):  # driver-loop: over layer decode sessions
        words.append(layers[i])
    for i in range(len(scalars)):  # driver-loop: admitted session scalar span
        words.append(scalars[i])
    return words^


def causal_resident_group[C: CausalHostDecodeCalls](entry: EntryRef, primary: Int, layers: List[Int], operation: Int,
                                                    addresses: List[Int], scalars: List[Int]) raises -> Int:
    """The model session and every layer session in one grouped call (the door's `_resident_group`)."""
    var words = causal_resident_group_words(primary, layers, scalars)
    return C.table_call(entry, operation, addresses, words, List[Float64]())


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
