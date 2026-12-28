# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The TransformerBlock surface on the HOST: the forward (stateless prefill,
carried-state prefill, decode step) and the zero-state prefill backward, in
the device binding's calling convention (`bindings/_mojolearn_transformer.mojo`),
over the lane's two host oracles (CPU training for the transformer lanes,
2026-09-15).

HOST ONLY. Nothing here creates a `DeviceContext` or launches a kernel. The
arithmetic is `transformer/checks/transformer_oracle.mojo::transformer_block_oracle`
and `transformer/checks/transformer_backward_oracle.mojo::transformer_block_backward_oracle`,
the same two functions the byte LM host step composes
(`training/byte_lm_host_backward.mojo`). This file adds no arithmetic of its
own: it only moves the caller's buffers into the oracles' `List`s and back,
and converts the KV cache between the two layouts:

  - the DEVICE layout, the one a `TransformerState` holds
    (`LlamaKVCache`, DEVIATION 795(ii)): full causal caches are PACKED at
    stride `cached_tokens` (the first `B * n_kv * cached_tokens * head_dim`
    floats are `[B, n_kv, cached_tokens, head_dim]`); a sliding window is a
    RING of `window` slots per (batch, kv head) at stride `window`, slot =
    position % window;
  - the ORACLE layout (`TransformerKVCache`): full causal at stride `cap`
    (= max_tokens), the ring exactly the device's.

The rotary table is built per call at `max_tokens` positions (the forward)
or `L` positions (the backward), the device binding's `LlamaRopeTable`
sizes; every entry is a pure function of its absolute position, so the size
decides only which positions exist.

After a full causal call the device writes its whole capacity buffer back,
whose tail past the packed region is not state (nothing reads it, and the
Python surface never exposes it); this file writes zeros there.

The sabotage arm is `gemm/host/gemm_oracle.mojo::GEMM_ORACLE_HOST_SABOTAGE`
(`-D MOJOLEARN_HOST_SABOTAGE=1`): every GEMM leaf walked descending, which
moves the q, k, v, o and MLP projections forward and every weight and
activation gradient they reach.
"""

from core.hostptr import copy_f32, f32_ptr
from gemm.contract import GEMM_ORACLE_HOST_SABOTAGE
from transformer.checks.transformer_fixture import (
    ScorePlant,
    TransformerDims,
    TransformerWeights,
)
from transformer.checks.transformer_oracle import (
    TransformerKVCache,
    build_rope_table,
    build_rope_table_opts,
    refuse_bad_weights,
    refuse_bad_weight_shapes,
    transformer_block_oracle,
)
# lane/block-options (2026-09-17): the options record the bindings decode
# from their params tail and the eleven optional tensors from their addrs
# tail (`transformer/block_options.mojo` has both orders).
from transformer.block_options import BlockOptions
from transformer.checks.transformer_backward_oracle import (
    transformer_block_backward_oracle,
)

comptime TRANSFORMER_HOST_SABOTAGE = GEMM_ORACLE_HOST_SABOTAGE


def transformer_host_weights(
    dm: Int, nh: Int, nkv: Int, hd: Int, it: Int, rope_positions: Int,
    var norm1_w: List[Float32], var norm2_w: List[Float32], var w_q: List[Float32],
    var w_k: List[Float32], var w_v: List[Float32], var w_o: List[Float32],
    var w_gate: List[Float32], var w_up: List[Float32], var w_down: List[Float32],
    weights_admitted: Bool = False,
) raises -> TransformerWeights:
    """The oracle's weight struct from the nine buffers in the device
    binding's address order (input_layernorm, post_attention_layernorm,
    q, k, v, o, gate, up, down). Refuses a non-finite weight by name, as
    the device path does at upload (DEVIATION 1875). `weights_admitted`:
    the caller ran that value pass on these bytes already (the C member's
    `_host_admit`, once per load); the shapes are still refused."""
    var dims = TransformerDims(dm, nh, nkv, hd, it, rope_positions)
    dims.validate()
    var w = TransformerWeights(dims)
    w.norm1_w = norm1_w^
    w.norm2_w = norm2_w^
    w.w_q = w_q^
    w.w_k = w_k^
    w.w_v = w_v^
    w.w_o = w_o^
    w.w_gate = w_gate^
    w.w_up = w_up^
    w.w_down = w_down^
    if weights_admitted:
        refuse_bad_weight_shapes(w)
    else:
        refuse_bad_weights(w)
    return w^


def transformer_host_weights_opts(
    dm: Int, nh: Int, nkv: Int, hd: Int, it: Int, rope_positions: Int,
    opts: BlockOptions,
    var norm1_w: List[Float32], var norm2_w: List[Float32], var w_q: List[Float32],
    var w_k: List[Float32], var w_v: List[Float32], var w_o: List[Float32],
    var w_gate: List[Float32], var w_up: List[Float32], var w_down: List[Float32],
    var b_q: List[Float32], var b_k: List[Float32], var b_v: List[Float32],
    var b_o: List[Float32], var norm1_b: List[Float32], var norm2_b: List[Float32],
    var b_up: List[Float32], var b_down: List[Float32], var b_gate: List[Float32],
    var qn_w: List[Float32], var kn_w: List[Float32],
    weights_admitted: Bool = False,
) raises -> TransformerWeights:
    """`transformer_host_weights` with the options record and the eleven
    optional tensors in the addrs-tail order (q_proj.bias, k_proj.bias,
    v_proj.bias, o_proj.bias, input_layernorm.bias,
    post_attention_layernorm.bias, up_proj.bias, down_proj.bias,
    gate_proj.bias, q_norm.weight, k_norm.weight); an absent tensor is an
    EMPTY list and `w_gate` is empty under an ungated MLP.
    `refuse_bad_weights` refuses every presence/flag mismatch by name;
    `weights_admitted` as `transformer_host_weights`."""
    var dims = TransformerDims(dm, nh, nkv, hd, it, rope_positions)
    dims.validate()
    var w = TransformerWeights(dims)
    w.opts = opts.copy()
    w.norm1_w = norm1_w^
    w.norm2_w = norm2_w^
    w.w_q = w_q^
    w.w_k = w_k^
    w.w_v = w_v^
    w.w_o = w_o^
    w.w_gate = w_gate^
    w.w_up = w_up^
    w.w_down = w_down^
    w.b_q = b_q^
    w.b_k = b_k^
    w.b_v = b_v^
    w.b_o = b_o^
    w.norm1_b = norm1_b^
    w.norm2_b = norm2_b^
    w.b_up = b_up^
    w.b_down = b_down^
    w.b_gate = b_gate^
    w.qn_w = qn_w^
    w.kn_w = kn_w^
    if weights_admitted:
        refuse_bad_weight_shapes(w)
    else:
        refuse_bad_weights(w)
    return w^


struct TransformerHostForward(Movable):
    """One forward call's outputs: the block output `y` (B*L*d_model), the
    post-call caches in the DEVICE layout, and the post-call cached_tokens."""

    var y: List[Float32]
    var k_cache: List[Float32]
    var v_cache: List[Float32]
    var cached_tokens: Int

    def __init__(out self):
        self.y = List[Float32]()
        self.k_cache = List[Float32]()
        self.v_cache = List[Float32]()
        self.cached_tokens = 0


def transformer_host_forward(
    w: TransformerWeights,
    x: List[Float32],
    b: Int,
    l: Int,
    smax: Int,
    s0: Int,
    window: Int,
    k_in: List[Float32],
    v_in: List[Float32],
    emit_cache: Bool = True,
    parts: Int = 0,
) raises -> TransformerHostForward:
    """`transformer_forward` (and, at L = 1, `transformer_decode_step`) on
    the host. `k_in`/`v_in` are the caller's caches in the device layout,
    `b * n_kv * cap * head_dim` floats (cap = window, or smax); an empty
    pair is a zero cache (the stateless prefill, `transformer_forward_fresh`,
    passes that with smax = L and s0 = 0). `emit_cache=False` is the fresh
    prefill's output contract: it still computes and consumes the same cache
    during attention, but does not copy that cache into the returned record."""
    var dims = w.dims.copy()
    var nkv = dims.n_kv_heads
    var hd = dims.head_dim
    if s0 < 0 or s0 > smax:
        raise Error(
            String("transformer: cached_tokens must be in [0, ")
            + String(smax)
            + "] (the cache capacity, max_tokens), got "
            + String(s0)
            + "; the two sides of this boundary disagree about the state"
        )
    if window < 0:
        raise Error("transformer: window must be >= 0 (0 = full causal)")
    var cap = smax
    if window > 0:
        cap = window
    var cache_n = b * nkv * cap * hd
    var zero_cache = len(k_in) == 0 and len(v_in) == 0
    if not zero_cache and (len(k_in) != cache_n or len(v_in) != cache_n):
        raise Error("transformer host: the carried caches do not have B * n_kv * capacity * head_dim floats")
    var cache = TransformerKVCache(b, dims, smax, window)
    if not zero_cache:
        if window > 0:
            # The ring: the same slot map on both sides.
            for i in range(cache_n):
                cache.k[i] = k_in[i]
                cache.v[i] = v_in[i]
        else:
            # Packed at stride s0 -> the oracle's stride smax.
            for bb in range(b):
                for kv in range(nkv):
                    for j in range(s0):
                        for d in range(hd):
                            var src = ((bb * nkv + kv) * s0 + j) * hd + d
                            var dst = cache.slot(bb, kv, j, d)
                            cache.k[dst] = k_in[src]
                            cache.v[dst] = v_in[src]
    cache.used = s0
    # lane/block-options: the table from the record (theta, scaling,
    # rope_dim, max_positions); the default record is `build_rope_table`.
    var rope = build_rope_table_opts(dims, w.opts)
    # lane fixed15-parts-native (2026-11-25): `parts` is the block's parts
    # mask (core/numeric_profile_parts.mojo): each set projection bit and the
    # attn_scores bit on gemm.int15i64.v1's host oracle, every other product
    # and P.V on fp32. 0 is fp32_v1, the default call, unchanged.
    # lane w80-xfmr: `w` is a `transformer_host_weights*` struct (every caller of
    # this function builds it so), whose constructor refused its values or whose
    # values the C member admitted at their load: the oracle checks shapes only
    # (was a second full pass over every weight per forward).
    var st = transformer_block_oracle(w, x, b, l, cache, rope, ScorePlant.none(), parts, weights_admitted=True)
    var out = TransformerHostForward()
    out.y = st.residual2_out.copy()
    out.cached_tokens = cache.used
    # A fresh/stateless prefill has no caller-visible cache.  The public
    # bindings used to materialize two B*n_kv*capacity*head_dim lists here
    # and immediately discard them.  Keep the default for direct callers
    # and carried decoding, but let that production entry avoid the copies.
    if not emit_cache:
        _ = st^
        _ = rope^
        return out^
    if window > 0:
        out.k_cache = cache.k.copy()
        out.v_cache = cache.v.copy()
    else:
        var s1 = cache.used
        out.k_cache = List[Float32](length=cache_n, fill=Float32(0.0))
        out.v_cache = List[Float32](length=cache_n, fill=Float32(0.0))
        for bb in range(b):
            for kv in range(nkv):
                for j in range(s1):
                    for d in range(hd):
                        var dst = ((bb * nkv + kv) * s1 + j) * hd + d
                        var src = cache.slot(bb, kv, j, d)
                        out.k_cache[dst] = cache.k[src]
                        out.v_cache[dst] = cache.v[src]
    _ = st^
    _ = rope^
    return out^


def transformer_host_attention_maps(
    w: TransformerWeights, mut x: List[Float32], b: Int, l: Int, window: Int, parts: Int, maps: Int,
) raises -> Int:
    """The attention weights of one block over a whole sequence from position
    0 (lane w1065; the device's: transformer/attention_maps.mojo): the block
    forward's own stage `attn.weights`, B x n_heads x L x L float32 written at
    `maps`; `x` (B x L x d_model) becomes the block's output, the next
    layer's input. Returns the words written. `w` was admitted or refused by
    its constructor, as `transformer_host_forward`'s."""
    var cache = TransformerKVCache(b, w.dims, l, window)
    var rope = build_rope_table_opts(w.dims, w.opts)
    var st = transformer_block_oracle(w, x, b, l, cache, rope, ScorePlant.none(), parts, weights_admitted=True)
    var cells = b * w.dims.n_heads * l * l
    if len(st.attn_weights) != cells:
        raise Error("transformer attention maps: internal length mismatch")
    copy_f32(st.attn_weights.unsafe_ptr(), f32_ptr(maps), cells)
    swap(x, st.residual2_out)
    return cells


# TOMBSTONE: MOJOLEARN_LLAMA_FAST_KV_STRIDE_CAP (NOISE, A/B round 1 NVIDIA L40S, job nvc-ab-20261119T125554Z-6f7afc: causal-lm-generate 0.90 from one pair with 3-8 percent drift, causal-lm-generate-smollm2 1.00, transformer-decode 0.98, samba-decode 1.02) HOST_KV_STRIDE_CAP (the host block moving stride-max_tokens caches whole in both directions) deleted 2026-11-19 by lane/fx-arm-cleanup; code recoverable at a7c89e7558.
# Restore: git apply experiments/removed/MOJOLEARN_LLAMA_FAST_KV_STRIDE_CAP.patch


def transformer_host_backward(
    w: TransformerWeights,
    x: List[Float32],
    d_out: List[Float32],
    b: Int,
    l: Int,
    window: Int,
) raises -> List[List[Float32]]:
    """`transformer_backward` on the host: the forward from a zero cache at
    positions [0, L) under `window`, then the backward oracle on its saved
    stages. Returns the ten gradients in the binding's order: d_x,
    input_layernorm, post_attention_layernorm, q, k, v, o, gate, up, down."""
    if window < 0:
        raise Error("transformer backward: window must be >= 0")
    # lane/block-options: the backward chains are the frozen profile's and
    # know none of the options; refused by name rather than run wrong.
    if not w.opts.is_default():
        raise Error(
            String("transformer backward: only the default block options are")
            + " supported (got "
            + w.opts.describe()
            + "); the backward oracle spells none of the option seams"
        )
    var dims = w.dims.copy()
    var rope = build_rope_table(dims)
    var cache = TransformerKVCache(b, dims, l, window)
    # lane w80-xfmr: `w` from `transformer_host_weights` (refused or admitted), as the forward above
    var fwd = transformer_block_oracle(w, x, b, l, cache, rope, ScorePlant.none(), weights_admitted=True)
    var bwd = transformer_block_backward_oracle(w, fwd, d_out, b, l, 0, rope, window)
    var out = List[List[Float32]]()
    out.append(bwd.d_x.copy())
    out.append(bwd.dw_norm1.copy())
    out.append(bwd.dw_norm2.copy())
    out.append(bwd.dw_q.copy())
    out.append(bwd.dw_k.copy())
    out.append(bwd.dw_v.copy())
    out.append(bwd.dw_o.copy())
    out.append(bwd.dw_gate.copy())
    out.append(bwd.dw_up.copy())
    out.append(bwd.dw_down.copy())
    _ = bwd^
    _ = fwd^
    _ = rope^
    return out^
