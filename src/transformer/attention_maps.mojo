# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The attention weights of consecutive Transformer layers on a GPU (lane
w1065): block operation NEURAL_BLOCK_ATTENTION_MAPS
(transformer/neural_entry_table.mojo has the layout), what CausalLM.generate's
output_attentions=True answers.

The fused attention kernels never form the weights. This run takes the block's
own eager stage kernels (transformer/impl/llama/modeling_llama.mojo
`attention_eager_core`: scores, mask, softmax, value sum), whose S18 stage IS
softmax(q k' / sqrt(head_dim) + mask), and whose context the fused kernels
reproduce bit for bit; the host column reads the same stage of its own block
(transformer/host/transformer_block_host.mojo `transformer_host_attention_maps`).
The activations stay on the device from the first layer to the last: a layer's
output buffer is the next layer's input. Per layer: its weights up, its maps
down, one wait of this run's own. Nothing here runs unless the maps are asked.
"""
from core.identity_trace import IdentityTrace
from core.native_descriptor_call import native_descriptor_words
from transformer.block_options import BlockOptions
from transformer.fixed15_layer_weights import (
    _int15_entry_parts, _profile_weights, _tail_of, _upload_addr, _upload_planes,
)
from transformer.impl.llama.modeling_llama import (
    LlamaDeviceStages, LlamaDeviceWeights, LlamaDims, LlamaKVCache, LlamaRopeTable, PLANT_AT_NONE,
    llama_decoder_layer_forward_planted,
)
from transformer.neural_entry_table import ATTENTION_MAPS_ADDRS, ATTENTION_MAPS_WORDS
from transformer.transformer_binding_impl import _download_addr, _load_transformer_weights, transformer_session_ctx


def _same_layout(a: List[Int], b: List[Int]) -> Bool:
    """Two layers' words name one shape and one option record."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a layer's 27 words)
        if a[i] != b[i]:
            return False
    return True


def transformer_attention_maps(a: List[Int], p: List[Int]) raises -> Int:
    var what = String("transformer attention maps")
    if len(a) != 5 or len(p) != 4:
        raise Error(what + ": invalid native descriptor arity")
    if a[0] == 0 or a[2] == 0 or a[3] == 0 or a[4] == 0:
        raise Error(what + ": null buffer address")
    var b = p[0]
    var l = p[1]
    var layers = p[2]
    if b <= 0 or l <= 0 or layers <= 0:
        raise Error(what + ": B, T and the layer count must be positive")
    var ctx = transformer_session_ctx(p[3])
    var trace = IdentityTrace.disabled()
    var made = List[Int]()  # the words the workspace below was made for
    var stages = Optional[LlamaDeviceStages]()
    var kv = Optional[LlamaKVCache]()
    var rope = Optional[LlamaRopeTable]()
    var dm = native_descriptor_words(a[4], ATTENTION_MAPS_WORDS)[2]
    if dm <= 0:
        raise Error(what + ": d_model must be positive")
    var h = _upload_addr[False](ctx, a[0], b * l * dm)
    var maps = a[2]
    try:
        for i in range(layers):  # driver-loop: over decoder layers
            var la = native_descriptor_words(a[3] + i * ATTENTION_MAPS_ADDRS * 8, ATTENTION_MAPS_ADDRS)
            var lp = native_descriptor_words(a[4] + i * ATTENTION_MAPS_WORDS * 8, ATTENTION_MAPS_WORDS)
            var parts_word = lp.pop()  # the parts mask, after the option record
            if lp[0] != b or lp[1] != l or lp[2] != dm:
                raise Error(what + ": every layer takes the same B, T and d_model")
            var dims = LlamaDims(dm, lp[3], lp[4], lp[5], lp[6])
            dims.validate()
            var opts = BlockOptions.from_params(lp, 10)
            opts.validate(dims.head_dim)
            if not _same_layout(made, lp):
                # one workspace for every layer of one shape and record: each stage is written before it is read
                stages = None
                kv = None
                rope = None
                kv = LlamaKVCache(ctx, b, dims, l, lp[9], opts.max_positions)
                rope = LlamaRopeTable(ctx, dims, opts, l)
                rope.value().fit(ctx, opts, l)
                stages = LlamaDeviceStages(ctx, b, l, l, dims, lp[9])
                # the eager kernels alone: a fused run after them would write the same context again
                stages.value().attn_prefer_eager = True
                made = lp.copy()
            kv.value().s = 0
            var w: LlamaDeviceWeights
            if parts_word != 0:
                var parts = _int15_entry_parts(la, 24, parts_word, opts.gated(), what)
                var planes = _upload_planes(ctx, dims, opts, la, 24, parts)
                w = _profile_weights(ctx, dims, opts, la, planes^, what)
            else:
                w = _load_transformer_weights[False](ctx, dims, la, opts, _tail_of(la, 13))
            llama_decoder_layer_forward_planted(
                ctx, stages.value(), kv.value(), rope.value(), w, h, b, l, 0, PLANT_AT_NONE, List[Int](),
                List[UInt32](), trace, String("maps"), materialize=True, forward_only=True,
            )
            var cells = b * dims.n_heads * l * l
            _download_addr[False](ctx, stages.value().weights, cells, maps)
            ctx.synchronize()  # the maps are down, and the layer's weights are read no more
            _ = w^
            maps += 4 * cells
            swap(h, stages.value().residual2)
        if a[1] != 0:
            _download_addr[False](ctx, h, b * l * dm, a[1])
            ctx.synchronize()
    except problem:
        ctx.synchronize()  # every queued launch and copy ends while its buffers live
        _ = h^
        raise problem^
    _ = h^
    _ = stages^
    _ = kv^
    _ = rope^
    ctx.synchronize()  # the frees above, before the context's last use (as `_transformer_run`)
    return layers
