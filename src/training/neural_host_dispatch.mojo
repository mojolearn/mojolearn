# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The CPU inference entries expose the same private operation ABI as the GPU
# entries. Each path calls the original native host numerical owner; provider
# admission and lifetime management remain shared and outside this module.
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError, PRIMITIVE_ABI_NAME, MAMBA_STATE_ABI_NAME, MAMBA_BLOCK_ABI_NAME, TRANSFORMER_BLOCK_ABI_NAME
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from transformer.numeric_profile_parts import np_entry_parts
from training.mojolearn_neural_host_impl import _run_forward, _transformer_weights_from, _mamba1_run, _mamba2_run, _mamba3_run
from core.hostptr import copy_f32, f32_ptr, read_f32, read_i32
from training.host.samba_ops_oracle import host_samba_embedding_forward, host_samba_rms_norm_forward, host_samba_linear_forward
from transformer.block_options import (
    BLOCK_OPTION_ADDRS, BLOCK_OPTION_EXTRA_MAX, BlockOptions, block_option_words, block_options_whole,
)
from transformer.host.transformer_block_host import transformer_host_attention_maps, transformer_host_forward
from transformer.neural_entry_table import (
    ATTENTION_MAPS_ADDRS, ATTENTION_MAPS_WORDS, HOST_WEIGHTS_ADMITTED_OP_BIT, NEURAL_BLOCK_ATTENTION_MAPS,
)
from core.shared_slot import SharedSlot


def neural_host_primitive_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if len(a) != 3 or (op != 0 and op != 2 and op != 4) or len(p) != (2 if op == 2 else 3) or len(f) != (1 if op == 2 else 0):
        raise Error("CPU inference primitive: invalid descriptor or unavailable operation")
    for address in a:  # small-loop(three admitted primitive buffer addresses)
        if address == 0:
            raise Error("CPU inference primitive: null buffer address")
    for value in p:  # small-loop(two or three primitive dimensions)
        if value < 1:
            raise Error("CPU inference primitive: positive shape required")
    if op == 0:
        var y = host_samba_embedding_forward(read_f32(a[1], p[1] * p[2]), read_i32(a[2], p[0]), p[0], p[1], p[2])
        copy_f32(y.unsafe_ptr(), f32_ptr(a[0]), p[0] * p[2])
        return p[0] * p[2]
    if op == 2:
        var y = host_samba_rms_norm_forward(read_f32(a[1], p[0] * p[1]), read_f32(a[2], p[1]), p[0], p[1], Float32(f[0]))
        copy_f32(y.unsafe_ptr(), f32_ptr(a[0]), p[0] * p[1])
        return p[0] * p[1]
    var y = host_samba_linear_forward(read_f32(a[1], p[0] * p[2]), read_f32(a[2], p[1] * p[2]), p[0], p[1], p[2])
    copy_f32(y.unsafe_ptr(), f32_ptr(a[0]), p[0] * p[1])
    return p[0] * p[1]


def neural_host_mamba_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op < 0 or op > 5:
        raise Error("CPU Mamba state: unknown operation")
    var family = op // 2
    var step = (op & 1) != 0
    var want_a = 14 if family == 0 else (16 if family == 1 else 25)
    var want_p = (2 if step else 3) + family
    if len(a) != want_a or len(p) != want_p or len(f) != (2 if family == 1 else 0):
        raise Error("CPU Mamba state: invalid descriptor arity")
    for address in a:  # driver-loop: the existing per-family buffer address vector
        if address == 0:
            raise Error("CPU Mamba state: null buffer address")
    var batch = p[0]
    var length = 1 if step else p[1]
    var width = p[1] if step else p[2]
    var tail = 2 if step else 3
    if family == 0:
        _mamba1_run(a, batch, length, width, 0)
        return 0
    if family == 1:
        return _mamba2_run(a, batch, length, width, p[tail], Float32(f[0]), Float32(f[1]))
    return _mamba3_run(a, batch, length, width, p[tail], p[tail + 1], False)


def neural_host_attention_maps(a: List[Int], p: List[Int], weights_admitted: Bool) raises -> Int:
    """NEURAL_BLOCK_ATTENTION_MAPS (transformer/neural_entry_table.mojo has the layout; lane w1065) on the host: each
    layer's block forward from position 0, its `attn.weights` stage copied out, its output the next layer's input.
    The host's weights are float32 whatever the parts mask, so the plane triples are not read."""
    var what = String("CPU Transformer attention maps")
    if len(a) != 5 or len(p) != 4:
        raise Error(what + ": invalid descriptor arity")
    if a[0] == 0 or a[2] == 0 or a[3] == 0 or a[4] == 0:
        raise Error(what + ": null buffer address")
    var b = p[0]
    var l = p[1]
    if b <= 0 or l <= 0 or p[2] <= 0:
        raise Error(what + ": B, T and the layer count must be positive")
    var x = List[Float32]()
    var maps = a[2]
    for i in range(p[2]):  # driver-loop: over decoder layers (each reads the one before)
        var la = native_descriptor_words(a[3] + i * ATTENTION_MAPS_ADDRS * 8, ATTENTION_MAPS_ADDRS)
        var lp = native_descriptor_words(a[4] + i * ATTENTION_MAPS_WORDS * 8, ATTENTION_MAPS_WORDS)
        var parts_word = lp.pop()
        if lp[0] != b or lp[1] != l or lp[2] <= 0:
            raise Error(what + ": every layer takes the same B and T")
        if i == 0:
            x = read_f32(a[0], b * l * lp[2])
        var opts = BlockOptions.from_params(lp, 10)
        var parts = np_entry_parts(parts_word, what) if parts_word != 0 else 0
        var w = _transformer_weights_from(la, lp[2], lp[3], lp[4], lp[5], lp[6], l, opts, what, weights_admitted)
        maps += 4 * transformer_host_attention_maps(w, x, b, l, lp[9], parts, maps)
    if a[1] != 0:
        copy_f32(x.unsafe_ptr(), f32_ptr(a[1]), len(x))
    return p[2]


def neural_host_transformer_operation(op: Int, a: List[Int], p: List[Int], weights_admitted: Bool = False) raises -> Int:
    """`weights_admitted`: the code carried HOST_WEIGHTS_ADMITTED_OP_BIT (transformer/neural_entry_table.mojo): the
    C member admitted the weight bytes at their load, so ops 4, 33 and 34 refuse their shapes only."""
    var fresh = op == 4
    var packed = op == 34
    if not fresh and op != 33 and not packed:
        if op == NEURAL_BLOCK_ATTENTION_MAPS:  # (tested here: a decoded token's layer call pays nothing for it)
            return neural_host_attention_maps(a, p, weights_admitted)
        raise Error("CPU Transformer inference: unavailable operation")
    var base_a = 11 if fresh else 13
    var base_p = 8 if fresh else 10
    # lane fixed15-parts-native (2026-11-25): op 34 carries the block's parts
    # mask after both option tails; ops 4 and 33 are unchanged.
    var parts = 0
    if packed:
        if len(a) != 13 + BLOCK_OPTION_ADDRS or len(p) != 10 + block_option_words(p, 10) + 1:
            raise Error("CPU fixed15 Transformer: both option tails and the parts mask are required")
        parts = np_entry_parts(p[len(p) - 1], String("CPU fixed15 Transformer"))
    elif (len(a) != base_a and len(a) != base_a + BLOCK_OPTION_ADDRS) or not block_options_whole(p, base_p):
        raise Error("CPU Transformer inference: invalid descriptor arity")
    var raw = a.copy()
    while len(raw) < base_a + BLOCK_OPTION_ADDRS:  # small-loop(absent optional weight slots)
        raw.append(0)
    for i in range(base_a):  # driver-loop: the existing base buffer vector, with optional gate slot
        if i != 7 and raw[i] == 0:
            raise Error("CPU Transformer inference: null buffer address")
    var opts: BlockOptions
    if packed:
        var head = p.copy()
        _ = head.pop()  # the parts mask, read above
        opts = BlockOptions.from_params(head, base_p)
    else:
        opts = BlockOptions.from_params(p, base_p)
    if not fresh:
        return _run_forward(raw, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], opts, parts,
                            weights_admitted)
    var expanded = List[Int]()
    for i in range(10):  # small-loop(ten fresh input/weight slots)
        expanded.append(raw[i])
    expanded.append(0); expanded.append(0); expanded.append(raw[10])
    for i in range(BLOCK_OPTION_ADDRS):  # small-loop(fixed optional tail)
        expanded.append(raw[11 + i])
    if p[0] <= 0 or p[1] <= 0 or p[2] <= 0 or p[3] <= 0 or p[4] <= 0 or p[5] <= 0 or p[6] <= 0 or p[7] < 0:
        raise Error("transformer: invalid shape or window")
    var w = _transformer_weights_from(expanded, p[2], p[3], p[4], p[5], p[6], p[1], opts, String("transformer_forward_fresh"),
                                      weights_admitted)
    var x = read_f32(expanded[0], p[0] * p[1] * p[2])
    var out = transformer_host_forward(w, x, p[0], p[1], p[1], 0, p[7], List[Float32](), List[Float32](), False)
    copy_f32(out.y.unsafe_ptr(), f32_ptr(expanded[12]), len(out.y))
    return out.cached_tokens


def neural_host_mamba_fresh(a: List[Int], p: List[Int]) raises -> Int:
    if len(a) != 15 or len(p) != 3:
        raise Error("CPU Mamba3 fresh: invalid descriptor arity")
    var expanded = List[Int](length=25, fill=0)
    for i in range(10):  # small-loop(input and weight slots)
        if a[i] == 0:
            raise Error("CPU Mamba3 fresh: null input or weight")
        expanded[i] = a[i]
    for i in range(10, 15):  # driver-loop: five fresh output/report slots
        if a[i] == 0:
            raise Error("CPU Mamba3 fresh: null output or report")
        expanded[i + 10] = a[i]
    return _mamba3_run(expanded, p[0], p[1], p[2], 0, 0, True)


def neural_host_dispatch[FAMILY: Int](op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        # lane fixed15-decode: 28 words for op 34 (the 27 of op 33 and the
        # parts mask), the native generation engine's fixed15 layer call; and
        # what the options tail of a dynamic, yarn or longrope rotary adds.
        if na < 0 or na > 25 or np < 0 or np > 28 + BLOCK_OPTION_EXTRA_MAX or nf < 0 or nf > 2 or result == 0:
            raise Error("CPU neural descriptor: invalid span or result")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = List[Float64]()
        if nf != 0 and ff == 0:
            raise Error("CPU neural descriptor: null float span")
        var floats = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        for i in range(nf):  # small-loop(at most two floating parameters)
            f.append(floats[unsafe_offset=i])
        var value = 0
        comptime if FAMILY == 0:
            value = neural_host_primitive_operation(op, a, p, f)
        elif FAMILY == 1:
            value = neural_host_mamba_operation(op, a, p, f)
        elif FAMILY == 2:
            if nf != 0:
                raise Error("CPU Transformer descriptor: unexpected floats")
            # lane w80-xfmr: the admitted bit (transformer/neural_entry_table.mojo), stripped before the code is read
            var admitted = op >= 0 and (op & HOST_WEIGHTS_ADMITTED_OP_BIT) != 0
            value = neural_host_transformer_operation(op - HOST_WEIGHTS_ADMITTED_OP_BIT if admitted else op, a, p,
                                                      admitted)
        else:
            if op != 5 or nf != 0:
                raise Error("CPU Mamba inference block: unavailable operation")
            value = neural_host_mamba_fresh(a, p)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct NativeHostPrimitiveAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(PRIMITIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(neural_host_dispatch[0])


comptime NATIVE_HOST_PRIMITIVE_API = SharedSlot[NativeHostPrimitiveAPI, ("MojolearnNeuralHostPrimitiveAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnNeuralHostPrimitiveAPIFastV3")]


struct NativeHostMambaStateAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(MAMBA_STATE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(neural_host_dispatch[1])


comptime NATIVE_HOST_MAMBA_STATE_API = SharedSlot[NativeHostMambaStateAPI, ("MojolearnNeuralHostMambaStateAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnNeuralHostMambaStateAPIFastV3")]


struct NativeHostTransformerAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(TRANSFORMER_BLOCK_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(neural_host_dispatch[2])


comptime NATIVE_HOST_TRANSFORMER_API = SharedSlot[NativeHostTransformerAPI, ("MojolearnNeuralHostTransformerAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnNeuralHostTransformerAPIFastV3")]


struct NativeHostMambaBlockAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(MAMBA_BLOCK_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(neural_host_dispatch[3])


comptime NATIVE_HOST_MAMBA_BLOCK_API = SharedSlot[NativeHostMambaBlockAPI, ("MojolearnNeuralHostMambaBlockAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnNeuralHostMambaBlockAPIFastV3")]
