# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# CPU training entry table: same provider transport, original host numerical
# owners. Inference-only and training-host implementations remain distinct.
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError, TRANSFORMER_BLOCK_ABI_NAME
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from transformer.block_options import BLOCK_OPTION_ADDRS, BLOCK_OPTION_EXTRA_MAX, BlockOptions, block_options_whole
from transformer.transformer_host_binding_impl import _run_forward, _backward_run
from core.shared_slot import SharedSlot
from transformer.neural_entry_table import NEURAL_BLOCK_OPERATIONS, HOST_WEIGHTS_ADMITTED_OP_BIT


def transformer_host_block_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64],
                                     weights_admitted: Bool = False) raises -> Int:
    """`weights_admitted`: the caller set HOST_WEIGHTS_ADMITTED_OP_BIT on the code (the C member, once per load:
    transformer/neural_entry_table.mojo); ops 4, 5 and 33 then refuse the weights' shapes only."""
    if len(f) != 0:
        raise Error("Transformer host provider: unexpected floating scalars")
    # TOMBSTONE: TRANSFORMER_FORWARD_TAPE_API (DELETED: superseded by the attention step op and the tape rule, lane x6) deleted 2026-11-09 by e49d0ee90d; code recoverable at 4f41e3d67d.
    # Restore: git apply experiments/removed/TRANSFORMER_FORWARD_TAPE_API.patch
    # (the session-ticket ops 36..40 and the invalidate-tape op 12.)
    # Lane transformer-session-native (2026-11-12): the session-close op 13 and
    # HostTransformerSession are deleted; a CPU block never opens a session
    # (op 13 refuses below as an unavailable operation).
    if op == 33:
        if (len(a) != 13 and len(a) != 13 + BLOCK_OPTION_ADDRS) or not block_options_whole(p, 10):
            raise Error("transformer_forward: invalid descriptor arity")
        var raw = a.copy()
        while len(raw) < 13 + BLOCK_OPTION_ADDRS:  # small-loop(optional address tail)
            raw.append(0)
        for i in range(13):  # small-loop(original carried-state address admission)
            if i != 7 and raw[i] == 0:
                raise Error("transformer_forward: null buffer address")
        var opts = BlockOptions.from_params(p, 10)
        return _run_forward(raw, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], True, opts,
                            weights_admitted)
    if op == 5:
        if len(a) != 21 or not block_options_whole(p, 8):
            raise Error("transformer backward: expected 21 addresses and eight scalars, or those and the block options tail")
        for address in a:  # driver-loop: fixed input and gradient address vector
            if address == 0:
                raise Error("transformer backward: null buffer address")
        if p[0] <= 0 or p[1] <= 0 or p[2] <= 0:
            raise Error("transformer backward: B, L and d_model must be positive")
        _backward_run(a, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], BlockOptions.from_params(p, 8),
                      weights_admitted)
        return 0
    if op != 4:
        raise Error("Transformer host training provider: unavailable operation")
    if (len(a) != 11 and len(a) != 11 + BLOCK_OPTION_ADDRS) or not block_options_whole(p, 8):
        raise Error("transformer_forward_fresh: invalid descriptor arity")
    var raw = a.copy()
    while len(raw) < 11 + BLOCK_OPTION_ADDRS:  # small-loop(optional address tail)
        raw.append(0)
    for i in range(11):  # small-loop(original base address admission)
        if i != 7 and raw[i] == 0:
            raise Error("transformer_forward_fresh: null buffer address")
    var expanded = List[Int]()
    for i in range(10):  # small-loop(input plus weight vector)
        expanded.append(raw[i])
    expanded.append(0); expanded.append(0); expanded.append(raw[10])
    for i in range(BLOCK_OPTION_ADDRS):  # small-loop(optional weight tail)
        expanded.append(raw[11 + i])
    var opts = BlockOptions.from_params(p, 8)
    return _run_forward(expanded, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[1], 0, p[7], False, opts,
                        weights_admitted)


def transformer_host_block_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        # lane w80-xfmr: the admitted bit first (above every code), then the code's range
        var admitted = op >= 0 and (op & HOST_WEIGHTS_ADMITTED_OP_BIT) != 0
        var code = op - HOST_WEIGHTS_ADMITTED_OP_BIT if admitted else op
        if (code < 0 or code >= NEURAL_BLOCK_OPERATIONS or na < 0 or na > 25 or np < 0
                or np > 28 + BLOCK_OPTION_EXTRA_MAX or nf < 0 or nf > 2 or result == 0):
            raise Error("transformer host provider: invalid descriptor span or operation")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        if nf != 0 and ff == 0:
            raise Error("transformer host provider: null float span")
        var raw = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var f = List[Float64]()
        for i in range(nf):  # small-loop(at most two admitted floating scalars)
            f.append(raw[unsafe_offset=i])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = transformer_host_block_operation(
            code, a, p, f, admitted)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct TransformerHostBlockAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(TRANSFORMER_BLOCK_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(transformer_host_block_v1)


comptime NATIVE_TRANSFORMER_HOST_BLOCK_API = SharedSlot[TransformerHostBlockAPI, ("MojolearnTransformerHostBlockAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnTransformerHostBlockAPIFastV3")]
