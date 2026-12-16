# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE HUGGING FACE MODEL FUNCTIONS' ENTRY ON A GPU COLUMN (lane LM3, 2026-12-07): the request of
transformer/hf_models_fn_entry.mojo, its operations 0, 2 and 3 run as on the host (`hf_models_common`: a table look
up, the planner, the catalog: host work by nature, no kernel), and operation 1 PRETOKENIZE as the GPU cut
(tokenizer/gpu/pretokenize_gpu.mojo `pretokenize_gpu_into`, the door's `_cut_gpu` body: the data uploaded once, every
step on the device, the boundaries read back once, straight into the caller's int64 output). Under the call's
device-work lock (taken once per call by core/function_call.mojo). Compiled into a GPU library only: the route row
core/function_rows_lm3.mojo names it under `comptime if not MEMBER_ROUTE_COLUMN_HOST`. No state of its own (the GPU
tokenizer's device context is its process slot, tokenizer/gpu/bpe_gpu_entry.mojo `bpe_gpu_ctx`, shared with a Python
image of the tokenizer in the same process as every GPU tokenizer image shares it today)."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from tokenizer.gpu.pretokenize_gpu import pretokenize_gpu_into
from transformer.hf_models_fn_entry import HfModelsRequest, hf_models_common, HF_PATTERN_COUNT

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def hf_pretokenize_device(r: HfModelsRequest) raises -> Int:
    """The GPU cut: m + 1 boundaries written into the caller's int64 output (capacity n + 1)."""
    if r.word < 0 or r.word >= HF_PATTERN_COUNT:
        raise Error("RuntimeError: models entry ABI: unknown pattern code " + String(r.word))
    if r.out_at == 0 or r.capacity < r.length + 1:
        raise Error("RuntimeError: models entry ABI: the boundaries need room for n + 1 values")
    var count = pretokenize_gpu_into(r.in_at, r.length, r.word, r.out_at)
    if count < 1 or count > r.length + 1:
        raise Error("RuntimeError: the GPU pre-tokenizer returned " + String(count) + " boundaries")
    return count


def hf_models_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                        context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry on a GPU column (module note). The result word: the answer's byte or element count."""
    try:
        var r = HfModelsRequest(aa, na, pp, np, nf)
        var n = hf_models_common(operation, r)
        if n < 0:
            n = hf_pretokenize_device(r)
        if result:
            _IntP(unsafe_from_address=result)[] = n
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
