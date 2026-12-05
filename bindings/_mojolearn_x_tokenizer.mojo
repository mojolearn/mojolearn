# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""IDENTICAL GPU tokenizer binding: BPE encode and decode on CUDA, HIP and Metal (lane
vdf-parallel, 2026-11-24). The `device="gpu"` side of `mojolearn.tokenizer.BpeTokenizer`.

A thin shell: the module answers its tier and vendor and publishes ONE native entry. The public
door stays `bindings/tokenizer_public_native_door.mojo` in the host binding; it connects this
module at the first device="gpu" call (`python/mojolearn/tokenizer.py` `_gpu_binding`) and routes a
tokenizer built with `device="gpu"` here. Same ids, id for id, as the host column (integer work
only).

    x_tokenizer_numeric_mode(), x_tokenizer_vendor(): the loader's read-back (`_backend.binding`). The
        work is integer only, so the FAST and IDENTICAL builds are the same code and give the same ids;
        the binding is an expansion lane's (`python/mojolearn/_surface_tokenizer.py`) and builds both tiers

THE NATIVE ENTRY (lane vdf2-tok): `tokenizer_gpu_entry_v1`, published at module init under this
image's tier and vendor (core/tokenizer_gpu_entry_table.mojo), is the `device="gpu"` side of
`mojolearn.lm_corpus.prepare`, of `mojolearn.models.Tokenizer(device="gpu")`, of
`mojolearn.models.tokenizer.pretokenize(device="gpu")` (TOK_GPU_OP_VOCAB_CUT, lane vdl-pretok, which
replaced the Python-held `bpe_gpu_pretokenize` function) and of `BpeTokenizer(device="gpu")` /
`BpeVocabularyTrainer(device="gpu")` (TOK_GPU_OP_BPE_*, tokenizer/gpu/bpe_gpu_entry.mojo, lane FW-LM2
wave 6, which replaced the by-name `bpe_gpu_load` ... `bpe_gpu_trained_copy` functions and their two
Python-owned handle types; deleted by audit ALM2, code recoverable at its parent commit): the host
doors resolve it once at their connection and their RUN calls it with the GIL released
(tokenizer/gpu/corpus_gpu.mojo). No Python object crosses.
"""
from core.experiment_guards_neural import NEURAL_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode, entry_vendor

from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from tokenizer.gpu.corpus_gpu import corpus_gpu_entry_dispatch
from core.native_descriptor_abi import NativeDescriptorError
from core.shared_slot import SharedSlot
from core.tokenizer_gpu_entry_table import tokenizer_gpu_publish, tokenizer_gpu_vendor_word


struct TokenizerGpuEntryOwner(Defaultable, Movable):
    """An image-lifetime publisher word."""

    var word: Int

    def __init__(out self):
        self.word = 1


def tokenizer_gpu_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """This image's tokenizer entry (core/tokenizer_gpu_entry_table.mojo `TOKENIZER_GPU_ENTRY_ABI`).
    Its callers (the host RUNs) have released the GIL; the body never takes it."""
    return corpus_gpu_entry_dispatch(operation, aa, na, pp, np, ff, nf, result, context, sink)


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_x_tokenizer.mojo.
def build__mojolearn_x_tokenizer() -> PythonObject:
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_x_tokenizer")
        module.def_function[entry_numeric_mode]("x_tokenizer_numeric_mode")
        module.def_function[entry_vendor]("x_tokenizer_vendor")
        # The native entry (core/tokenizer_gpu_entry_table.mojo) under this image's tier and vendor;
        # a build with no GPU vendor publishes nothing.
        comptime OWNER = SharedSlot[TokenizerGpuEntryOwner, "MojolearnTokenizerGpuEntryOwnerV1"]
        tokenizer_gpu_publish(Int(GLOBAL_NUMERIC_MODE), tokenizer_gpu_vendor_word(String(COMPILED_VENDOR)),
                              Int(OWNER.get_or_create_ptr()), tokenizer_gpu_entry_v1)
        return image_identity_register(module.finalize(), image_identity_gpu("x_tokenizer"))
    except error:
        abort(String("failed to create _mojolearn_x_tokenizer: ", error))


from bindings.image_identity_pack import image_identity_register
from core.image_identity import image_identity_gpu
