# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FAST-tier tokenizer binding (Apple GPU).

Ported from lane/apple-fast-bpe (2026-10-03) as a thin shell (lane port-apple-fast-bpe,
2026-10-21). Built ONLY by `bindings/build_tokenizer_fast.sh`, which refuses every tier but fast;
the IDENTICAL door stays `_mojolearn_tokenizer_host` (unchanged).

`python/mojolearn/tokenizer.py` loads this file from the fast tier's directory at import and reads
`bpe_fast_flags()`. Its device trainer and encoder were deleted 2026-12-03 (lane purge-classical,
tokenizer/fast/bpe_fast_impl.mojo TOMBSTONE): every flag is False, so no operation routes here. The
by-name `bpe_train`, `bpe_trained_sizes`, `bpe_trained_copy`, `bpe_fast_load` and `bpe_encode_batch`
functions and their two handle types, which only refused or served those deleted arms, are deleted
(audit ALM2, wave 6; the tokenizer door's fast provider arm went in 88f7ad9eea; code recoverable at
this deletion's parent commit). The GPU tokenizer is `tokenizer/gpu` (binding `_mojolearn_x_tokenizer`).

    tokenizer_fast_numeric_mode() -> 0 (FAST); the loader refuses anything else
    bpe_fast_flags() -> [train_device, encode_device, merge_batch, group_filter, livebuf, max_vocab]
"""
from core.experiment_guards_neural import NEURAL_GUARDS_OK
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder
from bindings.py_entry_common import entry_numeric_mode

from tokenizer.fast.bpe_device import BPE_MAX_VOCAB
from tokenizer.fast.bpe_fast_impl import bpe_fast_flag_list


def bpe_fast_flags_binding() raises -> PythonObject:
    var flags = bpe_fast_flag_list()
    var out = Python.list()
    out.append(PythonObject(flags[0]))
    out.append(PythonObject(flags[1]))
    out.append(PythonObject(flags[2]))
    out.append(PythonObject(flags[3]))
    out.append(PythonObject(flags[4]))
    out.append(PythonObject(Int(BPE_MAX_VOCAB)))
    return out


# The module body. Its @export PyInit lives in build/entry/entry__mojolearn_tokenizer_fast.mojo
# (the per-binding build, tools/merged_bindings.py entry, at build time).
def build__mojolearn_tokenizer_fast() -> PythonObject:
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        var module = PythonModuleBuilder("_mojolearn_tokenizer_fast")
        module.def_function[entry_numeric_mode]("tokenizer_fast_numeric_mode")
        module.def_function[bpe_fast_flags_binding]("bpe_fast_flags")
        return module.finalize()
    except error:
        abort(String("failed to create _mojolearn_tokenizer_fast: ", error))
