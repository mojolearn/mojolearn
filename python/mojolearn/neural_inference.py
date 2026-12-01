# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Public neural INFERENCE on the CPU from weights trained on a GPU
(lane/inference-tokenizer-neural, 2026-09-15).

The shipped host binding `mojolearn/host/_mojolearn_neural_host.so`
(`bindings/build_neural_host.sh`), loaded by path like the byte LM's, the
forest's and the tokenizer's, serves `CausalLM` on the CPU
(`_causal_native_connections`). (`LanguageModelInference` lives in
`language_model`.)

A single block on the CPU is the block class itself with ``device="cpu"``
(`TransformerBlock`, `Mamba1Block`, `Mamba2Block`, `Mamba3Block`): the four
`*BlockInference` subclasses ran the same kernels and gave the same bits for
forward and decode, and were removed (lane neural-consolidate-2, 2026-11-22).
`tools/step_vs_full_check.py` measures on the CPU column that decoding a
sequence one token at a time with a carried state is BITWISE the same
sequence run as one fresh-state forward pass, position by position.

The binding is resolved on first use, so an install without it still
imports and raises BY NAME when touched.
"""
from . import _backend

_EXTENSION = "_mojolearn_neural_host"

__all__ = []


def _binding():
    return _backend.load_host_module(_EXTENSION)


# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (`MLPInference`, the forward-only 8-16-3 MLP on the CPU, and its connection `_connect_mlp_inference`.)


# TOMBSTONE: TransformerBlockInference, Mamba1BlockInference, Mamba2BlockInference,
# Mamba3BlockInference and their base _RecurrentBlockInference (subclasses of the GPU block
# classes that forced the CPU route and refused backward; same kernels and bits as
# Block(device="cpu")) deleted 2026-11-22 by lane neural-consolidate-2; code recoverable at
# 3b21e609f3. Use TransformerBlock(..., device="cpu") and the Mamba blocks likewise.


# TOMBSTONE: SAMBA (removed by Andrew's direction, 2026-12-01: its blocks are public layer kinds of Sequential; not maintained as a model) deleted 2026-12-01 by bfa2349717; code recoverable at bfa2349717^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA.patch
# (`SambaInference`, the forward-only `SambaStack` language model on the CPU.)


# Import-time connection metadata for the causal native owner. This helper is
# never called by a model operation and cannot choose a GPU arithmetic route.
def _causal_native_connections():
    entries = {}
    try:
        neural = _binding()
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        neural = str(exc)
    entries.update(transformer=neural, mamba1=neural, mamba2=neural, mamba3=neural, primitives=neural)
    try:
        entries["linalg"] = _backend.load_host_module("_mojolearn_linalg_host")
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        entries["linalg"] = str(exc)
    return entries
