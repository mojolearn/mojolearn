# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Transformer block session's handle word.

A Transformer block's retained session (its device context, packed weights, attention step arm and backward stages:
`TransformerSession` in transformer/transformer_binding_impl.mojo) lives in the GPU Transformer entry's own state
registry (core/state_registry.mojo, generation-checked handles, Arc leases; transformer/native_block_dispatch.mojo). A
caller (mamba/nn_block_member.mojo) holds one handle word, the first integer word of every session operation; it is
never a memory address. A handle word is `generation << 32 | index` (never 0: generations start at 1); 0 means "no
handle".
"""
from core.state_registry import StateHandle


def transformer_block_session_word(handle: StateHandle) raises -> Int:
    """One plain word for a registry handle (index low, generation high)."""
    if handle.index < 0 or handle.index > 0x7FFFFFFF or handle.generation == 0 or handle.generation > UInt64(0x7FFFFFFF):
        raise Error("native Transformer block sessions: handle out of range")
    return (Int(handle.generation) << 32) | handle.index


def transformer_block_session_of(word: Int) raises -> StateHandle:
    if word <= 0:
        raise Error("transformer block native ABI: null session")
    return StateHandle(word & 0xFFFFFFFF, UInt64(word >> 32))
