# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Mamba-3 prefill session's handle word.

A Mamba-3 block's prefill session (its device context, retained weights and retained forward stages:
`Mamba3PrefillSession` in mamba/impl/mamba_shell_impl.mojo) lives in the GPU Mamba entry's own state registry
(core/state_registry.mojo, generation-checked handles, Arc leases; mamba/native_block_dispatch.mojo). The CPU column
keeps no prefill session. A caller (mamba/nn_block_member.mojo) holds one handle word, the first integer word of every
session operation; it is never a memory address. A handle word is `generation << 32 | index` (never 0: generations
start at 1).
"""
from core.state_registry import StateHandle


def mamba3_prefill_session_word(handle: StateHandle) raises -> Int:
    """One plain word for a registry handle (index low, generation high)."""
    if handle.index < 0 or handle.index > 0x7FFFFFFF or handle.generation == 0 or handle.generation > UInt64(0x7FFFFFFF):
        raise Error("native Mamba3 prefill sessions: handle out of range")
    return (Int(handle.generation) << 32) | handle.index


def mamba3_prefill_session_of(word: Int) raises -> StateHandle:
    if word <= 0:
        raise Error("Mamba block native ABI: null session")
    return StateHandle(word & 0xFFFFFFFF, UInt64(word >> 32))
