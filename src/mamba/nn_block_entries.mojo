# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KERNEL TABLES A NEURAL BLOCK CALLS, RESOLVED ONCE WHEN THE BLOCK IS MADE (audit w981a, 2026-12-28).

An NN_BLOCK state (mamba/nn_block_member.mojo) and a CausalLM's layer (transformer/causal_lm_core.mojo) run the block
kernels of this library's column. Each named the kernel tables by import, so the nnsession unit and the lmcausal unit
both compiled all of them. Now a block keeps their entries in its own record: `nn_block_entries` asks once, at the
block's construction (a CausalLM: once per build, for all its layers), a decode session takes its block's at its open,
and every call reads the held entry. Nothing is looked up per layer, token or call.

The entries come from autograd/seam_nnrt_entries.mojo: the functions themselves in the single library, the stack units'
in a split build (capi/split/unit_nnblocks.mojo, unit_nnkern.mojo). Only the entries of the block's kind and of this
column are asked for; a call through one that was not refuses in words (core/entry_table.mojo `entry_ref_unresolved`)."""
from core.entry_table import EntryRef, entry_ref_unresolved
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from autograd.seam_nnrt_entries import (
    nnrt_entry_mamba_state, nnrt_entry_mamba_block, nnrt_entry_transformer_block, nnrt_entry_host_layer15,
    nnrt_entry_sessions_transformer, nnrt_entry_mamba_decode, nnrt_entry_mamba_decode_step, nnrt_entry_mamba_decode_run,
)


struct NNBlockEntries(Defaultable, ImplicitlyCopyable, Movable):
    """A block's kernel tables (module note): five entries, copied with the block's record."""
    var mamba_state: EntryRef    # a Mamba block's carried forward and step
    var mamba_block: EntryRef    # a Mamba block's fresh forward, backward and prefill sessions
    var transformer: EntryRef    # a Transformer block's forward, backward and block sessions
    var layer15: EntryRef        # the CPU column's fixed15_v1 Transformer layer (neural host family 2, op 34)
    var decode: EntryRef         # a GPU column's resident decode sessions: a Transformer block's (the CausalLM session
                                 # entry), a Mamba block's (mamba/native_decode_dispatch.mojo; lane w1083)

    def __init__(out self):
        self.mamba_state = entry_ref_unresolved()
        self.mamba_block = entry_ref_unresolved()
        self.transformer = entry_ref_unresolved()
        self.layer15 = entry_ref_unresolved()
        self.decode = entry_ref_unresolved()


def nn_block_entries(transformer: Bool) raises -> NNBlockEntries:
    """The entries of a Transformer block, or of a Mamba block. Once per block construction or model build."""
    var made = NNBlockEntries()
    if transformer:
        made.transformer = EntryRef(nnrt_entry_transformer_block(), 0)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            made.layer15 = EntryRef(nnrt_entry_host_layer15(), 0)
        else:
            made.decode = EntryRef(nnrt_entry_sessions_transformer(), 0)
        return made
    made.mamba_state = EntryRef(nnrt_entry_mamba_state(), 0)
    made.mamba_block = EntryRef(nnrt_entry_mamba_block(), 0)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        made.decode = EntryRef(nnrt_entry_mamba_decode(), 0)
    return made


def mamba_session_step_entry(kind: Int) raises -> EntryRef:
    """One token of a GPU column's resident Mamba session of block kind `kind` (0 Mamba1, 1 Mamba2, 2 Mamba3;
    mamba/native_decode_dispatch.mojo). Once per session open; the session holds it."""
    return EntryRef(nnrt_entry_mamba_decode_step(kind), 0)


def mamba_session_run_entry(kind: Int) raises -> EntryRef:
    """`mamba_session_step_entry` for N tokens in one call."""
    return EntryRef(nnrt_entry_mamba_decode_run(kind), 0)
