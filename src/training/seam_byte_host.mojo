# SPDX-License-Identifier: Apache-2.0
"""THE HOST BYTE-LM OPERATIONS' ENTRY (lane w57-trainer, 2026-12-13): what the LmByte member's LanguageModelInference
(training/byte_lm_member.mojo, kind 1, the CPU library only) needs of the host byte LM
(training/byte_lm_host_dispatch.mojo over byte_lm_host_execution.mojo, byte_lm_host.mojo and its kernels):

  byte_host_lists_entry()   `byte_host_lists_v1`: `byte_host_operation` over the caller's own request lists

In the single library it is the direct name, inlined (@always_inline). A split build stages
capi/split/front/training/seam_byte_host.mojo over this file: the same name, asking the neural stack unit
(capi/split/unit_nnrt.mojo, SEAM_NNRT_ENTRY) for the entry's address, so the lmbyte unit compiles none of the host
byte LM (hubs.tsv at 684438c419: `training/byte_lm_member.mojo:155 -> training/byte_lm_host_dispatch.mojo`, 59
(file, unit) pairs / 35,055 lines over the lmbyte and meta units; the stack unit already compiles the host execution
for its host trainer and session tables).

COST. Asked ONCE per inference state (its construction) and kept in the state. A public inference call (logits,
next_bytes, loss, loss_bits: each one whole forward of the model on the host) then makes one indirect call through the
kept entry where it made one direct call; the entry reads the call's two request lists in place, so no list is built
and nothing is copied for it. Nothing is asked per row, token or thread.
"""
from core.native_descriptor_abi import NativeDescriptorCall
# the seam words: imported here so a split build's stage (tools/ops/capi_split.py: the closure of the single forms)
# carries the module the split form and the stack unit read
from core.seam_ids_nnrt import SEAM_NNRT_ENTRY, NNRT_ENTRY_BYTE_LM_HOST_LISTS
from training.byte_lm_host_dispatch import byte_host_lists_v1


@always_inline
def byte_host_lists_entry() raises -> NativeDescriptorCall:
    """The host byte-LM operations' entry (one entry for both columns; only the CPU column's member asks)."""
    return byte_host_lists_v1
