# SPDX-License-Identifier: Apache-2.0
"""autograd/seam_nnrt_entries.mojo IN A SPLIT BUILD (sub-lane split-stack-nn, round 3 untangle, 2026-12-08; staged over
it by tools/ops/capi_split.py, the front's "overlay"): the same names, each asking the neural stack unit
(capi/split/unit_nnrt.mojo answers SEAM_NNRT_ENTRY with the entry's code address) instead of naming the table, so a
family unit's route rows compile none of the stack's tables. Once per route (a state's construction) or function plan;
the unit is opened at its first use and kept (core/split_unit.mojo), and the plan then calls the entry through its
EntryRef as the single library does: nothing is added per call. Imports no stack module."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.split_unit import split_unit_seam
from core.split_unit_map import SPLIT_UNIT_NNRT
from autograd.seam_nnrt_ids import (
    SEAM_NNRT_ENTRY, NNRT_ENTRY_SEQ_MODEL, NNRT_ENTRY_XSEQ_GLUE, NNRT_ENTRY_XCNN, NNRT_ENTRY_MAMBA_STATE,
    NNRT_ENTRY_BYTE_LM_SESSIONS, NNRT_ENTRY_BYTE_LM_TRAINER, NNRT_ENTRY_BYTE_LM_GLUE, NNRT_ENTRY_TRAIN_PRIMITIVE,
    NNRT_ENTRY_OPTIMIZER, NNRT_ENTRY_NN2B_FN, NNRT_ENTRY_NN2B2_IMPORT, NNRT_ENTRY_HF_CATALOG,
    NNRT_ENTRY_SESSION_MEMBER, NNRT_ENTRY_NN1_GRADCHECK, NNRT_ENTRY_NN1_SEAL, NNRT_ENTRY_MODEL_VERIFY,
)


def _nnrt_entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (NNRT_ENTRY_*) of the stack unit on this library's column: its address from the unit, as the
    thin C function type (core/split_unit.mojo `_entry_of`'s form)."""
    var address = 0
    var addresses: List[Int] = [Int(UnsafePointer(to=address))]
    var ints: List[Int] = [which]
    _ = split_unit_seam(SPLIT_UNIT_NNRT, SEAM_NNRT_ENTRY, addresses, ints^)
    if address == 0:
        raise Error("RuntimeError: mojolearn core: the neural stack unit has no entry " + String(which))
    var word = address
    var entry = UnsafePointer(to=word).bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def nnrt_entry_seq_model() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_SEQ_MODEL)


def nnrt_entry_xseq_glue() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_XSEQ_GLUE)


def nnrt_entry_xcnn() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_XCNN)


def nnrt_entry_mamba_state() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_MAMBA_STATE)


def nnrt_entry_byte_lm_sessions() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_BYTE_LM_SESSIONS)


def nnrt_entry_byte_lm_trainer() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_BYTE_LM_TRAINER)


def nnrt_entry_byte_lm_glue() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_BYTE_LM_GLUE)


def nnrt_entry_train_primitive() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_TRAIN_PRIMITIVE)


def nnrt_entry_optimizer() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_OPTIMIZER)


def nnrt_entry_nn2b_fn() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_NN2B_FN)


def nnrt_entry_nn2b2_import() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_NN2B2_IMPORT)


def nnrt_entry_hf_catalog() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_HF_CATALOG)


def nnrt_entry_session_member() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_SESSION_MEMBER)


def nnrt_entry_nn1_gradcheck() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_NN1_GRADCHECK)


def nnrt_entry_nn1_seal() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_NN1_SEAL)


def nnrt_entry_model_verify() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_MODEL_VERIFY)
