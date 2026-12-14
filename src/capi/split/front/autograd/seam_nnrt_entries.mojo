# SPDX-License-Identifier: Apache-2.0
"""autograd/seam_nnrt_entries.mojo IN A SPLIT BUILD (sub-lane split-stack-nn, round 3 untangle, 2026-12-08; staged over
it by tools/ops/capi_split.py, the front's "overlay"): the same names, each asking the neural stack unit
(capi/split/unit_nnrt.mojo answers SEAM_NNRT_ENTRY with the entry's code address) instead of naming the table, so a
family unit's route rows compile none of the stack's tables. Once per route (a state's construction) or function plan;
the unit is opened at its first use and kept (core/split_unit.mojo), and the plan then calls the entry through its
EntryRef as the single library does: nothing is added per call. Imports no stack module."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTIONS, SPLIT_SECTION
from core.split_unit_names import SPLIT_UNIT_NNRT
from core.seam_ids_nnrt import (
    SEAM_NNRT_ENTRY, NNRT_ENTRY_SEQ_MODEL, NNRT_ENTRY_XSEQ_GLUE, NNRT_ENTRY_XCNN, NNRT_ENTRY_MAMBA_STATE,
    NNRT_ENTRY_BYTE_LM_SESSIONS, NNRT_ENTRY_BYTE_LM_TRAINER, NNRT_ENTRY_BYTE_LM_GLUE, NNRT_ENTRY_TRAIN_PRIMITIVE,
    NNRT_ENTRY_OPTIMIZER, NNRT_ENTRY_NN2B_FN, NNRT_ENTRY_NN2B2_IMPORT, NNRT_ENTRY_HF_CATALOG,
    NNRT_ENTRY_SESSION_MEMBER, NNRT_ENTRY_NN1_GRADCHECK, NNRT_ENTRY_NN1_SEAL, NNRT_ENTRY_MODEL_VERIFY,
    NNRT_ENTRY_SEQ_MEMBER_STORE, NNRT_ENTRY_COUNT,
)


struct SplitNnrtEntries(Defaultable, Movable):
    """audit-round3 (2026-12-09; capi/split/front/x_decomp/seam_linalg.mojo SplitLinalgEntries' form): the neural
    stack unit's entry addresses per section (core/split_unit.mojo SPLIT_SECTION): `entries[section *
    NNRT_ENTRY_COUNT + which]`, 0 until the first answer (written with a release store, read with an acquire load;
    two first askers store the same address). A route row asking again (every construction of a neural state) is one
    acquire load, not a unit call with two request lists. The unit is never closed, so an address stays valid."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * NNRT_ENTRY_COUNT, fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitNnrtEntries, "MojolearnSplitNnrtEntriesV1", 1]


def _nnrt_entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (NNRT_ENTRY_*) of the stack unit on this library's column: its address from the unit at its first
    use on this section, kept in `SplitNnrtEntries` (afterwards one acquire load), as the thin C function type
    (core/split_unit.mojo `_entry_of`'s form)."""
    if which < 0 or which >= NNRT_ENTRY_COUNT:
        raise Error("RuntimeError: mojolearn core: no neural stack entry " + String(which))
    var slot = _ENTRIES.get_or_create_ptr()
    var at = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()) + (
        SPLIT_SECTION * NNRT_ENTRY_COUNT + which)
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](at))
    if address == 0:
        var addresses: List[Int] = [Int(UnsafePointer(to=address))]
        var ints: List[Int] = [which]
        _ = split_unit_seam(SPLIT_UNIT_NNRT, SEAM_NNRT_ENTRY, addresses, ints^)
        if address == 0:
            raise Error("RuntimeError: mojolearn core: the neural stack unit has no entry " + String(which))
        Atomic.store[ordering=Ordering.RELEASE](at, Int64(address))
    var word = address
    var entry = UnsafePointer(to=word).bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def nnrt_entry_seq_model() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_SEQ_MODEL)


def nnrt_entry_xseq_glue() raises -> NativeDescriptorCall:
    return _nnrt_entry(NNRT_ENTRY_XSEQ_GLUE)


def nnrt_entry_seq_member_store() raises -> NativeDescriptorCall:
    # a GPU column's x_sequence member device store (lane w75-seq-rows); the host column's unit refuses, its rows
    # never ask
    return _nnrt_entry(NNRT_ENTRY_SEQ_MEMBER_STORE)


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
