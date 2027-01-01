# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""autograd/seam_nnrt_entries.mojo IN A SPLIT BUILD (sub-lane split-stack-nn, round 3 untangle, 2026-12-08; staged over
it by tools/ops/capi_split.py, the front's "overlay"): the same names, each asking the neural stack unit that holds the
entry (it answers SEAM_NNRT_ENTRY with the entry's code address) instead of naming the table, so a family unit's route
rows compile none of the stack's tables. Once per route (a state's construction) or function plan; the unit is opened at
its first use and kept (core/split_unit.mojo), and the plan then calls the entry through its EntryRef as the single
library does: nothing is added per call. Imports no stack module.

WHICH UNIT (the neural runtime's cuts of 2026-12-15 and 2026-12-28: capi/split/unit_nnrt.mojo THE NEURAL STACK UNITS).
Each getter below names the unit that holds its entry, and only that unit answers it (the others refuse in words):
  nnseq    (capi/split/unit_nnseq.mojo)     the model table's whole-model group (a Sequential's engine), the member
                                            device store
  nnfits   (capi/split/unit_nnfits.mojo)    the model table's fits group (lane w981, 2026-12-28: the MLP, RNN and CNN
                                            fits and their consumed outputs)
  nnops    (capi/split/unit_nnops.mojo)     the model table's layer operations (lane w981)
  nnkern   (capi/split/unit_nnkern.mojo)    the x_sequence glue, x_cnn and mamba state tables
  nntrain  (capi/split/unit_nntrain.mojo)   the byte-LM sessions, trainer and glue, the training primitives, the
                                            optimizers, the nn2b function table
  nnrt     (capi/split/unit_nnrt.mojo)      the session member entry, gradcheck, seal
  nnprogram, nnprogfit, nnowned             the session member's parts (audit w981a: autograd/session_parts.mojo): a
                                            Program's methods, its fits (with them the function table of PINN,
                                            DeepONet and PINO, which train by the same loop), the owned programs
  nnblocks (capi/split/unit_nnblocks.mojo)  the block layers' tables a neural block and a CausalLM hold (audit w981a:
                                            mamba/nn_block_entries.mojo)
  nnimport (capi/split/unit_nnimport.mojo)  the nn2b2 import, the HF catalog verification and model_verify tables
                                            (lane w981: cut out of nnrt)
(the byte-LM schedule entries are asked by training/seam_byte_schedule.mojo's split form, of the nntrain unit)."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTIONS, SPLIT_SECTION
from core.split_unit_names import SPLIT_UNIT_NNRT, SPLIT_UNIT_NNSEQ, SPLIT_UNIT_NNKERN, SPLIT_UNIT_NNTRAIN
from core.split_unit_names import SPLIT_UNIT_NNFITS, SPLIT_UNIT_NNOPS, SPLIT_UNIT_NNIMPORT  # lane w981
from core.split_unit_names import SPLIT_UNIT_NNPROGRAM, SPLIT_UNIT_NNPROGFIT, SPLIT_UNIT_NNOWNED  # audit w981a
from core.seam_ids_nnrt import NNRT_ENTRY_SEQ_FITS, NNRT_ENTRY_SEQ_OPS  # lane w981
from core.seam_ids_nnrt import NNRT_ENTRY_SESSION_PROGRAM, NNRT_ENTRY_SESSION_FIT, NNRT_ENTRY_SESSION_OWNED
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit_names import SPLIT_UNIT_NNBLOCKS
from core.seam_ids_nnrt import (
    NNRT_ENTRY_MAMBA_BLOCK, NNRT_ENTRY_TRANSFORMER_BLOCK, NNRT_ENTRY_HOST_LAYER15, NNRT_ENTRY_HOST_PRIMITIVE,
    NNRT_ENTRY_SESSIONS_TRANSFORMER, NNRT_ENTRY_SESSIONS_MAMBA, NNRT_ENTRY_MAMBA_DECODE,
    NNRT_ENTRY_MAMBA_DECODE_STEP, NNRT_ENTRY_MAMBA_DECODE_RUN,
)
from core.seam_ids_nnrt import (
    SEAM_NNRT_ENTRY, NNRT_ENTRY_SEQ_MODEL, NNRT_ENTRY_XSEQ_GLUE, NNRT_ENTRY_XCNN, NNRT_ENTRY_MAMBA_STATE,
    NNRT_ENTRY_BYTE_LM_SESSIONS, NNRT_ENTRY_BYTE_LM_TRAINER, NNRT_ENTRY_BYTE_LM_GLUE, NNRT_ENTRY_TRAIN_PRIMITIVE,
    NNRT_ENTRY_OPTIMIZER, NNRT_ENTRY_NN2B_FN, NNRT_ENTRY_NN2B2_IMPORT, NNRT_ENTRY_HF_CATALOG,
    NNRT_ENTRY_SESSION_MEMBER, NNRT_ENTRY_NN1_GRADCHECK, NNRT_ENTRY_NN1_SEAL, NNRT_ENTRY_MODEL_VERIFY,
    NNRT_ENTRY_SEQ_MEMBER_STORE, NNRT_ENTRY_NETWORK_FN, NNRT_ENTRY_COUNT,
)


struct SplitNnrtEntries(Defaultable, Movable):
    """audit-round3 (2026-12-09; capi/split/front/x_decomp/seam_linalg.mojo SplitLinalgEntries' form): the neural
    stack units' entry addresses per section (core/split_unit.mojo SPLIT_SECTION): `entries[section *
    NNRT_ENTRY_COUNT + which]`, 0 until the first answer (written with a release store, read with an acquire load;
    two first askers store the same address). Each entry word is held by one unit only, so one table serves every
    stack unit. A route row asking again (every construction of a neural state) is one acquire load, not a unit call with
    two request lists. A unit is never closed, so an address stays valid."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * NNRT_ENTRY_COUNT, fill=Int64(0))


# V4 (lane S7): the list's length is NNRT_ENTRY_COUNT's, which grew from 37 to 38 (V3, lane w1083: from 30 to 37). The
# slot is found by its name by every library of the process, so an older library's shorter list must never be the one
# read here
comptime _ENTRIES = SharedSlot[SplitNnrtEntries, "MojolearnSplitNnrtEntriesV4", 4]


def _nnrt_entry(unit: Int, which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (NNRT_ENTRY_*) of the stack unit `unit` (SPLIT_UNIT_*: the one that holds it, named by each
    getter below) on this library's column: its address from the unit at its first use on this section, kept in
    `SplitNnrtEntries` (afterwards one acquire load), as the thin C function type (core/split_unit.mojo `_entry_of`'s
    form)."""
    if which < 0 or which >= NNRT_ENTRY_COUNT:
        raise Error("RuntimeError: mojolearn core: no neural stack entry " + String(which))
    var slot = _ENTRIES.get_or_create_ptr()
    var at = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()).unsafe_offset(
        SPLIT_SECTION * NNRT_ENTRY_COUNT + which)
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](at))
    if address == 0:
        var addresses: List[Int] = [Int(Pointer(to=address))]
        var ints: List[Int] = [which]
        _ = split_unit_seam(unit, SEAM_NNRT_ENTRY, addresses, ints^)
        if address == 0:
            raise Error("RuntimeError: mojolearn core: the neural stack unit has no entry " + String(which))
        Atomic.store[ordering=Ordering.RELEASE](at, Int64(address))
    var word = address
    var entry = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def nnrt_entry_seq_model() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNSEQ, NNRT_ENTRY_SEQ_MODEL)


def nnrt_entry_seq_fits() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNFITS, NNRT_ENTRY_SEQ_FITS)


def nnrt_entry_seq_ops() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNOPS, NNRT_ENTRY_SEQ_OPS)


def nnrt_entry_xseq_glue() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNKERN, NNRT_ENTRY_XSEQ_GLUE)


def nnrt_entry_seq_member_store() raises -> NativeDescriptorCall:
    # a GPU column's x_sequence member device store (lane w75-seq-rows); the host column's unit refuses, its rows
    # never ask
    return _nnrt_entry(SPLIT_UNIT_NNSEQ, NNRT_ENTRY_SEQ_MEMBER_STORE)


def nnrt_entry_xcnn() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNKERN, NNRT_ENTRY_XCNN)


def nnrt_entry_mamba_state() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNKERN, NNRT_ENTRY_MAMBA_STATE)


def nnrt_entry_byte_lm_sessions() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNTRAIN, NNRT_ENTRY_BYTE_LM_SESSIONS)


def nnrt_entry_byte_lm_trainer() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNTRAIN, NNRT_ENTRY_BYTE_LM_TRAINER)


def nnrt_entry_byte_lm_glue() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNTRAIN, NNRT_ENTRY_BYTE_LM_GLUE)


def nnrt_entry_train_primitive() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNTRAIN, NNRT_ENTRY_TRAIN_PRIMITIVE)


def nnrt_entry_optimizer() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNTRAIN, NNRT_ENTRY_OPTIMIZER)


def nnrt_entry_nn2b_fn() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNTRAIN, NNRT_ENTRY_NN2B_FN)


def nnrt_entry_nn2b2_import() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNIMPORT, NNRT_ENTRY_NN2B2_IMPORT)


def nnrt_entry_hf_catalog() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNIMPORT, NNRT_ENTRY_HF_CATALOG)


def nnrt_entry_session_member() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNRT, NNRT_ENTRY_SESSION_MEMBER)


def nnrt_entry_session_program() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNPROGRAM, NNRT_ENTRY_SESSION_PROGRAM)


def nnrt_entry_session_fit() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNPROGFIT, NNRT_ENTRY_SESSION_FIT)


def nnrt_entry_session_owned() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNOWNED, NNRT_ENTRY_SESSION_OWNED)


def nnrt_entry_mamba_block() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNBLOCKS, NNRT_ENTRY_MAMBA_BLOCK)


def nnrt_entry_transformer_block() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNBLOCKS, NNRT_ENTRY_TRANSFORMER_BLOCK)


def nnrt_entry_host_layer15() raises -> NativeDescriptorCall:
    # the host column's; a GPU column's unit refuses, its blocks never ask
    return _nnrt_entry(SPLIT_UNIT_NNBLOCKS, NNRT_ENTRY_HOST_LAYER15)


def nnrt_entry_lm_primitive() raises -> NativeDescriptorCall:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return _nnrt_entry(SPLIT_UNIT_NNBLOCKS, NNRT_ENTRY_HOST_PRIMITIVE)
    else:
        return _nnrt_entry(SPLIT_UNIT_NNTRAIN, NNRT_ENTRY_TRAIN_PRIMITIVE)


def nnrt_entry_sessions_transformer() raises -> NativeDescriptorCall:
    # a GPU column's; the host column's unit refuses, its blocks and models never ask
    return _nnrt_entry(SPLIT_UNIT_NNBLOCKS, NNRT_ENTRY_SESSIONS_TRANSFORMER)


def nnrt_entry_sessions_mamba() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNBLOCKS, NNRT_ENTRY_SESSIONS_MAMBA)


def nnrt_entry_mamba_decode() raises -> NativeDescriptorCall:
    # a GPU column's (lane w1083); the host column's unit refuses, its blocks never ask
    return _nnrt_entry(SPLIT_UNIT_NNBLOCKS, NNRT_ENTRY_MAMBA_DECODE)


def nnrt_entry_mamba_decode_step(kind: Int) raises -> NativeDescriptorCall:
    # a GPU column's (audit w1083a), once per Mamba session open, as the one below
    return _nnrt_entry(SPLIT_UNIT_NNBLOCKS, NNRT_ENTRY_MAMBA_DECODE_STEP + kind)


def nnrt_entry_mamba_decode_run(kind: Int) raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNBLOCKS, NNRT_ENTRY_MAMBA_DECODE_RUN + kind)


def nnrt_entry_nn1_gradcheck() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNRT, NNRT_ENTRY_NN1_GRADCHECK)


def nnrt_entry_nn1_seal() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNRT, NNRT_ENTRY_NN1_SEAL)


def nnrt_entry_network_fn() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNPROGFIT, NNRT_ENTRY_NETWORK_FN)


def nnrt_entry_model_verify() raises -> NativeDescriptorCall:
    return _nnrt_entry(SPLIT_UNIT_NNIMPORT, NNRT_ENTRY_MODEL_VERIFY)
