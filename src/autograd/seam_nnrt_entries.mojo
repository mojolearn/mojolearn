# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NN STACK'S ROUTE ENTRIES (sub-lane split-stack-nn, round 3 untangle, 2026-12-08): the kernel tables, function
tables and member entry of the neural stack that a family's route row puts into its plan (core/member_route_rows_*.mojo,
core/function_rows_*.mojo, tsa/forecast_x_rows.mojo). In the single library each is the direct name, inlined
(@always_inline: the same function pointer the row named before, no call added). A split build stages
capi/split/front/autograd/seam_nnrt_entries.mojo over this file: the same names, each asking the neural stack unit that
holds the entry (capi/split/unit_nnrt.mojo THE NEURAL STACK UNITS: the split form names which; SEAM_NNRT_ENTRY) for the entry's address, so a family unit compiles none of these tables.

COST: once per route (a state's construction) or per function plan (once per function per process). Every later call
of the member or function goes through the plan's EntryRef exactly as before: one indirect call, nothing added.
Each getter picks the library's column at compile time (`comptime if MEMBER_ROUTE_COLUMN_HOST`), as the rows did.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
# the seam words: imported here so a split build's stage (tools/ops/capi_split.py: the closure of the single forms)
# carries the module the split form and the stack unit read
from core.seam_ids_nnrt import SEAM_NNRT_ENTRY, NNRT_ENTRY_COUNT
from sequence.model_host_dispatch import model_native_v1 as _seq_model_host_v1
from sequence.model_device_dispatch import model_native_v1 as _seq_model_device_v1
# lane w981: the table's fits and its layer operations, each a plain entry of its own file (audit w981a)
from sequence.fits_host_dispatch import fits_native_v1 as _seq_fits_host_v1
from sequence.fits_device_dispatch import fits_native_v1 as _seq_fits_device_v1
from sequence.layer_ops_host_dispatch import layer_ops_native_v1 as _seq_ops_host_v1
from sequence.layer_ops_device_dispatch import layer_ops_native_v1 as _seq_ops_device_v1
from sequence.xseq_glue_host import x_sequence_glue_host_v1
from sequence.xseq_glue_device import x_sequence_glue_device_v1
from x_cnn.host.entry_runs_host import x_cnn_host_entry_v1
from x_cnn.entry_runs import x_cnn_entry_v1
from mamba.host.native_block_dispatch import mamba_host_state_v1
from mamba.native_state_dispatch import mamba_state_v1
from training.byte_lm_host_session_entry import byte_lm_host_sessions_v1
from training.byte_lm_host_trainer_dispatch import host_trainer_native_v1
from training.byte_lm_host_glue_entry import byte_lm_host_glue_v1
from training.byte_lm_session_entry import byte_lm_sessions_v1
from training.byte_lm_native_dispatch import byte_lm_native_v1
from training.byte_lm_glue_entry import byte_lm_glue_v1
from training.host.native_primitive_dispatch import host_primitive_v1
from training.native_primitive_dispatch import native_primitive_v1
from training.host.optimizer_native import optimizer_host_v1
from training.optimizer_native_gpu import optimizer_gpu_v1
from training.fn_entry_nn2b import nn2b_fn_entry_v1
from autograd.import_entry_nn2b2 import nn2b2_import_entry_v1
from autograd.hf_catalog_verify import hf_catalog_verify_v1
from autograd.session_member import session_member_v2, nn1_gradcheck_entry_v1, nn1_seal_entry_v1
# the session member's parts (audit w981a; autograd/session_parts.mojo)
from autograd.session_program_member import session_program_v1
from autograd.session_fit_member import session_fit_v1
from autograd.session_owned_member import session_owned_v1
from autograd.model_verify_entry import model_verify_fn_entry_v1
# the x_sequence member device store (lane w75-seq-rows): a GPU column's MLP / Sequence / CNN route `fifth`
from sequence.seq_member_store import seq_member_store_v1


@always_inline
def nnrt_entry_seq_model() raises -> NativeDescriptorCall:
    """The sequence model table of the column, its whole-model group (`model_native_v1`: a Sequential's engine;
    sequence/neural_model_ops.mojo THE TABLE'S THREE GROUPS)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return _seq_model_host_v1
    else:
        return _seq_model_device_v1


@always_inline
def nnrt_entry_seq_fits() raises -> NativeDescriptorCall:
    """The sequence model table of the column, its fits group (`fits_native_v1`: the MLP, RNN and CNN fits and
    predicts and their consumed outputs; lane w981)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return _seq_fits_host_v1
    else:
        return _seq_fits_device_v1


@always_inline
def nnrt_entry_seq_ops() raises -> NativeDescriptorCall:
    """The sequence model table of the column, its layer operations (`layer_ops_native_v1`: LayerNorm, the MoE block,
    the class-code cross entropy; lane w981)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return _seq_ops_host_v1
    else:
        return _seq_ops_device_v1


@always_inline
def nnrt_entry_xseq_glue() raises -> NativeDescriptorCall:
    """The x_sequence glue table of the column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return x_sequence_glue_host_v1
    else:
        return x_sequence_glue_device_v1


@always_inline
def nnrt_entry_seq_member_store() raises -> NativeDescriptorCall:
    """The x_sequence member device store of a GPU column (sequence/seq_member_store.mojo `seq_member_store_v1`,
    lane w75-seq-rows): the `fifth` slot of the MLP / Sequence / CNN route rows. The host column has no store (its
    rows never ask): named only in a GPU build, so the CPU column elaborates no device store."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: the CPU column has no x_sequence member device store")
    else:
        return seq_member_store_v1


@always_inline
def nnrt_entry_xcnn() raises -> NativeDescriptorCall:
    """The x_cnn table of the column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return x_cnn_host_entry_v1
    else:
        return x_cnn_entry_v1


@always_inline
def nnrt_entry_mamba_state() raises -> NativeDescriptorCall:
    """The Mamba state table of the column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return mamba_host_state_v1
    else:
        return mamba_state_v1


@always_inline
def nnrt_entry_byte_lm_sessions() raises -> NativeDescriptorCall:
    """The byte-LM sessions table of the column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return byte_lm_host_sessions_v1
    else:
        return byte_lm_sessions_v1


@always_inline
def nnrt_entry_byte_lm_trainer() raises -> NativeDescriptorCall:
    """The byte-LM trainer table of the column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return host_trainer_native_v1
    else:
        return byte_lm_native_v1


@always_inline
def nnrt_entry_byte_lm_glue() raises -> NativeDescriptorCall:
    """The byte-LM glue table of the column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return byte_lm_host_glue_v1
    else:
        return byte_lm_glue_v1


@always_inline
def nnrt_entry_train_primitive() raises -> NativeDescriptorCall:
    """The neural primitive table of the column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return host_primitive_v1
    else:
        return native_primitive_v1


@always_inline
def nnrt_entry_optimizer() raises -> NativeDescriptorCall:
    """The optimizer native table of the column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return optimizer_host_v1
    else:
        return optimizer_gpu_v1


@always_inline
def nnrt_entry_nn2b_fn() raises -> NativeDescriptorCall:
    """The training functions' table (`mojolearn.training.functions.v1`; one entry for both columns)."""
    return nn2b_fn_entry_v1


@always_inline
def nnrt_entry_nn2b2_import() raises -> NativeDescriptorCall:
    """The import functions' table (`mojolearn.nn.import.v1`; one entry for both columns)."""
    return nn2b2_import_entry_v1


@always_inline
def nnrt_entry_hf_catalog() raises -> NativeDescriptorCall:
    """The model catalog verification table (`mojolearn.models.catalog.v1`; one entry for both columns)."""
    return hf_catalog_verify_v1


@always_inline
def nnrt_entry_session_member() raises -> NativeDescriptorCall:
    """NnSession's member entry (the program runtime's own face)."""
    return session_member_v2


@always_inline
def nnrt_entry_session_program() raises -> NativeDescriptorCall:
    """NnSession's Program methods (autograd/session_parts.mojo THE CALL OF A PART; one entry for both columns)."""
    return session_program_v1


@always_inline
def nnrt_entry_session_fit() raises -> NativeDescriptorCall:
    """NnSession's Program fits (one entry for both columns)."""
    return session_fit_v1


@always_inline
def nnrt_entry_session_owned() raises -> NativeDescriptorCall:
    """NnSession's DistributedProgram and PartitionedProgram (one entry for both columns)."""
    return session_owned_v1


@always_inline
def nnrt_entry_nn1_gradcheck() raises -> NativeDescriptorCall:
    """The `ops.gradcheck` function table."""
    return nn1_gradcheck_entry_v1


@always_inline
def nnrt_entry_nn1_seal() raises -> NativeDescriptorCall:
    """The `ops.BatchSource.seal` function table."""
    return nn1_seal_entry_v1


@always_inline
def nnrt_entry_model_verify() raises -> NativeDescriptorCall:
    """The verify_model function table (`mojolearn.model_verify.v1`; one entry for both columns)."""
    return model_verify_fn_entry_v1
