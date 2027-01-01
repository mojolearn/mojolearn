# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SCVI AS A MEMBER OF THE C LIBRARY (family 69 NN_SCVI, kind 0; lane nn-scvi, 2026-12-07; docs/plans/
C_LIBRARY_NN_SURFACE.md 2.2 row SCVI, 8, 12). One entry, `scvi_member_v2`, named directly by the route row
core/member_route_rows_nnscvi.mojo; the schema is core/schema/nn_scvi.json.

ONE BODY. The training and every inference method run autograd/scvi_model.mojo `scvi_fit` / `scvi_infer` (the
captured programs trained by Program.fit's extras: the KL warm-up, the validation ELBO, early stopping) on this
library's executor, the bodies the Python door runs (bindings/scvi_pyapi_door.mojo `scvi_call_py`); the door's
UNPACK and PACK (its admission of X, the codes, every method keyword, in its order and words, and the fitted state's
writing) are MOVED here over typed values (file:line beside each). So a C call and a Python call of the same model on
the same column give the same bits; nothing here changes a kernel.

THE COLUMN (core/member_route_rule.mojo MEMBER_ROUTE_COLUMN_HOST): the CPU library runs on `HostExec`, a GPU library
on `DeviceExec` (the pair of the Python images' `scvi_call` entries, bindings/_mojolearn_x_sequence{,_host}.mojo);
only the column's pair is instantiated (`comptime if`): the CPU library compiles no device call. The GPU path stays
GPU only: X, the codes and the parameters are uploaded once per call, the whole fit runs as the session's programs,
the curves and the trained vector are read once at its end (scvi_fit's own rule).

NEW WORDS (autograd/scvi_schema.mojo): the 31 settings in words 1 .. 31 and word 32, the byte count of a model file's
path (SCVI.load: the path's bytes follow; NEW reads the file, autograd/scvi_archive.mojo). The settings are checked
by the schema at FIT (stage "fit", the door's timing: it read them at every call); a loaded file's by the door's own
checks at NEW (its set_state's).

THE METHODS
  fit(X, batch=None, labels=None)                    MEMBER_OP_FIT; X `call.x` as given (MEMBER_X_AS_GIVEN: any
                                                     integer or float dtype, uploaded by the session's cast, as the
                                                     door hands the array; a sparse X the C library's descriptor,
                                                     admitted by core/member_csr_input.mojo `member_csr_admit`: CSR,
                                                     CSC or COO, made CSR once by the core's one sparse admission);
                                                     batch, labels the fit's array block (grammar C54)
  fit_transform(X, batch=None, labels=None)          MEMBER_OP_FIT with fit_output TRANSFORM: fit, then
                                                     get_latent_representation's defaults into `call.dst` (n x n_latent)
  the queries (grammar C59 admit methods, MEMBER_OP_TRANSFORM, `call.block` = the door's op code, the reader's
  FINALS in `call.values`, the arrays in the array block, the outputs a RESULT field or `call.value`):
    1 get_latent_representation  arrays X, batch; values indices, give_mean, mc_samples, batch_size, return_dist,
                                 dataloader -> RESULT "latent" (n, n_latent), or "mean" and "variance" with return_dist
    2 get_normalized_expression  arrays X, batch, labels, gene_list; values indices, transform_batch, library_size,
                                 n_samples, n_samples_overall, weights, batch_size, return_mean, return_numpy, silent,
                                 dataloader -> RESULT "expression" (n, genes) or (n_samples, n, genes)
    3 posterior_predictive_sample  arrays X, batch, labels, gene_list; values indices, n_samples, batch_size,
                                 dataloader -> RESULT "samples" (n, genes) or (n, genes, n_samples)
    4 get_elbo                   arrays X, batch, labels; values indices, batch_size, return_mean, dataloader ->
                                 `call.value` (the mean) or RESULT "elbo" (n,)
    5 get_reconstruction_error   as get_elbo -> RESULT "reconstruction_loss" (the mean, float64 rank 0, or (n,)):
                                 the door's dict {'reconstruction_loss': value}
    7 get_marginal_ll            arrays X, batch, labels; values indices, n_mc_samples, batch_size, return_mean,
                                 n_mc_samples_per_pass, dataloader -> `call.value` or RESULT "marginal_ll" (n,)
    8 get_state                  -> RESULT params, n_genes, n_batch, n_labels, n_epochs, loss_curve,
                                 validation_curve (absent when the model has none); the constructor's settings are the
                                 state's own parameters (mojolearn_estimator_get_params)
    9 set_state                  arrays params, loss_curve, validation_curve (optional); values n_genes, n_batch,
                                 n_labels, n_epochs
   10 save                       values dir_path, prefix, overwrite, save_anndata: `<dir_path>/<prefix>model.npz`
  The batch and label codes are integer arrays (MEMBER_I32 / _I64 / _I8 / _U8 / _U32); gene_list is an integer array
  of positions or a MEMBER_U8 boolean mask of n_genes (C has one byte type: U8 is the mask, as NumPy's bool).

EXPORT / IMPORT BLOCKS: SCALARS float64 [n_genes, n_batch, n_labels, n_epochs, n_features_in]; FAMILY params_ (1 x
P float32); FAMILY+1 loss_curve_ (1 x epochs); FAMILY+2 validation_curve_ (1 x epochs; MEMBER_NONE without one).
IMPORT (mojolearn_model_load of a "mojolearn-scvi-1" file, autograd/scvi_archive.mojo): the same blocks, the
completing import checks the parameter count against the settings.

THE STORE: `MojolearnScviMemberStoreV1` (fixed chunks; the lock covers mint, free and lookup only). SECOND BINARY:
compiled into the C library only; the Python images keep no SCVI state of their own (the door writes the estimator's
instance dictionary), so nothing is shared by name. The executors' device context is the sequence family's shared one
(DeviceExec(), as the door makes it).

CARE (one row per entry point in the lane's RESULT): every call pays what the door's call paid or less: no Python
object, no `numpy.empty` (the RESULT fields are allocated once and written by the kernel in place, never zeroed), the
trained vector taken from scvi_fit by swap (the door copied it into a new array), the settings read from the state's
words (the door read 31 instance-dictionary entries per call). The one cost the C form adds: a RESULT is copied once
into the caller's buffer by mojolearn_result_get (the RESULT protocol), and return_dist's variance half is copied
once into its own field. Nothing here runs per row, batch, epoch or sample.

SERIAL BY NATURE: the store's bookkeeping and one call's admission; the work is the session's programs.
"""
from std.sys.info import size_of
from std.memory import unsafe_memcpy
from std.os.path import isfile, isdir
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_HOME_HOST, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_TRANSFORM, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_TEST_ROWS, MEMBER_IGNORES_Y, MEMBER_GIL_FREE, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, MEMBER_IMPORT_DONE, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_I8, MEMBER_U32, MEMBER_NONE, MEMBER_DTYPE_MASK,
)
from core.abi.abi_given import MEMBER_X_AS_GIVEN
from core.member_csr_input import MemberCsr, member_csr_given, member_csr_admit, MEMBER_SPARSE_CSR
from core.csr_structure_check import csr_structure_code_of, csr_structure_words, CSR_STRUCTURE_OK
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
)
from core.host_parallel import host_parallelize
from core.member_lent import lent_len, lent_f64_ptr
from core.result_array import ResultArray
from core.splitmix64 import GOLDEN64, splitmix64_next
from core.cast_in import CastIn, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED, CAST_KIND_FLOAT
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.cluster_member_words import member_words_take_text
from tokenizer.lm_corpus_files_run import corpus_run_read, corpus_run_write_bytes, corpus_run_mkdirs
# sub-lane split-stack-nn (round 3 untangle): the typed values from the leaf core/scvi_types.mojo, the whole fit
# and the whole inference through the stack's seam (autograd/seam_nnrt_scvi.mojo: the direct call in the single
# library, the stack unit in a split build); this member compiles no tape, session or executor
from core.scvi_types import (
    ScviConfig, ScviFitOptions, ScviInferOptions, ScviFitResult, ScviCounts, scvi_param_count,
    scvi_infer_width, SCVI_LATENT, SCVI_NORMALIZED, SCVI_PREDICTIVE, SCVI_ELBO, SCVI_RECONSTRUCTION, SCVI_MARGINAL_LL,
)
from autograd.seam_nnrt_scvi import seam_scvi_fit, seam_scvi_infer
from scvi.scvi_schema import (
    SCVI_WORDS, SCVI_SETTING_WORDS, SCVI_W_HIDDEN, SCVI_W_LATENT, SCVI_W_LAYERS, SCVI_W_DROPOUT, SCVI_W_DISPERSION,
    SCVI_W_LIKELIHOOD, SCVI_W_LATENT_DIST, SCVI_W_OBSERVED_LIB, SCVI_W_ENCODE_COV, SCVI_W_DEEP_INJECT,
    SCVI_W_BATCH_NORM, SCVI_W_LAYER_NORM, SCVI_W_MAX_EPOCHS, SCVI_W_BATCH_SIZE, SCVI_W_TRAIN_SIZE,
    SCVI_W_VALIDATION_SIZE, SCVI_W_SHUFFLE, SCVI_W_EARLY, SCVI_W_PATIENCE, SCVI_W_MIN_DELTA, SCVI_W_CHECK_VAL,
    SCVI_W_LR, SCVI_W_WEIGHT_DECAY, SCVI_W_EPS, SCVI_W_KL_EPOCHS, SCVI_W_KL_STEPS, SCVI_W_MAX_KL, SCVI_W_MIN_KL,
    SCVI_W_WARM, SCVI_W_SEED_LO, SCVI_W_SEED_HI, SCVI_W_SOURCE, scvi_member_config, scvi_member_fit_options,
    scvi_value_int, scvi_value_opt_int,
    scvi_value_float, scvi_value_truthy, scvi_model_path,
)
from scvi.scvi_cells import ScviCells
from scvi.scvi_archive import ScviSaved, scvi_file_bytes, scvi_file_read, scvi_settings_named

comptime SCVI_KIND = 0
#: The query codes (the door's op codes, bindings/scvi_pyapi_door.mojo:11-15; core/schema/nn_scvi.json "query").
comptime SCVI_Q_LATENT = 1
comptime SCVI_Q_NORMALIZED = 2
comptime SCVI_Q_PREDICTIVE = 3
comptime SCVI_Q_ELBO = 4
comptime SCVI_Q_RECONSTRUCTION = 5
comptime SCVI_Q_MARGINAL_LL = 7
comptime SCVI_Q_GET_STATE = 8
comptime SCVI_Q_SET_STATE = 9
comptime SCVI_Q_SAVE = 10
#: get_latent_representation's mc_samples default, fit_transform's latent (the door's SCVI_MC_SAMPLES :46)
comptime SCVI_MC_SAMPLES = 5000
#: batch_size None (the door's `_opt_int(args[8], "batch_size", 1, 1024)`)
comptime SCVI_CHUNK_DEFAULT = 1024
comptime _BLOCK_PARAMS = MEMBER_BLOCK_FAMILY
comptime _BLOCK_LOSS = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_VALIDATION = MEMBER_BLOCK_FAMILY + 2
comptime _BLOCKS = 4
comptime _SCALARS = 5
comptime _CHUNK = 256
#: MOJOLEARN_DTYPE_F16 (capi/mojolearn_core.h:408; core/member_abi.mojo names no constant for it)
comptime _MEMBER_F16 = 6
comptime _INDEX_SPAN = 16777216
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _INTP = MutPointer[Int, MutUntrackedOrigin]
comptime _NOT_FITTED = "NotFittedError: this SCVI instance is not fitted yet; call fit first"


struct ScviMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var words: List[Float64]
    var fitted: Bool
    var params: List[Float32]
    var genes: Int
    var batches: Int
    var labels: Int
    var epochs: Int
    var loss: List[Float32]
    var validation: List[Float32]
    var has_validation: Bool
    var scalars: List[Float64]
    # the IMPORT's staging (mojolearn_model_load): the counts block seen
    var imported_scalars: Bool
    # leftovers3 (nn-scvi D3): the device the constructor was given ("" None), written into the model file as Python's
    var device: String

    def __init__(out self):
        self.words = List[Float64]()
        self.fitted = False
        self.params = List[Float32]()
        self.genes = 0
        self.batches = 1
        self.labels = 1
        self.epochs = 0
        self.loss = List[Float32]()
        self.validation = List[Float32]()
        self.has_validation = False
        self.scalars = List[Float64]()
        self.imported_scalars = False
        self.device = String("")


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# ScviMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's state is freed after the unlock). V3: the store became MemberStoreTable[ScviMemberSlot] (generation / live
# moved from the slot to the store's cell); name and version moved together. V2 (leftovers3): ScviMemberSlot.device.
comptime _STORE = MemberStore[ScviMemberSlot, "MojolearnScviMemberStoreV3", 3, "SCVI", _CHUNK, _INDEX_SPAN]
comptime _SlotP = MutPointer[ScviMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var slot_value: ScviMemberSlot) raises -> Int:
    """A new handle holding the state the caller built (outside the store's lock)."""
    return _STORE.mint(slot_value^)


# ---------------------------------------------------------------------------------------------------------------
# the fitted counts (the settings -> descriptors are autograd/scvi_schema.mojo `scvi_member_config` /
# `scvi_member_fit_options`: a light module the native check reads without a model or an executor)


def _scalars_of(slot: _SlotP):
    slot[].scalars = [Float64(slot[].genes), Float64(slot[].batches), Float64(slot[].labels), Float64(slot[].epochs),
                      Float64(slot[].genes)]


# ---------------------------------------------------------------------------------------------------------------
# the column's runs (module note THE COLUMN)


# `_fit_run` / `_infer_run` moved unchanged to autograd/scvi_run.mojo (`scvi_fit_run` / `scvi_infer_run`), reached
# through autograd/seam_nnrt_scvi.mojo (sub-lane split-stack-nn): once per fit, once per inference call.


@always_inline
def _fit_run(cfg_ints: List[Int], cfg_floats: List[Float64], opt: ScviFitOptions, x: ScviCounts, batch: CastIn,
             labels: CastIn, warm_addr: Int, warm_count: Int, curve: Int, val_curve: Int) raises -> ScviFitResult:
    return seam_scvi_fit(cfg_ints, cfg_floats, opt, x, batch, labels, warm_addr, warm_count, curve, val_curve)


@always_inline
def _infer_run(cfg: ScviConfig, io: ScviInferOptions, x: ScviCounts, batch: CastIn, labels: CastIn, params_addr: Int,
               dst: Int) raises:
    seam_scvi_infer(cfg, io, x, batch, labels, params_addr, dst)


# ---------------------------------------------------------------------------------------------------------------
# the arrays (X, the codes, gene_list): the door's `_counts` :137-169, `_codes` :94-101


struct _Arr(ImplicitlyCopyable, Movable):
    """One array of a call: its address (0: None), rank, rows x cols (a vector n x 1; a rank above 2 rows x the
    product of the rest), and its dtype word as the caller gave it (MEMBER code | layout bits)."""
    var data: Int
    var rank: Int
    var rows: Int
    var cols: Int
    var dtype: Int

    def __init__(out self, data: Int, rank: Int, rows: Int, cols: Int, dtype: Int):
        self.data = data
        self.rank = rank
        self.rows = rows
        self.cols = cols
        self.dtype = dtype

    def given(self) -> Bool:
        return self.data != 0


def _array(call: _CallP, at: Int) raises -> _Arr:
    """Array `at` of the call's array block (grammar C54: the caller's words, borrowed for the call)."""
    if call[].arrays == 0 or at >= call[].array_count:
        return _Arr(0, 0, 0, 0, MEMBER_F32)
    var data = _INTP(unsafe_from_address=call[].arrays)[unsafe_offset=at]
    if data == 0:
        return _Arr(0, 0, 0, 0, MEMBER_F32)
    var rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=at])
    var dtype = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=at])
    var extents = _I64P(unsafe_from_address=_INTP(unsafe_from_address=call[].array_shapes)[unsafe_offset=at])
    var rows = 1
    var cols = 1
    if rank >= 1:
        rows = Int(extents[unsafe_offset=0])
    for k in range(1, rank):  # small-loop(the array's rank: at most 8)
        cols *= Int(extents[unsafe_offset=k])
    return _Arr(data, rank, rows, cols, dtype)


def _cast_of(code: Int, what: String) raises -> Tuple[Int, Int]:
    """(CastIn kind, item size) of a MEMBER dtype code the session's upload cast reads (the door's `array_input`
    kinds: integer, unsigned, float); another is refused."""
    if code == MEMBER_F32:
        return (CAST_KIND_FLOAT, 4)
    if code == MEMBER_F64:
        return (CAST_KIND_FLOAT, 8)
    if code == _MEMBER_F16:
        return (CAST_KIND_FLOAT, 2)
    if code == MEMBER_I32:
        return (CAST_KIND_SIGNED, 4)
    if code == MEMBER_I64:
        return (CAST_KIND_SIGNED, 8)
    if code == MEMBER_I8:
        return (CAST_KIND_SIGNED, 1)
    if code == MEMBER_U8:
        return (CAST_KIND_UNSIGNED, 1)
    if code == MEMBER_U32:
        return (CAST_KIND_UNSIGNED, 4)
    raise Error("TypeError: SCVI: " + what + " must be a numeric array (dtype code " + String(code) + " given)")


def _dense_counts(data: Int, rows: Int, cols: Int, stride: Int, dtype: Int) raises -> CastIn:
    """A dense X's descriptor read in place (the door's `array_input`: any integer or float dtype, C or Fortran
    order; the session's upload casts it once on the executor)."""
    if rows < 1 or cols < 1:
        raise Error("ValueError: SCVI: X must have at least one cell and one gene")
    var kind_item = _cast_of(dtype & 255, "X")
    var item = kind_item[1]
    var column_major = (dtype & 256) != 0 and rows > 1 and cols > 1
    if column_major:
        return CastIn(data, kind_item[0], item, rows, cols, item, rows * item)
    return CastIn(data, kind_item[0], item, rows, cols, stride * item, item)


def _sparse_counts(view: MemberMatrix, mut held: MemberCsr) raises -> ScviCounts:
    """A sparse X (the C library's descriptor) as the CSR the kernels read (the door's `_counts` :145-169): admitted
    once by core/member_csr_input.mojo (a CSC or COO made CSR there, its structure checked there), then the door's
    checks and, for a CSR the caller gave, its structure (core/csr_structure_check.mojo, the door's call)."""
    held = member_csr_admit(view, "SCVI")
    var n = held.rows
    var d = held.cols
    var nnz = held.nnz
    if n < 1 or d < 1:
        raise Error("ValueError: SCVI: X must have at least one cell and one gene")
    if nnz == 0:
        raise Error("ValueError: SCVI: the sparse X stores no counts")
    if nnz >= 2147483647:
        raise Error("ValueError: SCVI: a sparse X takes fewer than 2^31 stored values")
    if Int(_I64P(unsafe_from_address=view.data)[unsafe_offset=0]) == MEMBER_SPARSE_CSR:
        # THE STRUCTURE, ONCE (the door's :165-168): the kernels index by these words and do not test them; a CSC or
        # COO was checked by the conversion that made it, so it is not scanned twice
        var code = csr_structure_code_of[DType.int64, DType.int32](held.words[0], held.words[1], n, d, nnz)
        if code != CSR_STRUCTURE_OK:
            raise Error("ValueError: SCVI: " + csr_structure_words(code, n, d, nnz))
    var ip = CastIn(held.words[0], CAST_KIND_SIGNED, 8, n + 1, 1, 8, 8)
    var ix = CastIn(held.words[1], CAST_KIND_SIGNED, 4, nnz, 1, 4, 4)
    var dv = CastIn(held.words[2], CAST_KIND_FLOAT, 4, nnz, 1, 4, 4)
    return ScviCounts(ip, ix, dv, n, d, nnz)


def _counts_view(view: MemberMatrix, mut held: MemberCsr) raises -> ScviCounts:
    """X of a FIT (`call.x`, as given): dense or the sparse descriptor."""
    if member_csr_given(view):
        return _sparse_counts(view, held)
    if view.steps > 1:
        raise Error("ValueError: SCVI: X must be a (n_cells, n_genes) array of counts")
    if view.home != MEMBER_HOME_HOST:
        raise Error("TypeError: mojolearn core C API: SCVI reads X as host memory")
    var item = _cast_of(view.dtype & 255, "X")[1]
    return ScviCounts(_dense_counts(view.data + view.offset * view.stride * item, view.rows, view.cols, view.stride,
                                    view.dtype))


def _counts_array(arr: _Arr, mut held: MemberCsr) raises -> ScviCounts:
    """X of a query (array 0 of its block): dense of rank 2, or the sparse descriptor."""
    if not arr.given():
        raise Error("TypeError: mojolearn core C API: X is required")
    if (arr.dtype & 1024) != 0:
        return _sparse_counts(MemberMatrix(arr.data, arr.rows, arr.cols, arr.dtype), held)
    if arr.rank != 2:
        raise Error("ValueError: SCVI: X must be a (n_cells, n_genes) array of counts")
    return ScviCounts(_dense_counts(arr.data, arr.rows, arr.cols, arr.cols, arr.dtype))


def _codes(arr: _Arr, what: String) raises -> CastIn:
    """The door's `_codes` (:94-101): None -> an empty descriptor; an integer array -> its descriptor (count checked
    by the run: "must hold one code per cell"); any other dtype refused in its words."""
    if not arr.given():
        return CastIn.f32_c(0, 0, 0)
    var code = arr.dtype & 255
    if (arr.dtype & 1024) != 0 or (code != MEMBER_I32 and code != MEMBER_I64 and code != MEMBER_I8
                                   and code != MEMBER_U8 and code != MEMBER_U32):
        raise Error("TypeError: SCVI: " + what + " must be an integer array of category codes 0, 1, ...")
    var kind_item = _cast_of(code, what)
    var count = arr.rows * arr.cols
    return CastIn(arr.data, kind_item[0], kind_item[1], count, 1, kind_item[1], kind_item[1])


def _gene_positions(arr: _Arr, genes: Int) raises -> List[Int]:
    """The door's `_gene_positions` (:238-275) over an array: None -> every gene; positions (integers) or a boolean
    mask (MEMBER_U8) of n_genes -> the kept positions in the model's gene order, each once."""
    var out = List[Int]()
    if not arr.given():
        return out^
    var count = arr.rows * arr.cols
    if count < 1:
        raise Error("ValueError: SCVI: gene_list keeps no gene")
    var code = arr.dtype & 255
    var as_mask = code == MEMBER_U8
    if as_mask and count != genes:
        raise Error("ValueError: SCVI: a boolean gene_list must hold one value per gene (" + String(genes) + ")")
    if code == MEMBER_F32 or code == MEMBER_F64:
        raise Error("TypeError: 'numpy.float" + ("32" if code == MEMBER_F32 else "64")
                    + "' object cannot be interpreted as an integer")
    if not as_mask and code != MEMBER_I32 and code != MEMBER_I64 and code != MEMBER_I8 and code != MEMBER_U32:
        raise Error("TypeError: SCVI: gene_list takes gene positions (integers) or a boolean mask, not names; with "
                    + "AnnData pass adata.var_names.get_indexer(names)")
    var mask = List[Bool](length=genes, fill=False)
    var item = _cast_of(code, "gene_list")[1]
    for k in range(count):  # small-loop(gene_list entries: at most n_genes, once per call): parameter parsing
        var at = arr.data + k * item
        var g = 0
        if item == 1:
            g = Int(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at)[]) if as_mask else Int(
                MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=at)[])
        elif item == 4:
            g = Int(MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=at)[]) if code == MEMBER_U32 else Int(
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[])
        else:
            g = Int(_I64P(unsafe_from_address=at)[])
        if as_mask:
            mask[k] = g != 0
        else:
            if g < 0 or g >= genes:
                raise Error("ValueError: SCVI: gene_list position " + String(g) + " is outside [0, " + String(genes)
                            + ")")
            mask[g] = True
    for g in range(genes):  # small-loop(n_genes mask words, once per call): the kept positions in gene order
        if mask[g]:
            out.append(g)
    if len(out) == 0:
        raise Error("ValueError: SCVI: gene_list keeps no gene")
    return out^


# ---------------------------------------------------------------------------------------------------------------
# the method values (the reader's FINALS, in the method's order: core/schema/nn_scvi.json)


def _value(call: _CallP, at: Int) raises -> SchemaValue:
    if call[].values == 0 or at >= call[].value_count:
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    # lane rt3 (smoke a81d6963ca p3nnscvi exit 139 at "fit_transform returned; latent query", the first query of the
    # part): `call.values` is the address of the FINALS' first element (core/member_host_door.mojo:2163, 1444, 3339:
    # `Int(read.finals.unsafe_ptr())`; sequence/sequential_member_args.mojo `seq_value_at` reads it so); this read
    # took that address as a List[SchemaValue] struct and indexed through its first words as a data pointer
    ref value = MutPointer[SchemaValue, MutUntrackedOrigin](unsafe_from_address=call[].values + at * size_of[
        SchemaValue]())[]
    return value.copy()


def _refuse_given(call: _CallP, names: List[String], ats: List[Int], method: String) raises:
    """The door's `_refuse_given` (:278-300): the scvi-tools keywords this estimator takes by name and does not offer,
    each given a value other than its default refused, naming the supported form."""
    for k in range(len(names)):  # small-loop(refused keywords: at most five names): parameter admission
        var value = _value(call, ats[k])
        ref name = names[k]
        if name == "return_numpy":
            if value.kind != SCHEMA_VALUE_NONE and not scvi_value_truthy(value):
                raise Error("ValueError: SCVI." + method + ": return_numpy=False is not offered: the result is a "
                            + "NumPy array (pandas is not a dependency)")
            continue
        if value.kind == SCHEMA_VALUE_NONE:
            continue
        if name == "dataloader":
            raise Error("ValueError: SCVI." + method + ": dataloader is not offered: pass X (dense or CSR)")
        raise Error("ValueError: SCVI." + method + ": " + name + " is not offered")


def _cell_positions(v: SchemaValue, cells: Int) raises -> List[Int]:
    """`indices` of a query (lane w1415): the positions of the cells it reads, each in [0, n_cells), one or more."""
    if v.kind != SCHEMA_VALUE_NUMBERS and v.kind != SCHEMA_VALUE_ARRAY:
        raise Error("TypeError: SCVI: indices must be a sequence of cell positions")
    var count = lent_len(v)
    if count < 1:
        raise Error("ValueError: SCVI: indices must name at least one cell")
    var exact = len(v.exact) == count
    var source = lent_f64_ptr(v)
    var out = List[Int](capacity=count)
    for k in range(count):  # admission: the positions, each read and tested once
        var x = Float64(v.exact[k]) if exact else source[unsafe_offset=k]
        if not (x >= 0.0) or not (x < Float64(cells)) or x != Float64(Int(x)):
            raise Error("ValueError: SCVI: indices must hold cell positions from 0 to " + String(cells - 1))
        out.append(Int(x))
    return out^


def _transform_batches(v: SchemaValue) raises -> List[Int]:
    """The door's `_transform_batches` (:212-235): None (each cell's own batch), one batch code, or a sequence of
    codes."""
    var out = List[Int]()
    if v.kind == SCHEMA_VALUE_NONE:
        return out^
    if v.kind == SCHEMA_VALUE_TEXT:
        raise Error("TypeError: SCVI: transform_batch takes batch codes (integers 0, 1, ...), not names")
    if v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY:
        var count = lent_len(v)
        if count < 1:
            raise Error("ValueError: SCVI: transform_batch must name at least one batch")
        var exact = len(v.exact) == count
        var source = lent_f64_ptr(v)
        for k in range(count):  # small-loop(transform batches: at most the fitted batch count): parameter parsing
            var code = 0
            if exact:
                code = Int(v.exact[k])
            else:
                var x = source[unsafe_offset=k]
                if x != x or x != Float64(Int(x)):
                    raise Error("TypeError: 'float' object cannot be interpreted as an integer")
                code = Int(x)
            if code < 0:
                raise Error("ValueError: SCVI: transform_batch codes must be nonnegative")
            out.append(code)
        return out^
    out.append(scvi_value_int(v, "transform_batch", 0))
    return out^


def _library(v: SchemaValue) raises -> Tuple[Bool, Float64]:
    """library_size (:648-656): 'latent' (the rates at the cell's own library size) or a number."""
    if v.kind == SCHEMA_VALUE_TEXT:
        if v.text != "latent":
            raise Error("ValueError: SCVI: library_size must be a number or 'latent'")
        return (True, 1.0)
    return (False, scvi_value_float(v, "library_size"))


# ---------------------------------------------------------------------------------------------------------------
# fit and fit_transform (the door's op 0 / 6, :557-619)


def _fit(slot: _SlotP, call: _CallP) raises:
    var held = MemberCsr()
    var x = _counts_view(call[].x, held)
    var batch = _codes(_array(call, 0), "batch")
    var labels = _codes(_array(call, 1), "labels")
    ref w = slot[].words
    var warm = w[SCVI_W_WARM] != 0.0 and slot[].fitted
    var genes = x.cols
    var nb = 0
    var nl = 0
    var warm_addr = 0
    var warm_count = 0
    if warm:
        if slot[].genes != genes:
            raise Error("ValueError: SCVI: warm_start needs the fitted model's n_genes (" + String(slot[].genes) + ")")
        nb = slot[].batches
        nl = slot[].labels
        warm_addr = Int(slot[].params.unsafe_ptr())
        warm_count = len(slot[].params)
    var cw = scvi_member_config(w, genes, nb, nl)
    var fw = scvi_member_fit_options(w, warm)
    var opt = ScviFitOptions(fw[0], fw[1], x.rows)
    # the curves of every epoch allowed (the door's `numpy.empty`; trimmed to the epochs run below: no copy)
    var curve = List[Float32](length=opt.epochs, fill=Float32(0))
    var val_curve = List[Float32](length=opt.epochs if opt.n_val_run > 0 else 0, fill=Float32(0))
    var result = _fit_run(cw[0], cw[1], opt, x, batch, labels, warm_addr, warm_count, Int(curve.unsafe_ptr()),
                          Int(val_curve.unsafe_ptr()) if opt.n_val_run > 0 else 0)
    _ = held.words[0]  # the admitted CSR stays alive through the run (AGENTS.md part 6)
    # PACK: the fitted state (the trained vector taken by swap: the door copied it into a new array)
    swap(slot[].params, result.params)
    curve.resize(result.epochs, Float32(0))
    slot[].loss = curve^
    slot[].has_validation = opt.n_val_run > 0
    if slot[].has_validation:
        val_curve.resize(result.epochs, Float32(0))
        slot[].validation = val_curve^
    else:
        slot[].validation = List[Float32]()
    slot[].genes = genes
    slot[].batches = result.batches
    slot[].labels = result.labels
    slot[].epochs = result.epochs
    slot[].fitted = True
    _scalars_of(slot)
    if call[].fit_output == MEMBER_OP_TRANSFORM:
        # fit_transform's second step (the door's `scvi_latent_args` :699-704): the posterior mean of the fitted cells
        ref dst = call[].dst
        var k = Int(w[SCVI_W_LATENT])
        if not dst.dense_host(MEMBER_F32) or dst.rows != x.rows or dst.cols != k:
            raise Error("ValueError: the output buffer holds n_latent = " + String(k) + " values per row of X")
        var cfg = _config(slot)
        var ints: List[Int] = [SCVI_LATENT, SCVI_CHUNK_DEFAULT, SCVI_MC_SAMPLES, 1, 1, 0, Int(w[SCVI_W_SEED_LO]),
                               Int(w[SCVI_W_SEED_HI]), 0]
        var floats: List[Float64] = [1.0]
        var io = ScviInferOptions(ints, floats, List[Int](), List[Int]())
        _infer_run(cfg, io, x, batch, labels, Int(slot[].params.unsafe_ptr()), dst.data)
        _ = held.words[0]


def _config(slot: _SlotP) raises -> ScviConfig:
    """The fitted model's descriptor; its parameter count checked against the fitted vector (the door's :635-639)."""
    var cw = scvi_member_config(slot[].words, slot[].genes, slot[].batches, slot[].labels)
    var cfg = ScviConfig(cw[0], cw[1])
    if len(slot[].params) != scvi_param_count(cfg):
        raise Error("ValueError: SCVI: params_ does not match the model's settings")
    return cfg^


# ---------------------------------------------------------------------------------------------------------------
# the inference queries (the door's ops 1 .. 5, 7: :620-696)


def _sink(call: _CallP) raises -> MutPointer[List[ResultArray], MutUntrackedOrigin]:
    if call[].result_sink == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SCVI query writes its outputs into the call's RESULT")
    return MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=call[].result_sink)


def _f32_field(var name: String, var data: List[UInt8], rank: Int, a: Int, b: Int, c: Int) -> ResultArray:
    """A float32 RESULT field of `rank` 1 (a), 2 (a, b) or 3 (a, b, c) over bytes the kernel wrote."""
    if rank == 1:
        return ResultArray(name^, MEMBER_F32, 1, a, 0, data^)
    if rank == 2:
        return ResultArray(name^, MEMBER_F32, 2, a, b, data^)
    var field = ResultArray(name^, MEMBER_F32, 3, a, b * c, data^)
    field.shape = [a, b, c]
    return field^


def _sample_weights(v: SchemaValue) raises:
    """`weights` of get_normalized_expression (lane w1415): None or 'uniform', every sample as likely as the others."""
    if v.kind == SCHEMA_VALUE_NONE:
        return
    if v.kind == SCHEMA_VALUE_TEXT and v.text == "importance":
        raise Error("ValueError: SCVI.get_normalized_expression: weights='importance' is not offered: the samples of "
                    + "n_samples_overall are drawn with equal chances (weights='uniform')")
    if v.kind != SCHEMA_VALUE_TEXT or v.text != "uniform":
        raise Error("ValueError: SCVI: weights must be 'uniform' or None")


def _drawn_rows(rows: List[UInt8], count: Int, size: Int, draws: Int, seed: UInt64) -> List[UInt8]:
    """`draws` of the `count` rows of `size` bytes, each drawn from all of them (lane w1415). Draw k is word k of the
    splitmix64 stream of the model's random_state, modulo `count`: a place of its own, so the draws run side by side."""
    var drawn = List[UInt8](unsafe_uninit_length=draws * size)  # (every byte is written below)
    var src = Int(rows.unsafe_ptr())
    var dst = Int(drawn.unsafe_ptr())

    def _draw(k: Int) {imm src, imm dst, imm count, imm size, imm seed}:
        var state = seed + UInt64(k) * GOLDEN64
        var row = Int(splitmix64_next(state) % UInt64(count))
        unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + k * size), src=_U8P(unsafe_from_address=src + row * size), count=size)

    host_parallelize(_draw, draws, draws * size)
    _ = len(rows)  # read by the draws through its address
    return drawn^


def _query_infer(slot: _SlotP, call: _CallP, code: Int) raises:
    var method = String("get_latent_representation")
    var refused = List[String]()
    var refused_at = List[Int]()
    var has_labels = code != SCVI_Q_LATENT
    # the values' places (core/schema/nn_scvi.json, the Python signature's order less the arrays)
    if code == SCVI_Q_LATENT:
        refused = ["dataloader"]
        refused_at = [5]
    elif code == SCVI_Q_NORMALIZED:
        method = "get_normalized_expression"
        refused = ["return_numpy", "dataloader"]
        refused_at = [8, 10]
    elif code == SCVI_Q_PREDICTIVE:
        method = "posterior_predictive_sample"
        refused = ["dataloader"]
        refused_at = [3]
    elif code == SCVI_Q_ELBO or code == SCVI_Q_RECONSTRUCTION:
        method = "get_elbo" if code == SCVI_Q_ELBO else "get_reconstruction_error"
        refused = ["dataloader"]
        refused_at = [3]
    else:
        method = "get_marginal_ll"
        refused = ["dataloader"]
        refused_at = [5]
    # the door's order: X, batch, labels (:557-560), the refused keywords (:632), fitted (:633), the settings
    var held = MemberCsr()
    var x = _counts_array(_array(call, 0), held)
    var batch = _codes(_array(call, 1), "batch")
    var labels = _codes(_array(call, 2), "labels") if has_labels else CastIn.f32_c(0, 0, 0)
    _refuse_given(call, refused, refused_at, method)
    if not slot[].fitted:
        raise Error(_NOT_FITTED)
    var cfg = _config(slot)
    ref w = slot[].words
    var kept = ScviCells()
    var cells = _value(call, 0)  # indices: the first value of all six queries
    if cells.kind != SCHEMA_VALUE_NONE:
        var at = _cell_positions(cells, x.rows)
        batch = kept.codes(batch, x.rows, at, False)
        labels = kept.codes(labels, x.rows, at, True)
        x = kept.counts(x, at)
    var n = x.rows
    # the method's words (the door's :641-667)
    var give_mean = True
    var n_samples = 1
    var latent_library = False
    var library_size = 1.0
    var transform = List[Int]()
    var return_mean = True
    var chunk = SCVI_CHUNK_DEFAULT
    var genes = List[Int]()
    var return_dist = False
    var per_pass = 1
    var overall = 0  # n_samples_overall: 0 is None
    if code == SCVI_Q_LATENT:
        give_mean = scvi_value_truthy(_value(call, 1))
        if give_mean:
            n_samples = scvi_value_int(_value(call, 2), "mc_samples", 1)
        chunk = scvi_value_opt_int(_value(call, 3), "batch_size", 1, SCVI_CHUNK_DEFAULT)
        return_dist = scvi_value_truthy(_value(call, 4))
    elif code == SCVI_Q_NORMALIZED:
        n_samples = scvi_value_int(_value(call, 3), "n_samples", 1)
        var lib = _library(_value(call, 2))
        latent_library = lib[0]
        library_size = lib[1]
        transform = _transform_batches(_value(call, 1))
        return_mean = scvi_value_truthy(_value(call, 7))
        overall = scvi_value_opt_int(_value(call, 4), "n_samples_overall", 1, 0)
        _sample_weights(_value(call, 5))
        if overall > 0:
            # lane w1415, scvi-tools' n_samples_overall: so many samples a cell that there are enough of them together,
            # of which `overall` are then drawn (`_drawn_rows`)
            if n_samples != 1:
                raise Error("ValueError: SCVI: give n_samples or n_samples_overall, one of them")
            n_samples = overall // n + 1
            return_mean = False
        chunk = scvi_value_opt_int(_value(call, 6), "batch_size", 1, SCVI_CHUNK_DEFAULT)
        genes = _gene_positions(_array(call, 3), cfg.genes)
    elif code == SCVI_Q_PREDICTIVE:
        n_samples = scvi_value_int(_value(call, 1), "n_samples", 1)
        chunk = scvi_value_opt_int(_value(call, 2), "batch_size", 1, SCVI_CHUNK_DEFAULT)
        genes = _gene_positions(_array(call, 3), cfg.genes)
    elif code == SCVI_Q_ELBO or code == SCVI_Q_RECONSTRUCTION:
        return_mean = scvi_value_truthy(_value(call, 2))
        chunk = scvi_value_opt_int(_value(call, 1), "batch_size", 1, SCVI_CHUNK_DEFAULT)
    else:
        n_samples = scvi_value_int(_value(call, 1), "n_mc_samples", 1)
        return_mean = scvi_value_truthy(_value(call, 3))
        chunk = scvi_value_opt_int(_value(call, 2), "batch_size", 1, SCVI_CHUNK_DEFAULT)
        per_pass = scvi_value_int(_value(call, 4), "n_mc_samples_per_pass", 1)
    var ints: List[Int] = [code, chunk, n_samples, 1 if give_mean else 0, 1 if return_mean else 0,
                           1 if latent_library else 0, Int(w[SCVI_W_SEED_LO]), Int(w[SCVI_W_SEED_HI]),
                           1 if return_dist else 0]
    if code == SCVI_Q_MARGINAL_LL:
        ints.append(per_pass)
    var floats: List[Float64] = [library_size]
    var io = ScviInferOptions(ints, floats, transform, genes)
    var gk = scvi_infer_width(cfg, io)
    var k = cfg.latent
    var scored = code == SCVI_Q_ELBO or code == SCVI_Q_RECONSTRUCTION or code == SCVI_Q_MARGINAL_LL
    # the output's words (the door's dims :669-681), written by the kernel in place (never zeroed: numpy.empty)
    var count = n * gk
    if code == SCVI_Q_LATENT:
        count = 2 * n * k if return_dist else n * k
    elif scored:
        count = 1 if return_mean else n
    elif code == SCVI_Q_NORMALIZED and not return_mean and n_samples > 1:
        count = n_samples * n * gk
    elif code == SCVI_Q_PREDICTIVE and n_samples > 1:
        count = n * gk * n_samples
    var sink = _sink(call)
    var out = List[UInt8](unsafe_uninit_length=count * 4)
    _infer_run(cfg, io, x, batch, labels, Int(slot[].params.unsafe_ptr()), Int(out.unsafe_ptr()))
    _ = held.words[0]  # the admitted CSR stays alive through the run
    _ = len(kept.x) + len(kept.batch) + len(kept.labels)  # and so do the cells `indices` kept
    # PACK (the door's :687-696)
    if code == SCVI_Q_LATENT:
        if return_dist:
            var variance = List[UInt8](unsafe_uninit_length=n * k * 4)
            unsafe_memcpy(dest=variance.unsafe_ptr(), src=out.unsafe_ptr().unsafe_offset(n * k * 4), count=n * k * 4)
            sink[].append(_f32_field(String("mean"), out^, 2, n, k, 0))
            sink[].append(_f32_field(String("variance"), variance^, 2, n, k, 0))
        else:
            sink[].append(_f32_field(String("latent"), out^, 2, n, k, 0))
        return
    if scored:
        var name = String("elbo") if code == SCVI_Q_ELBO else (
            String("reconstruction_loss") if code == SCVI_Q_RECONSTRUCTION else String("marginal_ll"))
        if return_mean:
            var value = Float64(_F32P(unsafe_from_address=Int(out.unsafe_ptr()))[])
            # rt4r2-scvi: keep-alive past the read. `Int(out.unsafe_ptr())` was out's last named use, so Mojo freed
            # the 4-byte list before the load and the word read was the allocator's free-list bytes (smoke
            # p3nnscvi :172 reconstruction_loss -1.75, a value the kernel cannot write: -rowsum(logp) >= 0;
            # get_elbo's value read the same freed word).
            _ = len(out)
            if code == SCVI_Q_RECONSTRUCTION:
                var word = List[UInt8](length=8, fill=UInt8(0))
                _F64P(unsafe_from_address=Int(word.unsafe_ptr()))[] = value
                sink[].append(ResultArray(name^, MEMBER_F64, 0, 1, 0, word^))
            else:
                call[].value = value
            return
        sink[].append(_f32_field(name^, out^, 1, n, 0, 0))
        return
    if code == SCVI_Q_NORMALIZED:
        if overall > 0:
            var seed = UInt64(Int(w[SCVI_W_SEED_LO])) | (UInt64(Int(w[SCVI_W_SEED_HI])) << 32)
            var drawn = _drawn_rows(out, n_samples * n, 4 * gk, overall, seed)
            sink[].append(_f32_field(String("expression"), drawn^, 2, overall, gk, 0))
        elif not return_mean and n_samples > 1:
            sink[].append(_f32_field(String("expression"), out^, 3, n_samples, n, gk))  # scvi-tools: (samples, cells, genes)
        else:
            sink[].append(_f32_field(String("expression"), out^, 2, n, gk, 0))
        return
    if n_samples > 1:
        sink[].append(_f32_field(String("samples"), out^, 3, n, gk, n_samples))  # scvi-tools: (cells, genes, samples)
    else:
        sink[].append(_f32_field(String("samples"), out^, 2, n, gk, 0))


# ---------------------------------------------------------------------------------------------------------------
# get_state / set_state / save (the door's ops 8, 9, 10: :315-389, :429-462)


def _f32_bytes(values: List[Float32]) -> List[UInt8]:
    var bytes = List[UInt8](unsafe_uninit_length=len(values) * 4)
    if len(values) > 0:
        unsafe_memcpy(dest=bytes.unsafe_ptr(), src=MutPointer[UInt8, MutUntrackedOrigin](
            unsafe_from_address=Int(values.unsafe_ptr())), count=len(values) * 4)
    return bytes^


def _i64_scalar(var name: String, value: Int) -> ResultArray:
    var word = List[UInt8](length=8, fill=UInt8(0))
    _I64P(unsafe_from_address=Int(word.unsafe_ptr()))[] = Int64(value)
    return ResultArray(name^, MEMBER_I64, 0, 1, 0, word^)


def _get_state(slot: _SlotP, call: _CallP) raises:
    """get_state() (:315-335): copies of the fitted arrays and the counts (the settings are the state's parameters)."""
    if not slot[].fitted:
        raise Error(_NOT_FITTED)
    var sink = _sink(call)
    sink[].append(ResultArray(String("params"), MEMBER_F32, 1, len(slot[].params), 0, _f32_bytes(slot[].params)))
    sink[].append(_i64_scalar(String("n_genes"), slot[].genes))
    sink[].append(_i64_scalar(String("n_batch"), slot[].batches))
    sink[].append(_i64_scalar(String("n_labels"), slot[].labels))
    sink[].append(_i64_scalar(String("n_epochs"), slot[].epochs))
    sink[].append(ResultArray(String("loss_curve"), MEMBER_F32, 1, len(slot[].loss), 0, _f32_bytes(slot[].loss)))
    if slot[].has_validation:
        sink[].append(ResultArray(String("validation_curve"), MEMBER_F32, 1, len(slot[].validation), 0,
                                  _f32_bytes(slot[].validation)))


def _f32_vector_of(arr: _Arr, what: String) raises -> List[Float32]:
    """`numpy.array(value, dtype="float32")` of a float array (float32 read in place, float64 rounded once)."""
    var count = arr.rows * arr.cols
    var out = List[Float32](length=count, fill=Float32(0))
    var code = arr.dtype & 255
    if count == 0:
        return out^
    if code == MEMBER_F32:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=_F32P(unsafe_from_address=arr.data), count=count)
    elif code == MEMBER_F64:
        var src = _F64P(unsafe_from_address=arr.data)
        for i in range(count):  # cpu-route: a state's restore, once per set_state (the caller's float64 words)
            out[i] = Float32(src[unsafe_offset=i])
    else:
        raise Error("TypeError: SCVI.set_state: " + what + " must be a float array")
    return out^


def _set_state(slot: _SlotP, call: _CallP) raises:
    """set_state (:338-389): the counts (`_int`), the parameter count against the settings, then the state."""
    var genes = scvi_value_int(_value(call, 0), "n_genes", 1)
    var nb = scvi_value_int(_value(call, 1), "n_batch", 1)
    var nl = scvi_value_int(_value(call, 2), "n_labels", 1)
    var epochs = scvi_value_int(_value(call, 3), "n_epochs", 0)
    var cw = scvi_member_config(slot[].words, genes, nb, nl)
    var cfg = ScviConfig(cw[0], cw[1])
    var p = _array(call, 0)
    var count = scvi_param_count(cfg)
    # (w463a) -1: settings whose parameter count does not fit an Int (core/scvi_types.mojo `ScviLayout`); refused
    # before the caller's rows x cols, which a negative extent could make -1 too
    if count < 0 or not p.given() or p.rank != 1 or p.rows * p.cols != count:
        raise Error("ValueError: SCVI.set_state: params must hold " + String(count)
                    + " float32 values for these settings")
    var params = _f32_vector_of(p, "params")
    var loss_arr = _array(call, 1)
    if not loss_arr.given():
        raise Error("ValueError: SCVI.set_state: the state has no 'loss_curve'")
    var loss = _f32_vector_of(loss_arr, "loss_curve")
    var val_arr = _array(call, 2)
    swap(slot[].params, params)
    slot[].loss = loss^
    slot[].has_validation = val_arr.given()
    slot[].validation = _f32_vector_of(val_arr, "validation_curve") if val_arr.given() else List[Float32]()
    slot[].genes = genes
    slot[].batches = nb
    slot[].labels = nl
    slot[].epochs = epochs
    slot[].fitted = True
    _scalars_of(slot)


def _save(slot: _SlotP, call: _CallP) raises:
    """save(dir_path, prefix, overwrite, save_anndata) (:429-462), in the door's order: save_anndata, fitted, the
    prefix, an existing file, then `<dir_path>/<prefix>model.npz` written (autograd/scvi_archive.mojo)."""
    if scvi_value_truthy(_value(call, 3)):
        raise Error("ValueError: SCVI.save: save_anndata=True is not offered (this SCVI takes arrays, not an "
                    + "AnnData); write the AnnData with its own write_h5ad")
    if not slot[].fitted:
        raise Error(_NOT_FITTED)
    var directory = _value(call, 0)
    if directory.kind != SCHEMA_VALUE_TEXT:
        raise Error("TypeError: expected str, bytes or os.PathLike object, not NoneType")
    var prefix_v = _value(call, 1)
    var prefix = String("")
    if prefix_v.kind == SCHEMA_VALUE_TEXT:
        prefix = prefix_v.text.copy()
    elif prefix_v.kind != SCHEMA_VALUE_NONE:
        raise Error("TypeError: SCVI: prefix must be a str or None")
    var path = scvi_model_path(directory.text, prefix)
    if (isfile(path) or isdir(path)) and not scvi_value_truthy(_value(call, 2)):
        raise Error("ValueError: SCVI.save: " + path + " already exists; pass overwrite=True or another directory")
    if directory.text.byte_length() > 0:
        corpus_run_mkdirs(directory.text)
    var bytes = scvi_file_bytes(slot[].words, slot[].params, slot[].genes, slot[].batches, slot[].labels,
                                slot[].epochs, slot[].loss, slot[].validation, slot[].has_validation, slot[].device)
    corpus_run_write_bytes(path, bytes)


# ---------------------------------------------------------------------------------------------------------------
# NEW (a construction, or SCVI.load's file), EXPORT, IMPORT, OUTPUTS


def _load_file(path: String, mut slot: ScviMemberSlot) raises:
    """SCVI.load's file (the door's `_load` :465-510 and its set_state): a missing file, the format, the members, the
    settings' and counts' checks (autograd/scvi_archive.mojo), then the parameter count against the settings."""
    if not isfile(path):
        raise Error("FileNotFoundError: SCVI.load: no saved model at " + path)
    var bytes = corpus_run_read(path)
    var saved = scvi_file_read(Int(bytes.unsafe_ptr()), len(bytes), path)
    _ = len(bytes)  # the file's words stay alive through the read (its members borrow them)
    var cw = scvi_member_config(saved.words, saved.genes, saved.batches, saved.labels)
    var cfg = ScviConfig(cw[0], cw[1])
    var count = scvi_param_count(cfg)
    if len(saved.params) != count:
        raise Error("ValueError: SCVI.set_state: params must hold " + String(count)
                    + " float32 values for these settings")
    swap(slot.words, saved.words)
    swap(slot.params, saved.params)
    swap(slot.loss, saved.loss)
    swap(slot.validation, saved.validation)
    slot.has_validation = saved.has_validation
    slot.device = saved.device.copy()
    slot.genes = saved.genes
    slot.batches = saved.batches
    slot.labels = saved.labels
    slot.epochs = saved.epochs
    slot.fitted = True


def _new(call: _CallP) raises -> ScviMemberSlot:
    if call[].param_count < SCVI_WORDS or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SCVI member takes " + String(SCVI_WORDS) + " parameters")
    var w = _F64P(unsafe_from_address=call[].params)
    if Int(w[unsafe_offset=0]) != SCVI_KIND:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown SCVI member kind " + String(Int(w[unsafe_offset=0])))
    var slot = ScviMemberSlot()
    var source = Int(w[unsafe_offset=SCVI_W_SOURCE])
    if source > 0:
        if call[].param_count < SCVI_WORDS + (source + 7) // 8:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: SCVI.load's path words are short")
        _load_file(member_words_take_text(call[].params, SCVI_WORDS, source), slot)
        slot.words[SCVI_W_SOURCE] = 0.0
        slot.scalars = [Float64(slot.genes), Float64(slot.batches), Float64(slot.labels), Float64(slot.epochs),
                        Float64(slot.genes)]
        return slot^
    slot.words = List[Float64](length=SCVI_WORDS, fill=0.0)
    for k in range(SCVI_SETTING_WORDS):  # small-loop(the 32 settings words, once per construction)
        slot.words[k] = w[unsafe_offset=k]
    return slot^


def _export(slot: _SlotP, call: _CallP) raises:
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _BLOCKS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SCVI member has " + String(_BLOCKS) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if not slot[].fitted:
        raise Error(_NOT_FITTED)
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_PARAMS:
        call[].dst = MemberMatrix(Int(slot[].params.unsafe_ptr()), 1, len(slot[].params))
    elif block == _BLOCK_LOSS:
        call[].dst = MemberMatrix(Int(slot[].loss.unsafe_ptr()), 1, len(slot[].loss))
    elif block == _BLOCK_VALIDATION:
        if slot[].has_validation:
            call[].dst = MemberMatrix(Int(slot[].validation.unsafe_ptr()), 1, len(slot[].validation))
        else:
            call[].dst = MemberMatrix(0, 0, 0, MEMBER_NONE)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SCVI member has no block " + String(block))
    call[].block = block
    call[].out_cols = _BLOCKS


def _import_f32(view: MemberMatrix, what: String) raises -> List[Float32]:
    var count = view.rows * view.cols
    var out = List[Float32](length=count, fill=Float32(0))
    if count == 0:
        return out^
    if not view.dense_host(MEMBER_F32):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the SCVI " + what + " block is a dense host float32 vector")
    unsafe_memcpy(dest=out.unsafe_ptr(), src=_F32P(unsafe_from_address=view.data), count=count)
    return out^


def _import(slot: _SlotP, call: _CallP) raises:
    """One fitted block in (mojolearn_model_load); MEMBER_IMPORT_DONE checks the parameter count against the
    settings and marks the state fitted."""
    ref x = call[].x
    if call[].block == _BLOCK_PARAMS:
        slot[].fitted = False
        slot[].params = _import_f32(x, "params")
    elif call[].block == _BLOCK_LOSS:
        slot[].loss = _import_f32(x, "loss_curve")
    elif call[].block == _BLOCK_VALIDATION:
        slot[].has_validation = x.rows > 0 and x.dtype != MEMBER_NONE
        slot[].validation = _import_f32(x, "validation_curve") if slot[].has_validation else List[Float32]()
    elif call[].block == MEMBER_BLOCK_SCALARS:
        if not x.dense_host(MEMBER_F64) or x.rows * x.cols < 4:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the SCVI scalars block is four host float64 words (n_genes, n_batch, n_labels, "
                        + "n_epochs)")
        var src = _F64P(unsafe_from_address=x.data)
        slot[].genes = Int(src[unsafe_offset=0])
        slot[].batches = Int(src[unsafe_offset=1])
        slot[].labels = Int(src[unsafe_offset=2])
        slot[].epochs = Int(src[unsafe_offset=3])
        slot[].imported_scalars = True
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an SCVI member has no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if not slot[].imported_scalars or slot[].genes < 1 or slot[].batches < 1 or slot[].labels < 1:
        raise Error("ValueError: SCVI: an import needs the counts block (n_genes, n_batch, n_labels >= 1)")
    var cw = scvi_member_config(slot[].words, slot[].genes, slot[].batches, slot[].labels)
    var cfg = ScviConfig(cw[0], cw[1])
    var count = scvi_param_count(cfg)
    if len(slot[].params) != count:
        raise Error("ValueError: SCVI.set_state: params must hold " + String(count)
                    + " float32 values for these settings")
    slot[].fitted = True
    _scalars_of(slot)


def _outputs(slot: _SlotP, call: _CallP):
    """OUTPUTS: fit_transform writes n_latent float32 columns per cell."""
    call[].out_cols = Int(slot[].words[SCVI_W_LATENT])
    call[].out_dtype = MEMBER_F32


def scvi_member_file_bytes(state: Int) raises -> List[UInt8]:
    """The model file's bytes of a fitted SCVI member state (mojolearn_model_save's body for "mojolearn-scvi-1": the
    file SCVI.save writes)."""
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(state))
    if not slot[].fitted:
        raise Error(_NOT_FITTED)
    return scvi_file_bytes(slot[].words, slot[].params, slot[].genes, slot[].batches, slot[].labels, slot[].epochs,
                           slot[].loss, slot[].validation, slot[].has_validation, slot[].device)


def scvi_member_device_set(state: Int, device: String) raises:
    """leftovers3 (nn-scvi D3): the device the construction was given ("" None), kept for the model file
    (core/member_state_ops.mojo, right after a construction by name). Once per construction."""
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(state))
    slot[].device = device.copy()


def scvi_member_settings(state: Int, mut keys: List[String], mut values: List[SchemaValue]) raises:
    """The settings a state holds as SCVI's named values (`scvi_settings_named` over the state's words): the record of
    a state SCVI.load made (core/member_host_door.mojo, the C56 branch), so its digest and get_params are the saved
    model's. Once per load."""
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(state))
    scvi_settings_named(slot[].words, keys, values)


# ---------------------------------------------------------------------------------------------------------------
# the entry


def _scvi_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was the DOOR bit): the store has its lock; the fit and
        # inference (autograd/scvi_run.mojo) run on this call's own executor and session (the ops session table,
        # autograd/ops_api.mojo, has its lock word; the device pools are core's, locked or used under the
        # device-work lock); the corpus settings (tokenizer/lm_corpus_files_run.mojo) are read-only after their
        # first creation. No other state is reached. So its C calls take no process lock.
        return (MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_TEST_ROWS
                | MEMBER_X_AS_GIVEN | MEMBER_IGNORES_Y | MEMBER_GIL_FREE)
    if operation == MEMBER_OP_NEW:
        call[].state = _mint(_new(call))
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_TRANSFORM:
        if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
            member_unsupported("SCVI", operation)
        var code = call[].block
        if (code >= SCVI_Q_LATENT and code <= SCVI_Q_RECONSTRUCTION) or code == SCVI_Q_MARGINAL_LL:
            _query_infer(slot, call, code)
        elif code == SCVI_Q_GET_STATE:
            _get_state(slot, call)
        elif code == SCVI_Q_SET_STATE:
            _set_state(slot, call)
        elif code == SCVI_Q_SAVE:
            _save(slot, call)
        else:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: SCVI has no method query " + String(code))
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    elif operation == MEMBER_OP_OUTPUTS:
        _outputs(slot, call)
    else:
        member_unsupported("SCVI", operation)
    return 0


def scvi_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the NN_SCVI family (69): SCVI."""
    try:
        var word = _scvi_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
